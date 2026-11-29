import copy
from typing import List

import torch
import triton
import triton.language as tl
from torch.func import jvp


def radial_mlps(base_model) -> List[torch.nn.Module]:
    """The radial MLPs of all message-passing layers, in order."""
    passers = [base_model.invariant_message_passer] + list(
        base_model.equivariant_message_passers
    )
    return [p.radial_basis_mlp for p in passers]


def _radial_function(base_model):
    """g(x, s) = concatenation over layers and l of MLP_l(phi_l(x) * s)."""
    spliner = base_model.precomputer.spliner
    n_max_l = base_model.precomputer.n_max_l
    mlps = radial_mlps(base_model)

    def mlp_l(sequential, h):
        # SiLU written out, since nested forward-mode AD does not support F.silu
        for layer in sequential:
            if isinstance(layer, torch.nn.SiLU):
                h = h * torch.sigmoid(h)
            else:
                h = layer(h)
        return h

    def g(x, s):
        phi = spliner.compute(x) * s.unsqueeze(1)
        phi_l = torch.split(phi, n_max_l, dim=1)
        return torch.cat(
            [
                mlp_l(mlp.radial_mlps[str(l)], phi_l[l])
                for mlp in mlps
                for l in range(len(n_max_l))  # noqa: E741
            ],
            dim=1,
        )

    return g


X_MAX = 10.0


def x_to_u(x):
    """Grid coordinate: uniform in u = log(1 + x) puts more nodes at small x, where
    the basis functions are largest and most curved."""
    return torch.log1p(x)


@torch.no_grad()
def build_radial_table(base_model, n_u: int, n_s: int):
    """Tabulate g and its derivatives on a uniform (u, s) grid, in float64.

    :return: table of shape [n_u, n_s, 4, C] holding (g, dg/du, dg/ds, d2g/duds)
    """
    base_model = copy.deepcopy(base_model).to(torch.float64)
    device = base_model.precomputer.lengthscales.device
    g = _radial_function(base_model)
    us = torch.linspace(
        0.0, float(x_to_u(torch.tensor(X_MAX))), n_u, dtype=torch.float64, device=device
    )
    # the basis spline is defined on [0, X_MAX), where it decays to zero
    xs = torch.expm1(us).clamp(max=X_MAX - 1e-9)
    ss = torch.linspace(0.0, 1.0, n_s, dtype=torch.float64, device=device)
    x, s = torch.meshgrid(xs, ss, indexing="ij")
    x, s = x.reshape(-1), s.reshape(-1)
    dx_du = 1.0 + x
    zeros = torch.zeros_like(x)

    def g_du(x, s):
        return jvp(g, (x, s), (dx_du, zeros))

    (f, fx), (fs, fxs) = jvp(g_du, (x, s), (zeros, torch.ones_like(x)))
    table = torch.stack([f, fx, fs, fxs], dim=1)
    return table.reshape(n_u, n_s, 4, -1)


def _hermite(t):
    t2 = t * t
    t3 = t2 * t
    return (
        2 * t3 - 3 * t2 + 1,
        t3 - 2 * t2 + t,
        -2 * t3 + 3 * t2,
        t3 - t2,
    )


def evaluate_radial_table_reference(table, x, s):
    """Pure PyTorch bicubic Hermite evaluation (memory hungry, for testing)."""
    n_x, n_s = table.shape[0], table.shape[1]
    hx = float(x_to_u(torch.tensor(X_MAX))) / (n_x - 1)
    hs = 1.0 / (n_s - 1)
    u_grid = x_to_u(x) / hx
    ix = torch.clamp(u_grid.floor().long(), 0, n_x - 2)
    i_s = torch.clamp((s / hs).floor().long(), 0, n_s - 2)
    t = (u_grid - ix).unsqueeze(1)
    u = (s / hs - i_s).unsqueeze(1)
    ax = _hermite(t)
    au = _hermite(u)
    wx = [(ax[0], ax[1] * hx), (ax[2], ax[3] * hx)]
    ws = [(au[0], au[1] * hs), (au[2], au[3] * hs)]
    out = 0.0
    for a in range(2):
        for b in range(2):
            node = table[ix + a, i_s + b]
            out = out + wx[a][0] * ws[b][0] * node[:, 0]
            out = out + wx[a][1] * ws[b][0] * node[:, 1]
            out = out + wx[a][0] * ws[b][1] * node[:, 2]
            out = out + wx[a][1] * ws[b][1] * node[:, 3]
    return torch.where((x < X_MAX).unsqueeze(1), out, 0.0)


@triton.jit
def _hermite_weights(t):
    t2 = t * t
    t3 = t2 * t
    return 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, -2 * t3 + 3 * t2, t3 - t2


@triton.jit
def _hermite_derivative_weights(t):
    t2 = t * t
    return 6 * t2 - 6 * t, 3 * t2 - 4 * t + 1, -6 * t2 + 6 * t, 3 * t2 - 2 * t


@triton.jit
def _load_node(ptr, mask):
    """(g, dg/du, dg/ds, d2g/duds) at one table node, from a [channels, 4] tile."""
    T = tl.load(ptr, mask=mask, other=0.0)
    even, odd = tl.split(tl.reshape(T, (T.shape[0], 2, 2)))
    f, fs = tl.split(even)
    fu, fus = tl.split(odd)
    return f, fu, fs, fus


@triton.jit
def _table_row(
    T_ptr, x, s, col, c_mask, n_u, n_s, stride_u, stride_s, x_max,
    STRIDE_C: tl.constexpr, STRIDE_Q: tl.constexpr, GRADS: tl.constexpr,
):
    """g(x, s)[col] for one edge, and with GRADS also dg/dx and dg/ds.

    Each node of the table is read as a [channels, 4] tile, a single vector load per
    channel when the table is stored channel-major (STRIDE_Q == 1)."""
    inv_hu = (n_u - 1.0) / tl.log(1.0 + x_max)
    inv_hs = n_s - 1.0
    hu = 1.0 / inv_hu
    hs = 1.0 / inv_hs
    u = tl.log(1.0 + x) * inv_hu
    iu = tl.minimum(tl.maximum(tl.floor(u), 0.0), n_u - 2.0)
    v = s * inv_hs
    iv = tl.minimum(tl.maximum(tl.floor(v), 0.0), n_s - 2.0)
    t = u - iu
    w = v - iv
    pu0, mu0, pu1, mu1 = _hermite_weights(t)
    pv0, mv0, pv1, mv1 = _hermite_weights(w)
    mu0, mu1, mv0, mv1 = mu0 * hu, mu1 * hu, mv0 * hs, mv1 * hs
    q = tl.arange(0, 4)
    ptr = (
        T_ptr + iu.to(tl.int32) * stride_u + iv.to(tl.int32) * stride_s
        + col[:, None] * STRIDE_C + q[None, :] * STRIDE_Q
    )
    mask = (c_mask & (x < x_max))[:, None]
    f00, fu00, fv00, fuv00 = _load_node(ptr, mask)
    f10, fu10, fv10, fuv10 = _load_node(ptr + stride_u, mask)
    f01, fu01, fv01, fuv01 = _load_node(ptr + stride_s, mask)
    f11, fu11, fv11, fuv11 = _load_node(ptr + stride_u + stride_s, mask)

    # combine along u first, for both s nodes, then along s
    a0 = pu0 * f00 + mu0 * fu00 + pu1 * f10 + mu1 * fu10
    b0 = pu0 * fv00 + mu0 * fuv00 + pu1 * fv10 + mu1 * fuv10
    a1 = pu0 * f01 + mu0 * fu01 + pu1 * f11 + mu1 * fu11
    b1 = pu0 * fv01 + mu0 * fuv01 + pu1 * fv11 + mu1 * fuv11
    value = pv0 * a0 + mv0 * b0 + pv1 * a1 + mv1 * b1
    if GRADS:
        dpu0, dmu0, dpu1, dmu1 = _hermite_derivative_weights(t)
        dpv0, dmv0, dpv1, dmv1 = _hermite_derivative_weights(w)
        dmu0, dmu1, dmv0, dmv1 = dmu0 * hu, dmu1 * hu, dmv0 * hs, dmv1 * hs
        da0 = dpu0 * f00 + dmu0 * fu00 + dpu1 * f10 + dmu1 * fu10
        db0 = dpu0 * fv00 + dmu0 * fuv00 + dpu1 * fv10 + dmu1 * fuv10
        da1 = dpu0 * f01 + dmu0 * fu01 + dpu1 * f11 + dmu1 * fu11
        db1 = dpu0 * fv01 + dmu0 * fuv01 + dpu1 * fv11 + dmu1 * fuv11
        d_dx = (pv0 * da0 + mv0 * db0 + pv1 * da1 + mv1 * db1) * (inv_hu / (1.0 + x))
        d_ds = (dpv0 * a0 + dmv0 * b0 + dpv1 * a1 + dmv1 * b1) * inv_hs
        return value, d_dx, d_ds
    return value, value, value
