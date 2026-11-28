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
def _cell(x, s, inv_hu, inv_hs, n_u, n_s):
    u = tl.log(1.0 + x) * inv_hu
    iu = tl.minimum(tl.maximum(tl.floor(u), 0.0), n_u - 2.0)
    v = s * inv_hs
    iv = tl.minimum(tl.maximum(tl.floor(v), 0.0), n_s - 2.0)
    return iu.to(tl.int32), u - iu, iv.to(tl.int32), v - iv


@triton.jit
def _corner(table_ptr, iu, iv, a: tl.constexpr, b: tl.constexpr, c, n_s, C, mask):
    base = ((iu + a) * n_s + (iv + b))[:, None] * (4 * C) + c[None, :]
    f = tl.load(table_ptr + base, mask=mask, other=0.0)
    fu = tl.load(table_ptr + base + C, mask=mask, other=0.0)
    fv = tl.load(table_ptr + base + 2 * C, mask=mask, other=0.0)
    fuv = tl.load(table_ptr + base + 3 * C, mask=mask, other=0.0)
    return f, fu, fv, fuv


@triton.jit
def _radial_forward_kernel(
    x_ptr, s_ptr, table_ptr, out_ptr, E, C, n_u, n_s, inv_hu, inv_hs, hu, hs,
    x_max, BLOCK_E: tl.constexpr, BLOCK_C: tl.constexpr,
):
    e = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    e_mask = e < E
    x = tl.load(x_ptr + e, mask=e_mask, other=0.0)
    s = tl.load(s_ptr + e, mask=e_mask, other=0.0)
    iu, t, iv, w = _cell(x, s, inv_hu, inv_hs, n_u, n_s)
    pu0, mu0, pu1, mu1 = _hermite_weights(t)
    pv0, mv0, pv1, mv1 = _hermite_weights(w)
    mu0, mu1 = mu0 * hu, mu1 * hu
    mv0, mv1 = mv0 * hs, mv1 * hs
    mask = (e_mask & (x < x_max))[:, None] & (c < C)[None, :]

    f, fu, fv, fuv = _corner(table_ptr, iu, iv, 0, 0, c, n_s, C, mask)
    acc = (pu0 * pv0)[:, None] * f + (mu0 * pv0)[:, None] * fu
    acc += (pu0 * mv0)[:, None] * fv + (mu0 * mv0)[:, None] * fuv
    f, fu, fv, fuv = _corner(table_ptr, iu, iv, 1, 0, c, n_s, C, mask)
    acc += (pu1 * pv0)[:, None] * f + (mu1 * pv0)[:, None] * fu
    acc += (pu1 * mv0)[:, None] * fv + (mu1 * mv0)[:, None] * fuv
    f, fu, fv, fuv = _corner(table_ptr, iu, iv, 0, 1, c, n_s, C, mask)
    acc += (pu0 * pv1)[:, None] * f + (mu0 * pv1)[:, None] * fu
    acc += (pu0 * mv1)[:, None] * fv + (mu0 * mv1)[:, None] * fuv
    f, fu, fv, fuv = _corner(table_ptr, iu, iv, 1, 1, c, n_s, C, mask)
    acc += (pu1 * pv1)[:, None] * f + (mu1 * pv1)[:, None] * fu
    acc += (pu1 * mv1)[:, None] * fv + (mu1 * mv1)[:, None] * fuv

    tl.store(out_ptr + e[:, None] * C + c[None, :], acc, mask=e_mask[:, None] & (c < C)[None, :])


@triton.jit
def _radial_backward_kernel(
    x_ptr, s_ptr, table_ptr, grad_out_ptr, grad_x_ptr, grad_s_ptr, E, C, n_u, n_s,
    inv_hu, inv_hs, hu, hs, x_max, BLOCK_E: tl.constexpr, BLOCK_C: tl.constexpr,
):
    e = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e < E
    x = tl.load(x_ptr + e, mask=e_mask, other=0.0)
    s = tl.load(s_ptr + e, mask=e_mask, other=0.0)
    iu, t, iv, w = _cell(x, s, inv_hu, inv_hs, n_u, n_s)
    pu0, mu0, pu1, mu1 = _hermite_weights(t)
    pv0, mv0, pv1, mv1 = _hermite_weights(w)
    dpu0, dmu0, dpu1, dmu1 = _hermite_derivative_weights(t)
    dpv0, dmv0, dpv1, dmv1 = _hermite_derivative_weights(w)
    mu0, mu1, dmu0, dmu1 = mu0 * hu, mu1 * hu, dmu0 * hu, dmu1 * hu
    mv0, mv1, dmv0, dmv1 = mv0 * hs, mv1 * hs, dmv0 * hs, dmv1 * hs
    valid = e_mask & (x < x_max)

    acc_u = tl.zeros((BLOCK_E,), dtype=grad_x_ptr.dtype.element_ty)
    acc_v = tl.zeros((BLOCK_E,), dtype=grad_x_ptr.dtype.element_ty)
    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        mask = valid[:, None] & (c < C)[None, :]
        g = tl.load(grad_out_ptr + e[:, None] * C + c[None, :], mask=mask, other=0.0)

        f, fu, fv, fuv = _corner(table_ptr, iu, iv, 0, 0, c, n_s, C, mask)
        du = (dpu0 * pv0)[:, None] * f + (dmu0 * pv0)[:, None] * fu
        du += (dpu0 * mv0)[:, None] * fv + (dmu0 * mv0)[:, None] * fuv
        dv = (pu0 * dpv0)[:, None] * f + (mu0 * dpv0)[:, None] * fu
        dv += (pu0 * dmv0)[:, None] * fv + (mu0 * dmv0)[:, None] * fuv
        f, fu, fv, fuv = _corner(table_ptr, iu, iv, 1, 0, c, n_s, C, mask)
        du += (dpu1 * pv0)[:, None] * f + (dmu1 * pv0)[:, None] * fu
        du += (dpu1 * mv0)[:, None] * fv + (dmu1 * mv0)[:, None] * fuv
        dv += (pu1 * dpv0)[:, None] * f + (mu1 * dpv0)[:, None] * fu
        dv += (pu1 * dmv0)[:, None] * fv + (mu1 * dmv0)[:, None] * fuv
        f, fu, fv, fuv = _corner(table_ptr, iu, iv, 0, 1, c, n_s, C, mask)
        du += (dpu0 * pv1)[:, None] * f + (dmu0 * pv1)[:, None] * fu
        du += (dpu0 * mv1)[:, None] * fv + (dmu0 * mv1)[:, None] * fuv
        dv += (pu0 * dpv1)[:, None] * f + (mu0 * dpv1)[:, None] * fu
        dv += (pu0 * dmv1)[:, None] * fv + (mu0 * dmv1)[:, None] * fuv
        f, fu, fv, fuv = _corner(table_ptr, iu, iv, 1, 1, c, n_s, C, mask)
        du += (dpu1 * pv1)[:, None] * f + (dmu1 * pv1)[:, None] * fu
        du += (dpu1 * mv1)[:, None] * fv + (dmu1 * mv1)[:, None] * fuv
        dv += (pu1 * dpv1)[:, None] * f + (mu1 * dpv1)[:, None] * fu
        dv += (pu1 * dmv1)[:, None] * fv + (mu1 * dmv1)[:, None] * fuv

        acc_u += tl.sum(g * du, axis=1)
        acc_v += tl.sum(g * dv, axis=1)

    # chain rule through u = log(1 + x) / hu and v = s / hs
    tl.store(grad_x_ptr + e, acc_u * inv_hu / (1.0 + x), mask=e_mask)
    tl.store(grad_s_ptr + e, acc_v * inv_hs, mask=e_mask)


class RadialTable(torch.autograd.Function):
    """Evaluate the tabulated radial functions g(x, s), with gradients for x and s."""

    @staticmethod
    def forward(ctx, x, s, table):
        x, s = x.contiguous(), s.contiguous()
        n_u, n_s, _, C = table.shape
        E = x.shape[0]
        out = torch.empty((E, C), device=x.device, dtype=x.dtype)
        hu = float(x_to_u(torch.tensor(X_MAX))) / (n_u - 1)
        hs = 1.0 / (n_s - 1)
        grid = (triton.cdiv(E, 32), triton.cdiv(C, 128))
        _radial_forward_kernel[grid](
            x, s, table, out, E, C, n_u, n_s, 1.0 / hu, 1.0 / hs, hu, hs, X_MAX,
            BLOCK_E=32, BLOCK_C=128,
        )
        ctx.save_for_backward(x, s, table)
        ctx.steps = (hu, hs)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, s, table = ctx.saved_tensors
        hu, hs = ctx.steps
        n_u, n_s, _, C = table.shape
        E = x.shape[0]
        grad_x = torch.empty_like(x)
        grad_s = torch.empty_like(s)
        _radial_backward_kernel[(triton.cdiv(E, 16),)](
            x, s, table, grad_out.contiguous(), grad_x, grad_s, E, C, n_u, n_s,
            1.0 / hu, 1.0 / hs, hu, hs, X_MAX, BLOCK_E=16, BLOCK_C=128,
        )
        return grad_x, grad_s, None
