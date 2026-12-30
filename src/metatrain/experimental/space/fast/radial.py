import copy
import math
from typing import List, Tuple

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


def _mlp(sequential, h):
    # SiLU written out, since nested forward-mode AD does not support F.silu
    for layer in sequential:
        if isinstance(layer, torch.nn.SiLU):
            h = h * torch.sigmoid(h)
        else:
            h = layer(h)
    return h


def _radial_function(base_model):
    """g(x, s) = concatenation over layers and l of MLP_l(phi_l(x) * s), or of
    MLP_l(phi_l(x)) * s with the cutoff on the MLP outputs."""
    from ..modules.precomputations import gaussian_basis

    spliner = base_model.precomputer.spliner
    n_max_l = base_model.precomputer.n_max_l
    gaussians = base_model.precomputer.gaussians
    after = base_model.precomputer.cutoff_after_mlp
    mlps = radial_mlps(base_model)

    def g(x, s):
        phi = torch.where(
            (x < X_MAX).unsqueeze(1), spliner.compute(x.clamp(max=X_MAX - 1e-9)), 0.0
        )
        extra = gaussian_basis(x, gaussians)
        if not after:
            phi = phi * s.unsqueeze(1)
            extra = extra * s.unsqueeze(1)
        phi_l = [torch.cat([p, extra], dim=1) for p in torch.split(phi, n_max_l, dim=1)]
        out = torch.cat(
            [
                _mlp(mlp.radial_mlps[str(l)], phi_l[l])
                for mlp in mlps
                for l in range(len(n_max_l))  # noqa: E741
            ],
            dim=1,
        )
        return out * s.unsqueeze(1) if after else out

    return g


X_MAX = 10.0


def spline_intervals(base_model) -> int:
    """Number of intervals of the basis spline, uniform on [0, X_MAX], continued up to
    ``table_x_max``: a table grid uniform in x with a multiple of this number of
    intervals has the knots of the spline as nodes, so that the tabulated functions
    are smooth within each cell."""
    pc = base_model.precomputer
    positions = pc.spliner.spline_positions
    assert abs(float(positions[-1]) - X_MAX) < 1e-9 and float(positions[0]) == 0.0
    n = len(positions) - 1
    if not pc.gaussians:
        return n
    # the Gaussians do not vanish at X_MAX: cover the largest x within the cutoff
    x = pc.r_cut / (0.1 + 2.0 * torch.exp(pc.lengthscales).min().item())
    return max(n, math.ceil(x * n / X_MAX))


def table_x_max(base_model) -> float:
    """Upper end of the radial tables in x, at the last of ``spline_intervals``."""
    n = len(base_model.precomputer.spliner.spline_positions) - 1
    return X_MAX * spline_intervals(base_model) / n


@torch.no_grad()
def build_radial_table(base_model, n_u: int, n_s: int):
    """Tabulate g and its derivatives on a uniform (x, s) grid, in float64.

    :return: table of shape [n_u, n_s, 4, C] holding (g, dg/dx, dg/ds, d2g/dxds)
    """
    base_model = copy.deepcopy(base_model).to(torch.float64)
    device = base_model.precomputer.lengthscales.device
    g = _radial_function(base_model)
    xs = torch.linspace(
        0.0, table_x_max(base_model), n_u, dtype=torch.float64, device=device
    )
    ss = torch.linspace(0.0, 1.0, n_s, dtype=torch.float64, device=device)

    def g_dx(x, s):
        return jvp(g, (x, s), (torch.ones_like(x), torch.zeros_like(s)))

    rows = []
    for chunk in torch.split(xs, max(1, 8192 // n_s)):
        x, s = torch.meshgrid(chunk, ss, indexing="ij")
        x, s = x.reshape(-1).contiguous(), s.reshape(-1).contiguous()
        (f, fx), (fs, fxs) = jvp(
            g_dx, (x, s), (torch.zeros_like(x), torch.ones_like(s))
        )
        rows.append(
            torch.stack([f, fx, fs, fxs], dim=1).reshape(len(chunk), n_s, 4, -1)
        )
    return torch.cat(rows)


def z_ranges(base_model, n_samples: int = 100001) -> List[Tuple[float, float]]:
    """Range of z = phi_l(x) s over x in [0, X_MAX) and s in [0, 1], for each l whose
    radial MLP has a single input (a single basis function and no Gaussians); (0, 0)
    for the others."""
    pc = base_model.precomputer
    x = torch.linspace(0.0, X_MAX, n_samples, dtype=torch.float64)[:-1]
    spliner = copy.deepcopy(pc.spliner).to(torch.float64)
    phi = torch.split(spliner.compute(x.to(pc.lengthscales.device)), pc.n_max_l, dim=1)
    ranges = []
    for n, phi_l in zip(pc.n_max_l, phi, strict=True):
        if n != 1 or pc.gaussians:
            ranges.append((0.0, 0.0))
            continue
        lo, hi = min(0.0, phi_l.min().item()), max(0.0, phi_l.max().item())
        margin = 1e-3 * (hi - lo)
        ranges.append((lo - margin, hi + margin))
    return ranges


@torch.no_grad()
def build_radial_table_1d(base_model, n_z: int):
    """Tabulate the radial MLPs that have a single input, z = phi_l(x) s, and their
    derivative, on a uniform grid in t = (z - z_min_l) / (z_max_l - z_min_l), in
    float64.

    :return: table of shape [n_z, 2, C] holding (g, dg/dt), with the channels of these
        l over all layers, in order
    """
    ranges = z_ranges(base_model)
    base_model = copy.deepcopy(base_model).to(torch.float64)
    device = base_model.precomputer.lengthscales.device
    t = torch.linspace(0.0, 1.0, n_z, dtype=torch.float64, device=device).unsqueeze(1)
    columns = []
    for mlp in radial_mlps(base_model):
        for l, n in enumerate(base_model.precomputer.n_max_l):  # noqa: E741
            if n != 1 or base_model.precomputer.gaussians:
                continue
            lo, hi = ranges[l]

            def g(t, mlp=mlp, l=l, lo=lo, hi=hi):  # noqa: E741
                return _mlp(mlp.radial_mlps[str(l)], lo + (hi - lo) * t)

            f, ft = jvp(g, (t,), (torch.ones_like(t),))
            columns.append(torch.stack([f, ft], dim=1))
    return torch.cat(columns, dim=2)


@torch.no_grad()
def build_pair_radial_table(
    base_model,
    n_r: int,
    atomic_types: List[int],
    dtype: torch.dtype,
    low: torch.dtype,
    r_cut: float,
):
    """For a fixed cutoff ``r_cut``, where x and s depend only on the distance r and
    the atomic types of the pair, tabulate g and its derivative on a uniform grid in
    t = r / r_cut over [0, 1], for each ordered pair of ``atomic_types``, in float64,
    and return their cubic coefficients (``cubic_coefficients``), (c0, c1) in
    ``dtype`` and (c2, c3) in ``low``.

    :return: (c0, c1) and (c2, c3), each [S * S, n_r - 1, 2, C], with the pair (a, b)
        of indices in ``atomic_types`` at a * S + b
    """
    from .model import _cutoff

    base_model = copy.deepcopy(base_model).to(torch.float64)
    pc = base_model.precomputer
    device = pc.lengthscales.device
    g = _radial_function(base_model)
    x_max = table_x_max(base_model)
    r = torch.linspace(0.0, r_cut, n_r, dtype=torch.float64, device=device)
    c01, c23 = [], []
    for a in atomic_types:
        for b in atomic_types:
            scale = 0.1 + torch.exp(pc.lengthscales[a]) + torch.exp(pc.lengthscales[b])

            def h(r, scale=scale):
                x = r / scale
                value = g(x, _cutoff(r, r_cut, pc.cutoff_width))
                return torch.where((x < x_max).unsqueeze(1), value, 0.0)

            f, f_t = jvp(h, (r,), (torch.full_like(r, r_cut),))
            t01, t23 = cubic_coefficients(torch.stack([f, f_t], dim=1))
            c01.append(t01.to(dtype))
            c23.append(t23.to(low))
    return torch.stack(c01), torch.stack(c23)


def factor_density_tables(c01, c23, offsets, neighbor_weights, out_weights, tolerance):
    """Low-rank form, over the channels, of the densities of the invariant layer after
    their linear layers: with the pair tables ``c01``, ``c23`` of
    ``build_pair_radial_table``, the density of order l is the sum over the neighbors
    of Y R_l[pair] W_l[neighbor type], and its features are this times D_l. The
    functions H_l[pair] = (R_l[pair] W_l[neighbor type]) D_l are projected on their
    leading right singular vectors V_l, as many (in multiples of 32) as singular values
    exceed ``tolerance`` times the largest one, so that the features are
    (sum over the neighbors of Y H_l[pair] V_l^T) V_l.

    :param offsets: column of the channels of each order l in the tables
    :param neighbor_weights: W_l [S, K_l] of each atomic type
    :param out_weights: D_l [K_l, K_out]
    :return: the tables of the H_l V_l^T, as ``c01`` and ``c23``, the column of each
        order in them, and the V_l [Q_l, K_out]
    """
    n_types = neighbor_weights[0].shape[0]
    coefficients = torch.cat([c01, c23], dim=2)
    neighbor = torch.arange(len(c01), device=c01.device) % n_types
    tables, projections, columns = [], [], [0]
    for offset, W, D in zip(offsets, neighbor_weights, out_weights, strict=True):
        H = coefficients[..., offset : offset + W.shape[1]] * W[neighbor][:, None, None]
        H = H @ D
        value, slope = H[:, :, 0].flatten(0, 1), H[:, :, 1].flatten(0, 1)
        _, S, Vh = torch.linalg.svd(
            torch.cat([value / value.norm(), slope / slope.norm()]), full_matrices=False
        )
        rank = int((S > tolerance * S[0]).sum())
        V = Vh[: min(len(Vh), 32 * math.ceil(rank / 32))]
        tables.append(H @ V.T)
        projections.append(V)
        columns.append(columns[-1] + len(V))
    table = torch.cat(tables, dim=-1)
    return table[:, :, :2], table[:, :, 2:], columns[:-1], projections


def cubic_coefficients(table):
    """Per-interval cubic coefficients of a 1D Hermite table [..., n, 2, C] of
    (g, dg/dt) on a uniform grid in t over [0, 1]: g = c0 + c1 w + c2 w^2 + c3 w^3 in
    interval k, with w = (n - 1) t - k.

    :return: (c0, c1) and (c2, c3), each [..., n - 1, 2, C]
    """
    n = table.shape[-3]
    g, m = table[..., 0, :], table[..., 1, :] / (n - 1)
    g0, g1, m0, m1 = g[..., :-1, :], g[..., 1:, :], m[..., :-1, :], m[..., 1:, :]
    c2 = 3 * (g1 - g0) - 2 * m0 - m1
    c3 = 2 * (g0 - g1) + m0 + m1
    return torch.stack([g0, m0], dim=-2), torch.stack([c2, c3], dim=-2)


def _hermite(t):
    t2 = t * t
    t3 = t2 * t
    return (
        2 * t3 - 3 * t2 + 1,
        t3 - 2 * t2 + t,
        -2 * t3 + 3 * t2,
        t3 - t2,
    )


def evaluate_radial_table_reference(table, x, s, x_max: float = X_MAX):
    """Pure PyTorch bicubic Hermite evaluation (memory hungry, for testing)."""
    n_x, n_s = table.shape[0], table.shape[1]
    hx = x_max / (n_x - 1)
    hs = 1.0 / (n_s - 1)
    u_grid = x / hx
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
    return torch.where((x < x_max).unsqueeze(1), out, 0.0)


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
    """(g, dg/dx, dg/ds, d2g/dxds) at one table node, from a [channels, 4] tile."""
    T = tl.load(ptr, mask=mask, other=0.0)
    even, odd = tl.split(tl.reshape(T, (T.shape[0], 2, 2)))
    f, fs = tl.split(even)
    fu, fus = tl.split(odd)
    return f, fu, fs, fus


@triton.jit
def _table_row(
    T_ptr,
    x,
    s,
    col,
    c_mask,
    n_u,
    n_s,
    stride_u,
    stride_s,
    x_max,
    STRIDE_C: tl.constexpr,
    STRIDE_Q: tl.constexpr,
    GRADS: tl.constexpr,
):
    """g(x, s)[col] for one edge, and with GRADS also dg/dx and dg/ds.

    Each node of the table is read as a [channels, 4] tile, a single vector load per
    channel when the table is stored channel-major (STRIDE_Q == 1)."""
    inv_hu = (n_u - 1.0) / x_max
    inv_hs = n_s - 1.0
    hu = 1.0 / inv_hu
    hs = 1.0 / inv_hs
    u = x * inv_hu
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
        T_ptr
        + iu.to(tl.int32) * stride_u
        + iv.to(tl.int32) * stride_s
        + col[:, None] * STRIDE_C
        + q[None, :] * STRIDE_Q
    )
    mask = (c_mask & (x < x_max))[:, None]
    if GRADS:
        dpu0, dmu0, dpu1, dmu1 = _hermite_derivative_weights(t)
        dmu0, dmu1 = dmu0 * hu, dmu1 * hu
    if s >= 1.0:
        # on the s = 1 edge of the table, the bicubic reduces to a cubic in u of the
        # two nodes there
        edge = T_ptr + iu.to(tl.int32) * stride_u + (n_s - 1) * stride_s
        if GRADS:
            q = tl.arange(0, 4)
            edge = edge + col[:, None] * STRIDE_C + q[None, :] * STRIDE_Q
            f0, fu0, fv0, fuv0 = _load_node(edge, mask)
            f1, fu1, fv1, fuv1 = _load_node(edge + stride_u, mask)
            value = pu0 * f0 + mu0 * fu0 + pu1 * f1 + mu1 * fu1
            d_dx = (dpu0 * f0 + dmu0 * fu0 + dpu1 * f1 + dmu1 * fu1) * inv_hu
            d_ds = pu0 * fv0 + mu0 * fuv0 + pu1 * fv1 + mu1 * fuv1
        else:
            q2 = tl.arange(0, 2)
            edge = edge + col[:, None] * STRIDE_C + q2[None, :] * STRIDE_Q
            f0, fu0 = tl.split(tl.load(edge, mask=mask, other=0.0))
            f1, fu1 = tl.split(tl.load(edge + stride_u, mask=mask, other=0.0))
            value = pu0 * f0 + mu0 * fu0 + pu1 * f1 + mu1 * fu1
            d_dx = value
            d_ds = value
    else:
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
        d_dx = value
        d_ds = value
        if GRADS:
            dpv0, dmv0, dpv1, dmv1 = _hermite_derivative_weights(w)
            dmv0, dmv1 = dmv0 * hs, dmv1 * hs
            da0 = dpu0 * f00 + dmu0 * fu00 + dpu1 * f10 + dmu1 * fu10
            db0 = dpu0 * fv00 + dmu0 * fuv00 + dpu1 * fv10 + dmu1 * fuv10
            da1 = dpu0 * f01 + dmu0 * fu01 + dpu1 * f11 + dmu1 * fu11
            db1 = dpu0 * fv01 + dmu0 * fuv01 + dpu1 * fv11 + dmu1 * fuv11
            d_dx = (pv0 * da0 + mv0 * db0 + pv1 * da1 + mv1 * db1) * inv_hu
            d_ds = (dpv0 * a0 + dmv0 * b0 + dpv1 * a1 + dmv1 * b1) * inv_hs
    return value, d_dx, d_ds


@triton.jit
def _table_1d_row(
    T_ptr,
    t,
    col,
    c_mask,
    n_z,
    stride_z,
    STRIDE_C: tl.constexpr,
    STRIDE_Q: tl.constexpr,
    GRADS: tl.constexpr,
):
    """g(t)[col] for one edge, and with GRADS also dg/dt, from the cubic coefficients
    (c0, c1, c2, c3) of the n_z - 1 intervals, a [n_z - 1, 4, C] table."""
    inv_h = n_z - 1.0
    v = t * inv_h
    iz = tl.minimum(tl.maximum(tl.floor(v), 0.0), n_z - 2.0)
    w = v - iz
    q = tl.arange(0, 4)
    ptr = (
        T_ptr
        + iz.to(tl.int32) * stride_z
        + col[:, None] * STRIDE_C
        + q[None, :] * STRIDE_Q
    )
    c = tl.load(ptr, mask=c_mask[:, None], other=0.0)
    c02, c13 = tl.split(tl.reshape(c, (c.shape[0], 2, 2)))
    c0, c2 = tl.split(c02)
    c1, c3 = tl.split(c13)
    value = c0 + w * (c1 + w * (c2 + w * c3))
    if GRADS:
        return value, (c1 + w * (2.0 * c2 + 3.0 * w * c3)) * inv_h
    return value, value


@triton.jit
def _table_cubic_row(
    T01_ptr,
    T23_ptr,
    t,
    col,
    c_mask,
    n_z,
    stride_z,
    STRIDE_C: tl.constexpr,
    STRIDE_Q: tl.constexpr,
    GRADS: tl.constexpr,
):
    """g(t)[col] for one edge, and with GRADS also dg/dt, from the cubic coefficients
    of ``cubic_coefficients``, (c0, c1) at T01 and (c2, c3) at T23, possibly in lower
    precision, both laid out as [n_z - 1, 2, C]."""
    inv_h = n_z - 1.0
    v = t * inv_h
    iz = tl.minimum(tl.maximum(tl.floor(v), 0.0), n_z - 2.0)
    w = v - iz
    offset = iz.to(tl.int32) * stride_z + col * STRIDE_C
    c0 = tl.load(T01_ptr + offset, mask=c_mask, other=0.0)
    c1 = tl.load(T01_ptr + offset + STRIDE_Q, mask=c_mask, other=0.0)
    c2 = tl.load(T23_ptr + offset, mask=c_mask, other=0.0).to(c0.dtype)
    c3 = tl.load(T23_ptr + offset + STRIDE_Q, mask=c_mask, other=0.0).to(c0.dtype)
    value = c0 + w * (c1 + w * (c2 + w * c3))
    if GRADS:
        return value, (c1 + w * (2.0 * c2 + 3.0 * w * c3)) * inv_h
    return value, value
