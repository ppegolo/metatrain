# mypy: disable-error-code="assignment"
"""Edge features in Triton: spherical harmonics and radial coordinates of the kept
edges, with their backward pass to pair vectors and cutoffs.

The edges are the candidate pairs reordered by ``order``; only the first ``count``
of them (a device scalar) are kept, so that buffers can be sized by the number of
candidate pairs without synchronizing with the device.
"""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _spherical_harmonics(x, y, z, LMAX: tl.constexpr):
    """sqrt(4 pi) Y_lm of the unit vector (x, y, z), l <= LMAX <= 4, ordered by l and
    then m = -l..l."""
    s3: tl.constexpr = 1.7320508075688772
    s5: tl.constexpr = 2.23606797749979
    s7: tl.constexpr = 2.6457513110645907
    s15: tl.constexpr = 3.872983346207417
    s105: tl.constexpr = 10.246950765959598
    a: tl.constexpr = 2.091650066335189  # sqrt(35 / 8)
    c: tl.constexpr = 1.620185174601965  # sqrt(21 / 8)
    out = (tl.full(x.shape, 1.0, x.dtype),)
    if LMAX >= 1:
        out = out + (s3 * y, s3 * z, s3 * x)
    if LMAX >= 2:
        out = out + (
            s15 * x * y,
            s15 * y * z,
            0.5 * s5 * (3.0 * z * z - 1.0),
            s15 * x * z,
            0.5 * s15 * (x * x - y * y),
        )
    if LMAX >= 3:
        out = out + (
            a * y * (3.0 * x * x - y * y),
            s105 * x * y * z,
            c * y * (5.0 * z * z - 1.0),
            0.5 * s7 * z * (5.0 * z * z - 3.0),
            c * x * (5.0 * z * z - 1.0),
            0.5 * s105 * z * (x * x - y * y),
            a * x * (x * x - 3.0 * y * y),
        )
    if LMAX >= 4:
        s35: tl.constexpr = 5.916079783099616
        b: tl.constexpr = 6.274950199005566  # 3 / 2 sqrt(35 / 2)
        d: tl.constexpr = 2.3717082451262845  # 3 / 2 sqrt(5 / 2)
        out = out + (
            1.5 * s35 * x * y * (x * x - y * y),
            b * y * z * (3.0 * x * x - y * y),
            1.5 * s5 * x * y * (7.0 * z * z - 1.0),
            d * y * z * (7.0 * z * z - 3.0),
            0.375 * (35.0 * z * z * z * z - 30.0 * z * z + 3.0),
            d * x * z * (7.0 * z * z - 3.0),
            0.75 * s5 * (x * x - y * y) * (7.0 * z * z - 1.0),
            b * x * z * (x * x - 3.0 * y * y),
            0.375 * s35 * (x * x * x * x - 6.0 * x * x * y * y + y * y * y * y),
        )
    return out


@triton.jit
def _spherical_harmonics_grad(x, y, z, g, LMAX: tl.constexpr):
    """sum_lm g_lm grad Y_lm, with the polynomials of ``_spherical_harmonics``
    differentiated in Cartesian coordinates."""
    s3: tl.constexpr = 1.7320508075688772
    s5: tl.constexpr = 2.23606797749979
    s7: tl.constexpr = 2.6457513110645907
    s15: tl.constexpr = 3.872983346207417
    s105: tl.constexpr = 10.246950765959598
    a: tl.constexpr = 2.091650066335189
    c: tl.constexpr = 1.620185174601965
    gx = tl.zeros_like(x)
    gy = tl.zeros_like(x)
    gz = tl.zeros_like(x)
    if LMAX >= 1:
        gy += s3 * g[1]
        gz += s3 * g[2]
        gx += s3 * g[3]
    if LMAX >= 2:
        gx += s15 * (y * g[4] + z * g[7] + x * g[8])
        gy += s15 * (x * g[4] + z * g[5] - y * g[8])
        gz += s15 * (y * g[5] + x * g[7]) + 3.0 * s5 * z * g[6]
    if LMAX >= 3:
        gx += (
            6.0 * a * x * y * g[9]
            + s105 * y * z * g[10]
            + c * (5.0 * z * z - 1.0) * g[13]
            + s105 * x * z * g[14]
            + 3.0 * a * (x * x - y * y) * g[15]
        )
        gy += (
            3.0 * a * (x * x - y * y) * g[9]
            + s105 * x * z * g[10]
            + c * (5.0 * z * z - 1.0) * g[11]
            - s105 * y * z * g[14]
            - 6.0 * a * x * y * g[15]
        )
        gz += (
            s105 * x * y * g[10]
            + 10.0 * c * y * z * g[11]
            + s7 * (7.5 * z * z - 1.5) * g[12]
            + 10.0 * c * x * z * g[13]
            + 0.5 * s105 * (x * x - y * y) * g[14]
        )
    if LMAX >= 4:
        s35: tl.constexpr = 5.916079783099616
        b: tl.constexpr = 6.274950199005566
        d: tl.constexpr = 2.3717082451262845
        gx += (
            1.5 * s35 * y * (3.0 * x * x - y * y) * g[16]
            + 6.0 * b * x * y * z * g[17]
            + 1.5 * s5 * y * (7.0 * z * z - 1.0) * g[18]
            + d * z * (7.0 * z * z - 3.0) * g[21]
            + 1.5 * s5 * x * (7.0 * z * z - 1.0) * g[22]
            + 3.0 * b * z * (x * x - y * y) * g[23]
            + 1.5 * s35 * x * (x * x - 3.0 * y * y) * g[24]
        )
        gy += (
            1.5 * s35 * x * (x * x - 3.0 * y * y) * g[16]
            + 3.0 * b * z * (x * x - y * y) * g[17]
            + 1.5 * s5 * x * (7.0 * z * z - 1.0) * g[18]
            + d * z * (7.0 * z * z - 3.0) * g[19]
            - 1.5 * s5 * y * (7.0 * z * z - 1.0) * g[22]
            - 6.0 * b * x * y * z * g[23]
            - 1.5 * s35 * y * (3.0 * x * x - y * y) * g[24]
        )
        gz += (
            b * y * (3.0 * x * x - y * y) * g[17]
            + 21.0 * s5 * x * y * z * g[18]
            + d * y * (21.0 * z * z - 3.0) * g[19]
            + 7.5 * z * (7.0 * z * z - 3.0) * g[20]
            + d * x * (21.0 * z * z - 3.0) * g[21]
            + 10.5 * s5 * z * (x * x - y * y) * g[22]
            + b * x * (x * x - 3.0 * y * y) * g[23]
        )
    return gx, gy, gz


@triton.jit
def _cutoff(r, cutoff, width):
    """The cutoff function and its derivative with respect to r."""
    scaled = (r - (cutoff - width)) / width
    active = (scaled > 0.0) & (scaled < 1.0)
    angle = 3.141592653589793 * tl.where(active, scaled, 0.5)
    cot = tl.cos(angle) / tl.sin(angle)
    e = tl.exp(-2.0 * tl.abs(cot))
    th = (1.0 - e) / (1.0 + e)
    th = tl.where(cot >= 0.0, th, -th)
    f = tl.where(active, 0.5 * (1.0 + th), tl.where(scaled <= 0.0, 1.0, 0.0))
    sin = tl.sin(angle)
    df = 0.5 * (1.0 - th * th) * (-3.141592653589793 / (sin * sin)) / width
    return f, tl.where(active, df, 0.0)


@triton.jit
def _spline(values_ptr, derivatives_ptr, x, col, NPHI: tl.constexpr, dx, mask):
    """phi(x)[col] and its derivative from the radial basis spline, zero for x >= 10."""
    inside = x < 10.0
    xc = tl.where(inside, x, 5.0)
    k = tl.floor(xc / dx)
    t = (xc - k * dx) / dx
    k = k.to(tl.int32)
    t2 = t * t
    t3 = t2 * t
    p0 = tl.load(values_ptr + k * NPHI + col, mask=mask, other=0.0).to(x.dtype)
    p1 = tl.load(values_ptr + (k + 1) * NPHI + col, mask=mask, other=0.0).to(x.dtype)
    m0 = (
        tl.load(derivatives_ptr + k * NPHI + col, mask=mask, other=0.0).to(x.dtype) * dx
    )
    m1 = (
        tl.load(derivatives_ptr + (k + 1) * NPHI + col, mask=mask, other=0.0).to(
            x.dtype
        )
        * dx
    )
    value = (
        (2.0 * t3 - 3.0 * t2 + 1.0) * p0
        + (t3 - 2.0 * t2 + t) * m0
        + (-2.0 * t3 + 3.0 * t2) * p1
        + (t3 - t2) * m1
    )
    deriv = (
        (6.0 * t2 - 6.0 * t) * p0
        + (3.0 * t2 - 4.0 * t + 1.0) * m0
        + (-6.0 * t2 + 6.0 * t) * p1
        + (3.0 * t2 - 2.0 * t) * m1
    ) / dx
    return tl.where(inside, value, 0.0), tl.where(inside, deriv, 0.0)


@triton.jit
def _edge_geometry(
    e,
    mask,
    order_ptr,
    vectors_ptr,
    cutoffs_ptr,
    centers_ptr,
    neighbors_ptr,
    species_ptr,
    lengthscales_ptr,
    width,
):
    p = tl.load(order_ptr + e, mask=mask, other=0)
    vx = tl.load(vectors_ptr + p * 3, mask=mask, other=1.0)
    vy = tl.load(vectors_ptr + p * 3 + 1, mask=mask, other=0.0)
    vz = tl.load(vectors_ptr + p * 3 + 2, mask=mask, other=0.0)
    pair_cutoff = tl.load(cutoffs_ptr + p, mask=mask, other=1.0)
    sc = tl.load(
        species_ptr + tl.load(centers_ptr + e, mask=mask, other=0), mask=mask, other=0
    )
    sn = tl.load(
        species_ptr + tl.load(neighbors_ptr + e, mask=mask, other=0), mask=mask, other=0
    )
    scale = (
        0.1
        + tl.exp(tl.load(lengthscales_ptr + sc, mask=mask, other=0.0))
        + tl.exp(tl.load(lengthscales_ptr + sn, mask=mask, other=0.0))
    )
    r = tl.sqrt(vx * vx + vy * vy + vz * vz)
    s, ds_dr = _cutoff(r, pair_cutoff, width)
    return p, vx / r, vy / r, vz / r, r, r / scale, scale, s, ds_dr


@triton.jit
def _edge_forward_kernel(
    order_ptr,
    vectors_ptr,
    cutoffs_ptr,
    centers_ptr,
    neighbors_ptr,
    species_ptr,
    lengthscales_ptr,
    count_ptr,
    values_ptr,
    derivatives_ptr,
    dx,
    phi_col_ptr,
    z_min_ptr,
    z_inv_ptr,
    sh_scale_ptr,
    sh_ptr,
    coords_ptr,
    width,
    type_index_ptr,
    n_types,
    r_cut,
    LMAX: tl.constexpr,
    NL: tl.constexpr,
    NPHI: tl.constexpr,
    PAIR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    count = tl.load(count_ptr)
    if tl.program_id(0) * BLOCK >= count:
        return
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = e < count
    p, x, y, z, r, xs, scale, s, ds_dr = _edge_geometry(
        e,
        mask,
        order_ptr,
        vectors_ptr,
        cutoffs_ptr,
        centers_ptr,
        neighbors_ptr,
        species_ptr,
        lengthscales_ptr,
        width,
    )
    sh = _spherical_harmonics(x, y, z, LMAX)
    NSH: tl.constexpr = (LMAX + 1) * (LMAX + 1)
    for i in tl.static_range(NSH):
        tl.store(sh_ptr + e * NSH + i, sh[i] * tl.load(sh_scale_ptr + i), mask=mask)
    if PAIR:
        tc = tl.load(
            type_index_ptr
            + tl.load(
                species_ptr + tl.load(centers_ptr + e, mask=mask, other=0),
                mask=mask,
                other=0,
            ),
            mask=mask,
            other=0,
        )
        tn = tl.load(
            type_index_ptr
            + tl.load(
                species_ptr + tl.load(neighbors_ptr + e, mask=mask, other=0),
                mask=mask,
                other=0,
            ),
            mask=mask,
            other=0,
        )
        tl.store(coords_ptr + e * 2, r / r_cut, mask=mask)
        tl.store(coords_ptr + e * 2 + 1, (tc * n_types + tn).to(r.dtype), mask=mask)
    else:
        NC: tl.constexpr = 2 + NL
        tl.store(coords_ptr + e * NC, xs, mask=mask)
        tl.store(coords_ptr + e * NC + 1, s, mask=mask)
        for l in tl.static_range(NL):  # noqa: E741
            phi, _ = _spline(
                values_ptr,
                derivatives_ptr,
                xs,
                tl.load(phi_col_ptr + l),
                NPHI,
                dx,
                mask,
            )
            t = (phi * s - tl.load(z_min_ptr + l)) * tl.load(z_inv_ptr + l)
            tl.store(coords_ptr + e * NC + 2 + l, t, mask=mask)


@triton.jit
def _edge_backward_kernel(
    order_ptr,
    vectors_ptr,
    cutoffs_ptr,
    centers_ptr,
    neighbors_ptr,
    species_ptr,
    lengthscales_ptr,
    count_ptr,
    values_ptr,
    derivatives_ptr,
    dx,
    phi_col_ptr,
    z_min_ptr,
    z_inv_ptr,
    sh_scale_ptr,
    grad_sh_ptr,
    grad_coords_ptr,
    grad_vectors_ptr,
    grad_cutoffs_ptr,
    width,
    r_cut,
    LMAX: tl.constexpr,
    NL: tl.constexpr,
    NPHI: tl.constexpr,
    PAIR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Each candidate pair is at most one edge, so the gradients are scattered to the
    pairs without conflicts."""
    count = tl.load(count_ptr)
    if tl.program_id(0) * BLOCK >= count:
        return
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = e < count
    p, x, y, z, r, xs, scale, s, ds_dr = _edge_geometry(
        e,
        mask,
        order_ptr,
        vectors_ptr,
        cutoffs_ptr,
        centers_ptr,
        neighbors_ptr,
        species_ptr,
        lengthscales_ptr,
        width,
    )
    if PAIR:
        g_r = tl.load(grad_coords_ptr + e * 2, mask=mask, other=0.0) / r_cut
        g_s = tl.zeros_like(g_r)
    else:
        NC: tl.constexpr = 2 + NL
        g_x = tl.load(grad_coords_ptr + e * NC, mask=mask, other=0.0)
        g_s = tl.load(grad_coords_ptr + e * NC + 1, mask=mask, other=0.0)
        for l in tl.static_range(NL):  # noqa: E741
            phi, dphi = _spline(
                values_ptr,
                derivatives_ptr,
                xs,
                tl.load(phi_col_ptr + l),
                NPHI,
                dx,
                mask,
            )
            g_t = tl.load(
                grad_coords_ptr + e * NC + 2 + l, mask=mask, other=0.0
            ) * tl.load(z_inv_ptr + l)
            g_x += g_t * s * dphi
            g_s += g_t * phi
        g_r = g_x / scale + g_s * ds_dr

    NSH: tl.constexpr = (LMAX + 1) * (LMAX + 1)
    g = ()
    for i in tl.static_range(NSH):
        g = g + (
            tl.load(grad_sh_ptr + e * NSH + i, mask=mask, other=0.0)
            * tl.load(sh_scale_ptr + i),
        )
    gx, gy, gz = _spherical_harmonics_grad(x, y, z, g, LMAX)
    radial = gx * x + gy * y + gz * z
    tl.store(grad_vectors_ptr + p * 3, (gx - radial * x) / r + g_r * x, mask=mask)
    tl.store(grad_vectors_ptr + p * 3 + 1, (gy - radial * y) / r + g_r * y, mask=mask)
    tl.store(grad_vectors_ptr + p * 3 + 2, (gz - radial * z) / r + g_r * z, mask=mask)
    tl.store(grad_cutoffs_ptr + p, -g_s * ds_dr, mask=mask)


BLOCK = 128


class EdgeFeatures(torch.autograd.Function):
    """Spherical harmonics [E, (l_max + 1)^2] and radial coordinates [E, 2 + n_l] (x,
    s, t_0..t_{n_l - 1}) of the edges, the candidate pairs reordered by ``order``, of
    which the first ``segments[-1]`` are kept; the other rows are left unset.

    With ``pair = (type_index, n_types, r_cut)``, for a fixed cutoff, the coordinates
    are instead (r / r_cut, pair of type indices), with ``type_index`` mapping atomic
    types to indices.

    ``spline`` holds the radial basis (values, derivatives, step), ``radial`` the
    spline column, z_min and 1 / (z_max - z_min) of each t_l, and ``sh_scale`` a
    factor per spherical harmonic, applied to the exact ones.
    """

    @staticmethod
    def forward(
        ctx,
        vectors,
        pair_cutoffs,
        order,
        centers,
        neighbors,
        segments,
        species,
        lengthscales,
        spline,
        radial,
        sh_scale,
        l_max: int,
        width: float,
        pair=None,
    ):
        E = len(order)
        values, derivatives, dx = spline
        phi_col, z_min, z_inv = radial
        NL = len(phi_col)
        NSH = (l_max + 1) ** 2
        vectors = vectors.contiguous()
        sh = vectors.new_empty((E, NSH))
        coords = vectors.new_empty((E, 2 if pair is not None else 2 + NL))
        type_index, n_types, r_cut = pair if pair is not None else (phi_col, 0, 1.0)
        count = segments[-1:]
        grid = (triton.cdiv(E, BLOCK),)
        common = (
            order,
            vectors,
            pair_cutoffs,
            centers,
            neighbors,
            species,
            lengthscales,
            count,
            values,
            derivatives,
            dx,
            phi_col,
            z_min,
            z_inv,
            sh_scale,
        )
        _edge_forward_kernel[grid](
            *common,
            sh,
            coords,
            width,
            type_index,
            n_types,
            r_cut,
            LMAX=l_max,
            NL=NL,
            NPHI=values.shape[1],
            PAIR=pair is not None,
            BLOCK=BLOCK,
        )
        ctx.save_for_backward(
            vectors,
            pair_cutoffs,
            order,
            centers,
            neighbors,
            species,
            lengthscales,
            count,
            values,
            derivatives,
            phi_col,
            z_min,
            z_inv,
            sh_scale,
        )
        ctx.l_max, ctx.width, ctx.NL, ctx.dx = l_max, width, NL, dx
        ctx.pair, ctx.r_cut = pair is not None, r_cut
        return sh, coords

    @staticmethod
    def backward(ctx, grad_sh, grad_coords):
        vectors, pair_cutoffs, *common = ctx.saved_tensors
        order, centers, neighbors, species, lengthscales, count, values, derivatives = (
            common[:8]
        )
        phi_col, z_min, z_inv, sh_scale = common[8:]
        E = len(order)
        NSH = (ctx.l_max + 1) ** 2
        grid = (triton.cdiv(E, BLOCK),)
        if grad_sh is None:
            grad_sh = vectors.new_zeros((E, NSH))
        if grad_coords is None:
            grad_coords = vectors.new_zeros((E, 2 if ctx.pair else 2 + ctx.NL))
        grad_vectors = torch.zeros_like(vectors)
        grad_cutoffs = torch.zeros_like(pair_cutoffs)
        _edge_backward_kernel[grid](
            order,
            vectors,
            pair_cutoffs,
            centers,
            neighbors,
            species,
            lengthscales,
            count,
            values,
            derivatives,
            ctx.dx,
            phi_col,
            z_min,
            z_inv,
            sh_scale,
            grad_sh.contiguous(),
            grad_coords.contiguous(),
            grad_vectors,
            grad_cutoffs,
            ctx.width,
            ctx.r_cut,
            LMAX=ctx.l_max,
            NL=ctx.NL,
            NPHI=values.shape[1],
            PAIR=ctx.pair,
            BLOCK=BLOCK,
        )
        return (grad_vectors, grad_cutoffs) + (None,) * 12


def spherical_harmonics_scale(module) -> torch.Tensor:
    """Ratio of the normalizations of ``SphericalHarmonicsNoSphericart`` (stored in
    its buffer ``F``, computed in single precision) to the exact ones, per
    spherical harmonic."""
    F = module.F.double().cpu()
    scale = []
    for l in range(module.l_max + 1):  # noqa: E741
        for m in range(-l, l + 1):
            exact = math.sqrt(
                (2 * l + 1)
                / (2 * math.pi)
                * math.factorial(l - abs(m))
                / math.factorial(l + abs(m))
            )
            scale.append(abs(float(F[l * (l + 1) // 2 + abs(m)])) / exact)
    return torch.tensor(scale, dtype=torch.float64)


@triton.jit
def _neighbor_counts_kernel(
    r_ptr,
    segments_ptr,
    probes_ptr,
    counts_ptr,
    P,
    width,
    PP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """counts[n, p] = sum over the candidate pairs of atom n of cutoff(r, probe_p)"""
    n = tl.program_id(0)
    start = tl.load(segments_ptr + n)
    end = tl.load(segments_ptr + n + 1)
    p = tl.arange(0, PP)
    probes = tl.load(probes_ptr + p, mask=p < P, other=0.0)
    acc = tl.zeros((PP,), dtype=counts_ptr.dtype.element_ty)
    for e0 in range(start, end, BLOCK):
        e = e0 + tl.arange(0, BLOCK)
        r = tl.load(r_ptr + e, mask=e < end, other=1e30)
        w, _ = _cutoff(r[:, None], probes[None, :], width)
        acc += tl.sum(w, axis=0)
    tl.store(counts_ptr + n * P + p, acc, mask=p < P)


@triton.jit
def _neighbor_counts_backward_kernel(
    r_ptr,
    segments_ptr,
    probes_ptr,
    grad_counts_ptr,
    grad_r_ptr,
    P,
    width,
    PP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    start = tl.load(segments_ptr + n)
    end = tl.load(segments_ptr + n + 1)
    p = tl.arange(0, PP)
    probes = tl.load(probes_ptr + p, mask=p < P, other=0.0)
    g = tl.load(grad_counts_ptr + n * P + p, mask=p < P, other=0.0)
    for e0 in range(start, end, BLOCK):
        e = e0 + tl.arange(0, BLOCK)
        r = tl.load(r_ptr + e, mask=e < end, other=1e30)
        _, dw = _cutoff(r[:, None], probes[None, :], width)
        tl.store(grad_r_ptr + e, tl.sum(dw * g[None, :], axis=1), mask=e < end)


class NeighborCounts(torch.autograd.Function):
    """Effective number of neighbors [N, P] of each atom at each probe cutoff, the sum
    of the cutoff function over its candidate pairs, which are
    ``segments[n]:segments[n + 1]``: the candidate pairs must be sorted by center."""

    @staticmethod
    def forward(ctx, r, segments, probes, width: float):
        N, P = len(segments) - 1, len(probes)
        counts = r.new_empty((N, P))
        PP = 1 << (P - 1).bit_length()
        _neighbor_counts_kernel[(N,)](
            r, segments, probes, counts, P, width, PP=PP, BLOCK=32
        )
        ctx.save_for_backward(r, segments, probes)
        ctx.width = width
        return counts

    @staticmethod
    def backward(ctx, grad_counts):
        r, segments, probes = ctx.saved_tensors
        N, P = len(segments) - 1, len(probes)
        grad_r = torch.zeros_like(r)
        PP = 1 << (P - 1).bit_length()
        _neighbor_counts_backward_kernel[(N,)](
            r,
            segments,
            probes,
            grad_counts.contiguous(),
            grad_r,
            P,
            ctx.width,
            PP=PP,
            BLOCK=32,
        )
        return grad_r, None, None, None


@triton.jit
def _pair_vector(
    p,
    mask,
    n_atoms,
    positions_ptr,
    cells_ptr,
    shifts_ptr,
    centers_ptr,
    neighbors_ptr,
    structures_ptr,
):
    """Vector from center to neighbor of candidate pairs p, and whether they are real
    pairs rather than padding (center n_atoms), whose vector is a unit vector."""
    c = tl.load(centers_ptr + p, mask=mask, other=n_atoms)
    valid = mask & (c < n_atoms)
    c = tl.minimum(c, n_atoms - 1)
    n = tl.load(neighbors_ptr + p, mask=valid, other=0)
    s = tl.load(structures_ptr + p, mask=valid, other=0)
    v = ()
    for k in tl.static_range(3):
        vk = tl.load(positions_ptr + n * 3 + k, mask=valid, other=0.0) - tl.load(
            positions_ptr + c * 3 + k, mask=valid, other=0.0
        )
        for a in tl.static_range(3):
            shift = tl.load(shifts_ptr + p * 3 + a, mask=valid, other=0).to(vk.dtype)
            vk += shift * tl.load(cells_ptr + s * 9 + a * 3 + k, mask=valid, other=0.0)
        v = v + (tl.where(valid, vk, 1.0 if k == 0 else 0.0),)
    return v, valid, n, s


@triton.jit
def _pair_geometry_kernel(
    positions_ptr,
    cells_ptr,
    shifts_ptr,
    centers_ptr,
    neighbors_ptr,
    structures_ptr,
    vectors_ptr,
    r_ptr,
    C,
    n_atoms,
    BLOCK: tl.constexpr,
):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = p < C
    v, _, _, _ = _pair_vector(
        p,
        mask,
        n_atoms,
        positions_ptr,
        cells_ptr,
        shifts_ptr,
        centers_ptr,
        neighbors_ptr,
        structures_ptr,
    )
    for k in tl.static_range(3):
        tl.store(vectors_ptr + p * 3 + k, v[k], mask=mask)
    tl.store(r_ptr + p, tl.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), mask=mask)


@triton.jit
def _pair_geometry_backward_kernel(
    positions_ptr,
    cells_ptr,
    shifts_ptr,
    centers_ptr,
    neighbors_ptr,
    structures_ptr,
    segments_ptr,
    grad_vectors_ptr,
    grad_r_ptr,
    grad_positions_ptr,
    grad_cells_ptr,
    n_atoms,
    BLOCK: tl.constexpr,
):
    """One program per atom, over its candidate pairs: the gradient of the center is
    accumulated in registers, those of the neighbors and cells are added atomically."""
    atom = tl.program_id(0)
    start = tl.load(segments_ptr + atom)
    end = tl.load(segments_ptr + atom + 1)
    # all pairs of an atom are in its structure: the gradients of its position and of
    # the cell are accumulated over them
    g_center = _zeros_vec(3, BLOCK, grad_positions_ptr.dtype.element_ty)
    g_cell = _zeros_vec(9, BLOCK, grad_positions_ptr.dtype.element_ty)
    structure = tl.load(structures_ptr + start, mask=start < end, other=0)
    for p0 in range(start, end, BLOCK):
        p = p0 + tl.arange(0, BLOCK)
        mask = p < end
        v, valid, n, s = _pair_vector(
            p,
            mask,
            n_atoms,
            positions_ptr,
            cells_ptr,
            shifts_ptr,
            centers_ptr,
            neighbors_ptr,
            structures_ptr,
        )
        r = tl.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        g_r = tl.load(grad_r_ptr + p, mask=valid, other=0.0) / r
        shift = ()
        for a in tl.static_range(3):
            shift = shift + (
                tl.load(shifts_ptr + p * 3 + a, mask=valid, other=0).to(g_r.dtype),
            )
        new_center = ()
        new_cell = ()
        for k in tl.static_range(3):
            g = (
                tl.load(grad_vectors_ptr + p * 3 + k, mask=valid, other=0.0)
                + g_r * v[k]
            )
            g = tl.where(valid, g, 0.0)
            tl.atomic_add(grad_positions_ptr + n * 3 + k, g, mask=valid)
            new_center = new_center + (g_center[k] + g,)
        for a in tl.static_range(3):
            for k in tl.static_range(3):
                g = (
                    tl.load(grad_vectors_ptr + p * 3 + k, mask=valid, other=0.0)
                    + g_r * v[k]
                )
                new_cell = new_cell + (
                    g_cell[a * 3 + k] + tl.where(valid, shift[a] * g, 0.0),
                )
        g_center = new_center
        g_cell = new_cell
    for k in tl.static_range(3):
        tl.atomic_add(grad_positions_ptr + atom * 3 + k, -tl.sum(g_center[k]))
    if start < end:
        for i in tl.static_range(9):
            tl.atomic_add(grad_cells_ptr + structure * 9 + i, tl.sum(g_cell[i]))


@triton.jit
def _zeros_vec(N: tl.constexpr, BLOCK: tl.constexpr, dtype: tl.constexpr):
    out = ()
    for _ in tl.static_range(N):
        out = out + (tl.zeros((BLOCK,), dtype=dtype),)
    return out


class PairGeometry(torch.autograd.Function):
    """Vectors [C, 3] and distances [C] of the candidate pairs, sorted by center, with
    ``segments`` the start of each atom's pairs; pairs with center ``len(positions)``
    are padding, with a unit vector."""

    @staticmethod
    def forward(
        ctx, positions, cells, shifts, centers, neighbors, structures, segments
    ):
        C, N = len(centers), len(positions)
        positions, cells = positions.contiguous(), cells.contiguous()
        shifts, centers = shifts.contiguous(), centers.contiguous()
        neighbors, structures = neighbors.contiguous(), structures.contiguous()
        vectors = positions.new_empty((C, 3))
        r = positions.new_empty((C,))
        _pair_geometry_kernel[(triton.cdiv(C, 256),)](
            positions,
            cells,
            shifts,
            centers,
            neighbors,
            structures,
            vectors,
            r,
            C,
            N,
            BLOCK=256,
        )
        ctx.save_for_backward(
            positions, cells, shifts, centers, neighbors, structures, segments
        )
        return vectors, r

    @staticmethod
    def backward(ctx, grad_vectors, grad_r):
        positions, cells, shifts, centers, neighbors, structures, segments = (
            ctx.saved_tensors
        )
        N = len(positions)
        if grad_vectors is None:
            grad_vectors = positions.new_zeros((len(centers), 3))
        if grad_r is None:
            grad_r = positions.new_zeros((len(centers),))
        grad_positions = torch.zeros_like(positions)
        grad_cells = torch.zeros_like(cells)
        _pair_geometry_backward_kernel[(N,)](
            positions,
            cells,
            shifts,
            centers,
            neighbors,
            structures,
            segments,
            grad_vectors.contiguous(),
            grad_r.contiguous(),
            grad_positions,
            grad_cells,
            N,
            BLOCK=64,
        )
        return grad_positions, grad_cells, None, None, None, None, None
