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
    """sqrt(4 pi) Y_lm of the unit vector (x, y, z), l <= LMAX <= 3, ordered by l and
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
            s15 * x * y, s15 * y * z, 0.5 * s5 * (3.0 * z * z - 1.0), s15 * x * z,
            0.5 * s15 * (x * x - y * y),
        )
    if LMAX >= 3:
        out = out + (
            a * y * (3.0 * x * x - y * y), s105 * x * y * z, c * y * (5.0 * z * z - 1.0),
            0.5 * s7 * z * (5.0 * z * z - 3.0), c * x * (5.0 * z * z - 1.0),
            0.5 * s105 * z * (x * x - y * y), a * x * (x * x - 3.0 * y * y),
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
            6.0 * a * x * y * g[9] + s105 * y * z * g[10] + c * (5.0 * z * z - 1.0) * g[13]
            + s105 * x * z * g[14] + 3.0 * a * (x * x - y * y) * g[15]
        )
        gy += (
            3.0 * a * (x * x - y * y) * g[9] + s105 * x * z * g[10]
            + c * (5.0 * z * z - 1.0) * g[11] - s105 * y * z * g[14] - 6.0 * a * x * y * g[15]
        )
        gz += (
            s105 * x * y * g[10] + 10.0 * c * y * z * g[11]
            + s7 * (7.5 * z * z - 1.5) * g[12] + 10.0 * c * x * z * g[13]
            + 0.5 * s105 * (x * x - y * y) * g[14]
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
    m0 = tl.load(derivatives_ptr + k * NPHI + col, mask=mask, other=0.0).to(x.dtype) * dx
    m1 = tl.load(derivatives_ptr + (k + 1) * NPHI + col, mask=mask, other=0.0).to(x.dtype) * dx
    value = (2.0 * t3 - 3.0 * t2 + 1.0) * p0 + (t3 - 2.0 * t2 + t) * m0 + (-2.0 * t3 + 3.0 * t2) * p1 + (t3 - t2) * m1
    deriv = ((6.0 * t2 - 6.0 * t) * p0 + (3.0 * t2 - 4.0 * t + 1.0) * m0 + (-6.0 * t2 + 6.0 * t) * p1 + (3.0 * t2 - 2.0 * t) * m1) / dx
    return tl.where(inside, value, 0.0), tl.where(inside, deriv, 0.0)


@triton.jit
def _edge_geometry(
    e, mask, order_ptr, vectors_ptr, cutoffs_ptr, centers_ptr, neighbors_ptr,
    species_ptr, lengthscales_ptr, width,
):
    p = tl.load(order_ptr + e, mask=mask, other=0)
    vx = tl.load(vectors_ptr + p * 3, mask=mask, other=1.0)
    vy = tl.load(vectors_ptr + p * 3 + 1, mask=mask, other=0.0)
    vz = tl.load(vectors_ptr + p * 3 + 2, mask=mask, other=0.0)
    pair_cutoff = tl.load(cutoffs_ptr + p, mask=mask, other=1.0)
    sc = tl.load(species_ptr + tl.load(centers_ptr + e, mask=mask, other=0), mask=mask, other=0)
    sn = tl.load(species_ptr + tl.load(neighbors_ptr + e, mask=mask, other=0), mask=mask, other=0)
    scale = (
        0.1 + tl.exp(tl.load(lengthscales_ptr + sc, mask=mask, other=0.0))
        + tl.exp(tl.load(lengthscales_ptr + sn, mask=mask, other=0.0))
    )
    r = tl.sqrt(vx * vx + vy * vy + vz * vz)
    s, ds_dr = _cutoff(r, pair_cutoff, width)
    return p, vx / r, vy / r, vz / r, r, r / scale, scale, s, ds_dr


@triton.jit
def _edge_forward_kernel(
    order_ptr, vectors_ptr, cutoffs_ptr, centers_ptr, neighbors_ptr, species_ptr,
    lengthscales_ptr, count_ptr, values_ptr, derivatives_ptr, dx, phi_col_ptr,
    z_min_ptr, z_inv_ptr, sh_scale_ptr, sh_ptr, coords_ptr, width,
    LMAX: tl.constexpr, NL: tl.constexpr, NPHI: tl.constexpr, BLOCK: tl.constexpr,
):
    count = tl.load(count_ptr)
    if tl.program_id(0) * BLOCK >= count:
        return
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = e < count
    p, x, y, z, r, xs, scale, s, ds_dr = _edge_geometry(
        e, mask, order_ptr, vectors_ptr, cutoffs_ptr, centers_ptr, neighbors_ptr,
        species_ptr, lengthscales_ptr, width,
    )
    sh = _spherical_harmonics(x, y, z, LMAX)
    NSH: tl.constexpr = (LMAX + 1) * (LMAX + 1)
    for i in tl.static_range(NSH):
        tl.store(sh_ptr + e * NSH + i, sh[i] * tl.load(sh_scale_ptr + i), mask=mask)
    NC: tl.constexpr = 2 + NL
    tl.store(coords_ptr + e * NC, xs, mask=mask)
    tl.store(coords_ptr + e * NC + 1, s, mask=mask)
    for l in tl.static_range(NL):
        phi, _ = _spline(values_ptr, derivatives_ptr, xs, tl.load(phi_col_ptr + l), NPHI, dx, mask)
        t = (phi * s - tl.load(z_min_ptr + l)) * tl.load(z_inv_ptr + l)
        tl.store(coords_ptr + e * NC + 2 + l, t, mask=mask)


@triton.jit
def _edge_backward_kernel(
    order_ptr, vectors_ptr, cutoffs_ptr, centers_ptr, neighbors_ptr, species_ptr,
    lengthscales_ptr, count_ptr, values_ptr, derivatives_ptr, dx, phi_col_ptr,
    z_min_ptr, z_inv_ptr, sh_scale_ptr, grad_sh_ptr, grad_coords_ptr, grad_vectors_ptr,
    grad_cutoffs_ptr, width,
    LMAX: tl.constexpr, NL: tl.constexpr, NPHI: tl.constexpr, BLOCK: tl.constexpr,
):
    """Each candidate pair is at most one edge, so the gradients are scattered to the
    pairs without conflicts."""
    count = tl.load(count_ptr)
    if tl.program_id(0) * BLOCK >= count:
        return
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = e < count
    p, x, y, z, r, xs, scale, s, ds_dr = _edge_geometry(
        e, mask, order_ptr, vectors_ptr, cutoffs_ptr, centers_ptr, neighbors_ptr,
        species_ptr, lengthscales_ptr, width,
    )
    NC: tl.constexpr = 2 + NL
    g_x = tl.load(grad_coords_ptr + e * NC, mask=mask, other=0.0)
    g_s = tl.load(grad_coords_ptr + e * NC + 1, mask=mask, other=0.0)
    for l in tl.static_range(NL):
        phi, dphi = _spline(values_ptr, derivatives_ptr, xs, tl.load(phi_col_ptr + l), NPHI, dx, mask)
        g_t = tl.load(grad_coords_ptr + e * NC + 2 + l, mask=mask, other=0.0) * tl.load(z_inv_ptr + l)
        g_x += g_t * s * dphi
        g_s += g_t * phi
    g_r = g_x / scale + g_s * ds_dr

    NSH: tl.constexpr = (LMAX + 1) * (LMAX + 1)
    g = ()
    for i in tl.static_range(NSH):
        g = g + (tl.load(grad_sh_ptr + e * NSH + i, mask=mask, other=0.0) * tl.load(sh_scale_ptr + i),)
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

    ``spline`` holds the radial basis (values, derivatives, step), ``radial`` the
    spline column, z_min and 1 / (z_max - z_min) of each t_l, and ``sh_scale`` a
    factor per spherical harmonic, applied to the exact ones.
    """

    @staticmethod
    def forward(ctx, vectors, pair_cutoffs, order, centers, neighbors, segments, species,
                lengthscales, spline, radial, sh_scale, l_max: int, width: float):
        E = len(order)
        values, derivatives, dx = spline
        phi_col, z_min, z_inv = radial
        NL = len(phi_col)
        NSH = (l_max + 1) ** 2
        vectors = vectors.contiguous()
        sh = vectors.new_empty((E, NSH))
        coords = vectors.new_empty((E, 2 + NL))
        count = segments[-1:]
        grid = (triton.cdiv(E, BLOCK),)
        common = (
            order, vectors, pair_cutoffs, centers, neighbors, species, lengthscales,
            count, values, derivatives, dx, phi_col, z_min, z_inv, sh_scale,
        )
        _edge_forward_kernel[grid](
            *common, sh, coords, width, LMAX=l_max, NL=NL, NPHI=values.shape[1], BLOCK=BLOCK,
        )
        ctx.save_for_backward(
            vectors, pair_cutoffs, order, centers, neighbors, species, lengthscales,
            count, values, derivatives, phi_col, z_min, z_inv, sh_scale,
        )
        ctx.l_max, ctx.width, ctx.NL, ctx.dx = l_max, width, NL, dx
        return sh, coords

    @staticmethod
    def backward(ctx, grad_sh, grad_coords):
        vectors, pair_cutoffs, *common = ctx.saved_tensors
        order, centers, neighbors, species, lengthscales, count, values, derivatives = common[:8]
        phi_col, z_min, z_inv, sh_scale = common[8:]
        E = len(order)
        NSH = (ctx.l_max + 1) ** 2
        grid = (triton.cdiv(E, BLOCK),)
        if grad_sh is None:
            grad_sh = vectors.new_zeros((E, NSH))
        if grad_coords is None:
            grad_coords = vectors.new_zeros((E, 2 + ctx.NL))
        grad_vectors = torch.zeros_like(vectors)
        grad_cutoffs = torch.zeros_like(pair_cutoffs)
        _edge_backward_kernel[grid](
            order, vectors, pair_cutoffs, centers, neighbors, species, lengthscales,
            count, values, derivatives, ctx.dx, phi_col, z_min, z_inv, sh_scale,
            grad_sh.contiguous(),
            grad_coords.contiguous(), grad_vectors, grad_cutoffs, ctx.width,
            LMAX=ctx.l_max, NL=ctx.NL, NPHI=values.shape[1], BLOCK=BLOCK,
        )
        return (grad_vectors, grad_cutoffs) + (None,) * 11


def spherical_harmonics_scale(module) -> torch.Tensor:
    """Ratio of the normalizations of ``SphericalHarmonicsNoSphericart`` (stored in
    its buffer ``F``, computed in single precision) to the exact ones, per
    spherical harmonic."""
    F = module.F.double().cpu()
    scale = []
    for l in range(module.l_max + 1):  # noqa: E741
        for m in range(-l, l + 1):
            exact = math.sqrt(
                (2 * l + 1) / (2 * math.pi)
                * math.factorial(l - abs(m)) / math.factorial(l + abs(m))
            )
            scale.append(abs(float(F[l * (l + 1) // 2 + abs(m)])) / exact)
    return torch.tensor(scale, dtype=torch.float64)
