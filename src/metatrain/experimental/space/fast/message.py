"""Fused message-passing kernels: gather -> tensor product -> segmented sum.

The radial functions are interpolated inside the kernels, so no [edges, channels]
tensor is stored. An order l whose radial MLP has a single input, z = phi_l(x) s, reads
a 1D table in t_l (z normalized to [0, 1]); the others read a 2D table in (x, s). The
per-edge coordinates are packed as ``coords[e] = (x, s, t_0, ..., t_lmax)``.

Edges are sorted by center, so that ``segments[n]:segments[n + 1]`` are the edges of
atom ``n`` and each output row is written by exactly one program, without atomics.
"""

from typing import List

import torch
import triton
import triton.language as tl

from .radial import X_MAX, _table_1d_row, _table_cubic_row, _table_row


class EdgeIndex:
    """Segment pointers for a center-sorted edge list.

    The list must be a full neighbor list (each edge i -> j has its reverse j -> i):
    the backward pass runs over the reverse edges, in the same center-sorted order as
    the forward pass.
    """

    def __init__(self, centers: torch.Tensor, neighbors: torch.Tensor, n_atoms: int):
        self.centers = centers.to(torch.int32).contiguous()
        self.neighbors = neighbors.to(torch.int32).contiguous()
        self.n_atoms = n_atoms
        self.segments = _segments(centers, n_atoms)

    @classmethod
    def from_segments(cls, centers, neighbors, segments, n_atoms: int) -> "EdgeIndex":
        index = cls.__new__(cls)
        index.centers, index.neighbors = centers, neighbors
        index.segments, index.n_atoms = segments, n_atoms
        return index


def _segments(index: torch.Tensor, n: int) -> torch.Tensor:
    """Start of each atom's edges in the sorted ``index``; searchsorted, unlike
    bincount, does not synchronize with the device."""
    atoms = torch.arange(n + 1, device=index.device, dtype=index.dtype)
    return torch.searchsorted(index, atoms).to(torch.int32)


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _r_offsets(offsets: List[int]) -> List[int]:
    return offsets + [0] * (4 - len(offsets))


class RadialTables:
    """The radial tables of one layer: ``table_2d`` [n_u, n_s, 4, C2] in (x, s) and
    ``table_1d`` [n_z - 1, 4, C1], the cubic coefficients of its intervals in t; bit l
    of ``one_d`` selects the 1D table for order l. Either table may be stored
    channel-major.

    With ``pair``, for a fixed cutoff, the radial functions of all orders are cubics in
    t = r / r_cut on n_r - 1 intervals for each pair of atomic types, the edge
    coordinates being (t, pair index): ``table_1d`` holds their coefficients (c0, c1) and
    ``table_2d`` (c2, c3), possibly in lower precision, both as [P, n_r - 1, 2, C]."""

    def __init__(
        self, table_2d: torch.Tensor, table_1d: torch.Tensor, one_d: int, pair: bool = False
    ):
        self.table_2d = table_2d
        self.table_1d = table_1d
        self.one_d = one_d
        self.pair = pair

    def args(self):
        t2, t1 = self.table_2d, self.table_1d
        if self.pair:
            t1_args = (t1, t1.shape[1] + 1, t1.stride(1), t1.stride(0))
            S1C, S1Q = t1.stride(3), t1.stride(2)
        else:
            t1_args = (t1, t1.shape[0] + 1, t1.stride(0), 0)
            S1C, S1Q = t1.stride(2), t1.stride(1)
        args = (t2, t2.shape[0], t2.shape[1], t2.stride(0), t2.stride(1), X_MAX, *t1_args)
        kwargs = {
            "S2C": t2.stride(3), "S2Q": t2.stride(2), "S1C": S1C, "S1Q": S1Q,
            "ONE_D": self.one_d, "PAIR": self.pair,
        }
        return args, kwargs


class GroupSpec:
    """One feature group of the compact basis: ``d x d`` matrices with ``K`` channels,
    built from orders ``l = 0..L-1``; ``r_offsets[l]`` is the column of its channels
    in the radial table of order l and ``padded_l`` selects the angular factor."""

    def __init__(self, d: int, L: int, K: int, r_offsets: List[int], padded_l: int):
        self.d = d
        self.L = L
        self.K = K
        self.r_offsets = r_offsets
        self.padded_l = padded_l


@triton.jit
def _r_offset(l: tl.constexpr, r_off0, r_off1, r_off2, r_off3):
    if l == 0:
        return r_off0
    elif l == 1:
        return r_off1
    elif l == 2:
        return r_off2
    else:
        return r_off3


@triton.jit
def _radial(
    l: tl.constexpr, col, c_mask, coords_ptr, x, s,
    T2_ptr, n_u, n_s, stride_u, stride_s, x_max, T1_ptr, n_z, stride_z, stride_pair,
    S2C: tl.constexpr, S2Q: tl.constexpr, S1C: tl.constexpr, S1Q: tl.constexpr,
    ONE_D: tl.constexpr, PAIR: tl.constexpr, GRADS: tl.constexpr,
):
    """R_l[col] of one edge, and with GRADS its derivatives: dR/dt_l (twice) for a 1D
    order, (dR/dx, dR/ds) for a 2D one, and (dR/dt, 0) with PAIR, where the edge
    coordinates (x, s) are (t, pair index) and T1, T2 hold the cubic coefficients."""
    if PAIR:
        offset = s.to(tl.int32) * stride_pair
        value, d_dt = _table_cubic_row(
            T1_ptr + offset, T2_ptr + offset, x, col, c_mask, n_z, stride_z, S1C, S1Q, GRADS
        )
        return value, d_dt, tl.zeros_like(value)
    elif (ONE_D >> l) & 1:
        t = tl.load(coords_ptr + 2 + l)
        value, d_dt = _table_1d_row(T1_ptr, t, col, c_mask, n_z, stride_z, S1C, S1Q, GRADS)
        return value, d_dt, d_dt
    else:
        return _table_row(
            T2_ptr, x, s, col, c_mask, n_u, n_s, stride_u, stride_s, x_max, S2C, S2Q,
            GRADS,
        )


@triton.jit
def _zeros(N: tl.constexpr, BLOCK_C: tl.constexpr, dtype: tl.constexpr):
    out = ()
    for _ in tl.static_range(N):
        out = out + (tl.zeros((BLOCK_C,), dtype=dtype),)
    return out


@triton.jit
def _add(a, b):
    out = ()
    for r in tl.static_range(len(a)):
        out = out + (a[r] + b[r],)
    return out


@triton.jit
def _load_rows(ptr, N: tl.constexpr, K, c, c_mask):
    """The N rows ptr[r * K + c] of a [N, K] matrix, as a tuple of vectors."""
    out = ()
    for r in tl.static_range(N):
        out = out + (tl.load(ptr + r * K + c, mask=c_mask, other=0.0),)
    return out


@triton.jit
def _load_U(U_ptr, L: tl.constexpr, P2: tl.constexpr):
    """The entries U[ab, l^2 + m] used for orders l < L, at P2 l^2 + ab (2l + 1) + m."""
    Ut = ()
    for l in tl.static_range(L):
        for ab in tl.static_range(P2):
            for m in tl.static_range(2 * l + 1):
                Ut = Ut + (tl.load(U_ptr + ab * P2 + l * l + m),)
    return Ut


@triton.jit
def _angular(sh_ptr, Ut, L: tl.constexpr, P2: tl.constexpr):
    """Angular factors of one edge, B[l * P2 + ab] = sum_m Y[l^2 + m] U[ab, l^2 + m]
    for l < L, with U [P2, P2] the compact-basis image of the spherical harmonics,
    given as by ``_load_U``."""
    B = ()
    for l in tl.static_range(L):
        Y = ()
        for m in tl.static_range(2 * l + 1):
            Y = Y + (tl.load(sh_ptr + l * l + m),)
        for ab in tl.static_range(P2):
            b = Y[0] * Ut[P2 * l * l + ab * (2 * l + 1)]
            for m in tl.static_range(1, 2 * l + 1):
                b += Y[m] * Ut[P2 * l * l + ab * (2 * l + 1) + m]
            B = B + (b,)
    return B


@triton.jit
def _split_segment(segments_ptr, n, z, SPLIT: tl.constexpr):
    """Edge range of part z of the SPLIT parts of segment n."""
    start = tl.load(segments_ptr + n)
    end = tl.load(segments_ptr + n + 1)
    if SPLIT == 1:
        return start, end
    length = end - start
    return start + length * z // SPLIT, start + length * (z + 1) // SPLIT


@triton.jit
def _put(ptr, value, mask, SPLIT: tl.constexpr):
    """Store, or add to a zeroed output when SPLIT programs share it."""
    if SPLIT == 1:
        tl.store(ptr, value, mask=mask)
    else:
        tl.atomic_add(ptr, value, mask=mask, sem="relaxed")


@triton.jit
def _tp_segment_kernel(
    sh_ptr, NSH, U_ptr, T2_ptr, n_u, n_s, stride_u, stride_s, x_max, T1_ptr, n_z,
    stride_z, stride_pair, coords_ptr, NC, r_off0, r_off1, r_off2, r_off3,
    F_ptr, neighbors_ptr, segments_ptr, out_ptr, K, scale,
    S2C: tl.constexpr, S2Q: tl.constexpr, S1C: tl.constexpr, S1Q: tl.constexpr,
    ONE_D: tl.constexpr, PAIR: tl.constexpr, L: tl.constexpr, D: tl.constexpr,
    BLOCK_C: tl.constexpr, SPLIT: tl.constexpr,
):
    """out[n, i, k, c] = scale * sum_{e in segment n} sum_j A[e, i, j, c] F[neighbor[e], j, k, c],
    with A[e, i, j, c] = sum_l R_l[e, r_off_l + c] B[e, l, i, j]."""
    n = tl.program_id(0)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < K
    start, end = _split_segment(segments_ptr, n, tl.program_id(2), SPLIT)

    Ut = _load_U(U_ptr, L, D * D)
    acc = _zeros(D * D, BLOCK_C, out_ptr.dtype.element_ty)
    for e in range(start, end):
        src = tl.load(neighbors_ptr + e)
        x = tl.load(coords_ptr + e * NC)
        s = tl.load(coords_ptr + e * NC + 1)
        F = _load_rows(F_ptr + src * (D * D * K), D * D, K, c, c_mask)
        B = _angular(sh_ptr + e * NSH, Ut, L, D * D)
        R = ()
        for l in tl.static_range(L):
            R_l, _, _ = _radial(
                l, _r_offset(l, r_off0, r_off1, r_off2, r_off3) + c, c_mask,
                coords_ptr + e * NC, x, s, T2_ptr, n_u, n_s, stride_u, stride_s, x_max,
                T1_ptr, n_z, stride_z, stride_pair, S2C, S2Q, S1C, S1Q, ONE_D, PAIR, False,
            )
            R = R + (R_l,)
        delta = ()
        for i in tl.static_range(D):
            A = ()
            for j in tl.static_range(D):
                a = B[i * D + j] * R[0]
                for l in tl.static_range(1, L):
                    a += B[l * D * D + i * D + j] * R[l]
                A = A + (a,)
            for k in tl.static_range(D):
                v = A[0] * F[k]
                for j in tl.static_range(1, D):
                    v += A[j] * F[j * D + k]
                delta = delta + (v,)
        acc = _add(acc, delta)

    for r in tl.static_range(D * D):
        _put(out_ptr + n * (D * D * K) + r * K + c, acc[r] * scale, c_mask, SPLIT)


@triton.jit
def _tp_segment_backward_kernel(
    sh_ptr, NSH, U_ptr, T2_ptr, n_u, n_s, stride_u, stride_s, x_max, T1_ptr, n_z,
    stride_z, stride_pair, coords_ptr, NC, r_off0, r_off1, r_off2, r_off3,
    G_ptr, H_ptr, neighbors_ptr, segments_ptr, grad_h_ptr, grad_coords_ptr,
    grad_sh_ptr, K, scale,
    S2C: tl.constexpr, S2Q: tl.constexpr, S1C: tl.constexpr, S1Q: tl.constexpr,
    ONE_D: tl.constexpr, PAIR: tl.constexpr, L: tl.constexpr, D: tl.constexpr,
    BLOCK_C: tl.constexpr, SPLIT: tl.constexpr,
):
    """Backward of ``_tp_segment_kernel``, run over the edges e' = (n -> i) of atom n,
    whose reverse edges e = (i -> n) carry messages from n to i. The reverse edge has
    the same radial part and the angular factor s_l B[e', l], with s_l = (-1)^l, so

    - grad_h[n, a, k] = scale * sum_{e'} sum_b sum_l s_l R_l B[e', l, b, a] G[i, b, k];
    - the gradients of the reverse edge e, with dM[a, b] = sum_k G[i, a, k] H[n, b, k],
      are added to the slot of e', whose coordinates and spherical harmonics are the
      same functions of the positions (up to s_l): B[e', l] gets
      scale * s_l * sum_c R_l dM, passed on to the spherical harmonics through U, and
      the coordinates get scale * sum_c (sum_ab s_l B[e', l, a, b] dM[a, b]) dR_l.

    BLOCK_C covers all K channels, so that each edge is handled by one program."""
    n = tl.program_id(0)
    c = tl.arange(0, BLOCK_C)
    c_mask = c < K
    start, end = _split_segment(segments_ptr, n, tl.program_id(1), SPLIT)
    H = _load_rows(H_ptr + n * (D * D * K), D * D, K, c, c_mask)
    Ut = _load_U(U_ptr, L, D * D)

    acc = _zeros(D * D, BLOCK_C, grad_h_ptr.dtype.element_ty)
    for e in range(start, end):
        i = tl.load(neighbors_ptr + e)
        x = tl.load(coords_ptr + e * NC)
        s = tl.load(coords_ptr + e * NC + 1)
        G = _load_rows(G_ptr + i * (D * D * K), D * D, K, c, c_mask)
        B = _angular(sh_ptr + e * NSH, Ut, L, D * D)
        dM = ()
        for a in tl.static_range(D):
            for b in tl.static_range(D):
                m = G[a * D] * H[b * D]
                for k in tl.static_range(1, D):
                    m += G[a * D + k] * H[b * D + k]
                dM = dM + (m,)
        grad_x = tl.zeros((BLOCK_C,), dtype=G_ptr.dtype.element_ty)
        grad_s = tl.zeros((BLOCK_C,), dtype=G_ptr.dtype.element_ty)
        R = ()
        for l in tl.static_range(L):
            R_l, d1, d2 = _radial(
                l, _r_offset(l, r_off0, r_off1, r_off2, r_off3) + c, c_mask,
                coords_ptr + e * NC, x, s, T2_ptr, n_u, n_s, stride_u, stride_s, x_max,
                T1_ptr, n_z, stride_z, stride_pair, S2C, S2Q, S1C, S1Q, ONE_D, PAIR, True,
            )
            R = R + (R_l,)
            grad_R = B[l * D * D] * dM[0]
            for ab in tl.static_range(1, D * D):
                grad_R += B[l * D * D + ab] * dM[ab]
            if l % 2 == 1:
                grad_R = -grad_R
            if (ONE_D >> l) & 1:
                t_ptr = grad_coords_ptr + e * NC + 2 + l
                tl.store(t_ptr, tl.load(t_ptr) + tl.sum(grad_R * d1) * scale)
            else:
                grad_x += grad_R * d1
                grad_s += grad_R * d2
            # grad Y[l^2 + m] = sum_ab U[ab, l^2 + m] sum_c R_l dM[ab]: with few channels
            # per thread, contracting with U before reducing over channels saves
            # reductions; with many, reducing first saves multiplications
            if BLOCK_C <= 64:
                for m in tl.static_range(2 * l + 1):
                    V = Ut[D * D * l * l + m] * dM[0]
                    for ab in tl.static_range(1, D * D):
                        V += Ut[D * D * l * l + ab * (2 * l + 1) + m] * dM[ab]
                    g = tl.sum(R_l * V) * scale
                    if l % 2 == 1:
                        g = -g
                    y_ptr = grad_sh_ptr + e * NSH + l * l + m
                    tl.store(y_ptr, tl.load(y_ptr) + g)
            else:
                gB = ()
                for ab in tl.static_range(D * D):
                    gB = gB + (tl.sum(R_l * dM[ab]) * scale,)
                for m in tl.static_range(2 * l + 1):
                    g = gB[0] * Ut[D * D * l * l + m]
                    for ab in tl.static_range(1, D * D):
                        g += gB[ab] * Ut[D * D * l * l + ab * (2 * l + 1) + m]
                    if l % 2 == 1:
                        g = -g
                    y_ptr = grad_sh_ptr + e * NSH + l * l + m
                    tl.store(y_ptr, tl.load(y_ptr) + g)
        x_ptr = grad_coords_ptr + e * NC
        tl.store(x_ptr, tl.load(x_ptr) + tl.sum(grad_x) * scale)
        tl.store(x_ptr + 1, tl.load(x_ptr + 1) + tl.sum(grad_s) * scale)

        delta = ()
        for a in tl.static_range(D):
            A = ()
            for b in tl.static_range(D):
                w = B[b * D + a] * R[0]
                for l in tl.static_range(1, L):
                    if l % 2 == 1:
                        w -= B[l * D * D + b * D + a] * R[l]
                    else:
                        w += B[l * D * D + b * D + a] * R[l]
                A = A + (w,)
            for k in tl.static_range(D):
                v = A[0] * G[k]
                for b in tl.static_range(1, D):
                    v += A[b] * G[b * D + k]
                delta = delta + (v,)
        acc = _add(acc, delta)

    for r in tl.static_range(D * D):
        _put(grad_h_ptr + n * (D * D * K) + r * K + c, acc[r] * scale, c_mask, SPLIT)


FORWARD_BLOCK_C = 32


def _split(index: EdgeIndex) -> int:
    """Programs per atom of the message kernels: enough for ~16 single-warp programs
    per multiprocessor, up to 4."""
    device = index.segments.device
    if device.type != "cuda":
        return 1
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return max(1, min(4, -(-16 * sms // index.n_atoms)))


class EquivariantMessage(torch.autograd.Function):
    """Pooled messages of one equivariant layer, for all feature groups at once.

    Inputs: the layer's radial tables, the edge coordinates ``coords`` [E, NC], the
    spherical harmonics ``sh`` [E, NSH], the matrix ``U`` [d*d, d*d] of each group,
    which maps them to its angular factors, and the (already linearly transformed)
    node features ``h[g]`` [N, d, d, K].
    Output: ``pooled[g]`` [N, d, d, K].
    """

    @staticmethod
    def forward(ctx, groups: List[GroupSpec], index: EdgeIndex, scale: float,
                radial: RadialTables, Us: List[torch.Tensor], coords, sh, *h):
        coords, sh = coords.contiguous(), sh.contiguous()
        r_args, r_kwargs = radial.args()
        outputs = []
        for group, U, h_g in zip(groups, Us, h):
            d, K = group.d, group.K
            if K == 0:
                outputs.append(h_g.new_zeros(h_g.shape))
                continue
            split = _split(index)
            out = (torch.empty if split == 1 else torch.zeros)(
                (index.n_atoms, d, d, K), device=h_g.device, dtype=h_g.dtype
            )
            _tp_segment_kernel[(index.n_atoms, triton.cdiv(K, FORWARD_BLOCK_C), split)](
                sh, sh.shape[1], U, *r_args, coords, coords.shape[1],
                *_r_offsets(group.r_offsets), h_g.contiguous(), index.neighbors,
                index.segments, out, K, scale / d**0.5, **r_kwargs,
                L=group.L, D=d, BLOCK_C=FORWARD_BLOCK_C, SPLIT=split, num_warps=1,
            )
            outputs.append(out)
        ctx.groups, ctx.index, ctx.scale = groups, index, scale
        ctx.radial, ctx.Us = radial, Us
        ctx.save_for_backward(coords, sh, *h)
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outputs):
        coords, sh, *h = ctx.saved_tensors
        groups, index = ctx.groups, ctx.index
        r_args, r_kwargs = ctx.radial.args()
        grad_coords = torch.zeros_like(coords)
        grad_sh = torch.zeros_like(sh)
        grad_h = []
        for group, U, h_g, G in zip(groups, ctx.Us, h, grad_outputs):
            d, K = group.d, group.K
            if K == 0:
                grad_h.append(torch.zeros_like(h_g))
                continue
            split = _split(index)
            grad_h_g = (torch.empty_like if split == 1 else torch.zeros_like)(h_g)
            _tp_segment_backward_kernel[(index.n_atoms, split)](
                sh, sh.shape[1], U, *r_args, coords, coords.shape[1],
                *_r_offsets(group.r_offsets), G.contiguous(), h_g.contiguous(),
                index.neighbors, index.segments, grad_h_g, grad_coords, grad_sh, K,
                ctx.scale / d**0.5, **r_kwargs,
                L=group.L, D=d, BLOCK_C=_next_pow2(K), SPLIT=split, num_warps=1,
            )
            grad_h.append(grad_h_g)
        return (None, None, None, None, None, grad_coords, grad_sh, *grad_h)


@triton.jit
def _density_radial(
    p, q, col, c_mask, T_ptr, T2_ptr, n_a, n_b, stride_a, stride_b, x_max,
    STRIDE_C: tl.constexpr, STRIDE_Q: tl.constexpr, ONE_D: tl.constexpr,
    PAIR: tl.constexpr, GRADS: tl.constexpr,
):
    """R[col] at 1D coordinate t = p, at 2D coordinates (x, s) = (p, q), or with PAIR
    at t = p in the cubic coefficients (T, T2) of pair q, stride_b apart."""
    if PAIR:
        offset = q.to(tl.int32) * stride_b
        value, d_dt = _table_cubic_row(
            T_ptr + offset, T2_ptr + offset, p, col, c_mask, n_a, stride_a, STRIDE_C,
            STRIDE_Q, GRADS,
        )
        return value, d_dt, d_dt
    elif ONE_D:
        value, d_dt = _table_1d_row(T_ptr, p, col, c_mask, n_a, stride_a, STRIDE_C, STRIDE_Q, GRADS)
        return value, d_dt, d_dt
    else:
        return _table_row(
            T_ptr, p, q, col, c_mask, n_a, n_b, stride_a, stride_b, x_max, STRIDE_C,
            STRIDE_Q, GRADS,
        )


@triton.jit
def _density_segment_kernel(
    Y_ptr, Y_stride, T_ptr, T2_ptr, n_a, n_b, stride_a, stride_b, x_max, p_ptr, q_ptr,
    P_stride,
    col0, W_ptr, neighbors_ptr, segments_ptr, out_ptr, K,
    STRIDE_C: tl.constexpr, STRIDE_Q: tl.constexpr, ONE_D: tl.constexpr,
    PAIR: tl.constexpr, M: tl.constexpr, MP: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """out[n, m, c] = sum_{e in segment n} Y[e, m] R[e, col0 + c] W[neighbor, c], with
    the coordinates of R at p[e] (and q[e]); Y, p and q are strided by row."""
    n = tl.program_id(0)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < K
    m = tl.arange(0, MP)
    m_mask = m < M
    start = tl.load(segments_ptr + n)
    end = tl.load(segments_ptr + n + 1)
    acc = tl.zeros((MP, BLOCK_C), dtype=out_ptr.dtype.element_ty)
    for e in range(start, end):
        nbr = tl.load(neighbors_ptr + e)
        R, _, _ = _density_radial(
            tl.load(p_ptr + e * P_stride), tl.load(q_ptr + e * P_stride), col0 + c,
            c_mask, T_ptr, T2_ptr, n_a, n_b, stride_a, stride_b, x_max, STRIDE_C, STRIDE_Q,
            ONE_D, PAIR, False,
        )
        W = tl.load(W_ptr + nbr * K + c, mask=c_mask, other=0.0)
        Y = tl.load(Y_ptr + e * Y_stride + m, mask=m_mask, other=0.0)
        acc += Y[:, None] * (R * W)[None, :]
    tl.store(out_ptr + n * (M * K) + m[:, None] * K + c[None, :], acc, mask=m_mask[:, None] & c_mask[None, :])


@triton.jit
def _density_edge_backward_kernel(
    Y_ptr, Y_stride, T_ptr, T2_ptr, n_a, n_b, stride_a, stride_b, x_max, p_ptr, q_ptr,
    P_stride,
    col0, W_ptr, G_ptr, centers_ptr, neighbors_ptr, grad_Y_ptr, grad_p_ptr, grad_q_ptr,
    count_ptr, K,
    STRIDE_C: tl.constexpr, STRIDE_Q: tl.constexpr, ONE_D: tl.constexpr,
    PAIR: tl.constexpr, M: tl.constexpr, MP: tl.constexpr, EDGES_PER_PROGRAM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Gradients of ``_density_segment_kernel`` for the first ``count`` edges, laid
    out as Y, p and q; those with respect to p and q are added to the existing ones.
    BLOCK_C must cover all K channels."""
    m = tl.arange(0, MP)
    m_mask = m < M
    c = tl.arange(0, BLOCK_C)
    c_mask = c < K
    count = tl.load(count_ptr)
    if tl.program_id(0) * EDGES_PER_PROGRAM >= count:
        return
    for t in range(EDGES_PER_PROGRAM):
        e = tl.program_id(0) * EDGES_PER_PROGRAM + t
        valid = e < count
        e = tl.minimum(e, count - 1)
        ctr = tl.load(centers_ptr + e)
        nbr = tl.load(neighbors_ptr + e)
        R, d1, d2 = _density_radial(
            tl.load(p_ptr + e * P_stride), tl.load(q_ptr + e * P_stride), col0 + c,
            c_mask, T_ptr, T2_ptr, n_a, n_b, stride_a, stride_b, x_max, STRIDE_C, STRIDE_Q,
            ONE_D, PAIR, True,
        )
        W = tl.load(W_ptr + nbr * K + c, mask=c_mask, other=0.0)
        Y = tl.load(Y_ptr + e * Y_stride + m, mask=m_mask, other=0.0)
        G = tl.load(
            G_ptr + ctr * (M * K) + m[:, None] * K + c[None, :],
            mask=m_mask[:, None] & c_mask[None, :], other=0.0,
        )
        grad_R = tl.sum(Y[:, None] * G, axis=0) * W
        tl.store(
            grad_Y_ptr + e * Y_stride + m, tl.sum((R * W)[None, :] * G, axis=1),
            mask=m_mask & valid,
        )
        gp = grad_p_ptr + e * P_stride
        tl.store(gp, tl.load(gp) + tl.sum(grad_R * d1), mask=valid)
        if not ONE_D:
            gq = grad_q_ptr + e * P_stride
            tl.store(gq, tl.load(gq) + tl.sum(grad_R * d2), mask=valid)


def _density_table_args(table, pair: bool = False):
    """A [n_u, n_s, 4, C] table in (x, s), a [n_z - 1, 4, C] table in t, or with ``pair``
    the cubic coefficients ((c0, c1), (c2, c3)) in t, each [P, n_r - 1, 2, C]."""
    if pair:
        table, table_23 = table
        args = (table, table_23, table.shape[1] + 1, 1, table.stride(1), table.stride(0), X_MAX)
        kwargs = {"STRIDE_C": table.stride(3), "STRIDE_Q": table.stride(2)}
        return args, {**kwargs, "ONE_D": True, "PAIR": True}
    if table.dim() == 3:
        args = (table, table, table.shape[0] + 1, 1, table.stride(0), 0, X_MAX)
        kwargs = {"STRIDE_C": table.stride(2), "STRIDE_Q": table.stride(1)}
        return args, {**kwargs, "ONE_D": True, "PAIR": False}
    args = (table, table, table.shape[0], table.shape[1], table.stride(0), table.stride(1), X_MAX)
    kwargs = {"STRIDE_C": table.stride(3), "STRIDE_Q": table.stride(2)}
    return args, {**kwargs, "ONE_D": False, "PAIR": False}


def _density_forward(index: EdgeIndex, table, col0: int, Y, p, q, W, pair: bool = False):
    """Strided views Y [E, M], p and q [E] (q unused with a 1D table)."""
    M, K = Y.shape[1], W.shape[1]
    out = torch.empty((index.n_atoms, M, K), device=Y.device, dtype=Y.dtype)
    block_c = min(32, _next_pow2(K))
    t_args, t_kwargs = _density_table_args(table, pair)
    _density_segment_kernel[(index.n_atoms, triton.cdiv(K, block_c))](
        Y, Y.stride(0), *t_args, p, q, p.stride(0), col0, W, index.neighbors,
        index.segments, out, K, **t_kwargs, M=M, MP=_next_pow2(M), BLOCK_C=block_c,
        num_warps=1,
    )
    return out


def _density_backward(
    index: EdgeIndex, table, col0: int, Y, p, q, W, G, grad_Y, grad_p, grad_q,
    pair: bool = False,
):
    """Gradients into views laid out as Y, p and q; those of p and q are added."""
    M, K = Y.shape[1], W.shape[1]
    t_args, t_kwargs = _density_table_args(table, pair)
    edges_per_program = 4
    _density_edge_backward_kernel[(triton.cdiv(len(Y), edges_per_program),)](
        Y, Y.stride(0), *t_args, p, q, p.stride(0), col0, W, G.contiguous(),
        index.centers, index.neighbors, grad_Y, grad_p, grad_q, index.segments[-1:], K,
        **t_kwargs, M=M, MP=_next_pow2(M), EDGES_PER_PROGRAM=edges_per_program,
        BLOCK_C=_next_pow2(K), num_warps=1,
    )


class Density(torch.autograd.Function):
    """density[n, m, c] = sum over the edges e of center n of
    Y[e, m] R[e, col0 + c] W[neighbor[e], c], with W constant.

    R is read from a 2D table at (x, s), or from a 1D table at t = x, with s unused."""

    @staticmethod
    def forward(ctx, index: EdgeIndex, table, col0: int, Y, x, s, W):
        Y, x, W = Y.contiguous(), x.contiguous(), W.contiguous()
        s = x if s is None else s.contiguous()
        ctx.index, ctx.col0, ctx.one_d = index, col0, table.dim() == 3
        ctx.save_for_backward(table, Y, x, s, W)
        return _density_forward(index, table, col0, Y, x, s, W)

    @staticmethod
    def backward(ctx, G):
        table, Y, x, s, W = ctx.saved_tensors
        grad_Y = torch.zeros_like(Y)
        grad_x = torch.zeros_like(x)
        grad_s = torch.zeros_like(s)
        _density_backward(ctx.index, table, ctx.col0, Y, x, s, W, G, grad_Y, grad_x, grad_s)
        return None, None, None, grad_Y, grad_x, None if ctx.one_d else grad_s, None


@triton.jit
def _pick(l: tl.constexpr, a0, a1, a2, a3):
    if l == 0:
        return a0
    elif l == 1:
        return a1
    elif l == 2:
        return a2
    else:
        return a3


@triton.jit
def _density_kernel(
    sh_ptr, NSH, T2_ptr, n_u, n_s, stride_u, stride_s, x_max, T1_ptr, n_z, stride_z,
    stride_pair, coords_ptr, NC, r_off0, r_off1, r_off2, r_off3, W0_ptr, W1_ptr, W2_ptr,
    W3_ptr, K0, K1, K2, K3, neighbors_ptr, segments_ptr, out0_ptr, out1_ptr, out2_ptr,
    out3_ptr,
    S2C: tl.constexpr, S2Q: tl.constexpr, S1C: tl.constexpr, S1Q: tl.constexpr,
    ONE_D: tl.constexpr, PAIR: tl.constexpr, L: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """out_l[n, m, c] = sum_{e in segment n} Y[e, l^2 + m] R_l[e, r_off_l + c]
    W_l[neighbor[e], c] for all orders l < L, with K_l channels each."""
    n = tl.program_id(0)
    c = tl.arange(0, BLOCK_C)
    start = tl.load(segments_ptr + n)
    end = tl.load(segments_ptr + n + 1)
    acc = _zeros(L * L, BLOCK_C, out0_ptr.dtype.element_ty)
    for e in range(start, end):
        nbr = tl.load(neighbors_ptr + e)
        x = tl.load(coords_ptr + e * NC)
        s = tl.load(coords_ptr + e * NC + 1)
        delta = ()
        for l in tl.static_range(L):
            K_l = _pick(l, K0, K1, K2, K3)
            c_mask = c < K_l
            R, _, _ = _radial(
                l, _r_offset(l, r_off0, r_off1, r_off2, r_off3) + c, c_mask,
                coords_ptr + e * NC, x, s, T2_ptr, n_u, n_s, stride_u, stride_s, x_max,
                T1_ptr, n_z, stride_z, stride_pair, S2C, S2Q, S1C, S1Q, ONE_D, PAIR, False,
            )
            W = tl.load(_pick(l, W0_ptr, W1_ptr, W2_ptr, W3_ptr) + nbr * K_l + c, mask=c_mask, other=0.0)
            RW = R * W
            for m in tl.static_range(2 * l + 1):
                delta = delta + (tl.load(sh_ptr + e * NSH + l * l + m) * RW,)
        acc = _add(acc, delta)
    for l in tl.static_range(L):
        K_l = _pick(l, K0, K1, K2, K3)
        out = _pick(l, out0_ptr, out1_ptr, out2_ptr, out3_ptr) + n * ((2 * l + 1) * K_l)
        for m in tl.static_range(2 * l + 1):
            tl.store(out + m * K_l + c, acc[l * l + m], mask=c < K_l)


@triton.jit
def _density_backward_kernel(
    sh_ptr, NSH, T2_ptr, n_u, n_s, stride_u, stride_s, x_max, T1_ptr, n_z, stride_z,
    stride_pair, coords_ptr, NC, r_off0, r_off1, r_off2, r_off3, W0_ptr, W1_ptr, W2_ptr,
    W3_ptr, K0, K1, K2, K3, centers_ptr, neighbors_ptr, count_ptr, G0_ptr, G1_ptr, G2_ptr,
    G3_ptr, grad_sh_ptr, grad_coords_ptr,
    S2C: tl.constexpr, S2Q: tl.constexpr, S1C: tl.constexpr, S1Q: tl.constexpr,
    ONE_D: tl.constexpr, PAIR: tl.constexpr, L: tl.constexpr,
    EDGES_PER_PROGRAM: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """Backward of ``_density_kernel`` for the first ``count`` edges, which only
    depend on the gradients G_l of the densities of their center; the gradients of the
    edges are written (not added) to grad_sh and grad_coords."""
    c = tl.arange(0, BLOCK_C)
    count = tl.load(count_ptr)
    if tl.program_id(0) * EDGES_PER_PROGRAM >= count:
        return
    for t in range(EDGES_PER_PROGRAM):
        e = tl.program_id(0) * EDGES_PER_PROGRAM + t
        valid = e < count
        e = tl.minimum(e, count - 1)
        ctr = tl.load(centers_ptr + e)
        nbr = tl.load(neighbors_ptr + e)
        x = tl.load(coords_ptr + e * NC)
        s = tl.load(coords_ptr + e * NC + 1)
        grad_x = tl.zeros((BLOCK_C,), dtype=coords_ptr.dtype.element_ty)
        grad_s = tl.zeros((BLOCK_C,), dtype=coords_ptr.dtype.element_ty)
        for l in tl.static_range(L):
            K_l = _pick(l, K0, K1, K2, K3)
            c_mask = c < K_l
            G = _load_rows(
                _pick(l, G0_ptr, G1_ptr, G2_ptr, G3_ptr) + ctr * ((2 * l + 1) * K_l),
                2 * l + 1, K_l, c, c_mask,
            )
            R, d1, d2 = _radial(
                l, _r_offset(l, r_off0, r_off1, r_off2, r_off3) + c, c_mask,
                coords_ptr + e * NC, x, s, T2_ptr, n_u, n_s, stride_u, stride_s, x_max,
                T1_ptr, n_z, stride_z, stride_pair, S2C, S2Q, S1C, S1Q, ONE_D, PAIR, True,
            )
            W = tl.load(_pick(l, W0_ptr, W1_ptr, W2_ptr, W3_ptr) + nbr * K_l + c, mask=c_mask, other=0.0)
            RW = R * W
            grad_R = tl.load(sh_ptr + e * NSH + l * l) * G[0]
            tl.store(grad_sh_ptr + e * NSH + l * l, tl.sum(RW * G[0]), mask=valid)
            for m in tl.static_range(1, 2 * l + 1):
                grad_R += tl.load(sh_ptr + e * NSH + l * l + m) * G[m]
                tl.store(grad_sh_ptr + e * NSH + l * l + m, tl.sum(RW * G[m]), mask=valid)
            grad_R = grad_R * W
            if PAIR:
                grad_x += grad_R * d1
            elif (ONE_D >> l) & 1:
                tl.store(grad_coords_ptr + e * NC + 2 + l, tl.sum(grad_R * d1), mask=valid)
            else:
                grad_x += grad_R * d1
                grad_s += grad_R * d2
        tl.store(grad_coords_ptr + e * NC, tl.sum(grad_x), mask=valid)
        if not PAIR:
            tl.store(grad_coords_ptr + e * NC + 1, tl.sum(grad_s), mask=valid)


def _list4(values):
    return list(values) + [values[0]] * (4 - len(values))


class InvariantDensity(torch.autograd.Function):
    """The densities of all orders l of the first message-passing layer, read in
    place from the spherical harmonics ``sh`` [E, NSH] and the coordinates ``coords``
    [E, NC] (see ``EquivariantMessage``), with the constant weights ``W[l]``; R_l
    comes from the radial table of order l at column ``offsets[l]``."""

    @staticmethod
    def forward(ctx, index: EdgeIndex, radial: RadialTables, offsets: List[int], sh, coords, *W):
        sh, coords = sh.contiguous(), coords.contiguous()
        W = [w.contiguous() for w in W]
        K = [w.shape[1] for w in W]
        outputs = [
            w.new_empty((index.n_atoms, 2 * l + 1, k)) for l, (w, k) in enumerate(zip(W, K))  # noqa: E741
        ]
        r_args, r_kwargs = radial.args()
        _density_kernel[(index.n_atoms,)](
            sh, sh.shape[1], *r_args, coords, coords.shape[1], *_r_offsets(offsets),
            *_list4(W), *_list4(K), index.neighbors, index.segments, *_list4(outputs),
            **r_kwargs, L=len(W), BLOCK_C=_next_pow2(max(K)), num_warps=_density_warps(K),
        )
        ctx.index, ctx.radial, ctx.offsets = index, radial, offsets
        ctx.save_for_backward(sh, coords, *W)
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outputs):
        sh, coords, *W = ctx.saved_tensors
        K = [w.shape[1] for w in W]
        grad_sh = torch.zeros_like(sh)
        grad_coords = torch.zeros_like(coords)
        r_args, r_kwargs = ctx.radial.args()
        edges_per_program = 4
        _density_backward_kernel[(triton.cdiv(len(sh), edges_per_program),)](
            sh, sh.shape[1], *r_args, coords, coords.shape[1], *_r_offsets(ctx.offsets),
            *_list4(W), *_list4(K), ctx.index.centers, ctx.index.neighbors,
            ctx.index.segments[-1:], *_list4([g.contiguous() for g in grad_outputs]),
            grad_sh, grad_coords, **r_kwargs, L=len(W), EDGES_PER_PROGRAM=edges_per_program,
            BLOCK_C=_next_pow2(max(K)), num_warps=1,
        )
        return (None, None, None, grad_sh, grad_coords, *[None] * len(W))


def _density_warps(K: List[int]) -> int:
    return max(1, min(4, _next_pow2(max(K)) // 32))


def _density_inputs(radial: RadialTables, offsets: List[int], l: int, sh, coords):  # noqa: E741
    """Table, column, Y_l and the coordinates of order l, as views of sh and coords."""
    Y = sh[:, l * l : (l + 1) ** 2]
    if radial.pair:
        return (radial.table_1d, radial.table_2d), offsets[l], Y, coords[:, 0], coords[:, 1]
    if (radial.one_d >> l) & 1:
        t = coords[:, 2 + l]
        return radial.table_1d, offsets[l], Y, t, t
    return radial.table_2d, offsets[l], Y, coords[:, 0], coords[:, 1]
