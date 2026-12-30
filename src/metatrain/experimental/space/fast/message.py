# mypy: disable-error-code="assignment"
"""Fused message-passing kernels: gather -> tensor product -> segmented sum.

The radial functions are interpolated inside the kernels, so no [edges, channels]
tensor is stored. An order l whose radial MLP has a single input, z = phi_l(x) s, reads
a 1D table in t_l (z normalized to [0, 1]); the others read a 2D table in (x, s). The
per-edge coordinates are packed as ``coords[e] = (x, s, t_0, ..., t_lmax)``.

Edges are sorted by center, so that ``segments[n]:segments[n + 1]`` are the edges of
atom ``n`` and each output row is written by exactly one program, without atomics.
"""

from typing import Any, List, Optional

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
        self.gates: Any = None

    @classmethod
    def from_segments(cls, centers, neighbors, segments, n_atoms: int) -> "EdgeIndex":
        index = cls.__new__(cls)
        index.centers, index.neighbors = centers, neighbors
        index.segments, index.n_atoms = segments, n_atoms
        index.gates = None
        return index


def _segments(index: torch.Tensor, n: int) -> torch.Tensor:
    """Start of each atom's edges in the sorted ``index``; searchsorted, unlike
    bincount, does not synchronize with the device."""
    atoms = torch.arange(n + 1, device=index.device, dtype=index.dtype)
    return torch.searchsorted(index, atoms).to(torch.int32)


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _r_offsets(offsets: List[int]) -> List[int]:
    return offsets + [0] * (5 - len(offsets))


class RadialTables:
    """The radial tables of one layer: ``table_2d`` [n_u, n_s, 4, C2] in (x, s) and
    ``table_1d`` [n_z - 1, 4, C1], the cubic coefficients of its intervals in t; bit l
    of ``one_d`` selects the 1D table for order l. Either table may be stored
    channel-major.

    With ``pair``, for a fixed cutoff, the radial functions of all orders are cubics in
    t = r / r_cut on n_r - 1 intervals for each pair of atomic types, the edge
    coordinates being (t, pair index): ``table_1d`` holds their coefficients (c0, c1)
    and ``table_2d`` (c2, c3), possibly in lower precision, both as
    [P, n_r - 1, 2, C]. ``x_max`` is the upper end of ``table_2d`` in x."""

    def __init__(
        self,
        table_2d: torch.Tensor,
        table_1d: torch.Tensor,
        one_d: int,
        pair: bool = False,
        x_max: float = X_MAX,
    ):
        self.table_2d = table_2d
        self.table_1d = table_1d
        self.one_d = one_d
        self.pair = pair
        self.x_max = x_max

    def args(self):
        t2, t1 = self.table_2d, self.table_1d
        if self.pair:
            t1_args = (t1, t1.shape[1] + 1, t1.stride(1), t1.stride(0))
            S1C, S1Q = t1.stride(3), t1.stride(2)
        else:
            t1_args = (t1, t1.shape[0] + 1, t1.stride(0), 0)
            S1C, S1Q = t1.stride(2), t1.stride(1)
        args = (
            t2,
            t2.shape[0],
            t2.shape[1],
            t2.stride(0),
            t2.stride(1),
            self.x_max,
            *t1_args,
        )
        kwargs = {
            "S2C": t2.stride(3),
            "S2Q": t2.stride(2),
            "S1C": S1C,
            "S1Q": S1Q,
            "ONE_D": self.one_d,
            "PAIR": self.pair,
        }
        return args, kwargs


class GroupSpec:
    """One feature group of the compact basis: ``d x d`` matrices with ``K`` channels,
    built from orders ``l = 0..L-1``; ``r_offsets[l]`` is the column of its channels
    in the radial table of order l and ``padded_l`` selects the angular factor.

    ``U`` [d*d, d*d], the compact-basis image of the spherical harmonics, tells which
    of its entries are zero: bit ``d*d l^2 + ab (2l + 1) + m`` of ``u_mask`` is set if
    U[ab, l^2 + m] is not, and bit ``d*d l + ab`` of ``b_mask`` (``bt_mask``) if the
    (transposed) angular factor of order l has a component ab. Without it, all are
    taken to be nonzero."""

    def __init__(
        self,
        d: int,
        L: int,
        K: int,
        r_offsets: List[int],
        padded_l: int,
        U: Optional[torch.Tensor] = None,
    ):
        self.d = d
        self.L = L
        self.K = K
        self.r_offsets = r_offsets
        self.padded_l = padded_l
        self.u_mask, self.b_mask, self.bt_mask = 0, 0, 0
        for l in range(L):  # noqa: E741
            for a in range(d):
                for b in range(d):
                    for m in range(2 * l + 1):
                        if U is None or U[a * d + b, l * l + m] != 0:
                            self.u_mask |= 1 << (
                                d * d * l * l + (a * d + b) * (2 * l + 1) + m
                            )
                            self.b_mask |= 1 << (d * d * l + a * d + b)
                            self.bt_mask |= 1 << (d * d * l + b * d + a)


@triton.jit
def _r_offset(l: tl.constexpr, r_off0, r_off1, r_off2, r_off3, r_off4):  # noqa: E741
    if l == 0:
        return r_off0
    elif l == 1:
        return r_off1
    elif l == 2:
        return r_off2
    elif l == 3:
        return r_off3
    else:
        return r_off4


@triton.jit
def _radial(
    l: tl.constexpr,  # noqa: E741
    col,
    c_mask,
    coords_ptr,
    x,
    s,
    T2_ptr,
    n_u,
    n_s,
    stride_u,
    stride_s,
    x_max,
    T1_ptr,
    n_z,
    stride_z,
    stride_pair,
    S2C: tl.constexpr,
    S2Q: tl.constexpr,
    S1C: tl.constexpr,
    S1Q: tl.constexpr,
    ONE_D: tl.constexpr,
    PAIR: tl.constexpr,
    GRADS: tl.constexpr,
):
    """R_l[col] of one edge, and with GRADS its derivatives: dR/dt_l (twice) for a 1D
    order, (dR/dx, dR/ds) for a 2D one, and (dR/dt, 0) with PAIR, where the edge
    coordinates (x, s) are (t, pair index) and T1, T2 hold the cubic coefficients."""
    if PAIR:
        offset = s.to(tl.int32) * stride_pair
        value, d_dt = _table_cubic_row(
            T1_ptr + offset,
            T2_ptr + offset,
            x,
            col,
            c_mask,
            n_z,
            stride_z,
            S1C,
            S1Q,
            GRADS,
        )
        return value, d_dt, tl.zeros_like(value)
    elif (ONE_D >> l) & 1:
        t = tl.load(coords_ptr + 2 + l)
        value, d_dt = _table_1d_row(
            T1_ptr, t, col, c_mask, n_z, stride_z, S1C, S1Q, GRADS
        )
        return value, d_dt, d_dt
    else:
        return _table_row(
            T2_ptr,
            x,
            s,
            col,
            c_mask,
            n_u,
            n_s,
            stride_u,
            stride_s,
            x_max,
            S2C,
            S2Q,
            GRADS,
        )


@triton.jit
def _zeros(N: tl.constexpr, BLOCK_C: tl.constexpr, dtype: tl.constexpr):
    out = ()
    for _ in tl.static_range(N):
        out = out + (tl.zeros((BLOCK_C,), dtype=dtype),)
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
    for l in tl.static_range(L):  # noqa: E741
        for ab in tl.static_range(P2):
            for m in tl.static_range(2 * l + 1):
                Ut = Ut + (tl.load(U_ptr + ab * P2 + l * l + m),)
    return Ut


@triton.jit
def _harmonics(sh_ptr, L: tl.constexpr):
    """The spherical harmonics Y[l^2 + m] of one edge, for l < L."""
    Y = ()
    for i in tl.static_range(L * L):
        Y = Y + (tl.load(sh_ptr + i),)
    return Y


@triton.jit
def _angular(Y, Ut, L: tl.constexpr, P2: tl.constexpr, U_MASK: tl.constexpr):
    """Angular factors of one edge, B[l * P2 + ab] = sum_m Y[l^2 + m] U[ab, l^2 + m]
    for l < L, with U [P2, P2] the compact-basis image of the spherical harmonics,
    given as by ``_load_U``, over its entries with bit ``P2 l^2 + ab (2l + 1) + m`` of
    U_MASK."""
    B = ()
    for l in tl.static_range(L):  # noqa: E741
        for ab in tl.static_range(P2):
            b = 0.0
            for m in tl.static_range(2 * l + 1):
                if (U_MASK >> (P2 * l * l + ab * (2 * l + 1) + m)) & 1:
                    b += Y[l * l + m] * Ut[P2 * l * l + ab * (2 * l + 1) + m]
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
def _negative_zeros(like):
    """The neutral element of the addition, which the compiler removes from sums."""
    return tl.full(like.shape, -0.0, like.dtype)


@triton.jit
def _radial_matrix(B, R, L: tl.constexpr, D: tl.constexpr, B_MASK: tl.constexpr):
    """A[ab] = sum_l B[l, ab] R_l, over the orders l with bit ``D*D l + ab`` of
    B_MASK."""
    A = ()
    for ab in tl.static_range(D * D):
        a = _negative_zeros(R[0])
        for l in tl.static_range(L):  # noqa: E741
            if (B_MASK >> (l * D * D + ab)) & 1:
                a += B[l * D * D + ab] * R[l]
        A = A + (a,)
    return A


@triton.jit
def _add_matrix_product(acc, A, F, D: tl.constexpr):
    """acc[i * D + k] + sum_j A[i * D + j] F[j * D + k]"""
    P = ()
    for i in tl.static_range(D):
        for k in tl.static_range(D):
            v = acc[i * D + k]
            for j in tl.static_range(D):
                v += A[i * D + j] * F[j * D + k]
            P = P + (v,)
    return P


@triton.jit
def _gate_factor(
    factors_ptr,
    NF,
    gate,
    col,
    c_mask,
    dtype: tl.constexpr,
    PER_PAIR: tl.constexpr,
    SHARE: tl.constexpr,
):
    if PER_PAIR:
        row = gate >> 1
    else:
        row = gate
    return tl.load(
        factors_ptr + row.to(tl.int64) * NF + col // SHARE,
        mask=c_mask & (gate >= 0),
        other=1.0,
    ).to(dtype)


@triton.jit
def _sum_shared(x, c_mask, BLOCK_C: tl.constexpr, SHARE: tl.constexpr):
    if SHARE == 1:
        return x
    else:
        x = tl.where(c_mask, x, 0.0)
        return tl.sum(tl.reshape(x, (BLOCK_C // SHARE, SHARE)), axis=1)


@triton.jit
def _tp_segment_kernel(
    sh_ptr,
    NSH,
    U_ptr,
    T2_ptr,
    n_u,
    n_s,
    stride_u,
    stride_s,
    x_max,
    T1_ptr,
    n_z,
    stride_z,
    stride_pair,
    coords_ptr,
    NC,
    r_off0,
    r_off1,
    r_off2,
    r_off3,
    r_off4,
    F_ptr,
    neighbors_ptr,
    segments_ptr,
    gates_ptr,
    factors_ptr,
    NF,
    out_ptr,
    K,
    scale,
    S2C: tl.constexpr,
    S2Q: tl.constexpr,
    S1C: tl.constexpr,
    S1Q: tl.constexpr,
    ONE_D: tl.constexpr,
    PAIR: tl.constexpr,
    L: tl.constexpr,
    D: tl.constexpr,
    U_MASK: tl.constexpr,
    B_MASK: tl.constexpr,
    GATED: tl.constexpr,
    PER_PAIR: tl.constexpr,
    SHARE: tl.constexpr,
    BLOCK_C: tl.constexpr,
    SPLIT: tl.constexpr,
):
    """out[n, i, k, c] = scale * sum_{e in segment n} sum_j A[e, i, j, c]
    F[neighbor[e], j, k, c], with
    A[e, i, j, c] = sum_l R_l[e, r_off_l + c] B[e, l, i, j]; with GATED, R_l[e] is
    multiplied by the factors [gates[e], (r_off_l + c) // SHARE], where the gate is not
    -1; with PER_PAIR, those of the row gates[e] // 2 (see ``GateIndex``)."""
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
        Y = _harmonics(sh_ptr + e * NSH, L)
        B = _angular(Y, Ut, L, D * D, U_MASK)
        R = ()
        for l in tl.static_range(L):  # noqa: E741
            R_l, _, _ = _radial(
                l,
                _r_offset(l, r_off0, r_off1, r_off2, r_off3, r_off4) + c,
                c_mask,
                coords_ptr + e * NC,
                x,
                s,
                T2_ptr,
                n_u,
                n_s,
                stride_u,
                stride_s,
                x_max,
                T1_ptr,
                n_z,
                stride_z,
                stride_pair,
                S2C,
                S2Q,
                S1C,
                S1Q,
                ONE_D,
                PAIR,
                False,
            )
            if GATED:
                R_l = R_l * _gate_factor(
                    factors_ptr,
                    NF,
                    tl.load(gates_ptr + e),
                    _r_offset(l, r_off0, r_off1, r_off2, r_off3, r_off4) + c,
                    c_mask,
                    R_l.dtype,
                    PER_PAIR,
                    SHARE,
                )
            R = R + (R_l,)
        A = _radial_matrix(B, R, L, D, B_MASK)
        acc = _add_matrix_product(acc, A, F, D)

    for r in tl.static_range(D * D):
        _put(out_ptr + n * (D * D * K) + r * K + c, acc[r] * scale, c_mask, SPLIT)


@triton.jit
def _tp_segment_backward_kernel(
    sh_ptr,
    NSH,
    U_ptr,
    T2_ptr,
    n_u,
    n_s,
    stride_u,
    stride_s,
    x_max,
    T1_ptr,
    n_z,
    stride_z,
    stride_pair,
    coords_ptr,
    NC,
    r_off0,
    r_off1,
    r_off2,
    r_off3,
    r_off4,
    G_ptr,
    H_ptr,
    neighbors_ptr,
    segments_ptr,
    gates_ptr,
    factors_ptr,
    grad_factors_ptr,
    NF,
    grad_h_ptr,
    grad_coords_ptr,
    grad_sh_ptr,
    K,
    scale,
    S2C: tl.constexpr,
    S2Q: tl.constexpr,
    S1C: tl.constexpr,
    S1Q: tl.constexpr,
    ONE_D: tl.constexpr,
    PAIR: tl.constexpr,
    L: tl.constexpr,
    D: tl.constexpr,
    U_MASK: tl.constexpr,
    BT_MASK: tl.constexpr,
    GATED: tl.constexpr,
    PER_PAIR: tl.constexpr,
    SHARE: tl.constexpr,
    BLOCK_C: tl.constexpr,
    SPLIT: tl.constexpr,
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

    With GATED, ``gates`` are those of the reverse edges, whose factors get
    scale * grad R_l R_l, with R_l the radial functions before the factors, summed over
    the SHARE channels of each factor, in the row ``gates[e]`` also with PER_PAIR.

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
        Y = _harmonics(sh_ptr + e * NSH, L)
        B = _angular(Y, Ut, L, D * D, U_MASK)
        # s_l B[e', l]^T
        BsT = ()
        for l in tl.static_range(L):  # noqa: E741
            for a in tl.static_range(D):
                for b in tl.static_range(D):
                    if l % 2 == 1:
                        BsT = BsT + (-B[l * D * D + b * D + a],)
                    else:
                        BsT = BsT + (B[l * D * D + b * D + a],)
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
        for l in tl.static_range(L):  # noqa: E741
            R_l, d1, d2 = _radial(
                l,
                _r_offset(l, r_off0, r_off1, r_off2, r_off3, r_off4) + c,
                c_mask,
                coords_ptr + e * NC,
                x,
                s,
                T2_ptr,
                n_u,
                n_s,
                stride_u,
                stride_s,
                x_max,
                T1_ptr,
                n_z,
                stride_z,
                stride_pair,
                S2C,
                S2Q,
                S1C,
                S1Q,
                ONE_D,
                PAIR,
                True,
            )
            R_table = R_l
            if GATED:
                factor = _gate_factor(
                    factors_ptr,
                    NF,
                    tl.load(gates_ptr + e),
                    _r_offset(l, r_off0, r_off1, r_off2, r_off3, r_off4) + c,
                    c_mask,
                    R_l.dtype,
                    PER_PAIR,
                    SHARE,
                )
                R_l, d1, d2 = R_l * factor, d1 * factor, d2 * factor
            R = R + (R_l,)
            # V[m] = sum_ab U[ab, l^2 + m] dM[ab]: grad Y[l^2 + m] = s_l sum_c R_l V[m],
            # and the gradient of R_l is s_l sum_m Y[l^2 + m] V[m]
            grad_R = _negative_zeros(R_l)
            for m in tl.static_range(2 * l + 1):
                V = _negative_zeros(R_l)
                for ab in tl.static_range(D * D):
                    if (U_MASK >> (D * D * l * l + ab * (2 * l + 1) + m)) & 1:
                        V += Ut[D * D * l * l + ab * (2 * l + 1) + m] * dM[ab]
                g = tl.sum(R_l * V) * scale
                if l % 2 == 1:
                    g = -g
                    grad_R -= Y[l * l + m] * V
                else:
                    grad_R += Y[l * l + m] * V
                y_ptr = grad_sh_ptr + e * NSH + l * l + m
                tl.store(y_ptr, tl.load(y_ptr) + g)
            if GATED:
                gate = tl.load(gates_ptr + e)
                tl.store(
                    grad_factors_ptr
                    + gate.to(tl.int64) * NF
                    + _r_offset(l, r_off0, r_off1, r_off2, r_off3, r_off4) // SHARE
                    + tl.arange(0, BLOCK_C // SHARE),
                    _sum_shared(grad_R * R_table, c_mask, BLOCK_C, SHARE) * scale,
                    mask=(tl.arange(0, BLOCK_C // SHARE) * SHARE < K) & (gate >= 0),
                )
            if (ONE_D >> l) & 1:
                t_ptr = grad_coords_ptr + e * NC + 2 + l
                tl.store(t_ptr, tl.load(t_ptr) + tl.sum(grad_R * d1) * scale)
            else:
                grad_x += grad_R * d1
                if not PAIR:
                    grad_s += grad_R * d2
        x_ptr = grad_coords_ptr + e * NC
        tl.store(x_ptr, tl.load(x_ptr) + tl.sum(grad_x) * scale)
        if not PAIR:
            tl.store(x_ptr + 1, tl.load(x_ptr + 1) + tl.sum(grad_s) * scale)

        A = _radial_matrix(BsT, R, L, D, BT_MASK)
        acc = _add_matrix_product(acc, A, G, D)

    for r in tl.static_range(D * D):
        _put(grad_h_ptr + n * (D * D * K) + r * K + c, acc[r] * scale, c_mask, SPLIT)


def _forward_block(K: int) -> int:
    """Channels per program of the forward kernel, at most four per thread."""
    return min(128, _next_pow2(K))


def _split(index: EdgeIndex) -> int:
    """Programs per atom of the message kernels: enough for ~16 single-warp programs
    per multiprocessor, up to 4."""
    device = index.segments.device
    if device.type != "cuda":
        return 1
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return max(1, min(4, -(-16 * sms // index.n_atoms)))


def _gate_kwargs(index: EdgeIndex) -> dict:
    gates = index.gates
    return {
        "GATED": gates is not None,
        "PER_PAIR": gates is not None and gates.per_pair,
        "SHARE": 1 if gates is None else gates.share,
    }


class EquivariantMessage(torch.autograd.Function):
    """Pooled messages of one equivariant layer, for all feature groups at once.

    Inputs: the layer's radial tables, the edge coordinates ``coords`` [E, NC], the
    spherical harmonics ``sh`` [E, NSH], the matrix ``U`` [d*d, d*d] of each group,
    which maps them to its angular factors, and the (already linearly transformed)
    node features ``h[g]`` [N, d, d, K]. With ``index.gates``, these are followed by
    the ``factors`` of the gates on the radial functions, with the columns of the
    tables, and the tensor that receives their gradient (see ``GateFactors``).
    Output: ``pooled[g]`` [N, d, d, K].
    """

    @staticmethod
    def forward(
        ctx,
        groups: List[GroupSpec],
        index: EdgeIndex,
        scale: float,
        radial: RadialTables,
        Us: List[torch.Tensor],
        coords,
        sh,
        *h,
    ):
        coords, sh = coords.contiguous(), sh.contiguous()
        r_args, r_kwargs = radial.args()
        gated = index.gates is not None
        *h, factors, _ = h if gated else (*h, coords, None)
        gates = index.gates.of_edge if gated else index.neighbors
        gate_kwargs = _gate_kwargs(index)
        outputs = []
        for group, U, h_g in zip(groups, Us, h, strict=True):
            d, K = group.d, group.K
            if K == 0:
                outputs.append(h_g.new_zeros(h_g.shape))
                continue
            split = _split(index)
            out = (torch.empty if split == 1 else torch.zeros)(
                (index.n_atoms, d, d, K), device=h_g.device, dtype=h_g.dtype
            )
            block_c = _forward_block(K)
            _tp_segment_kernel[(index.n_atoms, triton.cdiv(K, block_c), split)](
                sh,
                sh.shape[1],
                U,
                *r_args,
                coords,
                coords.shape[1],
                *_r_offsets(group.r_offsets),
                h_g.contiguous(),
                index.neighbors,
                index.segments,
                gates,
                factors,
                factors.shape[1],
                out,
                K,
                scale / d**0.5,
                **r_kwargs,
                L=group.L,
                D=d,
                U_MASK=group.u_mask,
                B_MASK=group.b_mask,
                **gate_kwargs,
                BLOCK_C=block_c,
                SPLIT=split,
                num_warps=1,
            )
            outputs.append(out)
        ctx.groups, ctx.index, ctx.scale = groups, index, scale
        ctx.radial, ctx.Us = radial, Us
        ctx.save_for_backward(coords, sh, factors, *h)
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outputs):
        coords, sh, factors, *h = ctx.saved_tensors
        groups, index = ctx.groups, ctx.index
        gated = index.gates is not None
        gates = index.gates.of_reverse_edge if gated else index.neighbors
        gate_kwargs = _gate_kwargs(index)
        grad_factors = (
            coords.new_empty(index.gates.gradient_rows, factors.shape[1])
            if gated
            else factors
        )
        r_args, r_kwargs = ctx.radial.args()
        grad_coords = torch.zeros_like(coords)
        grad_sh = torch.zeros_like(sh)
        grad_h = []
        for group, U, h_g, G in zip(groups, ctx.Us, h, grad_outputs, strict=True):
            d, K = group.d, group.K
            if K == 0:
                grad_h.append(torch.zeros_like(h_g))
                continue
            split = _split(index)
            grad_h_g = (torch.empty_like if split == 1 else torch.zeros_like)(h_g)
            _tp_segment_backward_kernel[(index.n_atoms, split)](
                sh,
                sh.shape[1],
                U,
                *r_args,
                coords,
                coords.shape[1],
                *_r_offsets(group.r_offsets),
                G.contiguous(),
                h_g.contiguous(),
                index.neighbors,
                index.segments,
                gates,
                factors,
                grad_factors,
                factors.shape[1],
                grad_h_g,
                grad_coords,
                grad_sh,
                K,
                ctx.scale / d**0.5,
                **r_kwargs,
                L=group.L,
                D=d,
                U_MASK=group.u_mask,
                BT_MASK=group.bt_mask,
                **gate_kwargs,
                BLOCK_C=_next_pow2(K),
                SPLIT=split,
                num_warps=1,
            )
            grad_h.append(grad_h_g)
        if gated:
            grad_h += [None, grad_factors]
        return (None, None, None, None, None, grad_coords, grad_sh, *grad_h)


@triton.jit
def _density_radial(
    p,
    q,
    col,
    c_mask,
    T_ptr,
    T2_ptr,
    n_a,
    n_b,
    stride_a,
    stride_b,
    x_max,
    STRIDE_C: tl.constexpr,
    STRIDE_Q: tl.constexpr,
    ONE_D: tl.constexpr,
    PAIR: tl.constexpr,
    GRADS: tl.constexpr,
):
    """R[col] at 1D coordinate t = p, at 2D coordinates (x, s) = (p, q), or with PAIR
    at t = p in the cubic coefficients (T, T2) of pair q, stride_b apart."""
    if PAIR:
        offset = q.to(tl.int32) * stride_b
        value, d_dt = _table_cubic_row(
            T_ptr + offset,
            T2_ptr + offset,
            p,
            col,
            c_mask,
            n_a,
            stride_a,
            STRIDE_C,
            STRIDE_Q,
            GRADS,
        )
        return value, d_dt, d_dt
    elif ONE_D:
        value, d_dt = _table_1d_row(
            T_ptr, p, col, c_mask, n_a, stride_a, STRIDE_C, STRIDE_Q, GRADS
        )
        return value, d_dt, d_dt
    else:
        return _table_row(
            T_ptr,
            p,
            q,
            col,
            c_mask,
            n_a,
            n_b,
            stride_a,
            stride_b,
            x_max,
            STRIDE_C,
            STRIDE_Q,
            GRADS,
        )


@triton.jit
def _density_segment_kernel(
    Y_ptr,
    Y_stride,
    T_ptr,
    T2_ptr,
    n_a,
    n_b,
    stride_a,
    stride_b,
    x_max,
    p_ptr,
    q_ptr,
    P_stride,
    col0,
    W_ptr,
    neighbors_ptr,
    segments_ptr,
    out_ptr,
    K,
    STRIDE_C: tl.constexpr,
    STRIDE_Q: tl.constexpr,
    ONE_D: tl.constexpr,
    PAIR: tl.constexpr,
    M: tl.constexpr,
    MP: tl.constexpr,
    BLOCK_C: tl.constexpr,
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
            tl.load(p_ptr + e * P_stride),
            tl.load(q_ptr + e * P_stride),
            col0 + c,
            c_mask,
            T_ptr,
            T2_ptr,
            n_a,
            n_b,
            stride_a,
            stride_b,
            x_max,
            STRIDE_C,
            STRIDE_Q,
            ONE_D,
            PAIR,
            False,
        )
        W = tl.load(W_ptr + nbr * K + c, mask=c_mask, other=0.0)
        Y = tl.load(Y_ptr + e * Y_stride + m, mask=m_mask, other=0.0)
        acc += Y[:, None] * (R * W)[None, :]
    tl.store(
        out_ptr + n * (M * K) + m[:, None] * K + c[None, :],
        acc,
        mask=m_mask[:, None] & c_mask[None, :],
    )


@triton.jit
def _density_edge_backward_kernel(
    Y_ptr,
    Y_stride,
    T_ptr,
    T2_ptr,
    n_a,
    n_b,
    stride_a,
    stride_b,
    x_max,
    p_ptr,
    q_ptr,
    P_stride,
    col0,
    W_ptr,
    G_ptr,
    centers_ptr,
    neighbors_ptr,
    grad_Y_ptr,
    grad_p_ptr,
    grad_q_ptr,
    count_ptr,
    K,
    STRIDE_C: tl.constexpr,
    STRIDE_Q: tl.constexpr,
    ONE_D: tl.constexpr,
    PAIR: tl.constexpr,
    M: tl.constexpr,
    MP: tl.constexpr,
    EDGES_PER_PROGRAM: tl.constexpr,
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
            tl.load(p_ptr + e * P_stride),
            tl.load(q_ptr + e * P_stride),
            col0 + c,
            c_mask,
            T_ptr,
            T2_ptr,
            n_a,
            n_b,
            stride_a,
            stride_b,
            x_max,
            STRIDE_C,
            STRIDE_Q,
            ONE_D,
            PAIR,
            True,
        )
        W = tl.load(W_ptr + nbr * K + c, mask=c_mask, other=0.0)
        Y = tl.load(Y_ptr + e * Y_stride + m, mask=m_mask, other=0.0)
        G = tl.load(
            G_ptr + ctr * (M * K) + m[:, None] * K + c[None, :],
            mask=m_mask[:, None] & c_mask[None, :],
            other=0.0,
        )
        grad_R = tl.sum(Y[:, None] * G, axis=0) * W
        tl.store(
            grad_Y_ptr + e * Y_stride + m,
            tl.sum((R * W)[None, :] * G, axis=1),
            mask=m_mask & valid,
        )
        gp = grad_p_ptr + e * P_stride
        tl.store(gp, tl.load(gp) + tl.sum(grad_R * d1), mask=valid)
        if not ONE_D:
            gq = grad_q_ptr + e * P_stride
            tl.store(gq, tl.load(gq) + tl.sum(grad_R * d2), mask=valid)


def _density_table_args(table, pair: bool = False):
    """A [n_u, n_s, 4, C] table in (x, s), a [n_z - 1, 4, C] table in t, or with
    ``pair`` the cubic coefficients ((c0, c1), (c2, c3)) in t, each [P, n_r - 1, 2, C].
    """
    if pair:
        table, table_23 = table
        args = (
            table,
            table_23,
            table.shape[1] + 1,
            1,
            table.stride(1),
            table.stride(0),
            X_MAX,
        )
        kwargs = {"STRIDE_C": table.stride(3), "STRIDE_Q": table.stride(2)}
        return args, {**kwargs, "ONE_D": True, "PAIR": True}
    if table.dim() == 3:
        args = (table, table, table.shape[0] + 1, 1, table.stride(0), 0, X_MAX)
        kwargs = {"STRIDE_C": table.stride(2), "STRIDE_Q": table.stride(1)}
        return args, {**kwargs, "ONE_D": True, "PAIR": False}
    args = (
        table,
        table,
        table.shape[0],
        table.shape[1],
        table.stride(0),
        table.stride(1),
        X_MAX,
    )
    kwargs = {"STRIDE_C": table.stride(3), "STRIDE_Q": table.stride(2)}
    return args, {**kwargs, "ONE_D": False, "PAIR": False}


def _density_forward(
    index: EdgeIndex, table, col0: int, Y, p, q, W, pair: bool = False
):
    """Strided views Y [E, M], p and q [E] (q unused with a 1D table)."""
    M, K = Y.shape[1], W.shape[1]
    out = torch.empty((index.n_atoms, M, K), device=Y.device, dtype=Y.dtype)
    block_c = min(32, _next_pow2(K))
    t_args, t_kwargs = _density_table_args(table, pair)
    _density_segment_kernel[(index.n_atoms, triton.cdiv(K, block_c))](
        Y,
        Y.stride(0),
        *t_args,
        p,
        q,
        p.stride(0),
        col0,
        W,
        index.neighbors,
        index.segments,
        out,
        K,
        **t_kwargs,
        M=M,
        MP=_next_pow2(M),
        BLOCK_C=block_c,
        num_warps=1,
    )
    return out


def _density_backward(
    index: EdgeIndex,
    table,
    col0: int,
    Y,
    p,
    q,
    W,
    G,
    grad_Y,
    grad_p,
    grad_q,
    pair: bool = False,
):
    """Gradients into views laid out as Y, p and q; those of p and q are added."""
    M, K = Y.shape[1], W.shape[1]
    t_args, t_kwargs = _density_table_args(table, pair)
    edges_per_program = 4
    _density_edge_backward_kernel[(triton.cdiv(len(Y), edges_per_program),)](
        Y,
        Y.stride(0),
        *t_args,
        p,
        q,
        p.stride(0),
        col0,
        W,
        G.contiguous(),
        index.centers,
        index.neighbors,
        grad_Y,
        grad_p,
        grad_q,
        index.segments[-1:],
        K,
        **t_kwargs,
        M=M,
        MP=_next_pow2(M),
        EDGES_PER_PROGRAM=edges_per_program,
        BLOCK_C=_next_pow2(K),
        num_warps=1,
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
        _density_backward(
            ctx.index, table, ctx.col0, Y, x, s, W, G, grad_Y, grad_x, grad_s
        )
        return None, None, None, grad_Y, grad_x, None if ctx.one_d else grad_s, None


@triton.jit
def _pick(l: tl.constexpr, a0, a1, a2, a3, a4):  # noqa: E741
    if l == 0:
        return a0
    elif l == 1:
        return a1
    elif l == 2:
        return a2
    elif l == 3:
        return a3
    else:
        return a4


@triton.jit
def _density_kernel(
    sh_ptr,
    NSH,
    T2_ptr,
    n_u,
    n_s,
    stride_u,
    stride_s,
    x_max,
    T1_ptr,
    n_z,
    stride_z,
    stride_pair,
    coords_ptr,
    NC,
    r_off0,
    r_off1,
    r_off2,
    r_off3,
    r_off4,
    W0_ptr,
    W1_ptr,
    W2_ptr,
    W3_ptr,
    W4_ptr,
    neighbors_ptr,
    segments_ptr,
    out0_ptr,
    out1_ptr,
    out2_ptr,
    out3_ptr,
    out4_ptr,
    S2C: tl.constexpr,
    S2Q: tl.constexpr,
    S1C: tl.constexpr,
    S1Q: tl.constexpr,
    ONE_D: tl.constexpr,
    PAIR: tl.constexpr,
    L: tl.constexpr,
    KS: tl.constexpr,
    WEIGHTED: tl.constexpr,
    PART: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """out_l[n, m, c] = sum_{e in segment n} Y[e, l^2 + m] R_l[e, r_off_l + c]
    W_l[neighbor[e], c] (without W_l unless WEIGHTED), for the channels c of block PART
    of the orders l < L that have them; order l has ``(KS >> 16 l) & 0xFFFF``
    channels."""
    n = tl.program_id(0)
    c = PART * BLOCK_C + tl.arange(0, BLOCK_C)
    start = tl.load(segments_ptr + n)
    end = tl.load(segments_ptr + n + 1)
    acc = _zeros(L * L, BLOCK_C, out0_ptr.dtype.element_ty)
    for e in range(start, end):
        nbr = tl.load(neighbors_ptr + e)
        x = tl.load(coords_ptr + e * NC)
        s = tl.load(coords_ptr + e * NC + 1)
        updated = ()
        for l in tl.static_range(L):  # noqa: E741
            if PART * BLOCK_C < ((KS >> (16 * l)) & 0xFFFF):
                c_mask = c < ((KS >> (16 * l)) & 0xFFFF)
                R, _, _ = _radial(
                    l,
                    _r_offset(l, r_off0, r_off1, r_off2, r_off3, r_off4) + c,
                    c_mask,
                    coords_ptr + e * NC,
                    x,
                    s,
                    T2_ptr,
                    n_u,
                    n_s,
                    stride_u,
                    stride_s,
                    x_max,
                    T1_ptr,
                    n_z,
                    stride_z,
                    stride_pair,
                    S2C,
                    S2Q,
                    S1C,
                    S1Q,
                    ONE_D,
                    PAIR,
                    False,
                )
                RW = R
                if WEIGHTED:
                    RW = R * tl.load(
                        _pick(l, W0_ptr, W1_ptr, W2_ptr, W3_ptr, W4_ptr)
                        + nbr * ((KS >> (16 * l)) & 0xFFFF)
                        + c,
                        mask=c_mask,
                        other=0.0,
                    )
                for m in tl.static_range(2 * l + 1):
                    updated = updated + (
                        acc[l * l + m] + tl.load(sh_ptr + e * NSH + l * l + m) * RW,
                    )
            else:
                for m in tl.static_range(2 * l + 1):
                    updated = updated + (acc[l * l + m],)
        acc = updated
    for l in tl.static_range(L):  # noqa: E741
        if PART * BLOCK_C < ((KS >> (16 * l)) & 0xFFFF):
            out = _pick(l, out0_ptr, out1_ptr, out2_ptr, out3_ptr, out4_ptr) + n * (
                (2 * l + 1) * ((KS >> (16 * l)) & 0xFFFF)
            )
            for m in tl.static_range(2 * l + 1):
                tl.store(
                    out + m * ((KS >> (16 * l)) & 0xFFFF) + c,
                    acc[l * l + m],
                    mask=c < ((KS >> (16 * l)) & 0xFFFF),
                )


@triton.jit
def _density_backward_kernel(
    sh_ptr,
    NSH,
    T2_ptr,
    n_u,
    n_s,
    stride_u,
    stride_s,
    x_max,
    T1_ptr,
    n_z,
    stride_z,
    stride_pair,
    coords_ptr,
    NC,
    r_off0,
    r_off1,
    r_off2,
    r_off3,
    r_off4,
    W0_ptr,
    W1_ptr,
    W2_ptr,
    W3_ptr,
    W4_ptr,
    neighbors_ptr,
    segments_ptr,
    G0_ptr,
    G1_ptr,
    G2_ptr,
    G3_ptr,
    G4_ptr,
    grad_sh_ptr,
    grad_coords_ptr,
    S2C: tl.constexpr,
    S2Q: tl.constexpr,
    S1C: tl.constexpr,
    S1Q: tl.constexpr,
    ONE_D: tl.constexpr,
    PAIR: tl.constexpr,
    L: tl.constexpr,
    KS: tl.constexpr,
    WEIGHTED: tl.constexpr,
    PART: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Backward of ``_density_kernel``, for the same channels: the gradients of the
    edges of atom n, which only depend on the gradients G_l of its densities, are
    written to grad_sh and grad_coords by the first block of channels (PART = 0), and
    added to them by the others."""
    n = tl.program_id(0)
    c = PART * BLOCK_C + tl.arange(0, BLOCK_C)
    start = tl.load(segments_ptr + n)
    end = tl.load(segments_ptr + n + 1)
    G = ()
    for l in tl.static_range(L):  # noqa: E741
        for m in tl.static_range(2 * l + 1):
            if PART * BLOCK_C < ((KS >> (16 * l)) & 0xFFFF):
                G = G + (
                    tl.load(
                        _pick(l, G0_ptr, G1_ptr, G2_ptr, G3_ptr, G4_ptr)
                        + n * ((2 * l + 1) * ((KS >> (16 * l)) & 0xFFFF))
                        + m * ((KS >> (16 * l)) & 0xFFFF)
                        + c,
                        mask=c < ((KS >> (16 * l)) & 0xFFFF),
                        other=0.0,
                    ),
                )
            else:
                G = G + (0.0,)
    for e in range(start, end):
        nbr = tl.load(neighbors_ptr + e)
        x = tl.load(coords_ptr + e * NC)
        s = tl.load(coords_ptr + e * NC + 1)
        grad_x = tl.zeros((BLOCK_C,), dtype=coords_ptr.dtype.element_ty)
        grad_s = tl.zeros((BLOCK_C,), dtype=coords_ptr.dtype.element_ty)
        for l in tl.static_range(L):  # noqa: E741
            if PART * BLOCK_C < ((KS >> (16 * l)) & 0xFFFF):
                c_mask = c < ((KS >> (16 * l)) & 0xFFFF)
                R, d1, d2 = _radial(
                    l,
                    _r_offset(l, r_off0, r_off1, r_off2, r_off3, r_off4) + c,
                    c_mask,
                    coords_ptr + e * NC,
                    x,
                    s,
                    T2_ptr,
                    n_u,
                    n_s,
                    stride_u,
                    stride_s,
                    x_max,
                    T1_ptr,
                    n_z,
                    stride_z,
                    stride_pair,
                    S2C,
                    S2Q,
                    S1C,
                    S1Q,
                    ONE_D,
                    PAIR,
                    True,
                )
                RW = R
                if WEIGHTED:
                    W = tl.load(
                        _pick(l, W0_ptr, W1_ptr, W2_ptr, W3_ptr, W4_ptr)
                        + nbr * ((KS >> (16 * l)) & 0xFFFF)
                        + c,
                        mask=c_mask,
                        other=0.0,
                    )
                    RW = R * W
                grad_R = tl.zeros((BLOCK_C,), dtype=coords_ptr.dtype.element_ty)
                for m in tl.static_range(2 * l + 1):
                    y_ptr = grad_sh_ptr + e * NSH + l * l + m
                    grad_R += tl.load(sh_ptr + e * NSH + l * l + m) * G[l * l + m]
                    g = tl.sum(RW * G[l * l + m])
                    if PART > 0:
                        g += tl.load(y_ptr)
                    tl.store(y_ptr, g)
                if WEIGHTED:
                    grad_R = grad_R * W
                if PAIR:
                    grad_x += grad_R * d1
                elif (ONE_D >> l) & 1:
                    t_ptr = grad_coords_ptr + e * NC + 2 + l
                    g = tl.sum(grad_R * d1)
                    if PART > 0:
                        g += tl.load(t_ptr)
                    tl.store(t_ptr, g)
                else:
                    grad_x += grad_R * d1
                    grad_s += grad_R * d2
        x_ptr = grad_coords_ptr + e * NC
        g = tl.sum(grad_x)
        if PART > 0:
            g += tl.load(x_ptr)
        tl.store(x_ptr, g)
        if not PAIR:
            g = tl.sum(grad_s)
            if PART > 0:
                g += tl.load(x_ptr + 1)
            tl.store(x_ptr + 1, g)


def _list5(values):
    return list(values) + [values[0]] * (5 - len(values))


class InvariantDensity(torch.autograd.Function):
    """The densities of all orders l of the first message-passing layer, read in
    place from the spherical harmonics ``sh`` [E, NSH] and the coordinates ``coords``
    [E, NC] (see ``EquivariantMessage``); R_l, with ``K[l]`` channels, comes from the
    radial table of order l at column ``offsets[l]``, and is multiplied by the
    constant weights ``W[l]`` of the neighbors, if given."""

    @staticmethod
    def forward(
        ctx,
        index: EdgeIndex,
        radial: RadialTables,
        offsets: List[int],
        K: List[int],
        sh,
        coords,
        *W,
    ):
        sh, coords = sh.contiguous(), coords.contiguous()
        W = [w.contiguous() for w in W]
        outputs = [
            sh.new_empty((index.n_atoms, 2 * l + 1, k))
            for l, k in enumerate(K)  # noqa: E741
        ]
        r_args, r_kwargs = radial.args()
        block_c = min(128, _next_pow2(max(K)))
        for part in range(triton.cdiv(max(K), block_c)):
            _density_kernel[(index.n_atoms,)](
                sh,
                sh.shape[1],
                *r_args,
                coords,
                coords.shape[1],
                *_r_offsets(offsets),
                *_list5(W or [sh]),
                index.neighbors,
                index.segments,
                *_list5(outputs),
                **r_kwargs,
                L=len(K),
                KS=_pack(K),
                WEIGHTED=len(W) > 0,
                PART=part,
                BLOCK_C=block_c,
                num_warps=1,
            )
        ctx.index, ctx.radial, ctx.offsets, ctx.K = index, radial, offsets, K
        ctx.save_for_backward(sh, coords, *W)
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outputs):
        sh, coords, *W = ctx.saved_tensors
        K = ctx.K
        grad_sh = torch.zeros_like(sh)
        grad_coords = torch.zeros_like(coords)
        r_args, r_kwargs = ctx.radial.args()
        block_c = min(128, _next_pow2(max(K)))
        for part in range(triton.cdiv(max(K), block_c)):
            _density_backward_kernel[(ctx.index.n_atoms,)](
                sh,
                sh.shape[1],
                *r_args,
                coords,
                coords.shape[1],
                *_r_offsets(ctx.offsets),
                *_list5(W or [sh]),
                ctx.index.neighbors,
                ctx.index.segments,
                *_list5([g.contiguous() for g in grad_outputs]),
                grad_sh,
                grad_coords,
                **r_kwargs,
                L=len(K),
                KS=_pack(K),
                WEIGHTED=len(W) > 0,
                PART=part,
                BLOCK_C=block_c,
                num_warps=1,
            )
        return (None, None, None, None, grad_sh, grad_coords, *[None] * len(W))


def _pack(K: List[int]) -> int:
    """The numbers of channels of the orders, 16 bits each."""
    return sum(k << (16 * l) for l, k in enumerate(K))  # noqa: E741
