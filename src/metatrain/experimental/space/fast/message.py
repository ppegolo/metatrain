"""Fused message-passing kernels: gather -> tensor product -> segmented sum.

Edges are sorted by center, so that ``segments[n]:segments[n + 1]`` are the edges of
atom ``n`` and each output row is written by exactly one program, without atomics.
"""

from typing import Dict, List, Tuple

import torch
import triton
import triton.language as tl


class EdgeIndex:
    """Segment pointers for a center-sorted edge list.

    The list must be a full neighbor list (each edge i -> j has its reverse j -> i):
    the backward pass to the neighbor features runs over the reverse edges, in the
    same center-sorted order as the forward pass.
    """

    def __init__(self, centers: torch.Tensor, neighbors: torch.Tensor, n_atoms: int):
        self.centers = centers.to(torch.int32).contiguous()
        self.neighbors = neighbors.to(torch.int32).contiguous()
        self.n_atoms = n_atoms
        self.segments = _segments(centers, n_atoms)


def _segments(index: torch.Tensor, n: int) -> torch.Tensor:
    segments = torch.zeros(n + 1, device=index.device, dtype=torch.int32)
    segments[1:] = torch.cumsum(torch.bincount(index, minlength=n), 0)
    return segments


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
def _tp_segment_kernel(
    B_ptr, R_ptr, r_stride, r_off0, r_off1, r_off2, r_off3, F_ptr, neighbors_ptr,
    segments_ptr, out_ptr, K, scale,
    L: tl.constexpr, D: tl.constexpr, D2: tl.constexpr, TRANSPOSE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """out[n, i, k, c] = scale * sum_{e in segment n} sum_l R_l[e, c]
    * sum_j B[e, l, i, j] * F[neighbor[e], j, k, c]

    With TRANSPOSE, B[e, l, i, j] is replaced by (-1)^l B[e, l, j, i]: the angular
    factor of the reverse edge, transposed."""
    n = tl.program_id(0)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < K
    ik = tl.arange(0, D2)
    i = ik // D
    k = ik % D
    ik_mask = ik < D * D
    start = tl.load(segments_ptr + n)
    end = tl.load(segments_ptr + n + 1)

    f_mask = ik_mask[:, None] & c_mask[None, :]
    acc = tl.zeros((D2, BLOCK_C), dtype=out_ptr.dtype.element_ty)
    for e in range(start, end):
        src = tl.load(neighbors_ptr + e)
        for l in tl.static_range(L):
            r_off = _r_offset(l, r_off0, r_off1, r_off2, r_off3)
            R = tl.load(R_ptr + e * r_stride + r_off + c, mask=c_mask, other=0.0)
            for j in tl.static_range(D):
                if TRANSPOSE:
                    b_idx = j * D + i
                else:
                    b_idx = i * D + j
                Bt = tl.load(B_ptr + e * (L * D * D) + l * D * D + b_idx, mask=ik_mask, other=0.0)
                if TRANSPOSE and l % 2 == 1:
                    Bt = -Bt
                Ft = tl.load(
                    F_ptr + src * (D * D * K) + (j * D + k)[:, None] * K + c[None, :],
                    mask=f_mask, other=0.0,
                )
                acc += Bt[:, None] * R[None, :] * Ft

    out_mask = ik_mask[:, None] & c_mask[None, :]
    tl.store(out_ptr + n * (D * D * K) + ik[:, None] * K + c[None, :], acc * scale, mask=out_mask)


@triton.jit
def _tp_edge_backward_kernel(
    B_ptr, R_ptr, r_stride, r_off0, r_off1, r_off2, r_off3, G_ptr, H_ptr, centers_ptr,
    neighbors_ptr, grad_R_ptr, grad_B_ptr, E, K, scale,
    L: tl.constexpr, D: tl.constexpr, D2: tl.constexpr,
    EDGES_PER_PROGRAM: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """With dM[e, i, j, c] = sum_k G[center, i, k, c] H[neighbor, j, k, c]:
    grad_R[e, r_off_l + c] = scale * sum_ij B[e, l, i, j] dM[e, i, j, c]
    grad_B[e, l, i, j] = scale * sum_c R_l[e, c] dM[e, i, j, c]

    BLOCK_C must cover all K channels."""
    ij = tl.arange(0, D2)
    i = ij // D
    j = ij % D
    ij_mask = ij < D * D
    c = tl.arange(0, BLOCK_C)
    c_mask = c < K
    f_mask = ij_mask[:, None] & c_mask[None, :]
    for t in range(EDGES_PER_PROGRAM):
        e = tl.program_id(0) * EDGES_PER_PROGRAM + t
        valid = e < E
        e = tl.minimum(e, E - 1)
        ctr = tl.load(centers_ptr + e)
        nbr = tl.load(neighbors_ptr + e)
        dM = tl.zeros((D2, BLOCK_C), dtype=G_ptr.dtype.element_ty)
        for k in tl.static_range(D):
            Gt = tl.load(G_ptr + ctr * (D * D * K) + (i * D + k)[:, None] * K + c[None, :], mask=f_mask, other=0.0)
            Ht = tl.load(H_ptr + nbr * (D * D * K) + (j * D + k)[:, None] * K + c[None, :], mask=f_mask, other=0.0)
            dM += Gt * Ht
        for l in tl.static_range(L):
            r_off = _r_offset(l, r_off0, r_off1, r_off2, r_off3)
            Bt = tl.load(B_ptr + e * (L * D * D) + l * D * D + ij, mask=ij_mask, other=0.0)
            R = tl.load(R_ptr + e * r_stride + r_off + c, mask=c_mask, other=0.0)
            grad_R = tl.sum(Bt[:, None] * dM, axis=0)
            tl.store(grad_R_ptr + e * r_stride + r_off + c, grad_R * scale, mask=c_mask & valid)
            grad_B = tl.sum(R[None, :] * dM, axis=1)
            tl.store(grad_B_ptr + e * (L * D * D) + l * D * D + ij, grad_B * scale, mask=ij_mask & valid)


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _r_offsets(offsets: List[int]) -> List[int]:
    return offsets + [0] * (4 - len(offsets))


class GroupSpec:
    """One feature group of the compact basis: ``d x d`` matrices with ``K`` channels,
    built from orders ``l = 0..L-1``; ``r_offsets[l]`` is the column of its channels
    in the layer's radial tensor and ``padded_l`` selects the angular factor."""

    def __init__(self, d: int, L: int, K: int, r_offsets: List[int], padded_l: int):
        self.d = d
        self.L = L
        self.K = K
        self.r_offsets = r_offsets
        self.padded_l = padded_l


def _launch_segment(B, R, F, index: EdgeIndex, group: GroupSpec, scale, transpose):
    d, K = group.d, group.K
    out = torch.empty((index.n_atoms, d, d, K), device=F.device, dtype=F.dtype)
    block_c = min(64, _next_pow2(K))
    grid = (index.n_atoms, triton.cdiv(K, block_c))
    _tp_segment_kernel[grid](
        B, R, R.stride(0), *_r_offsets(group.r_offsets), F, index.neighbors,
        index.segments, out,
        K, scale, L=group.L, D=d, D2=_next_pow2(d * d), TRANSPOSE=transpose,
        BLOCK_C=block_c,
    )
    return out


class EquivariantMessage(torch.autograd.Function):
    """Pooled messages of one equivariant layer, for all feature groups at once.

    Inputs: radial tensor of the layer ``R`` [E, C], the angular factors ``B[padded_l]``
    [E, L, d*d] and the (already linearly transformed) node features ``h[g]``
    [N, d, d, K]. Output: ``pooled[g]`` [N, d, d, K].
    """

    @staticmethod
    def forward(ctx, groups: List[GroupSpec], index: EdgeIndex, scale: float, R, B_keys, *tensors):
        n_B = len(B_keys)
        B_dict = dict(zip(B_keys, tensors[:n_B]))
        h = tensors[n_B:]
        outputs = []
        for group, h_g in zip(groups, h):
            if group.K == 0:
                outputs.append(h_g.new_zeros(h_g.shape))
                continue
            s = scale / group.d**0.5
            outputs.append(
                _launch_segment(
                    B_dict[group.padded_l][:, : group.L].contiguous(), R, h_g.contiguous(),
                    index, group, s, transpose=False,
                )
            )
        ctx.groups, ctx.index, ctx.scale, ctx.B_keys = groups, index, scale, B_keys
        ctx.save_for_backward(R, *tensors)
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outputs):
        R, *tensors = ctx.saved_tensors
        groups, index, B_keys = ctx.groups, ctx.index, ctx.B_keys
        n_B = len(B_keys)
        B_dict = dict(zip(B_keys, tensors[:n_B]))
        h = tensors[n_B:]
        E = R.shape[0]

        # every column of R belongs to exactly one group and l, and is written once
        grad_R = torch.empty_like(R)
        grad_B = {key: torch.zeros_like(B) for key, B in B_dict.items()}
        grad_h = []
        for group, h_g, G in zip(groups, h, grad_outputs):
            if group.K == 0:
                grad_h.append(torch.zeros_like(h_g))
                continue
            d, L = group.d, group.L
            s = ctx.scale / d**0.5
            B = B_dict[group.padded_l][:, :L].contiguous()
            G = G.contiguous()
            # dL/dh[n] sums over the edges with neighbor n, i.e. over the reverse
            # edges of the edges centered on n, which have the same radial part
            grad_h.append(_launch_segment(B, R, G, index, group, s, transpose=True))
            grad_B_g = torch.empty((E, L, d * d), device=R.device, dtype=R.dtype)
            edges_per_program = 4
            _tp_edge_backward_kernel[(triton.cdiv(E, edges_per_program),)](
                B, R, R.stride(0), *_r_offsets(group.r_offsets), G, h_g.contiguous(),
                index.centers, index.neighbors, grad_R, grad_B_g, E, group.K, s,
                L=L, D=d, D2=_next_pow2(d * d), EDGES_PER_PROGRAM=edges_per_program,
                BLOCK_C=_next_pow2(group.K),
            )
            grad_B[group.padded_l][:, :L] += grad_B_g

        return (None, None, None, grad_R, None, *[grad_B[k] for k in B_keys], *grad_h)


@triton.jit
def _density_segment_kernel(
    Y_ptr, Q_ptr, segments_ptr, out_ptr, K, M: tl.constexpr, MP: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """out[n, m, c] = sum_{e in segment n} Y[e, m] Q[e, c]"""
    n = tl.program_id(0)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < K
    m = tl.arange(0, MP)
    m_mask = m < M
    start = tl.load(segments_ptr + n)
    end = tl.load(segments_ptr + n + 1)
    acc = tl.zeros((MP, BLOCK_C), dtype=out_ptr.dtype.element_ty)
    for e in range(start, end):
        Y = tl.load(Y_ptr + e * M + m, mask=m_mask, other=0.0)
        Q = tl.load(Q_ptr + e * K + c, mask=c_mask, other=0.0)
        acc += Y[:, None] * Q[None, :]
    tl.store(out_ptr + n * (M * K) + m[:, None] * K + c[None, :], acc, mask=m_mask[:, None] & c_mask[None, :])


@triton.jit
def _density_edge_backward_kernel(
    Y_ptr, Q_ptr, G_ptr, centers_ptr, grad_Y_ptr, grad_Q_ptr, E, K,
    M: tl.constexpr, MP: tl.constexpr, EDGES_PER_PROGRAM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """grad_Q[e, c] = sum_m Y[e, m] G[center, m, c];
    grad_Y[e, m] = sum_c Q[e, c] G[center, m, c]. BLOCK_C must cover all K channels."""
    m = tl.arange(0, MP)
    m_mask = m < M
    c = tl.arange(0, BLOCK_C)
    c_mask = c < K
    for t in range(EDGES_PER_PROGRAM):
        e = tl.program_id(0) * EDGES_PER_PROGRAM + t
        valid = e < E
        e = tl.minimum(e, E - 1)
        ctr = tl.load(centers_ptr + e)
        Y = tl.load(Y_ptr + e * M + m, mask=m_mask, other=0.0)
        Q = tl.load(Q_ptr + e * K + c, mask=c_mask, other=0.0)
        G = tl.load(
            G_ptr + ctr * (M * K) + m[:, None] * K + c[None, :],
            mask=m_mask[:, None] & c_mask[None, :], other=0.0,
        )
        tl.store(grad_Q_ptr + e * K + c, tl.sum(Y[:, None] * G, axis=0), mask=c_mask & valid)
        tl.store(grad_Y_ptr + e * M + m, tl.sum(Q[None, :] * G, axis=1), mask=m_mask & valid)


class Density(torch.autograd.Function):
    """density[n, m, c] = sum over the edges e of center n of Y[e, m] Q[e, c]."""

    @staticmethod
    def forward(ctx, index: EdgeIndex, Y, Q):
        Y, Q = Y.contiguous(), Q.contiguous()
        M, K = Y.shape[1], Q.shape[1]
        out = torch.empty((index.n_atoms, M, K), device=Q.device, dtype=Q.dtype)
        block_c = min(64, _next_pow2(K))
        _density_segment_kernel[(index.n_atoms, triton.cdiv(K, block_c))](
            Y, Q, index.segments, out, K, M=M, MP=_next_pow2(M), BLOCK_C=block_c,
        )
        ctx.index = index
        ctx.save_for_backward(Y, Q)
        return out

    @staticmethod
    def backward(ctx, G):
        Y, Q = ctx.saved_tensors
        E, M = Y.shape
        K = Q.shape[1]
        grad_Y = torch.empty_like(Y)
        grad_Q = torch.empty_like(Q)
        edges_per_program = 4
        _density_edge_backward_kernel[(triton.cdiv(E, edges_per_program),)](
            Y, Q, G.contiguous(), ctx.index.centers, grad_Y, grad_Q, E, K,
            M=M, MP=_next_pow2(M), EDGES_PER_PROGRAM=edges_per_program,
            BLOCK_C=_next_pow2(K),
        )
        return None, grad_Y, grad_Q
