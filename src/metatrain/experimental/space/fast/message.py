"""Fused message-passing kernels: gather -> tensor product -> segmented sum.

Edges are sorted by center, so that ``segments[n]:segments[n + 1]`` are the edges of
atom ``n`` and each output row is written by exactly one program, without atomics.
"""

from typing import Dict, List, Tuple

import torch
import triton
import triton.language as tl


class EdgeIndex:
    """Center- and neighbor-sorted segment pointers for a center-sorted edge list."""

    def __init__(self, centers: torch.Tensor, neighbors: torch.Tensor, n_atoms: int):
        self.centers = centers.to(torch.int32).contiguous()
        self.neighbors = neighbors.to(torch.int32).contiguous()
        self.n_atoms = n_atoms
        self.center_order = torch.arange(len(centers), device=centers.device, dtype=torch.int32)
        self.center_segments = _segments(centers, n_atoms)
        self.neighbor_order = torch.argsort(neighbors, stable=True).to(torch.int32)
        self.neighbor_segments = _segments(neighbors, n_atoms)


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
    B_ptr, R_ptr, r_stride, r_off0, r_off1, r_off2, r_off3, F_ptr, gather_ptr,
    order_ptr, segments_ptr, out_ptr, K, scale,
    L: tl.constexpr, D: tl.constexpr, D2: tl.constexpr, TRANSPOSE: tl.constexpr,
    BLOCK_E: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """out[n, i, k, c] = scale * sum_{e in segment n} sum_l R_l[e, c]
    * sum_j B[e, l, i, j] * F[gather[e], j, k, c]   (B[e, l, j, i] if TRANSPOSE)"""
    n = tl.program_id(0)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < K
    ik = tl.arange(0, D2)
    i = ik // D
    k = ik % D
    ik_mask = ik < D * D
    start = tl.load(segments_ptr + n)
    end = tl.load(segments_ptr + n + 1)

    acc = tl.zeros((D2, BLOCK_C), dtype=out_ptr.dtype.element_ty)
    for e0 in range(start, end, BLOCK_E):
        idx = e0 + tl.arange(0, BLOCK_E)
        e_mask = idx < end
        e = tl.load(order_ptr + idx, mask=e_mask, other=0)
        src = tl.load(gather_ptr + e, mask=e_mask, other=0)
        ec_mask = e_mask[:, None] & c_mask[None, :]
        b_mask = e_mask[:, None] & ik_mask[None, :]
        f_mask = b_mask[:, :, None] & c_mask[None, None, :]
        for l in tl.static_range(L):
            r_off = _r_offset(l, r_off0, r_off1, r_off2, r_off3)
            R = tl.load(R_ptr + e[:, None] * r_stride + r_off + c[None, :], mask=ec_mask, other=0.0)
            for j in tl.static_range(D):
                if TRANSPOSE:
                    b_idx = j * D + i
                else:
                    b_idx = i * D + j
                Bt = tl.load(B_ptr + e[:, None] * (L * D * D) + l * D * D + b_idx[None, :], mask=b_mask, other=0.0)
                Ft = tl.load(
                    F_ptr + src[:, None, None] * (D * D * K) + (j * D + k)[None, :, None] * K + c[None, None, :],
                    mask=f_mask, other=0.0,
                )
                acc += tl.sum(Bt[:, :, None] * R[:, None, :] * Ft, axis=0)

    out_mask = ik_mask[:, None] & c_mask[None, :]
    tl.store(out_ptr + n * (D * D * K) + ik[:, None] * K + c[None, :], acc * scale, mask=out_mask)


@triton.jit
def _tp_edge_backward_kernel(
    B_ptr, R_ptr, r_stride, r_off0, r_off1, r_off2, r_off3, G_ptr, H_ptr, centers_ptr,
    neighbors_ptr, grad_R_ptr, grad_B_ptr, E, K, scale,
    L: tl.constexpr, D: tl.constexpr, D2: tl.constexpr,
    BLOCK_E: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """With dM[e, i, j, c] = sum_k G[center, i, k, c] H[neighbor, j, k, c]:
    grad_R[e, r_off_l + c] = scale * sum_ij B[e, l, i, j] dM[e, i, j, c]
    grad_B[e, l, i, j] = scale * sum_c R_l[e, c] dM[e, i, j, c]"""
    e = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e < E
    ctr = tl.load(centers_ptr + e, mask=e_mask, other=0)
    nbr = tl.load(neighbors_ptr + e, mask=e_mask, other=0)
    ij = tl.arange(0, D2)
    i = ij // D
    j = ij % D
    ij_mask = ij < D * D
    b_mask = e_mask[:, None] & ij_mask[None, :]

    for l in tl.static_range(L):
        r_off = _r_offset(l, r_off0, r_off1, r_off2, r_off3)
        Bt = tl.load(B_ptr + e[:, None] * (L * D * D) + l * D * D + ij[None, :], mask=b_mask, other=0.0)
        grad_B = tl.zeros((BLOCK_E, D2), dtype=grad_B_ptr.dtype.element_ty)
        for c0 in range(0, K, BLOCK_C):
            c = c0 + tl.arange(0, BLOCK_C)
            c_mask = c < K
            f_mask = b_mask[:, :, None] & c_mask[None, None, :]
            dM = tl.zeros((BLOCK_E, D2, BLOCK_C), dtype=G_ptr.dtype.element_ty)
            for k in tl.static_range(D):
                Gt = tl.load(
                    G_ptr + ctr[:, None, None] * (D * D * K) + (i * D + k)[None, :, None] * K + c[None, None, :],
                    mask=f_mask, other=0.0,
                )
                Ht = tl.load(
                    H_ptr + nbr[:, None, None] * (D * D * K) + (j * D + k)[None, :, None] * K + c[None, None, :],
                    mask=f_mask, other=0.0,
                )
                dM += Gt * Ht
            ec_mask = e_mask[:, None] & c_mask[None, :]
            R = tl.load(R_ptr + e[:, None] * r_stride + r_off + c[None, :], mask=ec_mask, other=0.0)
            grad_R = tl.sum(Bt[:, :, None] * dM, axis=1)
            tl.store(grad_R_ptr + e[:, None] * r_stride + r_off + c[None, :], grad_R * scale, mask=ec_mask)
            grad_B += tl.sum(R[:, None, :] * dM, axis=2)
        tl.store(grad_B_ptr + e[:, None] * (L * D * D) + l * D * D + ij[None, :], grad_B * scale, mask=b_mask)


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


def _launch_segment(B, R, F, gather, order, segments, n_atoms, group: GroupSpec, scale, transpose):
    d, K = group.d, group.K
    out = torch.empty((n_atoms, d, d, K), device=F.device, dtype=F.dtype)
    block_c = min(64, _next_pow2(K))
    grid = (n_atoms, triton.cdiv(K, block_c))
    _tp_segment_kernel[grid](
        B, R, R.stride(0), *_r_offsets(group.r_offsets), F, gather, order, segments, out,
        K, scale, L=group.L, D=d, D2=_next_pow2(d * d), TRANSPOSE=transpose,
        BLOCK_E=16, BLOCK_C=block_c,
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
                    index.neighbors, index.center_order, index.center_segments,
                    index.n_atoms, group, s, transpose=False,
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

        grad_R = torch.zeros_like(R)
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
            # dL/dh: same contraction, with the transposed angular factor and the
            # roles of centers and neighbors swapped
            grad_h.append(
                _launch_segment(
                    B, R, G, index.centers, index.neighbor_order, index.neighbor_segments,
                    index.n_atoms, group, s, transpose=True,
                )
            )
            grad_B_g = torch.empty((E, L, d * d), device=R.device, dtype=R.dtype)
            block_c = min(32, _next_pow2(group.K))
            block_e = 16
            _tp_edge_backward_kernel[(triton.cdiv(E, block_e),)](
                B, R, R.stride(0), *_r_offsets(group.r_offsets), G, h_g.contiguous(),
                index.centers, index.neighbors, grad_R, grad_B_g, E, group.K, s,
                L=L, D=d, D2=_next_pow2(d * d), BLOCK_E=block_e, BLOCK_C=block_c,
            )
            grad_B[group.padded_l][:, :L] += grad_B_g

        return (None, None, None, grad_R, None, *[grad_B[k] for k in B_keys], *grad_h)


@triton.jit
def _density_segment_kernel(
    Y_ptr, Q_ptr, segments_ptr, out_ptr, K, M: tl.constexpr, MP: tl.constexpr,
    BLOCK_E: tl.constexpr, BLOCK_C: tl.constexpr,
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
    for e0 in range(start, end, BLOCK_E):
        e = e0 + tl.arange(0, BLOCK_E)
        e_mask = e < end
        Y = tl.load(Y_ptr + e[:, None] * M + m[None, :], mask=e_mask[:, None] & m_mask[None, :], other=0.0)
        Q = tl.load(Q_ptr + e[:, None] * K + c[None, :], mask=e_mask[:, None] & c_mask[None, :], other=0.0)
        acc += tl.sum(Y[:, :, None] * Q[:, None, :], axis=0)
    tl.store(out_ptr + n * (M * K) + m[:, None] * K + c[None, :], acc, mask=m_mask[:, None] & c_mask[None, :])


@triton.jit
def _density_edge_backward_kernel(
    Y_ptr, Q_ptr, G_ptr, centers_ptr, grad_Y_ptr, grad_Q_ptr, E, K,
    M: tl.constexpr, MP: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """grad_Q[e, c] = sum_m Y[e, m] G[center, m, c]; grad_Y[e, m] = sum_c Q[e, c] G[center, m, c]"""
    e = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e < E
    ctr = tl.load(centers_ptr + e, mask=e_mask, other=0)
    m = tl.arange(0, MP)
    m_mask = m < M
    em_mask = e_mask[:, None] & m_mask[None, :]
    Y = tl.load(Y_ptr + e[:, None] * M + m[None, :], mask=em_mask, other=0.0)
    grad_Y = tl.zeros((BLOCK_E, MP), dtype=grad_Y_ptr.dtype.element_ty)
    for c0 in range(0, K, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        c_mask = c < K
        ec_mask = e_mask[:, None] & c_mask[None, :]
        G = tl.load(
            G_ptr + ctr[:, None, None] * (M * K) + m[None, :, None] * K + c[None, None, :],
            mask=em_mask[:, :, None] & c_mask[None, None, :], other=0.0,
        )
        Q = tl.load(Q_ptr + e[:, None] * K + c[None, :], mask=ec_mask, other=0.0)
        tl.store(grad_Q_ptr + e[:, None] * K + c[None, :], tl.sum(Y[:, :, None] * G, axis=1), mask=ec_mask)
        grad_Y += tl.sum(Q[:, None, :] * G, axis=2)
    tl.store(grad_Y_ptr + e[:, None] * M + m[None, :], grad_Y, mask=em_mask)


class Density(torch.autograd.Function):
    """density[n, m, c] = sum over the edges e of center n of Y[e, m] Q[e, c]."""

    @staticmethod
    def forward(ctx, index: EdgeIndex, Y, Q):
        Y, Q = Y.contiguous(), Q.contiguous()
        M, K = Y.shape[1], Q.shape[1]
        out = torch.empty((index.n_atoms, M, K), device=Q.device, dtype=Q.dtype)
        block_c = min(64, _next_pow2(K))
        _density_segment_kernel[(index.n_atoms, triton.cdiv(K, block_c))](
            Y, Q, index.center_segments, out, K, M=M, MP=_next_pow2(M),
            BLOCK_E=16, BLOCK_C=block_c,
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
        block_e = 16
        _density_edge_backward_kernel[(triton.cdiv(E, block_e),)](
            Y, Q, G.contiguous(), ctx.index.centers, grad_Y, grad_Q, E, K,
            M=M, MP=_next_pow2(M), BLOCK_E=block_e, BLOCK_C=min(64, _next_pow2(K)),
        )
        return None, grad_Y, grad_Q
