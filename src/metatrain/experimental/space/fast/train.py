"""Message passing for training, where the forces enter the loss.

The edge work of a message-passing layer is a derivative of the 4-linear form

    S(Y, R, H, G) = sum_e sum_{p, a, j, b, c}
        Y[e, p, a, j] R[e, p, c] H[n(e), j, b, c] G[i(e), a, b, c]

with i(e) and n(e) the center and the neighbor of edge e: the messages are dS/dG, the
backward pass gives dS/dY, dS/dR and dS/dH with G the gradient of the messages, and
every derivative of these is again a derivative of S with one argument replaced by a
cotangent. ``FourLinear`` computes any of the four derivatives with Triton kernels,
without per-edge intermediates, and differentiates to any order.
"""

import copy
import gc
import logging
import math
import os
import weakref
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import torch
import triton
import triton.language as tl
from torch.func import jvp

from ..modules.adaptive_cutoff import get_adaptive_cutoffs
from ..modules.precomputations import gaussian_basis
from ..modules.tensor_product import couple_features_all, uncouple_features_all
from .model import _cutoff
from .radial import X_MAX, spline_intervals, table_x_max, z_ranges


class EdgeGraph(NamedTuple):
    """Edges sorted by center and by neighbor, with the segments of each center and of
    each neighbor split into pieces of at most ``PIECE`` edges, as rows of (atom, start,
    end) in the sorted order."""

    centers: torch.Tensor
    neighbors: torch.Tensor
    by_center: torch.Tensor
    center_pieces: torch.Tensor
    by_neighbor: torch.Tensor
    neighbor_pieces: torch.Tensor
    n_centers: int
    n_neighbors: int


PIECE = 64


def segment_pieces(index: torch.Tensor, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The order sorting ``index`` (values in [0, n)), and the segments of equal
    values split into pieces of at most ``PIECE``, as rows of (value, start, end) in
    the sorted order. Without synchronizing with the device: there are at most
    len(index) / PIECE + n pieces, and the unused ones are empty, (0, 0, 0)."""
    order = torch.argsort(index, stable=True)
    atoms = torch.arange(n + 1, device=index.device, dtype=index.dtype)
    segments = torch.searchsorted(index[order], atoms)
    counts = segments[1:] - segments[:-1]
    n_pieces = (counts + PIECE - 1) // PIECE
    bound = (len(index) + PIECE - 1) // PIECE + n
    unused = bound - n_pieces.sum(0, keepdim=True)
    owner = torch.repeat_interleave(
        atoms, torch.cat([n_pieces, unused]), output_size=bound
    )
    used = owner < n
    owner = torch.where(used, owner, 0)
    first = torch.cumsum(n_pieces, 0) - n_pieces
    start = (
        segments[owner]
        + (torch.arange(bound, device=index.device) - first[owner]) * PIECE
    )
    end = torch.minimum(start + PIECE, segments[owner + 1])
    start, end = torch.where(used, start, 0), torch.where(used, end, 0)
    return order, torch.stack([owner, start, end], dim=1).to(torch.int32).contiguous()


class Segments(NamedTuple):
    """``index`` with ``segment_pieces``, for gathers ``x[index]`` from n rows."""

    index: torch.Tensor
    order: torch.Tensor
    pieces: torch.Tensor
    n: int


def segments(index: torch.Tensor, n: int) -> Segments:
    index = index.contiguous()
    return Segments(index, *segment_pieces(index, n), n)


@triton.jit
def _segment_sum_kernel(
    values_ptr,
    out_ptr,
    order_ptr,
    pieces_ptr,
    C,
    BLOCK_E: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """out[value] += sum of the rows of ``values`` in a piece of its segment."""
    piece = tl.program_id(0)
    row = tl.load(pieces_ptr + 3 * piece).to(tl.int64)
    start = tl.load(pieces_ptr + 3 * piece + 1)
    end = tl.load(pieces_ptr + 3 * piece + 2)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < C
    acc = tl.zeros((BLOCK_C,), dtype=out_ptr.dtype.element_ty)
    for e0 in range(start, end, BLOCK_E):
        k = e0 + tl.arange(0, BLOCK_E)
        k_mask = k < end
        e = tl.load(order_ptr + k, mask=k_mask, other=0).to(tl.int64)
        v = tl.load(
            values_ptr + e[:, None] * C + c[None, :],
            mask=k_mask[:, None] & c_mask[None, :],
            other=0.0,
        )
        acc += tl.sum(v, axis=0)
    tl.atomic_add(out_ptr + row * C + c, acc, mask=c_mask & (end > start))


class Gather(torch.autograd.Function):
    """``x[index]``, with the backward pass as segment sums; differentiable to any
    order."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, seg: Segments):
        ctx.seg = seg
        return x.index_select(0, seg.index)

    @staticmethod
    def backward(ctx, grad):
        return SegmentSum.apply(grad, ctx.seg), None


class SegmentSum(torch.autograd.Function):
    """The sum of the rows of ``values`` with the same ``index``, into n rows."""

    @staticmethod
    def forward(ctx, values: torch.Tensor, seg: Segments):
        ctx.seg = seg
        flat = values.contiguous().reshape(len(values), -1)
        C = flat.shape[1]
        out = torch.zeros((seg.n, C), dtype=values.dtype, device=values.device)
        BLOCK_C = min(triton.next_power_of_2(max(C, 1)), 64)
        _segment_sum_kernel[(len(seg.pieces), triton.cdiv(C, BLOCK_C))](
            flat, out, seg.order, seg.pieces, C, BLOCK_E=16, BLOCK_C=BLOCK_C
        )
        return out.reshape((seg.n,) + values.shape[1:])

    @staticmethod
    def backward(ctx, grad):
        return Gather.apply(grad, ctx.seg), None


def edge_graph(
    centers: torch.Tensor,
    neighbors: torch.Tensor,
    n_centers: int,
    n_neighbors: int = -1,
) -> EdgeGraph:
    """The edges from ``centers`` to ``neighbors``, indices of the same atoms unless
    ``n_neighbors`` is given."""
    n_neighbors = n_centers if n_neighbors < 0 else n_neighbors
    centers, neighbors = centers.contiguous(), neighbors.contiguous()

    by_center, center_pieces = segment_pieces(centers, n_centers)
    by_neighbor, neighbor_pieces = segment_pieces(neighbors, n_neighbors)
    return EdgeGraph(
        centers,
        neighbors,
        by_center,
        center_pieces,
        by_neighbor,
        neighbor_pieces,
        n_centers,
        n_neighbors,
    )


@triton.jit
def _segment_kernel(
    y_ptr,
    r_ptr,
    x_ptr,
    out_ptr,
    order_ptr,
    pieces_ptr,
    other_ptr,
    C,
    P: tl.constexpr,
    A: tl.constexpr,
    J: tl.constexpr,
    B: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    UP: tl.constexpr,
    BP: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """out[atom, u, b, c] += sum over the edges e of a piece of the segment of the atom
    of sum_{p, v} Y[e, p, u, v] R[e, p, c] X[other(e), v, b, c], with (u, v) = (a, j),
    or (j, a) if TRANSPOSE."""
    U: tl.constexpr = J if TRANSPOSE else A
    V: tl.constexpr = A if TRANSPOSE else J
    piece = tl.program_id(0)
    atom = tl.load(pieces_ptr + 3 * piece)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < C
    u = tl.arange(0, UP)
    b = tl.arange(0, BP)
    u_mask = u < U
    b_mask = b < B
    start = tl.load(pieces_ptr + 3 * piece + 1)
    end = tl.load(pieces_ptr + 3 * piece + 2)
    acc = tl.zeros((UP, BP, BLOCK_C), dtype=out_ptr.dtype.element_ty)
    for e0 in range(start, end, BLOCK_E):
        k = e0 + tl.arange(0, BLOCK_E)
        k_mask = k < end
        e = tl.load(order_ptr + k, mask=k_mask, other=0).to(tl.int64)
        o = tl.load(other_ptr + e, mask=k_mask, other=0).to(tl.int64)
        for v in tl.static_range(V):
            w = tl.zeros((BLOCK_E, UP, BLOCK_C), dtype=out_ptr.dtype.element_ty)
            for p in tl.static_range(P):
                if TRANSPOSE:
                    y_off = ((e * P + p) * A + v) * J
                    y_off = y_off[:, None] + u[None, :]
                else:
                    y_off = ((e * P + p) * A * J)[:, None] + u[None, :] * J + v
                y = tl.load(
                    y_ptr + y_off, mask=k_mask[:, None] & u_mask[None, :], other=0.0
                )
                r = tl.load(
                    r_ptr + (e * P + p)[:, None] * C + c[None, :],
                    mask=k_mask[:, None] & c_mask[None, :],
                    other=0.0,
                )
                w += y[:, :, None] * r[:, None, :]
            x_off = (((o * V + v) * B)[:, None, None] + b[None, :, None]) * C + c[
                None, None, :
            ]
            x = tl.load(
                x_ptr + x_off,
                mask=k_mask[:, None, None]
                & b_mask[None, :, None]
                & c_mask[None, None, :],
                other=0.0,
            )
            acc += tl.sum(w[:, :, None, :] * x[:, None, :, :], axis=0)
    out_off = (
        (atom.to(tl.int64) * U + u[:, None, None]) * B + b[None, :, None]
    ) * C + c[None, None, :]
    tl.atomic_add(
        out_ptr + out_off,
        acc,
        mask=u_mask[:, None, None] & b_mask[None, :, None] & c_mask[None, None, :],
    )


@triton.jit
def _edge_kernel(
    y_ptr,
    r_ptr,
    h_ptr,
    g_ptr,
    y_out_ptr,
    r_out_ptr,
    centers_ptr,
    neighbors_ptr,
    E,
    C,
    P: tl.constexpr,
    A: tl.constexpr,
    J: tl.constexpr,
    B: tl.constexpr,
    AP: tl.constexpr,
    JP: tl.constexpr,
    NEED_Y: tl.constexpr,
    NEED_R: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """With T[e, a, j, c] = sum_b H[n(e), j, b, c] G[i(e), a, b, c]:
    dS/dR[e, p, c] = sum_{a, j} Y[e, p, a, j] T[e, a, j, c] and
    dS/dY[e, p, a, j] = sum_c R[e, p, c] T[e, a, j, c]."""
    e = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e < E
    e = e.to(tl.int64)
    i = tl.load(centers_ptr + e, mask=e_mask, other=0).to(tl.int64)
    n = tl.load(neighbors_ptr + e, mask=e_mask, other=0).to(tl.int64)
    a = tl.arange(0, AP)
    j = tl.arange(0, JP)
    aj_mask = (a < A)[:, None] & (j < J)[None, :]
    # dS/dY for p = 0..4 (P <= 5)
    y_bar0 = tl.zeros((BLOCK_E, AP, JP), dtype=y_ptr.dtype.element_ty)
    y_bar1 = tl.zeros((BLOCK_E, AP, JP), dtype=y_ptr.dtype.element_ty)
    y_bar2 = tl.zeros((BLOCK_E, AP, JP), dtype=y_ptr.dtype.element_ty)
    y_bar3 = tl.zeros((BLOCK_E, AP, JP), dtype=y_ptr.dtype.element_ty)
    y_bar4 = tl.zeros((BLOCK_E, AP, JP), dtype=y_ptr.dtype.element_ty)
    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        c_mask = c < C
        t = tl.zeros((BLOCK_E, AP, JP, BLOCK_C), dtype=y_ptr.dtype.element_ty)
        for b in tl.static_range(B):
            g = tl.load(
                g_ptr
                + ((i[:, None] * A + a[None, :]) * B + b)[:, :, None] * C
                + c[None, None, :],
                mask=e_mask[:, None, None]
                & (a < A)[None, :, None]
                & c_mask[None, None, :],
                other=0.0,
            )
            h = tl.load(
                h_ptr
                + ((n[:, None] * J + j[None, :]) * B + b)[:, :, None] * C
                + c[None, None, :],
                mask=e_mask[:, None, None]
                & (j < J)[None, :, None]
                & c_mask[None, None, :],
                other=0.0,
            )
            t += g[:, :, None, :] * h[:, None, :, :]
        for p in tl.static_range(P):
            if NEED_R:
                y = tl.load(
                    y_ptr
                    + ((e * P + p) * A * J)[:, None, None]
                    + (a[:, None] * J + j[None, :])[None, :, :],
                    mask=e_mask[:, None, None] & aj_mask[None, :, :],
                    other=0.0,
                )
                r_bar = tl.sum(tl.sum(y[:, :, :, None] * t, axis=1), axis=1)
                tl.store(
                    r_out_ptr + (e * P + p)[:, None] * C + c[None, :],
                    r_bar,
                    mask=e_mask[:, None] & c_mask[None, :],
                )
            if NEED_Y:
                r = tl.load(
                    r_ptr + (e * P + p)[:, None] * C + c[None, :],
                    mask=e_mask[:, None] & c_mask[None, :],
                    other=0.0,
                )
                contribution = tl.sum(t * r[:, None, None, :], axis=3)
                if p == 0:
                    y_bar0 += contribution
                elif p == 1:
                    y_bar1 += contribution
                elif p == 2:
                    y_bar2 += contribution
                elif p == 3:
                    y_bar3 += contribution
                else:
                    y_bar4 += contribution
    if NEED_Y:
        aj = (a[:, None] * J + j[None, :])[None, :, :]
        mask = e_mask[:, None, None] & aj_mask[None, :, :]
        tl.store(y_out_ptr + (e * P * A * J)[:, None, None] + aj, y_bar0, mask=mask)
        if P > 1:
            tl.store(
                y_out_ptr + ((e * P + 1) * A * J)[:, None, None] + aj, y_bar1, mask=mask
            )
        if P > 2:
            tl.store(
                y_out_ptr + ((e * P + 2) * A * J)[:, None, None] + aj, y_bar2, mask=mask
            )
        if P > 3:
            tl.store(
                y_out_ptr + ((e * P + 3) * A * J)[:, None, None] + aj, y_bar3, mask=mask
            )
        if P > 4:
            tl.store(
                y_out_ptr + ((e * P + 4) * A * J)[:, None, None] + aj, y_bar4, mask=mask
            )


def _pow2(n: int) -> int:
    return triton.next_power_of_2(max(n, 1))


# (BLOCK_E, BLOCK_C, num_warps) of the kernels, by kind ("segment" or "edge") and
# shape (P, A, J, B, transpose or need_y), overriding ``_launch``
LAUNCH: Dict[tuple, Tuple[int, int, int]] = {}


def _launch(kind: str, P: int, A: int, J: int, B: int, flag: bool, C: int):
    """Launch parameters, from a sweep on GH200 with the shapes of a 128-channel
    model (experiments/four_linear_sweep.py in the benchmark workspace)."""
    key = (kind, P, A, J, B, flag)
    if key in LAUNCH:
        return LAUNCH[key]
    heavy = P * A * J * B >= 27
    if kind == "segment":
        return (16, min(_pow2(C), 64), 2) if heavy else (8, min(_pow2(C), 128), 2)
    if flag:
        return (8, min(_pow2(C), 32), 4) if heavy else (8, min(_pow2(C), 128), 2)
    return (8, min(_pow2(C), 64), 2)


def _segment(graph: EdgeGraph, Y, R, X, transpose: bool) -> torch.Tensor:
    E, P, A, J = Y.shape
    B, C = X.shape[2], X.shape[3]
    U = J if transpose else A
    n_out = graph.n_neighbors if transpose else graph.n_centers
    out = torch.zeros((n_out, U, B, C), dtype=R.dtype, device=R.device)
    if transpose:
        order, pieces, other = graph.by_neighbor, graph.neighbor_pieces, graph.centers
    else:
        order, pieces, other = graph.by_center, graph.center_pieces, graph.neighbors
    BLOCK_E, BLOCK_C, warps = _launch("segment", P, A, J, B, transpose, C)
    grid = (len(pieces), triton.cdiv(C, BLOCK_C))
    _segment_kernel[grid](
        Y,
        R,
        X,
        out,
        order,
        pieces,
        other,
        C,
        P=P,
        A=A,
        J=J,
        B=B,
        TRANSPOSE=transpose,
        UP=_pow2(U),
        BP=_pow2(B),
        BLOCK_E=BLOCK_E,
        BLOCK_C=BLOCK_C,
        num_warps=warps,
    )
    return out


def _edge(graph: EdgeGraph, Y, R, H, G, shapes, need_y: bool, need_r: bool):
    E, P, A, J = shapes
    if P > 5:
        raise ValueError(f"the edge kernel supports P <= 5, got {P}")
    B, C = H.shape[2], H.shape[3]
    y_out = torch.empty((E, P, A, J), dtype=H.dtype, device=H.device) if need_y else H
    r_out = torch.empty((E, P, C), dtype=H.dtype, device=H.device) if need_r else H
    BLOCK_E, BLOCK_C, warps = _launch("edge", P, A, J, B, need_y, C)
    _edge_kernel[(triton.cdiv(E, BLOCK_E),)](
        Y if Y is not None else H,
        R if R is not None else H,
        H,
        G,
        y_out,
        r_out,
        graph.centers,
        graph.neighbors,
        E,
        C,
        P=P,
        A=A,
        J=J,
        B=B,
        AP=_pow2(A),
        JP=_pow2(J),
        NEED_Y=need_y,
        NEED_R=need_r,
        BLOCK_E=BLOCK_E,
        BLOCK_C=BLOCK_C,
        num_warps=warps,
    )
    return (y_out if need_y else None), (r_out if need_r else None)


ARGS = ("Y", "R", "H", "G")


class FourLinear(torch.autograd.Function):
    """dS/d``free`` for the 4-linear form of the module docstring, where the argument
    named ``free`` is None and the others are given; Y [E, P, A, J], R [E, P, C],
    H [N, J, B, C], G [N, A, B, C]."""

    @staticmethod
    def forward(ctx, graph: EdgeGraph, free: str, shapes, Y, R, H, G):
        ctx.graph, ctx.free, ctx.shapes = graph, free, shapes
        ctx.save_for_backward(Y, R, H, G)
        Y, R, H, G = (t.contiguous() if t is not None else None for t in (Y, R, H, G))
        if free == "G":
            return _segment(graph, Y, R, H, transpose=False)
        if free == "H":
            return _segment(graph, Y, R, G, transpose=True)
        y_bar, r_bar = _edge(graph, Y, R, H, G, shapes, free == "Y", free == "R")
        return y_bar if free == "Y" else r_bar

    @staticmethod
    def backward(ctx, grad):
        args = dict(zip(ARGS, ctx.saved_tensors, strict=True))
        args[ctx.free] = grad
        grads = []
        for k, name in enumerate(ARGS):
            if name == ctx.free or not ctx.needs_input_grad[3 + k]:
                grads.append(None)
                continue
            inputs = dict(args)
            inputs[name] = None
            grads.append(four_linear(ctx.graph, name, ctx.shapes, **inputs))
        return (None, None, None, *grads)


def four_linear(
    graph: EdgeGraph,
    free: str,
    shapes,
    Y: Optional[torch.Tensor] = None,
    R: Optional[torch.Tensor] = None,
    H: Optional[torch.Tensor] = None,
    G: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """dS/d``free``; ``shapes`` is (E, P, A, J), the shape of Y."""
    return FourLinear.apply(graph, free, tuple(shapes), Y, R, H, G)


def four_linear_reference(graph: EdgeGraph, free: str, Y, R, H, G) -> torch.Tensor:
    """``four_linear`` with dense PyTorch operations."""
    i, n = graph.centers, graph.neighbors
    if free == "G":
        out = torch.zeros(
            (graph.n_centers, Y.shape[2], H.shape[2], H.shape[3]),
            dtype=R.dtype,
            device=R.device,
        )
        return out.index_add_(0, i, torch.einsum("epaj,epc,ejbc->eabc", Y, R, H[n]))
    if free == "H":
        out = torch.zeros(
            (graph.n_neighbors, Y.shape[3], G.shape[2], G.shape[3]),
            dtype=R.dtype,
            device=R.device,
        )
        return out.index_add_(0, n, torch.einsum("epaj,epc,eabc->ejbc", Y, R, G[i]))
    if free == "R":
        return torch.einsum("epaj,ejbc,eabc->epc", Y, H[n], G[i])
    return torch.einsum("epc,ejbc,eabc->epaj", R, H[n], G[i])


def spherical_harmonics(
    vectors: torch.Tensor, F: torch.Tensor, l_max: int
) -> List[torch.Tensor]:
    """sqrt(4 pi) Y_lm of the pair vectors for l <= 4, one [E, 2l+1] tensor per l with
    m = -l..l: the polynomials of ``SphericalHarmonicsNoSphericart``, with its
    prefactors ``F``."""
    if l_max > 4:
        raise ValueError(
            f"the training kernels support l_max <= 4, this model has {l_max}"
        )
    x, y, z = (vectors / torch.sqrt((vectors**2).sum(dim=1, keepdim=True))).unbind(1)
    F = F.to(vectors.dtype)
    sqrt2 = torch.full((), 2.0, device=vectors.device, dtype=vectors.dtype).sqrt()
    norm = (4.0 * torch.pi) ** 0.5
    out = [(F[0] / sqrt2 * torch.ones_like(x)).unsqueeze(1)]
    if l_max >= 1:
        out.append(torch.stack([-F[2] * y, F[1] * z / sqrt2, -F[2] * x], dim=1))
    if l_max >= 2:
        out.append(
            torch.stack(
                [
                    F[5] * 3.0 * (2.0 * x * y),
                    F[4] * (-3.0 * z) * y,
                    F[3] * ((3.0 * z * z - 1.0) / 2.0) / sqrt2,
                    F[4] * (-3.0 * z) * x,
                    F[5] * 3.0 * (x * x - y * y),
                ],
                dim=1,
            )
        )
    if l_max >= 3:
        s3, c3 = y * (3.0 * x * x - y * y), x * (x * x - 3.0 * y * y)
        q1 = -(15.0 * z * z - 3.0) / 2.0
        out.append(
            torch.stack(
                [
                    F[9] * -15.0 * s3,
                    F[8] * 15.0 * z * (2.0 * x * y),
                    F[7] * q1 * y,
                    F[6] * ((5.0 * z * z - 3.0) * z / 2.0) / sqrt2,
                    F[7] * q1 * x,
                    F[8] * 15.0 * z * (x * x - y * y),
                    F[9] * -15.0 * c3,
                ],
                dim=1,
            )
        )
    if l_max >= 4:
        q1 = -(35.0 * z * z - 15.0) * z / 2.0
        q2 = (105.0 * z * z - 15.0) / 2.0
        out.append(
            torch.stack(
                [
                    F[14] * 105.0 * (4.0 * x * y * (x * x - y * y)),
                    F[13] * -105.0 * z * s3,
                    F[12] * q2 * (2.0 * x * y),
                    F[11] * q1 * y,
                    F[10] * (((35.0 * z * z - 30.0) * z * z + 3.0) / 8.0) / sqrt2,
                    F[11] * q1 * x,
                    F[12] * q2 * (x * x - y * y),
                    F[13] * -105.0 * z * c3,
                    F[14] * 105.0 * ((x * x - 6.0 * y * y) * x * x + y * y * y * y),
                ],
                dim=1,
            )
        )
    return [Y * norm for Y in out]


class TrainingModel(torch.nn.Module):
    """Replacement for ``GradientModel`` in training: the same outputs, positions and
    strain gradients, with the edge work of message passing in ``FourLinear``, so that
    the loss on the gradients backpropagates through Triton kernels."""

    def __init__(
        self,
        module,
        n_z: int = 4096,
        nodes_per_knot: int = 4,
        cuda_graphs: bool = False,
    ) -> None:
        super().__init__()
        self.module = module
        self.n_z = n_z
        self.n_x = nodes_per_knot * spline_intervals(module) + 1
        self.x_max = table_x_max(module)
        self.z_ranges = z_ranges(module)
        self.grids: Dict[torch.device, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
        self.cuda_graphs = cuda_graphs
        if cuda_graphs:
            # CUDA tensors in garbage reference cycles must be freed before data loader
            # workers are forked, not in them
            os.register_at_fork(before=gc.collect)
        self.graph: Optional[Tuple[tuple, Any, List[Tuple[str, int]]]] = None
        self.n_captures = 0

    def forward(
        self, batch: Dict[str, torch.Tensor], outputs_to_take_gradients_of: List[str]
    ) -> Dict[str, Dict[int, torch.Tensor]]:
        if (
            self.cuda_graphs
            and torch.is_grad_enabled()
            and batch["positions"].is_cuda
            and self.module.precomputer.num_neighbors_adaptive is None
        ):
            return self._graphed(batch, outputs_to_take_gradients_of)
        if len(outputs_to_take_gradients_of) == 0:
            return self._predictions(
                batch, batch["positions"], batch["cells"], tables=False
            )
        return self._with_gradients(batch, outputs_to_take_gradients_of)

    def _with_gradients(
        self,
        batch: Dict[str, torch.Tensor],
        outputs_to_take_gradients_of: List[str],
        partition: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, Dict[int, torch.Tensor]]:
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            positions = batch["positions"].detach().requires_grad_(True)
            n_structures = batch["n_atoms"].size(0)
            strains = (
                torch.eye(3, device=positions.device, dtype=positions.dtype)
                .unsqueeze(0)
                .expand(n_structures, -1, -1)
                .clone()
                .requires_grad_(True)
            )
            atom_strains = strains[batch["structure_centers"]]
            strained_positions = torch.einsum("ij,ijk->ik", positions, atom_strains)
            strained_cells = torch.bmm(batch["cells"], strains)
            predictions = self._predictions(
                batch, strained_positions, strained_cells, partition
            )
            gradients: Dict[str, Dict[int, torch.Tensor]] = {}
            for name in outputs_to_take_gradients_of:
                pos_grad, strain_grad = torch.autograd.grad(
                    predictions[name][0].sum(),
                    [positions, strains],
                    create_graph=create_graph,
                    retain_graph=True,
                )
                gradients[f"{name}__pos"] = {-1: pos_grad}
                gradients[f"{name}__str"] = {-1: strain_grad}
        predictions.update(gradients)
        return predictions

    def _graphed(
        self, batch: Dict[str, torch.Tensor], names: List[str]
    ) -> Dict[str, Dict[int, torch.Tensor]]:
        """``_with_gradients``, or the predictions alone without ``names``, replayed
        from a CUDA graph, for a fixed cutoff. The graph holds the activations of one
        step, so there is one, captured for the largest sizes met so far: the atoms,
        the edges, the edges at s = 1 and below and the structures are padded to these
        sizes, with isolated dummy atoms and edges between two of them; the edges at
        s = 1 are found before the replay."""
        positions, cells, species = batch["positions"], batch["cells"], batch["species"]
        centers, neighbors = batch["center_indices"], batch["neighbor_indices"]
        pc = self.module.precomputer
        if pc.cutoff_after_mlp:
            # all radial functions come from tables
            bulk = shell = torch.zeros(0, dtype=torch.int64, device=positions.device)
        else:
            with torch.no_grad():
                vectors = (
                    positions[neighbors]
                    - positions[centers]
                    + torch.einsum(
                        "ab,abc->ac",
                        batch["cell_shifts"].to(cells.dtype),
                        cells[batch["structure_pairs"]],
                    )
                )
                r = torch.sqrt((vectors**2).sum(dim=-1))
                x = r / (
                    0.1
                    + torch.exp(pc.lengthscales[species[centers]])
                    + torch.exp(pc.lengthscales[species[neighbors]])
                )
                s = _cutoff(r, pc.r_cut * torch.ones_like(r), pc.cutoff_width)
                bulk = torch.nonzero((s == 1.0) & (x < self.x_max)).squeeze(1)
                shell = torch.nonzero((s != 1.0) | (x >= self.x_max)).squeeze(1)
        n_atoms, n_edges, n_structures = len(positions), len(centers), len(cells)
        sizes = (
            n_atoms + 2,
            n_edges + 1,
            len(bulk) + 1,
            len(shell) + 1,
            n_structures + 1,
        )
        if self.graph is not None and (
            self.graph[0][5] != tuple(names)
            or any(n > c for n, c in zip(sizes, self.graph[0], strict=False))
        ):
            capacity = tuple(
                max(c, _bucket(n)) if self.graph[0][5] == tuple(names) else _bucket(n)
                for n, c in zip(sizes, self.graph[0], strict=False)
            )
            # make_graphed_callables keeps the graph in reference cycles
            self.graph = None
            gc.collect()
            torch.cuda.empty_cache()
            key = capacity + (tuple(names),)
        elif self.graph is None:
            key = tuple(_bucket(n) for n in sizes) + (tuple(names),)
        else:
            key = self.graph[0]
        n_pad_atoms = key[0] - n_atoms
        n_pad_edges = key[1] - n_edges
        n_pad_structures = key[4] - n_structures

        def pad(t, n, fill):
            return torch.cat([t, t.new_full((n,) + t.shape[1:], fill)])

        dummy_positions = torch.zeros(
            (n_pad_atoms, 3), dtype=positions.dtype, device=positions.device
        )
        dummy_positions[:, 0] = 1e4 + 3.0 * torch.arange(
            n_pad_atoms, device=positions.device
        )
        eye = torch.eye(3, dtype=cells.dtype, device=cells.device)
        args = (
            torch.cat([positions.detach(), dummy_positions]),
            torch.cat([cells, eye.expand(n_pad_structures, 3, 3)]),
            pad(batch["cell_shifts"], n_pad_edges, 0),
            pad(centers, n_pad_edges, n_atoms),
            pad(neighbors, n_pad_edges, n_atoms + 1),
            pad(batch["structure_pairs"], n_pad_edges, n_structures),
            torch.cat([species, species[:1].expand(n_pad_atoms)]),
            pad(batch["structure_centers"], n_pad_atoms, n_structures),
            pad(bulk, key[2] - len(bulk), n_edges),
            pad(shell, key[3] - len(shell), n_edges),
        )
        if self.module.system_conditioning is not None:
            # the padding structures are neutral singlets
            args = args + (
                pad(batch["charge"], n_pad_structures, 0),
                pad(batch["spin_multiplicity"], n_pad_structures, 1),
            )
        if self.graph is None:
            logging.info(
                "capturing a CUDA graph for %d atoms, %d edges (%d at s = 1, "
                "%d below), %d structures",
                *key[:5],
            )
            output_keys: List[Tuple[str, int]] = []
            # without a reference cycle through the graph, which garbage collection in
            # forked processes (data loader workers) would free there
            this = weakref.proxy(self)

            def flat_outputs(
                positions,
                cells,
                shifts,
                centers,
                neighbors,
                structure_pairs,
                species,
                structure_centers,
                bulk,
                shell,
                *conditioning,
            ):
                padded = {
                    "positions": positions,
                    "cells": cells,
                    "cell_shifts": shifts,
                    "center_indices": centers,
                    "neighbor_indices": neighbors,
                    "structure_pairs": structure_pairs,
                    "species": species,
                    "structure_centers": structure_centers,
                    "n_atoms": structure_centers.new_zeros(len(cells)),
                }
                if conditioning:
                    padded["charge"], padded["spin_multiplicity"] = conditioning
                if len(names) == 0:
                    predictions = this._predictions(
                        padded, positions, cells, (bulk, shell)
                    )
                else:
                    predictions = this._with_gradients(padded, names, (bulk, shell))
                output_keys[:] = [
                    (n, l)
                    for n in this.module.last_layers
                    for l in predictions[n]  # noqa: E741
                ]
                output_keys.extend(
                    (f"{n}__{g}", -1) for n in names for g in ("pos", "str")
                )
                return tuple(predictions[n][l] for n, l in output_keys)  # noqa: E741

            graphed = torch.cuda.make_graphed_callables(
                _Graphable(self.module, flat_outputs), args, allow_unused_input=True
            )
            self.graph = (key, graphed, output_keys)
            self.n_captures += 1
        _, graphed, output_keys = self.graph
        result: Dict[str, Dict[int, torch.Tensor]] = {}
        for (name, l), tensor in zip(output_keys, graphed(*args), strict=True):  # noqa: E741
            n = n_structures if name.endswith("__str") else n_atoms
            result.setdefault(name, {})[l] = tensor[:n]
        return result

    def _edges(self, batch, positions, cells):
        """Edge index after the (adaptive) cutoff, spherical harmonics and radial
        basis, as in ``Precomputer``."""
        pc = self.module.precomputer
        centers, neighbors = batch["center_indices"], batch["neighbor_indices"]
        species = batch["species"]
        n_atoms = len(positions)
        graph = edge_graph(centers, neighbors, n_atoms)
        structures = segments(batch["structure_pairs"], len(cells))
        vectors = (
            Gather.apply(
                positions,
                Segments(
                    graph.neighbors, graph.by_neighbor, graph.neighbor_pieces, n_atoms
                ),
            )
            - Gather.apply(
                positions,
                Segments(graph.centers, graph.by_center, graph.center_pieces, n_atoms),
            )
            + torch.einsum(
                "ab,abc->ac",
                batch["cell_shifts"].to(cells.dtype),
                Gather.apply(cells, structures),
            )
        )
        r = torch.sqrt((vectors**2).sum(dim=-1))
        if pc.num_neighbors_adaptive is not None:
            atomic_cutoffs = get_adaptive_cutoffs(
                centers,
                r,
                pc.num_neighbors_adaptive,
                len(positions),
                pc.r_cut,
                cutoff_width=pc.cutoff_width,
            )
            pair_cutoffs = (atomic_cutoffs[centers] + atomic_cutoffs[neighbors]) / 2.0
            keep = torch.nonzero(r <= pair_cutoffs).squeeze(1)
            centers, neighbors = centers[keep], neighbors[keep]
            vectors, r, pair_cutoffs = vectors[keep], r[keep], pair_cutoffs[keep]
            graph = edge_graph(centers, neighbors, n_atoms)
        else:
            pair_cutoffs = pc.r_cut * torch.ones_like(r)
        x = r / (
            0.1
            + torch.exp(pc.lengthscales[species[centers]])
            + torch.exp(pc.lengthscales[species[neighbors]])
        )
        inside = x < 10.0
        capped = torch.where(inside, x, 5.0)
        phi = pc.spliner.compute(capped)
        phi = torch.where(inside.unsqueeze(1), phi, 0.0)
        gaussians = gaussian_basis(x, pc.gaussians)
        s = _cutoff(r, pair_cutoffs, pc.cutoff_width)
        if not pc.cutoff_after_mlp:
            phi = phi * s.unsqueeze(1)
            gaussians = gaussians * s.unsqueeze(1)
        # cutoff of the layers after the first one
        s = [s, _cutoff(r, pair_cutoffs.clamp(max=pc.message_r_cut), pc.cutoff_width)]
        edge_cutoff = _cutoff(r, pair_cutoffs.clamp(max=pc.edge_r_cut), pc.cutoff_width)
        sh = spherical_harmonics(vectors, pc.spherical_harmonics.F, self.module.l_max)
        radial_basis = [
            torch.cat([p, gaussians], dim=1)
            for p in torch.split(phi, pc.n_max_l, dim=1)
        ]
        return graph, sh, radial_basis, x, s, edge_cutoff

    def _grids(self, device) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """For each l, the inputs of its radial MLPs at the table nodes and their
        derivatives along the table, per node step, in float64: phi_l(x) and the
        Gaussians of x on the x grid if l has several inputs, z on the z grid
        otherwise."""
        if device not in self.grids:
            pc = self.module.precomputer
            spliner = copy.deepcopy(pc.spliner).to(device=device, dtype=torch.float64)
            x = torch.linspace(
                0.0, self.x_max, self.n_x, dtype=torch.float64, device=device
            )

            def inputs(x):
                phi = torch.where(
                    (x < X_MAX).unsqueeze(1),
                    spliner.compute(x.clamp(max=X_MAX - 1e-9)),
                    0.0,
                )
                return torch.cat([phi, gaussian_basis(x, pc.gaussians)], 1)

            with torch.no_grad():
                phi, dphi = jvp(inputs, (x,), (torch.ones_like(x),))
            dphi = dphi * (self.x_max / (self.n_x - 1))
            t = torch.linspace(0.0, 1.0, self.n_z, dtype=torch.float64, device=device)
            grids = []
            columns = 0
            extra = slice(sum(pc.n_max_l), None)
            for n, (lo, hi) in zip(pc.n_max_l, self.z_ranges, strict=True):
                if n == 1 and not pc.gaussians and not pc.cutoff_after_mlp:
                    z = (lo + (hi - lo) * t).unsqueeze(1)
                    grids.append((z, torch.full_like(z, (hi - lo) / (self.n_z - 1))))
                else:
                    own = slice(columns, columns + n)
                    grids.append(
                        (
                            torch.cat([phi[:, own], phi[:, extra]], 1),
                            torch.cat([dphi[:, own], dphi[:, extra]], 1),
                        )
                    )
                columns += n
            self.grids[device] = grids
        return self.grids[device]

    def _radial(
        self,
        radial_basis: List[torch.Tensor],
        x: torch.Tensor,
        s: List[torch.Tensor],
        partition: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        tables: bool = True,
    ):
        """The outputs of the radial MLPs of all layers, [E, k_l] for each layer and
        l, with ``s`` the cutoff values of the first layer and of the following ones:
        from per-step tables, a cubic in z for the l whose MLP has a single input, a
        cubic in x for the others at s = 1, and from the MLPs for the others at
        s < 1. Without ``tables``, all come from the MLPs."""
        bm = self.module
        mlps = [bm.invariant_message_passer.radial_basis_mlp] + [
            mp.radial_basis_mlp for mp in bm.equivariant_message_passers
        ]
        if not tables:
            if not bm.precomputer.cutoff_after_mlp:
                return [mlp(radial_basis) for mlp in mlps]
            return [mlp(radial_basis, s[min(k, 1)]) for k, mlp in enumerate(mlps)]
        dtype = x.dtype
        E = len(x)
        radial: List[List[torch.Tensor]] = [[] for _ in mlps]
        if bm.precomputer.cutoff_after_mlp:
            # s MLP_l(phi_l(x)), zero for x >= self.x_max, from tables in x
            q = x * ((self.n_x - 1) / self.x_max)
            factors = [torch.where(x < self.x_max, s_k, 0.0).unsqueeze(1) for s_k in s]
            for l, (u, du) in enumerate(self._grids(x.device)):  # noqa: E741
                table = _radial_table(
                    [mlp.radial_mlps[str(l)] for mlp in mlps], u, du
                ).to(dtype)
                width = table.shape[-1] // len(mlps)
                for k in range(len(mlps)):
                    columns = table[:, :, k * width : (k + 1) * width]
                    radial[k].append(_evaluate_table(columns, q) * factors[min(k, 1)])
            return radial
        s = s[0]
        if partition is None:
            bulk = torch.nonzero((s == 1.0) & (x < self.x_max)).squeeze(1)
            shell = torch.nonzero((s != 1.0) | (x >= self.x_max)).squeeze(1)
        else:
            bulk, shell = partition
        bulk_rows, shell_rows = segments(bulk, E), segments(shell, E)
        for l, ((u, du), n) in enumerate(  # noqa: E741
            zip(self._grids(x.device), bm.precomputer.n_max_l, strict=True)
        ):  # noqa: E741
            table = _radial_table([mlp.radial_mlps[str(l)] for mlp in mlps], u, du).to(
                dtype
            )
            single = n == 1 and not bm.precomputer.gaussians
            if single:
                lo, hi = self.z_ranges[l]
                q = (radial_basis[l][:, 0] - lo) * ((self.n_z - 1) / (hi - lo))
            else:
                q = Gather.apply(x, bulk_rows) * ((self.n_x - 1) / self.x_max)
            width = table.shape[-1] // len(mlps)
            for k, mlp in enumerate(mlps):
                from_table = _evaluate_table(
                    table[:, :, k * width : (k + 1) * width], q
                )
                if single:
                    radial[k].append(from_table)
                    continue
                exact = _radial_mlp(
                    mlp.radial_mlps[str(l)], Gather.apply(radial_basis[l], shell_rows)
                )
                radial[k].append(
                    torch.zeros((E, width), dtype=dtype, device=x.device)
                    .index_copy(0, bulk, from_table)
                    .index_copy(0, shell, exact)
                )
        return radial

    def _predictions(
        self, batch, positions, cells, partition=None, tables: bool = True
    ) -> Dict[str, Dict[int, torch.Tensor]]:
        bm = self.module
        device, dtype = positions.device, positions.dtype
        if bm.U_dict[0].device != device or bm.U_dict[0].dtype != dtype:
            bm.U_dict = {
                k: U.to(device=device, dtype=dtype) for k, U in bm.U_dict.items()
            }
        U_dict = bm.U_dict
        graph, sh, radial_basis, x, s, edge_cutoff = self._edges(
            batch, positions, cells
        )
        radial_layers = self._radial(radial_basis, x, s, partition, tables)
        E = len(graph.centers)
        by_center = Segments(
            graph.centers, graph.by_center, graph.center_pieces, graph.n_centers
        )
        by_neighbor = Segments(
            graph.neighbors, graph.by_neighbor, graph.neighbor_pieces, graph.n_neighbors
        )
        sh = [s * bm.initial_scaling for s in sh]

        # invariant message passing
        mp = bm.invariant_message_passer
        element_embedding = bm.center_embedder(
            bm.species_to_species_index[batch["species"]]
        )
        if bm.system_conditioning is not None:
            element_embedding = element_embedding + bm.system_conditioning(
                batch["charge"], batch["spin_multiplicity"], batch["structure_centers"]
            )
        element_embedding = element_embedding.unsqueeze(1)
        radial = radial_layers[0]
        center_embedding = mp.rmsnorm(element_embedding)
        features = []
        for l, (linear_in, linear_out) in enumerate(  # noqa: E741
            zip(mp.linear_in, mp.linear_out, strict=True)
        ):
            H = linear_in(center_embedding).unsqueeze(1)
            Y = sh[l].reshape(E, 1, 2 * l + 1, 1)
            density = four_linear(
                graph, "G", Y.shape, Y=Y, R=radial[l].unsqueeze(1), H=H
            ).squeeze(2)
            features.append(linear_out(density * mp.message_scaling))
        features[0] = features[0] + element_embedding

        features = uncouple_features_all(
            features, bm.k_max_l, U_dict, bm.l_max, bm.padded_l_list
        )
        features = cg_iterator(bm.cg_iterator, features, U_dict)
        features = bm.gated_ff(features, U_dict)

        for mp, iterator, gated_ff, radial in zip(
            bm.equivariant_message_passers,
            bm.generalized_cg_iterators,
            bm.gated_ffs,
            radial_layers[1:],
            strict=True,
        ):
            features_in = features
            normalized = mp.rmsnorm(features)
            features = mp.linear_in(normalized, U_dict)
            of_centers, of_neighbors = mp.edge_gates.atom_features(normalized, U_dict)
            radial = mp.edge_gates(
                radial,
                [Gather.apply(f, by_center) for f in of_centers],
                [Gather.apply(f, by_neighbor) for f in of_neighbors],
                sh,
                edge_cutoff,
            )
            pooled = []
            for g, h in enumerate(features):
                d = bm.padded_l_list[g] + 1
                lower = bm.k_max_l[g + 1] if g < bm.l_max else 0
                if bm.k_max_l[g] == lower:
                    pooled.append(torch.zeros_like(h))
                    continue
                # the uncoupled vector expansion of the group is
                # sum_l' (U sh_l')[e, a, j] radial_l'[e, c] over l' <= g
                U = U_dict[bm.padded_l_list[g]]
                Y = torch.stack(
                    [sh[lp] @ U[:, lp**2 : (lp + 1) ** 2].T for lp in range(g + 1)],
                    dim=1,
                ).reshape(E, g + 1, d, d)
                R = torch.stack(
                    [radial[lp][:, lower : bm.k_max_l[g]] for lp in range(g + 1)], dim=1
                )
                message = four_linear(graph, "G", Y.shape, Y=Y, R=R, H=h)
                pooled.append(message * (mp.message_scaling / math.sqrt(d)))
            features_out = mp.linear_out(pooled, U_dict)
            features = [
                fi + fo for fi, fo in zip(features_in, features_out, strict=True)
            ]
            features = cg_iterator(iterator, features, U_dict)
            features = gated_ff(features, U_dict)

        features = couple_features_all(features, U_dict, bm.l_max, bm.padded_l_list)
        return _readout(bm, features)


class _Graphable(torch.nn.Module):
    """``function`` as a module with the parameters of ``module``, which
    ``make_graphed_callables`` differentiates with respect to."""

    def __init__(self, module, function) -> None:
        super().__init__()
        self.module = module
        self.function = function

    def forward(self, *args):
        return self.function(*args)


def _bucket(n: int) -> int:
    """n rounded up to a size bucket, 2^(1/16) apart and multiples of 64."""
    return 64 * math.ceil(2 ** (math.ceil(16 * math.log2(n)) / 16) / 64)


def _mlp_tangent(sequential, h: torch.Tensor, dh: torch.Tensor):
    """A radial MLP and its derivative along the tangent ``dh`` of its input, in the
    dtype of ``h``."""
    for layer in sequential:
        if isinstance(layer, torch.nn.SiLU):
            h, dh = SiLUTangent.apply(h, dh)
        else:
            w = layer.linear_layer.weight.to(h.dtype) * layer.n_feat_in ** (-0.5)
            h, dh = h @ w.T, dh @ w.T
    return h, dh


def _radial_table(sequentials, u: torch.Tensor, du: torch.Tensor) -> torch.Tensor:
    """Cubic coefficients of the radial MLPs ``sequentials`` on a grid of inputs ``u``
    with derivatives along the grid ``du``, the channels of all MLPs concatenated."""
    values, derivatives = zip(
        *[_mlp_tangent(seq, u, du) for seq in sequentials], strict=True
    )
    return _cubic_coefficients(torch.cat(values, 1), torch.cat(derivatives, 1))


def _cubic_coefficients(f: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """[n - 1, 4, C] coefficients of the cubic Hermite interpolant of the values ``f``
    and the derivatives per node step ``m`` [n, C] at n uniform nodes, in powers of the
    position within each interval."""
    f0, f1, m0, m1 = f[:-1], f[1:], m[:-1], m[1:]
    return torch.stack(
        [f0, m0, 3.0 * (f1 - f0) - 2.0 * m0 - m1, 2.0 * (f0 - f1) + m0 + m1], dim=1
    )


def _evaluate_table(table: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """The cubic of ``table`` [n - 1, 4, C] at the positions ``q`` in node steps,
    [E, C]."""
    n_intervals = table.shape[0]
    k = q.detach().floor().clamp(0, n_intervals - 1)
    tau = q - k
    W = torch.stack([torch.ones_like(tau), tau, tau * tau, tau * tau * tau], dim=1)
    seg = segments(k.to(torch.int64), n_intervals)
    return TableForm.apply(seg, "G", n_intervals, table, W, None)


def _readout(bm, features: List[torch.Tensor]) -> Dict[str, Dict[int, torch.Tensor]]:
    """The outputs of ``BaseModel.forward`` from the final coupled features."""
    return_dict: Dict[str, Dict[int, torch.Tensor]] = {}
    return_dict["feature"] = {l: tensor for l, tensor in enumerate(features)}  # noqa: E741
    last_layer_feature_dict: Dict[str, List[torch.Tensor]] = {}
    for output_name, layer in bm.heads.items():
        last_layer_features = list(features)
        last_layer_features[0] = layer(last_layer_features[0])
        last_layer_feature_dict[output_name] = last_layer_features
    for output_name, layer in bm.product_features.items():
        last_layer_feature_dict[output_name] = last_layer_feature_dict[
            output_name
        ] + layer(features)
    for output_name, layer in bm.last_layers.items():
        output: Dict[int, torch.Tensor] = {}
        for l_str, layer_L in layer.items():
            output[int(l_str)] = layer_L(
                last_layer_feature_dict[output_name][int(l_str)]
            )
        return_dict[output_name] = output
    for output_name, llf in last_layer_feature_dict.items():
        return_dict[f"{output_name}__llf"] = {l: t for l, t in enumerate(llf)}  # noqa: E741
    return return_dict


@triton.jit
def _matrix_product_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    scale_ptr,
    N,
    C,
    D: tl.constexpr,
    TA: tl.constexpr,
    TB: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """out[n, i, k, c] = scale sum_j op(A)[n, i, j, c] op(B)[n, j, k, c], with op the
    transpose of the two middle dimensions if TA (TB); all [N, D, D, C]."""
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (n < N)[:, None] & (c < C)[None, :]
    base = (n.to(tl.int64) * D * D * C)[:, None] + c[None, :]
    scale = tl.load(scale_ptr)
    for i in tl.static_range(D):
        for k in tl.static_range(D):
            acc = tl.zeros((BLOCK_N, BLOCK_C), dtype=out_ptr.dtype.element_ty)
            for j in tl.static_range(D):
                a_off = (j * D + i) if TA else (i * D + j)
                b_off = (k * D + j) if TB else (j * D + k)
                a = tl.load(a_ptr + base + a_off * C, mask=mask, other=0.0)
                b = tl.load(b_ptr + base + b_off * C, mask=mask, other=0.0)
                acc += a * b
            tl.store(out_ptr + base + (i * D + k) * C, acc * scale, mask=mask)


class MatrixProduct(torch.autograd.Function):
    """scale op(A) op(B) for [N, D, D, C] stacks of D x D matrices, one per atom and
    channel, with op the transpose if ``ta`` (``tb``); differentiable to any order."""

    @staticmethod
    def forward(ctx, A, B, ta: bool, tb: bool, scale: float):
        ctx.save_for_backward(A, B)
        ctx.ta, ctx.tb, ctx.scale = ta, tb, scale
        A, B = A.contiguous(), B.contiguous()
        N, D, _, C = A.shape
        out = torch.empty_like(A)
        scale_tensor = torch.full((1,), scale, dtype=A.dtype, device=A.device)
        BLOCK_C = min(triton.next_power_of_2(max(C, 1)), 64)
        grid = (triton.cdiv(N, 16), triton.cdiv(C, BLOCK_C))
        _matrix_product_kernel[grid](
            A,
            B,
            out,
            scale_tensor,
            N,
            C,
            D=D,
            TA=ta,
            TB=tb,
            BLOCK_N=16,
            BLOCK_C=BLOCK_C,
        )
        return out

    @staticmethod
    def backward(ctx, grad):
        A, B = ctx.saved_tensors
        ta, tb, scale = ctx.ta, ctx.tb, ctx.scale
        grad_a = grad_b = None
        # out = op(A) op(B): d op(A) = G op(B)^T, d op(B) = op(A)^T G
        if ctx.needs_input_grad[0]:
            if ta:
                grad_a = MatrixProduct.apply(B, grad, tb, True, scale)
            else:
                grad_a = MatrixProduct.apply(grad, B, False, not tb, scale)
        if ctx.needs_input_grad[1]:
            if tb:
                grad_b = MatrixProduct.apply(grad, A, True, ta, scale)
            else:
                grad_b = MatrixProduct.apply(A, grad, not ta, False, scale)
        return grad_a, grad_b, None, None, None


def tensor_product(
    u1: List[torch.Tensor], u2: List[torch.Tensor]
) -> List[torch.Tensor]:
    """``modules.tensor_product.tensor_product`` with ``MatrixProduct``."""
    return [
        MatrixProduct.apply(a, b, False, False, 1.0 / math.sqrt(a.shape[-2]))
        if a.shape[-1] > 0
        else a * b
        for a, b in zip(u1, u2, strict=True)
    ]


def cg_iterator(iterator, features: List[torch.Tensor], U_dict) -> List[torch.Tensor]:
    """``CGIterator.forward`` with ``tensor_product``."""
    for iteration in iterator.cg_iterations:
        x = iteration.linear_in(iteration.rmsnorm(features), U_dict)
        x = iteration.linear_out(tensor_product(x, x), U_dict)
        features = [f + o for f, o in zip(features, x, strict=True)]
    return features


@triton.jit
def _table_eval_kernel(
    t_ptr,
    w_ptr,
    k_ptr,
    out_ptr,
    E,
    C,
    J: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """out[e, c] = sum_j W[e, j] T[k(e), j, c]."""
    e = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    e_mask = e < E
    mask = e_mask[:, None] & (c < C)[None, :]
    e = e.to(tl.int64)
    k = tl.load(k_ptr + e, mask=e_mask, other=0).to(tl.int64)
    acc = tl.zeros((BLOCK_E, BLOCK_C), dtype=out_ptr.dtype.element_ty)
    for j in tl.static_range(J):
        w = tl.load(w_ptr + e * J + j, mask=e_mask, other=0.0)
        t = tl.load(t_ptr + (k * J + j)[:, None] * C + c[None, :], mask=mask, other=0.0)
        acc += w[:, None] * t
    tl.store(out_ptr + e[:, None] * C + c[None, :], acc, mask=mask)


@triton.jit
def _table_dot_kernel(
    t_ptr,
    g_ptr,
    k_ptr,
    out_ptr,
    E,
    C,
    J: tl.constexpr,
    JP: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """out[e, j] = sum_c T[k(e), j, c] G[e, c]."""
    e = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e < E
    e = e.to(tl.int64)
    k = tl.load(k_ptr + e, mask=e_mask, other=0).to(tl.int64)
    j = tl.arange(0, JP)
    acc = tl.zeros((BLOCK_E, JP), dtype=out_ptr.dtype.element_ty)
    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        mask = e_mask[:, None] & (c < C)[None, :]
        g = tl.load(g_ptr + e[:, None] * C + c[None, :], mask=mask, other=0.0)
        t = tl.load(
            t_ptr + ((k[:, None] * J + j[None, :]) * C)[:, :, None] + c[None, None, :],
            mask=mask[:, None, :] & (j < J)[None, :, None],
            other=0.0,
        )
        acc += tl.sum(t * g[:, None, :], axis=2)
    tl.store(
        out_ptr + e[:, None] * J + j[None, :],
        acc,
        mask=e_mask[:, None] & (j < J)[None, :],
    )


@triton.jit
def _table_grad_kernel(
    w_ptr,
    g_ptr,
    out_ptr,
    order_ptr,
    pieces_ptr,
    C,
    J: tl.constexpr,
    JP: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """out[k, j, c] += sum over the edges e of a piece of the segment of k of
    W[e, j] G[e, c]."""
    piece = tl.program_id(0)
    row = tl.load(pieces_ptr + 3 * piece).to(tl.int64)
    start = tl.load(pieces_ptr + 3 * piece + 1)
    end = tl.load(pieces_ptr + 3 * piece + 2)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < C
    j = tl.arange(0, JP)
    acc = tl.zeros((JP, BLOCK_C), dtype=out_ptr.dtype.element_ty)
    for e0 in range(start, end, BLOCK_E):
        i = e0 + tl.arange(0, BLOCK_E)
        i_mask = i < end
        e = tl.load(order_ptr + i, mask=i_mask, other=0).to(tl.int64)
        g = tl.load(
            g_ptr + e[:, None] * C + c[None, :],
            mask=i_mask[:, None] & c_mask[None, :],
            other=0.0,
        )
        w = tl.load(
            w_ptr + e[:, None] * J + j[None, :],
            mask=i_mask[:, None] & (j < J)[None, :],
            other=0.0,
        )
        acc += tl.sum(w[:, :, None] * g[:, None, :], axis=0)
    tl.atomic_add(
        out_ptr + (row * J + j[:, None]) * C + c[None, :],
        acc,
        mask=(j < J)[:, None] & c_mask[None, :] & (end > start),
    )


TABLE_ARGS = ("T", "W", "G")


class TableForm(torch.autograd.Function):
    """dS/d``free`` for S = sum_{e, j, c} W[e, j] T[k(e), j, c] G[e, c], with
    T [n, J, C] a table, W [E, J] weights and G [E, C]; the argument named ``free``
    is None. dS/dG evaluates the table. Differentiable to any order."""

    @staticmethod
    def forward(ctx, seg: Segments, free: str, n_rows: int, T, W, G):
        ctx.seg, ctx.free, ctx.n_rows = seg, free, n_rows
        ctx.save_for_backward(T, W, G)
        T, W, G = (t.contiguous() if t is not None else None for t in (T, W, G))
        k = seg.index
        E = len(k)
        if free == "G":
            J, C = T.shape[1], T.shape[2]
            out = torch.empty((E, C), dtype=T.dtype, device=T.device)
            BLOCK_C = min(triton.next_power_of_2(C), 128)
            _table_eval_kernel[(triton.cdiv(E, 32), triton.cdiv(C, BLOCK_C))](
                T, W, k, out, E, C, J=J, BLOCK_E=32, BLOCK_C=BLOCK_C
            )
            return out
        if free == "W":
            J, C = T.shape[1], T.shape[2]
            out = torch.empty((E, J), dtype=T.dtype, device=T.device)
            _table_dot_kernel[(triton.cdiv(E, 16),)](
                T,
                G,
                k,
                out,
                E,
                C,
                J=J,
                JP=triton.next_power_of_2(J),
                BLOCK_E=16,
                BLOCK_C=min(triton.next_power_of_2(C), 64),
            )
            return out
        J, C = W.shape[1], G.shape[1]
        out = torch.zeros((n_rows, J, C), dtype=G.dtype, device=G.device)
        BLOCK_C = min(triton.next_power_of_2(C), 64)
        _table_grad_kernel[(len(seg.pieces), triton.cdiv(C, BLOCK_C))](
            W,
            G,
            out,
            seg.order,
            seg.pieces,
            C,
            J=J,
            JP=triton.next_power_of_2(J),
            BLOCK_E=16,
            BLOCK_C=BLOCK_C,
        )
        return out

    @staticmethod
    def backward(ctx, grad):
        args = dict(zip(TABLE_ARGS, ctx.saved_tensors, strict=True))
        args[ctx.free] = grad
        grads = []
        for k, name in enumerate(TABLE_ARGS):
            if name == ctx.free or not ctx.needs_input_grad[3 + k]:
                grads.append(None)
                continue
            inputs = dict(args)
            inputs[name] = None
            grads.append(TableForm.apply(ctx.seg, name, ctx.n_rows, *inputs.values()))
        return (None, None, None, *grads)


def _split_tf32(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """x = hi + lo with hi exactly representable in TF32 (10 mantissa bits)."""
    x = x.contiguous()
    hi, lo = torch.empty_like(x), torch.empty_like(x)
    _split_tf32_kernel[(triton.cdiv(x.numel(), 1024),)](
        x, hi, lo, x.numel(), BLOCK=1024
    )
    return hi, lo


def _mm_3xtf32(a_hi, a_lo, b_hi, b_lo) -> torch.Tensor:
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        out = a_lo @ b_hi
        out.addmm_(a_hi, b_lo)
        return out.addmm_(a_hi, b_hi)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


class Matmul3xTF32(torch.autograd.Function):
    """A @ B for float32 matrices as hi_A hi_B + hi_A lo_B + lo_A hi_B with TF32
    tensor cores, to about float32 accuracy; the backward pass is the same
    product, so that it differentiates to any order."""

    @staticmethod
    def forward(ctx, A: torch.Tensor, B: torch.Tensor):
        a_hi, a_lo = _split_tf32(A)
        b_hi, b_lo = _split_tf32(B)
        ctx.save_for_backward(A, B, a_hi, a_lo, b_hi, b_lo)
        return _mm_3xtf32(a_hi, a_lo, b_hi, b_lo)

    @staticmethod
    def backward(ctx, grad):
        A, B, a_hi, a_lo, b_hi, b_lo = ctx.saved_tensors
        grad_a = grad_b = None
        if torch.is_grad_enabled():
            if ctx.needs_input_grad[0]:
                grad_a = Matmul3xTF32.apply(grad, B.T)
            if ctx.needs_input_grad[1]:
                grad_b = Matmul3xTF32.apply(A.T, grad)
            return grad_a, grad_b
        g_hi, g_lo = _split_tf32(grad)
        if ctx.needs_input_grad[0]:
            grad_a = _mm_3xtf32(g_hi, g_lo, b_hi.T, b_lo.T)
        if ctx.needs_input_grad[1]:
            grad_b = _mm_3xtf32(a_hi.T, a_lo.T, g_hi, g_lo)
        return grad_a, grad_b


def _radial_mlp(sequential, h: torch.Tensor) -> torch.Tensor:
    """A radial MLP, with ``SiLU`` and with ``Matmul3xTF32`` for the float32 layers
    with more than a few inputs."""
    for layer in sequential:
        if isinstance(layer, torch.nn.SiLU):
            h = SiLU.apply(h)
        elif h.dtype != torch.float32 or h.shape[1] < 16:
            h = layer(h)
        else:
            w = layer.linear_layer.weight * layer.n_feat_in ** (-0.5)
            h = Matmul3xTF32.apply(h, w.T)
    return h


@triton.jit
def _split_tf32_kernel(x_ptr, hi_ptr, lo_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    x = tl.load(x_ptr + i, mask=mask)
    hi = (x.to(tl.int32, bitcast=True) & -8192).to(tl.float32, bitcast=True)
    tl.store(hi_ptr + i, hi, mask=mask)
    tl.store(lo_ptr + i, x - hi, mask=mask)


@triton.jit
def _silu_kernel(
    x_ptr, g_ptr, h_ptr, out_ptr, out2_ptr, n, ORDER: tl.constexpr, BLOCK: tl.constexpr
):
    """ORDER 0: silu(x); 1: g silu'(x); 2: g h silu''(x) into out and h silu'(x)
    into out2 (the two derivatives of g silu'(x), along x and g)."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    x = tl.load(x_ptr + i, mask=mask).to(
        tl.float32 if x_ptr.dtype.element_ty == tl.float32 else tl.float64
    )
    s = 1.0 / (1.0 + tl.exp(-x))
    if ORDER == 0:
        tl.store(out_ptr + i, x * s, mask=mask)
    else:
        d1 = s * (1.0 + x * (1.0 - s))
        g = tl.load(g_ptr + i, mask=mask)
        if ORDER == 1:
            tl.store(out_ptr + i, g * d1, mask=mask)
        else:
            h = tl.load(h_ptr + i, mask=mask)
            d2 = s * (1.0 - s) * (2.0 + x * (1.0 - 2.0 * s))
            tl.store(out_ptr + i, g * h * d2, mask=mask)
            tl.store(out2_ptr + i, h * d1, mask=mask)


def _silu_launch(order: int, x, g=None, h=None):
    x = x.contiguous()
    out = torch.empty_like(x)
    out2 = torch.empty_like(x) if order == 2 else out
    n = x.numel()
    _silu_kernel[(triton.cdiv(n, 1024),)](
        x,
        g.contiguous() if g is not None else x,
        h.contiguous() if h is not None else x,
        out,
        out2,
        n,
        ORDER=order,
        BLOCK=1024,
    )
    return (out, out2) if order == 2 else out


class SiLU(torch.autograd.Function):
    """x sigmoid(x) in one kernel, differentiable twice."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return _silu_launch(0, x)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return SiLUGrad.apply(x, grad)


class SiLUGrad(torch.autograd.Function):
    """g silu'(x)."""

    @staticmethod
    def forward(ctx, x, g):
        ctx.save_for_backward(x, g)
        return _silu_launch(1, x, g)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, g = ctx.saved_tensors
        grad_x, grad_g = _silu_launch(2, x, g, grad)
        return grad_x, grad_g


@triton.jit
def _silu_tangent_kernel(
    h_ptr,
    dh_ptr,
    gy_ptr,
    gdy_ptr,
    out_ptr,
    out2_ptr,
    n,
    BACKWARD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Forward: (silu(h), dh silu'(h)). Backward, with the gradients gy and gdy of
    these: (gy silu'(h) + gdy dh silu''(h), gdy silu'(h))."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    h = tl.load(h_ptr + i, mask=mask)
    dh = tl.load(dh_ptr + i, mask=mask)
    s = 1.0 / (1.0 + tl.exp(-h))
    d1 = s * (1.0 + h * (1.0 - s))
    if BACKWARD:
        gy = tl.load(gy_ptr + i, mask=mask)
        gdy = tl.load(gdy_ptr + i, mask=mask)
        d2 = s * (1.0 - s) * (2.0 + h * (1.0 - 2.0 * s))
        tl.store(out_ptr + i, gy * d1 + gdy * dh * d2, mask=mask)
        tl.store(out2_ptr + i, gdy * d1, mask=mask)
    else:
        tl.store(out_ptr + i, h * s, mask=mask)
        tl.store(out2_ptr + i, dh * d1, mask=mask)


class SiLUTangent(torch.autograd.Function):
    """silu(h) and its derivative along the tangent dh, dh silu'(h), in one kernel."""

    @staticmethod
    def forward(ctx, h, dh):
        h, dh = h.contiguous(), dh.contiguous()
        ctx.save_for_backward(h, dh)
        y, dy = torch.empty_like(h), torch.empty_like(h)
        _silu_tangent_kernel[(triton.cdiv(h.numel(), 1024),)](
            h, dh, h, h, y, dy, h.numel(), BACKWARD=False, BLOCK=1024
        )
        return y, dy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gy, gdy):
        h, dh = ctx.saved_tensors
        gy = torch.zeros_like(h) if gy is None else gy.contiguous()
        gdy = torch.zeros_like(h) if gdy is None else gdy.contiguous()
        grad_h, grad_dh = torch.empty_like(h), torch.empty_like(h)
        _silu_tangent_kernel[(triton.cdiv(h.numel(), 1024),)](
            h, dh, gy, gdy, grad_h, grad_dh, h.numel(), BACKWARD=True, BLOCK=1024
        )
        return grad_h, grad_dh
