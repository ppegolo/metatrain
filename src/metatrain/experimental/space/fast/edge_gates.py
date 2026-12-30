# mypy: disable-error-code="assignment"
"""The factors of ``EdgeGates`` on the radial functions, for the edges within the cutoff
of the gates (the gates), in blocks of edges whose matrix products run on tensor cores.

With h_e the hidden features of a gate, the factors are 1 + h_e W_out, where

    h_e = s(r) silu(silu(T(r) + a_c[i] + a_n[j] + sum_l,role q_e[l, role] W_dir) W_hid),
    q_e[l, role] = sum_m Y_lm(e) P_role[atom, l, m],

T, the linear map of the radial functions of order 0, and the cutoff function s are
tabulated together per pair of atomic types. ``SymmetricEdgeGates`` are evaluated once
per pair of edges, with a_n = a_c and q_e[l] = sum_m Y_lm(e) (P[i, l, m] + (-1)^l P[j,
l, m]).
"""

from typing import List, Optional

import torch
import triton
import triton.language as tl

from ..modules.message_passing import SymmetricEdgeGates
from .radial import cubic_coefficients


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


class GateIndex:
    """The gates among the edges of a layer, in the order of the edges: ``edges`` [G],
    of which the first ``count`` (a device scalar) are set, their segments per atom,
    and the gate of each reverse edge, for the gates (``reverse`` [G]) and for the edges
    (``of_reverse_edge`` [E]) as ``of_edge`` [E] for the edges themselves, or -1.

    With ``per_pair``, a gate and its reverse, the first of which is the owner, have the
    same row u of factors. ``of_edge`` and ``of_reverse_edge`` are then 2 u for the
    owner and 2 u + 1 for the other one, the rows of their gradients, and ``row_of`` [G]
    is the row of each gate. The factors are evaluated on the ``row_*`` edges, those of
    the owners or, without ``per_pair``, all the gates."""

    def __init__(
        self,
        index,
        r: torch.Tensor,
        cutoff: float,
        order: torch.Tensor,
        reverse_pairs: torch.Tensor,
        capacity: int,
        per_pair: bool = False,
        share: int = 1,
    ):
        """
        :param r: distance of each candidate pair
        :param order: candidate pair of each edge
        :param reverse_pairs: reverse of each candidate pair
        :param capacity: bound on the number of gates
        :param share: number of channels multiplied by each factor
        """
        # the margin keeps the reverse of every gate among the edges
        inside = (index.centers < index.n_atoms) & (r[order] < cutoff * (1 - 1e-6))
        total = torch.cumsum(inside, 0)
        edge = torch.arange(len(order), device=order.device)
        self.of_edge = torch.where(inside, total - 1, -1).to(torch.int32)
        self.capacity = capacity
        torch._assert_async((total[-1:] <= capacity).all())
        slot = torch.where(inside, total - 1, capacity).clamp(max=capacity)
        self.edges = edge.new_zeros(capacity + 1).scatter_(0, slot, edge)[:capacity]
        edge_of_pair = torch.full_like(reverse_pairs, len(order), dtype=torch.int64)
        edge_of_pair = edge_of_pair.scatter_(0, order, edge)
        gate_or_none = torch.cat([self.of_edge, self.of_edge.new_full((1,), -1)])
        self.of_reverse_edge = gate_or_none[edge_of_pair[reverse_pairs[order]]]
        self.reverse = self.of_reverse_edge[self.edges]
        starts = torch.cat([total.new_zeros(1), total])
        self.segments = starts[index.segments.long()].to(torch.int32)
        self.count = self.segments[-1:]
        self.centers = index.centers[self.edges]
        self.neighbors = index.neighbors[self.edges]
        self.edges = self.edges.to(torch.int32)
        self.n_atoms = index.n_atoms
        self.per_pair, self.share = per_pair, share
        self.rows, self.gradient_rows = capacity, capacity
        self.row_edges, self.row_count = self.edges, self.count
        self.row_centers, self.row_neighbors = self.centers, self.neighbors
        self.row_of = self.reverse
        if per_pair:
            self._pair_up()

    def _pair_up(self):
        gate = torch.arange(self.capacity, device=self.edges.device)
        reverse = self.reverse.long()
        owner = (gate < self.count) & (gate < reverse)
        total = torch.cumsum(owner, 0)
        self.rows = (self.capacity + 1) // 2
        self.gradient_rows = 2 * self.rows
        slot = torch.where(owner, total - 1, self.rows)
        owners = gate.new_zeros(self.rows + 1).scatter_(0, slot, gate)[: self.rows]
        self.row_count = total[-1:].to(torch.int32)
        self.row_edges = self.edges[owners]
        self.row_centers = self.centers[owners]
        self.row_neighbors = self.neighbors[owners]
        first = torch.where(owner, gate, reverse.clamp(min=0))
        row = total[first] - 1
        self.row_of = row.to(torch.int32)
        signed = (2 * row + (~owner).long()).to(torch.int32)
        signed = torch.cat([signed, signed.new_full((1,), -1)])
        self.of_edge = signed[self.of_edge.long()]
        self.of_reverse_edge = signed[self.of_reverse_edge.long()]


class GateWeights:
    """The weights of the gates of one layer, with their constant factors folded in,
    and the table [P, n_r - 1, 4, width + 1] of the cubic coefficients of T and s."""

    def __init__(self, gates, k_max_l: List[int], dtype: torch.dtype):
        def folded(linear, factor: float = 1.0):
            w = linear.linear_layer.weight.detach().T * linear.n_feat_in ** (-0.5)
            return (factor * w).to(dtype).contiguous()

        self.l_max = gates.l_max
        self.per_pair = isinstance(gates, SymmetricEdgeGates)
        self.share = gates.share
        self.radial = folded(gates.radial, 0.5).double()
        self.center = folded(gates.center, 0.5)
        self.neighbor = self.center if self.per_pair else folded(gates.neighbor, 0.5)
        self.projections = [folded(linear) for linear in gates.projections]
        self.direction = folded(gates.direction, 0.5)
        self.hidden = folded(gates.hidden)
        self.out = torch.cat([folded(linear) for linear in gates.linear_out], dim=1)
        self.table: Optional[torch.Tensor] = None

    def build_table(self, c01, c23, cutoff_table, dtype: torch.dtype):
        """:param c01, c23: the radial tables of the layer, [P, n_r - 1, 2, C]
        :param cutoff_table: s and its derivative on the nodes, [n_r, 2, 1]"""
        W = self.radial.to(c01.device)
        T = torch.cat([c01, c23], dim=2)[..., : len(W)].double() @ W
        s = torch.cat(cubic_coefficients(cutoff_table), dim=-2)
        s = s.to(T).expand(len(T), -1, -1, -1)
        self.table = torch.cat([T, s], dim=-1).to(dtype).contiguous()

    def apply(self, fn):
        self.center, self.neighbor = fn(self.center), fn(self.neighbor)
        self.projections = [fn(w) for w in self.projections]
        self.direction, self.hidden = fn(self.direction), fn(self.hidden)
        self.out = fn(self.out)
        if self.table is not None:
            self.table = fn(self.table)

    def atom_features(self, coupled: List[torch.Tensor]):
        """a_c and a_n [N, width], and P [N, (l_max + 1)^2 - 1, 2 p], the channels of
        the centers first, or [.., p] with ``per_pair``, from the normalized features of
        each order."""
        scalars = coupled[0][:, 0]
        P = torch.cat(
            [f @ w for f, w in zip(coupled[1:], self.projections, strict=True)], dim=1
        )
        a_c = scalars @ self.center
        return a_c, a_c if self.per_pair else scalars @ self.neighbor, P


@triton.jit
def _dot(a, b, TF32: tl.constexpr):
    # tl.dot sums over at least 8 columns
    if a.shape[1] < 8:
        return tl.sum(a[:, :, None] * b[None, :, :], axis=1)
    elif TF32:
        return tl.dot(a, b, input_precision="tf32")
    else:
        return tl.dot(a, b, input_precision="ieee")


@triton.jit
def _silu(x):
    p = 1.0 / (1.0 + tl.exp(-x))
    return x * p, p * (1.0 + x * (1.0 - p))


@triton.jit
def _gate_table(T_ptr, t, pair, w, n_r, stride_r, stride_pair, Q: tl.constexpr):
    """Values and derivatives in t of the columns w of the table, for a block of
    edges."""
    v = t * (n_r - 1.0)
    k = tl.minimum(tl.maximum(tl.floor(v), 0.0), n_r - 2.0)
    u = (v - k)[:, None]
    ptr = T_ptr + (pair.to(tl.int32) * stride_pair + k.to(tl.int32) * stride_r)[:, None]
    ptr = ptr + w[None, :]
    c0 = tl.load(ptr)
    c1 = tl.load(ptr + Q)
    c2 = tl.load(ptr + 2 * Q)
    c3 = tl.load(ptr + 3 * Q)
    value = c0 + u * (c1 + u * (c2 + u * c3))
    return value, (c1 + u * (2.0 * c2 + 3.0 * u * c3)) * (n_r - 1.0)


@triton.jit
def _direction_weights(
    D_ptr, index: tl.constexpr, p, w, NP: tl.constexpr, W: tl.constexpr
):
    return tl.load(D_ptr + (index * NP + p)[:, None] * W + w[None, :])


@triton.jit
def _pair_projection(
    P_ptr,
    i,
    j,
    l: tl.constexpr,  # noqa: E741
    m: tl.constexpr,
    p,
    NLM: tl.constexpr,
    NP: tl.constexpr,
):
    ptr = P_ptr + (m - 1) * NP + p[None, :]
    Pi = tl.load(ptr + i[:, None] * (NLM * NP))
    Pj = tl.load(ptr + j[:, None] * (NLM * NP))
    if l % 2 == 1:
        return Pi - Pj
    else:
        return Pi + Pj


@triton.jit
def _gate_input(
    e,
    i,
    j,
    sh_ptr,
    NSH,
    coords_ptr,
    T_ptr,
    n_r,
    stride_r,
    stride_pair,
    Ac_ptr,
    An_ptr,
    P_ptr,
    D_ptr,
    LMAX: tl.constexpr,
    W: tl.constexpr,
    NP: tl.constexpr,
    TF32: tl.constexpr,
    PER_PAIR: tl.constexpr,
):
    """The input of the first activation, the cutoff function, and their derivatives
    in t."""
    w = tl.arange(0, W)
    p = tl.arange(0, NP)
    t = tl.load(coords_ptr + e * 2)
    pair = tl.load(coords_ptr + e * 2 + 1)
    x, dx = _gate_table(T_ptr, t, pair, w, n_r, stride_r, stride_pair, W + 1)
    s, ds = _gate_table(
        T_ptr, t, pair, W + tl.arange(0, 1), n_r, stride_r, stride_pair, W + 1
    )
    x += tl.load(Ac_ptr + i[:, None] * W + w[None, :])
    x += tl.load(An_ptr + j[:, None] * W + w[None, :])
    NLM: tl.constexpr = (LMAX + 1) * (LMAX + 1) - 1
    for l in tl.static_range(1, LMAX + 1):  # noqa: E741
        if PER_PAIR:
            q = tl.zeros((e.shape[0], NP), dtype=x.dtype)
            for m in tl.static_range(l * l, (l + 1) * (l + 1)):
                Y = tl.load(sh_ptr + e * NSH + m)
                q += Y[:, None] * _pair_projection(P_ptr, i, j, l, m, p, NLM, NP)
            x += _dot(q, _direction_weights(D_ptr, l - 1, p, w, NP, W), TF32)
        else:
            for role in tl.static_range(2):
                if role == 0:
                    atom = i
                else:
                    atom = j
                q = tl.zeros((e.shape[0], NP), dtype=x.dtype)
                for m in tl.static_range(l * l, (l + 1) * (l + 1)):
                    Y = tl.load(sh_ptr + e * NSH + m)
                    q += Y[:, None] * tl.load(
                        P_ptr
                        + atom[:, None] * (NLM * 2 * NP)
                        + ((m - 1) * 2 + role) * NP
                        + p[None, :]
                    )
                x += _dot(
                    q, _direction_weights(D_ptr, 2 * (l - 1) + role, p, w, NP, W), TF32
                )
    return x, dx, s, ds


@triton.jit
def _gate_forward_kernel(
    sh_ptr,
    NSH,
    coords_ptr,
    T_ptr,
    n_r,
    stride_r,
    stride_pair,
    Ac_ptr,
    An_ptr,
    P_ptr,
    D_ptr,
    H_ptr,
    O_ptr,
    edges_ptr,
    centers_ptr,
    neighbors_ptr,
    count_ptr,
    out_ptr,
    C,
    LMAX: tl.constexpr,
    W: tl.constexpr,
    NP: tl.constexpr,
    TF32: tl.constexpr,
    PER_PAIR: tl.constexpr,
    BE: tl.constexpr,
    BC: tl.constexpr,
    NC: tl.constexpr,
):
    """The factors [G, C] of the first ``count`` gates."""
    count = tl.load(count_ptr)
    start = tl.program_id(0) * BE
    if start >= count:
        return
    g = start + tl.arange(0, BE)
    g_mask = g < count
    g = tl.minimum(g, count - 1).to(tl.int64)
    x, _, s, _ = _gate_input(
        tl.load(edges_ptr + g),
        tl.load(centers_ptr + g),
        tl.load(neighbors_ptr + g),
        sh_ptr,
        NSH,
        coords_ptr,
        T_ptr,
        n_r,
        stride_r,
        stride_pair,
        Ac_ptr,
        An_ptr,
        P_ptr,
        D_ptr,
        LMAX,
        W,
        NP,
        TF32,
        PER_PAIR,
    )
    w = tl.arange(0, W)
    x, _ = _silu(x)
    x, _ = _silu(_dot(x, tl.load(H_ptr + w[:, None] * W + w[None, :]), TF32))
    x = x * s
    for block in range(NC):
        c = block * BC + tl.arange(0, BC)
        weight = tl.load(
            O_ptr + w[:, None] * C + c[None, :], mask=(c < C)[None, :], other=0.0
        )
        tl.store(
            out_ptr + g[:, None] * C + c[None, :],
            (1.0 + _dot(x, weight, TF32)).to(out_ptr.dtype.element_ty),
            mask=g_mask[:, None] & (c < C)[None, :],
        )


@triton.jit
def _gate_backward_kernel(
    sh_ptr,
    NSH,
    coords_ptr,
    T_ptr,
    n_r,
    stride_r,
    stride_pair,
    Ac_ptr,
    An_ptr,
    P_ptr,
    D_ptr,
    H_ptr,
    O_ptr,
    edges_ptr,
    centers_ptr,
    neighbors_ptr,
    count_ptr,
    grad_ptr,
    grad_sh_ptr,
    grad_coords_ptr,
    grad_x_ptr,
    grad_q_ptr,
    C,
    LMAX: tl.constexpr,
    W: tl.constexpr,
    NP: tl.constexpr,
    TF32: tl.constexpr,
    PER_PAIR: tl.constexpr,
    BE: tl.constexpr,
    BC: tl.constexpr,
    NC: tl.constexpr,
):
    """From the gradient [G, C] of the factors, those of the spherical harmonics and of
    the coordinates of the edges, of the input of the first activation [G, width], and
    of the projections q [G, 2 l_max, p]; with PER_PAIR, from the gradients [2 G, C] of
    both edges of each pair, and q [G, l_max, p]."""
    count = tl.load(count_ptr)
    start = tl.program_id(0) * BE
    if start >= count:
        return
    g = start + tl.arange(0, BE)
    g_mask = g < count
    g = tl.minimum(g, count - 1).to(tl.int64)
    e = tl.load(edges_ptr + g)
    i = tl.load(centers_ptr + g)
    j = tl.load(neighbors_ptr + g)
    x, dx, s, ds = _gate_input(
        e,
        i,
        j,
        sh_ptr,
        NSH,
        coords_ptr,
        T_ptr,
        n_r,
        stride_r,
        stride_pair,
        Ac_ptr,
        An_ptr,
        P_ptr,
        D_ptr,
        LMAX,
        W,
        NP,
        TF32,
        PER_PAIR,
    )
    w = tl.arange(0, W)
    p = tl.arange(0, NP)
    x, d0 = _silu(x)
    hidden = tl.load(H_ptr + w[:, None] * W + w[None, :])
    h, d1 = _silu(_dot(x, hidden, TF32))
    grad = tl.zeros((BE, W), dtype=grad_ptr.dtype.element_ty)
    for block in range(NC):
        c = block * BC + tl.arange(0, BC)
        weight = tl.load(
            O_ptr + w[:, None] * C + c[None, :], mask=(c < C)[None, :], other=0.0
        )
        c_mask = g_mask[:, None] & (c < C)[None, :]
        if PER_PAIR:
            row_ptr = grad_ptr + g[:, None] * (2 * C) + c[None, :]
            grad_c = tl.load(row_ptr, mask=c_mask, other=0.0)
            grad_c += tl.load(row_ptr + C, mask=c_mask, other=0.0)
        else:
            row_ptr = grad_ptr + g[:, None] * C + c[None, :]
            grad_c = tl.load(row_ptr, mask=c_mask, other=0.0)
        grad += _dot(grad_c, tl.trans(weight), TF32)
    grad_s = tl.sum(grad * h, axis=1)
    grad = _dot(grad * d1 * s, tl.trans(hidden), TF32) * d0
    tl.store(
        grad_coords_ptr + e * 2,
        tl.sum(grad * dx, axis=1) + grad_s * tl.sum(ds, axis=1),
        mask=g_mask,
    )
    tl.store(grad_x_ptr + g[:, None] * W + w[None, :], grad, mask=g_mask[:, None])
    NLM: tl.constexpr = (LMAX + 1) * (LMAX + 1) - 1
    for l in tl.static_range(1, LMAX + 1):  # noqa: E741
        if PER_PAIR:
            q = _dot(
                grad, tl.trans(_direction_weights(D_ptr, l - 1, p, w, NP, W)), TF32
            )
            q_ptr = grad_q_ptr + (g[:, None] * LMAX + l - 1) * NP + p[None, :]
            tl.store(q_ptr, q, mask=g_mask[:, None])
            for m in tl.static_range(l * l, (l + 1) * (l + 1)):
                P_pair = _pair_projection(P_ptr, i, j, l, m, p, NLM, NP)
                tl.store(
                    grad_sh_ptr + e * NSH + m, tl.sum(q * P_pair, axis=1), mask=g_mask
                )
        else:
            qc = _dot(
                grad, tl.trans(_direction_weights(D_ptr, 2 * l - 2, p, w, NP, W)), TF32
            )
            qn = _dot(
                grad, tl.trans(_direction_weights(D_ptr, 2 * l - 1, p, w, NP, W)), TF32
            )
            q_ptr = grad_q_ptr + g[:, None] * (2 * LMAX * NP) + p[None, :]
            tl.store(q_ptr + (2 * l - 2) * NP, qc, mask=g_mask[:, None])
            tl.store(q_ptr + (2 * l - 1) * NP, qn, mask=g_mask[:, None])
            for m in tl.static_range(l * l, (l + 1) * (l + 1)):
                offset = (m - 1) * 2 * NP + p[None, :]
                Pc = tl.load(P_ptr + i[:, None] * (NLM * 2 * NP) + offset)
                Pn = tl.load(P_ptr + j[:, None] * (NLM * 2 * NP) + offset + NP)
                tl.store(
                    grad_sh_ptr + e * NSH + m,
                    tl.sum(qc * Pc + qn * Pn, axis=1),
                    mask=g_mask,
                )


@triton.jit
def _gate_atoms_kernel(
    sh_ptr,
    NSH,
    grad_x_ptr,
    grad_q_ptr,
    edges_ptr,
    reverse_ptr,
    segments_ptr,
    grad_c_ptr,
    grad_n_ptr,
    grad_P_ptr,
    LMAX: tl.constexpr,
    W: tl.constexpr,
    NP: tl.constexpr,
):
    """The gradients of the features of atom n, summed over its edges, where it is the
    center, and over their reverse edges, where it is the neighbor and whose spherical
    harmonics are those of the edges times (-1)^l."""
    n = tl.program_id(0)
    w = tl.arange(0, W)
    p = tl.arange(0, NP)
    NLM: tl.constexpr = (LMAX + 1) * (LMAX + 1) - 1
    sum_c = tl.zeros((W,), dtype=grad_x_ptr.dtype.element_ty)
    sum_n = tl.zeros((W,), dtype=grad_x_ptr.dtype.element_ty)
    acc = ()
    for _ in tl.static_range(2 * NLM):
        acc = acc + (tl.zeros((NP,), dtype=grad_x_ptr.dtype.element_ty),)
    for g in range(tl.load(segments_ptr + n), tl.load(segments_ptr + n + 1)):
        e = tl.load(edges_ptr + g)
        rev = tl.load(reverse_ptr + g)
        found = rev >= 0
        sum_c += tl.load(grad_x_ptr + g * W + w)
        sum_n += tl.load(grad_x_ptr + rev * W + w, mask=found, other=0.0)
        updated = ()
        for l in tl.static_range(1, LMAX + 1):  # noqa: E741
            qc = tl.load(grad_q_ptr + (g * 2 * LMAX + 2 * l - 2) * NP + p)
            qn = tl.load(
                grad_q_ptr + (rev * 2 * LMAX + 2 * l - 1) * NP + p,
                mask=found,
                other=0.0,
            )
            if l % 2 == 1:
                qn = -qn
            for m in tl.static_range(l * l, (l + 1) * (l + 1)):
                Y = tl.load(sh_ptr + e * NSH + m)
                updated = updated + (
                    acc[2 * (m - 1)] + Y * qc,
                    acc[2 * (m - 1) + 1] + Y * qn,
                )
        acc = updated
    tl.store(grad_c_ptr + n * W + w, sum_c)
    tl.store(grad_n_ptr + n * W + w, sum_n)
    for r in tl.static_range(2 * NLM):
        tl.store(grad_P_ptr + (n * 2 * NLM + r) * NP + p, acc[r])


@triton.jit
def _pair_gate_atoms_kernel(
    sh_ptr,
    NSH,
    grad_x_ptr,
    grad_q_ptr,
    edges_ptr,
    row_ptr,
    segments_ptr,
    grad_a_ptr,
    grad_P_ptr,
    LMAX: tl.constexpr,
    W: tl.constexpr,
    NP: tl.constexpr,
):
    """The gradients of the features of atom n, summed over the gates of which it is
    the center: with their own spherical harmonics, both atoms of a pair enter q
    alike."""
    n = tl.program_id(0)
    w = tl.arange(0, W)
    p = tl.arange(0, NP)
    NLM: tl.constexpr = (LMAX + 1) * (LMAX + 1) - 1
    total = tl.zeros((W,), dtype=grad_x_ptr.dtype.element_ty)
    acc = ()
    for _ in tl.static_range(NLM):
        acc = acc + (tl.zeros((NP,), dtype=grad_x_ptr.dtype.element_ty),)
    for g in range(tl.load(segments_ptr + n), tl.load(segments_ptr + n + 1)):
        e = tl.load(edges_ptr + g)
        row = tl.load(row_ptr + g)
        total += tl.load(grad_x_ptr + row * W + w)
        updated = ()
        for l in tl.static_range(1, LMAX + 1):  # noqa: E741
            q = tl.load(grad_q_ptr + (row * LMAX + l - 1) * NP + p)
            for m in tl.static_range(l * l, (l + 1) * (l + 1)):
                updated = updated + (acc[m - 1] + tl.load(sh_ptr + e * NSH + m) * q,)
        acc = updated
    tl.store(grad_a_ptr + n * W + w, total)
    for r in tl.static_range(NLM):
        tl.store(grad_P_ptr + (n * NLM + r) * NP + p, acc[r])


class GateFactors(torch.autograd.Function):
    """The factors [rows, C] on the radial functions of the gates, from the features of
    ``GateWeights.atom_features`` and the edge ``coords`` and ``sh`` of the messages.

    With ``tf32`` they are stored in float16, and their gradient, in float32, goes
    through the second output, a tensor of its shape without data."""

    BLOCK_E = 64
    BLOCK_C = 32
    NUM_WARPS = 4

    @staticmethod
    def _args(gates: GateIndex, weights: GateWeights, coords, sh, a_c, a_n, P):
        T = weights.table
        args = (
            sh,
            sh.shape[1],
            coords,
            T,
            T.shape[1] + 1,
            T.stride(1),
            T.stride(0),
            a_c,
            a_n,
            P,
            weights.direction,
            weights.hidden,
            weights.out,
            gates.row_edges,
            gates.row_centers,
            gates.row_neighbors,
            gates.row_count,
        )
        C, block_e = weights.out.shape[1], GateFactors.BLOCK_E
        kwargs = {
            "LMAX": weights.l_max,
            "W": weights.hidden.shape[0],
            "NP": P.shape[2] if gates.per_pair else P.shape[2] // 2,
            "PER_PAIR": gates.per_pair,
            "BE": block_e,
            "BC": GateFactors.BLOCK_C,
            "NC": triton.cdiv(C, GateFactors.BLOCK_C),
            "num_warps": GateFactors.NUM_WARPS,
        }
        return (triton.cdiv(gates.rows, block_e),), args, C, kwargs

    @staticmethod
    def forward(
        ctx, gates: GateIndex, weights: GateWeights, tf32: bool, coords, sh, a_c, a_n, P
    ):
        tensors = [t.contiguous() for t in (coords, sh, a_c, a_n, P)]
        grid, args, C, kwargs = GateFactors._args(gates, weights, *tensors)
        out = sh.new_empty((gates.rows, C), dtype=torch.float16 if tf32 else sh.dtype)
        _gate_forward_kernel[grid](*args, out, C, **kwargs, TF32=tf32)
        ctx.gates, ctx.weights, ctx.tf32 = gates, weights, tf32
        ctx.save_for_backward(*tensors)
        ctx.mark_non_differentiable(out)
        ctx.set_materialize_grads(False)
        return out, sh.new_zeros(()).expand(gates.gradient_rows, C)

    @staticmethod
    def backward(ctx, _, grad):
        gates, weights = ctx.gates, ctx.weights
        coords, sh, a_c, a_n, P = ctx.saved_tensors
        grid, args, C, kwargs = GateFactors._args(gates, weights, *ctx.saved_tensors)
        LMAX, W, NP = (kwargs[k] for k in ("LMAX", "W", "NP"))
        grad_coords, grad_sh = torch.zeros_like(coords), torch.zeros_like(sh)
        grad_x = sh.new_empty((gates.rows, W))
        grad_q = sh.new_empty((gates.rows, LMAX if gates.per_pair else 2 * LMAX, NP))
        _gate_backward_kernel[grid](
            *args,
            grad.contiguous(),
            grad_sh,
            grad_coords,
            grad_x,
            grad_q,
            C,
            **kwargs,
            TF32=ctx.tf32,
        )
        if gates.per_pair:
            grad_a, grad_P = torch.empty_like(a_c), torch.empty_like(P)
            _pair_gate_atoms_kernel[(gates.n_atoms,)](
                sh,
                sh.shape[1],
                grad_x,
                grad_q,
                gates.edges,
                gates.row_of,
                gates.segments,
                grad_a,
                grad_P,
                LMAX=LMAX,
                W=W,
                NP=NP,
                num_warps=1,
            )
            return None, None, None, grad_coords, grad_sh, grad_a, None, grad_P
        grads = [torch.empty_like(t) for t in (a_c, a_n, P)]
        _gate_atoms_kernel[(gates.n_atoms,)](
            sh,
            sh.shape[1],
            grad_x,
            grad_q,
            gates.edges,
            gates.reverse,
            gates.segments,
            *grads,
            LMAX=LMAX,
            W=W,
            NP=NP,
            num_warps=1,
        )
        return None, None, None, grad_coords, grad_sh, *grads
