# mypy: disable-error-code="assignment"
"""Gated feed-forward block (``GatedFeedForward``) on the compact basis, as GEMMs on
component-major features between two Triton kernels.

For the groups g of X [N, d_g, d_g, K_g], the block computes

    Z_g = r_g U_g^T X_g,                       r_g = 1 / sqrt(mean(X_g^2) + eps),
    a_l = sum_{g >= l} Z_g[l] @ A_{l,g},       the orders l of the coupled basis,
    h_0 = silu(a_0),  h_l = a_l sigmoid(Z[0] @ B_l) for l > 0,
    Y_g[l] = h_l @ C_{l,g},                    X_g <- X_g + U_g Y_g,

where Z_g[l] are the components of order l of Z_g, Z[0] the scalars of all groups,
and the RMSNorm weights and the normalizations of the linear layers are folded into
the frozen A, B and C. Z and Y are stored component-major, [d_g^2, N, K_g], so that the
components of each order are a contiguous block of rows of every GEMM. The first kernel
computes r_g and Z_g, the second the residual update; the backward pass runs the same
kernels on the gradients.
"""

import math

import torch
import triton
import triton.language as tl

from .node import _launch, _next_pow2, _tensor_cores


@triton.jit
def _to_components_kernel(
    X_ptr,
    U_ptr,
    Z_ptr,
    R_ptr,
    N,
    K,
    eps,
    S: tl.constexpr,
    NORM: tl.constexpr,
    BA: tl.constexpr,
    BK: tl.constexpr,
):
    """Z[i, n] = r_n sum_s U[s, i] X[n, s], component-major, with r_n = 1 / sqrt(
    mean(X[n]^2) + eps) stored in R if NORM, and r_n = 1 otherwise."""
    a = tl.program_id(0) * BA + tl.arange(0, BA)
    a_mask = a < N
    c = tl.arange(0, BK)
    mask = a_mask[:, None] & (c < K)[None, :]
    X = ()
    for s in tl.static_range(S):
        X = X + (
            tl.load(
                X_ptr + a[:, None] * (S * K) + s * K + c[None, :], mask=mask, other=0.0
            ),
        )
    if NORM:
        squares = X[0] * X[0]
        for s in tl.static_range(1, S):
            squares += X[s] * X[s]
        r = 1.0 / tl.sqrt(tl.sum(squares, axis=1) / (S * K) + eps)
        tl.store(R_ptr + a, r, mask=a_mask)
    for i in tl.static_range(S):
        z = tl.load(U_ptr + i) * X[0]
        for s in tl.static_range(1, S):
            z += tl.load(U_ptr + s * S + i) * X[s]
        if NORM:
            z = z * r[:, None]
        tl.store(Z_ptr + i * (N * K) + a[:, None] * K + c[None, :], z, mask=mask)


@triton.jit
def _from_components_kernel(
    Y_ptr,
    U_ptr,
    X_ptr,
    G_ptr,
    R_ptr,
    Out_ptr,
    N,
    K,
    S: tl.constexpr,
    NORM: tl.constexpr,
    BA: tl.constexpr,
    BK: tl.constexpr,
):
    """With V[n, s] = sum_i U[s, i] Y[i, n] (Y component-major): Out = G + V, or, with
    NORM, Out = G + r V - r^3 sum(V X) / n X, the gradient with respect to X of the
    first kernel's Z contracted with Y, plus G."""
    a = tl.program_id(0) * BA + tl.arange(0, BA)
    a_mask = a < N
    c = tl.arange(0, BK)
    mask = a_mask[:, None] & (c < K)[None, :]
    Y = ()
    for i in tl.static_range(S):
        Y = Y + (
            tl.load(
                Y_ptr + i * (N * K) + a[:, None] * K + c[None, :], mask=mask, other=0.0
            ),
        )
    V = ()
    for s in tl.static_range(S):
        v = tl.load(U_ptr + s * S) * Y[0]
        for i in tl.static_range(1, S):
            v += tl.load(U_ptr + s * S + i) * Y[i]
        V = V + (v,)
    if NORM:
        r = tl.load(R_ptr + a, mask=a_mask, other=0.0)
        X = ()
        for s in tl.static_range(S):
            X = X + (
                tl.load(
                    X_ptr + a[:, None] * (S * K) + s * K + c[None, :],
                    mask=mask,
                    other=0.0,
                ),
            )
        products = V[0] * X[0]
        for s in tl.static_range(1, S):
            products += V[s] * X[s]
        coef = r * r * r * tl.sum(products, axis=1) / (S * K)
    for s in tl.static_range(S):
        ptr = a[:, None] * (S * K) + s * K + c[None, :]
        out = tl.load(G_ptr + ptr, mask=mask, other=0.0)
        if NORM:
            out += r[:, None] * V[s] - coef[:, None] * X[s]
        else:
            out += V[s]
        tl.store(Out_ptr + ptr, out, mask=mask)


@triton.jit
def _gate_kernel(
    A_ptr,
    Gate_ptr,
    H_ptr,
    N,
    W,
    W_all,
    offset,
    R: tl.constexpr,
    SILU: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """H[i, n, c] = A[i, n, c] sigmoid(Gate[n, offset + c]) over the R components i
    of A [R, N, W], or with SILU, H = silu(A)."""
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = e < N * W
    if not SILU:
        gate = tl.load(
            Gate_ptr + (e // W) * W_all + offset + e % W, mask=mask, other=0.0
        )
        s = tl.sigmoid(gate)
    for i in tl.static_range(R):
        a = tl.load(A_ptr + i * N * W + e, mask=mask, other=0.0)
        if SILU:
            h = a * tl.sigmoid(a)
        else:
            h = a * s
        tl.store(H_ptr + i * N * W + e, h, mask=mask)


@triton.jit
def _gate_backward_kernel(
    dH_ptr,
    A_ptr,
    Gate_ptr,
    dGate_ptr,
    N,
    W,
    W_all,
    offset,
    R: tl.constexpr,
    SILU: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """The gradients of ``_gate_kernel``: dH <- dH sigmoid(gate) in place and
    dGate[n, offset + c] = sum_i dH A sigmoid'(gate); with SILU, dH <- dH silu'(A)."""
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = e < N * W
    if not SILU:
        index = (e // W) * W_all + offset + e % W
        s = tl.sigmoid(tl.load(Gate_ptr + index, mask=mask, other=0.0))
        total = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(R):
        dh = tl.load(dH_ptr + i * N * W + e, mask=mask, other=0.0)
        a = tl.load(A_ptr + i * N * W + e, mask=mask, other=0.0)
        if SILU:
            sa = tl.sigmoid(a)
            da = dh * sa * (1.0 + a * (1.0 - sa))
        else:
            total += dh * a
            da = dh * s
        tl.store(dH_ptr + i * N * W + e, da, mask=mask)
    if not SILU:
        tl.store(dGate_ptr + index, total * s * (1.0 - s), mask=mask)


def _gate(A, gate, offset: int, order: int, backward_of=None, d_gate=None):
    """``_gate_kernel`` on A [(2l + 1) N, W], or with ``backward_of`` (the forward's A),
    ``_gate_backward_kernel`` on the gradient A, writing into ``d_gate``."""
    R = 2 * order + 1
    N = A.shape[0] // R
    W = A.shape[1]
    silu = order == 0
    W_all = 1 if silu else gate.shape[1]
    gate = A if silu else gate
    block = 1024
    grid = (triton.cdiv(N * W, block),)
    if backward_of is None:
        H = torch.empty_like(A)
        _gate_kernel[grid](
            A, gate, H, N, W, W_all, offset, R=R, SILU=silu, BLOCK=block, num_warps=4
        )
        return H
    _gate_backward_kernel[grid](
        A,
        backward_of,
        gate,
        A if d_gate is None else d_gate,
        N,
        W,
        W_all,
        offset,
        R=R,
        SILU=silu,
        BLOCK=block,
        num_warps=4,
    )
    return A


def _to_components(X, U, eps: float, norm: bool):
    """(Z [S, N, K], r [N]) of X [N, S, K] for the first kernel."""
    N, S, K = X.shape
    Z = torch.empty((S, N, K), dtype=X.dtype, device=X.device)
    r = torch.empty((N,) if norm else (1,), dtype=X.dtype, device=X.device)
    grid, BA, num_warps = _launch(math.isqrt(S), N, K)
    _to_components_kernel[grid](
        X,
        U,
        Z,
        r,
        N,
        K,
        eps,
        S=S,
        NORM=norm,
        BA=BA,
        BK=_next_pow2(K),
        num_warps=num_warps,
    )
    return Z, r


def _from_components(Y, U, G, X=None, r=None):
    """The second kernel: G + U Y, or with X and r, the gradient of the first."""
    N, S, K = G.shape
    out = torch.empty_like(G)
    norm = X is not None
    grid, BA, num_warps = _launch(math.isqrt(S), N, K)
    _from_components_kernel[grid](
        Y,
        U,
        X if norm else G,
        G,
        r if norm else G,
        out,
        N,
        K,
        S=S,
        NORM=norm,
        BA=BA,
        BK=_next_pow2(K),
        num_warps=num_warps,
    )
    return out


class FeedForwardWeights:
    """The frozen weights of one ``GatedFeedForward`` module, folded per order l and
    group g: A[l][g] [K_g, w_l], C[l][g] [w_l, K_g], B[g] [K_g, sum_{l > 0} w_l],
    with the coupling matrices U_g [d_g^2, d_g^2] and the RMSNorm epsilons."""

    def __init__(self, ff, U_dict, dtype) -> None:
        k_max_l = ff.k_max_l
        l_max = ff.l_max
        self.l_max = l_max
        self.sizes = [
            k_max_l[g] - (k_max_l[g + 1] if g < l_max else 0) for g in range(l_max + 1)
        ]
        self.d = [p + 1 for p in ff.padded_l_list]
        self.U = [U_dict[p].to(dtype).contiguous() for p in ff.padded_l_list]
        self.eps = [float(n.eps) for n in ff.rmsnorm.rmsnorms]
        norm = [n.weight.detach().to(dtype) for n in ff.rmsnorm.rmsnorms]
        # in the coupled input of order l, the groups g >= l in order; in its output,
        # group g at the channels [k_max_l[g + 1], k_max_l[g])
        self.A, self.C, gates = [], [], []
        for l, order in enumerate(ff.orders):  # noqa: E741
            W_in = order.linear_in.linear_layer.weight.detach().to(dtype)
            W_in = W_in * order.linear_in.n_feat_in ** (-0.5)
            W_out = order.linear_out.linear_layer.weight.detach().to(dtype)
            W_out = W_out * order.linear_out.n_feat_in ** (-0.5)
            A, C, start = [], [], 0
            for g in range(l_max + 1):
                if g < l:
                    A.append(None)
                    C.append(None)
                    continue
                cols = slice(start, start + self.sizes[g])
                start += self.sizes[g]
                A.append((W_in[:, cols] * norm[g][None, :]).T.contiguous())
                lo = k_max_l[g + 1] if g < l_max else 0
                C.append(W_out[lo : k_max_l[g]].T.contiguous())
            self.A.append(A)
            self.C.append(C)
            if order.gate is not None:
                W_g = order.gate.linear_layer.weight.detach().to(dtype)
                gates.append(W_g * order.gate.n_feat_in ** (-0.5))
        self.widths = [A[l].shape[1] for l, A in enumerate(self.A)]  # noqa: E741
        # the gates of all orders l > 0 at once, from the scalars of each group
        W_gate = torch.cat(gates, dim=0) if gates else None
        self.B, start = [], 0
        for g in range(l_max + 1):
            cols = slice(start, start + self.sizes[g])
            start += self.sizes[g]
            self.B.append(
                None
                if W_gate is None
                else (W_gate[:, cols] * norm[g][None, :]).T.contiguous()
            )

    def apply(self, fn) -> None:
        """Apply ``fn`` (as ``torch.nn.Module._apply`` does) to the tensors."""
        self.U = [fn(u) for u in self.U]
        self.A = [[None if a is None else fn(a) for a in A] for A in self.A]
        self.C = [[None if c is None else fn(c) for c in C] for C in self.C]
        self.B = [None if b is None else fn(b) for b in self.B]


def _rows(Z, l: int):  # noqa: E741
    """The rows of the components of order l of a component-major [S, N, K] tensor,
    as a [(2l + 1) N, K] matrix."""
    return Z[l * l : (l + 1) * (l + 1)].reshape(-1, Z.shape[-1])


class FeedForward(torch.autograd.Function):
    """``GatedFeedForward`` on the groups of features X_g [N, d_g, d_g, K_g], with its
    frozen weights folded by ``FeedForwardWeights``; only the gradients with respect
    to the features are returned. The matrix products run in TF32 with
    ``tensor_cores``."""

    @staticmethod
    def forward(ctx, weights: FeedForwardWeights, tensor_cores: bool, *X):
        w = weights
        X = [
            x.contiguous().view(len(x), d * d, x.shape[-1])
            for x, d in zip(X, w.d, strict=True)
        ]
        N = len(X[0])
        live = [g for g in range(w.l_max + 1) if w.sizes[g] > 0]
        Z, r = {}, {}
        for g in live:
            Z[g], r[g] = _to_components(X[g], w.U[g], w.eps[g], True)
        with _tensor_cores(tensor_cores):
            pre, gate = [], None
            for l in range(w.l_max + 1):  # noqa: E741
                groups = [g for g in live if g >= l]
                a = torch.empty(
                    (2 * l + 1) * N, w.widths[l], dtype=X[0].dtype, device=X[0].device
                )
                for i, g in enumerate(groups):
                    if i == 0:
                        torch.mm(_rows(Z[g], l), w.A[l][g], out=a)
                    else:
                        a.addmm_(_rows(Z[g], l), w.A[l][g])
                pre.append(a)
            if w.B[live[0]] is not None:
                for i, g in enumerate(live):
                    if i == 0:
                        gate = Z[g][0] @ w.B[g]
                    else:
                        gate.addmm_(Z[g][0], w.B[g])
            hidden = [
                _gate(a, gate, sum(w.widths[1:l]), l)
                for l, a in enumerate(pre)  # noqa: E741
            ]
            out = []
            for g, x in enumerate(X):
                if w.sizes[g] == 0:
                    out.append(x)
                    continue
                Y = torch.empty_like(Z[g])
                Y[(g + 1) ** 2 :].zero_()
                for l in range(g + 1):  # noqa: E741
                    torch.mm(hidden[l], w.C[l][g], out=_rows(Y, l))
                out.append(_from_components(Y, w.U[g], x))
        ctx.weights, ctx.tensor_cores = w, tensor_cores
        ctx.saved = (X, Z, r, pre, gate)
        return tuple(o.view(len(o), d, d, -1) for o, d in zip(out, w.d, strict=True))

    @staticmethod
    def backward(ctx, *G):
        w = ctx.weights
        X, Z, r, pre, gate = ctx.saved
        G = [
            g.contiguous().view(len(g), d * d, g.shape[-1])
            for g, d in zip(G, w.d, strict=True)
        ]
        live = [g for g in range(w.l_max + 1) if w.sizes[g] > 0]
        # Ut^T, so that the first kernel computes U^T G
        dY = {g: _to_components(G[g], w.U[g], 0.0, False)[0] for g in live}
        with _tensor_cores(ctx.tensor_cores):
            d_pre = []
            d_gate = None if gate is None else torch.empty_like(gate)
            for l, a in enumerate(pre):  # noqa: E741
                groups = [g for g in live if g >= l]
                dh = torch.empty_like(a)
                for i, g in enumerate(groups):
                    if i == 0:
                        torch.mm(_rows(dY[g], l), w.C[l][g].T, out=dh)
                    else:
                        dh.addmm_(_rows(dY[g], l), w.C[l][g].T)
                d_pre.append(_gate(dh, gate, sum(w.widths[1:l]), l, a, d_gate))
            grads = []
            for g, x in enumerate(X):
                if w.sizes[g] == 0:
                    grads.append(G[g])
                    continue
                dZ = torch.empty_like(Z[g])
                dZ[(g + 1) ** 2 :].zero_()
                for l in range(g + 1):  # noqa: E741
                    torch.mm(d_pre[l], w.A[l][g].T, out=_rows(dZ, l))
                if d_gate is not None:
                    dZ[0].addmm_(d_gate, w.B[g].T)
                grads.append(_from_components(dZ, w.U[g], G[g], x, r[g]))
        return (None, None) + tuple(
            g.view(len(g), d, d, -1) for g, d in zip(grads, w.d, strict=True)
        )
