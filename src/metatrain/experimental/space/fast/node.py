"""CG iteration (RMSNorm -> linear -> tensor product -> linear -> residual) as two
GEMMs around one elementwise kernel.

For one feature group, with X [N, d*d, K] the features of N atoms, the iteration is

    Y = X + r^2 (U U) @ W_out,   U = X @ W_in,

where r^2 = 1 / (mean(X^2) + eps) per atom, (U U)[i, k] = sum_j U[i, j] U[j, k] runs
over the d x d components of each channel, and the RMSNorm weights and all constant
factors are folded into W_in [K, K2] and W_out [K2, K]. The kernel computes r^2 and
the tensor product in one pass, and the residual is added by the second GEMM.
"""

import math
import os

import torch
import triton
import triton.language as tl


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


@triton.jit
def _load_rows_2d(ptr, a, a_mask, R: tl.constexpr, K, c, c_mask):
    """The R component tiles [BA, C] of the atoms ``a`` of a [N, R, K] tensor."""
    out = ()
    mask = a_mask[:, None] & c_mask[None, :]
    for r in tl.static_range(R):
        out = out + (tl.load(ptr + a[:, None] * (R * K) + r * K + c[None, :], mask=mask, other=0.0),)
    return out


@triton.jit
def _matmul_components(U, V, D: tl.constexpr):
    """P[i, k] = sum_j U[i, j] V[j, k], for tuples of D * D component tiles."""
    P = ()
    for i in tl.static_range(D):
        for k in tl.static_range(D):
            p = U[i * D] * V[k]
            for j in tl.static_range(1, D):
                p += U[i * D + j] * V[j * D + k]
            P = P + (p,)
    return P


@triton.jit
def _inverse_rms2(X, eps, D2: tl.constexpr, K):
    ss = tl.sum(X[0] * X[0], axis=1)
    for r in tl.static_range(1, D2):
        ss += tl.sum(X[r] * X[r], axis=1)
    return 1.0 / (ss / (D2 * K) + eps)


@triton.jit
def _tp_forward_kernel(
    X_ptr, U_ptr, P_ptr, Y_ptr, N, K, K2, eps,
    D: tl.constexpr, BA: tl.constexpr, BK: tl.constexpr, BK2: tl.constexpr,
):
    """P = r^2 (U U), and Y = X, to which the output GEMM adds P @ W_out"""
    a = tl.program_id(0) * BA + tl.arange(0, BA)
    a_mask = a < N
    k = tl.arange(0, BK)
    k_mask = k < K
    X = _load_rows_2d(X_ptr, a, a_mask, D * D, K, k, k_mask)
    r2 = _inverse_rms2(X, eps, D * D, K)
    for r in tl.static_range(D * D):
        tl.store(
            Y_ptr + a[:, None] * (D * D * K) + r * K + k[None, :], X[r],
            mask=a_mask[:, None] & k_mask[None, :],
        )
    c = tl.arange(0, BK2)
    c_mask = c < K2
    U = _load_rows_2d(U_ptr, a, a_mask, D * D, K2, c, c_mask)
    P = _matmul_components(U, U, D)
    mask = a_mask[:, None] & c_mask[None, :]
    for r in tl.static_range(D * D):
        tl.store(P_ptr + a[:, None] * (D * D * K2) + r * K2 + c[None, :], P[r] * r2[:, None], mask=mask)


@triton.jit
def _tp_backward_kernel(
    X_ptr, G_ptr, U_ptr, GW_ptr, dU_ptr, G2_ptr, N, K, K2, eps,
    D: tl.constexpr, BA: tl.constexpr, BK: tl.constexpr, BK2: tl.constexpr,
):
    """With GW = G @ W_out^T: dU = r^2 (GW U^T + U^T GW) over the components, and
    G2 = G - 2 r^4 sum(GW * (U U)) / n X, the gradient flowing through r^2 added to
    the residual one."""
    a = tl.program_id(0) * BA + tl.arange(0, BA)
    a_mask = a < N
    k = tl.arange(0, BK)
    k_mask = k < K
    X = _load_rows_2d(X_ptr, a, a_mask, D * D, K, k, k_mask)
    r2 = _inverse_rms2(X, eps, D * D, K)
    c = tl.arange(0, BK2)
    c_mask = c < K2
    mask = a_mask[:, None] & c_mask[None, :]
    U = _load_rows_2d(U_ptr, a, a_mask, D * D, K2, c, c_mask)
    GW = _load_rows_2d(GW_ptr, a, a_mask, D * D, K2, c, c_mask)
    P = _matmul_components(U, U, D)
    sigma = tl.sum(GW[0] * P[0], axis=1)
    for r in tl.static_range(1, D * D):
        sigma += tl.sum(GW[r] * P[r], axis=1)
    # dU[i, j] = sum_m GW[i, m] U[j, m] + sum_m U[m, i] GW[m, j]
    for i in tl.static_range(D):
        for j in tl.static_range(D):
            du = GW[i * D] * U[j * D] + U[i] * GW[j]
            for m in tl.static_range(1, D):
                du += GW[i * D + m] * U[j * D + m] + U[m * D + i] * GW[m * D + j]
            tl.store(
                dU_ptr + a[:, None] * (D * D * K2) + (i * D + j) * K2 + c[None, :],
                du * r2[:, None], mask=mask,
            )

    coef = -2.0 * r2 * r2 * sigma / (D * D * K)
    G = _load_rows_2d(G_ptr, a, a_mask, D * D, K, k, k_mask)
    for r in tl.static_range(D * D):
        tl.store(
            G2_ptr + a[:, None] * (D * D * K) + r * K + k[None, :],
            G[r] + coef[:, None] * X[r], mask=a_mask[:, None] & k_mask[None, :],
        )


def _launch(d: int, n_atoms: int, K2: int):
    """Atoms per program and warps: about 4096 tensor-product elements per program."""
    block = _next_pow2(max(1, min(64, 4096 // (d * d * _next_pow2(K2))) + 1)) // 2
    return (triton.cdiv(n_atoms, block),), block, 4


class CGIteration(torch.autograd.Function):
    """``Y = X + r^2 (U U) @ W_out`` with ``U = X @ W_in``, for X [N, d, d, K]; the
    weights are frozen, so only the gradient with respect to X is returned."""

    @staticmethod
    def forward(ctx, X, W_in, W_out, eps: float):
        N, d, _, K = X.shape
        K2 = W_in.shape[1]
        X = X.contiguous()
        U = X.view(-1, K) @ W_in
        P = torch.empty_like(U)
        Y = torch.empty_like(X)
        grid, BA, num_warps = _launch(d, N, K2)
        _tp_forward_kernel[grid](
            X, U, P, Y, N, K, K2, eps, D=d, BA=BA, BK=_next_pow2(K), BK2=_next_pow2(K2),
            num_warps=num_warps,
        )
        Y.view(-1, K).addmm_(P, W_out)
        ctx.save_for_backward(X, U, W_in, W_out)
        ctx.eps = eps
        return Y

    @staticmethod
    def backward(ctx, G):
        X, U, W_in, W_out = ctx.saved_tensors
        N, d, _, K = X.shape
        K2 = W_in.shape[1]
        G = G.contiguous()
        GW = G.view(-1, K) @ W_out.T
        dU = torch.empty_like(U)
        G2 = torch.empty_like(X)
        grid, BA, num_warps = _launch(d, N, K2)
        _tp_backward_kernel[grid](
            X, G, U, GW, dU, G2, N, K, K2, ctx.eps, D=d, BA=BA, BK=_next_pow2(K),
            BK2=_next_pow2(K2), num_warps=num_warps,
        )
        G2.view(-1, K).addmm_(dU, W_in.T)
        return G2, None, None, None


def fold_cg_weights(iteration, group: int, d: int):
    """(W_in [K, K2], W_out [K2, K], eps) of one group of a ``CGIteration`` module,
    with the RMSNorm weight, the linear normalizations and the 1 / sqrt(d) of the
    tensor product folded in."""
    norm = iteration.rmsnorm.rmsnorms[group]
    lin_in = iteration.linear_in.linears[group]
    lin_out = iteration.linear_out.linears[group]
    W_in = lin_in.linear_layer.weight * norm.weight[None, :] * lin_in.n_feat_in ** (-0.5)
    W_out = lin_out.linear_layer.weight * lin_out.n_feat_in ** (-0.5) / math.sqrt(d)
    return W_in.T.detach().contiguous(), W_out.T.detach().contiguous(), norm.eps


_CHAIN = None


def _chain_extension():
    """The CUDA kernels of ``CGChain``, compiled on first use."""
    global _CHAIN
    if _CHAIN is None:
        from torch.utils.cpp_extension import load

        source = os.path.join(os.path.dirname(__file__), "cg_chain.cu")
        _CHAIN = load("space_cg_chain", [source], extra_cuda_cflags=["-O3"])
    return _CHAIN


def chain_supported(X: torch.Tensor, W_in: torch.Tensor) -> bool:
    """Whether ``CGChain`` handles these features and weights: float32 on CUDA, with
    d = 1 or 3, 64 channels and 128 hidden ones."""
    return (
        X.is_cuda and X.dtype == torch.float32 and X.shape[1] in (1, 3)
        and tuple(W_in.shape[-2:]) == (64, 128)
    )


class CGChain(torch.autograd.Function):
    """``CGIteration`` applied with the weights W_in[t], W_out[t] for t = 0..NT-1, in
    one CUDA kernel that keeps the features of an atom in registers; only the inputs
    of the iterations are saved for the backward pass, which recomputes the rest."""

    @staticmethod
    def forward(ctx, X, W_in, W_out, W_in_t, W_out_t, eps: float):
        X = X.contiguous()
        Xs = X.new_empty((W_in.shape[0],) + X.shape)
        Y = torch.empty_like(X)
        _chain_extension().forward(X, W_in, W_out, Xs, Y, eps)
        ctx.save_for_backward(X, Xs, W_in, W_in_t, W_out_t)
        ctx.eps = eps
        return Y

    @staticmethod
    def backward(ctx, G):
        X, Xs, W_in, W_in_t, W_out_t = ctx.saved_tensors
        dX = torch.empty_like(X)
        _chain_extension().backward(X, Xs, G.contiguous(), W_in, W_in_t, W_out_t, dX, ctx.eps)
        return dX, None, None, None, None, None
