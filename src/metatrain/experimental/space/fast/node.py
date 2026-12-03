# mypy: disable-error-code="assignment"
"""CG iteration (RMSNorm -> linear -> tensor product -> linear -> residual) as two
GEMMs around one elementwise kernel.

For one feature group, with X [N, d*d, K] the features of N atoms, the iteration is

    Y = X + r^2 (U U) @ W_out,   U = X @ W_in,

where r^2 = 1 / (mean(X^2) + eps) per atom, (U U)[i, k] = sum_j U[i, j] U[j, k] runs
over the d x d components of each channel, and the RMSNorm weights and all constant
factors are folded into W_in [K, K2] and W_out [K2, K]. The kernel computes r^2 and
the tensor product in one pass, and the residual is added by the second GEMM.

With float16 weights, the float32 features of a chain of iterations are stored in
float16 too: the matrix products run on tensor cores, accumulating in float32, and
the kernels compute in float32.

The linear layers around the message passing, ``NormLinear`` and ``ResidualLinear``,
are single GEMMs too, with their operands optionally rounded to TF32 in float32.
"""

import contextlib
import math
from typing import List, Tuple

import torch
import triton
import triton.language as tl


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


@triton.jit
def _load_rows_2d(ptr, a, a_mask, R: tl.constexpr, K, c, c_mask, HALF: tl.constexpr):
    """The R component tiles [BA, C] of the atoms ``a`` of a [N, R, K] tensor, in
    float32 if it is stored in float16 (HALF)."""
    out = ()
    mask = a_mask[:, None] & c_mask[None, :]
    for r in tl.static_range(R):
        tile = tl.load(
            ptr + a[:, None] * (R * K) + r * K + c[None, :], mask=mask, other=0.0
        )
        if HALF:
            tile = tile.to(tl.float32)
        out = out + (tile,)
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
    squares = X[0] * X[0]
    for r in tl.static_range(1, D2):
        squares += X[r] * X[r]
    return 1.0 / (tl.sum(squares, axis=1) / (D2 * K) + eps)


@triton.jit
def _tp_forward_kernel(
    X_ptr,
    U_ptr,
    P_ptr,
    Y_ptr,
    N,
    K,
    K2,
    eps,
    D: tl.constexpr,
    BA: tl.constexpr,
    BK: tl.constexpr,
    BK2: tl.constexpr,
    HALF: tl.constexpr,
):
    """P = r^2 (U U), and Y = X, to which the output GEMM adds P @ W_out"""
    a = tl.program_id(0) * BA + tl.arange(0, BA)
    a_mask = a < N
    k = tl.arange(0, BK)
    k_mask = k < K
    X = _load_rows_2d(X_ptr, a, a_mask, D * D, K, k, k_mask, HALF)
    r2 = _inverse_rms2(X, eps, D * D, K)
    for r in tl.static_range(D * D):
        tl.store(
            Y_ptr + a[:, None] * (D * D * K) + r * K + k[None, :],
            X[r].to(Y_ptr.dtype.element_ty),
            mask=a_mask[:, None] & k_mask[None, :],
        )
    c = tl.arange(0, BK2)
    c_mask = c < K2
    U = _load_rows_2d(U_ptr, a, a_mask, D * D, K2, c, c_mask, HALF)
    P = _matmul_components(U, U, D)
    mask = a_mask[:, None] & c_mask[None, :]
    for r in tl.static_range(D * D):
        tl.store(
            P_ptr + a[:, None] * (D * D * K2) + r * K2 + c[None, :],
            (P[r] * r2[:, None]).to(P_ptr.dtype.element_ty),
            mask=mask,
        )


@triton.jit
def _tp_backward_kernel(
    X_ptr,
    G_ptr,
    U_ptr,
    GW_ptr,
    dU_ptr,
    G2_ptr,
    N,
    K,
    K2,
    eps,
    D: tl.constexpr,
    BA: tl.constexpr,
    BK: tl.constexpr,
    BK2: tl.constexpr,
    HALF: tl.constexpr,
):
    """With GW = G @ W_out^T: dU = r^2 (GW U^T + U^T GW) over the components, and
    G2 = G - 2 r^4 sum(GW * (U U)) / n X, the gradient flowing through r^2 added to
    the residual one."""
    a = tl.program_id(0) * BA + tl.arange(0, BA)
    a_mask = a < N
    k = tl.arange(0, BK)
    k_mask = k < K
    X = _load_rows_2d(X_ptr, a, a_mask, D * D, K, k, k_mask, HALF)
    r2 = _inverse_rms2(X, eps, D * D, K)
    c = tl.arange(0, BK2)
    c_mask = c < K2
    mask = a_mask[:, None] & c_mask[None, :]
    U = _load_rows_2d(U_ptr, a, a_mask, D * D, K2, c, c_mask, HALF)
    GW = _load_rows_2d(GW_ptr, a, a_mask, D * D, K2, c, c_mask, HALF)
    P = _matmul_components(U, U, D)
    products = GW[0] * P[0]
    for r in tl.static_range(1, D * D):
        products += GW[r] * P[r]
    sigma = tl.sum(products, axis=1)
    # dU[i, j] = sum_m GW[i, m] U[j, m] + sum_m U[m, i] GW[m, j]
    for i in tl.static_range(D):
        for j in tl.static_range(D):
            du = GW[i * D] * U[j * D] + U[i] * GW[j]
            for m in tl.static_range(1, D):
                du += GW[i * D + m] * U[j * D + m] + U[m * D + i] * GW[m * D + j]
            tl.store(
                dU_ptr + a[:, None] * (D * D * K2) + (i * D + j) * K2 + c[None, :],
                (du * r2[:, None]).to(dU_ptr.dtype.element_ty),
                mask=mask,
            )

    coef = -2.0 * r2 * r2 * sigma / (D * D * K)
    G = _load_rows_2d(G_ptr, a, a_mask, D * D, K, k, k_mask, HALF)
    for r in tl.static_range(D * D):
        tl.store(
            G2_ptr + a[:, None] * (D * D * K) + r * K + k[None, :],
            (G[r] + coef[:, None] * X[r]).to(G2_ptr.dtype.element_ty),
            mask=a_mask[:, None] & k_mask[None, :],
        )


def _launch(d: int, n_atoms: int, K2: int):
    """Atoms per program and warps: about 4096 tensor-product elements per program."""
    block = _next_pow2(max(1, min(64, 4096 // (d * d * _next_pow2(K2)))) + 1) // 2
    return (triton.cdiv(n_atoms, block),), block, 4


@triton.jit
def _scale_kernel(
    src_ptr, dst_ptr, scale_ptr, n, INVERSE: tl.constexpr, BLOCK: tl.constexpr
):
    """dst = src * scale, or src / scale with INVERSE, in the precision of dst"""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    scale = tl.load(scale_ptr)
    value = tl.load(src_ptr + i, mask=mask, other=0.0).to(tl.float32)
    if INVERSE:
        value = value / scale
    else:
        value = value * scale
    tl.store(dst_ptr + i, value.to(dst_ptr.dtype.element_ty), mask=mask)


def _scaled(src, scale, dtype, inverse: bool):
    dst = torch.empty(src.shape, dtype=dtype, device=src.device)
    block = 1024
    _scale_kernel[(triton.cdiv(src.numel(), block),)](
        src, dst, scale, src.numel(), INVERSE=inverse, BLOCK=block, num_warps=4
    )
    return dst


class CGChain(torch.autograd.Function):
    """The iterations ``Y = X + r^2 (U U) @ W_out`` with ``U = X @ W_in``, applied in
    turn to X [N, d, d, K] for the ``weights`` (W_in, W_out, eps) of each of them.

    With float16 weights, float32 features run through the chain in float16. The
    weights are frozen, so only the gradient with respect to X is returned; it then
    also runs in float16, scaled to bring its largest element to 16. The backward
    pass recomputes U from the saved inputs of the iterations."""

    @staticmethod
    def forward(ctx, X, weights: List[Tuple[torch.Tensor, torch.Tensor, float]]):
        N, d, _, K = X.shape
        half = len(weights) > 0 and weights[0][0].dtype == torch.float16
        if half:
            x = X.to(torch.float16, memory_format=torch.contiguous_format)
        else:
            x = X.contiguous()
        inputs = []
        for W_in, W_out, eps in weights:
            K2 = W_in.shape[1]
            U = x.view(-1, K) @ W_in
            P = torch.empty_like(U)
            y = torch.empty_like(x)
            grid, BA, num_warps = _launch(d, N, K2)
            _tp_forward_kernel[grid](
                x,
                U,
                P,
                y,
                N,
                K,
                K2,
                eps,
                D=d,
                BA=BA,
                BK=_next_pow2(K),
                BK2=_next_pow2(K2),
                HALF=half,
                num_warps=num_warps,
            )
            y.view(-1, K).addmm_(P, W_out)
            inputs.append(x)
            x = y
        ctx.inputs, ctx.weights, ctx.half = inputs, weights, half
        return x.float() if half else x

    @staticmethod
    def backward(ctx, G):
        N, d, _, K = G.shape
        half = ctx.half
        G = G.contiguous()
        if half:
            scale = 16.0 / (torch.linalg.vector_norm(G, float("inf")) + 1e-30).reshape(
                1
            )
            g = _scaled(G, scale, torch.float16, False)
        else:
            g = G
        for (W_in, W_out, eps), x in zip(
            reversed(ctx.weights), reversed(ctx.inputs), strict=True
        ):
            K2 = W_in.shape[1]
            U = x.view(-1, K) @ W_in
            GW = g.view(-1, K) @ W_out.T
            dU = torch.empty_like(U)
            g2 = torch.empty_like(g)
            grid, BA, num_warps = _launch(d, N, K2)
            _tp_backward_kernel[grid](
                x,
                g,
                U,
                GW,
                dU,
                g2,
                N,
                K,
                K2,
                eps,
                D=d,
                BA=BA,
                BK=_next_pow2(K),
                BK2=_next_pow2(K2),
                HALF=half,
                num_warps=num_warps,
            )
            g2.view(-1, K).addmm_(dU, W_in.T)
            g = g2
        return (_scaled(g, scale, torch.float32, True) if half else g), None


@contextlib.contextmanager
def _tensor_cores(enabled: bool):
    """float32 matrix products on tensor cores, if ``enabled``: operands rounded to
    TF32 (10 bits of mantissa), accumulated in float32."""
    allowed = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = enabled
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = allowed


@triton.jit
def _norm_scale_kernel(
    X_ptr,
    H_ptr,
    N,
    K,
    K2,
    eps,
    D: tl.constexpr,
    BA: tl.constexpr,
    BK: tl.constexpr,
    BK2: tl.constexpr,
):
    """H <- r H, with r = 1 / sqrt(mean(X^2) + eps) per atom"""
    a = tl.program_id(0) * BA + tl.arange(0, BA)
    a_mask = a < N
    k = tl.arange(0, BK)
    X = _load_rows_2d(X_ptr, a, a_mask, D * D, K, k, k < K, False)
    r = tl.sqrt(_inverse_rms2(X, eps, D * D, K))
    c = tl.arange(0, BK2)
    mask = a_mask[:, None] & (c < K2)[None, :]
    for i in tl.static_range(D * D):
        ptr = H_ptr + a[:, None] * (D * D * K2) + i * K2 + c[None, :]
        tl.store(ptr, tl.load(ptr, mask=mask, other=0.0) * r[:, None], mask=mask)


@triton.jit
def _norm_scale_backward_kernel(
    X_ptr,
    G_ptr,
    H_ptr,
    GX_ptr,
    N,
    K,
    K2,
    eps,
    D: tl.constexpr,
    BA: tl.constexpr,
    BK: tl.constexpr,
    BK2: tl.constexpr,
):
    """With GX = G @ W^T: GX <- r GX - r^2 sum(G * H) / n X, the gradient of
    H = r X @ W with respect to X."""
    a = tl.program_id(0) * BA + tl.arange(0, BA)
    a_mask = a < N
    c = tl.arange(0, BK2)
    G = _load_rows_2d(G_ptr, a, a_mask, D * D, K2, c, c < K2, False)
    H = _load_rows_2d(H_ptr, a, a_mask, D * D, K2, c, c < K2, False)
    products = G[0] * H[0]
    for i in tl.static_range(1, D * D):
        products += G[i] * H[i]
    sigma = tl.sum(products, axis=1)
    k = tl.arange(0, BK)
    mask = a_mask[:, None] & (k < K)[None, :]
    X = _load_rows_2d(X_ptr, a, a_mask, D * D, K, k, k < K, False)
    r2 = _inverse_rms2(X, eps, D * D, K)
    r = tl.sqrt(r2)
    coef = r2 * sigma / (D * D * K)
    for i in tl.static_range(D * D):
        ptr = GX_ptr + a[:, None] * (D * D * K) + i * K + k[None, :]
        GX = tl.load(ptr, mask=mask, other=0.0)
        tl.store(ptr, r[:, None] * GX - coef[:, None] * X[i], mask=mask)


class NormLinear(torch.autograd.Function):
    """``H = r X @ W`` with ``r = 1 / sqrt(mean(X^2) + eps)`` per atom, for
    X [N, d, d, K]: RMSNorm and linear layer, with the RMSNorm weight and the
    normalization of the layer folded into the frozen W [K, K2]. The matrix products
    run in TF32 with ``tensor_cores``."""

    @staticmethod
    def forward(ctx, X, W, eps: float, tensor_cores: bool):
        N, d, _, K = X.shape
        K2 = W.shape[1]
        X = X.contiguous()
        with _tensor_cores(tensor_cores):
            H = X.view(-1, K) @ W
        grid, BA, num_warps = _launch(d, N, max(K, K2))
        _norm_scale_kernel[grid](
            X,
            H,
            N,
            K,
            K2,
            eps,
            D=d,
            BA=BA,
            BK=_next_pow2(K),
            BK2=_next_pow2(K2),
            num_warps=num_warps,
        )
        H = H.view(N, d, d, K2)
        ctx.save_for_backward(X, W, H)
        ctx.eps, ctx.tensor_cores = eps, tensor_cores
        return H

    @staticmethod
    def backward(ctx, G):
        X, W, H = ctx.saved_tensors
        N, d, _, K = X.shape
        K2 = W.shape[1]
        G = G.contiguous()
        with _tensor_cores(ctx.tensor_cores):
            GX = G.view(-1, K2) @ W.T
        grid, BA, num_warps = _launch(d, N, max(K, K2))
        _norm_scale_backward_kernel[grid](
            X,
            G,
            H,
            GX,
            N,
            K,
            K2,
            ctx.eps,
            D=d,
            BA=BA,
            BK=_next_pow2(K),
            BK2=_next_pow2(K2),
            num_warps=num_warps,
        )
        return GX.view_as(X), None, None, None


class ResidualLinear(torch.autograd.Function):
    """``Y = X + P @ W`` over the last dimension, with W [K2, K] frozen. The matrix
    products run in TF32 with ``tensor_cores``."""

    @staticmethod
    def forward(ctx, X, P, W, tensor_cores: bool):
        K2, K = W.shape
        with _tensor_cores(tensor_cores):
            Y = torch.addmm(X.reshape(-1, K), P.reshape(-1, K2), W)
        ctx.save_for_backward(W)
        ctx.shape, ctx.tensor_cores = P.shape, tensor_cores
        return Y.view(X.shape)

    @staticmethod
    def backward(ctx, G):
        (W,) = ctx.saved_tensors
        with _tensor_cores(ctx.tensor_cores):
            GP = G.reshape(-1, W.shape[1]) @ W.T
        return G, GP.view(ctx.shape), None, None


@triton.jit
def _component_kernel(
    X_ptr,
    M_ptr,
    Y_ptr,
    N,
    K,
    R: tl.constexpr,
    S: tl.constexpr,
    MASK: tl.constexpr,
    BA: tl.constexpr,
    BK: tl.constexpr,
):
    """Y[n, r, c] = sum_s M[r, s] X[n, s, c], over the entries of M with bit
    ``r S + s`` of MASK"""
    a = tl.program_id(0) * BA + tl.arange(0, BA)
    a_mask = a < N
    c = tl.arange(0, BK)
    mask = a_mask[:, None] & (c < K)[None, :]
    X = _load_rows_2d(X_ptr, a, a_mask, S, K, c, c < K, False)
    for r in tl.static_range(R):
        y = tl.zeros((BA, BK), dtype=Y_ptr.dtype.element_ty)
        for s in tl.static_range(S):
            if (MASK >> (r * S + s)) & 1:
                y += tl.load(M_ptr + r * S + s) * X[s]
        tl.store(Y_ptr + a[:, None] * (R * K) + r * K + c[None, :], y, mask=mask)


def component_matrix(M: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """M [R, S] and its transpose, each followed by the mask of its nonzero entries
    (bit ``r S + s``), as ``ComponentTransform`` takes them."""

    def bits(matrix):
        flat = matrix.reshape(-1).tolist()
        return sum(1 << i for i, value in enumerate(flat) if value != 0)

    Mt = M.T.contiguous()
    return M.contiguous(), Mt, bits(M), bits(Mt)


class ComponentTransform(torch.autograd.Function):
    """``Y[n, r] = sum_s M[r, s] X[n, s]`` over the components of X [N, S, K], for a
    constant, sparse M given with its transpose by ``component_matrix``, or with
    ``transpose`` for the transpose of M."""

    @staticmethod
    def forward(ctx, X, matrices, transpose: bool):
        M, Mt, mask, mask_t = matrices
        ctx.backward_matrix = (M, mask) if transpose else (Mt, mask_t)
        return _transform_components(X, *((Mt, mask_t) if transpose else (M, mask)))

    @staticmethod
    def backward(ctx, G):
        return _transform_components(G, *ctx.backward_matrix), None, None


def _transform_components(X, M, mask: int):
    N, S, K = X.shape
    R = M.shape[0]
    X = X.contiguous()
    Y = torch.empty((N, R, K), dtype=X.dtype, device=X.device)
    grid, BA, num_warps = _launch(math.isqrt(max(R, S)), N, K)
    _component_kernel[grid](
        X, M, Y, N, K, R=R, S=S, MASK=mask, BA=BA, BK=_next_pow2(K), num_warps=num_warps
    )
    return Y


def fold_cg_weights(iteration, group: int, d: int):
    """(W_in [K, K2], W_out [K2, K], eps) of one group of a ``CGIteration`` module,
    with the RMSNorm weight, the linear normalizations and the 1 / sqrt(d) of the
    tensor product folded in."""
    norm = iteration.rmsnorm.rmsnorms[group]
    lin_in = iteration.linear_in.linears[group]
    lin_out = iteration.linear_out.linears[group]
    W_in = (
        lin_in.linear_layer.weight * norm.weight[None, :] * lin_in.n_feat_in ** (-0.5)
    )
    W_out = lin_out.linear_layer.weight * lin_out.n_feat_in ** (-0.5) / math.sqrt(d)
    return W_in.T.detach().contiguous(), W_out.T.detach().contiguous(), norm.eps


def fold_message_weights(mp, group: int):
    """(W_in [K, K], eps, W_out [K, K]) of one group of a message-passing layer: the
    weights of ``NormLinear`` on its input, with the RMSNorm weight and the linear
    normalization folded in, and of ``ResidualLinear`` on its pooled messages."""
    norm = mp.rmsnorm.rmsnorms[group]
    lin_in = mp.linear_in.linears[group]
    lin_out = mp.linear_out.linears[group]
    W_in = (
        lin_in.linear_layer.weight * norm.weight[None, :] * lin_in.n_feat_in ** (-0.5)
    )
    W_out = lin_out.linear_layer.weight * lin_out.n_feat_in ** (-0.5)
    return W_in.T.detach().contiguous(), norm.eps, W_out.T.detach().contiguous()
