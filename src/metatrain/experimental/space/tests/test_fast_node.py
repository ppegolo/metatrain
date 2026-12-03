import pytest
import torch

from metatrain.experimental.space.fast.node import CGChain


def iterations(X, weights):
    """Y = X + r^2 (U U) @ W_out with U = X @ W_in, for each of the weights"""
    for W_in, W_out, eps in weights:
        U = X @ W_in
        product = torch.einsum("nijc,njkc->nikc", U, U)
        r2 = 1.0 / ((X**2).mean(dim=(1, 2, 3), keepdim=True) + eps)
        X = X + r2 * (product @ W_out)
    return X


@pytest.mark.parametrize("d", [1, 3])
@pytest.mark.parametrize(
    "dtype, weight_dtype, tolerance",
    [
        (torch.float64, torch.float64, 1e-10),
        (torch.float32, torch.float32, 1e-5),
        # float16 features and weights, accumulated in float32
        (torch.float32, torch.float16, 3e-3),
    ],
)
def test_cg_chain_matches_iterations(d, dtype, weight_dtype, tolerance):
    torch.manual_seed(0)
    n_atoms, K, K2, n_iterations, eps = 103, 64, 128, 3, 1e-6
    scale = torch.rand(n_atoms, 1, 1, 1, device="cuda", dtype=torch.float64) * 3
    X = torch.randn(n_atoms, d, d, K, device="cuda", dtype=torch.float64) * scale
    G = torch.randn_like(X)
    weights = [
        (
            (torch.randn(K, K2, device="cuda", dtype=torch.float64) / K**0.5),
            (torch.randn(K2, K, device="cuda", dtype=torch.float64) / K2**0.5 / d),
            eps,
        )
        for _ in range(n_iterations)
    ]
    # the reference uses the weights as the chain stores them
    weights = [(a.to(weight_dtype), b.to(weight_dtype), eps) for a, b, eps in weights]
    reference = [(a.double(), b.double(), eps) for a, b, eps in weights]

    def evaluate(f, X, weights):
        X = X.clone().requires_grad_(True)
        Y = f(X, weights)
        return Y.detach(), torch.autograd.grad(Y, X, G.to(X.dtype))[0]

    Y_ref, dX_ref = evaluate(iterations, X, reference)
    Y, dX = evaluate(CGChain.apply, X.to(dtype), weights)

    def error(a, b):
        return ((a.double() - b).norm() / b.norm()).item()

    assert error(Y - X.to(dtype), Y_ref - X) < tolerance
    assert error(dX, dX_ref) < tolerance
