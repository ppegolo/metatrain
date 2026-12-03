import torch

from metatrain.experimental.space.fast.message import Density, EdgeIndex
from metatrain.experimental.space.fast.radial import (
    build_radial_table,
    evaluate_radial_table_reference,
)

from .fast_utils import build_model


def test_density_kernel_matches_reference():
    bm = build_model(torch.float64).module.module
    table = build_radial_table(bm, 64, 16)
    torch.manual_seed(0)
    n_atoms, E, M, K, col0 = 50, 2000, 3, 128, 256
    centers = torch.sort(torch.randint(0, n_atoms, (E,))).values
    neighbors = torch.randint(0, n_atoms, (E,))
    x = 11.0 * torch.rand(E, dtype=torch.float64)
    s = torch.rand(E, dtype=torch.float64)
    s[: E // 3] = 1.0
    Y = torch.randn(E, M, dtype=torch.float64)
    W = torch.randn(n_atoms, K, dtype=torch.float64)

    inputs = [t.clone().requires_grad_() for t in (Y, x, s)]
    R = evaluate_radial_table_reference(table, inputs[1], inputs[2])[:, col0 : col0 + K]
    Q = inputs[0].unsqueeze(2) * (R * W[neighbors]).unsqueeze(1)
    ref = torch.zeros(n_atoms, M, K, dtype=torch.float64).index_add_(0, centers, Q)
    grad_out = torch.randn_like(ref)
    ref_grads = torch.autograd.grad(ref, inputs, grad_out)

    cuda = [t.float().cuda().requires_grad_() for t in (Y, x, s)]
    index = EdgeIndex(centers.cuda(), neighbors.cuda(), n_atoms)
    out = Density.apply(index, table.float().cuda(), col0, *cuda, W.float().cuda())
    grads = torch.autograd.grad(out, cuda, grad_out.float().cuda())

    def rel(a, b):
        return ((a.double().cpu() - b).abs().max() / b.abs().max()).item()

    assert rel(out, ref) < 1e-5
    for g, g_ref in zip(grads, ref_grads, strict=True):
        assert rel(g, g_ref) < 1e-4
