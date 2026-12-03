import pytest
import torch

from metatrain.experimental.space.fast.train import (
    edge_graph,
    four_linear,
    four_linear_reference,
)


ARGS = ("Y", "R", "H", "G")


def random_problem(P, A, J, B, C, dtype, n_atoms=7, n_edges=40, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    centers = torch.randint(0, n_atoms, (n_edges,), device="cuda", generator=g)
    neighbors = torch.randint(0, n_atoms, (n_edges,), device="cuda", generator=g)
    graph = edge_graph(centers, neighbors, n_atoms)
    shapes = {
        "Y": (n_edges, P, A, J),
        "R": (n_edges, P, C),
        "H": (n_atoms, J, B, C),
        "G": (n_atoms, A, B, C),
    }
    tensors = {
        k: torch.randn(s, dtype=dtype, device="cuda", generator=g)
        for k, s in shapes.items()
    }
    return graph, tensors


DIMS = [(1, 1, 1, 1, 5), (1, 5, 1, 1, 40), (3, 3, 3, 3, 37), (1, 1, 1, 1, 128)]


@pytest.mark.parametrize("dims", DIMS)
@pytest.mark.parametrize("free", ARGS)
# with 300 edges on 3 atoms, the segments span several pieces
@pytest.mark.parametrize("n_atoms, n_edges", [(7, 40), (3, 300)])
def test_four_linear_matches_reference(dims, free, n_atoms, n_edges):
    graph, t = random_problem(*dims, torch.float64, n_atoms=n_atoms, n_edges=n_edges)
    inputs = {k: v for k, v in t.items() if k != free}
    out = four_linear(graph, free, t["Y"].shape, **inputs)
    ref = four_linear_reference(graph, free, **{**inputs, free: None})
    torch.testing.assert_close(out, ref)


@pytest.mark.parametrize("free", ARGS)
def test_four_linear_second_derivatives(free):
    graph, t = random_problem(3, 3, 3, 2, 6, torch.float64, n_atoms=4, n_edges=10)
    names = [k for k in ARGS if k != free]

    def f(*tensors):
        return four_linear(
            graph, free, t["Y"].shape, **dict(zip(names, tensors, strict=True))
        )

    inputs = tuple(t[k].requires_grad_(True) for k in names)
    assert torch.autograd.gradcheck(f, inputs)
    assert torch.autograd.gradgradcheck(f, inputs)


@pytest.mark.parametrize("ta", [False, True])
@pytest.mark.parametrize("tb", [False, True])
def test_matrix_product(ta, tb):
    from metatrain.experimental.space.fast.train import MatrixProduct

    g = torch.Generator(device="cuda").manual_seed(0)
    A, B = (
        torch.randn(
            (5, 3, 3, 7), dtype=torch.float64, device="cuda", generator=g
        ).requires_grad_(True)
        for _ in range(2)
    )

    def op(X, t):
        return X.transpose(1, 2) if t else X

    ref = 0.5 * torch.einsum("nijc,njkc->nikc", op(A, ta), op(B, tb))
    torch.testing.assert_close(MatrixProduct.apply(A, B, ta, tb, 0.5), ref)

    def f(A, B):
        return MatrixProduct.apply(A, B, ta, tb, 0.5)

    assert torch.autograd.gradcheck(f, (A, B))
    assert torch.autograd.gradgradcheck(f, (A, B))


def table_problem(n, J, C, E, seed=0):
    from metatrain.experimental.space.fast.train import segments

    g = torch.Generator(device="cuda").manual_seed(seed)
    k = torch.randint(0, n, (E,), device="cuda", generator=g)
    tensors = {
        "T": torch.randn((n, J, C), dtype=torch.float64, device="cuda", generator=g),
        "W": torch.randn((E, J), dtype=torch.float64, device="cuda", generator=g),
        "G": torch.randn((E, C), dtype=torch.float64, device="cuda", generator=g),
    }
    return k, segments(k, n), tensors


def table_reference(k, n, free, T, W, G):
    if free == "G":
        return torch.einsum("ej,ejc->ec", W, T[k])
    if free == "W":
        return torch.einsum("ejc,ec->ej", T[k], G)
    return torch.zeros(
        (n,) + W.shape[1:] + G.shape[1:], dtype=G.dtype, device=G.device
    ).index_add_(0, k, torch.einsum("ej,ec->ejc", W, G))


@pytest.mark.parametrize("free", ["T", "W", "G"])
def test_table_form(free):
    from metatrain.experimental.space.fast.train import TableForm

    # 300 edges on 5 rows: segments of several pieces
    k, seg, t = table_problem(5, 4, 70, 300)
    inputs = {a: (None if a == free else v) for a, v in t.items()}
    out = TableForm.apply(seg, free, 5, *inputs.values())
    torch.testing.assert_close(out, table_reference(k, 5, free, **inputs))

    k, seg, t = table_problem(3, 4, 5, 12)
    names = [a for a in t if a != free]

    def f(*tensors):
        args = dict(zip(names, tensors, strict=True))
        return TableForm.apply(seg, free, 3, *[args.get(a) for a in t])

    inputs = tuple(t[a].requires_grad_(True) for a in names)
    assert torch.autograd.gradcheck(f, inputs)
    assert torch.autograd.gradgradcheck(f, inputs)


def test_silu():
    from metatrain.experimental.space.fast.train import SiLU

    x = torch.randn(300, dtype=torch.float64, device="cuda", requires_grad=True) * 4
    x = x.detach().requires_grad_(True)
    torch.testing.assert_close(SiLU.apply(x), torch.nn.functional.silu(x))
    assert torch.autograd.gradcheck(SiLU.apply, (x,))
    assert torch.autograd.gradgradcheck(SiLU.apply, (x,))


def test_silu_tangent():
    from metatrain.experimental.space.fast.train import SiLUTangent

    g = torch.Generator(device="cuda").manual_seed(0)
    h, dh = (
        4 * torch.randn(50, dtype=torch.float64, device="cuda", generator=g)
        for _ in range(2)
    )
    y, dy = SiLUTangent.apply(h, dh)
    ref_y, ref_dy = torch.func.jvp(torch.nn.functional.silu, (h,), (dh,))
    torch.testing.assert_close(y, ref_y)
    torch.testing.assert_close(dy, ref_dy)
    assert torch.autograd.gradcheck(
        SiLUTangent.apply, (h.requires_grad_(True), dh.requires_grad_(True))
    )


def test_matmul_3xtf32():
    from metatrain.experimental.space.fast.train import Matmul3xTF32

    g = torch.Generator(device="cuda").manual_seed(0)
    A = torch.randn((300, 200), device="cuda", generator=g, requires_grad=True)
    B = torch.randn((200, 100), device="cuda", generator=g, requires_grad=True)
    A64, B64 = (
        A.detach().double().requires_grad_(True),
        B.detach().double().requires_grad_(True),
    )

    def rel(a, b):
        return ((a.double() - b).abs().max() / b.abs().max()).item()

    out, ref = Matmul3xTF32.apply(A, B), A64 @ B64
    assert rel(out, ref) < 1e-5
    # first and second derivatives of a scalar of the product, both backward paths
    G = torch.randn((300, 100), device="cuda", generator=g)
    ga, gb = torch.autograd.grad((out * G).sum(), [A, B], create_graph=True)
    ra, rb = torch.autograd.grad(
        (ref * G.double()).sum(), [A64, B64], create_graph=True
    )
    assert rel(ga, ra) < 1e-5 and rel(gb, rb) < 1e-5
    second = torch.autograd.grad((ga**2).sum() + (gb**2).sum(), [A, B])
    reference = torch.autograd.grad((ra**2).sum() + (rb**2).sum(), [A64, B64])
    assert all(rel(a, b) < 1e-5 for a, b in zip(second, reference, strict=True))
