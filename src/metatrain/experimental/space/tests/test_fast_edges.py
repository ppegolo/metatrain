import pytest
import torch

from metatrain.experimental.space.fast.edges import EdgeFeatures, PairGeometry
from metatrain.experimental.space.fast.model import _edge_features, make_fast
from metatrain.experimental.space.utils import systems_to_batch

from .fast_utils import build_model, make_system, water_box


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"radial_basis": {"max_eigenvalue": 40.0}, "num_element_channels": 16},
        {"radial_basis": {"max_eigenvalue": 60.0}, "num_element_channels": 16},
    ],
)
def test_edge_features_match_pytorch(overrides):
    torch.manual_seed(0)
    model = build_model(torch.float64, atomic_types=(1, 8), **overrides).cuda()
    make_fast(model)
    fast = model.module.cuda()
    pc = fast.base.precomputer
    n_atoms, n_pairs, n_kept = 40, 3000, 2000
    species = torch.tensor([1, 8], device="cuda")[
        torch.randint(0, 2, (n_atoms,), device="cuda")
    ]
    centers = torch.sort(torch.randint(0, n_atoms, (n_kept,), device="cuda")).values
    neighbors = torch.randint(0, n_atoms, (n_kept,), device="cuda")
    # the kept pairs are at random positions among the candidates
    order = torch.randperm(n_pairs, device="cuda")
    segments = torch.searchsorted(centers, torch.arange(n_atoms + 1, device="cuda")).to(
        torch.int32
    )
    vectors = (
        torch.randn(n_pairs, 3, device="cuda", dtype=torch.float64) * 3
    ).requires_grad_()
    cutoffs = (
        4.0 + 2.0 * torch.rand(n_pairs, device="cuda", dtype=torch.float64)
    ).requires_grad_()

    sh, coords = EdgeFeatures.apply(
        vectors,
        cutoffs,
        order,
        centers,
        neighbors,
        segments,
        species,
        pc.lengthscales,
        (pc.spliner.spline_values, pc.spliner.spline_derivatives, fast.spline_step),
        fast.edge_radial,
        fast.sh_scale,
        fast.base.l_max,
        pc.cutoff_width,
    )
    kept = order[:n_kept]
    v = vectors[kept]
    sh_ref, coords_ref = _edge_features(
        pc.spherical_harmonics,
        pc.spliner,
        v,
        torch.sqrt((v**2).sum(1)),
        cutoffs[kept],
        pc.lengthscales[species[centers]],
        pc.lengthscales[species[neighbors]],
        pc.cutoff_width,
        fast.phi_columns,
        fast.z_min,
        fast.z_inv_span,
    )
    torch.testing.assert_close(sh[:n_kept], sh_ref, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(coords[:n_kept], coords_ref, rtol=1e-10, atol=1e-10)

    g_sh, g_coords = torch.randn_like(sh_ref), torch.randn_like(coords_ref)
    grads = torch.autograd.grad(
        [sh, coords],
        [vectors, cutoffs],
        [
            torch.cat([g_sh, torch.full_like(sh[n_kept:], float("nan"))]),
            torch.cat([g_coords, torch.full_like(coords[n_kept:], float("nan"))]),
        ],
    )
    grads_ref = torch.autograd.grad(
        [sh_ref, coords_ref], [vectors, cutoffs], [g_sh, g_coords]
    )
    for g, g_ref in zip(grads, grads_ref, strict=True):
        torch.testing.assert_close(g, g_ref, rtol=1e-8, atol=1e-8)


def test_pair_geometry_matches_pytorch():
    model = build_model(torch.float64).cuda()
    systems = [
        make_system(water_box(n, seed=n), model, torch.float64, "cuda")
        for n in [27, 64]
    ]
    batch = systems_to_batch(systems, model.requested_neighbor_lists()[0])
    positions = batch["positions"].clone().requires_grad_()
    cells = batch["cells"].clone().requires_grad_()
    centers, neighbors = batch["center_indices"], batch["neighbor_indices"]
    structures, shifts = batch["structure_pairs"], batch["cell_shifts"]
    n_atoms = len(positions)
    segments = torch.searchsorted(
        centers.contiguous(),
        torch.arange(n_atoms + 1, device="cuda", dtype=centers.dtype),
    ).to(torch.int32)

    vectors, r = PairGeometry.apply(
        positions, cells, shifts, centers, neighbors, structures, segments
    )
    cell = cells[structures]
    vectors_ref = (
        positions[neighbors]
        - positions[centers]
        + torch.einsum("pa,pak->pk", shifts.to(cell.dtype), cell)
    )
    r_ref = vectors_ref.norm(dim=1)
    torch.testing.assert_close(vectors, vectors_ref)
    torch.testing.assert_close(r, r_ref)

    g_v, g_r = torch.randn_like(vectors), torch.randn_like(r)
    grads = torch.autograd.grad([vectors, r], [positions, cells], [g_v, g_r])
    grads_ref = torch.autograd.grad(
        [vectors_ref, r_ref], [positions, cells], [g_v, g_r]
    )
    for g, g_ref in zip(grads, grads_ref, strict=True):
        torch.testing.assert_close(g, g_ref)
