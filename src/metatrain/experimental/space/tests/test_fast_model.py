import math

import ase
import pytest
import torch

from metatrain.experimental.space.fast.model import make_fast
from metatrain.experimental.space.fast.train import TrainingModel

from .fast_utils import build_model, energy_forces, make_system, water_box
from .test_fast_train import OUTPUTS


HYPERS = {
    "default": {},
    "fixed_cutoff": {"num_neighbors_adaptive": None, "cutoff": 4.0},
    "l_max_3": {"radial_basis": {"max_eigenvalue": 40.0}, "num_element_channels": 16},
    "l_max_4": {"radial_basis": {"max_eigenvalue": 60.0}, "num_element_channels": 16},
    "rectangular": {"force_rectangular": True, "num_element_channels": 32},
}


# raised inside torch.compile while it traces the edge features
@pytest.mark.filterwarnings("ignore:The .grad attribute of a Tensor that is not a leaf")
@pytest.mark.parametrize("hypers", HYPERS.keys())
@pytest.mark.parametrize(
    "compile, cuda_graphs", [(False, False), (True, False), (True, True)]
)
def test_fast_energy_forces_match_reference(hypers, compile, cuda_graphs):
    dtype = torch.float64
    model = build_model(dtype, seed=3, **HYPERS[hypers]).cuda().eval()
    # a second, perturbed configuration checks that graphs are replayed correctly
    configurations = [
        [make_system(water_box(n, seed=n + k), model, dtype, "cuda") for n in [27, 64]]
        for k in range(2)
    ]
    references = [energy_forces(model, systems) for systems in configurations]

    make_fast(model, compile=compile, cuda_graphs=cuda_graphs).cuda()
    for systems, (e_ref, f_ref) in zip(configurations, references, strict=True):
        e, f = energy_forces(model, systems)
        assert ((e - e_ref).abs() / e_ref.abs()).max() < 1e-6
        assert (f - f_ref).abs().max() / f_ref.abs().max() < 1e-4
    if cuda_graphs:
        assert len(model.module.graphs) == 1


def test_fast_float32_fixed_cutoff():
    # without reduced precision, the forces stay at the float32 rounding level (~4e-5
    # for the reference itself)
    hypers = HYPERS["fixed_cutoff"]
    reference = build_model(torch.float64, seed=3, **hypers).cuda().eval()
    systems = [make_system(water_box(64, seed=1), reference, torch.float64, "cuda")]
    e_ref, f_ref = energy_forces(reference, systems)

    model = build_model(torch.float32, seed=3, **hypers).cuda().eval()
    make_fast(model, reduced_precision=False).cuda()
    systems = [make_system(water_box(64, seed=1), model, torch.float32, "cuda")]
    e, f = energy_forces(model, systems)
    assert abs(e.double() - e_ref).item() / abs(e_ref).item() < 1e-6
    assert (f.double() - f_ref).abs().max() / f_ref.abs().max() < 1e-4


@pytest.mark.parametrize("cuda_graphs", [False, True])
def test_fast_atomic_types_subset(cuda_graphs):
    # tables for H and O only, in a model that also knows C: same energies and forces
    # as the reference on water, and an error on a system with carbon
    dtype = torch.float64
    hypers = HYPERS["fixed_cutoff"]
    model = build_model(dtype, seed=3, atomic_types=(1, 6, 8), **hypers).cuda().eval()
    systems = [make_system(water_box(27, seed=1), model, dtype, "cuda")]
    e_ref, f_ref = energy_forces(model, systems)

    make_fast(
        model, compile=cuda_graphs, cuda_graphs=cuda_graphs, atomic_types=[1, 8]
    ).cuda()
    e, f = energy_forces(model, systems)
    assert ((e - e_ref).abs() / e_ref.abs()).max() < 1e-6
    assert (f - f_ref).abs().max() / f_ref.abs().max() < 1e-4

    methane = water_box(27, seed=2)
    methane.numbers[methane.numbers == 8] = 6
    with pytest.raises(ValueError, match="atomic types"):
        energy_forces(model, [make_system(methane, model, dtype, "cuda")])


def test_fast_float32_pair_tables():
    # per-pair tables for given types, without reduced precision: the forces stay at
    # the float32 rounding level
    hypers = HYPERS["fixed_cutoff"]
    reference = build_model(torch.float64, seed=3, **hypers).cuda().eval()
    systems = [make_system(water_box(64, seed=1), reference, torch.float64, "cuda")]
    e_ref, f_ref = energy_forces(reference, systems)

    model = build_model(torch.float32, seed=3, **hypers).cuda().eval()
    make_fast(model, atomic_types=[1, 8], reduced_precision=False).cuda()
    systems = [make_system(water_box(64, seed=1), model, torch.float32, "cuda")]
    e, f = energy_forces(model, systems)
    assert abs(e.double() - e_ref).item() / abs(e_ref).item() < 1e-6
    assert (f.double() - f_ref).abs().max() / f_ref.abs().max() < 1e-4


def test_fast_float32_shared_table():
    # a fixed-cutoff model whose pair tables exceed their budget uses the (x, s) table
    hypers = HYPERS["fixed_cutoff"]
    reference = build_model(torch.float64, seed=3, **hypers).cuda().eval()
    systems = [make_system(water_box(64, seed=1), reference, torch.float64, "cuda")]
    e_ref, f_ref = energy_forces(reference, systems)

    model = build_model(torch.float32, seed=3, **hypers).cuda().eval()
    make_fast(model, max_pair_table_gb=0.0, reduced_precision=False).cuda()
    systems = [make_system(water_box(64, seed=1), model, torch.float32, "cuda")]
    e, f = energy_forces(model, systems)
    assert not model.module.pair
    assert abs(e.double() - e_ref).item() / abs(e_ref).item() < 1e-6
    assert (f.double() - f_ref).abs().max() / f_ref.abs().max() < 1e-4


@pytest.mark.parametrize("cuda_graphs", [False, True])
def test_fast_pair_tables_follow_types(cuda_graphs):
    # without atomic_types, the pair tables cover the types met so far: water, then a
    # system with carbon, then water again
    dtype = torch.float64
    hypers = HYPERS["fixed_cutoff"]
    model = build_model(dtype, seed=3, atomic_types=(1, 6, 8), **hypers).cuda().eval()
    water = make_system(water_box(27, seed=1), model, dtype, "cuda")
    methane = water_box(27, seed=2)
    methane.numbers[methane.numbers == 8] = 6
    methane = make_system(methane, model, dtype, "cuda")
    references = [energy_forces(model, [s]) for s in (water, methane, water)]

    make_fast(model, compile=cuda_graphs, cuda_graphs=cuda_graphs).cuda()
    for system, (e_ref, f_ref), types in zip(
        (water, methane, water), references, ([1, 8], [1, 8, 6], [1, 8, 6]), strict=True
    ):
        e, f = energy_forces(model, [system])
        assert model.module.pair_types == types
        assert ((e - e_ref).abs() / e_ref.abs()).max() < 1e-6
        assert (f - f_ref).abs().max() / f_ref.abs().max() < 1e-4


@pytest.mark.parametrize("adaptive", [True, False])
def test_fast_cutoff_after_mlp(adaptive):
    # radial MLP outputs times the cutoff: shared (x, s) tables for the adaptive cutoff,
    # pair tables for the fixed one
    hypers = {"radial_basis": {"cutoff_after_mlp": True}}
    if not adaptive:
        hypers.update(num_neighbors_adaptive=None, cutoff=4.0)
    dtype = torch.float64
    model = build_model(dtype, seed=3, **hypers).cuda().eval()
    systems = [
        make_system(water_box(n, seed=n), model, dtype, "cuda") for n in [27, 64]
    ]
    e_ref, f_ref = energy_forces(model, systems)
    make_fast(model).cuda()
    e, f = energy_forces(model, systems)
    assert ((e - e_ref).abs() / e_ref.abs()).max() < 1e-6
    assert (f - f_ref).abs().max() / f_ref.abs().max() < 1e-4


@pytest.mark.parametrize("cuda_graphs", [False, True])
@pytest.mark.parametrize("max_pair_table_gb", [2.0, 0.0])
def test_fast_message_cutoff(cuda_graphs, max_pair_table_gb):
    # a shorter cutoff for the layers after the first one, with pair and shared tables
    hypers = {
        "num_neighbors_adaptive": None,
        "cutoff": 4.5,
        "message_cutoff": 3.0,
        "radial_basis": {"cutoff_after_mlp": True},
    }
    dtype = torch.float64
    model = build_model(dtype, seed=3, **hypers).cuda().eval()
    systems = [
        make_system(water_box(n, seed=n), model, dtype, "cuda") for n in [27, 64]
    ]
    e_ref, f_ref = energy_forces(model, systems)
    make_fast(
        model,
        compile=cuda_graphs,
        cuda_graphs=cuda_graphs,
        max_pair_table_gb=max_pair_table_gb,
    ).cuda()
    e, f = energy_forces(model, systems)
    assert model.module.pair == (max_pair_table_gb > 0)
    assert ((e - e_ref).abs() / e_ref.abs()).max() < 1e-6
    assert (f - f_ref).abs().max() / f_ref.abs().max() < 1e-4


@pytest.mark.parametrize(
    "adaptive, cuda_graphs, max_eigenvalue",
    [
        (True, False, 25.0),
        (False, False, 25.0),
        (False, True, 25.0),
        (False, False, 40.0),
    ],
)
def test_fast_gaussians_gated_ff(adaptive, cuda_graphs, max_eigenvalue):
    # Gaussians in the radial tables, shared or per pair, and the feed-forward blocks,
    # whose output layers start at zero and are made random here; l_max = 3 has a
    # group padded with a zero order
    hypers = {
        "radial_basis": {
            "gaussians": 16,
            "cutoff_after_mlp": True,
            "max_eigenvalue": max_eigenvalue,
        },
        "gated_ff": True,
        "num_element_channels": 128 if max_eigenvalue == 25.0 else 16,
    }
    if not adaptive:
        hypers.update(num_neighbors_adaptive=None, cutoff=4.0)
    dtype = torch.float64
    model = build_model(dtype, seed=3, **hypers).cuda().eval()
    with torch.no_grad():
        for p in model.parameters():
            if not p.any():
                p.normal_()
    systems = [
        make_system(water_box(n, seed=n), model, dtype, "cuda") for n in [27, 64]
    ]
    e_ref, f_ref = energy_forces(model, systems)
    make_fast(model, compile=cuda_graphs, cuda_graphs=cuda_graphs).cuda()
    e, f = energy_forces(model, systems)
    assert ((e - e_ref).abs() / e_ref.abs()).max() < 1e-6
    assert (f - f_ref).abs().max() / f_ref.abs().max() < 1e-4


def gaussians_model(cutoff_after_mlp):
    """A model with length scales so short that x = 10, where the physical basis ends
    and the Gaussians do not, is within the cutoff, at 3.4 A."""
    model = build_model(
        torch.float64,
        seed=3,
        num_neighbors_adaptive=None,
        cutoff=4.0,
        num_element_channels=16,
        radial_basis={"gaussians": 8, "cutoff_after_mlp": cutoff_after_mlp},
    )
    precomputer = model.gradient_model.module.precomputer
    precomputer.lengthscales.data.fill_(math.log(0.12))
    return model.cuda().eval()


@pytest.mark.parametrize("cutoff_after_mlp", [False, True])
def test_gaussians_continuous_at_basis_end(cutoff_after_mlp):
    model = gaussians_model(cutoff_after_mlp)
    energies = []
    for r in (3.4 - 1e-7, 3.4 + 1e-7):
        dimer = ase.Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, r]])
        system = make_system(dimer, model, torch.float64, "cuda")
        energies.append(energy_forces(model, [system])[0])
    torch.testing.assert_close(energies[0], energies[1], rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("cutoff_after_mlp", [False, True])
@pytest.mark.parametrize("path", ["pair_tables", "shared_tables", "training"])
def test_fast_gaussians_beyond_basis_end(path, cutoff_after_mlp):
    model = gaussians_model(cutoff_after_mlp)
    systems = [make_system(water_box(27, seed=1), model, torch.float64, "cuda")]
    e_ref, f_ref = energy_forces(model, systems)
    if path == "training":
        model.module = TrainingModel(model.gradient_model.module)
        block = model(systems, OUTPUTS)["energy"].block()
        e = block.values[0, 0]
        f = -block.gradient("positions").values.squeeze(-1)
    else:
        make_fast(model, max_pair_table_gb=2.0 * (path == "pair_tables")).cuda()
        e, f = energy_forces(model, systems)
    assert (e - e_ref).abs() / e_ref.abs() < 1e-6
    assert (f - f_ref).abs().max() / f_ref.abs().max() < 1e-4


def test_fast_reduced_precision():
    # the default float32 path: float16 tensor product chains, TF32 linear layers and
    # truncated density tables, on a model with random weights
    hypers = HYPERS["fixed_cutoff"]
    reference = build_model(torch.float64, seed=3, **hypers).cuda().eval()
    systems = [make_system(water_box(64, seed=1), reference, torch.float64, "cuda")]
    e_ref, f_ref = energy_forces(reference, systems)

    model = build_model(torch.float32, seed=3, **hypers).cuda().eval()
    make_fast(model).cuda()
    systems = [make_system(water_box(64, seed=1), model, torch.float32, "cuda")]
    e, f = energy_forces(model, systems)
    assert abs(e.double() - e_ref).item() / abs(e_ref).item() < 2e-3
    assert (f.double() - f_ref).abs().max() / f_ref.abs().max() < 5e-2
