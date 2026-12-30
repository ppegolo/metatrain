import copy

import pytest
import torch
from metatomic.torch import ModelOutput, System

from metatrain.experimental.space.fast.model import make_fast
from metatrain.experimental.space.fast.train import TrainingModel
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists

from .fast_utils import build_model, energy_forces, make_system, srtio3, water_box
from .test_fast_train import loss_and_grads


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

BASE = {
    "num_neighbors_adaptive": None,
    "cutoff": 4.0,
    "message_cutoff": 3.0,
    "num_element_channels": 16,
    "radial_basis": {"cutoff_after_mlp": True},
    "edge_gates": 16,
}

OPTIONS = {
    "plain": {"edge_cutoff": 2.5},
    "gated_ff": {"edge_cutoff": 2.5, "gated_ff": True},
    "shared": {"edge_cutoff": 2.5, "channels_per_edge_gate": 8},
    "symmetric": {"edge_cutoff": 2.5, "symmetric_edge_gates": True},
    "symmetric_shared": {
        "symmetric_edge_gates": True,
        "channels_per_edge_gate": 8,
        "gated_ff": True,
        "num_gnn_layers": 3,
    },
}


def model_with(name):
    """The model with its zero-initialized weights randomized, which would otherwise
    hide the gates."""
    hypers = {**BASE, **OPTIONS[name]}
    model = build_model(
        torch.float64, seed=3, atomic_types=(1, 8, 22, 38), **hypers
    ).cuda()
    generator = torch.Generator().manual_seed(4)
    for p in model.parameters():
        if p.numel() and not p.any():
            p.data = 0.1 * torch.randn(p.shape, generator=generator).to(p)
    return model


def systems_for(model):
    return [
        make_system(atoms, model, torch.float64, "cuda")
        for atoms in (water_box(27, seed=1), srtio3(2, seed=2))
    ]


def test_gates_start_from_the_plain_model():
    """Gates do not change a freshly initialized model with the same other weights."""
    types = (1, 8, 22, 38)
    model = build_model(torch.float64, seed=3, atomic_types=types, **BASE)
    plain = build_model(
        torch.float64, seed=5, atomic_types=types, **{**BASE, "edge_gates": 0}
    )
    state = model.state_dict()
    plain.load_state_dict({k: state[k] for k in plain.state_dict()})
    results = [energy_forces(m, systems_for(m)) for m in (model.cuda(), plain.cuda())]
    torch.testing.assert_close(results[0], results[1])


@pytest.mark.parametrize(
    "options, match",
    [
        ({"channels_per_edge_gate": 7}, "must divide"),
        ({"inversion_equivariant": True}, "cannot be used together"),
    ],
)
def test_wrong_options(options, match):
    with pytest.raises(ValueError, match=match):
        build_model(torch.float64, seed=0, atomic_types=(1, 8), **{**BASE, **options})


@pytest.mark.parametrize("name", OPTIONS.keys())
def test_training_model_matches_gradient_model(name):
    model, fast = model_with(name), model_with(name)
    model.module = model.gradient_model
    fast.module = TrainingModel(fast.gradient_model.module)
    reference = loss_and_grads(model, systems_for(model))
    result = loss_and_grads(fast, systems_for(model))
    for a, b, tol in zip(result[:3], reference[:3], [1e-9, 1e-6, 1e-6], strict=True):
        assert (a - b).abs().max() < tol * b.abs().max()
    scale = max(g.abs().max() for g in reference[3].values() if g.numel())
    for key, g in reference[3].items():
        if g.numel() == 0:
            continue
        if key not in result[3] or g.abs().max() < 1e-12 * scale:
            assert g.abs().max() < 1e-12 * scale, key
            continue
        assert (result[3][key] - g).abs().max() < 1e-6 * g.abs().max(), key


# gradients of the kernels launched on a second stream accumulate on the first one
@pytest.mark.filterwarnings("ignore:The AccumulateGrad node's stream does not match")
@pytest.mark.parametrize("name", ["plain", "symmetric_shared"])
def test_training_model_cuda_graphs(name):
    eager, graphed = model_with(name), model_with(name)
    eager.module = TrainingModel(eager.gradient_model.module)
    graphed.module = TrainingModel(graphed.gradient_model.module, cuda_graphs=True)
    for seed in range(2):
        systems = [
            make_system(water_box(27, seed=seed), eager, torch.float64, "cuda"),
            make_system(srtio3(2, seed=seed), eager, torch.float64, "cuda"),
        ]
        reference = loss_and_grads(eager, systems)
        result = loss_and_grads(graphed, systems)
        for a, b in zip(result[:3], reference[:3], strict=True):
            assert (a - b).abs().max() < 1e-10 * b.abs().max()
        scale = max(g.abs().max() for g in reference[3].values() if g.numel())
        for key, g in reference[3].items():
            if g.numel() > 0:
                assert (result[3][key] - g).abs().max() < 1e-10 * scale, key
    assert graphed.module.n_captures == 1


@pytest.mark.parametrize("name", OPTIONS.keys())
@pytest.mark.parametrize("cuda_graphs", [False, True])
def test_fast_energy_forces_match_reference(name, cuda_graphs):
    model = model_with(name).eval()
    systems = systems_for(model)
    e_ref, f_ref = energy_forces(model, systems)
    make_fast(model, compile=cuda_graphs, cuda_graphs=cuda_graphs).cuda()
    e, f = energy_forces(model, systems)
    assert ((e - e_ref).abs() / e_ref.abs()).max() < 1e-6
    assert (f - f_ref).abs().max() / f_ref.abs().max() < 1e-4


def energy_strain_gradient(model, system):
    strain = torch.eye(3, dtype=torch.float64, device="cuda", requires_grad=True)
    strained = System(
        system.types, system.positions @ strain, system.cell @ strain, system.pbc
    )
    strained = get_system_with_neighbor_lists(
        strained, model.requested_neighbor_lists()
    )
    energy = model([strained], {"energy": ModelOutput(per_atom=False)})["energy"]
    return torch.autograd.grad(energy.block().values.sum(), strain)[0]


@pytest.mark.parametrize("name", ["plain", "symmetric_shared"])
@pytest.mark.parametrize("cuda_graphs", [False, True])
def test_fast_stress(name, cuda_graphs):
    model = model_with(name).eval()
    systems = systems_for(model)
    reference = [energy_strain_gradient(model, s) for s in systems]
    make_fast(model, cuda_graphs=cuda_graphs).cuda()
    for system, ref in zip(systems, reference, strict=True):
        error = (energy_strain_gradient(model, system) - ref).abs().max()
        assert error < 1e-4 * ref.abs().max()


@pytest.mark.parametrize("name", ["plain", "symmetric_shared"])
def test_fast_float32(name):
    reference = model_with(name).eval()
    e_ref, f_ref = energy_forces(reference, systems_for(reference))
    for reduced_precision, tolerance in ((False, 1e-4), (True, 2e-2)):
        model = model_with(name).to(torch.float32).eval()
        make_fast(model, reduced_precision=reduced_precision).cuda()
        systems = [s.to(torch.float32) for s in systems_for(model)]
        _, f = energy_forces(model, systems)
        assert (f.double() - f_ref).norm() < tolerance * f_ref.norm()


@pytest.mark.parametrize("name", ["plain", "symmetric_shared"])
def test_torchscript(name):
    model = model_with(name)
    exported = torch.jit.script(copy.deepcopy(model.gradient_model.module))
    assert exported is not None


@pytest.mark.parametrize("name", ["plain", "symmetric"])
def test_rotation(name):
    model = model_with(name).eval()
    atoms = water_box(27, seed=1)
    rotated = atoms.copy()
    rotated.rotate(37.0, (1.0, 2.0, 3.0), rotate_cell=True)
    energies = [
        energy_forces(model, [make_system(a, model, torch.float64, "cuda")])[0]
        for a in (atoms, rotated)
    ]
    torch.testing.assert_close(energies[0], energies[1])
