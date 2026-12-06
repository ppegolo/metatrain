import pytest
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import ModelOutput, System

from metatrain.experimental.space.fast.model import make_fast
from metatrain.experimental.space.fast.train import TrainingModel
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists

from .fast_utils import build_model, make_system, water_box


HYPERS = {"num_neighbors_adaptive": None, "cutoff": 4.0, "system_conditioning": True}
STATES = [(0, 1), (-1, 2), (1, 2), (0, 3)]


def conditioned_model(dtype, **overrides):
    """A conditioned model whose conditioning, zero at initialization, is not."""
    model = build_model(dtype, seed=3, **{**HYPERS, **overrides})
    gate = model.gradient_model.module.system_conditioning.project[2]
    torch.manual_seed(4)
    with torch.no_grad():
        gate.weight.normal_()
        gate.bias.normal_()
    return model


def with_state(system, state):
    """``system`` with its ``charge`` and ``spin_multiplicity``, or without them for
    ``state`` None, and positions that require gradients."""
    positions = system.positions.detach().requires_grad_(True)
    result = System(system.types, positions, system.cell, system.pbc)
    for key, value in zip(("charge", "spin_multiplicity"), state or (), strict=False):
        values = torch.tensor([[float(value)]], dtype=positions.dtype)
        block = TensorBlock(
            values=values,
            samples=Labels("system", torch.tensor([[0]])),
            components=[],
            properties=Labels.range(key, 1),
        )
        result.add_data(key, TensorMap(Labels.single(), [block]).to(positions.device))
    return result


def energies_forces(model, systems, states):
    batch = [
        get_system_with_neighbor_lists(
            with_state(s, state), model.requested_neighbor_lists()
        )
        for s, state in zip(systems, states, strict=True)
    ]
    energies = (
        model(batch, {"energy": ModelOutput(per_atom=False)})["energy"]
        .block()
        .values.squeeze(1)
    )
    forces = torch.autograd.grad(energies.sum(), [s.positions for s in batch])
    return energies.detach(), -torch.cat(forces)


def test_conditioning():
    """Each system of a batch gets its own charge and spin multiplicity: a neutral
    singlet is a system without them, and every state changes the energy."""
    dtype = torch.float64
    model = conditioned_model(dtype).eval()
    system = make_system(water_box(8, seed=1), model, dtype, "cpu")
    energies, _ = energies_forces(model, [system] * len(STATES), STATES)
    alone = [energies_forces(model, [system], [state])[0] for state in STATES]
    torch.testing.assert_close(energies, torch.cat(alone), rtol=1e-12, atol=0)
    default, _ = energies_forces(model, [system], [None])
    torch.testing.assert_close(energies[:1], default, rtol=1e-12, atol=0)
    assert torch.unique(energies).numel() == len(STATES)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("cuda_graphs", [False, True])
def test_fast_conditioning(cuda_graphs):
    dtype = torch.float64
    model = conditioned_model(dtype).cuda().eval()
    systems = [
        make_system(water_box(n, seed=n), model, dtype, "cuda") for n in [27, 64]
    ]
    # a graph replayed with other states gives their energies
    all_states = [[(0, 1), (-1, 2)], [(0, 3), (1, 2)]]
    references = [energies_forces(model, systems, states) for states in all_states]
    make_fast(model, compile=cuda_graphs, cuda_graphs=cuda_graphs).cuda()
    assert not model.module.pair
    for states, (e_ref, f_ref) in zip(all_states, references, strict=True):
        e, f = energies_forces(model, systems, states)
        assert ((e - e_ref).abs() / e_ref.abs()).max() < 1e-6
        assert (f - f_ref).abs().max() / f_ref.abs().max() < 1e-4


OUTPUTS = {
    "energy": ModelOutput(per_atom=False, explicit_gradients=["positions", "strain"])
}


def loss_and_grads(model, systems, states):
    model.zero_grad()
    batch = [
        get_system_with_neighbor_lists(
            with_state(s, state), model.requested_neighbor_lists()
        )
        for s, state in zip(systems, states, strict=True)
    ]
    block = model(batch, OUTPUTS)["energy"].block()
    f = block.gradient("positions").values
    s = block.gradient("strain").values
    loss = (block.values**2).sum() + (f**2).sum() + (s**2).sum()
    loss.backward()
    grads = {
        n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
    }
    return block.values.detach(), f.detach(), s.detach(), grads


# gradients of the kernels launched on a second stream accumulate on the first one
@pytest.mark.filterwarnings("ignore:The AccumulateGrad node's stream does not match")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("cuda_graphs", [False, True])
def test_training_model_conditioning(cuda_graphs):
    dtype = torch.float64
    hypers = {"radial_basis": {"cutoff_after_mlp": True}}
    model, fast = (conditioned_model(dtype, **hypers).cuda() for _ in range(2))
    model.module = model.gradient_model
    fast.module = TrainingModel(fast.gradient_model.module, cuda_graphs=cuda_graphs)
    systems = [make_system(water_box(n, seed=n), model, dtype, "cuda") for n in [8, 27]]
    for states in ([(0, 1), (-1, 2)], [(0, 3), (1, 2)]):
        reference = loss_and_grads(model, systems, states)
        result = loss_and_grads(fast, systems, states)
        for a, b in zip(result[:3], reference[:3], strict=True):
            assert (a - b).abs().max() < 1e-6 * b.abs().max()
        for name in ("charge_embedding", "spin_multiplicity_embedding", "project.0"):
            assert any(name in n for n in result[3]), name
        for name, g in reference[3].items():
            if g.count_nonzero() > 0:
                assert (result[3][name] - g).abs().max() < 1e-6 * g.abs().max(), name
