import copy

import pytest
import torch
from metatomic.torch import ModelOutput

from metatrain.experimental.space import SPACE
from metatrain.experimental.space.fast.train import TrainingModel
from metatrain.utils.data import DatasetInfo
from metatrain.utils.data.target_info import get_generic_target_info

from . import MODEL_HYPERS
from .fast_utils import build_model, make_system, srtio3, water_box


HYPERS = {
    "default": {},
    "fixed_cutoff": {"num_neighbors_adaptive": None, "cutoff": 4.0},
    "rectangular": {"force_rectangular": True, "num_element_channels": 32},
    "cutoff_after_mlp": {
        "num_neighbors_adaptive": None,
        "cutoff": 4.0,
        "radial_basis": {"cutoff_after_mlp": True},
    },
    "l_max_4": {
        "num_neighbors_adaptive": None,
        "cutoff": 4.0,
        "radial_basis": {"max_eigenvalue": 60.0, "cutoff_after_mlp": True},
        "num_element_channels": 16,
    },
    "message_cutoff": {
        "num_neighbors_adaptive": None,
        "cutoff": 4.0,
        "message_cutoff": 3.0,
        "radial_basis": {"cutoff_after_mlp": True},
    },
    "gaussians": {
        "num_neighbors_adaptive": None,
        "cutoff": 4.0,
        "radial_basis": {"gaussians": 8},
    },
    "gaussians_after_mlp": {
        "num_neighbors_adaptive": None,
        "cutoff": 4.0,
        "radial_basis": {"gaussians": 8, "cutoff_after_mlp": True},
    },
    "gated_ff": {"num_neighbors_adaptive": None, "cutoff": 4.0, "gated_ff": True},
}

OUTPUTS = {
    "energy": ModelOutput(per_atom=False, explicit_gradients=["positions", "strain"])
}


def loss_and_grads(model, systems):
    """Energies, forces, strain gradients, and the parameter gradients of a loss on
    all three."""
    model.zero_grad()
    block = model(systems, OUTPUTS)["energy"].block()
    f = block.gradient("positions").values
    s = block.gradient("strain").values
    loss = (block.values**2).sum() + (f**2).sum() + (s**2).sum()
    loss.backward()
    grads = {
        n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
    }
    return block.values.detach(), f.detach(), s.detach(), grads


@pytest.mark.parametrize("hypers", HYPERS.keys())
def test_training_model_matches_gradient_model(hypers):
    dtype = torch.float64
    model, fast = (
        build_model(dtype, seed=3, atomic_types=(1, 8, 22, 38), **HYPERS[hypers]).cuda()
        for _ in range(2)
    )
    # the feed-forward projections start at zero, which would hide the blocks
    for m in (model, fast):
        generator = torch.Generator().manual_seed(4)
        for name, p in m.named_parameters():
            if "gated_ff" in name and not p.any():
                p.data = 0.1 * torch.randn(p.shape, generator=generator).to(p)
    model.module = model.gradient_model
    fast.module = TrainingModel(fast.gradient_model.module)
    systems = [
        make_system(water_box(27, seed=1), model, dtype, "cuda"),
        make_system(srtio3(2, seed=2), model, dtype, "cuda"),
    ]
    reference = loss_and_grads(model, systems)
    result = loss_and_grads(fast, systems)

    # the radial functions come from cubic tables, to ~1e-7 relative
    for a, b, tol in zip(result[:3], reference[:3], [1e-9, 1e-6, 1e-6], strict=True):
        assert (a - b).abs().max() < tol * b.abs().max()
    scale = max(g.abs().max() for g in reference[3].values() if g.numel())
    for name, g in reference[3].items():
        if g.numel() == 0:
            continue
        if name not in result[3]:
            # parameters of empty feature groups
            assert g.count_nonzero() == 0, name
            continue
        if g.abs().max() < 1e-12 * scale:
            # e.g. the orders above 0 of the last feed-forward, which the energy ignores
            assert result[3][name].abs().max() < 1e-12 * scale, name
            continue
        assert (result[3][name] - g).abs().max() < 1e-6 * g.abs().max(), name


def test_training_model_spherical_target():
    """A per-atom spherical target without gradients, with orders up to ``l_max`` = 4
    and two more from products of features."""
    dtype = torch.float64
    hypers = copy.deepcopy(MODEL_HYPERS)
    hypers["num_element_channels"] = 16
    hypers["radial_basis"]["max_eigenvalue"] = 60.0
    target = {
        "quantity": "",
        "unit": "",
        "sample_kind": "atom",
        "num_subtargets": 1,
        "type": {
            "spherical": {
                "irreps": [
                    {"o3_lambda": l, "o3_sigma": 1, "num": n}
                    for l, n in enumerate([3, 2, 2, 1, 1, 2, 2])  # noqa: E741
                ]
            }
        },
    }
    info = DatasetInfo(
        length_unit="angstrom",
        atomic_types=[1, 8],
        targets={"mtt::rho": get_generic_target_info("mtt::rho", target)},
    )
    results = []
    for fast in [False, True]:
        torch.manual_seed(0)
        model = SPACE(hypers, info).to(dtype).to("cuda")
        if fast:
            model.module = TrainingModel(model.gradient_model.module)
        systems = [make_system(water_box(27, seed=1), model, dtype, "cuda")]
        output = model(systems, {"mtt::rho": ModelOutput(sample_kind="atom")})
        values = [block.values for block in output["mtt::rho"].blocks()]
        sum((v**2).sum() for v in values).backward()
        grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
        results.append((values, grads))
    (reference, reference_grads), (values, grads) = results
    assert len(values) == 7
    for a, b in zip(values, reference, strict=True):
        assert (a - b).abs().max() < 1e-12 * b.abs().max()
    for name, g in reference_grads.items():
        if g.count_nonzero() > 0:
            assert (grads[name] - g).abs().max() < 1e-12 * g.abs().max(), name


# gradients of the kernels launched on a second stream accumulate on the first one
@pytest.mark.filterwarnings("ignore:The AccumulateGrad node's stream does not match")
@pytest.mark.parametrize("hypers", ["fixed_cutoff", "cutoff_after_mlp"])
def test_training_model_cuda_graphs(hypers):
    dtype = torch.float64
    hypers = HYPERS[hypers]
    eager, graphed = (
        build_model(dtype, seed=3, atomic_types=(1, 8, 22, 38), **hypers).cuda()
        for _ in range(2)
    )
    eager.module = TrainingModel(eager.gradient_model.module)
    graphed.module = TrainingModel(graphed.gradient_model.module, cuda_graphs=True)
    # two configurations of the same sizes replay one graph, a larger one needs a new
    # capture, and a smaller one replays it
    batches = [
        [
            make_system(water_box(27, seed=k), eager, dtype, "cuda"),
            make_system(srtio3(2, seed=k), eager, dtype, "cuda"),
        ]
        for k in range(2)
    ] + [
        [make_system(water_box(64, seed=5), eager, dtype, "cuda")],
        [make_system(water_box(27, seed=6), eager, dtype, "cuda")],
    ]
    for systems in batches:
        reference = loss_and_grads(eager, systems)
        result = loss_and_grads(graphed, systems)
        for a, b in zip(result[:3], reference[:3], strict=True):
            assert (a - b).abs().max() < 1e-10 * b.abs().max()
        for name, g in reference[3].items():
            if g.numel() > 0:
                assert (result[3][name] - g).abs().max() < 1e-10 * g.abs().max(), name
    assert graphed.module.n_captures == 2


@pytest.mark.filterwarnings("ignore:The AccumulateGrad node's stream does not match")
@pytest.mark.parametrize("hypers", ["fixed_cutoff", "cutoff_after_mlp"])
def test_training_model_cuda_graphs_without_gradients(hypers):
    dtype = torch.float64
    hypers = HYPERS[hypers]
    eager, graphed = (
        build_model(dtype, seed=3, atomic_types=(1, 8, 22, 38), **hypers).cuda()
        for _ in range(2)
    )
    eager.module = TrainingModel(eager.gradient_model.module)
    graphed.module = TrainingModel(graphed.gradient_model.module, cuda_graphs=True)
    outputs = {"energy": ModelOutput(per_atom=True)}
    batches = [
        [make_system(water_box(27, seed=k), eager, dtype, "cuda")] for k in range(2)
    ] + [[make_system(water_box(64, seed=5), eager, dtype, "cuda")]]
    for systems in batches:
        results = []
        for model in [eager, graphed]:
            model.zero_grad()
            values = model(systems, outputs)["energy"].block().values
            (values**2).sum().backward()
            grads = {
                n: p.grad.clone()
                for n, p in model.named_parameters()
                if p.grad is not None
            }
            results.append((values.detach(), grads))
        (reference, reference_grads), (values, grads) = results
        # the graphed radial functions come from cubic tables, to ~1e-7 relative
        assert (values - reference).abs().max() < 1e-6 * reference.abs().max()
        for name, g in reference_grads.items():
            if g.count_nonzero() > 0:
                assert (grads[name] - g).abs().max() < 1e-6 * g.abs().max(), name
    assert graphed.module.n_captures == 2
