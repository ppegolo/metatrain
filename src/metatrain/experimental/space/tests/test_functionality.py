import copy

import pytest
import torch
from metatomic.torch import ModelOutput, System
from metatomic.torch.o3 import random_transformations

from metatrain.experimental.space import SPACE
from metatrain.experimental.space.modules.base_model import _make_k_max_l
from metatrain.experimental.space.modules.parity import (
    initialize_,
    symmetrize_gradients_,
)
from metatrain.utils.data import DatasetInfo
from metatrain.utils.data.target_info import (
    get_energy_target_info,
    get_generic_target_info,
)
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists

from . import MODEL_HYPERS


def _make_hypers() -> dict:
    hypers = copy.deepcopy(MODEL_HYPERS)
    hypers["num_element_channels"] = 2
    hypers["num_gnn_layers"] = 1
    hypers["num_tensor_products"] = 2
    # max_eigenvalue=25.0 gives l_max=2, needed for rank-2 Cartesian targets
    hypers["radial_basis"]["max_eigenvalue"] = 25.0
    hypers["radial_basis"]["mlp_expansion_ratio"] = 1
    hypers["radial_basis"]["mlp_depth"] = 2
    hypers["mlp_head_expansion_ratio"] = 1
    return hypers


def _make_system(model: SPACE) -> System:
    system = System(
        types=torch.tensor([6, 6]),
        positions=torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]),
        cell=2.0 * torch.eye(3),
        pbc=torch.tensor([True, True, True]),
    )
    return get_system_with_neighbor_lists(system, model.requested_neighbor_lists())


@pytest.mark.parametrize(
    ("n_max", "expected_k_max_l"),
    [
        ([128, 64, 32], [256, 64, 64]),
        ([128, 64, 64, 32, 16], [256, 128, 128, 32, 32]),
        ([128, 64], [256, 128]),
    ],
)
def test_k_max_l_pairs_odd_l_with_next_even_l(n_max, expected_k_max_l):
    """Each odd ``l`` must get the same number of channels as ``l + 1``.

    The CG machinery pads every odd ``l`` up to the next even one (see
    ``padded_l_list``), so aligning the channel counts the same way makes the
    ragged per-``l`` slices in ``BaseModel`` collapse to zero width at odd
    ``l``, shrinking the tensor products. The last ``l`` is never paired, since
    it has no ``l + 1`` to pad to.
    """
    assert (
        _make_k_max_l(n_max, n_channels=2, force_rectangular=False) == expected_k_max_l
    )


def test_rectangular_k_max_l_is_unchanged():
    """``force_rectangular`` widens every ``l`` to ``k_max_l[0]``, so there is
    nothing ragged left to truncate and the pairing must not apply."""
    assert _make_k_max_l([128, 64, 32], n_channels=2, force_rectangular=True) == [
        256,
        256,
        256,
    ]


def test_cartesian_rank1():
    """Tests rank-1 Cartesian (e.g. dipole) prediction."""
    hypers = _make_hypers()
    dataset_info = DatasetInfo(
        length_unit="Angstrom",
        atomic_types=[6],
        targets={
            "dipole": get_generic_target_info(
                "dipole",
                {
                    "quantity": "dipole",
                    "unit": "",
                    "type": {"cartesian": {"rank": 1}},
                    "num_subtargets": 1,
                    "sample_kind": "system",
                },
            )
        },
    )
    model = SPACE(hypers, dataset_info)
    system = _make_system(model)
    output = model([system], {"dipole": ModelOutput(sample_kind="system")})
    values = output["dipole"].block().values
    # shape: (n_structures, 3, n_properties)
    assert values.shape == (1, 3, 1)


@pytest.mark.parametrize("sample_kind", ["atom", "system"])
def test_nc_stress(sample_kind):
    """Tests that rank-2 Cartesian non-conservative stress is symmetric."""
    hypers = _make_hypers()
    dataset_info = DatasetInfo(
        length_unit="Angstrom",
        atomic_types=[6],
        targets={
            "non_conservative_stress": get_generic_target_info(
                "non_conservative_stress",
                {
                    "quantity": "stress",
                    "unit": "",
                    "type": {"cartesian": {"rank": 2}},
                    "num_subtargets": 1,
                    "sample_kind": sample_kind,
                },
            )
        },
    )
    model = SPACE(hypers, dataset_info)
    system = _make_system(model)
    outputs = {"non_conservative_stress": ModelOutput(sample_kind=sample_kind)}
    stress = model([system], outputs)["non_conservative_stress"].block().values
    assert torch.allclose(stress, stress.transpose(-3, -2))


def test_multiple_targets():
    """Tests simultaneous prediction of energy + rank-1 dipole + rank-2 stress."""
    hypers = _make_hypers()
    targets = {
        "energy": get_energy_target_info("energy", {"unit": "eV"}),
        "dipole": get_generic_target_info(
            "dipole",
            {
                "quantity": "dipole",
                "unit": "",
                "type": {"cartesian": {"rank": 1}},
                "num_subtargets": 1,
                "sample_kind": "system",
            },
        ),
        "non_conservative_stress": get_generic_target_info(
            "non_conservative_stress",
            {
                "quantity": "stress",
                "unit": "",
                "type": {"cartesian": {"rank": 2}},
                "num_subtargets": 1,
                "sample_kind": "system",
            },
        ),
    }
    dataset_info = DatasetInfo(
        length_unit="Angstrom",
        atomic_types=[6],
        targets=targets,
    )
    model = SPACE(hypers, dataset_info)
    system = _make_system(model)
    outputs = {
        "energy": ModelOutput(unit="eV", sample_kind="system"),
        "dipole": ModelOutput(sample_kind="system"),
        "non_conservative_stress": ModelOutput(sample_kind="system"),
    }
    result = model([system], outputs)
    assert "energy" in result
    assert "dipole" in result
    assert "non_conservative_stress" in result
    assert result["energy"].block().values.shape == (1, 1)
    assert result["dipole"].block().values.shape == (1, 3, 1)
    stress = result["non_conservative_stress"].block().values
    assert stress.shape == (1, 3, 3, 1)
    assert torch.allclose(stress, stress.transpose(-3, -2))


def test_last_layer_features_do_not_depend_on_other_targets():
    """Check the last-layer features of a target are the same whether or not the
    model has other targets."""
    targets = {
        name: get_generic_target_info(
            name,
            {
                "quantity": "",
                "unit": "",
                "num_subtargets": 1,
                "type": "scalar",
                "sample_kind": "system",
            },
        )
        for name in ("mtt::scalar_a", "mtt::scalar_b")
    }
    model = SPACE(
        _make_hypers(),
        DatasetInfo(length_unit="Angstrom", atomic_types=[6], targets=targets),
    )
    model_b = SPACE(
        _make_hypers(),
        DatasetInfo(
            length_unit="Angstrom",
            atomic_types=[6],
            targets={"mtt::scalar_b": targets["mtt::scalar_b"]},
        ),
    )
    model_b.load_state_dict(model.state_dict(), strict=False)

    system = _make_system(model)
    name = "mtt::aux::scalar_b_last_layer_features"
    outputs = {name: ModelOutput(sample_kind="atom")}
    torch.testing.assert_close(
        model([system], outputs)[name].block(0).values,
        model_b([system], outputs)[name].block(0).values,
    )


def test_spherical_target_above_l_max():
    """Check that the orders of a spherical target above ``l_max``, and their
    last-layer features, rotate with the system, including in torchscript mode."""
    target_info = get_generic_target_info(
        "mtt::spherical",
        {
            "quantity": "",
            "unit": "",
            "sample_kind": "atom",
            "num_subtargets": 1,
            "type": {
                "spherical": {
                    "irreps": [
                        {"o3_lambda": l, "o3_sigma": 1, "num": 2}
                        for l in range(5)  # noqa: E741
                    ]
                }
            },
        },
    )
    model = SPACE(
        _make_hypers(),
        DatasetInfo(
            length_unit="Angstrom",
            atomic_types=[1, 6],
            targets={"mtt::spherical": target_info},
        ),
    ).to(torch.float64)
    assert model.l_max == 2

    torch.manual_seed(0)
    system = System(
        types=torch.tensor([6, 1, 1, 6, 1]),
        positions=torch.randn(5, 3, dtype=torch.float64),
        cell=torch.zeros(3, 3, dtype=torch.float64),
        pbc=torch.tensor([False, False, False]),
    )
    transformation = random_transformations(
        1, 4, device=system.positions.device, dtype=torch.float64
    )
    rotated_system = transformation.transform_systems([system])[0]
    neighbor_lists = model.requested_neighbor_lists()
    system = get_system_with_neighbor_lists(system, neighbor_lists)
    rotated_system = get_system_with_neighbor_lists(rotated_system, neighbor_lists)

    outputs = {
        "mtt::spherical": ModelOutput(sample_kind="atom"),
        "mtt::aux::spherical_last_layer_features": ModelOutput(sample_kind="atom"),
    }
    output = model([system], outputs)
    rotated_output = model([rotated_system], outputs)
    del model.gradient_model
    del model.fake_gradient_model
    scripted_output = torch.jit.script(model)([system], outputs)
    for name in outputs:
        for l in [3, 4]:  # noqa: E741
            values = output[name].block({"o3_lambda": l}).values
            atol = 1e-6 * float(values.detach().abs().max())
            assert atol > 0
            torch.testing.assert_close(
                rotated_output[name].block({"o3_lambda": l}).values,
                (
                    values.swapaxes(-1, -2) @ transformation.wigner_D_matrices(l)[0].T
                ).swapaxes(-1, -2),
                atol=atol,
                rtol=0,
            )
            torch.testing.assert_close(
                scripted_output[name].block({"o3_lambda": l}).values,
                values,
                atol=atol,
                rtol=0,
            )


def test_inversion_equivariant():
    """Check that with ``inversion_equivariant`` every output has the parity of its
    target under inversion, also after a training step with projected gradients, and
    that without it the energy is not invariant."""
    hypers = _make_hypers()
    hypers["num_gnn_layers"] = 2
    hypers["gated_ff"] = True
    hypers["system_conditioning"] = True
    hypers["heads"] = {"energy": "mlp"}
    hypers["mlp_head_num_layers"] = 2
    # both parities, and orders above l_max = 2
    irreps = [
        {"o3_lambda": l, "o3_sigma": s, "num": 1}
        for l, s in [(0, 1), (1, -1), (2, -1), (3, 1), (4, 1)]  # noqa: E741
    ]
    targets = {
        "energy": get_energy_target_info("energy", {"unit": "eV"}),
        "mtt::force": get_generic_target_info(
            "mtt::force",
            {
                "quantity": "",
                "unit": "",
                "type": {"cartesian": {"rank": 1}},
                "num_subtargets": 1,
                "sample_kind": "atom",
            },
        ),
        "mtt::stress": get_generic_target_info(
            "mtt::stress",
            {
                "quantity": "",
                "unit": "",
                "type": {"cartesian": {"rank": 2}},
                "num_subtargets": 1,
                "sample_kind": "system",
            },
        ),
        "mtt::spherical": get_generic_target_info(
            "mtt::spherical",
            {
                "quantity": "",
                "unit": "",
                "sample_kind": "atom",
                "num_subtargets": 1,
                "type": {"spherical": {"irreps": irreps}},
            },
        ),
    }
    dataset_info = DatasetInfo(
        length_unit="Angstrom", atomic_types=[1, 6, 8], targets=targets
    )

    torch.manual_seed(0)
    positions = 1.5 * torch.randn(6, 3, dtype=torch.float64)
    types = torch.tensor([6, 1, 8, 6, 1, 1])
    cell = torch.tensor(
        [[4.0, 0.3, 0.0], [0.2, 4.5, 0.1], [0.0, 0.4, 5.0]], dtype=torch.float64
    )

    def outputs_and_forces(model, sign):
        system = System(
            types=types,
            positions=(sign * positions).requires_grad_(True),
            cell=cell,
            pbc=torch.tensor([True, True, True]),
        )
        system = get_system_with_neighbor_lists(
            system, model.requested_neighbor_lists()
        )
        outputs = model(
            [system],
            {name: ModelOutput(sample_kind="system") for name in targets}
            | {"mtt::force": ModelOutput(sample_kind="atom")}
            | {"mtt::spherical": ModelOutput(sample_kind="atom")},
        )
        energy = outputs["energy"].block().values.sum()
        (forces,) = torch.autograd.grad(-energy, system.positions, create_graph=True)
        return outputs, forces

    def check(model):
        outputs, forces = outputs_and_forces(model, 1.0)
        inverted, inverted_forces = outputs_and_forces(model, -1.0)
        pairs = [(inverted_forces, -forces)]
        pairs.append(
            (inverted["energy"].block().values, outputs["energy"].block().values)
        )
        pairs.append(
            (
                inverted["mtt::force"].block().values,
                -outputs["mtt::force"].block().values,
            )
        )
        pairs.append(
            (
                inverted["mtt::stress"].block().values,
                outputs["mtt::stress"].block().values,
            )
        )
        for irrep in irreps:
            key = {"o3_lambda": irrep["o3_lambda"], "o3_sigma": irrep["o3_sigma"]}
            parity = irrep["o3_sigma"] * (-1) ** irrep["o3_lambda"]
            pairs.append(
                (
                    inverted["mtt::spherical"].block(key).values,
                    parity * outputs["mtt::spherical"].block(key).values,
                )
            )
        for actual, expected in pairs:
            assert float(expected.detach().abs().max()) > 1e-6
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
        return outputs

    hypers["inversion_equivariant"] = False
    model = SPACE(hypers, dataset_info).to(torch.float64)
    outputs, _ = outputs_and_forces(model, 1.0)
    inverted, _ = outputs_and_forces(model, -1.0)
    assert not torch.allclose(
        inverted["energy"].block().values, outputs["energy"].block().values
    )

    hypers["inversion_equivariant"] = True
    model = SPACE(hypers, dataset_info).to(torch.float64)
    base_model = model.gradient_model.module
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1 * torch.randn_like(p))
    initialize_(base_model)
    outputs = check(model)

    loss = sum(
        block.values.square().sum()
        for tensor in outputs.values()
        for block in tensor.blocks()
    )
    loss.backward()
    symmetrize_gradients_(base_model)
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.sub_(0.1 * p.grad / p.grad.norm().clamp(min=1e-12))
    check(model)
