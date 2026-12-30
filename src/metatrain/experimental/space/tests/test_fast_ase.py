import gc

import numpy as np
import pytest
import torch
from ase.stress import full_3x3_to_voigt_6_stress
from metatomic.torch import ModelOutput, System

from metatrain.experimental.space.fast.ase import SPACECalculator
from metatrain.experimental.space.fast.model import FastSPACE
from metatrain.scaler import Scaler
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists
from metatrain.utils.wrapper import MetatrainModel

from .fast_utils import build_model, water_box


def reference(model, atoms):
    """Energy, forces and stress (ASE convention) of the full model, in float64."""
    positions = torch.tensor(atoms.positions, dtype=torch.float64, requires_grad=True)
    strain = torch.eye(3, dtype=torch.float64, requires_grad=True)
    cell = torch.tensor(atoms.cell.array, dtype=torch.float64)
    system = System(
        types=torch.tensor(atoms.numbers),
        positions=positions @ strain,
        cell=cell @ strain,
        pbc=torch.tensor(atoms.pbc),
    )
    system = get_system_with_neighbor_lists(system, model.requested_neighbor_lists())
    energy = model([system], {"energy": ModelOutput(per_atom=False)})["energy"]
    energy = energy.block().values.sum()
    forces, virial = torch.autograd.grad(-energy, [positions, strain])
    stress = -virial.numpy() / atoms.get_volume()
    return energy.item(), forces.numpy(), full_3x3_to_voigt_6_stress(stress)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("cuda_graphs", [False, True])
@pytest.mark.parametrize(
    "options, energy_tolerance",
    [
        ({}, 1e-6),
        (
            {
                "edge_gates": 16,
                "edge_cutoff": 2.5,
                "radial_basis": {"cutoff_after_mlp": True},
            },
            5e-6,
        ),
    ],
)
def test_calculator_energy_forces_stress(
    tmp_path, cuda_graphs, options, energy_tolerance
):
    # the second step strains the cell, as in NPT, which rebuilds the neighbor list with
    # pairs of the same size bucket, and the third one moves the atoms by more than
    # half the skin
    model = build_model(
        torch.float64, seed=3, num_neighbors_adaptive=None, cutoff=4.0, **options
    ).eval()
    generator = torch.Generator().manual_seed(4)
    for name, p in model.named_parameters():
        if "edge_gates.linear_out" in name:
            p.data = 0.1 * torch.randn(p.shape, dtype=p.dtype, generator=generator)
    wrapper = MetatrainModel(
        core=model, additive_models=[], scaler=None, dataset_info=model.dataset_info
    )
    path = tmp_path / "model.ckpt"
    torch.save(wrapper.get_checkpoint(), path)
    calculator = SPACECalculator(
        str(path),
        skin=0.5,
        make_fast_options={
            "compile": False,
            "cuda_graphs": cuda_graphs,
            "reduced_precision": False,
        },
    )
    atoms = water_box(8, seed=1)
    for step in range(3):
        if step == 1:
            atoms.set_cell(atoms.cell.array * 1.001, scale_atoms=True)
        if step == 2:
            atoms.positions += np.random.default_rng(2).normal(
                0.0, 0.2, (len(atoms), 3)
            )
        atoms.calc = calculator
        energy, forces, stress = reference(model, atoms)
        np.testing.assert_allclose(
            atoms.get_potential_energy(), energy, rtol=energy_tolerance
        )
        np.testing.assert_allclose(
            atoms.get_forces(), forces, atol=1e-4 * np.abs(forces).max(), rtol=0
        )
        np.testing.assert_allclose(
            atoms.get_stress(), stress, atol=1e-4 * np.abs(stress).max(), rtol=0
        )
    assert calculator.n_builds == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_calculator_scaler_single_atom_of_a_type(tmp_path):
    model = build_model(torch.float64, seed=3, num_neighbors_adaptive=None).eval()
    scaler = Scaler(hypers={}, dataset_info=model.dataset_info).to(torch.float64)
    for scales in (scaler.model.scales, scaler.model.per_target_scales):
        scales["energy"].block().values[:] = 2.5
    wrapper = MetatrainModel(
        core=model, additive_models=[], scaler=scaler, dataset_info=model.dataset_info
    ).eval()
    path = tmp_path / "model.ckpt"
    torch.save(wrapper.get_checkpoint(), path)
    options = {"compile": False, "cuda_graphs": False, "reduced_precision": False}
    atoms = water_box(1, seed=1)
    atoms.calc = SPACECalculator(str(path), make_fast_options=options)
    energy, forces, _ = reference(wrapper, atoms)
    np.testing.assert_allclose(atoms.get_potential_energy(), energy, rtol=1e-5)
    np.testing.assert_allclose(
        atoms.get_forces(), forces, atol=1e-4 * np.abs(forces).max(), rtol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_calculator_after_freeing_another(tmp_path):
    model = build_model(
        torch.float64, seed=3, num_neighbors_adaptive=None, cutoff=4.0
    ).eval()
    wrapper = MetatrainModel(
        core=model, additive_models=[], scaler=None, dataset_info=model.dataset_info
    )
    path = tmp_path / "model.ckpt"
    torch.save(wrapper.get_checkpoint(), path)
    options = {"compile": False, "reduced_precision": False}
    first, second = water_box(2, seed=1), water_box(8, seed=1)
    for atoms in (first, second):
        atoms.calc = SPACECalculator(str(path), skin=0.5, make_fast_options=options)
        atoms.get_forces()
    first.calc = None
    gc.collect()
    torch.cuda.empty_cache()
    second.positions += 1e-3
    _, forces, _ = reference(model, second)
    np.testing.assert_allclose(
        second.get_forces(), forces, atol=1e-4 * np.abs(forces).max(), rtol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_calculator_shift_with_rounding(tmp_path, monkeypatch):
    # energies of the atoms that change between calls, as those in float16 do
    heads = FastSPACE._heads

    def noisy_heads(self, features):
        outputs = heads(self, features)
        energy = outputs["energy"][0]
        outputs["energy"][0] = energy + 0.01 * torch.randn_like(energy)
        return outputs

    monkeypatch.setattr(FastSPACE, "_heads", noisy_heads)
    model = build_model(
        torch.float64, seed=3, num_neighbors_adaptive=None, cutoff=4.0
    ).eval()
    wrapper = MetatrainModel(
        core=model, additive_models=[], scaler=None, dataset_info=model.dataset_info
    )
    path = tmp_path / "model.ckpt"
    torch.save(wrapper.get_checkpoint(), path)
    options = {"compile": False, "cuda_graphs": False, "reduced_precision": False}
    calculator = SPACECalculator(str(path), skin=0.5, make_fast_options=options)
    calculator.get_forces(water_box(8, seed=1))
    assert calculator._shift.abs().max() < 1e-6
