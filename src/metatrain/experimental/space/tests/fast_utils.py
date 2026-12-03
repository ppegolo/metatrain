"""Models, systems and reference energies and forces for the tests of the fast path."""

import copy

import ase
import numpy as np
import torch
from metatomic.torch import ModelOutput, System, systems_to_torch

from metatrain.experimental.space import SPACE
from metatrain.utils.data import DatasetInfo
from metatrain.utils.data.target_info import get_energy_target_info
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists

from . import MODEL_HYPERS


def build_model(dtype, seed=0, atomic_types=(1, 8), **overrides):
    """A SPACE model with random weights and the default hypers, updated with
    ``overrides``."""
    torch.manual_seed(seed)
    hypers = copy.deepcopy(MODEL_HYPERS)
    for key, value in overrides.items():
        if isinstance(value, dict):
            hypers[key].update(value)
        else:
            hypers[key] = value
    info = DatasetInfo(
        length_unit="angstrom",
        atomic_types=list(atomic_types),
        targets={"energy": get_energy_target_info("energy", {"unit": "eV"})},
    )
    return SPACE(hypers, info).to(dtype)


def make_system(atoms, model, dtype, device):
    system = systems_to_torch(atoms, dtype=dtype)
    system = get_system_with_neighbor_lists(system, model.requested_neighbor_lists())
    return system.to(device)


def energy_forces(model, systems):
    """Total energies and forces of a batch of systems."""
    batch, positions = [], []
    for system in systems:
        pos = system.positions.detach().requires_grad_(True)
        s = System(system.types, pos, system.cell, system.pbc)
        batch.append(
            get_system_with_neighbor_lists(s, model.requested_neighbor_lists())
        )
        positions.append(pos)
    out = model(batch, {"energy": ModelOutput(per_atom=False)})
    energies = out["energy"].block().values.squeeze(1)
    grads = torch.autograd.grad(energies.sum(), positions)
    if len(batch) == 1:
        return energies[0].detach(), -grads[0]
    return energies.detach(), -torch.cat(grads)


def water_box(n_mol, seed=0):
    """Rattled water molecules on a cubic grid at 1 g/cm3."""
    rng = np.random.default_rng(seed)
    n_side = int(round(n_mol ** (1 / 3)))
    n_mol = n_side**3
    box = (n_mol * 29.9) ** (1 / 3)
    h2o = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])
    pos, num = [], []
    a = box / n_side
    for i in range(n_side):
        for j in range(n_side):
            for k in range(n_side):
                q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                pos.append(h2o @ q.T + a * (np.array([i, j, k]) + 0.5))
                num += [8, 1, 1]
    pos = np.concatenate(pos) + rng.normal(scale=0.05, size=(3 * n_mol, 3))
    return ase.Atoms(numbers=num, positions=pos, cell=[box] * 3, pbc=True)


def srtio3(n_side, seed=0):
    """Cubic perovskite SrTiO3 supercell (5 atoms per cell), slightly rattled."""
    a = 3.905
    cell = ase.Atoms(
        "SrTiO3",
        scaled_positions=[
            [0, 0, 0],
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0],
            [0.5, 0, 0.5],
            [0, 0.5, 0.5],
        ],
        cell=[a] * 3,
        pbc=True,
    )
    atoms = cell.repeat(n_side)
    atoms.rattle(0.02, seed=seed)
    return atoms
