"""ASE calculator running a trained SPACE model on the fast inference path, for
molecular dynamics.

The neighbor list is computed on the GPU with a skin, and only rebuilt when an atom
moved by more than half the skin since the last build; in between, a step replays one
CUDA graph that takes the positions to the energy and the forces, without building
metatomic Systems or TensorMaps. The scaler and additive (composition) models of the
checkpoint act on the energy of each atom as an affine function of its atomic type, with
the scale of the scaler and the shift that gives the energies of the full model,
computed whenever the atomic types change. A model conditioned on
the total charge and spin multiplicity reads them from ``atoms.info`` (``charge`` and
``spin_multiplicity``, by default a neutral singlet). The stress of periodic systems is
the virial (positions times the gradient of the energy with respect to them, plus the
same for the cell) divided by the volume.
"""

from typing import Any, Dict, Optional

import metatensor.torch as mts
import numpy as np
import torch
import vesin.metatomic
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import ModelOutput, NeighborListOptions, System

from .model import make_fast


class SPACECalculator(Calculator):
    """Energy and forces of a SPACE checkpoint on the fast path.

    :param checkpoint: path to a metatrain checkpoint of a SPACE model
    :param skin: extra distance (Å) of the neighbor list, rebuilt when an atom moved
        by more than ``skin / 2``
    :param device: torch device
    :param make_fast_options: keyword arguments of
        :py:func:`metatrain.experimental.space.fast.model.make_fast`, which default to
        ``compile=True`` and ``cuda_graphs=True``; ``cuda_graphs`` here captures the
        whole step, from the positions to the energy and the forces, in one CUDA graph
    :param kwargs: keyword arguments of the ASE ``Calculator``
    """

    implemented_properties = ["energy", "energies", "forces", "stress"]

    def __init__(
        self,
        checkpoint: str,
        skin: float = 1.0,
        device: str = "cuda",
        make_fast_options: Optional[Dict] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        from metatrain.utils.io import model_from_checkpoint

        self.device = torch.device(device)
        loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = model_from_checkpoint(loaded, "export").float().to(self.device)
        self.model.eval()
        self.options: NeighborListOptions = self.model.requested_neighbor_lists()[0]
        self.skin = skin
        options: Dict[str, Any] = {"compile": True, "cuda_graphs": True}
        options.update(make_fast_options or {})
        # the graph is the one of the calculator, which includes the gradient
        self.cuda_graphs = options.pop("cuda_graphs")
        make_fast(self.model.core, **options).to(self.device)
        self.fast = self.model.core.module
        self.fast.skin = skin
        self.nl = vesin.metatomic.NeighborList(
            NeighborListOptions(
                cutoff=self.options.cutoff + skin,
                full_list=self.options.full_list,
                strict=False,
            ),
            length_unit="angstrom",
        )
        self._batch: Optional[Dict[str, torch.Tensor]] = None
        self._reference: Optional[np.ndarray] = None
        # per size bucket of the pairs: CUDA graph, its inputs (positions, cell, pairs)
        # and its outputs (forces followed by the energy, energies of the atoms)
        self._graphs: Dict[tuple, tuple] = {}
        self._graph: Optional[tuple] = None
        # atomic numbers, cell and periodicity of the last system, and their tensors
        self._key = None
        self._types: Optional[torch.Tensor] = None
        # total charge and spin multiplicity, for a conditioned model
        self._conditioning: Dict[str, torch.Tensor] = {}
        self._cell: Optional[torch.Tensor] = None
        self._pbc: Optional[torch.Tensor] = None
        # energy of each atom = scale[type] * raw energy + shift[type]
        self._scale: Optional[torch.Tensor] = None
        self._shift: Optional[torch.Tensor] = None
        self._atom_scale: Optional[torch.Tensor] = None
        self._atom_shift: Optional[torch.Tensor] = None
        self.n_builds = 0

    def _system(self, positions, types, cell, pbc) -> System:
        system = System(types=types, positions=positions, cell=cell, pbc=pbc)
        for key, value in self._conditioning.items():
            block = TensorBlock(
                values=value.reshape(1, 1).to(dtype=positions.dtype, device="cpu"),
                samples=Labels("system", torch.zeros((1, 1), dtype=torch.int32)),
                components=[],
                properties=Labels.range(key, 1),
            )
            system.add_data(
                key, TensorMap(Labels.single(), [block]).to(positions.device)
            )
        return system

    def _build(self, positions: np.ndarray):
        """Neighbor list with the skin, and the batch of the model."""
        gpu_positions = torch.tensor(positions, dtype=torch.float32, device=self.device)
        neighbors = self.nl.compute(
            self._system(gpu_positions, self._types, self._cell, self._pbc)
        )
        self._batch = self._batch_of(neighbors.samples.values, self._types, self._cell)
        self._reference = positions.copy()
        self._gpu_reference = gpu_positions
        self.n_builds += 1
        return gpu_positions

    def _load_graph(self, positions):
        """Give the pairs of the batch to the graph of their size bucket, captured
        here if it is new."""
        key, pairs = self.fast.padded_pairs({**self._batch, "positions": positions})
        if key not in self._graphs:
            # at most four graphs, each with the memory of a whole step, are kept; they
            # are freed all together, since replaying a graph after freeing another one
            # can read freed memory
            if len(self._graphs) == 4:
                self._graph = None
                self._graphs = {}
            self._graphs[key] = self._capture(
                positions, [p.clone() for p in pairs], key[-1]
            )
        else:
            _, _, cell, static, _, _ = self._graphs[key]
            with torch.no_grad():
                cell.copy_(self._cell)
            for old, new in zip(static, pairs, strict=True):
                old.copy_(new)
        self.fast.pairs_cache = None
        self._graph = self._graphs[key]

    def _capture(self, positions, pairs, gate_capacity: int):
        centers, neighbors, shifts, structures, *reverse = pairs
        static_positions = positions.clone().requires_grad_(True)
        cell = self._cell.clone().requires_grad_(True)
        conditioning: Optional[torch.Tensor] = None
        if self._conditioning:
            conditioning = self.fast.base.system_conditioning(
                self._conditioning["charge"],
                self._conditioning["spin_multiplicity"],
                self._batch["structure_centers"],
            ).detach()

        def run():
            raw = self.fast.padded_outputs(
                static_positions,
                cell.unsqueeze(0),
                shifts,
                centers,
                neighbors,
                structures,
                self._types,
                conditioning,
                *(reverse and (*reverse, gate_capacity)),
            )["energy"][0].reshape(len(self._types))
            energies = self._atom_scale * raw + self._atom_shift
            gradient, cell_gradient = torch.autograd.grad(
                energies.sum(), [static_positions, cell]
            )
            virial = _virial(static_positions, gradient, cell, cell_gradient)
            energies = energies.detach().double()
            forces = -gradient.double().reshape(-1)
            stress = virial.reshape(-1) / torch.linalg.det(cell.detach()).abs()
            return torch.cat([forces, energies.sum().reshape(1), stress]), energies

        for _ in range(3):
            run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        # cuBLAS keeps its workspaces between calls: the graph needs its own, and must
        # not leave them to the next one
        torch._C._cuda_clearCublasWorkspaces()
        with torch.cuda.graph(graph):
            out, energies = run()
        torch._C._cuda_clearCublasWorkspaces()
        return graph, static_positions, cell, pairs, out, energies

    def _batch_of(self, samples, types, cell) -> Dict[str, torch.Tensor]:
        """The batch of the model, without positions, for the neighbor pairs ``samples``
        (center, neighbor, cell shift)."""
        samples = samples[torch.argsort(samples[:, 0], stable=True)]
        n = len(types)
        n_pairs = len(samples)
        zeros_atoms = torch.zeros(n, dtype=torch.int32, device=self.device)
        return self._conditioning | {
            "cells": cell.unsqueeze(0),
            "species": types,
            "n_atoms": torch.tensor([n], dtype=torch.int32, device=self.device),
            "cell_shifts": samples[:, 2:],
            "centers": torch.arange(n, dtype=torch.int32, device=self.device),
            "center_indices": samples[:, 0],
            "neighbor_indices": samples[:, 1],
            "structure_centers": zeros_atoms,
            "structure_pairs": torch.zeros(
                n_pairs, dtype=torch.int32, device=self.device
            ),
            "structure_offsets": torch.zeros(1, dtype=torch.int32, device=self.device),
        }

    def _raw_energies(self, positions, batch) -> torch.Tensor:
        batch = dict(batch)
        batch["positions"] = positions
        predictions = self.fast(batch, ["energy"])
        return predictions["energy"][0].reshape(len(positions))

    def _fit_affine(self, positions, types, cell, pbc):
        """Per-type scale and shift from the raw energies of the atoms to the ones of
        the full model (scaler and additive models included)."""
        positions = positions.detach().clone().requires_grad_(True)
        # both from the same call, so that they only differ by the scaler and additive
        # models, and not by the rounding in float16, which changes between calls
        system = self._system(positions, types, cell, pbc)
        exact = vesin.metatomic.NeighborList(self.options, length_unit="angstrom")
        neighbors = exact.compute(system)
        system.add_neighbor_list(self.options, neighbors)
        core_outputs: Dict[str, Any] = {}
        hook = self.model.core.register_forward_hook(
            lambda module, args, outputs: core_outputs.update(outputs)
        )
        output = self.model(
            [system], {"energy": ModelOutput(sample_kind="atom", unit="eV")}
        )["energy"]
        hook.remove()
        full = output.block().values.reshape(-1).detach().double()
        scales = torch.ones_like(full)
        if self.model.scaler is not None:
            ones = mts.ones_like(mts.detach(output))
            scaled = self.model.scaler.apply_scales([system], {"energy": ones})
            scales = scaled["energy"].block().values.reshape(-1).double()
        raw = core_outputs["energy"].block().values.reshape(-1).detach().double()
        n_types = int(types.max()) + 1
        scale = torch.ones(n_types, dtype=torch.float64, device=self.device)
        shift = torch.zeros(n_types, dtype=torch.float64, device=self.device)
        for t in torch.unique(types).tolist():
            mask = types == t
            scale[t] = scales[mask][0]
            shifts = full[mask] - scale[t] * raw[mask]
            shift[t] = shifts.mean()
            error = (shifts - shift[t]).abs().max()
            if error > 1e-4 * (1 + full[mask].abs().max()):
                raise ValueError(
                    "the energies of the full model are not an affine function of the "
                    f"raw ones for atomic type {t} (residual {error:.2e})"
                )
        self._scale = scale.float()
        self._shift = shift.float()

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        numbers, cell, pbc = self.atoms.numbers, self.atoms.cell.array, self.atoms.pbc
        positions = self.atoms.positions
        if self.fast.base.system_conditioning is not None:
            info = self.atoms.info
            state = (int(info.get("charge", 0)), int(info.get("spin_multiplicity", 1)))
        else:
            state = None
        new_types = (
            self._key is None
            or not np.array_equal(numbers, self._key[0])
            or state != self._key[3]
        )
        if (
            new_types
            or not np.allclose(cell, self._key[1], rtol=0.0, atol=1e-10)
            or not np.array_equal(pbc, self._key[2])
        ):
            self._batch = None
            self._key = (numbers.copy(), cell.copy(), pbc.copy(), state)
            self._cell = torch.tensor(cell, dtype=torch.float32, device=self.device)
            self._pbc = torch.tensor(pbc, device=self.device)
        if new_types:
            # the graphs read the types, and the scale and shift of the atoms
            self._graphs = {}
            self._types = torch.tensor(numbers, dtype=torch.int32, device=self.device)
            if state is not None:
                self._conditioning = {
                    key: torch.tensor([value], device=self.device)
                    for key, value in zip(
                        ("charge", "spin_multiplicity"), state, strict=True
                    )
                }
        if (
            self._batch is None
            or ((positions - self._reference) ** 2).sum(axis=1).max()
            > (self.skin / 2) ** 2
        ):
            gpu_positions = self._build(positions)
            if new_types:
                self._fit_affine(gpu_positions, self._types, self._cell, self._pbc)
                self._atom_scale = self._scale[self._types]
                self._atom_shift = self._shift[self._types]
            if self.cuda_graphs:
                self._load_graph(gpu_positions)

        if self.cuda_graphs:
            graph, static_positions, _, _, out, energies = self._graph
            with torch.no_grad():
                static_positions.copy_(torch.from_numpy(positions))
            graph.replay()
            out = out.cpu().numpy()
            n = 3 * len(positions)
            self.results = {
                "energy": float(out[n]),
                "forces": out[:n].reshape(-1, 3),
            }
            if properties is not None and "energies" in properties:
                self.results["energies"] = energies.cpu().numpy()
            stress = out[n + 1 :].reshape(3, 3)
        else:
            gpu_positions = torch.tensor(
                positions, dtype=torch.float32, device=self.device, requires_grad=True
            )
            energies, gradient, virial = self._energies_gradient(gpu_positions, True)
            self.results = {
                "energy": energies.double().sum().item(),
                "energies": energies.double().cpu().numpy(),
                "forces": -gradient.double().cpu().numpy(),
            }
            stress = virial.cpu().numpy() / abs(np.linalg.det(cell))
        if pbc.all():
            self.results["stress"] = full_3x3_to_voigt_6_stress(stress)

    def compute_tensors(self, positions: torch.Tensor):
        """Energy and forces [N, 3], float64 tensors on the device, at ``positions``
        [N, 3] (Å), a tensor on the device, for the atomic types, cell and periodicity
        of the last call of ``calculate``. The only synchronization with the device is
        the check of the displacements against the skin."""
        positions = positions.detach()
        moved = ((positions - self._gpu_reference) ** 2).sum(dim=1).max()
        if bool(moved > (self.skin / 2) ** 2):
            gpu_positions = self._build(positions.cpu().numpy())
            if self.cuda_graphs:
                self._load_graph(gpu_positions)
        if not self.cuda_graphs:
            gpu_positions = positions.to(torch.float32).requires_grad_(True)
            energies, gradient = self._energies_gradient(gpu_positions)
            return energies.double().sum(), -gradient.double()
        graph, static_positions, _, _, out, _ = self._graph
        with torch.no_grad():
            static_positions.copy_(positions)
        graph.replay()
        n = 3 * len(positions)
        return out[n].clone(), out[:n].reshape(-1, 3).clone()

    def _energies_gradient(self, gpu_positions, virial: bool = False):
        """Energies of the atoms and gradient of their sum with respect to the
        positions, and with ``virial`` the virial, without a CUDA graph."""
        batch = dict(self._batch)
        batch["cells"] = batch["cells"].clone().requires_grad_(virial)
        energies = (
            self._atom_scale * self._raw_energies(gpu_positions, batch)
            + self._atom_shift
        )
        if not virial:
            (gradient,) = torch.autograd.grad(energies.sum(), gpu_positions)
            return energies.detach(), gradient
        gradient, cell_gradient = torch.autograd.grad(
            energies.sum(), [gpu_positions, batch["cells"]]
        )
        return (
            energies.detach(),
            gradient,
            _virial(gpu_positions, gradient, batch["cells"][0], cell_gradient[0]),
        )


def _virial(positions, gradient, cell, cell_gradient) -> torch.Tensor:
    """The derivative of the energy with respect to a strain of the positions and the
    cell, from its gradients with respect to them, in float64."""
    return (
        positions.detach().double().T @ gradient.double()
        + cell.detach().double().T @ cell_gradient.double()
    )
