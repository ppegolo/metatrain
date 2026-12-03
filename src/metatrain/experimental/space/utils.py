from typing import Dict, List

import torch
from metatomic.torch import NeighborListOptions, System


def _to_device(values: List[int], device: torch.device) -> torch.Tensor:
    """``values`` as an int64 tensor on ``device``, through pinned memory for GPUs, so
    that the copy does not wait for the work queued on the device."""
    tensor = torch.tensor(values, dtype=torch.int64)
    if device.type == "cuda":
        tensor = tensor.pin_memory()
    return tensor.to(device, non_blocking=True)


def systems_to_batch(
    systems: List[System], nl_options: NeighborListOptions
) -> Dict[str, torch.Tensor]:
    """
    Convert a list of System objects to a GNN-batch-like dictionary.

    This function creates a torch-compile-friendly batch representation with
    stacked positions, cells, number of atoms per structure, atomic types,
    and center/neighbor indices.

    :param systems: List of System objects to batch
    :param nl_options: Neighbor list options to extract neighbor information
    :return: Dictionary containing batched tensors:
        - positions: stacked positions of all atoms [N_atoms, 3]
        - cells: stacked unit cells [N_structures, 3, 3]
        - species: atomic types of all atoms [N_atoms]
        - n_atoms: number of atoms per structure [N_structures]
        - cell_shifts: cell shift vectors for all pairs [N_pairs, 3]
        - centers: local atom indices within each structure [N_atoms]
        - center_indices: global center indices for all pairs [N_pairs]
        - neighbor_indices: global neighbor indices for all pairs [N_pairs]
        - structure_centers: structure index for each atom [N_atoms]
        - structure_pairs: structure index for each pair [N_pairs]
        - structure_offsets: cumulative atom offsets per structure [N_structures]
    """
    device = systems[0].positions.device

    samples = [
        system.get_neighbor_list(nl_options).samples.values for system in systems
    ]
    n_atoms_list = [len(system.positions) for system in systems]
    n_pairs_list = [len(s) for s in samples]

    positions = torch.cat([system.positions for system in systems], dim=0)
    species = torch.cat([system.types for system in systems], dim=0)
    cells = torch.stack([system.cell for system in systems], dim=0)
    n_atoms = _to_device(n_atoms_list, device)
    n_pairs = _to_device(n_pairs_list, device)
    structures = torch.arange(len(systems), device=device, dtype=torch.int32)
    structure_offsets = (torch.cumsum(n_atoms, dim=0) - n_atoms).to(torch.int32)
    structure_centers = torch.repeat_interleave(
        structures, n_atoms, output_size=sum(n_atoms_list)
    )
    structure_pairs = torch.repeat_interleave(
        structures, n_pairs, output_size=sum(n_pairs_list)
    )
    centers = (
        torch.arange(len(positions), device=device, dtype=torch.int32)
        - structure_offsets[structure_centers]
    )
    # samples are (center, neighbor, cell shift a, b, c), with indices within each
    # system
    samples_all = torch.cat(samples, dim=0)
    pairs = samples_all[:, :2] + structure_offsets[structure_pairs].unsqueeze(1)
    cell_shifts = samples_all[:, 2:]

    batch_dict = {
        "positions": positions,
        "cells": cells,
        "species": species,
        "n_atoms": n_atoms,
        "cell_shifts": cell_shifts,
        "centers": centers,
        "center_indices": pairs[:, 0],
        "neighbor_indices": pairs[:, 1],
        "structure_centers": structure_centers,
        "structure_pairs": structure_pairs,
        "structure_offsets": structure_offsets,
    }
    return batch_dict
