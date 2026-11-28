from typing import Dict, List

import torch

from ..modules.adaptive_cutoff import get_adaptive_cutoffs
from ..modules.cutoff_function import cutoff_func
from ..modules.precomputations import get_cartesian_vectors
from ..modules.tensor_product import (
    couple_features_all,
    tensor_product,
    uncouple_features_all,
)
from .radial import RadialTable, build_radial_table


class FastSPACE(torch.nn.Module):
    """Inference-only replacement for the SPACE ``BaseModel``.

    The radial MLPs are replaced by a bicubic table in (x, s), where x is the scaled
    distance and s the cutoff function value, which are their only two inputs.
    """

    def __init__(self, base_model, n_u: int = 512, n_s: int = 32) -> None:
        super().__init__()
        self.base = base_model
        dtype = next(base_model.parameters()).dtype
        self.register_buffer(
            "radial_table", build_radial_table(base_model, n_u, n_s).to(dtype)
        )
        # channel slices of the table, per message-passing layer and l
        k_max_l = base_model.k_max_l
        width = sum(k_max_l)
        self.radial_slices = [
            [
                (layer * width + sum(k_max_l[:l]), layer * width + sum(k_max_l[: l + 1]))
                for l in range(len(k_max_l))  # noqa: E741
            ]
            for layer in range(base_model.num_gnn_layers)
        ]

    def precompute(self, batch: Dict[str, torch.Tensor]):
        pc = self.base.precomputer
        centers = batch["center_indices"]
        neighbors = batch["neighbor_indices"]
        vectors = get_cartesian_vectors(
            batch["positions"],
            batch["cells"],
            batch["cell_shifts"],
            centers,
            neighbors,
            batch["structure_pairs"],
        )
        r = torch.sqrt((vectors**2).sum(dim=-1))
        if pc.num_neighbors_adaptive is not None:
            atomic_cutoffs = get_adaptive_cutoffs(
                centers,
                r,
                pc.num_neighbors_adaptive,
                len(batch["positions"]),
                pc.r_cut,
                cutoff_width=pc.cutoff_width,
            )
            pair_cutoffs = (atomic_cutoffs[centers] + atomic_cutoffs[neighbors]) / 2.0
            mask = r <= pair_cutoffs
            pair_cutoffs = pair_cutoffs[mask]
            centers = centers[mask]
            neighbors = neighbors[mask]
            vectors = vectors[mask]
            r = r[mask]
        else:
            pair_cutoffs = pc.r_cut * torch.ones_like(r)

        sh = pc.spherical_harmonics(vectors) * (4.0 * torch.pi) ** 0.5
        sh = list(torch.split(sh, pc.spherical_harmonics_split_list, dim=1))

        species = batch["species"]
        x = r / (
            0.1
            + torch.exp(pc.lengthscales[species[centers]])
            + torch.exp(pc.lengthscales[species[neighbors]])
        )
        s = cutoff_func(r, pair_cutoffs, pc.cutoff_width)
        radial = RadialTable.apply(x, s, self.radial_table)
        return centers, neighbors, sh, radial

    def radial(self, radial: torch.Tensor, layer: int) -> List[torch.Tensor]:
        return [radial[:, a:b] for a, b in self.radial_slices[layer]]

    def forward(
        self, batch: Dict[str, torch.Tensor], outputs_to_take_gradients_of: List[str]
    ) -> Dict[str, Dict[int, torch.Tensor]]:
        bm = self.base
        U_dict = bm.U_dict = {
            k: U.to(device=batch["positions"].device, dtype=batch["positions"].dtype)
            for k, U in bm.U_dict.items()
        }
        n_atoms = batch["positions"].size(0)
        centers, neighbors, sh, radial = self.precompute(batch)
        sh = [y * bm.initial_scaling for y in sh]

        # first, invariant, message passing layer
        mp = bm.invariant_message_passer
        element_embedding = bm.center_embedder(
            bm.species_to_species_index[batch["species"]]
        ).unsqueeze(1)
        center_embedding = mp.rmsnorm(element_embedding)
        features = []
        for l, (linear, R) in enumerate(zip(mp.linear_in, self.radial(radial, 0))):  # noqa: E741
            density = torch.zeros(
                (n_atoms, sh[l].shape[1], R.shape[1]), device=R.device, dtype=R.dtype
            )
            density.index_add_(
                0,
                centers,
                sh[l].unsqueeze(2) * R.unsqueeze(1) * linear(center_embedding)[neighbors],
            )
            features.append(mp.linear_out[l](density * mp.message_scaling))
        features[0] = features[0] + element_embedding

        features = uncouple_features_all(
            features, bm.k_max_l, U_dict, bm.l_max, bm.padded_l_list
        )
        features = bm.cg_iterator(features, U_dict)

        for layer, (mp, cg) in enumerate(
            zip(bm.equivariant_message_passers, bm.generalized_cg_iterators), start=1
        ):
            features_in = features
            h = mp.linear_in(mp.rmsnorm(features), U_dict)
            R = self.radial(radial, layer)
            expansion = [sh[l].unsqueeze(2) * R[l].unsqueeze(1) for l in range(bm.l_max + 1)]  # noqa: E741
            expansion = uncouple_features_all(
                expansion, bm.k_max_l, U_dict, bm.l_max, mp.padded_l_list
            )
            messages = tensor_product(expansion, [f[neighbors] for f in h])
            pooled = []
            for m in messages:
                p = torch.zeros((n_atoms,) + m.shape[1:], device=m.device, dtype=m.dtype)
                p.index_add_(0, centers, m)
                pooled.append(p * mp.message_scaling)
            out = mp.linear_out(pooled, U_dict)
            features = [fi + fo for fi, fo in zip(features_in, out, strict=True)]
            features = cg(features, U_dict)

        features = couple_features_all(features, U_dict, bm.l_max, bm.padded_l_list)
        return self._heads(features)

    def _heads(self, features: List[torch.Tensor]) -> Dict[str, Dict[int, torch.Tensor]]:
        bm = self.base
        return_dict: Dict[str, Dict[int, torch.Tensor]] = {
            "feature": {l: t for l, t in enumerate(features)}  # noqa: E741
        }
        llf: Dict[str, List[torch.Tensor]] = {}
        for name, head in bm.heads.items():
            f = list(features)
            f[0] = head(f[0])
            llf[name] = f
        for name, layers in bm.last_layers.items():
            return_dict[name] = {int(l): layer(llf[name][int(l)]) for l, layer in layers.items()}  # noqa: E741
        for name, f in llf.items():
            return_dict[f"{name}__llf"] = {l: t for l, t in enumerate(f)}  # noqa: E741
        return return_dict


def make_fast(model, n_u: int = 512, n_s: int = 32):
    """Switch a trained SPACE model to the fast inference path, in place."""
    model.module = FastSPACE(model.module.module, n_u, n_s)
    return model
