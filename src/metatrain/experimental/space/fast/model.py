from typing import Dict, List, Optional

import torch

from ..modules.adaptive_cutoff import get_adaptive_cutoffs
from ..modules.cutoff_function import cutoff_func
from ..modules.precomputations import get_cartesian_vectors
from ..modules.tensor_product import (
    couple_features_all,
    tensor_product,
    uncouple_features_all,
)
from .message import Density, EdgeIndex, EquivariantMessage, GroupSpec
from .radial import RadialTable, build_radial_table


class FastSPACE(torch.nn.Module):
    """Inference-only replacement for the SPACE ``BaseModel``.

    The radial MLPs are replaced by a bicubic table in (x, s), where x is the scaled
    distance and s the cutoff function value, which are their only two inputs. Message
    passing uses fused Triton kernels over center-sorted edges.
    """

    def __init__(
        self, base_model, n_u: int = 512, n_s: int = 32, compile: bool = False
    ) -> None:
        super().__init__()
        self.base = base_model
        self.node_update = _node_update
        if compile:
            self.node_update = torch.compile(_node_update, dynamic=False)
        dtype = next(base_model.parameters()).dtype
        k_max_l = base_model.k_max_l
        l_max = base_model.l_max
        table = build_radial_table(base_model, n_u, n_s).to(dtype)
        self.radial_tables = [
            t.contiguous() for t in torch.split(table, sum(k_max_l), dim=-1)
        ]
        self.radial_offsets = [sum(k_max_l[:l]) for l in range(l_max + 1)]  # noqa: E741

        self.groups = []
        for g in range(l_max + 1):
            lower = k_max_l[g + 1] if g < l_max else 0
            padded_l = base_model.padded_l_list[g]
            self.groups.append(
                GroupSpec(
                    d=padded_l + 1,
                    L=g + 1,
                    K=k_max_l[g] - lower,
                    r_offsets=[self.radial_offsets[l] + lower for l in range(g + 1)],  # noqa: E741
                    padded_l=padded_l,
                )
            )
        self.B_keys = sorted(set(base_model.padded_l_list))

    def _apply(self, fn, recurse=True):
        self.radial_tables = [fn(t) for t in self.radial_tables]
        return super()._apply(fn, recurse)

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
            keep = torch.nonzero(r <= pair_cutoffs).squeeze(1)
        else:
            pair_cutoffs = pc.r_cut * torch.ones_like(r)
            keep = torch.arange(len(r), device=r.device)
        keep = keep[torch.argsort(centers[keep], stable=True)]
        centers = centers[keep]
        neighbors = neighbors[keep]
        vectors = vectors[keep]
        r = r[keep]
        pair_cutoffs = pair_cutoffs[keep]

        sh = pc.spherical_harmonics(vectors) * (4.0 * torch.pi) ** 0.5
        species = batch["species"]
        x = r / (
            0.1
            + torch.exp(pc.lengthscales[species[centers]])
            + torch.exp(pc.lengthscales[species[neighbors]])
        )
        s = cutoff_func(r, pair_cutoffs, pc.cutoff_width)
        index = EdgeIndex(centers, neighbors, len(batch["positions"]))
        return index, sh, x, s

    def angular_factors(self, sh: torch.Tensor) -> List[torch.Tensor]:
        """B[padded_l][e, l, ab] = sum_m U[ab, (l, m)] Y_lm(e): the compact-basis
        image of each order l of the spherical harmonics."""
        bm = self.base
        factors = []
        for padded_l in self.B_keys:
            U = bm.U_dict[padded_l]
            blocks = [
                sh[:, l * l : (l + 1) ** 2] @ U[:, l * l : (l + 1) ** 2].T
                for l in range(min(padded_l, bm.l_max) + 1)  # noqa: E741
            ]
            factors.append(torch.stack(blocks, dim=1))
        return factors

    def forward(
        self, batch: Dict[str, torch.Tensor], outputs_to_take_gradients_of: List[str]
    ) -> Dict[str, Dict[int, torch.Tensor]]:
        bm = self.base
        device, dtype = batch["positions"].device, batch["positions"].dtype
        U_dict = bm.U_dict = {
            k: U.to(device=device, dtype=dtype) for k, U in bm.U_dict.items()
        }
        index, sh, x, s = self.precompute(batch)
        sh = sh * bm.initial_scaling

        # first, invariant, message passing layer
        mp = bm.invariant_message_passer
        R = RadialTable.apply(x, s, self.radial_tables[0])
        element_embedding = bm.center_embedder(
            bm.species_to_species_index[batch["species"]]
        ).unsqueeze(1)
        center_embedding = mp.rmsnorm(element_embedding).squeeze(1)
        neighbors = index.neighbors.long()
        features = []
        for l, linear in enumerate(mp.linear_in):  # noqa: E741
            a = self.radial_offsets[l]
            Q = R[:, a : a + bm.k_max_l[l]] * linear(center_embedding)[neighbors]
            density = Density.apply(index, sh[:, l * l : (l + 1) ** 2], Q)
            features.append(_linear(mp.linear_out[l], density * mp.message_scaling))
        features[0] = features[0] + element_embedding

        features = uncouple_features_all(
            features, bm.k_max_l, U_dict, bm.l_max, bm.padded_l_list
        )
        passers = list(bm.equivariant_message_passers)
        next_passers = passers + [None]
        features, h = self.node_update(
            bm.cg_iterator, features, None, None, next_passers[0]
        )

        B = self.angular_factors(sh)
        for layer, (mp, cg) in enumerate(
            zip(passers, bm.generalized_cg_iterators), start=1
        ):
            R = RadialTable.apply(x, s, self.radial_tables[layer])
            pooled = EquivariantMessage.apply(
                self.groups,
                index,
                float(mp.message_scaling),
                R,
                self.B_keys,
                *B,
                *h,
            )
            features, h = self.node_update(
                cg, features, mp, list(pooled), next_passers[layer]
            )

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
            return_dict[name] = {
                int(l): layer(llf[name][int(l)])  # noqa: E741
                for l, layer in layers.items()  # noqa: E741
            }
        for name, f in llf.items():
            return_dict[f"{name}__llf"] = {l: t for l, t in enumerate(f)}  # noqa: E741
        return return_dict


def _linear(layer, x: torch.Tensor) -> torch.Tensor:
    """``Linear`` as a single GEMM over all leading dimensions."""
    weight = layer.linear_layer.weight
    n_rows = x.numel() // x.shape[-1] if x.shape[-1] > 0 else 0
    out = x.reshape(n_rows, x.shape[-1]) @ weight.T
    return out.reshape(x.shape[:-1] + (weight.shape[0],)) * layer.n_feat_in ** (-0.5)


def _linear_list(linear_list, features: List[torch.Tensor]) -> List[torch.Tensor]:
    return [_linear(lin, f) for lin, f in zip(linear_list.linears, features, strict=True)]


def _cg_iteration(iteration, features: List[torch.Tensor]) -> List[torch.Tensor]:
    h = _linear_list(iteration.linear_in, iteration.rmsnorm(features))
    h = _linear_list(iteration.linear_out, tensor_product(h, h))
    return [f + o for f, o in zip(features, h, strict=True)]


def _node_update(cg, features, mp, pooled: Optional[List[torch.Tensor]], next_mp):
    """Per-atom part of a layer: residual message update, the CG iterations, and the
    normalized, linearly transformed input of the next message-passing layer."""
    if pooled is not None:
        out = _linear_list(mp.linear_out, pooled)
        features = [fi + fo for fi, fo in zip(features, out, strict=True)]
    for iteration in cg.cg_iterations:
        features = _cg_iteration(iteration, features)
    h = None
    if next_mp is not None:
        h = _linear_list(next_mp.linear_in, next_mp.rmsnorm(features))
    return features, h


def make_fast(model, n_u: int = 512, n_s: int = 32, compile: bool = False):
    """Switch a trained SPACE model to the fast inference path, in place.

    The parameters are frozen: only gradients with respect to positions (and cell)
    are needed for forces and stresses.
    """
    model.requires_grad_(False)
    model.module = FastSPACE(model.module.module, n_u, n_s, compile)
    return model
