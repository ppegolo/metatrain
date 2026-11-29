import math
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..modules.adaptive_cutoff import (
    DEFAULT_MIN_PROBE_CUTOFF,
    get_gaussian_cutoff_weights,
)
from ..modules.precomputations import get_cartesian_vectors
from ..modules.tensor_product import (
    couple_features_all,
    tensor_product,
    uncouple_features_all,
)
from .message import Density, EdgeIndex, EquivariantMessage, GroupSpec
from .radial import build_radial_table


class FastSPACE(torch.nn.Module):
    """Inference-only replacement for the SPACE ``BaseModel``.

    The radial MLPs are replaced by a bicubic table in (x, s), where x is the scaled
    distance and s the cutoff function value, which are their only two inputs. Message
    passing uses fused Triton kernels over center-sorted edges.
    """

    def __init__(
        self,
        base_model,
        n_u: int = 512,
        n_s: int = 32,
        compile: bool = False,
        cuda_graphs: bool = False,
    ) -> None:
        super().__init__()
        self.base = base_model
        self.cuda_graphs = cuda_graphs
        self.graphs: Dict[Tuple[int, int], Tuple[Any, List[Tuple[str, int]]]] = {}
        self.node_update = _node_update
        self.pair_geometry = _pair_geometry
        self.edge_features = _edge_features
        if compile:
            self.node_update = torch.compile(_node_update, dynamic=False)
            self.pair_geometry = torch.compile(_pair_geometry, dynamic=True)
            self.edge_features = torch.compile(_edge_features, dynamic=True)
        dtype = next(base_model.parameters()).dtype
        k_max_l = base_model.k_max_l
        l_max = base_model.l_max
        if l_max > 3:
            raise ValueError(
                f"the fast SPACE kernels support l_max <= 3, this model has {l_max}"
            )
        table = build_radial_table(base_model, n_u, n_s).to(dtype)
        # channel-major storage: the kernels read each node as one vector per channel
        self.radial_tables = [
            t.transpose(2, 3).contiguous().transpose(2, 3)
            for t in torch.split(table, sum(k_max_l), dim=-1)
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
        self.message_scalings = [
            float(mp.message_scaling) for mp in base_model.equivariant_message_passers
        ]

    def _apply(self, fn, recurse=True):
        self.radial_tables = [fn(t) for t in self.radial_tables]
        return super()._apply(fn, recurse)

    def precompute(self, batch: Dict[str, torch.Tensor]):
        pc = self.base.precomputer
        centers = batch["center_indices"]
        neighbors = batch["neighbor_indices"]
        vectors, r, pair_cutoffs = self.pair_geometry(
            batch["positions"],
            batch["cells"],
            batch["cell_shifts"],
            centers,
            neighbors,
            batch["structure_pairs"],
            len(batch["positions"]),
            pc.num_neighbors_adaptive,
            pc.r_cut,
            pc.cutoff_width,
        )
        keep = torch.nonzero(r <= pair_cutoffs).squeeze(1)
        keep = keep[torch.argsort(centers[keep], stable=True)]
        centers = centers[keep]
        neighbors = neighbors[keep]

        species = batch["species"]
        sh, x, s = self.edge_features(
            pc.spherical_harmonics,
            vectors[keep],
            r[keep],
            pair_cutoffs[keep],
            pc.lengthscales[species[centers]],
            pc.lengthscales[species[neighbors]],
            pc.cutoff_width,
        )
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
        if self.cuda_graphs:
            return self._graphed_outputs(batch["species"], index, sh, x, s)
        return self._outputs(batch["species"], index, sh, x, s)

    def _graphed_outputs(self, species, index: EdgeIndex, sh, x, s):
        """``_outputs`` replayed from a CUDA graph, with the edges padded to a size
        bucket. Padding edges have x = s = 0, where the radial table vanishes, and lie
        after the last atom's segment."""
        n_atoms, n_edges = len(species), len(x)
        padded = 64 * math.ceil(2 ** (math.ceil(16 * math.log2(n_edges)) / 16) / 64)
        pad = padded - n_edges
        args = (
            torch.cat([x, x.new_zeros(pad)]),
            torch.cat([s, s.new_zeros(pad)]),
            torch.cat([sh, sh.new_zeros(pad, sh.shape[1])]),
            torch.cat([index.centers, index.centers.new_zeros(pad)]),
            torch.cat([index.neighbors, index.neighbors.new_zeros(pad)]),
            index.segments,
            species,
        )
        key = (n_atoms, padded)
        if key not in self.graphs:
            output_keys: List[Tuple[str, int]] = []

            def flat_outputs(x, s, sh, centers, neighbors, segments, species):
                edges = EdgeIndex.from_segments(centers, neighbors, segments, n_atoms)
                outputs = self._outputs(species, edges, sh, x, s)
                output_keys[:] = [(n, l) for n, d in outputs.items() for l in d]  # noqa: E741
                return tuple(outputs[n][l] for n, l in output_keys)  # noqa: E741

            samples = tuple(
                a.detach().requires_grad_(a.requires_grad) for a in args
            )
            graphed = torch.cuda.make_graphed_callables(
                flat_outputs, samples, allow_unused_input=True
            )
            self.graphs[key] = (graphed, output_keys)

        graphed, output_keys = self.graphs[key]
        result: Dict[str, Dict[int, torch.Tensor]] = {}
        for (name, l), tensor in zip(output_keys, graphed(*args)):  # noqa: E741
            result.setdefault(name, {})[l] = tensor
        return result

    def _outputs(self, species, index: EdgeIndex, sh, x, s):
        bm = self.base
        U_dict = bm.U_dict
        sh = sh * bm.initial_scaling

        # first, invariant, message passing layer
        mp = bm.invariant_message_passer
        element_embedding = bm.center_embedder(
            bm.species_to_species_index[species]
        ).unsqueeze(1)
        center_embedding = mp.rmsnorm(element_embedding).squeeze(1)
        features = []
        for l, linear in enumerate(mp.linear_in):  # noqa: E741
            a = self.radial_offsets[l]
            Y = sh[:, l * l : (l + 1) ** 2]
            W = linear(center_embedding)
            density = Density.apply(index, self.radial_tables[0], a, Y, x, s, W)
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
            pooled = EquivariantMessage.apply(
                self.groups,
                index,
                self.message_scalings[layer - 1],
                self.radial_tables[layer],
                x,
                s,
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


def _cutoff(values, cutoff, width: float):
    """``cutoff_func`` without boolean-mask assignment, which ``torch.compile`` can
    fuse."""
    scaled = (values - (cutoff - width)) / width
    active = (scaled > 0.0) & (scaled < 1.0)
    safe = torch.where(active, scaled, 0.5)
    f = 0.5 * (1 + torch.tanh(1 / torch.tan(torch.pi * safe)))
    return torch.where(active, f, (scaled <= 0.0).to(values.dtype))


def _pair_geometry(
    positions,
    cells,
    cell_shifts,
    centers,
    neighbors,
    structure_pairs,
    n_atoms: int,
    num_neighbors_adaptive: Optional[float],
    r_cut: float,
    width: float,
):
    """Pair vectors, distances, and (adaptive) pair cutoffs, as in ``Precomputer``."""
    vectors = get_cartesian_vectors(
        positions, cells, cell_shifts, centers, neighbors, structure_pairs
    )
    r = torch.sqrt((vectors**2).sum(dim=-1))
    if num_neighbors_adaptive is None:
        return vectors, r, r_cut * torch.ones_like(r)

    probe_cutoffs = torch.arange(
        DEFAULT_MIN_PROBE_CUTOFF, r_cut, width / 4.0, device=r.device, dtype=r.dtype
    )
    weights = _cutoff(r.unsqueeze(0), probe_cutoffs.unsqueeze(1), width)
    effective_num_neighbors = torch.zeros(
        (len(probe_cutoffs), n_atoms), device=r.device, dtype=r.dtype
    ).index_add_(1, centers, weights)
    cutoff_weights = get_gaussian_cutoff_weights(
        effective_num_neighbors.T, num_neighbors_adaptive
    )
    atomic_cutoffs = probe_cutoffs @ cutoff_weights.T
    pair_cutoffs = (atomic_cutoffs[centers] + atomic_cutoffs[neighbors]) / 2.0
    return vectors, r, pair_cutoffs


def _edge_features(
    spherical_harmonics, vectors, r, pair_cutoffs, lengthscale_c, lengthscale_n, width
):
    """Spherical harmonics, scaled distances x and cutoff values s of the edges."""
    sh = spherical_harmonics(vectors) * (4.0 * torch.pi) ** 0.5
    x = r / (0.1 + torch.exp(lengthscale_c) + torch.exp(lengthscale_n))
    s = _cutoff(r, pair_cutoffs, width)
    return sh, x, s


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


def make_fast(
    model,
    n_u: int = 512,
    n_s: int = 32,
    compile: bool = False,
    cuda_graphs: bool = False,
):
    """Switch a trained SPACE model to the fast inference path, in place.

    The parameters are frozen: only gradients with respect to positions (and cell)
    are needed for forces and stresses.
    """
    model.requires_grad_(False)
    model.module = FastSPACE(model.module.module, n_u, n_s, compile, cuda_graphs)
    return model
