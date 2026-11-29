import math
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..modules.adaptive_cutoff import (
    DEFAULT_MIN_PROBE_CUTOFF,
    get_gaussian_cutoff_weights,
)
from ..modules.tensor_product import (
    couple_features_all,
    uncouple_features_all,
)
from .edges import EdgeFeatures, spherical_harmonics_scale
from .node import CGIteration, fold_cg_weights
from .message import Density, EdgeIndex, EquivariantMessage, GroupSpec, RadialTables
from .radial import build_radial_table, build_radial_table_1d, z_ranges


class FastSPACE(torch.nn.Module):
    """Inference-only replacement for the SPACE ``BaseModel``.

    The radial MLPs, whose input is phi_l(x) s with x the scaled distance and s the
    cutoff function value, are replaced by tables: a 1D cubic table in z = phi_l(x) s for
    the orders l with a single basis function, and a bicubic table in (x, s) for the
    others. Message passing uses fused Triton kernels over center-sorted edges.
    """

    def __init__(
        self,
        base_model,
        n_u: int = 512,
        n_s: int = 32,
        compile: bool = False,
        cuda_graphs: bool = False,
        n_z: int = 4096,
    ) -> None:
        super().__init__()
        self.base = base_model
        self.cuda_graphs = cuda_graphs
        self.graphs: Dict[Tuple[int, int], Tuple[Any, List[Tuple[str, int]]]] = {}
        self.message_update = _message_update
        self.message_input = _message_input
        self.pair_geometry = _pair_geometry
        self.edge_features = _edge_features
        if compile:
            self.message_update = torch.compile(_message_update, dynamic=False)
            self.message_input = torch.compile(_message_input, dynamic=False)
            self.pair_geometry = torch.compile(_pair_geometry, dynamic=True)
            self.edge_features = torch.compile(_edge_features, dynamic=True)
        dtype = next(base_model.parameters()).dtype
        k_max_l = base_model.k_max_l
        l_max = base_model.l_max
        if l_max > 3:
            raise ValueError(
                f"the fast SPACE kernels support l_max <= 3, this model has {l_max}"
            )
        n_max_l = base_model.precomputer.n_max_l
        one_d = [n == 1 for n in n_max_l]
        # column of the channels of order l in the table it reads, within a layer
        self.radial_offsets = [
            sum(k for k, o in zip(k_max_l[:l], one_d[:l]) if o == one_d[l])
            for l in range(l_max + 1)  # noqa: E741
        ]
        ranges = z_ranges(base_model)
        self.z_min = [lo for lo, _ in ranges]
        self.z_inv_span = [1.0 / (hi - lo) if hi > lo else 0.0 for lo, hi in ranges]
        self.phi_columns = [sum(n_max_l[:l]) for l in range(l_max + 1)]  # noqa: E741

        # channel-major storage: the kernels read each node as one vector per channel
        table_2d = build_radial_table(base_model, n_u, n_s).to(dtype)
        layers_2d = torch.split(table_2d, sum(k_max_l), dim=-1)
        columns_2d = torch.cat([
            torch.arange(sum(k_max_l[:l]), sum(k_max_l[: l + 1]))
            for l in range(l_max + 1)  # noqa: E741
            if not one_d[l]
        ] + [torch.zeros(0, dtype=torch.long)])
        if any(one_d):
            table_1d = build_radial_table_1d(base_model, n_z).to(dtype)
            layers_1d = torch.split(
                table_1d, sum(k for k, o in zip(k_max_l, one_d) if o), dim=-1
            )
        else:
            layers_1d = [table_2d.new_zeros(2, 2, 1)] * len(layers_2d)
        one_d_mask = sum(1 << l for l, o in enumerate(one_d) if o)  # noqa: E741
        self.radial_tables = [
            RadialTables(
                _channel_major(t2[..., columns_2d.to(t2.device)] if len(columns_2d) else t2[..., :1]),
                _channel_major(t1),
                one_d_mask,
            )
            for t2, t1 in zip(layers_2d, layers_1d)
        ]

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
        # per CG iterator (invariant layer first), iteration and group
        self.cg_weights = [
            [
                [
                    fold_cg_weights(iteration, g, group.d) if group.K > 0 else None
                    for g, group in enumerate(self.groups)
                ]
                for iteration in cg.cg_iterations
            ]
            for cg in [base_model.cg_iterator, *base_model.generalized_cg_iterators]
        ]
        # the CG iterations of the smaller groups run on a side stream, concurrently
        # with those of the largest one
        sizes = [g.d * g.d * g.K for g in self.groups]
        self.main_group = sizes.index(max(sizes))
        self.side_stream: Optional[torch.cuda.Stream] = None
        harmonics = base_model.precomputer.spherical_harmonics
        self.sh_scale = (
            spherical_harmonics_scale(harmonics)
            if hasattr(harmonics, "F")
            else torch.ones((base_model.l_max + 1) ** 2, dtype=torch.float64)
        ).to(dtype)
        positions = base_model.precomputer.spliner.spline_positions
        self.spline_step = float(positions[1] - positions[0])
        self.edge_radial = (
            torch.tensor(self.phi_columns, dtype=torch.int32),
            torch.tensor(self.z_min, dtype=dtype),
            torch.tensor(self.z_inv_span, dtype=dtype),
        )
        self.message_scalings = [
            float(mp.message_scaling) for mp in base_model.equivariant_message_passers
        ]

    def _apply(self, fn, recurse=True):
        self.sh_scale = fn(self.sh_scale)
        self.edge_radial = (
            self.edge_radial[0].to(fn(self.edge_radial[1]).device),
            fn(self.edge_radial[1]),
            fn(self.edge_radial[2]),
        )
        self.cg_weights = [
            [
                [None if w is None else (fn(w[0]), fn(w[1]), w[2]) for w in groups]
                for groups in block
            ]
            for block in self.cg_weights
        ]
        for tables in self.radial_tables:
            tables.table_2d = fn(tables.table_2d)
            tables.table_1d = fn(tables.table_1d)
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
        sh, coords = self.edge_features(
            pc.spherical_harmonics,
            pc.spliner,
            vectors[keep],
            r[keep],
            pair_cutoffs[keep],
            pc.lengthscales[species[centers]],
            pc.lengthscales[species[neighbors]],
            pc.cutoff_width,
            self.phi_columns,
            self.z_min,
            self.z_inv_span,
        )
        index = EdgeIndex(centers, neighbors, len(batch["positions"]))
        return index, sh, coords

    def forward(
        self, batch: Dict[str, torch.Tensor], outputs_to_take_gradients_of: List[str]
    ) -> Dict[str, Dict[int, torch.Tensor]]:
        bm = self.base
        device, dtype = batch["positions"].device, batch["positions"].dtype
        U_dict = bm.U_dict = {
            k: U.to(device=device, dtype=dtype) for k, U in bm.U_dict.items()
        }
        if self.cuda_graphs:
            return self._graphed_outputs(batch)
        index, sh, coords = self.precompute(batch)
        return self._outputs(batch["species"], index, sh, coords)

    def _graphed_outputs(self, batch: Dict[str, torch.Tensor]):
        """``forward`` replayed from a CUDA graph, without synchronizing with the
        device: the candidate pairs are padded to a size bucket, and the edges are all
        the candidate pairs, sorted with the rejected and padding ones after the
        segments of all atoms, where the kernels never read them."""
        species = batch["species"]
        n_atoms, n_pairs = len(species), len(batch["center_indices"])
        pairs = 64 * math.ceil(2 ** (math.ceil(16 * math.log2(n_pairs + 1)) / 16) / 64)
        pad = pairs - n_pairs

        def padded(name: str, fill: int):
            t = batch[name]
            return torch.cat([t, t.new_full((pad,) + t.shape[1:], fill)])

        args = (
            batch["positions"],
            batch["cells"],
            padded("cell_shifts", 0),
            padded("center_indices", n_atoms),
            padded("neighbor_indices", 0),
            padded("structure_pairs", 0),
            species,
        )
        key = (n_atoms, pairs, len(batch["cells"]))
        if key not in self.graphs:
            output_keys: List[Tuple[str, int]] = []

            def flat_outputs(positions, cells, shifts, centers, neighbors, structures, species):
                index, sh, coords = self._all_pairs_edges(
                    positions, cells, shifts, centers, neighbors, structures, species
                )
                outputs = self._outputs(species, index, sh, coords)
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

    def _all_pairs_edges(self, positions, cells, shifts, centers, neighbors, structures, species):
        """Edge index, spherical harmonics and radial coordinates with one edge per
        candidate pair; pairs with center ``len(species)`` are padding."""
        pc = self.base.precomputer
        n_atoms = len(species)
        valid = centers < n_atoms
        centers = centers.clamp(max=n_atoms - 1)
        vectors, r, pair_cutoffs = self.pair_geometry(
            positions, cells, shifts, centers, neighbors, structures, n_atoms,
            pc.num_neighbors_adaptive, pc.r_cut, pc.cutoff_width, valid,
        )
        keys = torch.where(valid & (r <= pair_cutoffs), centers, n_atoms)
        order = torch.argsort(keys, stable=True)
        index = EdgeIndex(keys[order], neighbors[order], n_atoms)
        spliner = pc.spliner
        sh, coords = EdgeFeatures.apply(
            vectors,
            pair_cutoffs,
            order,
            index.centers.clamp(max=n_atoms - 1),
            index.neighbors,
            index.segments,
            species,
            pc.lengthscales,
            (spliner.spline_values, spliner.spline_derivatives, self.spline_step),
            self.edge_radial,
            self.sh_scale,
            self.base.l_max,
            pc.cutoff_width,
        )
        return index, sh, coords

    def _outputs(self, species, index: EdgeIndex, sh, coords):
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
        tables = self.radial_tables[0]
        for l, linear in enumerate(mp.linear_in):  # noqa: E741
            a = self.radial_offsets[l]
            Y = sh[:, l * l : (l + 1) ** 2]
            W = linear(center_embedding)
            if (tables.one_d >> l) & 1:
                density = Density.apply(index, tables.table_1d, a, Y, coords[:, 2 + l], None, W)
            else:
                x, s = coords[:, 0], coords[:, 1]
                density = Density.apply(index, tables.table_2d, a, Y, x, s, W)
            features.append(_linear(mp.linear_out[l], density * mp.message_scaling))
        features[0] = features[0] + element_embedding

        features = uncouple_features_all(
            features, bm.k_max_l, U_dict, bm.l_max, bm.padded_l_list
        )
        passers = list(bm.equivariant_message_passers)
        next_passers = passers + [None]
        features, h = self._node_update(0, features, None, None, next_passers[0])

        Us = [U_dict[g.padded_l].contiguous() for g in self.groups]
        for layer, mp in enumerate(passers, start=1):
            pooled = EquivariantMessage.apply(
                self.groups,
                index,
                self.message_scalings[layer - 1],
                self.radial_tables[layer],
                Us,
                coords,
                sh,
                *h,
            )
            features, h = self._node_update(
                layer, features, mp, list(pooled), next_passers[layer]
            )

        features = couple_features_all(features, U_dict, bm.l_max, bm.padded_l_list)
        return self._heads(features)

    def _node_update(
        self, block: int, features, mp, pooled: Optional[List[torch.Tensor]], next_mp
    ):
        """Per-atom part of a layer: residual message update, the CG iterations of
        iterator ``block``, and the normalized, linearly transformed input of the next
        message-passing layer."""
        if pooled is not None:
            features = self.message_update(mp, features, pooled)
        features = list(features)
        main = self.main_group
        if features[main].is_cuda:
            if self.side_stream is None:
                self.side_stream = torch.cuda.Stream(features[main].device)
            current = torch.cuda.current_stream()
            self.side_stream.wait_stream(current)
            with torch.cuda.stream(self.side_stream):
                for g in range(len(features)):
                    if g != main:
                        features[g] = self._cg_chain(block, g, features[g])
            features[main] = self._cg_chain(block, main, features[main])
            current.wait_stream(self.side_stream)
            for g in range(len(features)):
                if g != main:
                    features[g].record_stream(current)
        else:
            for g in range(len(features)):
                features[g] = self._cg_chain(block, g, features[g])
        h = None if next_mp is None else self.message_input(next_mp, features)
        return features, h

    def _cg_chain(self, block: int, group: int, X):
        for weights in self.cg_weights[block]:
            if weights[group] is not None:
                X = CGIteration.apply(X, *weights[group])
        return X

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
    valid: Optional[torch.Tensor] = None,
):
    """Pair vectors, distances, and (adaptive) pair cutoffs, as in ``Precomputer``.

    Pairs where ``valid`` is false are padding: their vector is a unit vector, and
    they do not count in the adaptive cutoff."""
    cell = cells[structure_pairs]
    shifts = cell_shifts.to(cells.dtype)
    vectors = (
        positions[neighbors]
        - positions[centers]
        + shifts[:, 0:1] * cell[:, 0]
        + shifts[:, 1:2] * cell[:, 1]
        + shifts[:, 2:3] * cell[:, 2]
    )
    if valid is not None:
        unit = torch.zeros_like(vectors)
        unit[:, 0] = 1.0
        vectors = torch.where(valid.unsqueeze(1), vectors, unit)
    r = torch.sqrt((vectors**2).sum(dim=-1))
    if num_neighbors_adaptive is None:
        return vectors, r, r_cut * torch.ones_like(r)

    step = width / 4.0
    probe_cutoffs = torch.arange(
        DEFAULT_MIN_PROBE_CUTOFF, r_cut, step, device=r.device, dtype=r.dtype
    )
    n_probes = len(probe_cutoffs)
    # The cutoff function of probe c is 1 for c >= r + width and 0 for c <= r, so
    # only the four probes after the first one above r are evaluated; the probes
    # from the fifth on count 1, through a cumulative sum over probes.
    first = torch.clamp(
        torch.floor((r - DEFAULT_MIN_PROBE_CUTOFF) / step).long() + 1, min=0
    )
    band = first.unsqueeze(1) + torch.arange(4, device=r.device)
    weights = _cutoff(
        r.unsqueeze(1), probe_cutoffs[band.clamp(max=n_probes - 1)], width
    )
    in_range = band < n_probes
    if valid is not None:
        in_range = in_range & valid.unsqueeze(1)
    weights = torch.where(in_range, weights, 0.0)
    rows = centers.unsqueeze(1) * n_probes
    effective = torch.zeros(n_atoms * n_probes, device=r.device, dtype=r.dtype)
    effective.index_add_(
        0, (rows + band.clamp(max=n_probes - 1)).reshape(-1), weights.reshape(-1)
    )
    full = first + 4
    counted = full < n_probes
    if valid is not None:
        counted = counted & valid
    ones = torch.zeros(n_atoms * n_probes, device=r.device, dtype=r.dtype)
    ones.index_add_(
        0, centers * n_probes + full.clamp(max=n_probes - 1), counted.to(r.dtype)
    )
    effective_num_neighbors = effective.view(n_atoms, n_probes) + torch.cumsum(
        ones.view(n_atoms, n_probes), dim=1
    )
    cutoff_weights = get_gaussian_cutoff_weights(
        effective_num_neighbors, num_neighbors_adaptive
    )
    atomic_cutoffs = probe_cutoffs @ cutoff_weights.T
    pair_cutoffs = (atomic_cutoffs[centers] + atomic_cutoffs[neighbors]) / 2.0
    return vectors, r, pair_cutoffs


def _edge_features(
    spherical_harmonics,
    spliner,
    vectors,
    r,
    pair_cutoffs,
    lengthscale_c,
    lengthscale_n,
    width: float,
    phi_columns: List[int],
    z_min: List[float],
    z_inv_span: List[float],
):
    """Spherical harmonics and radial coordinates of the edges: the scaled distance x,
    the cutoff value s, and t_l = (phi_l(x) s - z_min_l) / (z_max_l - z_min_l) for
    each l, packed as [x, s, t_0, ..., t_lmax]."""
    sh = spherical_harmonics(vectors) * (4.0 * torch.pi) ** 0.5
    x = r / (0.1 + torch.exp(lengthscale_c) + torch.exp(lengthscale_n))
    s = _cutoff(r, pair_cutoffs, width)
    inside = x < 10.0
    phi = spliner.compute(torch.where(inside, x, 5.0))
    phi = torch.where(inside.unsqueeze(1), phi, 0.0) * s.unsqueeze(1)
    t = [(phi[:, col] - lo) * inv for col, lo, inv in zip(phi_columns, z_min, z_inv_span)]
    return sh, torch.stack([x, s] + t, dim=1)


def _channel_major(table: torch.Tensor) -> torch.Tensor:
    """The same table, stored with the channel dimension (last) outer to the value
    dimension (second to last)."""
    return table.transpose(-2, -1).contiguous().transpose(-2, -1)


def _linear(layer, x: torch.Tensor) -> torch.Tensor:
    """``Linear`` as a single GEMM over all leading dimensions."""
    weight = layer.linear_layer.weight
    n_rows = x.numel() // x.shape[-1] if x.shape[-1] > 0 else 0
    out = x.reshape(n_rows, x.shape[-1]) @ weight.T
    return out.reshape(x.shape[:-1] + (weight.shape[0],)) * layer.n_feat_in ** (-0.5)


def _linear_list(linear_list, features: List[torch.Tensor]) -> List[torch.Tensor]:
    return [_linear(lin, f) for lin, f in zip(linear_list.linears, features, strict=True)]


def _message_update(mp, features: List[torch.Tensor], pooled: List[torch.Tensor]):
    out = _linear_list(mp.linear_out, pooled)
    return [fi + fo for fi, fo in zip(features, out, strict=True)]


def _message_input(mp, features: List[torch.Tensor]) -> List[torch.Tensor]:
    return _linear_list(mp.linear_in, mp.rmsnorm(features))


def make_fast(
    model,
    n_u: int = 512,
    n_s: int = 32,
    compile: bool = False,
    cuda_graphs: bool = False,
    n_z: int = 4096,
):
    """Switch a trained SPACE model to the fast inference path, in place.

    The parameters are frozen: only gradients with respect to positions (and cell)
    are needed for forces and stresses.
    """
    model.requires_grad_(False)
    model.module = FastSPACE(model.module.module, n_u, n_s, compile, cuda_graphs, n_z)
    return model
