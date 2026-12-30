import math
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..modules.adaptive_cutoff import (
    DEFAULT_MIN_PROBE_CUTOFF,
    get_gaussian_cutoff_weights,
)
from ..modules.cg_iterator import GatedFeedForward
from ..modules.message_passing import EdgeGates
from ..modules.tensor_product import (
    split_up_features,
)
from .edge_gates import GateFactors, GateIndex, GateWeights
from .edges import EdgeFeatures, NeighborCounts, PairGeometry, spherical_harmonics_scale
from .feed_forward import FeedForward, FeedForwardWeights
from .message import (
    EdgeIndex,
    EquivariantMessage,
    GroupSpec,
    InvariantDensity,
    RadialTables,
)
from .node import (
    CGChain,
    ComponentTransform,
    NormLinear,
    ResidualLinear,
    component_matrix,
    fold_cg_weights,
    fold_message_weights,
)
from .radial import (
    build_pair_radial_table,
    build_radial_table,
    build_radial_table_1d,
    cubic_coefficients,
    factor_density_tables,
    radial_mlps,
    spline_intervals,
    table_x_max,
    z_ranges,
)


_PAIRS = ["center_indices", "neighbor_indices", "cell_shifts", "structure_pairs"]


class FastSPACE(torch.nn.Module):
    """Inference-only replacement for the SPACE ``BaseModel``.

    The radial MLPs, whose input is phi_l(x) s with x the scaled distance and s the
    cutoff function value, are replaced by tables: a 1D cubic table in z = phi_l(x) s
    for the orders l with a single basis function, and a bicubic table in (x, s) for
    the others. Message passing uses fused Triton kernels over center-sorted edges.
    """

    def __init__(
        self,
        base_model,
        n_u: Optional[int] = None,
        n_s: int = 32,
        compile: bool = False,
        cuda_graphs: bool = False,
        n_z: int = 4096,
        n_r: int = 1024,
        atomic_types: Optional[List[int]] = None,
        max_pair_table_gb: float = 2.0,
        reduced_precision: bool = True,
    ) -> None:
        super().__init__()
        self.base = base_model
        self.reduced_precision = reduced_precision
        self.cuda_graphs = cuda_graphs
        self.graphs: Dict[Tuple[int, ...], Tuple[Any, List[Tuple[str, int]]]] = {}
        self.pair_geometry = _pair_geometry
        self.edge_features = _edge_features
        if compile:
            self.edge_features = torch.compile(_edge_features, dynamic=True)
        dtype = next(base_model.parameters()).dtype
        k_max_l = base_model.k_max_l
        l_max = base_model.l_max
        if l_max > 4:
            raise ValueError(
                f"the fast SPACE kernels support l_max <= 4, this model has {l_max}"
            )
        n_max_l = base_model.precomputer.n_max_l
        ranges = z_ranges(base_model)
        self.z_min = [lo for lo, _ in ranges]
        self.z_inv_span = [1.0 / (hi - lo) if hi > lo else 0.0 for lo, hi in ranges]
        self.phi_columns = [sum(n_max_l[:l]) for l in range(l_max + 1)]  # noqa: E741

        # with a fixed cutoff, x and s are functions of r for each pair of atomic types:
        # the radial functions are tabulated in r per pair of the types given, or of
        # the types met so far, as long as these tables fit in ``max_pair_table_gb``;
        # otherwise one (x, s) table serves all types
        self.n_u = 2 * spline_intervals(base_model) + 1 if n_u is None else n_u
        self.n_s, self.n_z, self.n_r = n_s, n_z, n_r
        self.fixed_types = atomic_types is not None
        self.max_pair_table_bytes = max_pair_table_gb * 2**30
        # the per-pair tables fold the neighbor weights of the invariant layer, which
        # depend on the atomic types alone without system conditioning
        self.pair = (
            base_model.precomputer.num_neighbors_adaptive is None
            and base_model.system_conditioning is None
        )
        # the edge gates of each equivariant message-passing layer, if any, and the skin
        # of the pairs given, which bounds their number
        self.gate_weights = [
            GateWeights(mp.edge_gates, mp.k_max_l, dtype)
            for mp in base_model.equivariant_message_passers
            if isinstance(mp.edge_gates, EdgeGates)
        ]
        self.gated = len(self.gate_weights) > 0
        if self.gated and not self.pair:
            raise NotImplementedError(
                "edge_gates need a fixed cutoff and no system conditioning in the fast "
                "model"
            )
        self.gate_options = {
            "per_pair": self.gated and self.gate_weights[0].per_pair,
            "share": self.gate_weights[0].share if self.gated else 1,
        }
        self.gate_cutoff = min(
            base_model.precomputer.edge_r_cut, base_model.precomputer.message_r_cut
        )
        self.skin: Optional[float] = None
        self.gate_capacity_cache: Optional[tuple] = None
        self.pair_types: List[int] = [] if atomic_types is None else list(atomic_types)
        self.type_index = base_model.species_to_species_index
        self.radial_tables: List[RadialTables] = []
        self.groups = [
            GroupSpec(
                d=base_model.padded_l_list[g] + 1,
                L=g + 1,
                K=k_max_l[g] - (k_max_l[g + 1] if g < l_max else 0),
                r_offsets=[],
                padded_l=base_model.padded_l_list[g],
                U=base_model.U_dict[base_model.padded_l_list[g]],
            )
            for g in range(l_max + 1)
        ]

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
        # per equivariant message-passing layer and group
        self.message_weights = [
            [
                fold_message_weights(mp, g) if group.K > 0 else None
                for g, group in enumerate(self.groups)
            ]
            for mp in base_model.equivariant_message_passers
        ]
        # per CG iterator, the folded weights of its feed-forward block, if any
        self.ff_weights: Optional[List[FeedForwardWeights]] = None
        if isinstance(base_model.gated_ff, GatedFeedForward):
            self.ff_weights = [
                FeedForwardWeights(ff, base_model.U_dict, dtype)
                for ff in [base_model.gated_ff, *base_model.gated_ffs]
            ]
        # the linear layers on the densities of the invariant layer, with their
        # normalization and the message scaling folded in
        mp = base_model.invariant_message_passer
        self.linear_out_weights = [
            (
                linear.linear_layer.weight.T
                * linear.n_feat_in ** (-0.5)
                * mp.message_scaling
            )
            .detach()
            .contiguous()
            for linear in mp.linear_out
        ]
        # the matrix U of each group between the spherical and the compact basis, as
        # ``ComponentTransform`` takes it, or None where it is the identity
        self.couplings = [
            None
            if U.numel() == 1 and float(U) == 1.0
            else component_matrix(U.to(dtype))
            for U in (base_model.U_dict[group.padded_l] for group in self.groups)
        ]
        # the CG iterations of the smaller groups run on a side stream, concurrently
        # with those of the largest one
        sizes = [g.d * g.d * g.K for g in self.groups]
        self.main_group = sizes.index(max(sizes))
        # the weights of each chain of CG iterations, in the precision it runs in
        self.chain_weights: Dict[Tuple[int, int, torch.dtype], list] = {}
        self.side_stream: Optional[torch.cuda.Stream] = None
        self.pairs_cache: Optional[tuple] = None
        harmonics = base_model.precomputer.spherical_harmonics
        self.sh_scale = (
            spherical_harmonics_scale(harmonics)
            if hasattr(harmonics, "F")
            else torch.ones((base_model.l_max + 1) ** 2, dtype=torch.float64)
        ).to(dtype) * float(base_model.initial_scaling)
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

        self.density_offsets: List[int] = []
        self.density_weights = self.linear_out_weights
        if not self.pair:
            self._build_shared_tables()
        elif self.fixed_types:
            self._build_pair_tables()

    def _set_radial_offsets(self, offsets: List[int]):
        """``offsets[l]``: column of the channels of order l in the table it reads,
        within a layer."""
        k_max_l = self.base.k_max_l
        self.radial_offsets = offsets
        # the densities of the invariant layer: column of each order in its table, and
        # the matrix that turns them into features
        self.density_offsets = offsets
        self.density_weights = self.linear_out_weights
        for g, group in enumerate(self.groups):
            lower = k_max_l[g + 1] if g < self.base.l_max else 0
            group.r_offsets = [offsets[l] + lower for l in range(g + 1)]  # noqa: E741

    def _pair_table_bytes(self, n_types: int) -> int:
        channels = len(radial_mlps(self.base)) * sum(self.base.k_max_l)
        dtype = next(self.base.parameters()).dtype
        low = (
            torch.float16
            if dtype == torch.float32 and self.reduced_precision
            else dtype
        )
        per_value = torch.empty(0, dtype=dtype).element_size()
        per_value += torch.empty(0, dtype=low).element_size()
        return n_types**2 * (self.n_r - 1) * 2 * channels * per_value

    def _build_pair_tables(self):
        bm = self.base
        dtype = next(bm.parameters()).dtype
        k_max_l = bm.k_max_l
        # other types map to -1
        device = bm.precomputer.lengthscales.device
        self.type_index = torch.full_like(
            bm.species_to_species_index, -1, device=device
        )
        for i, z in enumerate(self.pair_types):
            self.type_index[z] = i
        # the quadratic and cubic coefficients, which carry little of the value and
        # of the derivative, are stored in half precision with float32 models in
        # reduced precision
        low = (
            torch.float16
            if dtype == torch.float32 and self.reduced_precision
            else dtype
        )
        pc = bm.precomputer
        self._set_radial_offsets([sum(k_max_l[:l]) for l in range(bm.l_max + 1)])  # noqa: E741
        # the layers after the first one have their own cutoff, and tables up to it
        tables = {}
        for r_cut in self._cutoffs():
            c01, c23 = build_pair_radial_table(
                bm, self.n_r, self.pair_types, torch.float64, torch.float64, r_cut
            )
            tables[r_cut] = [
                list(t)
                for t in zip(
                    torch.split(c01, sum(k_max_l), dim=-1),
                    torch.split(c23, sum(k_max_l), dim=-1),
                    strict=True,
                )
            ]
        layers = tables[pc.r_cut][:1] + tables[pc.message_r_cut][1:]
        if self.gated:
            t = torch.linspace(0.0, 1.0, self.n_r, dtype=torch.float64, device=device)
            s = torch.stack(
                torch.func.jvp(
                    lambda t: _cutoff(
                        t * pc.message_r_cut, self.gate_cutoff, pc.cutoff_width
                    ),
                    (t,),
                    (torch.ones_like(t),),
                ),
                dim=1,
            ).unsqueeze(2)
            for weights, (c01, c23) in zip(self.gate_weights, layers[1:], strict=True):
                weights.build_table(c01, c23, s, dtype)
        # the weights of the neighbors in the densities of the invariant layer only
        # depend on their type: the densities are computed in low-rank form
        mp = bm.invariant_message_passer
        with torch.no_grad():
            embedding = bm.center_embedder(
                bm.species_to_species_index[
                    torch.tensor(self.pair_types, device=device)
                ]
            ).unsqueeze(1)
            center_embedding = mp.rmsnorm(embedding).squeeze(1)
            neighbor_weights = [
                linear(center_embedding).double() for linear in mp.linear_in
            ]
        t01, t23, self.density_offsets, projections = factor_density_tables(
            *layers[0],
            self.radial_offsets,
            neighbor_weights,
            [w.double().to(device) for w in self.linear_out_weights],
            1e-6 if dtype == torch.float32 and self.reduced_precision else 1e-13,
        )
        layers[0] = [t01, t23]
        self.density_weights = [p.to(dtype).contiguous() for p in projections]
        self.radial_tables = [
            RadialTables(
                t23.to(low).contiguous(), t01.to(dtype).contiguous(), 0, pair=True
            )
            for t01, t23 in layers
        ]

    def _build_shared_tables(self):
        bm = self.base
        dtype = next(bm.parameters()).dtype
        k_max_l, l_max = bm.k_max_l, bm.l_max
        # with the cutoff on the MLP outputs, the radial functions are linear in s and
        # the (x, s) table is exact in s for all l
        one_d = [
            n == 1
            and not bm.precomputer.cutoff_after_mlp
            and not bm.precomputer.gaussians
            for n in bm.precomputer.n_max_l
        ]
        self.pair = False
        self.type_index = bm.species_to_species_index.to(
            bm.precomputer.lengthscales.device
        )
        self._set_radial_offsets(
            [
                sum(
                    k
                    for k, o in zip(k_max_l[:l], one_d[:l], strict=True)
                    if o == one_d[l]
                )
                for l in range(l_max + 1)  # noqa: E741
            ]
        )
        # channel-major storage: the kernels read each node as one vector per channel
        table_2d = build_radial_table(bm, self.n_u, self.n_s).to(dtype)
        layers_2d = torch.split(table_2d, sum(k_max_l), dim=-1)
        columns_2d = torch.cat(
            [
                torch.arange(sum(k_max_l[:l]), sum(k_max_l[: l + 1]))
                for l in range(l_max + 1)  # noqa: E741
                if not one_d[l]
            ]
            + [torch.zeros(0, dtype=torch.long)]
        )
        if any(one_d):
            table_1d = torch.cat(
                cubic_coefficients(build_radial_table_1d(bm, self.n_z)), dim=-2
            ).to(dtype)
            layers_1d = torch.split(
                table_1d,
                sum(k for k, o in zip(k_max_l, one_d, strict=True) if o),
                dim=-1,
            )
        else:
            layers_1d = [table_2d.new_zeros(1, 4, 1)] * len(layers_2d)
        one_d_mask = sum(1 << l for l, o in enumerate(one_d) if o)  # noqa: E741
        self.radial_tables = [
            RadialTables(
                _channel_major(
                    t2[..., columns_2d.to(t2.device)]
                    if len(columns_2d)
                    else t2[..., :1]
                ),
                _channel_major(t1),
                one_d_mask,
                x_max=table_x_max(bm),
            )
            for t2, t1 in zip(layers_2d, layers_1d, strict=True)
        ]

    def _update_types(self, species: torch.Tensor):
        """With per-pair tables, make sure that they cover the types of ``species``:
        new types extend tables built for the types met so far, or switch to the shared
        table when the pair tables would exceed their budget."""
        missing = sorted(set(torch.unique(species).tolist()) - set(self.pair_types))
        if not missing:
            return
        if self.fixed_types:
            raise ValueError(
                f"the fast model has radial tables for the atomic types "
                f"{self.pair_types} only"
            )
        self.pair_types += missing
        self.graphs.clear()
        table_bytes = self._pair_table_bytes(len(self.pair_types))
        if table_bytes > self.max_pair_table_bytes and not self.gated:
            self._build_shared_tables()
        else:
            self._build_pair_tables()

    def _apply(self, fn, recurse=True):
        self.type_index = fn(self.type_index)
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
        self.chain_weights = {}
        self.linear_out_weights = [fn(w) for w in self.linear_out_weights]
        self.density_weights = [fn(w) for w in self.density_weights]
        self.couplings = [
            None if c is None else (fn(c[0]), fn(c[1]), c[2], c[3])
            for c in self.couplings
        ]
        self.message_weights = [
            [None if w is None else (fn(w[0]), w[1], fn(w[2])) for w in groups]
            for groups in self.message_weights
        ]
        for tables in self.radial_tables:
            tables.table_2d = fn(tables.table_2d)
            tables.table_1d = fn(tables.table_1d)
        for weights in [*(self.ff_weights or []), *self.gate_weights]:
            weights.apply(fn)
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
        species = batch["species"]
        edges = []
        for r_cut in self._cutoffs():
            cutoffs = pair_cutoffs.clamp(max=r_cut)
            keep = torch.nonzero(r <= cutoffs).squeeze(1)
            keep = keep[torch.argsort(centers[keep], stable=True)]
            edge_centers = centers[keep]
            edge_neighbors = neighbors[keep]
            sh, coords = self.edge_features(
                pc.spherical_harmonics,
                pc.spliner,
                vectors[keep],
                r[keep],
                cutoffs[keep],
                pc.lengthscales[species[edge_centers]],
                pc.lengthscales[species[edge_neighbors]],
                pc.cutoff_width,
                self.phi_columns,
                self.z_min,
                self.z_inv_span,
                self._pair_types(species[edge_centers], species[edge_neighbors]),
                r_cut,
            )
            index = EdgeIndex(edge_centers, edge_neighbors, len(batch["positions"]))
            if self.gated and r_cut == pc.message_r_cut:
                index.gates = GateIndex(
                    index,
                    r,
                    self.gate_cutoff,
                    keep,
                    batch["reverse_pairs"],
                    len(keep),
                    **self.gate_options,
                )
            edges.append((index, sh * self.base.initial_scaling, coords))
        return edges

    def _cutoffs(self) -> List[float]:
        """The cutoffs of the edges of the first layer and, if different, of the
        following ones."""
        pc = self.base.precomputer
        return list(dict.fromkeys([pc.r_cut, pc.message_r_cut]))

    def forward(
        self, batch: Dict[str, torch.Tensor], outputs_to_take_gradients_of: List[str]
    ) -> Dict[str, Dict[int, torch.Tensor]]:
        bm = self.base
        device, dtype = batch["positions"].device, batch["positions"].dtype
        bm.U_dict = {k: U.to(device=device, dtype=dtype) for k, U in bm.U_dict.items()}
        if self.pair and (not self.cuda_graphs or self._new_graph(batch)):
            self._update_types(batch["species"])
        conditioning: Optional[torch.Tensor] = None
        if bm.system_conditioning is not None:
            conditioning = bm.system_conditioning(
                batch["charge"], batch["spin_multiplicity"], batch["structure_centers"]
            )
        if self.cuda_graphs:
            return self._graphed_outputs(batch, conditioning)
        batch = dict(batch)
        names = _PAIRS + ["reverse_pairs"] * self.gated
        batch.update(zip(names, self._sorted_pairs(batch), strict=True))
        return self._outputs(batch["species"], self.precompute(batch), conditioning)

    def _sorted_pairs(self, batch: Dict[str, torch.Tensor], pad: int = 0):
        """The pair tensors of the batch (``_PAIRS``) sorted by center, as the kernels
        need them and neighbor lists computed on the GPU (e.g. by vesin) are not,
        followed by ``pad`` padding pairs with center ``n_atoms``, and with edge gates
        the reverse of each pair. They are kept for the next calls with the same
        tensors, which must not change in between."""
        pairs = tuple(batch[name] for name in _PAIRS)
        cache = self.pairs_cache
        if (
            cache is None
            or cache[1] != pad
            or any(a is not b for a, b in zip(pairs, cache[0], strict=True))
        ):
            self.pairs_cache = None
            order = torch.argsort(pairs[0], stable=True)
            fills = (len(batch["species"]), 0, 0, 0)
            tensors = tuple(
                torch.cat([p[order], p.new_full((pad,) + p.shape[1:], fill)])
                for p, fill in zip(pairs, fills, strict=True)
            )
            if self.gated:
                tensors += (_reverse_pairs(*(p[order] for p in pairs[:3]), pad),)
            self.pairs_cache = cache = (pairs, pad, tensors)
        return cache[2]

    def _graph_key(self, batch: Dict[str, torch.Tensor]) -> Tuple[int, ...]:
        pairs = _size_bucket(len(batch["center_indices"]))
        key = (len(batch["species"]), pairs, len(batch["cells"]))
        return key + (self._gate_capacity(batch, pairs),) if self.gated else key

    def _gate_capacity(self, batch: Dict[str, torch.Tensor], n_pairs: int) -> int:
        """A bound on the number of gates until the pairs, computed at the positions of
        the batch, change: all of them if their skin is not known."""
        if self.skin is None:
            return n_pairs
        centers = batch["center_indices"]
        cache = self.gate_capacity_cache
        if cache is None or cache[0] is not centers:
            shifts = batch["cell_shifts"].to(batch["cells"].dtype).unsqueeze(1)
            vectors = (
                batch["positions"][batch["neighbor_indices"]]
                - batch["positions"][centers]
                + (shifts @ batch["cells"][batch["structure_pairs"]]).squeeze(1)
            )
            r = torch.linalg.vector_norm(vectors.detach(), dim=1)
            count = int((r < self.gate_cutoff + self.skin + 1e-3).sum())
            self.gate_capacity_cache = cache = (centers, _size_bucket(count))
        return cache[1]

    def _new_graph(self, batch: Dict[str, torch.Tensor]) -> bool:
        return self._graph_key(batch) not in self.graphs

    def _graphed_outputs(
        self, batch: Dict[str, torch.Tensor], conditioning: Optional[torch.Tensor]
    ):
        """``forward`` replayed from a CUDA graph, without synchronizing with the
        device: the candidate pairs are padded to a size bucket, and the edges are all
        the candidate pairs, sorted with the rejected and padding ones after the
        segments of all atoms, where the kernels never read them."""
        species = batch["species"]
        key, pairs = self.padded_pairs(batch)
        centers, neighbors, shifts, structures, *reverse = pairs
        args = (
            batch["positions"],
            batch["cells"],
            shifts,
            centers,
            neighbors,
            structures,
            species,
        )
        if conditioning is not None:
            args = args + (conditioning,)
        if self.gated:
            args = args + tuple(reverse)
        if key not in self.graphs:
            output_keys: List[Tuple[str, int]] = []

            def flat_outputs(*args):
                if self.gated:
                    args = args[:-1] + (None, args[-1], key[-1])
                outputs = self.padded_outputs(*args)
                output_keys[:] = [(n, l) for n, d in outputs.items() for l in d]  # noqa: E741
                return tuple(outputs[n][l] for n, l in output_keys)  # noqa: E741

            samples = tuple(a.detach().requires_grad_(a.requires_grad) for a in args)
            graphed = torch.cuda.make_graphed_callables(
                flat_outputs, samples, allow_unused_input=True
            )
            self.graphs[key] = (graphed, output_keys)

        graphed, output_keys = self.graphs[key]
        result: Dict[str, Dict[int, torch.Tensor]] = {}
        for (name, l), tensor in zip(output_keys, graphed(*args), strict=True):  # noqa: E741
            result.setdefault(name, {})[l] = tensor
        return result

    def padded_pairs(self, batch: Dict[str, torch.Tensor]):
        """The size bucket of the batch (numbers of atoms, of candidate pairs after
        padding, and of structures, and with edge gates the bound on their number), and
        its pairs sorted by center and padded to it (centers, neighbors, cell shifts,
        structures, and with edge gates the reverse pairs), as ``padded_outputs`` takes
        them."""
        key = self._graph_key(batch)
        return key, self._sorted_pairs(batch, key[1] - len(batch["center_indices"]))

    def padded_outputs(
        self,
        positions,
        cells,
        shifts,
        centers,
        neighbors,
        structures,
        species,
        conditioning: Optional[torch.Tensor] = None,
        reverse_pairs: Optional[torch.Tensor] = None,
        gate_capacity: Optional[int] = None,
    ):
        """The outputs of ``forward`` from the pairs of ``padded_pairs``, in operations
        whose shapes only depend on the size bucket and that do not synchronize with
        the device, as CUDA graphs need."""
        edges = self._all_pairs_edges(
            positions,
            cells,
            shifts,
            centers,
            neighbors,
            structures,
            species,
            reverse_pairs,
            gate_capacity,
        )
        return self._outputs(species, edges, conditioning)

    def _all_pairs_edges(
        self,
        positions,
        cells,
        shifts,
        centers,
        neighbors,
        structures,
        species,
        reverse_pairs=None,
        gate_capacity=None,
    ):
        """Edge index, spherical harmonics and radial coordinates with one edge per
        candidate pair, for each of the cutoffs of the layers; pairs with center
        ``len(species)`` are padding."""
        pc = self.base.precomputer
        n_atoms = len(species)
        vectors, r, pair_cutoffs = self.pair_geometry(
            positions,
            cells,
            shifts,
            centers,
            neighbors,
            structures,
            n_atoms,
            pc.num_neighbors_adaptive,
            pc.r_cut,
            pc.cutoff_width,
        )
        spliner = pc.spliner
        edges = []
        for r_cut in self._cutoffs():
            # the pairs come sorted by center: moving the rejected ones after the
            # others keeps the edges sorted
            cutoffs = pair_cutoffs.clamp(max=r_cut)
            rejected = (centers >= n_atoms) | (r > cutoffs)
            order = torch.argsort(rejected, stable=True)
            keys = torch.where(rejected, n_atoms, centers)
            index = EdgeIndex(keys[order], neighbors[order], n_atoms)
            if self.gated and r_cut == pc.message_r_cut:
                index.gates = GateIndex(
                    index,
                    r,
                    self.gate_cutoff,
                    order,
                    reverse_pairs,
                    gate_capacity,
                    **self.gate_options,
                )
            sh, coords = EdgeFeatures.apply(
                vectors,
                cutoffs,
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
                (self.type_index, len(self.pair_types), r_cut) if self.pair else None,
            )
            edges.append((index, sh, coords))
        return edges

    def _pair_types(self, center_types, neighbor_types) -> Optional[torch.Tensor]:
        """Index of the pair of atomic types of each edge, with a fixed cutoff."""
        if not self.pair:
            return None
        n_types = len(self.pair_types)
        index = (
            self.type_index[center_types] * n_types + self.type_index[neighbor_types]
        )
        return index.to(self.sh_scale.dtype)

    def _outputs(self, species, edges, conditioning: Optional[torch.Tensor] = None):
        bm = self.base
        index, sh, coords = edges[0]

        # first, invariant, message passing layer
        mp = bm.invariant_message_passer
        element_embedding = bm.center_embedder(bm.species_to_species_index[species])
        if conditioning is not None:
            element_embedding = element_embedding + conditioning
        element_embedding = element_embedding.unsqueeze(1)
        features = []
        if self.pair:
            W = []
            K = [len(w) for w in self.density_weights]
        else:
            center_embedding = mp.rmsnorm(element_embedding).squeeze(1)
            W = [linear(center_embedding) for linear in mp.linear_in]
            K = [w.shape[1] for w in W]
        densities = InvariantDensity.apply(
            index, self.radial_tables[0], self.density_offsets, K, sh, coords, *W
        )
        for density, weight in zip(densities, self.density_weights, strict=True):
            out = density.reshape(-1, density.shape[-1]) @ weight
            features.append(
                out.view(density.shape[0], density.shape[1], weight.shape[1])
            )
        features[0] = features[0] + element_embedding

        features = self._uncouple(features)
        features, h = self._node_update(0, features, None)

        Us = [bm.U_dict[g.padded_l].contiguous() for g in self.groups]
        index, sh, coords = edges[-1]
        for layer in range(1, len(self.message_weights) + 1):
            if self.gated:
                h = [*h, *self._gate_factors(layer, index.gates, features, coords, sh)]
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
            features, h = self._node_update(layer, features, list(pooled))

        return self._heads(self._couple(features))

    def _gate_factors(self, layer: int, gates: GateIndex, features, coords, sh):
        weights = self.gate_weights[layer - 1]
        mp = self.base.equivariant_message_passers[layer - 1]
        atom_features = weights.atom_features(self._couple(mp.rmsnorm(features)))
        tf32 = self.reduced_precision and sh.dtype == torch.float32
        return GateFactors.apply(gates, weights, tf32, coords, sh, *atom_features)

    def _uncouple(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """The features [N, 2l + 1, K_l] of the orders l in the compact basis,
        [N, d, d, K] for each group."""
        uncoupled = []
        for group, coupling, parts in zip(
            self.groups,
            self.couplings,
            split_up_features(features, self.base.k_max_l),
            strict=True,
        ):
            d = group.d
            if len(parts) < d:
                parts = parts + [
                    parts[0].new_zeros((len(parts[0]), 2 * d - 1, group.K))
                ]
            stacked = torch.cat(parts, dim=1)
            if coupling is not None and group.K > 0:
                stacked = ComponentTransform.apply(stacked, coupling, False)
            uncoupled.append(stacked.reshape(len(stacked), d, d, group.K))
        return uncoupled

    def _couple(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """The inverse of ``_uncouple``."""
        coupled = []
        for group, coupling, f in zip(
            self.groups, self.couplings, features, strict=True
        ):
            d = group.d
            stacked = f.reshape(len(f), d * d, group.K)
            if coupling is not None and group.K > 0:
                stacked = ComponentTransform.apply(stacked, coupling, True)
            coupled.append(torch.split(stacked, [2 * l + 1 for l in range(d)], dim=1))  # noqa: E741
        l_max = self.base.l_max
        return [
            torch.cat([coupled[g][l] for g in range(l, l_max + 1)], dim=-1)
            for l in range(l_max + 1)  # noqa: E741
        ]

    def _node_update(self, block: int, features, pooled: Optional[List[torch.Tensor]]):
        """Per-atom part of a layer: residual message update, the CG iterations of
        iterator ``block`` and its feed-forward block, and the normalized, linearly
        transformed input of the next message-passing layer, if any."""
        features = list(features)
        if pooled is not None:
            for g, weights in enumerate(self.message_weights[block - 1]):
                if weights is not None:
                    features[g] = ResidualLinear.apply(
                        features[g], pooled[g], weights[2], self.reduced_precision
                    )
        main = self.main_group
        if features[main].is_cuda:
            if self.side_stream is None:
                self.side_stream = torch.cuda.Stream(features[main].device)
            current = torch.cuda.current_stream()
            self.side_stream.wait_stream(current)
            with torch.cuda.stream(self.side_stream):
                for g in range(len(features)):
                    if g != main:
                        # the input, allocated on the current stream, is read here
                        features[g].record_stream(self.side_stream)
                        features[g] = self._cg_chain(block, g, features[g])
            features[main] = self._cg_chain(block, main, features[main])
            current.wait_stream(self.side_stream)
            for g in range(len(features)):
                if g != main:
                    features[g].record_stream(current)
        else:
            for g in range(len(features)):
                features[g] = self._cg_chain(block, g, features[g])
        if self.ff_weights is not None:
            features = list(
                FeedForward.apply(
                    self.ff_weights[block], self.reduced_precision, *features
                )
            )
        if block == len(self.message_weights):
            return features, None
        h = [
            f
            if weights is None
            else NormLinear.apply(f, weights[0], weights[1], self.reduced_precision)
            for f, weights in zip(features, self.message_weights[block], strict=True)
        ]
        return features, h

    def _cg_chain(self, block: int, group: int, X):
        key = (block, group, X.dtype)
        if key not in self.chain_weights:
            weights = [g for w in self.cg_weights[block] if (g := w[group]) is not None]
            if X.dtype == torch.float32 and self.reduced_precision:
                weights = [
                    (w_in.half(), w_out.half(), eps) for w_in, w_out, eps in weights
                ]
            self.chain_weights[key] = weights
        weights = self.chain_weights[key]
        return CGChain.apply(X, weights) if weights else X

    def _heads(
        self, features: List[torch.Tensor]
    ) -> Dict[str, Dict[int, torch.Tensor]]:
        bm = self.base
        return_dict: Dict[str, Dict[int, torch.Tensor]] = {
            "feature": {l: t for l, t in enumerate(features)}  # noqa: E741
        }
        llf: Dict[str, List[torch.Tensor]] = {}
        for name, head in bm.heads.items():
            f = list(features)
            f[0] = head(f[0])
            llf[name] = f
        for name, product_features in bm.product_features.items():
            llf[name] = llf[name] + product_features(features)
        for name, layers in bm.last_layers.items():
            return_dict[name] = {
                int(l): layer(llf[name][int(l)])  # noqa: E741
                for l, layer in layers.items()  # noqa: E741
            }
        for name, f in llf.items():
            return_dict[f"{name}__llf"] = {l: t for l, t in enumerate(f)}  # noqa: E741
        return return_dict


def _size_bucket(n: int) -> int:
    return 64 * math.ceil(2 ** (math.ceil(16 * math.log2(n + 1)) / 16) / 64)


def _reverse_pairs(centers, neighbors, shifts, pad: int) -> torch.Tensor:
    """The position of the pair (j, i, -S) for each pair (i, j, S) of a full list,
    followed by ``pad`` pairs that are their own reverse."""
    n_pairs = len(centers)
    padding = torch.arange(n_pairs, n_pairs + pad, device=centers.device)
    if n_pairs == 0:
        return padding
    centers, neighbors, shifts = centers.long(), neighbors.long(), shifts.long()
    n_atoms = int(torch.maximum(centers.max(), neighbors.max())) + 1
    s_max = int(shifts.abs().max())
    span = 2 * s_max + 1

    def key(i, j, s):
        a, b, c = (s + s_max).unbind(1)
        return (((i * n_atoms + j) * span + a) * span + b) * span + c

    keys, order = torch.sort(key(centers, neighbors, shifts))
    wanted = key(neighbors, centers, -shifts)
    slots = torch.searchsorted(keys, wanted).clamp(max=n_pairs - 1)
    if not torch.equal(keys[slots], wanted):
        raise ValueError("the edge gates need a full neighbor list")
    return torch.cat([order[slots], padding])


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
    """Pair vectors, distances, and (adaptive) pair cutoffs, as in ``Precomputer``.

    The pairs must be sorted by center; pairs with center ``n_atoms`` are padding,
    with a unit vector, and do not count in the adaptive cutoff."""
    torch._assert_async(torch.all(centers[1:] >= centers[:-1]))
    segments = torch.searchsorted(
        centers, torch.arange(n_atoms + 1, device=centers.device, dtype=centers.dtype)
    ).to(torch.int32)
    vectors, r = PairGeometry.apply(
        positions, cells, cell_shifts, centers, neighbors, structure_pairs, segments
    )
    if num_neighbors_adaptive is None:
        return vectors, r, r_cut * torch.ones_like(r)

    probe_cutoffs = torch.arange(
        DEFAULT_MIN_PROBE_CUTOFF, r_cut, width / 4.0, device=r.device, dtype=r.dtype
    )
    effective_num_neighbors = NeighborCounts.apply(r, segments, probe_cutoffs, width)
    cutoff_weights = get_gaussian_cutoff_weights(
        effective_num_neighbors, num_neighbors_adaptive
    )
    atomic_cutoffs = probe_cutoffs @ cutoff_weights.T
    centers = centers.clamp(max=n_atoms - 1)
    pair_cutoffs = (
        atomic_cutoffs.index_select(0, centers)
        + atomic_cutoffs.index_select(0, neighbors)
    ) / 2.0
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
    pair_types: Optional[torch.Tensor] = None,
    r_cut: float = 0.0,
):
    """Spherical harmonics and radial coordinates of the edges: the scaled distance x,
    the cutoff value s, and t_l = (phi_l(x) s - z_min_l) / (z_max_l - z_min_l) for
    each l, packed as [x, s, t_0, ..., t_lmax]; with ``pair_types``, for a fixed
    cutoff, [r / r_cut, pair_types]."""
    sh = spherical_harmonics(vectors) * (4.0 * torch.pi) ** 0.5
    if pair_types is not None:
        return sh, torch.stack([r / r_cut, pair_types], dim=1)
    x = r / (0.1 + torch.exp(lengthscale_c) + torch.exp(lengthscale_n))
    s = _cutoff(r, pair_cutoffs, width)
    inside = x < 10.0
    phi = spliner.compute(torch.where(inside, x, 5.0))
    phi = torch.where(inside.unsqueeze(1), phi, 0.0) * s.unsqueeze(1)
    t = [
        (phi[:, col] - lo) * inv
        for col, lo, inv in zip(phi_columns, z_min, z_inv_span, strict=True)
    ]
    return sh, torch.stack([x, s] + t, dim=1)


def _channel_major(table: torch.Tensor) -> torch.Tensor:
    """The same table, stored with the channel dimension (last) outer to the value
    dimension (second to last)."""
    return table.transpose(-2, -1).contiguous().transpose(-2, -1)


def make_fast(
    model,
    n_u: Optional[int] = None,
    n_s: int = 32,
    compile: bool = False,
    cuda_graphs: bool = False,
    n_z: int = 4096,
    n_r: int = 1024,
    atomic_types: Optional[List[int]] = None,
    max_pair_table_gb: float = 2.0,
    reduced_precision: bool = True,
):
    """Switch a trained SPACE model to the fast inference path, in place.

    The parameters are frozen: only gradients with respect to positions (and cell)
    are needed for forces and stresses.

    With a fixed cutoff, the radial functions are tabulated in r on ``n_r - 1``
    intervals per pair of atomic types (about 12 MB per pair for 128 channels, 2
    layers and float32): for the pairs of ``atomic_types``, the only types the model
    then accepts, or by default for the types of the systems met so far, extended as
    new types appear. When these tables would exceed ``max_pair_table_gb``, and with an
    adaptive cutoff, a single table in (x, s), ``n_u`` by ``n_s`` (n_u defaults to two
    nodes per interval of the basis spline), serves all types, at a ~13% cost in speed.

    With ``reduced_precision``, float32 models run their matrix products on tensor
    cores, in float16 for the chains of tensor products and in TF32 for the other
    linear layers, truncate the rank of the density tables and keep the higher-order
    coefficients of the pair tables in float16: about twice as fast, with a relative
    error on energies of the order of 1e-4 to 1e-3 instead of the float32 rounding.
    """
    model.requires_grad_(False)
    model.module = FastSPACE(
        model.module.module,
        n_u,
        n_s,
        compile,
        cuda_graphs,
        n_z,
        n_r,
        atomic_types,
        max_pair_table_gb,
        reduced_precision,
    )
    return model
