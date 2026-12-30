from typing import Dict, List, Optional, Tuple

import torch

from .layers import EquivariantRMSNorm
from .layers import Linear as SingleLinear
from .layers import LinearList as Linear
from .radial_mlp import MLPRadialBasis
from .tensor_product import (
    couple_features_all,
    tensor_product,
    uncouple_features_all,
)


class InvariantMessagePasser(torch.nn.Module):
    """Invariant message passing with linear contractions.

    Used for the first GNN layer, where the input features are scalar (invariant).
    """

    def __init__(
        self,
        all_species: List[int],
        message_scaling,
        n_max_l,
        k_max_l,
        radial_mlp_depth,
        mlp_expansion_ratio,
    ) -> None:
        super().__init__()

        self.all_species = all_species
        self.radial_basis_mlp = MLPRadialBasis(
            n_max_l,
            k_max_l,
            depth=radial_mlp_depth,
            expansion_ratio=mlp_expansion_ratio,
        )
        self.n_max_l = n_max_l
        self.k_max_l = k_max_l
        self.l_max = len(self.n_max_l) - 1
        self.irreps_out = [(l, 1) for l in range(self.l_max + 1)]  # noqa: E741

        self.rmsnorm = torch.nn.RMSNorm(self.k_max_l[0])
        self.linear_in = torch.nn.ModuleList(
            [
                SingleLinear(self.k_max_l[0], self.k_max_l[l])
                for l in range(self.l_max + 1)  # noqa: E741
            ]
        )
        self.linear_out = torch.nn.ModuleList(
            [
                SingleLinear(self.k_max_l[l], self.k_max_l[l])
                for l in range(self.l_max + 1)  # noqa: E741
            ]
        )

        # Register mp_scaling as a buffer for efficiency
        self.register_buffer("message_scaling", torch.tensor(message_scaling))

    def forward(
        self,
        radial_basis: List[torch.Tensor],
        spherical_harmonics: List[torch.Tensor],
        centers,
        neighbors,
        n_atoms: int,
        initial_center_embedding,
        cutoff: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        """Compute the spherical expansion (density) for each atom.

        :param radial_basis: radial basis functions per l, each [N_pairs, n_max_l]
        :param spherical_harmonics: spherical harmonics per l, each [N_pairs, 2l+1]
        :param centers: center atom indices [N_pairs]
        :param neighbors: neighbor atom indices [N_pairs]
        :param n_atoms: total number of atoms
        :param initial_center_embedding: element embeddings [N_atoms, 1, k_max_0]
        :param cutoff: cutoff function [N_pairs] multiplying the radial MLP outputs,
            if it is not already in ``radial_basis``
        :return: density features per l, each [N_atoms, 2l+1, k_max_l]
        """
        radial_basis = self.radial_basis_mlp(radial_basis, cutoff)

        center_embedding = self.rmsnorm(initial_center_embedding)
        density = []
        for l, linear in enumerate(self.linear_in):  # noqa: E741
            spherical_harmonics_l = spherical_harmonics[l]
            radial_basis_l = radial_basis[l]
            density_l = torch.zeros(
                (n_atoms, spherical_harmonics_l.shape[1], radial_basis_l.shape[1]),
                device=radial_basis_l.device,
                dtype=radial_basis_l.dtype,
            )
            density_l.index_add_(
                dim=0,
                index=centers,
                source=spherical_harmonics_l.unsqueeze(2)
                * radial_basis_l.unsqueeze(1)
                * linear(center_embedding)[neighbors],
            )
            density.append(density_l * self.message_scaling)

        for l, linear in enumerate(self.linear_out):  # noqa: E741
            density[l] = linear(density[l])

        density[0] = density[0] + initial_center_embedding
        return density


class EquivariantMessagePasser(torch.nn.Module):
    """Equivariant message passing with RMSNorm and linear contractions.

    Used for GNN layers after the first, where features are equivariant.
    """

    def __init__(
        self,
        n_max_l,
        k_max_l,
        message_scaling,
        radial_mlp_depth: int = 3,
        mlp_expansion_ratio: int = 4,
        edge_gates: int = 0,
        symmetric_edge_gates: bool = False,
        channels_per_edge_gate: int = 1,
    ) -> None:
        super().__init__()

        self.n_max_l = list(n_max_l)
        self.k_max_l = k_max_l
        self.l_max = len(self.n_max_l) - 1

        # Register message_scaling as a buffer for efficiency
        self.register_buffer("message_scaling", torch.tensor(message_scaling))
        self.padded_l_list = [2 * ((l + 1) // 2) for l in range(self.l_max + 1)]  # noqa: E741

        if edge_gates > 0:
            gates = SymmetricEdgeGates if symmetric_edge_gates else EdgeGates
            self.edge_gates = gates(self.k_max_l, edge_gates, channels_per_edge_gate)
        else:
            self.edge_gates = NoEdgeGates()
        self.linear_in = Linear(self.k_max_l)
        self.rmsnorm = EquivariantRMSNorm(self.k_max_l)
        self.linear_out = Linear(self.k_max_l)

        self.radial_basis_mlp = MLPRadialBasis(
            n_max_l,
            k_max_l,
            depth=radial_mlp_depth,
            expansion_ratio=mlp_expansion_ratio,
        )

    def forward(
        self,
        radial_basis: List[torch.Tensor],
        spherical_harmonics: List[torch.Tensor],
        centers,
        neighbors,
        features: List[torch.Tensor],
        U_dict: Dict[int, torch.Tensor],
        cutoff: Optional[torch.Tensor] = None,
        edge_cutoff: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        """Perform one equivariant message-passing step.

        :param radial_basis: radial basis functions per l
        :param spherical_harmonics: spherical harmonics per l
        :param centers: center atom indices [N_pairs]
        :param neighbors: neighbor atom indices [N_pairs]
        :param features: equivariant features per l in the uncoupled basis
        :param U_dict: CG transformation matrices (coupled <-> uncoupled)
        :param cutoff: cutoff function [N_pairs] multiplying the radial MLP outputs,
            if it is not already in ``radial_basis``
        :param edge_cutoff: cutoff function of the edge gates [N_pairs]
        :return: updated equivariant features per l in the uncoupled basis
        """
        n_atoms = features[0].shape[0]

        # 1. Normalize and apply linear transformation
        features_in = features
        normalized = self.rmsnorm(features)
        features = self.linear_in(normalized, U_dict)

        # 2. Compute radial basis, vector expansion, and transform to uncoupled basis
        radial_basis = self.radial_basis_mlp(radial_basis, cutoff)
        of_centers, of_neighbors = self.edge_gates.atom_features(normalized, U_dict)
        radial_basis = self.edge_gates(
            radial_basis,
            [f[centers] for f in of_centers],
            [f[neighbors] for f in of_neighbors],
            spherical_harmonics,
            edge_cutoff,
        )
        vector_expansion = [
            spherical_harmonics[l].unsqueeze(2) * radial_basis[l].unsqueeze(1)
            for l in range(self.l_max + 1)  # noqa: E741
        ]
        uncoupled_vector_expansion = uncouple_features_all(
            vector_expansion, self.k_max_l, U_dict, self.l_max, self.padded_l_list
        )

        # 3. Message passing: tensor product of neighbor features with vector expansion
        indexed_features = []
        for feature in features:
            indexed_features.append(feature[neighbors])
        combined_features = tensor_product(uncoupled_vector_expansion, indexed_features)
        combined_features_pooled = []
        for f in combined_features:
            combined_features_pooled.append(
                torch.zeros(
                    (n_atoms,) + f.shape[1:],
                    device=f.device,
                    dtype=f.dtype,
                ),
            )
            combined_features_pooled[-1].index_add_(
                dim=0,
                index=centers,
                source=f,
            )
        combined_features_pooled = [
            (f * self.message_scaling) for f in combined_features_pooled
        ]

        # 4. Linear projection and residual connection
        features_out = self.linear_out(combined_features_pooled, U_dict)
        features_out = [
            fi + fo for fi, fo in zip(features_in, features_out, strict=True)
        ]

        return features_out


class EdgeGates(torch.nn.Module):
    """Multiplies the radial functions of every l by factors that depend on the features
    of both atoms: one plus an MLP on the scalars of the center and of the neighbor,
    their higher orders projected on the direction of the edge, and the radial functions
    of order 0, times the cutoff function of the edge gates. The output weights of the
    MLP start at zero. Every factor multiplies ``share`` consecutive channels."""

    def __init__(self, k_max_l: List[int], width: int, share: int = 1) -> None:
        super().__init__()
        self.k_max_l = k_max_l
        self.l_max = len(k_max_l) - 1
        self.padded_l_list = [2 * ((l + 1) // 2) for l in range(self.l_max + 1)]  # noqa: E741
        self.center = SingleLinear(k_max_l[0], width)
        self.neighbor = SingleLinear(k_max_l[0], width)
        self.radial = SingleLinear(k_max_l[0], width)
        n_projected = width // 4
        # the projections of the center and of the neighbor for every l > 0
        self.projections = torch.nn.ModuleList(
            [SingleLinear(k, 2 * n_projected) for k in k_max_l[1:]]
        )
        self.direction = SingleLinear(2 * n_projected * self.l_max, width)
        self.hidden = SingleLinear(width, width)
        self.linear_out = torch.nn.ModuleList(
            [SingleLinear(width, k // share) for k in k_max_l]
        )
        self.share = share
        for linear in self.linear_out:
            linear.linear_layer.weight.data.zero_()

    def atom_features(
        self, features: List[torch.Tensor], U_dict: Dict[int, torch.Tensor]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """The features of an atom as center and as neighbor, for every l."""
        coupled = couple_features_all(features, U_dict, self.l_max, self.padded_l_list)
        scalars = coupled[0][:, 0]
        of_centers = [self.center(scalars)]
        of_neighbors = [self.neighbor(scalars)]
        for i, linear in enumerate(self.projections):
            of_center, of_neighbor = linear(coupled[i + 1]).chunk(2, dim=2)
            of_centers.append(of_center)
            of_neighbors.append(of_neighbor)
        return of_centers, of_neighbors

    def projected(
        self,
        of_centers: List[torch.Tensor],
        of_neighbors: List[torch.Tensor],
        spherical_harmonics: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        """The features of the orders l > 0 projected on the direction of the edge."""
        projected: List[torch.Tensor] = []
        for l in range(1, self.l_max + 1):  # noqa: E741
            Y = spherical_harmonics[l].unsqueeze(2)
            projected.append((of_centers[l] * Y).sum(dim=1))
            projected.append((of_neighbors[l] * Y).sum(dim=1))
        return projected

    def forward(
        self,
        radial_basis: List[torch.Tensor],
        of_centers: List[torch.Tensor],
        of_neighbors: List[torch.Tensor],
        spherical_harmonics: List[torch.Tensor],
        edge_cutoff: Optional[torch.Tensor],
    ) -> List[torch.Tensor]:
        projected = self.projected(of_centers, of_neighbors, spherical_harmonics)
        h = (
            of_centers[0]
            + of_neighbors[0]
            + self.radial(radial_basis[0])
            + self.direction(torch.cat(projected, dim=1))
        )
        h = torch.nn.functional.silu(0.5 * h)
        assert edge_cutoff is not None
        h = torch.nn.functional.silu(self.hidden(h)) * edge_cutoff.unsqueeze(1)
        out: List[torch.Tensor] = []
        for l, linear in enumerate(self.linear_out):  # noqa: E741
            factors = 1.0 + linear(h)
            if self.share > 1:
                factors = factors.repeat_interleave(self.share, dim=1)
            out.append(radial_basis[l] * factors)
        return out


class SymmetricEdgeGates(EdgeGates):
    """``EdgeGates`` with the same factors for an edge and its reverse: both atoms have
    the same weights, and the projections on the direction of the edge, which the
    reverse edge sees as (-1)^l Y_l, are summed as
    Y_l (f_center + (-1)^l f_neighbor)."""

    def __init__(self, k_max_l: List[int], width: int, share: int = 1) -> None:
        super().__init__(k_max_l, width, share)
        del self.neighbor
        n_projected = width // 4
        self.projections = torch.nn.ModuleList(
            [SingleLinear(k, n_projected) for k in k_max_l[1:]]
        )
        self.direction = SingleLinear(n_projected * self.l_max, width)

    def atom_features(
        self, features: List[torch.Tensor], U_dict: Dict[int, torch.Tensor]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        coupled = couple_features_all(features, U_dict, self.l_max, self.padded_l_list)
        of_atoms = [self.center(coupled[0][:, 0])]
        for i, linear in enumerate(self.projections):
            of_atoms.append(linear(coupled[i + 1]))
        return of_atoms, of_atoms

    def projected(
        self,
        of_centers: List[torch.Tensor],
        of_neighbors: List[torch.Tensor],
        spherical_harmonics: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        projected: List[torch.Tensor] = []
        for l in range(1, self.l_max + 1):  # noqa: E741
            sign = 1.0 if l % 2 == 0 else -1.0
            Y = spherical_harmonics[l].unsqueeze(2)
            projected.append(((of_centers[l] + sign * of_neighbors[l]) * Y).sum(dim=1))
        return projected


class NoEdgeGates(torch.nn.Module):
    """The identity on the radial functions, in place of ``EdgeGates``."""

    def atom_features(
        self, features: List[torch.Tensor], U_dict: Dict[int, torch.Tensor]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        empty: List[torch.Tensor] = []
        return empty, empty

    def forward(
        self,
        radial_basis: List[torch.Tensor],
        of_centers: List[torch.Tensor],
        of_neighbors: List[torch.Tensor],
        spherical_harmonics: List[torch.Tensor],
        edge_cutoff: Optional[torch.Tensor],
    ) -> List[torch.Tensor]:
        return radial_basis
