import sphericart.torch  # noqa: F401 (registers the TorchScript ops used by spex)
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatensor.torch.learn import nn
from spex.spherical_expansion import SphericalExpansion
from spex.utils import compute_distance


class SoapPowerSpectrum(nn.Module):
    """Class for the SOAP power spectrum.

    Arguments are expected in the form of ``specable``-style dictionaries, i.e.,
    ``{ClassName: {key1: value1, key2: value2, ...}}``.

    :param cutoff: Cutoff radius.
    :param max_angular: Maximum angular momentum to consider.
    :param radial: Radial expansion specification.
    :param angular: Type of angular expansion
        (supported: "SphericalHarmonics", "SolidHarmonics").
    :param species: Species embedding specification.
    :param cutoff_function: Cutoff function specification.
    """

    def __init__(
        self,
        cutoff: float,
        max_angular: int,
        radial: dict,
        angular: str,
        species: dict,
        cutoff_function: dict,
    ) -> None:
        super().__init__()

        self.spec = {
            "cutoff": cutoff,
            "max_angular": max_angular,
            "radial": radial,
            "angular": angular,
            "species": species,
            "cutoff_function": cutoff_function,
        }

        self.calculator = SphericalExpansion(**self.spec)

        l_to_treat = list(range(self.calculator.max_angular + 1))
        self.n_per_l = self.calculator.radial.n_per_l

        n_species = (
            species["Alchemical"]["pseudo_species"]
            if "Alchemical" in species
            else len(species["Orthogonal"]["species"])
        )
        self.shape = sum(self.n_per_l[ell] ** 2 * n_species**2 for ell in l_to_treat)
        self.legacy = "Orthogonal" in species

        # number of components times radial channels for each angular channel
        self.sizes = [(2 * ell + 1) * self.n_per_l[ell] for ell in l_to_treat]

        # Cache Labels for TensorMap construction (avoid per-forward allocations)
        self.register_buffer(
            "_property_labels",
            Labels(
                names=["property"],
                values=torch.arange(self.shape).unsqueeze(1),
            ),
            persistent=False,
        )
        self.register_buffer(
            "_modern_keys",
            Labels(
                names=["_"],
                values=torch.tensor([[0]], dtype=torch.int32),
            ),
            persistent=False,
        )

    def forward(
        self,
        R_ij: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
        species: torch.Tensor,
        structures: torch.Tensor,
        centers: torch.Tensor,
    ) -> TensorMap:
        """Computes the soap power spectrum.

        Since we don't want to be in charge of computing displacements, we take an
        already-computed graph of ``R_ij``, ``i``, and ``j``, as well as center atom
        ``species``. From this perspective, a batch is just a very big graph with many
        disconnected subgraphs, the spherical expansion doesn't need to know the
        difference.

        However, ``metatensor`` output is expected to contain more information, so if
        our input is a big "batch" graph, we need some additional information to keep
        track of which nodes in the big graph belong to which original structure
        (``structures``) and which atom in each structure is which (``centers``).

        For a single-structure graph, this would be just zeros for ``structures`` and
        ``torch.arange(n_atoms)`` for ``centers``. For a two-structure graph, it would
        be a block of zeros and a block of ones for ``structures``, and then a range
        going up to ``n_atoms_0`` and then a range going up to ``n_atoms_1`` for
        ``centers``.

        Note that we take the center species to consider from the input species, so if
        a given graph doesn't contain a given center species, it will also not appear in
        the output.

        :param R_ij: Interatomic displacements of shape ``[pair, 3]``, using the
            convention ``R_ij = R_j - R_i``.
        :param i: Center atom indices of shape ``[pair]``.
        :param j: Neighbour atom indices of shape ``[pair]``.
        :param species: Atomic species of shape ``[center]``, indicating the species of
            the atoms indexed by ``i`` and ``j``.
        :param structures: Structure indices of shape ``[center]``, indicating which
            structure each atom belongs to.
        :param centers: Center atom indices of shape ``[center]``, indicating which atom
            in each structure a given node in the graph is supposed to be.

        :return: SOAP power spectrum, a ``TensorMap``.
        """
        # R_ij: [pair, 3]
        # i: [pair]
        # j: [pair]
        # species: [center]
        # structures: [center]
        # centers: [center]

        distances = compute_distance(R_ij)
        cutoff = self.calculator.cutoff_fn(distances).unsqueeze(1)
        radial = self.calculator.radial(distances)
        angular = self.calculator.angular(R_ij)

        # The species embedding is linear, so it is applied after summing the
        # neighbors of each species, which are far fewer than the pairs.
        unique_species, species_index = torch.unique(species, return_inverse=True)
        n_centers, n_species = species.shape[0], unique_species.shape[0]
        center_and_species = i * n_species + species_index[j]
        expansion = torch.concatenate(
            [
                torch.zeros(
                    (n_centers * n_species, self.sizes[ell]),
                    dtype=r.dtype,
                    device=r.device,
                ).index_add_(
                    0,
                    center_and_species,
                    (angular[ell].unsqueeze(2) * (r * cutoff).unsqueeze(1)).flatten(1),
                )
                for ell, r in enumerate(radial)
            ],
            dim=1,
        )  # [(center, species), (l, m, n)]
        expansion = torch.einsum(
            "sax,ac->sxc",
            expansion.reshape(n_centers, n_species, expansion.shape[1]),
            self.calculator.species(unique_species).to(expansion.dtype),
        )  # [center, (l, m, n), species channel]

        blocks_from_single_l: list[torch.Tensor] = []
        for ell, tensor in enumerate(expansion.split(self.sizes, dim=1)):
            tensor = tensor.reshape(
                n_centers, 2 * ell + 1, self.n_per_l[ell] * tensor.shape[2]
            )
            blocks_from_single_l.append((tensor.transpose(1, 2) @ tensor).flatten(1))

        output_tensor = torch.concatenate(blocks_from_single_l, dim=1)

        if not self.legacy:
            output_tensor_map = TensorMap(
                keys=self._modern_keys,
                blocks=[
                    TensorBlock(
                        values=output_tensor,
                        samples=Labels(
                            names=["system", "atom"],
                            values=torch.stack([structures, centers], dim=1),
                        ),
                        components=[],
                        properties=self._property_labels,
                    )
                ],
            )
        else:
            unique_center_species = torch.unique(species)
            blocks: list[TensorBlock] = []
            for s in unique_center_species:
                mask = species == s
                block = TensorBlock(
                    values=output_tensor[mask],
                    samples=Labels(
                        names=["system", "atom"],
                        values=torch.stack([structures[mask], centers[mask]], dim=1),
                    ),
                    components=[],
                    properties=self._property_labels,
                )
                blocks.append(block)
            output_tensor_map = TensorMap(
                keys=Labels(
                    names=["center_type"],
                    values=unique_center_species.unsqueeze(1),
                ),
                blocks=blocks,
            )
        return output_tensor_map
