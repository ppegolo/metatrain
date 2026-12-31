import pytest
import torch

from metatrain.soap_bpnn.modules.power_spectrum import SoapPowerSpectrum


@pytest.mark.parametrize(
    "embedding, types",
    [
        ({"Alchemical": {"pseudo_species": 4, "total_species": 3}}, [0, 1, 2]),
        ({"Orthogonal": {"species": [1, 6, 8]}}, [1, 6, 8]),
    ],
)
def test_spherical_expansion(embedding, types):
    """The power spectrum and its derivatives match those obtained from the spherical
    expansion of ``torch-spex``, including for a center without neighbors."""
    torch.manual_seed(0)
    module = SoapPowerSpectrum(
        cutoff=5.0,
        max_angular=3,
        radial={"LaplacianEigenstates": {"max_radial": 4}},
        angular="SphericalHarmonics",
        species=embedding,
        cutoff_function={"ShiftedCosine": {"width": 0.5}},
    ).to(torch.float64)

    n_centers = 7
    species = torch.tensor(types)[torch.tensor([0, 1, 2, 1, 0, 2, 0])]
    i, j = torch.where(~torch.eye(n_centers - 1, dtype=torch.bool))
    R_ij = 2.0 * torch.randn(len(i), 3, dtype=torch.float64)
    R_ij.requires_grad_(True)

    centers = torch.arange(n_centers, dtype=torch.int32)
    output = module(R_ij, i, j, species, torch.zeros_like(centers), centers)
    if module.legacy:
        values = torch.zeros(n_centers, module.shape, dtype=torch.float64)
        for key, block in output.items():
            values[species == key["center_type"]] = block.values
    else:
        values = output.block().values

    reference = torch.concatenate(
        [
            torch.einsum("smnc,smNC->sncNC", c, c).flatten(1)
            for c in module.calculator(R_ij, i, j, species)
        ],
        dim=1,
    )
    torch.testing.assert_close(values, reference)

    weights = torch.randn_like(reference)
    inputs = [R_ij, *module.parameters()]
    gradients, reference_gradients = (
        torch.autograd.grad((weights * x).sum(), inputs) for x in (values, reference)
    )
    for gradient, reference_gradient in zip(
        gradients, reference_gradients, strict=True
    ):
        torch.testing.assert_close(gradient, reference_gradient)
