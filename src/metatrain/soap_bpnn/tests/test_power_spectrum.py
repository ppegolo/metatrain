import subprocess
import sys

import torch
from sphericart.torch import _lib_path

from metatrain.soap_bpnn.modules.power_spectrum import SoapPowerSpectrum


def test_exported_gradients(tmp_path):
    """The gradients of the scripted power spectrum are correct in a process that loads
    the operators of ``sphericart`` without its Python package, as LAMMPS does."""
    torch.manual_seed(0)
    module = SoapPowerSpectrum(
        cutoff=5.0,
        max_angular=3,
        radial={"LaplacianEigenstates": {"max_radial": 4}},
        angular="SphericalHarmonics",
        species={"Alchemical": {"pseudo_species": 4, "total_species": 2}},
        cutoff_function={"ShiftedCosine": {"width": 0.5}},
    ).to(torch.float64)

    i, j = torch.where(~torch.eye(5, dtype=torch.bool))
    R_ij = 2.0 * torch.randn(len(i), 3, dtype=torch.float64)
    centers = torch.arange(5, dtype=torch.int32)
    inputs = (R_ij, i, j, torch.tensor([0, 1, 1, 0, 1]), 0 * centers, centers)

    R_ij.requires_grad_(True)
    (module(*inputs).block().values ** 2).sum().backward()

    torch.jit.script(module).save(tmp_path / "module.pt")
    torch.save([x.detach() for x in inputs], tmp_path / "inputs.pt")
    script = f"""
import torch
import metatensor.torch
torch.ops.load_library({_lib_path()!r})
inputs = torch.load("inputs.pt")
inputs[0].requires_grad_(True)
module = torch.jit.load("module.pt")
(module(*inputs).block().values ** 2).sum().backward()
torch.save(inputs[0].grad, "gradients.pt")
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)
    torch.testing.assert_close(torch.load(tmp_path / "gradients.pt"), R_ij.grad)
