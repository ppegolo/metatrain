from typing import Dict, List, Optional

import torch

from .layers import EquivariantRMSNorm
from .layers import Linear as SingleLinear
from .layers import LinearList as Linear
from .tensor_product import couple_features_all, tensor_product, uncouple_features_all


class CGIterator(torch.nn.Module):
    """High-level CG iterator that chains multiple CG iterations."""

    def __init__(self, k_max_l, number_of_iterations, expansion_ratio: int = 2):
        super().__init__()
        self.number_of_iterations = number_of_iterations

        # CG iterations
        cg_iterations = []
        for _ in range(number_of_iterations):
            cg_iterations.append(CGIteration(k_max_l, expansion_ratio=expansion_ratio))
        self.cg_iterations = torch.nn.ModuleList(cg_iterations)

    def forward(
        self, features: List[torch.Tensor], U_dict: Dict[int, torch.Tensor]
    ) -> List[torch.Tensor]:
        for iterator in self.cg_iterations:
            features = iterator(features, U_dict)
        return features


class CGIteration(torch.nn.Module):
    """A single Clebsch-Gordan-like iteration.

    Implements RMSNorm -> linear -> tensor product -> linear -> skip connection.
    """

    def __init__(self, k_max_l, expansion_ratio: int = 2):
        super().__init__()
        self.linear_in = Linear(k_max_l, expansion_ratio=expansion_ratio)
        self.rmsnorm = EquivariantRMSNorm(k_max_l)
        self.linear_out = Linear(
            [expansion_ratio * k for k in k_max_l],
            expansion_ratio=1.0 / expansion_ratio,
        )

    def forward(
        self,
        features: List[torch.Tensor],
        U_dict: Dict[int, torch.Tensor],
    ) -> List[torch.Tensor]:
        features_in = features
        features = self.rmsnorm(features)
        features = self.linear_in(features, U_dict)
        features = tensor_product(features, features)
        features = self.linear_out(features, U_dict)
        features_out = [f1 + fo for f1, fo in zip(features_in, features, strict=True)]
        return features_out


class GatedFeedForward(torch.nn.Module):
    """Per-atom feed-forward block, in the coupled basis: a linear expansion of every
    order, SiLU on the scalars and, on the orders above 0, sigmoid gates computed from
    the scalars, then a linear projection, starting at zero, added to the input."""

    def __init__(self, k_max_l: List[int], expansion_ratio: int = 2) -> None:
        super().__init__()
        self.k_max_l = k_max_l
        self.l_max = len(k_max_l) - 1
        self.padded_l_list = [2 * ((l + 1) // 2) for l in range(self.l_max + 1)]  # noqa: E741
        self.rmsnorm = EquivariantRMSNorm(k_max_l)
        self.orders = torch.nn.ModuleList(
            [
                GatedOrder(k, expansion_ratio * k, k_max_l[0] if l > 0 else None)
                for l, k in enumerate(k_max_l)  # noqa: E741
            ]
        )

    def forward(
        self, features: List[torch.Tensor], U_dict: Dict[int, torch.Tensor]
    ) -> List[torch.Tensor]:
        coupled = couple_features_all(
            self.rmsnorm(features), U_dict, self.l_max, self.padded_l_list
        )
        scalars = coupled[0][:, 0]
        out: List[torch.Tensor] = []
        for l, order in enumerate(self.orders):  # noqa: E741
            out.append(order(coupled[l], scalars))
        out = uncouple_features_all(
            out, self.k_max_l, U_dict, self.l_max, self.padded_l_list
        )
        return [f + o for f, o in zip(features, out, strict=True)]


class GatedOrder(torch.nn.Module):
    """The feed-forward block of one order: [N, 2l + 1, k] -> [N, 2l + 1, k], gated by
    the scalars [N, k_scalars] if ``k_scalars`` is given, with SiLU otherwise."""

    def __init__(self, k: int, width: int, k_scalars: Optional[int]) -> None:
        super().__init__()
        self.linear_in = SingleLinear(k, width)
        self.gate: Optional[SingleLinear] = (
            None if k_scalars is None else SingleLinear(k_scalars, width)
        )
        self.linear_out = SingleLinear(width, k)
        self.linear_out.linear_layer.weight.data.zero_()

    def forward(self, x: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        h = self.linear_in(x)
        gate = self.gate
        if gate is None:
            h = torch.nn.functional.silu(h)
        else:
            h = h * torch.sigmoid(gate(scalars)).unsqueeze(1)
        return self.linear_out(h)


class NoFeedForward(torch.nn.Module):
    """The identity on the features, in place of a ``GatedFeedForward``."""

    def forward(
        self, features: List[torch.Tensor], U_dict: Dict[int, torch.Tensor]
    ) -> List[torch.Tensor]:
        return features
