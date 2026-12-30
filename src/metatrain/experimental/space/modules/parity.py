"""Exact inversion equivariance by tying weights.

Every channel group of the features is split into two halves, and the weights are tied
so that inverting a structure swaps the halves: the uncoupled (matrix) features of the
inverted structure are those of the original one with the halves swapped. Each tied
weight ``W`` satisfies ``W[i, j] = s W[rows[i], cols[j]]``, with ``rows`` and ``cols``
the half swaps of its output and input channels (or no permutation) and the sign
``s``: -1 on the radial functions of odd orders, which turns the spherical harmonics
of the second half into those of the inverted edge, and the parity of the target on
the last layers. In the basis of the half sums and differences, the features are
parity-even and parity-odd, and the tied linear layers are block-diagonal in them.
"""

from typing import List, Optional, Tuple

import torch


Tie = Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], int]


def half_swap(sizes: List[int], device: torch.device) -> torch.Tensor:
    """The permutation swapping the two halves of each of consecutive blocks."""
    index: List[int] = []
    start = 0
    for size in sizes:
        if size % 2 != 0:
            raise ValueError(
                "inversion_equivariant needs an even number of channels in every "
                f"group, got {size}"
            )
        half = size // 2
        index += list(range(start + half, start + size)) + list(
            range(start, start + half)
        )
        start += size
    return torch.tensor(index, dtype=torch.long, device=device)


def _transform(
    t: torch.Tensor, rows: Optional[torch.Tensor], cols: Optional[torch.Tensor], s: int
) -> torch.Tensor:
    if rows is not None:
        t = t[rows]
    if cols is not None:
        t = t[:, cols]
    return s * t


def ties(model) -> List[Tie]:
    """The tied parameters of a :class:`BaseModel` with ``inversion_equivariant``."""
    device = model.species_to_species_index.device
    k = list(model.k_max_l) + [0]
    l_max = model.l_max
    groups = [k[g] - k[g + 1] for g in range(l_max + 1)]

    def group(g: int) -> torch.Tensor:
        return half_swap([groups[g]], device)

    def halves(n: int) -> torch.Tensor:
        return half_swap([n], device)

    # coupled order l, as consumed by ``split_up_features`` (group l_max first) and as
    # produced by ``couple_features_all`` (group l first)
    def consumed(l: int) -> torch.Tensor:  # noqa: E741
        return half_swap(groups[l:][::-1], device)

    def produced(l: int) -> torch.Tensor:  # noqa: E741
        return half_swap(groups[l:], device)

    out: List[Tie] = []

    def linear(layer, rows, cols, s: int = 1) -> None:
        out.append((layer.linear_layer.weight, rows, cols, s))

    def radial(mlp) -> None:
        for l in range(l_max + 1):  # noqa: E741
            linear(mlp.radial_mlps[str(l)][-1], consumed(l), None, (-1) ** l)

    def uncoupled_norm(norm) -> None:
        for g, block in enumerate(norm.rmsnorms):
            out.append((block.weight, group(g), None, 1))

    # linear layers of the uncoupled groups, out of the groups or into them
    def linear_list(layers, into_groups: bool) -> None:
        for g, layer in enumerate(layers.linears):
            if into_groups:
                linear(layer, group(g), halves(layer.linear_layer.in_features))
            else:
                linear(layer, halves(layer.linear_layer.out_features), group(g))

    def cg_iterator(iterator) -> None:
        for iteration in iterator.cg_iterations:
            uncoupled_norm(iteration.rmsnorm)
            linear_list(iteration.linear_in, into_groups=False)
            linear_list(iteration.linear_out, into_groups=True)

    def feed_forward(ff) -> None:
        if not hasattr(ff, "orders"):
            return
        uncoupled_norm(ff.rmsnorm)
        for l, order in enumerate(ff.orders):  # noqa: E741
            width = order.linear_in.linear_layer.out_features
            linear(order.linear_in, halves(width), produced(l))
            if order.gate is not None:
                linear(order.gate, halves(width), produced(0))
            linear(order.linear_out, consumed(l), halves(width))

    out.append((model.center_embedder.weight, None, consumed(0), 1))
    if model.system_conditioning is not None:
        gate = model.system_conditioning.project[-1]
        out.append((gate.weight, consumed(0), None, 1))
        out.append((gate.bias, consumed(0), None, 1))

    imp = model.invariant_message_passer
    radial(imp.radial_basis_mlp)
    out.append((imp.rmsnorm.weight, consumed(0), None, 1))
    for l, layer in enumerate(imp.linear_in):  # noqa: E741
        linear(layer, consumed(l), consumed(0))
    for l, layer in enumerate(imp.linear_out):  # noqa: E741
        linear(layer, consumed(l), consumed(l))

    cg_iterator(model.cg_iterator)
    feed_forward(model.gated_ff)
    for mp, cg, ff in zip(
        model.equivariant_message_passers,
        model.generalized_cg_iterators,
        model.gated_ffs,
        strict=True,
    ):
        radial(mp.radial_basis_mlp)
        uncoupled_norm(mp.rmsnorm)
        linear_list(mp.linear_in, into_groups=False)
        linear_list(mp.linear_out, into_groups=False)
        cg_iterator(cg)
        feed_forward(ff)

    for name, last_layers in model.last_layers.items():
        head = model.heads[name]
        layers = [m for m in head.modules() if hasattr(m, "linear_layer")]
        for i, layer in enumerate(layers):
            rows = (
                produced(0)
                if i == len(layers) - 1
                else halves(layer.linear_layer.out_features)
            )
            cols = produced(0) if i == 0 else halves(layer.linear_layer.in_features)
            linear(layer, rows, cols)

        features = [produced(l) for l in range(l_max + 1)]  # noqa: E741
        if name in model.product_features:
            for products in model.product_features[name].products:
                sizes = []
                for product in products:
                    n = product.linear_1.linear_layer.out_features
                    linear(product.linear_1, halves(n), produced(product.l1))
                    linear(product.linear_2, halves(n), produced(product.l2))
                    sizes.append(n)
                features.append(half_swap(sizes, device))
        for l_string, layer in last_layers.items():
            parity = model.output_parities[name][l_string]
            linear(layer, None, features[int(l_string)], parity)
    return out


def initialize_(model) -> None:
    """Tie the parameters by copying one of every pair of tied entries onto the other,
    which keeps the distribution of the initialization."""
    with torch.no_grad():
        for p, rows, cols, s in ties(model):
            index = torch.arange(p.numel(), device=p.device).reshape(p.shape)
            partner = _transform(index, rows, cols, 1)
            p.copy_(torch.where(index <= partner, p, _transform(p, rows, cols, s)))
    symmetrize_(model)


def symmetrize_(model) -> None:
    """Project the parameters onto the tied ones."""
    with torch.no_grad():
        for p, rows, cols, s in ties(model):
            p.copy_(0.5 * (p + _transform(p, rows, cols, s)))


def symmetrize_gradients_(model) -> None:
    """Project the gradients of the parameters onto the tied ones."""
    with torch.no_grad():
        for p, rows, cols, s in ties(model):
            if p.grad is not None:
                p.grad.copy_(0.5 * (p.grad + _transform(p.grad, rows, cols, s)))
