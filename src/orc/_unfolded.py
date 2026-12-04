"""Unfolded Muon with physical RMS scaling."""

import torch

from ._optimizer import MOMENTUM, TARGET_RMS, Orc, _channel_layout, _physical_scale
from ._pe5 import PE_COEFFS, _pe_factor, _wide, _work, ieee_fp32, polar_express


def _fold_tail(z, identity):
    gram = z @ z.mH
    a, b, c = PE_COEFFS[2]
    factor = a * identity + b * gram + (c * gram) @ gram
    product = factor
    for a, b, c in PE_COEFFS[3:]:
        # If z_next = factor @ z, its Gram is factor @ gram @ factor.mH.
        gram = (factor @ gram) @ factor.mH
        factor = a * identity + b * gram + (c * gram) @ gram
        product = factor @ product
    return product @ z


def _unfolded_polar_express(x):
    """Apply Polar Express, folding the tail for wide matrices."""
    rows, cols = sorted(x.shape[-2:])
    # Folding three stages trades four rectangular GEMMs for six square GEMMs.
    if rows <= 1 or 2 * cols <= 3 * rows:
        return polar_express(x, rank_one_shortcut=True)

    with ieee_fp32():
        z, tall = _wide(_work(x))
        z = z / (1.01 * torch.linalg.vector_norm(z, dim=(-2, -1), keepdim=True) + 1e-7)
        # Evaluate the first two stages directly to limit rounding error.
        for a, b, c in PE_COEFFS[:2]:
            z = a * z + _pe_factor(z, b, c) @ z
        identity = torch.eye(rows, device=z.device, dtype=z.dtype)
        z = _fold_tail(z, identity)
        return z.mH if tall else z


class _PackedUnfolded:
    def __init__(self, geometries):
        self.geometries = geometries

    def directions(self, sources, target, dc_gain):
        directions = []
        for source, geometry in zip(sources, self.geometries, strict=True):
            direction = _unfolded_polar_express(source.flatten(1)).reshape_as(source)
            directions.append(direction * (target * geometry.scale(direction)))
        return directions


class UnfoldedMuon(Orc):
    """Apply Polar Express to each group's flattened convolution patch matrix.

    Observe input/output geometry during training and graft each direction to
    the target physical RMS. Use auxiliary AdamW for other parameters.
    """

    def __init__(
        self,
        layers,
        *,
        lr,
        momentum=MOMENTUM,
        nesterov=True,
        target=TARGET_RMS,
        weight_decay=0.0,
        graph_replay=False,
    ):
        super().__init__(
            layers,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            target=target,
            weight_decay=weight_decay,
            graph_replay=graph_replay,
        )

    def _make_packed_plan(self, weights, geometries, cutoff):
        return _PackedUnfolded(geometries)

    def _generic_directions(self, batch, sources, cutoff):
        directions = []
        for source, (weight, group, layout, observed) in zip(sources, batch, strict=True):
            grouped = _channel_layout(source, *layout)
            direction = _unfolded_polar_express(grouped.flatten(2)).reshape_as(grouped)
            direction = direction * (group["target"] * _physical_scale(direction, observed))
            if layout[1]:
                direction = direction.transpose(1, 2)
            directions.append(direction.reshape_as(weight))
        return directions
