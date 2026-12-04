"""Adjust the DC component at fixed physical RMS."""

import torch

from ._packed import _parallel_tap_sums


def nonnegative_ac_scale(a, b, c, target):
    """Solve A*s²+2*B*s+C=target with the nonnegative root nearest one."""
    gap = c - target
    discriminant = b.square() - a * gap
    numerical_slack = 8 * torch.finfo(a.dtype).eps * (b.square() + (a * gap).abs())
    square_root = discriminant.clamp_min(0).sqrt()
    q = -b - torch.copysign(square_root, b)
    nonzero = q != 0
    root1 = q / torch.where(a > 0, a, 1.0)
    root2 = torch.where(nonzero, gap / torch.where(nonzero, q, 1.0), 0.0)
    valid1, valid2 = root1 >= 0, root2 >= 0
    choose_first = valid1 & (~valid2 | ((root1 - 1).abs() <= (root2 - 1).abs()))
    nondegenerate = (a > 0) & (discriminant >= -numerical_slack) & (valid1 | valid2)
    constant = (a == 0) & (b == 0) & (gap.abs() <= 8 * torch.finfo(a.dtype).eps * target)
    scale = torch.where(nondegenerate, torch.where(choose_first, root1, root2), 1.0)
    return scale, nondegenerate | constant


@torch.no_grad()
def packed_fixed_dc_boost(taps, counts, energy_plan, owners, *, gain):
    """Apply DC gain and rescale the remaining frequencies together."""

    def layer_sum(values):
        return (counts * _parallel_tap_sums(values, energy_plan)).sum(dim=(-2, -1))

    dc = taps.mean(dim=(-2, -1), keepdim=True)
    target = layer_sum(taps.square())
    dc_energy = counts.sum(dim=(-2, -1)) * _parallel_tap_sums(dc.square(), energy_plan).flatten()
    stock_dc_cross = layer_sum(taps * dc)
    ac_energy = (target - 2 * stock_dc_cross + dc_energy).clamp_min(0)
    cross = gain * (stock_dc_cross - dc_energy)
    scale, feasible = nonnegative_ac_scale(ac_energy, cross, gain**2 * dc_energy, target)
    packed_scale = scale.index_select(0, owners)[:, None, None]
    packed_gain = (
        gain.index_select(0, owners)[:, None, None] if isinstance(gain, torch.Tensor) else gain
    )
    candidate = torch.addcmul((packed_gain - packed_scale) * dc, packed_scale, taps)
    residual = (layer_sum(candidate.square()) - target).abs()
    feasible = feasible & (residual <= 2e-5 * target)
    if isinstance(gain, torch.Tensor):
        stock = gain == 1
        candidate = torch.where(stock.index_select(0, owners)[:, None, None], taps, candidate)
        feasible = feasible | stock
        scale = torch.where(stock, 1, scale)
    return (
        torch.where(feasible.index_select(0, owners)[:, None, None], candidate, taps),
        scale,
        feasible,
    )
