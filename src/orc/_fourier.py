"""Independent representatives of real FFT grids."""

from functools import lru_cache
from itertools import product

import torch


def _packed_conjugates(shape):
    # Only the zero and Nyquist planes store both conjugate partners.
    packed = (*shape[:-1], shape[-1] // 2 + 1)
    coordinates = list(product(*(range(size) for size in packed)))
    lookup = {point: flat for flat, point in enumerate(coordinates)}
    conjugates, real_bins = [], []
    for flat, point in enumerate(coordinates):
        partner = tuple(-k % n for k, n in zip(point, shape, strict=True))
        other = lookup.get(partner)
        conjugates.append(flat if other is None else min(flat, other))
        real_bins.append(other == flat)
    reflected = [flat != canonical for flat, canonical in enumerate(conjugates)]
    return packed, torch.tensor(conjugates), torch.tensor(reflected), torch.tensor(real_bins)


@lru_cache(maxsize=256)
def _orbit_indices(shape, device):
    packed, canonical, reflected, real_bins = _packed_conjugates(shape)
    representatives, restore = canonical.unique(sorted=True, return_inverse=True)
    signs = torch.where(real_bins, 0.0, torch.where(reflected, -1.0, 1.0))
    real_representatives = real_bins[representatives].nonzero().flatten()
    return packed, *(t.to(device) for t in (representatives, real_representatives, restore, signs))


def phase_weights(pairing, phases):
    """Normalize the alignment scores within each frequency pair."""
    q = pairing.clamp_min(0)
    scale = (q.square().sum(dim=1, keepdim=True) * (2 / phases)).sqrt()
    return q / scale.clamp_min(1e-30)


def _decode_independent(bins):
    dc, axial_x, axial_y, diagonal_plus, diagonal_minus = bins.unbind(dim=-3)
    x = torch.stack((dc.real, axial_x, axial_y, diagonal_plus, axial_y.conj(), diagonal_minus))
    frequencies = x.movedim(0, -1).unflatten(-1, (3, 2))
    return torch.fft.irfft2(frequencies, s=(3, 3), norm="ortho").contiguous()
