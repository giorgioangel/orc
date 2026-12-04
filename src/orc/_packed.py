"""Pack ungrouped 3×3 weights for shared Fourier and PE5 operations."""

import math
from collections import defaultdict
from functools import lru_cache, partial
from itertools import accumulate, groupby

import torch

from ._fourier import _decode_independent, phase_weights
from ._pe5 import polar_express


def _buckets(shapes):
    wide = [tuple(sorted(shape)) for shape in shapes]
    rows = max(r for r, _ in wide)
    cols = max(c for _, c in wide)
    # Estimate rectangular updates and the smaller Gram square.
    padded = len(wide) * rows**2 * (2 * cols + rows)
    unpadded = sum(r**2 * (2 * c + r) for r, c in wide)
    if padded <= 3 * unpadded:
        return (tuple(range(len(wide))),)
    buckets = defaultdict(list)
    for i, (r, c) in enumerate(wide):
        buckets[r, (c - 1).bit_length()].append(i)
    return tuple(tuple(layers) for layers in buckets.values())


@lru_cache(maxsize=64)
def _packing_plan(shapes, device, routes):
    sizes = tuple(math.prod(shape) for shape in shapes)
    starts = tuple(accumulate(sizes, initial=0))
    sentinel = sum(sizes)
    restore = torch.empty(sentinel, dtype=torch.long, device="cpu")
    offset = 0
    specs = []
    # Padding must preserve each layer's channel route.
    buckets = tuple(
        part
        for bucket in _buckets(shapes)
        for route in (False, True)
        if (part := tuple(i for i in bucket if routes[i] == route))
    )
    for bucket in buckets:
        rows = max(min(shapes[i]) for i in bucket)
        cols = max(max(shapes[i]) for i in bucket)
        gather = torch.full((len(bucket), rows, cols), sentinel, dtype=torch.long, device="cpu")
        base = torch.arange(rows * cols, dtype=torch.long, device="cpu").reshape(rows, cols)
        for j, i in enumerate(bucket):
            out, inc = shapes[i]
            short, long = min(out, inc), max(out, inc)
            points = torch.arange(sizes[i], dtype=torch.long, device="cpu").reshape(out, inc)
            oriented = points.T if out > inc else points
            gather[j, :short, :long] = oriented + starts[i]
            original = base[:short, :long]
            if out > inc:
                original = original.T
            restore[starts[i] : starts[i] + sizes[i]] = (
                original.flatten() + offset + j * rows * cols
            )
        specs.append((gather.flatten().to(device=device, non_blocking=True), *gather.shape))
        offset += gather.numel()
    return sizes, tuple(specs), restore.to(device=device, non_blocking=True)


@lru_cache(maxsize=64)
def _rms_indices(sizes, dimensions, device):
    lengths = torch.tensor(sizes, device="cpu")
    owners = torch.arange(len(sizes), device="cpu").repeat_interleave(
        lengths, output_size=sum(sizes)
    )
    dimension = torch.tensor(dimensions, dtype=torch.float32, device="cpu")
    return tuple(
        value.to(device=device, non_blocking=True) for value in (lengths, owners, dimension)
    )


@lru_cache(maxsize=64)
def _parallel_tap_plan(sizes):
    runs = tuple((size, sum(1 for _ in group)) for size, group in groupby(sizes))
    return tuple(size * layers for size, layers in runs), runs


def _parallel_tap_sums(squared, plan):
    splits, runs = plan
    totals = [
        block.reshape(layers, size, *squared.shape[1:]).sum(dim=1)
        for block, (size, layers) in zip(squared.split(splits), runs, strict=True)
    ]
    return totals[0] if len(totals) == 1 else torch.cat(totals)


def _two_phase_from_complex(source, polar_map):
    """Apply the weighted real split to the five independent frequencies."""
    ac = torch.view_as_real(source[1:]).movedim(-1, 1).flatten(0, 1)
    views = torch.cat((source[:1].real, ac))
    mapped = polar_map(views, 5)
    score = (views[1:] * mapped[1:]).sum((-2, -1)).unflatten(0, (4, 2))
    weights = phase_weights(score, 2).flatten(0, 1)
    ac = (mapped[1:] * weights[..., None, None]).unflatten(0, (4, 2))
    real, imaginary = ac.unbind(1)
    return torch.cat((mapped[:1].to(source.dtype), torch.complex(real, imaginary)))


class _PackedPolar:
    def __init__(self, weights, cutoff, fast_kernels):
        device = weights[0].device
        shapes = tuple(tuple(w.shape[:2]) for w in weights)
        routes = tuple(min(shape) >= cutoff for shape in shapes)
        self.sizes, self.specs, self.restore = _packing_plan(shapes, device, routes)
        self.positive = torch.tensor([0, 1, 2, 3, 5], dtype=torch.long, device=device)
        self.sentinel = torch.zeros((1, 3, 3), dtype=torch.float32, device=device)
        self.fast_kernels = fast_kernels
        self.real_buckets = tuple(min(rows, cols) >= cutoff for _, _, rows, cols in self.specs)

    def spectrum(self, values):
        packed = torch.cat((*[value.flatten(0, 1) for value in values], self.sentinel))
        return (
            torch.fft.rfft2(packed, norm="ortho")
            .flatten(1)
            .index_select(-1, self.positive)
            .mT.contiguous()
        )

    def mapped(self, bins, *, dc_gain=1.0):
        """Apply the polar map to each independent frequency."""
        packed = []
        fast = self.fast_kernels
        polar_map = polar_express if fast is None else partial(fast.matrix_polar, dc_gain=dc_gain)
        for (indices, layers, rows, cols), real in zip(self.specs, self.real_buckets, strict=True):
            source = bins.index_select(-1, indices).reshape(5, layers, rows, cols)
            mapped = _two_phase_from_complex(source, polar_map) if real else polar_map(source, 5)
            packed.append(mapped.flatten(1))
        merged = packed[0] if len(packed) == 1 else torch.cat(packed, dim=-1)
        return merged.index_select(-1, self.restore)

    @staticmethod
    def decode(bins):
        return _decode_independent(bins.unsqueeze(-1)).squeeze(1)
