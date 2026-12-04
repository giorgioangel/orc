"""Finite-convolution RMS for inputs with identity second moment.

For convolution T with N scalar outputs, RMS is ||T||_F / sqrt(N).
Cache tap-use counts for zero padding and axis factors for copied boundaries.
Evaluate energy in FP32, with dense Gram factorizations cached in FP64.
"""

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache

import torch
from torch import nn


def axis_tap_counts(input_size, output_size, kernel_size, *, stride=1, padding_left=0, dilation=1):
    """Count valid uses of each tap with zero padding."""
    if min(input_size, output_size, kernel_size, stride, dilation) < 1 or padding_left < 0:
        raise ValueError("Sizes, stride and dilation must be positive; padding nonnegative")
    offsets = padding_left - dilation * torch.arange(kernel_size, dtype=torch.int64)
    lower = (-torch.div(-offsets, stride, rounding_mode="floor")).clamp_min(0)
    upper = torch.div(input_size - 1 + offsets, stride, rounding_mode="floor")
    return (upper.clamp_max(output_size - 1) - lower + 1).clamp_min(0)


def boundary_axis_gram(
    input_size,
    output_size,
    kernel_size,
    *,
    stride=1,
    padding_left=0,
    dilation=1,
    mode="reflect",
):
    """Count taps that share an input at each output site."""
    axis_tap_counts(
        input_size,
        output_size,
        kernel_size,
        stride=stride,
        padding_left=padding_left,
        dilation=dilation,
    )
    if mode not in ("reflect", "replicate", "circular", "zeros"):
        raise ValueError("Expected reflect, replicate, circular or zeros boundary")
    if mode == "reflect" and input_size == 1:
        raise ValueError("Reflection requires at least two input sites")
    taps = dilation * torch.arange(kernel_size, dtype=torch.int64) - padding_left
    gram = torch.zeros(kernel_size, kernel_size, dtype=torch.int64)
    # Accumulate one output site's tap indices at a time.
    for q in range(output_size):
        index = stride * q + taps
        valid = (index >= 0) & (index < input_size)
        if mode == "reflect":
            folded = index.remainder(2 * (input_size - 1))
            index = torch.minimum(folded, 2 * (input_size - 1) - folded)
        elif mode == "replicate":
            index = index.clamp(0, input_size - 1)
        elif mode == "circular":
            index = index.remainder(input_size)
        collision = index[:, None] == index[None, :]
        if mode == "zeros":
            collision &= valid[:, None] & valid[None, :]
        gram += collision
    return gram


@dataclass(frozen=True)
class BoundaryAxisFactor:
    """Structured axis Gram factor using prefix/suffix sums or circular residue folding."""

    kind: str
    kernel_size: int
    weights: tuple
    classes: torch.Tensor | None = None
    class_count: int = 0

    def to(self, device=None, dtype=None):
        """Move cached weights and residue indices without rebuilding the factor."""
        return replace(
            self,
            weights=tuple(value.to(device=device, dtype=dtype) for value in self.weights),
            classes=None if self.classes is None else self.classes.to(device=device),
        )

    def apply(self, value, axis):
        """Apply the positive factor along one axis without constructing a dense matrix."""
        value = value.movedim(axis, -1)
        if self.kind == "replicate":
            interior, left, right = self.weights
            value = torch.cat(
                (value * interior, value.cumsum(-1) * left, value.flip(-1).cumsum(-1) * right),
                dim=-1,
            )
        else:
            index = self.classes.expand_as(value)
            folded = value.new_zeros((*value.shape[:-1], self.class_count))
            value = folded.scatter_add_(-1, index, value) * self.weights[0]
        return value.movedim(-1, axis)

    def adjoint(self, value, axis):
        """Apply the transpose of the structured axis factor."""
        value = value.movedim(axis, -1)
        if self.kind == "replicate":
            interior, left, right = self.weights
            a, b, c = value.split(self.kernel_size, dim=-1)
            value = (
                a * interior
                + (b * left).flip(-1).cumsum(-1).flip(-1)
                + (c * right).flip(-1).cumsum(-1)
            )
        else:
            value = value.index_select(-1, self.classes) * self.weights[0]
        return value.movedim(-1, axis)


def boundary_axis_factor(
    input_size,
    output_size,
    kernel_size,
    *,
    stride=1,
    padding_left=0,
    dilation=1,
    mode="replicate",
):
    """Build an exact O(kernel_size) replication/circular axis factor from integer counts."""
    axis_tap_counts(
        input_size,
        output_size,
        kernel_size,
        stride=stride,
        padding_left=padding_left,
        dilation=dilation,
    )
    if mode not in ("replicate", "circular"):
        raise ValueError("Structured factors support replicate or circular boundaries")
    taps = dilation * torch.arange(kernel_size, dtype=torch.int64) - padding_left
    if mode == "circular" or input_size == 1:
        # dr and dr' coincide modulo I iff r-r' is a multiple of I/gcd(d,I).
        # Padding and output shifts relabel physical sites but preserve classes.
        period = input_size // math.gcd(dilation, input_size)
        classes = torch.arange(kernel_size, dtype=torch.int64).remainder(period)
        return BoundaryAxisFactor(
            "circular",
            kernel_size,
            (torch.tensor(output_size, dtype=torch.float64).sqrt(),),
            classes,
            min(period, kernel_size),
        )

    # The left boundary cluster is a prefix; the right cluster is a suffix.
    # tails[l-1] counts output sites whose corresponding cluster has size >=l.
    left_tails = (torch.div(-taps, stride, rounding_mode="floor") + 1).clamp(0, output_size)
    right_start = -torch.div(-(input_size - 1 - taps.flip(0)), stride, rounding_mode="floor")
    right_tails = (output_size - right_start).clamp(0, output_size)
    zero = torch.zeros(1, dtype=torch.int64)
    left_counts = left_tails - torch.cat((left_tails[1:], zero))
    right_counts = right_tails - torch.cat((right_tails[1:], zero))
    lower = (-torch.div(-(1 - taps), stride, rounding_mode="floor")).clamp_min(0)
    upper = torch.div(input_size - 2 - taps, stride, rounding_mode="floor").clamp_max(
        output_size - 1
    )
    interior_counts = (upper - lower + 1).clamp_min(0)
    return BoundaryAxisFactor(
        "replicate",
        kernel_size,
        tuple(count.double().sqrt() for count in (interior_counts, left_counts, right_counts)),
    )


def structured_rms_geometry(axis_factors, output_sites):
    """Cache structured boundary factors for exact O(P) energy at fixed spatial dimension."""
    factors = tuple(axis_factors)
    if (
        not factors
        or output_sites < 1
        or not all(isinstance(factor, BoundaryAxisFactor) for factor in factors)
    ):
        raise ValueError("Expected structured boundary axis factors and positive output-site count")
    return GeometryRMS(
        tuple(factor.kernel_size for factor in factors), int(output_sites), factors=factors
    )


def _cpu_tensor(value):
    value = torch.as_tensor(value)
    if value.is_complex():
        raise ValueError("Expected finite real geometry")
    result = value.detach().to(device="cpu", dtype=torch.float64).clone()
    if not torch.isfinite(result).all():
        raise ValueError("Expected finite real geometry")
    return result


def _gram_factor(gram):
    gram = _cpu_tensor(gram)
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1] or not gram.shape[0]:
        raise ValueError("Expected a nonempty square Gram")
    tolerance = 32 * torch.finfo(gram.dtype).eps * gram.shape[0] * gram.abs().amax()
    if not torch.allclose(gram, gram.mT, atol=float(tolerance), rtol=0):
        raise ValueError("Gram must be symmetric positive semidefinite")
    values, vectors = torch.linalg.eigh((gram + gram.mT) / 2)
    if (values < -tolerance).any():
        raise ValueError("Gram must be positive semidefinite")
    # H=F.T F; small negative eigenvalues caused by roundoff are set to zero.
    return gram, values.clamp_min(0).sqrt()[:, None] * vectors.mT


@dataclass
class GeometryRMS:
    """Finite convolution energy for directions in grouped output-first layout."""

    spatial_shape: tuple
    output_sites: int
    counts: torch.Tensor | None = None
    factors: tuple = ()
    _devices: dict = field(default_factory=dict, repr=False)

    def _tensors(self, device):
        key = str(device)
        if key not in self._devices:
            self._devices[key] = (
                None if self.counts is None else self.counts.to(device=device, dtype=torch.float32),
                tuple(f.to(device=device, dtype=torch.float32) for f in self.factors),
            )
        return self._devices[key]

    def _direction(self, direction):
        if (
            direction.ndim != len(self.spatial_shape) + 2
            or tuple(direction.shape[2:]) != self.spatial_shape
            or min(direction.shape[:2]) < 1
            or direction.is_complex()
        ):
            raise ValueError("Expected real [output, input-per-group, *cached spatial shape]")
        return direction.float()

    @torch.no_grad()
    def energy(self, direction):
        """Return the squared Frobenius norm of the finite convolution operator."""
        u = self._direction(direction)
        counts, factors = self._tensors(u.device)
        with torch.autocast(device_type=u.device.type, enabled=False):
            if counts is not None:
                return (u.square() * counts).sum()
            for axis, factor in enumerate(factors, start=2):
                if isinstance(factor, BoundaryAxisFactor):
                    u = factor.apply(u, axis)
                else:
                    u = (u.movedim(axis, -1) @ factor.mT).movedim(-1, axis)
            return u.square().sum()

    @torch.no_grad()
    def metric_action(self, direction):
        """Apply the same positive semidefinite metric used by energy."""
        u = self._direction(direction)
        counts, factors = self._tensors(u.device)
        with torch.autocast(device_type=u.device.type, enabled=False):
            if counts is not None:
                return u * counts
            for axis, factor in enumerate(factors, start=2):
                if isinstance(factor, BoundaryAxisFactor):
                    u = factor.adjoint(factor.apply(u, axis), axis)
                else:
                    u = ((u.movedim(axis, -1) @ factor.mT) @ factor).movedim(-1, axis)
            return u

    @torch.no_grad()
    def scale(self, direction):
        """Return sqrt(N/E), or zero when the measured energy is zero."""
        energy = self.energy(direction)
        safe = torch.where(energy > 0, energy, torch.ones_like(energy))
        scale = (safe / (direction.shape[0] * self.output_sites)).rsqrt()
        return torch.where(energy > 0, scale, torch.zeros_like(scale))


def diagonal_rms_geometry(counts, output_sites):
    """Cache nonnegative spatial use counts for exact O(P) energy in any spatial dimension."""
    counts = _cpu_tensor(counts)
    if counts.ndim < 1 or not all(counts.shape) or (counts < 0).any() or output_sites < 1:
        raise ValueError("Expected nonempty nonnegative counts and positive output-site count")
    return GeometryRMS(tuple(counts.shape), int(output_sites), counts=counts)


def separable_rms_geometry(axis_grams, output_sites):
    """Cache per-axis Gram factors with H = F.T @ F."""
    factors = tuple(_gram_factor(gram)[1] for gram in axis_grams)
    if not factors or output_sites < 1:
        raise ValueError("Expected axis Grams and positive output-site count")
    shape = tuple(factor.shape[1] for factor in factors)
    return GeometryRMS(shape, int(output_sites), factors=factors)


CONV_MODULES = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
TRANSPOSED_CONV_MODULES = (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)


def module_rms_geometry(layer, input_size: tuple, output_size: tuple) -> GeometryRMS:
    """Return cached geometry for observed spatial sizes and output-first directions."""
    transposed = isinstance(layer, TRANSPOSED_CONV_MODULES)
    if not transposed and not isinstance(layer, CONV_MODULES):
        raise TypeError("Expected a PyTorch convolution module")

    kernel_size = layer.kernel_size
    if len(input_size) != len(kernel_size) or len(output_size) != len(kernel_size):
        raise ValueError("Input and output spatial ranks must match the convolution kernel")

    if layer.padding == "same":
        padding_left = tuple(
            dilation * (kernel - 1) // 2
            for kernel, dilation in zip(kernel_size, layer.dilation, strict=True)
        )
    elif layer.padding == "valid":
        padding_left = (0,) * len(kernel_size)
    else:
        padding_left = layer.padding

    # Each transposed tap scatters to q * stride + r * dilation - padding.
    # Use the observed destination size to honor output_size overrides.
    count_input, count_output = (
        (output_size, input_size) if transposed else (input_size, output_size)
    )
    return _cached_geometry(
        count_input,
        count_output,
        kernel_size,
        layer.stride,
        padding_left,
        layer.dilation,
        layer.padding_mode,
        math.prod(output_size),
    )


@lru_cache(maxsize=256)
def _cached_geometry(
    input_size, output_size, kernel_size, stride, padding_left, dilation, mode, output_sites
):
    axes = tuple(
        (i, o, k, {"stride": s, "padding_left": p, "dilation": d})
        for i, o, k, s, p, d in zip(
            input_size, output_size, kernel_size, stride, padding_left, dilation, strict=True
        )
    )
    if mode == "zeros":
        counts = torch.ones((), dtype=torch.int64)
        for i, o, k, settings in axes:
            counts = counts.unsqueeze(-1) * axis_tap_counts(i, o, k, **settings)
        return diagonal_rms_geometry(counts, output_sites)

    if mode in ("replicate", "circular"):
        return structured_rms_geometry(
            (boundary_axis_factor(i, o, k, mode=mode, **settings) for i, o, k, settings in axes),
            output_sites,
        )

    # PyTorch allows a singleton reflection axis when no padding touches it.
    return separable_rms_geometry(
        (
            boundary_axis_gram(i, o, k, mode="zeros" if i == k == 1 else mode, **settings)
            for i, o, k, settings in axes
        ),
        output_sites,
    )
