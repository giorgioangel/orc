"""CUDA Fourier updates for scalar and small channel matrices."""

import math
from functools import cache

import torch

from . import _pe5 as rpe
from ._fourier import _orbit_indices

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


_PE5 = rpe._FLAT_PE_COEFFS[: 3 * rpe.PE_STEPS]


if triton is not None:

    @triton.jit
    def _scalar_bins(
        Source,
        Reps,
        Signs,
        Out,
        PAIRS,
        BINS: tl.constexpr,
        COEFFS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = index < PAIRS * BINS
        freq = index % BINS
        source_bin = index // BINS * BINS + tl.load(Reps + freq)
        sign = tl.load(Signs + freq)
        real = tl.load(Source + 2 * source_bin, valid, 0.0)
        imag = tl.load(Source + 2 * source_bin + 1, valid, 0.0)
        imag = tl.where(sign == 0.0, 0.0, imag)
        norm = tl.sqrt_rn(real * real + imag * imag)
        scale = 1.01 * norm + 1e-7
        value = tl.div_rn(norm, scale)
        gram = value * value
        product = tl.full((BLOCK,), 1.0, tl.float32)
        for i in tl.static_range(0, len(COEFFS), 3):
            a = COEFFS[i]
            b = COEFFS[i + 1]
            c = COEFFS[i + 2]
            factor = a + gram * (b + c * gram)
            product = product * factor
            gram = gram * (factor * factor)
        gain = tl.div_rn(product, scale)
        tl.store(Out + 2 * index, real * gain, valid)
        tl.store(Out + 2 * index + 1, (imag * gain) * sign, valid)

    @triton.jit
    def _map_spectrum(
        Spectrum,
        Output,
        D0: tl.constexpr,
        D1: tl.constexpr,
        D2: tl.constexpr,
        SHORT: tl.constexpr,
        LONG: tl.constexpr,
        TALL: tl.constexpr,
        BLOCK_LONG: tl.constexpr,
        COEFFICIENTS: tl.constexpr,
    ):
        packed_last: tl.constexpr = D2 // 2 + 1
        bins: tl.constexpr = D0 * D1 * packed_last
        program = tl.program_id(0)
        group, frequency = program // bins, program % bins
        k0 = frequency // (D1 * packed_last)
        k1 = frequency // packed_last % D1
        k2 = frequency % packed_last
        boundary = (k2 == 0) | (2 * k2 == D2)
        partner = (((D0 - k0) % D0) * D1 + (D1 - k1) % D1) * packed_last + k2
        representative = tl.where(boundary, tl.minimum(frequency, partner), frequency)
        self_paired = boundary & (partner == frequency)

        i = tl.arange(0, 16)[:, None]
        j = tl.arange(0, BLOCK_LONG)[None, :]
        row, col = i // 2, j // 2
        valid = (row < SHORT) & (col < LONG)
        if TALL:
            matrix_offset = col * SHORT + row
        else:
            matrix_offset = row * LONG + col
        entry = (group * SHORT * LONG + matrix_offset) * bins
        source = Spectrum + 2 * (entry + representative)
        real = tl.load(source, valid, 0.0)
        imag = tl.where(self_paired, 0.0, tl.load(source + 1, valid, 0.0))
        if TALL:
            imag = -imag

        # Interleave real and imaginary rows and columns.
        i_imag, j_imag = i % 2 == 1, j % 2 == 1
        z = tl.where(i_imag == j_imag, real, tl.where(i_imag, imag, -imag))
        squares = tl.where(i_imag, 0.0, z * z)
        norm = tl.sqrt_rn(tl.sum(tl.sum(squares, axis=1), axis=0))
        z = tl.div_rn(z, 1.01 * norm + 1e-7)
        for stage in tl.static_range(0, len(COEFFICIENTS), 3):
            a = COEFFICIENTS[stage]
            b = COEFFICIENTS[stage + 1]
            c = COEFFICIENTS[stage + 2]
            gram = tl.dot(z, tl.trans(z), input_precision="tf32x3")
            factor = b * gram + tl.dot(c * gram, gram, input_precision="tf32x3")
            z = a * z + tl.dot(factor, z, input_precision="tf32x3")

        imag_sign = tl.where(representative == frequency, -1.0, 1.0)
        if TALL:
            imag_sign = -imag_sign
        value = tl.where(j_imag, tl.where(self_paired, 0.0, imag_sign * z), z)
        dest = Output + 2 * (entry + frequency) + j % 2
        tl.store(dest, value, valid & (i % 2 == 0))

    @triton.jit
    def _map_unique_spectrum(
        Spectrum,
        Output,
        D0: tl.constexpr,
        D1: tl.constexpr,
        D2: tl.constexpr,
        SHORT: tl.constexpr,
        LONG: tl.constexpr,
        TALL: tl.constexpr,
        BLOCK_LONG: tl.constexpr,
        COEFFICIENTS: tl.constexpr,
    ):
        packed_last: tl.constexpr = D2 // 2 + 1
        bins: tl.constexpr = D0 * D1 * packed_last
        edge_cols: tl.constexpr = 1 + (D2 % 2 == 0)
        interior_cols: tl.constexpr = packed_last - edge_cols
        edge_first_row: tl.constexpr = D1 // 2 + 1
        edge_rows: tl.constexpr = edge_first_row * (1 + (D0 % 2 == 0)) + (D0 - 1) // 2 * D1
        edge_orbits: tl.constexpr = edge_cols * edge_rows
        orbits: tl.constexpr = edge_orbits + D0 * D1 * interior_cols
        program = tl.program_id(0)
        group, orbit = program // orbits, program % orbits
        boundary = orbit < edge_orbits

        # Zero and Nyquist rows contain their own conjugate pairs.
        edge_row = orbit % edge_rows
        middle = tl.maximum(edge_row - edge_first_row, 0)
        k0 = tl.where(edge_row < edge_first_row, 0, middle // D1 + 1)
        k1 = tl.where(edge_row < edge_first_row, edge_row, middle % D1)
        k2 = (orbit // edge_rows) * (D2 // 2)
        edge_frequency = (k0 * D1 + k1) * packed_last + k2
        edge_partner = (((D0 - k0) % D0) * D1 + (D1 - k1) % D1) * packed_last + k2
        if interior_cols > 0:
            interior = orbit - edge_orbits
            interior_frequency = (
                interior // interior_cols * packed_last + interior % interior_cols + 1
            )
            frequency = tl.where(boundary, edge_frequency, interior_frequency)
        else:
            frequency = edge_frequency
        self_paired = boundary & (edge_partner == edge_frequency)

        i = tl.arange(0, 16)[:, None]
        j = tl.arange(0, BLOCK_LONG)[None, :]
        row, col = i // 2, j // 2
        valid = (row < SHORT) & (col < LONG)
        if TALL:
            matrix_offset = col * SHORT + row
        else:
            matrix_offset = row * LONG + col
        entry = (group * SHORT * LONG + matrix_offset) * bins
        source = Spectrum + 2 * (entry + frequency)
        real = tl.load(source, valid, 0.0)
        imag = tl.where(self_paired, 0.0, tl.load(source + 1, valid, 0.0))
        if TALL:
            imag = -imag

        # Use the same embedding and FP32 order as the per-bin kernel.
        i_imag, j_imag = i % 2 == 1, j % 2 == 1
        z = tl.where(i_imag == j_imag, real, tl.where(i_imag, imag, -imag))
        squares = tl.where(i_imag, 0.0, z * z)
        norm = tl.sqrt_rn(tl.sum(tl.sum(squares, axis=1), axis=0))
        z = tl.div_rn(z, 1.01 * norm + 1e-7)
        for stage in tl.static_range(0, len(COEFFICIENTS), 3):
            a = COEFFICIENTS[stage]
            b = COEFFICIENTS[stage + 1]
            c = COEFFICIENTS[stage + 2]
            gram = tl.dot(z, tl.trans(z), input_precision="tf32x3")
            factor = b * gram + tl.dot(c * gram, gram, input_precision="tf32x3")
            z = a * z + tl.dot(factor, z, input_precision="tf32x3")

        imag_sign: tl.constexpr = 1.0 if TALL else -1.0
        value = tl.where(j_imag, tl.where(self_paired, 0.0, imag_sign * z), z)
        store = valid & (i % 2 == 0)
        dest = Output + 2 * (entry + frequency) + j % 2
        tl.store(dest, value, store)
        if boundary & (edge_partner != edge_frequency):
            mirror = Output + 2 * (entry + edge_partner) + j % 2
            tl.store(mirror, tl.where(j_imag, -imag_sign * z, z), store)


def _orbit_count(d0, d1, d2):
    prefix_size = d0 * d1
    edge_cols = 1 + (d2 % 2 == 0)
    real_prefix = (1 + (d0 % 2 == 0)) * (1 + (d1 % 2 == 0))
    return prefix_size * (d2 // 2 + 1) - edge_cols * ((prefix_size - real_prefix) // 2)


@cache
def _supported_device(device):
    return torch.cuda.get_device_capability(device)[0] >= 8


def _supports_fft(grouped):
    return (
        triton is not None
        and grouped.device.type == "cuda"
        and torch.version.hip is None
        and grouped.dtype == torch.float32
        and grouped.layout == torch.strided
        and 4 <= grouped.ndim <= 6
        and not torch.compiler.is_compiling()
        and 0 < grouped.numel() < 2**30
        and math.prod(grouped.shape[3:]) > 1
        and not grouped.is_neg()
        and (not torch.is_grad_enabled() or not grouped.requires_grad)
        and _supported_device(grouped.device)
    )


def _small_channel_block(grouped, cutoff):
    short, long = sorted(grouped.shape[1:3])
    return 2 <= short <= 8 and short < cutoff and long <= 16


@cache
def _scalar_chart(shape, device):
    # Captured kernels can replay using these device addresses.
    packed, reps, _, restore, signs = _orbit_indices(shape, torch.device("cpu"))
    return (
        reps[restore].to(device),
        signs.to(device, dtype=torch.float32),
        math.prod(packed),
    )


def _depthwise_fft_direction(grouped):
    shape = tuple(grouped.shape[3:])
    dims = tuple(range(-len(shape), 0))
    with torch.cuda.device(grouped.device), torch.autocast("cuda", enabled=False):
        reps, signs, bins = _scalar_chart(shape, grouped.device)
        source = torch.fft.rfftn(grouped, dim=dims, norm="ortho").contiguous()
        output = torch.empty_like(source)
        _scalar_bins[(triton.cdiv(grouped.shape[0] * bins, 128),)](
            torch.view_as_real(source),
            reps,
            signs,
            torch.view_as_real(output),
            grouped.shape[0],
            bins,
            _PE5,
            128,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return torch.fft.irfftn(output, s=shape, dim=dims, norm="ortho")


def _small_fft_direction(grouped, *, unique):
    shape = tuple(grouped.shape[3:])
    dims = tuple(range(-len(shape), 0))
    sizes = (1,) * (3 - len(shape)) + shape
    short, long = sorted(grouped.shape[1:3])
    d0, d1, d2 = sizes
    bins = d0 * d1 * (d2 // 2 + 1)
    kernel = _map_spectrum
    count = bins
    if unique:
        orbits = _orbit_count(*sizes)
        if orbits < bins:
            kernel = _map_unique_spectrum
            count = orbits
    with torch.cuda.device(grouped.device), torch.autocast("cuda", enabled=False):
        spectrum = torch.fft.rfftn(grouped, dim=dims, norm="ortho").contiguous()
        output = torch.empty_like(spectrum)
        kernel[(grouped.shape[0] * count,)](
            torch.view_as_real(spectrum),
            torch.view_as_real(output),
            *sizes,
            short,
            long,
            grouped.shape[1] > grouped.shape[2],
            max(16, triton.next_power_of_2(2 * long)),
            _PE5,
            num_warps=1,
            enable_fp_fusion=False,
        )
        return torch.fft.irfftn(output, s=shape, dim=dims, norm="ortho")


def try_spatial_direction(grouped: torch.Tensor, cutoff: int) -> torch.Tensor | None:
    """Return a fused Fourier direction, or None to use the matrix path."""
    if not _supports_fft(grouped):
        return None
    if grouped.shape[1:3] == (1, 1) and cutoff > 1:
        return _depthwise_fft_direction(grouped)
    if _small_channel_block(grouped, cutoff):
        one_active_axis = sum(size > 1 for size in grouped.shape[3:]) == 1
        return _small_fft_direction(grouped, unique=one_active_axis)
    return None
