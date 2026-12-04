"""Dispatch CUDA Polar Express kernels by matrix shape."""

from functools import cache

import torch

from . import _pe5 as rpe

_PASSTHROUGH_OPTIONS = {"fused_epilogue", "rank_one_shortcut"}


@cache
def _cuda_kernels():
    try:
        from . import _cuda_matrix_kernels
    except ImportError:
        return None
    return _cuda_matrix_kernels


@cache
def _supported_device(device):
    return torch.cuda.get_device_capability(device)[0] >= 8


def _supports_common(source, steps, options):
    return (
        isinstance(steps, int)
        and steps == rpe.PE_STEPS
        and not (options.keys() - _PASSTHROUGH_OPTIONS)
        and source.device.type == "cuda"
        and torch.version.hip is None
        and source.dtype in (torch.float32, torch.complex64)
        and source.layout == torch.strided
        and not source.is_neg()
        and not (torch.is_grad_enabled() and source.requires_grad)
        and source.ndim >= 2
        and min(source.shape[-2:]) >= 2
        and 0 < source.numel() // (source.size(-2) * source.size(-1)) < 65536
        and source.numel() * (2 if source.is_complex() else 1) < 2**31
        and _supported_device(source.device)
    )


def _real_shape(short, long):
    return long <= 65535 * 32  # CUDA launch grid has a 16-bit column-tile index.


def _complex_shape(short, long):
    return 16 <= short <= 64 and long <= 512


def _supports_real(source, steps, options):
    return (
        source.dtype == torch.float32
        and _supports_common(source, steps, options)
        and _real_shape(*sorted(source.shape[-2:]))
    )


def _supports_complex(source, steps, options):
    return (
        source.dtype == torch.complex64
        and _supports_common(source, steps, options)
        and _complex_shape(*sorted(source.shape[-2:]))
    )


def matrix_polar(source, steps=rpe.PE_STEPS, *, dc_gain=1.0, **options):
    """Apply Polar Express with CUDA kernels or PyTorch."""
    if dc_gain not in (0.5, 1.0, 2.0) or not _supports_common(source, steps, options):
        return rpe.polar_express(source, steps, **options)
    short, long = sorted(source.shape[-2:])
    complex_input = source.is_complex()
    small_gram = short <= (8 if complex_input else 16) and long >= 2 * short
    fits_direct = _complex_shape(short, long) if complex_input else _real_shape(short, long)
    if not (small_gram or fits_direct) or (kernels := _cuda_kernels()) is None:
        return rpe.polar_express(source, steps, **options)
    with torch.cuda.device(source.device):
        if small_gram:
            return kernels._short_map(source, steps)
        symmetric = dc_gain == 2.0 and 16 < short <= 256
        update = kernels._gauss_product if dc_gain == 0.5 and complex_input else None
        return kernels.polar_stages(source, symmetric=symmetric, update=update)
