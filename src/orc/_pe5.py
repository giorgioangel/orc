"""The five-stage Polar Express map."""

import contextlib

import torch

PE_STEPS = 5
# First five stages of Polar Express, Amsel et al. (2025), Algorithm 2.
PE_COEFFS = (
    (8.237312490495555, -23.157747414558184, 16.6805684114459),
    (4.082441999064836, -2.893047735332589, 0.5252849256975652),
    (3.9263479922546516, -2.8547468034765267, 0.5318022422894985),
    (3.298218713308513, -2.424541981026707, 0.486320083588441),
    (2.2970369434552573, -1.6366255812590293, 0.4002628455953622),
)
# Triton 3.4 cannot unpack nested constexpr tuples in a static loop.
_FLAT_PE_COEFFS = tuple(value for stage in PE_COEFFS for value in stage)


@contextlib.contextmanager
def ieee_fp32():
    """Use IEEE FP32 matmuls and restore the caller's precision setting."""
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prev)


def _wide(y):
    """Return a matrix with rows <= columns and its transpose flag."""
    tall = y.shape[-2] > y.shape[-1]
    return (y.mH if tall else y), tall


def _work(x):
    """Promote to FP32 or complex64 while preserving double precision."""
    if x.is_complex():
        return x.to(torch.complex128 if x.dtype == torch.complex128 else torch.complex64)
    return x.to(torch.float64 if x.dtype == torch.float64 else torch.float32)


def _pe_factor(z, b, c):
    gram = z @ z.mH
    return b * gram + (c * gram) @ gram


def _pe_rank_one(z, coefficients):
    norm = torch.linalg.vector_norm(z, dim=(-2, -1), keepdim=True)
    scale = 1.01 * norm + 1e-7
    gram = (norm / scale).square()
    product = 1.0
    for a, b, c in coefficients:
        factor = a + gram * (b + c * gram)
        product = product * factor
        gram = gram * factor.square()
    return z * (product / scale)


def polar_express(x, steps=PE_STEPS, *, fused_epilogue=False, rank_one_shortcut=False):
    """Apply Polar Express to real or complex matrices."""
    coefficients = PE_COEFFS[:steps]
    with ieee_fp32():
        work = _work(x)
        if rank_one_shortcut and min(work.shape[-2:]) == 1:
            return _pe_rank_one(work, coefficients)
        z, tall = _wide(work)
        z = z / (torch.linalg.vector_norm(z, dim=(-2, -1), keepdim=True) * 1.01 + 1e-7)
        for a, b, c in coefficients:
            factor = _pe_factor(z, b, c)
            if fused_epilogue:
                flat = z.reshape(-1, *z.shape[-2:])
                flat_factor = factor.reshape(-1, *factor.shape[-2:])
                z = torch.baddbmm(flat, flat_factor, flat, beta=a).reshape_as(z)
            else:
                z = a * z + factor @ z
        return z.mH if tall else z
