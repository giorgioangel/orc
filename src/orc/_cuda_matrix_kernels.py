"""Triton matrix kernels for Polar Express."""

import torch
import triton
import triton.language as tl

from . import _pe5 as rpe
from ._pe5 import ieee_fp32


@triton.jit
def _real_bmm(
    Left,
    Right,
    Output,
    alpha,
    beta,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    LEFT_BATCH: tl.constexpr,
    LEFT_ROW: tl.constexpr,
    LEFT_COL: tl.constexpr,
    RIGHT_BATCH: tl.constexpr,
    RIGHT_ROW: tl.constexpr,
    RIGHT_COL: tl.constexpr,
    EPILOGUE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    batch = tl.program_id(2)
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    left = Left + batch * LEFT_BATCH + row[:, None] * LEFT_ROW
    right = Right + batch * RIGHT_BATCH + col[None, :] * RIGHT_COL
    value = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for tile in range(tl.cdiv(K, BLOCK_K)):
        inner = tile * BLOCK_K + k
        lhs = tl.load(
            left + inner[None, :] * LEFT_COL, (row[:, None] < M) & (inner[None, :] < K), 0
        )
        rhs = tl.load(
            right + inner[:, None] * RIGHT_ROW, (inner[:, None] < K) & (col[None, :] < N), 0
        )
        value = tl.dot(lhs, rhs, value, input_precision="tf32x3", out_dtype=tl.float32)

    live = (row[:, None] < M) & (col[None, :] < N)
    if EPILOGUE == "factor":
        gram = tl.load(left + col[None, :] * LEFT_COL, live, 0)
        value = tl.fma(alpha, value, beta * gram)
    elif EPILOGUE == "update":
        z = tl.load(right + row[:, None] * RIGHT_ROW, live, 0)
        value = tl.fma(beta, z, value)
    tl.store(Output + (batch * M + row[:, None]) * N + col[None, :], value, live)


def _real_product(left, right, out, *, epilogue="gram", alpha=1.0, beta=0.0):
    batch, rows, columns = out.shape
    block_m, block_n, block_k = 16, 32, 32
    grid = (triton.cdiv(rows, block_m), triton.cdiv(columns, block_n), batch)
    _real_bmm[grid](
        left,
        right,
        out,
        alpha,
        beta,
        rows,
        columns,
        left.size(-1),
        *left.stride(),
        *right.stride(),
        epilogue,
        block_m,
        block_n,
        block_k,
        num_warps=4,
        num_stages=3,
    )


def _normalize(z):
    scale = torch.linalg.vector_norm(z, dim=(-2, -1), keepdim=True)
    return z / scale.mul_(1.01).add_(1e-7)


@triton.jit
def _complex_bmm(
    Left,
    Right,
    Output,
    alpha,
    beta,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    LEFT_BATCH: tl.constexpr,
    LEFT_ROW: tl.constexpr,
    LEFT_COL: tl.constexpr,
    RIGHT_BATCH: tl.constexpr,
    RIGHT_ROW: tl.constexpr,
    RIGHT_COL: tl.constexpr,
    EPILOGUE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(2)
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    k = tl.arange(0, BLOCK)
    left = Left + 2 * (batch * LEFT_BATCH + row[:, None] * LEFT_ROW)
    right = Right + 2 * (batch * RIGHT_BATCH + col[None, :] * RIGHT_COL)
    real = tl.full((BLOCK, BLOCK), 0.0, tl.float32)
    imag = tl.full((BLOCK, BLOCK), 0.0, tl.float32)
    for tile in range(tl.cdiv(K, BLOCK)):
        inner = tile * BLOCK + k
        lhs = left + 2 * inner[None, :] * LEFT_COL
        rhs = right + 2 * inner[:, None] * RIGHT_ROW
        left_live = (row[:, None] < M) & (inner[None, :] < K)
        right_live = (inner[:, None] < K) & (col[None, :] < N)
        lr = tl.load(lhs, left_live, 0)
        li = tl.load(lhs + 1, left_live, 0)
        rr = tl.load(rhs, right_live, 0)
        ri = tl.load(rhs + 1, right_live, 0)
        if EPILOGUE == "gram":
            ri = -ri
        real = tl.dot(lr, rr, real, input_precision="tf32x3")
        real = tl.dot(-li, ri, real, input_precision="tf32x3")
        imag = tl.dot(lr, ri, imag, input_precision="tf32x3")
        imag = tl.dot(li, rr, imag, input_precision="tf32x3")

    live = (row[:, None] < M) & (col[None, :] < N)
    if EPILOGUE == "gram":
        imag = tl.where(row[:, None] == col[None, :], 0.0, imag)
    else:
        if EPILOGUE == "factor":
            addend = left + 2 * col[None, :] * LEFT_COL
        else:
            addend = right + 2 * row[:, None] * RIGHT_ROW
        real = tl.fma(alpha, real, beta * tl.load(addend, live, 0))
        imag = tl.fma(alpha, imag, beta * tl.load(addend + 1, live, 0))
    output = Output + 2 * ((batch * M + row[:, None]) * N + col[None, :])
    tl.store(output, real, live)
    tl.store(output + 1, imag, live)


@triton.jit
def _gauss_bmm(
    Left,
    Right,
    Output,
    alpha,
    beta,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    LEFT_BATCH: tl.constexpr,
    LEFT_ROW: tl.constexpr,
    LEFT_COL: tl.constexpr,
    RIGHT_BATCH: tl.constexpr,
    RIGHT_ROW: tl.constexpr,
    RIGHT_COL: tl.constexpr,
    EPILOGUE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(2)
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    k = tl.arange(0, BLOCK)
    left = Left + 2 * (batch * LEFT_BATCH + row[:, None] * LEFT_ROW)
    right = Right + 2 * (batch * RIGHT_BATCH + col[None, :] * RIGHT_COL)
    p = tl.full((BLOCK, BLOCK), 0.0, tl.float32)
    q = tl.full((BLOCK, BLOCK), 0.0, tl.float32)
    t = tl.full((BLOCK, BLOCK), 0.0, tl.float32)
    for tile in range(tl.cdiv(K, BLOCK)):
        inner = tile * BLOCK + k
        lhs = left + 2 * inner[None, :] * LEFT_COL
        rhs = right + 2 * inner[:, None] * RIGHT_ROW
        left_live = (row[:, None] < M) & (inner[None, :] < K)
        right_live = (inner[:, None] < K) & (col[None, :] < N)
        lr = tl.load(lhs, left_live, 0)
        li = tl.load(lhs + 1, left_live, 0)
        rr = tl.load(rhs, right_live, 0)
        ri = tl.load(rhs + 1, right_live, 0)
        if EPILOGUE == "gram":
            ri = -ri
        p = tl.dot(lr, rr, p, input_precision="tf32x3")
        q = tl.dot(li, ri, q, input_precision="tf32x3")
        t = tl.dot(lr + li, rr + ri, t, input_precision="tf32x3")

    real = p - q
    imag = t - p - q
    live = (row[:, None] < M) & (col[None, :] < N)
    if EPILOGUE == "update":
        addend = right + 2 * row[:, None] * RIGHT_ROW
        real = tl.fma(alpha, real, beta * tl.load(addend, live, 0))
        imag = tl.fma(alpha, imag, beta * tl.load(addend + 1, live, 0))
    elif EPILOGUE == "factor":
        addend = left + 2 * col[None, :] * LEFT_COL
        real = tl.fma(alpha, real, beta * tl.load(addend, live, 0))
        imag = tl.fma(alpha, imag, beta * tl.load(addend + 1, live, 0))
    if EPILOGUE != "update":
        imag = tl.where(row[:, None] == col[None, :], 0.0, imag)
    output = Output + 2 * ((batch * M + row[:, None]) * N + col[None, :])
    tl.store(output, real, live)
    tl.store(output + 1, imag, live)


def _launch_complex(kernel, left, right, out, *, epilogue, alpha=1.0, beta=0.0):
    batch, rows, columns = out.shape
    block = 16
    grid = (triton.cdiv(rows, block), triton.cdiv(columns, block), batch)
    kernel[grid](
        torch.view_as_real(left),
        torch.view_as_real(right),
        torch.view_as_real(out),
        alpha,
        beta,
        rows,
        columns,
        left.size(-1),
        *left.stride(),
        *right.stride(),
        epilogue,
        block,
        num_warps=2,
        num_stages=2,
    )


def _complex_product(left, right, out, *, epilogue, alpha=1.0, beta=0.0):
    _launch_complex(_complex_bmm, left, right, out, epilogue=epilogue, alpha=alpha, beta=beta)


def _gauss_product(left, right, out, *, epilogue, alpha=1.0, beta=0.0):
    _launch_complex(_gauss_bmm, left, right, out, epilogue=epilogue, alpha=alpha, beta=beta)


@triton.jit
def _half_gram(
    Source,
    Out,
    alpha,
    beta,
    ROWS: tl.constexpr,
    INNER: tl.constexpr,
    STRIDE_BATCH: tl.constexpr,
    STRIDE_ROW: tl.constexpr,
    STRIDE_INNER: tl.constexpr,
    COMPLEX: tl.constexpr,
    FACTOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    batch = tl.program_id(1)
    top = ((tl.sqrt_rn(8.0 * tile + 1.0) - 1.0) * 0.5).to(tl.int32)
    side = tile - top * (top + 1) // 2
    axis = tl.arange(0, BLOCK)
    row = side * BLOCK + axis
    col = top * BLOCK + axis
    left = batch * STRIDE_BATCH + row[:, None] * STRIDE_ROW
    right = batch * STRIDE_BATCH + col[None, :] * STRIDE_ROW
    real = tl.full((BLOCK, BLOCK), 0.0, tl.float32)
    imag = tl.full((BLOCK, BLOCK), 0.0, tl.float32)
    for i in range(tl.cdiv(INNER, BLOCK)):
        k = i * BLOCK + axis
        li = left + k[None, :] * STRIDE_INNER
        ri = right + k[:, None] * STRIDE_INNER
        lm = (row[:, None] < ROWS) & (k[None, :] < INNER)
        rm = (col[None, :] < ROWS) & (k[:, None] < INNER)
        if COMPLEX:
            xr = tl.load(Source + 2 * li, lm, 0)
            xi = tl.load(Source + 2 * li + 1, lm, 0)
            yr = tl.load(Source + 2 * ri, rm, 0)
            yi = tl.load(Source + 2 * ri + 1, rm, 0)
            real = tl.dot(xr, yr, real, input_precision="tf32x3")
            real = tl.dot(xi, yi, real, input_precision="tf32x3")
            imag = tl.dot(xi, yr, imag, input_precision="tf32x3")
            imag = tl.dot(-xr, yi, imag, input_precision="tf32x3")
        else:
            xr = tl.load(Source + li, lm, 0)
            yr = tl.load(Source + ri, rm, 0)
            real = tl.dot(xr, yr, real, input_precision="tf32x3")

    valid = (row[:, None] < ROWS) & (col[None, :] < ROWS)
    upper = valid & (row[:, None] <= col[None, :])
    lower = upper & (row[:, None] < col[None, :])
    addr = (batch * ROWS + row[:, None]) * ROWS + col[None, :]
    mirror = (batch * ROWS + col[None, :]) * ROWS + row[:, None]
    if FACTOR:
        base = left + col[None, :] * STRIDE_INNER
        if COMPLEX:
            real = tl.fma(alpha, real, beta * tl.load(Source + 2 * base, upper, 0.0))
            imag = tl.fma(alpha, imag, beta * tl.load(Source + 2 * base + 1, upper, 0.0))
        else:
            real = tl.fma(alpha, real, beta * tl.load(Source + base, upper, 0.0))
    if COMPLEX:
        imag = tl.where(row[:, None] == col[None, :], 0.0, imag)
        tl.store(Out + 2 * addr, real, upper)
        tl.store(Out + 2 * addr + 1, imag, upper)
        tl.store(Out + 2 * mirror, real, lower)
        tl.store(Out + 2 * mirror + 1, -imag, lower)
    else:
        tl.store(Out + addr, real, upper)
        tl.store(Out + mirror, real, lower)


def _gram(source, output, *, factor=False, alpha=1.0, beta=0.0):
    batch, rows, inner = source.shape
    block = 16
    side = triton.cdiv(rows, block)
    complex_input = source.is_complex()
    _half_gram[(side * (side + 1) // 2, batch)](
        torch.view_as_real(source) if complex_input else source,
        torch.view_as_real(output) if complex_input else output,
        alpha,
        beta,
        rows,
        inner,
        *source.stride(),
        complex_input,
        factor,
        block,
        num_warps=2 if complex_input else 4,
        num_stages=2,
    )


@triton.jit
def _short_poly(Gram, Factor, DIM: tl.constexpr, COEFFICIENTS: tl.constexpr):
    batch = tl.program_id(0)
    i = tl.arange(0, 16)
    offset = batch * DIM * DIM + i[:, None] * DIM + i[None, :]
    valid = (i[:, None] < DIM) & (i[None, :] < DIM)
    gram = tl.load(Gram + offset, valid, 0.0)
    identity = (i[:, None] == i[None, :]).to(tl.float32)
    accum = identity
    for step in tl.static_range(0, len(COEFFICIENTS), 3):
        a = COEFFICIENTS[step]
        b = COEFFICIENTS[step + 1]
        c = COEFFICIENTS[step + 2]
        square = tl.dot(gram, gram, input_precision="ieee")
        factor = a * identity + b * gram + c * square
        if step == 0:
            accum = factor
        else:
            accum = tl.dot(factor, accum, input_precision="ieee")
        if step + 3 < len(COEFFICIENTS):
            intermediate = tl.dot(factor, gram, input_precision="ieee")
            gram = tl.dot(intermediate, tl.trans(factor), input_precision="ieee")
    tl.store(Factor + offset, accum, valid)


def _short_map(source, steps):
    z, tall = rpe._wide(source)
    with ieee_fp32():
        norm = torch.linalg.vector_norm(z, dim=(-2, -1), keepdim=True)
        z = z / (1.01 * norm + 1e-7)
        gram = z @ z.mH
        dim = gram.shape[-1]
        if source.is_complex():
            # The real embedding preserves products and maps adjoints to transposes.
            real, imag = gram.real, gram.imag
            gram = torch.cat((torch.cat((real, -imag), -1), torch.cat((imag, real), -1)), -2)
        gram = gram.contiguous()
        factors = torch.empty_like(gram)
        _short_poly[(gram.numel() // gram.shape[-1] ** 2,)](
            gram,
            factors,
            gram.shape[-1],
            rpe._FLAT_PE_COEFFS[: 3 * steps],
            num_warps=4,
            enable_fp_fusion=False,
        )
        if source.is_complex():
            factors = torch.complex(factors[..., :dim, :dim], factors[..., dim:, :dim])
        result = factors @ z
        return result.mH if tall else result


def polar_stages(source, *, symmetric=False, normalize=_normalize, product=None, update=None):
    """Apply five Polar Express stages with the chosen matrix kernels."""
    if product is None:
        product = _complex_product if source.is_complex() else _real_product
    if update is None:
        update = product
    wide, tall = rpe._wide(source)
    rows, columns = wide.shape[-2:]
    with torch.autocast(source.device.type, enabled=False):
        z = normalize(wide.reshape(-1, rows, columns))
        gram = z.new_empty((z.size(0), rows, rows))
        factor = torch.empty_like(gram)
        buffers = (z.new_empty(z.shape), z.new_empty(z.shape))
        for stage, (a, b, c) in enumerate(rpe.PE_COEFFS[: rpe.PE_STEPS]):
            out = buffers[stage % 2]
            if symmetric:
                _gram(z, gram)
                _gram(gram, factor, factor=True, alpha=c, beta=b)
            else:
                product(z, z.mT, gram, epilogue="gram")
                product(gram, gram, factor, epilogue="factor", alpha=c, beta=b)
            update(factor, z, out, epilogue="update", beta=a)
            z = out
    result = z.reshape(wide.shape)
    return result.mH if tall else result
