"""CUDA kernels for DC gain at fixed physical RMS."""

import math
from functools import lru_cache

import torch

from ._dc import nonnegative_ac_scale, packed_fixed_dc_boost
from ._packed import _parallel_tap_sums

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _solve_exact(A, B, C, Target, Scale, Feasible, SIZE: tl.constexpr, BLOCK: tl.constexpr):
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = index < SIZE
        a = tl.load(A + index, active, 0.0)
        b = tl.load(B + index, active, 0.0)
        c = tl.load(C + index, active, 0.0)
        target = tl.load(Target + index, active, 0.0)

        # Match the reference clamp for NaNs and signed zero.
        gap = c - target
        b_squared = b * b
        a_gap = a * gap
        discriminant = b_squared - a_gap
        tolerance = 8.0 * 2.0**-23
        slack = tolerance * (b_squared + tl.abs(a_gap))
        square_root = tl.sqrt_rn(tl.where(discriminant < 0.0, 0.0, discriminant))
        root_bits = square_root.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
        sign_bit = b.to(tl.uint32, bitcast=True) & 0x80000000
        signed_root = (root_bits | sign_bit).to(tl.float32, bitcast=True)
        q = -b - signed_root

        nonzero = q != 0.0
        root1 = tl.div_rn(q, tl.where(a > 0.0, a, 1.0))
        root2 = tl.where(nonzero, tl.div_rn(gap, tl.where(nonzero, q, 1.0)), 0.0)
        valid1, valid2 = root1 >= 0.0, root2 >= 0.0
        first = valid1 & (~valid2 | (tl.abs(root1 - 1.0) <= tl.abs(root2 - 1.0)))
        nondegenerate = (a > 0.0) & (discriminant >= -slack) & (valid1 | valid2)
        constant = (a == 0.0) & (b == 0.0) & (tl.abs(gap) <= tolerance * target)
        scale = tl.where(nondegenerate, tl.where(first, root1, root2), 1.0)
        tl.store(Scale + index, scale, active)
        tl.store(Feasible + index, nondegenerate | constant, active)

    @triton.jit
    def _tap_products(
        Taps, Mean, Products, SIZE: tl.constexpr, BLOCK: tl.constexpr, INTERLEAVED: tl.constexpr
    ):
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tap = tl.load(Taps + index, index < SIZE, 0)
        mean = tl.load(Mean + index // 9, index < SIZE, 0)
        if INTERLEAVED:
            tl.store(Products + 2 * index, tap * tap, index < SIZE)
            tl.store(Products + 2 * index + 1, tap * mean, index < SIZE)
        else:
            tl.store(Products + index, tap * tap, index < SIZE)
            tl.store(Products + SIZE + index, tap * mean, index < SIZE)

    @triton.jit
    def _candidate_square(
        Taps,
        Mean,
        Scale,
        Owners,
        Candidate,
        Square,
        Gain: tl.constexpr,
        SIZE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        owner = tl.load(Owners + index // 9, index < SIZE, 0)
        scale = tl.load(Scale + owner, index < SIZE, 0)
        mean = tl.load(Mean + index // 9, index < SIZE, 0)
        tap = tl.load(Taps + index, index < SIZE, 0)
        offset = (Gain - scale) * mean
        direction = tl.fma(scale, tap, offset)
        tl.store(Candidate + index, direction, index < SIZE)
        tl.store(Square + index, direction * direction, index < SIZE)

    @triton.jit
    def _check_and_select(
        Taps,
        Candidate,
        Owners,
        Target,
        Energy,
        Legal,
        Output,
        Accept,
        SIZE: tl.constexpr,
        LAYERS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        owner = tl.load(Owners + index // 9, index < SIZE, 0)
        target = tl.load(Target + owner, index < SIZE, 0)
        energy = tl.load(Energy + owner, index < SIZE, 0)
        legal = tl.load(Legal + owner, index < SIZE, False)
        accept = legal & (tl.abs(energy - target) <= 2e-5 * target)
        stock = tl.load(Taps + index, index < SIZE, 0)
        candidate = tl.load(Candidate + index, index < SIZE, 0)
        tl.store(Output + index, tl.where(accept, candidate, stock), index < SIZE)
        target_layer = tl.load(Target + index, index < LAYERS, 0)
        energy_layer = tl.load(Energy + index, index < LAYERS, 0)
        legal_layer = tl.load(Legal + index, index < LAYERS, False)
        accepted_layer = legal_layer & (tl.abs(energy_layer - target_layer) <= 2e-5 * target_layer)
        tl.store(Accept + index, accepted_layer, index < LAYERS)

    @triton.jit
    def _row_indices(
        CHANNEL_SHAPE: tl.constexpr,
        CHANNEL_STRIDES: tl.constexpr,
        TAP_SHAPE: tl.constexpr,
        TAP_STRIDES: tl.constexpr,
        PAIRS: tl.constexpr,
        TAPS: tl.constexpr,
        ROW_BLOCK: tl.constexpr,
        TAP_BLOCK: tl.constexpr,
        CONTIGUOUS: tl.constexpr,
    ):
        row = tl.program_id(0) * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
        tap = tl.arange(0, TAP_BLOCK)
        logical = row[:, None] * TAPS + tap[None, :]
        if CONTIGUOUS:
            offset = logical
        else:
            row_offset = (
                row // (CHANNEL_SHAPE[1] * CHANNEL_SHAPE[2]) * CHANNEL_STRIDES[0]
                + row // CHANNEL_SHAPE[2] % CHANNEL_SHAPE[1] * CHANNEL_STRIDES[1]
                + row % CHANNEL_SHAPE[2] * CHANNEL_STRIDES[2]
            )
            tap_offset = tl.full((TAP_BLOCK,), 0, tl.int32)
            position = tap
            for axis in tl.static_range(len(TAP_SHAPE) - 1, -1, -1):
                tap_offset += position % TAP_SHAPE[axis] * TAP_STRIDES[axis]
                position //= TAP_SHAPE[axis]
            offset = row_offset[:, None] + tap_offset[None, :]
        return row, tap, logical, offset, (row[:, None] < PAIRS) & (tap[None, :] < TAPS)

    @triton.jit
    def _sum_tile(value):
        return tl.sum(tl.sum(value, 1), 0)

    @triton.jit
    def _coefficients(stock, weights, valid, GAIN: tl.constexpr, TAPS: tl.constexpr):
        mean = tl.sum(stock, 1) * (1.0 / TAPS)
        dc = GAIN * mean[:, None]
        ac = tl.where(valid, stock - mean[:, None], 0.0)
        target = _sum_tile((stock * stock) * weights)
        ac_energy = _sum_tile((ac * ac) * weights)
        cross = _sum_tile(dc * (ac * weights))
        dc_energy = _sum_tile(tl.where(valid, (dc * dc) * weights, 0.0))
        return mean, target, ac_energy, cross, dc_energy

    @triton.jit
    def _solve_diagonal(target, a, b, c):
        # Select the nonnegative root nearest one.
        gap = c - target
        b_squared = b * b
        a_gap = a * gap
        discriminant = b_squared - a_gap
        slack = (8.0 * 2.0**-23) * (b_squared + tl.abs(a_gap))
        root = tl.sqrt(tl.maximum(discriminant, 0.0))
        signed_root = tl.where(b.to(tl.int32, bitcast=True) < 0, -root, root)
        q = -b - signed_root
        nonzero = q != 0.0
        root1 = tl.div_rn(q, tl.where(a > 0.0, a, 1.0))
        root2 = tl.where(nonzero, tl.div_rn(gap, tl.where(nonzero, q, 1.0)), 0.0)
        valid1, valid2 = root1 >= 0.0, root2 >= 0.0
        first = valid1 & (~valid2 | (tl.abs(root1 - 1.0) <= tl.abs(root2 - 1.0)))
        nondegenerate = (a > 0.0) & (discriminant >= -slack) & (valid1 | valid2)
        constant = (a == 0.0) & (b == 0.0) & (tl.abs(gap) <= (8.0 * 2.0**-23) * target)
        scale = tl.where(nondegenerate, tl.where(first, root1, root2), 1.0)
        feasible = (nondegenerate | constant) & (target < float("inf")) & (scale < float("inf"))
        return scale, feasible

    @triton.jit
    def _candidate(stock, mean, scale, GAIN: tl.constexpr):
        return tl.fma(scale, stock - mean[:, None], GAIN * mean[:, None])

    @triton.jit
    def _match_or_collect(
        Stock,
        Counts,
        Output,
        Means,
        Partials,
        CHANNEL_SHAPE: tl.constexpr,
        CHANNEL_STRIDES: tl.constexpr,
        TAP_SHAPE: tl.constexpr,
        TAP_STRIDES: tl.constexpr,
        PAIRS: tl.constexpr,
        TAPS: tl.constexpr,
        ROW_BLOCK: tl.constexpr,
        TAP_BLOCK: tl.constexpr,
        CONTIGUOUS: tl.constexpr,
        GAIN: tl.constexpr,
        USES: tl.constexpr,
        BLOCKS: tl.constexpr,
    ):
        row, tap, logical, offset, valid = _row_indices(
            CHANNEL_SHAPE,
            CHANNEL_STRIDES,
            TAP_SHAPE,
            TAP_STRIDES,
            PAIRS,
            TAPS,
            ROW_BLOCK,
            TAP_BLOCK,
            CONTIGUOUS,
        )
        stock = tl.load(Stock + offset, valid, 0.0)
        weights = tl.load(Counts + tap, tap < TAPS, 0.0)[None, :]
        mean, target, ac_energy, cross, dc_energy = _coefficients(stock, weights, valid, GAIN, TAPS)
        if BLOCKS == 1:
            target, ac_energy, cross, dc_energy = (
                target * USES,
                ac_energy * USES,
                cross * USES,
                dc_energy * USES,
            )
            scale, feasible = _solve_diagonal(target, ac_energy, cross, dc_energy)
            candidate = _candidate(stock, mean, scale, GAIN)
            squared = tl.where(valid, candidate * candidate, 0.0)
            energy = _sum_tile(squared * weights) * USES
            accept = feasible & (tl.abs(energy - target) <= 2e-5 * target)
            tl.store(Output + logical, tl.where(accept, candidate, stock), valid)
        else:
            block = tl.program_id(0)
            tl.store(Means + row, mean, row < PAIRS)
            tl.store(Partials + block, target)
            tl.store(Partials + BLOCKS + block, ac_energy)
            tl.store(Partials + 2 * BLOCKS + block, cross)
            tl.store(Partials + 3 * BLOCKS + block, dc_energy)

    @triton.jit
    def _solve_partials(
        Partials, Solution, BLOCKS: tl.constexpr, REDUCE: tl.constexpr, USES: tl.constexpr
    ):
        block = tl.arange(0, REDUCE)
        target = tl.sum(tl.load(Partials + block, block < BLOCKS, 0.0), 0) * USES
        ac_energy = tl.sum(tl.load(Partials + BLOCKS + block, block < BLOCKS, 0.0), 0) * USES
        cross = tl.sum(tl.load(Partials + 2 * BLOCKS + block, block < BLOCKS, 0.0), 0) * USES
        dc_energy = tl.sum(tl.load(Partials + 3 * BLOCKS + block, block < BLOCKS, 0.0), 0) * USES
        scale, feasible = _solve_diagonal(target, ac_energy, cross, dc_energy)
        tl.store(Solution, target)
        tl.store(Solution + 1, scale)
        tl.store(Solution + 2, feasible.to(tl.float32))

    @triton.jit
    def _candidate_energy(
        Stock,
        Counts,
        Means,
        Solution,
        Residuals,
        CHANNEL_SHAPE: tl.constexpr,
        CHANNEL_STRIDES: tl.constexpr,
        TAP_SHAPE: tl.constexpr,
        TAP_STRIDES: tl.constexpr,
        PAIRS: tl.constexpr,
        TAPS: tl.constexpr,
        ROW_BLOCK: tl.constexpr,
        TAP_BLOCK: tl.constexpr,
        CONTIGUOUS: tl.constexpr,
        GAIN: tl.constexpr,
    ):
        feasible = tl.load(Solution + 2) != 0.0
        energy = 0.0
        if feasible:
            row, tap, _, offset, valid = _row_indices(
                CHANNEL_SHAPE,
                CHANNEL_STRIDES,
                TAP_SHAPE,
                TAP_STRIDES,
                PAIRS,
                TAPS,
                ROW_BLOCK,
                TAP_BLOCK,
                CONTIGUOUS,
            )
            stock = tl.load(Stock + offset, valid, 0.0)
            mean = tl.load(Means + row, row < PAIRS, 0.0)
            weights = tl.load(Counts + tap, tap < TAPS, 0.0)[None, :]
            candidate = _candidate(stock, mean, tl.load(Solution + 1), GAIN)
            squared = tl.where(valid, candidate * candidate, 0.0)
            energy = _sum_tile(squared * weights)
        tl.store(Residuals + tl.program_id(0), energy)

    @triton.jit
    def _check_residual(
        Residuals, Solution, BLOCKS: tl.constexpr, REDUCE: tl.constexpr, USES: tl.constexpr
    ):
        block = tl.arange(0, REDUCE)
        energy = tl.sum(tl.load(Residuals + block, block < BLOCKS, 0.0), 0) * USES
        target = tl.load(Solution)
        feasible = tl.load(Solution + 2) != 0.0
        tl.store(
            Solution + 2, (feasible & (tl.abs(energy - target) <= 2e-5 * target)).to(tl.float32)
        )

    @triton.jit
    def _write_direction(
        Stock,
        Output,
        Means,
        Solution,
        CHANNEL_SHAPE: tl.constexpr,
        CHANNEL_STRIDES: tl.constexpr,
        TAP_SHAPE: tl.constexpr,
        TAP_STRIDES: tl.constexpr,
        PAIRS: tl.constexpr,
        TAPS: tl.constexpr,
        ROW_BLOCK: tl.constexpr,
        TAP_BLOCK: tl.constexpr,
        CONTIGUOUS: tl.constexpr,
        GAIN: tl.constexpr,
    ):
        row, _, logical, offset, valid = _row_indices(
            CHANNEL_SHAPE,
            CHANNEL_STRIDES,
            TAP_SHAPE,
            TAP_STRIDES,
            PAIRS,
            TAPS,
            ROW_BLOCK,
            TAP_BLOCK,
            CONTIGUOUS,
        )
        direction = tl.load(Stock + offset, valid, 0.0)
        if tl.load(Solution + 2) != 0.0:
            mean = tl.load(Means + row, row < PAIRS, 0.0)
            direction = _candidate(direction, mean, tl.load(Solution + 1), GAIN)
        tl.store(Output + logical, direction, valid)


def _joint_sum(products, energy_plan):
    splits, runs = energy_plan
    totals = [
        block.reshape(2, layers, size, 3, 3).sum(2)
        for block, (size, layers) in zip(products.split(splits, dim=1), runs, strict=True)
    ]
    return totals[0] if len(totals) == 1 else torch.cat(totals, dim=1)


@torch.no_grad()
def _fused_packed_boost(taps, counts, energy_plan, owners, *, gain, joint, solve):
    """Fuse tap products and checked writes, preserving ATen reductions at each stage."""
    assert taps.is_cuda and taps.dtype == torch.float32 and taps.is_contiguous()
    assert taps.shape[1:] == (3, 3) and isinstance(gain, float)
    size = taps.numel()
    grid = (triton.cdiv(size, 256),)
    dc = taps.mean(dim=(-2, -1), keepdim=True)
    shape = (*taps.shape, 2) if joint == 2 else (2, *taps.shape)
    products = torch.empty(shape, device=taps.device, dtype=taps.dtype)
    _tap_products[grid](taps, dc, products, size, 256, joint == 2, enable_fp_fusion=False)
    if joint == 2:
        paired = _parallel_tap_sums(torch.view_as_complex(products), energy_plan)
        target = (counts * paired.real).sum((-2, -1))
        stock_dc_cross = (counts * paired.imag).sum((-2, -1))
    elif joint == 1:
        target, stock_dc_cross = (_joint_sum(products, energy_plan) * counts).sum((-2, -1))
    else:
        target, stock_dc_cross = (
            (counts * _parallel_tap_sums(value, energy_plan)).sum((-2, -1)) for value in products
        )
    dc_energy = counts.sum((-2, -1)) * _parallel_tap_sums(dc.square(), energy_plan).flatten()
    ac_energy = (target - 2 * stock_dc_cross + dc_energy).clamp_min(0)
    cross = gain * (stock_dc_cross - dc_energy)
    scale, legal = solve(ac_energy, cross, gain**2 * dc_energy, target)

    candidate, square = torch.empty_like(taps), torch.empty_like(taps)
    _candidate_square[grid](
        taps, dc, scale, owners, candidate, square, gain, size, 256, enable_fp_fusion=False
    )
    energy = (counts * _parallel_tap_sums(square, energy_plan)).sum((-2, -1))
    output, accepted = torch.empty_like(taps), torch.empty_like(legal)
    _check_and_select[grid](
        taps,
        candidate,
        owners,
        target,
        energy,
        legal,
        output,
        accepted,
        size,
        len(counts),
        256,
        enable_fp_fusion=False,
    )
    return output, scale, accepted


@lru_cache(maxsize=256)
def _combined_counts(items, device):
    # Reweight the spatial metric by observed use counts.
    counts = sum(uses * counts for counts, uses in items)
    return counts.contiguous().to(device=device, dtype=torch.float32, non_blocking=True)


def _fast_diagonal(direction, counts, gain, uses):
    channels, spatial = tuple(direction.shape[:3]), tuple(direction.shape[3:])
    pairs, taps = math.prod(channels), math.prod(spatial)
    tap_block = triton.next_power_of_2(taps)
    row_block = max(1, 1024 // tap_block)
    blocks = triton.cdiv(pairs, row_block)
    args = (
        channels,
        direction.stride()[:3],
        spatial,
        direction.stride()[3:],
        pairs,
        taps,
        row_block,
        tap_block,
        direction.is_contiguous(),
        gain,
    )
    result = torch.empty(direction.shape, device=direction.device, dtype=torch.float32)
    if blocks == 1:
        _match_or_collect[(1,)](
            direction, counts, result, result, result, *args, uses, blocks, enable_fp_fusion=False
        )
        return result

    means = torch.empty((pairs,), device=direction.device, dtype=torch.float32)
    partials = torch.empty((4, blocks), device=direction.device, dtype=torch.float32)
    solution = torch.empty((3,), device=direction.device, dtype=torch.float32)
    residuals = torch.empty((blocks,), device=direction.device, dtype=torch.float32)
    reduce = triton.next_power_of_2(blocks)
    _match_or_collect[(blocks,)](
        direction, counts, result, means, partials, *args, uses, blocks, enable_fp_fusion=False
    )
    _solve_partials[(1,)](partials, solution, blocks, reduce, uses, enable_fp_fusion=False)
    _candidate_energy[(blocks,)](
        direction, counts, means, solution, residuals, *args, enable_fp_fusion=False
    )
    _check_residual[(1,)](residuals, solution, blocks, reduce, uses, enable_fp_fusion=False)
    _write_direction[(blocks,)](direction, result, means, solution, *args, enable_fp_fusion=False)
    return result


def _try_fast_diagonal(direction, observed, gain):
    spatial = tuple(direction.shape[3:])
    taps = math.prod(spatial)
    if (
        triton is None
        or direction.device.type != "cuda"
        or direction.dtype != torch.float32
        or direction.layout != torch.strided
        or direction.is_neg()
        or not spatial
        or not 1 <= taps <= 128
        or direction.numel() == 0
        or direction.numel() >= 2**31 - 1024
        or math.prod(direction.shape[:3]) > 32768 * (1024 // triton.next_power_of_2(taps))
        or sum(
            (size - 1) * stride
            for size, stride in zip(direction.shape, direction.stride(), strict=True)
        )
        >= 2**31 - 1024
        or type(gain) not in (float, int)
        or gain not in (0.5, 1.0, 2.0)
        or not observed
        or any(
            geometry.counts is None or geometry.spatial_shape != spatial
            for geometry, _ in observed.values()
        )
    ):
        return None

    device = direction.device
    with torch.cuda.device(device):
        if len(observed) == 1:
            geometry, uses = next(iter(observed.values()))
            counts = geometry._tensors(device)[0].contiguous()
        else:
            items = tuple((geometry.counts, uses) for geometry, uses in observed.values())
            counts, uses = _combined_counts(items, device), 1
        return _fast_diagonal(direction, counts, float(gain), float(uses))


def solve_dc(a, b, c, target):
    """Solve the FP32 DC quadratic with the reference's nonnegative-root policy."""
    values = (a, b, c, target)
    if (
        triton is None
        or a.device.type != "cuda"
        or a.ndim not in (0, 1)
        or not 0 < a.numel() < 2**31 - 64
        or any(
            value.device != a.device
            or value.dtype != torch.float32
            or value.layout != torch.strided
            or value.shape != a.shape
            or not value.is_contiguous()
            or value.is_neg()
            or value.requires_grad
            for value in values
        )
    ):
        return nonnegative_ac_scale(*values)

    size = a.numel()
    block = 64
    scale = torch.empty_like(a)
    feasible = torch.empty(a.shape, device=a.device, dtype=torch.bool)
    with torch.cuda.device(a.device):
        _solve_exact[(triton.cdiv(size, block),)](
            *values, scale, feasible, size, block, num_warps=2, enable_fp_fusion=False
        )
    return scale, feasible


@torch.no_grad()
def packed_dc_boost(taps, counts, energy_plan, owners, *, gain):
    """Apply matched packed DC gain using paired tap reductions on supported CUDA inputs."""
    if (
        triton is None
        or taps.device.type != "cuda"
        or taps.dtype != torch.float32
        or taps.layout != torch.strided
        or not taps.is_contiguous()
        or taps.is_neg()
        or taps.shape[1:] != (3, 3)
        or not 0 < taps.numel() < 2**30 - 256
        or counts.device != taps.device
        or counts.dtype != torch.float32
        or counts.layout != torch.strided
        or counts.shape[1:] != (3, 3)
        or counts.shape[0] != sum(layers for _, layers in energy_plan[1])
        or owners.device != taps.device
        or owners.dtype not in (torch.int32, torch.int64)
        or owners.layout != torch.strided
        or owners.shape != (taps.shape[0],)
        or not owners.is_contiguous()
        or owners.is_neg()
        or type(gain) is not float
        or gain not in (0.5, 2.0)
    ):
        return packed_fixed_dc_boost(taps, counts, energy_plan, owners, gain=gain)

    with torch.cuda.device(taps.device):
        return _fused_packed_boost(
            taps, counts, energy_plan, owners, gain=gain, joint=2, solve=solve_dc
        )


def match_dc_gain(direction, observed, gain, *, reference, fast_diagonal):
    """Apply DC gain when the resulting direction passes the RMS check."""
    if fast_diagonal and len(observed) == 1 and direction.ndim >= 4 and not direction.requires_grad:
        short, long = sorted(direction.shape[1:3])
        if 2 <= short <= 8 and long <= 16:
            result = _try_fast_diagonal(direction, observed, gain)
            if result is not None:
                return result
    return reference(direction, observed, gain, solve=solve_dc)
