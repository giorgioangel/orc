"""Orc optimizer for convolution weights."""

import math
from collections import OrderedDict, defaultdict
from functools import lru_cache

import torch
from torch import nn

from ._dc import nonnegative_ac_scale, packed_fixed_dc_boost
from ._fourier import _orbit_indices, phase_weights
from ._geometry import CONV_MODULES, TRANSPOSED_CONV_MODULES, module_rms_geometry
from ._graph import GraphReplay
from ._packed import _PackedPolar, _parallel_tap_plan, _parallel_tap_sums, _rms_indices
from ._pe5 import polar_express

SHORT_CHANNEL_CUTOFF = 64
MOMENTUM = 0.95
TARGET_RMS = 0.2

_MODULES = CONV_MODULES + TRANSPOSED_CONV_MODULES
_LOW_PRECISION = (torch.float16, torch.bfloat16)


def _decayed_low_precision_write_(weight, direction, lr, weight_decay):
    updated = weight.float().mul_(1 - lr * weight_decay).add_(direction, alpha=-lr)
    weight.copy_(updated)


@lru_cache(maxsize=16)
def _fast_cuda(device):
    if device.type != "cuda" or torch.version.hip is not None:
        return None
    try:
        import triton  # noqa: F401
    except ModuleNotFoundError as error:
        if error.name != "triton":
            raise
        return None
    if torch.cuda.get_device_capability(device)[0] < 8:
        return None
    from . import _cuda

    return _cuda


def _channel_layout(value, groups, transposed):
    grouped = value.unflatten(0, (groups, -1))
    return grouped.transpose(1, 2) if transposed else grouped


@lru_cache(maxsize=256)
def _chart(shape, device):
    packed, reps, real, restore, signs = _orbit_indices(shape, device)
    _, cpu_reps, cpu_real, _, _ = _orbit_indices(shape, torch.device("cpu"))
    ac = torch.ones(cpu_reps.numel(), dtype=torch.bool, device="cpu")
    ac[cpu_real] = False
    return packed, reps, real, ac.nonzero().flatten().to(device), restore, signs


def _polar(blocks, real, ac, cutoff, *, polar_map=None):
    if polar_map is None:
        polar_map = polar_express
    mapped = torch.empty_like(blocks)
    real_updates = polar_map(blocks.index_select(0, real).real, rank_one_shortcut=True)
    mapped.index_copy_(0, real, real_updates.to(blocks.dtype))
    if ac.numel():
        complex_blocks = blocks.index_select(0, ac)
        if min(blocks.shape[-2:]) < cutoff:
            updates = polar_map(complex_blocks, rank_one_shortcut=True)
        else:
            quadratures = torch.view_as_real(complex_blocks).movedim(-1, 1)
            updates = polar_map(quadratures, rank_one_shortcut=True)
            credits = (quadratures * updates).sum(dim=(-2, -1))
            updates = updates * phase_weights(credits, 2)[..., None, None]
            updates = torch.complex(*updates.unbind(1))
        mapped.index_copy_(0, ac, updates)
    return mapped


def _raw_direction(grouped, cutoff, *, polar_map=None):
    shape = tuple(grouped.shape[3:])
    with torch.autocast(grouped.device.type, enabled=False):
        if math.prod(shape) == 1:
            block = polar_express(grouped.flatten(3).squeeze(-1), rank_one_shortcut=True)
            return block.reshape_as(grouped)
        packed, reps, real, ac, restore, signs = _chart(shape, grouped.device)
        dims = tuple(range(-len(shape), 0))
        spectrum = torch.fft.rfftn(grouped, dim=dims, norm="ortho")
        blocks = spectrum.flatten(3).index_select(-1, reps).movedim(-1, 0)
        if polar_map is None:
            mapped = _polar(blocks, real, ac, cutoff)
        else:
            mapped = _polar(blocks, real, ac, cutoff, polar_map=polar_map)
        mapped = mapped.index_select(0, restore)
        hermitian = torch.complex(mapped.real, mapped.imag * signs[:, None, None, None])
        spectrum = hermitian.movedim(0, -1).unflatten(-1, packed)
        return torch.fft.irfftn(spectrum, s=shape, dim=dims, norm="ortho")


def _validate_options(lr, cutoff, momentum, target, weight_decay):
    if not isinstance(cutoff, int) or cutoff < 0 or not 0 <= momentum < 1:
        raise ValueError("Expected a nonnegative integer cutoff and momentum in [0, 1)")
    if any(not math.isfinite(number) or number < 0 for number in (lr, target, weight_decay)):
        raise ValueError("Expected finite nonnegative learning rate, RMS target and decay")


def _physical_scale(direction, observed):
    direction = direction.flatten(0, 1)
    if len(observed) == 1:
        geometry, _ = next(iter(observed.values()))
        return geometry.scale(direction)
    energy = sum(uses * geometry.energy(direction) for geometry, uses in observed.values())
    sites = sum(uses * geometry.output_sites for geometry, uses in observed.values())
    positive = energy > 0
    safe = torch.where(positive, energy, 1.0)
    return torch.where(positive, (safe / (direction.shape[0] * sites)).rsqrt(), 0.0)


def _match_dc_gain(direction, observed, gain, *, solve=None):
    solve = nonnegative_ac_scale if solve is None else solve
    stock = direction.flatten(0, 1)
    spatial = tuple(range(2, stock.ndim))
    mean = stock.mean(dim=spatial, keepdim=True)
    dc = (gain * mean).expand_as(stock)
    ac = stock - mean

    def energy(value):
        return sum(uses * geometry.energy(value) for geometry, uses in observed.values())

    target = energy(stock)
    cross = sum(
        uses * (dc * geometry.metric_action(ac)).sum() for geometry, uses in observed.values()
    )
    scale, feasible = solve(energy(ac), cross, energy(dc), target)
    candidate = torch.addcmul(dc, scale, ac)
    feasible = feasible & ((energy(candidate) - target).abs() <= 2e-5 * target)
    return torch.where(feasible, candidate, stock).reshape_as(direction)


class _PackedBatch:
    def __init__(self, weights, geometries, polar):
        self.geometries = geometries  # Keep the cached geometry identities alive.
        self.polar = polar
        device = weights[0].device
        dimensions = tuple(
            w.shape[0] * g.output_sites for w, g in zip(weights, geometries, strict=True)
        )
        _, self.owners, self.dimensions = _rms_indices(self.polar.sizes, dimensions, device)
        self.counts = torch.stack([g._tensors(device)[0] for g in geometries])
        self.energy_plan = _parallel_tap_plan(self.polar.sizes)

    def taps_and_energies(self, sources, *, dc_gain=1.0):
        spectrum = self.polar.spectrum(sources)
        bins = self.polar.mapped(spectrum, dc_gain=dc_gain)
        taps = self.polar.decode(bins)
        energies = (self.counts * _parallel_tap_sums(taps.square(), self.energy_plan)).sum((-2, -1))
        return taps, energies

    def directions(self, sources, target, dc_gain=1.0):
        fast = self.polar.fast_kernels
        taps, energies = self.taps_and_energies(sources, dc_gain=dc_gain)
        positive = energies > 0
        safe = torch.where(positive, energies, 1.0)
        scales = target * torch.where(positive, (safe / self.dimensions).rsqrt(), 0.0)
        applied = taps * scales.index_select(0, self.owners)[:, None, None]
        if dc_gain != 1.0:
            boost = packed_fixed_dc_boost if fast is None else fast.packed_dc_boost
            applied, _, _ = boost(applied, self.counts, self.energy_plan, self.owners, gain=dc_gain)
        return [
            x.reshape_as(y) for x, y in zip(applied.split(self.polar.sizes), sources, strict=True)
        ]


class Orc(torch.optim.Optimizer):
    """Apply Fourier Polar Express updates to convolution weights.

    Construct Orc before the forward pass to observe convolution geometry.
    Use auxiliary AdamW for single-tap weights, biases, and other parameters.
    Set dc_gain to 0.5 or 2.0 to adjust the constant component at fixed RMS.
    Set graph_replay=True to capture compatible CUDA updates.
    Call close() to remove hooks and release graphs.
    """

    def __init__(
        self,
        layers,
        *,
        lr,
        cutoff=SHORT_CHANNEL_CUTOFF,
        momentum=MOMENTUM,
        nesterov=True,
        target=TARGET_RMS,
        weight_decay=0.0,
        dc_gain=1.0,
        graph_replay=False,
    ):
        _validate_options(lr, cutoff, momentum, target, weight_decay)
        if not isinstance(graph_replay, bool):
            raise TypeError("graph_replay must be a bool")
        if dc_gain not in (0.5, 1.0, 2.0):
            raise ValueError("Expected dc_gain of 0.5, 1.0 or 2.0")
        layers = tuple(dict.fromkeys(layers))
        layouts = {}
        for layer in layers:
            if not isinstance(layer, _MODULES) or not isinstance(layer.weight, nn.Parameter):
                raise TypeError("Expected convolution modules with registered weight parameters")
            if not layer.weight.dtype.is_floating_point:
                raise TypeError("Orc requires real convolution weights")
            if math.prod(layer.kernel_size) == 1:
                raise ValueError("Use auxiliary AdamW for single-tap convolution weights")
            layout = (layer.groups, isinstance(layer, TRANSPOSED_CONV_MODULES))
            if layouts.setdefault(layer.weight, layout) != layout:
                raise ValueError("A shared weight must have a consistent grouped channel layout")
        self._layouts = layouts
        super().__init__(
            list(layouts),
            dict(
                lr=lr,
                cutoff=cutoff,
                momentum=momentum,
                nesterov=nesterov,
                target=target,
                weight_decay=weight_decay,
                dc_gain=float(dc_gain),
            ),
        )
        self._observed = defaultdict(dict)
        self._last_geometry = {}
        self._packed_plans = OrderedDict()
        self._graph = GraphReplay() if graph_replay else None
        self._handles = [
            layer.register_forward_hook(self._capture, with_kwargs=True) for layer in layers
        ]

    @classmethod
    def from_model(cls, model, **options):
        """Select spatial convolution weights with more than one tap."""
        return cls(
            (
                layer
                for layer in model.modules()
                if isinstance(layer, _MODULES)
                and math.prod(layer.kernel_size) > 1
                and layer.weight.requires_grad
            ),
            **options,
        )

    def close(self):
        """Release geometry hooks and cached observations."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._observed.clear()
        self._last_geometry.clear()
        self._packed_plans.clear()
        if self._graph is not None:
            self._graph.close()

    def _capture(self, layer, args, kwargs, output):
        weight = layer.weight
        if not output.requires_grad or not weight.requires_grad:
            return
        inputs = args[0] if args else kwargs["input"]
        dims = len(layer.kernel_size)
        batch = inputs.shape[0] if inputs.ndim == dims + 2 else 1
        if batch == 0:
            return
        geometry = module_rms_geometry(
            layer, tuple(inputs.shape[-dims:]), tuple(output.shape[-dims:])
        )

        def observe(gradient):
            if self._handles:
                calls = self._observed[weight]
                _, uses = calls.get(id(geometry), (geometry, 0))
                calls[id(geometry)] = geometry, uses + batch

        output.register_hook(observe)

    def zero_grad(self, set_to_none=True):
        """Clear gradients and their recorded geometry."""
        super().zero_grad(set_to_none=set_to_none)
        self._observed.clear()

    def load_state_dict(self, state_dict):
        """Restore the FP32 momentum without rounding through the weight dtype."""
        if self._graph is not None:
            self._graph.close()
        super().load_state_dict(state_dict)
        for group, saved in zip(self.param_groups, state_dict["param_groups"], strict=True):
            group.setdefault("dc_gain", 1.0)
            for param, key in zip(group["params"], saved["params"], strict=True):
                momentum = state_dict["state"].get(key, {}).get("momentum_buffer")
                if momentum is not None:
                    self.state[param]["momentum_buffer"] = momentum.to(
                        device=param.device, dtype=torch.float32, copy=True
                    )
        self._observed.clear()
        self._last_geometry.clear()
        self._packed_plans.clear()

    def _momentum(self, weight, gradient):
        state = self.state[weight]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(gradient)
        return state["momentum_buffer"]

    def _packed_polar(self, weights, cutoff):
        return _PackedPolar(weights, cutoff, _fast_cuda(weights[0].device))

    def _make_packed_plan(self, weights, geometries, cutoff):
        return _PackedBatch(weights, geometries, self._packed_polar(weights, cutoff))

    def _packed_plan(self, batch, cutoff):
        weights, geometries = zip(*batch, strict=True)
        key = (cutoff, weights[0].device, weights, tuple(id(g) for g in geometries))
        plan = self._packed_plans.get(key)
        if plan is None:
            plan = self._make_packed_plan(weights, geometries, cutoff)
            self._packed_plans[key] = plan
            if len(self._packed_plans) > 8:
                self._packed_plans.popitem(last=False)
        else:
            self._packed_plans.move_to_end(key)
        return plan

    def _packed_inputs(self, batch, group):
        plan = self._packed_plan(batch, group["cutoff"])
        weights = [weight for weight, _ in batch]
        gradients = [weight.grad.float() for weight in weights]
        buffers = [
            self._momentum(weight, gradient)
            for weight, gradient in zip(weights, gradients, strict=True)
        ]
        beta = group["momentum"]
        torch._foreach_lerp_(buffers, gradients, 1 - beta)
        sources = torch._foreach_lerp(gradients, buffers, beta) if group["nesterov"] else buffers
        return plan, sources

    def _packed_direction(self, batch, group):
        plan, sources = self._packed_inputs(batch, group)
        return plan.directions(sources, group["target"], group["dc_gain"])

    def _packed_update(self, batch, group):
        directions = self._packed_direction(batch, group)
        weights = [weight for weight, _ in batch]
        if group["weight_decay"]:
            if weights[0].dtype in _LOW_PRECISION:
                for weight, direction in zip(weights, directions, strict=True):
                    _decayed_low_precision_write_(
                        weight, direction, group["lr"], group["weight_decay"]
                    )
                return
            torch._foreach_mul_(weights, 1 - group["lr"] * group["weight_decay"])
        torch._foreach_add_(weights, directions, alpha=-group["lr"])

    def _generic_directions(self, batch, sources, cutoff):
        layouts = [
            _channel_layout(source, *layout)
            for source, (_, _, layout, _) in zip(sources, batch, strict=True)
        ]
        grouped = layouts[0] if len(layouts) == 1 else torch.cat(layouts)
        fast = _fast_cuda(grouped.device)
        if fast is None:
            directions = _raw_direction(grouped, cutoff)
        else:
            directions = fast.try_spatial_direction(grouped, cutoff)
            if directions is None:
                directions = _raw_direction(grouped, cutoff, polar_map=fast.matrix_polar)
        short, long = sorted(grouped.shape[1:3])
        fast_diagonal = 2 <= short <= 8 and long <= 16
        sizes = [source.shape[0] for source in layouts]
        applied = []
        for direction, (weight, group, (_, transposed), geometry) in zip(
            directions.split(sizes), batch, strict=True
        ):
            scale = group["target"] * _physical_scale(direction, geometry)
            dc_gain = group["dc_gain"]
            direction = direction.transpose(1, 2) if transposed else direction
            direction = direction * scale
            if dc_gain != 1.0 and math.prod(direction.shape[3:]) > 1:
                if fast is None:
                    direction = _match_dc_gain(direction, geometry, dc_gain)
                else:
                    direction = fast.match_dc_gain(
                        direction,
                        geometry,
                        dc_gain,
                        reference=_match_dc_gain,
                        fast_diagonal=fast_diagonal,
                    )
            applied.append(direction.reshape_as(weight))
        return applied

    def _generic_update(self, batch, cutoff):
        sources = []
        for weight, group, _, _ in batch:
            gradient = weight.grad.float()
            momentum = self._momentum(weight, gradient)
            beta = group["momentum"]
            momentum.lerp_(gradient, 1 - beta)
            sources.append(gradient.lerp(momentum, beta) if group["nesterov"] else momentum)
        directions = self._generic_directions(batch, sources, cutoff)
        for direction, (weight, group, _, _) in zip(directions, batch, strict=True):
            if group["weight_decay"]:
                if weight.dtype in _LOW_PRECISION:
                    _decayed_low_precision_write_(
                        weight, direction, group["lr"], group["weight_decay"]
                    )
                    continue
                weight.mul_(1 - group["lr"] * group["weight_decay"])
            weight.add_(direction, alpha=-group["lr"])

    def _generic_updates(self, batches):
        for (device, cutoff, _, _), batch in batches.items():
            with torch.autocast(device.type, enabled=False):
                self._generic_update(batch, cutoff)

    @torch.no_grad()
    def step(self, closure=None):
        """Update momentum, normalize the polar direction, and step the weights."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        batches = defaultdict(list)
        packed = defaultdict(list)
        for group_index, group in enumerate(self.param_groups):
            for weight in group["params"]:
                if weight.grad is None:
                    continue
                layout = self._layouts.get(weight)
                observed = self._observed.get(weight) or self._last_geometry.get(weight)
                if layout is None or not observed:
                    raise RuntimeError("Orc needs geometry from a registered convolution backward")
                if weight.grad.layout != torch.strided:
                    raise RuntimeError("Orc requires dense gradients")
                self._last_geometry[weight] = observed
                groups, transposed = layout
                shape = tuple(weight.shape[2:])
                if groups == 1 and not transposed and shape == (3, 3) and len(observed) == 1:
                    geometry, _ = next(iter(observed.values()))
                    if geometry.counts is not None:
                        packed[weight.device, weight.dtype, group_index].append((weight, geometry))
                        continue
                if transposed:
                    channels = (weight.shape[1], weight.shape[0] // groups)
                else:
                    channels = (weight.shape[0] // groups, weight.shape[1])
                batches[weight.device, group["cutoff"], channels, shape].append(
                    (weight, group, layout, observed)
                )

        for (device, _, group_index), batch in packed.items():
            group = self.param_groups[group_index]
            with torch.autocast(device.type, enabled=False):
                if self._graph is None or not self._graph.packed(self, batch, group):
                    self._packed_update(batch, group)

        if self._graph is None or not self._graph.generic(self, batches):
            self._generic_updates(batches)
        self._observed.clear()
        return loss
