"""CUDA Graph replay for optimizer updates."""

import math
from functools import partial
from itertools import pairwise
from numbers import Real
from weakref import ref

import torch


def _dense(tensor):
    return (
        tensor.dtype == torch.float32
        and tensor.layout == torch.strided
        and not tensor.is_inference()
        and (
            tensor.is_contiguous()
            or (tensor.ndim == 4 and tensor.is_contiguous(memory_format=torch.channels_last))
            or (tensor.ndim == 5 and tensor.is_contiguous(memory_format=torch.channels_last_3d))
        )
    )


def _layout(tensor):
    return tensor.shape, tensor.stride()


def _anchor(tensor):
    return id(tensor), tensor.data_ptr(), _layout(tensor)


def _disjoint(tensors):
    spans = sorted((t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in tensors)
    return all(left[1] <= right[0] for left, right in pairwise(spans))


def _settings(groups):
    options, schedule = [], []
    for group in groups:
        rate, decay = group["lr"], group["weight_decay"]
        beta, nest = group["momentum"], group["nesterov"]
        target, gain = group["target"], group["dc_gain"]
        if not isinstance(nest, bool) or not all(
            isinstance(x, Real) and math.isfinite(x) for x in (rate, decay, beta, target, gain)
        ):
            return None
        alpha, shrink = -rate, 1 - rate * decay
        if max(abs(alpha), abs(shrink)) > torch.finfo(torch.float32).max:
            return None
        options.append((beta, nest, target, gain))
        schedule.append((alpha, shrink, bool(decay)))
    return tuple(options), tuple(schedule)


class _Capture:
    def __init__(
        self, stream, weights, buffers, gradients, apply, group_indices, packed, keep_alive
    ):
        self.stream = stream
        self.weights = weights
        self.buffers = buffers
        self.gradients = tuple(torch.zeros_like(g) for g in gradients)
        self.apply = apply
        self.keep_alive = keep_alive
        self.group_indices = group_indices
        self.packed = packed
        count = max(group_indices) + 1
        self.alpha = tuple(weights[0].new_zeros(()) for _ in range(count))
        self.shrink = tuple(weights[0].new_ones(()) for _ in range(count))
        self.schedule = ((0.0, 1.0, False),) * count

        # Update live version counters during replay.
        self.weight_aliases = tuple(w.data for w in weights)
        self.buffer_aliases = tuple(b.data for b in buffers)
        side = torch.cuda.Stream(device=stream.device)
        side.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(side):
                scratch_weights = tuple(torch.zeros_like(w) for w in weights)
                scratch_buffers = tuple(torch.zeros_like(b) for b in buffers)
                for _ in range(3):
                    self._arithmetic(scratch_weights, scratch_buffers)
                del scratch_weights, scratch_buffers
                with torch.cuda.graph(self.graph, stream=side):
                    self._arithmetic(self.weight_aliases, self.buffer_aliases)
        finally:
            # Wait for pending work after a failed capture.
            stream.wait_stream(side)
        self._native_lifetime = hasattr(self.graph, "retain_object")
        if self._native_lifetime:
            self.graph.retain_object(
                (
                    self.weight_aliases,
                    self.buffer_aliases,
                    self.gradients,
                    self.alpha,
                    self.shrink,
                    self.apply,
                    self.keep_alive,
                ),
                synchronize_before_release=True,
            )

    def _arithmetic(self, weights, buffers):
        directions = self.apply(self.gradients, buffers)
        if self.packed:
            torch.ops.aten._foreach_mul_.Tensor(weights, self.shrink[0])
        for weight, direction, group in zip(weights, directions, self.group_indices, strict=True):
            if not self.packed:
                weight.mul_(self.shrink[group])
            weight.addcmul_(self.alpha[group], direction)

    def update(self, gradients, schedule):
        torch._foreach_copy_(self.gradients, gradients)
        for i, ((alpha, shrink, _), (previous_alpha, previous_shrink, _)) in enumerate(
            zip(schedule, self.schedule, strict=True)
        ):
            if alpha != previous_alpha:
                self.alpha[i].fill_(alpha)
            if shrink != previous_shrink:
                self.shrink[i].fill_(shrink)
        self.schedule = schedule
        self.graph.replay()
        torch.autograd.graph.increment_version(self.buffers)
        torch.autograd.graph.increment_version(self.weights)
        decayed = [
            w for w, i in zip(self.weights, self.group_indices, strict=True) if schedule[i][2]
        ]
        if decayed:
            torch.autograd.graph.increment_version(decayed)

    def close(self):
        # Keep tensors referenced by the graph alive.
        if self.graph is not None:
            self.stream.synchronize()
            self.graph = None

    def __del__(self):
        if not getattr(self, "_native_lifetime", True):
            try:
                self.close()
            except (RuntimeError, AttributeError):
                pass


class GraphReplay:
    """Capture CUDA FP32 updates with stable layouts."""

    def __init__(self):
        self._entries = {}
        self.replays = 0

    def close(self):
        for entry in self._entries.values():
            if entry is not None:
                entry.close()
        self._entries.clear()

    def _eligible(self, weights):
        return (
            bool(weights)
            and weights[0].is_cuda
            and not torch.version.hip
            and not torch.is_inference_mode_enabled()
            and all(w.device == weights[0].device and _dense(w) and _dense(w.grad) for w in weights)
            and not torch.cuda.is_current_stream_capturing()
        )

    def _update(self, optimizer, weights, key, groups, indices, build, *, packed, keep_alive=()):
        settings = _settings(groups)
        if settings is None:
            return False
        options, schedule = settings
        gradients = tuple(w.grad for w in weights)
        buffers = tuple(optimizer._momentum(w, g) for w, g in zip(weights, gradients, strict=True))
        if not all(b.device == weights[0].device and _dense(b) for b in buffers):
            return False
        # Recheck aliasing because gradient addresses may change.
        if not _disjoint(weights + buffers + gradients):
            return False
        stream = torch.cuda.current_stream(weights[0].device)
        key = (
            stream,
            key,
            tuple(map(_anchor, weights)),
            tuple(map(_anchor, buffers)),
            tuple(map(_layout, gradients)),
            options,
            indices,
            torch.get_float32_matmul_precision(),
            torch.get_deterministic_debug_mode(),
        )
        if key not in self._entries:
            if len(self._entries) >= 2:
                return False
            try:
                entry = _Capture(
                    stream, weights, buffers, gradients, build(options), indices, packed, keep_alive
                )
            except RuntimeError:
                entry = None
            self._entries[key] = entry
        entry = self._entries[key]
        if entry is None:
            return False
        entry.update(gradients, schedule)
        self.replays += 1
        return True

    def packed(self, optimizer, batch, group):
        weights = tuple(w for w, _ in batch)
        if not weights[0].is_cuda or torch.version.hip:
            return False
        with torch.cuda.device(weights[0].device):
            if not self._eligible(weights):
                return False
            plan = optimizer._packed_plan(batch, group["cutoff"])

            def build(options):
                ((beta, nest, target, gain),) = options
                directions = partial(plan.directions, target=target, dc_gain=gain)

                def apply(gradients, buffers):
                    torch._foreach_lerp_(buffers, gradients, 1 - beta)
                    sources = torch._foreach_lerp(gradients, buffers, beta) if nest else buffers
                    return directions(sources)

                return apply

            return self._update(
                optimizer, weights, plan, (group,), (0,) * len(weights), build, packed=True
            )

    def generic(self, optimizer, batches):
        if not batches:
            return False
        device = next(iter(batches))[0]
        if device.type != "cuda" or torch.version.hip or any(key[0] != device for key in batches):
            return False
        work = tuple((key[1], tuple(batch)) for key, batch in batches.items())
        rows = [row for _, batch in work for row in batch]
        if any(len(observed) != 1 for _, _, _, observed in rows):
            return False
        weights = tuple(row[0] for row in rows)
        with torch.cuda.device(device), torch.autocast(device.type, enabled=False):
            if not self._eligible(weights):
                return False
            lookup = {}
            groups, indices, geometry_keys = [], [], []
            for _, group, layout, observed in rows:
                if id(group) not in lookup:
                    lookup[id(group)] = len(groups)
                    groups.append(group)
                indices.append(lookup[id(group)])
                geometry_keys.append(
                    (
                        layout,
                        tuple(
                            (id(g), uses if len(observed) > 1 else 1)
                            for g, uses in observed.values()
                        ),
                    )
                )

            from ._optimizer import _chart

            charts = tuple(_chart(tuple(batch[0][0].shape[2:]), device) for _, batch in work)
            owner = ref(optimizer)

            def build(options):
                # Store the settings used by the captured update.
                fixed = []
                index = 0
                for cutoff, batch in work:
                    group_rows = []
                    for weight, _, layout, observed in batch:
                        _, _, target, gain = options[indices[index]]
                        group_rows.append(
                            (weight, {"target": target, "dc_gain": gain}, layout, observed)
                        )
                        index += 1
                    fixed.append((cutoff, group_rows))

                def apply(gradients, buffers):
                    directions = []
                    index = 0
                    for cutoff, batch in fixed:
                        sources = []
                        for _ in batch:
                            beta, nest, _, _ = options[indices[index]]
                            gradient, buffer = gradients[index], buffers[index]
                            buffer.lerp_(gradient, 1 - beta)
                            sources.append(gradient.lerp(buffer, beta) if nest else buffer)
                            index += 1
                        directions.extend(owner()._generic_directions(batch, sources, cutoff))
                    return directions

                return apply

            key = (tuple((cutoff, len(batch)) for cutoff, batch in work), tuple(geometry_keys))
            return self._update(
                optimizer,
                weights,
                key,
                groups,
                tuple(indices),
                build,
                packed=False,
                keep_alive=charts,
            )
