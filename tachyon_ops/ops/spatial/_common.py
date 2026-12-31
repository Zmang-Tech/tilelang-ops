"""Shared helpers for the spatial operator family (conv / pool / pad / grid / upsample)."""

from dataclasses import dataclass
from typing import Any, Callable

import torch

from ...common import (
    ceildiv,
    config_key,
    flatten_tensor,
    normalize_backend,
    prod,
    unflatten_tensor,
)
from ...flat import (
    Slot,
    alloc_slot_tensor,
    build_flat_prim_func,
    make_slots,
    run_flat_kernel,
)
from ...registry import OpCase, register


def _aten(op, overload, *args, **kwargs):
    packet = getattr(torch.ops.aten, op)
    fn = getattr(packet, overload) if overload else packet.default
    return fn(*args, **kwargs)


def as_pair(value):
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return (int(value[0]), int(value[0]))
        return (int(value[0]), int(value[1]))
    return (int(value), int(value))


def as_triple(value):
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return (int(value[0]),) * 3
        return (int(value[0]), int(value[1]), int(value[2]))
    return (int(value),) * 3


def pool_output_size(in_size, kernel, pad, stride, dilation, ceil_mode):
    """Exact ATen pooling_output_shape_pad_lr (symmetric padding)."""
    in_size = int(in_size)
    kernel = int(kernel)
    pad = int(pad)
    stride = int(stride)
    dilation = int(dilation)
    numerator = in_size + 2 * pad - dilation * (kernel - 1) - 1 + (stride - 1 if ceil_mode else 0)
    out = numerator // stride + 1
    if ceil_mode and (out - 1) * stride >= in_size + pad:
        out -= 1
    return out


def adaptive_start(i, out_size, in_size):
    return (i // out_size) * in_size + ((i % out_size) * in_size) // out_size


def adaptive_end(i, out_size, in_size):
    return 1 + (((i + 1) * in_size) - 1) // out_size


def spatial_pads(pad, ndim):
    """Convert PyTorch pad list (last dim first) to per-spatial-axis (left, right)."""
    pad = [int(p) for p in pad]
    pads = [(0, 0)] * ndim
    for pair in range(len(pad) // 2):
        axis = ndim - 1 - pair
        pads[axis] = (pad[2 * pair], pad[2 * pair + 1])
    return pads


def strides_of(shape):
    shape = tuple(int(s) for s in shape)
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def decode_flat(idx, shape):
    """Decode a flat output index into coordinate expressions."""
    shape = tuple(int(s) for s in shape)
    strides = strides_of(shape)
    return [(idx // strides[d]) % shape[d] for d in range(len(shape))]


def flat_index(coords, shape):
    strides = strides_of(shape)
    expr = 0
    for c, s in zip(coords, strides):
        expr = expr + c * s
    return expr


def clamp_int(expr, lo, hi):
    import tilelang.language as T

    return T.max(lo, T.min(expr, hi))


def safe_index(coords, shape):
    """Flat index with every coordinate clamped into [0, shape[d)-1] (safe speculative load)."""
    clamped = [clamp_int(c, 0, int(s) - 1) for c, s in zip(coords, shape)]
    return flat_index(clamped, shape)


def int_expr_shape(shape):
    return tuple(int(s) for s in shape)


@dataclass
class FlatPlan:
    slots: list
    macro_factory: Callable[[], Any]
    grid: int
    threads: int
    input_getters: list
    out_specs: list  # list of ((shape...), torch.dtype)


def make_flat_plan(
    input_specs,
    out_specs,
    macro_factory,
    work,
    threads=128,
    input_getters=None,
):
    """Build a FlatPlan.

    input_specs: list of (length, tl_dtype) or Slot
    out_specs: list of ((shape...), torch.dtype, tl_dtype)
    """
    in_slots = []
    for spec in input_specs:
        if isinstance(spec, Slot):
            in_slots.append(spec)
        else:
            length, tl_dtype = spec
            in_slots.append(Slot(int(length), tl_dtype))
    out_slots = []
    clean_out = []
    for spec in out_specs:
        shape, dtype, tl_dtype = spec
        shape = tuple(int(s) for s in shape)
        out_slots.append(Slot(max(1, prod(shape)), tl_dtype))
        clean_out.append((shape, dtype))
    slots = make_slots(in_slots, out_slots)
    if input_getters is None:
        input_getters = []
    threads = int(threads)
    grid = max(1, ceildiv(int(work), threads))
    return FlatPlan(
        slots=slots,
        macro_factory=macro_factory,
        grid=grid,
        threads=threads,
        input_getters=list(input_getters),
        out_specs=clean_out,
    )


def _first_device(value):
    if isinstance(value, torch.Tensor):
        return value.device
    if isinstance(value, (list, tuple)):
        for item in value:
            try:
                return _first_device(item)
            except ValueError:
                pass
    if isinstance(value, dict):
        for item in value.values():
            try:
                return _first_device(item)
            except ValueError:
                pass
    raise ValueError("no tensor found in inputs")


def register_flat_op(
    name,
    config,
    make_inputs,
    reference,
    build_plan,
    compare=None,
    tol=None,
    notes="",
    cann_mode="kernel",
):
    def build_kernels(cfg, backend):
        backend = normalize_backend(backend)
        plan = build_plan(cfg, backend)
        return [build_flat_prim_func(backend, plan.slots, plan.macro_factory(), plan.grid, plan.threads)]

    def impl(inputs, cfg, backend):
        backend = normalize_backend(backend)
        plan = build_plan(cfg, backend)
        device = _first_device(inputs)
        buffers = [alloc_slot_tensor(s, device) for s in plan.slots]
        for i, getter in enumerate(plan.input_getters):
            tensor = getter(inputs)
            buffers[i] = flatten_tensor(tensor)
        key = config_key(cfg) + "|" + name + "|" + backend
        run_flat_kernel(name, backend, key, plan.slots, plan.macro_factory, plan.grid, plan.threads, buffers)
        outs = []
        for i, (shape, dtype) in enumerate(plan.out_specs):
            outs.append(unflatten_tensor(buffers[8 + i], shape, dtype))
        if len(outs) == 1:
            return outs[0]
        return tuple(outs)

    return register(
        OpCase(
            name=name,
            group="spatial",
            config=config,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            compare=compare,
            tol=tol,
            cann_mode=cann_mode,
            notes=notes,
        )
    )


def rand_tensor(shape, device, lo=None, hi=None, scale=None, dtype=torch.float32):
    if lo is not None and hi is not None:
        t = torch.rand(tuple(shape), dtype=torch.float32, device=device) * (hi - lo) + lo
    elif scale is not None:
        t = torch.randn(tuple(shape), dtype=torch.float32, device=device) * scale
    else:
        t = torch.randn(tuple(shape), dtype=torch.float32, device=device)
    return t.to(dtype)
