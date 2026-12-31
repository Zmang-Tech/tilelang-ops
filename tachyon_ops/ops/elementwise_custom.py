"""Elementwise custom kernels that need loops (gcd, lcm, ...)."""

from __future__ import annotations

import torch
import tilelang.language as T

from ..common import (
    broadcast_input_layout,
    broadcast_shapes,
    ceildiv,
    compile_prim_func,
    config_key,
    contiguous_strides,
    flatten_tensor,
    normalize_backend,
    prod,
    unflatten_tensor,
)
from ..flat import Slot, alloc_slot_tensor, build_flat_prim_func, make_slots
from ..naming import strip_op_prefix
from ..registry import OpCase, register


def _offset_fn(in_shape, out_shape):
    if tuple(in_shape) == tuple(out_shape):
        return lambda idx: idx
    padded, strides = broadcast_input_layout(in_shape, out_shape)
    o_strides = contiguous_strides(out_shape)
    nd = len(out_shape)

    def off(idx):
        expr = 0
        for d in range(nd):
            coord = (idx // o_strides[d]) % out_shape[d]
            in_coord = 0 if padded[d] == 1 else coord
            expr = expr + in_coord * strides[d]
        return expr

    return off


def _build_int_kernel(op_name, mode, cfg, backend, inplace):
    backend = normalize_backend(backend)
    shapes = [tuple(int(d) for d in s) for s in cfg["shapes"]]
    out_shape = broadcast_shapes(*shapes)
    n = prod(out_shape)
    threads = int(cfg["threads"])
    grid = max(1, ceildiv(n, threads))
    tl_dtype = "int32"
    off0 = _offset_fn(shapes[0], out_shape)
    off1 = _offset_fn(shapes[1], out_shape)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * threads + tid
        if idx < n:
            x = T.alloc_var("int32")
            y = T.alloc_var("int32")
            a = T.alloc_var("int32")
            b = T.alloc_var("int32")
            r = T.alloc_var("int32")
            x = I0[off0(idx)]
            y = I1[off1(idx)]
            a = T.abs(x)
            b = T.abs(y)
            for _ in T.serial(32):
                if b != 0:
                    r = a % b
                    a = b
                    b = r
            if mode == "gcd":
                if inplace:
                    I0[idx] = a
                else:
                    O0[idx] = a
            else:
                if inplace:
                    I0[idx] = T.if_then_else(x == 0, 0, T.if_then_else(y == 0, 0, T.abs(x * y) // a))
                else:
                    O0[idx] = T.if_then_else(x == 0, 0, T.if_then_else(y == 0, 0, T.abs(x * y) // a))

    if inplace:
        out_slots = []
    else:
        out_slots = [Slot(n, tl_dtype)]
    slots = make_slots([Slot(prod(s), tl_dtype) for s in shapes], out_slots)
    return build_flat_prim_func(backend, slots, body, grid, threads), slots, out_shape, n, threads


_INT_KERNEL_CACHE = {}


def _make_case(op_name, mode):
    inplace = op_name.endswith("_")
    shapes = [[4, 8, 8], [1, 8, 1]]
    cfg = {"shapes": shapes, "threads": 256, "dtype": "int32"}

    def make_inputs(device, c):
        sh = [tuple(s) for s in c["shapes"]]
        return {
            "self": torch.randint(-12, 13, sh[0], dtype=torch.int32, device=device),
            "other": torch.randint(-12, 13, sh[1], dtype=torch.int32, device=device),
        }

    def reference(inputs, c):
        # PyTorch's CUDA jiterator implementation of gcd/lcm needs nvrtc-builtins,
        # which this host lacks; evaluate the same ATen kernel on CPU.
        aten_name = strip_op_prefix(op_name)
        packet = getattr(torch.ops.aten, aten_name)
        return packet.default(inputs["self"].cpu(), inputs["other"].cpu())

    def build_kernels(c, backend):
        prim, _, _, _, _ = _build_int_kernel(op_name, mode, c, backend, inplace)
        return [prim]

    def impl(inputs, c, backend):
        cache_key = (
            op_name, mode, tuple(tuple(int(d) for d in s) for s in shapes), int(c["threads"]),
            normalize_backend(backend), inplace,
        )
        cached = _INT_KERNEL_CACHE.get(cache_key)
        if cached is None:
            cached = _build_int_kernel(op_name, mode, c, backend, inplace)
            _INT_KERNEL_CACHE[cache_key] = cached
        prim, slots, out_shape, n, threads = cached
        device = inputs["self"].device
        buffers = [alloc_slot_tensor(s, device) for s in slots]
        buffers[0] = flatten_tensor(inputs["self"])
        buffers[1] = flatten_tensor(inputs["other"])
        key = config_key(c) + "|" + op_name
        kernel = compile_prim_func(op_name, key, prim, normalize_backend(backend))
        kernel(*buffers)
        if inplace:
            return inputs["self"]
        return unflatten_tensor(buffers[8], out_shape, torch.int32)

    return OpCase(
        name=op_name,
        group="elementwise",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        impl=impl,
        build_kernels=build_kernels,
        inplace=inplace,
        notes=f"{mode} via Euclidean-loop TileLang kernel",
    )


for _name, _mode in (("tachyon_gcd", "gcd"), ("tachyon_gcd_", "gcd"), ("tachyon_lcm", "lcm"), ("tachyon_lcm_", "lcm")):
    register(_make_case(_name, _mode))