"""Shared helpers for the nn operator family (CUDA + CANN).

Every numerical result in this package is produced by TileLang kernels built on
tilelang_ops.flat (one shared macro body per kernel lowers to both a CUDA
T.Kernel and an Ascend TA.SimtVF).  The helpers below only deal with shape
metadata, flat slot bookkeeping and kernel launch sequencing; they never compute
device results with torch.
"""

import torch
import tilelang.language as T

from tilelang_ops.common import (
    broadcast_input_layout,
    ceildiv,
    config_key,
    contiguous_strides,
    flatten_tensor,
    normalize_backend,
    prod,
    triton_tl_dtype,
    unflatten_tensor,
)
from tilelang_ops.flat import (
    Slot,
    alloc_slot_tensor,
    build_flat_prim_func,
    make_slots,
    run_flat_kernel,
)
from tilelang_ops.registry import OpCase, register

# Re-exported helpers recommended by docs/DEV_GUIDE.md.
from tilelang_ops.elementwise_core import _aten, make_random_tensor  # noqa: F401

FLOAT_TL = "float32"
INT64_TL = "int64"
UINT8_TL = "uint8"


def tl_dtype(dtype):
    """Map a torch dtype or dtype name to the TileLang dtype string."""
    return triton_tl_dtype(dtype)


def shape_offsets(in_shape, out_shape):
    """Return a function mapping a flat index of out_shape to a flat index of in_shape.

    The input is read as a contiguous broadcast of out_shape (a scalar input shape
    maps every index to offset 0).
    """
    in_shape = tuple(int(d) for d in in_shape)
    out_shape = tuple(int(d) for d in out_shape)
    if in_shape == out_shape:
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


# ---------------------------------------------------------------------------
# Building blocks for flat kernels
# ---------------------------------------------------------------------------


def build_elem_macro(formula, offsets, n, threads, arity):
    """Macro computing O0[idx] = formula(I0[offsets[0](idx)], ...) for idx < n.

    formula is a Python callable receiving TileLang scalar expressions and
    returning a TileLang scalar expression.  offsets holds one broadcast offset
    function per input slot.
    """

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * threads + tid
        if idx < n:
            if arity == 1:
                y = formula(I0[offsets[0](idx)])
            elif arity == 2:
                y = formula(I0[offsets[0](idx)], I1[offsets[1](idx)])
            elif arity == 3:
                y = formula(I0[offsets[0](idx)], I1[offsets[1](idx)], I2[offsets[2](idx)])
            elif arity == 4:
                y = formula(
                    I0[offsets[0](idx)],
                    I1[offsets[1](idx)],
                    I2[offsets[2](idx)],
                    I3[offsets[3](idx)],
                )
            elif arity == 5:
                y = formula(
                    I0[offsets[0](idx)],
                    I1[offsets[1](idx)],
                    I2[offsets[2](idx)],
                    I3[offsets[3](idx)],
                    I4[offsets[4](idx)],
                )
            else:
                y = formula(
                    I0[offsets[0](idx)],
                    I1[offsets[1](idx)],
                    I2[offsets[2](idx)],
                    I3[offsets[3](idx)],
                    I4[offsets[4](idx)],
                    I5[offsets[5](idx)],
                )
            O0[idx] = y

    return body


def build_reduce_macro(reduction, mean_div, n, threads):
    """Macro reducing I0[0..n) into O0[0] (mean when reduction == 1)."""

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        if bx == 0 and tid == 0:
            acc = T.alloc_var("float32")
            acc = 0.0
            for i in T.serial(n):
                acc = acc + I0[i]
            if reduction == 1:
                O0[0] = acc / mean_div
            else:
                O0[0] = acc

    return body


def make_kernel(slots, macro, grid, threads):
    return {
        "slots": slots,
        "macro": macro,
        "grid": max(1, int(grid)),
        "threads": int(threads),
    }


def plan_prim(backend, kern):
    return build_flat_prim_func(
        backend, kern["slots"], kern["macro"], kern["grid"], kern["threads"]
    )


def execute_plan(op_name, backend, cfg, plan, bind, device):
    """Compile/run a list of kernel dicts in order.

    bind(i, results) returns {slot_index: tensor} overrides for kernel i; results
    holds the flat buffer lists of the kernels already executed.
    """
    backend = normalize_backend(backend)
    results = []
    for i, kern in enumerate(plan):
        overrides = bind(i, results)
        bufs = [alloc_slot_tensor(s, device) for s in kern["slots"]]
        for slot_idx, tensor in overrides.items():
            bufs[slot_idx] = tensor
        key = f"{config_key(cfg)}|{op_name}|{backend}|k{i}"
        run_flat_kernel(
            op_name,
            backend,
            key,
            kern["slots"],
            lambda k=kern: k["macro"],
            kern["grid"],
            kern["threads"],
            bufs,
        )
        results.append(bufs)
    return results


def empty_meta_tensor(shape, dtype, device):
    """Allocate a metadata-only tensor with no elements (ATen's empty buffers/stats)."""
    return torch.empty(tuple(int(d) for d in shape), dtype=dtype, device=device)


# ---------------------------------------------------------------------------
# Generic elementwise (+ optional reduction) loss builder
# ---------------------------------------------------------------------------


def register_elem_reduction(
    name,
    cfg,
    tensor_order,
    formula_fn,
    make_inputs,
    reference,
    *,
    threads=128,
    tol=None,
    notes="",
    tags=(),
    scalar_output=True,
):
    """Register a loss-style op: elementwise per-element loss kernel + optional reduction.

    tensor_order lists the input tensors in slot order; cfg['input_shapes'] and
    cfg['input_dtypes'] describe them, cfg['out_shape'] is their broadcast shape
    and cfg['reduction'] selects none (0) / mean (1) / sum (2).  For reduction != 0
    the per-element losses are reduced by a second TileLang kernel (mean divides
    by the number of elements).
    """

    def _plan(c):
        out_shape = tuple(int(d) for d in c["out_shape"])
        n = prod(out_shape)
        thr = int(c["threads"])
        in_shapes = [tuple(int(d) for d in s) for s in c["input_shapes"]]
        in_dtypes = list(c["input_dtypes"])
        reduction = int(c["reduction"])
        base_formula = formula_fn(c)
        if scalar_output:
            formula = base_formula
        elif reduction == 1:
            inv_n = 1.0 / float(n) if n > 0 else 1.0

            def formula(*args):
                return base_formula(*args) * inv_n

        else:
            formula = base_formula
        offsets = [shape_offsets(s, out_shape) for s in in_shapes]
        in_slots = [Slot(prod(s), d) for s, d in zip(in_shapes, in_dtypes)]
        slots1 = make_slots(in_slots, [Slot(n, FLOAT_TL)])
        macro1 = build_elem_macro(formula, offsets, n, thr, len(in_slots))
        plan = [make_kernel(slots1, macro1, ceildiv(n, thr) if n > 0 else 1, thr)]
        if scalar_output and reduction != 0:
            slots2 = make_slots([Slot(n, FLOAT_TL)], [Slot(1, FLOAT_TL)])
            macro2 = build_reduce_macro(reduction, float(n), n, 32)
            plan.append(make_kernel(slots2, macro2, 1, 32))
        return plan

    def build_kernels(c, backend):
        backend = normalize_backend(backend)
        return [plan_prim(backend, k) for k in _plan(c)]

    def impl(inputs, c, backend):
        backend = normalize_backend(backend)
        out_shape = tuple(int(d) for d in c["out_shape"])
        reduction = int(c["reduction"])
        device = inputs[tensor_order[0]].device
        plan = _plan(c)

        def bind(i, results):
            if i == 0:
                return {j: flatten_tensor(inputs[key]) for j, key in enumerate(tensor_order)}
            return {0: results[0][8]}

        results = execute_plan(name, backend, c, plan, bind, device)
        if scalar_output and reduction != 0:
            return unflatten_tensor(results[1][8], (), torch.float32)
        return unflatten_tensor(results[0][8], out_shape, torch.float32)

    return register(
        OpCase(
            name=name,
            group="nn",
            config=cfg,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            tol=tol,
            cann_mode="kernel",
            notes=notes,
            tags=tuple(tags),
        )
    )


__all__ = [
    "FLOAT_TL",
    "INT64_TL",
    "UINT8_TL",
    "tl_dtype",
    "shape_offsets",
    "build_elem_macro",
    "build_reduce_macro",
    "make_kernel",
    "plan_prim",
    "execute_plan",
    "empty_meta_tensor",
    "register_elem_reduction",
    "_aten",
    "make_random_tensor",
]