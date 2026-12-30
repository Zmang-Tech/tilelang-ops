"""Shared helpers for the indexing operator family (CUDA + CANN).

Every numerical device result in this package is computed by a TileLang
``@T.macro`` body launched through the fixed 8-input/4-output flat wrapper.
PyTorch is used only for shape metadata, allocation, flattening and views.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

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
    torch_dtype_of,
    triton_tl_dtype,
    unflatten_tensor,
)
from tilelang_ops.elementwise_core import _aten, make_random_tensor
from tilelang_ops.flat import (
    Slot,
    alloc_slot_tensor,
    build_flat_prim_func,
    make_slots,
    run_flat_kernel,
)
from tilelang_ops.registry import OpCase, register

THREADS = 64


def aten(op: str, overload: Optional[str] = None, *args, **kwargs):
    """Call an ATen operator overload (``None`` selects the default overload)."""
    return _aten(op, overload, *args, **kwargs)


def tl_dtype(dtype: Any) -> str:
    return triton_tl_dtype(dtype)


def torch_of(dtype: Any) -> torch.dtype:
    return torch_dtype_of(dtype)


def strides_of(shape) -> list[int]:
    return list(contiguous_strides(tuple(int(d) for d in shape)))


def coord(idx, shape, d: int):
    """TIR expression for coordinate ``d`` of flat index ``idx`` in ``shape``."""
    st = strides_of(shape)
    return (idx // int(st[d])) % int(shape[d])


def flat_offset(coords, shape):
    """TIR expression for the flat offset of coordinate expressions in ``shape``."""
    st = strides_of(shape)
    expr = 0
    for c, s in zip(coords, st):
        if int(s) != 0:
            expr = expr + c * int(s)
    return expr


def broadcast_offset(idx, in_shape, out_shape):
    """Flat offset in a contiguous broadcast ``in_shape`` for flat ``idx`` of ``out_shape``."""
    in_shape = tuple(int(d) for d in in_shape)
    out_shape = tuple(int(d) for d in out_shape)
    if in_shape == out_shape:
        return idx
    padded, strides = broadcast_input_layout(in_shape, out_shape)
    out_st = strides_of(out_shape)
    expr = 0
    for d in range(len(out_shape)):
        if int(strides[d]) != 0 and int(padded[d]) != 1:
            expr = expr + ((idx // int(out_st[d])) % int(out_shape[d])) * int(strides[d])
    return expr


def all_of(conds):
    """Conjoin TIR boolean expressions with ``T.And`` (``None`` when empty)."""
    conds = [c for c in conds if c is not None]
    if not conds:
        return None
    out = conds[0]
    for c in conds[1:]:
        out = T.And(out, c)
    return out


def _out_slot(out_shape, out_dtype):
    n = prod(tuple(int(d) for d in out_shape))
    return Slot(max(1, n), tl_dtype(out_dtype)), n


def _grid(n, threads):
    return max(1, ceildiv(max(1, int(n)), int(threads)))


@dataclass
class KernelDesc:
    """Description of one flat kernel launch (used by build_kernels and impl)."""

    tag: str
    slots: list[Slot]
    macro_factory: Callable[[], Any]
    grid: int
    threads: int


def map_desc(tag, in_slots, out_shape, out_dtype, expr_fn, threads=THREADS):
    """Kernel writing ``O0[j] = expr_fn(j, I0..I7)`` for ``j < prod(out_shape)``."""
    out_slot, n = _out_slot(out_shape, out_dtype)
    slots = make_slots(list(in_slots), [out_slot])
    thr = int(threads)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            O0[j] = expr_fn(j, I0, I1, I2, I3, I4, I5, I6, I7)

    return KernelDesc(tag, slots, lambda: body, _grid(n, thr), thr)


def store_desc(tag, in_slots, out_shape, out_dtype, n_items, index_fn, value_fn, threads=THREADS):
    """Kernel writing ``O0[index_fn(j)] = value_fn(j, I0..I7)`` for ``j < n_items``."""
    out_slot, _ = _out_slot(out_shape, out_dtype)
    slots = make_slots(list(in_slots), [out_slot])
    thr = int(threads)
    n = int(n_items)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            O0[index_fn(j)] = value_fn(j, I0, I1, I2, I3, I4, I5, I6, I7)

    return KernelDesc(tag, slots, lambda: body, _grid(n, thr), thr)


def cond_store_desc(tag, in_slots, out_shape, out_dtype, n_items, cond_fn, index_fn, value_fn, threads=THREADS):
    """Kernel writing ``O0[index_fn(j)] = value_fn(j)`` only where ``cond_fn(j)`` holds."""
    out_slot, _ = _out_slot(out_shape, out_dtype)
    slots = make_slots(list(in_slots), [out_slot])
    thr = int(threads)
    n = int(n_items)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            if cond_fn(j, I0, I1, I2, I3, I4, I5, I6, I7):
                O0[index_fn(j, I0, I1, I2, I3, I4, I5, I6, I7)] = value_fn(j, I0, I1, I2, I3, I4, I5, I6, I7)

    return KernelDesc(tag, slots, lambda: body, _grid(n, thr), thr)


def inplace_map_desc(tag, in_slots, n, expr_fn, threads=THREADS):
    """In-place kernel writing ``I0[j] = expr_fn(j, I0..I7)`` for ``j < n``."""
    slots = make_slots(list(in_slots), [])
    thr = int(threads)
    n = int(n)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            I0[j] = expr_fn(j, I0, I1, I2, I3, I4, I5, I6, I7)

    return KernelDesc(tag, slots, lambda: body, _grid(n, thr), thr)


def alloc_buffers(desc: KernelDesc, device: torch.device) -> list[torch.Tensor]:
    return [alloc_slot_tensor(s, device) for s in desc.slots]


def bind_inputs(buffers: list[torch.Tensor], tensors) -> None:
    for i, t in enumerate(tensors):
        if t is None:
            continue
        buffers[i] = flatten_tensor(t)


def exec_desc(op_name: str, cfg: dict[str, Any], backend: str, desc: KernelDesc, buffers) -> None:
    backend = normalize_backend(backend)
    key = config_key(cfg) + "|" + desc.tag + "|" + backend
    run_flat_kernel(op_name, backend, key, desc.slots, desc.macro_factory, desc.grid, desc.threads, buffers)


def run_map_desc(
    op_name: str,
    cfg: dict[str, Any],
    backend: str,
    desc: KernelDesc,
    tensors,
    out_shape,
    out_dtype,
    assemble=None,
):
    """Allocate + bind + launch one map kernel and reshape its flat output."""
    device = None
    for t in tensors:
        if t is not None:
            device = t.device
            break
    if device is None:
        raise RuntimeError("no input tensor available")
    buffers = alloc_buffers(desc, device)
    bind_inputs(buffers, tensors)
    exec_desc(op_name, cfg, backend, desc, buffers)
    out = unflatten_tensor(buffers[8], tuple(int(d) for d in out_shape), out_dtype)
    if assemble is not None:
        return assemble(out)
    return out


def build_desc_prim_funcs(descs, backend):
    backend = normalize_backend(backend)
    return [build_flat_prim_func(backend, d.slots, d.macro_factory(), d.grid, d.threads) for d in descs]


def register_indexing_case(
    name: str,
    config: dict[str, Any],
    make_inputs: Callable[[torch.device, dict[str, Any]], dict[str, Any]],
    reference: Callable[[dict[str, Any], dict[str, Any]], Any],
    build=None,
    *,
    impl=None,
    cann_mode: str = "kernel",
    inplace: bool = False,
    compare=None,
    tol=None,
    notes: str = "",
):
    """Register an indexing OpCase whose ``build(cfg)`` returns ``(descs, run_fn)``."""
    if build is None:
        if impl is None:
            raise ValueError(f"{name}: host case requires impl")
        build_kernels = None
        impl_fn = impl
    else:
        def build_kernels(cfg, backend):
            descs, _ = build(cfg)
            return build_desc_prim_funcs(descs, backend)

        def impl_fn(inputs, cfg, backend):
            descs, run_fn = build(cfg)
            return run_fn(inputs, cfg, backend, descs)

    return register(
        OpCase(
            name=name,
            group="indexing",
            config=config,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl_fn,
            build_kernels=build_kernels,
            compare=compare,
            tol=tol,
            cann_mode=cann_mode,
            inplace=inplace,
            notes=notes,
        )
    )


def simple_map_case(
    name: str,
    config: dict[str, Any],
    make_inputs,
    reference,
    input_keys,
    in_slots_fn,
    out_shape_fn,
    out_dtype,
    expr_fn_fn,
    *,
    assemble_fn=None,
    threads: int = THREADS,
    tol=None,
    notes: str = "",
):
    """Register a single-kernel map op: ``out.flat[j] = expr_fn(j, I0..I7)``."""

    def build(cfg):
        islots = in_slots_fn(cfg)
        oshape = tuple(int(d) for d in out_shape_fn(cfg))
        desc = map_desc("main", islots, oshape, out_dtype, expr_fn_fn(cfg), threads)

        def run(inputs, cfg_, backend, descs):
            tensors = [inputs[k] for k in input_keys]
            return run_map_desc(
                name, cfg_, backend, descs[0], tensors,
                tuple(int(d) for d in out_shape_fn(cfg_)), out_dtype,
                assemble=(assemble_fn(inputs) if assemble_fn is not None else None),
            )

        return [desc], run

    return register_indexing_case(name, config, make_inputs, reference, build, tol=tol, notes=notes)


def simple_inplace_map_case(
    name: str,
    config: dict[str, Any],
    make_inputs,
    reference,
    input_keys,
    in_slots_fn,
    n_out_fn,
    expr_fn_fn,
    *,
    threads: int = THREADS,
    tol=None,
    notes: str = "",
):
    """Register an in-place map op: ``self.flat[j] = expr_fn(j, I0..I7)``."""

    def build(cfg):
        islots = in_slots_fn(cfg)
        n = int(n_out_fn(cfg))
        desc = inplace_map_desc("main", islots, n, expr_fn_fn(cfg), threads)

        def run(inputs, cfg_, backend, descs):
            tensors = [inputs[k] for k in input_keys]
            self_t = tensors[0]
            device = self_t.device
            buffers = alloc_buffers(descs[0], device)
            for i, t in enumerate(tensors):
                buffers[i] = flatten_tensor(t)
            exec_desc(name, cfg_, backend, descs[0], buffers)
            if not self_t.is_contiguous():
                res = unflatten_tensor(buffers[0], tuple(self_t.shape), self_t.dtype)
                self_t.copy_(res)
            return self_t

        return [desc], run

    return register_indexing_case(
        name, config, make_inputs, reference, build, inplace=True, tol=tol, notes=notes
    )


__all__ = [
    "THREADS",
    "KernelDesc",
    "aten",
    "make_random_tensor",
    "tl_dtype",
    "torch_of",
    "strides_of",
    "coord",
    "flat_offset",
    "broadcast_offset",
    "all_of",
    "map_desc",
    "store_desc",
    "cond_store_desc",
    "inplace_map_desc",
    "alloc_buffers",
    "bind_inputs",
    "exec_desc",
    "run_map_desc",
    "build_desc_prim_funcs",
    "register_indexing_case",
    "simple_map_case",
    "simple_inplace_map_case",
]