"""Declarative elementwise operator family (CUDA + CANN)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch

from .common import (
    broadcast_input_layout,
    broadcast_shapes,
    compile_prim_func,
    config_key,
    contiguous_strides,
    flatten_tensor,
    normalize_backend,
    prod,
    torch_dtype_of,
    triton_tl_dtype,
    unflatten_tensor,
)
from .flat import (
    Slot,
    alloc_slot_tensor,
    build_flat_prim_func,
    make_slots,
    run_flat_kernel,
)
from .registry import OpCase, register
from .tuned_elementwise import build_vectorized_prim_func, plan_vector

_VECTOR_PRIM_CACHE: dict[str, Any] = {}


def _buffers_aligned(buffers, plan, arity: int, num_outputs: int, inplace: bool) -> bool:
    """Check that every buffer touched by a vectorized kernel is 16-byte aligned."""
    align = plan.alignment
    for i in range(arity):
        if buffers[i].data_ptr() % align != 0:
            return False
    if not inplace:
        for j in range(num_outputs):
            if buffers[8 + j].data_ptr() % align != 0:
                return False
    return True


def _aten(op: str, overload: Optional[str], *args, **kwargs):
    packet = getattr(torch.ops.aten, op)
    if overload:
        fn = getattr(packet, overload)
    else:
        fn = packet.default
    return fn(*args, **kwargs)


def make_random_tensor(
    shape: tuple[int, ...],
    dtype: Any,
    device: torch.device,
    gen: str = "normal",
    **kw,
):
    """Generate a reproducible random tensor with a semantic value preset."""
    shape = tuple(int(s) for s in shape)
    dt = torch_dtype_of(dtype)
    if gen == "normal":
        t = torch.randn(shape, dtype=torch.float32, device=device) * kw.get("scale", 1.0)
    elif gen == "small":
        t = torch.randn(shape, dtype=torch.float32, device=device) * kw.get("scale", 0.5)
    elif gen == "uniform":
        lo, hi = kw.get("lo", -1.0), kw.get("hi", 1.0)
        t = torch.rand(shape, dtype=torch.float32, device=device) * (hi - lo) + lo
    elif gen == "pos":
        lo, hi = kw.get("lo", 0.5), kw.get("hi", 2.5)
        t = torch.rand(shape, dtype=torch.float32, device=device) * (hi - lo) + lo
    elif gen == "unit":
        t = torch.rand(shape, dtype=torch.float32, device=device)
    elif gen == "bounded":
        lo, hi = kw.get("lo", -0.9), kw.get("hi", 0.9)
        t = torch.rand(shape, dtype=torch.float32, device=device) * (hi - lo) + lo
    elif gen == "tiny":
        t = torch.randn(shape, dtype=torch.float32, device=device) * 0.1
    elif gen == "int":
        lo, hi = kw.get("lo", -8), kw.get("hi", 9)
        t = torch.randint(lo, hi, shape, dtype=torch.int64, device=device).to(dt)
        return t
    elif gen == "int_pos":
        lo, hi = kw.get("lo", 1), kw.get("hi", 9)
        t = torch.randint(lo, hi, shape, dtype=torch.int64, device=device).to(dt)
        return t
    elif gen == "bool":
        t = torch.rand(shape, device=device) > 0.5
        return t.to(dt)
    elif gen == "complex":
        re = torch.randn(shape, dtype=torch.float32, device=device)
        im = torch.randn(shape, dtype=torch.float32, device=device)
        t = torch.complex(re, im)
        return t.to(dt)
    elif gen == "zeros":
        t = torch.zeros(shape, dtype=torch.float32, device=device)
    elif gen == "ones":
        t = torch.ones(shape, dtype=torch.float32, device=device)
    elif gen == "special":
        # A mix of finite values and NaN/Inf for predicate-like operators.
        t = torch.randn(shape, dtype=torch.float32, device=device)
        flat = t.reshape(-1)
        if flat.numel() > 0:
            flat[0] = float("nan")
        if flat.numel() > 1:
            flat[1] = float("inf")
        if flat.numel() > 2:
            flat[2] = float("-inf")
        if flat.numel() > 3:
            flat[3] = 0.0
    else:
        raise ValueError(f"unknown tensor generator {gen!r}")
    return t.to(dt)


@dataclass
class ElementwiseSpec:
    name: str
    formula: Callable[[dict[str, Any]], Callable[..., Any]]
    arity: int = 1
    inplace: bool = False
    dtype: str = "float32"
    dtypes: Optional[tuple[str, ...]] = None
    out_dtype: Optional[str] = None
    out_dtypes: Optional[tuple[str, ...]] = None
    shape: tuple[int, ...] = (1024,)
    shapes: Optional[tuple[tuple[int, ...], ...]] = None
    gens: tuple[str, ...] = ("normal",)
    gen_kwargs: tuple[dict[str, Any], ...] = ()
    params: dict[str, Any] = field(default_factory=dict)
    aten_op: Optional[str] = None
    aten_overload: Optional[str] = None
    reference: Optional[Callable[[dict[str, Any], dict[str, Any]], Any]] = None
    tol: Optional[tuple[float, float]] = None
    multi_output: bool = False
    num_outputs: int = 1
    threads: int = 256
    input_names: tuple[str, ...] = ("self", "other", "other2")
    tags: tuple[str, ...] = ()
    notes: str = ""
    group: str = "elementwise"


def _offset_fn(in_shape: tuple[int, ...], out_shape: tuple[int, ...]):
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


def build_elementwise_case(spec: ElementwiseSpec) -> OpCase:
    if spec.shapes is not None:
        in_shapes = tuple(tuple(int(d) for d in s) for s in spec.shapes)
    else:
        in_shapes = tuple(tuple(int(d) for d in spec.shape) for _ in range(spec.arity))
    if spec.shapes is None and spec.inplace:
        in_shapes = tuple(tuple(int(d) for d in spec.shape) for _ in range(spec.arity))
    out_shape = broadcast_shapes(*in_shapes)
    dtype_names = tuple(spec.dtypes) if spec.dtypes is not None else (spec.dtype,) * spec.arity
    if len(dtype_names) != spec.arity:
        raise ValueError(f"{spec.name}: dtypes must have length {spec.arity}")
    in_dtypes = tuple(torch_dtype_of(d) for d in dtype_names)
    out_dtype_name = spec.out_dtype or (spec.dtype if spec.dtype != "float32" or spec.dtypes is None else dtype_names[-1])
    num_outputs = spec.num_outputs if spec.num_outputs > 1 or spec.multi_output else 1
    out_dtype_names = tuple(spec.out_dtypes) if spec.out_dtypes is not None else (out_dtype_name,) * num_outputs
    if len(out_dtype_names) != num_outputs:
        raise ValueError(f"{spec.name}: out_dtypes must have length {num_outputs}")
    out_dtypes = tuple(torch_dtype_of(d) for d in out_dtype_names)
    out_dtype = out_dtypes[0]
    in_names = tuple(spec.input_names[: spec.arity])
    arity = spec.arity
    gens = tuple(spec.gens) + ("normal",) * max(0, spec.arity - len(spec.gens))
    gen_kwargs = tuple(spec.gen_kwargs) + ({},) * max(0, spec.arity - len(spec.gen_kwargs))
    n_in = prod(out_shape)
    n_out = n_in
    threads = spec.threads
    tl_in_dtypes = tuple(triton_tl_dtype(d) for d in in_dtypes)
    tl_out_dtypes = tuple(triton_tl_dtype(d) for d in out_dtypes)
    param_keys = tuple(spec.params)

    config = {
        "arity": spec.arity,
        "in_shapes": [list(s) for s in in_shapes],
        "out_shape": list(out_shape),
        "in_dtypes": list(dtype_names),
        "in_dtype": dtype_names[0],
        "out_dtype": out_dtype_name,
        "out_dtypes": list(out_dtype_names),
        "gens": list(gens),
        "params": dict(spec.params),
        "threads": threads,
    }

    def make_inputs(device: torch.device, cfg: dict[str, Any]):
        shapes = [tuple(int(d) for d in s) for s in cfg["in_shapes"]]
        gs = cfg["gens"]
        inputs: dict[str, Any] = {}
        for i, name in enumerate(in_names):
            kw = dict(gen_kwargs[i]) if i < len(gen_kwargs) else {}
            inputs[name] = make_random_tensor(shapes[i], in_dtypes[i], device, gs[i], **kw)
        for k in param_keys:
            inputs[k] = cfg["params"][k]
        return inputs

    def reference(inputs: dict[str, Any], cfg: dict[str, Any]):
        if spec.reference is not None:
            return spec.reference(inputs, cfg)
        if spec.aten_op is None:
            raise RuntimeError(f"elementwise op {spec.name!r} has no reference")
        args = [inputs[name] for name in in_names]
        kwargs = {k: inputs[k] for k in param_keys}
        return _aten(spec.aten_op, spec.aten_overload, *args, **kwargs)

    def _make_offsets(cfg: dict[str, Any]):
        shapes = [tuple(int(d) for d in s) for s in cfg["in_shapes"]]
        oshape = tuple(int(d) for d in cfg["out_shape"])
        return [_offset_fn(s, oshape) for s in shapes], oshape

    def _macro_factory(cfg: dict[str, Any]):
        import tilelang.language as T

        f = spec.formula(cfg)
        offs, oshape = _make_offsets(cfg)
        n = prod(oshape)
        thr = int(cfg.get("threads", threads))
        inplace = spec.inplace
        arity = spec.arity
        multi = spec.multi_output

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * thr + tid
            if idx < n:
                if arity == 1:
                    y = f(I0[offs[0](idx)])
                elif arity == 2:
                    y = f(I0[offs[0](idx)], I1[offs[1](idx)])
                elif arity == 3:
                    y = f(I0[offs[0](idx)], I1[offs[1](idx)], I2[offs[2](idx)])
                else:
                    y = f(I0[offs[0](idx)], I1[offs[1](idx)], I2[offs[2](idx)], I3[offs[3](idx)])
                if inplace:
                    I0[idx] = y
                elif multi:
                    O0[idx] = y[0]
                    O1[idx] = y[1]
                else:
                    O0[idx] = y

        return body

    def _slots_for(oshape: tuple[int, ...], cfg: dict[str, Any]):
        n = prod(oshape)
        in_slots = [Slot(prod(tuple(int(d) for d in s)), tl_in_dtypes[i]) for i, s in enumerate(cfg["in_shapes"])]
        if spec.inplace:
            out_slots = []
        else:
            out_slots = [Slot(n, tl_out_dtypes[j]) for j in range(num_outputs)]
        return make_slots(in_slots, out_slots)

    def _vector_plan(cfg: dict[str, Any]):
        """Return a vectorization plan for contiguous equal-shaped operands."""
        if not (1 <= arity <= 4) or not (1 <= num_outputs <= 2):
            return None
        if spec.inplace and spec.multi_output:
            return None
        oshape = tuple(int(d) for d in cfg["out_shape"])
        for s in cfg["in_shapes"]:
            if tuple(int(d) for d in s) != oshape:
                return None
        store_dtypes = tl_in_dtypes[:1] if spec.inplace else tl_out_dtypes[:num_outputs]
        return plan_vector(prod(oshape), tuple(tl_in_dtypes[:arity]) + tuple(store_dtypes))

    def _vector_prim(cfg: dict[str, Any], plan, slots):
        return build_vectorized_prim_func(
            plan=plan,
            slots=slots,
            arity=arity,
            inplace=spec.inplace,
            multi_output=spec.multi_output,
            num_outputs=num_outputs,
            in_tl_dtypes=tl_in_dtypes,
            out_tl_dtypes=tl_out_dtypes,
            formula=spec.formula(cfg),
        )

    def build_kernels(cfg: dict[str, Any], backend: str):
        backend = normalize_backend(backend)
        oshape = tuple(int(d) for d in cfg["out_shape"])
        n = prod(oshape)
        thr = int(cfg.get("threads", threads))
        slots = _slots_for(oshape, cfg)
        if backend == "cuda":
            plan = _vector_plan(cfg)
            if plan is not None:
                return [_vector_prim(cfg, plan, slots)]
        grid = max(1, (n + thr - 1) // thr)
        return [build_flat_prim_func(backend, slots, _macro_factory(cfg), grid, thr)]

    def impl(inputs: dict[str, Any], cfg: dict[str, Any], backend: str):
        backend = normalize_backend(backend)
        oshape = tuple(int(d) for d in cfg["out_shape"])
        n = prod(oshape)
        if n == 0:
            if spec.inplace:
                return inputs[in_names[0]]
            return tuple(torch.empty(oshape, dtype=out_dtypes[j], device=inputs[in_names[0]].device) for j in range(num_outputs)) if num_outputs > 1 else torch.empty(oshape, dtype=out_dtype, device=inputs[in_names[0]].device)
        device = inputs[in_names[0]].device
        thr = int(cfg.get("threads", threads))
        slots = _slots_for(oshape, cfg)
        buffers = [alloc_slot_tensor(s, device) for s in slots]
        self_t = inputs[in_names[0]]
        for i, name in enumerate(in_names):
            buffers[i] = flatten_tensor(inputs[name])
        key = config_key(cfg) + "|" + spec.name + "|" + backend
        plan = _vector_plan(cfg) if backend == "cuda" else None
        if plan is not None and _buffers_aligned(buffers, plan, arity, num_outputs, spec.inplace):
            vkey = key + "|vec"
            prim = _VECTOR_PRIM_CACHE.get(vkey)
            if prim is None:
                prim = _vector_prim(cfg, plan, slots)
                _VECTOR_PRIM_CACHE[vkey] = prim
            kernel = compile_prim_func(spec.name, vkey, prim, backend)
            kernel(*buffers)
        else:
            grid = max(1, (n + thr - 1) // thr)
            run_flat_kernel(spec.name, backend, key + "|scalar", slots, lambda: _macro_factory(cfg), grid, thr, buffers)
        if spec.inplace:
            if not self_t.is_contiguous():
                res = unflatten_tensor(buffers[0], tuple(self_t.shape), self_t.dtype)
                self_t.copy_(res)
            return self_t
        outs = []
        for j in range(num_outputs):
            outs.append(unflatten_tensor(buffers[8 + j], oshape, out_dtypes[j]))
        if num_outputs > 1:
            return tuple(outs)
        return outs[0]

    return register(
        OpCase(
            name=spec.name,
            group=spec.group,
            config=config,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            tol=spec.tol,
            cann_mode="kernel",
            inplace=spec.inplace,
            notes=spec.notes,
            tags=spec.tags,
        )
    )


def register_elementwise(specs):
    for spec in specs:
        build_elementwise_case(spec)


__all__ = [
    "ElementwiseSpec",
    "build_elementwise_case",
    "register_elementwise",
    "make_random_tensor",
    "_aten",
]
