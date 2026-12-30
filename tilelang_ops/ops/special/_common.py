"""Shared registration helpers for the special-function family.

All reference values are computed by PyTorch CPU ATen (`aten_cpu`) because the
torch 2.11 CUDA jiterator kernels used by most `torch.special` operators need
`libnvrtc-builtins.so.13.0`, which is not installed on this host.  The runner
compares tensors on CPU, so the device of the expected tensor is irrelevant.
"""

import torch

from tilelang_ops.common import (
    ceildiv,
    config_key,
    flatten_tensor,
    normalize_backend,
    prod,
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


def aten_cpu(op, overload=None, *args, **kwargs):
    """Evaluate an ATen operator on CPU copies of tensor arguments."""
    packet = getattr(torch.ops.aten, op)
    fn = getattr(packet, overload) if overload else packet.default
    cpu_args = [a.detach().cpu() if isinstance(a, torch.Tensor) else a for a in args]
    cpu_kwargs = {
        k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
        for k, v in kwargs.items()
    }
    return fn(*cpu_args, **cpu_kwargs)


def gen_tensor(kind, shape, device, seed, **kw):
    """Deterministic generator: values are drawn on CPU from a seeded generator.

    Generating on CPU keeps the exact same test values on CUDA and CANN/NPU.
    """
    shape = tuple(int(s) for s in shape)
    g = torch.Generator().manual_seed(int(seed))
    if kind == "uniform":
        lo, hi = float(kw.get("lo", -1.0)), float(kw.get("hi", 1.0))
        t = torch.rand(shape, generator=g) * (hi - lo) + lo
    elif kind == "int_uniform":
        lo, hi = int(kw.get("lo", 0)), int(kw.get("hi", 8))
        t = torch.randint(lo, hi, shape, generator=g, dtype=torch.int64).to(torch.float32)
    elif kind == "normal":
        t = torch.randn(shape, generator=g) * float(kw.get("scale", 1.0))
    elif kind == "complex_normal":
        scale = float(kw.get("scale", 1.0))
        re = torch.randn(shape, generator=g) * scale
        im = torch.randn(shape, generator=g) * scale
        return torch.complex(re, im).to(device=device, dtype=torch.complex64)
    else:
        raise ValueError(f"unknown generator kind {kind!r}")
    return t.to(device=device, dtype=torch.float32)


def register_real_case(
    name,
    formula,
    *,
    ref_fn,
    inputs,
    out_dtype=torch.float32,
    shape=(256,),
    threads=128,
    seed=0,
    inplace=False,
    tol=None,
    post=None,
    notes="",
    tags=(),
):
    """Register a real-valued elementwise operator of arity 1 or 2.

    ``formula`` is called as ``formula(x)`` / ``formula(x, y)`` inside the
    TileLang macro body.  It may be a plain Python expression builder or a
    ``@T.macro`` helper (for loops / runtime control flow).
    """
    input_specs = [dict(s) for s in inputs]
    arity = len(input_specs)
    if arity not in (1, 2):
        raise ValueError(f"{name}: arity must be 1 or 2, got {arity}")
    in_names = tuple(str(s["name"]) for s in input_specs)
    config = {
        "arity": arity,
        "input_names": list(in_names),
        "shape": [int(d) for d in shape],
        "threads": int(threads),
        "seed": int(seed),
        "inplace": bool(inplace),
        "out_dtype": "float32",
    }

    def make_inputs(device, cfg):
        values = {}
        for i, spec in enumerate(input_specs):
            kind = spec.get("kind", "uniform")
            gen_kw = {k: v for k, v in spec.items() if k not in ("name", "kind")}
            values[str(spec["name"])] = gen_tensor(
                kind, tuple(cfg["shape"]), device, int(cfg["seed"]) + 97 * i, **gen_kw
            )
        if post is not None:
            post(values)
        return values

    def reference(inputs_dict, cfg):
        return ref_fn(inputs_dict, cfg)

    def _slots(cfg):
        n_ = prod(cfg["shape"])
        in_slots = [Slot(n_, "float32") for _ in input_specs]
        out_slots = [] if inplace else [Slot(n_, "float32")]
        return make_slots(in_slots, out_slots)

    def _make_body(cfg):
        import tilelang.language as T

        n_ = prod(cfg["shape"])
        thr_ = int(cfg["threads"])
        if inplace and arity == 1:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr_ + tid
                if idx < n_:
                    I0[idx] = formula(I0[idx])
        elif inplace and arity == 2:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr_ + tid
                if idx < n_:
                    I0[idx] = formula(I0[idx], I1[idx])
        elif arity == 1:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr_ + tid
                if idx < n_:
                    O0[idx] = formula(I0[idx])
        else:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr_ + tid
                if idx < n_:
                    O0[idx] = formula(I0[idx], I1[idx])
        return body

    def build_kernels(cfg, backend):
        backend = normalize_backend(backend)
        n_ = prod(cfg["shape"])
        thr_ = int(cfg["threads"])
        grid = max(1, ceildiv(n_, thr_))
        slots = _slots(cfg)
        return [build_flat_prim_func(backend, slots, _make_body(cfg), grid, thr_)]

    def impl(inputs_dict, cfg, backend):
        backend = normalize_backend(backend)
        n_ = prod(cfg["shape"])
        thr_ = int(cfg["threads"])
        grid = max(1, ceildiv(n_, thr_))
        slots = _slots(cfg)
        first = inputs_dict[in_names[0]]
        device = first.device
        shape_ = tuple(int(d) for d in cfg["shape"])
        if n_ == 0:
            if inplace:
                return first
            return torch.empty(shape_, dtype=out_dtype, device=device)
        buffers = [alloc_slot_tensor(s, device) for s in slots]
        for i, nm in enumerate(in_names):
            buffers[i] = flatten_tensor(inputs_dict[nm])
        key = config_key(cfg) + "|" + name + "|" + backend
        run_flat_kernel(name, backend, key, slots, lambda: _make_body(cfg), grid, thr_, buffers)
        if inplace:
            return first
        return unflatten_tensor(buffers[8], shape_, out_dtype)

    return register(
        OpCase(
            name=name,
            group="special",
            config=config,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            tol=tol,
            cann_mode="kernel",
            inplace=inplace,
            notes=notes,
            tags=tuple(tags),
        )
    )


def register_unary(
    name,
    formula,
    *,
    ref_op=None,
    ref_overload=None,
    ref_fn=None,
    lo=-1.0,
    hi=1.0,
    **kw,
):
    """Register a real unary op with a uniform input on [lo, hi]."""
    if ref_fn is None:
        def ref_fn(inputs, cfg):
            return aten_cpu(ref_op, ref_overload, inputs["self"])
    return register_real_case(
        name,
        formula,
        ref_fn=ref_fn,
        inputs=[{"name": "self", "kind": "uniform", "lo": lo, "hi": hi}],
        **kw,
    )


def register_binary(
    name,
    formula,
    *,
    ref_op=None,
    ref_overload=None,
    ref_fn=None,
    a=None,
    b=None,
    **kw,
):
    """Register a real binary op (self, other)."""
    a = dict(a) if a is not None else {"kind": "uniform", "lo": -1.0, "hi": 1.0}
    b = dict(b) if b is not None else {"kind": "uniform", "lo": -1.0, "hi": 1.0}
    if ref_fn is None:
        def ref_fn(inputs, cfg):
            return aten_cpu(ref_op, ref_overload, inputs["self"], inputs["other"])
    inputs = [{"name": "self", **a}, {"name": "other", **b}]
    return register_real_case(name, formula, ref_fn=ref_fn, inputs=inputs, **kw)


def register_complex_case(
    name,
    body_factory,
    *,
    ref_fn,
    inputs,
    out_kind,
    shape=(256,),
    threads=128,
    seed=0,
    inplace=False,
    tol=None,
    post=None,
    notes="",
    tags=(),
):
    """Register a complex/real-view operator.

    Complex inputs/outputs are passed as interleaved float32 real views
    (``flatten_tensor`` / ``unflatten_tensor``); ``out_kind`` is "complex64"
    or "float32".
    """
    if out_kind not in ("complex64", "float32"):
        raise ValueError(f"unsupported out_kind {out_kind!r}")
    input_specs = [dict(s) for s in inputs]
    in_names = tuple(str(s["name"]) for s in input_specs)
    config = {
        "arity": len(input_specs),
        "input_names": list(in_names),
        "shape": [int(d) for d in shape],
        "threads": int(threads),
        "seed": int(seed),
        "inplace": bool(inplace),
        "out_kind": out_kind,
    }

    def _is_complex_spec(spec):
        return spec.get("kind") == "complex_normal" or spec.get("dtype") == "complex64"

    def make_inputs(device, cfg):
        values = {}
        for i, spec in enumerate(input_specs):
            kind = spec.get("kind", "uniform")
            gen_kw = {k: v for k, v in spec.items() if k not in ("name", "kind", "dtype")}
            values[str(spec["name"])] = gen_tensor(
                kind, tuple(cfg["shape"]), device, int(cfg["seed"]) + 97 * i, **gen_kw
            )
        if post is not None:
            post(values)
        return values

    def reference(inputs_dict, cfg):
        return ref_fn(inputs_dict, cfg)

    def _slots(cfg):
        n_ = prod(cfg["shape"])
        in_slots = []
        for spec in input_specs:
            in_slots.append(Slot(2 * n_ if _is_complex_spec(spec) else n_, "float32"))
        if inplace:
            out_slots = []
        elif out_kind == "complex64":
            out_slots = [Slot(2 * n_, "float32")]
        else:
            out_slots = [Slot(n_, "float32")]
        return make_slots(in_slots, out_slots)

    def build_kernels(cfg, backend):
        backend = normalize_backend(backend)
        n_ = prod(cfg["shape"])
        thr_ = int(cfg["threads"])
        grid = max(1, ceildiv(n_, thr_))
        slots = _slots(cfg)
        return [build_flat_prim_func(backend, slots, body_factory(cfg), grid, thr_)]

    def impl(inputs_dict, cfg, backend):
        backend = normalize_backend(backend)
        n_ = prod(cfg["shape"])
        thr_ = int(cfg["threads"])
        grid = max(1, ceildiv(n_, thr_))
        slots = _slots(cfg)
        first = inputs_dict[in_names[0]]
        device = first.device
        shape_ = tuple(int(d) for d in cfg["shape"])
        if inplace:
            out_dtype = torch.complex64
        elif out_kind == "complex64":
            out_dtype = torch.complex64
        else:
            out_dtype = torch.float32
        if n_ == 0:
            if inplace:
                return first
            return torch.empty(shape_, dtype=out_dtype, device=device)
        buffers = [alloc_slot_tensor(s, device) for s in slots]
        for i, nm in enumerate(in_names):
            buffers[i] = flatten_tensor(inputs_dict[nm])
        key = config_key(cfg) + "|" + name + "|" + backend
        run_flat_kernel(name, backend, key, slots, lambda: body_factory(cfg), grid, thr_, buffers)
        if inplace:
            return first
        return unflatten_tensor(buffers[8], shape_, out_dtype, complex_out=(out_kind == "complex64"))

    return register(
        OpCase(
            name=name,
            group="special",
            config=config,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            tol=tol,
            cann_mode="kernel",
            inplace=inplace,
            notes=notes,
            tags=tuple(tags),
        )
    )


__all__ = [
    "aten_cpu",
    "gen_tensor",
    "register_real_case",
    "register_unary",
    "register_binary",
    "register_complex_case",
]
