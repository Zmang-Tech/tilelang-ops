"""Kernel-backed meta operators: creation, fill, copy, cast and materialised view copies.

Numerical results are produced by TileLang kernels (CUDA execution, CANN lowering).
Uninitialised allocation ops launch a zero-fill kernel on freshly allocated storage and
are compared on shape/dtype/stride only.
"""

import torch

from tachyon_ops.common import (
    config_key,
    contiguous_strides,
    flatten_tensor,
    prod,
    torch_dtype_of,
    triton_tl_dtype,
    unflatten_tensor,
)
from tachyon_ops.flat import (
    alloc_slot_tensor,
    build_flat_prim_func,
    run_flat_kernel,
)
from tachyon_ops.naming import strip_op_prefix
from tachyon_ops.registry import OpCase, register

from ._common import (
    GROUP,
    THREADS,
    arange_macro,
    as_strided_offset,
    aten,
    broadcast_offset,
    compare_metadata,
    compare_resize,
    compare_view,
    copy_inplace_macro,
    eye_macro,
    fill_inplace_macro,
    fill_macro,
    gather_macro,
    grid_for,
    identity_offset,
    linspace_macro,
    logspace_macro,
    permute_offset,
    prefix_copy_macro,
    scatter_macro,
    scatter_offset,
    slots_for,
    storage_offset_fn,
)
from .host import _arange, _transposed


def _run_single(name, cfg, backend, slots, macro_factory, n_out, buffers_in, device, threads=THREADS, suffix=""):
    grid = grid_for(n_out, threads)
    buffers = [alloc_slot_tensor(s, device) for s in slots]
    for i, buf in enumerate(buffers_in):
        buffers[i] = buf
    key = config_key(cfg) + "|" + name + "|" + backend + suffix
    run_flat_kernel(name, backend, key, slots, macro_factory, grid, threads, buffers)
    return buffers


def _device_of(inputs):
    for key in ("self", "src", "start"):
        val = inputs.get(key)
        if isinstance(val, torch.Tensor):
            return val.device
    return inputs["device"]


# ---------------------------------------------------------------------------
# Fill / constant creation operators.
# ---------------------------------------------------------------------------

def _register_fill(name, config, make_inputs, reference, *, inplace=False, notes=""):
    out_shape = tuple(int(d) for d in config["out_shape"])
    out_dtype = config["out_dtype"]
    out_tl = triton_tl_dtype(out_dtype)
    out_dt = torch_dtype_of(out_dtype)
    n = prod(out_shape)
    threads = THREADS
    inplace = bool(inplace)

    def _slots():
        return slots_for([(n, out_tl)]) if inplace else slots_for([], [(n, out_tl)])

    def _macro(cfg):
        value = float(cfg["value"])
        if inplace:
            return fill_inplace_macro(n, out_tl, value, threads)
        return fill_macro(n, out_tl, value, threads)

    def build_kernels(cfg, backend):
        slots = _slots()
        return [build_flat_prim_func(backend, slots, _macro(cfg), grid_for(n, threads), threads)]

    def impl(inputs, cfg, backend):
        slots = _slots()
        if inplace:
            self_t = inputs["self"]
            flat = flatten_tensor(self_t)
            buffers = _run_single(
                name, cfg, backend, slots, lambda: _macro(cfg), n, [flat], self_t.device, threads
            )
            if not self_t.is_contiguous():
                self_t.copy_(buffers[0].reshape(self_t.shape))
            return self_t
        device = _device_of(inputs)
        buffers = _run_single(
            name, cfg, backend, slots, lambda: _macro(cfg), n, [], device, threads
        )
        return unflatten_tensor(buffers[8], out_shape, out_dt)

    register(
        OpCase(
            name=name,
            group=GROUP,
            config=config,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            cann_mode="kernel",
            inplace=inplace,
            notes=notes,
        )
    )


def _register_fill_ops():
    self_input = lambda shape: (lambda device, cfg: {"self": _arange(device, shape)})
    dev_input = lambda device, cfg: {"device": device}

    _register_fill(
        "tachyon_zeros",
        {"out_shape": [2, 3], "out_dtype": "float32", "value": 0.0},
        dev_input,
        lambda inputs, cfg: aten(
            "zeros", "names", cfg["out_shape"], names=None,
            dtype=torch_dtype_of(cfg["out_dtype"]), device=inputs["device"],
        ),
        notes="Primary overload zeros.names(size, names=None); zero-fill TileLang kernel.",
    )
    _register_fill(
        "tachyon_ones",
        {"out_shape": [2, 3], "out_dtype": "float32", "value": 1.0},
        dev_input,
        lambda inputs, cfg: aten(
            "ones", "names", cfg["out_shape"], names=None,
            dtype=torch_dtype_of(cfg["out_dtype"]), device=inputs["device"],
        ),
        notes="Primary overload ones.names(size, names=None); fill-1 TileLang kernel.",
    )
    _register_fill(
        "tachyon_full",
        {"out_shape": [2, 3], "out_dtype": "float32", "value": 2.5},
        dev_input,
        lambda inputs, cfg: aten(
            "full", "names", cfg["out_shape"], cfg["value"], names=None,
            dtype=torch_dtype_of(cfg["out_dtype"]), device=inputs["device"],
        ),
        notes="Primary overload full.names(size, fill_value, names=None).",
    )
    _register_fill(
        "tachyon_zeros_like",
        {"in_shape": [3, 4], "out_shape": [3, 4], "out_dtype": "float32", "value": 0.0},
        self_input([3, 4]),
        lambda inputs, cfg: aten("zeros_like", None, inputs["self"]),
    )
    _register_fill(
        "tachyon_ones_like",
        {"in_shape": [3, 4], "out_shape": [3, 4], "out_dtype": "float32", "value": 1.0},
        self_input([3, 4]),
        lambda inputs, cfg: aten("ones_like", None, inputs["self"]),
    )
    _register_fill(
        "tachyon_full_like",
        {"in_shape": [3, 4], "out_shape": [3, 4], "out_dtype": "float32", "value": -1.25},
        self_input([3, 4]),
        lambda inputs, cfg: aten("full_like", None, inputs["self"], cfg["value"]),
    )
    _register_fill(
        "tachyon_new_zeros",
        {"in_shape": [2, 3], "out_shape": [2, 5], "out_dtype": "float32", "value": 0.0},
        self_input([2, 3]),
        lambda inputs, cfg: aten("new_zeros", None, inputs["self"], cfg["out_shape"]),
    )
    _register_fill(
        "tachyon_new_ones",
        {"in_shape": [2, 3], "out_shape": [2, 5], "out_dtype": "float32", "value": 1.0},
        self_input([2, 3]),
        lambda inputs, cfg: aten("new_ones", None, inputs["self"], cfg["out_shape"]),
    )
    _register_fill(
        "tachyon_new_full",
        {"in_shape": [2, 3], "out_shape": [2, 5], "out_dtype": "float32", "value": 1.5},
        self_input([2, 3]),
        lambda inputs, cfg: aten("new_full", None, inputs["self"], cfg["out_shape"], cfg["value"]),
    )
    _register_fill(
        "tachyon_fill",
        {"in_shape": [2, 3], "out_shape": [2, 3], "out_dtype": "float32", "value": 3.25},
        self_input([2, 3]),
        lambda inputs, cfg: aten("fill", "Scalar", inputs["self"], cfg["value"]),
        notes="Primary overload fill.Scalar(self, value); out-of-place fill kernel.",
    )
    _register_fill(
        "tachyon_fill_",
        {"in_shape": [2, 3], "out_shape": [2, 3], "out_dtype": "float32", "value": 3.25},
        self_input([2, 3]),
        lambda inputs, cfg: aten("fill_", "Scalar", inputs["self"], cfg["value"]),
        inplace=True,
        notes="Primary overload fill_.Scalar(self, value); in-place fill kernel.",
    )
    _register_fill(
        "tachyon_zero",
        {"in_shape": [2, 3], "out_shape": [2, 3], "out_dtype": "float32", "value": 0.0},
        self_input([2, 3]),
        lambda inputs, cfg: aten("zero", None, inputs["self"]),
        notes="Out-of-place zero fill kernel.",
    )
    _register_fill(
        "tachyon_zero_",
        {"in_shape": [2, 3], "out_shape": [2, 3], "out_dtype": "float32", "value": 0.0},
        self_input([2, 3]),
        lambda inputs, cfg: aten("zero_", None, inputs["self"]),
        inplace=True,
        notes="In-place zero fill kernel.",
    )
    _register_fill(
        "tachyon_scalar_tensor",
        {"out_shape": [], "out_dtype": "float32", "value": 2.5},
        dev_input,
        lambda inputs, cfg: aten(
            "scalar_tensor", None, cfg["value"], dtype=torch_dtype_of(cfg["out_dtype"]), device=inputs["device"]
        ),
        notes="0-dim tensor produced by a 1-element fill kernel.",
    )


# ---------------------------------------------------------------------------
# arange / linspace / logspace / eye.
# ---------------------------------------------------------------------------

def _register_arange():
    config = {"end": 8, "start": 0, "step": 1, "out_shape": [8], "out_dtype": "int64", "is_int": True}
    out_tl = "int64"
    n = 8
    threads = THREADS

    def _slots():
        return slots_for([], [(n, out_tl)])

    def _macro(cfg):
        return arange_macro(n, out_tl, bool(cfg["is_int"]), cfg["start"], cfg["step"], threads)

    def build_kernels(cfg, backend):
        slots = _slots()
        return [build_flat_prim_func(backend, slots, _macro(cfg), grid_for(n, threads), threads)]

    def impl(inputs, cfg, backend):
        slots = _slots()
        buffers = _run_single("arange", cfg, backend, slots, lambda: _macro(cfg), n, [], inputs["device"], threads)
        return unflatten_tensor(buffers[8], cfg["out_shape"], torch.int64)

    register(
        OpCase(
            name="tachyon_arange",
            group=GROUP,
            config=config,
            make_inputs=lambda device, cfg: {"device": device},
            reference=lambda inputs, cfg: aten(
                "arange", None, cfg["end"], dtype=torch.int64, device=inputs["device"]
            ),
            impl=impl,
            build_kernels=build_kernels,
            cann_mode="kernel",
            notes="Primary overload arange(Scalar end=8); int64 output [0..7] via TileLang index kernel.",
        )
    )


def _register_linspace_logspace():
    def _register_one(name, start, end, base):
        op_base = strip_op_prefix(name)
        steps = 5
        out_tl = "float32"
        config = {
            "steps": steps, "start": start, "end": end,
            "out_shape": [steps], "out_dtype": "float32",
        }
        if base is not None:
            config["base"] = base
        threads = THREADS

        def make_inputs(device, cfg):
            s = torch.tensor(cfg["start"], dtype=torch.float32, device=device)
            e = torch.tensor(cfg["end"], dtype=torch.float32, device=device)
            return {"start": s, "end": e}

        if op_base == "linspace":
            def reference(inputs, cfg):
                return aten("linspace", "Tensor_Tensor", inputs["start"], inputs["end"], cfg["steps"])
        else:
            def reference(inputs, cfg):
                return aten(
                    "logspace", "Tensor_Tensor", inputs["start"], inputs["end"], cfg["steps"],
                    base=float(cfg["base"]),
                )

        def _slots():
            return slots_for([(1, out_tl), (1, out_tl)], [(steps, out_tl)])

        def _macro(cfg):
            if op_base == "linspace":
                return linspace_macro(steps, out_tl, int(cfg["steps"]), threads)
            return logspace_macro(steps, out_tl, int(cfg["steps"]), float(cfg["base"]), threads)

        def build_kernels(cfg, backend):
            slots = _slots()
            return [build_flat_prim_func(backend, slots, _macro(cfg), grid_for(steps, threads), threads)]

        def impl(inputs, cfg, backend):
            slots = _slots()
            buffers_in = [flatten_tensor(inputs["start"]), flatten_tensor(inputs["end"])]
            buffers = _run_single(
                name, cfg, backend, slots, lambda: _macro(cfg), steps, buffers_in,
                inputs["start"].device, threads,
            )
            return unflatten_tensor(buffers[8], cfg["out_shape"], torch.float32)

        register(
            OpCase(
                name=name,
                group=GROUP,
                config=config,
                make_inputs=make_inputs,
                reference=reference,
                impl=impl,
                build_kernels=build_kernels,
                cann_mode="kernel",
                notes=(
                    "Primary overload listed in docs/schemas is Tensor_Tensor (start/end as 0-dim tensors); "
                    "scalar values are read from device slots by the TileLang kernel."
                ),
            )
        )

    _register_one("tachyon_linspace", -1.0, 2.5, None)
    _register_one("tachyon_logspace", 0.0, 1.0, 10.0)


def _register_eye():
    n = 4
    config = {"n": n, "out_shape": [n, n], "out_dtype": "float32"}
    out_tl = "float32"
    total = n * n
    threads = THREADS

    def _slots():
        return slots_for([], [(total, out_tl)])

    def _macro(cfg):
        return eye_macro(total, out_tl, int(cfg["n"]), threads)

    def build_kernels(cfg, backend):
        slots = _slots()
        return [build_flat_prim_func(backend, slots, _macro(cfg), grid_for(total, threads), threads)]

    def impl(inputs, cfg, backend):
        slots = _slots()
        buffers = _run_single("eye", cfg, backend, slots, lambda: _macro(cfg), total, [], inputs["device"], threads)
        return unflatten_tensor(buffers[8], cfg["out_shape"], torch.float32)

    register(
        OpCase(
            name="tachyon_eye",
            group=GROUP,
            config=config,
            make_inputs=lambda device, cfg: {"device": device},
            reference=lambda inputs, cfg: aten(
                "eye", None, cfg["n"], dtype=torch.float32, device=inputs["device"]
            ),
            impl=impl,
            build_kernels=build_kernels,
            compare=compare_view,
            cann_mode="kernel",
            notes="Primary overload eye(n=4); identity built by an index-comparison TileLang kernel.",
        )
    )


# ---------------------------------------------------------------------------
# Uninitialised allocation operators (zero-fill kernel + strided layout view).
# ---------------------------------------------------------------------------

def _storage_span(size, stride, offset=0):
    size = tuple(int(d) for d in size)
    stride = tuple(int(d) for d in stride)
    if any(d == 0 for d in size):
        return max(1, int(offset))
    return max(1, int(offset) + sum((d - 1) * s for d, s in zip(size, stride)) + 1)


def _permuted_strides(size, layout):
    size = tuple(int(d) for d in size)
    strides = [0] * len(size)
    run = 1
    for d in reversed(tuple(int(x) for x in layout)):
        strides[d] = run
        run *= size[d]
    return tuple(strides)


def _register_empty(name, config, make_inputs, reference, *, notes=""):
    out_shape = tuple(int(d) for d in config["out_shape"])
    out_stride = tuple(int(d) for d in config.get("out_stride", contiguous_strides(out_shape)))
    offset = int(config.get("storage_offset", 0))
    out_dtype = config["out_dtype"]
    out_tl = triton_tl_dtype(out_dtype)
    out_dt = torch_dtype_of(out_dtype)
    storage_len = _storage_span(out_shape, out_stride, offset)
    threads = THREADS

    def _slots():
        return slots_for([], [(storage_len, out_tl)])

    def _macro(cfg):
        return fill_macro(storage_len, out_tl, 0.0, threads)

    def build_kernels(cfg, backend):
        slots = _slots()
        return [build_flat_prim_func(backend, slots, _macro(cfg), grid_for(storage_len, threads), threads)]

    def impl(inputs, cfg, backend):
        slots = _slots()
        device = _device_of(inputs)
        buffers = _run_single(
            name, cfg, backend, slots, lambda: _macro(cfg), storage_len, [], device, threads
        )
        flat = buffers[8]
        shp = tuple(int(d) for d in cfg["out_shape"])
        strd = tuple(int(d) for d in cfg.get("out_stride", contiguous_strides(shp)))
        off = int(cfg.get("storage_offset", 0))
        return flat.as_strided(shp, strd, off)

    register(
        OpCase(
            name=name,
            group=GROUP,
            config=config,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            compare=compare_metadata,
            cann_mode="kernel",
            notes=notes or (
                "Uninitialised allocation semantics: a zero-fill TileLang kernel runs on the freshly "
                "allocated storage (contents are unspecified for empty), and only shape/dtype/stride "
                "are compared against PyTorch."
            ),
        )
    )


def _register_empty_ops():
    _register_empty(
        "tachyon_empty",
        {"out_shape": [2, 3], "out_stride": [3, 1], "out_dtype": "float32"},
        lambda device, cfg: {"device": device},
        lambda inputs, cfg: aten(
            "empty", "memory_format", cfg["out_shape"],
            dtype=torch_dtype_of(cfg["out_dtype"]), device=inputs["device"],
        ),
        notes=(
            "Primary overload empty.memory_format(size); uninitialised allocation compared on "
            "shape/dtype/stride only (TileLang zero-fill kernel on fresh storage)."
        ),
    )
    _register_empty(
        "tachyon_empty_like",
        {"in_shape": [3, 4], "out_shape": [4, 3], "out_stride": [1, 4], "out_dtype": "float32"},
        lambda device, cfg: {"self": _transposed(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("empty_like", None, inputs["self"]),
        notes=(
            "Transposed (4,3) input with stride (1,4): empty_like preserves the non-contiguous "
            "strides; compared on shape/dtype/stride only."
        ),
    )
    _register_empty(
        "tachyon_empty_strided",
        {"size": [3, 4], "stride": [1, 3], "out_shape": [3, 4], "out_stride": [1, 3], "out_dtype": "float32"},
        lambda device, cfg: {"device": device},
        lambda inputs, cfg: aten(
            "empty_strided", None, cfg["size"], cfg["stride"],
            dtype=torch_dtype_of(cfg["out_dtype"]), device=inputs["device"],
        ),
        notes="Column-major strided (3,4) layout with stride (1,3); compared on shape/dtype/stride only.",
    )
    _register_empty(
        "tachyon_empty_permuted",
        {
            "size": [2, 3, 4], "physical_layout": [2, 0, 1],
            "out_shape": [2, 3, 4], "out_stride": [3, 1, 6], "out_dtype": "float32",
        },
        lambda device, cfg: {"device": device},
        lambda inputs, cfg: aten(
            "empty_permuted", None, cfg["size"], cfg["physical_layout"],
            dtype=torch_dtype_of(cfg["out_dtype"]), device=inputs["device"],
        ),
        notes=(
            "physical_layout [2,0,1] on size (2,3,4) gives stride (3,1,6); allocated by a flat "
            "TileLang zero-fill kernel and viewed with as_strided; compared on shape/dtype/stride only."
        ),
    )
    _register_empty(
        "tachyon_new_empty",
        {"in_shape": [2, 3], "out_shape": [4, 2], "out_stride": [2, 1], "out_dtype": "float32"},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("new_empty", None, inputs["self"], cfg["out_shape"]),
        notes="Inherits dtype/device from self; contiguous (4,2) output.",
    )
    _register_empty(
        "tachyon_new_empty_strided",
        {"in_shape": [2, 3], "size": [3, 2], "stride": [1, 3], "out_shape": [3, 2], "out_stride": [1, 3], "out_dtype": "float32"},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("new_empty_strided", None, inputs["self"], cfg["size"], cfg["stride"]),
        notes="Inherits dtype/device from self; strided (3,2) layout with stride (1,3).",
    )


# ---------------------------------------------------------------------------
# Gather / copy / cast / materialised view-copy operators.
# ---------------------------------------------------------------------------

def _gather_plan(cfg):
    out_shape = tuple(int(d) for d in cfg["out_shape"])
    in_shape = tuple(int(d) for d in cfg.get("in_shape", out_shape))
    in_dt = torch_dtype_of(cfg["in_dtype"])
    out_dt = torch_dtype_of(cfg["out_dtype"])
    mul_in = 2 if in_dt.is_complex else 1
    mul_out = 2 if out_dt.is_complex else 1
    m = cfg["map"]
    kind = m["kind"]
    if kind == "identity":
        elem_fn = identity_offset(in_shape, out_shape)
    elif kind == "broadcast":
        elem_fn = broadcast_offset(tuple(m["in_shape"]), tuple(m["out_shape"]))
        out_shape = tuple(int(d) for d in m["out_shape"])
    elif kind == "permute":
        elem_fn, out_shape = permute_offset(tuple(m["in_shape"]), tuple(m["dims"]))
    elif kind == "as_strided":
        elem_fn = as_strided_offset(
            tuple(m["in_shape"]), tuple(m["size"]), tuple(m["stride"]), int(m["offset"])
        )
    else:
        raise ValueError(f"unknown gather map {kind!r}")
    offset_fn = storage_offset_fn(elem_fn, mul_in, mul_out)
    in_tl = triton_tl_dtype(cfg["in_dtype"])
    out_tl = triton_tl_dtype(cfg["out_dtype"])
    n_in = prod(in_shape) * mul_in
    n_out = prod(out_shape) * mul_out
    return {
        "in_shape": in_shape,
        "out_shape": out_shape,
        "in_tl": in_tl,
        "out_tl": out_tl,
        "out_dt": out_dt,
        "mul_in": mul_in,
        "mul_out": mul_out,
        "n_in": n_in,
        "n_out": n_out,
        "offset_fn": offset_fn,
        "slots": slots_for([(n_in, in_tl)], [(n_out, out_tl)]),
    }


def _register_gather(name, config, make_inputs, reference, *, read_key="self", compare=None, notes=""):
    threads = THREADS

    def _macro(plan):
        return gather_macro(plan["n_out"], plan["out_tl"], plan["in_tl"], plan["offset_fn"], threads)

    def build_kernels(cfg, backend):
        plan = _gather_plan(cfg)
        return [
            build_flat_prim_func(
                backend, plan["slots"], _macro(plan), grid_for(plan["n_out"], threads), threads
            )
        ]

    def impl(inputs, cfg, backend):
        plan = _gather_plan(cfg)
        src = inputs[read_key]
        flat = flatten_tensor(src)
        if int(flat.numel()) != int(plan["n_in"]):
            raise AssertionError(
                f"flattened input length {flat.numel()} != expected {plan['n_in']} for {name}"
            )
        buffers = _run_single(
            name, cfg, backend, plan["slots"], lambda: _macro(plan), plan["n_out"], [flat],
            src.device, threads,
        )
        return unflatten_tensor(buffers[8], plan["out_shape"], plan["out_dt"])

    register(
        OpCase(
            name=name,
            group=GROUP,
            config=config,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            compare=compare,
            cann_mode="kernel",
            notes=notes,
        )
    )


def _register_clone():
    _register_gather(
        "tachyon_clone",
        {"in_shape": [3, 4], "out_shape": [3, 4], "in_dtype": "float32", "out_dtype": "float32",
         "map": {"kind": "identity"}},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("clone", None, inputs["self"]),
        compare=compare_view,
        notes="Primary clone overload; out-of-place contiguous copy through a TileLang copy kernel.",
    )


def _register_to():
    _register_gather(
        "tachyon_to",
        {"in_shape": [3, 4], "out_shape": [3, 4], "in_dtype": "float32", "out_dtype": "float64",
         "map": {"kind": "identity"}},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("to", "device", inputs["self"], inputs["self"].device, torch.float64),
        compare=compare_view,
        notes=(
            "Primary overload to.device(self, device, dtype); tested as an on-device cast "
            "float32 -> float64 through a TileLang cast kernel (device unchanged)."
        ),
    )


def _register_copy_pair():
    # copy (out-of-place, broadcast source)
    _register_gather(
        "tachyon_copy",
        {
            "in_shape": [3], "out_shape": [2, 3], "in_dtype": "float32", "out_dtype": "float32",
            "map": {"kind": "broadcast", "in_shape": [3], "out_shape": [2, 3]},
        },
        lambda device, cfg: {
            "self": _arange(device, [2, 3]),
            "src": _arange(device, [3]) + 1.0,
        },
        lambda inputs, cfg: aten("copy", None, inputs["self"], inputs["src"]),
        read_key="src",
        compare=compare_view,
        notes="Primary overload copy(self, src); src (3,) is broadcast to self (2,3) by a TileLang copy kernel.",
    )

    # copy_ (in-place, broadcast source)
    config = {
        "self_shape": [2, 3], "self_dtype": "float32", "src_shape": [3], "src_dtype": "float32",
        "map": {"kind": "broadcast", "in_shape": [3], "out_shape": [2, 3]},
    }
    n_self = prod(config["self_shape"])
    self_tl = "float32"
    src_tl = "float32"
    threads = THREADS

    def _slots():
        return slots_for([(n_self, self_tl), (prod(config["src_shape"]), src_tl)], [])

    def _macro(cfg):
        return copy_inplace_macro(
            n_self, self_tl, src_tl,
            broadcast_offset(tuple(config["src_shape"]), tuple(config["self_shape"])),
            threads,
        )

    def build_kernels(cfg, backend):
        slots = _slots()
        return [build_flat_prim_func(backend, slots, _macro(cfg), grid_for(n_self, threads), threads)]

    def impl(inputs, cfg, backend):
        self_t = inputs["self"]
        src = inputs["src"]
        slots = _slots()
        flat_self = flatten_tensor(self_t)
        buffers = _run_single(
            "copy_", cfg, backend, slots, lambda: _macro(cfg), n_self,
            [flat_self, flatten_tensor(src)], self_t.device, threads,
        )
        if not self_t.is_contiguous():
            self_t.copy_(buffers[0].reshape(self_t.shape))
        return self_t

    register(
        OpCase(
            name="tachyon_copy_",
            group=GROUP,
            config=config,
            make_inputs=lambda device, cfg: {
                "self": _arange(device, cfg["self_shape"]),
                "src": _arange(device, cfg["src_shape"]) + 1.0,
            },
            reference=lambda inputs, cfg: aten("copy_", None, inputs["self"], inputs["src"]),
            impl=impl,
            build_kernels=build_kernels,
            compare=compare_view,
            cann_mode="kernel",
            inplace=True,
            notes="Primary overload copy_.default(self, src); in-place broadcast copy kernel.",
        )
    )


def _register_view_copies():
    # Identity materialisations: contiguous copy with reshaped output.
    identity_cases = [
        (
            "tachyon_alias_copy",
            {"in_shape": [4, 3], "out_shape": [4, 3]},
            lambda device, cfg: {"self": _transposed(device, [3, 4])},
            lambda inputs, cfg: aten("alias_copy", None, inputs["self"]),
            "Transposed (4,3) input is materialised into a contiguous (4,3) tensor.",
        ),
        (
            "tachyon_lift_fresh_copy",
            {"in_shape": [3, 4], "out_shape": [3, 4]},
            lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
            lambda inputs, cfg: aten("lift_fresh_copy", None, inputs["self"]),
            "Fresh contiguous copy of a (3,4) tensor.",
        ),
        (
            "tachyon_squeeze_copy",
            {"in_shape": [2, 1, 3, 1], "out_shape": [2, 3]},
            lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
            lambda inputs, cfg: aten("squeeze_copy", None, inputs["self"]),
            "Primary squeeze_copy overload (all size-1 dims removed) materialised contiguously as (2,3).",
        ),
        (
            "tachyon_unsqueeze_copy",
            {"in_shape": [2, 3], "out_shape": [2, 1, 3]},
            lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
            lambda inputs, cfg: aten("unsqueeze_copy", None, inputs["self"], 1),
            "dim=1 inserted; output (2,1,3) materialised contiguously.",
        ),
        (
            "tachyon_view_copy",
            {"in_shape": [2, 3, 4], "out_shape": [4, 6]},
            lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
            lambda inputs, cfg: aten("view_copy", None, inputs["self"], [4, 6]),
            "Primary view_copy overload (size [4,6]) materialised contiguously.",
        ),
    ]
    for name, shapes, make_inputs, reference, note in identity_cases:
        config = dict(shapes)
        config["in_dtype"] = "float32"
        config["out_dtype"] = "float32"
        config["map"] = {"kind": "identity"}
        _register_gather(name, config, make_inputs, reference, compare=compare_view, notes=note)

    # expand_copy: broadcast source materialised
    _register_gather(
        "tachyon_expand_copy",
        {
            "in_shape": [3, 1], "out_shape": [3, 4], "in_dtype": "float32", "out_dtype": "float32",
            "map": {"kind": "broadcast", "in_shape": [3, 1], "out_shape": [3, 4]},
        },
        lambda device, cfg: {"self": _arange(device, [3, 1])},
        lambda inputs, cfg: aten("expand_copy", None, inputs["self"], [3, 4]),
        compare=compare_view,
        notes="(3,1) expanded to (3,4) and materialised contiguously by a TileLang gather kernel.",
    )

    # permute_copy / t_copy / transpose_copy: gathered with permuted strides
    permute_cases = [
        (
            "tachyon_permute_copy",
            [2, 3, 4], [2, 0, 1],
            lambda inputs, cfg: aten("permute_copy", None, inputs["self"], cfg["dims"]),
            "permute_copy dims [2,0,1]: output (4,2,3) contiguous.",
        ),
        (
            "tachyon_t_copy",
            [3, 4], [1, 0],
            lambda inputs, cfg: aten("t_copy", None, inputs["self"]),
            "2-D transpose copy: output (4,3) contiguous.",
        ),
        (
            "tachyon_transpose_copy",
            [2, 3, 4], [2, 1, 0],
            lambda inputs, cfg: aten("transpose_copy", "int", inputs["self"], 0, 2),
            "Primary transpose_copy.int(self, 0, 2): output (4,3,2) contiguous.",
        ),
    ]
    for name, in_shape, dims, reference, note in permute_cases:
        out_shape = [in_shape[d] for d in dims]
        _register_gather(
            name,
            {
                "in_shape": in_shape, "out_shape": out_shape,
                "in_dtype": "float32", "out_dtype": "float32",
                "dims": dims, "map": {"kind": "permute", "in_shape": in_shape, "dims": dims},
            },
            lambda device, cfg, in_shape=in_shape: {"self": _arange(device, in_shape)},
            reference,
            compare=compare_view,
            notes=note,
        )

    # as_strided_copy
    _register_gather(
        "tachyon_as_strided_copy",
        {
            "in_shape": [3, 4], "out_shape": [2, 3],
            "size": [2, 3], "stride": [2, 1], "offset": 1,
            "in_dtype": "float32", "out_dtype": "float32",
            "map": {"kind": "as_strided", "in_shape": [3, 4], "size": [2, 3], "stride": [2, 1], "offset": 1},
        },
        lambda device, cfg: {"self": _arange(device, [3, 4])},
        lambda inputs, cfg: aten("as_strided_copy", None, inputs["self"], [2, 3], [2, 1], 1),
        compare=compare_view,
        notes="as_strided view (size [2,3], stride [2,1], offset 1) materialised into contiguous (2,3).",
    )


def _register_as_strided_scatter():
    config = {
        "self_shape": [3, 4], "src_shape": [2, 2], "out_shape": [3, 4],
        "size": [2, 2], "stride": [2, 1], "offset": 1,
        "in_dtype": "float32", "out_dtype": "float32",
    }
    self_shape = tuple(config["self_shape"])
    src_shape = tuple(config["src_shape"])
    n_self = prod(self_shape)
    n_src = prod(src_shape)
    tl = "float32"
    threads = THREADS
    src_ofs = scatter_offset(src_shape, (2, 1), 1)

    def _slots():
        return slots_for([(n_self, tl), (n_src, tl)], [(n_self, tl)])

    def _macros():
        k1 = gather_macro(n_self, tl, tl, lambda i: i, threads)
        k2 = scatter_macro(n_src, tl, tl, src_ofs, threads)
        return k1, k2

    def build_kernels(cfg, backend):
        slots = _slots()
        k1, k2 = _macros()
        return [
            build_flat_prim_func(backend, slots, k1, grid_for(n_self, threads), threads),
            build_flat_prim_func(backend, slots, k2, grid_for(n_src, threads), threads),
        ]

    def impl(inputs, cfg, backend):
        self_t = inputs["self"]
        src = inputs["src"]
        slots = _slots()
        k1, k2 = _macros()
        buffers = [alloc_slot_tensor(s, self_t.device) for s in slots]
        buffers[0] = flatten_tensor(self_t)
        buffers[1] = flatten_tensor(src)
        base_key = config_key(cfg) + "|as_strided_scatter|" + backend
        run_flat_kernel(
            "as_strided_scatter", backend, base_key + "|copy", slots, lambda: k1,
            grid_for(n_self, threads), threads, buffers,
        )
        run_flat_kernel(
            "as_strided_scatter", backend, base_key + "|scatter", slots, lambda: k2,
            grid_for(n_src, threads), threads, buffers,
        )
        return unflatten_tensor(buffers[8], self_shape, torch.float32)

    register(
        OpCase(
            name="tachyon_as_strided_scatter",
            group=GROUP,
            config=config,
            make_inputs=lambda device, cfg: {
                "self": _arange(device, cfg["self_shape"]),
                "src": torch.tensor([[10.0, 11.0], [12.0, 13.0]], dtype=torch.float32, device=device),
            },
            reference=lambda inputs, cfg: aten(
                "as_strided_scatter", None, inputs["self"], inputs["src"], cfg["size"], cfg["stride"], cfg["offset"]
            ),
            impl=impl,
            build_kernels=build_kernels,
            compare=compare_view,
            cann_mode="kernel",
            notes=(
                "Two TileLang kernels: copy self -> out, then scatter src into the as_strided "
                "region (size [2,2], stride [2,1], storage_offset 1); cf. PyTorch reference output."
            ),
        )
    )


# ---------------------------------------------------------------------------
# resize / resize_as / resize_as_ (preserve overlapping prefix with a copy kernel).
# ---------------------------------------------------------------------------

def _register_resize_ops():
    def _register_one(name, inplace, in_shape, out_shape, reference):
        in_numel = prod(in_shape)
        out_numel = prod(out_shape)
        preserved = min(in_numel, out_numel)
        config = {
            "in_shape": list(in_shape), "out_shape": list(out_shape),
            "in_numel": in_numel, "preserved": preserved,
            "in_dtype": "float32", "out_dtype": "float32",
        }
        if strip_op_prefix(name) != "resize":
            config["template_shape"] = list(out_shape)
        tl = "float32"
        threads = THREADS

        def make_inputs(device, cfg):
            out = {"self": _arange(device, cfg["in_shape"])}
            if "template_shape" in cfg:
                out["template"] = torch.empty(
                    tuple(int(d) for d in cfg["out_shape"]), dtype=torch.float32, device=device
                )
            return out

        def _slots():
            return slots_for([(in_numel, tl)], [(out_numel, tl)])

        def _macro(cfg):
            return prefix_copy_macro(int(cfg["preserved"]), tl, tl, threads)

        def build_kernels(cfg, backend):
            slots = _slots()
            return [build_flat_prim_func(backend, slots, _macro(cfg), grid_for(int(cfg["preserved"]), threads), threads)]

        if inplace:
            def impl(inputs, cfg, backend):
                self_t = inputs["self"]
                slots = _slots()
                outbuf = torch.empty(out_numel, dtype=torch.float32, device=self_t.device)
                buffers = [alloc_slot_tensor(s, self_t.device) for s in slots]
                buffers[0] = flatten_tensor(self_t)
                buffers[8] = outbuf
                key = config_key(cfg) + "|" + name + "|" + backend
                run_flat_kernel(
                    name, backend, key, slots, lambda: _macro(cfg), grid_for(int(cfg["preserved"]), threads),
                    threads, buffers,
                )
                new_view = outbuf.as_strided(
                    tuple(int(d) for d in cfg["out_shape"]), contiguous_strides(cfg["out_shape"]), 0
                )
                self_t.set_(new_view)
                return self_t
        else:
            def impl(inputs, cfg, backend):
                self_t = inputs["self"]
                slots = _slots()
                outbuf = torch.empty(out_numel, dtype=torch.float32, device=self_t.device)
                buffers = [alloc_slot_tensor(s, self_t.device) for s in slots]
                buffers[0] = flatten_tensor(self_t)
                buffers[8] = outbuf
                key = config_key(cfg) + "|" + name + "|" + backend
                run_flat_kernel(
                    name, backend, key, slots, lambda: _macro(cfg), grid_for(int(cfg["preserved"]), threads),
                    threads, buffers,
                )
                return outbuf.reshape(tuple(int(d) for d in cfg["out_shape"]))

        register(
            OpCase(
                name=name,
                group=GROUP,
                config=config,
                make_inputs=make_inputs,
                reference=reference,
                impl=impl,
                build_kernels=build_kernels,
                compare=compare_resize,
                cann_mode="kernel",
                inplace=inplace,
                notes=(
                    f"Storage resize {in_shape} -> {out_shape}: the preserved overlap (first "
                    f"{preserved} elements) is copied by a TileLang prefix-copy kernel; "
                    "shape/dtype/stride and the preserved prefix are compared (any newly "
                    "allocated uninitialised elements are ignored)."
                ),
            )
        )

    _register_one(
        "tachyon_resize", False, (2, 4), (3, 4),
        lambda inputs, cfg: aten("resize", None, inputs["self"], cfg["out_shape"]),
    )
    _register_one(
        "tachyon_resize_as", False, (2, 4), (3, 4),
        lambda inputs, cfg: aten("resize_as", None, inputs["self"], inputs["template"]),
    )
    # In-place resize_as_ shrinks (3,4) -> (2,3) so every output element is preserved:
    # the runner additionally compares the mutated input in full, which would otherwise
    # include uninitialised tail elements.
    _register_one(
        "tachyon_resize_as_", True, (3, 4), (2, 3),
        lambda inputs, cfg: aten("resize_as_", None, inputs["self"], inputs["template"]),
    )


_register_fill_ops()
_register_arange()
_register_linspace_logspace()
_register_eye()
_register_empty_ops()
_register_clone()
_register_to()
_register_copy_pair()
_register_view_copies()
_register_as_strided_scatter()
_register_resize_ops()

__all__ = []
