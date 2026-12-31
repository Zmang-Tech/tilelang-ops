"""Shared layout, kernel and registration helpers for the reduction family."""

import torch

from ...common import (
    ceildiv,
    config_key,
    contiguous_strides,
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
from .fast_reduce import get_fast_plan, run_fast_plan

GROUP = "reduction"

# Largest finite float32; used as the neutral element of min/max reductions.
FLOAT32_MAX = 3.4028234663852886e38


def aten(op, overload, *args, **kwargs):
    """Call an ATen overload by packet name + overload name ("None" -> default)."""
    packet = getattr(torch.ops.aten, op)
    fn = getattr(packet, overload) if overload else packet.default
    return fn(*args, **kwargs)


class AxisLayout:
    """Contiguous-tensor layout for a reduction over an arbitrary set of dims.

    ``base_off(j)`` maps an output linear index to the input offset of the first
    element of that reduction slice; ``red_off(r)`` maps a linear index in the
    reduced subspace to its input offset.  Together they address every element of
    the reduction slice without any shape assumptions (contiguous input).
    """

    def __init__(self, shape, dims=None, keepdim=False):
        self.shape = tuple(int(s) for s in shape)
        nd = len(self.shape)
        if dims is None:
            red = tuple(range(nd))
        else:
            red = tuple(sorted({int(d) % nd for d in dims}))
        self.dims = red
        self.keepdim = bool(keepdim)
        kept = tuple(d for d in range(nd) if d not in red)
        self.kept_dims = kept
        in_strides = contiguous_strides(self.shape)
        self.in_strides = in_strides
        if self.keepdim:
            out_shape = tuple(1 if d in red else self.shape[d] for d in range(nd))
        else:
            out_shape = tuple(self.shape[d] for d in kept)
        self.out_shape = out_shape
        out_strides = contiguous_strides(out_shape)
        kept_map = []
        for out_pos, d in enumerate(kept):
            pos = d if self.keepdim else out_pos
            kept_map.append((in_strides[d], out_strides[pos], self.shape[d]))
        self.kept_map = kept_map
        red_shape = tuple(self.shape[d] for d in red)
        red_loop_strides = contiguous_strides(red_shape)
        self.red_map = [
            (in_strides[d], red_loop_strides[q], self.shape[d])
            for q, d in enumerate(red)
        ]
        self.R = prod(red_shape)
        self.n_out = prod(out_shape)

    def base_off(self, j):
        off = 0
        for in_s, out_s, size in self.kept_map:
            off = off + ((j // out_s) % size) * in_s
        return off

    def red_off(self, r):
        off = 0
        for in_s, loop_s, size in self.red_map:
            off = off + ((r // loop_s) % size) * in_s
        return off


class ChainLayout:
    """Layout for scans/sorts along a single dimension of a contiguous tensor.

    The tensor is viewed as (outer, R, inner); every reduction slice ("chain")
    is contiguous along the middle dimension with stride ``inner``.
    """

    def __init__(self, shape, dim):
        self.shape = tuple(int(s) for s in shape)
        nd = len(self.shape)
        self.dim = int(dim) % nd
        self.outer = prod(self.shape[: self.dim])
        self.R = self.shape[self.dim]
        self.inner = prod(self.shape[self.dim + 1:])
        self.n_elem = prod(self.shape)
        self.n_chains = self.outer * self.inner

    def chain_base(self, c):
        o = c // self.inner
        inn = c % self.inner
        return o * (self.R * self.inner) + inn

    def elem_base(self, j):
        """Offset of the chain containing flat input element *j*."""
        return (j // (self.R * self.inner)) * (self.R * self.inner) + (j % self.inner)

    def elem_pos(self, j):
        """Position (0..R-1) of flat input element *j* along the reduced dim."""
        return (j // self.inner) % self.R

    def chain_elem(self, base, k):
        return base + k * self.inner

    def topk_out_base(self, j, k):
        """Chain base for flat output element j of a (..., k, ...) result."""
        o = j // (k * self.inner)
        inn = j % self.inner
        return o * (self.R * self.inner) + inn

    def topk_out_rank(self, j, k):
        return (j // self.inner) % k


def layout_from_cfg(cfg):
    return AxisLayout(cfg["shape"], cfg.get("dims"), cfg.get("keepdim", False))


def chain_from_cfg(cfg):
    return ChainLayout(cfg["shape"], cfg["dim"])


def base_config(shape, in_dtype="float32", out_shapes=(), out_dtypes=(), *,
                input_names=("self",), in_shapes=None, in_dtypes=None,
                work=1, threads=32, **extra):
    """Build a JSON-serialisable flat-kernel test configuration."""
    cfg = {
        "shape": [int(s) for s in shape],
        "input_names": list(input_names),
        "in_shapes": [[int(d) for d in s] for s in (in_shapes if in_shapes is not None else [shape])],
        "in_dtypes": list(in_dtypes if in_dtypes is not None else [in_dtype]),
        "out_shapes": [[int(d) for d in s] for s in out_shapes],
        "out_dtypes": list(out_dtypes),
        "work": int(work),
        "threads": int(threads),
    }
    cfg.update(extra)
    return cfg


def reduce_config(shape, dims=None, keepdim=False, in_dtype="float32",
                  out_dtype="float32", out_shapes=None, out_dtypes=None,
                  threads=32, **extra):
    """Config for a reduction over ``dims`` (None = all dims)."""
    layout = AxisLayout(shape, dims, keepdim)
    if out_shapes is None:
        out_shapes = [layout.out_shape]
    if out_dtypes is None:
        out_dtypes = [out_dtype]
    work = int(extra.pop("work", layout.n_out))
    return base_config(
        shape,
        in_dtype=in_dtype,
        out_shapes=out_shapes,
        out_dtypes=out_dtypes,
        work=work,
        threads=threads,
        dims=None if dims is None else [int(d) for d in dims],
        keepdim=bool(keepdim),
        **extra,
    )


def _input_specs(cfg):
    return [
        (name, Slot(prod(shape), dtype))
        for name, shape, dtype in zip(cfg["input_names"], cfg["in_shapes"], cfg["in_dtypes"])
    ]


def _output_specs(cfg):
    return [Slot(prod(shape), dtype) for shape, dtype in zip(cfg["out_shapes"], cfg["out_dtypes"])]


def assemble_outputs(inputs, cfg, out_bufs):
    outs = [
        unflatten_tensor(buf, tuple(shape), dtype)
        for buf, shape, dtype in zip(out_bufs, cfg["out_shapes"], cfg["out_dtypes"])
    ]
    return outs[0] if len(outs) == 1 else tuple(outs)


def register_flat_op(
    name,
    config,
    make_inputs,
    reference,
    macro_factory,
    *,
    compare=None,
    tol=None,
    inplace=False,
    notes="",
    cann_mode="kernel",
    assemble=assemble_outputs,
    fast=None,
):
    """Register one reduction operator backed by a single flat TileLang kernel.

    ``fast`` optionally carries a spec dict (see ``fast_reduce``) that enables
    a CUDA-only warp-parallel row-reduction kernel when the reduction dims form
    a contiguous suffix; CANN always keeps the generic flat macro.
    """

    def _grid_threads(cfg):
        thr = int(cfg.get("threads", 32))
        work = max(1, int(cfg.get("work", 1)))
        return max(1, ceildiv(work, thr)), thr

    def _slots(cfg):
        return make_slots([s for _, s in _input_specs(cfg)], _output_specs(cfg))

    def build_kernels(cfg, backend):
        backend = normalize_backend(backend)
        if backend == "cuda" and fast is not None:
            plan = get_fast_plan(name, cfg, fast)
            if plan is not None:
                return list(plan["prims"])
        grid, thr = _grid_threads(cfg)
        slots = _slots(cfg)
        return [build_flat_prim_func(backend, slots, macro_factory(cfg), grid, thr)]

    def impl(inputs, cfg, backend):
        backend = normalize_backend(backend)
        if backend == "cuda" and fast is not None and not inplace:
            plan = get_fast_plan(name, cfg, fast)
            if plan is not None:
                return run_fast_plan(name, cfg, plan, inputs, assemble)
        grid, thr = _grid_threads(cfg)
        slots = _slots(cfg)
        specs = _input_specs(cfg)
        device = None
        for in_name, _ in specs:
            val = inputs[in_name]
            if isinstance(val, torch.Tensor):
                device = val.device
                break
        if device is None:
            device = torch.device("cpu")
        buffers = [alloc_slot_tensor(s, device) for s in slots]
        for i, (in_name, _) in enumerate(specs):
            buffers[i] = flatten_tensor(inputs[in_name])
        key = config_key(cfg) + "|" + name + "|" + backend
        run_flat_kernel(name, backend, key, slots, lambda: macro_factory(cfg), grid, thr, buffers)
        if inplace:
            self_name = cfg["input_names"][0]
            self_t = inputs[self_name]
            if not self_t.is_contiguous():
                res = unflatten_tensor(buffers[0], tuple(self_t.shape), self_t.dtype)
                self_t.copy_(res)
            return self_t
        out_bufs = [buffers[8 + j] for j in range(len(cfg["out_shapes"]))]
        return assemble(inputs, cfg, out_bufs)

    return register(
        OpCase(
            name=name,
            group=GROUP,
            config=config,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            compare=compare,
            tol=tol,
            cann_mode=cann_mode,
            inplace=inplace,
            notes=notes,
        )
    )


def assert_supported(cond, msg):
    if not cond:
        raise NotImplementedError(msg)


__all__ = [
    "GROUP",
    "FLOAT32_MAX",
    "aten",
    "AxisLayout",
    "ChainLayout",
    "layout_from_cfg",
    "chain_from_cfg",
    "base_config",
    "reduce_config",
    "assemble_outputs",
    "register_flat_op",
    "assert_supported",
]
