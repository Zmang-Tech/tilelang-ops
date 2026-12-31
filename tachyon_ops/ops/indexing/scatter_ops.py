"""Advanced indexing, gather/scatter, index_add/copy/fill/put/reduce operators.

All scatter-style kernels compute each output element by scanning the index /
source arrays (no atomics, deterministic result).  Duplicate-index overwrite
test cases use unique indices; reductions (index_add/scatter_add/index_reduce/
scatter_reduce) accumulate over every matching entry.
"""

from __future__ import annotations

import torch
import tilelang.language as T

from tachyon_ops.common import (
    TL_TO_TORCH_DTYPE, broadcast_shapes, compile_prim_func, normalize_backend,
)
from tachyon_ops.flat import (
    Slot, alloc_slot_tensor, build_flat_prim_func, make_slots,
)

from ._common import (
    THREADS,
    KernelDesc,
    all_of,
    aten,
    coord,
    flat_offset,
    make_random_tensor,
    map_desc,
    prod,
    register_indexing_case,
    run_map_desc,
    strides_of,
    tl_dtype,
    torch_of,
)


# ---------------------------------------------------------------------------
# Advanced-index layout helpers shared by `index` and `index_put`
# ---------------------------------------------------------------------------


def _bcast_flat_from_coords(b_coords, B_shape, t_shape):
    """Flat offset into an index tensor of shape ``t_shape`` given broadcast coords."""
    t_shape = tuple(int(d) for d in t_shape)
    if not t_shape:
        return 0
    B_shape = tuple(int(d) for d in B_shape)
    st = strides_of(t_shape)
    pad = len(B_shape) - len(t_shape)
    expr = 0
    for i, ts in enumerate(t_shape):
        if int(ts) != 1:
            expr = expr + b_coords[pad + i] * int(st[i])
    return expr


def _bcast_flat_from_b(b, B_shape, t_shape):
    """Flat offset into an index tensor of shape ``t_shape`` given flat index over B."""
    B_shape = tuple(int(d) for d in B_shape)
    b_st = strides_of(B_shape)
    b_coords = [(b // int(b_st[d])) % int(B_shape[d]) for d in range(len(B_shape))]
    return _bcast_flat_from_coords(b_coords, B_shape, t_shape)


def _adv_layout(shape, axes, tensor_shapes):
    shape = tuple(int(d) for d in shape)
    ndim = len(shape)
    axes = sorted(int(a) % ndim for a in axes)
    t_shapes = [tuple(int(d) for d in s) for s in tensor_shapes]
    B = tuple(broadcast_shapes(*t_shapes)) if t_shapes else ()
    rem = [d for d in range(ndim) if d not in axes]
    contig = bool(axes) and (max(axes) - min(axes) + 1 == len(axes))
    p0 = axes[0] if axes else 0
    if not axes:
        out_shape = shape
    elif contig:
        out_shape = shape[:p0] + B + shape[p0 + len(axes):]
    else:
        out_shape = B + tuple(shape[d] for d in rem)
    return {
        "shape": shape,
        "ndim": ndim,
        "axes": axes,
        "t_shapes": t_shapes,
        "B": B,
        "rem": rem,
        "contig": contig,
        "p0": p0,
        "out_shape": out_shape,
    }


def _adv_gather_expr(j, layout, idx_bufs, self_buf):
    shape = layout["shape"]
    ndim = layout["ndim"]
    axes = layout["axes"]
    B = layout["B"]
    rem = layout["rem"]
    t_shapes = layout["t_shapes"]
    out_shape = layout["out_shape"]
    oc = [coord(j, out_shape, d) for d in range(len(out_shape))]
    b_nd = len(B)
    sc = [0] * ndim
    if layout["contig"]:
        p0 = layout["p0"]
        for d in range(p0):
            sc[d] = oc[d]
        b_coords = oc[p0:p0 + b_nd]
        for idx, d in enumerate(range(p0 + len(axes), ndim)):
            sc[d] = oc[p0 + b_nd + idx]
    else:
        b_coords = oc[:b_nd]
        for idx, d in enumerate(rem):
            sc[d] = oc[b_nd + idx]
    for ai, p in enumerate(axes):
        off = _bcast_flat_from_coords(b_coords, B, t_shapes[ai])
        sc[p] = idx_bufs[ai][off]
    return self_buf[flat_offset(sc, shape)]


# ---------------------------------------------------------------------------
# index: aten::index.Tensor(Tensor self, Tensor?[] indices) -> Tensor
# ---------------------------------------------------------------------------
# Registered test case: shape [3, 4, 5], indices = [idx0, None, idx2] with
# idx0 = [2, 0] on dim 0 and idx2 = [4, 1] on dim 2; non-adjacent advanced
# indices -> output shape (2, 4) (broadcast dims moved to the front).
_INDEX_CFG = {
    "shape": [3, 4, 5],
    "index_axes": [0, 2],
    "index_shapes": [[2], [2]],
    "index_values": [[2, 0], [4, 1]],
    "dtype": "float32",
}


def _index_inputs(device, cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    axes = sorted(int(a) % ndim for a in cfg["index_axes"])
    tensors_by_axis = {
        axis: torch.tensor(vals, dtype=torch.int64, device=device).reshape(tuple(shp))
        for axis, shp, vals in zip(axes, cfg["index_shapes"], cfg["index_values"])
    }
    indices = [tensors_by_axis.get(d, None) for d in range(ndim)]
    return {
        "self": make_random_tensor(shape, cfg["dtype"], device, "normal"),
        "indices": indices,
    }


def _index_ref(inputs, cfg):
    return aten("index", "Tensor", inputs["self"], list(inputs["indices"]))


def _index_build(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    axes = sorted(int(a) % ndim for a in cfg["index_axes"])
    idx_map = {axis: shp for axis, shp in zip(axes, cfg["index_shapes"])}
    t_shapes = [tuple(int(d) for d in idx_map[a]) for a in axes]
    layout = _adv_layout(shape, axes, t_shapes)
    dtype = cfg["dtype"]
    in_slots = [Slot(prod(shape), tl_dtype(dtype))] + [Slot(prod(s), "int64") for s in t_shapes]

    def expr_fn(j, I0, I1, I2, I3, I4, I5, I6, I7):
        idx_bufs = (I1, I2, I3, I4, I5, I6, I7)
        return _adv_gather_expr(j, layout, idx_bufs, I0)

    desc = map_desc("main", in_slots, layout["out_shape"], dtype, expr_fn, int(cfg.get("threads", THREADS)))

    def run(inputs, cfg_, backend, descs):
        self_t = inputs["self"]
        idx_list = [inputs["indices"][a] for a in axes]
        return run_map_desc("index", cfg_, backend, descs[0], [self_t] + idx_list, layout["out_shape"], dtype)

    return [desc], run


register_indexing_case(
    "tachyon_index",
    _INDEX_CFG,
    _index_inputs,
    _index_ref,
    _index_build,
    notes="test: shape [3,4,5], indices [idx0(None on dim1)idx2] -> out (2,4); non-adjacent advanced indexing",
)


# ---------------------------------------------------------------------------
# index_copy / index_add / index_fill / index_reduce helpers (1-D index along dim)
# ---------------------------------------------------------------------------


def _dim_index_inputs(base_cfg, kind):
    def make_inputs(device, cfg):
        shape = tuple(int(d) for d in cfg["shape"])
        ndim = len(shape)
        dim = int(cfg["dim"]) % ndim
        index = torch.tensor(cfg["index"], dtype=torch.int64, device=device)
        m = len(cfg["index"])
        out = {
            "self": make_random_tensor(shape, cfg["dtype"], device, "normal"),
            "index": index,
        }
        if kind == "fill":
            out["value"] = torch.tensor(float(cfg["value"]), dtype=torch_of(cfg["dtype"]), device=device)
        else:
            src_shape = list(shape)
            src_shape[dim] = m
            out["source"] = make_random_tensor(tuple(src_shape), cfg["dtype"], device, "normal")
        return out

    return make_inputs


def _dim_index_slots(cfg, source_kind="source"):
    shape = tuple(int(d) for d in cfg["shape"])
    dtype = cfg["dtype"]
    m = len(cfg["index"])
    ndim = len(shape)
    dim = int(cfg["dim"]) % ndim
    self_slot = Slot(prod(shape), tl_dtype(dtype))
    idx_slot = Slot(m, "int64")
    if source_kind == "value":
        third = Slot(1, tl_dtype(dtype))
    else:
        src_shape = list(shape)
        src_shape[dim] = m
        third = Slot(prod(src_shape), tl_dtype(dtype))
    return [self_slot, idx_slot, third]


def _index_copy_desc(tag, cfg, inplace=False):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    dim = int(cfg["dim"]) % ndim
    dsize = shape[dim]
    inner = prod(shape[dim + 1:])
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    m = len(cfg["index"])
    n = prod(shape)
    thr = int(cfg.get("threads", THREADS))
    in_slots = _dim_index_slots(cfg)
    out_slots = [] if inplace else [Slot(n, dst)]
    slots = make_slots(in_slots, out_slots)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            outer = j // (dsize * inner)
            c = (j // inner) % dsize
            inn = j % inner
            val = T.alloc_var(dst)
            val = I0[j]
            for k in T.serial(m):
                if I1[k] == c:
                    val = I2[(outer * m + k) * inner + inn]
            if inplace:
                I0[j] = val
            else:
                O0[j] = val

    return KernelDesc(tag, slots, lambda: body, max(1, (n + thr - 1) // thr), thr)


def _index_add_desc(tag, cfg, inplace=False):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    dim = int(cfg["dim"]) % ndim
    dsize = shape[dim]
    inner = prod(shape[dim + 1:])
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    m = len(cfg["index"])
    n = prod(shape)
    thr = int(cfg.get("threads", THREADS))
    alpha = float(cfg.get("alpha", 1.0))
    in_slots = _dim_index_slots(cfg)
    out_slots = [] if inplace else [Slot(n, dst)]
    slots = make_slots(in_slots, out_slots)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            outer = j // (dsize * inner)
            c = (j // inner) % dsize
            inn = j % inner
            acc = T.alloc_var(dst)
            acc = I0[j]
            for k in T.serial(m):
                if I1[k] == c:
                    acc = acc + I2[(outer * m + k) * inner + inn] * alpha
            if inplace:
                I0[j] = acc
            else:
                O0[j] = acc

    return KernelDesc(tag, slots, lambda: body, max(1, (n + thr - 1) // thr), thr)


_INDEX_FILL_DESC_CACHE: dict[tuple, KernelDesc] = {}
_INDEX_FILL_BUILD_CACHE: dict[tuple, tuple] = {}
_INDEX_FILL_BUILD_ID_CACHE: dict[int, tuple] = {}


def _index_fill_cache_key(cfg, inplace=False):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    dim = int(cfg["dim"]) % ndim
    m = len(cfg["index"])
    dtype = str(cfg["dtype"])
    thr = int(cfg.get("threads", THREADS))
    return (shape, dim, m, dtype, thr, bool(inplace))


def _index_fill_desc(tag, cfg, inplace=False):
    cache_key = (tag, _index_fill_cache_key(cfg, inplace))
    cached = _INDEX_FILL_DESC_CACHE.get(cache_key)
    if cached is not None:
        return cached
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    dim = int(cfg["dim"]) % ndim
    dsize = shape[dim]
    inner = prod(shape[dim + 1:])
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    m = len(cfg["index"])
    n = prod(shape)
    thr = int(cfg.get("threads", THREADS))
    in_slots = _dim_index_slots(cfg, source_kind="value")
    out_slots = [] if inplace else [Slot(n, dst)]
    slots = make_slots(in_slots, out_slots)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            c = (j // inner) % dsize
            mark = T.alloc_var("int32")
            mark = 0
            for k in T.serial(m):
                # ATen wraps negative indices: -dsize <= idx < 0 maps to idx + dsize.
                if T.Or(I1[k] == c, I1[k] + dsize == c):
                    mark = 1
            if inplace:
                if mark == 1:
                    I0[j] = I2[0]
            else:
                if mark == 1:
                    O0[j] = I2[0]
                else:
                    O0[j] = I0[j]

    desc = KernelDesc(tag, slots, lambda: body, max(1, (n + thr - 1) // thr), thr)
    _INDEX_FILL_DESC_CACHE[cache_key] = desc
    return desc


def _index_reduce_desc(tag, cfg, inplace=False):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    dim = int(cfg["dim"]) % ndim
    dsize = shape[dim]
    inner = prod(shape[dim + 1:])
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    m = len(cfg["index"])
    n = prod(shape)
    thr = int(cfg.get("threads", THREADS))
    reduce = str(cfg.get("reduce", "sum"))
    include_self = bool(cfg.get("include_self", True))
    inc = 1 if include_self else 0
    is_sum_like = reduce in ("sum", "mean")
    is_prod = reduce == "prod"
    is_mean = reduce == "mean"
    is_amax = reduce == "amax"
    in_slots = _dim_index_slots(cfg)
    out_slots = [] if inplace else [Slot(n, dst)]
    slots = make_slots(in_slots, out_slots)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            outer = j // (dsize * inner)
            c = (j // inner) % dsize
            inn = j % inner
            matched = T.alloc_var("int32")
            matched = 0
            have = T.alloc_var("int32")
            have = inc
            acc = T.alloc_var(dst)
            if include_self:
                acc = I0[j]
            else:
                if is_prod:
                    acc = 1.0
                else:
                    acc = 0.0
            for k in T.serial(m):
                if I1[k] == c:
                    v = I2[(outer * m + k) * inner + inn]
                    if is_sum_like:
                        acc = acc + v
                    elif is_prod:
                        acc = acc * v
                    else:
                        if have == 0:
                            acc = v
                        else:
                            if is_amax:
                                if v > acc:
                                    acc = v
                            else:
                                if v < acc:
                                    acc = v
                    have = 1
                    matched = matched + 1
            if matched > 0:
                if is_mean:
                    res = acc / T.Cast(dst, matched + inc)
                else:
                    res = acc
                if inplace:
                    I0[j] = res
                else:
                    O0[j] = res
            else:
                if not inplace:
                    O0[j] = I0[j]

    return KernelDesc(tag, slots, lambda: body, max(1, (n + thr - 1) // thr), thr)


# --- index_copy / index_copy_ ---------------------------------------------
_INDEX_COPY_CFG = {"shape": [3, 3], "dim": 0, "index": [0, 2], "dtype": "float32"}


def _index_copy_ref(inputs, cfg):
    return aten("index_copy", None, inputs["self"], int(cfg["dim"]), inputs["index"], inputs["source"])


def _index_copy_build(cfg):
    dtype = cfg["dtype"]
    shape = tuple(int(d) for d in cfg["shape"])

    def run(inputs, cfg_, backend, descs):
        from ._common import alloc_buffers, exec_desc

        buffers = alloc_buffers(descs[0], inputs["self"].device)
        buffers[0] = inputs["self"].reshape(-1).contiguous()
        buffers[1] = inputs["index"].reshape(-1).contiguous()
        buffers[2] = inputs["source"].reshape(-1).contiguous()
        exec_desc("index_copy", cfg_, backend, descs[0], buffers)
        return buffers[8].reshape(shape)

    return [_index_copy_desc("main", cfg)], run


register_indexing_case(
    "tachyon_index_copy",
    _INDEX_COPY_CFG,
    _dim_index_inputs(_INDEX_COPY_CFG, "source"),
    _index_copy_ref,
    _index_copy_build,
    notes="test: shape [3,3], dim=0, index=[0,2], unique indices",
)

_INDEX_COPY_INPLACE_CFG = {"shape": [3, 3], "dim": 1, "index": [1, 0], "dtype": "float32"}


def _index_copy_inplace_ref(inputs, cfg):
    return aten("index_copy_", None, inputs["self"], int(cfg["dim"]), inputs["index"], inputs["source"])


def _index_copy_inplace_run(inputs, cfg_, backend, descs):
    from ._common import alloc_buffers, exec_desc

    self_t = inputs["self"]
    buffers = alloc_buffers(descs[0], self_t.device)
    buffers[0] = self_t.reshape(-1).contiguous()
    buffers[1] = inputs["index"].reshape(-1).contiguous()
    buffers[2] = inputs["source"].reshape(-1).contiguous()
    exec_desc("index_copy_", cfg_, backend, descs[0], buffers)
    return self_t


register_indexing_case(
    "tachyon_index_copy_",
    _INDEX_COPY_INPLACE_CFG,
    _dim_index_inputs(_INDEX_COPY_INPLACE_CFG, "source"),
    _index_copy_inplace_ref,
    lambda cfg: ([_index_copy_desc("main", cfg, inplace=True)], _index_copy_inplace_run),
    inplace=True,
    notes="in-place; test: shape [3,3], dim=1, index=[1,0], unique indices",
)

# --- index_add / index_add_ -----------------------------------------------
_INDEX_ADD_CFG = {"shape": [3, 3], "dim": 0, "index": [0, 2], "alpha": 0.5, "dtype": "float32"}


def _index_add_ref(inputs, cfg):
    return aten(
        "index_add", None, inputs["self"], int(cfg["dim"]), inputs["index"], inputs["source"],
        alpha=float(cfg.get("alpha", 1.0)),
    )


def _index_add_build(cfg):
    shape = tuple(int(d) for d in cfg["shape"])

    def run(inputs, cfg_, backend, descs):
        from ._common import alloc_buffers, exec_desc

        buffers = alloc_buffers(descs[0], inputs["self"].device)
        buffers[0] = inputs["self"].reshape(-1).contiguous()
        buffers[1] = inputs["index"].reshape(-1).contiguous()
        buffers[2] = inputs["source"].reshape(-1).contiguous()
        exec_desc("index_add", cfg_, backend, descs[0], buffers)
        return buffers[8].reshape(shape)

    return [_index_add_desc("main", cfg)], run


register_indexing_case(
    "tachyon_index_add",
    _INDEX_ADD_CFG,
    _dim_index_inputs(_INDEX_ADD_CFG, "source"),
    _index_add_ref,
    _index_add_build,
    notes="test: shape [3,3], dim=0, index=[0,2], alpha=0.5",
)

_INDEX_ADD_INPLACE_CFG = {"shape": [3, 3], "dim": 1, "index": [0, 2, 2], "alpha": 1.5, "dtype": "float32"}


def _index_add_inplace_ref(inputs, cfg):
    return aten(
        "index_add_", None, inputs["self"], int(cfg["dim"]), inputs["index"], inputs["source"],
        alpha=float(cfg.get("alpha", 1.0)),
    )


def _index_add_inplace_run(inputs, cfg_, backend, descs):
    from ._common import alloc_buffers, exec_desc

    self_t = inputs["self"]
    buffers = alloc_buffers(descs[0], self_t.device)
    buffers[0] = self_t.reshape(-1).contiguous()
    buffers[1] = inputs["index"].reshape(-1).contiguous()
    buffers[2] = inputs["source"].reshape(-1).contiguous()
    exec_desc("index_add_", cfg_, backend, descs[0], buffers)
    return self_t


register_indexing_case(
    "tachyon_index_add_",
    _INDEX_ADD_INPLACE_CFG,
    _dim_index_inputs(_INDEX_ADD_INPLACE_CFG, "source"),
    _index_add_inplace_ref,
    lambda cfg: ([_index_add_desc("main", cfg, inplace=True)], _index_add_inplace_run),
    inplace=True,
    notes="in-place; test: shape [3,3], dim=1, index=[0,2,2] (repeated index accumulates), alpha=1.5",
)

# --- index_fill / index_fill_ ---------------------------------------------
# Primary overload per docs/OPS.md: index_fill.int_Tensor (0-dim Tensor value).
_INDEX_FILL_CFG = {"shape": [3, 4], "dim": 1, "index": [0, 2], "value": -5.0, "dtype": "float32"}


def _index_fill_ref(inputs, cfg):
    return aten("index_fill", "int_Tensor", inputs["self"], int(cfg["dim"]), inputs["index"], inputs["value"])


def _index_fill_runner(inputs, backend, desc, state, inplace):
    if backend not in ("cuda", "cann"):
        backend = normalize_backend(backend)
    self_t = inputs["self"]
    device = self_t.device
    dummies = state["dummies"].get(device)
    if dummies is None:
        # Slots 0/1/2 hold real inputs and slot 8 the fresh output; the unused
        # slots are never touched by this kernel, so allocate them once per device.
        dummies = [
            None if i in (0, 1, 2, 8) else alloc_slot_tensor(slot, device)
            for i, slot in enumerate(desc.slots)
        ]
        state["dummies"][device] = dummies
    self_contiguous = self_t.is_contiguous()
    noncontiguous = bool(inplace and not self_contiguous)
    buffers = list(dummies)
    buffers[0] = self_t.reshape(-1) if self_contiguous else self_t.contiguous().reshape(-1)
    index_t = inputs["index"]
    buffers[1] = index_t.reshape(-1) if index_t.is_contiguous() else index_t.contiguous().reshape(-1)
    value_t = inputs["value"]
    buffers[2] = value_t.reshape(-1) if value_t.is_contiguous() else value_t.contiguous().reshape(-1)
    if not inplace:
        buffers[8] = torch.empty(state["out_len"], dtype=state["out_dtype"], device=device)
    launcher = state["launchers"].get(backend)
    if launcher is None:
        key = state["launch_key"] + "|" + desc.tag + "|" + backend
        prim = build_flat_prim_func(backend, desc.slots, desc.macro_factory(), desc.grid, desc.threads)
        launcher = compile_prim_func(
            "index_fill_" if inplace else "index_fill", key, prim, backend,
        )
        state["launchers"][backend] = launcher
    launcher(*buffers)
    if inplace:
        if noncontiguous:
            self_t.copy_(buffers[0].reshape(self_t.shape))
        return self_t
    return buffers[8].reshape(state["out_shape"])


def _index_fill_build(cfg, inplace=False):
    ident = id(cfg)
    entry = _INDEX_FILL_BUILD_ID_CACHE.get(ident)
    if entry is not None and entry[0] is cfg and entry[1] == bool(inplace):
        return entry[2]
    cache_key = _index_fill_cache_key(cfg, inplace)
    cached = _INDEX_FILL_BUILD_CACHE.get(cache_key)
    if cached is None:
        cached = _make_index_fill_build(cfg, inplace, cache_key)
    if len(_INDEX_FILL_BUILD_ID_CACHE) >= 32:
        _INDEX_FILL_BUILD_ID_CACHE.clear()
    _INDEX_FILL_BUILD_ID_CACHE[ident] = (cfg, bool(inplace), cached)
    return cached


def _make_index_fill_build(cfg, inplace, cache_key):
    desc = _index_fill_desc("main", cfg, inplace=inplace)
    descs = [desc]
    out_slot = desc.slots[8]
    state = {
        "out_shape": tuple(int(d) for d in cfg["shape"]),
        "out_len": max(1, int(out_slot.length)),
        "out_dtype": TL_TO_TORCH_DTYPE[out_slot.dtype],
        "dummies": {},
        "launchers": {},
        "launch_key": "index_fill:" + ":".join(str(v) for v in cache_key),
    }

    def run(inputs, cfg_, backend, descs_):
        return _index_fill_runner(inputs, backend, descs_[0], state, inplace)

    cached = (descs, run)
    _INDEX_FILL_BUILD_CACHE[cache_key] = cached
    return cached


def _index_fill_inplace_build(cfg):
    return _index_fill_build(cfg, inplace=True)


register_indexing_case(
    "tachyon_index_fill",
    _INDEX_FILL_CFG,
    _dim_index_inputs(_INDEX_FILL_CFG, "fill"),
    _index_fill_ref,
    _index_fill_build,
    notes="primary overload index_fill.int_Tensor (0-dim tensor value -5.0); test: shape [3,4], dim=1, index=[0,2]",
)

_INDEX_FILL_INPLACE_CFG = {"shape": [3, 4], "dim": 0, "index": [0, 2], "value": 7.5, "dtype": "float32"}


def _index_fill_inplace_ref(inputs, cfg):
    return aten("index_fill_", "int_Tensor", inputs["self"], int(cfg["dim"]), inputs["index"], inputs["value"])


register_indexing_case(
    "tachyon_index_fill_",
    _INDEX_FILL_INPLACE_CFG,
    _dim_index_inputs(_INDEX_FILL_INPLACE_CFG, "fill"),
    _index_fill_inplace_ref,
    _index_fill_inplace_build,
    inplace=True,
    notes="in-place; primary overload index_fill_.int_Tensor; test: shape [3,4], dim=0, index=[0,2], value=7.5",
)

# --- index_reduce / index_reduce_ -----------------------------------------
# index_reduce: aten::index_reduce(self, dim, index, source, str reduce, *,
# bool include_self=True).  Test: reduce=prod, include_self=True, shape [3,3],
# dim=0, index=[0,2] (unique indices).
_INDEX_REDUCE_CFG = {
    "shape": [3, 3],
    "dim": 0,
    "index": [0, 2],
    "reduce": "prod",
    "include_self": True,
    "dtype": "float32",
}


def _index_reduce_ref(inputs, cfg):
    return aten(
        "index_reduce", None, inputs["self"], int(cfg["dim"]), inputs["index"], inputs["source"],
        str(cfg["reduce"]), include_self=bool(cfg["include_self"]),
    )


def _index_reduce_build(cfg):
    shape = tuple(int(d) for d in cfg["shape"])

    def run(inputs, cfg_, backend, descs):
        from ._common import alloc_buffers, exec_desc

        buffers = alloc_buffers(descs[0], inputs["self"].device)
        buffers[0] = inputs["self"].reshape(-1).contiguous()
        buffers[1] = inputs["index"].reshape(-1).contiguous()
        buffers[2] = inputs["source"].reshape(-1).contiguous()
        exec_desc("index_reduce", cfg_, backend, descs[0], buffers)
        return buffers[8].reshape(shape)

    return [_index_reduce_desc("main", cfg)], run


register_indexing_case(
    "tachyon_index_reduce",
    _INDEX_REDUCE_CFG,
    _dim_index_inputs(_INDEX_REDUCE_CFG, "source"),
    _index_reduce_ref,
    _index_reduce_build,
    notes="test: shape [3,3], dim=0, index=[0,2], reduce=prod, include_self=True",
)

_INDEX_REDUCE_INPLACE_CFG = {
    "shape": [3, 3],
    "dim": 1,
    "index": [0, 2, 2],
    "reduce": "mean",
    "include_self": False,
    "dtype": "float32",
}


def _index_reduce_inplace_ref(inputs, cfg):
    return aten(
        "index_reduce_", None, inputs["self"], int(cfg["dim"]), inputs["index"], inputs["source"],
        str(cfg["reduce"]), include_self=bool(cfg["include_self"]),
    )


def _index_reduce_inplace_run(inputs, cfg_, backend, descs):
    from ._common import alloc_buffers, exec_desc

    self_t = inputs["self"]
    buffers = alloc_buffers(descs[0], self_t.device)
    buffers[0] = self_t.reshape(-1).contiguous()
    buffers[1] = inputs["index"].reshape(-1).contiguous()
    buffers[2] = inputs["source"].reshape(-1).contiguous()
    exec_desc("index_reduce_", cfg_, backend, descs[0], buffers)
    return self_t


register_indexing_case(
    "tachyon_index_reduce_",
    _INDEX_REDUCE_INPLACE_CFG,
    _dim_index_inputs(_INDEX_REDUCE_INPLACE_CFG, "source"),
    _index_reduce_inplace_ref,
    lambda cfg: ([_index_reduce_desc("main", cfg, inplace=True)], _index_reduce_inplace_run),
    inplace=True,
    notes="in-place; test: shape [3,3], dim=1, index=[0,2,2] (repeated index reduced), reduce=mean, include_self=False",
)


# ---------------------------------------------------------------------------
# index_put / index_put_
# ---------------------------------------------------------------------------
# Primary overload: aten::index_put(Tensor self, Tensor?[] indices, Tensor values,
# bool accumulate=False).  Test: shape [4, 3], indices [idx0, idx1] with
# idx0=[0,2,1], idx1=[1,0,2], values shape [3], accumulate=False, unique pairs.
_INDEX_PUT_CFG = {
    "shape": [4, 3],
    "index_shapes": [[3], [3]],
    "index_values": [[0, 2, 1], [1, 0, 2]],
    "values_shape": [3],
    "accumulate": False,
    "dtype": "float32",
}


def _index_put_inputs(device, cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    indices = [
        torch.tensor(vals, dtype=torch.int64, device=device).reshape(tuple(shp))
        for shp, vals in zip(cfg["index_shapes"], cfg["index_values"])
    ]
    return {
        "self": make_random_tensor(shape, cfg["dtype"], device, "normal"),
        "indices": indices,
        "values": make_random_tensor(tuple(cfg["values_shape"]), cfg["dtype"], device, "normal"),
    }


def _index_put_ref(inputs, cfg):
    return aten(
        "index_put", None, inputs["self"], list(inputs["indices"]), inputs["values"],
        bool(cfg.get("accumulate", False)),
    )


def _index_put_geom(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    axes = list(range(len(cfg["index_shapes"])))
    t_shapes = [tuple(int(d) for d in s) for s in cfg["index_shapes"]]
    layout = _adv_layout(shape, axes, t_shapes)
    # values shape = index result shape
    values_shape = layout["out_shape"]
    return layout, values_shape


def _index_put_slots(cfg, inplace):
    layout, values_shape = _index_put_geom(cfg)
    shape = layout["shape"]
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    n = prod(shape)
    axes = layout["axes"]
    if len(axes) > 6:
        raise ValueError("index_put supports at most 6 index tensors in the flat wrapper")
    in_slots = [Slot(n, dst)]
    for s in layout["t_shapes"]:
        in_slots.append(Slot(prod(s), "int64"))
    while len(in_slots) < 7:
        in_slots.append(Slot(1, "float32"))
    in_slots.append(Slot(prod(values_shape), dst))
    out_slots = [] if inplace else [Slot(n, dst)]
    return make_slots(in_slots, out_slots)


def _index_put_desc(tag, cfg, accumulate, inplace):
    layout, values_shape = _index_put_geom(cfg)
    shape = layout["shape"]
    ndim = layout["ndim"]
    axes = layout["axes"]
    t_shapes = layout["t_shapes"]
    B = layout["B"]
    rem = layout["rem"]
    contig = layout["contig"]
    p0 = layout["p0"]
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    n = prod(shape)
    B_total = prod(B)
    thr = int(cfg.get("threads", THREADS))
    slots = _index_put_slots(cfg, inplace)
    b_st = strides_of(B)

    def cond_fn(j, b, *bufs):
        conds = []
        for ai, p in enumerate(axes):
            off = _bcast_flat_from_b(b, B, t_shapes[ai])
            conds.append(bufs[1 + ai][off] == coord(j, shape, p))
        return all_of(conds)

    def values_off_fn(j, b):
        b_coords = [(b // int(b_st[d])) % int(B[d]) for d in range(len(B))]
        if contig:
            coer = [coord(j, shape, d) for d in range(p0)]
            tail = [coord(j, shape, d) for d in range(p0 + len(axes), ndim)]
            coords = coer + b_coords + tail
        else:
            coords = b_coords + [coord(j, shape, d) for d in rem]
        return flat_offset(coords, values_shape)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            val = T.alloc_var(dst)
            val = I0[j]
            for b in T.serial(B_total):
                if cond_fn(j, b, I0, I1, I2, I3, I4, I5, I6, I7):
                    vo = values_off_fn(j, b)
                    if accumulate:
                        val = val + I7[vo]
                    else:
                        val = I7[vo]
            if inplace:
                I0[j] = val
            else:
                O0[j] = val

    return KernelDesc(tag, slots, lambda: body, max(1, (n + thr - 1) // thr), thr)


def _index_put_bind(inputs, cfg, desc, inplace):
    layout, _ = _index_put_geom(cfg)
    shape = layout["shape"]
    values_shape = layout["out_shape"]
    from ._common import alloc_buffers

    self_t = inputs["self"]
    buffers = alloc_buffers(desc, self_t.device)
    buffers[0] = self_t.reshape(-1).contiguous()
    for ai, t in enumerate(inputs["indices"]):
        buffers[1 + ai] = t.reshape(-1).contiguous()
    buffers[7] = inputs["values"].reshape(-1).contiguous()
    return buffers


def _index_put_build(cfg):
    accumulate = bool(cfg.get("accumulate", False))
    shape = _index_put_geom(cfg)[0]["shape"]

    def run(inputs, cfg_, backend, descs):
        from ._common import exec_desc

        buffers = _index_put_bind(inputs, cfg_, descs[0], False)
        exec_desc("index_put", cfg_, backend, descs[0], buffers)
        return buffers[8].reshape(shape)

    return [_index_put_desc("main", cfg, accumulate, False)], run


register_indexing_case(
    "tachyon_index_put",
    _INDEX_PUT_CFG,
    _index_put_inputs,
    _index_put_ref,
    _index_put_build,
    notes="test: shape [4,3], indices [idx0,idx1] (unique pairs), values [3], accumulate=False",
)

_INDEX_PUT_INPLACE_CFG = {
    "shape": [4, 3],
    "index_shapes": [[3], [3]],
    "index_values": [[0, 2, 1], [1, 0, 2]],
    "values_shape": [3],
    "accumulate": False,
    "dtype": "float32",
}


def _index_put_inplace_ref(inputs, cfg):
    return aten(
        "index_put_", None, inputs["self"], list(inputs["indices"]), inputs["values"],
        bool(cfg.get("accumulate", False)),
    )


def _index_put_inplace_run(inputs, cfg_, backend, descs):
    from ._common import exec_desc

    self_t = inputs["self"]
    buffers = _index_put_bind(inputs, cfg_, descs[0], True)
    exec_desc("index_put_", cfg_, backend, descs[0], buffers)
    return self_t


register_indexing_case(
    "tachyon_index_put_",
    _INDEX_PUT_INPLACE_CFG,
    _index_put_inputs,
    _index_put_inplace_ref,
    lambda cfg: ([_index_put_desc("main", cfg, bool(cfg.get("accumulate", False)), True)], _index_put_inplace_run),
    inplace=True,
    notes="in-place; test: shape [4,3], indices [idx0,idx1] (unique pairs), values [3], accumulate=False",
)


# ---------------------------------------------------------------------------
# scatter / scatter_ / scatter_add / scatter_add_ / scatter_reduce / scatter_reduce_
# ---------------------------------------------------------------------------


def _scatter_inputs(device, cfg, with_src=True, with_value=False):
    shape = tuple(int(d) for d in cfg["shape"])
    out = {"self": make_random_tensor(shape, cfg["dtype"], device, "normal")}
    out["index"] = torch.tensor(cfg["index_values"], dtype=torch.int64, device=device).reshape(tuple(cfg["index_shape"]))
    if with_src:
        out["src"] = make_random_tensor(tuple(cfg["src_shape"]), cfg["dtype"], device, "normal")
    if with_value:
        out["value"] = float(cfg["value"])
    return out


def _scatter_geom(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    dim = int(cfg["dim"]) % ndim
    x_shape = tuple(int(d) for d in cfg["index_shape"])
    x_st = strides_of(x_shape)
    return shape, ndim, dim, x_shape, x_st


def _scatter_slots(cfg, with_src, with_value, inplace):
    shape, ndim, dim, x_shape, x_st = _scatter_geom(cfg)
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    n = prod(shape)
    in_slots = [Slot(n, dst), Slot(prod(x_shape), "int64")]
    if with_src:
        in_slots.append(Slot(prod(x_shape), dst))
    if with_value:
        in_slots.append(Slot(1, dst))
    out_slots = [] if inplace else [Slot(n, dst)]
    return make_slots(in_slots, out_slots)


def _scatter_overwrite_desc(tag, cfg, src_mode, inplace=False):
    shape, ndim, dim, x_shape, x_st = _scatter_geom(cfg)
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    n = prod(shape)
    m = x_shape[dim]
    step = int(x_st[dim])
    thr = int(cfg.get("threads", THREADS))
    x_other = [k for k in range(ndim) if k != dim]
    value_const = float(cfg.get("value", 0.0)) if not src_mode else 0.0
    slots = _scatter_slots(cfg, with_src=src_mode, with_value=not src_mode, inplace=inplace)

    def base_fn(j):
        off = 0
        for k in x_other:
            off = off + coord(j, shape, k) * int(x_st[k])
        return off

    def valid_fn(j):
        conds = [coord(j, shape, k) < x_shape[k] for k in x_other]
        return all_of(conds) if conds else (j >= 0)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            c = coord(j, shape, dim)
            base = base_fn(j)
            val = T.alloc_var(dst)
            val = I0[j]
            if valid_fn(j):
                for k in T.serial(m):
                    p = base + k * step
                    if I1[p] == c:
                        if src_mode:
                            val = I2[p]
                        else:
                            val = value_const
            if inplace:
                I0[j] = val
            else:
                O0[j] = val

    return KernelDesc(tag, slots, lambda: body, max(1, (n + thr - 1) // thr), thr)


def _scatter_add_desc(tag, cfg, inplace=False):
    shape, ndim, dim, x_shape, x_st = _scatter_geom(cfg)
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    n = prod(shape)
    m = x_shape[dim]
    step = int(x_st[dim])
    thr = int(cfg.get("threads", THREADS))
    x_other = [k for k in range(ndim) if k != dim]
    slots = _scatter_slots(cfg, with_src=True, with_value=False, inplace=inplace)

    def base_fn(j):
        off = 0
        for k in x_other:
            off = off + coord(j, shape, k) * int(x_st[k])
        return off

    def valid_fn(j):
        conds = [coord(j, shape, k) < x_shape[k] for k in x_other]
        return all_of(conds) if conds else (j >= 0)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            c = coord(j, shape, dim)
            base = base_fn(j)
            acc = T.alloc_var(dst)
            acc = I0[j]
            if valid_fn(j):
                for k in T.serial(m):
                    p = base + k * step
                    if I1[p] == c:
                        acc = acc + I2[p]
            if inplace:
                I0[j] = acc
            else:
                O0[j] = acc

    return KernelDesc(tag, slots, lambda: body, max(1, (n + thr - 1) // thr), thr)


def _scatter_reduce_desc(tag, cfg, inplace=False):
    shape, ndim, dim, x_shape, x_st = _scatter_geom(cfg)
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    n = prod(shape)
    m = x_shape[dim]
    step = int(x_st[dim])
    thr = int(cfg.get("threads", THREADS))
    reduce = str(cfg.get("reduce", "sum"))
    include_self = bool(cfg.get("include_self", True))
    inc = 1 if include_self else 0
    is_sum_like = reduce in ("sum", "mean")
    is_prod = reduce == "prod"
    is_mean = reduce == "mean"
    is_amax = reduce == "amax"
    x_other = [k for k in range(ndim) if k != dim]
    slots = _scatter_slots(cfg, with_src=True, with_value=False, inplace=inplace)

    def base_fn(j):
        off = 0
        for k in x_other:
            off = off + coord(j, shape, k) * int(x_st[k])
        return off

    def valid_fn(j):
        conds = [coord(j, shape, k) < x_shape[k] for k in x_other]
        return all_of(conds) if conds else (j >= 0)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            c = coord(j, shape, dim)
            base = base_fn(j)
            matched = T.alloc_var("int32")
            matched = 0
            have = T.alloc_var("int32")
            have = inc
            acc = T.alloc_var(dst)
            if include_self:
                acc = I0[j]
            else:
                if is_prod:
                    acc = 1.0
                else:
                    acc = 0.0
            if valid_fn(j):
                for k in T.serial(m):
                    p = base + k * step
                    if I1[p] == c:
                        v = I2[p]
                        if is_sum_like:
                            acc = acc + v
                        elif is_prod:
                            acc = acc * v
                        else:
                            if have == 0:
                                acc = v
                            else:
                                if is_amax:
                                    if v > acc:
                                        acc = v
                                else:
                                    if v < acc:
                                        acc = v
                        have = 1
                        matched = matched + 1
            if matched > 0:
                if is_mean:
                    res = acc / T.Cast(dst, matched + inc)
                else:
                    res = acc
                if inplace:
                    I0[j] = res
                else:
                    O0[j] = res
            else:
                if not inplace:
                    O0[j] = I0[j]

    return KernelDesc(tag, slots, lambda: body, max(1, (n + thr - 1) // thr), thr)


def _scatter_bind_desc(desc, inputs, cfg, src_mode=True):
    from ._common import alloc_buffers

    self_t = inputs["self"]
    buffers = alloc_buffers(desc, self_t.device)
    buffers[0] = self_t.reshape(-1).contiguous()
    buffers[1] = inputs["index"].reshape(-1).contiguous()
    if src_mode:
        buffers[2] = inputs["src"].reshape(-1).contiguous()
    return buffers


def _scatter_src_run(name, cfg, src_mode=True):
    shape = tuple(int(d) for d in cfg["shape"])

    def run(inputs, cfg_, backend, descs):
        from ._common import exec_desc

        buffers = _scatter_bind_desc(descs[0], inputs, cfg_, src_mode=src_mode)
        exec_desc(name, cfg_, backend, descs[0], buffers)
        return buffers[8].reshape(shape)

    return run


def _scatter_src_inplace_run(name, cfg):
    def run(inputs, cfg_, backend, descs):
        from ._common import exec_desc

        self_t = inputs["self"]
        buffers = _scatter_bind_desc(descs[0], inputs, cfg_, src_mode=True)
        exec_desc(name, cfg_, backend, descs[0], buffers)
        return self_t

    return run


# scatter: primary overload scatter.value(self, dim, index, Scalar value)
_SCATTER_CFG = {
    "shape": [2, 3],
    "dim": 1,
    "index_shape": [2, 2],
    "index_values": [2, 0, 1, 0],
    "value": 9.0,
    "dtype": "float32",
}


def _scatter_ref(inputs, cfg):
    return aten("scatter", "value", inputs["self"], int(cfg["dim"]), inputs["index"], float(cfg["value"]))


def _scatter_build(cfg):
    return [_scatter_overwrite_desc("main", cfg, src_mode=False, inplace=False)], _scatter_src_run("scatter", cfg, src_mode=False)


register_indexing_case(
    "tachyon_scatter",
    _SCATTER_CFG,
    lambda device, cfg: _scatter_inputs(device, cfg, with_src=False, with_value=True),
    _scatter_ref,
    _scatter_build,
    notes="primary overload scatter.value; test: shape [2,3], dim=1, index [[2,0],[1,0]], value=9.0 (unique targets)",
)

# scatter_: primary overload scatter_.src(self, dim, index, src)
_SCATTER_INPLACE_CFG = {
    "shape": [2, 3],
    "dim": 1,
    "index_shape": [2, 2],
    "index_values": [2, 0, 1, 0],
    "src_shape": [2, 2],
    "dtype": "float32",
}


def _scatter_inplace_ref(inputs, cfg):
    return aten("scatter_", "src", inputs["self"], int(cfg["dim"]), inputs["index"], inputs["src"])


register_indexing_case(
    "tachyon_scatter_",
    _SCATTER_INPLACE_CFG,
    lambda device, cfg: _scatter_inputs(device, cfg, with_src=True),
    _scatter_inplace_ref,
    lambda cfg: ([_scatter_overwrite_desc("main", cfg, src_mode=True, inplace=True)], _scatter_src_inplace_run("scatter_", cfg)),
    inplace=True,
    notes="in-place; primary overload scatter_.src; test: shape [2,3], dim=1, index [[2,0],[1,0]] (unique targets)",
)

# scatter_add / scatter_add_
_SCATTER_ADD_CFG = {
    "shape": [2, 3],
    "dim": 1,
    "index_shape": [2, 2],
    "index_values": [2, 0, 1, 0],
    "src_shape": [2, 2],
    "dtype": "float32",
}


def _scatter_add_ref(inputs, cfg):
    return aten("scatter_add", None, inputs["self"], int(cfg["dim"]), inputs["index"], inputs["src"])


register_indexing_case(
    "tachyon_scatter_add",
    _SCATTER_ADD_CFG,
    lambda device, cfg: _scatter_inputs(device, cfg, with_src=True),
    _scatter_add_ref,
    lambda cfg: ([_scatter_add_desc("main", cfg, inplace=False)], _scatter_src_run("scatter_add", cfg)),
    notes="test: shape [2,3], dim=1, index [[2,0],[1,0]] (unique targets)",
)

register_indexing_case(
    "tachyon_scatter_add_",
    _SCATTER_ADD_CFG,
    lambda device, cfg: _scatter_inputs(device, cfg, with_src=True),
    lambda inputs, cfg: aten("scatter_add_", None, inputs["self"], int(cfg["dim"]), inputs["index"], inputs["src"]),
    lambda cfg: ([_scatter_add_desc("main", cfg, inplace=True)], _scatter_src_inplace_run("scatter_add_", cfg)),
    inplace=True,
    notes="in-place; test: shape [2,3], dim=1, index [[2,0],[1,0]] (unique targets)",
)

# scatter_reduce / scatter_reduce_
# Primary overload: scatter_reduce.two(self, dim, index, src, str reduce, *,
# bool include_self=True).  Test reduce=sum, include_self=False, unique targets.
_SCATTER_REDUCE_CFG = {
    "shape": [2, 3],
    "dim": 1,
    "index_shape": [2, 2],
    "index_values": [2, 0, 1, 0],
    "src_shape": [2, 2],
    "reduce": "sum",
    "include_self": False,
    "dtype": "float32",
}


def _scatter_reduce_ref(inputs, cfg):
    return aten(
        "scatter_reduce", "two", inputs["self"], int(cfg["dim"]), inputs["index"], inputs["src"],
        str(cfg["reduce"]), include_self=bool(cfg["include_self"]),
    )


register_indexing_case(
    "tachyon_scatter_reduce",
    _SCATTER_REDUCE_CFG,
    lambda device, cfg: _scatter_inputs(device, cfg, with_src=True),
    _scatter_reduce_ref,
    lambda cfg: ([_scatter_reduce_desc("main", cfg, inplace=False)], _scatter_src_run("scatter_reduce", cfg)),
    notes="test: shape [2,3], dim=1, index [[2,0],[1,0]] (unique targets), reduce=sum, include_self=False",
)

_SCATTER_REDUCE_INPLACE_CFG = {
    "shape": [2, 3],
    "dim": 1,
    "index_shape": [2, 2],
    "index_values": [2, 0, 1, 0],
    "src_shape": [2, 2],
    "reduce": "amax",
    "include_self": True,
    "dtype": "float32",
}


def _scatter_reduce_inplace_ref(inputs, cfg):
    return aten(
        "scatter_reduce_", "two", inputs["self"], int(cfg["dim"]), inputs["index"], inputs["src"],
        str(cfg["reduce"]), include_self=bool(cfg["include_self"]),
    )


register_indexing_case(
    "tachyon_scatter_reduce_",
    _SCATTER_REDUCE_INPLACE_CFG,
    lambda device, cfg: _scatter_inputs(device, cfg, with_src=True),
    _scatter_reduce_inplace_ref,
    lambda cfg: ([_scatter_reduce_desc("main", cfg, inplace=True)], _scatter_src_inplace_run("scatter_reduce_", cfg)),
    inplace=True,
    notes="in-place; test: shape [2,3], dim=1, index [[2,0],[1,0]] (unique targets), reduce=amax, include_self=True",
)
