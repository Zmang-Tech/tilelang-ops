"""Copy / gather / split / cat / reorder indexing operators."""

from __future__ import annotations

import torch
import tilelang.language as T

from tachyon_ops.flat import Slot, make_slots

from ._common import (
    THREADS,
    KernelDesc,
    alloc_buffers,
    aten,
    coord,
    exec_desc,
    flat_offset,
    make_random_tensor,
    map_desc,
    prod,
    register_indexing_case,
    run_map_desc,
    simple_map_case,
    store_desc,
    strides_of,
    tl_dtype,
    torch_of,
    unflatten_tensor,
)


# ---------------------------------------------------------------------------
# Slice / split / chunk family (TileLang copy kernels, host-allocated outputs)
# ---------------------------------------------------------------------------


def _split_spans(dim_size, split_size):
    split_size = int(split_size)
    spans = []
    start = 0
    while start < dim_size:
        length = min(split_size, dim_size - start)
        spans.append((start, length))
        start += length
    return spans


def _sizes_spans(dim_size, sizes):
    spans = []
    start = 0
    for s in sizes:
        length = int(s)
        spans.append((start, length))
        start += length
    return spans


def _chunk_spans(dim_size, chunks):
    chunks = int(chunks)
    if dim_size <= 0:
        return []
    split_size = (dim_size + chunks - 1) // chunks
    return _split_spans(dim_size, split_size)


def _sections_spans(dim_size, sections):
    sections = int(sections)
    base, rem = divmod(dim_size, sections)
    spans = []
    start = 0
    for i in range(sections):
        length = base + (1 if i < rem else 0)
        spans.append((start, length))
        start += length
    return spans


def _indices_spans(dim_size, indices):
    ids = [int(i) + dim_size if int(i) < 0 else int(i) for i in indices]
    spans = []
    prev = 0
    for i in ids:
        i = max(0, min(dim_size, i))
        spans.append((prev, i - prev))
        prev = i
    spans.append((prev, dim_size - prev))
    return spans


def _slice_copy_desc(tag, shape, dim, start, length, dtype, threads=THREADS):
    shape = tuple(int(d) for d in shape)
    out_shape = list(shape)
    out_shape[dim] = int(length)
    out_shape = tuple(out_shape)
    in_slots = [Slot(prod(shape), tl_dtype(dtype))]

    def expr_fn(j, I0, *rest):
        coords = [coord(j, out_shape, d) for d in range(len(out_shape))]
        coords[dim] = coords[dim] + int(start)
        return I0[flat_offset(coords, shape)]

    return map_desc(tag, in_slots, out_shape, dtype, expr_fn, threads), out_shape


def _slice_list_case(
    name,
    config,
    reference,
    spans_fn,
    *,
    squeeze_dim=False,
    notes="",
):
    """Register an op returning a list of contiguous copies of slices along dim."""

    def make_inputs(device, cfg):
        return {"self": make_random_tensor(tuple(cfg["shape"]), cfg["dtype"], device, "normal")}

    def build(cfg):
        shape = tuple(int(d) for d in cfg["shape"])
        dim = int(cfg["dim"])
        dtype = cfg["dtype"]
        spans = spans_fn(cfg)
        descs = []
        out_shapes = []
        for ci, (start, length) in enumerate(spans):
            desc, oshape = _slice_copy_desc(f"chunk{ci}", shape, dim, start, length, dtype, int(cfg.get("threads", THREADS)))
            descs.append(desc)
            out_shapes.append(oshape)

        def run(inputs, cfg_, backend, descs_):
            x = inputs["self"]
            outs = []
            for desc, oshape in zip(descs_, out_shapes):
                out = run_map_desc(name, cfg_, backend, desc, [x], oshape, dtype)
                if squeeze_dim:
                    out = out.squeeze(dim)
                outs.append(out)
            return outs

        return descs, run

    return register_indexing_case(name, config, make_inputs, reference, build, notes=notes)


# split: primary overload aten::split.Tensor(self, SymInt split_size, int dim=0)
# (test: shape [3, 5], dim=1, split_size=2 -> sizes 2, 2, 1). The sizes-list
# overload is also accepted through cfg["split_size"] being a list.
_SPLIT_CFG = {"shape": [3, 5], "dim": 1, "split_size": 2, "dtype": "float32"}


def _spans_from_cfg_split(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    dim = int(cfg["dim"])
    size = shape[dim]
    spec = cfg["split_size"]
    if isinstance(spec, (list, tuple)):
        return _sizes_spans(size, spec)
    return _split_spans(size, int(spec))


def _split_ref(inputs, cfg):
    spec = cfg["split_size"]
    if isinstance(spec, (list, tuple)):
        return aten("split", "sizes", inputs["self"], list(spec), int(cfg["dim"]))
    return aten("split", "Tensor", inputs["self"], int(spec), int(cfg["dim"]))


_slice_list_case(
    "tachyon_split",
    _SPLIT_CFG,
    _split_ref,
    _spans_from_cfg_split,
    notes="primary overload split.Tensor (int split_size); test: shape [3,5], dim=1, split_size=2",
)

# split_with_sizes: aten::split_with_sizes(self, SymInt[] split_sizes, int dim=0)
_SWS_CFG = {"shape": [3, 5], "dim": 1, "split_sizes": [1, 2, 2], "dtype": "float32"}


def _sws_ref(inputs, cfg):
    return aten("split_with_sizes", None, inputs["self"], list(cfg["split_sizes"]), int(cfg["dim"]))


_slice_list_case(
    "tachyon_split_with_sizes",
    _SWS_CFG,
    _sws_ref,
    lambda cfg: _sizes_spans(int(cfg["shape"][int(cfg["dim"])]), cfg["split_sizes"]),
    notes="test: shape [3,5], dim=1, split_sizes=[1,2,2]",
)

_SWS_COPY_CFG = {"shape": [3, 5], "dim": 1, "split_sizes": [1, 2, 2], "dtype": "float32"}


def _sws_copy_ref(inputs, cfg):
    return aten("split_with_sizes_copy", None, inputs["self"], list(cfg["split_sizes"]), int(cfg["dim"]))


_slice_list_case(
    "tachyon_split_with_sizes_copy",
    _SWS_COPY_CFG,
    _sws_copy_ref,
    lambda cfg: _sizes_spans(int(cfg["shape"][int(cfg["dim"])]), cfg["split_sizes"]),
    notes="copy kernels (distinct outputs); test: shape [3,5], dim=1, split_sizes=[1,2,2]",
)

# unsafe_split: primary overload unsafe_split.Tensor(self, split_size, dim=0)
_UNSAFE_SPLIT_CFG = {"shape": [2, 5], "dim": 1, "split_size": 2, "dtype": "float32"}


def _unsafe_split_ref(inputs, cfg):
    return aten("unsafe_split", "Tensor", inputs["self"], int(cfg["split_size"]), int(cfg["dim"]))


_slice_list_case(
    "tachyon_unsafe_split",
    _UNSAFE_SPLIT_CFG,
    _unsafe_split_ref,
    lambda cfg: _split_spans(int(cfg["shape"][int(cfg["dim"])]), cfg["split_size"]),
    notes="test: shape [2,5], dim=1, split_size=2",
)

# unsafe_split_with_sizes
_UNSAFE_SWS_CFG = {"shape": [2, 5], "dim": 1, "split_sizes": [2, 3], "dtype": "float32"}


def _unsafe_sws_ref(inputs, cfg):
    return aten("unsafe_split_with_sizes", None, inputs["self"], list(cfg["split_sizes"]), int(cfg["dim"]))


_slice_list_case(
    "tachyon_unsafe_split_with_sizes",
    _UNSAFE_SWS_CFG,
    _unsafe_sws_ref,
    lambda cfg: _sizes_spans(int(cfg["shape"][int(cfg["dim"])]), cfg["split_sizes"]),
    notes="test: shape [2,5], dim=1, split_sizes=[2,3]",
)

# unsafe_chunk: aten::unsafe_chunk(self, int chunks, int dim=0)
_UNSAFE_CHUNK_CFG = {"shape": [2, 5], "dim": 1, "chunks": 3, "dtype": "float32"}


def _unsafe_chunk_ref(inputs, cfg):
    return aten("unsafe_chunk", None, inputs["self"], int(cfg["chunks"]), int(cfg["dim"]))


_slice_list_case(
    "tachyon_unsafe_chunk",
    _UNSAFE_CHUNK_CFG,
    _unsafe_chunk_ref,
    lambda cfg: _chunk_spans(int(cfg["shape"][int(cfg["dim"])]), cfg["chunks"]),
    notes="test: shape [2,5], dim=1, chunks=3",
)

# tensor_split: primary overload tensor_split.sections(self, SymInt sections, int dim=0)
# (test: shape [2,7], dim=1, sections=3 -> sizes 3,2,2). The indices overload is
# also implemented when cfg["tensor_split_indices"] is present.
_TSPLIT_CFG = {"shape": [2, 7], "dim": 1, "sections": 3, "dtype": "float32"}


def _tensor_split_ref(inputs, cfg):
    if "tensor_split_indices" in cfg:
        return aten("tensor_split", "indices", inputs["self"], list(cfg["tensor_split_indices"]), int(cfg["dim"]))
    return aten("tensor_split", "sections", inputs["self"], int(cfg["sections"]), int(cfg["dim"]))


def _tensor_split_spans(cfg):
    size = int(cfg["shape"][int(cfg["dim"])])
    if "tensor_split_indices" in cfg:
        return _indices_spans(size, cfg["tensor_split_indices"])
    return _sections_spans(size, cfg["sections"])


_slice_list_case(
    "tachyon_tensor_split",
    _TSPLIT_CFG,
    _tensor_split_ref,
    _tensor_split_spans,
    notes="primary overload tensor_split.sections; test: shape [2,7], dim=1, sections=3",
)

# unbind: aten::unbind.int(self, int dim=0) -> Tensor[]
_UNBIND_CFG = {"shape": [3, 4], "dim": 0, "dtype": "float32"}


def _unbind_ref(inputs, cfg):
    return aten("unbind", "int", inputs["self"], int(cfg["dim"]))


_slice_list_case(
    "tachyon_unbind",
    _UNBIND_CFG,
    _unbind_ref,
    lambda cfg: _sizes_spans(int(cfg["shape"][int(cfg["dim"])]), [1] * int(cfg["shape"][int(cfg["dim"])])),
    squeeze_dim=True,
    notes="test: shape [3,4], dim=0 -> 3 tensors of shape [4]",
)

_UNBIND_COPY_CFG = {"shape": [3, 4], "dim": 1, "dtype": "float32"}


def _unbind_copy_ref(inputs, cfg):
    return aten("unbind_copy", "int", inputs["self"], int(cfg["dim"]))


_slice_list_case(
    "tachyon_unbind_copy",
    _UNBIND_COPY_CFG,
    _unbind_copy_ref,
    lambda cfg: _sizes_spans(int(cfg["shape"][int(cfg["dim"])]), [1] * int(cfg["shape"][int(cfg["dim"])])),
    squeeze_dim=True,
    notes="test: shape [3,4], dim=1 -> 4 tensors of shape [3]",
)


# ---------------------------------------------------------------------------
# narrow_copy (single slice copy)
# ---------------------------------------------------------------------------
_NARROW_COPY_CFG = {"shape": [3, 4], "dim": 1, "start": 1, "length": 2, "dtype": "float32"}


def _narrow_copy_ref(inputs, cfg):
    return aten("narrow_copy", None, inputs["self"], int(cfg["dim"]), int(cfg["start"]), int(cfg["length"]))


def _narrow_copy_build(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    dim = int(cfg["dim"])
    dtype = cfg["dtype"]
    desc, oshape = _slice_copy_desc("main", shape, dim, int(cfg["start"]), int(cfg["length"]), dtype, int(cfg.get("threads", THREADS)))

    def run(inputs, cfg_, backend, descs):
        return run_map_desc("narrow_copy", cfg_, backend, descs[0], [inputs["self"]], oshape, dtype)

    return [desc], run


register_indexing_case(
    "tachyon_narrow_copy",
    _NARROW_COPY_CFG,
    lambda device, cfg: {"self": make_random_tensor(tuple(cfg["shape"]), cfg["dtype"], device, "normal")},
    _narrow_copy_ref,
    _narrow_copy_build,
    notes="test: shape [3,4], dim=1, start=1, length=2",
)


# ---------------------------------------------------------------------------
# cat / stack / block_diag (multi-tensor merges; one TileLang kernel per input)
# ---------------------------------------------------------------------------


def _merge_slots(shape, dtype):
    return [Slot(prod(tuple(int(d) for d in shape)), tl_dtype(dtype))]


def _make_multi_tensor_inputs(cfg):
    def make_inputs(device, cfg_):
        return {
            "tensors": [
                make_random_tensor(tuple(s), cfg_["dtype"], device, "normal") for s in cfg_["tensor_shapes"]
            ]
        }

    return make_inputs


# cat: aten::cat(Tensor[] tensors, int dim=0)
_CAT_CFG = {"tensor_shapes": [[2, 3], [2, 1], [2, 2]], "dim": 1, "dtype": "float32"}


def _cat_ref(inputs, cfg):
    return aten("cat", None, list(inputs["tensors"]), int(cfg["dim"]))


def _cat_build(cfg):
    shapes = [tuple(int(d) for d in s) for s in cfg["tensor_shapes"]]
    dim = int(cfg["dim"])
    dtype = cfg["dtype"]
    ndim = len(shapes[0])
    dim = dim % ndim
    out_shape = list(shapes[0])
    out_shape[dim] = sum(s[dim] for s in shapes)
    out_shape = tuple(out_shape)
    outer = prod(shapes[0][:dim])
    inner = prod(shapes[0][dim + 1:])
    D = out_shape[dim]
    descs = []
    offsets = []
    for i, shp in enumerate(shapes):
        d_i = shp[dim]
        off = offsets[-1] + shapes[i - 1][dim] if i > 0 else 0
        offsets.append(off)
        n_i = prod(shp)
        block = d_i * inner
        out_numel = prod(out_shape)

        def make_idx_fn(dim_i=d_i, off_i=off, block_i=block, outer_i=outer, inner_i=inner, D_i=D):
            def index_fn(j):
                return (j // block_i) * (D_i * inner_i) + off_i * inner_i + (j % block_i)

            return index_fn

        desc = store_desc(
            f"src{i}",
            _merge_slots(shp, dtype),
            out_shape,
            dtype,
            n_i,
            make_idx_fn(),
            lambda j, I0, *rest: I0[j],
            int(cfg.get("threads", THREADS)),
        )
        descs.append(desc)

    def run(inputs, cfg_, backend, descs_):
        tensors = inputs["tensors"]
        device = tensors[0].device
        out_flat = torch.empty(prod(out_shape), dtype=torch_of(dtype), device=device)
        from tachyon_ops.common import flatten_tensor

        for desc, t in zip(descs_, tensors):
            buffers = alloc_buffers(desc, device)
            buffers[0] = flatten_tensor(t)
            buffers[8] = out_flat
            exec_desc("cat", cfg_, backend, desc, buffers)
        return out_flat.reshape(out_shape)

    return descs, run


_cat_case = register_indexing_case(
    "tachyon_cat",
    _CAT_CFG,
    _make_multi_tensor_inputs(_CAT_CFG),
    _cat_ref,
    _cat_build,
    notes="test: shapes [[2,3],[2,1],[2,2]], dim=1",
)
from ...common import normalize_backend as _norm_backend
from .tuned_cat import build_tuned_cat_prim as _cat_tuned_prim, run_tuned_cat as _cat_tuned_run
_cat_base_build = _cat_case.build_kernels
_cat_base_impl = _cat_case.impl


def _cat_build_kernels(cfg, backend):
    if _norm_backend(backend) == "cuda":
        prim = _cat_tuned_prim(cfg)
        if prim is not None:
            return [prim]
    return _cat_base_build(cfg, backend)


def _cat_impl(inputs, cfg, backend):
    if _norm_backend(backend) == "cuda":
        out = _cat_tuned_run(inputs, cfg)
        if out is not None:
            return out
    return _cat_base_impl(inputs, cfg, backend)


_cat_case.build_kernels = _cat_build_kernels
_cat_case.impl = _cat_impl

# stack: aten::stack(Tensor[] tensors, int dim=0)
_STACK_CFG = {"tensor_shapes": [[2, 3], [2, 3]], "dim": 1, "dtype": "float32"}


def _stack_ref(inputs, cfg):
    return aten("stack", None, list(inputs["tensors"]), int(cfg["dim"]))


def _stack_select(ins, which, pos, n):
    expr = ins[0][pos]
    for i in range(1, n):
        expr = T.if_then_else(which == i, ins[i][pos], expr)
    return expr


def _stack_build(cfg):
    shapes = [tuple(int(d) for d in s) for s in cfg["tensor_shapes"]]
    dim = int(cfg["dim"])
    dtype = cfg["dtype"]
    N = len(shapes)
    shape = shapes[0]
    ndim = len(shape)
    dim = dim % (ndim + 1)
    out_shape = shape[:dim] + (N,) + shape[dim:]
    inner = prod(shape[dim:])
    outer = prod(shape[:dim])
    total = prod(out_shape)
    thr = int(cfg.get("threads", THREADS))
    if N <= 8 and all(s == shape for s in shapes):
        in_slots = [_merge_slots(shape, dtype)[0] for _ in range(N)]
        slots = make_slots(in_slots, [Slot(total, tl_dtype(dtype))])

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            j = bx * thr + tid
            if j < total:
                outer_i = j // (N * inner)
                rem = j % (N * inner)
                which = rem // inner
                pos = outer_i * inner + rem % inner
                O0[j] = _stack_select((I0, I1, I2, I3, I4, I5, I6, I7), which, pos, N)

        desc = KernelDesc("stack", slots, lambda: body, max(1, (total + thr - 1) // thr), thr)

        def run(inputs, cfg_, backend, descs_):
            from tachyon_ops.common import flatten_tensor

            tensors = inputs["tensors"]
            device = tensors[0].device
            out_flat = torch.empty(total, dtype=torch_of(dtype), device=device)
            buffers = alloc_buffers(descs_[0], device)
            for idx, t in enumerate(tensors):
                buffers[idx] = flatten_tensor(t)
            buffers[8] = out_flat
            exec_desc("stack", cfg_, backend, descs_[0], buffers)
            return out_flat.reshape(out_shape)

        return [desc], run

    descs = []
    for i, shp in enumerate(shapes):
        n_i = prod(shp)

        def make_idx_fn(i_val=i):
            def index_fn(j):
                outer_idx = j // inner
                return outer_idx * (N * inner) + i_val * inner + (j % inner)

            return index_fn

        desc = store_desc(
            f"src{i}",
            _merge_slots(shp, dtype),
            out_shape,
            dtype,
            n_i,
            make_idx_fn(),
            lambda j, I0, *rest: I0[j],
            thr,
        )
        descs.append(desc)

    def run(inputs, cfg_, backend, descs_):
        from tachyon_ops.common import flatten_tensor

        tensors = inputs["tensors"]
        device = tensors[0].device
        out_flat = torch.empty(total, dtype=torch_of(dtype), device=device)
        for desc, t in zip(descs_, tensors):
            buffers = alloc_buffers(desc, device)
            buffers[0] = flatten_tensor(t)
            buffers[8] = out_flat
            exec_desc("stack", cfg_, backend, desc, buffers)
        return out_flat.reshape(out_shape)

    return descs, run


register_indexing_case(
    "tachyon_stack",
    _STACK_CFG,
    _make_multi_tensor_inputs(_STACK_CFG),
    _stack_ref,
    _stack_build,
    notes="test: shapes [[2,3],[2,3]], dim=1",
)

# block_diag: aten::block_diag(Tensor[] tensors)
# 1-D inputs are treated as 1 x N blocks (torch semantics); 2-D inputs as R x C.
_BLOCK_DIAG_CFG = {"tensor_shapes": [[2, 2], [1, 2], [2]], "dtype": "float32"}


def _block_diag_ref(inputs, cfg):
    return aten("block_diag", None, list(inputs["tensors"]))


def _block_diag_build(cfg):
    raw_shapes = [tuple(int(d) for d in s) for s in cfg["tensor_shapes"]]
    dtype = cfg["dtype"]
    norm = []
    for s in raw_shapes:
        if len(s) == 1:
            norm.append((1, s[0]))
        elif len(s) == 2:
            norm.append((s[0], s[1]))
        else:
            raise ValueError(f"block_diag supports 1-D/2-D tensors, got {s}")
    out_rows = sum(r for r, _ in norm)
    out_cols = sum(c for _, c in norm)
    out_shape = (out_rows, out_cols)
    out_numel = out_rows * out_cols
    # Fill kernel: zero-initialize the whole output on device.
    fill_desc = map_desc(
        "fill",
        [],
        out_shape,
        dtype,
        lambda j, *rest: 0.0,
        int(cfg.get("threads", THREADS)),
    )
    descs = [fill_desc]
    r0 = 0
    c0 = 0
    for i, (rows_i, cols_i) in enumerate(norm):
        n_i = rows_i * cols_i
        r0_i, c0_i, cols_i_ = r0, c0, cols_i

        def make_idx_fn(r0_v=r0_i, c0_v=c0_i, cols_v=cols_i_, oc=out_cols):
            def index_fn(j):
                return (r0_v + j // cols_v) * oc + (c0_v + j % cols_v)

            return index_fn

        in_shape = (rows_i, cols_i)
        desc = store_desc(
            f"blk{i}",
            _merge_slots(in_shape, dtype),
            out_shape,
            dtype,
            n_i,
            make_idx_fn(),
            lambda j, I0, *rest: I0[j],
            int(cfg.get("threads", THREADS)),
        )
        descs.append(desc)
        r0 += rows_i
        c0 += cols_i

    def run(inputs, cfg_, backend, descs_):
        from tachyon_ops.common import flatten_tensor

        tensors = inputs["tensors"]
        device = tensors[0].device
        out_flat = torch.empty(out_numel, dtype=torch_of(dtype), device=device)
        buffers = alloc_buffers(descs_[0], device)
        buffers[8] = out_flat
        exec_desc("block_diag", cfg_, backend, descs_[0], buffers)
        for desc, t in zip(descs_[1:], tensors):
            t_flat = flatten_tensor(t)
            buffers = alloc_buffers(desc, device)
            buffers[0] = t_flat
            buffers[8] = out_flat
            exec_desc("block_diag", cfg_, backend, desc, buffers)
        return out_flat.reshape(out_shape)

    return descs, run


register_indexing_case(
    "tachyon_block_diag",
    _BLOCK_DIAG_CFG,
    _make_multi_tensor_inputs(_BLOCK_DIAG_CFG),
    _block_diag_ref,
    _block_diag_build,
    notes="test: shapes [[2,2],[1,2],[2]] (1-D treated as 1xN block like torch)",
)


# ---------------------------------------------------------------------------
# Reorder / repeat / gather maps
# ---------------------------------------------------------------------------


def _make_self_inputs(dtype_key="dtype"):
    def make_inputs(device, cfg):
        return {"self": make_random_tensor(tuple(cfg["shape"]), cfg.get(dtype_key, "float32"), device, "normal")}

    return make_inputs


def _in_slot_of(shape, dtype):
    return [Slot(prod(tuple(int(d) for d in shape)), tl_dtype(dtype))]


# flip: aten::flip(Tensor self, int[] dims)
_FLIP_CFG = {"shape": [2, 3, 4], "dims": [0, 2], "dtype": "float32"}


def _flip_ref(inputs, cfg):
    return aten("flip", None, inputs["self"], [int(d) for d in cfg["dims"]])


def _flip_expr(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    flip_dims = {int(d) % ndim for d in cfg["dims"]}

    def expr_fn(j, I0, *rest):
        coords = []
        for d in range(ndim):
            c = coord(j, shape, d)
            if d in flip_dims:
                c = (shape[d] - 1) - c
            coords.append(c)
        return I0[flat_offset(coords, shape)]

    return expr_fn


simple_map_case(
    "tachyon_flip",
    _FLIP_CFG,
    _make_self_inputs(),
    _flip_ref,
    ["self"],
    lambda cfg: _in_slot_of(cfg["shape"], cfg["dtype"]),
    lambda cfg: tuple(cfg["shape"]),
    "float32",
    _flip_expr,
    notes="test: shape [2,3,4], dims=[0,2]",
)

# roll: aten::roll(Tensor self, SymInt[] shifts, int[] dims=[])
_ROLL_CFG = {"shape": [3, 4], "shifts": [1, -1], "dims": [0, 1], "dtype": "float32"}


def _roll_ref(inputs, cfg):
    return aten("roll", None, inputs["self"], [int(s) for s in cfg["shifts"]], [int(d) for d in cfg["dims"]])


def _roll_expr(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    numel = prod(shape)
    dims = [int(d) for d in cfg["dims"]]
    shifts = [int(s) for s in cfg["shifts"]]
    if not dims:
        shift = sum(shifts) % numel

        def expr_fn(j, I0, *rest):
            raw = j - shift
            idx = T.if_then_else(raw < 0, raw + numel, raw)
            return I0[idx]

        return expr_fn
    eff = {}
    for d, s in zip(dims, shifts):
        dn = d % ndim
        eff[dn] = eff.get(dn, 0) + s
    eff = {d: s % shape[d] for d, s in eff.items()}

    def expr_fn(j, I0, *rest):
        coords = []
        for d in range(ndim):
            c = coord(j, shape, d)
            s = eff.get(d, 0)
            if s != 0:
                raw = c - s
                c = T.if_then_else(raw < 0, raw + shape[d], raw)
            coords.append(c)
        return I0[flat_offset(coords, shape)]

    return expr_fn


simple_map_case(
    "tachyon_roll",
    _ROLL_CFG,
    _make_self_inputs(),
    _roll_ref,
    ["self"],
    lambda cfg: _in_slot_of(cfg["shape"], cfg["dtype"]),
    lambda cfg: tuple(cfg["shape"]),
    "float32",
    _roll_expr,
    notes="test: shape [3,4], shifts=[1,-1], dims=[0,1]",
)

# rot90: aten::rot90(Tensor self, int k=1, int[] dims=[0, 1])
_ROT90_CFG = {"shape": [2, 3, 4], "k": 1, "dims": [1, 2], "dtype": "float32"}


def _rot90_ref(inputs, cfg):
    return aten("rot90", None, inputs["self"], int(cfg["k"]), [int(d) for d in cfg["dims"]])


def _rot90_out_shape(cfg):
    shape = [int(d) for d in cfg["shape"]]
    ndim = len(shape)
    a = int(cfg["dims"][0]) % ndim
    b = int(cfg["dims"][1]) % ndim
    if int(cfg["k"]) % 4 in (1, 3):
        shape[a], shape[b] = shape[b], shape[a]
    return tuple(shape)


def _rot90_expr(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    out_shape = _rot90_out_shape(cfg)
    a = int(cfg["dims"][0]) % ndim
    b = int(cfg["dims"][1]) % ndim
    k = int(cfg["k"]) % 4

    def expr_fn(j, I0, *rest):
        oc = [coord(j, out_shape, d) for d in range(ndim)]
        ic = list(oc)
        if k == 1:
            # out[a] in [0, size_b), out[b] in [0, size_a)
            ic[a] = oc[b]
            ic[b] = (shape[b] - 1) - oc[a]
        elif k == 2:
            ic[a] = (shape[a] - 1) - oc[a]
            ic[b] = (shape[b] - 1) - oc[b]
        elif k == 3:
            ic[a] = (shape[a] - 1) - oc[b]
            ic[b] = oc[a]
        return I0[flat_offset(ic, shape)]

    return expr_fn


simple_map_case(
    "tachyon_rot90",
    _ROT90_CFG,
    _make_self_inputs(),
    _rot90_ref,
    ["self"],
    lambda cfg: _in_slot_of(cfg["shape"], cfg["dtype"]),
    _rot90_out_shape,
    "float32",
    _rot90_expr,
    notes="test: shape [2,3,4], k=1, dims=[1,2]",
)

# repeat: aten::repeat(Tensor self, SymInt[] repeats)
_REPEAT_CFG = {"shape": [2, 3], "repeats": [2, 1, 2], "dtype": "float32"}


def _repeat_ref(inputs, cfg):
    return aten("repeat", None, inputs["self"], [int(r) for r in cfg["repeats"]])


def _repeat_out_shape(cfg):
    shape = [int(d) for d in cfg["shape"]]
    repeats = [int(r) for r in cfg["repeats"]]
    pad = len(repeats) - len(shape)
    padded = [1] * pad + shape
    return tuple(padded[d] * repeats[d] for d in range(len(repeats)))


def _repeat_expr(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    repeats = [int(r) for r in cfg["repeats"]]
    out_shape = _repeat_out_shape(cfg)
    pad = len(repeats) - len(shape)
    in_st = strides_of(shape)

    def expr_fn(j, I0, *rest):
        off = 0
        for d in range(len(shape)):
            oc = coord(j, out_shape, d + pad)
            ic = oc % shape[d]
            off = off + ic * in_st[d]
        return I0[off]

    return expr_fn


simple_map_case(
    "tachyon_repeat",
    _REPEAT_CFG,
    _make_self_inputs(),
    _repeat_ref,
    ["self"],
    lambda cfg: _in_slot_of(cfg["shape"], cfg["dtype"]),
    _repeat_out_shape,
    "float32",
    _repeat_expr,
    notes="test: shape [2,3], repeats=[2,1,2] (leading pad dimension exercised)",
)

# take: aten::take(Tensor self, Tensor index) -> Tensor with index.shape
_TAKE_CFG = {"shape": [3, 3], "index_shape": [2, 2], "index_values": [0, 4, 8, 2], "dtype": "float32"}


def _take_inputs(device, cfg):
    return {
        "self": make_random_tensor(tuple(cfg["shape"]), cfg["dtype"], device, "normal"),
        "index": torch.tensor(cfg["index_values"], dtype=torch.int64, device=device).reshape(tuple(cfg["index_shape"])),
    }


def _take_ref(inputs, cfg):
    return aten("take", None, inputs["self"], inputs["index"])


def _take_expr(cfg):
    def expr_fn(j, I0, I1, *rest):
        return I0[I1[j]]

    return expr_fn


simple_map_case(
    "tachyon_take",
    _TAKE_CFG,
    _take_inputs,
    _take_ref,
    ["self", "index"],
    lambda cfg: _in_slot_of(cfg["shape"], cfg["dtype"]) + [Slot(prod(cfg["index_shape"]), "int64")],
    lambda cfg: tuple(cfg["index_shape"]),
    "float32",
    _take_expr,
    notes="test: shape [3,3], index shape [2,2] values [0,4,8,2] -> output shape [2,2]",
)

# gather: aten::gather(Tensor self, int dim, Tensor index, *, bool sparse_grad=False)
_GATHER_CFG = {
    "shape": [3, 4],
    "dim": 1,
    "index_shape": [3, 2],
    "index_values": [0, 1, 2, 3, 1, 0],
    "dtype": "float32",
}


def _gather_inputs(device, cfg):
    return {
        "self": make_random_tensor(tuple(cfg["shape"]), cfg["dtype"], device, "normal"),
        "index": torch.tensor(cfg["index_values"], dtype=torch.int64, device=device).reshape(tuple(cfg["index_shape"])),
    }


def _gather_ref(inputs, cfg):
    return aten("gather", None, inputs["self"], int(cfg["dim"]), inputs["index"])


def _gather_expr(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    dim = int(cfg["dim"]) % len(shape)
    idx_shape = tuple(int(d) for d in cfg["index_shape"])
    in_st = strides_of(shape)

    def expr_fn(j, I0, I1, *rest):
        off = I1[j] * in_st[dim]
        for d in range(len(idx_shape)):
            if d != dim:
                off = off + coord(j, idx_shape, d) * in_st[d]
        return I0[off]

    return expr_fn


simple_map_case(
    "tachyon_gather",
    _GATHER_CFG,
    _gather_inputs,
    _gather_ref,
    ["self", "index"],
    lambda cfg: _in_slot_of(cfg["shape"], cfg["dtype"]) + [Slot(prod(cfg["index_shape"]), "int64")],
    lambda cfg: tuple(cfg["index_shape"]),
    "float32",
    _gather_expr,
    notes="test: shape [3,4], dim=1, index shape [3,2] values [[0,1],[2,3],[1,0]]",
)

# index_select: aten::index_select(Tensor self, int dim, Tensor index)
_INDEX_SELECT_CFG = {"shape": [3, 3], "dim": 1, "index": [2, 0, 2], "dtype": "float32"}


def _index_select_inputs(device, cfg):
    return {
        "self": make_random_tensor(tuple(cfg["shape"]), cfg["dtype"], device, "normal"),
        "index": torch.tensor(cfg["index"], dtype=torch.int64, device=device),
    }


def _index_select_ref(inputs, cfg):
    return aten("index_select", None, inputs["self"], int(cfg["dim"]), inputs["index"])


def _index_select_out_shape(cfg):
    shape = [int(d) for d in cfg["shape"]]
    shape[int(cfg["dim"])] = len(cfg["index"])
    return tuple(shape)


def _index_select_expr(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    dim = int(cfg["dim"]) % len(shape)
    out_shape = _index_select_out_shape(cfg)
    in_st = strides_of(shape)

    def expr_fn(j, I0, I1, *rest):
        off = 0
        for d in range(len(shape)):
            if d == dim:
                off = off + I1[coord(j, out_shape, d)] * in_st[d]
            else:
                off = off + coord(j, out_shape, d) * in_st[d]
        return I0[off]

    return expr_fn


simple_map_case(
    "tachyon_index_select",
    _INDEX_SELECT_CFG,
    _index_select_inputs,
    _index_select_ref,
    ["self", "index"],
    lambda cfg: _in_slot_of(cfg["shape"], cfg["dtype"]) + [Slot(len(cfg["index"]), "int64")],
    _index_select_out_shape,
    "float32",
    _index_select_expr,
    notes="test: shape [3,3], dim=1, index=[2,0,2] (duplicate index is deterministic)",
)


# ---------------------------------------------------------------------------
# repeat_interleave (primary: aten::repeat_interleave.Tensor(repeats, *, output_size=None))
# ---------------------------------------------------------------------------


def _prefix_sum_desc(tag, n, in_dtype="int64", out_dtype="int64", threads=THREADS):
    """O0[j] = sum_{k<=j} I0[k] (scan-based, small n)."""
    n = int(n)
    thr = int(threads)
    slots = make_slots([Slot(n, tl_dtype(in_dtype))], [Slot(n, tl_dtype(out_dtype))])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            acc = T.alloc_var("int64")
            acc = 0
            for k in T.serial(n):
                if k <= j:
                    acc = acc + I0[k]
            O0[j] = acc

    return KernelDesc(tag, slots, lambda: body, max(1, (n + thr - 1) // thr), thr)


def _repeat_interleave_tensor_desc(tag, B, total, threads=THREADS):
    """r-th output = first b with cum[b] > r (scan descending over b)."""
    B = int(B)
    total = int(total)
    thr = int(threads)
    from tachyon_ops.flat import make_slots as _mk

    slots = _mk([Slot(B, "int64")], [Slot(max(1, total), "int64")])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        r = bx * thr + tid
        if r < total:
            found = T.alloc_var("int64")
            found = 0
            for k in T.serial(B):
                b = B - 1 - k
                if I0[b] > r:
                    found = T.Cast("int64", b)
            O0[r] = found

    return KernelDesc(tag, slots, lambda: body, max(1, (total + thr - 1) // thr), thr)


# Primary overload: repeats-only (e.g. repeats=[2,0,3,1] -> [0,0,2,2,2,3]).
_REPEAT_INTERLEAVE_CFG = {
    "overload": "Tensor",
    "repeats": [2, 0, 3, 1],
    "repeats_dtype": "int64",
    "dtype": "int64",
}


def _repeat_interleave_inputs(device, cfg):
    ov = cfg.get("overload", "Tensor")
    if ov == "self_int":
        return {"self": make_random_tensor(tuple(cfg["shape"]), cfg["dtype"], device, "normal")}
    if ov == "self_Tensor":
        return {
            "self": make_random_tensor(tuple(cfg["shape"]), cfg["dtype"], device, "normal"),
            "repeats": torch.tensor(cfg["repeats"], dtype=torch.int64, device=device),
        }
    return {
        "repeats": torch.tensor(cfg["repeats"], dtype=torch.int64, device=device).to(torch_of(cfg.get("repeats_dtype", "int64")))
    }


def _repeat_interleave_ref(inputs, cfg):
    ov = cfg.get("overload", "Tensor")
    if ov == "self_int":
        return aten("repeat_interleave", "self_int", inputs["self"], int(cfg["repeats"]), cfg.get("dim", None))
    if ov == "self_Tensor":
        return aten("repeat_interleave", "self_Tensor", inputs["self"], inputs["repeats"], cfg.get("dim", None))
    return aten("repeat_interleave", "Tensor", inputs["repeats"])


def _repeat_interleave_build(cfg):
    ov = cfg.get("overload", "Tensor")
    thr = int(cfg.get("threads", THREADS))
    if ov == "Tensor":
        reps = [int(r) for r in cfg["repeats"]]
        B = len(reps)
        rdtype = cfg.get("repeats_dtype", "int64")
        desc_prefix = _prefix_sum_desc("prefix", B, rdtype, "int64", thr)

        def run(inputs, cfg_, backend, descs_):
            reps_t = inputs["repeats"]
            device = reps_t.device
            buffers = alloc_buffers(descs_[0], device)
            buffers[0] = reps_t.reshape(-1).to(torch.int64).contiguous()
            exec_desc("repeat_interleave", cfg_, backend, descs_[0], buffers)
            cum = buffers[8]
            total = int(cum[B - 1].item())
            if total <= 0:
                return torch.empty((0,), dtype=torch_of(cfg_["dtype"]), device=device)
            desc_map = _repeat_interleave_tensor_desc("map", B, total, thr)
            cfg2 = dict(cfg_)
            cfg2["_out_total"] = total
            b2 = alloc_buffers(desc_map, device)
            b2[0] = cum
            exec_desc("repeat_interleave", cfg2, backend, desc_map, b2)
            return b2[8].to(torch_of(cfg_["dtype"]))

        # The output length is dynamic; for lowering we include the map kernel
        # for the config's total (sum of repeats), which matches the runtime
        # total when inputs equal the config.
        total_static = max(1, sum(reps))
        descs = [desc_prefix, _repeat_interleave_tensor_desc("map", B, total_static, thr)]
        return descs, run

    if ov == "self_int":
        shape = tuple(int(d) for d in cfg["shape"])
        repeats = int(cfg["repeats"])
        dtype = cfg["dtype"]
        dim = cfg.get("dim", None)
        if dim is None:
            out_shape = (prod(shape) * repeats,)
            in_slots = [Slot(prod(shape), tl_dtype(dtype))]

            def expr_fn(j, I0, *rest):
                return I0[j // repeats]

            desc = map_desc("main", in_slots, out_shape, dtype, expr_fn, thr)
        else:
            dim = int(dim) % len(shape)
            out_shape = list(shape)
            out_shape[dim] = shape[dim] * repeats
            out_shape = tuple(out_shape)
            in_slots = [Slot(prod(shape), tl_dtype(dtype))]
            in_st = strides_of(shape)

            def expr_fn(j, I0, *rest):
                off = 0
                for d in range(len(shape)):
                    c = coord(j, out_shape, d)
                    if d == dim:
                        c = c // repeats
                    off = off + c * in_st[d]
                return I0[off]

            desc = map_desc("main", in_slots, out_shape, dtype, expr_fn, thr)

        def run(inputs, cfg_, backend, descs_):
            return run_map_desc("repeat_interleave", cfg_, backend, descs_[0], [inputs["self"]], out_shape, dtype)

        return [desc], run

    # self_Tensor overload: output repeats each input slice along dim per repeats[b].
    shape = tuple(int(d) for d in cfg["shape"])
    dtype = cfg["dtype"]
    reps = [int(r) for r in cfg["repeats"]]
    B = len(reps)
    dim = cfg.get("dim", None)
    flat_in = dim is None
    if flat_in:
        in_len = prod(shape)
        total = sum(reps)
        out_shape = (total,)
    else:
        dim = int(dim) % len(shape)
        in_len = shape[dim]
        total = sum(reps)
        out_shape = list(shape)
        out_shape[dim] = total
        out_shape = tuple(out_shape)
    desc_prefix = _prefix_sum_desc("prefix", B, "int64", "int64", thr)
    n_out = prod(out_shape)
    slots = make_slots([Slot(prod(shape), tl_dtype(dtype)), Slot(B, "int64")], [Slot(max(1, n_out), tl_dtype(dtype))])
    if flat_in:
        in_st = None
    else:
        in_st = strides_of(shape)
    in_stride_dim = in_st[dim] if not flat_in else 1

    def r_fn(j):
        return j if flat_in else coord(j, out_shape, dim)

    def base_fn(j):
        if flat_in:
            return 0
        off = 0
        for d in range(len(shape)):
            if d != dim:
                off = off + coord(j, out_shape, d) * in_st[d]
        return off

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n_out:
            r = r_fn(j)
            base = base_fn(j)
            bsel = T.alloc_var("int32")
            bsel = 0
            for k in T.serial(B):
                b = B - 1 - k
                if I1[b] > r:
                    bsel = b
            O0[j] = I0[base + bsel * in_stride_dim]

    desc_map = KernelDesc("main", slots, lambda: body, max(1, (n_out + thr - 1) // thr), thr)

    def run(inputs, cfg_, backend, descs_):
        x = inputs["self"]
        reps_t = inputs["repeats"]
        device = x.device
        buffers = alloc_buffers(descs_[0], device)
        buffers[0] = reps_t.reshape(-1).to(torch.int64).contiguous()
        exec_desc("repeat_interleave", cfg_, backend, descs_[0], buffers)
        cum = buffers[8]
        b2 = alloc_buffers(descs_[1], device)
        b2[0] = x.reshape(-1).contiguous()
        b2[1] = cum
        exec_desc("repeat_interleave", cfg_, backend, descs_[1], b2)
        return unflatten_tensor(b2[8], out_shape, dtype)

    return [desc_prefix, desc_map], run


register_indexing_case(
    "tachyon_repeat_interleave",
    _REPEAT_INTERLEAVE_CFG,
    _repeat_interleave_inputs,
    _repeat_interleave_ref,
    _repeat_interleave_build,
    notes="primary overload repeat_interleave.Tensor (repeats-only); test repeats=[2,0,3,1] -> [0,0,2,2,2,3]; self_int/self_Tensor overloads also implemented",
)