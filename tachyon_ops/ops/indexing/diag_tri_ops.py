"""Diagonal, triangular and select/slice backward+scatter operators."""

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
    simple_inplace_map_case,
    simple_map_case,
    store_desc,
    strides_of,
    tl_dtype,
    torch_of,
)


def _self_inputs(device, cfg):
    return {"self": make_random_tensor(tuple(cfg["shape"]), cfg.get("dtype", "float32"), device, "normal")}


def _in_slots(shape, dtype):
    return [Slot(prod(tuple(int(d) for d in shape)), tl_dtype(dtype))]


# ---------------------------------------------------------------------------
# diag (2-D -> 1-D extraction and 1-D -> 2-D embedding)
# ---------------------------------------------------------------------------
# Primary overload: aten::diag(Tensor self, int diagonal=0) -> Tensor.
# Registered test case: shape [3, 4], diagonal=1 (2-D -> 1-D: [1, 5, 9] for
# arange input); the 1-D -> 2-D matrix construction path is also implemented.
_DIAG_CFG = {"shape": [3, 4], "diagonal": 1, "dtype": "float32"}


def _diag_ref(inputs, cfg):
    return aten("diag", None, inputs["self"], int(cfg["diagonal"]))


def _diag_2d_geometry(shape, diagonal):
    rows, cols = int(shape[0]), int(shape[1])
    d = int(diagonal)
    if d >= 0:
        r0, c0 = 0, d
        length = max(0, min(rows, cols - d))
    else:
        r0, c0 = -d, 0
        length = max(0, min(rows + d, cols))
    return r0, c0, length


def _diag_expr(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    d = int(cfg["diagonal"])
    if len(shape) == 2:
        r0, c0, length = _diag_2d_geometry(shape, d)
        rows, cols = shape

        def expr_fn(j, I0, *rest):
            return I0[(r0 + j) * cols + (c0 + j)]

        return expr_fn
    # 1-D input -> (N + |d|) x (N + |d|) matrix
    n = shape[0]
    m = n + abs(d)

    def expr_fn(j, I0, *rest):
        r = coord(j, (m, m), 0)
        c = coord(j, (m, m), 1)
        k = r if d >= 0 else c
        kc = k
        cond = T.And(c - r == d, T.And(k >= 0, k < n))
        return T.if_then_else(cond, I0[kc], 0.0)

    return expr_fn


def _diag_out_shape(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    d = int(cfg["diagonal"])
    if len(shape) == 2:
        _, _, length = _diag_2d_geometry(shape, d)
        return (length,)
    m = shape[0] + abs(d)
    return (m, m)


simple_map_case(
    "tachyon_diag",
    _DIAG_CFG,
    _self_inputs,
    _diag_ref,
    ["self"],
    lambda cfg: _in_slots(cfg["shape"], cfg["dtype"]),
    _diag_out_shape,
    "float32",
    _diag_expr,
    notes="test: shape [3,4], diagonal=1 (2-D extraction); 1-D embedding also implemented",
)


# ---------------------------------------------------------------------------
# diag_embed
# ---------------------------------------------------------------------------
# Primary overload: aten::diag_embed(Tensor self, int offset=0, int dim1=-2,
# int dim2=-1).  Test: shape [2, 3], offset=1, dim1=-2, dim2=-1 -> out [2, 4, 4].
_DIAG_EMBED_CFG = {"shape": [2, 3], "offset": 1, "dim1": -2, "dim2": -1, "dtype": "float32"}


def _diag_embed_ref(inputs, cfg):
    return aten("diag_embed", None, inputs["self"], int(cfg["offset"]), int(cfg["dim1"]), int(cfg["dim2"]))


def _diag_embed_geometry(cfg):
    in_shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(in_shape)
    n = in_shape[-1]
    d = int(cfg["offset"])
    out_ndim = ndim + 1
    d1 = int(cfg["dim1"]) % out_ndim
    d2 = int(cfg["dim2"]) % out_ndim
    if d1 == d2:
        raise ValueError("diag_embed dim1 and dim2 must differ")
    m = n + abs(d)
    rest_dims = [x for x in range(out_ndim) if x not in (d1, d2)]
    out_shape = [0] * out_ndim
    for pos, x in enumerate(rest_dims):
        out_shape[x] = in_shape[pos]
    out_shape[d1] = m
    out_shape[d2] = m
    return in_shape, d, d1, d2, n, rest_dims, tuple(out_shape)


def _diag_embed_out_shape(cfg):
    return _diag_embed_geometry(cfg)[-1]


def _diag_embed_expr(cfg):
    in_shape, d, d1, d2, n, rest_dims, out_shape = _diag_embed_geometry(cfg)
    in_st = strides_of(in_shape)
    prefix_len = len(rest_dims)

    def expr_fn(j, I0, *rest):
        c1 = coord(j, out_shape, d1)
        c2 = coord(j, out_shape, d2)
        k = c1 if d >= 0 else c2
        kc = k
        off_c = kc * in_st[-1]
        for pos in range(prefix_len):
            off_c = off_c + coord(j, out_shape, rest_dims[pos]) * in_st[pos]
        cond = T.And(c2 - c1 == d, T.And(k >= 0, k < n))
        return T.if_then_else(cond, I0[off_c], 0.0)

    return expr_fn


simple_map_case(
    "tachyon_diag_embed",
    _DIAG_EMBED_CFG,
    _self_inputs,
    _diag_embed_ref,
    ["self"],
    lambda cfg: _in_slots(cfg["shape"], cfg["dtype"]),
    _diag_embed_out_shape,
    "float32",
    _diag_embed_expr,
    notes="test: shape [2,3], offset=1, dim1=-2, dim2=-1",
)


# ---------------------------------------------------------------------------
# diagonal_backward / diagonal_copy / diagonal_scatter
# ---------------------------------------------------------------------------
def _diag_geometry(input_sizes, dim1, dim2, offset):
    input_sizes = tuple(int(d) for d in input_sizes)
    ndim = len(input_sizes)
    d1 = int(dim1) % ndim
    d2 = int(dim2) % ndim
    d = int(offset)
    s1, s2 = input_sizes[d1], input_sizes[d2]
    if d >= 0:
        r0, c0 = 0, d
        length = max(0, min(s1, s2 - d))
    else:
        r0, c0 = -d, 0
        length = max(0, min(s1 + d, s2))
    rem_dims = [x for x in range(ndim) if x not in (d1, d2)]
    prefix_shape = tuple(input_sizes[x] for x in rem_dims)
    out_shape = prefix_shape + (length,)
    return d1, d2, d, r0, c0, length, rem_dims, prefix_shape, out_shape


# diagonal_backward: aten::diagonal_backward(grad_output, SymInt[] input_sizes,
# int offset, int dim1, int dim2).  Test: input_sizes [2,3,4], offset=-1,
# dim1=1, dim2=2, grad_output shape [2,2].
_DIAGONAL_BACKWARD_CFG = {
    "grad_shape": [2, 2],
    "input_sizes": [2, 3, 4],
    "offset": -1,
    "dim1": 1,
    "dim2": 2,
    "dtype": "float32",
}


def _diagonal_backward_inputs(device, cfg):
    return {"grad_output": make_random_tensor(tuple(cfg["grad_shape"]), cfg["dtype"], device, "normal")}


def _diagonal_backward_ref(inputs, cfg):
    return aten(
        "diagonal_backward", None, inputs["grad_output"], [int(d) for d in cfg["input_sizes"]],
        int(cfg["offset"]), int(cfg["dim1"]), int(cfg["dim2"]),
    )


def _diagonal_backward_build(cfg):
    input_sizes = tuple(int(d) for d in cfg["input_sizes"])
    d1, d2, d, r0, c0, length, rem_dims, prefix_shape, out_shape = _diag_geometry(
        input_sizes, cfg["dim1"], cfg["dim2"], cfg["offset"]
    )
    dtype = cfg["dtype"]
    in_st = strides_of(input_sizes)
    pst = strides_of(prefix_shape)

    def expr_fn(j, I0, *rest):
        c1 = coord(j, input_sizes, d1)
        c2 = coord(j, input_sizes, d2)
        k_raw = c1 - r0
        k = T.if_then_else(k_raw < 0, 0, T.if_then_else(k_raw >= length, length - 1, k_raw))
        pflat = 0
        for pos, x in enumerate(rem_dims):
            pflat = pflat + coord(j, input_sizes, x) * pst[pos]
        grad_off = pflat * length + k
        cond = T.And(c2 - c1 == d, T.And(k_raw >= 0, k_raw < length))
        return T.if_then_else(cond, I0[grad_off], 0.0)

    desc = map_desc("main", [Slot(prod(prefix_shape) * length, tl_dtype(dtype))], input_sizes, dtype, expr_fn, int(cfg.get("threads", THREADS)))

    def run(inputs, cfg_, backend, descs):
        return run_map_desc("diagonal_backward", cfg_, backend, descs[0], [inputs["grad_output"]], input_sizes, dtype)

    return [desc], run


register_indexing_case(
    "tachyon_diagonal_backward",
    _DIAGONAL_BACKWARD_CFG,
    _diagonal_backward_inputs,
    _diagonal_backward_ref,
    _diagonal_backward_build,
    notes="test: input_sizes [2,3,4], offset=-1, dim1=1, dim2=2, grad shape [2,2]",
)

# diagonal_copy: aten::diagonal_copy(Tensor self, int offset=0, int dim1=0, int dim2=1)
_DIAGONAL_COPY_CFG = {"shape": [2, 3, 4], "offset": -1, "dim1": 1, "dim2": 2, "dtype": "float32"}


def _diagonal_copy_ref(inputs, cfg):
    return aten("diagonal_copy", None, inputs["self"], int(cfg["offset"]), int(cfg["dim1"]), int(cfg["dim2"]))


def _diagonal_copy_geometry(cfg):
    return _diag_geometry(tuple(cfg["shape"]), cfg["dim1"], cfg["dim2"], cfg["offset"])


def _diagonal_copy_out_shape(cfg):
    return _diagonal_copy_geometry(cfg)[-1]


def _diagonal_copy_expr(cfg):
    input_sizes = tuple(int(d) for d in cfg["shape"])
    d1, d2, d, r0, c0, length, rem_dims, prefix_shape, out_shape = _diagonal_copy_geometry(cfg)
    in_st = strides_of(input_sizes)

    def expr_fn(j, I0, *rest):
        k = coord(j, out_shape, len(out_shape) - 1)
        ic = [0] * len(input_sizes)
        ic[d1] = r0 + k
        ic[d2] = c0 + k
        for pos, x in enumerate(rem_dims):
            ic[x] = coord(j, out_shape, pos)
        return I0[flat_offset(ic, input_sizes)]

    return expr_fn


simple_map_case(
    "tachyon_diagonal_copy",
    _DIAGONAL_COPY_CFG,
    _self_inputs,
    _diagonal_copy_ref,
    ["self"],
    lambda cfg: _in_slots(cfg["shape"], cfg["dtype"]),
    _diagonal_copy_out_shape,
    "float32",
    _diagonal_copy_expr,
    notes="test: shape [2,3,4], offset=-1, dim1=1, dim2=2 -> out [2,2]",
)

# diagonal_scatter: aten::diagonal_scatter(self, src, offset=0, dim1=0, dim2=1)
_DIAGONAL_SCATTER_CFG = {
    "shape": [3, 4],
    "src_shape": [3],
    "offset": 1,
    "dim1": 0,
    "dim2": 1,
    "dtype": "float32",
}


def _diagonal_scatter_inputs(device, cfg):
    return {
        "self": make_random_tensor(tuple(cfg["shape"]), cfg["dtype"], device, "normal"),
        "src": make_random_tensor(tuple(cfg["src_shape"]), cfg["dtype"], device, "normal"),
    }


def _diagonal_scatter_ref(inputs, cfg):
    return aten(
        "diagonal_scatter", None, inputs["self"], inputs["src"],
        int(cfg["offset"]), int(cfg["dim1"]), int(cfg["dim2"]),
    )


def _diagonal_scatter_build(cfg):
    input_sizes = tuple(int(d) for d in cfg["shape"])
    d1, d2, d, r0, c0, length, rem_dims, prefix_shape, _ = _diag_geometry(
        input_sizes, cfg["dim1"], cfg["dim2"], cfg["offset"]
    )
    dtype = cfg["dtype"]
    pst = strides_of(prefix_shape)
    n = prod(input_sizes)

    def expr_fn(j, I0, I1, *rest):
        c1 = coord(j, input_sizes, d1)
        c2 = coord(j, input_sizes, d2)
        k_raw = c1 - r0
        k = T.if_then_else(k_raw < 0, 0, T.if_then_else(k_raw >= length, length - 1, k_raw))
        pflat = 0
        for pos, x in enumerate(rem_dims):
            pflat = pflat + coord(j, input_sizes, x) * pst[pos]
        src_off = pflat * length + k
        cond = T.And(c2 - c1 == d, T.And(k_raw >= 0, k_raw < length))
        return T.if_then_else(cond, I1[src_off], I0[j])

    in_slots = [Slot(n, tl_dtype(dtype)), Slot(prod(prefix_shape) * length, tl_dtype(dtype))]
    desc = map_desc("main", in_slots, input_sizes, dtype, expr_fn, int(cfg.get("threads", THREADS)))

    def run(inputs, cfg_, backend, descs):
        return run_map_desc("diagonal_scatter", cfg_, backend, descs[0], [inputs["self"], inputs["src"]], input_sizes, dtype)

    return [desc], run


register_indexing_case(
    "tachyon_diagonal_scatter",
    _DIAGONAL_SCATTER_CFG,
    _diagonal_scatter_inputs,
    _diagonal_scatter_ref,
    _diagonal_scatter_build,
    notes="test: shape [3,4], src [3], offset=1, dim1=0, dim2=1",
)


# ---------------------------------------------------------------------------
# select_backward / select_scatter / slice_backward / slice_scatter
# ---------------------------------------------------------------------------
# select_backward: aten::select_backward(grad_output, SymInt[] input_sizes,
# int dim, SymInt index).  Test: input_sizes [3,4], dim=1, index=2, grad [3].
_SELECT_BACKWARD_CFG = {"grad_shape": [3], "input_sizes": [3, 4], "dim": 1, "index": 2, "dtype": "float32"}


def _select_backward_inputs(device, cfg):
    return {"grad_output": make_random_tensor(tuple(cfg["grad_shape"]), cfg["dtype"], device, "normal")}


def _select_backward_ref(inputs, cfg):
    return aten(
        "select_backward", None, inputs["grad_output"], [int(d) for d in cfg["input_sizes"]],
        int(cfg["dim"]), int(cfg["index"]),
    )


def _select_backward_build(cfg):
    input_sizes = tuple(int(d) for d in cfg["input_sizes"])
    ndim = len(input_sizes)
    dim = int(cfg["dim"]) % ndim
    index = int(cfg["index"])
    if index < 0:
        index += input_sizes[dim]
    dtype = cfg["dtype"]
    rem_dims = [x for x in range(ndim) if x != dim]
    grad_shape = tuple(input_sizes[x] for x in rem_dims)
    gst = strides_of(grad_shape)

    def expr_fn(j, I0, *rest):
        c = coord(j, input_sizes, dim)
        goff = 0
        for pos, x in enumerate(rem_dims):
            goff = goff + coord(j, input_sizes, x) * gst[pos]
        return T.if_then_else(c == index, I0[goff], 0.0)

    desc = map_desc("main", [Slot(prod(grad_shape), tl_dtype(dtype))], input_sizes, dtype, expr_fn, int(cfg.get("threads", THREADS)))

    def run(inputs, cfg_, backend, descs):
        return run_map_desc("select_backward", cfg_, backend, descs[0], [inputs["grad_output"]], input_sizes, dtype)

    return [desc], run


register_indexing_case(
    "tachyon_select_backward",
    _SELECT_BACKWARD_CFG,
    _select_backward_inputs,
    _select_backward_ref,
    _select_backward_build,
    notes="test: input_sizes [3,4], dim=1, index=2, grad shape [3]",
)

# select_scatter: aten::select_scatter(Tensor self, Tensor src, int dim, SymInt index)
_SELECT_SCATTER_CFG = {"shape": [3, 4], "src_shape": [3], "dim": 1, "index": 2, "dtype": "float32"}


def _select_scatter_inputs(device, cfg):
    return {
        "self": make_random_tensor(tuple(cfg["shape"]), cfg["dtype"], device, "normal"),
        "src": make_random_tensor(tuple(cfg["src_shape"]), cfg["dtype"], device, "normal"),
    }


def _select_scatter_ref(inputs, cfg):
    return aten("select_scatter", None, inputs["self"], inputs["src"], int(cfg["dim"]), int(cfg["index"]))


def _select_scatter_build(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    dim = int(cfg["dim"]) % ndim
    index = int(cfg["index"])
    if index < 0:
        index += shape[dim]
    src_shape = tuple(cfg["src_shape"])
    dtype = cfg["dtype"]
    rem_dims = [x for x in range(ndim) if x != dim]
    sst = strides_of(src_shape)
    in_st = strides_of(shape)

    def expr_fn(j, I0, I1, *rest):
        c = coord(j, shape, dim)
        soff = 0
        for pos, x in enumerate(rem_dims):
            soff = soff + coord(j, shape, x) * sst[pos]
        return T.if_then_else(c == index, I1[soff], I0[j])

    in_slots = [Slot(prod(shape), tl_dtype(dtype)), Slot(prod(src_shape), tl_dtype(dtype))]
    desc = map_desc("main", in_slots, shape, dtype, expr_fn, int(cfg.get("threads", THREADS)))

    def run(inputs, cfg_, backend, descs):
        return run_map_desc("select_scatter", cfg_, backend, descs[0], [inputs["self"], inputs["src"]], shape, dtype)

    return [desc], run


register_indexing_case(
    "tachyon_select_scatter",
    _SELECT_SCATTER_CFG,
    _select_scatter_inputs,
    _select_scatter_ref,
    _select_scatter_build,
    notes="test: shape [3,4], src [3], dim=1, index=2",
)


def _slice_bounds(dim_size, start, end, step):
    start = 0 if start is None else int(start)
    end = dim_size if end is None else int(end)
    step = 1 if step is None else int(step)
    if start < 0:
        start += dim_size
    if end < 0:
        end += dim_size
    start = max(0, min(dim_size, start))
    end = max(0, min(dim_size, end))
    if step <= 0:
        raise ValueError("slice step must be positive in this test suite")
    length = 0 if end <= start else (end - start + step - 1) // step
    return start, end, step, length


# slice_backward: aten::slice_backward(grad_output, SymInt[] input_sizes, int dim,
# SymInt start, SymInt end, SymInt step).  Test: input_sizes [3,4], dim=1,
# start=1, end=4, step=2, grad shape [3,2].
_SLICE_BACKWARD_CFG = {
    "grad_shape": [3, 2],
    "input_sizes": [3, 4],
    "dim": 1,
    "start": 1,
    "end": 4,
    "step": 2,
    "dtype": "float32",
}


def _slice_backward_inputs(device, cfg):
    return {"grad_output": make_random_tensor(tuple(cfg["grad_shape"]), cfg["dtype"], device, "normal")}


def _slice_backward_ref(inputs, cfg):
    return aten(
        "slice_backward", None, inputs["grad_output"], [int(d) for d in cfg["input_sizes"]],
        int(cfg["dim"]), int(cfg["start"]), int(cfg["end"]), int(cfg["step"]),
    )


def _slice_backward_build(cfg):
    input_sizes = tuple(int(d) for d in cfg["input_sizes"])
    ndim = len(input_sizes)
    dim = int(cfg["dim"]) % ndim
    start, end, step, length = _slice_bounds(input_sizes[dim], cfg["start"], cfg["end"], cfg["step"])
    dtype = cfg["dtype"]
    thr = int(cfg.get("threads", THREADS))
    grad_shape = list(input_sizes)
    grad_shape[dim] = length
    grad_shape = tuple(grad_shape)
    # Kernel 1: zero-fill the input-shaped output; kernel 2: scatter grad_output
    # into the selected slice positions (no conditional index arithmetic).
    fill = map_desc("fill", [], input_sizes, dtype, lambda j, *rest: 0.0, thr)

    def scatter_index(j):
        coords = [0] * ndim
        for x in range(ndim):
            if x == dim:
                coords[x] = start + coord(j, grad_shape, x) * step
            else:
                coords[x] = coord(j, grad_shape, x)
        return flat_offset(coords, input_sizes)

    scatter = store_desc(
        "scatter",
        [Slot(prod(grad_shape), tl_dtype(dtype))],
        input_sizes,
        dtype,
        prod(grad_shape),
        scatter_index,
        lambda j, I0, *rest: I0[j],
        thr,
    )
    descs = [fill, scatter]

    def run(inputs, cfg_, backend, descs_):
        grad = inputs["grad_output"]
        device = grad.device
        out_flat = torch.empty(prod(input_sizes), dtype=torch_of(dtype), device=device)
        b0 = alloc_buffers(descs_[0], device)
        b0[8] = out_flat
        exec_desc("slice_backward", cfg_, backend, descs_[0], b0)
        b1 = alloc_buffers(descs_[1], device)
        b1[0] = grad.reshape(-1).contiguous()
        b1[8] = out_flat
        exec_desc("slice_backward", cfg_, backend, descs_[1], b1)
        return out_flat.reshape(input_sizes)

    return descs, run

register_indexing_case(
    "tachyon_slice_backward",
    _SLICE_BACKWARD_CFG,
    _slice_backward_inputs,
    _slice_backward_ref,
    _slice_backward_build,
    notes="test: input_sizes [3,4], dim=1, start=1, end=4, step=2, grad shape [3,2]",
)

# slice_scatter: aten::slice_scatter(self, src, dim=0, start=None, end=None, step=1)
_SLICE_SCATTER_CFG = {
    "shape": [3, 4],
    "src_shape": [3, 2],
    "dim": 1,
    "start": 1,
    "end": 4,
    "step": 2,
    "dtype": "float32",
}


def _slice_scatter_inputs(device, cfg):
    return {
        "self": make_random_tensor(tuple(cfg["shape"]), cfg["dtype"], device, "normal"),
        "src": make_random_tensor(tuple(cfg["src_shape"]), cfg["dtype"], device, "normal"),
    }


def _slice_scatter_ref(inputs, cfg):
    return aten(
        "slice_scatter", None, inputs["self"], inputs["src"], int(cfg["dim"]),
        int(cfg["start"]), int(cfg["end"]), int(cfg["step"]),
    )


def _slice_scatter_build(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    dim = int(cfg["dim"]) % ndim
    start, end, step, length = _slice_bounds(shape[dim], cfg["start"], cfg["end"], cfg["step"])
    src_shape = tuple(int(d) for d in cfg["src_shape"])
    dtype = cfg["dtype"]
    thr = int(cfg.get("threads", THREADS))
    # Kernel 1: copy self; kernel 2: scatter src elements into slice positions.
    copy = map_desc("copy", [Slot(prod(shape), tl_dtype(dtype))], shape, dtype, lambda j, I0, *rest: I0[j], thr)

    def scatter_index(j):
        coords = [0] * ndim
        for x in range(ndim):
            if x == dim:
                coords[x] = start + coord(j, src_shape, x) * step
            else:
                coords[x] = coord(j, src_shape, x)
        return flat_offset(coords, shape)

    scatter = store_desc(
        "scatter",
        [Slot(prod(src_shape), tl_dtype(dtype))],
        shape,
        dtype,
        prod(src_shape),
        scatter_index,
        lambda j, I0, *rest: I0[j],
        thr,
    )
    descs = [copy, scatter]

    def run(inputs, cfg_, backend, descs_):
        self_t = inputs["self"]
        src_t = inputs["src"]
        device = self_t.device
        out_flat = torch.empty(prod(shape), dtype=torch_of(dtype), device=device)
        b0 = alloc_buffers(descs_[0], device)
        b0[0] = self_t.reshape(-1).contiguous()
        b0[8] = out_flat
        exec_desc("slice_scatter", cfg_, backend, descs_[0], b0)
        b1 = alloc_buffers(descs_[1], device)
        b1[0] = src_t.reshape(-1).contiguous()
        b1[8] = out_flat
        exec_desc("slice_scatter", cfg_, backend, descs_[1], b1)
        return out_flat.reshape(shape)

    return descs, run

register_indexing_case(
    "tachyon_slice_scatter",
    _SLICE_SCATTER_CFG,
    _slice_scatter_inputs,
    _slice_scatter_ref,
    _slice_scatter_build,
    notes="test: shape [3,4], src [3,2], dim=1, start=1, end=4, step=2",
)


# ---------------------------------------------------------------------------
# tril / triu (+ in-place)
# ---------------------------------------------------------------------------
def _tri_expr(cfg, upper):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    diag = int(cfg.get("diagonal", 0))

    def expr_fn(j, I0, *rest):
        r = coord(j, shape, ndim - 2)
        c = coord(j, shape, ndim - 1)
        cond = (c - r >= diag) if upper else (c - r <= diag)
        return T.if_then_else(cond, I0[j], 0.0)

    return expr_fn


def _tri_self_inputs(device, cfg):
    return {"self": make_random_tensor(tuple(cfg["shape"]), cfg["dtype"], device, "normal")}


# tril: aten::tril(Tensor self, SymInt diagonal=0)
_TRIL_CFG = {"shape": [3, 4], "diagonal": 1, "dtype": "float32"}


def _tril_ref(inputs, cfg):
    return aten("tril", None, inputs["self"], int(cfg["diagonal"]))


simple_map_case(
    "tachyon_tril",
    _TRIL_CFG,
    _tri_self_inputs,
    _tril_ref,
    ["self"],
    lambda cfg: _in_slots(cfg["shape"], cfg["dtype"]),
    lambda cfg: tuple(cfg["shape"]),
    "float32",
    lambda cfg: _tri_expr(cfg, False),
    notes="test: shape [3,4], diagonal=1",
)

# tril_: in-place, test shape [3,3], diagonal=1
_TRIL_INPLACE_CFG = {"shape": [3, 3], "diagonal": 1, "dtype": "float32"}


def _tril_inplace_ref(inputs, cfg):
    return aten("tril_", None, inputs["self"], int(cfg["diagonal"]))


simple_inplace_map_case(
    "tachyon_tril_",
    _TRIL_INPLACE_CFG,
    _tri_self_inputs,
    _tril_inplace_ref,
    ["self"],
    lambda cfg: _in_slots(cfg["shape"], cfg["dtype"]),
    lambda cfg: prod(cfg["shape"]),
    lambda cfg: _tri_expr(cfg, False),
    notes="in-place; test: shape [3,3], diagonal=1",
)

# triu: aten::triu(Tensor self, SymInt diagonal=0)
_TRIU_CFG = {"shape": [3, 4], "diagonal": -1, "dtype": "float32"}


def _triu_ref(inputs, cfg):
    return aten("triu", None, inputs["self"], int(cfg["diagonal"]))


simple_map_case(
    "tachyon_triu",
    _TRIU_CFG,
    _tri_self_inputs,
    _triu_ref,
    ["self"],
    lambda cfg: _in_slots(cfg["shape"], cfg["dtype"]),
    lambda cfg: tuple(cfg["shape"]),
    "float32",
    lambda cfg: _tri_expr(cfg, True),
    notes="test: shape [3,4], diagonal=-1",
)

# triu_: in-place, test shape [3,3], diagonal=-1
_TRIU_INPLACE_CFG = {"shape": [3, 3], "diagonal": -1, "dtype": "float32"}


def _triu_inplace_ref(inputs, cfg):
    return aten("triu_", None, inputs["self"], int(cfg["diagonal"]))


simple_inplace_map_case(
    "tachyon_triu_",
    _TRIU_INPLACE_CFG,
    _tri_self_inputs,
    _triu_inplace_ref,
    ["self"],
    lambda cfg: _in_slots(cfg["shape"], cfg["dtype"]),
    lambda cfg: prod(cfg["shape"]),
    lambda cfg: _tri_expr(cfg, True),
    notes="in-place; test: shape [3,3], diagonal=-1",
)


# ---------------------------------------------------------------------------
# tril_indices / triu_indices
# ---------------------------------------------------------------------------
def _tri_indices_pairs(row, col, offset, upper):
    pairs = []
    for i in range(int(row)):
        for j in range(int(col)):
            cond = (j - i >= int(offset)) if upper else (j - i <= int(offset))
            if cond:
                pairs.append((i, j))
    return pairs


def _tri_indices_out_shape(cfg):
    pairs = _tri_indices_pairs(cfg["row"], cfg["col"], cfg["offset"], cfg.get("upper", False))
    return (2, len(pairs))


def _tril_indices_ref(inputs, cfg):
    return aten("tril_indices", None, int(cfg["row"]), int(cfg["col"]), int(cfg["offset"]))


def _triu_indices_ref(inputs, cfg):
    return aten("triu_indices", None, int(cfg["row"]), int(cfg["col"]), int(cfg["offset"]))


def _tri_indices_case(name, config, reference, upper, notes):
    row = int(config["row"])
    col = int(config["col"])
    offset = int(config["offset"])
    dtype = config.get("dtype", "int64")
    cast = tl_dtype(dtype)
    pairs = _tri_indices_pairs(row, col, offset, upper)
    n = len(pairs)
    total = row * col
    thr = int(config.get("threads", THREADS))
    slots = make_slots([], [Slot(max(1, 2 * n), cast)])
    cond_fn = (lambda i, j: j - i >= offset) if upper else (lambda i, j: j - i <= offset)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        k = bx * thr + tid
        if k < n:
            seen = T.alloc_var("int32")
            seen = 0
            for p in T.serial(total):
                i = p // col
                j = p % col
                if cond_fn(i, j):
                    if seen == k:
                        O0[k] = T.Cast(cast, i)
                        O0[n + k] = T.Cast(cast, j)
                    seen = seen + 1

    desc = KernelDesc("main", slots, lambda: body, max(1, (n + thr - 1) // thr), thr)

    def make_inputs(device, cfg):
        return {"_device": device}

    def build(cfg):
        def run(inputs, cfg_, backend, descs):
            from tachyon_ops.flat import alloc_slot_tensor

            device = inputs["_device"]
            buffers = [alloc_slot_tensor(s, device) for s in descs[0].slots]
            exec_desc(name, cfg_, backend, descs[0], buffers)
            return buffers[8].reshape((2, n))

        return [desc], run

    return register_indexing_case(name, config, make_inputs, reference, build, notes=notes)


_TRIL_INDICES_CFG = {"row": 3, "col": 4, "offset": 1, "dtype": "int64"}
_TRIU_INDICES_CFG = {"row": 3, "col": 4, "offset": -1, "dtype": "int64"}

_tri_indices_case(
    "tachyon_tril_indices",
    _TRIL_INDICES_CFG,
    _tril_indices_ref,
    False,
    "test: row=3, col=4, offset=1 -> (2, 9) int64 coordinates",
)
_tri_indices_case(
    "tachyon_triu_indices",
    _TRIU_INDICES_CFG,
    _triu_indices_ref,
    True,
    "test: row=3, col=4, offset=-1 -> (2, 11) int64 coordinates",
)