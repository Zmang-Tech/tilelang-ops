"""Masked fill/scatter/select and nonzero operators."""

from __future__ import annotations

import torch
import tilelang.language as T

from tachyon_ops.common import broadcast_input_layout, flatten_tensor
from tachyon_ops.flat import Slot, make_slots

from ._common import (
    THREADS,
    KernelDesc,
    alloc_buffers,
    aten,
    broadcast_offset,
    coord,
    exec_desc,
    make_random_tensor,
    prod,
    register_indexing_case,
    strides_of,
    tl_dtype,
    torch_of,
)


def _py_flat(x):
    if isinstance(x, (list, tuple)):
        out = []
        for v in x:
            out.extend(_py_flat(v))
        return out
    return [x]


def _py_broadcast_offset(j, in_shape, out_shape):
    in_shape = tuple(int(d) for d in in_shape)
    out_shape = tuple(int(d) for d in out_shape)
    if in_shape == out_shape:
        return int(j)
    padded, bstrides = broadcast_input_layout(in_shape, out_shape)
    out_st = strides_of(out_shape)
    off = 0
    for d in range(len(out_shape)):
        if int(padded[d]) != 1 and int(bstrides[d]) != 0:
            off += ((int(j) // int(out_st[d])) % int(out_shape[d])) * int(bstrides[d])
    return off


def _static_mask_count(shape, mask_shape, mask_values):
    flat = [bool(v) for v in _py_flat(mask_values)]
    n = prod(tuple(int(d) for d in shape))
    cnt = 0
    for j in range(n):
        if flat[_py_broadcast_offset(j, mask_shape, shape)]:
            cnt += 1
    return cnt


def _mask_tensor(device, cfg):
    return torch.tensor(cfg["mask_values"], dtype=torch.bool, device=device).reshape(tuple(cfg["mask_shape"]))


def _mask_off_fn(shape, mask_shape):
    shape = tuple(int(d) for d in shape)
    mask_shape = tuple(int(d) for d in mask_shape)
    if len(mask_shape) > len(shape):
        raise ValueError("mask with more dims than self is not supported in test suite")

    def off(idx):
        return broadcast_offset(idx, mask_shape, shape)

    return off


def _grid(n, thr):
    return max(1, (int(n) + int(thr) - 1) // int(thr))


_VALUE_TENSOR_CACHE = {}


def _value_tensor(inputs, cfg):
    v = inputs.get("value", cfg.get("value", 0.0))
    device = inputs["self"].device
    if isinstance(v, torch.Tensor):
        return v.reshape(-1)[:1].contiguous()
    # Cache the 1-element value tensor: creating it with torch.tensor(...) inside
    # every call performs a host-to-device copy, which CUDA graph capture rejects.
    key = (str(device), cfg["dtype"], float(v))
    t = _VALUE_TENSOR_CACHE.get(key)
    if t is None:
        t = torch.tensor([float(v)], dtype=torch_of(cfg["dtype"]), device=device)
        _VALUE_TENSOR_CACHE[key] = t
    return t


# ---------------------------------------------------------------------------
# masked_fill / masked_fill_
# ---------------------------------------------------------------------------
# Primary overload: masked_fill.Scalar(Tensor self, Tensor mask, Scalar value).
# Registered test: shape [2, 3], mask shape [2, 1] (broadcast), value=-1.0.
_MASKED_FILL_CFG = {
    "shape": [2, 3],
    "mask_shape": [2, 1],
    "mask_values": [[True], [False]],
    "value": -1.0,
    "dtype": "float32",
}


def _masked_fill_inputs(device, cfg):
    return {
        "self": make_random_tensor(tuple(cfg["shape"]), cfg["dtype"], device, "normal"),
        "mask": _mask_tensor(device, cfg),
        "value": float(cfg["value"]),
    }


def _masked_fill_ref(inputs, cfg):
    return aten("masked_fill", "Scalar", inputs["self"], inputs["mask"], float(inputs["value"]))


def _masked_fill_desc(tag, cfg, inplace=False):
    shape = tuple(int(d) for d in cfg["shape"])
    mask_shape = tuple(int(d) for d in cfg["mask_shape"])
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    n = prod(shape)
    thr = int(cfg.get("threads", THREADS))
    mask_off = _mask_off_fn(shape, mask_shape)
    in_slots = [Slot(n, dst), Slot(prod(mask_shape), "bool"), Slot(1, dst)]
    out_slots = [] if inplace else [Slot(n, dst)]
    slots = make_slots(in_slots, out_slots)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            if I1[mask_off(j)]:
                if inplace:
                    I0[j] = I2[0]
                else:
                    O0[j] = I2[0]
            else:
                if not inplace:
                    O0[j] = I0[j]

    return KernelDesc(tag, slots, lambda: body, _grid(n, thr), thr)


def _masked_fill_build(cfg):
    shape = tuple(int(d) for d in cfg["shape"])

    def run(inputs, cfg_, backend, descs):
        buffers = alloc_buffers(descs[0], inputs["self"].device)
        buffers[0] = flatten_tensor(inputs["self"])
        buffers[1] = flatten_tensor(inputs["mask"])
        buffers[2] = _value_tensor(inputs, cfg_)
        exec_desc("masked_fill", cfg_, backend, descs[0], buffers)
        return buffers[8].reshape(shape)

    return [_masked_fill_desc("main", cfg, inplace=False)], run


register_indexing_case(
    "tachyon_masked_fill",
    _MASKED_FILL_CFG,
    _masked_fill_inputs,
    _masked_fill_ref,
    _masked_fill_build,
    notes="primary overload masked_fill.Scalar; test: shape [2,3], mask [2,1] broadcast, value=-1.0",
)

_MASKED_FILL_INPLACE_CFG = {
    "shape": [2, 3],
    "mask_shape": [2, 1],
    "mask_values": [[True], [False]],
    "value": 4.5,
    "dtype": "float32",
}


def _masked_fill_inplace_ref(inputs, cfg):
    return aten("masked_fill_", "Scalar", inputs["self"], inputs["mask"], float(inputs["value"]))


def _masked_fill_inplace_run(inputs, cfg_, backend, descs):
    self_t = inputs["self"]
    buffers = alloc_buffers(descs[0], self_t.device)
    buffers[0] = flatten_tensor(self_t)
    buffers[1] = flatten_tensor(inputs["mask"])
    buffers[2] = _value_tensor(inputs, cfg_)
    exec_desc("masked_fill_", cfg_, backend, descs[0], buffers)
    if not self_t.is_contiguous():
        self_t.copy_(buffers[0].reshape(self_t.shape))
    return self_t


register_indexing_case(
    "tachyon_masked_fill_",
    _MASKED_FILL_INPLACE_CFG,
    _masked_fill_inputs,
    _masked_fill_inplace_ref,
    lambda cfg: ([_masked_fill_desc("main", cfg, inplace=True)], _masked_fill_inplace_run),
    inplace=True,
    notes="in-place; primary overload masked_fill_.Scalar; test: shape [2,3], mask [2,1] broadcast, value=4.5",
)


# ---------------------------------------------------------------------------
# masked_scatter / masked_scatter_
# ---------------------------------------------------------------------------
# masked_scatter(self, mask, source): fills self positions where the broadcast
# mask is true with source elements taken in row-major order.  Test: shape
# [2,3], mask [2,1] broadcast (3 true positions), source shape [4] (extra ignored).
_MASKED_SCATTER_CFG = {
    "shape": [2, 3],
    "mask_shape": [2, 1],
    "mask_values": [[True], [False]],
    "source_shape": [4],
    "dtype": "float32",
}


def _masked_scatter_inputs(device, cfg):
    return {
        "self": make_random_tensor(tuple(cfg["shape"]), cfg["dtype"], device, "normal"),
        "mask": _mask_tensor(device, cfg),
        "source": make_random_tensor(tuple(cfg["source_shape"]), cfg["dtype"], device, "normal"),
    }


def _masked_scatter_ref(inputs, cfg):
    return aten("masked_scatter", None, inputs["self"], inputs["mask"], inputs["source"])


def _masked_scatter_desc(tag, cfg, inplace=False):
    shape = tuple(int(d) for d in cfg["shape"])
    mask_shape = tuple(int(d) for d in cfg["mask_shape"])
    src_shape = tuple(int(d) for d in cfg["source_shape"])
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    n = prod(shape)
    thr = int(cfg.get("threads", THREADS))
    mask_off = _mask_off_fn(shape, mask_shape)
    in_slots = [Slot(n, dst), Slot(prod(mask_shape), "bool"), Slot(prod(src_shape), dst)]
    out_slots = [] if inplace else [Slot(n, dst)]
    slots = make_slots(in_slots, out_slots)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            if I1[mask_off(j)]:
                cnt = T.alloc_var("int32")
                cnt = 0
                for p in T.serial(n):
                    if p < j and I1[mask_off(p)]:
                        cnt = cnt + 1
                if inplace:
                    I0[j] = I2[cnt]
                else:
                    O0[j] = I2[cnt]
            else:
                if not inplace:
                    O0[j] = I0[j]

    return KernelDesc(tag, slots, lambda: body, _grid(n, thr), thr)


def _masked_scatter_build(cfg):
    shape = tuple(int(d) for d in cfg["shape"])

    def run(inputs, cfg_, backend, descs):
        buffers = alloc_buffers(descs[0], inputs["self"].device)
        buffers[0] = flatten_tensor(inputs["self"])
        buffers[1] = flatten_tensor(inputs["mask"])
        buffers[2] = flatten_tensor(inputs["source"])
        exec_desc("masked_scatter", cfg_, backend, descs[0], buffers)
        return buffers[8].reshape(shape)

    return [_masked_scatter_desc("main", cfg, inplace=False)], run


register_indexing_case(
    "tachyon_masked_scatter",
    _MASKED_SCATTER_CFG,
    _masked_scatter_inputs,
    _masked_scatter_ref,
    _masked_scatter_build,
    notes="test: shape [2,3], mask [2,1] broadcast, source [4] (extra source ignored)",
)

_MASKED_SCATTER_INPLACE_CFG = {
    "shape": [2, 3],
    "mask_shape": [2, 1],
    "mask_values": [[True], [False]],
    "source_shape": [3],
    "dtype": "float32",
}


def _masked_scatter_inplace_ref(inputs, cfg):
    return aten("masked_scatter_", None, inputs["self"], inputs["mask"], inputs["source"])


def _masked_scatter_inplace_run(inputs, cfg_, backend, descs):
    self_t = inputs["self"]
    buffers = alloc_buffers(descs[0], self_t.device)
    buffers[0] = flatten_tensor(self_t)
    buffers[1] = flatten_tensor(inputs["mask"])
    buffers[2] = flatten_tensor(inputs["source"])
    exec_desc("masked_scatter_", cfg_, backend, descs[0], buffers)
    if not self_t.is_contiguous():
        self_t.copy_(buffers[0].reshape(self_t.shape))
    return self_t


register_indexing_case(
    "tachyon_masked_scatter_",
    _MASKED_SCATTER_INPLACE_CFG,
    _masked_scatter_inputs,
    _masked_scatter_inplace_ref,
    lambda cfg: ([_masked_scatter_desc("main", cfg, inplace=True)], _masked_scatter_inplace_run),
    inplace=True,
    notes="in-place; test: shape [2,3], mask [2,1] broadcast, source [3]",
)


# ---------------------------------------------------------------------------
# masked_scatter_backward
# ---------------------------------------------------------------------------
# masked_scatter_backward(grad_output, mask, sizes): output has shape `sizes`;
# the k-th true mask position gets grad_output at that position (row-major),
# remaining positions are zero.  PyTorch requires prod(sizes) >= true count.
# Test: grad_output [2,3], mask [2,1] broadcast (3 true), sizes [5].
_MSB_CFG = {
    "grad_shape": [2, 3],
    "mask_shape": [2, 1],
    "mask_values": [[True], [False]],
    "sizes": [5],
    "dtype": "float32",
}


def _msb_inputs(device, cfg):
    return {
        "grad_output": make_random_tensor(tuple(cfg["grad_shape"]), cfg["dtype"], device, "normal"),
        "mask": _mask_tensor(device, cfg),
    }


def _msb_ref(inputs, cfg):
    return aten("masked_scatter_backward", None, inputs["grad_output"], inputs["mask"], [int(s) for s in cfg["sizes"]])


def _msb_build(cfg):
    grad_shape = tuple(int(d) for d in cfg["grad_shape"])
    mask_shape = tuple(int(d) for d in cfg["mask_shape"])
    out_shape = tuple(int(d) for d in cfg["sizes"])
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    n_grad = prod(grad_shape)
    n_out = prod(out_shape)
    thr = int(cfg.get("threads", THREADS))
    mask_off = _mask_off_fn(grad_shape, mask_shape)
    slots = make_slots(
        [Slot(n_grad, dst), Slot(prod(mask_shape), "bool")],
        [Slot(max(1, n_out), dst)],
    )

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        k = bx * thr + tid
        if k < n_out:
            cnt = T.alloc_var("int32")
            cnt = 0
            val = T.alloc_var(dst)
            val = 0.0
            for j in T.serial(n_grad):
                if I1[mask_off(j)]:
                    if cnt == k:
                        val = I0[j]
                    cnt = cnt + 1
            O0[k] = val

    desc = KernelDesc("main", slots, lambda: body, _grid(n_out, thr), thr)

    def run(inputs, cfg_, backend, descs):
        buffers = alloc_buffers(descs[0], inputs["grad_output"].device)
        buffers[0] = flatten_tensor(inputs["grad_output"])
        buffers[1] = flatten_tensor(inputs["mask"])
        exec_desc("masked_scatter_backward", cfg_, backend, descs[0], buffers)
        return buffers[8].reshape(out_shape)

    return [desc], run


register_indexing_case(
    "tachyon_masked_scatter_backward",
    _MSB_CFG,
    _msb_inputs,
    _msb_ref,
    _msb_build,
    notes="test: grad_output [2,3], mask [2,1] broadcast (3 true), sizes [5] -> zeros padded",
)


# ---------------------------------------------------------------------------
# masked_select
# ---------------------------------------------------------------------------
# masked_select(self, mask): 1-D tensor of self elements where broadcast mask is
# true, in row-major order.  Test: shape [2,3], mask [2,1] broadcast -> 3 values.
_MASKED_SELECT_CFG = {
    "shape": [2, 3],
    "mask_shape": [2, 1],
    "mask_values": [[True], [False]],
    "dtype": "float32",
}


def _masked_select_inputs(device, cfg):
    return {
        "self": make_random_tensor(tuple(cfg["shape"]), cfg["dtype"], device, "normal"),
        "mask": _mask_tensor(device, cfg),
    }


def _masked_select_ref(inputs, cfg):
    return aten("masked_select", None, inputs["self"], inputs["mask"])


def _masked_select_build(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    mask_shape = tuple(int(d) for d in cfg["mask_shape"])
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    n = prod(shape)
    thr = int(cfg.get("threads", THREADS))
    mask_off = _mask_off_fn(shape, mask_shape)
    static_total = _static_mask_count(shape, mask_shape, cfg["mask_values"])
    # Kernel 1: inclusive prefix count of true mask positions.
    cum_slots = make_slots([Slot(prod(mask_shape), "bool")], [Slot(max(1, n), "int32")])

    @T.macro
    def cum_body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            cnt = T.alloc_var("int32")
            cnt = 0
            for p in T.serial(n):
                if p <= j and I0[mask_off(p)]:
                    cnt = cnt + 1
            O0[j] = cnt

    cum_desc = KernelDesc("cum", cum_slots, lambda: cum_body, _grid(n, thr), thr)

    def make_scatter_desc(total):
        slots = make_slots(
            [Slot(n, dst), Slot(prod(mask_shape), "bool"), Slot(n, "int32")],
            [Slot(max(1, total), dst)],
        )

        @T.macro
        def scatter_body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            j = bx * thr + tid
            if j < n:
                if I1[mask_off(j)]:
                    O0[I2[j] - 1] = I0[j]

        return KernelDesc("scatter", slots, lambda: scatter_body, _grid(n, thr), thr)

    descs = [cum_desc, make_scatter_desc(max(1, static_total))]

    def run(inputs, cfg_, backend, descs_):
        self_t = inputs["self"]
        mask_t = inputs["mask"]
        device = self_t.device
        b1 = alloc_buffers(descs_[0], device)
        b1[0] = flatten_tensor(mask_t)
        exec_desc("masked_select", cfg_, backend, descs_[0], b1)
        cum = b1[8]
        total = int(cum[n - 1].item()) if n > 0 else 0
        if total <= 0:
            return torch.empty((0,), dtype=torch_of(dtype), device=device)
        desc_sc = make_scatter_desc(total)
        cfg2 = dict(cfg_)
        cfg2["_out_total"] = total
        b2 = alloc_buffers(desc_sc, device)
        b2[0] = flatten_tensor(self_t)
        b2[1] = flatten_tensor(mask_t)
        b2[2] = cum
        exec_desc("masked_select", cfg2, backend, desc_sc, b2)
        return b2[8].reshape((total,))

    return descs, run


register_indexing_case(
    "tachyon_masked_select",
    _MASKED_SELECT_CFG,
    _masked_select_inputs,
    _masked_select_ref,
    _masked_select_build,
    notes="test: shape [2,3], mask [2,1] broadcast -> dynamic output length 3",
)


# ---------------------------------------------------------------------------
# nonzero / nonzero_numpy / nonzero_static
# ---------------------------------------------------------------------------
# nonzero: aten::nonzero(Tensor self) -> Tensor  (out shape [N, ndim], int64).
# Test: shape [2, 3] with values [[0,2,0],[3,0,4]] -> 3 nonzeros.
_NONZERO_CFG = {
    "shape": [2, 3],
    "values": [0.0, 2.0, 0.0, 3.0, 0.0, 4.0],
    "dtype": "float32",
}


def _nonzero_inputs(device, cfg):
    return {
        "self": torch.tensor(cfg["values"], dtype=torch_of(cfg["dtype"]), device=device).reshape(tuple(cfg["shape"]))
    }


def _nonzero_ref(inputs, cfg):
    return aten("nonzero", None, inputs["self"])


def _nonzero_numpy_ref(inputs, cfg):
    return aten("nonzero_numpy", None, inputs["self"])


def _nonzero_build(cfg, return_numpy=False):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    n = prod(shape)
    thr = int(cfg.get("threads", THREADS))
    static_total = sum(1 for v in cfg["values"] if float(v) != 0.0)
    cum_slots = make_slots([Slot(n, dst)], [Slot(max(1, n), "int32")])

    @T.macro
    def cum_body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < n:
            cnt = T.alloc_var("int32")
            cnt = 0
            for p in T.serial(n):
                if p <= j and I0[p] != 0.0:
                    cnt = cnt + 1
            O0[j] = cnt

    cum_desc = KernelDesc("cum", cum_slots, lambda: cum_body, _grid(n, thr), thr)

    def make_dim_desc(d, total):
        slots = make_slots(
            [Slot(n, dst), Slot(n, "int32")],
            [Slot(max(1, ndim * total), "int64")],
        )

        @T.macro
        def dim_body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            j = bx * thr + tid
            if j < n:
                if I0[j] != 0.0:
                    r = I1[j] - 1
                    O0[d * total + r] = T.Cast("int64", coord(j, shape, d))

        return KernelDesc(f"dim{d}", slots, lambda: dim_body, _grid(n, thr), thr)

    descs = [cum_desc] + [make_dim_desc(d, static_total) for d in range(ndim)]

    def run(inputs, cfg_, backend, descs_):
        self_t = inputs["self"]
        device = self_t.device
        b1 = alloc_buffers(descs_[0], device)
        b1[0] = flatten_tensor(self_t)
        exec_desc("nonzero_numpy" if return_numpy else "nonzero", cfg_, backend, descs_[0], b1)
        cum = b1[8]
        total = int(cum[n - 1].item()) if n > 0 else 0
        if total <= 0:
            if return_numpy:
                return [torch.empty((0,), dtype=torch.int64, device=device) for _ in range(ndim)]
            return torch.empty((0, ndim), dtype=torch.int64, device=device)
        cfg2 = dict(cfg_)
        cfg2["_out_total"] = total
        out_flat = torch.empty(ndim * total, dtype=torch.int64, device=device)
        op_name = "nonzero_numpy" if return_numpy else "nonzero"
        for d in range(ndim):
            dd = make_dim_desc(d, total)
            b = alloc_buffers(dd, device)
            b[0] = flatten_tensor(self_t)
            b[1] = cum
            b[8] = out_flat
            exec_desc(op_name, cfg2, backend, dd, b)
        mat = out_flat.reshape(ndim, total)
        if return_numpy:
            return [mat[d] for d in range(ndim)]
        return mat.t()

    return descs, run


register_indexing_case(
    "tachyon_nonzero",
    _NONZERO_CFG,
    _nonzero_inputs,
    _nonzero_ref,
    lambda cfg: _nonzero_build(cfg, return_numpy=False),
    notes="test: shape [2,3] values [[0,2,0],[3,0,4]] -> out (3,2) int64",
)

register_indexing_case(
    "tachyon_nonzero_numpy",
    _NONZERO_CFG,
    _nonzero_inputs,
    _nonzero_numpy_ref,
    lambda cfg: _nonzero_build(cfg, return_numpy=True),
    notes="test: shape [2,3] values [[0,2,0],[3,0,4]] -> list of 2 1-D int64 tensors",
)

# nonzero_static: aten::nonzero_static(Tensor self, *, SymInt size, int
# fill_value=-1) -> Tensor.  Test: shape [2,3] with 3 nonzeros, size=4,
# fill_value=-1 -> [[0,1],[1,0],[1,2],[-1,-1]].
_NONZERO_STATIC_CFG = {
    "shape": [2, 3],
    "values": [0.0, 2.0, 0.0, 3.0, 0.0, 4.0],
    "size": 4,
    "fill_value": -1,
    "dtype": "float32",
}


def _nonzero_static_ref(inputs, cfg):
    return aten(
        "nonzero_static", None, inputs["self"],
        size=int(cfg["size"]), fill_value=int(cfg.get("fill_value", -1)),
    )


def _nonzero_static_build(cfg):
    shape = tuple(int(d) for d in cfg["shape"])
    ndim = len(shape)
    dtype = cfg["dtype"]
    dst = tl_dtype(dtype)
    n = prod(shape)
    size = int(cfg["size"])
    fill = int(cfg.get("fill_value", -1))
    out_shape = (size, ndim)
    out_numel = size * ndim
    thr = int(cfg.get("threads", THREADS))

    def make_dim_desc(d):
        slots = make_slots([Slot(n, dst)], [Slot(max(1, out_numel), "int64")])

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            r = bx * thr + tid
            if r < size:
                cnt = T.alloc_var("int32")
                cnt = 0
                found = T.alloc_var("int32")
                found = -1
                for j in T.serial(n):
                    if I0[j] != 0.0:
                        if cnt == r:
                            found = j
                        cnt = cnt + 1
                if found >= 0:
                    O0[r * ndim + d] = T.Cast("int64", coord(found, shape, d))
                else:
                    O0[r * ndim + d] = T.Cast("int64", fill)

        return KernelDesc(f"dim{d}", slots, lambda: body, _grid(size, thr), thr)

    descs = [make_dim_desc(d) for d in range(ndim)]

    def run(inputs, cfg_, backend, descs_):
        self_t = inputs["self"]
        device = self_t.device
        if out_numel == 0:
            return torch.empty(out_shape, dtype=torch.int64, device=device)
        out_flat = torch.empty(out_numel, dtype=torch.int64, device=device)
        for dd in descs_:
            b = alloc_buffers(dd, device)
            b[0] = flatten_tensor(self_t)
            b[8] = out_flat
            exec_desc("nonzero_static", cfg_, backend, dd, b)
        return out_flat.reshape(out_shape)

    return descs, run


register_indexing_case(
    "tachyon_nonzero_static",
    _NONZERO_STATIC_CFG,
    _nonzero_inputs,
    _nonzero_static_ref,
    _nonzero_static_build,
    notes="test: shape [2,3] 3 nonzeros, size=4, fill_value=-1 -> (4,2) int64",
)