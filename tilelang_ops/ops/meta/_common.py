"""Shared helpers for the meta operator family (views, metadata, creation, copy)."""

import torch
import tilelang.language as T

from tilelang_ops.common import (
    broadcast_input_layout,
    ceildiv,
    contiguous_strides,
    prod,
)
from tilelang_ops.flat import (
    Slot,
    make_slots,
)
from tilelang_ops.registry import compare_values

GROUP = "meta"
THREADS = 64


def aten(op, overload=None, *args, **kwargs):
    packet = getattr(torch.ops.aten, op)
    if overload is None or overload == "":
        fn = packet.default
    else:
        fn = getattr(packet, overload)
    return fn(*args, **kwargs)


def slots_for(input_specs=(), output_specs=()):
    return make_slots(
        [Slot(int(n), tl) for n, tl in input_specs],
        [Slot(int(n), tl) for n, tl in output_specs],
    )


def grid_for(n, threads=THREADS):
    return max(1, ceildiv(max(1, int(n)), int(threads)))


# ---------------------------------------------------------------------------
# Comparisons: values plus layout metadata for views/copies.
# ---------------------------------------------------------------------------

def _tensor_meta_ok(actual, expected, check_stride=True, check_offset=False):
    if not isinstance(actual, torch.Tensor):
        return False, f"expected Tensor, got {type(actual).__name__}"
    if tuple(actual.shape) != tuple(expected.shape):
        return False, f"shape mismatch: actual {tuple(actual.shape)} vs expected {tuple(expected.shape)}"
    if actual.dtype != expected.dtype:
        return False, f"dtype mismatch: actual {actual.dtype} vs expected {expected.dtype}"
    if check_stride and tuple(actual.stride()) != tuple(expected.stride()):
        return False, f"stride mismatch: actual {tuple(actual.stride())} vs expected {tuple(expected.stride())}"
    if check_offset and actual.storage_offset() != expected.storage_offset():
        return False, f"storage_offset mismatch: actual {actual.storage_offset()} vs expected {expected.storage_offset()}"
    return True, ""


def _compare_recursive(actual, expected, *, check_values, check_stride, check_offset, prefix=None, tol=None):
    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            return False, f"expected sequence of length {len(expected)}, got {actual!r}"
        details = []
        for i, (a, e) in enumerate(zip(actual, expected)):
            ok, msg = _compare_recursive(
                a, e, check_values=check_values, check_stride=check_stride,
                check_offset=check_offset, prefix=prefix, tol=tol,
            )
            if not ok:
                return False, f"[{i}] {msg}"
            details.append(msg)
        return True, "; ".join(details[:4])
    if isinstance(expected, torch.Tensor):
        ok, msg = _tensor_meta_ok(actual, expected, check_stride=check_stride, check_offset=check_offset)
        if not ok:
            return False, msg
        if not check_values:
            return True, "metadata matched"
        if prefix is not None:
            actual_flat = actual.detach().reshape(-1)[:prefix]
            expected_flat = expected.detach().reshape(-1)[:prefix]
            return compare_values(actual_flat, expected_flat, tol)
        return compare_values(actual, expected, tol)
    return compare_values(actual, expected, tol)


def compare_view(actual, expected, cfg):
    """Values + shape/dtype/stride/storage_offset (for view and materialised view ops)."""
    return _compare_recursive(actual, expected, check_values=True, check_stride=True, check_offset=True)


def compare_metadata(actual, expected, cfg):
    """Shape/dtype/stride only (uninitialised allocation ops)."""
    return _compare_recursive(actual, expected, check_values=False, check_stride=True, check_offset=False)


def compare_resize(actual, expected, cfg):
    """Shape/dtype/stride plus the preserved overlapping prefix."""
    preserved = int(cfg["preserved"])
    return _compare_recursive(
        actual, expected, check_values=True, check_stride=True, check_offset=False, prefix=preserved
    )


# ---------------------------------------------------------------------------
# Offset maps: output flat index -> input flat index (Python builders of TIR).
# ---------------------------------------------------------------------------

def identity_offset(in_shape, out_shape):
    if prod(in_shape) != prod(out_shape):
        raise ValueError(f"identity map needs equal numel: {in_shape} vs {out_shape}")
    return lambda idx: idx


def broadcast_offset(in_shape, out_shape):
    in_shape = tuple(int(d) for d in in_shape)
    out_shape = tuple(int(d) for d in out_shape)
    padded, strides = broadcast_input_layout(in_shape, out_shape)
    o_strides = contiguous_strides(out_shape)
    nd = len(out_shape)

    def off(idx):
        expr = 0
        for d in range(nd):
            coord = (idx // o_strides[d]) % out_shape[d]
            expr = expr + coord * int(strides[d])
        return expr

    return off


def permute_offset(in_shape, dims):
    in_shape = tuple(int(d) for d in in_shape)
    dims = tuple(int(d) for d in dims)
    in_strides = contiguous_strides(in_shape)
    out_shape = tuple(in_shape[d] for d in dims)
    o_strides = contiguous_strides(out_shape)
    nd = len(out_shape)

    def off(idx):
        expr = 0
        for d in range(nd):
            coord = (idx // o_strides[d]) % out_shape[d]
            expr = expr + coord * int(in_strides[dims[d]])
        return expr

    return off, out_shape


def as_strided_offset(in_shape, size, stride, offset):
    size = tuple(int(d) for d in size)
    stride = tuple(int(d) for d in stride)
    o_strides = contiguous_strides(size)
    nd = len(size)

    def off(idx):
        expr = int(offset)
        for d in range(nd):
            coord = (idx // o_strides[d]) % size[d]
            expr = expr + coord * int(stride[d])
        return expr

    return off


def scatter_offset(src_shape, stride, offset):
    src_shape = tuple(int(d) for d in src_shape)
    stride = tuple(int(d) for d in stride)
    s_strides = contiguous_strides(src_shape)
    nd = len(src_shape)

    def off(idx):
        expr = int(offset)
        for d in range(nd):
            coord = (idx // s_strides[d]) % src_shape[d]
            expr = expr + coord * int(stride[d])
        return expr

    return off


def storage_offset_fn(elem_fn, mul_in, mul_out):
    """Lift an element-index map to an interleaved float-storage index map."""
    if mul_in == 1 and mul_out == 1:
        return elem_fn

    def fn(idx):
        elem = idx // mul_out
        part = idx % mul_out
        return elem_fn(elem) * mul_in + part

    return fn


# ---------------------------------------------------------------------------
# Macro builders (shared TileLang source, one per kernel pattern).
# ---------------------------------------------------------------------------

def fill_macro(n, out_tl, value, threads=THREADS):
    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * threads + tid
        if idx < n:
            O0[idx] = T.Cast(out_tl, value)
    return body


def fill_inplace_macro(n, tl, value, threads=THREADS):
    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * threads + tid
        if idx < n:
            I0[idx] = T.Cast(tl, value)
    return body


def gather_macro(n_out, out_tl, in_tl, offset_fn, threads=THREADS):
    if out_tl == in_tl:
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * threads + tid
            if idx < n_out:
                O0[idx] = I0[offset_fn(idx)]
    else:
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * threads + tid
            if idx < n_out:
                O0[idx] = T.Cast(out_tl, I0[offset_fn(idx)])
    return body


def copy_inplace_macro(n, self_tl, src_tl, offset_fn, threads=THREADS):
    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * threads + tid
        if idx < n:
            I0[idx] = T.Cast(self_tl, I1[offset_fn(idx)])
    return body


def scatter_macro(n_src, out_tl, src_tl, offset_fn, threads=THREADS):
    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * threads + tid
        if idx < n_src:
            O0[offset_fn(idx)] = T.Cast(out_tl, I1[idx])
    return body


def prefix_copy_macro(n_copy, out_tl, in_tl, threads=THREADS):
    if out_tl == in_tl:
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * threads + tid
            if idx < n_copy:
                O0[idx] = I0[idx]
    else:
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * threads + tid
            if idx < n_copy:
                O0[idx] = T.Cast(out_tl, I0[idx])
    return body


def arange_macro(n, out_tl, is_int, start, step, threads=THREADS):
    if is_int:
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * threads + tid
            if idx < n:
                O0[idx] = T.Cast(out_tl, int(start)) + T.Cast(out_tl, idx) * T.Cast(out_tl, int(step))
    else:
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * threads + tid
            if idx < n:
                O0[idx] = T.Cast(out_tl, float(start)) + T.Cast(out_tl, idx) * T.Cast(out_tl, float(step))
    return body


def linspace_macro(n, out_tl, steps, threads=THREADS):
    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * threads + tid
        if idx < n:
            if steps == 1:
                O0[idx] = T.Cast(out_tl, I0[0])
            else:
                t = T.Cast(out_tl, idx) / T.Cast(out_tl, steps - 1)
                O0[idx] = T.Cast(out_tl, I0[0] + t * (I1[0] - I0[0]))
    return body


def logspace_macro(n, out_tl, steps, base, threads=THREADS):
    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * threads + tid
        if idx < n:
            if steps == 1:
                O0[idx] = T.Cast(out_tl, T.pow(base, I0[0]))
            else:
                t = T.Cast(out_tl, idx) / T.Cast(out_tl, steps - 1)
                O0[idx] = T.Cast(out_tl, T.pow(base, I0[0] + t * (I1[0] - I0[0])))
    return body


def eye_macro(n, out_tl, m, threads=THREADS):
    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * threads + tid
        if idx < n:
            row = idx // m
            col = idx % m
            O0[idx] = T.if_then_else(row == col, T.Cast(out_tl, 1.0), T.Cast(out_tl, 0.0))
    return body
