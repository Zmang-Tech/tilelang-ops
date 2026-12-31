"""Histogram, search, membership and segment reduction operators.

Covers bincount, histc, bucketize, searchsorted, isin and segment_reduce.
Every kernel uses per-output scalar loops (test sizes are tiny), so no
atomics or shared-memory staging are needed on either backend.
"""

import torch
import tilelang.language as T

from .core import FLOAT32_MAX, aten, base_config, register_flat_op


def _randn(device, shape):
    return torch.randn(tuple(int(d) for d in shape), dtype=torch.float32, device=device)


# ---------------------------------------------------------------------------
# bincount
# ---------------------------------------------------------------------------


def _bincount_macro(cfg):
    out_len = int(cfg["out_shapes"][0][0])
    n = int(cfg["n"])
    threads = int(cfg["threads"])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        b = bx * threads + tid
        if b < out_len:
            cnt = T.alloc_var("int32")
            cnt = 0
            for i in T.serial(n):
                if T.cast(I0[i], "int32") == b:
                    cnt = cnt + 1
            O0[b] = T.cast(cnt, "int64")

    return body


register_flat_op(
    "tachyon_bincount",
    base_config(
        (16,),
        in_dtype="int64",
        out_shapes=[(6,)],
        out_dtypes=["int64"],
        work=6,
        minlength=6,
        max_value=5,
        n=16,
    ),
    lambda device, cfg: {
        "self": torch.randint(
            0,
            int(cfg["max_value"]) + 1,
            (int(cfg["n"]),),
            dtype=torch.int64,
            device=device,
        )
    },
    lambda inputs, cfg: aten("bincount", None, inputs["self"], None, 6),
    _bincount_macro,
    notes=(
        "Canonical weights=None, minlength=6 with values in [0,5]; output length"
        " max(minlength, max+1)=6 is host shape metadata."
    ),
)


# ---------------------------------------------------------------------------
# histc
# ---------------------------------------------------------------------------


def _histc_macro(cfg):
    n = int(cfg["shape"][0])
    bins = int(cfg["bins"])
    lo = float(cfg["min_val"])
    hi = float(cfg["max_val"])
    scale = float(bins) / (hi - lo)
    threads = int(cfg["threads"])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        b = bx * threads + tid
        if b < bins:
            cnt = T.alloc_var("int32")
            cnt = 0
            for i in T.serial(n):
                v = I0[i]
                if v >= lo:
                    if v <= hi:
                        bi = T.alloc_var("int32")
                        bi = T.cast(T.floor((v - lo) * scale), "int32")
                        if v == hi:
                            bi = bins - 1
                        if bi == b:
                            cnt = cnt + 1
            O0[b] = T.cast(cnt, "float32")

    return body


register_flat_op(
    "tachyon_histc",
    base_config(
        (20,),
        out_shapes=[(8,)],
        out_dtypes=["float32"],
        work=8,
        bins=8,
        min_val=-2.0,
        max_val=2.0,
    ),
    lambda device, cfg: {
        "self": torch.rand((int(cfg["shape"][0]),), dtype=torch.float32, device=device)
        * (float(cfg["max_val"]) - float(cfg["min_val"]))
        + float(cfg["min_val"])
    },
    lambda inputs, cfg: aten("histc", None, inputs["self"], 8, -2.0, 2.0),
    _histc_macro,
    notes=(
        "bins=8, min=-2, max=2 on 20 uniform samples in [-2,2); values equal to max"
        " fall in the last bin; values outside [min,max] are ignored."
    ),
)


# ---------------------------------------------------------------------------
# bucketize
# ---------------------------------------------------------------------------


def _bucketize_macro(cfg):
    n = int(cfg["work"])
    m = int(cfg["in_shapes"][1][0])
    right = bool(cfg["right"])
    out_dtype = "int32" if cfg.get("out_int32") else "int64"
    threads = int(cfg["threads"])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < n:
            v = I0[j]
            cnt = T.alloc_var("int32")
            cnt = 0
            for b in T.serial(m):
                bv = I1[b]
                if right:
                    if bv <= v:
                        cnt = cnt + 1
                else:
                    if bv < v:
                        cnt = cnt + 1
            O0[j] = T.cast(cnt, out_dtype)

    return body


register_flat_op(
    "tachyon_bucketize",
    base_config(
        (3, 4, 5),
        input_names=("self", "boundaries"),
        in_shapes=[(3, 4, 5), (7,)],
        in_dtypes=["float32", "float32"],
        out_shapes=[(3, 4, 5)],
        out_dtypes=["int64"],
        work=60,
        right=False,
        out_int32=False,
    ),
    lambda device, cfg: {
        "self": _randn(device, cfg["in_shapes"][0]),
        "boundaries": torch.sort(
            torch.randn((int(cfg["in_shapes"][1][0]),), dtype=torch.float32, device=device)
        ).values,
    },
    lambda inputs, cfg: aten(
        "bucketize",
        "Tensor",
        inputs["self"],
        inputs["boundaries"],
        out_int32=False,
        right=False,
    ),
    _bucketize_macro,
    notes=(
        "Canonical Tensor overload: right=False, out_int32=False (int64 output);"
        " boundaries are a sorted 7-element float tensor, input is (3,4,5)."
    ),
)


# ---------------------------------------------------------------------------
# searchsorted
# ---------------------------------------------------------------------------


def _searchsorted_macro(cfg):
    n_query = int(cfg["work"])
    n_seq = int(cfg["in_shapes"][0][0])
    right = bool(cfg["right"])
    out_dtype = "int32" if cfg.get("out_int32") else "int64"
    threads = int(cfg["threads"])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < n_query:
            v = I1[j]
            cnt = T.alloc_var("int32")
            cnt = 0
            for i in T.serial(n_seq):
                sv = I0[i]
                if right:
                    if sv <= v:
                        cnt = cnt + 1
                else:
                    if sv < v:
                        cnt = cnt + 1
            O0[j] = T.cast(cnt, out_dtype)

    return body


register_flat_op(
    "tachyon_searchsorted",
    base_config(
        (2, 3, 4),
        input_names=("sorted_sequence", "self"),
        in_shapes=[(10,), (2, 3, 4)],
        in_dtypes=["float32", "float32"],
        out_shapes=[(2, 3, 4)],
        out_dtypes=["int64"],
        work=24,
        right=False,
        out_int32=False,
    ),
    lambda device, cfg: {
        "sorted_sequence": torch.sort(
            torch.randn((int(cfg["in_shapes"][0][0]),), dtype=torch.float32, device=device)
        ).values,
        "self": _randn(device, cfg["in_shapes"][1]) * 1.5,
    },
    lambda inputs, cfg: aten(
        "searchsorted",
        "Tensor",
        inputs["sorted_sequence"],
        inputs["self"],
        out_int32=False,
        right=False,
        side=None,
        sorter=None,
    ),
    _searchsorted_macro,
    notes=(
        "Canonical Tensor overload: 1-D sorted_sequence of length 10, queries of shape"
        " (2,3,4), right=False, out_int32=False."
    ),
)


# ---------------------------------------------------------------------------
# isin
# ---------------------------------------------------------------------------


def _isin_macro(cfg):
    n = int(cfg["work"])
    m = int(cfg["in_shapes"][1][0])
    invert = bool(cfg["invert"])
    threads = int(cfg["threads"])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < n:
            found = T.alloc_var("int32")
            found = 0
            for t in T.serial(m):
                if I0[j] == I1[t]:
                    found = 1
            if invert:
                O0[j] = found == 0
            else:
                O0[j] = found != 0

    return body


register_flat_op(
    "tachyon_isin",
    base_config(
        (3, 4, 5),
        input_names=("elements", "test_elements"),
        in_shapes=[(3, 4, 5), (5,)],
        in_dtypes=["float32", "float32"],
        out_shapes=[(3, 4, 5)],
        out_dtypes=["bool"],
        work=60,
        invert=False,
    ),
    lambda device, cfg: {
        "elements": torch.randint(
            0, 8, tuple(cfg["in_shapes"][0]), device=device
        ).to(torch.float32),
        "test_elements": torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0], device=device),
    },
    lambda inputs, cfg: aten(
        "isin",
        "Tensor_Tensor",
        inputs["elements"],
        inputs["test_elements"],
        assume_unique=False,
        invert=False,
    ),
    _isin_macro,
    notes=(
        "Canonical Tensor_Tensor overload, assume_unique=False, invert=False;"
        " integer-valued elements in [0,7] overlap test_elements [1,3,5,7,9]."
    ),
)


# ---------------------------------------------------------------------------
# segment_reduce
# ---------------------------------------------------------------------------


def _segment_reduce_macro(cfg):
    rows = int(cfg["shape"][0])
    cols = int(cfg["shape"][1])
    n_seg = len(cfg["lengths"])
    out_n = n_seg * cols
    reduce = cfg["reduce"]
    threads = int(cfg["threads"])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < out_n:
            seg = j // cols
            col = j % cols
            start = T.alloc_var("int32")
            start = 0
            for q in T.serial(n_seg):
                if q < seg:
                    start = start + T.cast(I1[q], "int32")
            ln = T.cast(I1[seg], "int32")
            if reduce == "sum":
                acc = T.alloc_var("float32")
                acc = 0.0
                for r in T.serial(ln):
                    acc = acc + I0[(start + r) * cols + col]
                O0[j] = acc
            elif reduce == "mean":
                acc = T.alloc_var("float32")
                acc = 0.0
                for r in T.serial(ln):
                    acc = acc + I0[(start + r) * cols + col]
                O0[j] = acc / T.cast(T.max(ln, 1), "float32")
            elif reduce == "max":
                acc = T.alloc_var("float32")
                acc = -FLOAT32_MAX
                for r in T.serial(ln):
                    v = I0[(start + r) * cols + col]
                    acc = T.max(acc, v)
                O0[j] = acc
            else:
                acc = T.alloc_var("float32")
                acc = FLOAT32_MAX
                for r in T.serial(ln):
                    v = I0[(start + r) * cols + col]
                    acc = T.min(acc, v)
                O0[j] = acc

    return body


register_flat_op(
    "tachyon_segment_reduce",
    base_config(
        (6, 3),
        input_names=("data", "lengths"),
        in_shapes=[(6, 3), (3,)],
        in_dtypes=["float32", "int64"],
        out_shapes=[(3, 3)],
        out_dtypes=["float32"],
        work=9,
        reduce="sum",
        axis=0,
        lengths=[2, 3, 1],
    ),
    lambda device, cfg: {
        "data": _randn(device, cfg["shape"]),
        "lengths": torch.tensor(cfg["lengths"], dtype=torch.int64, device=device),
    },
    lambda inputs, cfg: aten(
        "segment_reduce",
        None,
        inputs["data"],
        "sum",
        lengths=inputs["lengths"],
        axis=0,
    ),
    _segment_reduce_macro,
    notes=(
        "Canonical lengths-based case: data (6,3), lengths=[2,3,1], reduce='sum',"
        " axis=0, unsafe=False; segments are contiguous along axis 0."
    ),
)
