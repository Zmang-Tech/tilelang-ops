"""Order statistics and uniqueness operators.

Covers sort, topk, kthvalue, median, nanmedian, mode, unique_consecutive and
unique_dim.  All kernels use small deterministic shapes; ordering/index
selection assumes distinct continuous inputs where PyTorch leaves ties
unspecified.  mode uses a custom comparison because PyTorch does not specify
which occurrence index is returned when the mode value repeats; the kernel
returns the last occurrence (matching CUDA ATen) and the compare accepts any
valid occurrence index.
"""

import torch
import tilelang.language as T

from ...registry import compare_values
from .core import (
    aten,
    base_config,
    chain_from_cfg,
    register_flat_op,
)


def _randn(device, shape):
    return torch.randn(tuple(int(d) for d in shape), dtype=torch.float32, device=device)


# ---------------------------------------------------------------------------
# sort
# ---------------------------------------------------------------------------


def _sort_macro(cfg):
    ch = chain_from_cfg(cfg)
    R = ch.R
    inner = ch.inner
    n_elem = ch.n_elem
    threads = int(cfg["threads"])
    descending = bool(cfg["descending"])
    elem_base = ch.elem_base
    elem_pos = ch.elem_pos

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < n_elem:
            base = elem_base(j)
            k = elem_pos(j)
            v = I0[j]
            rank = T.alloc_var("int32")
            rank = 0
            for i in T.serial(R):
                other = I0[base + i * inner]
                if descending:
                    if other > v:
                        rank = rank + 1
                else:
                    if other < v:
                        rank = rank + 1
            O0[base + rank * inner] = v
            O1[base + rank * inner] = T.cast(k, "int64")

    return body


_sort_shape = (3, 4, 5)
register_flat_op(
    "tachyon_sort",
    base_config(
        _sort_shape,
        out_shapes=[_sort_shape, _sort_shape],
        out_dtypes=["float32", "int64"],
        work=60,
        dim=1,
        descending=False,
    ),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("sort", None, inputs["self"], 1, False),
    _sort_macro,
    notes="dim=1, descending=False on (3,4,5); distinct random values avoid tie ambiguity.",
)


# ---------------------------------------------------------------------------
# topk / kthvalue
# ---------------------------------------------------------------------------


def _topk_macro(cfg):
    ch = chain_from_cfg(cfg)
    R = ch.R
    inner = ch.inner
    threads = int(cfg["threads"])
    k = int(cfg["k"])
    largest = bool(cfg["largest"])
    out_n = ch.outer * k * inner
    out_base = ch.topk_out_base
    out_rank = ch.topk_out_rank

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < out_n:
            base = out_base(j, k)
            rk = out_rank(j, k)
            for i in T.serial(R):
                v = I0[base + i * inner]
                cnt = T.alloc_var("int32")
                cnt = 0
                for i2 in T.serial(R):
                    v2 = I0[base + i2 * inner]
                    if largest:
                        if v2 > v:
                            cnt = cnt + 1
                    else:
                        if v2 < v:
                            cnt = cnt + 1
                if cnt == rk:
                    O0[j] = v
                    O1[j] = T.cast(i, "int64")

    return body


_topk_shape = (3, 4, 5)
register_flat_op(
    "tachyon_topk",
    base_config(
        _topk_shape,
        out_shapes=[(3, 2, 5), (3, 2, 5)],
        out_dtypes=["float32", "int64"],
        work=30,
        dim=1,
        k=2,
        largest=True,
        sorted=True,
    ),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("topk", None, inputs["self"], 2, 1, True, True),
    _topk_macro,
    notes="k=2, dim=1, largest=True, sorted=True on (3,4,5); distinct random values.",
)


def _kthvalue_macro(cfg):
    ch = chain_from_cfg(cfg)
    R = ch.R
    inner = ch.inner
    n_chains = ch.n_chains
    threads = int(cfg["threads"])
    target_rank = int(cfg["k"]) - 1
    chain_base = ch.chain_base

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < n_chains:
            base = chain_base(j)
            for i in T.serial(R):
                v = I0[base + i * inner]
                cnt = T.alloc_var("int32")
                cnt = 0
                for i2 in T.serial(R):
                    if I0[base + i2 * inner] < v:
                        cnt = cnt + 1
                if cnt == target_rank:
                    O0[j] = v
                    O1[j] = T.cast(i, "int64")

    return body


register_flat_op(
    "tachyon_kthvalue",
    base_config(
        (3, 4, 5),
        out_shapes=[(3, 5), (3, 5)],
        out_dtypes=["float32", "int64"],
        work=15,
        dim=1,
        k=2,
        keepdim=False,
    ),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("kthvalue", None, inputs["self"], 2, 1, False),
    _kthvalue_macro,
    notes="k=2, dim=1, keepdim=False on (3,4,5); distinct random values (smallest k-th).",
)


# ---------------------------------------------------------------------------
# median / nanmedian (full reduction, default overload)
# ---------------------------------------------------------------------------


def _median_macro(cfg, ignore_nan):
    n = 1
    for d in cfg["shape"]:
        n = n * int(d)
    threads = int(cfg["threads"])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j == 0:
            rank = T.alloc_var("int32")
            if ignore_nan:
                n_valid = T.alloc_var("int32")
                n_valid = 0
                for i in T.serial(n):
                    if not T.isnan(I0[i]):
                        n_valid = n_valid + 1
                rank = (n_valid - 1) // 2
            else:
                rank = (n - 1) // 2
            best = T.alloc_var("float32")
            best = float("nan")
            for i in T.serial(n):
                v = I0[i]
                if ignore_nan:
                    if not T.isnan(v):
                        cnt = T.alloc_var("int32")
                        cnt = 0
                        for q in T.serial(n):
                            w = I0[q]
                            if not T.isnan(w):
                                if w < v:
                                    cnt = cnt + 1
                        if cnt == rank:
                            best = v
                else:
                    cnt = T.alloc_var("int32")
                    cnt = 0
                    for q in T.serial(n):
                        if I0[q] < v:
                            cnt = cnt + 1
                    if cnt == rank:
                        best = v
            O0[0] = best

    return body


register_flat_op(
    "tachyon_median",
    base_config(
        (2, 3, 4),
        out_shapes=[()],
        out_dtypes=["float32"],
        work=1,
    ),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("median", None, inputs["self"]),
    lambda c: _median_macro(c, False),
    notes="Default full reduction returning the lower median; distinct random values.",
)


def _nan_input(device, cfg):
    x = _randn(device, cfg["shape"])
    flat = x.view(-1)
    flat[0] = float("nan")
    flat[-1] = float("nan")
    return {"self": x}


register_flat_op(
    "tachyon_nanmedian",
    base_config(
        (2, 3, 4),
        out_shapes=[()],
        out_dtypes=["float32"],
        work=1,
    ),
    _nan_input,
    lambda inputs, cfg: aten("nanmedian", None, inputs["self"]),
    lambda c: _median_macro(c, True),
    notes="Default full reduction ignoring NaN (2 NaNs injected); lower median of valid values.",
)


# ---------------------------------------------------------------------------
# mode
# ---------------------------------------------------------------------------


def _mode_macro(cfg):
    ch = chain_from_cfg(cfg)
    R = ch.R
    n_chains = ch.n_chains
    threads = int(cfg["threads"])
    chain_base = ch.chain_base

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        c = bx * threads + tid
        if c < n_chains:
            base = chain_base(c)
            best_cnt = T.alloc_var("int32")
            best_idx = T.alloc_var("int32")
            best_val = T.alloc_var("float32")
            best_cnt = 0
            best_idx = 0
            best_val = 0.0
            for i in T.serial(R):
                v = I0[base + i]
                cnt = T.alloc_var("int32")
                cnt = 0
                for i2 in T.serial(R):
                    if I0[base + i2] == v:
                        cnt = cnt + 1
                if cnt >= best_cnt:
                    best_cnt = cnt
                    best_idx = i
                    best_val = v
            O0[c] = best_val
            O1[c] = T.cast(best_idx, "int64")

    return body


_MODE_ROWS = [
    [2.0, 1.0, 2.0, 2.0, 1.0, 3.0, 2.0, 3.0, 1.0],
    [3.0, 2.0, 3.0, 3.0, 2.0, 4.0, 3.0, 4.0, 2.0],
    [4.0, 3.0, 4.0, 4.0, 3.0, 5.0, 4.0, 5.0, 3.0],
]


def _compare_mode(actual, expected, cfg):
    vals, idxs = actual
    evals, eidx = expected
    ok, msg = compare_values(vals, evals)
    if not ok:
        return False, "mode values: " + msg
    if idxs.dtype != torch.int64 or tuple(idxs.shape) != tuple(evals.shape):
        return False, f"mode indices shape/dtype mismatch: {tuple(idxs.shape)}/{idxs.dtype}"
    rows = cfg["rows"]
    R = len(rows[0])
    got_idx = idxs.detach().cpu().tolist()
    got_val = vals.detach().cpu().tolist()
    for r, i in enumerate(got_idx):
        if i < 0 or i >= R:
            return False, f"row {r}: index {i} out of range 0..{R - 1}"
        if float(rows[r][i]) != float(got_val[r]):
            return False, f"row {r}: rows[index]={rows[r][i]} does not equal mode value {got_val[r]}"
    return True, "mode values match ATen; indices point at an occurrence of the mode"


register_flat_op(
    "tachyon_mode",
    base_config(
        (3, 9),
        out_shapes=[(3,), (3,)],
        out_dtypes=["float32", "int64"],
        work=3,
        dim=1,
        keepdim=False,
        rows=_MODE_ROWS,
    ),
    lambda device, cfg: {
        "self": torch.tensor(cfg["rows"], dtype=torch.float32, device=device)
    },
    lambda inputs, cfg: aten("mode", None, inputs["self"], 1, False),
    _mode_macro,
    compare=_compare_mode,
    notes=(
        "dim=1 keepdim=False on a deterministic (3,9) pattern with a unique mode per row."
        " PyTorch does not specify which occurrence index is returned when the mode repeats;"
        " custom compare checks values against ATen and that the index points at the mode."
    ),
)


# ---------------------------------------------------------------------------
# unique_consecutive
# ---------------------------------------------------------------------------


def _unique_consecutive_macro(cfg):
    n = int(cfg["shape"][0])
    n_unique = int(cfg["n_unique"])
    threads = int(cfg["threads"])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < n:
            rid = T.alloc_var("int32")
            rid = 0
            for q in T.serial(n - 1):
                if q < j:
                    if I0[q + 1] != I0[q]:
                        rid = rid + 1
            O1[j] = T.cast(rid, "int64")
            if j == 0:
                O0[0] = I0[0]
            else:
                if I0[j] != I0[j - 1]:
                    O0[rid] = I0[j]
        if j >= n:
            if j < n + n_unique:
                r = j - n
                cur = T.alloc_var("int32")
                cur = 0
                cnt = T.alloc_var("int32")
                cnt = 0
                for i in T.serial(n):
                    if i > 0:
                        if I0[i] != I0[i - 1]:
                            cur = cur + 1
                    if cur == r:
                        cnt = cnt + 1
                O2[r] = T.cast(cnt, "int64")

    return body


_UC_PATTERN = [1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 2.0, 2.0]
register_flat_op(
    "tachyon_unique_consecutive",
    base_config(
        (8,),
        out_shapes=[(4,), (8,), (4,)],
        out_dtypes=["float32", "int64", "int64"],
        work=12,
        pattern=_UC_PATTERN,
        n_unique=4,
    ),
    lambda device, cfg: {
        "self": torch.tensor(cfg["pattern"], dtype=torch.float32, device=device)
    },
    lambda inputs, cfg: aten("unique_consecutive", None, inputs["self"], True, True, None),
    _unique_consecutive_macro,
    notes=(
        "Canonical 1-D pattern [1,1,2,3,3,3,2,2] with return_inverse=True, return_counts=True;"
        " output length (n_unique=4) is host metadata supplied in config."
    ),
)


# ---------------------------------------------------------------------------
# unique_dim
# ---------------------------------------------------------------------------


def _unique_dim_macro(cfg):
    M, W = (int(d) for d in cfg["shape"])
    threads = int(cfg["threads"])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < M:
            first_self = T.alloc_var("int32")
            first_self = 1
            for q in T.serial(M):
                if q < j:
                    eq = T.alloc_var("int32")
                    eq = 1
                    for c in T.serial(W):
                        if I0[q * W + c] != I0[j * W + c]:
                            eq = 0
                    if eq == 1:
                        first_self = 0
            rank = T.alloc_var("int32")
            rank = 0
            for q in T.serial(M):
                first_q = T.alloc_var("int32")
                first_q = 1
                for p in T.serial(M):
                    if p < q:
                        eqp = T.alloc_var("int32")
                        eqp = 1
                        for c in T.serial(W):
                            if I0[p * W + c] != I0[q * W + c]:
                                eqp = 0
                        if eqp == 1:
                            first_q = 0
                if first_q == 1:
                    less = T.alloc_var("int32")
                    less = 0
                    for c in T.serial(W):
                        if less == 0:
                            if I0[q * W + c] < I0[j * W + c]:
                                less = 1
                            if I0[q * W + c] > I0[j * W + c]:
                                less = 2
                    if less == 1:
                        rank = rank + 1
            O1[j] = T.cast(rank, "int64")
            if first_self == 1:
                for c in T.serial(W):
                    O0[rank * W + c] = I0[j * W + c]
                cnt = T.alloc_var("int32")
                cnt = 0
                for q in T.serial(M):
                    eqc = T.alloc_var("int32")
                    eqc = 1
                    for c in T.serial(W):
                        if I0[q * W + c] != I0[j * W + c]:
                            eqc = 0
                    if eqc == 1:
                        cnt = cnt + 1
                O2[rank] = T.cast(cnt, "int64")

    return body


_UD_ROWS = [
    [2.0, 0.0, 1.0],
    [1.0, 1.0, 0.0],
    [2.0, 0.0, 1.0],
    [0.0, 2.0, 1.0],
    [1.0, 1.0, 0.0],
    [2.0, 1.0, 0.0],
]
register_flat_op(
    "tachyon_unique_dim",
    base_config(
        (6, 3),
        out_shapes=[(4, 3), (6,), (4,)],
        out_dtypes=["float32", "int64", "int64"],
        work=6,
        dim=0,
        rows=_UD_ROWS,
        n_unique=4,
        sorted=True,
    ),
    lambda device, cfg: {
        "self": torch.tensor(cfg["rows"], dtype=torch.float32, device=device)
    },
    lambda inputs, cfg: aten("unique_dim", None, inputs["self"], 0, True, True, True),
    _unique_dim_macro,
    notes=(
        "canonical dim=0, sorted=True, return_inverse=True, return_counts=True on a"
        " deterministic (6,3) matrix with duplicate rows; unique rows are lexicographically"
        " sorted like ATen sorted=True; n_unique=4 is host shape metadata."
    ),
)
