"""CUDA fast paths for contiguous row reductions (warp-parallel reductions).

The generic flat macro in :mod:`core` remains the reference implementation and
the only path lowered for CANN.  On CUDA, reductions whose reduced dimensions
form a contiguous suffix (a ``(rows, R)`` row view) use the kernels below:

* task kernel: one warp per row (or per (row, split) slice for split-K), with
  vectorized float4/float2 loads and warp-shuffle reductions;
* combine kernel: stage 2 of split-K, one warp per row, combining the partials
  deterministically (no atomics, fixed reduction order).

All arithmetic stays in strict float32 (no TF32, no precision downgrade).
"""

import torch
import tilelang.language as T

from ...common import (
    ceildiv,
    compile_prim_func,
    config_key,
    flatten_tensor,
    prod,
)
from ...flat import Slot, alloc_slot_tensor

FLOAT32_MAX = 3.4028234663852886e38
INT32_MAX = 2147483647

_SIMPLE_KINDS = ("sum", "mean", "prod", "nansum", "count_nonzero", "amax", "amin", "norm")
_ARG_KINDS = ("argmax", "argmin", "max", "min")
_STATS_KINDS = ("std", "var", "std_mean", "var_mean")
_TWO_PARTIAL_KINDS = (
    "argmax", "argmin", "max", "min", "aminmax", "logsumexp", "std", "var", "std_mean", "var_mean",
)
_ALL_KINDS = _SIMPLE_KINDS + _ARG_KINDS + ("aminmax", "logsumexp") + _STATS_KINDS


# ---------------------------------------------------------------------------
# Layout / spec helpers
# ---------------------------------------------------------------------------


def _expected_out_dtypes(kind):
    if kind in ("count_nonzero", "argmax", "argmin"):
        return ["int64"]
    if kind in ("max", "min"):
        return ["float32", "int64"]
    if kind in ("aminmax", "std_mean", "var_mean"):
        return ["float32", "float32"]
    return ["float32"]


def contiguous_row_shape(cfg):
    """Return ``(rows, R)`` when the reduced dims form a contiguous suffix."""
    shape = tuple(int(s) for s in cfg["shape"])
    if not shape:
        return None
    nd = len(shape)
    dims = cfg.get("dims")
    if dims is None:
        red = tuple(range(nd))
    else:
        red = tuple(sorted({int(d) % nd for d in dims}))
    if not red or red != tuple(range(nd - len(red), nd)):
        return None
    rows = prod(shape[: nd - len(red)])
    R = prod(shape[nd - len(red):])
    if rows <= 0 or R <= 0:
        return None
    return rows, R


def _vec_for(n):
    if n % 4 == 0:
        return 4
    if n % 2 == 0:
        return 2
    return 1


def _kind_options(kind, cfg, spec):
    opt = {}
    if kind == "norm":
        p = cfg.get(spec.get("p_key", "p"), 2.0)
        opt["p"] = 2.0 if p is None else float(p)
    if kind in _STATS_KINDS:
        opt["unbiased"] = bool(cfg.get("unbiased", True))
    return opt


def _choose_splits(rows, R, vec):
    if rows >= 128 or R <= 2048:
        return 1
    n = rows * R
    target = 1024 if n >= (1 << 20) else 512
    max_splits = max(1, R // (32 * vec))
    splits = min(ceildiv(target, rows), max_splits)
    power = 1
    while power * 2 <= splits:
        power *= 2
    return max(1, power)


def _split_geometry(R, splits, vec):
    """Return ``(splits_eff, chunk_vec)``; chunk_vec is measured in vec chunks."""
    if splits <= 1:
        return 1, R // vec
    chunk = ceildiv(R, splits)
    align = 32 * vec
    chunk = ceildiv(chunk, align) * align
    if chunk > R:
        chunk = R
    chunk_vec = chunk // vec
    splits_eff = ceildiv(R, chunk)
    return splits_eff, chunk_vec


def _partial_dtypes(kind, opt):
    if kind in _ARG_KINDS:
        return ["float32", "int32"]
    if kind == "count_nonzero" or (kind == "norm" and opt.get("p") == 0.0):
        return ["int32", "float32"]
    return ["float32", "float32"]


def _pick_threads(rows, splits):
    if splits > 1:
        return 256
    return 256 if rows >= 256 else 128


# ---------------------------------------------------------------------------
# Small trace-time helpers (plain Python called while tracing a prim_func)
# ---------------------------------------------------------------------------


def _warp_sum(x):
    return T.warp_reduce_sum(x)


def _warp_max(x):
    return T.warp_reduce_max(x)


def _warp_min(x):
    return T.warp_reduce_min(x)


def _warp_prod(x):
    for off in (16, 8, 4, 2, 1):
        x = x * T.shfl_xor(x, off)
    return x


def _row_of(task, partial, splits):
    return task // splits if partial else task


def _base_of(task, partial, splits, chunk_vec):
    return ((task % splits) * chunk_vec) if partial else 0


def _limit_of(base_chunk, partial, chunk_vec, total_chunks):
    return T.min(chunk_vec, total_chunks - base_chunk) if partial else total_chunks


def _add_update(acc, vv):
    return acc + vv


def _mul_update(acc, vv):
    return acc * vv


def _max_update(acc, vv):
    return T.max(acc, vv)


def _min_update(acc, vv):
    return T.min(acc, vv)


def _nansum_update(acc, vv):
    return acc + T.if_then_else(T.isnan(vv), 0.0, vv)


def _count_update(acc, vv):
    return acc + T.if_then_else(vv != 0.0, 1, 0)


def _norm0_update(acc, vv):
    return acc + T.if_then_else(T.abs(vv) > 0.0, 1, 0)


def _define_once(value):
    return value


def _simple_task_descriptor(kind, opt, partial, R):
    """(acc_dtype, init, update_fn, combine_fn, out0_fn) for single-acc kinds."""
    r_f = float(R)
    if kind == "sum":
        return "float32", 0.0, _add_update, _warp_sum, _define_once
    if kind == "mean":
        if partial:
            return "float32", 0.0, _add_update, _warp_sum, _define_once
        return "float32", 0.0, _add_update, _warp_sum, lambda s: s / r_f
    if kind == "prod":
        return "float32", 1.0, _mul_update, _warp_prod, _define_once
    if kind == "nansum":
        return "float32", 0.0, _nansum_update, _warp_sum, _define_once
    if kind == "amax":
        return "float32", -FLOAT32_MAX, _max_update, _warp_max, _define_once
    if kind == "amin":
        return "float32", FLOAT32_MAX, _min_update, _warp_min, _define_once
    if kind == "count_nonzero":
        if partial:
            out0 = _define_once
        else:
            out0 = lambda s: T.cast(s, "int64")
        return "int32", 0, _count_update, _warp_sum, out0
    if kind == "norm":
        p = opt["p"]
        if p == 2.0:
            out0 = _define_once if partial else (lambda s: T.sqrt(s))
            return "float32", 0.0, (lambda a, v: a + v * v), _warp_sum, out0
        if p == 1.0:
            return "float32", 0.0, (lambda a, v: a + T.abs(v)), _warp_sum, _define_once
        if p == float("inf"):
            return "float32", 0.0, (lambda a, v: T.max(a, T.abs(v))), _warp_max, _define_once
        if p == float("-inf"):
            return "float32", FLOAT32_MAX, (lambda a, v: T.min(a, T.abs(v))), _warp_min, _define_once
        if p == 0.0:
            out0 = _define_once if partial else (lambda s: T.cast(s, "float32"))
            return "int32", 0, _norm0_update, _warp_sum, out0
        inv_p = 1.0 / p
        out0 = _define_once if partial else (lambda s: T.pow(s, inv_p))
        return "float32", 0.0, (lambda a, v: a + T.pow(T.abs(v), p)), _warp_sum, out0
    raise ValueError(kind)


def _simple_combine_descriptor(kind, opt, R):
    """(acc_dtype, init, update_fn, combine_fn, out0_fn) for split-K stage 2."""
    r_f = float(R)
    if kind == "sum":
        return "float32", 0.0, _add_update, _warp_sum, _define_once
    if kind == "mean":
        return "float32", 0.0, _add_update, _warp_sum, lambda s: s / r_f
    if kind == "prod":
        return "float32", 1.0, _mul_update, _warp_prod, _define_once
    if kind == "nansum":
        return "float32", 0.0, _add_update, _warp_sum, _define_once
    if kind == "amax":
        return "float32", -FLOAT32_MAX, _max_update, _warp_max, _define_once
    if kind == "amin":
        return "float32", FLOAT32_MAX, _min_update, _warp_min, _define_once
    if kind == "count_nonzero":
        return "int32", 0, _add_update, _warp_sum, lambda s: T.cast(s, "int64")
    if kind == "norm":
        p = opt["p"]
        if p == 2.0:
            return "float32", 0.0, _add_update, _warp_sum, lambda s: T.sqrt(s)
        if p == 1.0:
            return "float32", 0.0, _add_update, _warp_sum, _define_once
        if p == float("inf"):
            return "float32", 0.0, _max_update, _warp_max, _define_once
        if p == float("-inf"):
            return "float32", FLOAT32_MAX, _min_update, _warp_min, _define_once
        if p == 0.0:
            return "int32", 0, _add_update, _warp_sum, lambda s: T.cast(s, "float32")
        inv_p = 1.0 / p
        return "float32", 0.0, _add_update, _warp_sum, lambda s: T.pow(s, inv_p)
    raise ValueError(kind)


def _arg_better(vv, best, find_max):
    return (vv > best) if find_max else (vv < best)


def _arg_init(find_max):
    return -FLOAT32_MAX if find_max else FLOAT32_MAX


def _arg_warp(best, find_max):
    return T.warp_reduce_max(best) if find_max else T.warp_reduce_min(best)


def _arg_mis(m, best, bidx):
    return T.if_then_else(best == m, bidx, INT32_MAX)


def _arg_needs_o1(kind, partial):
    return partial or kind in ("max", "min")


def _arg_o0(kind, partial, m, im):
    if partial or kind in ("max", "min"):
        return m
    return T.cast(im, "int64")


def _arg_o1(partial, im):
    if partial:
        return im
    return T.cast(im, "int64")


def _stats_origin(I0, row, base_chunk, R, vec):
    return I0[row * R + base_chunk * vec]


def _stats_scale(partial, R, limit, vec):
    return T.cast(limit * vec, "float32") if partial else float(R)


def _shifted_o0(kind, partial, m2, mean, denom):
    if partial:
        return mean
    var = m2 / denom
    if kind in ("var", "var_mean"):
        return var
    return T.sqrt(var)


def _shifted_o1(partial, m2, mean):
    return m2 if partial else mean


def _stats_o0(kind, partial, ssr, mean, denom):
    if partial:
        return mean
    var = ssr / denom
    if kind in ("var", "var_mean"):
        return var
    return T.sqrt(var)


def _stats_needs_o1(kind, partial):
    return partial or kind in ("std_mean", "var_mean")


def _lse_o0(partial, gm, gs):
    if partial:
        return gm
    return gm + T.log(gs)


def _slice_n(q, chunk_vec, total_chunks, vec):
    return T.cast(T.min(chunk_vec, total_chunks - q * chunk_vec) * vec, "float32")


# ---------------------------------------------------------------------------
# Stage-1 / direct task kernels (one warp per row or per (row, split))
# ---------------------------------------------------------------------------


def _task_frame(rows, R, threads, vec, out_dtypes, partial, splits, chunk_vec, kind, opt):
    total_chunks = R // vec
    if partial:
        tasks = rows * splits
        per_lane = ceildiv(chunk_vec, 32)
        pd = _partial_dtypes(kind, opt)
        o0_dtype = pd[0]
        o1_dtype = pd[1]
        o0_len = rows * splits
        o1_len = rows * splits if kind in _TWO_PARTIAL_KINDS else 1
    else:
        tasks = rows
        per_lane = ceildiv(total_chunks, 32)
        o0_dtype = out_dtypes[0]
        o1_dtype = out_dtypes[1] if len(out_dtypes) > 1 else "float32"
        o0_len = rows
        o1_len = rows if len(out_dtypes) > 1 else 1
    warps = threads // 32
    grid = ceildiv(tasks, warps)
    return {
        "total_chunks": total_chunks, "tasks": tasks, "per_lane": per_lane,
        "o0_dtype": o0_dtype, "o1_dtype": o1_dtype, "o0_len": o0_len, "o1_len": o1_len,
        "warps": warps, "grid": grid,
    }


def _build_task_simple(rows, R, kind, opt, threads, vec, out_dtypes, partial, splits, chunk_vec):
    f = _task_frame(rows, R, threads, vec, out_dtypes, partial, splits, chunk_vec, kind, opt)
    o0_dtype, o1_dtype = f["o0_dtype"], f["o1_dtype"]
    total_chunks, tasks, per_lane = f["total_chunks"], f["tasks"], f["per_lane"]
    warps, grid = f["warps"], f["grid"]
    acc_dtype, init, update, combine, out0 = _simple_task_descriptor(kind, opt, partial, R)

    @T.prim_func
    def main(
        I0: T.Tensor((rows * R,), "float32"),
        O0: T.Tensor((f["o0_len"],), o0_dtype),
        O1: T.Tensor((f["o1_len"],), o1_dtype),
    ):
        with T.Kernel(grid, threads=threads) as bx:
            for tid in T.Parallel(threads):
                lane = tid % 32
                wid = tid // 32
                task = bx * warps + wid
                buf = T.alloc_local((vec,), "float32")
                if task < tasks:
                    row = _row_of(task, partial, splits)
                    base_chunk = _base_of(task, partial, splits, chunk_vec)
                    limit = _limit_of(base_chunk, partial, chunk_vec, total_chunks)
                    acc = T.alloc_var(acc_dtype)
                    acc = init
                    for k in T.serial(per_lane):
                        c = lane + k * 32
                        if c < limit:
                            cg = base_chunk + c
                            for v in T.vectorized(vec):
                                buf[v] = I0[row * R + cg * vec + v]
                            for v in T.serial(vec):
                                acc = update(acc, buf[v])
                    s = combine(acc)
                    if lane == 0:
                        O0[task] = out0(s)
    return main


def _build_task_arg(rows, R, kind, opt, threads, vec, out_dtypes, partial, splits, chunk_vec):
    f = _task_frame(rows, R, threads, vec, out_dtypes, partial, splits, chunk_vec, kind, opt)
    o0_dtype, o1_dtype = f["o0_dtype"], f["o1_dtype"]
    total_chunks, tasks, per_lane = f["total_chunks"], f["tasks"], f["per_lane"]
    warps, grid = f["warps"], f["grid"]
    find_max = kind in ("argmax", "max")
    needs_o1 = _arg_needs_o1(kind, partial)

    @T.prim_func
    def main(
        I0: T.Tensor((rows * R,), "float32"),
        O0: T.Tensor((f["o0_len"],), o0_dtype),
        O1: T.Tensor((f["o1_len"],), o1_dtype),
    ):
        with T.Kernel(grid, threads=threads) as bx:
            for tid in T.Parallel(threads):
                lane = tid % 32
                wid = tid // 32
                task = bx * warps + wid
                buf = T.alloc_local((vec,), "float32")
                if task < tasks:
                    row = _row_of(task, partial, splits)
                    base_chunk = _base_of(task, partial, splits, chunk_vec)
                    limit = _limit_of(base_chunk, partial, chunk_vec, total_chunks)
                    best = T.alloc_var("float32")
                    bidx = T.alloc_var("int32")
                    best = _arg_init(find_max)
                    bidx = 0
                    for k in T.serial(per_lane):
                        c = lane + k * 32
                        if c < limit:
                            cg = base_chunk + c
                            for v in T.vectorized(vec):
                                buf[v] = I0[row * R + cg * vec + v]
                            for v in T.serial(vec):
                                cond = _arg_better(buf[v], best, find_max)
                                best = T.if_then_else(cond, buf[v], best)
                                bidx = T.if_then_else(cond, cg * vec + v, bidx)
                    m = _arg_warp(best, find_max)
                    mis = _arg_mis(m, best, bidx)
                    im = T.warp_reduce_min(mis)
                    if lane == 0:
                        O0[task] = _arg_o0(kind, partial, m, im)
                        if needs_o1:
                            O1[task] = _arg_o1(partial, im)
    return main


def _build_task_aminmax(rows, R, opt, threads, vec, out_dtypes, partial, splits, chunk_vec):
    f = _task_frame(rows, R, threads, vec, out_dtypes, partial, splits, chunk_vec, "aminmax", opt)
    o0_dtype, o1_dtype = f["o0_dtype"], f["o1_dtype"]
    total_chunks, tasks, per_lane = f["total_chunks"], f["tasks"], f["per_lane"]
    warps, grid = f["warps"], f["grid"]

    @T.prim_func
    def main(
        I0: T.Tensor((rows * R,), "float32"),
        O0: T.Tensor((f["o0_len"],), o0_dtype),
        O1: T.Tensor((f["o1_len"],), o1_dtype),
    ):
        with T.Kernel(grid, threads=threads) as bx:
            for tid in T.Parallel(threads):
                lane = tid % 32
                wid = tid // 32
                task = bx * warps + wid
                buf = T.alloc_local((vec,), "float32")
                if task < tasks:
                    row = _row_of(task, partial, splits)
                    base_chunk = _base_of(task, partial, splits, chunk_vec)
                    limit = _limit_of(base_chunk, partial, chunk_vec, total_chunks)
                    lo = T.alloc_var("float32")
                    hi = T.alloc_var("float32")
                    lo = FLOAT32_MAX
                    hi = -FLOAT32_MAX
                    for k in T.serial(per_lane):
                        c = lane + k * 32
                        if c < limit:
                            cg = base_chunk + c
                            for v in T.vectorized(vec):
                                buf[v] = I0[row * R + cg * vec + v]
                            for v in T.serial(vec):
                                lo = T.min(lo, buf[v])
                                hi = T.max(hi, buf[v])
                    lof = T.warp_reduce_min(lo)
                    hif = T.warp_reduce_max(hi)
                    if lane == 0:
                        O0[task] = lof
                        O1[task] = hif
    return main


def _build_task_stats(rows, R, kind, opt, threads, vec, out_dtypes, partial, splits, chunk_vec):
    f = _task_frame(rows, R, threads, vec, out_dtypes, partial, splits, chunk_vec, kind, opt)
    o0_dtype, o1_dtype = f["o0_dtype"], f["o1_dtype"]
    total_chunks, tasks, per_lane = f["total_chunks"], f["tasks"], f["per_lane"]
    warps, grid = f["warps"], f["grid"]
    denom = float(R) - (1.0 if opt["unbiased"] else 0.0)
    needs_o1 = _stats_needs_o1(kind, partial)

    @T.prim_func
    def main(
        I0: T.Tensor((rows * R,), "float32"),
        O0: T.Tensor((f["o0_len"],), o0_dtype),
        O1: T.Tensor((f["o1_len"],), o1_dtype),
    ):
        with T.Kernel(grid, threads=threads) as bx:
            for tid in T.Parallel(threads):
                lane = tid % 32
                wid = tid // 32
                task = bx * warps + wid
                buf = T.alloc_local((vec,), "float32")
                if task < tasks:
                    row = _row_of(task, partial, splits)
                    base_chunk = _base_of(task, partial, splits, chunk_vec)
                    limit = _limit_of(base_chunk, partial, chunk_vec, total_chunks)
                    origin = _stats_origin(I0, row, base_chunk, R, vec)
                    s1 = T.alloc_var("float32")
                    s1 = 0.0
                    s2 = T.alloc_var("float32")
                    s2 = 0.0
                    for k in T.serial(per_lane):
                        c = lane + k * 32
                        if c < limit:
                            cg = base_chunk + c
                            for v in T.vectorized(vec):
                                buf[v] = I0[row * R + cg * vec + v]
                            for v in T.serial(vec):
                                diff = buf[v] - origin
                                s1 = s1 + diff
                                s2 = s2 + diff * diff
                    r1 = T.warp_reduce_sum(s1)
                    r2 = T.warp_reduce_sum(s2)
                    n_f = _stats_scale(partial, R, limit, vec)
                    mean = origin + r1 / n_f
                    m2 = T.max(r2 - r1 * r1 / n_f, 0.0)
                    if lane == 0:
                        O0[task] = _shifted_o0(kind, partial, m2, mean, denom)
                        if needs_o1:
                            O1[task] = _shifted_o1(partial, m2, mean)
    return main


def _build_task_lse(rows, R, opt, threads, vec, out_dtypes, partial, splits, chunk_vec):
    f = _task_frame(rows, R, threads, vec, out_dtypes, partial, splits, chunk_vec, "logsumexp", opt)
    o0_dtype, o1_dtype = f["o0_dtype"], f["o1_dtype"]
    total_chunks, tasks, per_lane = f["total_chunks"], f["tasks"], f["per_lane"]
    warps, grid = f["warps"], f["grid"]

    @T.prim_func
    def main(
        I0: T.Tensor((rows * R,), "float32"),
        O0: T.Tensor((f["o0_len"],), o0_dtype),
        O1: T.Tensor((f["o1_len"],), o1_dtype),
    ):
        with T.Kernel(grid, threads=threads) as bx:
            for tid in T.Parallel(threads):
                lane = tid % 32
                wid = tid // 32
                task = bx * warps + wid
                buf = T.alloc_local((vec,), "float32")
                if task < tasks:
                    row = _row_of(task, partial, splits)
                    base_chunk = _base_of(task, partial, splits, chunk_vec)
                    limit = _limit_of(base_chunk, partial, chunk_vec, total_chunks)
                    m = T.alloc_var("float32")
                    m = -FLOAT32_MAX
                    for k in T.serial(per_lane):
                        c = lane + k * 32
                        if c < limit:
                            cg = base_chunk + c
                            for v in T.vectorized(vec):
                                buf[v] = I0[row * R + cg * vec + v]
                            for v in T.serial(vec):
                                m = T.max(m, buf[v])
                    gm = T.warp_reduce_max(m)
                    s = T.alloc_var("float32")
                    s = 0.0
                    for k in T.serial(per_lane):
                        c = lane + k * 32
                        if c < limit:
                            cg = base_chunk + c
                            for v in T.vectorized(vec):
                                buf[v] = I0[row * R + cg * vec + v]
                            for v in T.serial(vec):
                                s = s + T.exp(buf[v] - gm)
                    gs = T.warp_reduce_sum(s)
                    if lane == 0:
                        O0[task] = _lse_o0(partial, gm, gs)
                        if partial:
                            O1[task] = gs
    return main


def _build_task_prim(rows, R, kind, opt, threads, vec, out_dtypes, partial, splits, chunk_vec):
    if kind in _SIMPLE_KINDS:
        return _build_task_simple(rows, R, kind, opt, threads, vec, out_dtypes, partial, splits, chunk_vec)
    if kind in _ARG_KINDS:
        return _build_task_arg(rows, R, kind, opt, threads, vec, out_dtypes, partial, splits, chunk_vec)
    if kind == "aminmax":
        return _build_task_aminmax(rows, R, opt, threads, vec, out_dtypes, partial, splits, chunk_vec)
    if kind in _STATS_KINDS:
        return _build_task_stats(rows, R, kind, opt, threads, vec, out_dtypes, partial, splits, chunk_vec)
    return _build_task_lse(rows, R, opt, threads, vec, out_dtypes, partial, splits, chunk_vec)


# ---------------------------------------------------------------------------
# Stage-2 split-K combine kernels (one warp per row)
# ---------------------------------------------------------------------------


def _combine_frame(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes):
    total_chunks = R // vec
    out0_dtype = out_dtypes[0]
    out1_dtype = out_dtypes[1] if len(out_dtypes) > 1 else "float32"
    out1_len = rows if len(out_dtypes) > 1 else 1
    warps = threads // 32
    grid = ceildiv(rows, warps)
    per_lane = ceildiv(splits, 32)
    two_p = kind in _TWO_PARTIAL_KINDS
    return {
        "total_chunks": total_chunks, "out0_dtype": out0_dtype, "out1_dtype": out1_dtype,
        "out1_len": out1_len, "warps": warps, "grid": grid, "per_lane": per_lane,
        "p_len": rows * splits, "p1_len": rows * splits if two_p else 1, "two_p": two_p,
    }


def _build_combine_simple(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes):
    f = _combine_frame(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes)
    o0_dtype, o1_dtype = f["out0_dtype"], f["out1_dtype"]
    per_lane, warps, grid = f["per_lane"], f["warps"], f["grid"]
    acc_dtype, init, update, combine, out0 = _simple_combine_descriptor(kind, opt, R)

    @T.prim_func
    def main(
        P0: T.Tensor((f["p_len"],), p_dtypes[0]),
        P1: T.Tensor((f["p1_len"],), p_dtypes[1]),
        O0: T.Tensor((rows,), o0_dtype),
        O1: T.Tensor((f["out1_len"],), o1_dtype),
    ):
        with T.Kernel(grid, threads=threads) as bx:
            for tid in T.Parallel(threads):
                lane = tid % 32
                wid = tid // 32
                row = bx * warps + wid
                if row < rows:
                    base = row * splits
                    acc = T.alloc_var(acc_dtype)
                    acc = init
                    for k in T.serial(per_lane):
                        q = lane + k * 32
                        if q < splits:
                            acc = update(acc, P0[base + q])
                    s = combine(acc)
                    if lane == 0:
                        O0[row] = out0(s)
    return main


def _build_combine_arg(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes):
    f = _combine_frame(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes)
    o0_dtype, o1_dtype = f["out0_dtype"], f["out1_dtype"]
    per_lane, warps, grid = f["per_lane"], f["warps"], f["grid"]
    find_max = kind in ("argmax", "max")
    needs_o1 = _arg_needs_o1(kind, False)

    @T.prim_func
    def main(
        P0: T.Tensor((f["p_len"],), p_dtypes[0]),
        P1: T.Tensor((f["p1_len"],), p_dtypes[1]),
        O0: T.Tensor((rows,), o0_dtype),
        O1: T.Tensor((f["out1_len"],), o1_dtype),
    ):
        with T.Kernel(grid, threads=threads) as bx:
            for tid in T.Parallel(threads):
                lane = tid % 32
                wid = tid // 32
                row = bx * warps + wid
                if row < rows:
                    base = row * splits
                    best = T.alloc_var("float32")
                    bidx = T.alloc_var("int32")
                    best = _arg_init(find_max)
                    bidx = INT32_MAX
                    for k in T.serial(per_lane):
                        q = lane + k * 32
                        if q < splits:
                            cond = _arg_better(P0[base + q], best, find_max)
                            best = T.if_then_else(cond, P0[base + q], best)
                            bidx = T.if_then_else(cond, P1[base + q], bidx)
                    m = _arg_warp(best, find_max)
                    mis = _arg_mis(m, best, bidx)
                    im = T.warp_reduce_min(mis)
                    if lane == 0:
                        O0[row] = _arg_o0(kind, False, m, im)
                        if needs_o1:
                            O1[row] = _arg_o1(False, im)
    return main


def _build_combine_aminmax(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes):
    f = _combine_frame(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes)
    o0_dtype, o1_dtype = f["out0_dtype"], f["out1_dtype"]
    per_lane, warps, grid = f["per_lane"], f["warps"], f["grid"]

    @T.prim_func
    def main(
        P0: T.Tensor((f["p_len"],), p_dtypes[0]),
        P1: T.Tensor((f["p1_len"],), p_dtypes[1]),
        O0: T.Tensor((rows,), o0_dtype),
        O1: T.Tensor((f["out1_len"],), o1_dtype),
    ):
        with T.Kernel(grid, threads=threads) as bx:
            for tid in T.Parallel(threads):
                lane = tid % 32
                wid = tid // 32
                row = bx * warps + wid
                if row < rows:
                    base = row * splits
                    lo = T.alloc_var("float32")
                    hi = T.alloc_var("float32")
                    lo = FLOAT32_MAX
                    hi = -FLOAT32_MAX
                    for k in T.serial(per_lane):
                        q = lane + k * 32
                        if q < splits:
                            lo = T.min(lo, P0[base + q])
                            hi = T.max(hi, P1[base + q])
                    lof = T.warp_reduce_min(lo)
                    hif = T.warp_reduce_max(hi)
                    if lane == 0:
                        O0[row] = lof
                        O1[row] = hif
    return main


def _build_combine_stats(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes):
    f = _combine_frame(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes)
    o0_dtype, o1_dtype = f["out0_dtype"], f["out1_dtype"]
    per_lane, warps, grid = f["per_lane"], f["warps"], f["grid"]
    total_chunks = R // vec
    denom = float(R) - (1.0 if opt["unbiased"] else 0.0)
    needs_o1 = kind in ("std_mean", "var_mean")

    @T.prim_func
    def main(
        P0: T.Tensor((f["p_len"],), p_dtypes[0]),
        P1: T.Tensor((f["p1_len"],), p_dtypes[1]),
        O0: T.Tensor((rows,), o0_dtype),
        O1: T.Tensor((f["out1_len"],), o1_dtype),
    ):
        with T.Kernel(grid, threads=threads) as bx:
            for tid in T.Parallel(threads):
                lane = tid % 32
                wid = tid // 32
                row = bx * warps + wid
                if row < rows:
                    base = row * splits
                    nm = T.alloc_var("float32")
                    nm = 0.0
                    for k in T.serial(per_lane):
                        q = lane + k * 32
                        if q < splits:
                            nm = nm + _slice_n(q, chunk_vec, total_chunks, vec) * P0[base + q]
                    mean = T.warp_reduce_sum(nm) / float(R)
                    m2 = T.alloc_var("float32")
                    m2 = 0.0
                    for k in T.serial(per_lane):
                        q = lane + k * 32
                        if q < splits:
                            delta = P0[base + q] - mean
                            m2 = m2 + P1[base + q] + _slice_n(q, chunk_vec, total_chunks, vec) * delta * delta
                    tot = T.warp_reduce_sum(m2)
                    if lane == 0:
                        O0[row] = _stats_o0(kind, False, tot, mean, denom)
                        if needs_o1:
                            O1[row] = mean
    return main


def _build_combine_lse(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes):
    f = _combine_frame(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes)
    o0_dtype, o1_dtype = f["out0_dtype"], f["out1_dtype"]
    per_lane, warps, grid = f["per_lane"], f["warps"], f["grid"]

    @T.prim_func
    def main(
        P0: T.Tensor((f["p_len"],), p_dtypes[0]),
        P1: T.Tensor((f["p1_len"],), p_dtypes[1]),
        O0: T.Tensor((rows,), o0_dtype),
        O1: T.Tensor((f["out1_len"],), o1_dtype),
    ):
        with T.Kernel(grid, threads=threads) as bx:
            for tid in T.Parallel(threads):
                lane = tid % 32
                wid = tid // 32
                row = bx * warps + wid
                if row < rows:
                    base = row * splits
                    m = T.alloc_var("float32")
                    m = -FLOAT32_MAX
                    for k in T.serial(per_lane):
                        q = lane + k * 32
                        if q < splits:
                            m = T.max(m, P0[base + q])
                    gm = T.warp_reduce_max(m)
                    s = T.alloc_var("float32")
                    s = 0.0
                    for k in T.serial(per_lane):
                        q = lane + k * 32
                        if q < splits:
                            s = s + P1[base + q] * T.exp(P0[base + q] - gm)
                    gs = T.warp_reduce_sum(s)
                    if lane == 0:
                        O0[row] = gm + T.log(gs)
    return main


def _build_combine_prim(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes):
    if kind in _SIMPLE_KINDS:
        return _build_combine_simple(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes)
    if kind in _ARG_KINDS:
        return _build_combine_arg(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes)
    if kind == "aminmax":
        return _build_combine_aminmax(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes)
    if kind in _STATS_KINDS:
        return _build_combine_stats(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes)
    return _build_combine_lse(rows, R, kind, opt, threads, splits, chunk_vec, vec, p_dtypes, out_dtypes)


# ---------------------------------------------------------------------------
# Plan assembly and execution
# ---------------------------------------------------------------------------


def _make_plan(op_name, cfg, spec):
    if not isinstance(spec, dict):
        return None
    kind = spec.get("kind")
    if kind not in _ALL_KINDS:
        return None
    if list(cfg.get("input_names", [])) != ["self"]:
        return None
    if list(cfg.get("in_dtypes", [])) != ["float32"]:
        return None
    rshape = contiguous_row_shape(cfg)
    if rshape is None:
        return None
    rows, R = rshape
    out_shapes = [tuple(int(d) for d in s) for s in cfg.get("out_shapes", [])]
    out_dtypes = list(cfg.get("out_dtypes", []))
    exp_dtypes = _expected_out_dtypes(kind)
    if out_dtypes != exp_dtypes or len(out_shapes) != len(exp_dtypes):
        return None
    for shape in out_shapes:
        if max(1, prod(shape)) != rows:
            return None
    opt = _kind_options(kind, cfg, spec)
    if kind in _STATS_KINDS:
        denom = float(R) - (1.0 if opt["unbiased"] else 0.0)
        if denom <= 0.0:
            return None
    vec = _vec_for(R)
    splits, chunk_vec = _split_geometry(R, _choose_splits(rows, R, vec), vec)
    if splits > 1:
        p_dtypes = _partial_dtypes(kind, opt)
        threads1 = _pick_threads(rows, splits)
        prim1 = _build_task_prim(rows, R, kind, opt, threads1, vec, out_dtypes, True, splits, chunk_vec)
        threads2 = 128 if rows >= 16 else 64
        prim2 = _build_combine_prim(rows, R, kind, opt, threads2, splits, chunk_vec, vec, p_dtypes, out_dtypes)
        prims = [prim1, prim2]
        p_specs = [
            (rows * splits, p_dtypes[0]),
            (rows * splits if kind in _TWO_PARTIAL_KINDS else 1, p_dtypes[1]),
        ]
    else:
        threads = _pick_threads(rows, 1)
        prim = _build_task_prim(rows, R, kind, opt, threads, vec, out_dtypes, False, 1, R // vec)
        prims = [prim]
        p_specs = []
    out_specs = [(max(1, prod(shape)), dt) for shape, dt in zip(out_shapes, out_dtypes)]
    return {
        "prims": prims, "splits": splits, "p_specs": p_specs, "out_specs": out_specs,
        "chunk_vec": chunk_vec, "vec": vec,
    }


_PLAN_CACHE = {}


def get_fast_plan(op_name, cfg, fast):
    """Return a cached CUDA fast plan for ``cfg`` or ``None`` when unsupported."""
    if fast is None:
        return None
    spec = fast(cfg) if callable(fast) else fast
    if not isinstance(spec, dict):
        return None
    key = (op_name, config_key(cfg))
    if key in _PLAN_CACHE:
        return _PLAN_CACHE[key]
    plan = _make_plan(op_name, cfg, spec)
    _PLAN_CACHE[key] = plan
    return plan


def run_fast_plan(op_name, cfg, plan, inputs, assemble):
    """Execute a fast plan on CUDA and assemble the operator outputs."""
    x = inputs[cfg["input_names"][0]]
    xf = flatten_tensor(x)
    device = x.device
    outs = [alloc_slot_tensor(Slot(n, dt), device) for n, dt in plan["out_specs"]]
    outs_kernel = list(outs)
    if len(outs) == 1:
        outs_kernel.append(torch.empty(1, dtype=torch.float32, device=device))
    key_base = (
        config_key(cfg) + "|" + op_name + "|fast_"
        + str(plan["splits"]) + "_" + str(plan["chunk_vec"]) + "_" + str(plan["vec"]) + "|"
    )
    if plan["splits"] <= 1:
        kernel = compile_prim_func(op_name, key_base + "0|cuda", plan["prims"][0], "cuda")
        kernel(xf, *outs_kernel)
        return assemble(inputs, cfg, outs)
    ps = [alloc_slot_tensor(Slot(n, dt), device) for n, dt in plan["p_specs"]]
    k1 = compile_prim_func(op_name, key_base + "0|cuda", plan["prims"][0], "cuda")
    k2 = compile_prim_func(op_name, key_base + "1|cuda", plan["prims"][1], "cuda")
    k1(xf, *ps)
    k2(*ps, *outs_kernel)
    return assemble(inputs, cfg, outs)


__all__ = [
    "contiguous_row_shape",
    "get_fast_plan",
    "run_fast_plan",
]
