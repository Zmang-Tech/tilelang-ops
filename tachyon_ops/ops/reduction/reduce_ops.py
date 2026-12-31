"""Scalar, index and statistical reductions (all/any, sum/mean/prod, amax/amin,
argmax/argmin, max/min(dim), aminmax, count_nonzero, nansum, logsumexp, norms,
std/var/std_mean/var_mean and trace)."""

import torch
import tilelang.language as T

from .core import (
    FLOAT32_MAX,
    aten,
    layout_from_cfg,
    reduce_config,
    register_flat_op,
)


def _randn(device, shape):
    return torch.randn(tuple(int(d) for d in shape), dtype=torch.float32, device=device)


def _make_nan_input(device, cfg):
    x = _randn(device, cfg["shape"])
    flat = x.view(-1)
    flat[0] = float("nan")
    if flat.numel() > 1:
        flat[-1] = float("nan")
    return x


def _make_sparse_input(device, cfg):
    x = _randn(device, cfg["shape"])
    x[x.abs() < 0.7] = 0.0
    return {"self": x}


# ---------------------------------------------------------------------------
# Generic single-accumulator reduction macro
# ---------------------------------------------------------------------------


def _reduce1_macro(cfg, acc_dtype, init, update, finalize):
    layout = layout_from_cfg(cfg)
    n_out = layout.n_out
    R = layout.R
    threads = int(cfg["threads"])
    base_off = layout.base_off
    red_off = layout.red_off

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < n_out:
            acc = T.alloc_var(acc_dtype)
            acc = init
            for r in T.serial(R):
                v = I0[base_off(j) + red_off(r)]
                acc = update(acc, v, r)
            O0[j] = finalize(acc, R)

    return body


def _upd_add(acc, v, r):
    return acc + v


def _upd_mul(acc, v, r):
    return acc * v


def _upd_max(acc, v, r):
    return T.max(acc, v)


def _upd_min(acc, v, r):
    return T.min(acc, v)


def _upd_nansum(acc, v, r):
    return acc + T.if_then_else(T.isnan(v), 0.0, v)


def _upd_count_nz(acc, v, r):
    return acc + T.if_then_else(v != 0.0, 1, 0)


def _upd_any(acc, v, r):
    return acc + T.if_then_else(v, 1, 0)


def _upd_all(acc, v, r):
    return acc + T.if_then_else(v, 0, 1)


def _ident(acc, R):
    return acc


def _norm_macro(cfg):
    p = float(cfg.get("ord", cfg.get("p", 2.0)))
    init, update, finalize, acc_dtype = _norm_callbacks(p)
    return _reduce1_macro(cfg, acc_dtype, init, update, finalize)


def _norm_callbacks(p):
    """(init, update, finalize, acc_dtype) for an ord-p vector norm reduction."""
    if p == 2.0:
        return (
            0.0,
            lambda acc, v, r: acc + v * v,
            lambda acc, R: T.sqrt(acc),
            "float32",
        )
    if p == 1.0:
        return (
            0.0,
            lambda acc, v, r: acc + T.abs(v),
            lambda acc, R: acc,
            "float32",
        )
    if p == float("inf"):
        return (
            0.0,
            lambda acc, v, r: T.max(acc, T.abs(v)),
            lambda acc, R: acc,
            "float32",
        )
    if p == float("-inf"):
        return (
            FLOAT32_MAX,
            lambda acc, v, r: T.min(acc, T.abs(v)),
            lambda acc, R: acc,
            "float32",
        )
    if p == 0.0:
        return (
            0,
            lambda acc, v, r: acc + T.if_then_else(T.abs(v) > 0.0, 1, 0),
            lambda acc, R: T.cast(acc, "float32"),
            "int32",
        )
    inv = 1.0 / float(p)
    return (
        0.0,
        lambda acc, v, r: acc + T.pow(T.abs(v), float(p)),
        lambda acc, R: T.pow(acc, inv),
        "float32",
    )


# ---------------------------------------------------------------------------
# all / any
# ---------------------------------------------------------------------------


def _make_bool_input(forced_first):
    def make_inputs(device, cfg):
        x = torch.rand(tuple(int(d) for d in cfg["shape"]), device=device) > 0.3
        x.view(-1)[0] = forced_first
        return {"self": x}

    return make_inputs


register_flat_op(
    "tachyon_all",
    reduce_config((3, 4, 5), dims=None, in_dtype="bool", out_dtype="bool"),
    _make_bool_input(False),
    lambda inputs, cfg: aten("all", None, inputs["self"]),
    lambda c: _reduce1_macro(c, "int32", 0, _upd_all, lambda acc, R: acc == 0),
    notes="Full reduction (default overload); input forces a False element so all() is False.",
)

register_flat_op(
    "tachyon_any",
    reduce_config((3, 4, 5), dims=None, in_dtype="bool", out_dtype="bool"),
    _make_bool_input(True),
    lambda inputs, cfg: aten("any", None, inputs["self"]),
    lambda c: _reduce1_macro(c, "int32", 0, _upd_any, lambda acc, R: acc > 0),
    notes="Full reduction (default overload); input forces a True element so any() is True.",
)


# ---------------------------------------------------------------------------
# sum / mean / prod / nansum / count_nonzero
# ---------------------------------------------------------------------------

register_flat_op(
    "tachyon_sum",
    reduce_config((3, 4, 5), dims=[1], keepdim=False, out_dtype="float32"),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("sum", "dim_IntList", inputs["self"], [1], False),
    lambda c: _reduce1_macro(c, "float32", 0.0, _upd_add, _ident),
    fast={"kind": "sum"},
    notes="Canonical dim_IntList overload: sum over dim=1 keepdim=False.",
)

register_flat_op(
    "tachyon_mean",
    reduce_config((2, 3, 4), dims=None, keepdim=False, out_dtype="float32"),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("mean", None, inputs["self"]),
    lambda c: _reduce1_macro(
        c, "float32", 0.0, _upd_add, lambda acc, R: acc / float(R)
    ),
    fast={"kind": "mean"},
    notes="Default full-reduction overload (dim=None) returning a 0-d tensor.",
)

register_flat_op(
    "tachyon_prod",
    reduce_config((2, 3, 4), dims=None, keepdim=False, out_dtype="float32"),
    lambda device, cfg: {
        "self": torch.rand(tuple(int(d) for d in cfg["shape"]), device=device) + 0.5
    },
    lambda inputs, cfg: aten("prod", None, inputs["self"]),
    lambda c: _reduce1_macro(c, "float32", 1.0, _upd_mul, _ident),
    fast={"kind": "prod"},
    notes="Default full-reduction overload; inputs in [0.5, 1.5) keep the product modest.",
)

register_flat_op(
    "tachyon_nansum",
    reduce_config((3, 4), dims=None, keepdim=False, out_dtype="float32"),
    lambda device, cfg: {"self": _make_nan_input(device, cfg)},
    lambda inputs, cfg: aten("nansum", None, inputs["self"], None, False),
    lambda c: _reduce1_macro(c, "float32", 0.0, _upd_nansum, _ident),
    fast={"kind": "nansum"},
    notes="Full reduction (dim=None, keepdim=False) with NaNs in the input; NaNs are skipped.",
)

register_flat_op(
    "tachyon_count_nonzero",
    reduce_config((3, 4, 5), dims=[1], keepdim=False, out_dtype="int64"),
    _make_sparse_input,
    lambda inputs, cfg: aten("count_nonzero", "dim_IntList", inputs["self"], [1]),
    lambda c: _reduce1_macro(
        c, "int32", 0, _upd_count_nz, lambda acc, R: T.cast(acc, "int64")
    ),
    fast={"kind": "count_nonzero"},
    notes="Canonical dim_IntList overload (dim=[1]); input contains ~38% exact zeros.",
)


# ---------------------------------------------------------------------------
# amax / amin / aminmax
# ---------------------------------------------------------------------------

register_flat_op(
    "tachyon_amax",
    reduce_config((3, 4, 5), dims=[1], keepdim=False, out_dtype="float32"),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("amax", None, inputs["self"], [1], False),
    lambda c: _reduce1_macro(c, "float32", -FLOAT32_MAX, _upd_max, _ident),
    fast={"kind": "amax"},
    notes="Canonical overload with dim=[1], keepdim=False.",
)

register_flat_op(
    "tachyon_amin",
    reduce_config((3, 4, 5), dims=[1], keepdim=False, out_dtype="float32"),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("amin", None, inputs["self"], [1], False),
    lambda c: _reduce1_macro(c, "float32", FLOAT32_MAX, _upd_min, _ident),
    fast={"kind": "amin"},
    notes="Canonical overload with dim=[1], keepdim=False.",
)


def _aminmax_macro(cfg):
    layout = layout_from_cfg(cfg)
    n_out = layout.n_out
    R = layout.R
    threads = int(cfg["threads"])
    base_off = layout.base_off
    red_off = layout.red_off

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < n_out:
            lo = T.alloc_var("float32")
            hi = T.alloc_var("float32")
            lo = FLOAT32_MAX
            hi = -FLOAT32_MAX
            for r in T.serial(R):
                v = I0[base_off(j) + red_off(r)]
                lo = T.min(lo, v)
                hi = T.max(hi, v)
            O0[j] = lo
            O1[j] = hi

    return body


register_flat_op(
    "tachyon_aminmax",
    reduce_config(
        (3, 4),
        dims=None,
        keepdim=False,
        out_shapes=[[], []],
        out_dtypes=["float32", "float32"],
    ),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("aminmax", None, inputs["self"]),
    _aminmax_macro,
    fast={"kind": "aminmax"},
    notes="Default full reduction (dim=None) returning (min, max) as two 0-d tensors.",
)


# ---------------------------------------------------------------------------
# argmax / argmin / max(dim) / min(dim)
# ---------------------------------------------------------------------------


def _arg_macro(cfg, find_max, want_values):
    layout = layout_from_cfg(cfg)
    n_out = layout.n_out
    R = layout.R
    threads = int(cfg["threads"])
    base_off = layout.base_off
    red_off = layout.red_off
    init = -FLOAT32_MAX if find_max else FLOAT32_MAX

    def better(v, best):
        return v > best if find_max else v < best

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < n_out:
            best = T.alloc_var("float32")
            bidx = T.alloc_var("int32")
            best = init
            bidx = 0
            for r in T.serial(R):
                v = I0[base_off(j) + red_off(r)]
                nbest = T.max(best, v) if find_max else T.min(best, v)
                bidx = T.if_then_else(better(v, best), r, bidx)
                best = nbest
            if want_values:
                O0[j] = best
                O1[j] = T.cast(bidx, "int64")
            else:
                O0[j] = T.cast(bidx, "int64")

    return body


register_flat_op(
    "tachyon_argmax",
    reduce_config((3, 4, 5), dims=[1], keepdim=False, out_dtype="int64"),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("argmax", None, inputs["self"], 1, False),
    lambda c: _arg_macro(c, True, False),
    fast={"kind": "argmax"},
    notes="dim=1 keepdim=False; continuous random input avoids ties (first index on ties).",
)

register_flat_op(
    "tachyon_argmin",
    reduce_config((3, 4, 5), dims=[1], keepdim=False, out_dtype="int64"),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("argmin", None, inputs["self"], 1, False),
    lambda c: _arg_macro(c, False, False),
    fast={"kind": "argmin"},
    notes="dim=1 keepdim=False; continuous random input avoids ties (first index on ties).",
)

register_flat_op(
    "tachyon_max",
    reduce_config(
        (3, 4, 5),
        dims=[1],
        keepdim=False,
        out_shapes=[[3, 5], [3, 5]],
        out_dtypes=["float32", "int64"],
    ),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("max", "dim", inputs["self"], 1, False),
    lambda c: _arg_macro(c, True, True),
    fast={"kind": "max"},
    notes="Canonical max.dim variant: dim=1 keepdim=False returning (values, indices).",
)

register_flat_op(
    "tachyon_min",
    reduce_config(
        (3, 4, 5),
        dims=[1],
        keepdim=False,
        out_shapes=[[3, 5], [3, 5]],
        out_dtypes=["float32", "int64"],
    ),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("min", "dim", inputs["self"], 1, False),
    lambda c: _arg_macro(c, False, True),
    fast={"kind": "min"},
    notes="Canonical min.dim variant: dim=1 keepdim=False returning (values, indices).",
)


# ---------------------------------------------------------------------------
# logsumexp
# ---------------------------------------------------------------------------


def _logsumexp_macro(cfg):
    layout = layout_from_cfg(cfg)
    n_out = layout.n_out
    R = layout.R
    threads = int(cfg["threads"])
    base_off = layout.base_off
    red_off = layout.red_off

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < n_out:
            m = T.alloc_var("float32")
            m = -FLOAT32_MAX
            for r in T.serial(R):
                v = I0[base_off(j) + red_off(r)]
                m = T.max(m, v)
            s = T.alloc_var("float32")
            s = 0.0
            for r in T.serial(R):
                s = s + T.exp(I0[base_off(j) + red_off(r)] - m)
            O0[j] = m + T.log(s)

    return body


register_flat_op(
    "tachyon_logsumexp",
    reduce_config((3, 4, 5), dims=[1], keepdim=False, out_dtype="float32"),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("logsumexp", None, inputs["self"], [1], False),
    _logsumexp_macro,
    fast={"kind": "logsumexp"},
    notes="dim=[1] keepdim=False; numerically stable two-pass max + sum-exp.",
)


# ---------------------------------------------------------------------------
# linalg_vector_norm / norm
# ---------------------------------------------------------------------------

register_flat_op(
    "tachyon_linalg_vector_norm",
    reduce_config((3, 4, 5), dims=None, keepdim=False, out_dtype="float32", ord=2.0),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten(
        "linalg_vector_norm", None, inputs["self"], 2.0, None, False, dtype=None
    ),
    _norm_macro,
    fast={"kind": "norm", "p_key": "ord"},
    notes="Default canonical case: ord=2, dim=None (full vector norm), keepdim=False.",
)

register_flat_op(
    "tachyon_norm",
    reduce_config((2, 3, 4), dims=None, keepdim=False, out_dtype="float32", p=2.0),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("norm", "Scalar", inputs["self"], 2.0),
    _norm_macro,
    fast={"kind": "norm", "p_key": "p"},
    notes="Canonical norm.Scalar overload (p=2) full reduction over all dims.",
)


# ---------------------------------------------------------------------------
# std / var / std_mean / var_mean
# ---------------------------------------------------------------------------


def _stats_macro(cfg, kind):
    layout = layout_from_cfg(cfg)
    n_out = layout.n_out
    R = layout.R
    threads = int(cfg["threads"])
    base_off = layout.base_off
    red_off = layout.red_off
    correction = 1.0 if cfg["unbiased"] else 0.0
    denom = float(R) - correction

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < n_out:
            s = T.alloc_var("float32")
            s = 0.0
            for r in T.serial(R):
                s = s + I0[base_off(j) + red_off(r)]
            mean = s / float(R)
            ss = T.alloc_var("float32")
            ss = 0.0
            for r in T.serial(R):
                d = I0[base_off(j) + red_off(r)] - mean
                ss = ss + d * d
            var = ss / denom
            std = T.sqrt(var)
            if kind == "std":
                O0[j] = std
            elif kind == "var":
                O0[j] = var
            elif kind == "std_mean":
                O0[j] = std
                O1[j] = mean
            else:
                O0[j] = var
                O1[j] = mean

    return body


for _name, _kind in (("tachyon_std", "std"), ("tachyon_var", "var")):
    register_flat_op(
        _name,
        reduce_config(
            (2, 3, 4), dims=None, keepdim=False, out_dtype="float32", unbiased=True
        ),
        lambda device, cfg: {"self": _randn(device, cfg["shape"])},
        (lambda nm: lambda inputs, cfg: aten(nm, None, inputs["self"], True))(_kind),
        (lambda kd: lambda c: _stats_macro(c, kd))(_kind),
        fast={"kind": _kind},
        notes="Default full-reduction overload with unbiased=True (correction=1).",
    )

for _name, _kind in (("tachyon_std_mean", "std_mean"), ("tachyon_var_mean", "var_mean")):
    register_flat_op(
        _name,
        reduce_config(
            (2, 3, 4),
            dims=None,
            keepdim=False,
            unbiased=True,
            out_shapes=[[], []],
            out_dtypes=["float32", "float32"],
        ),
        lambda device, cfg: {"self": _randn(device, cfg["shape"])},
        (lambda nm: lambda inputs, cfg: aten(nm, None, inputs["self"], True))(_kind),
        (lambda kd: lambda c: _stats_macro(c, kd))(_kind),
        fast={"kind": _kind},
        notes="Default full-reduction overload with unbiased=True returning (std/var, mean).",
    )


# ---------------------------------------------------------------------------
# trace
# ---------------------------------------------------------------------------


def _trace_macro(cfg):
    H, W = (int(d) for d in cfg["shape"])
    k_len = min(H, W)
    threads = int(cfg["threads"])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j == 0:
            acc = T.alloc_var("float32")
            acc = 0.0
            for k in T.serial(k_len):
                acc = acc + I0[k * W + k]
            O0[0] = acc

    return body


register_flat_op(
    "tachyon_trace",
    reduce_config((5, 7), dims=None, keepdim=False, out_dtype="float32", work=1),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("trace", None, inputs["self"]),
    _trace_macro,
    notes="Rectangular 5x7 matrix: sums min(H, W)=5 diagonal elements.",
)
