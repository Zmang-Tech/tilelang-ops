"""Prefix scans, running extrema and renormalisation.

Covers cumsum/cumsum_, cumprod/cumprod_, cummax, cummin, logcumsumexp,
renorm and renorm_.  Canonical test cases reduce along dim=1 of a
(3, 4, 5) tensor; in-place variants write into the input slot buffer.
"""

import torch
import tilelang.language as T

from ...naming import strip_op_prefix
from .core import (
    FLOAT32_MAX,
    AxisLayout,
    ChainLayout,
    aten,
    base_config,
    chain_from_cfg,
    register_flat_op,
)


def _randn(device, shape):
    return torch.randn(tuple(int(d) for d in shape), dtype=torch.float32, device=device)


def _uniform(device, shape, lo=-1.5, hi=1.5):
    n = tuple(int(d) for d in shape)
    return torch.rand(n, dtype=torch.float32, device=device) * (hi - lo) + lo


def _scan_cfg(shape, dim, out_shapes, out_dtypes, **extra):
    ch = ChainLayout(shape, dim)
    return base_config(
        shape,
        out_shapes=out_shapes,
        out_dtypes=out_dtypes,
        work=ch.n_chains,
        dim=int(dim),
        **extra,
    )


# ---------------------------------------------------------------------------
# cumsum / cumprod (out-of-place and in-place)
# ---------------------------------------------------------------------------


def _cum_scan_macro(cfg, is_prod, inplace):
    ch = chain_from_cfg(cfg)
    n_chains = ch.n_chains
    R = ch.R
    inner = ch.inner
    threads = int(cfg["threads"])
    chain_base = ch.chain_base
    init = 1.0 if is_prod else 0.0

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        c = bx * threads + tid
        if c < n_chains:
            base = chain_base(c)
            acc = T.alloc_var("float32")
            acc = init
            for k in T.serial(R):
                idx = base + k * inner
                v = I0[idx]
                if is_prod:
                    acc = acc * v
                else:
                    acc = acc + v
                if inplace:
                    I0[idx] = acc
                else:
                    O0[idx] = acc

    return body


for _name, _is_prod, _inplace, _dim in (
    ("tachyon_cumsum", False, False, 1),
    ("tachyon_cumsum_", False, True, 1),
    ("tachyon_cumprod", True, False, 1),
    ("tachyon_cumprod_", True, True, 1),
):
    _shape = (3, 4, 5)
    _cfg = _scan_cfg(
        _shape,
        _dim,
        out_shapes=[] if _inplace else [tuple(_shape)],
        out_dtypes=[] if _inplace else ["float32"],
        inplace=bool(_inplace),
        prod=bool(_is_prod),
    )
    if _is_prod:
        _in = lambda device, cfg: {"self": _uniform(device, cfg["shape"])}
    else:
        _in = lambda device, cfg: {"self": _randn(device, cfg["shape"])}
    register_flat_op(
        _name,
        _cfg,
        _in,
        (lambda nm: lambda inputs, cfg: aten(strip_op_prefix(nm), None, inputs["self"], 1))(_name),
        (lambda ip, pr: lambda c: _cum_scan_macro(c, pr, ip))(_inplace, _is_prod),
        inplace=bool(_inplace),
        notes=(
            "Canonical cumsum/cumprod along dim=1 of (3,4,5)."
            if not _inplace
            else "In-place variant along dim=1; kernel writes back into the input slot."
        ),
    )


# ---------------------------------------------------------------------------
# cummax / cummin
# ---------------------------------------------------------------------------


def _cum_extreme_macro(cfg, find_max):
    ch = chain_from_cfg(cfg)
    n_chains = ch.n_chains
    R = ch.R
    inner = ch.inner
    threads = int(cfg["threads"])
    chain_base = ch.chain_base
    init = -FLOAT32_MAX if find_max else FLOAT32_MAX

    def better(v, best):
        return v > best if find_max else v < best

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        c = bx * threads + tid
        if c < n_chains:
            base = chain_base(c)
            best = T.alloc_var("float32")
            bidx = T.alloc_var("int32")
            best = init
            bidx = 0
            for k in T.serial(R):
                idx = base + k * inner
                v = I0[idx]
                if better(v, best):
                    best = v
                    bidx = k
                O0[idx] = best
                O1[idx] = T.cast(bidx, "int64")

    return body


for _name, _find_max in (("tachyon_cummax", True), ("tachyon_cummin", False)):
    _shape = (3, 4, 5)
    register_flat_op(
        _name,
        _scan_cfg(
            _shape,
            1,
            out_shapes=[tuple(_shape), tuple(_shape)],
            out_dtypes=["float32", "int64"],
        ),
        lambda device, cfg: {"self": _randn(device, cfg["shape"])},
        (lambda nm: lambda inputs, cfg: aten(strip_op_prefix(nm), None, inputs["self"], 1))(_name),
        (lambda fm: lambda c: _cum_extreme_macro(c, fm))(_find_max),
        notes="dim=1 on (3,4,5); returns (values, indices), first occurrence on ties.",
    )


# ---------------------------------------------------------------------------
# logcumsumexp
# ---------------------------------------------------------------------------


def _logcumsumexp_macro(cfg):
    ch = chain_from_cfg(cfg)
    n_chains = ch.n_chains
    R = ch.R
    inner = ch.inner
    threads = int(cfg["threads"])
    chain_base = ch.chain_base

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        c = bx * threads + tid
        if c < n_chains:
            base = chain_base(c)
            for j in T.serial(R):
                m = T.alloc_var("float32")
                m = -FLOAT32_MAX
                for i in T.serial(R):
                    if i <= j:
                        m = T.max(m, I0[base + i * inner])
                s = T.alloc_var("float32")
                s = 0.0
                for i in T.serial(R):
                    if i <= j:
                        s = s + T.exp(I0[base + i * inner] - m)
                O0[base + j * inner] = m + T.log(s)

    return body


register_flat_op(
    "tachyon_logcumsumexp",
    _scan_cfg((3, 4, 5), 1, out_shapes=[(3, 4, 5)], out_dtypes=["float32"]),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("logcumsumexp", None, inputs["self"], 1),
    _logcumsumexp_macro,
    notes="dim=1 on (3,4,5); per-prefix stable max + sum-exp.",
)


# ---------------------------------------------------------------------------
# renorm / renorm_
# ---------------------------------------------------------------------------


def _renorm_macro(cfg, inplace):
    shape = tuple(int(d) for d in cfg["shape"])
    dim = int(cfg["dim"])
    other_dims = tuple(d for d in range(len(shape)) if d != dim)
    layout = AxisLayout(shape, dims=list(other_dims), keepdim=True)
    n_slices = shape[dim]
    R = layout.R
    threads = int(cfg["threads"])
    base_off = layout.base_off
    red_off = layout.red_off
    p = float(cfg["p"])
    maxnorm = float(cfg["maxnorm"])
    is_l2 = p == 2.0
    inv_p = 1.0 / p

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        s = bx * threads + tid
        if s < n_slices:
            base = base_off(s)
            acc = T.alloc_var("float32")
            acc = 0.0
            for r in T.serial(R):
                x = I0[base + red_off(r)]
                if is_l2:
                    acc = acc + x * x
                else:
                    acc = acc + T.pow(T.abs(x), p)
            nrm = T.alloc_var("float32")
            if is_l2:
                nrm = T.sqrt(acc)
            else:
                nrm = T.pow(acc, inv_p)
            fac = T.if_then_else(nrm > maxnorm, maxnorm / nrm, 1.0)
            for r in T.serial(R):
                idx = base + red_off(r)
                y = I0[idx] * fac
                if inplace:
                    I0[idx] = y
                else:
                    O0[idx] = y

    return body


for _name, _inplace in (("tachyon_renorm", False), ("tachyon_renorm_", True)):
    _shape = (3, 4, 5)
    _dim = 1
    register_flat_op(
        _name,
        base_config(
            _shape,
            out_shapes=[] if _inplace else [tuple(_shape)],
            out_dtypes=[] if _inplace else ["float32"],
            work=_shape[_dim],
            dim=_dim,
            p=2.0,
            maxnorm=1.0,
            inplace=bool(_inplace),
        ),
        lambda device, cfg: {"self": _randn(device, cfg["shape"])},
        (lambda nm: lambda inputs, cfg: aten(strip_op_prefix(nm), None, inputs["self"], 2.0, 1, 1.0))(
            _name
        ),
        (lambda ip: lambda c: _renorm_macro(c, ip))(_inplace),
        inplace=bool(_inplace),
        notes=(
            "renorm(p=2, dim=1, maxnorm=1.0): ATen normalises each sub-tensor fixed at"
            " coordinate dim (p-norm over all other dims), scaling by maxnorm/norm when"
            " norm > maxnorm; one thread owns each slice so in-place renorm_ is race-free."
        ),
    )
