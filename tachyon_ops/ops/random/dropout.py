"""Dropout-family operators (random family, CUDA + CANN)."""

from __future__ import annotations

import math

import torch
import tilelang.language as T

from tachyon_ops.common import unflatten_tensor
from tachyon_ops.flat import Slot
from tachyon_ops.registry import compare_values

from .core import (
    ALPHA_DROPOUT_ALPHA,
    DEFAULT_SEED,
    U_ONE_MINUS,
    build_random_case,
    check_meta,
    close,
    flat64,
    numel_of,
    ref_tensor,
    shape_of,
    tl_dtype,
)


def _cfg(**kw):
    cfg = {"seed": DEFAULT_SEED, "threads": 256}
    cfg.update(kw)
    return cfg


def _pattern_tensor(pattern, shape, device, dtype=torch.float32):
    n = 1
    for d in shape:
        n *= int(d)
    pat = torch.tensor(pattern, dtype=dtype, device=device)
    return pat.repeat(n // len(pattern)).reshape(shape)


# ---------------------------------------------------------------------------
# Comparators
# ---------------------------------------------------------------------------


def compare_dropout(actual, expected, cfg):
    ok, msg = check_meta(actual, ref_tensor(expected))
    if not ok:
        return False, msg
    p = float(cfg["p"])
    train = bool(cfg["train"])
    if (not train) or p <= 0.0:
        return compare_values(actual, expected["aten"], (1e-6, 1e-6))
    if p >= 1.0:
        if float(actual.abs().max().item()) != 0.0:
            return False, f"dropout p=1 produced non-zero max {float(actual.abs().max()):.4g}"
        return True, "p=1 -> all zeros"
    xa = flat64(actual)
    xf = flat64(expected["x"])
    scale = 1.0 / (1.0 - p)
    keep_val = xf * scale
    is_zero = xa.abs() <= 1e-7
    is_keep = torch.abs(xa - keep_val) <= 1e-5 * keep_val.abs().clamp_min(1.0)
    bad = ~(is_zero | is_keep)
    if bad.any():
        i = int(torch.nonzero(bad)[0].item())
        return False, f"{int(bad.sum())} elements are neither 0 nor x/(1-p); e.g. idx {i}: actual {xa[i]:.6g}, x {xf[i]:.6g}, keep {keep_val[i]:.6g}"
    keep_frac = float(is_keep.to(torch.float64).mean())
    exp_frac = 1.0 - p
    n = xa.numel()
    tol = max(0.06, 6.0 * math.sqrt(p * (1.0 - p) / n))
    if not close(keep_frac, exp_frac, tol):
        return False, f"keep ratio {keep_frac:.4f} vs expected {exp_frac:.4f} (tol {tol:.3g})"
    return True, f"n={n} keep_ratio={keep_frac:.4f} (exp {exp_frac:.3f}); values either 0 or x/(1-p)"


def compare_alpha_dropout(actual, expected, cfg):
    ok, msg = check_meta(actual, ref_tensor(expected))
    if not ok:
        return False, msg
    p = float(cfg["p"])
    train = bool(cfg["train"])
    if (not train) or p <= 0.0:
        return compare_values(actual, expected["aten"], (1e-6, 1e-6))
    if p >= 1.0:
        if float(actual.abs().max().item()) != 0.0:
            return False, f"alpha_dropout p=1 produced non-zero max {float(actual.abs().max()):.4g}"
        return True, "p=1 -> all zeros"
    xa = flat64(actual)
    xf = flat64(expected["x"])
    alpha = ALPHA_DROPOUT_ALPHA
    a = 1.0 / math.sqrt((alpha * alpha * p + 1.0) * (1.0 - p))
    keep_val = a * (xf - alpha * p)
    drop_val = alpha * a * (1.0 - p)
    is_keep = torch.abs(xa - keep_val) <= 2e-4 * keep_val.abs().clamp_min(1.0)
    is_drop = torch.abs(xa - drop_val) <= 2e-4 * max(1.0, abs(drop_val))
    bad = ~(is_keep | is_drop)
    if bad.any():
        i = int(torch.nonzero(bad)[0].item())
        return False, f"{int(bad.sum())} elements match neither alpha-dropout branch; idx {i}: actual {xa[i]:.6g}, keep {keep_val[i]:.6g}, drop {drop_val:.6g}"
    drop_frac = float(is_drop.to(torch.float64).mean())
    n = xa.numel()
    tol = max(0.06, 6.0 * math.sqrt(p * (1.0 - p) / n))
    if not close(drop_frac, p, tol):
        return False, f"drop ratio {drop_frac:.4f} vs expected {p:.4f} (tol {tol:.3g})"
    return True, f"n={n} drop_ratio={drop_frac:.4f} (exp {p:.3f}); a={a:.5f} keep/drop branches verified"


def compare_native_dropout(actual, expected, cfg):
    if not isinstance(actual, (tuple, list)) or len(actual) != 2:
        return False, f"expected (output, mask) tuple, got {type(actual).__name__}"
    out_ref, mask_ref = expected["aten"]
    out, mask = actual[0], actual[1]
    ok, msg = check_meta(out, out_ref, "output")
    if not ok:
        return False, msg
    ok, msg = check_meta(mask, mask_ref, "mask")
    if not ok:
        return False, msg
    p = float(cfg["p"])
    train = bool(cfg["train"]) if cfg.get("train") is not None else False
    if (not train) or p <= 0.0:
        ok1, m1 = compare_values(out, out_ref, (1e-6, 1e-6))
        ok2, m2 = compare_values(mask, mask_ref, (1e-6, 1e-6))
        if not (ok1 and ok2):
            return False, f"deterministic branch mismatch: out={m1}; mask={m2}"
        return True, "train=False/p=0: out=x, mask all True"
    if p >= 1.0:
        if float(out.abs().max().item()) != 0.0 or bool(mask.any().item()):
            return False, "p=1 should give zero output and all-False mask"
        return True, "p=1 -> zeros and all-False mask"
    xf = flat64(expected["x"])
    of = flat64(out)
    mf = mask.detach().cpu().reshape(-1).to(torch.bool)
    scale = 1.0 / (1.0 - p)
    want = torch.where(mf, xf * scale, torch.zeros_like(xf))
    if not torch.allclose(of, want, rtol=1e-5, atol=1e-5):
        diff = (of - want).abs()
        i = int(diff.argmax().item())
        return False, f"out != where(mask, x/(1-p), 0): max diff {float(diff.max()):.3g} at {i} (out {of[i]:.5g}, want {want[i]:.5g})"
    keep_frac = float(mf.to(torch.float64).mean())
    exp_frac = 1.0 - p
    n = mf.numel()
    tol = max(0.06, 6.0 * math.sqrt(p * (1.0 - p) / n))
    if not close(keep_frac, exp_frac, tol):
        return False, f"mask keep ratio {keep_frac:.4f} vs expected {exp_frac:.4f} (tol {tol:.3g})"
    return True, f"n={n} mask_keep={keep_frac:.4f} (exp {exp_frac:.3f}); mask is bool and out=x*mask/(1-p)"


def compare_rrelu_out(actual, expected, cfg):
    ok, msg = check_meta(actual, ref_tensor(expected))
    if not ok:
        return False, msg
    xf = flat64(expected["x"])
    xa = flat64(actual)
    lower = float(cfg["lower"])
    upper = float(cfg["upper"])
    training = bool(cfg["training"])
    span = upper - lower
    if training and span > 1e-6:
        pos = xf >= 0.0
        if not torch.allclose(xa[pos], xf[pos], rtol=1e-6, atol=1e-6):
            return False, "rrelu training: non-negative inputs must pass through unchanged"
        neg = ~pos
        if not neg.any():
            return False, "test pattern has no negative input"
        ratio = xa[neg] / xf[neg]
        if bool((ratio < lower - 1e-5).any()) or bool((ratio > upper + 1e-5).any()):
            return False, f"rrelu training: negative slope outside [{lower}, {upper}]: min {float(ratio.min()):.5f} max {float(ratio.max()):.5f}"
        lo_cov = float(ratio.min()) < lower + 0.15 * span
        hi_cov = float(ratio.max()) > upper - 0.15 * span
        if not (lo_cov and hi_cov):
            return False, f"rrelu noise range poorly covered: [{float(ratio.min()):.5f}, {float(ratio.max()):.5f}] vs [{lower}, {upper}]"
        return True, f"neg_slope range=[{float(ratio.min()):.4f},{float(ratio.max()):.4f}] in [{lower},{upper}]; positives unchanged"
    slope = 0.5 * (lower + upper)
    want = torch.where(xf >= 0.0, xf, xf * slope)
    if not torch.allclose(xa, want, rtol=1e-6, atol=1e-6):
        diff = (xa - want).abs()
        return False, f"rrelu eval mismatch: max diff {float(diff.max()):.3g}"
    return True, f"eval branch: negative slope {slope:.4f} applied exactly"


def compare_rrelu_functional(actual, expected, cfg):
    if not isinstance(actual, (tuple, list)) or len(actual) != 2:
        return False, f"expected (output, noise) tuple, got {type(actual).__name__}"
    out_ref, noise_ref = expected["aten"]
    out, noise_out = actual[0], actual[1]
    ok, msg = check_meta(out, out_ref, "output")
    if not ok:
        return False, msg
    ok, msg = check_meta(noise_out, noise_ref, "noise")
    if not ok:
        return False, msg
    xf = flat64(expected["x"])
    of = flat64(out)
    nf = flat64(noise_out)
    lower = float(cfg["lower"])
    upper = float(cfg["upper"])
    training = bool(cfg["training"])
    span = upper - lower
    if training and span > 1e-6:
        pos = xf >= 0.0
        if not torch.allclose(nf[pos], torch.ones_like(nf[pos]), rtol=0.0, atol=1e-6):
            return False, "rrelu training: noise for non-negative inputs must be 1.0"
        neg = ~pos
        if bool((nf[neg] < lower - 1e-5).any()) or bool((nf[neg] > upper + 1e-5).any()):
            return False, f"rrelu noise outside [{lower},{upper}]: min {float(nf[neg].min()):.5f} max {float(nf[neg].max()):.5f}"
        if not (float(nf[neg].min()) < lower + 0.15 * span and float(nf[neg].max()) > upper - 0.15 * span):
            return False, f"rrelu noise range poorly covered: [{float(nf[neg].min()):.5f}, {float(nf[neg].max()):.5f}]"
        want = xf * nf
        if not torch.allclose(of, want, rtol=1e-5, atol=1e-5):
            return False, f"rrelu output != x * noise: max diff {float((of - want).abs().max()):.3g}"
        return True, f"training: noise in [{float(nf[neg].min()):.4f},{float(nf[neg].max()):.4f}], out=x*noise, positives noise=1"
    slope = 0.5 * (lower + upper)
    want = torch.where(xf >= 0.0, xf, xf * slope)
    if not torch.allclose(of, want, rtol=1e-6, atol=1e-6):
        return False, f"rrelu eval output mismatch: max diff {float((of - want).abs().max()):.3g}"
    noise_in = flat64(expected["noise"])
    if not torch.allclose(nf, noise_in, rtol=0.0, atol=0.0):
        return False, "rrelu eval: noise_out should equal input noise"
    return True, f"eval branch: negative slope {slope:.4f}, noise unchanged"


# ---------------------------------------------------------------------------
# Ops
# ---------------------------------------------------------------------------


def _dropout_branches(c):
    p = float(c["p"])
    return bool(c["train"]), p


def register_dropout():
    cfg = _cfg(shape=[32, 64], dtype="float32", p=0.4, train=True)
    shape = shape_of(cfg)
    n = numel_of(cfg)
    seed = int(cfg["seed"])
    thr = int(cfg["threads"])

    def make_inputs(device, c):
        return {"self": torch.rand(shape, dtype=torch.float32, device=device) * 1.5 + 0.5}

    def reference(inputs, c):
        out = torch.ops.aten.dropout(inputs["self"], float(c["p"]), bool(c["train"]))
        return {"aten": out, "x": inputs["self"]}

    def macro_factory(c):
        train, p = _dropout_branches(c)
        if (not train) or p <= 0.0:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr + tid
                T.rng_init(seed, bx * thr + tid, 0)
                if idx < n:
                    O0[idx] = I0[idx]
        elif p >= 1.0:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr + tid
                T.rng_init(seed, bx * thr + tid, 0)
                if idx < n:
                    O0[idx] = 0.0
        else:
            scale = 1.0 / (1.0 - p)
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr + tid
                T.rng_init(seed, bx * thr + tid, 0)
                if idx < n:
                    u = T.rng_rand_float()
                    keep = u > p
                    O0[idx] = T.if_then_else(keep, I0[idx] * scale, 0.0)
        return body

    build_random_case(
        name="tachyon_dropout",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        compare=compare_dropout,
        macro_factory=macro_factory,
        input_slots=lambda c: [Slot(numel_of(c), "float32")],
        input_keys=["self"],
        output_slots=lambda c: [Slot(numel_of(c), "float32")],
        output_fn=lambda buffers, c, inputs: unflatten_tensor(buffers[8], shape_of(c), "float32"),
        notes="training=True p=0.4 stochastic property check; train=False/p=0/p=1 branches handled in kernel",
    )


def register_alpha_dropout():
    cfg = _cfg(shape=[32, 64], dtype="float32", p=0.4, train=True)
    shape = shape_of(cfg)
    n = numel_of(cfg)
    seed = int(cfg["seed"])
    thr = int(cfg["threads"])

    def make_inputs(device, c):
        return {"self": torch.rand(shape, dtype=torch.float32, device=device) * 1.5 + 0.5}

    def reference(inputs, c):
        out = torch.ops.aten.alpha_dropout(inputs["self"], float(c["p"]), bool(c["train"]))
        return {"aten": out, "x": inputs["self"]}

    def macro_factory(c):
        train, p = _dropout_branches(c)
        if (not train) or p <= 0.0:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr + tid
                T.rng_init(seed, bx * thr + tid, 0)
                if idx < n:
                    O0[idx] = I0[idx]
        elif p >= 1.0:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr + tid
                T.rng_init(seed, bx * thr + tid, 0)
                if idx < n:
                    O0[idx] = 0.0
        else:
            alpha = ALPHA_DROPOUT_ALPHA
            a = 1.0 / math.sqrt((alpha * alpha * p + 1.0) * (1.0 - p))
            drop_v = alpha * a * (1.0 - p)
            shift = -alpha * p
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr + tid
                T.rng_init(seed, bx * thr + tid, 0)
                if idx < n:
                    u = T.rng_rand_float()
                    keep = u > p
                    O0[idx] = T.if_then_else(keep, a * (I0[idx] + shift), drop_v)
        return body

    build_random_case(
        name="tachyon_alpha_dropout",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        compare=compare_alpha_dropout,
        macro_factory=macro_factory,
        input_slots=lambda c: [Slot(numel_of(c), "float32")],
        input_keys=["self"],
        output_slots=lambda c: [Slot(numel_of(c), "float32")],
        output_fn=lambda buffers, c, inputs: unflatten_tensor(buffers[8], shape_of(c), "float32"),
        notes="ATen CUDA formula: a=1/sqrt((alpha^2*p+1)*(1-p)); keep=a*(x-alpha*p), drop=alpha*a*(1-p), alpha=-1.7580993408473766",
    )


def register_native_dropout():
    cfg = _cfg(shape=[32, 64], dtype="float32", p=0.4, train=True)
    shape = shape_of(cfg)
    n = numel_of(cfg)
    seed = int(cfg["seed"])
    thr = int(cfg["threads"])

    def make_inputs(device, c):
        return {"input": torch.rand(shape, dtype=torch.float32, device=device) * 1.5 + 0.5}

    def reference(inputs, c):
        out_ref, mask_ref = torch.ops.aten.native_dropout(inputs["input"], float(c["p"]), bool(c["train"]))
        return {"aten": (out_ref, mask_ref), "x": inputs["input"]}

    def macro_factory(c):
        train, p = _dropout_branches(c)
        if (not train) or p <= 0.0:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr + tid
                T.rng_init(seed, bx * thr + tid, 0)
                if idx < n:
                    O0[idx] = I0[idx]
                    O1[idx] = idx >= 0
        elif p >= 1.0:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr + tid
                T.rng_init(seed, bx * thr + tid, 0)
                if idx < n:
                    O0[idx] = 0.0
                    O1[idx] = idx < 0
        else:
            scale = 1.0 / (1.0 - p)
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr + tid
                T.rng_init(seed, bx * thr + tid, 0)
                if idx < n:
                    u = T.rng_rand_float()
                    keep = u > p
                    O0[idx] = T.if_then_else(keep, I0[idx] * scale, 0.0)
                    O1[idx] = keep
        return body

    def output_slots(c):
        return [Slot(numel_of(c), "float32"), Slot(numel_of(c), "bool")]

    def output_fn(buffers, c, inputs):
        out = unflatten_tensor(buffers[8], shape_of(c), "float32")
        mask = unflatten_tensor(buffers[9], shape_of(c), "bool")
        return (out, mask)

    build_random_case(
        name="tachyon_native_dropout",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        compare=compare_native_dropout,
        macro_factory=macro_factory,
        input_slots=lambda c: [Slot(numel_of(c), "float32")],
        input_keys=["input"],
        output_slots=output_slots,
        output_fn=output_fn,
        notes="returns (output float32, mask bool); training=True p=0.4 property compare; deterministic branches in kernel",
    )

    cfg_b = _cfg(shape=[16, 32], dtype="float32", scale=2.0)
    nb = numel_of(cfg_b)
    seedb = int(cfg_b["seed"])
    thrb = int(cfg_b["threads"])

    def make_inputs_b(device, c):
        grad = torch.randn(shape_of(c), dtype=torch.float32, device=device)
        mask = torch.rand(shape_of(c), device=device) > 0.5
        return {"grad_output": grad, "mask": mask}

    def reference_b(inputs, c):
        return torch.ops.aten.native_dropout_backward(inputs["grad_output"], inputs["mask"], float(c["scale"]))

    def macro_factory_b(c):
        scale = float(c["scale"])
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * thrb + tid
            if idx < nb:
                O0[idx] = T.if_then_else(I1[idx], I0[idx] * scale, 0.0)
        return body

    build_random_case(
        name="tachyon_native_dropout_backward",
        config=cfg_b,
        make_inputs=make_inputs_b,
        reference=reference_b,
        compare=lambda actual, expected, c: compare_values(actual, expected, (1e-5, 1e-6)),
        macro_factory=macro_factory_b,
        input_slots=lambda c: [Slot(numel_of(c), "float32"), Slot(numel_of(c), "bool")],
        input_keys=["grad_output", "mask"],
        output_slots=lambda c: [Slot(numel_of(c), "float32")],
        output_fn=lambda buffers, c, inputs: unflatten_tensor(buffers[8], shape_of(c), "float32"),
        notes="deterministic: out = grad_output * mask * scale (bool mask); exact numeric compare vs ATen",
    )


def register_rrelu_with_noise():
    pattern = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5]
    cfg = _cfg(shape=[256, 7], dtype="float32", lower=0.1, upper=0.3, training=True, x_pattern=pattern)
    shape = shape_of(cfg)
    n = numel_of(cfg)
    seed = int(cfg["seed"])
    thr = int(cfg["threads"])

    def make_inputs(device, c):
        x = _pattern_tensor(c["x_pattern"], shape_of(c), device)
        return {"self": x, "noise": torch.zeros(shape_of(c), dtype=torch.float32, device=device)}

    def reference(inputs, c):
        out = torch.ops.aten.rrelu_with_noise(
            inputs["self"], inputs["noise"], float(c["lower"]), float(c["upper"]), bool(c["training"])
        )
        return {"aten": out, "x": inputs["self"]}

    def macro_factory(c):
        lower = float(c["lower"])
        upper = float(c["upper"])
        training = bool(c["training"])
        span = upper - lower
        if training and span > 1e-6:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr + tid
                T.rng_init(seed, bx * thr + tid, 0)
                if idx < n:
                    u = T.rng_rand_float()
                    nonneg = I0[idx] >= 0.0
                    nv = T.if_then_else(nonneg, 1.0, lower + span * u)
                    I1[idx] = nv
                    O0[idx] = I0[idx] * nv
        else:
            slope = 0.5 * (lower + upper)
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr + tid
                T.rng_init(seed, bx * thr + tid, 0)
                if idx < n:
                    x = I0[idx]
                    O0[idx] = T.if_then_else(x >= 0.0, x, x * slope)
        return body

    build_random_case(
        name="tachyon_rrelu_with_noise",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        compare=compare_rrelu_out,
        macro_factory=macro_factory,
        input_slots=lambda c: [Slot(numel_of(c), "float32"), Slot(numel_of(c), "float32")],
        input_keys=["self", "noise"],
        output_slots=lambda c: [Slot(numel_of(c), "float32")],
        output_fn=lambda buffers, c, inputs: unflatten_tensor(buffers[8], shape_of(c), "float32"),
        inplace_input="noise",
        notes="training=True: noise written in place (1 for x>=0, U[lower,upper] for x<0), out=x*noise; returns output tensor only",
    )

    # rrelu_with_noise_ (in place on self, also writes noise)
    cfg_ = _cfg(shape=[256, 7], dtype="float32", lower=0.1, upper=0.3, training=True, x_pattern=pattern)
    shape_ = shape_of(cfg_)
    n_ = numel_of(cfg_)
    seed_ = int(cfg_["seed"])
    thr_ = int(cfg_["threads"])

    def make_inputs_(device, c):
        x = _pattern_tensor(c["x_pattern"], shape_of(c), device)
        return {"self": x, "noise": torch.zeros(shape_of(c), dtype=torch.float32, device=device)}

    def reference_(inputs, c):
        x_before = inputs["self"].clone()
        res = torch.ops.aten.rrelu_with_noise_(
            inputs["self"], inputs["noise"], float(c["lower"]), float(c["upper"]), bool(c["training"])
        )
        return {"aten": res, "x": x_before}

    def macro_factory_(c):
        lower = float(c["lower"])
        upper = float(c["upper"])
        training = bool(c["training"])
        span = upper - lower
        if training and span > 1e-6:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr_ + tid
                T.rng_init(seed_, bx * thr_ + tid, 0)
                if idx < n_:
                    u = T.rng_rand_float()
                    x = I0[idx]
                    nv = T.if_then_else(x >= 0.0, 1.0, lower + span * u)
                    I1[idx] = nv
                    I0[idx] = x * nv
        else:
            slope = 0.5 * (lower + upper)
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr_ + tid
                T.rng_init(seed_, bx * thr_ + tid, 0)
                if idx < n_:
                    x = I0[idx]
                    I0[idx] = T.if_then_else(x >= 0.0, x, x * slope)
        return body

    build_random_case(
        name="tachyon_rrelu_with_noise_",
        config=cfg_,
        make_inputs=make_inputs_,
        reference=reference_,
        compare=compare_rrelu_out,
        macro_factory=macro_factory_,
        input_slots=lambda c: [Slot(numel_of(c), "float32"), Slot(numel_of(c), "float32")],
        input_keys=["self", "noise"],
        output_slots=lambda c: [],
        output_fn=lambda buffers, c, inputs: inputs["self"],
        inplace_input="self",
        notes="in-place on self and noise; runner inplace=False because compare is property-based for stochastic training=True",
    )

    # rrelu_with_noise_backward (deterministic given noise)
    cfg_b = _cfg(
        shape=[16, 32],
        dtype="float32",
        lower=0.1,
        upper=0.3,
        training=False,
        self_is_result=False,
        x_pattern=[-2.0, -1.0, -0.25, 0.0, 0.25, 0.75, 1.5, 2.0],
    )
    shape_b = shape_of(cfg_b)
    nb = numel_of(cfg_b)
    seedb = int(cfg_b["seed"])
    thrb = int(cfg_b["threads"])

    def make_inputs_b(device, c):
        grad = torch.randn(shape_b, dtype=torch.float32, device=device)
        x = _pattern_tensor(c["x_pattern"], shape_b, device)
        noise = torch.rand(shape_b, dtype=torch.float32, device=device) * (float(c["upper"]) - float(c["lower"])) + float(c["lower"])
        return {"grad_output": grad, "self": x, "noise": noise}

    def reference_b(inputs, c):
        return torch.ops.aten.rrelu_with_noise_backward(
            inputs["grad_output"],
            inputs["self"],
            inputs["noise"],
            float(c["lower"]),
            float(c["upper"]),
            bool(c["training"]),
            bool(c["self_is_result"]),
        )

    def macro_factory_b(c):
        lower = float(c["lower"])
        upper = float(c["upper"])
        training = bool(c["training"])
        span = upper - lower
        if training and span > 1e-6:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thrb + tid
                if idx < nb:
                    O0[idx] = I0[idx] * I2[idx]
        else:
            slope = 0.5 * (lower + upper)
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thrb + tid
                if idx < nb:
                    O0[idx] = T.if_then_else(I1[idx] > 0.0, I0[idx], I0[idx] * slope)
        return body

    build_random_case(
        name="tachyon_rrelu_with_noise_backward",
        config=cfg_b,
        make_inputs=make_inputs_b,
        reference=reference_b,
        compare=lambda actual, expected, c: compare_values(actual, expected, (1e-5, 1e-6)),
        macro_factory=macro_factory_b,
        input_slots=lambda c: [Slot(numel_of(c), "float32")] * 3,
        input_keys=["grad_output", "self", "noise"],
        output_slots=lambda c: [Slot(numel_of(c), "float32")],
        output_fn=lambda buffers, c, inputs: unflatten_tensor(buffers[8], shape_of(c), "float32"),
        notes="deterministic training=False branch: grad*(self>0 ? 1 : (lower+upper)/2); exact compare vs ATen; training=True branch implemented",
    )

    # rrelu_with_noise_functional (returns (output, noise_out); input noise not modified)
    cfg_f = _cfg(shape=[256, 7], dtype="float32", lower=0.1, upper=0.3, training=True, x_pattern=pattern)
    shape_f = shape_of(cfg_f)
    nf = numel_of(cfg_f)
    seedf = int(cfg_f["seed"])
    thrf = int(cfg_f["threads"])

    def make_inputs_f(device, c):
        x = _pattern_tensor(c["x_pattern"], shape_f, device)
        return {"self": x, "noise": torch.full(shape_f, 7.0, dtype=torch.float32, device=device)}

    def reference_f(inputs, c):
        out_ref, noise_ref = torch.ops.aten.rrelu_with_noise_functional(
            inputs["self"], inputs["noise"], float(c["lower"]), float(c["upper"]), bool(c["training"])
        )
        return {"aten": (out_ref, noise_ref), "x": inputs["self"], "noise": inputs["noise"]}

    def macro_factory_f(c):
        lower = float(c["lower"])
        upper = float(c["upper"])
        training = bool(c["training"])
        span = upper - lower
        if training and span > 1e-6:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thrf + tid
                T.rng_init(seedf, bx * thrf + tid, 0)
                if idx < nf:
                    u = T.rng_rand_float()
                    x = I0[idx]
                    nv = T.if_then_else(x >= 0.0, 1.0, lower + span * u)
                    O1[idx] = nv
                    O0[idx] = x * nv
        else:
            slope = 0.5 * (lower + upper)
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thrf + tid
                T.rng_init(seedf, bx * thrf + tid, 0)
                if idx < nf:
                    x = I0[idx]
                    O0[idx] = T.if_then_else(x >= 0.0, x, x * slope)
                    O1[idx] = I1[idx]
        return body

    def output_slots_f(c):
        return [Slot(numel_of(c), "float32"), Slot(numel_of(c), "float32")]

    def output_fn_f(buffers, c, inputs):
        return (
            unflatten_tensor(buffers[8], shape_of(c), "float32"),
            unflatten_tensor(buffers[9], shape_of(c), "float32"),
        )

    build_random_case(
        name="tachyon_rrelu_with_noise_functional",
        config=cfg_f,
        make_inputs=make_inputs_f,
        reference=reference_f,
        compare=compare_rrelu_functional,
        macro_factory=macro_factory_f,
        input_slots=lambda c: [Slot(numel_of(c), "float32"), Slot(numel_of(c), "float32")],
        input_keys=["self", "noise"],
        output_slots=output_slots_f,
        output_fn=output_fn_f,
        notes="returns (output, noise_out); training=True: noise_out=1 for x>=0 else U[lower,upper], out=x*noise_out; input noise untouched",
    )


def register_all():
    register_dropout()
    register_alpha_dropout()
    register_native_dropout()
    register_rrelu_with_noise()
