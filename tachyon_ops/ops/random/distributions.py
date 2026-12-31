"""Distribution sampling operators (random family, CUDA + CANN)."""

from __future__ import annotations

import math
from typing import Any

import torch
import tilelang.language as T

from tachyon_ops.common import torch_dtype_of, unflatten_tensor
from tachyon_ops.flat import Slot
from tachyon_ops.registry import compare_values

from .core import (
    DEFAULT_SEED,
    PI,
    U_ONE_MINUS,
    build_random_case,
    check_meta,
    close,
    compare_cauchy,
    compare_exponential,
    compare_geometric,
    compare_log_normal,
    compare_normal,
    compare_poisson,
    compare_uniform,
    flat64,
    moments,
    numel_of,
    ref_tensor,
    shape_of,
    tl_dtype,
)


def _base_cfg(**kw):
    cfg = {"seed": DEFAULT_SEED, "threads": 256}
    cfg.update(kw)
    return cfg


def _shape_slots(cfg, out_dtype=None):
    n = numel_of(cfg)
    return [Slot(n, tl_dtype(out_dtype or cfg["dtype"]))]


def _shape_out(buffers, cfg, inputs, out_dtype=None):
    return unflatten_tensor(buffers[8], shape_of(cfg), out_dtype or cfg["dtype"])


def _register_fill_case(
    name,
    cfg,
    *,
    expr_factory,
    reference,
    compare,
    make_inputs_fn=None,
    draw="uniform",
    inplace=False,
    notes="",
):
    """One-output RNG kernel over cfg["shape"]; expr_factory(cfg) -> f(u, idx, I0)."""
    def make_inputs(device, c):
        if make_inputs_fn is not None:
            return make_inputs_fn(device, c)
        return {"self": torch.zeros(shape_of(c), dtype=torch_dtype_of(c["dtype"]), device=device)}

    def macro_factory(c):
        n = numel_of(c)
        seed = int(c["seed"])
        thr = int(c["threads"])
        expr = expr_factory(c)
        if draw == "uniform":
            if inplace:
                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    idx = bx * thr + tid
                    T.rng_init(seed, bx * thr + tid, 0)
                    if idx < n:
                        u = T.rng_rand_float()
                        I0[idx] = expr(u, idx, I0)
            else:
                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    idx = bx * thr + tid
                    T.rng_init(seed, bx * thr + tid, 0)
                    if idx < n:
                        u = T.rng_rand_float()
                        O0[idx] = expr(u, idx, I0)
        else:
            if inplace:
                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    idx = bx * thr + tid
                    T.rng_init(seed, bx * thr + tid, 0)
                    if idx < n:
                        z = T.rng_rand_float(32, "normal")
                        I0[idx] = expr(z, idx, I0)
            else:
                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    idx = bx * thr + tid
                    T.rng_init(seed, bx * thr + tid, 0)
                    if idx < n:
                        z = T.rng_rand_float(32, "normal")
                        O0[idx] = expr(z, idx, I0)
        return body

    def output_slots(c):
        return [] if inplace else _shape_slots(c)

    def output_fn(buffers, c, inputs):
        if inplace:
            return inputs["self"]
        return _shape_out(buffers, c, inputs)

    return build_random_case(
        name=name,
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        compare=compare,
        macro_factory=macro_factory,
        input_slots=lambda c: [Slot(numel_of(c), tl_dtype(c["dtype"]))],
        input_keys=["self"],
        output_slots=output_slots,
        output_fn=output_fn,
        inplace_input="self" if inplace else None,
        inplace=inplace,
        notes=notes,
    )


def _register_output_only(name, cfg, *, out_spec, macro_factory, reference, compare, notes=""):
    def make_inputs(device, c):
        return {"anchor": torch.empty(0, device=device)}

    def output_slots(c):
        shape, dt = out_spec(c)
        n = 1
        for d in shape:
            n *= int(d)
        return [Slot(n, tl_dtype(dt))]

    def output_fn(buffers, c, inputs):
        shape, dt = out_spec(c)
        return unflatten_tensor(buffers[8], shape, dt)

    return build_random_case(
        name=name,
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        compare=compare,
        macro_factory=macro_factory,
        input_slots=lambda c: [],
        input_keys=[],
        output_slots=output_slots,
        output_fn=output_fn,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Custom comparators
# ---------------------------------------------------------------------------


def compare_bernoulli(actual, expected, cfg):
    ok, msg = check_meta(actual, ref_tensor(expected))
    if not ok:
        return False, msg
    q = flat64(actual)
    p = flat64(expected["p"])
    n = q.numel()
    if not torch.all((q == 0.0) | (q == 1.0)):
        return False, f"bernoulli output is not 0/1: min {q.min():.4g} max {q.max():.4g}"
    if (p <= 0.0).any() and q[p <= 0.0].abs().sum().item() != 0.0:
        return False, "bernoulli produced 1 where p == 0"
    if (p >= 1.0).any() and q[p >= 1.0].min().item() != 1.0:
        return False, "bernoulli produced 0 where p == 1"
    total = float(q.sum())
    exp_total = float(p.sum())
    tol_total = max(2.0, 6.0 * math.sqrt(float((p * (1.0 - p)).sum())))
    if not close(total, exp_total, tol_total):
        return False, f"success count {total:.1f} vs expected {exp_total:.1f} (tol {tol_total:.2f})"
    uniq = torch.unique(p)
    details = []
    for pv in uniq.tolist():
        if 0.0 < pv < 1.0:
            mask = p == pv
            cnt = int(mask.sum().item())
            if cnt >= 32:
                rate = float(q[mask].mean().item())
                tol = max(0.06, 6.0 * math.sqrt(pv * (1.0 - pv) / cnt))
                if not close(rate, pv, tol):
                    return False, f"P(1|p={pv:g}) = {rate:.4f} vs {pv:g} (tol {tol:.3g})"
                details.append(f"p={pv:g}->rate={rate:.3f}")
    return True, f"n={n} ones={total:.0f} (exp {exp_total:.1f}); " + ", ".join(details)


def compare_randint(actual, expected, cfg):
    ok, msg = check_meta(actual, ref_tensor(expected))
    if not ok:
        return False, msg
    x = flat64(actual)
    n = x.numel()
    low = int(cfg.get("low", 0))
    high = int(cfg["high"])
    k = high - low
    if not torch.isfinite(x).all():
        return False, "non-finite values"
    if not torch.allclose(x, torch.round(x), atol=0.0):
        return False, "randint samples are not integer-valued"
    if (x < low).any() or (x >= high).any():
        return False, f"randint out of range [{low},{high}): min {x.min():.0f} max {x.max():.0f}"
    idx = (x.to(torch.int64) - low).clamp(0, k - 1)
    counts = torch.bincount(idx, minlength=k).to(torch.float64)
    exp_count = n / k
    std_count = math.sqrt(n * (1.0 / k) * (1.0 - 1.0 / k))
    tol_count = max(5.0 * std_count, 0.35 * exp_count)
    worst = float((counts - exp_count).abs().max().item())
    if worst > tol_count:
        return False, f"bucket counts not uniform: counts={counts.tolist()} expected~{exp_count:.1f} tol={tol_count:.1f}"
    mu = (low + high - 1) * 0.5
    sigma = math.sqrt((k * k - 1) / 12.0)
    m = float(x.mean().item())
    tol_mu = max(0.5, 6.0 * sigma / math.sqrt(n))
    if not close(m, mu, tol_mu):
        return False, f"mean {m:.4g} vs expected {mu:.4g} (tol {tol_mu:.3g})"
    return True, f"n={n} mean={m:.3f} counts={counts.tolist()}"


def compare_normal_rows(actual, expected, cfg):
    ok, msg = check_meta(actual, ref_tensor(expected))
    if not ok:
        return False, msg
    x = flat64(actual)
    mean_t = flat64(expected["mean"])
    sigma = float(cfg["std"])
    shape = tuple(actual.shape)
    rows = shape[0] if len(shape) >= 2 else 1
    per = x.numel() // rows
    if not torch.isfinite(x).all():
        return False, "non-finite values"
    details = []
    for row in range(rows):
        vals = x[row * per : (row + 1) * per]
        mu = float(mean_t[row * per])
        m, s, mn, mx = moments(vals)
        tol_mu = max(0.06, 6.0 * sigma / math.sqrt(per))
        tol_s = max(0.06, 8.0 * sigma / math.sqrt(2.0 * per))
        if not close(m, mu, tol_mu):
            return False, f"row {row}: mean {m:.4g} vs {mu:.4g} (tol {tol_mu:.3g})"
        if not close(s, sigma, tol_s):
            return False, f"row {row}: std {s:.4g} vs {sigma:.4g} (tol {tol_s:.3g})"
        if not (mn < mu - 2.0 * sigma and mx > mu + 2.0 * sigma):
            return False, f"row {row}: tails too short min {mn:.3g} max {mx:.3g}"
        details.append(f"row{row}: mean={m:.3f}(exp {mu:.2f}) std={s:.3f}")
    return True, "; ".join(details)


def compare_randperm(actual, expected, cfg):
    ok, msg = check_meta(actual, ref_tensor(expected))
    if not ok:
        return False, msg
    x = flat64(actual)
    n = int(cfg["n"])
    if not torch.allclose(x, torch.round(x), atol=0.0):
        return False, "randperm values are not integer-valued"
    order = torch.sort(x.to(torch.int64))[0]
    ref_order = torch.arange(n, dtype=torch.int64)
    if not torch.equal(order, ref_order):
        return False, f"randperm is not a permutation of 0..{n-1}: sorted={order.tolist()[:12]}"
    if n >= 8 and torch.equal(x.to(torch.int64), ref_order):
        return False, "randperm returned the identity permutation"
    return True, f"n={n} valid permutation, head={x.to(torch.int64)[:8].tolist()}"


def compare_multinomial(actual, expected, cfg):
    ok, msg = check_meta(actual, ref_tensor(expected))
    if not ok:
        return False, msg
    w = expected["weights"].detach().cpu().to(torch.float64)
    a = actual.detach().cpu()
    if a.dim() == 1:
        a = a.reshape(1, -1)
        w = w.reshape(1, -1)
    num_samples = int(cfg["num_samples"])
    replacement = bool(cfg.get("replacement", False))
    rows, cols = w.shape
    if tuple(a.shape) != (rows, num_samples):
        return False, f"shape {tuple(a.shape)} vs expected {(rows, num_samples)}"
    details = []
    for row in range(rows):
        vals = a[row].tolist()
        if any((v < 0 or v >= cols) for v in vals):
            return False, f"row {row}: sample {vals} out of range [0,{cols})"
        if (not replacement) and len(set(vals)) != num_samples:
            return False, f"row {row}: duplicates without replacement: {vals}"
        for v in set(vals):
            if float(w[row, v]) <= 0.0:
                return False, f"row {row}: selected zero-probability column {v}"
        nz = [c for c in range(cols) if float(w[row, c]) > 0.0]
        if (not replacement) and len(nz) == num_samples:
            if sorted(vals) != nz:
                return False, f"row {row}: selected {vals} but positive support is {nz}"
        details.append(f"row{row}:{vals}")
    return True, f"rows={rows} samples={num_samples} replacement={replacement}; " + " ".join(details)


# ---------------------------------------------------------------------------
# Ops
# ---------------------------------------------------------------------------


def register_bernoulli():
    cfg = _base_cfg(shape=[16, 128], dtype="float32", p_pattern=[0.0, 1.0, 0.25, 0.75])
    shape = shape_of(cfg)
    n = numel_of(cfg)
    pattern = cfg["p_pattern"]
    seed = int(cfg["seed"])
    thr = int(cfg["threads"])

    def make_inputs(device, c):
        pat = torch.tensor(c["p_pattern"], dtype=torch.float32, device=device)
        t = pat.repeat(n // len(pattern)).reshape(shape)
        return {"self": t}

    def reference(inputs, c):
        return {"aten": torch.ops.aten.bernoulli(inputs["self"]), "p": inputs["self"]}

    def macro_factory(c):
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * thr + tid
            T.rng_init(seed, bx * thr + tid, 0)
            if idx < n:
                u = T.rng_rand_float()
                O0[idx] = T.if_then_else(u <= I0[idx], 1.0, 0.0)
        return body

    build_random_case(
        name="tachyon_bernoulli",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        compare=compare_bernoulli,
        macro_factory=macro_factory,
        input_slots=lambda c: [Slot(numel_of(c), "float32")],
        input_keys=["self"],
        output_slots=lambda c: [Slot(numel_of(c), "float32")],
        output_fn=lambda buffers, c, inputs: unflatten_tensor(buffers[8], shape_of(c), "float32"),
        notes="aten::bernoulli (primary overload); p values are self; float32 tested",
    )

    cfg2 = _base_cfg(shape=[16, 128], dtype="float32", p_pattern=[0.0, 1.0, 0.25, 0.75])
    n2 = numel_of(cfg2)
    shape2 = shape_of(cfg2)
    seed2 = int(cfg2["seed"])
    thr2 = int(cfg2["threads"])
    pattern2 = cfg2["p_pattern"]

    def make_inputs2(device, c):
        pat = torch.tensor(c["p_pattern"], dtype=torch.float32, device=device)
        return {
            "self": torch.zeros(shape2, dtype=torch.float32, device=device),
            "p": pat.repeat(n2 // len(pattern2)).reshape(shape2),
        }

    def reference2(inputs, c):
        res = torch.ops.aten.bernoulli_.Tensor(inputs["self"], inputs["p"])
        return {"aten": res, "p": inputs["p"]}

    def macro_factory2(c):
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * thr2 + tid
            T.rng_init(seed2, bx * thr2 + tid, 0)
            if idx < n2:
                u = T.rng_rand_float()
                I0[idx] = T.if_then_else(u <= I1[idx], 1.0, 0.0)
        return body

    build_random_case(
        name="tachyon_bernoulli_",
        config=cfg2,
        make_inputs=make_inputs2,
        reference=reference2,
        compare=compare_bernoulli,
        macro_factory=macro_factory2,
        input_slots=lambda c: [Slot(numel_of(c), "float32"), Slot(numel_of(c), "float32")],
        input_keys=["self", "p"],
        output_slots=lambda c: [],
        output_fn=lambda buffers, c, inputs: inputs["self"],
        inplace_input="self",
        notes="aten::bernoulli_.Tensor (primary overload); self modified in place; runner inplace=False because compare is property-based",
    )


def register_cauchy():
    for name, inplace in (("tachyon_cauchy", False), ("tachyon_cauchy_", True)):
        cfg = _base_cfg(shape=[32, 64], dtype="float32", median=1.5, sigma=0.7)
        if inplace:
            def reference(inputs, c, _aten=torch.ops.aten.cauchy_):
                return {"aten": _aten(inputs["self"], float(c["median"]), float(c["sigma"]))}
        else:
            def reference(inputs, c, _aten=torch.ops.aten.cauchy):
                return {"aten": _aten(inputs["self"], float(c["median"]), float(c["sigma"]))}
        _register_fill_case(
            name,
            cfg,
            expr_factory=lambda c: (lambda u, idx, I0: float(c["median"]) + float(c["sigma"]) * T.tan(PI * (u - 0.5))),
            reference=reference,
            compare=compare_cauchy,
            inplace=inplace,
            notes="inverse-CDF tan(pi*(u-0.5)); property check median/IQR/quantile masses",
        )


def register_exponential():
    for name, inplace in (("tachyon_exponential", False), ("tachyon_exponential_", True)):
        cfg = _base_cfg(shape=[32, 64], dtype="float32", lambd=2.0)
        if inplace:
            def reference(inputs, c, _aten=torch.ops.aten.exponential_):
                return {"aten": _aten(inputs["self"], float(c["lambd"]))}
        else:
            def reference(inputs, c, _aten=torch.ops.aten.exponential):
                return {"aten": _aten(inputs["self"], float(c["lambd"]))}
        _register_fill_case(
            name,
            cfg,
            expr_factory=lambda c: (lambda u, idx, I0: -T.log(T.min(u, U_ONE_MINUS)) / float(c["lambd"])),
            reference=reference,
            compare=compare_exponential,
            inplace=inplace,
            notes="inverse CDF -log(u)/lambda; property check mean/std/P(x<1/lambda)",
        )


def register_geometric():
    for name, inplace in (("tachyon_geometric", False), ("tachyon_geometric_", True)):
        cfg = _base_cfg(shape=[32, 64], dtype="int64", p=0.4)

        def make_expr(c):
            p = float(c["p"])
            if not (0.0 < p < 1.0):
                raise ValueError(f"geometric requires p in (0,1), got {p}")
            log_q = math.log1p(-p)

            def expr(u, idx, I0):
                return T.cast(T.ceil(T.log(T.min(u, U_ONE_MINUS)) / log_q), "int64")
            return expr

        if inplace:
            def reference(inputs, c, _aten=torch.ops.aten.geometric_):
                return {"aten": _aten(inputs["self"], float(c["p"]))}
        else:
            def reference(inputs, c, _aten=torch.ops.aten.geometric):
                return {"aten": _aten(inputs["self"], float(c["p"]))}
        _register_fill_case(
            name,
            cfg,
            expr_factory=make_expr,
            reference=reference,
            compare=compare_geometric,
            inplace=inplace,
            notes="support {1,2,...}; inverse CDF ceil(log(u)/log(1-p)); int64 self dtype",
        )


def register_log_normal():
    for name, inplace in (("tachyon_log_normal", False), ("tachyon_log_normal_", True)):
        cfg = _base_cfg(shape=[32, 64], dtype="float32", mean=1.0, std=0.5)
        if inplace:
            def reference(inputs, c, _aten=torch.ops.aten.log_normal_):
                return {"aten": _aten(inputs["self"], float(c["mean"]), float(c["std"]))}
        else:
            def reference(inputs, c, _aten=torch.ops.aten.log_normal):
                return {"aten": _aten(inputs["self"], float(c["mean"]), float(c["std"]))}
        _register_fill_case(
            name,
            cfg,
            expr_factory=lambda c: (lambda z, idx, I0: T.exp(float(c["mean"]) + float(c["std"]) * z)),
            reference=reference,
            compare=compare_log_normal,
            draw="normal",
            inplace=inplace,
            notes="log(X) ~ N(mean, std) using normal RNG; property check on log(x)",
        )


def register_normal():
    # Primary overload: aten::normal.Tensor_float(Tensor mean, float std=1.)
    cfg = _base_cfg(shape=[4, 512], dtype="float32", mean_pattern=[-1.5, -0.5, 0.5, 1.5], std=0.7)
    shape = shape_of(cfg)
    n = numel_of(cfg)
    std = float(cfg["std"])
    seed = int(cfg["seed"])
    thr = int(cfg["threads"])

    def make_inputs(device, c):
        pat = torch.tensor(c["mean_pattern"], dtype=torch.float32, device=device)
        rows = int(shape[0])
        cols = n // rows
        mean = pat.reshape(rows, 1).expand(rows, cols).contiguous().reshape(shape)
        return {"self": mean}

    def reference(inputs, c):
        return {"aten": torch.ops.aten.normal.Tensor_float(inputs["self"], float(c["std"])), "mean": inputs["self"]}

    def macro_factory(c):
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * thr + tid
            T.rng_init(seed, bx * thr + tid, 0)
            if idx < n:
                z = T.rng_rand_float(32, "normal")
                O0[idx] = I0[idx] + std * z
        return body

    build_random_case(
        name="tachyon_normal",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        compare=compare_normal_rows,
        macro_factory=macro_factory,
        input_slots=lambda c: [Slot(numel_of(c), "float32")],
        input_keys=["self"],
        output_slots=lambda c: [Slot(numel_of(c), "float32")],
        output_fn=lambda buffers, c, inputs: unflatten_tensor(buffers[8], shape_of(c), "float32"),
        notes="aten::normal.Tensor_float (primary overload); per-row mean verification",
    )

    # aten::normal_(self, mean, std) in place
    cfg = _base_cfg(shape=[32, 64], dtype="float32", mean=0.3, std=1.2)
    _register_fill_case(
        "tachyon_normal_",
        cfg,
        expr_factory=lambda c: (lambda z, idx, I0: float(c["mean"]) + float(c["std"]) * z),
        reference=lambda inputs, c: {"aten": torch.ops.aten.normal_(inputs["self"], float(c["mean"]), float(c["std"]))},
        compare=compare_normal,
        draw="normal",
        inplace=True,
        notes="aten::normal_ default overload; self modified in place; property compare",
    )


def register_poisson():
    cfg = _base_cfg(shape=[3, 512], dtype="float32", rates=[0.5, 2.0, 5.0])
    n = numel_of(cfg)
    shape = shape_of(cfg)
    seed = int(cfg["seed"])
    thr = int(cfg["threads"])
    kmax = 96

    def make_inputs(device, c):
        rates = torch.tensor(c["rates"], dtype=torch.float32, device=device)
        rows = len(c["rates"])
        per = n // rows
        return {"self": rates.reshape(rows, 1).expand(rows, per).contiguous().reshape(shape)}

    def reference(inputs, c):
        return {"aten": torch.ops.aten.poisson(inputs["self"]), "rates": inputs["self"]}

    def macro_factory(c):
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * thr + tid
            T.rng_init(seed, bx * thr + tid, 0)
            if idx < n:
                lam = I0[idx]
                limit = T.exp(-lam)
                prod = T.alloc_var("float32")
                prod = 1.0
                cnt = T.alloc_var("int32")
                cnt = 0
                for it in T.serial(kmax):
                    if prod > limit:
                        prod = prod * T.rng_rand_float()
                        cnt = cnt + 1
                O0[idx] = T.cast(T.if_then_else(cnt > 0, cnt - 1, 0), "float32")
        return body

    build_random_case(
        name="tachyon_poisson",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        compare=compare_poisson,
        macro_factory=macro_factory,
        input_slots=lambda c: [Slot(numel_of(c), "float32")],
        input_keys=["self"],
        output_slots=lambda c: [Slot(numel_of(c), "float32")],
        output_fn=lambda buffers, c, inputs: unflatten_tensor(buffers[8], shape_of(c), "float32"),
        notes="Knuth algorithm with fixed 96-iteration cap (safe for lambda <= ~20); rates in self; float32 output",
    )


def register_uniform():
    for name, inplace in (("tachyon_uniform", False), ("tachyon_uniform_", True)):
        cfg = _base_cfg(shape=[16, 128], dtype="float32", **{"from": -1.5, "to": 2.5})
        if inplace:
            def reference(inputs, c, _aten=torch.ops.aten.uniform_):
                return {"aten": _aten(inputs["self"], float(c["from"]), float(c["to"]))}
        else:
            def reference(inputs, c, _aten=torch.ops.aten.uniform):
                return {"aten": _aten(inputs["self"], float(c["from"]), float(c["to"]))}
        _register_fill_case(
            name,
            cfg,
            expr_factory=lambda c: (lambda u, idx, I0: float(c["from"]) + T.min(u, U_ONE_MINUS) * (float(c["to"]) - float(c["from"]))),
            reference=reference,
            compare=compare_uniform,
            inplace=inplace,
            notes="uniform [from, to); property check range/mean/std; runner inplace=False for stochastic in-place ops",
        )


def register_rand_family():
    # rand
    cfg = _base_cfg(size=[16, 128], dtype="float32", **{"from": 0.0, "to": 1.0})
    seed = int(cfg["seed"])
    thr = int(cfg["threads"])
    n = 16 * 128

    def macro_factory(c):
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * thr + tid
            T.rng_init(seed, bx * thr + tid, 0)
            if idx < n:
                O0[idx] = T.min(T.rng_rand_float(), U_ONE_MINUS)
        return body

    _register_output_only(
        "tachyon_rand",
        cfg,
        out_spec=lambda c: (tuple(int(d) for d in c["size"]), "float32"),
        macro_factory=macro_factory,
        reference=lambda inputs, c: {"aten": torch.ops.aten.rand(list(c["size"]), dtype=torch.float32, device=inputs["anchor"].device)},
        compare=compare_uniform,
        notes="aten::rand primary overload; float32 uniform [0,1)",
    )

    # randn
    def macro_factory_n(c):
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * thr + tid
            T.rng_init(seed, bx * thr + tid, 0)
            if idx < n:
                O0[idx] = T.rng_rand_float(32, "normal")
        return body

    cfg_n = _base_cfg(size=[16, 128], dtype="float32", mean=0.0, std=1.0)
    _register_output_only(
        "tachyon_randn",
        cfg_n,
        out_spec=lambda c: (tuple(int(d) for d in c["size"]), "float32"),
        macro_factory=macro_factory_n,
        reference=lambda inputs, c: {"aten": torch.ops.aten.randn(list(c["size"]), dtype=torch.float32, device=inputs["anchor"].device)},
        compare=compare_normal,
        notes="aten::randn primary overload; float32 standard normal",
    )

    # randint
    cfg_i = _base_cfg(size=[16, 64], dtype="int64", high=8)
    n_i = 16 * 64
    high_i = 8

    def macro_factory_i(c):
        h = int(c["high"])
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * thr + tid
            T.rng_init(seed, bx * thr + tid, 0)
            if idx < n_i:
                u = T.min(T.rng_rand_float(), U_ONE_MINUS)
                O0[idx] = T.cast(T.floor(u * h), "int64")
        return body

    _register_output_only(
        "tachyon_randint",
        cfg_i,
        out_spec=lambda c: (tuple(int(d) for d in c["size"]), "int64"),
        macro_factory=macro_factory_i,
        reference=lambda inputs, c: {
            "aten": torch.ops.aten.randint(int(c["high"]), list(c["size"]), dtype=torch.int64, device=inputs["anchor"].device)
        },
        compare=compare_randint,
        notes="aten::randint primary overload (high, size); int64 output, high=8",
    )

    # rand_like / randn_like / randint_like
    cfg_l = _base_cfg(shape=[16, 128], dtype="float32", **{"from": 0.0, "to": 1.0})
    _register_fill_case(
        "tachyon_rand_like",
        cfg_l,
        expr_factory=lambda c: (lambda u, idx, I0: T.min(u, U_ONE_MINUS)),
        reference=lambda inputs, c: {"aten": torch.ops.aten.rand_like(inputs["self"])},
        compare=compare_uniform,
        notes="aten::rand_like primary overload; uniform [0,1) matching self shape/dtype",
    )
    cfg_nl = _base_cfg(shape=[16, 128], dtype="float32", mean=0.0, std=1.0)
    _register_fill_case(
        "tachyon_randn_like",
        cfg_nl,
        expr_factory=lambda c: (lambda z, idx, I0: z),
        reference=lambda inputs, c: {"aten": torch.ops.aten.randn_like(inputs["self"])},
        compare=compare_normal,
        draw="normal",
        notes="aten::randn_like primary overload; standard normal matching self shape/dtype",
    )
    cfg_il = _base_cfg(shape=[16, 32], dtype="float32", high=5)
    _register_fill_case(
        "tachyon_randint_like",
        cfg_il,
        expr_factory=lambda c: (lambda u, idx, I0: T.cast(T.floor(T.min(u, U_ONE_MINUS) * float(int(c["high"]))), "float32")),
        reference=lambda inputs, c: {"aten": torch.ops.aten.randint_like(inputs["self"], int(c["high"]))},
        compare=compare_randint,
        notes="aten::randint_like primary overload; self float32 so integer-valued float32 output in [0,high)",
    )

    # randperm (single-thread Fisher-Yates, n=32)
    cfg_p = _base_cfg(n=32, dtype="int64", threads=1, grid=1)
    seed_p = int(cfg_p["seed"])
    np_ = 32

    def macro_factory_p(c):
        nn = int(c["n"])
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            T.rng_init(seed_p, 0, 0)
            for i in T.serial(nn):
                O0[i] = T.cast(i, "int64")
            for kk in T.serial(nn - 1):
                i = nn - 1 - kk
                u = T.min(T.rng_rand_float(), U_ONE_MINUS)
                j = T.cast(T.floor(u * T.cast(i + 1, "float32")), "int32")
                tmp = O0[i]
                O0[i] = O0[j]
                O0[j] = tmp
        return body

    _register_output_only(
        "tachyon_randperm",
        cfg_p,
        out_spec=lambda c: ((int(c["n"]),), "int64"),
        macro_factory=macro_factory_p,
        reference=lambda inputs, c: {"aten": torch.ops.aten.randperm(int(c["n"]), dtype=torch.int64, device=inputs["anchor"].device)},
        compare=compare_randperm,
        notes="aten::randperm primary overload; single-thread Fisher-Yates on n=32, int64",
    )


def register_multinomial():
    weights = [[0.0, 0.3, 0.0, 0.7, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0, 0.5, 0.0]]
    cfg = _base_cfg(shape=[2, 6], dtype="float32", num_samples=2, replacement=False, weights=weights, threads=32)
    rows = 2
    cols = 6
    samples = 2
    seed = int(cfg["seed"])
    thr = int(cfg["threads"])
    n_w = rows * cols
    n_out = rows * samples

    def make_inputs(device, c):
        return {"weight": torch.tensor(c["weights"], dtype=torch.float32, device=device)}

    def reference(inputs, c):
        res = torch.ops.aten.multinomial(inputs["weight"], int(c["num_samples"]), bool(c["replacement"]))
        return {"aten": res, "weights": inputs["weight"]}

    def macro_factory(c):
        replacement = bool(c["replacement"])
        if replacement:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr + tid
                T.rng_init(seed, bx * thr + tid, 0)
                if idx < rows:
                    for k in T.serial(samples):
                        u = T.min(T.rng_rand_float(), U_ONE_MINUS)
                        total = T.alloc_var("float32")
                        total = 0.0
                        for cc in T.serial(cols):
                            total = total + I0[idx * cols + cc]
                        target = u * total
                        cum = T.alloc_var("float32")
                        cum = 0.0
                        picked = T.alloc_var("int32")
                        picked = cols - 1
                        for cc in T.serial(cols):
                            cum = cum + I0[idx * cols + cc]
                            if picked == cols - 1:
                                if cum > target:
                                    picked = cc
                        O0[idx * samples + k] = T.cast(picked, "int64")
        else:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * thr + tid
                T.rng_init(seed, bx * thr + tid, 0)
                if idx < rows:
                    for k in T.serial(samples):
                        u = T.min(T.rng_rand_float(), U_ONE_MINUS)
                        total = T.alloc_var("float32")
                        total = 0.0
                        for cc in T.serial(cols):
                            taken = T.alloc_var("int32")
                            taken = 0
                            for j in T.serial(samples):
                                if j < k:
                                    if O0[idx * samples + j] == T.cast(cc, "int64"):
                                        taken = 1
                            if taken == 0:
                                total = total + I0[idx * cols + cc]
                        target = u * total
                        cum = T.alloc_var("float32")
                        cum = 0.0
                        picked = T.alloc_var("int32")
                        picked = -1
                        for cc in T.serial(cols):
                            if picked < 0:
                                taken2 = T.alloc_var("int32")
                                taken2 = 0
                                for j in T.serial(samples):
                                    if j < k:
                                        if O0[idx * samples + j] == T.cast(cc, "int64"):
                                            taken2 = 1
                                if taken2 == 0:
                                    cum = cum + I0[idx * cols + cc]
                                    if cum > target:
                                        picked = cc
                        if picked < 0:
                            for cc in T.serial(cols):
                                if picked < 0:
                                    taken3 = T.alloc_var("int32")
                                    taken3 = 0
                                    for j in T.serial(samples):
                                        if j < k:
                                            if O0[idx * samples + j] == T.cast(cc, "int64"):
                                                taken3 = 1
                                    if taken3 == 0:
                                        picked = cc
                        O0[idx * samples + k] = T.cast(picked, "int64")
        return body

    def output_fn(buffers, c, inputs):
        return unflatten_tensor(buffers[8], (rows, int(c["num_samples"])), "int64")

    build_random_case(
        name="tachyon_multinomial",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        compare=compare_multinomial,
        macro_factory=macro_factory,
        input_slots=lambda c: [Slot(n_w, "float32")],
        input_keys=["weight"],
        output_slots=lambda c: [Slot(n_out, "int64")],
        output_fn=output_fn,
        notes="2D batched without-replacement case with deterministic support (2 positive weights per row, num_samples=2); int64 output",
    )


def register_all():
    register_bernoulli()
    register_cauchy()
    register_exponential()
    register_geometric()
    register_log_normal()
    register_normal()
    register_poisson()
    register_uniform()
    register_rand_family()
    register_multinomial()
