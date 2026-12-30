"""Shared TileLang RNG kernel builder and property-based comparisons for random ops.

All random operators use deterministic Philox seeding through
T.rng_init(seed, seq=bx*threads+tid, off=0).  Because a single thread owns all
output elements it produces, draws are reproducible for a fixed grid/threads/seed
and lower cleanly to both CUDA and AscendC.

Stochastic operators are verified with property-based custom comparators: the
ATen reference is still executed to pin down shape/dtype/deterministic branches,
while the actual TileLang output is checked against the distributional contract
(range, moments, mask ratio, formula consistency, permutation validity, ...).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import torch

from tilelang_ops.common import (
    ceildiv,
    config_key,
    flatten_tensor,
    normalize_backend,
    triton_tl_dtype,
    unflatten_tensor,
)
from tilelang_ops.flat import (
    Slot,
    alloc_slot_tensor,
    build_flat_prim_func,
    make_slots,
    run_flat_kernel,
)
from tilelang_ops.registry import OpCase, register

DEFAULT_SEED = 20240517
ALPHA_DROPOUT_ALPHA = -1.7580993408473766
PI = 3.141592653589793
# Largest float32 strictly below 1.0; keeps u in (0, 1) even though CUDA
# curand_uniform can return exactly 1.0.
U_ONE_MINUS = 0.99999994


def tl_dtype(dtype: Any) -> str:
    return triton_tl_dtype(dtype)


def shape_of(cfg: dict[str, Any], key: str = "shape") -> tuple[int, ...]:
    return tuple(int(d) for d in cfg[key])


def numel_of(cfg: dict[str, Any], key: str = "shape") -> int:
    n = 1
    for d in shape_of(cfg, key):
        n *= int(d)
    return n


def _device_of(inputs: dict[str, Any]) -> torch.device:
    for value in inputs.values():
        if isinstance(value, torch.Tensor):
            return value.device
    raise ValueError("cannot determine device: inputs contain no tensor")


def build_random_case(
    *,
    name: str,
    config: dict[str, Any],
    make_inputs: Callable[[torch.device, dict[str, Any]], dict[str, Any]],
    reference: Callable[[dict[str, Any], dict[str, Any]], Any],
    compare: Callable[[Any, Any, dict[str, Any]], tuple[bool, str]],
    macro_factory: Callable[[dict[str, Any]], Any],
    input_slots: Callable[[dict[str, Any]], Sequence[Slot]],
    input_keys: Sequence[str],
    output_slots: Callable[[dict[str, Any]], Sequence[Slot]],
    output_fn: Callable[[Sequence[torch.Tensor], dict[str, Any], dict[str, Any]], Any],
    inplace_input: str | None = None,
    inplace: bool = False,
    tol: tuple[float, float] | None = None,
    notes: str = "",
) -> OpCase:
    """Register an RNG operator backed by one flat TileLang kernel per config."""

    keys = list(input_keys)

    def _slots(cfg: dict[str, Any]) -> list[Slot]:
        return make_slots(list(input_slots(cfg)), list(output_slots(cfg)))

    def _grid_threads(cfg: dict[str, Any]) -> tuple[int, int]:
        thr = int(cfg.get("threads", 256))
        if "grid" in cfg:
            return max(1, int(cfg["grid"])), thr
        lengths = [int(s.length) for s in list(input_slots(cfg)) + list(output_slots(cfg))]
        n = max(lengths) if lengths else 1
        return max(1, ceildiv(max(1, n), thr)), thr

    def build_kernels(cfg: dict[str, Any], backend: str):
        backend = normalize_backend(backend)
        slots = _slots(cfg)
        grid, thr = _grid_threads(cfg)
        return [build_flat_prim_func(backend, slots, macro_factory(cfg), grid, thr)]

    def impl(inputs: dict[str, Any], cfg: dict[str, Any], backend: str):
        backend = normalize_backend(backend)
        slots = _slots(cfg)
        grid, thr = _grid_threads(cfg)
        device = _device_of(inputs)
        buffers = [alloc_slot_tensor(s, device) for s in slots]
        for i, key in enumerate(keys):
            buffers[i] = flatten_tensor(inputs[key])
        cache_key = f"random|{name}|{config_key(cfg)}|{backend}"
        run_flat_kernel(name, backend, cache_key, slots, lambda: macro_factory(cfg), grid, thr, buffers)
        if inplace_input is not None:
            t = inputs[inplace_input]
            pos = keys.index(inplace_input)
            if not t.is_contiguous():
                t.copy_(unflatten_tensor(buffers[pos], tuple(t.shape), t.dtype))
        return output_fn(buffers, cfg, inputs)

    return register(
        OpCase(
            name=name,
            group="random",
            config=config,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            compare=compare,
            tol=tol,
            cann_mode="kernel",
            inplace=inplace,
            notes=notes,
        )
    )


# ---------------------------------------------------------------------------
# Property-based comparison helpers
# ---------------------------------------------------------------------------


def ref_tensor(expected: Any):
    return expected["aten"] if isinstance(expected, dict) else expected


def check_meta(actual: Any, expected: torch.Tensor, label: str = "output") -> tuple[bool, str]:
    if not isinstance(actual, torch.Tensor):
        return False, f"{label}: expected Tensor, got {type(actual).__name__}"
    if tuple(actual.shape) != tuple(expected.shape):
        return False, f"{label}: shape {tuple(actual.shape)} vs reference {tuple(expected.shape)}"
    if actual.dtype != expected.dtype:
        return False, f"{label}: dtype {actual.dtype} vs reference {expected.dtype}"
    return True, ""


def flat64(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu().to(torch.float64).reshape(-1)


def moments(x: torch.Tensor) -> tuple[float, float, float, float]:
    return float(x.mean()), float(x.std(unbiased=False)), float(x.min()), float(x.max())


def close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def compare_uniform(actual: Any, expected: Any, cfg: dict[str, Any]) -> tuple[bool, str]:
    ok, msg = check_meta(actual, ref_tensor(expected))
    if not ok:
        return False, msg
    x = flat64(actual)
    n = x.numel()
    lo = float(cfg.get("from", 0.0))
    hi = float(cfg.get("to", 1.0))
    width = hi - lo
    if not torch.isfinite(x).all():
        return False, "non-finite values"
    eps = 1e-5 * max(1.0, abs(width))
    mn, mx = float(x.min()), float(x.max())
    if mn < lo - eps or mx > hi + eps:
        return False, f"range violation: min {mn:.6g}, max {mx:.6g} outside [{lo}, {hi}]"
    mu = (lo + hi) * 0.5
    sigma = width / math.sqrt(12.0)
    m, s, _, _ = moments(x)
    tol_mu = max(0.02 * width, 6.0 * sigma / math.sqrt(max(n, 1)))
    tol_s = max(0.03 * width, 8.0 * sigma / math.sqrt(max(2 * n, 1)))
    if not close(m, mu, tol_mu):
        return False, f"mean {m:.5g} vs expected {mu:.5g} (tol {tol_mu:.3g})"
    if not close(s, sigma, tol_s):
        return False, f"std {s:.5g} vs expected {sigma:.5g} (tol {tol_s:.3g})"
    if n >= 512 and not (mn < lo + 0.15 * width and mx > hi - 0.15 * width):
        return False, f"weak range coverage: min {mn:.5g}, max {mx:.5g} in [{lo}, {hi}]"
    return True, f"n={n} mean={m:.4g} std={s:.4g} range=[{mn:.4g},{mx:.4g}]"


def compare_normal(actual: Any, expected: Any, cfg: dict[str, Any]) -> tuple[bool, str]:
    ok, msg = check_meta(actual, ref_tensor(expected))
    if not ok:
        return False, msg
    x = flat64(actual)
    n = x.numel()
    mu = float(cfg.get("mean", 0.0))
    sigma = float(cfg.get("std", 1.0))
    if not torch.isfinite(x).all():
        return False, "non-finite values"
    m, s, mn, mx = moments(x)
    tol_mu = max(0.03 * sigma, 6.0 * sigma / math.sqrt(max(n, 1)))
    tol_s = max(0.04 * sigma, 8.0 * sigma / math.sqrt(max(2 * n, 1)))
    if not close(m, mu, tol_mu):
        return False, f"mean {m:.5g} vs expected {mu:.5g} (tol {tol_mu:.3g})"
    if not close(s, sigma, tol_s):
        return False, f"std {s:.5g} vs expected {sigma:.5g} (tol {tol_s:.3g})"
    if n >= 1024:
        if not (mn < mu - 2.5 * sigma and mx > mu + 2.5 * sigma):
            return False, f"tails too short: min {mn:.4g}, max {mx:.4g} for N({mu},{sigma})"
        f1 = float(((x >= mu - sigma) & (x <= mu + sigma)).to(torch.float64).mean())
        f2 = float(((x >= mu - 2 * sigma) & (x <= mu + 2 * sigma)).to(torch.float64).mean())
        f3 = float(((x >= mu - 3 * sigma) & (x <= mu + 3 * sigma)).to(torch.float64).mean())
        if not (0.64 <= f1 <= 0.72):
            return False, f"P(|z|<=1) = {f1:.4f} outside [0.64, 0.72]"
        if not (0.935 <= f2 <= 0.972):
            return False, f"P(|z|<=2) = {f2:.4f} outside [0.935, 0.972]"
        if not (0.990 <= f3 <= 0.9995):
            return False, f"P(|z|<=3) = {f3:.4f} outside [0.990, 0.9995]"
        return True, f"n={n} mean={m:.4g} std={s:.4g} P1={f1:.3f} P2={f2:.3f} range=[{mn:.3g},{mx:.3g}]"
    return True, f"n={n} mean={m:.4g} std={s:.4g} range=[{mn:.4g},{mx:.4g}]"


def compare_exponential(actual: Any, expected: Any, cfg: dict[str, Any]) -> tuple[bool, str]:
    ok, msg = check_meta(actual, ref_tensor(expected))
    if not ok:
        return False, msg
    x = flat64(actual)
    n = x.numel()
    lambd = float(cfg.get("lambd", 1.0))
    mu = 1.0 / lambd
    if not torch.isfinite(x).all():
        return False, "non-finite values"
    if (x < -1e-7).any():
        return False, f"negative exponential sample: min {float(x.min()):.6g}"
    m, s, mn, mx = moments(x)
    tol_mu = max(0.03 * mu, 6.0 * mu / math.sqrt(max(n, 1)))
    tol_s = max(0.04 * mu, 8.0 * mu / math.sqrt(max(2 * n, 1)))
    if not close(m, mu, tol_mu):
        return False, f"mean {m:.5g} vs expected {mu:.5g} (tol {tol_mu:.3g})"
    if not close(s, mu, tol_s):
        return False, f"std {s:.5g} vs expected {mu:.5g} (tol {tol_s:.3g})"
    frac = float((x < mu).to(torch.float64).mean())
    exp_frac = 1.0 - math.exp(-1.0)
    tol_f = max(0.05, 6.0 * math.sqrt(exp_frac * (1 - exp_frac) / max(n, 1)))
    if not close(frac, exp_frac, tol_f):
        return False, f"P(x<1/lambda) {frac:.4f} vs expected {exp_frac:.4f} (tol {tol_f:.3g})"
    return True, f"n={n} mean={m:.4g} (exp {mu:.4g}) std={s:.4g} P(x<mu)={frac:.3f}"


def compare_cauchy(actual: Any, expected: Any, cfg: dict[str, Any]) -> tuple[bool, str]:
    ok, msg = check_meta(actual, ref_tensor(expected))
    if not ok:
        return False, msg
    x = flat64(actual)
    n = x.numel()
    median = float(cfg.get("median", 0.0))
    sigma = float(cfg.get("sigma", 1.0))
    if not torch.isfinite(x).all():
        return False, "non-finite values"
    q25 = float(torch.quantile(x, 0.25))
    q50 = float(torch.quantile(x, 0.50))
    q75 = float(torch.quantile(x, 0.75))
    iqr = q75 - q25
    m, s, mn, mx = moments(x)
    tol_med = max(0.03 * sigma, 6.0 * math.pi * sigma / (2.0 * math.sqrt(max(n, 1))))
    if not close(q50, median, tol_med):
        return False, f"median {q50:.5g} vs expected {median:.5g} (tol {tol_med:.3g})"
    tol_iqr = max(0.2 * sigma, 12.0 * sigma / math.sqrt(max(n, 1)))
    if not close(iqr, 2.0 * sigma, tol_iqr):
        return False, f"IQR {iqr:.5g} vs expected {2.0 * sigma:.5g} (tol {tol_iqr:.3g})"
    f1 = float((torch.abs(x - median) <= sigma).to(torch.float64).mean())
    f2 = float((torch.abs(x - median) <= 2.0 * sigma).to(torch.float64).mean())
    exp1 = 0.5
    exp2 = 2.0 * math.atan(2.0) / math.pi
    tol1 = max(0.04, 6.0 * math.sqrt(0.25 / max(n, 1)))
    tol2 = max(0.04, 6.0 * math.sqrt(exp2 * (1 - exp2) / max(n, 1)))
    if not close(f1, exp1, tol1):
        return False, f"P(|x-med|<=sigma) {f1:.4f} vs expected {exp1:.4f}"
    if not close(f2, exp2, tol2):
        return False, f"P(|x-med|<=2sigma) {f2:.4f} vs expected {exp2:.4f}"
    return True, f"n={n} median={q50:.4g} (exp {median:.4g}) IQR={iqr:.4g} (exp {2*sigma:.4g}) P1={f1:.3f}"


def compare_log_normal(actual: Any, expected: Any, cfg: dict[str, Any]) -> tuple[bool, str]:
    ok, msg = check_meta(actual, ref_tensor(expected))
    if not ok:
        return False, msg
    x = flat64(actual)
    if not torch.isfinite(x).all():
        return False, "non-finite values"
    if (x <= 0.0).any():
        return False, f"log-normal sample <= 0: min {float(x.min()):.6g}"
    mu = float(cfg.get("mean", 0.0))
    sigma = float(cfg.get("std", 1.0))
    lg = torch.log(x)
    n = lg.numel()
    m, s, _, _ = moments(lg)
    tol_mu = max(0.03 * sigma, 6.0 * sigma / math.sqrt(max(n, 1)))
    tol_s = max(0.04 * sigma, 8.0 * sigma / math.sqrt(max(2 * n, 1)))
    if not close(m, mu, tol_mu):
        return False, f"mean(log x) {m:.5g} vs expected {mu:.5g} (tol {tol_mu:.3g})"
    if not close(s, sigma, tol_s):
        return False, f"std(log x) {s:.5g} vs expected {sigma:.5g} (tol {tol_s:.3g})"
    return True, f"n={n} mean(log x)={m:.4g} std(log x)={s:.4g} min={float(x.min()):.4g}"


def compare_geometric(actual: Any, expected: Any, cfg: dict[str, Any]) -> tuple[bool, str]:
    ok, msg = check_meta(actual, ref_tensor(expected))
    if not ok:
        return False, msg
    x = flat64(actual)
    n = x.numel()
    p = float(cfg["p"])
    if (x < 1).any():
        return False, f"geometric sample < 1: min {float(x.min()):.6g}"
    if not torch.allclose(x, torch.round(x), atol=0.0):
        return False, "geometric samples are not integer-valued"
    mu = 1.0 / p
    var = (1.0 - p) / (p * p)
    m, s, mn, mx = moments(x)
    tol_mu = max(0.1, 6.0 * math.sqrt(var / max(n, 1)))
    tol_var = max(0.6, 0.45 * var)
    if not close(m, mu, tol_mu):
        return False, f"mean {m:.5g} vs expected {mu:.5g} (tol {tol_mu:.3g})"
    if not close(s * s, var, tol_var):
        return False, f"var {s*s:.5g} vs expected {var:.5g} (tol {tol_var:.3g})"
    frac1 = float((x == 1).to(torch.float64).mean())
    tol_f = max(0.05, 6.0 * math.sqrt(p * (1 - p) / max(n, 1)))
    if not close(frac1, p, tol_f):
        return False, f"P(X=1) {frac1:.4f} vs expected {p:.4f} (tol {tol_f:.3g})"
    return True, f"n={n} mean={m:.4g} var={s*s:.4g} P(X=1)={frac1:.3f} range=[{mn:.0f},{mx:.0f}]"


def compare_poisson(actual: Any, expected: Any, cfg: dict[str, Any]) -> tuple[bool, str]:
    ok, msg = check_meta(actual, ref_tensor(expected))
    if not ok:
        return False, msg
    rates = expected["rates"]
    x = flat64(actual)
    if not torch.isfinite(x).all() or (x < 0).any():
        return False, f"invalid poisson samples: min {float(x.min()):.6g}"
    if not torch.allclose(x, torch.round(x), atol=0.0):
        return False, "poisson samples are not integer-valued"
    r = flat64(rates)
    rows = int(expected["aten"].shape[0]) if expected["aten"].dim() >= 2 else 1
    per = x.numel() // rows
    details = []
    for row in range(rows):
        vals = x[row * per : (row + 1) * per]
        lam = float(r[row * per])
        m, s, _, _ = moments(vals)
        tol_mu = max(0.15, 6.0 * math.sqrt(lam / max(per, 1)))
        tol_var = max(0.4, 0.5 * lam + 0.5)
        if not close(m, lam, tol_mu):
            return False, f"row {row}: mean {m:.4g} vs lambda {lam:.4g} (tol {tol_mu:.3g})"
        if not close(s * s, lam, tol_var):
            return False, f"row {row}: var {s*s:.4g} vs lambda {lam:.4g} (tol {tol_var:.3g})"
        details.append(f"row{row}: mean={m:.3f} var={s*s:.3f} (lambda={lam:.3g})")
    return True, "; ".join(details)
