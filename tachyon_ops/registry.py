"""Operator case registry shared by every op family."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch

from .common import (
    clone_inputs,
    config_key,
    normalize_backend,
    torch_dtype_of,
)
from .naming import prefix_op_name


@dataclass
class OpCase:
    """Definition + verification contract for one TachyonOps operator.

    ``name`` is always the canonical TachyonOps name with the ``tachyon_`` prefix
    (e.g. ``tachyon_add``).  Registration helpers may pass the bare ATen base name;
    :func:`register` normalises it once.
    """

    name: str
    group: str
    config: dict[str, Any]
    make_inputs: Callable[[torch.device, dict[str, Any]], dict[str, Any]]
    reference: Callable[[dict[str, Any], dict[str, Any]], Any]
    impl: Callable[[dict[str, Any], dict[str, Any], str], Any]
    build_kernels: Optional[Callable[[dict[str, Any], str], list[Any]]] = None
    compare: Optional[Callable[[Any, Any, dict[str, Any]], tuple[bool, str]]] = None
    tol: Optional[tuple[float, float]] = None
    cann_mode: str = "kernel"  # "kernel" = lower/compile device kernel(s), "host" = host-side only
    inplace: bool = False
    notes: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


CASES: dict[str, OpCase] = {}

_OPS_LOADED = False


def _ensure_ops_loaded() -> None:
    """Import the operator families on first registry use (idempotent, lazy)."""
    global _OPS_LOADED
    if _OPS_LOADED:
        return
    _OPS_LOADED = True
    import importlib

    importlib.import_module("tachyon_ops.ops")


def register(case: OpCase) -> OpCase:
    """Register an operator under its canonical ``tachyon_<op>`` name."""
    case.name = prefix_op_name(case.name)
    if case.name in CASES:
        old = CASES[case.name]
        raise RuntimeError(f"duplicate operator registration for {case.name!r} (groups {old.group} / {case.group})")
    normalize_backend("cuda")  # sanity import
    CASES[case.name] = case
    return case


def resolve_op_name(name: str) -> str | None:
    """Resolve a canonical ``tachyon_<op>`` name or its bare ATen alias."""
    _ensure_ops_loaded()
    key = prefix_op_name(name)
    return key if key in CASES else None


def get_case(name: str) -> OpCase:
    key = resolve_op_name(name)
    if key is None:
        raise KeyError(
            f"operator {name!r} is not registered "
            f"(canonical names use the 'tachyon_' prefix, e.g. {prefix_op_name(name)!r})"
        )
    return CASES[key]


def has_case(name: str) -> bool:
    return resolve_op_name(name) is not None


def all_cases() -> dict[str, OpCase]:
    _ensure_ops_loaded()
    return CASES


def list_names() -> list[str]:
    _ensure_ops_loaded()
    return sorted(CASES)


def merge_config(case: OpCase, config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    merged = dict(case.config)
    if config:
        merged.update(config)
    return merged


def build_op_kernel(name: str, config: Optional[dict[str, Any]] = None, backend: str = "cuda"):
    """Build the primary PrimFunc for src/tachyon_<op>/tachyon_<op>.py."""
    case = get_case(name)
    cfg = merge_config(case, config)
    if case.build_kernels is None:
        return None
    kernels = case.build_kernels(cfg, normalize_backend(backend))
    if not kernels:
        return None
    return kernels[0]


def run_op(name: str, backend: str, config: Optional[dict[str, Any]] = None, inputs: Optional[dict[str, Any]] = None):
    """Run one registered operator on a backend.  Used by library users/tests."""
    case = get_case(name)
    cfg = merge_config(case, config)
    backend = normalize_backend(backend)
    if inputs is None:
        from .common import device_for

        inputs = case.make_inputs(device_for(backend), cfg)
    return case.impl(inputs, cfg, backend)


# ---------------------------------------------------------------------------
# Generic comparison helpers
# ---------------------------------------------------------------------------

DEFAULT_TOL = {
    torch.float32: (1e-4, 1e-5),
    torch.float16: (1e-2, 1e-2),
    torch.bfloat16: (2e-2, 2e-2),
    torch.float64: (1e-6, 1e-7),
    torch.complex64: (1e-4, 1e-5),
    torch.complex128: (1e-6, 1e-7),
}


def _tensor_detail(actual: torch.Tensor, expected: torch.Tensor, rtol: float, atol: float) -> tuple[bool, float, str]:
    if tuple(actual.shape) != tuple(expected.shape):
        return False, float("inf"), f"shape mismatch: actual {tuple(actual.shape)} vs expected {tuple(expected.shape)}"
    if actual.dtype != expected.dtype:
        return False, float("inf"), f"dtype mismatch: actual {actual.dtype} vs expected {expected.dtype}"
    a = actual.detach().cpu()
    e = expected.detach().cpu()
    if expected.is_complex():
        a_f = torch.view_as_real(a.contiguous()).to(torch.complex128 if a.dtype == torch.complex128 else torch.complex64)
        e_f = torch.view_as_real(e.contiguous()).to(a_f.dtype)
        a_f = a_f.to(torch.complex128 if a_f.dtype == torch.complex128 else torch.complex64)
        # convert to float64 view for a uniform numerical check
        a_r = torch.view_as_real(a.contiguous()).to(torch.float64)
        e_r = torch.view_as_real(e.contiguous()).to(torch.float64)
        if a_r.numel() == 0:
            return True, 0.0, "empty"
        diff = (a_r - e_r).abs()
        ok = torch.allclose(a_r, e_r, rtol=rtol, atol=atol, equal_nan=True)
        finite = torch.isfinite(diff)
        max_err = float(diff[finite].max().item()) if finite.any() else float("inf")
        return bool(ok), max_err, ""
    if expected.dtype in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        if a.numel() == 0:
            return True, 0.0, "empty"
        ok = torch.equal(a, e)
        diff = (a.to(torch.int64) - e.to(torch.int64)).abs()
        return bool(ok), float(diff.max().item()), "" if ok else f"max abs diff {int(diff.max().item())}"
    if not (expected.is_floating_point()):
        ok = torch.equal(a, e)
        return bool(ok), 0.0 if ok else float("inf"), "" if ok else "values differ"
    if a.numel() == 0:
        return True, 0.0, "empty"
    a_f = a.to(torch.float64)
    e_f = e.to(torch.float64)
    ok = torch.allclose(a_f, e_f, rtol=rtol, atol=atol, equal_nan=True)
    diff = (a_f - e_f).abs()
    finite = torch.isfinite(diff)
    max_err = float(diff[finite].max().item()) if finite.any() else float("inf")
    if ok:
        return True, max_err, ""
    # Find worst finite location for diagnostics.
    if finite.any():
        idx = int(torch.nan_to_num(diff, nan=-1.0, posinf=1e30, neginf=1e30).argmax().item())
        av = float(a_f.reshape(-1)[idx].item())
        ev = float(e_f.reshape(-1)[idx].item())
        return False, max_err, f"max abs diff {max_err:.3e} at flat index {idx}: actual {av:.8g} vs expected {ev:.8g}"
    return False, max_err, "non-finite mismatch"


def compare_values(actual: Any, expected: Any, tol: Optional[tuple[float, float]] = None) -> tuple[bool, str]:
    """Recursively compare tensors/Python values with dtype-aware tolerances."""
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor):
            return False, f"expected Tensor, got {type(actual).__name__}"
        if tol is None:
            tol = DEFAULT_TOL.get(expected.dtype, (1e-4, 1e-5))
        ok, max_err, msg = _tensor_detail(actual, expected, tol[0], tol[1])
        return ok, (msg if msg else f"max_abs_err={max_err:.3e}")
    if isinstance(expected, (tuple, list)):
        if not isinstance(actual, (tuple, list)):
            return False, f"expected {type(expected).__name__} of length {len(expected)}, got {type(actual).__name__}"
        if len(actual) != len(expected):
            return False, f"length mismatch: actual {len(actual)} vs expected {len(expected)}"
        details = []
        for i, (a, e) in enumerate(zip(actual, expected)):
            ok, msg = compare_values(a, e, tol)
            if not ok:
                return False, f"[{i}] {msg}"
            details.append(msg)
        return True, "; ".join(details[:4])
    if isinstance(expected, bool):
        ok = bool(actual) == expected
        return ok, "" if ok else f"actual {actual!r} vs expected {expected!r}"
    if isinstance(expected, (int, float)):
        if isinstance(actual, torch.Tensor):
            actual = actual.detach().cpu().item()
        if isinstance(expected, float):
            rtol, atol = tol or (1e-4, 1e-5)
            ok = abs(float(actual) - float(expected)) <= atol + rtol * abs(float(expected))
            return ok, "" if ok else f"actual {actual!r} vs expected {expected!r}"
        ok = int(actual) == int(expected)
        return ok, "" if ok else f"actual {actual!r} vs expected {expected!r}"
    if expected is None:
        return actual is None, "" if actual is None else f"expected None, got {actual!r}"
    if isinstance(expected, str):
        return actual == expected, "" if actual == expected else f"actual {actual!r} vs expected {expected!r}"
    return actual == expected, "" if actual == expected else f"actual {actual!r} vs expected {expected!r}"


__all__ = [
    "OpCase",
    "CASES",
    "register",
    "get_case",
    "has_case",
    "all_cases",
    "list_names",
    "merge_config",
    "build_op_kernel",
    "run_op",
    "compare_values",
    "DEFAULT_TOL",
]