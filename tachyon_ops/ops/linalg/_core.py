"""Shared helpers for the linalg operator family (CUDA + CANN)."""

from typing import Any, Callable

import numpy as np
import torch

from ...common import config_key, flatten_tensor, normalize_backend, unflatten_tensor
from ...flat import (
    Slot,
    alloc_slot_tensor,
    build_flat_prim_func,
    make_slots,
    run_flat_kernel,
)
from ...registry import OpCase, register


def deterministic_tensor(shape, device, seed=0, scale=1.0, dtype=torch.float32):
    """Reproducible tensor built on CPU with a local RNG and moved to *device*."""
    shape = tuple(int(s) for s in shape)
    gen = torch.Generator().manual_seed(int(seed))
    t = torch.randn(shape, generator=gen, dtype=torch.float32) * float(scale)
    return t.to(device=device, dtype=dtype)


def gen_spd(n, device, seed=0, shift=4.0):
    """Deterministic symmetric positive-definite matrix: X @ X.T + shift * I."""
    n = int(n)
    gen = torch.Generator().manual_seed(int(seed))
    x = torch.randn((n, n), generator=gen, dtype=torch.float32)
    a = x @ x.T + float(shift) * torch.eye(n, dtype=torch.float32)
    return a.contiguous().to(device)


def gen_diag_dominant_sym(n, device, seed=1, diag_base=10.0):
    """Diagonal-dominant symmetric matrix; Bunch-Kaufman picks identity pivots."""
    n = int(n)
    gen = torch.Generator().manual_seed(int(seed))
    x = torch.randn((n, n), generator=gen, dtype=torch.float32)
    s = (x + x.T) * 0.5
    s = s + torch.diag(torch.arange(n, dtype=torch.float32) + float(diag_base))
    return s.contiguous().to(device)


def make_case(
    name: str,
    group: str,
    config: dict[str, Any],
    make_inputs: Callable[[torch.device, dict[str, Any]], dict[str, Any]],
    reference: Callable[[dict[str, Any], dict[str, Any]], Any],
    slots_fn: Callable[[dict[str, Any]], tuple[list[Slot], list[Slot]]],
    macro_fn: Callable[[dict[str, Any]], Any],
    grid_threads_fn: Callable[[dict[str, Any]], tuple[int, int]],
    pack_inputs: Callable[[dict[str, Any], dict[str, Any]], list[torch.Tensor]],
    unpack_outputs: Callable[[list[torch.Tensor], dict[str, Any], dict[str, Any]], Any],
    compare: Callable | None = None,
    tol: tuple[float, float] | None = None,
    inplace: bool = False,
    cann_mode: str = "kernel",
    notes: str = "",
) -> OpCase:
    def build_kernels(cfg: dict[str, Any], backend: str):
        backend = normalize_backend(backend)
        in_slots, out_slots = slots_fn(cfg)
        slots = make_slots(in_slots, out_slots)
        grid, threads = grid_threads_fn(cfg)
        return [build_flat_prim_func(backend, slots, macro_fn(cfg), grid, threads)]

    def impl(inputs: dict[str, Any], cfg: dict[str, Any], backend: str):
        backend = normalize_backend(backend)
        in_slots, out_slots = slots_fn(cfg)
        slots = make_slots(in_slots, out_slots)
        grid, threads = grid_threads_fn(cfg)
        flat_ins = pack_inputs(inputs, cfg)
        device = flat_ins[0].device
        buffers = [alloc_slot_tensor(s, device) for s in slots]
        for i, t in enumerate(flat_ins):
            buffers[i] = t
        key = config_key(cfg) + "|" + name + "|" + backend
        run_flat_kernel(
            name, backend, key, slots, lambda: macro_fn(cfg), grid, threads, buffers
        )
        if inplace:
            self_t = inputs["self"]
            if not self_t.is_contiguous():
                self_t.copy_(unflatten_tensor(buffers[0], tuple(self_t.shape), self_t.dtype))
            return self_t
        return unpack_outputs(buffers[8 : 8 + len(out_slots)], cfg, inputs)

    return register(
        OpCase(
            name=name,
            group=group,
            config=config,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            compare=compare,
            tol=tol,
            cann_mode=cann_mode,
            inplace=inplace,
            notes=notes,
        )
    )


# ---------------------------------------------------------------------------
# comparison helpers (invariant checks for sign/order-ambiguous decompositions)
# ---------------------------------------------------------------------------
def _cpu_f64(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float64).numpy()


def _cpu_c128(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.complex128).numpy()


def match_eigenvalues(wa: np.ndarray, we: np.ndarray, rtol: float = 2e-3, atol: float = 2e-3):
    """Greedy one-to-one matching of eigenvalues (order is not defined by ATen)."""
    wa = np.asarray(wa, dtype=np.complex128).reshape(-1)
    we = np.asarray(we, dtype=np.complex128).reshape(-1)
    if wa.shape != we.shape:
        return False, f"eigenvalue shape mismatch: {wa.shape} vs {we.shape}", 0.0
    n = int(we.size)
    used = [False] * n
    max_err = 0.0
    for e in we:
        best = -1
        best_d = float("inf")
        for i in range(n):
            if not used[i]:
                d = float(abs(wa[i] - e))
                if d < best_d:
                    best_d = d
                    best = i
        if best < 0:
            return False, "no unmatched eigenvalue available", max_err
        tol = atol + rtol * float(abs(e))
        if best_d > tol:
            return (
                False,
                f"eigenvalue mismatch: expected {e}, nearest actual {wa[best]} (diff {best_d:.3e} > tol {tol:.3e})",
                max_err,
            )
        used[best] = True
        max_err = max(max_err, best_d)
    return True, f"max eigenvalue diff {max_err:.3e}", max_err


def check_shapes_dtypes(actual, expected):
    """Check that a tuple output matches expected tensor shapes/dtypes."""
    if not isinstance(actual, (tuple, list)) or not isinstance(expected, (tuple, list)):
        return False, f"expected tuple output, got {type(actual).__name__}"
    if len(actual) != len(expected):
        return False, f"output count mismatch: {len(actual)} vs {len(expected)}"
    for i, (a, e) in enumerate(zip(actual, expected)):
        if not isinstance(a, torch.Tensor):
            return False, f"output[{i}] is {type(a).__name__}, expected Tensor"
        if tuple(a.shape) != tuple(e.shape):
            return False, f"output[{i}] shape mismatch: {tuple(a.shape)} vs {tuple(e.shape)}"
        if a.dtype != e.dtype:
            return False, f"output[{i}] dtype mismatch: {a.dtype} vs {e.dtype}"
    return True, ""


__all__ = [
    "deterministic_tensor",
    "gen_spd",
    "gen_diag_dominant_sym",
    "make_case",
    "match_eigenvalues",
    "check_shapes_dtypes",
    "_cpu_f64",
    "_cpu_c128",
]
