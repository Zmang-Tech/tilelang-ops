"""Shared backend, dtype and lowering utilities for the TileLang operator library."""

from __future__ import annotations

import json
import os
from typing import Any, Iterable, Sequence

import torch

SUPPORTED_BACKENDS = ("cuda", "cann")

# Torch dtype -> TileLang dtype string.  Complex types are handled through
# their real views (two floats) so they work on both CUDA and Ascend.
TORCH_TO_TL_DTYPE = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float64: "float64",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.bool: "bool",
}

TORCH_DTYPE_BY_NAME = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "bool": torch.bool,
    "complex64": torch.complex64,
    "complex128": torch.complex128,
}

# TileLang dtype -> torch dtype
TL_TO_TORCH_DTYPE = {v: k for k, v in TORCH_TO_TL_DTYPE.items()}


def normalize_backend(backend: str) -> str:
    b = str(backend).lower()
    if b in ("cuda", "gpu", "nvidia"):
        return "cuda"
    if b in ("cann", "ascend", "npu"):
        return "cann"
    if b == "auto":
        return "cuda" if torch.cuda.is_available() else "cann"
    raise ValueError(f"unsupported backend {backend!r}; expected cuda or cann")


def torch_dtype_of(dtype: Any) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str) and dtype in TORCH_DTYPE_BY_NAME:
        return TORCH_DTYPE_BY_NAME[dtype]
    raise ValueError(f"unsupported dtype {dtype!r}")


def triton_tl_dtype(dtype: Any) -> str:
    d = torch_dtype_of(dtype)
    if d in TORCH_TO_TL_DTYPE:
        return TORCH_TO_TL_DTYPE[d]
    if d == torch.complex64:
        return "float32"
    if d == torch.complex128:
        return "float64"
    raise ValueError(f"dtype {dtype!r} cannot be represented in a TileLang kernel")


def is_complex_dtype(dtype: Any) -> bool:
    d = torch_dtype_of(dtype)
    return d in (torch.complex64, torch.complex128)


def resolve_target(backend: str) -> Any:
    """Return the TileLang target for a backend, honouring the same env vars as build.sh."""
    backend = normalize_backend(backend)
    if backend == "cuda":
        raw = (
            os.environ.get("TILELANG_CUDA_TARGET")
            or os.environ.get("TILELANG_TARGET")
            or os.environ.get("TILELANG_DEFAULT_TARGET")
        )
        if raw:
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return raw.strip()
        arch = os.environ.get("TILELANG_ARCH") or ""
        if not arch:
            try:
                if torch.cuda.is_available():
                    from tilelang.contrib import nvcc

                    cap = torch.cuda.get_device_capability(torch.cuda.current_device())
                    arch = "sm_" + nvcc.get_target_arch(cap)
            except Exception:
                arch = ""
        if not arch:
            arch = os.environ.get("TILELANG_FALLBACK_ARCH", "sm_90")
        return {"kind": "cuda", "arch": arch}
    raw = (
        os.environ.get("TILELANG_CANN_TARGET")
        or os.environ.get("TILELANG_TARGET")
        or os.environ.get("TILELANG_DEFAULT_TARGET")
    )
    if raw:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw.strip()
    return "ascend"


_KERNEL_CACHE: dict[tuple[str, str, str], Any] = {}


def upper_target_cache_key(backend: str) -> str:
    target = resolve_target(backend)
    return json.dumps(target, sort_keys=True) if isinstance(target, dict) else str(target)


def lower_prim_func(prim_func: Any, backend: str) -> str:
    """Lower a PrimFunc to device source text without requiring the runtime."""
    import tilelang
    from tilelang import tvm

    target = resolve_target(backend)
    target_obj = tvm.target.Target(target)
    with target_obj:
        artifact = tilelang.lower(prim_func, target=target_obj)
    return str(artifact.kernel_source)


def is_cuda_available() -> bool:
    try:
        return torch.cuda.is_available()
    except Exception:
        return False


def is_npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    try:
        return hasattr(torch, "npu") and torch.npu.is_available()
    except Exception:
        return False


def runtime_available(backend: str) -> bool:
    backend = normalize_backend(backend)
    return is_cuda_available() if backend == "cuda" else is_npu_available()


def device_for(backend: str) -> torch.device:
    backend = normalize_backend(backend)
    if backend == "cuda":
        if not is_cuda_available():
            raise RuntimeError("CUDA runtime is not available on this host")
        return torch.device("cuda")
    if not is_npu_available():
        raise RuntimeError("Ascend NPU runtime is not available on this host")
    return torch.device("npu")


def compile_prim_func(
    op_name: str,
    config_key: str,
    prim_func: Any,
    backend: str,
    *,
    use_cache: bool = True,
) -> Any:
    """Compile a PrimFunc with tvm_ffi, caching compiled kernels per process."""
    import tilelang

    backend = normalize_backend(backend)
    if not runtime_available(backend):
        raise RuntimeError(f"{backend} runtime is not available on this host")
    key = (backend, op_name, config_key)
    if use_cache and key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    target = resolve_target(backend)
    kernel = tilelang.compile(prim_func, target=target, execution_backend="tvm_ffi")
    if use_cache:
        _KERNEL_CACHE[key] = kernel
    return kernel


def clear_kernel_cache() -> None:
    _KERNEL_CACHE.clear()


def prod(shape: Sequence[int]) -> int:
    result = 1
    for s in shape:
        result *= int(s)
    return result


def ceildiv(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def broadcast_shapes(*shapes: Sequence[int]) -> tuple[int, ...]:
    ndim = max((len(s) for s in shapes), default=0)
    out = [1] * ndim
    for shape in shapes:
        offset = ndim - len(shape)
        for i, dim in enumerate(shape):
            dim = int(dim)
            idx = offset + i
            if out[idx] == 1:
                out[idx] = dim
            elif dim not in (1, out[idx]):
                raise ValueError(f"shapes {shapes} are not broadcastable")
    return tuple(out)


def contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * int(shape[i + 1])
    return tuple(strides)


def broadcast_input_layout(in_shape: Sequence[int], out_shape: Sequence[int]):
    """Return (padded_shape, strides) for reading a contiguous input as a broadcast of out_shape."""
    in_shape = tuple(int(d) for d in in_shape)
    out_shape = tuple(int(d) for d in out_shape)
    ndim = len(out_shape)
    if len(in_shape) > ndim:
        raise ValueError(f"input shape {in_shape} has more dims than output {out_shape}")
    pad = ndim - len(in_shape)
    padded_shape = (1,) * pad + in_shape
    base_strides = contiguous_strides(in_shape)
    strides = [0] * ndim
    for i in range(ndim):
        if padded_shape[i] == 1:
            strides[i] = 0
        else:
            # stride of the matching original dimension
            orig_idx = i - pad
            strides[i] = base_strides[orig_idx]
    return padded_shape, tuple(strides)


def flatten_tensor(t: torch.Tensor) -> torch.Tensor:
    """Flatten a tensor for a flat kernel slot; complex tensors become float views."""
    if t.is_complex():
        return torch.view_as_real(t.contiguous()).reshape(-1)
    return t.contiguous().reshape(-1)


def unflatten_tensor(
    buf: torch.Tensor,
    shape: Sequence[int],
    dtype: Any,
    *,
    complex_out: bool = False,
) -> torch.Tensor:
    d = torch_dtype_of(dtype)
    shape = tuple(int(s) for s in shape)
    if complex_out or d in (torch.complex64, torch.complex128):
        base = torch.float32 if d in (torch.complex64, torch.float32) else torch.float64
        return torch.view_as_complex(buf.reshape(*shape, 2).contiguous()).to(d)
    return buf.reshape(shape).to(d)


def clone_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(clone_value(v) for v in value)
    if isinstance(value, list):
        return [clone_value(v) for v in value]
    return value


def clone_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    return {k: clone_value(v) for k, v in inputs.items()}


def config_key(config: dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, default=str)


__all__ = [
    "SUPPORTED_BACKENDS",
    "TORCH_TO_TL_DTYPE",
    "TORCH_DTYPE_BY_NAME",
    "TL_TO_TORCH_DTYPE",
    "normalize_backend",
    "torch_dtype_of",
    "triton_tl_dtype",
    "is_complex_dtype",
    "resolve_target",
    "lower_prim_func",
    "is_cuda_available",
    "is_npu_available",
    "runtime_available",
    "device_for",
    "compile_prim_func",
    "clear_kernel_cache",
    "prod",
    "ceildiv",
    "broadcast_shapes",
    "contiguous_strides",
    "broadcast_input_layout",
    "flatten_tensor",
    "unflatten_tensor",
    "clone_value",
    "clone_inputs",
    "config_key",
]