"""Shared helpers for the matmul operator family (CUDA + CANN)."""

from typing import Any, Callable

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
    """Create a reproducible tensor on CPU (local RNG) and move it to *device*."""
    shape = tuple(int(s) for s in shape)
    gen = torch.Generator().manual_seed(int(seed))
    t = torch.randn(shape, generator=gen, dtype=torch.float32) * float(scale)
    return t.to(device=device, dtype=dtype)


def deterministic_complex(shape, device, seed=0, scale=1.0, dtype=torch.complex64):
    shape = tuple(int(s) for s in shape)
    gen = torch.Generator().manual_seed(int(seed))
    re = torch.randn(shape, generator=gen, dtype=torch.float32) * float(scale)
    im = torch.randn(shape, generator=gen, dtype=torch.float32) * float(scale)
    return torch.complex(re, im).to(device=device, dtype=dtype)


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
    cuda_impl: Callable | None = None,
    cuda_build_kernels: Callable | None = None,
) -> OpCase:
    def build_kernels(cfg: dict[str, Any], backend: str):
        backend = normalize_backend(backend)
        if backend == "cuda" and cuda_build_kernels is not None:
            tuned = cuda_build_kernels(cfg)
            if tuned is not None:
                return tuned
        in_slots, out_slots = slots_fn(cfg)
        slots = make_slots(in_slots, out_slots)
        grid, threads = grid_threads_fn(cfg)
        return [build_flat_prim_func(backend, slots, macro_fn(cfg), grid, threads)]

    def impl(inputs: dict[str, Any], cfg: dict[str, Any], backend: str):
        backend = normalize_backend(backend)
        if backend == "cuda" and cuda_impl is not None and not inplace:
            tuned = cuda_impl(inputs, cfg)
            if tuned is not None:
                return tuned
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


__all__ = ["deterministic_tensor", "deterministic_complex", "make_case"]
