"""Flat, backend-agnostic kernel wrapper.

The wrapper always exposes the same 12 tensor slots (8 inputs + 4 outputs) so a
single shared ``@T.macro`` body can be used for both the CUDA and the Ascend
CANN prim_func.  Unused slots are passed tiny dummy buffers by the host wrapper.
"""

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from .common import compile_prim_func, normalize_backend, triton_tl_dtype

NUM_INPUT_SLOTS = 8
NUM_OUTPUT_SLOTS = 4
TOTAL_SLOTS = NUM_INPUT_SLOTS + NUM_OUTPUT_SLOTS


@dataclass(frozen=True)
class Slot:
    """Description of one flat buffer slot passed to a kernel."""

    length: int = 1
    dtype: str = "float32"


def make_slots(inputs: Sequence[Slot] = (), outputs: Sequence[Slot] = ()) -> list[Slot]:
    """Pad input/output slot lists to the fixed 8+4 kernel signature."""
    if len(inputs) > NUM_INPUT_SLOTS:
        raise ValueError(f"at most {NUM_INPUT_SLOTS} input slots are supported, got {len(inputs)}")
    if len(outputs) > NUM_OUTPUT_SLOTS:
        raise ValueError(f"at most {NUM_OUTPUT_SLOTS} output slots are supported, got {len(outputs)}")
    in_slots = list(inputs) + [Slot(1, "float32")] * (NUM_INPUT_SLOTS - len(inputs))
    out_slots = list(outputs) + [Slot(1, "float32")] * (NUM_OUTPUT_SLOTS - len(outputs))
    return in_slots + out_slots


def alloc_slot_tensor(slot: Slot, device: torch.device) -> torch.Tensor:
    from .common import TL_TO_TORCH_DTYPE

    return torch.empty(max(1, int(slot.length)), dtype=TL_TO_TORCH_DTYPE[slot.dtype], device=device)


def alloc_flat_buffers(slots: Sequence[Slot], device: torch.device) -> list[torch.Tensor]:
    """Allocate all 12 slot buffers (inputs too); callers copy real inputs in."""
    return [alloc_slot_tensor(s, device) for s in slots]


def build_flat_prim_func(
    backend: str,
    slots: Sequence[Slot],
    macro: Any,
    grid: int,
    threads: int,
):
    """Build a PrimFunc with a fixed 12-buffer signature wrapping *macro*."""
    backend = normalize_backend(backend)
    if len(slots) != TOTAL_SLOTS:
        raise ValueError(f"expected {TOTAL_SLOTS} slots, got {len(slots)}")
    grid = max(1, int(grid))
    threads = int(threads)
    if threads <= 0 or threads > 1024:
        raise ValueError(f"threads must be in 1..1024, got {threads}")

    import tilelang.language as T

    s = list(slots)

    if backend == "cuda":

        @T.prim_func
        def main(
            I0: T.Tensor((s[0].length,), s[0].dtype),
            I1: T.Tensor((s[1].length,), s[1].dtype),
            I2: T.Tensor((s[2].length,), s[2].dtype),
            I3: T.Tensor((s[3].length,), s[3].dtype),
            I4: T.Tensor((s[4].length,), s[4].dtype),
            I5: T.Tensor((s[5].length,), s[5].dtype),
            I6: T.Tensor((s[6].length,), s[6].dtype),
            I7: T.Tensor((s[7].length,), s[7].dtype),
            O0: T.Tensor((s[8].length,), s[8].dtype),
            O1: T.Tensor((s[9].length,), s[9].dtype),
            O2: T.Tensor((s[10].length,), s[10].dtype),
            O3: T.Tensor((s[11].length,), s[11].dtype),
        ):
            with T.Kernel(grid, threads=threads) as bx:
                for tid in T.Parallel(threads):
                    macro(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid)

        return main

    import tilelang.ascend.language as TA

    @TA.prim_func
    def main(
        I0: TA.Tensor((s[0].length,), s[0].dtype),
        I1: TA.Tensor((s[1].length,), s[1].dtype),
        I2: TA.Tensor((s[2].length,), s[2].dtype),
        I3: TA.Tensor((s[3].length,), s[3].dtype),
        I4: TA.Tensor((s[4].length,), s[4].dtype),
        I5: TA.Tensor((s[5].length,), s[5].dtype),
        I6: TA.Tensor((s[6].length,), s[6].dtype),
        I7: TA.Tensor((s[7].length,), s[7].dtype),
        O0: TA.Tensor((s[8].length,), s[8].dtype),
        O1: TA.Tensor((s[9].length,), s[9].dtype),
        O2: TA.Tensor((s[10].length,), s[10].dtype),
        O3: TA.Tensor((s[11].length,), s[11].dtype),
    ):
        with TA.Kernel(grid) as bx:
            with TA.SimtVF(threads=threads):
                for tid in TA.Parallel(threads):
                    macro(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid)

    return main


# Built PrimFuncs are cached on the host side as well: macro_factory() constructs a
# fresh TIR PrimFunc on every call, which costs milliseconds of Python/TIR overhead
# even though the compiled kernel is cached.  Reusing the PrimFunc keeps repeated
# eager calls fast (important for graph-incompatible / wall-clock workloads).
_PRIM_CACHE: dict[tuple[str, str, str], Any] = {}


def run_flat_kernel(
    op_name: str,
    backend: str,
    key: str,
    slots: Sequence[Slot],
    macro_factory: Callable[[], Any],
    grid: int,
    threads: int,
    buffers: Sequence[torch.Tensor],
) -> None:
    """Compile (cached) and invoke the flat kernel with preallocated slot buffers."""
    if len(buffers) != TOTAL_SLOTS:
        raise ValueError(f"expected {TOTAL_SLOTS} buffers, got {len(buffers)}")
    backend = normalize_backend(backend)
    cache_key = (backend, op_name, key)
    prim = _PRIM_CACHE.get(cache_key)
    if prim is None:
        prim = build_flat_prim_func(backend, slots, macro_factory(), grid, threads)
        _PRIM_CACHE[cache_key] = prim
    kernel = compile_prim_func(op_name, key, prim, backend)
    kernel(*buffers)


def flat_slots_for_kernel(n: int, threads: int = 256) -> tuple[int, int]:
    """Return (grid, threads) covering *n* output elements."""
    from .common import ceildiv

    if n <= 0:
        return 1, threads
    return ceildiv(n, threads), threads


__all__ = [
    "NUM_INPUT_SLOTS",
    "NUM_OUTPUT_SLOTS",
    "TOTAL_SLOTS",
    "Slot",
    "make_slots",
    "alloc_slot_tensor",
    "alloc_flat_buffers",
    "build_flat_prim_func",
    "run_flat_kernel",
    "flat_slots_for_kernel",
]