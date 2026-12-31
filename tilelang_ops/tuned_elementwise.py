"""Vectorized CUDA fast path for the declarative elementwise family.

The generic path in :mod:`tilelang_ops.elementwise_core` launches one thread
per output element.  For contiguous, equal-shaped operands this module builds
a CUDA PrimFunc that instead

* moves 128-bit vectors per thread (``float4``/``int4`` for 32-bit dtypes,
  ``double2``/``longlong2`` for 64-bit dtypes);
* gives every thread ``ELEMS_PER_THREAD`` elements as ``loop`` block-local
  vector loads (contiguous within the block, mirroring the layout of PyTorch's
  ``vectorized_elementwise_kernel``), so a block covers a contiguous chunk;
* folds very large grids with a grid-stride loop capped at ``MAX_BLOCKS``;
* handles the ``n % vec`` tail with scalar accesses in the same kernel.

Only homogeneous 32/64-bit dtypes are vectorized.  Broadcast shapes, mixed
dtypes, bool and half precision keep the generic scalar kernel, and callers
fall back to it whenever an operand pointer is not 16-byte aligned.
"""

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from .flat import TOTAL_SLOTS, Slot

# 128-bit vector width (elements) per supported homogeneous dtype.
VEC_WIDTH_BY_DTYPE = {
    "float32": 4,
    "int32": 4,
    "float64": 2,
    "int64": 2,
}

# Launch geometry (matches PyTorch's sm_86 vectorized pointwise kernel: 128
# threads x 8 elements per thread for 32-bit dtypes).  ``MAX_BLOCKS`` bounds
# the grid on very large inputs; larger inputs use a grid-stride loop.
VECTOR_THREADS = 128
ELEMS_PER_THREAD = 8
MAX_BLOCKS = 16384


@dataclass(frozen=True)
class VectorPlan:
    """Launch geometry of one vectorized elementwise kernel."""

    n: int
    vec: int
    threads: int
    grid: int
    passes: int
    n_vec: int
    tail: int
    alignment: int
    loop: int
    per_block: int


def plan_vector(
    n: int,
    tl_dtypes: Sequence[str],
    *,
    threads: int = VECTOR_THREADS,
    max_blocks: int = MAX_BLOCKS,
    elems_per_thread: Optional[int] = None,
) -> Optional[VectorPlan]:
    """Return a launch plan when *n* elements can use the vectorized path.

    The fast path only applies to a single homogeneous dtype that maps to a
    128-bit vector load (float32/int32/float64/int64).  Mixed dtypes, bool and
    half precision keep the generic scalar kernel.
    """
    if n <= 0:
        return None
    unique = set(tl_dtypes)
    if len(unique) != 1:
        return None
    dtype = next(iter(unique))
    vec = VEC_WIDTH_BY_DTYPE.get(dtype)
    if vec is None:
        return None
    n_vec = n // vec
    tail = n - n_vec * vec
    # Small tensors use fewer elements per thread so more blocks / SMs are active
    # (matches PyTorch's 4-elements/thread layout for N <= 4096).
    ept = ELEMS_PER_THREAD if elems_per_thread is None else int(elems_per_thread)
    if elems_per_thread is None and n <= 4096:
        ept = 4
    loop = max(1, ept // vec)
    per_block = threads * loop
    grid = min(max(1, (n_vec + per_block - 1) // per_block), max_blocks) if n_vec else 1
    passes = (n_vec + grid * per_block - 1) // (grid * per_block) if n_vec else 0
    return VectorPlan(
        n=n,
        vec=vec,
        threads=threads,
        grid=grid,
        passes=passes,
        n_vec=n_vec,
        tail=tail,
        alignment=16,
        loop=loop,
        per_block=per_block,
    )


def build_vectorized_prim_func(
    *,
    plan: VectorPlan,
    slots: Sequence[Slot],
    arity: int,
    inplace: bool,
    multi_output: bool,
    num_outputs: int,
    in_tl_dtypes: Sequence[str],
    out_tl_dtypes: Sequence[str],
    formula: Callable[..., Any],
):
    """Build a CUDA PrimFunc with 128-bit vector moves and a grid-stride loop."""
    import tilelang.language as T

    if len(slots) != TOTAL_SLOTS:
        raise ValueError(f"expected {TOTAL_SLOTS} slots, got {len(slots)}")
    if not (1 <= arity <= 4):
        raise ValueError(f"vectorized elementwise kernel supports arity 1..4, got {arity}")
    if not (1 <= num_outputs <= 2) or (inplace and num_outputs != 1):
        raise ValueError(f"unsupported output layout: inplace={inplace}, num_outputs={num_outputs}")

    s = list(slots)
    vec = plan.vec
    n_vec = plan.n_vec
    tail = plan.tail
    grid = plan.grid
    threads = plan.threads
    loop = plan.loop
    per_block = plan.per_block
    passes = plan.passes
    in_dtypes = tuple(in_tl_dtypes[:arity])
    store_dtypes = (in_dtypes[0],) if inplace else tuple(out_tl_dtypes[:num_outputs])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tx):
        L0 = T.alloc_local((vec,), in_dtypes[0])
        if arity >= 2:
            L1 = T.alloc_local((vec,), in_dtypes[1])
        if arity >= 3:
            L2 = T.alloc_local((vec,), in_dtypes[2])
        if arity >= 4:
            L3 = T.alloc_local((vec,), in_dtypes[3])
        Y0 = T.alloc_local((vec,), store_dtypes[0])
        if num_outputs >= 2:
            Y1 = T.alloc_local((vec,), store_dtypes[1])
        if passes > 0:
            for p in T.serial(passes):
                for i in T.unroll(loop):
                    vi = (p * grid + bx) * per_block + i * threads + tx
                    if vi < n_vec:
                        base = vi * vec
                        for v in T.vectorized(vec):
                            L0[v] = I0[base + v]
                        if arity >= 2:
                            for v in T.vectorized(vec):
                                L1[v] = I1[base + v]
                        if arity >= 3:
                            for v in T.vectorized(vec):
                                L2[v] = I2[base + v]
                        if arity >= 4:
                            for v in T.vectorized(vec):
                                L3[v] = I3[base + v]
                        for v in T.serial(vec):
                            if arity == 1:
                                y = formula(L0[v])
                            elif arity == 2:
                                y = formula(L0[v], L1[v])
                            elif arity == 3:
                                y = formula(L0[v], L1[v], L2[v])
                            else:
                                y = formula(L0[v], L1[v], L2[v], L3[v])
                            if multi_output:
                                Y0[v] = y[0]
                                Y1[v] = y[1]
                            else:
                                Y0[v] = y
                        if inplace:
                            for v in T.vectorized(vec):
                                I0[base + v] = Y0[v]
                        else:
                            for v in T.vectorized(vec):
                                O0[base + v] = Y0[v]
                            if num_outputs >= 2:
                                for v in T.vectorized(vec):
                                    O1[base + v] = Y1[v]
        if tail > 0:
            if bx == 0 and tx < tail:
                idx = n_vec * vec + tx
                if arity == 1:
                    yt = formula(I0[idx])
                elif arity == 2:
                    yt = formula(I0[idx], I1[idx])
                elif arity == 3:
                    yt = formula(I0[idx], I1[idx], I2[idx])
                else:
                    yt = formula(I0[idx], I1[idx], I2[idx], I3[idx])
                if inplace:
                    I0[idx] = yt
                elif multi_output:
                    O0[idx] = yt[0]
                    O1[idx] = yt[1]
                else:
                    O0[idx] = yt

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
            tx = T.get_thread_binding()
            body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tx)

    return main


__all__ = [
    "ELEMS_PER_THREAD",
    "MAX_BLOCKS",
    "VEC_WIDTH_BY_DTYPE",
    "VECTOR_THREADS",
    "VectorPlan",
    "build_vectorized_prim_func",
    "plan_vector",
]
