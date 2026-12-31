"""Single-kernel CUDA fast path for contiguous ``aten::cat`` (≤8 inputs)."""

import torch
import tilelang.language as T

from ...common import compile_prim_func, config_key, prod
from ...flat import Slot, alloc_slot_tensor, build_flat_prim_func, make_slots, run_flat_kernel
from ._common import tl_dtype, torch_of

NOT_TUNED = None
_DUMMY_TENSORS = {}
_PRIM_CACHE = {}


def _cat_plan(cfg):
    shapes = [tuple(int(d) for d in s) for s in cfg["tensor_shapes"]]
    if not shapes or len(shapes) > 8:
        return None
    ndim = len(shapes[0])
    if ndim == 0:
        return None
    dim = int(cfg["dim"]) % ndim
    if any(len(s) != ndim for s in shapes):
        return None
    if any(tuple(s[:dim] + s[dim + 1:]) != tuple(shapes[0][:dim] + shapes[0][dim + 1:]) for s in shapes):
        return None
    out_shape = list(shapes[0])
    out_shape[dim] = sum(s[dim] for s in shapes)
    return shapes, dim, tuple(out_shape)


def _finalize_prim(M0, M1, M2, M3, M4, M5, M6, M7):
    """Build a single prim_func over up to 8 concatenated inputs (source generated as source text)."""
    pass


def build_tuned_cat_prim(cfg):
    plan = _cat_plan(cfg)
    if plan is None:
        return None
    shapes, dim, out_shape = plan
    dtype = cfg["dtype"]
    tl_dt = tl_dtype(dtype)
    nt = len(shapes)
    inner = prod(out_shape[dim + 1:])
    outer = prod(out_shape[:dim])
    D = out_shape[dim]
    out_n = prod(out_shape)
    ds = [s[dim] for s in shapes] + [0] * (8 - nt)
    lens = [prod(s) for s in shapes] + [1] * (8 - nt)
    threads = int(cfg.get("threads", 128))
    grid = max(1, (out_n + threads - 1) // threads)
    d0, d1, d2, d3, d4, d5, d6, d7 = ds
    c1 = d0
    c2 = c1 + d1
    c3 = c2 + d2
    c4 = c3 + d3
    c5 = c4 + d4
    c6 = c5 + d5
    c7 = c6 + d6

    @T.prim_func
    def main(
        I0: T.Tensor((lens[0],), tl_dt), I1: T.Tensor((lens[1],), tl_dt),
        I2: T.Tensor((lens[2],), tl_dt), I3: T.Tensor((lens[3],), tl_dt),
        I4: T.Tensor((lens[4],), tl_dt), I5: T.Tensor((lens[5],), tl_dt),
        I6: T.Tensor((lens[6],), tl_dt), I7: T.Tensor((lens[7],), tl_dt),
        O0: T.Tensor((out_n,), tl_dt),
    ):
        with T.Kernel(grid, threads=threads) as bx:
            tx = T.get_thread_binding()
            j = bx * threads + tx
            if j < out_n:
                o = j // (D * inner)
                r = j % (D * inner)
                col = r // inner
                inn = r % inner
                if col < c1:
                    O0[j] = I0[(o * d0 + col) * inner + inn]
                else:
                    q1 = col - c1
                    if q1 < d1:
                        O0[j] = I1[(o * d1 + q1) * inner + inn]
                    else:
                        q2 = q1 - d1
                        if q2 < d2:
                            O0[j] = I2[(o * d2 + q2) * inner + inn]
                        else:
                            q3 = q2 - d2
                            if q3 < d3:
                                O0[j] = I3[(o * d3 + q3) * inner + inn]
                            else:
                                q4 = q3 - d3
                                if q4 < d4:
                                    O0[j] = I4[(o * d4 + q4) * inner + inn]
                                else:
                                    q5 = q4 - d4
                                    if q5 < d5:
                                        O0[j] = I5[(o * d5 + q5) * inner + inn]
                                    else:
                                        q6 = q5 - d5
                                        if q6 < d6:
                                            O0[j] = I6[(o * d6 + q6) * inner + inn]
                                        else:
                                            q7 = q6 - d6
                                            O0[j] = I7[(o * d7 + q7) * inner + inn]

    return main


def run_tuned_cat(inputs, cfg):
    _ck = config_key({"shapes": cfg["tensor_shapes"], "dim": cfg["dim"], "dtype": cfg["dtype"]})
    prim = _PRIM_CACHE.get(_ck)
    if prim is None:
        prim = build_tuned_cat_prim(cfg)
        if prim is None:
            return NOT_TUNED
        _PRIM_CACHE[_ck] = prim
    tensors = inputs["tensors"]
    if not tensors:
        return NOT_TUNED
    dev = tensors[0].device
    if dev.type != "cuda" or any((not t.is_contiguous()) or t.device != dev for t in tensors):
        return NOT_TUNED
    m = len(tensors)
    if m < 8:
        key_dummy = (str(dev), tensors[0].dtype)
        dummy = _DUMMY_TENSORS.get(key_dummy)
        if dummy is None:
            dummy = torch.empty(1, dtype=tensors[0].dtype, device=dev)
            _DUMMY_TENSORS[key_dummy] = dummy
        tensors = list(tensors) + [dummy] * (8 - m)
    else:
        tensors = list(tensors)
    shapes, dim, out_shape = _cat_plan(cfg)
    out = torch.empty(prod(out_shape), dtype=torch_of(cfg["dtype"]), device=dev)
    key = config_key({"shapes": shapes, "dim": dim, "dtype": cfg["dtype"]}) + "|tuned_cat"
    kernel = compile_prim_func("cat", key, prim, "cuda")
    kernel(*[t.reshape(-1) for t in tensors], out)
    return out.reshape(out_shape)


__all__ = ["NOT_TUNED", "build_tuned_cat_prim", "run_tuned_cat"]