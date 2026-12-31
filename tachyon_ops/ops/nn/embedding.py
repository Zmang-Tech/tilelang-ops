"""Embedding lookup and dense embedding backward.

embedding: one TileLang gather kernel mapping indices to weight rows.
embedding_dense_backward: one TileLang kernel where each thread owns one
(row, feature) output element and accumulates grad_output over all matching
index positions (small test shapes).  padding_idx rows are zeroed and
scale_grad_by_freq divides by the occurrence count, matching ATen.
"""

import torch
import tilelang.language as T

from tachyon_ops.common import (
    ceildiv,
    flatten_tensor,
    normalize_backend,
    prod,
    unflatten_tensor,
)
from tachyon_ops.flat import Slot, make_slots
from tachyon_ops.registry import OpCase, register

from .common import (
    FLOAT_TL,
    INT64_TL,
    _aten,
    execute_plan,
    make_kernel,
    make_random_tensor,
    plan_prim,
)


def _normal(shape, device):
    return make_random_tensor(tuple(shape), torch.float32, device, "normal")


# ---------------------------------------------------------------------------
# embedding
# ---------------------------------------------------------------------------

_EMB_CFG = {
    "weight_shape": [10, 4],
    "indices_shape": [2, 3],
    "padding_idx": -1,
    "scale_grad_by_freq": False,
    "sparse": False,
    "threads": 64,
}


def _emb_plan(c):
    nw, d = (int(v) for v in c["weight_shape"])
    idx_shape = tuple(int(v) for v in c["indices_shape"])
    p = prod(idx_shape)
    thr = int(c["threads"])
    slots = make_slots(
        [Slot(nw * d, FLOAT_TL), Slot(p, INT64_TL)],
        [Slot(p * d, FLOAT_TL)],
    )

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr + tid
        if idx < p * d:
            pos = idx // d
            feat = idx % d
            row = I1[pos]
            O0[idx] = I0[row * d + feat]

    return [make_kernel(slots, body, ceildiv(p * d, thr), thr)]


def _emb_inputs(device, c):
    nw, d = (int(v) for v in c["weight_shape"])
    idx_shape = tuple(int(v) for v in c["indices_shape"])
    return {
        "weight": _normal((nw, d), device),
        "indices": torch.randint(0, nw, idx_shape, dtype=torch.int64, device=device),
    }


def _emb_ref(inputs, c):
    return _aten(
        "embedding",
        None,
        inputs["weight"],
        inputs["indices"],
        int(c["padding_idx"]),
        bool(c["scale_grad_by_freq"]),
        bool(c["sparse"]),
    )


def _emb_build(c, backend):
    backend = normalize_backend(backend)
    return [plan_prim(backend, k) for k in _emb_plan(c)]


def _emb_impl(inputs, c, backend):
    backend = normalize_backend(backend)
    plan = _emb_plan(c)
    device = inputs["weight"].device
    d = int(c["weight_shape"][1])
    out_shape = tuple(int(v) for v in c["indices_shape"]) + (d,)

    def bind(i, results):
        return {0: flatten_tensor(inputs["weight"]), 1: flatten_tensor(inputs["indices"])}

    results = execute_plan("embedding", backend, c, plan, bind, device)
    return unflatten_tensor(results[0][8], out_shape, torch.float32)


register(
    OpCase(
        name="tachyon_embedding",
        group="nn",
        config=dict(_EMB_CFG),
        make_inputs=_emb_inputs,
        reference=_emb_ref,
        impl=_emb_impl,
        build_kernels=_emb_build,
        cann_mode="kernel",
        notes="padding_idx=-1, sparse=False, scale_grad_by_freq=False; ATen embedding forward ignores padding_idx (gather only)",
    )
)

# ---------------------------------------------------------------------------
# embedding_dense_backward
# ---------------------------------------------------------------------------

_EMB_BWD_CFG = {
    "grad_output_shape": [2, 3, 4],
    "indices_shape": [2, 3],
    "num_weights": 10,
    "padding_idx": -1,
    "scale_grad_by_freq": False,
    "threads": 64,
}


def _emb_bwd_plan(c):
    go_shape = tuple(int(v) for v in c["grad_output_shape"])
    idx_shape = tuple(int(v) for v in c["indices_shape"])
    nw = int(c["num_weights"])
    d = go_shape[-1]
    p = prod(idx_shape)
    padding_idx = int(c["padding_idx"])
    scale_freq = bool(c["scale_grad_by_freq"])
    has_padding = padding_idx >= 0
    thr = int(c["threads"])
    n_out = nw * d

    slots = make_slots(
        [Slot(p * d, FLOAT_TL), Slot(p, INT64_TL)],
        [Slot(n_out, FLOAT_TL)],
    )

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr + tid
        if idx < n_out:
            w = idx // d
            feat = idx % d
            acc = T.alloc_var("float32")
            acc = 0.0
            cnt = T.alloc_var("int32")
            cnt = 0
            for pos in T.serial(p):
                if I1[pos] == w:
                    acc = acc + I0[pos * d + feat]
                    cnt = cnt + 1
            if scale_freq:
                if cnt > 0:
                    acc = acc / cnt
            if has_padding:
                if w == padding_idx:
                    acc = 0.0
            O0[idx] = acc

    return [make_kernel(slots, body, ceildiv(n_out, thr), thr)]


def _emb_bwd_inputs(device, c):
    nw = int(c["num_weights"])
    go_shape = tuple(int(v) for v in c["grad_output_shape"])
    idx_shape = tuple(int(v) for v in c["indices_shape"])
    return {
        "grad_output": _normal(go_shape, device),
        "indices": torch.randint(0, nw, idx_shape, dtype=torch.int64, device=device),
    }


def _emb_bwd_ref(inputs, c):
    return _aten(
        "embedding_dense_backward",
        None,
        inputs["grad_output"],
        inputs["indices"],
        int(c["num_weights"]),
        int(c["padding_idx"]),
        bool(c["scale_grad_by_freq"]),
    )


def _emb_bwd_build(c, backend):
    backend = normalize_backend(backend)
    return [plan_prim(backend, k) for k in _emb_bwd_plan(c)]


def _emb_bwd_impl(inputs, c, backend):
    backend = normalize_backend(backend)
    plan = _emb_bwd_plan(c)
    device = inputs["grad_output"].device
    nw = int(c["num_weights"])
    d = int(c["grad_output_shape"][-1])

    def bind(i, results):
        return {
            0: flatten_tensor(inputs["grad_output"]),
            1: flatten_tensor(inputs["indices"]),
        }

    results = execute_plan("embedding_dense_backward", backend, c, plan, bind, device)
    return unflatten_tensor(results[0][8], (nw, d), torch.float32)


register(
    OpCase(
        name="tachyon_embedding_dense_backward",
        group="nn",
        config=dict(_EMB_BWD_CFG),
        make_inputs=_emb_bwd_inputs,
        reference=_emb_bwd_ref,
        impl=_emb_bwd_impl,
        build_kernels=_emb_bwd_build,
        cann_mode="kernel",
        notes="padding_idx=-1, scale_grad_by_freq=False; accumulation kernel handles duplicates and optional padding/scale",
    )
)


__all__ = []
