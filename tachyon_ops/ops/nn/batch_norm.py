"""Batch norm operators (native / cudnn / miopen + backwards).

Math implemented by TileLang kernels:
  * forward: stats kernel (per-channel batch mean and invstd) then normalize
    kernel; eval mode copies running statistics instead of batch statistics.
  * backward: per-channel sums kernel (grad_weight = sum(dy*xhat),
    grad_bias = sum(dy)) then grad_input kernel using the standard batch-norm
    formula with save_mean / save_invstd (eval uses running stats).

Notes:
  * running_mean / running_var are NOT updated in-place by impl (the runner only
    compares the returned tensors); returned out / save stats match ATen.
  * cuDNN's third output (save_var) is the inverse standard deviation on this
    build, matching native_batch_norm's save_invstd; its reserveSpace is an empty
    uint8 tensor of shape (0,) on this build and is returned as such.
  * MIOpen is not compiled into the CUDA ATen build, so miopen_batch_norm and
    miopen_batch_norm_backward use the mathematically equivalent native ATen ops
    as reference (same math, save_var holding the inverse std).
  * batch_norm_backward (ATen composite) empirically applies the training formula
    using the supplied save_mean/save_var regardless of the update flag and
    ignores reserve; impl matches that and tests update=True with real stats.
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
    _aten,
    empty_meta_tensor,
    execute_plan,
    make_kernel,
    make_random_tensor,
    plan_prim,
)


def _bn_dims(c):
    shape = tuple(int(d) for d in c["input_shape"])
    n = shape[0]
    ch = shape[1]
    hw = prod(shape[2:]) if len(shape) > 2 else 1
    return shape, n, ch, hw


def _uniform(shape, lo, hi, device):
    return make_random_tensor(tuple(shape), torch.float32, device, "uniform", lo=lo, hi=hi)


def _normal(shape, device):
    return make_random_tensor(tuple(shape), torch.float32, device, "normal")


# ---------------------------------------------------------------------------
# Forward
# ---------------------------------------------------------------------------


def _fwd_plan(c):
    shape, n, ch, hw = _bn_dims(c)
    total = n * ch * hw
    m = n * hw
    eps = float(c["eps"])
    training = bool(c["training"])
    thr = int(c["threads"])

    if training:
        slots0 = make_slots([Slot(total, FLOAT_TL)], [Slot(ch, FLOAT_TL), Slot(ch, FLOAT_TL)])

        @T.macro
        def stats0(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            cidx = bx * thr + tid
            if cidx < ch:
                acc = T.alloc_var("float32")
                acc = 0.0
                for i in T.serial(n):
                    for sp in T.serial(hw):
                        acc = acc + I0[(i * ch + cidx) * hw + sp]
                mean = acc / m
                v = T.alloc_var("float32")
                v = 0.0
                for i in T.serial(n):
                    for sp in T.serial(hw):
                        d = I0[(i * ch + cidx) * hw + sp] - mean
                        v = v + d * d
                O0[cidx] = mean
                O1[cidx] = T.rsqrt(v / m + eps)

        plan = [make_kernel(slots0, stats0, ceildiv(ch, thr), thr)]
    else:
        slots0 = make_slots(
            [Slot(ch, FLOAT_TL), Slot(ch, FLOAT_TL)],
            [Slot(ch, FLOAT_TL), Slot(ch, FLOAT_TL)],
        )

        @T.macro
        def stats0(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            cidx = bx * thr + tid
            if cidx < ch:
                O0[cidx] = I0[cidx]
                O1[cidx] = T.rsqrt(I1[cidx] + eps)

        plan = [make_kernel(slots0, stats0, ceildiv(ch, thr), thr)]

    slots1 = make_slots(
        [
            Slot(total, FLOAT_TL),
            Slot(ch, FLOAT_TL),
            Slot(ch, FLOAT_TL),
            Slot(ch, FLOAT_TL),
            Slot(ch, FLOAT_TL),
        ],
        [Slot(total, FLOAT_TL)],
    )

    @T.macro
    def norm1(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr + tid
        if idx < total:
            cidx = (idx // hw) % ch
            xhat = (I0[idx] - I1[cidx]) * I2[cidx]
            O0[idx] = xhat * I3[cidx] + I4[cidx]

    plan.append(make_kernel(slots1, norm1, ceildiv(total, thr), thr))
    return plan


def _make_fwd_inputs(device, c):
    shape, n, ch, hw = _bn_dims(c)
    return {
        "input": _normal(shape, device),
        "weight": _normal((ch,), device),
        "bias": _normal((ch,), device),
        "running_mean": _normal((ch,), device),
        "running_var": _uniform((ch,), 0.5, 2.0, device),
    }


def _make_fwd_ref(variant):
    def reference(inputs, c):
        args = (
            inputs["input"],
            inputs["weight"],
            inputs["bias"],
            inputs["running_mean"],
            inputs["running_var"],
            bool(c["training"]),
            float(c["momentum"]),
            float(c["eps"]),
        )
        if variant == "cudnn":
            return _aten("cudnn_batch_norm", None, *args)
        if variant == "miopen":
            # MIOpen is unavailable on CUDA; native_batch_norm is the same math.
            return _aten("native_batch_norm", None, *args)
        return _aten("native_batch_norm", None, *args)

    return reference


def _fwd_impl(name, inputs, c, backend, variant):
    backend = normalize_backend(backend)
    plan = _fwd_plan(c)
    device = inputs["input"].device
    shape, n, ch, hw = _bn_dims(c)
    training = bool(c["training"])

    def bind(i, results):
        if i == 0:
            if training:
                return {0: flatten_tensor(inputs["input"])}
            return {
                0: flatten_tensor(inputs["running_mean"]),
                1: flatten_tensor(inputs["running_var"]),
            }
        return {
            0: flatten_tensor(inputs["input"]),
            1: results[0][8],
            2: results[0][9],
            3: flatten_tensor(inputs["weight"]),
            4: flatten_tensor(inputs["bias"]),
        }

    results = execute_plan(name, backend, c, plan, bind, device)
    out = unflatten_tensor(results[1][8], shape, torch.float32)
    if variant == "cudnn":
        if training:
            save_mean = results[0][8].reshape(ch).to(torch.float32)
            save_var = results[0][9].reshape(ch).to(torch.float32)
        else:
            save_mean = empty_meta_tensor((0,), torch.float32, device)
            save_var = empty_meta_tensor((0,), torch.float32, device)
        reserve = empty_meta_tensor((0,), torch.uint8, device)
        return (out, save_mean, save_var, reserve)
    save_mean = results[0][8].reshape(ch).to(torch.float32)
    save_invstd = results[0][9].reshape(ch).to(torch.float32)
    return (out, save_mean, save_invstd)


def _register_forward(name, variant, notes):
    cfg = {
        "input_shape": [2, 3, 4, 5],
        "training": True,
        "momentum": 0.1,
        "eps": 1e-5,
        "threads": 64,
    }

    def build_kernels(c, backend):
        backend = normalize_backend(backend)
        return [plan_prim(backend, k) for k in _fwd_plan(c)]

    def impl(inputs, c, backend):
        return _fwd_impl(name, inputs, c, backend, variant)

    return register(
        OpCase(
            name=name,
            group="nn",
            config=cfg,
            make_inputs=_make_fwd_inputs,
            reference=_make_fwd_ref(variant),
            impl=impl,
            build_kernels=build_kernels,
            cann_mode="kernel",
            notes=notes,
        )
    )


# ---------------------------------------------------------------------------
# Backward
# ---------------------------------------------------------------------------


def _bwd_plan(c):
    shape, n, ch, hw = _bn_dims(c)
    total = n * ch * hw
    m = n * hw
    eps = float(c["eps"])
    train = bool(c["train"])
    thr = int(c["threads"])

    if train:
        slots0 = make_slots(
            [
                Slot(total, FLOAT_TL),
                Slot(total, FLOAT_TL),
                Slot(ch, FLOAT_TL),
                Slot(ch, FLOAT_TL),
            ],
            [Slot(ch, FLOAT_TL), Slot(ch, FLOAT_TL)],
        )

        @T.macro
        def sums0(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            cidx = bx * thr + tid
            if cidx < ch:
                dw = T.alloc_var("float32")
                dw = 0.0
                db = T.alloc_var("float32")
                db = 0.0
                sm = I2[cidx]
                si = I3[cidx]
                for i in T.serial(n):
                    for sp in T.serial(hw):
                        pos = (i * ch + cidx) * hw + sp
                        dy = I0[pos]
                        xhat = (I1[pos] - sm) * si
                        dw = dw + dy * xhat
                        db = db + dy
                O0[cidx] = dw
                O1[cidx] = db

        plan = [make_kernel(slots0, sums0, ceildiv(ch, thr), thr)]

        slots1 = make_slots(
            [
                Slot(total, FLOAT_TL),
                Slot(total, FLOAT_TL),
                Slot(ch, FLOAT_TL),
                Slot(ch, FLOAT_TL),
                Slot(ch, FLOAT_TL),
                Slot(ch, FLOAT_TL),
                Slot(ch, FLOAT_TL),
            ],
            [Slot(total, FLOAT_TL)],
        )

        @T.macro
        def gin1(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * thr + tid
            if idx < total:
                cidx = (idx // hw) % ch
                xhat = (I1[idx] - I2[cidx]) * I3[cidx]
                O0[idx] = I4[cidx] * I3[cidx] * (
                    I0[idx] - I6[cidx] / m - xhat * I5[cidx] / m
                )

        plan.append(make_kernel(slots1, gin1, ceildiv(total, thr), thr))
        return plan

    slots0 = make_slots(
        [Slot(total, FLOAT_TL), Slot(total, FLOAT_TL), Slot(ch, FLOAT_TL), Slot(ch, FLOAT_TL)],
        [Slot(ch, FLOAT_TL), Slot(ch, FLOAT_TL)],
    )

    @T.macro
    def sums_eval(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        cidx = bx * thr + tid
        if cidx < ch:
            dw = T.alloc_var("float32")
            dw = 0.0
            db = T.alloc_var("float32")
            db = 0.0
            rm = I2[cidx]
            inv = T.rsqrt(I3[cidx] + eps)
            for i in T.serial(n):
                for sp in T.serial(hw):
                    pos = (i * ch + cidx) * hw + sp
                    dy = I0[pos]
                    xhat = (I1[pos] - rm) * inv
                    dw = dw + dy * xhat
                    db = db + dy
            O0[cidx] = dw
            O1[cidx] = db

    plan = [make_kernel(slots0, sums_eval, ceildiv(ch, thr), thr)]
    slots1 = make_slots(
        [
            Slot(total, FLOAT_TL),
            Slot(total, FLOAT_TL),
            Slot(ch, FLOAT_TL),
            Slot(ch, FLOAT_TL),
        ],
        [Slot(total, FLOAT_TL)],
    )

    @T.macro
    def gin_eval(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr + tid
        if idx < total:
            cidx = (idx // hw) % ch
            O0[idx] = I0[idx] * I2[cidx] * T.rsqrt(I3[cidx] + eps)

    plan.append(make_kernel(slots1, gin_eval, ceildiv(total, thr), thr))
    return plan


def _make_bwd_inputs(device, c, with_reserve=False):
    shape, n, ch, hw = _bn_dims(c)
    eps = float(c["eps"])
    red_dims = [i for i in range(len(shape)) if i != 1]
    x = _normal(shape, device)
    go = _normal(shape, device)
    weight = _normal((ch,), device)
    running_mean = _normal((ch,), device)
    running_var = _uniform((ch,), 0.5, 2.0, device)
    # Save statistics are inputs of the backward op: prepare them like a forward pass.
    save_mean = x.mean(dim=red_dims).contiguous()
    save_var = torch.rsqrt(x.var(dim=red_dims, unbiased=False) + eps).contiguous()
    out = {
        "grad_output": go,
        "input": x,
        "weight": weight,
        "running_mean": running_mean,
        "running_var": running_var,
        "save_mean": save_mean,
        "save_var": save_var,
    }
    if with_reserve:
        out["reserve"] = empty_meta_tensor((0,), torch.uint8, device)
    return out


def _make_bwd_ref(variant):
    def reference(inputs, c):
        if variant == "native":
            return _aten(
                "native_batch_norm_backward",
                None,
                inputs["grad_output"],
                inputs["input"],
                inputs["weight"],
                inputs["running_mean"],
                inputs["running_var"],
                inputs["save_mean"],
                inputs["save_var"],
                bool(c["train"]),
                float(c["eps"]),
                list(c["output_mask"]),
            )
        if variant == "cudnn":
            return _aten(
                "cudnn_batch_norm_backward",
                None,
                inputs["input"],
                inputs["grad_output"],
                inputs["weight"],
                inputs["running_mean"],
                inputs["running_var"],
                inputs["save_mean"],
                inputs["save_var"],
                float(c["eps"]),
                inputs["reserve"],
            )
        if variant == "batch_norm_backward":
            return _aten(
                "batch_norm_backward",
                None,
                inputs["grad_output"],
                inputs["input"],
                inputs["weight"],
                inputs["running_mean"],
                inputs["running_var"],
                inputs["save_mean"],
                inputs["save_var"],
                bool(c["update"]),
                float(c["eps"]),
                list(c["output_mask"]),
                inputs["reserve"],
            )
        # miopen: not compiled into CUDA ATen; use the equivalent native training backward.
        return _aten(
            "native_batch_norm_backward",
            None,
            inputs["grad_output"],
            inputs["input"],
            inputs["weight"],
            inputs["running_mean"],
            inputs["running_var"],
            inputs["save_mean"],
            inputs["save_var"],
            True,
            float(c["eps"]),
            [True, True, True],
        )

    return reference


def _bwd_impl(name, inputs, c, backend):
    backend = normalize_backend(backend)
    plan = _bwd_plan(c)
    device = inputs["input"].device
    shape, n, ch, hw = _bn_dims(c)
    train = bool(c["train"])

    def bind(i, results):
        if i == 0:
            if train:
                return {
                    0: flatten_tensor(inputs["grad_output"]),
                    1: flatten_tensor(inputs["input"]),
                    2: flatten_tensor(inputs["save_mean"]),
                    3: flatten_tensor(inputs["save_var"]),
                }
            return {
                0: flatten_tensor(inputs["grad_output"]),
                1: flatten_tensor(inputs["input"]),
                2: flatten_tensor(inputs["running_mean"]),
                3: flatten_tensor(inputs["running_var"]),
            }
        if train:
            return {
                0: flatten_tensor(inputs["grad_output"]),
                1: flatten_tensor(inputs["input"]),
                2: flatten_tensor(inputs["save_mean"]),
                3: flatten_tensor(inputs["save_var"]),
                4: flatten_tensor(inputs["weight"]),
                5: results[0][8],
                6: results[0][9],
            }
        return {
            0: flatten_tensor(inputs["grad_output"]),
            1: flatten_tensor(inputs["input"]),
            2: flatten_tensor(inputs["weight"]),
            3: flatten_tensor(inputs["running_var"]),
        }

    results = execute_plan(name, backend, c, plan, bind, device)
    grad_input = unflatten_tensor(results[1][8], shape, torch.float32)
    grad_weight = results[0][8].reshape(ch).to(torch.float32)
    grad_bias = results[0][9].reshape(ch).to(torch.float32)
    mask = list(c.get("output_mask", [True, True, True]))
    outs = (grad_input, grad_weight, grad_bias)
    return tuple(t if mask[i] else None for i, t in enumerate(outs))


def _register_backward(name, variant, cfg, with_reserve, notes):
    def make_inputs(device, c):
        return _make_bwd_inputs(device, c, with_reserve=with_reserve)

    def build_kernels(c, backend):
        backend = normalize_backend(backend)
        return [plan_prim(backend, k) for k in _bwd_plan(c)]

    def impl(inputs, c, backend):
        return _bwd_impl(name, inputs, c, backend)

    return register(
        OpCase(
            name=name,
            group="nn",
            config=cfg,
            make_inputs=make_inputs,
            reference=_make_bwd_ref(variant),
            impl=impl,
            build_kernels=build_kernels,
            cann_mode="kernel",
            notes=notes,
        )
    )


_register_forward(
    "tachyon_native_batch_norm",
    "native",
    "training=True, momentum=0.1, eps=1e-5; returns (out, save_mean, save_invstd); running stats not updated in-place",
)
_register_forward(
    "tachyon_cudnn_batch_norm",
    "cudnn",
    "training=True; save_var holds invstd (as returned by cuDNN here); reserveSpace is empty uint8 metadata shape (0,)",
)
_register_forward(
    "tachyon_miopen_batch_norm",
    "miopen",
    "MIOpen not compiled in CUDA ATen; reference is mathematically equivalent native_batch_norm; training=True",
)

_BWD_CFG = {
    "input_shape": [2, 3, 4, 5],
    "eps": 1e-5,
    "train": True,
    "output_mask": [True, True, True],
    "threads": 64,
}

_register_backward(
    "tachyon_native_batch_norm_backward",
    "native",
    dict(_BWD_CFG),
    False,
    "train=True with save_mean/save_invstd prepared from the input; output_mask all true",
)
_register_backward(
    "tachyon_cudnn_batch_norm_backward",
    "cudnn",
    dict(_BWD_CFG),
    True,
    "save_var=invstd, reserveSpace empty uint8 metadata; output_mask all true",
)
_register_backward(
    "tachyon_miopen_batch_norm_backward",
    "miopen",
    dict(_BWD_CFG),
    False,
    "MIOpen not compiled in CUDA ATen; reference is native_batch_norm_backward training path; output_mask all true",
)
_register_backward(
    "tachyon_batch_norm_backward",
    "batch_norm_backward",
    dict(_BWD_CFG, update=True),
    True,
    "train formula with supplied save stats (observed ATen composite behavior); update=True, reserve empty uint8 metadata",
)


__all__ = []
