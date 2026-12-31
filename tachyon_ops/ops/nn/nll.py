"""Negative log-likelihood operators (nll_loss family, 1-D and 2-D targets).

The same per-position kernels serve nll_loss/nll_loss_forward (target shape
(N,)) and nll_loss2d_forward (target shape (N,H,W)) by treating the input as
(N, C, S) with S = prod(spatial dims).  The forward pass computes per-position
losses in one TileLang kernel and reduces them (plus total_weight) in a second
one; the backward pass is a single gather-style TileLang kernel.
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


def _dims(c):
    inp = tuple(int(d) for d in c["input_shape"])
    tgt = tuple(int(d) for d in c["target_shape"])
    n = inp[0]
    ch = inp[1]
    s = prod(inp[2:]) if len(inp) > 2 else 1
    p = prod(tgt)
    if p != n * s:
        raise ValueError(f"target shape {tgt} incompatible with input shape {inp}")
    return n, ch, s, p


def _uniform(shape, lo, hi, device):
    return make_random_tensor(tuple(shape), torch.float32, device, "uniform", lo=lo, hi=hi)


def _scalar(value, device):
    return torch.tensor(float(value), dtype=torch.float32, device=device)


def _fwd_plan(c):
    n, ch, s, p = _dims(c)
    thr = int(c["threads"])
    reduction = int(c["reduction"])
    ignore = int(c["ignore_index"])
    n_inp = n * ch * s

    if reduction != 0 and p <= 256:
        # Small canonical cases: fuse per-position loss and reduction into one
        # kernel (one launch instead of two).
        slots = make_slots(
            [Slot(n_inp, FLOAT_TL), Slot(p, INT64_TL), Slot(ch, FLOAT_TL)],
            [Slot(1, FLOAT_TL), Slot(1, FLOAT_TL)],
        )

        @T.macro
        def fused(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if tid == 0:
                total = T.alloc_var("float32")
                total = 0.0
                tw = T.alloc_var("float32")
                tw = 0.0
                for pos in T.serial(p):
                    y = I1[pos]
                    if y != ignore:
                        i = pos // s
                        sp = pos % s
                        w = I2[y]
                        total = total - I0[(i * ch + y) * s + sp] * w
                        tw = tw + w
                if reduction == 1:
                    if tw > 0.0:
                        O0[0] = total / tw
                    else:
                        O0[0] = 0.0
                else:
                    O0[0] = total
                O1[0] = tw

        return [make_kernel(slots, fused, 1, 32)]

    slots1 = make_slots(
        [Slot(n_inp, FLOAT_TL), Slot(p, INT64_TL), Slot(ch, FLOAT_TL)],
        [Slot(p, FLOAT_TL), Slot(1, FLOAT_TL)],
    )

    @T.macro
    def body1(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        pos = bx * thr + tid
        if pos < p:
            i = pos // s
            sp = pos % s
            y = I1[pos]
            loss = T.alloc_var("float32")
            loss = 0.0
            if y != ignore:
                loss = -I0[(i * ch + y) * s + sp] * I2[y]
            O0[pos] = loss
            if reduction == 0:
                if pos == 0:
                    O1[0] = 0.0

    plan = [make_kernel(slots1, body1, ceildiv(p, thr), thr)]
    if reduction != 0:
        slots2 = make_slots(
            [Slot(p, FLOAT_TL), Slot(p, INT64_TL), Slot(ch, FLOAT_TL)],
            [Slot(1, FLOAT_TL), Slot(1, FLOAT_TL)],
        )

        @T.macro
        def body2(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                total = T.alloc_var("float32")
                total = 0.0
                tw = T.alloc_var("float32")
                tw = 0.0
                for pos in T.serial(p):
                    total = total + I0[pos]
                    y = I1[pos]
                    if y != ignore:
                        tw = tw + I2[y]
                if reduction == 1:
                    if tw > 0.0:
                        O0[0] = total / tw
                    else:
                        O0[0] = 0.0
                else:
                    O0[0] = total
                O1[0] = tw

        plan.append(make_kernel(slots2, body2, 1, 32))
    return plan


def _fwd_impl(name, inputs, c, backend, return_total):
    backend = normalize_backend(backend)
    plan = _fwd_plan(c)
    device = inputs["self"].device
    tgt_shape = tuple(int(d) for d in c["target_shape"])
    reduction = int(c["reduction"])

    def bind(i, results):
        if i == 0:
            return {
                0: flatten_tensor(inputs["self"]),
                1: flatten_tensor(inputs["target"]),
                2: flatten_tensor(inputs["weight"]),
            }
        return {
            0: results[0][8],
            1: flatten_tensor(inputs["target"]),
            2: flatten_tensor(inputs["weight"]),
        }

    results = execute_plan(name, backend, c, plan, bind, device)
    if reduction == 0:
        output = unflatten_tensor(results[0][8], tgt_shape, torch.float32)
        total_weight = unflatten_tensor(results[0][9], (), torch.float32)
    elif len(results) == 1:
        output = unflatten_tensor(results[0][8], (), torch.float32)
        total_weight = unflatten_tensor(results[0][9], (), torch.float32)
    else:
        output = unflatten_tensor(results[1][8], (), torch.float32)
        total_weight = unflatten_tensor(results[1][9], (), torch.float32)
    if return_total:
        return (output, total_weight)
    return output


def _make_fwd_inputs(device, c):
    inp_shape = tuple(int(d) for d in c["input_shape"])
    tgt_shape = tuple(int(d) for d in c["target_shape"])
    ch = inp_shape[1]
    logits = torch.randn(inp_shape, device=device, dtype=torch.float32)
    inp = torch.log_softmax(logits, dim=1)
    target = torch.randint(0, ch, tgt_shape, dtype=torch.int64, device=device)
    target.reshape(-1)[0] = int(c["ignore_index"])
    weight = _uniform((ch,), 0.2, 1.5, device)
    return {"self": inp, "target": target, "weight": weight}


def _register_forward(name, cfg, ref_op, return_total, notes):
    def make_inputs(device, c):
        return _make_fwd_inputs(device, c)

    def reference(inputs, c):
        return _aten(
            ref_op,
            None,
            inputs["self"],
            inputs["target"],
            inputs["weight"],
            int(c["reduction"]),
            int(c["ignore_index"]),
        )

    def build_kernels(c, backend):
        backend = normalize_backend(backend)
        return [plan_prim(backend, k) for k in _fwd_plan(c)]

    def impl(inputs, c, backend):
        return _fwd_impl(name, inputs, c, backend, return_total)

    return register(
        OpCase(
            name=name,
            group="nn",
            config=cfg,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            cann_mode="kernel",
            notes=notes,
        )
    )


def _bwd_plan(c):
    n, ch, s, p = _dims(c)
    thr = int(c["threads"])
    reduction = int(c["reduction"])
    ignore = int(c["ignore_index"])
    go_shape = tuple(int(d) for d in c["grad_output_shape"])
    go_scalar = go_shape == ()
    n_inp = n * ch * s
    slots = make_slots(
        [
            Slot(max(1, prod(go_shape)), FLOAT_TL),
            Slot(p, INT64_TL),
            Slot(ch, FLOAT_TL),
            Slot(1, FLOAT_TL),
        ],
        [Slot(n_inp, FLOAT_TL)],
    )

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr + tid
        if idx < n_inp:
            i = idx // (ch * s)
            rem = idx % (ch * s)
            cidx = rem // s
            sp = rem % s
            pos = i * s + sp
            y = I1[pos]
            grad = T.alloc_var("float32")
            grad = 0.0
            if y != ignore:
                if y == cidx:
                    if go_scalar:
                        go = I0[0]
                    else:
                        go = I0[pos]
                    if reduction == 1:
                        grad = -go * I2[y] / I3[0]
                    else:
                        grad = -go * I2[y]
            O0[idx] = grad

    return [make_kernel(slots, body, ceildiv(n_inp, thr), thr)]


def _make_bwd_inputs(device, c):
    inp_shape = tuple(int(d) for d in c["input_shape"])
    tgt_shape = tuple(int(d) for d in c["target_shape"])
    ch = inp_shape[1]
    ignore = int(c["ignore_index"])
    logits = torch.randn(inp_shape, device=device, dtype=torch.float32)
    inp = torch.log_softmax(logits, dim=1)
    target = torch.randint(0, ch, tgt_shape, dtype=torch.int64, device=device)
    target.reshape(-1)[0] = ignore
    weight = _uniform((ch,), 0.2, 1.5, device)
    if int(c["reduction"]) == 0:
        go_shape = tuple(int(d) for d in c["grad_output_shape"])
        grad_output = torch.randn(go_shape, device=device, dtype=torch.float32)
    else:
        grad_output = _scalar(1.75, device)
    flat_t = target.reshape(-1)
    valid = flat_t != ignore
    vals = weight[flat_t[valid]] if int(valid.sum().item()) > 0 else weight[:0]
    tw_value = float(vals.sum().item()) if vals.numel() > 0 else 1.0
    total_weight = torch.tensor(max(tw_value, 1e-6), dtype=torch.float32, device=device)
    return {
        "grad_output": grad_output,
        "self": inp,
        "target": target,
        "weight": weight,
        "total_weight": total_weight,
    }


def _register_backward(name, cfg, ref_op, notes):
    def make_inputs(device, c):
        return _make_bwd_inputs(device, c)

    def reference(inputs, c):
        return _aten(
            ref_op,
            None,
            inputs["grad_output"],
            inputs["self"],
            inputs["target"],
            inputs["weight"],
            int(c["reduction"]),
            int(c["ignore_index"]),
            inputs["total_weight"],
        )

    def build_kernels(c, backend):
        backend = normalize_backend(backend)
        return [plan_prim(backend, k) for k in _bwd_plan(c)]

    def impl(inputs, c, backend):
        backend = normalize_backend(backend)
        plan = _bwd_plan(c)
        device = inputs["self"].device
        inp_shape = tuple(int(d) for d in c["input_shape"])

        def bind(i, results):
            return {
                0: flatten_tensor(inputs["grad_output"]),
                1: flatten_tensor(inputs["target"]),
                2: flatten_tensor(inputs["weight"]),
                3: flatten_tensor(inputs["total_weight"]),
            }

        results = execute_plan(name, backend, c, plan, bind, device)
        return unflatten_tensor(results[0][8], inp_shape, torch.float32)

    return register(
        OpCase(
            name=name,
            group="nn",
            config=cfg,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            cann_mode="kernel",
            notes=notes,
        )
    )


_FWD_BASE = {
    "input_shape": [4, 5],
    "target_shape": [4],
    "weight_shape": [5],
    "reduction": 1,
    "ignore_index": -100,
    "threads": 64,
}

_FWD2D_BASE = {
    "input_shape": [2, 3, 3, 3],
    "target_shape": [2, 3, 3],
    "weight_shape": [3],
    "reduction": 1,
    "ignore_index": -100,
    "threads": 64,
}

_BWD_BASE = {
    "input_shape": [4, 5],
    "target_shape": [4],
    "weight_shape": [5],
    "reduction": 1,
    "ignore_index": -100,
    "grad_output_shape": [],
    "threads": 64,
}

_BWD2D_BASE = {
    "input_shape": [2, 3, 3, 3],
    "target_shape": [2, 3, 3],
    "weight_shape": [3],
    "reduction": 1,
    "ignore_index": -100,
    "grad_output_shape": [],
    "threads": 64,
}

_register_forward(
    "tachyon_nll_loss",
    dict(_FWD_BASE),
    "nll_loss",
    False,
    "log-prob input (N,C), weighted, reduction=1 (mean by total_weight), target[0]=ignore_index",
)
_register_forward(
    "tachyon_nll_loss_forward",
    dict(_FWD_BASE),
    "nll_loss_forward",
    True,
    "log-prob input (N,C), weighted, reduction=1; returns (output, total_weight); reduction=none total_weight is 0.0",
)
_register_forward(
    "tachyon_nll_loss2d_forward",
    dict(_FWD2D_BASE),
    "nll_loss2d_forward",
    True,
    "log-prob input (N,C,H,W), target (N,H,W) with one ignore_index; weighted, reduction=1; returns (output, total_weight). Note: with reduction=none ATen CUDA leaves total_weight uninitialized/nondeterministic; impl returns 0.0 deterministically",
)
_register_backward(
    "tachyon_nll_loss_backward",
    dict(_BWD_BASE),
    "nll_loss_backward",
    "log-prob input (N,C), weighted, reduction=1, scalar grad_output; total_weight prepared in make_inputs from forward contract",
)
_register_backward(
    "tachyon_nll_loss2d_backward",
    dict(_BWD2D_BASE),
    "nll_loss2d_backward",
    "log-prob input (N,C,H,W), target (N,H,W) with one ignore_index; weighted, reduction=1, scalar grad_output",
)


__all__ = []