"""GLU and log-sigmoid operators.

glu / glu_backward: single TileLang kernels operating on the flattened
(outer, D, inner) view of the input tensor.

log_sigmoid_forward returns (output, buffer).  On CUDA this Torch build returns
an empty float32 buffer of shape (0,) and derives the backward from self, so
impl returns the kernel-computed output plus an empty metadata buffer; the
buffer is not a numerical result.  log_sigmoid_backward computes
grad_output * sigmoid(-self) in a TileLang kernel and ignores the buffer.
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
    register_elem_reduction,
)


def _normal(shape, device):
    return make_random_tensor(tuple(shape), torch.float32, device, "normal")


# ---------------------------------------------------------------------------
# glu / glu_backward
# ---------------------------------------------------------------------------


def _glu_dims(c):
    shape = tuple(int(v) for v in c["shape"])
    dim = int(c["dim"])
    nd = len(shape)
    dnorm = dim % nd
    outer = prod(shape[:dnorm])
    d = shape[dnorm]
    inner = prod(shape[dnorm + 1 :])
    half = d // 2
    out_shape = shape[:dnorm] + (half,) + shape[dnorm + 1 :]
    return shape, dim, dnorm, outer, d, inner, half, out_shape


def _glu_plan(c):
    shape, dim, dnorm, outer, d, inner, half, out_shape = _glu_dims(c)
    thr = int(c["threads"])
    n_in = prod(shape)
    n_out = prod(out_shape)
    slots = make_slots([Slot(n_in, FLOAT_TL)], [Slot(n_out, FLOAT_TL)])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr + tid
        if idx < n_out:
            i = idx % inner
            t = (idx // inner) % half
            o = idx // (inner * half)
            a = I0[(o * d + t) * inner + i]
            b = I0[(o * d + half + t) * inner + i]
            O0[idx] = a * T.sigmoid(b)

    return [make_kernel(slots, body, ceildiv(n_out, thr), thr)]


def _glu_inputs(device, c):
    return {"self": _normal(tuple(c["shape"]), device)}


def _glu_ref(inputs, c):
    return _aten("glu", None, inputs["self"], int(c["dim"]))


def _glu_build(c, backend):
    backend = normalize_backend(backend)
    return [plan_prim(backend, k) for k in _glu_plan(c)]


def _glu_impl(inputs, c, backend):
    backend = normalize_backend(backend)
    plan = _glu_plan(c)
    device = inputs["self"].device
    shape, dim, dnorm, outer, d, inner, half, out_shape = _glu_dims(c)

    def bind(i, results):
        return {0: flatten_tensor(inputs["self"])}

    results = execute_plan("glu", backend, c, plan, bind, device)
    return unflatten_tensor(results[0][8], out_shape, torch.float32)


register(
    OpCase(
        name="tachyon_glu",
        group="nn",
        config={"shape": [2, 4, 6], "dim": -1, "threads": 64},
        make_inputs=_glu_inputs,
        reference=_glu_ref,
        impl=_glu_impl,
        build_kernels=_glu_build,
        cann_mode="kernel",
        notes="dim=-1 (canonical default), input (2,4,6) -> output (2,4,3); out = a * sigmoid(b)",
    )
)


def _glu_bwd_plan(c):
    shape, dim, dnorm, outer, d, inner, half, out_shape = _glu_dims(c)
    thr = int(c["threads"])
    n_in = prod(shape)
    n_out = prod(out_shape)
    slots = make_slots([Slot(n_in, FLOAT_TL), Slot(n_out, FLOAT_TL)], [Slot(n_in, FLOAT_TL)])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr + tid
        if idx < n_in:
            i = idx % inner
            t = (idx // inner) % d
            o = idx // (inner * d)
            if t < half:
                b = I0[(o * d + half + t) * inner + i]
                g = I1[(o * half + t) * inner + i]
                O0[idx] = g * T.sigmoid(b)
            else:
                t2 = t - half
                a = I0[(o * d + t2) * inner + i]
                b = I0[idx]
                g = I1[(o * half + t2) * inner + i]
                sig = T.sigmoid(b)
                O0[idx] = g * a * sig * (1.0 - sig)

    return [make_kernel(slots, body, ceildiv(n_in, thr), thr)]


def _glu_bwd_inputs(device, c):
    shape, dim, dnorm, outer, d, inner, half, out_shape = _glu_dims(c)
    return {
        "grad_output": _normal(out_shape, device),
        "self": _normal(shape, device),
    }


def _glu_bwd_ref(inputs, c):
    return _aten("glu_backward", None, inputs["grad_output"], inputs["self"], int(c["dim"]))


def _glu_bwd_build(c, backend):
    backend = normalize_backend(backend)
    return [plan_prim(backend, k) for k in _glu_bwd_plan(c)]


def _glu_bwd_impl(inputs, c, backend):
    backend = normalize_backend(backend)
    plan = _glu_bwd_plan(c)
    device = inputs["self"].device
    shape, dim, dnorm, outer, d, inner, half, out_shape = _glu_dims(c)

    def bind(i, results):
        return {
            0: flatten_tensor(inputs["self"]),
            1: flatten_tensor(inputs["grad_output"]),
        }

    results = execute_plan("glu_backward", backend, c, plan, bind, device)
    return unflatten_tensor(results[0][8], shape, torch.float32)


register(
    OpCase(
        name="tachyon_glu_backward",
        group="nn",
        config={"shape": [2, 4, 6], "dim": 1, "threads": 64},
        make_inputs=_glu_bwd_inputs,
        reference=_glu_bwd_ref,
        impl=_glu_bwd_impl,
        build_kernels=_glu_bwd_build,
        cann_mode="kernel",
        notes="dim=1 exercises inner>1 (input (2,4,6), grad_output (2,2,6)); grad_a=g*sigmoid(b), grad_b=g*a*sig*(1-sig)",
    )
)

# ---------------------------------------------------------------------------
# log_sigmoid_forward / log_sigmoid_backward
# ---------------------------------------------------------------------------


def _lsf_plan(c):
    shape = tuple(int(v) for v in c["input_shape"])
    n = prod(shape)
    thr = int(c["threads"])
    slots = make_slots([Slot(n, FLOAT_TL)], [Slot(n, FLOAT_TL)])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr + tid
        if idx < n:
            x = I0[idx]
            O0[idx] = T.min(x, 0.0) - T.log(1.0 + T.exp(-T.abs(x)))

    return [make_kernel(slots, body, ceildiv(n, thr), thr)]


def _lsf_inputs(device, c):
    return {"self": _normal(tuple(c["input_shape"]), device)}


def _lsf_ref(inputs, c):
    return _aten("log_sigmoid_forward", None, inputs["self"])


def _lsf_build(c, backend):
    backend = normalize_backend(backend)
    return [plan_prim(backend, k) for k in _lsf_plan(c)]


def _lsf_impl(inputs, c, backend):
    backend = normalize_backend(backend)
    plan = _lsf_plan(c)
    device = inputs["self"].device
    shape = tuple(int(v) for v in c["input_shape"])

    def bind(i, results):
        return {0: flatten_tensor(inputs["self"])}

    results = execute_plan("log_sigmoid_forward", backend, c, plan, bind, device)
    out = unflatten_tensor(results[0][8], shape, torch.float32)
    buffer = empty_meta_tensor((0,), torch.float32, device)
    return (out, buffer)


register(
    OpCase(
        name="tachyon_log_sigmoid_forward",
        group="nn",
        config={"input_shape": [4, 5], "threads": 128},
        make_inputs=_lsf_inputs,
        reference=_lsf_ref,
        impl=_lsf_impl,
        build_kernels=_lsf_build,
        cann_mode="kernel",
        notes="CUDA ATen returns an empty buffer shape (0,); output = min(x,0)-log(1+exp(-|x|))",
    )
)

_LSB_CFG = {
    "input_shapes": [[4, 5], [4, 5]],
    "input_dtypes": [FLOAT_TL, FLOAT_TL],
    "out_shape": [4, 5],
    "reduction": 0,
    "threads": 128,
}


def _lsb_inputs(device, c):
    return {
        "grad_output": _normal(tuple(c["input_shapes"][0]), device),
        "self": _normal(tuple(c["input_shapes"][1]), device),
        "buffer": empty_meta_tensor((0,), torch.float32, device),
    }


def _lsb_formula(c):
    def f(go, x):
        return go * T.sigmoid(-x)

    return f


def _lsb_ref(inputs, c):
    return _aten(
        "log_sigmoid_backward",
        None,
        inputs["grad_output"],
        inputs["self"],
        inputs["buffer"],
    )


register_elem_reduction(
    "tachyon_log_sigmoid_backward",
    dict(_LSB_CFG),
    ("grad_output", "self"),
    _lsb_formula,
    _lsb_inputs,
    _lsb_ref,
    notes="grad_output * sigmoid(-self); empty buffer input matches CUDA ATen (backward derives from self)",
)


__all__ = []
