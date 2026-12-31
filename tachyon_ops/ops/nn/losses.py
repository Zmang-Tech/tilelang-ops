"""Loss operators (nn group): BCE/MSE/SmoothL1/Huber/SoftMargin/Hinge/Margin and
multi-margin / multilabel-margin losses.

All losses are computed by TileLang kernels: an elementwise kernel produces the
per-element (or per-sample) loss and, for reduction != 0, a second TileLang
kernel reduces it (mean divides by the element/sample count, matching ATen).
"""

import torch
import tilelang.language as T

from tachyon_ops.common import (
    ceildiv,
    flatten_tensor,
    normalize_backend,
    unflatten_tensor,
)
from tachyon_ops.flat import Slot, make_slots
from tachyon_ops.registry import OpCase, register

from .common import (
    FLOAT_TL,
    INT64_TL,
    _aten,
    build_reduce_macro,
    execute_plan,
    make_kernel,
    make_random_tensor,
    plan_prim,
    register_elem_reduction,
)

SHAPE = (4, 5)


def _uniform(shape, lo, hi, device):
    return make_random_tensor(tuple(shape), torch.float32, device, "uniform", lo=lo, hi=hi)


def _normal(shape, device):
    return make_random_tensor(tuple(shape), torch.float32, device, "normal")


def _bernoulli(shape, device):
    return (torch.rand(tuple(shape), device=device) > 0.5).to(torch.float32)


def _pm_one(shape, device):
    return ((torch.rand(tuple(shape), device=device) > 0.5).to(torch.float32) * 2.0) - 1.0


def _scalar(value, device):
    return torch.tensor(float(value), dtype=torch.float32, device=device)


def _go_tensor(device, c):
    """Grad-output tensor matching cfg['input_shapes'][0].

    Reduced losses use a 0-d scalar grad_output (reduction mean/sum); with
    reduction=none a scalar is broadcastable too, or the config can give the
    element shape (input_shapes[0]) for a per-element grad_output.
    """
    shape = tuple(int(d) for d in c["input_shapes"][0])
    if int(c["reduction"]) == 0 and len(shape) > 0:
        return _normal(shape, device)
    return _scalar(1.75, device)


def _loss_cfg(in_shapes, out_shape, reduction=1, threads=128, **params):
    cfg = {
        "input_shapes": [list(int(d) for d in s) for s in in_shapes],
        "input_dtypes": [FLOAT_TL] * len(in_shapes),
        "out_shape": [int(d) for d in out_shape],
        "reduction": int(reduction),
        "threads": int(threads),
    }
    cfg.update(params)
    return cfg


# ---------------------------------------------------------------------------
# binary_cross_entropy (+ backward, with_logits)
# ---------------------------------------------------------------------------

_bce_cfg = _loss_cfg([SHAPE, SHAPE, SHAPE], SHAPE, reduction=1)


def _bce_inputs(device, c):
    return {
        "self": _uniform(c["input_shapes"][0], 0.05, 0.95, device),
        "target": _bernoulli(c["input_shapes"][1], device),
        "weight": _uniform(c["input_shapes"][2], 0.2, 1.5, device),
    }


def _bce_formula(c):
    def f(x, t, w):
        return -w * (t * T.log(x) + (1.0 - t) * T.log(1.0 - x))

    return f


def _bce_ref(inputs, c):
    return _aten(
        "binary_cross_entropy",
        None,
        inputs["self"],
        inputs["target"],
        inputs["weight"],
        int(c["reduction"]),
    )


register_elem_reduction(
    "tachyon_binary_cross_entropy",
    _bce_cfg,
    ("self", "target", "weight"),
    _bce_formula,
    _bce_inputs,
    _bce_ref,
    notes="weight is same-shape; reduction=1 (mean); self in [0.05,0.95] to stay interior",
)

_bce_bw_cfg = _loss_cfg([(), SHAPE, SHAPE, SHAPE], SHAPE, reduction=1)


def _bce_bw_inputs(device, c):
    return {
        "grad_output": _go_tensor(device, c),
        "self": _uniform(c["input_shapes"][1], 0.05, 0.95, device),
        "target": _bernoulli(c["input_shapes"][2], device),
        "weight": _uniform(c["input_shapes"][3], 0.2, 1.5, device),
    }


def _bce_bw_formula(c):
    def f(go, x, t, w):
        return go * w * (x - t) / (x * (1.0 - x))

    return f


def _bce_bw_ref(inputs, c):
    return _aten(
        "binary_cross_entropy_backward",
        None,
        inputs["grad_output"],
        inputs["self"],
        inputs["target"],
        inputs["weight"],
        int(c["reduction"]),
    )


register_elem_reduction(
    "tachyon_binary_cross_entropy_backward",
    _bce_bw_cfg,
    ("grad_output", "self", "target", "weight"),
    _bce_bw_formula,
    _bce_bw_inputs,
    _bce_bw_ref,
    notes="grad_output is a 0-d scalar tensor because reduction=1; mean grad scales by 1/numel",
    scalar_output=False,
)

_bcewl_cfg = _loss_cfg([SHAPE, SHAPE, SHAPE, SHAPE], SHAPE, reduction=1)


def _bcewl_inputs(device, c):
    return {
        "self": _normal(c["input_shapes"][0], device),
        "target": _bernoulli(c["input_shapes"][1], device),
        "weight": _uniform(c["input_shapes"][2], 0.2, 1.5, device),
        "pos_weight": _uniform(c["input_shapes"][3], 0.3, 2.5, device),
    }


def _bcewl_formula(c):
    def f(x, t, w, pw):
        # softplus(-x) computed stably as max(-x, 0) + log(1 + exp(-|x|))
        sp = T.max(-x, 0.0) + T.log(1.0 + T.exp(-T.abs(x)))
        return w * ((1.0 - t) * x + (1.0 + (pw - 1.0) * t) * sp)

    return f


def _bcewl_ref(inputs, c):
    return _aten(
        "binary_cross_entropy_with_logits",
        None,
        inputs["self"],
        inputs["target"],
        inputs["weight"],
        inputs["pos_weight"],
        int(c["reduction"]),
    )


register_elem_reduction(
    "tachyon_binary_cross_entropy_with_logits",
    _bcewl_cfg,
    ("self", "target", "weight", "pos_weight"),
    _bcewl_formula,
    _bcewl_inputs,
    _bcewl_ref,
    notes="weight and pos_weight are same-shape broadcastable tensors",
)

# ---------------------------------------------------------------------------
# mse_loss (+ backward)
# ---------------------------------------------------------------------------

_mse_cfg = _loss_cfg([SHAPE, SHAPE], SHAPE, reduction=1)


def _pair_inputs(device, c):
    return {
        "self": _normal(c["input_shapes"][0], device),
        "target": _normal(c["input_shapes"][1], device),
    }


def _mse_formula(c):
    def f(x, t):
        return (x - t) * (x - t)

    return f


def _mse_ref(inputs, c):
    return _aten("mse_loss", None, inputs["self"], inputs["target"], int(c["reduction"]))


register_elem_reduction(
    "tachyon_mse_loss",
    _mse_cfg,
    ("self", "target"),
    _mse_formula,
    _pair_inputs,
    _mse_ref,
    notes="reduction=1 (mean)",
)

_mse_bw_cfg = _loss_cfg([(), SHAPE, SHAPE], SHAPE, reduction=1)


def _mse_bw_inputs(device, c):
    return {
        "grad_output": _go_tensor(device, c),
        "self": _normal(c["input_shapes"][1], device),
        "target": _normal(c["input_shapes"][2], device),
    }


def _mse_bw_formula(c):
    def f(go, x, t):
        return go * 2.0 * (x - t)

    return f


def _mse_bw_ref(inputs, c):
    return _aten(
        "mse_loss_backward",
        None,
        inputs["grad_output"],
        inputs["self"],
        inputs["target"],
        int(c["reduction"]),
    )


register_elem_reduction(
    "tachyon_mse_loss_backward",
    _mse_bw_cfg,
    ("grad_output", "self", "target"),
    _mse_bw_formula,
    _mse_bw_inputs,
    _mse_bw_ref,
    notes="grad_output is scalar for reduction=1; mean grad scales by 1/numel",
    scalar_output=False,
)

# ---------------------------------------------------------------------------
# smooth_l1_loss (+ backward)
# ---------------------------------------------------------------------------

_sml_cfg = _loss_cfg([SHAPE, SHAPE], SHAPE, reduction=1, beta=1.0)


def _sml_formula(c):
    beta = float(c["beta"])

    def f(x, t):
        d = x - t
        ad = T.abs(d)
        return T.if_then_else(ad < beta, 0.5 * d * d / beta, ad - 0.5 * beta)

    return f


def _sml_ref(inputs, c):
    return _aten(
        "smooth_l1_loss",
        None,
        inputs["self"],
        inputs["target"],
        int(c["reduction"]),
        float(c["beta"]),
    )


register_elem_reduction(
    "tachyon_smooth_l1_loss",
    _sml_cfg,
    ("self", "target"),
    _sml_formula,
    _pair_inputs,
    _sml_ref,
    notes="beta=1.0, reduction=1 (mean)",
)

_sml_bw_cfg = _loss_cfg([(), SHAPE, SHAPE], SHAPE, reduction=1, beta=1.0)


def _sml_bw_inputs(device, c):
    return {
        "grad_output": _go_tensor(device, c),
        "self": _normal(c["input_shapes"][1], device),
        "target": _normal(c["input_shapes"][2], device),
    }


def _sml_bw_formula(c):
    beta = float(c["beta"])

    def f(go, x, t):
        d = x - t
        ad = T.abs(d)
        z = T.if_then_else(ad < beta, d / beta, T.if_then_else(d > 0.0, 1.0, -1.0))
        return go * z

    return f


def _sml_bw_ref(inputs, c):
    return _aten(
        "smooth_l1_loss_backward",
        None,
        inputs["grad_output"],
        inputs["self"],
        inputs["target"],
        int(c["reduction"]),
        float(c["beta"]),
    )


register_elem_reduction(
    "tachyon_smooth_l1_loss_backward",
    _sml_bw_cfg,
    ("grad_output", "self", "target"),
    _sml_bw_formula,
    _sml_bw_inputs,
    _sml_bw_ref,
    notes="beta=1.0; grad_output scalar for reduction=1",
    scalar_output=False,
)

# ---------------------------------------------------------------------------
# huber_loss (+ backward)
# ---------------------------------------------------------------------------

_huber_cfg = _loss_cfg([SHAPE, SHAPE], SHAPE, reduction=1, delta=1.0)


def _huber_formula(c):
    delta = float(c["delta"])

    def f(x, t):
        d = x - t
        ad = T.abs(d)
        return T.if_then_else(ad < delta, 0.5 * d * d, delta * (ad - 0.5 * delta))

    return f


def _huber_ref(inputs, c):
    return _aten(
        "huber_loss",
        None,
        inputs["self"],
        inputs["target"],
        int(c["reduction"]),
        float(c["delta"]),
    )


register_elem_reduction(
    "tachyon_huber_loss",
    _huber_cfg,
    ("self", "target"),
    _huber_formula,
    _pair_inputs,
    _huber_ref,
    notes="delta=1.0, reduction=1 (mean)",
)

_huber_bw_cfg = _loss_cfg([(), SHAPE, SHAPE], SHAPE, reduction=1, delta=1.0)


def _huber_bw_inputs(device, c):
    return {
        "grad_output": _go_tensor(device, c),
        "self": _normal(c["input_shapes"][1], device),
        "target": _normal(c["input_shapes"][2], device),
    }


def _huber_bw_formula(c):
    delta = float(c["delta"])

    def f(go, x, t):
        d = x - t
        ad = T.abs(d)
        z = T.if_then_else(ad < delta, d, T.if_then_else(d > 0.0, delta, -delta))
        return go * z

    return f


def _huber_bw_ref(inputs, c):
    return _aten(
        "huber_loss_backward",
        None,
        inputs["grad_output"],
        inputs["self"],
        inputs["target"],
        int(c["reduction"]),
        float(c["delta"]),
    )


register_elem_reduction(
    "tachyon_huber_loss_backward",
    _huber_bw_cfg,
    ("grad_output", "self", "target"),
    _huber_bw_formula,
    _huber_bw_inputs,
    _huber_bw_ref,
    notes="delta=1.0; grad_output scalar for reduction=1",
    scalar_output=False,
)

# ---------------------------------------------------------------------------
# soft_margin_loss (+ backward)
# ---------------------------------------------------------------------------

_softm_cfg = _loss_cfg([SHAPE, SHAPE], SHAPE, reduction=1)


def _softm_formula(c):
    def f(x, t):
        z = -t * x
        return T.max(z, 0.0) + T.log(1.0 + T.exp(-T.abs(z)))

    return f


def _softm_ref(inputs, c):
    return _aten(
        "soft_margin_loss", None, inputs["self"], inputs["target"], int(c["reduction"])
    )


register_elem_reduction(
    "tachyon_soft_margin_loss",
    _softm_cfg,
    ("self", "target"),
    _softm_formula,
    _pair_inputs,
    _softm_ref,
    notes="softplus(-target*self) computed stably; reduction=1 (mean)",
)

_softm_bw_cfg = _loss_cfg([(), SHAPE, SHAPE], SHAPE, reduction=1)


def _softm_bw_inputs(device, c):
    return {
        "grad_output": _go_tensor(device, c),
        "self": _normal(c["input_shapes"][1], device),
        "target": _normal(c["input_shapes"][2], device),
    }


def _softm_bw_formula(c):
    def f(go, x, t):
        return go * (-t) * T.sigmoid(-t * x)

    return f


def _softm_bw_ref(inputs, c):
    return _aten(
        "soft_margin_loss_backward",
        None,
        inputs["grad_output"],
        inputs["self"],
        inputs["target"],
        int(c["reduction"]),
    )


register_elem_reduction(
    "tachyon_soft_margin_loss_backward",
    _softm_bw_cfg,
    ("grad_output", "self", "target"),
    _softm_bw_formula,
    _softm_bw_inputs,
    _softm_bw_ref,
    notes="grad_output scalar for reduction=1; derivative -t*sigmoid(-t*x)",
    scalar_output=False,
)

# ---------------------------------------------------------------------------
# hinge_embedding_loss / margin_ranking_loss
# ---------------------------------------------------------------------------

_hinge_cfg = _loss_cfg([SHAPE, SHAPE], SHAPE, reduction=1, margin=1.0)


def _hinge_inputs(device, c):
    return {
        "self": _normal(c["input_shapes"][0], device),
        "target": _pm_one(c["input_shapes"][1], device),
    }


def _hinge_formula(c):
    margin = float(c["margin"])

    def f(x, t):
        # ATen semantics: target == 1 -> x; target == -1 -> max(0, margin - x);
        # any other target value -> max(margin, x).  Canonical labels are +/-1.
        return T.if_then_else(
            t == 1.0,
            x,
            T.if_then_else(t == -1.0, T.max(0.0, margin - x), T.max(margin, x)),
        )

    return f


def _hinge_ref(inputs, c):
    return _aten(
        "hinge_embedding_loss",
        None,
        inputs["self"],
        inputs["target"],
        float(c["margin"]),
        int(c["reduction"]),
    )


register_elem_reduction(
    "tachyon_hinge_embedding_loss",
    _hinge_cfg,
    ("self", "target"),
    _hinge_formula,
    _hinge_inputs,
    _hinge_ref,
    notes="target in {-1,+1}, margin=1.0, reduction=1 (mean); non-+/-1 labels follow observed ATen max(margin,x)",
)

_margin_cfg = _loss_cfg([SHAPE, SHAPE, SHAPE], SHAPE, reduction=1, margin=0.5)


def _margin_inputs(device, c):
    return {
        "input1": _normal(c["input_shapes"][0], device),
        "input2": _normal(c["input_shapes"][1], device),
        "target": _normal(c["input_shapes"][2], device),
    }


def _margin_formula(c):
    margin = float(c["margin"])

    def f(a, b, t):
        return T.max(0.0, margin - t * (a - b))

    return f


def _margin_ref(inputs, c):
    return _aten(
        "margin_ranking_loss",
        None,
        inputs["input1"],
        inputs["input2"],
        inputs["target"],
        float(c["margin"]),
        int(c["reduction"]),
    )


register_elem_reduction(
    "tachyon_margin_ranking_loss",
    _margin_cfg,
    ("input1", "input2", "target"),
    _margin_formula,
    _margin_inputs,
    _margin_ref,
    notes="margin=0.5, reduction=1 (mean)",
)

# ---------------------------------------------------------------------------
# multi_margin_loss (per-sample kernel + reduction)
# ---------------------------------------------------------------------------

_MM_N, _MM_C = 4, 5
_mm_cfg = {
    "input_shapes": [[_MM_N, _MM_C], [_MM_N], [_MM_C]],
    "input_dtypes": [FLOAT_TL, INT64_TL, FLOAT_TL],
    "out_shape": [_MM_N],
    "reduction": 1,
    "p": 2.0,
    "margin": 1.0,
    "has_weight": True,
    "threads": 32,
}


def _mm_inputs(device, c):
    n, cls = (int(d) for d in c["input_shapes"][0])
    return {
        "self": _normal((n, cls), device),
        "target": torch.randint(0, cls, (n,), dtype=torch.int64, device=device),
        "weight": _uniform((cls,), 0.2, 1.5, device),
    }


def _mm_ref(inputs, c):
    return _aten(
        "multi_margin_loss",
        None,
        inputs["self"],
        inputs["target"],
        float(c["p"]),
        float(c["margin"]),
        inputs["weight"],
        int(c["reduction"]),
    )


def _mm_plan(c):
    n, cls = (int(d) for d in c["input_shapes"][0])
    thr = int(c["threads"])
    reduction = int(c["reduction"])
    p = float(c["p"])
    margin = float(c["margin"])
    has_weight = bool(c["has_weight"])

    if p == 2.0:
        def _pow(base):
            return base * base
    elif p == 1.0:
        def _pow(base):
            return base
    else:
        def _pow(base):
            return T.pow(base, p)

    def _term(xy, xj):
        return _pow(T.max(0.0, margin - xy + xj))

    slots1 = make_slots(
        [Slot(n * cls, FLOAT_TL), Slot(n, INT64_TL), Slot(cls, FLOAT_TL)],
        [Slot(n, FLOAT_TL)],
    )

    @T.macro
    def body1(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        i = bx * thr + tid
        if i < n:
            y = I1[i]
            acc = T.alloc_var("float32")
            acc = 0.0
            xy = I0[i * cls + y]
            for j in T.serial(cls):
                if j != y:
                    acc = acc + _term(xy, I0[i * cls + j])
            if has_weight:
                acc = acc * I2[y]
            O0[i] = acc / cls

    plan = [make_kernel(slots1, body1, ceildiv(n, thr), thr)]
    if reduction != 0:
        slots2 = make_slots([Slot(n, FLOAT_TL)], [Slot(1, FLOAT_TL)])
        macro2 = build_reduce_macro(reduction, float(n), n, 32)
        plan.append(make_kernel(slots2, macro2, 1, 32))
    return plan


def _mm_build(c, backend):
    backend = normalize_backend(backend)
    return [plan_prim(backend, k) for k in _mm_plan(c)]


def _mm_impl(inputs, c, backend):
    backend = normalize_backend(backend)
    plan = _mm_plan(c)
    device = inputs["self"].device
    n = int(c["input_shapes"][0][0])

    def bind(i, results):
        if i == 0:
            return {
                0: flatten_tensor(inputs["self"]),
                1: flatten_tensor(inputs["target"]),
                2: flatten_tensor(inputs["weight"]),
            }
        return {0: results[0][8]}

    results = execute_plan("multi_margin_loss", backend, c, plan, bind, device)
    if int(c["reduction"]) == 0:
        return unflatten_tensor(results[0][8], (n,), torch.float32)
    return unflatten_tensor(results[1][8], (), torch.float32)


register(
    OpCase(
        name="tachyon_multi_margin_loss",
        group="nn",
        config=_mm_cfg,
        make_inputs=_mm_inputs,
        reference=_mm_ref,
        impl=_mm_impl,
        build_kernels=_mm_build,
        cann_mode="kernel",
        notes="p=2, margin=1, weighted, reduction=1 (mean divides by N); per-sample TileLang kernel",
    )
)

# ---------------------------------------------------------------------------
# multilabel_margin_loss_forward
# ---------------------------------------------------------------------------

_ML_N, _ML_C = 2, 5
_ml_cfg = {
    "input_shapes": [[_ML_N, _ML_C], [_ML_N, _ML_C]],
    "input_dtypes": [FLOAT_TL, INT64_TL],
    "out_shape": [_ML_N],
    "reduction": 1,
    "threads": 32,
}


def _ml_inputs(device, c):
    n, cls = (int(d) for d in c["input_shapes"][0])
    self_t = _normal((n, cls), device)
    n_tgt = min(3, cls)
    rows = []
    for r in range(n):
        row = [((r * 2 + k) % cls) for k in range(n_tgt)]
        row = row + [-1] * (cls - n_tgt)
        rows.append(row)
    target = torch.tensor(rows, dtype=torch.int64, device=device)
    return {"self": self_t, "target": target}


def _ml_ref(inputs, c):
    return _aten(
        "multilabel_margin_loss_forward",
        None,
        inputs["self"],
        inputs["target"],
        int(c["reduction"]),
    )


def _ml_plan(c):
    n, cls = (int(d) for d in c["input_shapes"][0])
    thr = int(c["threads"])
    reduction = int(c["reduction"])

    slots1 = make_slots(
        [Slot(n * cls, FLOAT_TL), Slot(n * cls, INT64_TL)],
        [Slot(n, FLOAT_TL), Slot(n * cls, FLOAT_TL)],
    )

    @T.macro
    def body1(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        i = bx * thr + tid
        if i < n:
            for k in T.serial(cls):
                O1[i * cls + k] = 0.0
            for j in T.serial(cls):
                t = I1[i * cls + j]
                if t >= 0:
                    O1[i * cls + t] = 1.0
            acc = T.alloc_var("float32")
            acc = 0.0
            in_tgt = T.alloc_var("float32")
            in_tgt = 0.0
            for j in T.serial(cls):
                t = I1[i * cls + j]
                if t >= 0:
                    xj = I0[i * cls + t]
                    for k in T.serial(cls):
                        in_tgt = 0.0
                        for q in T.serial(cls):
                            tq = I1[i * cls + q]
                            if tq == k:
                                in_tgt = 1.0
                        if in_tgt < 0.5:
                            z = 1.0 - xj + I0[i * cls + k]
                            if z > 0.0:
                                acc = acc + z
            O0[i] = acc / cls

    plan = [make_kernel(slots1, body1, ceildiv(n, thr), thr)]
    if reduction != 0:
        slots2 = make_slots([Slot(n, FLOAT_TL)], [Slot(1, FLOAT_TL)])
        macro2 = build_reduce_macro(reduction, float(n), n, 32)
        plan.append(make_kernel(slots2, macro2, 1, 32))
    return plan


def _ml_build(c, backend):
    backend = normalize_backend(backend)
    return [plan_prim(backend, k) for k in _ml_plan(c)]


def _ml_impl(inputs, c, backend):
    backend = normalize_backend(backend)
    plan = _ml_plan(c)
    device = inputs["self"].device
    n, cls = (int(d) for d in c["input_shapes"][0])

    def bind(i, results):
        if i == 0:
            return {0: flatten_tensor(inputs["self"]), 1: flatten_tensor(inputs["target"])}
        return {0: results[0][8]}

    results = execute_plan("multilabel_margin_loss_forward", backend, c, plan, bind, device)
    is_target = results[0][9].reshape(n, cls).to(torch.float32)
    if int(c["reduction"]) == 0:
        output = unflatten_tensor(results[0][8], (n,), torch.float32)
    else:
        output = unflatten_tensor(results[1][8], (), torch.float32)
    return (output, is_target)


register(
    OpCase(
        name="tachyon_multilabel_margin_loss_forward",
        group="nn",
        config=_ml_cfg,
        make_inputs=_ml_inputs,
        reference=_ml_ref,
        impl=_ml_impl,
        build_kernels=_ml_build,
        cann_mode="kernel",
        notes="target is (N,C) int64 class indices padded with -1; is_target returned as float32 matching CUDA ATen; reduction=1",
    )
)


__all__ = []