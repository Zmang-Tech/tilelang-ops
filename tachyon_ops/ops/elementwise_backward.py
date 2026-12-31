"""Elementwise ternary ops and backward operators."""

from __future__ import annotations

import torch
import tilelang.language as T

from .elementwise import B, T3

POS_OTHER = ({"lo": 0.2, "hi": 2.0},)
FULL_SHAPES = ((4, 8, 8), (4, 8, 8))
FULL_SHAPES3 = ((4, 8, 8), (4, 8, 8), (4, 8, 8))

# --- ternary ---
T3("tachyon_addcdiv", lambda c: lambda a, b, d: a + c["params"]["value"] * b / d, params={"value": 0.5}, gens=("normal", "normal", "pos"), gen_kwargs=({}, {}, POS_OTHER[0]))
T3("tachyon_addcdiv_", lambda c: lambda a, b, d: a + c["params"]["value"] * b / d, params={"value": 0.5}, gens=("normal", "normal", "pos"), gen_kwargs=({}, {}, POS_OTHER[0]))
T3("tachyon_addcmul", lambda c: lambda a, b, d: a + c["params"]["value"] * b * d, params={"value": 0.5})
T3("tachyon_addcmul_", lambda c: lambda a, b, d: a + c["params"]["value"] * b * d, params={"value": 0.5})
B("tachyon_lerp", lambda c: lambda a, b: a + c["params"]["weight"] * (b - a), shapes=FULL_SHAPES, params={"weight": 0.3}, aten_overload="Scalar")
B("tachyon_lerp_", lambda c: lambda a, b: a + c["params"]["weight"] * (b - a), shapes=FULL_SHAPES, params={"weight": 0.3}, aten_overload="Scalar")
T3("tachyon_where", lambda c: lambda cond, a, b: T.if_then_else(cond, a, b), shapes=FULL_SHAPES3, dtypes=("bool", "float32", "float32"), gens=("bool", "normal", "normal"), input_names=("condition", "self", "other"), aten_overload="self")

# --- backward ops ---
def _ref_elu_backward(inputs, cfg):
    p = cfg["params"]
    return torch.ops.aten.elu_backward.default(inputs["grad_output"], p["alpha"], p["scale"], p["input_scale"], p["is_result"], inputs["self_or_result"])


def _ref_leaky_relu_backward(inputs, cfg):
    p = cfg["params"]
    return torch.ops.aten.leaky_relu_backward.default(inputs["grad_output"], inputs["self"], p["negative_slope"], p["self_is_result"])


def _ref_softplus_backward(inputs, cfg):
    p = cfg["params"]
    return torch.ops.aten.softplus_backward.default(inputs["grad_output"], inputs["self"], p["beta"], p["threshold"])


def _ref_threshold_backward(inputs, cfg):
    p = cfg["params"]
    return torch.ops.aten.threshold_backward.default(inputs["grad_output"], inputs["self"], p["threshold"])


B("tachyon_elu_backward", lambda c: lambda g, x: g * T.if_then_else(x > 0.0, c["params"]["scale"], c["params"]["scale"] * c["params"]["alpha"] * c["params"]["input_scale"] * T.exp(c["params"]["input_scale"] * x)), shapes=FULL_SHAPES, input_names=("grad_output", "self_or_result"), params={"alpha": 1.0, "scale": 1.0, "input_scale": 1.0, "is_result": False}, reference=_ref_elu_backward, aten_overload="default")
B("tachyon_gelu_backward", lambda c: lambda g, x: g * (0.5 * (1.0 + T.erf(x * 0.7071067811865476)) + x * T.exp(-0.5 * x * x) * 0.3989422804014327), shapes=FULL_SHAPES, input_names=("grad_output", "self"), params={"approximate": "none"})
B("tachyon_hardsigmoid_backward", lambda c: lambda g, x: T.if_then_else(x > -3.0, T.if_then_else(x < 3.0, g * (1.0 / 6.0), 0.0), 0.0), shapes=FULL_SHAPES, input_names=("grad_output", "self"))
B("tachyon_hardswish_backward", lambda c: lambda g, x: T.if_then_else(x <= -3.0, 0.0, T.if_then_else(x >= 3.0, g, g * (2.0 * x + 3.0) / 6.0)), shapes=FULL_SHAPES, input_names=("grad_output", "self"))
B("tachyon_hardtanh_backward", lambda c: lambda g, x: T.if_then_else(x > c["params"]["min_val"], T.if_then_else(x < c["params"]["max_val"], g, 0.0), 0.0), shapes=FULL_SHAPES, input_names=("grad_output", "self"), params={"min_val": -1.0, "max_val": 1.0})
B("tachyon_leaky_relu_backward", lambda c: lambda g, x: T.if_then_else(x > 0.0, g, g * c["params"]["negative_slope"]), shapes=FULL_SHAPES, input_names=("grad_output", "self"), params={"negative_slope": 0.01, "self_is_result": False}, reference=_ref_leaky_relu_backward)
B("tachyon_logit_backward", lambda c: lambda g, x: g / (x * (1.0 - x)), shapes=FULL_SHAPES, input_names=("grad_output", "self"), gens=("normal", "uniform"), gen_kwargs=({}, {"lo": 0.05, "hi": 0.95}))
B("tachyon_mish_backward", lambda c: lambda g, x: g * (T.tanh(T.log(1.0 + T.exp(x))) + x * (1.0 - T.tanh(T.log(1.0 + T.exp(x))) * T.tanh(T.log(1.0 + T.exp(x)))) * T.sigmoid(x)), shapes=FULL_SHAPES, input_names=("grad_output", "self"))
B("tachyon_sigmoid_backward", lambda c: lambda g, y: g * y * (1.0 - y), shapes=FULL_SHAPES, input_names=("grad_output", "output"), gens=("normal", "unit"))
B("tachyon_silu_backward", lambda c: lambda g, x: g * (T.sigmoid(x) + x * T.sigmoid(x) * (1.0 - T.sigmoid(x))), shapes=FULL_SHAPES, input_names=("grad_output", "self"))
B("tachyon_softplus_backward", lambda c: lambda g, x: g * T.if_then_else(c["params"]["beta"] * x > c["params"]["threshold"], 1.0, T.sigmoid(c["params"]["beta"] * x)), shapes=FULL_SHAPES, input_names=("grad_output", "self"), params={"beta": 1.0, "threshold": 20.0}, reference=_ref_softplus_backward)
B("tachyon_tanh_backward", lambda c: lambda g, y: g * (1.0 - y * y), shapes=FULL_SHAPES, input_names=("grad_output", "output"))
B("tachyon_threshold_backward", lambda c: lambda g, x: T.if_then_else(x > c["params"]["threshold"], g, 0.0), shapes=FULL_SHAPES, input_names=("grad_output", "self"), params={"threshold": 0.0}, reference=_ref_threshold_backward)