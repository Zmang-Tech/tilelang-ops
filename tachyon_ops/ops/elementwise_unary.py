"""Elementwise unary operators and predicates."""

from __future__ import annotations

import tilelang.language as T

from .elementwise import U

import torch


def _cpu_unary_ref(aten_name, overload="default"):
    def ref(inputs, cfg):
        x = inputs["self"]
        packet = getattr(torch.ops.aten, aten_name)
        fn = getattr(packet, overload) if overload else packet.default
        return fn(x.cpu())
    return ref


def _cpu_sinc_ref(inputs, cfg):
    x = inputs["self"]
    pi = 3.141592653589793
    return torch.where(x.cpu() == 0, torch.ones_like(x.cpu()), torch.sin(pi * x.cpu()) / (pi * x.cpu()))


def _cpu_binary_sinc_ref(inputs, cfg):
    x = inputs["self"]
    pi = 3.141592653589793
    return torch.where(x.cpu() == 0, torch.ones_like(x.cpu()), torch.sin(pi * x.cpu()) / (pi * x.cpu()))


PI = 3.14159265358979323846

BOUNDED = ({"lo": -0.9, "hi": 0.9},)
POS = ({"lo": 0.5, "hi": 2.5},)
SMALL = ({"lo": -2.0, "hi": 2.0},)
TAN_RANGE = ({"lo": -1.2, "hi": 1.2},)
LOGIT_RANGE = ({"lo": 0.05, "hi": 0.95},)

# --- basic math, out-of-place + in-place pairs ---
U("tachyon_abs", lambda c: lambda x: T.abs(x))
U("tachyon_abs_", lambda c: lambda x: T.abs(x))
U("tachyon_absolute", lambda c: lambda x: T.abs(x))
U("tachyon_absolute_", lambda c: lambda x: T.abs(x))
U("tachyon_acos", lambda c: lambda x: T.acos(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("tachyon_acos_", lambda c: lambda x: T.acos(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("tachyon_arccos", lambda c: lambda x: T.acos(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("tachyon_arccos_", lambda c: lambda x: T.acos(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("tachyon_acosh", lambda c: lambda x: T.acosh(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_acosh_", lambda c: lambda x: T.acosh(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_arccosh", lambda c: lambda x: T.acosh(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_arccosh_", lambda c: lambda x: T.acosh(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_asin", lambda c: lambda x: T.asin(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("tachyon_asin_", lambda c: lambda x: T.asin(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("tachyon_arcsin", lambda c: lambda x: T.asin(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("tachyon_arcsin_", lambda c: lambda x: T.asin(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("tachyon_asinh", lambda c: lambda x: T.asinh(x))
U("tachyon_asinh_", lambda c: lambda x: T.asinh(x))
U("tachyon_arcsinh", lambda c: lambda x: T.asinh(x))
U("tachyon_arcsinh_", lambda c: lambda x: T.asinh(x))
U("tachyon_atan", lambda c: lambda x: T.atan(x))
U("tachyon_atan_", lambda c: lambda x: T.atan(x))
U("tachyon_arctan", lambda c: lambda x: T.atan(x))
U("tachyon_arctan_", lambda c: lambda x: T.atan(x))
U("tachyon_atanh", lambda c: lambda x: T.atanh(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("tachyon_atanh_", lambda c: lambda x: T.atanh(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("tachyon_arctanh", lambda c: lambda x: T.atanh(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("tachyon_arctanh_", lambda c: lambda x: T.atanh(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("tachyon_ceil", lambda c: lambda x: T.ceil(x))
U("tachyon_ceil_", lambda c: lambda x: T.ceil(x))
U("tachyon_cos", lambda c: lambda x: T.cos(x))
U("tachyon_cos_", lambda c: lambda x: T.cos(x))
U("tachyon_cosh", lambda c: lambda x: T.cosh(x), gens=("bounded",), gen_kwargs=SMALL)
U("tachyon_cosh_", lambda c: lambda x: T.cosh(x), gens=("bounded",), gen_kwargs=SMALL)
U("tachyon_deg2rad", lambda c: lambda x: x * (PI / 180.0))
U("tachyon_deg2rad_", lambda c: lambda x: x * (PI / 180.0))
U("tachyon_exp", lambda c: lambda x: T.exp(x), gens=("bounded",), gen_kwargs=SMALL)
U("tachyon_exp_", lambda c: lambda x: T.exp(x), gens=("bounded",), gen_kwargs=SMALL)
U("tachyon_exp2", lambda c: lambda x: T.exp2(x), gens=("bounded",), gen_kwargs=SMALL, reference=_cpu_unary_ref("exp2"))
U("tachyon_exp2_", lambda c: lambda x: T.exp2(x), gens=("bounded",), gen_kwargs=SMALL, reference=_cpu_unary_ref("exp2_"))
U("tachyon_expm1", lambda c: lambda x: T.exp(x) - 1.0, gens=("bounded",), gen_kwargs=SMALL)
U("tachyon_expm1_", lambda c: lambda x: T.exp(x) - 1.0, gens=("bounded",), gen_kwargs=SMALL)
U("tachyon_fix", lambda c: lambda x: T.trunc(x))
U("tachyon_fix_", lambda c: lambda x: T.trunc(x))
U("tachyon_floor", lambda c: lambda x: T.floor(x))
U("tachyon_floor_", lambda c: lambda x: T.floor(x))
U("tachyon_frac", lambda c: lambda x: x - T.trunc(x))
U("tachyon_frac_", lambda c: lambda x: x - T.trunc(x))
U("tachyon_log", lambda c: lambda x: T.log(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_log_", lambda c: lambda x: T.log(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_log2", lambda c: lambda x: T.log2(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_log2_", lambda c: lambda x: T.log2(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_log10", lambda c: lambda x: T.log10(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_log10_", lambda c: lambda x: T.log10(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_log1p", lambda c: lambda x: T.log1p(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_log1p_", lambda c: lambda x: T.log1p(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_neg", lambda c: lambda x: -x)
U("tachyon_neg_", lambda c: lambda x: -x)
U("tachyon_negative", lambda c: lambda x: -x)
U("tachyon_negative_", lambda c: lambda x: -x)
U("tachyon_positive", lambda c: lambda x: x)
U("tachyon_rad2deg", lambda c: lambda x: x * (180.0 / PI))
U("tachyon_rad2deg_", lambda c: lambda x: x * (180.0 / PI))
U("tachyon_reciprocal", lambda c: lambda x: 1.0 / x, gens=("pos",), gen_kwargs=POS)
U("tachyon_reciprocal_", lambda c: lambda x: 1.0 / x, gens=("pos",), gen_kwargs=POS)
U("tachyon_relu", lambda c: lambda x: T.max(x, 0.0))
U("tachyon_relu_", lambda c: lambda x: T.max(x, 0.0))
U("tachyon_relu6", lambda c: lambda x: T.min(T.max(x, 0.0), 6.0))
U("tachyon_round", lambda c: lambda x: T.nearbyint(x))
U("tachyon_round_", lambda c: lambda x: T.nearbyint(x))
U("tachyon_rsqrt", lambda c: lambda x: T.rsqrt(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_rsqrt_", lambda c: lambda x: T.rsqrt(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_sigmoid", lambda c: lambda x: T.sigmoid(x))
U("tachyon_sigmoid_", lambda c: lambda x: T.sigmoid(x))
U("tachyon_silu", lambda c: lambda x: x * T.sigmoid(x))
U("tachyon_silu_", lambda c: lambda x: x * T.sigmoid(x))
U("tachyon_sign", lambda c: lambda x: T.if_then_else(x > 0.0, 1.0, T.if_then_else(x < 0.0, -1.0, 0.0)))
U("tachyon_sign_", lambda c: lambda x: T.if_then_else(x > 0.0, 1.0, T.if_then_else(x < 0.0, -1.0, 0.0)))
U("tachyon_sin", lambda c: lambda x: T.sin(x))
U("tachyon_sin_", lambda c: lambda x: T.sin(x))
U("tachyon_sinc", lambda c: lambda x: T.if_then_else(T.abs(x) < 1e-6, 1.0, T.sin(PI * x) / (PI * x)), reference=_cpu_sinc_ref)
U("tachyon_sinc_", lambda c: lambda x: T.if_then_else(T.abs(x) < 1e-6, 1.0, T.sin(PI * x) / (PI * x)), reference=_cpu_sinc_ref)
U("tachyon_sinh", lambda c: lambda x: T.sinh(x), gens=("bounded",), gen_kwargs=SMALL)
U("tachyon_sinh_", lambda c: lambda x: T.sinh(x), gens=("bounded",), gen_kwargs=SMALL)
U("tachyon_sqrt", lambda c: lambda x: T.sqrt(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_sqrt_", lambda c: lambda x: T.sqrt(x), gens=("pos",), gen_kwargs=POS)
U("tachyon_square", lambda c: lambda x: x * x)
U("tachyon_square_", lambda c: lambda x: x * x)
U("tachyon_tan", lambda c: lambda x: T.tan(x), gens=("bounded",), gen_kwargs=TAN_RANGE)
U("tachyon_tan_", lambda c: lambda x: T.tan(x), gens=("bounded",), gen_kwargs=TAN_RANGE)
U("tachyon_tanh", lambda c: lambda x: T.tanh(x))
U("tachyon_tanh_", lambda c: lambda x: T.tanh(x))
U("tachyon_trunc", lambda c: lambda x: T.trunc(x))
U("tachyon_trunc_", lambda c: lambda x: T.trunc(x))

# --- bitwise / logical ---
U("tachyon_bitwise_not", lambda c: lambda x: T.bitwise_not(x), dtype="int32", out_dtype="int32", gens=("int",))
U("tachyon_bitwise_not_", lambda c: lambda x: T.bitwise_not(x), dtype="int32", out_dtype="int32", gens=("int",))
U("tachyon_logical_not", lambda c: lambda x: T.if_then_else(x, False, True), dtype="bool", out_dtype="bool", gens=("bool",))
U("tachyon_logical_not_", lambda c: lambda x: T.if_then_else(x, False, True), dtype="bool", out_dtype="bool", gens=("bool",))

# --- predicates (NaN/Inf aware) ---
U("tachyon_isfinite", lambda c: lambda x: T.isfinite(x), out_dtype="bool", gens=("special",))
U("tachyon_isinf", lambda c: lambda x: T.isinf(x), out_dtype="bool", gens=("special",))
U("tachyon_isnan", lambda c: lambda x: T.isnan(x), out_dtype="bool", gens=("special",))
U("tachyon_isneginf", lambda c: lambda x: T.if_then_else(T.isinf(x), x < 0.0, False), out_dtype="bool", gens=("special",))
U("tachyon_isposinf", lambda c: lambda x: T.if_then_else(T.isinf(x), x > 0.0, False), out_dtype="bool", gens=("special",))
U("tachyon_signbit", lambda c: lambda x: T.copysign(1.0, x) < 0.0, out_dtype="bool", gens=("special",))

# --- parameterised unary ops ---
U("tachyon_nan_to_num", lambda c: lambda x: T.if_then_else(T.isnan(x), c["params"]["nan"], T.if_then_else(T.isinf(x), T.if_then_else(x > 0.0, c["params"]["posinf"], c["params"]["neginf"]), x)), gens=("special",), params={"nan": 0.0, "posinf": 3.0, "neginf": -3.0})
U("tachyon_nan_to_num_", lambda c: lambda x: T.if_then_else(T.isnan(x), c["params"]["nan"], T.if_then_else(T.isinf(x), T.if_then_else(x > 0.0, c["params"]["posinf"], c["params"]["neginf"]), x)), gens=("special",), params={"nan": 0.0, "posinf": 3.0, "neginf": -3.0})
U("tachyon_clamp", lambda c: lambda x: T.min(T.max(x, c["params"]["min"]), c["params"]["max"]), params={"min": -0.5, "max": 0.5})
U("tachyon_clamp_", lambda c: lambda x: T.min(T.max(x, c["params"]["min"]), c["params"]["max"]), params={"min": -0.5, "max": 0.5})
U("tachyon_clip", lambda c: lambda x: T.min(T.max(x, c["params"]["min"]), c["params"]["max"]), params={"min": -0.5, "max": 0.5})
U("tachyon_clip_", lambda c: lambda x: T.min(T.max(x, c["params"]["min"]), c["params"]["max"]), params={"min": -0.5, "max": 0.5})
U("tachyon_clamp_max", lambda c: lambda x: T.min(x, c["params"]["max"]), params={"max": 0.5})
U("tachyon_clamp_max_", lambda c: lambda x: T.min(x, c["params"]["max"]), params={"max": 0.5})
U("tachyon_clamp_min", lambda c: lambda x: T.max(x, c["params"]["min"]), params={"min": -0.5})
U("tachyon_clamp_min_", lambda c: lambda x: T.max(x, c["params"]["min"]), params={"min": -0.5})
U("tachyon_logit", lambda c: lambda x: T.log(x / (1.0 - x)), gens=("uniform",), gen_kwargs=LOGIT_RANGE)
U("tachyon_logit_", lambda c: lambda x: T.log(x / (1.0 - x)), gens=("uniform",), gen_kwargs=LOGIT_RANGE)
U("tachyon_celu", lambda c: lambda x: T.max(x, 0.0) + T.min(0.0, c["params"]["alpha"] * (T.exp(x / c["params"]["alpha"]) - 1.0)), params={"alpha": 1.0})
U("tachyon_celu_", lambda c: lambda x: T.max(x, 0.0) + T.min(0.0, c["params"]["alpha"] * (T.exp(x / c["params"]["alpha"]) - 1.0)), params={"alpha": 1.0})
U("tachyon_elu", lambda c: lambda x: T.if_then_else(x > 0.0, c["params"]["scale"] * x, c["params"]["scale"] * c["params"]["alpha"] * (T.exp(c["params"]["input_scale"] * x) - 1.0)), params={"alpha": 1.0, "scale": 1.0, "input_scale": 1.0})
U("tachyon_elu_", lambda c: lambda x: T.if_then_else(x > 0.0, c["params"]["scale"] * x, c["params"]["scale"] * c["params"]["alpha"] * (T.exp(c["params"]["input_scale"] * x) - 1.0)), params={"alpha": 1.0, "scale": 1.0, "input_scale": 1.0})
U("tachyon_gelu", lambda c: lambda x: 0.5 * x * (1.0 + T.erf(x * 0.7071067811865476)), params={"approximate": "none"})
U("tachyon_gelu_", lambda c: lambda x: 0.5 * x * (1.0 + T.erf(x * 0.7071067811865476)), params={"approximate": "none"})
U("tachyon_hardshrink", lambda c: lambda x: T.if_then_else(T.abs(x) > c["params"]["lambd"], x, 0.0), params={"lambd": 0.5})
U("tachyon_hardsigmoid", lambda c: lambda x: T.clamp(x / 6.0 + 0.5, 0.0, 1.0))
U("tachyon_hardsigmoid_", lambda c: lambda x: T.clamp(x / 6.0 + 0.5, 0.0, 1.0))
U("tachyon_hardswish", lambda c: lambda x: x * T.clamp(x / 6.0 + 0.5, 0.0, 1.0))
U("tachyon_hardswish_", lambda c: lambda x: x * T.clamp(x / 6.0 + 0.5, 0.0, 1.0))
U("tachyon_hardtanh", lambda c: lambda x: T.clamp(x, c["params"]["min_val"], c["params"]["max_val"]), params={"min_val": -1.0, "max_val": 1.0})
U("tachyon_hardtanh_", lambda c: lambda x: T.clamp(x, c["params"]["min_val"], c["params"]["max_val"]), params={"min_val": -1.0, "max_val": 1.0})
U("tachyon_leaky_relu", lambda c: lambda x: T.if_then_else(x > 0.0, x, c["params"]["negative_slope"] * x), params={"negative_slope": 0.01})
U("tachyon_leaky_relu_", lambda c: lambda x: T.if_then_else(x > 0.0, x, c["params"]["negative_slope"] * x), params={"negative_slope": 0.01})
U("tachyon_mish", lambda c: lambda x: x * T.tanh(T.log(1.0 + T.exp(x))))
U("tachyon_mish_", lambda c: lambda x: x * T.tanh(T.log(1.0 + T.exp(x))))
U("tachyon_selu", lambda c: lambda x: 1.0507009873554805 * (T.max(x, 0.0) + T.min(0.0, 1.6732632423543772 * (T.exp(x) - 1.0))))
U("tachyon_selu_", lambda c: lambda x: 1.0507009873554805 * (T.max(x, 0.0) + T.min(0.0, 1.6732632423543772 * (T.exp(x) - 1.0))))
U("tachyon_softplus", lambda c: lambda x: T.if_then_else(c["params"]["beta"] * x > c["params"]["threshold"], x, T.log(1.0 + T.exp(c["params"]["beta"] * x)) / c["params"]["beta"]), params={"beta": 1.0, "threshold": 20.0})
U("tachyon_softshrink", lambda c: lambda x: T.if_then_else(x > c["params"]["lambd"], x - c["params"]["lambd"], T.if_then_else(x < -c["params"]["lambd"], x + c["params"]["lambd"], 0.0)), params={"lambd": 0.5})
U("tachyon_threshold", lambda c: lambda x: T.if_then_else(x > c["params"]["threshold"], x, c["params"]["value"]), params={"threshold": 0.0, "value": -2.0})
U("tachyon_threshold_", lambda c: lambda x: T.if_then_else(x > c["params"]["threshold"], x, c["params"]["value"]), params={"threshold": 0.0, "value": -2.0})

# --- multi-output ---
U("tachyon_frexp", lambda c: lambda x: (T.if_then_else(x == 0.0, 0.0, T.ldexp(x, -T.if_then_else(x == 0.0, 0, T.cast(T.floor(T.log2(T.abs(x))) + 1.0, "int32")))), T.if_then_else(x == 0.0, 0, T.cast(T.floor(T.log2(T.abs(x))) + 1.0, "int32"))), out_dtypes=("float32", "int32"), multi_output=True, num_outputs=2, aten_overload="Tensor", gens=("normal",))