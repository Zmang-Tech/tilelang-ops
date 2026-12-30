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
U("abs", lambda c: lambda x: T.abs(x))
U("abs_", lambda c: lambda x: T.abs(x))
U("absolute", lambda c: lambda x: T.abs(x))
U("absolute_", lambda c: lambda x: T.abs(x))
U("acos", lambda c: lambda x: T.acos(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("acos_", lambda c: lambda x: T.acos(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("arccos", lambda c: lambda x: T.acos(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("arccos_", lambda c: lambda x: T.acos(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("acosh", lambda c: lambda x: T.acosh(x), gens=("pos",), gen_kwargs=POS)
U("acosh_", lambda c: lambda x: T.acosh(x), gens=("pos",), gen_kwargs=POS)
U("arccosh", lambda c: lambda x: T.acosh(x), gens=("pos",), gen_kwargs=POS)
U("arccosh_", lambda c: lambda x: T.acosh(x), gens=("pos",), gen_kwargs=POS)
U("asin", lambda c: lambda x: T.asin(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("asin_", lambda c: lambda x: T.asin(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("arcsin", lambda c: lambda x: T.asin(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("arcsin_", lambda c: lambda x: T.asin(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("asinh", lambda c: lambda x: T.asinh(x))
U("asinh_", lambda c: lambda x: T.asinh(x))
U("arcsinh", lambda c: lambda x: T.asinh(x))
U("arcsinh_", lambda c: lambda x: T.asinh(x))
U("atan", lambda c: lambda x: T.atan(x))
U("atan_", lambda c: lambda x: T.atan(x))
U("arctan", lambda c: lambda x: T.atan(x))
U("arctan_", lambda c: lambda x: T.atan(x))
U("atanh", lambda c: lambda x: T.atanh(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("atanh_", lambda c: lambda x: T.atanh(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("arctanh", lambda c: lambda x: T.atanh(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("arctanh_", lambda c: lambda x: T.atanh(x), gens=("bounded",), gen_kwargs=BOUNDED)
U("ceil", lambda c: lambda x: T.ceil(x))
U("ceil_", lambda c: lambda x: T.ceil(x))
U("cos", lambda c: lambda x: T.cos(x))
U("cos_", lambda c: lambda x: T.cos(x))
U("cosh", lambda c: lambda x: T.cosh(x), gens=("bounded",), gen_kwargs=SMALL)
U("cosh_", lambda c: lambda x: T.cosh(x), gens=("bounded",), gen_kwargs=SMALL)
U("deg2rad", lambda c: lambda x: x * (PI / 180.0))
U("deg2rad_", lambda c: lambda x: x * (PI / 180.0))
U("exp", lambda c: lambda x: T.exp(x), gens=("bounded",), gen_kwargs=SMALL)
U("exp_", lambda c: lambda x: T.exp(x), gens=("bounded",), gen_kwargs=SMALL)
U("exp2", lambda c: lambda x: T.exp2(x), gens=("bounded",), gen_kwargs=SMALL, reference=_cpu_unary_ref("exp2"))
U("exp2_", lambda c: lambda x: T.exp2(x), gens=("bounded",), gen_kwargs=SMALL, reference=_cpu_unary_ref("exp2_"))
U("expm1", lambda c: lambda x: T.exp(x) - 1.0, gens=("bounded",), gen_kwargs=SMALL)
U("expm1_", lambda c: lambda x: T.exp(x) - 1.0, gens=("bounded",), gen_kwargs=SMALL)
U("fix", lambda c: lambda x: T.trunc(x))
U("fix_", lambda c: lambda x: T.trunc(x))
U("floor", lambda c: lambda x: T.floor(x))
U("floor_", lambda c: lambda x: T.floor(x))
U("frac", lambda c: lambda x: x - T.trunc(x))
U("frac_", lambda c: lambda x: x - T.trunc(x))
U("log", lambda c: lambda x: T.log(x), gens=("pos",), gen_kwargs=POS)
U("log_", lambda c: lambda x: T.log(x), gens=("pos",), gen_kwargs=POS)
U("log2", lambda c: lambda x: T.log2(x), gens=("pos",), gen_kwargs=POS)
U("log2_", lambda c: lambda x: T.log2(x), gens=("pos",), gen_kwargs=POS)
U("log10", lambda c: lambda x: T.log10(x), gens=("pos",), gen_kwargs=POS)
U("log10_", lambda c: lambda x: T.log10(x), gens=("pos",), gen_kwargs=POS)
U("log1p", lambda c: lambda x: T.log1p(x), gens=("pos",), gen_kwargs=POS)
U("log1p_", lambda c: lambda x: T.log1p(x), gens=("pos",), gen_kwargs=POS)
U("neg", lambda c: lambda x: -x)
U("neg_", lambda c: lambda x: -x)
U("negative", lambda c: lambda x: -x)
U("negative_", lambda c: lambda x: -x)
U("positive", lambda c: lambda x: x)
U("rad2deg", lambda c: lambda x: x * (180.0 / PI))
U("rad2deg_", lambda c: lambda x: x * (180.0 / PI))
U("reciprocal", lambda c: lambda x: 1.0 / x, gens=("pos",), gen_kwargs=POS)
U("reciprocal_", lambda c: lambda x: 1.0 / x, gens=("pos",), gen_kwargs=POS)
U("relu", lambda c: lambda x: T.max(x, 0.0))
U("relu_", lambda c: lambda x: T.max(x, 0.0))
U("relu6", lambda c: lambda x: T.min(T.max(x, 0.0), 6.0))
U("round", lambda c: lambda x: T.nearbyint(x))
U("round_", lambda c: lambda x: T.nearbyint(x))
U("rsqrt", lambda c: lambda x: T.rsqrt(x), gens=("pos",), gen_kwargs=POS)
U("rsqrt_", lambda c: lambda x: T.rsqrt(x), gens=("pos",), gen_kwargs=POS)
U("sigmoid", lambda c: lambda x: T.sigmoid(x))
U("sigmoid_", lambda c: lambda x: T.sigmoid(x))
U("silu", lambda c: lambda x: x * T.sigmoid(x))
U("silu_", lambda c: lambda x: x * T.sigmoid(x))
U("sign", lambda c: lambda x: T.if_then_else(x > 0.0, 1.0, T.if_then_else(x < 0.0, -1.0, 0.0)))
U("sign_", lambda c: lambda x: T.if_then_else(x > 0.0, 1.0, T.if_then_else(x < 0.0, -1.0, 0.0)))
U("sin", lambda c: lambda x: T.sin(x))
U("sin_", lambda c: lambda x: T.sin(x))
U("sinc", lambda c: lambda x: T.if_then_else(T.abs(x) < 1e-6, 1.0, T.sin(PI * x) / (PI * x)), reference=_cpu_sinc_ref)
U("sinc_", lambda c: lambda x: T.if_then_else(T.abs(x) < 1e-6, 1.0, T.sin(PI * x) / (PI * x)), reference=_cpu_sinc_ref)
U("sinh", lambda c: lambda x: T.sinh(x), gens=("bounded",), gen_kwargs=SMALL)
U("sinh_", lambda c: lambda x: T.sinh(x), gens=("bounded",), gen_kwargs=SMALL)
U("sqrt", lambda c: lambda x: T.sqrt(x), gens=("pos",), gen_kwargs=POS)
U("sqrt_", lambda c: lambda x: T.sqrt(x), gens=("pos",), gen_kwargs=POS)
U("square", lambda c: lambda x: x * x)
U("square_", lambda c: lambda x: x * x)
U("tan", lambda c: lambda x: T.tan(x), gens=("bounded",), gen_kwargs=TAN_RANGE)
U("tan_", lambda c: lambda x: T.tan(x), gens=("bounded",), gen_kwargs=TAN_RANGE)
U("tanh", lambda c: lambda x: T.tanh(x))
U("tanh_", lambda c: lambda x: T.tanh(x))
U("trunc", lambda c: lambda x: T.trunc(x))
U("trunc_", lambda c: lambda x: T.trunc(x))

# --- bitwise / logical ---
U("bitwise_not", lambda c: lambda x: T.bitwise_not(x), dtype="int32", out_dtype="int32", gens=("int",))
U("bitwise_not_", lambda c: lambda x: T.bitwise_not(x), dtype="int32", out_dtype="int32", gens=("int",))
U("logical_not", lambda c: lambda x: T.if_then_else(x, False, True), dtype="bool", out_dtype="bool", gens=("bool",))
U("logical_not_", lambda c: lambda x: T.if_then_else(x, False, True), dtype="bool", out_dtype="bool", gens=("bool",))

# --- predicates (NaN/Inf aware) ---
U("isfinite", lambda c: lambda x: T.isfinite(x), out_dtype="bool", gens=("special",))
U("isinf", lambda c: lambda x: T.isinf(x), out_dtype="bool", gens=("special",))
U("isnan", lambda c: lambda x: T.isnan(x), out_dtype="bool", gens=("special",))
U("isneginf", lambda c: lambda x: T.if_then_else(T.isinf(x), x < 0.0, False), out_dtype="bool", gens=("special",))
U("isposinf", lambda c: lambda x: T.if_then_else(T.isinf(x), x > 0.0, False), out_dtype="bool", gens=("special",))
U("signbit", lambda c: lambda x: T.copysign(1.0, x) < 0.0, out_dtype="bool", gens=("special",))

# --- parameterised unary ops ---
U("nan_to_num", lambda c: lambda x: T.if_then_else(T.isnan(x), c["params"]["nan"], T.if_then_else(T.isinf(x), T.if_then_else(x > 0.0, c["params"]["posinf"], c["params"]["neginf"]), x)), gens=("special",), params={"nan": 0.0, "posinf": 3.0, "neginf": -3.0})
U("nan_to_num_", lambda c: lambda x: T.if_then_else(T.isnan(x), c["params"]["nan"], T.if_then_else(T.isinf(x), T.if_then_else(x > 0.0, c["params"]["posinf"], c["params"]["neginf"]), x)), gens=("special",), params={"nan": 0.0, "posinf": 3.0, "neginf": -3.0})
U("clamp", lambda c: lambda x: T.min(T.max(x, c["params"]["min"]), c["params"]["max"]), params={"min": -0.5, "max": 0.5})
U("clamp_", lambda c: lambda x: T.min(T.max(x, c["params"]["min"]), c["params"]["max"]), params={"min": -0.5, "max": 0.5})
U("clip", lambda c: lambda x: T.min(T.max(x, c["params"]["min"]), c["params"]["max"]), params={"min": -0.5, "max": 0.5})
U("clip_", lambda c: lambda x: T.min(T.max(x, c["params"]["min"]), c["params"]["max"]), params={"min": -0.5, "max": 0.5})
U("clamp_max", lambda c: lambda x: T.min(x, c["params"]["max"]), params={"max": 0.5})
U("clamp_max_", lambda c: lambda x: T.min(x, c["params"]["max"]), params={"max": 0.5})
U("clamp_min", lambda c: lambda x: T.max(x, c["params"]["min"]), params={"min": -0.5})
U("clamp_min_", lambda c: lambda x: T.max(x, c["params"]["min"]), params={"min": -0.5})
U("logit", lambda c: lambda x: T.log(x / (1.0 - x)), gens=("uniform",), gen_kwargs=LOGIT_RANGE)
U("logit_", lambda c: lambda x: T.log(x / (1.0 - x)), gens=("uniform",), gen_kwargs=LOGIT_RANGE)
U("celu", lambda c: lambda x: T.max(x, 0.0) + T.min(0.0, c["params"]["alpha"] * (T.exp(x / c["params"]["alpha"]) - 1.0)), params={"alpha": 1.0})
U("celu_", lambda c: lambda x: T.max(x, 0.0) + T.min(0.0, c["params"]["alpha"] * (T.exp(x / c["params"]["alpha"]) - 1.0)), params={"alpha": 1.0})
U("elu", lambda c: lambda x: T.if_then_else(x > 0.0, c["params"]["scale"] * x, c["params"]["scale"] * c["params"]["alpha"] * (T.exp(c["params"]["input_scale"] * x) - 1.0)), params={"alpha": 1.0, "scale": 1.0, "input_scale": 1.0})
U("elu_", lambda c: lambda x: T.if_then_else(x > 0.0, c["params"]["scale"] * x, c["params"]["scale"] * c["params"]["alpha"] * (T.exp(c["params"]["input_scale"] * x) - 1.0)), params={"alpha": 1.0, "scale": 1.0, "input_scale": 1.0})
U("gelu", lambda c: lambda x: 0.5 * x * (1.0 + T.erf(x * 0.7071067811865476)), params={"approximate": "none"})
U("gelu_", lambda c: lambda x: 0.5 * x * (1.0 + T.erf(x * 0.7071067811865476)), params={"approximate": "none"})
U("hardshrink", lambda c: lambda x: T.if_then_else(T.abs(x) > c["params"]["lambd"], x, 0.0), params={"lambd": 0.5})
U("hardsigmoid", lambda c: lambda x: T.clamp(x / 6.0 + 0.5, 0.0, 1.0))
U("hardsigmoid_", lambda c: lambda x: T.clamp(x / 6.0 + 0.5, 0.0, 1.0))
U("hardswish", lambda c: lambda x: x * T.clamp(x / 6.0 + 0.5, 0.0, 1.0))
U("hardswish_", lambda c: lambda x: x * T.clamp(x / 6.0 + 0.5, 0.0, 1.0))
U("hardtanh", lambda c: lambda x: T.clamp(x, c["params"]["min_val"], c["params"]["max_val"]), params={"min_val": -1.0, "max_val": 1.0})
U("hardtanh_", lambda c: lambda x: T.clamp(x, c["params"]["min_val"], c["params"]["max_val"]), params={"min_val": -1.0, "max_val": 1.0})
U("leaky_relu", lambda c: lambda x: T.if_then_else(x > 0.0, x, c["params"]["negative_slope"] * x), params={"negative_slope": 0.01})
U("leaky_relu_", lambda c: lambda x: T.if_then_else(x > 0.0, x, c["params"]["negative_slope"] * x), params={"negative_slope": 0.01})
U("mish", lambda c: lambda x: x * T.tanh(T.log(1.0 + T.exp(x))))
U("mish_", lambda c: lambda x: x * T.tanh(T.log(1.0 + T.exp(x))))
U("selu", lambda c: lambda x: 1.0507009873554805 * (T.max(x, 0.0) + T.min(0.0, 1.6732632423543772 * (T.exp(x) - 1.0))))
U("selu_", lambda c: lambda x: 1.0507009873554805 * (T.max(x, 0.0) + T.min(0.0, 1.6732632423543772 * (T.exp(x) - 1.0))))
U("softplus", lambda c: lambda x: T.if_then_else(c["params"]["beta"] * x > c["params"]["threshold"], x, T.log(1.0 + T.exp(c["params"]["beta"] * x)) / c["params"]["beta"]), params={"beta": 1.0, "threshold": 20.0})
U("softshrink", lambda c: lambda x: T.if_then_else(x > c["params"]["lambd"], x - c["params"]["lambd"], T.if_then_else(x < -c["params"]["lambd"], x + c["params"]["lambd"], 0.0)), params={"lambd": 0.5})
U("threshold", lambda c: lambda x: T.if_then_else(x > c["params"]["threshold"], x, c["params"]["value"]), params={"threshold": 0.0, "value": -2.0})
U("threshold_", lambda c: lambda x: T.if_then_else(x > c["params"]["threshold"], x, c["params"]["value"]), params={"threshold": 0.0, "value": -2.0})

# --- multi-output ---
U("frexp", lambda c: lambda x: (T.if_then_else(x == 0.0, 0.0, T.ldexp(x, -T.if_then_else(x == 0.0, 0, T.cast(T.floor(T.log2(T.abs(x))) + 1.0, "int32")))), T.if_then_else(x == 0.0, 0, T.cast(T.floor(T.log2(T.abs(x))) + 1.0, "int32"))), out_dtypes=("float32", "int32"), multi_output=True, num_outputs=2, aten_overload="Tensor", gens=("normal",))