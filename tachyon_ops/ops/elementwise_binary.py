"""Elementwise binary operators (broadcast, comparisons, bitwise, logical)."""

from __future__ import annotations

import tilelang.language as T

from .elementwise import B

import torch


def _ref_pow_scalar(inputs, cfg):
    packet = torch.ops.aten.pow_
    return packet.Scalar(inputs["self"], float(cfg["params"]["exponent"]))


PI = 3.14159265358979323846
POS_OTHER = ({"lo": 0.2, "hi": 2.0},)
POS_BOTH = ({"lo": 0.5, "hi": 2.5}, {"lo": 0.5, "hi": 2.5})
SMALL = ({"lo": -2.0, "hi": 2.0},)

def _cast_bool_to_float(cond):
    return T.if_then_else(cond, 1.0, 0.0)

# --- arithmetic ---
B("tachyon_add", lambda c: lambda a, b: a + c["params"]["alpha"] * b, params={"alpha": 0.5})
B("tachyon_add_", lambda c: lambda a, b: a + c["params"]["alpha"] * b, params={"alpha": 0.5})
B("tachyon_sub", lambda c: lambda a, b: a - c["params"]["alpha"] * b, params={"alpha": 0.5})
B("tachyon_sub_", lambda c: lambda a, b: a - c["params"]["alpha"] * b, params={"alpha": 0.5})
B("tachyon_subtract", lambda c: lambda a, b: a - c["params"]["alpha"] * b, params={"alpha": 0.5})
B("tachyon_subtract_", lambda c: lambda a, b: a - c["params"]["alpha"] * b, params={"alpha": 0.5})
B("tachyon_rsub", lambda c: lambda a, b: b - c["params"]["alpha"] * a, params={"alpha": 0.5})
B("tachyon_mul", lambda c: lambda a, b: a * b)
B("tachyon_mul_", lambda c: lambda a, b: a * b)
B("tachyon_multiply", lambda c: lambda a, b: a * b)
B("tachyon_multiply_", lambda c: lambda a, b: a * b)
B("tachyon_div", lambda c: lambda a, b: a / b, gens=("normal", "pos"), gen_kwargs=({}, POS_OTHER[0]))
B("tachyon_div_", lambda c: lambda a, b: a / b, gens=("normal", "pos"), gen_kwargs=({}, POS_OTHER[0]))
B("tachyon_divide", lambda c: lambda a, b: a / b, gens=("normal", "pos"), gen_kwargs=({}, POS_OTHER[0]))
B("tachyon_divide_", lambda c: lambda a, b: a / b, gens=("normal", "pos"), gen_kwargs=({}, POS_OTHER[0]))
B("tachyon_true_divide", lambda c: lambda a, b: a / b, gens=("normal", "pos"), gen_kwargs=({}, POS_OTHER[0]))
B("tachyon_true_divide_", lambda c: lambda a, b: a / b, gens=("normal", "pos"), gen_kwargs=({}, POS_OTHER[0]))
B("tachyon_floor_divide", lambda c: lambda a, b: T.floor(a / b), gens=("normal", "pos"), gen_kwargs=({}, POS_OTHER[0]))
B("tachyon_floor_divide_", lambda c: lambda a, b: T.floor(a / b), gens=("normal", "pos"), gen_kwargs=({}, POS_OTHER[0]))
B("tachyon_remainder", lambda c: lambda a, b: a - T.floor(a / b) * b, gens=("normal", "pos"), gen_kwargs=({}, POS_OTHER[0]))
B("tachyon_remainder_", lambda c: lambda a, b: a - T.floor(a / b) * b, gens=("normal", "pos"), gen_kwargs=({}, POS_OTHER[0]))
B("tachyon_fmod", lambda c: lambda a, b: a - T.trunc(a / b) * b, gens=("normal", "pos"), gen_kwargs=({}, POS_OTHER[0]))
B("tachyon_fmod_", lambda c: lambda a, b: a - T.trunc(a / b) * b, gens=("normal", "pos"), gen_kwargs=({}, POS_OTHER[0]))
B("tachyon_pow", lambda c: lambda a, b: T.pow(a, b), shapes=((4, 8, 8), (1, 8, 1)), gens=("pos", "uniform"), gen_kwargs=({"lo": 0.5, "hi": 2.5}, {"lo": -1.5, "hi": 1.5}), aten_overload="Tensor_Tensor")
B("tachyon_pow_", lambda c: lambda a, b: T.pow(a, c["params"]["exponent"]), shapes=((1024,), (1024,)), gens=("normal", "normal"), params={"exponent": 2.0}, aten_overload="Scalar", reference=_ref_pow_scalar)
B("tachyon_float_power_", lambda c: lambda a, b: T.pow(a, b), dtype="float64", dtypes=("float64", "float64"), out_dtype="float64", shapes=((4, 8, 8), (1, 8, 1)), gens=("pos", "uniform"), gen_kwargs=({"lo": 0.5, "hi": 2.5}, {"lo": -1.5, "hi": 1.5}), aten_overload="Tensor")

# --- min/max family ---
B("tachyon_maximum", lambda c: lambda a, b: T.max(a, b))
B("tachyon_minimum", lambda c: lambda a, b: T.min(a, b))
B("tachyon_fmax", lambda c: lambda a, b: T.if_then_else(T.isnan(a), b, T.if_then_else(T.isnan(b), a, T.max(a, b))))
B("tachyon_fmin", lambda c: lambda a, b: T.if_then_else(T.isnan(a), b, T.if_then_else(T.isnan(b), a, T.min(a, b))))

# --- two-argument math ---
B("tachyon_atan2", lambda c: lambda a, b: T.atan2(a, b))
B("tachyon_atan2_", lambda c: lambda a, b: T.atan2(a, b))
B("tachyon_arctan2", lambda c: lambda a, b: T.atan2(a, b))
B("tachyon_arctan2_", lambda c: lambda a, b: T.atan2(a, b))
B("tachyon_hypot", lambda c: lambda a, b: T.hypot(a, b))
B("tachyon_hypot_", lambda c: lambda a, b: T.hypot(a, b))
B("tachyon_copysign", lambda c: lambda a, b: T.copysign(a, b))
B("tachyon_copysign_", lambda c: lambda a, b: T.copysign(a, b))
B("tachyon_nextafter", lambda c: lambda a, b: T.nextafter(a, b))
B("tachyon_nextafter_", lambda c: lambda a, b: T.nextafter(a, b))
B("tachyon_ldexp", lambda c: lambda a, b: T.ldexp(a, b), dtypes=("float32", "int32"), gens=("normal", "int"), gen_kwargs=({"lo": -2.0, "hi": 2.0}, {"lo": -3, "hi": 4}))
B("tachyon_ldexp_", lambda c: lambda a, b: T.ldexp(a, b), dtypes=("float32", "int32"), gens=("normal", "int"), gen_kwargs=({"lo": -2.0, "hi": 2.0}, {"lo": -3, "hi": 4}))
B("tachyon_logaddexp", lambda c: lambda a, b: T.max(a, b) + T.log(T.exp(a - T.max(a, b)) + T.exp(b - T.max(a, b))), gens=("bounded", "bounded"), gen_kwargs=({"lo": -2.0, "hi": 2.0}, {"lo": -2.0, "hi": 2.0}))
B("tachyon_logaddexp2", lambda c: lambda a, b: T.max(a, b) + T.log2(T.exp2(a - T.max(a, b)) + T.exp2(b - T.max(a, b))), gens=("bounded", "bounded"), gen_kwargs=({"lo": -2.0, "hi": 2.0}, {"lo": -2.0, "hi": 2.0}))
B("tachyon_heaviside", lambda c: lambda a, b: T.if_then_else(a > 0.0, 1.0, T.if_then_else(a < 0.0, 0.0, b)), gens=("normal", "uniform"), gen_kwargs=({}, {"lo": 0.0, "hi": 1.0}))
B("tachyon_heaviside_", lambda c: lambda a, b: T.if_then_else(a > 0.0, 1.0, T.if_then_else(a < 0.0, 0.0, b)), gens=("normal", "uniform"), gen_kwargs=({}, {"lo": 0.0, "hi": 1.0}))
B("tachyon_xlogy", lambda c: lambda a, b: T.if_then_else(a == 0.0, 0.0, a * T.log(b)), gens=("normal", "pos"), gen_kwargs=({}, POS_OTHER[0]))
B("tachyon_xlogy_", lambda c: lambda a, b: T.if_then_else(a == 0.0, 0.0, a * T.log(b)), gens=("normal", "pos"), gen_kwargs=({}, POS_OTHER[0]))

# --- bitwise ---
B("tachyon_bitwise_and", lambda c: lambda a, b: T.bitwise_and(a, b), dtype="int32", out_dtype="int32", gens=("int", "int"))
B("tachyon_bitwise_and_", lambda c: lambda a, b: T.bitwise_and(a, b), dtype="int32", out_dtype="int32", gens=("int", "int"))
B("tachyon_bitwise_or", lambda c: lambda a, b: T.bitwise_or(a, b), dtype="int32", out_dtype="int32", gens=("int", "int"))
B("tachyon_bitwise_or_", lambda c: lambda a, b: T.bitwise_or(a, b), dtype="int32", out_dtype="int32", gens=("int", "int"))
B("tachyon_bitwise_xor", lambda c: lambda a, b: T.bitwise_xor(a, b), dtype="int32", out_dtype="int32", gens=("int", "int"))
B("tachyon_bitwise_xor_", lambda c: lambda a, b: T.bitwise_xor(a, b), dtype="int32", out_dtype="int32", gens=("int", "int"))
B("tachyon_bitwise_left_shift", lambda c: lambda a, b: T.shift_left(a, b), dtype="int32", out_dtype="int32", gens=("int", "int_pos"), gen_kwargs=({"lo": -8, "hi": 9}, {"lo": 0, "hi": 6}))
B("tachyon_bitwise_left_shift_", lambda c: lambda a, b: T.shift_left(a, b), dtype="int32", out_dtype="int32", gens=("int", "int_pos"), gen_kwargs=({"lo": -8, "hi": 9}, {"lo": 0, "hi": 6}))
B("tachyon_bitwise_right_shift", lambda c: lambda a, b: T.shift_right(a, b), dtype="int32", out_dtype="int32", gens=("int", "int_pos"), gen_kwargs=({"lo": -8, "hi": 9}, {"lo": 0, "hi": 6}))
B("tachyon_bitwise_right_shift_", lambda c: lambda a, b: T.shift_right(a, b), dtype="int32", out_dtype="int32", gens=("int", "int_pos"), gen_kwargs=({"lo": -8, "hi": 9}, {"lo": 0, "hi": 6}))

# --- logical ---
B("tachyon_logical_and", lambda c: lambda a, b: T.if_then_else(a, b, False), dtype="bool", out_dtype="bool", gens=("bool", "bool"))
B("tachyon_logical_and_", lambda c: lambda a, b: T.if_then_else(a, b, False), dtype="bool", out_dtype="bool", gens=("bool", "bool"))
B("tachyon_logical_or", lambda c: lambda a, b: T.if_then_else(a, True, b), dtype="bool", out_dtype="bool", gens=("bool", "bool"))
B("tachyon_logical_or_", lambda c: lambda a, b: T.if_then_else(a, True, b), dtype="bool", out_dtype="bool", gens=("bool", "bool"))
B("tachyon_logical_xor", lambda c: lambda a, b: T.if_then_else(a, T.if_then_else(b, False, True), b), dtype="bool", out_dtype="bool", gens=("bool", "bool"))
B("tachyon_logical_xor_", lambda c: lambda a, b: T.if_then_else(a, T.if_then_else(b, False, True), b), dtype="bool", out_dtype="bool", gens=("bool", "bool"))

# --- comparisons (out-of-place bool) ---
B("tachyon_eq", lambda c: lambda a, b: a == b, out_dtype="bool")
B("tachyon_ne", lambda c: lambda a, b: a != b, out_dtype="bool")
B("tachyon_ge", lambda c: lambda a, b: a >= b, out_dtype="bool")
B("tachyon_gt", lambda c: lambda a, b: a > b, out_dtype="bool")
B("tachyon_le", lambda c: lambda a, b: a <= b, out_dtype="bool")
B("tachyon_lt", lambda c: lambda a, b: a < b, out_dtype="bool")
B("tachyon_greater", lambda c: lambda a, b: a > b, out_dtype="bool")
B("tachyon_greater_equal", lambda c: lambda a, b: a >= b, out_dtype="bool")
B("tachyon_less", lambda c: lambda a, b: a < b, out_dtype="bool")
B("tachyon_less_equal", lambda c: lambda a, b: a <= b, out_dtype="bool")
B("tachyon_not_equal", lambda c: lambda a, b: a != b, out_dtype="bool")

# --- in-place comparisons: ATen stores 0/1 in the input dtype ---
B("tachyon_eq_", lambda c: lambda a, b: _cast_bool_to_float(a == b))
B("tachyon_ne_", lambda c: lambda a, b: _cast_bool_to_float(a != b))
B("tachyon_ge_", lambda c: lambda a, b: _cast_bool_to_float(a >= b))
B("tachyon_gt_", lambda c: lambda a, b: _cast_bool_to_float(a > b))
B("tachyon_le_", lambda c: lambda a, b: _cast_bool_to_float(a <= b))
B("tachyon_lt_", lambda c: lambda a, b: _cast_bool_to_float(a < b))
B("tachyon_greater_", lambda c: lambda a, b: _cast_bool_to_float(a > b))
B("tachyon_greater_equal_", lambda c: lambda a, b: _cast_bool_to_float(a >= b))
B("tachyon_less_", lambda c: lambda a, b: _cast_bool_to_float(a < b))
B("tachyon_less_equal_", lambda c: lambda a, b: _cast_bool_to_float(a <= b))
B("tachyon_not_equal_", lambda c: lambda a, b: _cast_bool_to_float(a != b))

# --- prelu ---
B("tachyon_prelu", lambda c: lambda a, b: T.if_then_else(a > 0.0, a, b * a), shapes=((4, 8, 8), (1,)), input_names=("self", "weight"))