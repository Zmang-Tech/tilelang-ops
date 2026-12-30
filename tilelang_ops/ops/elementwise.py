"""Elementwise operator specs (unary / binary / ternary / activations)."""

from __future__ import annotations

import tilelang.language as T

from ..elementwise_core import ElementwiseSpec, _aten, register_elementwise

SPECS = [
    # --- basic unary ---
    ElementwiseSpec("abs", lambda cfg: lambda x: T.abs(x), aten_op="abs"),
    ElementwiseSpec("abs_", lambda cfg: lambda x: T.abs(x), aten_op="abs_", inplace=True),
    ElementwiseSpec("absolute", lambda cfg: lambda x: T.abs(x), aten_op="absolute"),
    ElementwiseSpec("absolute_", lambda cfg: lambda x: T.abs(x), aten_op="absolute_", inplace=True),
    ElementwiseSpec("exp", lambda cfg: lambda x: T.exp(x), aten_op="exp", gens=("bounded",), gen_kwargs=({"lo": -2.0, "hi": 2.0},)),
    ElementwiseSpec("exp2", lambda cfg: lambda x: T.exp2(x), aten_op="exp2", gens=("bounded",), gen_kwargs=({"lo": -2.0, "hi": 2.0},)),
    ElementwiseSpec("relu", lambda cfg: lambda x: T.max(x, 0.0), aten_op="relu"),
    ElementwiseSpec("relu_", lambda cfg: lambda x: T.max(x, 0.0), aten_op="relu_", inplace=True),
    ElementwiseSpec("relu6", lambda cfg: lambda x: T.min(T.max(x, 0.0), 6.0), aten_op="relu6"),
    ElementwiseSpec("neg", lambda cfg: lambda x: -x, aten_op="neg"),
    ElementwiseSpec("neg_", lambda cfg: lambda x: -x, aten_op="neg_", inplace=True),
    ElementwiseSpec("negative", lambda cfg: lambda x: -x, aten_op="negative"),
    ElementwiseSpec("negative_", lambda cfg: lambda x: -x, aten_op="negative_", inplace=True),
    ElementwiseSpec("sin", lambda cfg: lambda x: T.sin(x), aten_op="sin"),
    ElementwiseSpec("cos", lambda cfg: lambda x: T.cos(x), aten_op="cos"),
    ElementwiseSpec("sqrt", lambda cfg: lambda x: T.sqrt(x), aten_op="sqrt", gens=("pos",)),
    ElementwiseSpec("rsqrt", lambda cfg: lambda x: T.rsqrt(x), aten_op="rsqrt", gens=("pos",)),
    ElementwiseSpec("reciprocal", lambda cfg: lambda x: 1.0 / x, aten_op="reciprocal", gens=("bounded",), gen_kwargs=({"lo": 0.2, "hi": 2.0},)),
    ElementwiseSpec("floor", lambda cfg: lambda x: T.floor(x), aten_op="floor"),
    ElementwiseSpec("ceil", lambda cfg: lambda x: T.ceil(x), aten_op="ceil"),
    ElementwiseSpec("trunc", lambda cfg: lambda x: T.trunc(x), aten_op="trunc"),
    ElementwiseSpec("sigmoid", lambda cfg: lambda x: T.sigmoid(x), aten_op="sigmoid"),
    ElementwiseSpec("tanh", lambda cfg: lambda x: T.tanh(x), aten_op="tanh"),
    ElementwiseSpec("logical_not", lambda cfg: lambda x: T.if_then_else(x, False, True), aten_op="logical_not", dtype="bool", gens=("bool",)),
    ElementwiseSpec("bitwise_not", lambda cfg: lambda x: T.bitwise_not(x), aten_op="bitwise_not", dtype="int32", gens=("int",)),
    # --- basic binary ---
    ElementwiseSpec("add", lambda cfg: lambda a, b: a + cfg["params"]["alpha"] * b, arity=2, aten_op="add", aten_overload="Tensor", shapes=((4, 8, 8), (1, 8, 1)), params={"alpha": 1.0}),
    ElementwiseSpec("add_", lambda cfg: lambda a, b: a + cfg["params"]["alpha"] * b, arity=2, aten_op="add_", aten_overload="Tensor", shapes=((4, 8, 8), (1, 8, 1)), params={"alpha": 1.0}, inplace=True),
    ElementwiseSpec("sub", lambda cfg: lambda a, b: a - cfg["params"]["alpha"] * b, arity=2, aten_op="sub", aten_overload="Tensor", shapes=((4, 8, 8), (1, 8, 1)), params={"alpha": 1.0}),
    ElementwiseSpec("mul", lambda cfg: lambda a, b: a * b, arity=2, aten_op="mul", aten_overload="Tensor", shapes=((4, 8, 8), (1, 8, 1))),
    ElementwiseSpec("div", lambda cfg: lambda a, b: a / b, arity=2, aten_op="div", aten_overload="Tensor", shapes=((4, 8, 8), (1, 8, 1)), gens=("normal", "pos"), gen_kwargs=({}, {"lo": 0.2, "hi": 2.0})),
    ElementwiseSpec("maximum", lambda cfg: lambda a, b: T.max(a, b), arity=2, aten_op="maximum", aten_overload="default", shapes=((4, 8, 8), (1, 8, 1))),
    ElementwiseSpec("minimum", lambda cfg: lambda a, b: T.min(a, b), arity=2, aten_op="minimum", aten_overload="default", shapes=((4, 8, 8), (1, 8, 1))),
    ElementwiseSpec("atan2", lambda cfg: lambda a, b: T.atan2(a, b), arity=2, aten_op="atan2", aten_overload="default", shapes=((4, 8, 8), (1, 8, 1))),
    ElementwiseSpec("eq", lambda cfg: lambda a, b: a == b, arity=2, out_dtype="bool", aten_op="eq", aten_overload="Tensor", shapes=((4, 8, 8), (1, 8, 1))),
    ElementwiseSpec("bitwise_and", lambda cfg: lambda a, b: T.bitwise_and(a, b), arity=2, dtype="int32", gen_kwargs=({},), gens=("int", "int"), shapes=((4, 8, 8), (1, 8, 1)), aten_op="bitwise_and", aten_overload="Tensor"),
    ElementwiseSpec("logical_and", lambda cfg: lambda a, b: T.if_then_else(a, b, False), arity=2, dtype="bool", out_dtype="bool", gens=("bool", "bool"), shapes=((4, 8, 8), (1, 8, 1)), aten_op="logical_and", aten_overload="default"),
    # --- params / ternary ---
    ElementwiseSpec("clamp", lambda cfg: lambda x: T.min(T.max(x, cfg["params"]["min"]), cfg["params"]["max"]), aten_op="clamp", aten_overload="default", params={"min": -0.5, "max": 0.5}),
    ElementwiseSpec("where", lambda cfg: lambda c, a, b: T.if_then_else(c, a, b), arity=3, input_names=("condition", "self", "other"), dtypes=("bool", "float32", "float32"), gens=("bool", "normal", "normal"), shapes=((4, 8, 8), (4, 8, 8), (4, 8, 8)), aten_op="where", aten_overload="self"),
    ElementwiseSpec("addcmul", lambda cfg: lambda a, b, c: a + cfg["params"]["value"] * b * c, arity=3, input_names=("self", "tensor1", "tensor2"), shapes=((4, 8, 8), (4, 8, 8), (4, 8, 8)), params={"value": 0.5}, aten_op="addcmul", aten_overload="default"),
    ElementwiseSpec("nan_to_num", lambda cfg: lambda x: T.if_then_else(T.isnan(x), cfg["params"]["nan"], T.if_then_else(T.isinf(x), T.if_then_else(x > 0.0, cfg["params"]["posinf"], cfg["params"]["neginf"]), x)), aten_op="nan_to_num", aten_overload="default", params={"nan": 0.0, "posinf": 3.0, "neginf": -3.0}, gens=("special",)),
]

register_elementwise(SPECS)