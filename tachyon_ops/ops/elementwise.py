"""Helper constructors for declarative elementwise operator specs."""

from __future__ import annotations

import torch

from ..elementwise_core import ElementwiseSpec, _aten, register_elementwise
from ..naming import strip_op_prefix

def _pick_overload(name: str, preferred: str | None = None):
    packet = getattr(torch.ops.aten, name, None)
    if packet is None:
        return preferred
    overloads = packet.overloads()
    if preferred and preferred in overloads:
        return preferred
    for cand in ("Tensor", "default", ""):
        if cand in overloads:
            return cand
    return overloads[0] if overloads else None


def _auto_overload(spec: ElementwiseSpec) -> ElementwiseSpec:
    if spec.aten_op and spec.aten_overload is None:
        spec.aten_overload = _pick_overload(spec.aten_op)
    return spec


def _pick_unary_overload(name: str):
    packet = getattr(torch.ops.aten, name, None)
    if packet is None:
        return None
    overloads = packet.overloads()
    if "default" in overloads:
        return "default"
    return overloads[0] if overloads else None


def U(name, formula, *, inplace=None, out_dtype="float32", dtype="float32", dtypes=None,
      shape=(1024,), gens=("normal",), gen_kwargs=(), params=None, reference=None,
      tol=None, multi_output=False, num_outputs=1, out_dtypes=None, aten_overload=None,
      input_names=("self", "other", "other2"), notes=""):
    if inplace is None:
        inplace = name.endswith("_")
    spec = ElementwiseSpec(
        name=name,
        formula=formula,
        arity=1,
        inplace=inplace,
        dtype=dtype,
        dtypes=dtypes,
        out_dtype=out_dtype,
        out_dtypes=out_dtypes,
        shape=tuple(shape),
        gens=tuple(gens),
        gen_kwargs=tuple(gen_kwargs),
        params=dict(params or {}),
        aten_op=strip_op_prefix(name),
        aten_overload=aten_overload,
        reference=reference,
        tol=tol,
        multi_output=multi_output,
        num_outputs=num_outputs,
        input_names=tuple(input_names),
        notes=notes,
    )
    if spec.aten_overload is None:
        spec.aten_overload = _pick_unary_overload(spec.aten_op)
    return register_elementwise([_auto_overload(spec)])


def B(name, formula, *, shapes=((4, 8, 8), (1, 8, 1)), dtype="float32", dtypes=None,
      out_dtype="float32", gens=("normal", "normal"), gen_kwargs=(), params=None,
      reference=None, tol=None, inplace=None, aten_overload=None,
      input_names=("self", "other"), notes=""):
    if inplace is None:
        inplace = name.endswith("_")
    spec = ElementwiseSpec(
        name=name,
        formula=formula,
        arity=2,
        inplace=inplace,
        dtype=dtype,
        dtypes=dtypes,
        out_dtype=out_dtype,
        shapes=tuple(tuple(s) for s in shapes),
        gens=tuple(gens),
        gen_kwargs=tuple(gen_kwargs),
        params=dict(params or {}),
        aten_op=strip_op_prefix(name),
        aten_overload=aten_overload,
        reference=reference,
        tol=tol,
        input_names=tuple(input_names),
        notes=notes,
    )
    return register_elementwise([_auto_overload(spec)])


def T3(name, formula, *, shapes=((4, 8, 8), (1, 8, 1), (1, 8, 1)), dtypes=("float32", "float32", "float32"),
       out_dtype="float32", gens=("normal", "normal", "normal"), gen_kwargs=(), params=None,
       reference=None, tol=None, inplace=None, aten_overload=None,
       input_names=("self", "tensor1", "tensor2"), notes=""):
    if inplace is None:
        inplace = name.endswith("_")
    spec = ElementwiseSpec(
        name=name,
        formula=formula,
        arity=3,
        inplace=inplace,
        dtype=dtypes[0],
        dtypes=tuple(dtypes),
        out_dtype=out_dtype,
        shapes=tuple(tuple(s) for s in shapes),
        gens=tuple(gens),
        gen_kwargs=tuple(gen_kwargs),
        params=dict(params or {}),
        aten_op=strip_op_prefix(name),
        aten_overload=aten_overload,
        reference=reference,
        tol=tol,
        input_names=tuple(input_names),
        notes=notes,
    )
    return register_elementwise([_auto_overload(spec)])


__all__ = ["U", "B", "T3", "_atan", "_pick_overload", "register_elementwise"]