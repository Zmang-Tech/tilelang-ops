"""Pure metadata/view indexing operators (host-side, ``cann_mode='host'``).

These ATen operators return a view of ``self`` and perform no device arithmetic,
so they are legitimately implemented with host view/metadata operations.
"""

from __future__ import annotations

from tachyon_ops.elementwise_core import make_random_tensor
from tachyon_ops.registry import OpCase, register

from ._common import aten


def _make_inputs(shape):
    def make_inputs(device, cfg):
        return {"self": make_random_tensor(tuple(cfg["shape"]), "float32", device, "normal")}

    return make_inputs


def _register_view(name, config, reference, impl, notes=""):
    register(
        OpCase(
            name=name,
            group="indexing",
            config=config,
            make_inputs=_make_inputs(config["shape"]),
            reference=reference,
            impl=impl,
            build_kernels=None,
            cann_mode="host",
            notes=notes,
        )
    )


# --- diagonal -------------------------------------------------------------
# Primary overload: aten::diagonal(Tensor(a) self, int offset=0, int dim1=0,
# int dim2=1) -> Tensor(a)  (test: shape [2, 3, 4], offset=-1, dim1=1, dim2=2).
_DIAGONAL_CFG = {"shape": [2, 3, 4], "offset": -1, "dim1": 1, "dim2": 2}


def _diagonal_ref(inputs, cfg):
    return aten("diagonal", None, inputs["self"], int(cfg["offset"]), int(cfg["dim1"]), int(cfg["dim2"]))


def _diagonal_impl(inputs, cfg, backend):
    x = inputs["self"]
    return x.diagonal(int(cfg["offset"]), int(cfg["dim1"]), int(cfg["dim2"]))


_register_view(
    "tachyon_diagonal",
    _DIAGONAL_CFG,
    _diagonal_ref,
    _diagonal_impl,
    notes="host view; test case: shape [2,3,4], offset=-1, dim1=1, dim2=2",
)


# --- select ---------------------------------------------------------------
# The first registered overload in docs/OPS.md is select.Dimname, but Dimname
# requires named tensors which torch 2.11 cannot execute in ATen (NYI in
# TorchScript); select.int is therefore the canonical executable overload.
# Test case: shape [3, 4], dim=1, index=2.
_SELECT_CFG = {"shape": [3, 4], "dim": 1, "index": 2}


def _select_ref(inputs, cfg):
    return aten("select", "int", inputs["self"], int(cfg["dim"]), int(cfg["index"]))


def _select_impl(inputs, cfg, backend):
    return inputs["self"].select(int(cfg["dim"]), int(cfg["index"]))


_register_view(
    "tachyon_select",
    _SELECT_CFG,
    _select_ref,
    _select_impl,
    notes="host view via select.int (select.Dimname is NYI for named tensors); test case: shape [3,4], dim=1, index=2",
)


# --- narrow ---------------------------------------------------------------
# Primary overload: aten::narrow(Tensor(a) self, int dim, SymInt start,
# SymInt length) -> Tensor(a)  (test: shape [3, 4], dim=1, start=1, length=2).
_NARROW_CFG = {"shape": [3, 4], "dim": 1, "start": 1, "length": 2}


def _narrow_ref(inputs, cfg):
    return aten("narrow", None, inputs["self"], int(cfg["dim"]), int(cfg["start"]), int(cfg["length"]))


def _narrow_impl(inputs, cfg, backend):
    return inputs["self"].narrow(int(cfg["dim"]), int(cfg["start"]), int(cfg["length"]))


_register_view(
    "tachyon_narrow",
    _NARROW_CFG,
    _narrow_ref,
    _narrow_impl,
    notes="host view; test case: shape [3,4], dim=1, start=1, length=2",
)


# --- slice ----------------------------------------------------------------
# Primary overload: aten::slice.Tensor(Tensor(a) self, int dim=0,
# SymInt? start=None, SymInt? end=None, SymInt step=1) -> Tensor(a)
# (test: shape [3, 4], dim=1, start=1, end=4, step=2).
_SLICE_CFG = {"shape": [3, 4], "dim": 1, "start": 1, "end": 4, "step": 2}


def _slice_ref(inputs, cfg):
    return aten("slice", "Tensor", inputs["self"], int(cfg["dim"]), int(cfg["start"]), int(cfg["end"]), int(cfg["step"]))


def _slice_impl(inputs, cfg, backend):
    return aten("slice", "Tensor", inputs["self"], int(cfg["dim"]), int(cfg["start"]), int(cfg["end"]), int(cfg["step"]))


_register_view(
    "tachyon_slice",
    _SLICE_CFG,
    _slice_ref,
    _slice_impl,
    notes="host view; test case: shape [3,4], dim=1, start=1, end=4, step=2",
)