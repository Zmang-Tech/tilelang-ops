"""Pure host-side meta operators: views, metadata queries and storage-only ops.

Every operator in this module is genuinely metadata/view work (no numerical device
computation), so they run with cann_mode="host" and build_kernels=None.
Views assert that the result actually aliases the input storage instead of copying.
"""

import torch

from tachyon_ops.common import broadcast_shapes, prod
from tachyon_ops.registry import OpCase, register

from ._common import (
    GROUP,
    aten,
    compare_view,
)

_MEMORY_FORMATS = {
    "channels_last": torch.channels_last,
    "channels_last_3d": torch.channels_last_3d,
    "contiguous_format": torch.contiguous_format,
}


def _arange(device, shape, dtype=torch.float32):
    shape = tuple(int(d) for d in shape)
    return torch.arange(prod(shape), dtype=dtype, device=device).reshape(shape)


def _complex_tensor(device, shape):
    shape = tuple(int(d) for d in shape)
    n = prod(shape)
    re = torch.arange(n, dtype=torch.float32, device=device).reshape(shape) * 0.25 - 1.0
    im = torch.arange(n, dtype=torch.float32, device=device).reshape(shape) * 0.5 - 2.0
    return torch.view_as_complex(torch.stack([re, im], dim=-1))


def _transposed(device, base_shape, dtype=torch.float32):
    base = _arange(device, base_shape, dtype=dtype)
    return base.t()


def _assert_alias(src, out):
    if not isinstance(out, torch.Tensor):
        raise AssertionError(f"expected a Tensor view, got {type(out).__name__}")
    if out.untyped_storage().data_ptr() != src.untyped_storage().data_ptr():
        raise AssertionError("operator returned a copy instead of a storage-aliasing view")
    return out


def _alias_view(t):
    return t.as_strided(t.shape, t.stride(), t.storage_offset())


def _is_non_overlapping_and_dense(t):
    if t.layout != torch.strided:
        return False
    if t.numel() == 0:
        return True
    dims = [(int(t.stride(i)), int(t.size(i))) for i in range(t.dim()) if t.size(i) != 1]
    dims.sort(key=lambda pair: pair[0])
    expected = 1
    for stride, size in dims:
        if stride != expected:
            return False
        expected *= size
    return True


def _strides_like_format(t, memory_format):
    if t.layout != torch.strided:
        return False
    if memory_format == torch.channels_last:
        order = [0, 2, 3, 1]
    elif memory_format == torch.channels_last_3d:
        order = [0, 2, 3, 4, 1]
    else:
        # Matches aten::is_strides_like_format, which reports False for contiguous_format.
        return False
    if t.dim() != len(order):
        return False
    sizes = [int(t.size(d)) for d in order]
    expected = [0] * len(order)
    run = 1
    for i in range(len(order) - 1, -1, -1):
        expected[order[i]] = run
        run *= sizes[i]
    if not _is_non_overlapping_and_dense(t):
        return False
    for d in range(t.dim()):
        if t.size(d) != 1 and int(t.stride(d)) != expected[d]:
            return False
    return True


def _host_op(name, config, make_inputs, reference, impl, *, compare=None, inplace=False, notes=""):
    return register(
        OpCase(
            name=name,
            group=GROUP,
            config=config,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=None,
            compare=compare,
            cann_mode="host",
            inplace=inplace,
            notes=notes,
        )
    )


# ---------------------------------------------------------------------------
# View / layout operators (host metadata; result aliases the input storage).
# ---------------------------------------------------------------------------

def _impl_broadcast_tensors(inputs, cfg, backend):
    tensors = inputs["tensors"]
    shapes = [tuple(int(d) for d in t.shape) for t in tensors]
    out_shape = broadcast_shapes(*shapes)
    results = []
    for t, shape in zip(tensors, shapes):
        ndim = len(out_shape)
        pad = ndim - len(shape)
        padded = (1,) * pad + shape
        view = t.reshape(padded).expand(out_shape)
        results.append(_assert_alias(t, view))
    return results


def _impl_meshgrid(inputs, cfg, backend):
    tensors = inputs["tensors"]
    n = len(tensors)
    out_shape = tuple(int(t.numel()) for t in tensors)
    results = []
    for i, t in enumerate(tensors):
        view_shape = [1] * n
        view_shape[i] = int(t.numel())
        view = t.reshape(view_shape).expand(out_shape)
        results.append(_assert_alias(t, view))
    return results


def _impl_pin_memory(inputs, cfg, backend):
    out = inputs["self"].pin_memory()
    if torch.cuda.is_available() and not out.is_pinned():
        raise AssertionError("pin_memory() did not return a pinned tensor")
    return out


def _impl_set(inputs, cfg, backend):
    self_t = inputs["self"]
    src = inputs["source"]
    self_t.set_(src)
    if self_t.data_ptr() != src.data_ptr():
        raise AssertionError("set_ did not alias the source storage")
    if tuple(self_t.shape) != tuple(src.shape) or tuple(self_t.stride()) != tuple(src.stride()):
        raise AssertionError("set_ did not adopt the source metadata")
    return self_t


def _impl_sym_constrain(inputs):
    size = int(inputs["size"])
    lo = inputs["min"]
    hi = inputs["max"]
    if lo is not None and size < lo:
        raise ValueError(f"size {size} below min {lo}")
    if hi is not None and size > hi:
        raise ValueError(f"size {size} above max {hi}")
    return None


def _register_views():
    # alias: primary aten::alias; transposed input verifies stride/storage aliasing.
    _host_op(
        "tachyon_alias",
        {"base_shape": [3, 4]},
        lambda device, cfg: {"self": _transposed(device, cfg["base_shape"])},
        lambda inputs, cfg: aten("alias", None, inputs["self"]),
        lambda inputs, cfg, backend: _assert_alias(inputs["self"], _alias_view(inputs["self"])),
        compare=compare_view,
        notes="aten::alias primary overload; tested on a transposed (4,3) view with stride (1,4).",
    )
    _host_op(
        "tachyon_as_strided",
        {"in_shape": [3, 4], "size": [2, 3], "stride": [2, 1], "offset": 1},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("as_strided", None, inputs["self"], cfg["size"], cfg["stride"], cfg["offset"]),
        lambda inputs, cfg, backend: _assert_alias(
            inputs["self"],
            inputs["self"].as_strided(cfg["size"], cfg["stride"], cfg["offset"]),
        ),
        compare=compare_view,
        notes="aten::as_strided primary overload; size [2,3], stride [2,1], storage_offset 1.",
    )
    _host_op(
        "tachyon_as_strided_",
        {"in_shape": [3, 4], "size": [2, 3], "stride": [2, 1], "offset": 1},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("as_strided_", None, inputs["self"], cfg["size"], cfg["stride"], cfg["offset"]),
        lambda inputs, cfg, backend: inputs["self"].as_strided_(cfg["size"], cfg["stride"], cfg["offset"]),
        compare=compare_view,
        inplace=True,
        notes="In-place metadata update; runner compares the returned tensor and mutated input.",
    )
    _host_op(
        "tachyon_broadcast_tensors",
        {"shapes": [[3, 1], [1, 4]]},
        lambda device, cfg: {"tensors": [_arange(device, s) for s in cfg["shapes"]]},
        lambda inputs, cfg: aten("broadcast_tensors", None, inputs["tensors"]),
        _impl_broadcast_tensors,
        compare=compare_view,
        notes="aten::broadcast_tensors primary overload; returns expanded views (strides (1,0)/(0,1)).",
    )
    _host_op(
        "tachyon_detach",
        {"base_shape": [3, 4]},
        lambda device, cfg: {"self": _transposed(device, cfg["base_shape"])},
        lambda inputs, cfg: aten("detach", None, inputs["self"]),
        lambda inputs, cfg, backend: _assert_alias(inputs["self"], inputs["self"].detach()),
        compare=compare_view,
    )
    _host_op(
        "tachyon_expand",
        {"in_shape": [3, 1], "size": [3, 4]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("expand", None, inputs["self"], cfg["size"]),
        lambda inputs, cfg, backend: _assert_alias(inputs["self"], inputs["self"].expand(cfg["size"])),
        compare=compare_view,
        notes="aten::expand primary overload; test expands (3,1) to (3,4) (stride (1,0)).",
    )
    _host_op(
        "tachyon_lift",
        {"base_shape": [3, 4]},
        lambda device, cfg: {"self": _transposed(device, cfg["base_shape"])},
        lambda inputs, cfg: aten("lift", None, inputs["self"]),
        lambda inputs, cfg, backend: _assert_alias(inputs["self"], _alias_view(inputs["self"])),
        compare=compare_view,
        notes="aten::lift primary overload; runtime semantics is a storage-aliasing view.",
    )
    _host_op(
        "tachyon_lift_fresh",
        {"base_shape": [3, 4]},
        lambda device, cfg: {"self": _transposed(device, cfg["base_shape"])},
        lambda inputs, cfg: aten("lift_fresh", None, inputs["self"]),
        lambda inputs, cfg, backend: _assert_alias(inputs["self"], _alias_view(inputs["self"])),
        compare=compare_view,
        notes="aten::lift_fresh primary overload; fresh TensorImpl aliasing the same storage.",
    )
    _host_op(
        "tachyon_meshgrid",
        {"shapes": [[3], [2]]},
        lambda device, cfg: {"tensors": [_arange(device, s) for s in cfg["shapes"]]},
        lambda inputs, cfg: aten("meshgrid", None, inputs["tensors"]),
        _impl_meshgrid,
        compare=compare_view,
        notes="aten::meshgrid primary overload (default indexing='ij'); outputs are expanded views.",
    )
    _host_op(
        "tachyon_permute",
        {"in_shape": [2, 3, 4], "dims": [2, 0, 1]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("permute", None, inputs["self"], cfg["dims"]),
        lambda inputs, cfg, backend: _assert_alias(inputs["self"], inputs["self"].permute(cfg["dims"])),
        compare=compare_view,
    )
    _host_op(
        "tachyon_reshape",
        {"in_shape": [2, 3, 4], "shape": [4, 6]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("reshape", None, inputs["self"], cfg["shape"]),
        lambda inputs, cfg, backend: _assert_alias(inputs["self"], inputs["self"].view(cfg["shape"])),
        compare=compare_view,
        notes="Viewable reshape on contiguous input (returns a storage-aliasing view).",
    )
    _host_op(
        "tachyon_squeeze",
        {"in_shape": [2, 1, 3, 1]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("squeeze", None, inputs["self"]),
        lambda inputs, cfg, backend: _assert_alias(inputs["self"], inputs["self"].squeeze()),
        compare=compare_view,
        notes="aten::squeeze primary overload (no dim argument, removes all size-1 dims).",
    )
    _host_op(
        "tachyon_t",
        {"in_shape": [3, 4]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("t", None, inputs["self"]),
        lambda inputs, cfg, backend: _assert_alias(inputs["self"], inputs["self"].t()),
        compare=compare_view,
    )
    _host_op(
        "tachyon_t_",
        {"in_shape": [3, 4]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("t_", None, inputs["self"]),
        lambda inputs, cfg, backend: inputs["self"].t_(),
        compare=compare_view,
        inplace=True,
    )
    _host_op(
        "tachyon_transpose",
        {"in_shape": [2, 3, 4], "dim0": 0, "dim1": 2},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("transpose", "int", inputs["self"], cfg["dim0"], cfg["dim1"]),
        lambda inputs, cfg, backend: _assert_alias(
            inputs["self"], inputs["self"].transpose(cfg["dim0"], cfg["dim1"])
        ),
        compare=compare_view,
        notes="aten::transpose.int primary overload (dims 0 and 2 on a (2,3,4) tensor).",
    )
    _host_op(
        "tachyon_transpose_",
        {"in_shape": [2, 3, 4], "dim0": 0, "dim1": 2},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("transpose_", None, inputs["self"], cfg["dim0"], cfg["dim1"]),
        lambda inputs, cfg, backend: inputs["self"].transpose_(cfg["dim0"], cfg["dim1"]),
        compare=compare_view,
        inplace=True,
    )
    _host_op(
        "tachyon_unsqueeze",
        {"in_shape": [2, 3], "dim": 1},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("unsqueeze", None, inputs["self"], cfg["dim"]),
        lambda inputs, cfg, backend: _assert_alias(inputs["self"], inputs["self"].unsqueeze(cfg["dim"])),
        compare=compare_view,
    )
    _host_op(
        "tachyon_unsqueeze_",
        {"in_shape": [2, 3], "dim": 1},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("unsqueeze_", None, inputs["self"], cfg["dim"]),
        lambda inputs, cfg, backend: inputs["self"].unsqueeze_(cfg["dim"]),
        compare=compare_view,
        inplace=True,
    )
    _host_op(
        "tachyon_view",
        {"in_shape": [2, 3, 4], "shape": [4, 6]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("view", None, inputs["self"], cfg["shape"]),
        lambda inputs, cfg, backend: _assert_alias(inputs["self"], inputs["self"].view(cfg["shape"])),
        compare=compare_view,
    )
    _host_op(
        "tachyon_view_as_complex",
        {"in_shape": [3, 4, 2]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("view_as_complex", None, inputs["self"]),
        lambda inputs, cfg, backend: _assert_alias(inputs["self"], torch.view_as_complex(inputs["self"])),
        compare=compare_view,
        notes="Real (3,4,2) float tensor viewed as complex64 (3,4); shares storage.",
    )
    _host_op(
        "tachyon_view_as_real",
        {"in_shape": [3, 4]},
        lambda device, cfg: {"self": _complex_tensor(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("view_as_real", None, inputs["self"]),
        lambda inputs, cfg, backend: _assert_alias(inputs["self"], torch.view_as_real(inputs["self"])),
        compare=compare_view,
        notes="complex64 (3,4) viewed as real float32 (3,4,2); shares storage.",
    )


def _register_metadata():
    _host_op(
        "tachyon_dense_dim",
        {"in_shape": [2, 3]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("dense_dim", None, inputs["self"]),
        lambda inputs, cfg, backend: inputs["self"].dense_dim(),
    )
    _host_op(
        "tachyon_dim",
        {"in_shape": [2, 3, 4]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("dim", None, inputs["self"]),
        lambda inputs, cfg, backend: inputs["self"].dim(),
    )
    _host_op(
        "tachyon_is_coalesced",
        {},
        lambda device, cfg: {
            "self": torch.sparse_coo_tensor(
                torch.tensor([[0, 1], [1, 0]], device=device),
                torch.tensor([1.0, 2.0], device=device),
                (2, 2),
            ).coalesce()
        },
        lambda inputs, cfg: aten("is_coalesced", None, inputs["self"]),
        lambda inputs, cfg, backend: inputs["self"].is_coalesced(),
        notes="Coalesced sparse COO tensor (2x2) returns True; clone preserves coalesced state.",
    )
    _host_op(
        "tachyon_is_complex",
        {"in_shape": [2, 3]},
        lambda device, cfg: {"self": _complex_tensor(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("is_complex", None, inputs["self"]),
        lambda inputs, cfg, backend: inputs["self"].is_complex(),
    )
    _host_op(
        "tachyon_is_contiguous",
        {"base_shape": [3, 4]},
        lambda device, cfg: {"self": _transposed(device, cfg["base_shape"])},
        lambda inputs, cfg: aten("is_contiguous", None, inputs["self"]),
        lambda inputs, cfg, backend: inputs["self"].is_contiguous(),
        notes="Non-contiguous transposed (4,3) view with stride (1,4) returns False; clone preserves strides.",
    )
    _host_op(
        "tachyon_is_non_overlapping_and_dense",
        {"base_shape": [3, 4]},
        lambda device, cfg: {"self": _transposed(device, cfg["base_shape"])},
        lambda inputs, cfg: aten("is_non_overlapping_and_dense", None, inputs["self"]),
        lambda inputs, cfg, backend: _is_non_overlapping_and_dense(inputs["self"]),
        notes="Transposed (4,3) view is non-overlapping and dense (True); predicate computed from shape/stride.",
    )
    _host_op(
        "tachyon_is_pinned",
        {"in_shape": [2, 3]},
        lambda device, cfg: {"self": _arange("cpu", cfg["in_shape"])},
        lambda inputs, cfg: aten("is_pinned", None, inputs["self"]),
        lambda inputs, cfg, backend: inputs["self"].is_pinned(),
        notes="CPU tensor; clone_inputs() does not preserve pinned state, so the unpinned path is verified.",
    )
    _host_op(
        "tachyon_is_same_size",
        {"self_shape": [3, 4], "other_base_shape": [4, 3]},
        lambda device, cfg: {
            "self": _arange(device, cfg["self_shape"]),
            "other": _transposed(device, cfg["other_base_shape"]),
        },
        lambda inputs, cfg: aten("is_same_size", None, inputs["self"], inputs["other"]),
        lambda inputs, cfg, backend: inputs["self"].is_same_size(inputs["other"]),
        notes="Same logical size (3,4) with different strides returns True.",
    )
    _host_op(
        "tachyon_is_strides_like_format",
        {"in_shape": [2, 3, 4, 5], "memory_format": "channels_last"},
        lambda device, cfg: {
            "self": _arange(device, cfg["in_shape"]).to(memory_format=torch.channels_last)
        },
        lambda inputs, cfg: aten(
            "is_strides_like_format", None, inputs["self"], _MEMORY_FORMATS[cfg["memory_format"]]
        ),
        lambda inputs, cfg, backend: _strides_like_format(
            inputs["self"], _MEMORY_FORMATS[cfg["memory_format"]]
        ),
        notes="channels_last (2,3,4,5) tensor returns True; clone preserves channels_last strides.",
    )
    _host_op(
        "tachyon_item",
        {"value": 3.5},
        lambda device, cfg: {"self": torch.tensor([cfg["value"]], dtype=torch.float32, device=device)},
        lambda inputs, cfg: aten("item", None, inputs["self"]),
        lambda inputs, cfg, backend: inputs["self"].item(),
        notes="Single-element tensor -> Python float (3.5).",
    )
    _host_op(
        "tachyon_name",
        {"in_shape": [2, 3]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: inputs["self"].name,
        lambda inputs, cfg, backend: inputs["self"].name,
        notes=(
            "aten::name has no schema or registered kernel in PyTorch 2.11 "
            "(torch.ops.aten.name resolves to the namespace string); the Python surface "
            "Tensor.name returns None for both strided and named tensors."
        ),
    )
    _host_op(
        "tachyon_numel",
        {"in_shape": [3, 4]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("numel", None, inputs["self"]),
        lambda inputs, cfg, backend: inputs["self"].numel(),
    )
    _host_op(
        "tachyon_pin_memory",
        {"in_shape": [2, 3]},
        lambda device, cfg: {"self": _arange("cpu", cfg["in_shape"])},
        lambda inputs, cfg: aten("pin_memory", None, inputs["self"]),
        _impl_pin_memory,
        compare=compare_view,
        notes="Host pinned-memory copy of a CPU tensor; verified pinned when CUDA is available.",
    )
    _host_op(
        "tachyon_set_",
        {"self_shape": [4, 5], "source_shape": [2, 3]},
        lambda device, cfg: {
            "self": _arange(device, cfg["self_shape"]),
            "source": _arange(device, cfg["source_shape"]) + 10.0,
        },
        lambda inputs, cfg: aten("set_", "source_Tensor", inputs["self"], inputs["source"]),
        _impl_set,
        compare=compare_view,
        inplace=True,
        notes=(
            "Primary overload listed in docs is set_.source_Storage_storage_offset; a device "
            "Storage cannot be cloned by the runner, so the canonical set_.source_Tensor overload "
            "is tested (self aliases the source storage, shape (2,3))."
        ),
    )
    _host_op(
        "tachyon_size",
        {"in_shape": [3, 4], "dim": 1},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("size", "int", inputs["self"], cfg["dim"]),
        lambda inputs, cfg, backend: inputs["self"].size(cfg["dim"]),
        notes="Primary overload size.int(self, dim=1) on shape (3,4) -> 4.",
    )
    _host_op(
        "tachyon_sparse_dim",
        {"in_shape": [2, 3]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("sparse_dim", None, inputs["self"]),
        lambda inputs, cfg, backend: inputs["self"].sparse_dim(),
        notes="Strided tensor -> 0.",
    )
    _host_op(
        "tachyon_storage_offset",
        {"in_shape": [2, 3]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("storage_offset", None, inputs["self"]),
        lambda inputs, cfg, backend: inputs["self"].storage_offset(),
        notes=(
            "clone_inputs() allocates fresh storage (offset 0), so the reference input always "
            "has storage_offset 0; the operator returns the real offset of the provided tensor."
        ),
    )
    _host_op(
        "tachyon_stride",
        {"base_shape": [3, 4], "dim": 0},
        lambda device, cfg: {"self": _transposed(device, cfg["base_shape"])},
        lambda inputs, cfg: aten("stride", "int", inputs["self"], cfg["dim"]),
        lambda inputs, cfg, backend: inputs["self"].stride(cfg["dim"]),
        notes="Primary overload stride.int(self, dim=0) on transposed (4,3) view with stride (1,4) -> 1.",
    )
    _host_op(
        "tachyon_sym_constrain_range",
        {"size": 8, "min": 0, "max": 16},
        lambda device, cfg: {"size": cfg["size"], "min": cfg["min"], "max": cfg["max"]},
        lambda inputs, cfg: aten(
            "sym_constrain_range", None, inputs["size"], min=inputs["min"], max=inputs["max"]
        ),
        lambda inputs, cfg, backend: _impl_sym_constrain(inputs),
        notes="No-op constraint check returning None for size=8 within [0, 16].",
    )
    _host_op(
        "tachyon_sym_constrain_range_for_size",
        {"size": 8, "min": 0, "max": 16},
        lambda device, cfg: {"size": cfg["size"], "min": cfg["min"], "max": cfg["max"]},
        lambda inputs, cfg: aten(
            "sym_constrain_range_for_size", None, inputs["size"], min=inputs["min"], max=inputs["max"]
        ),
        lambda inputs, cfg, backend: _impl_sym_constrain(inputs),
        notes="No-op constraint check returning None for size=8 within [0, 16].",
    )
    _host_op(
        "tachyon_sym_numel",
        {"in_shape": [3, 4]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("sym_numel", None, inputs["self"]),
        lambda inputs, cfg, backend: inputs["self"].numel(),
        notes="SymInt metadata; Python surface has no Tensor.sym_numel, so numel() is used.",
    )
    _host_op(
        "tachyon_sym_size",
        {"in_shape": [3, 4], "dim": 1},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("sym_size", "int", inputs["self"], cfg["dim"]),
        lambda inputs, cfg, backend: inputs["self"].size(cfg["dim"]),
        notes="Primary overload sym_size.int(self, dim=1) -> 4.",
    )
    _host_op(
        "tachyon_sym_storage_offset",
        {"in_shape": [2, 3]},
        lambda device, cfg: {"self": _arange(device, cfg["in_shape"])},
        lambda inputs, cfg: aten("sym_storage_offset", None, inputs["self"]),
        lambda inputs, cfg, backend: inputs["self"].storage_offset(),
        notes="SymInt metadata; clone_inputs() resets storage offset to 0 for the reference.",
    )
    _host_op(
        "tachyon_sym_stride",
        {"base_shape": [3, 4], "dim": 0},
        lambda device, cfg: {"self": _transposed(device, cfg["base_shape"])},
        lambda inputs, cfg: aten("sym_stride", "int", inputs["self"], cfg["dim"]),
        lambda inputs, cfg, backend: inputs["self"].stride(cfg["dim"]),
        notes="Primary overload sym_stride.int(self, dim=0) on transposed (4,3) view -> 1.",
    )


_register_views()
_register_metadata()

__all__ = ["_arange", "_complex_tensor", "_transposed", "_assert_alias", "_alias_view", "_MEMORY_FORMATS"]
