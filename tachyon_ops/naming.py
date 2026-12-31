"""TachyonOps（超光算子库）naming and branding constants.

Every TachyonOps operator is registered under a canonical name with the
``tachyon_`` prefix (for example ``tachyon_add``, ``tachyon_mm``,
``tachyon_native_layer_norm``).  The underlying PyTorch/ATen operator keeps its
original base name (``add``, ``mm``, ``native_layer_norm``) and is only used for
the reference implementation and baseline comparisons.
"""

from __future__ import annotations

from ._version import __version__

BRAND_NAME = "TachyonOps"
BRAND_NAME_ZH = "超光算子库"
PACKAGE_NAME = "tachyon_ops"
REPO_NAME = "tilelang-tachyon-ops"
OP_PREFIX = "tachyon"
OP_PREFIX_SEP = f"{OP_PREFIX}_"
VERSION = __version__
__all__ = [
    "BRAND_NAME",
    "BRAND_NAME_ZH",
    "OP_PREFIX",
    "OP_PREFIX_SEP",
    "PACKAGE_NAME",
    "REPO_NAME",
    "VERSION",
    "__version__",
    "base_aten_name",
    "is_prefixed_op_name",
    "prefix_op_name",
    "prefixed_op_name",
    "strip_op_prefix",
]


def strip_op_prefix(name: str) -> str:
    """Return the ATen/base operator name, removing a single ``tachyon_`` prefix.

    Idempotent: ``strip_op_prefix('add') == 'add'`` and
    ``strip_op_prefix('tachyon_add') == 'add'``.
    """
    text = str(name)
    if text.startswith(OP_PREFIX_SEP):
        return text[len(OP_PREFIX_SEP):]
    return text


def prefix_op_name(name: str) -> str:
    """Return the canonical TachyonOps operator name (``tachyon_<op>``).

    Idempotent: names that already carry the prefix are returned unchanged.
    """
    text = str(name)
    if text.startswith(OP_PREFIX_SEP):
        return text
    return f"{OP_PREFIX_SEP}{text}"


def is_prefixed_op_name(name: str) -> bool:
    """Whether ``name`` already carries the canonical TachyonOps prefix."""
    return str(name).startswith(OP_PREFIX_SEP)


# Convenient aliases used across the codebase and documentation.
base_aten_name = strip_op_prefix
prefixed_op_name = prefix_op_name
