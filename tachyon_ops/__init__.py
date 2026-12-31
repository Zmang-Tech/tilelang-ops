"""TachyonOps（超光算子库）— TileLang operator library for NVIDIA CUDA and Huawei Ascend CANN."""

from ._version import __version__
from .naming import (  # noqa: F401
    BRAND_NAME,
    BRAND_NAME_ZH,
    OP_PREFIX,
    OP_PREFIX_SEP,
    PACKAGE_NAME,
    REPO_NAME,
    VERSION,
    base_aten_name,
    is_prefixed_op_name,
    prefix_op_name,
    prefixed_op_name,
    strip_op_prefix,
)
from .registry import (  # noqa: F401
    CASES,
    OpCase,
    all_cases,
    build_op_kernel,
    get_case,
    list_names,
    register,
    resolve_op_name,
    run_op,
)
from .common import normalize_backend  # noqa: F401

__all__ = [
    "__version__",
    "BRAND_NAME",
    "BRAND_NAME_ZH",
    "CASES",
    "OP_PREFIX",
    "OP_PREFIX_SEP",
    "OpCase",
    "PACKAGE_NAME",
    "REPO_NAME",
    "VERSION",
    "all_cases",
    "base_aten_name",
    "build_op_kernel",
    "get_case",
    "is_prefixed_op_name",
    "list_names",
    "normalize_backend",
    "prefix_op_name",
    "prefixed_op_name",
    "register",
    "resolve_op_name",
    "run_op",
    "strip_op_prefix",
]
