"""TileLang operator library targeting CUDA and Ascend CANN."""

__version__ = "0.1.0"

from .registry import (  # noqa: F401
    CASES,
    OpCase,
    all_cases,
    build_op_kernel,
    get_case,
    list_names,
    register,
    run_op,
)
from .common import normalize_backend  # noqa: F401

__all__ = [
    "__version__",
    "CASES",
    "OpCase",
    "all_cases",
    "build_op_kernel",
    "get_case",
    "list_names",
    "register",
    "run_op",
    "normalize_backend",
]