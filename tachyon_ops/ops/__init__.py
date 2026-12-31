"""Auto-discovery for all operator family modules."""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

def _load() -> None:
    pkg_dir = Path(__file__).resolve().parent
    for mod in sorted(pkgutil.iter_modules([str(pkg_dir)]), key=lambda m: m.name):
        if mod.name.startswith("_"):
            continue
        importlib.import_module(f"{__name__}.{mod.name}")

_load()