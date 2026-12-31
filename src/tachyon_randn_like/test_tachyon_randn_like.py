#!/usr/bin/env python3
"""Generated TachyonOps test entrypoint for operator ``tachyon_randn_like`` (group: random)."""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tachyon_ops.runner import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["--ops", 'tachyon_randn_like', *sys.argv[1:]]))
