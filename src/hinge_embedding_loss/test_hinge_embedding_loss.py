#!/usr/bin/env python3
"""Generated test entrypoint for operator ``hinge_embedding_loss`` (group: nn)."""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tilelang_ops.runner import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["--ops", 'hinge_embedding_loss', *sys.argv[1:]]))
