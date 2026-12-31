#!/usr/bin/env bash
# Build the TachyonOps (超光算子库) wheel into dist/.
# Usage: ./scripts/build_wheel.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${TILELANG_PYTHON:-/usr/local/anaconda3/envs/trainbase/bin/python}"
if [[ ! -x "$PY" ]]; then PY="$(command -v python3 || command -v python)"; fi
echo "[wheel] python: $PY"
rm -rf "$ROOT/dist" "$ROOT/tachyon_ops.egg-info" "$ROOT/build/lib" "$ROOT"/build/bdist.*
mkdir -p "$ROOT/dist"
"$PY" -m pip wheel --no-deps --no-build-isolation --wheel-dir "$ROOT/dist" "$ROOT"
echo "[wheel] built:"
ls -lh "$ROOT"/dist/*.whl
echo "[wheel] metadata: name/version/requires:"
"$PY" - <<'PY'
import glob, zipfile
for whl in sorted(glob.glob('dist/*.whl')):
    with zipfile.ZipFile(whl) as zf:
        meta = [n for n in zf.namelist() if n.endswith('.dist-info/METADATA')][0]
        for line in zf.read(meta).decode('utf-8').splitlines():
            if line.startswith(('Name:', 'Version:', 'Requires-Dist:', 'Requires-Python:')):
                print(' ', line)
PY
