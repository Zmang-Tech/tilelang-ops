#!/usr/bin/env python3
"""Driver for performance/benchmark_all_ops.py (TachyonOps) with fresh-process recovery.

Graph-incompatible operators (dynamic-shape ops such as ``nonzero``) invalidate
the CUDA stream-capture state of the whole process.  This driver resumes the
benchmark in a new process after each such operator, measures the offending
operator with wall-clock timing in a fresh process, and finally prints the
aggregate summary.  Usage: python performance/run_all_ops_regression.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BENCH = HERE / "benchmark_all_ops.py"
OUT = HERE / "all_ops_results.json"


def _run(extra):
    cmd = [sys.executable, str(BENCH), "--output", str(OUT), "--resume"] + extra
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def main():
    if OUT.exists():
        OUT.unlink()
    while True:
        rc = _run([])
        if rc == 0:
            break
        if rc != 3:
            raise SystemExit(f"benchmark_all_ops failed with exit code {rc}")
        data = json.loads(OUT.read_text(encoding="utf-8"))
        pending = [r["op"] for r in data["records"] if r.get("status") == "pending_wall"]
        if not pending:
            raise SystemExit("exit code 3 without a pending operator")
        for op in pending:
            print(f"[driver] wall-only in fresh process: {op}", flush=True)
            _run(["--ops", op, "--wall-only"])
    data = json.loads(OUT.read_text(encoding="utf-8"))
    print(json.dumps(data["summary"], indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()