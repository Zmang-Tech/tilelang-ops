"""Unified verification runner for TachyonOps（超光算子库）.

Usage:
  python -m tachyon_ops.runner --all --backend both --json report.json
  python -m tachyon_ops.runner --ops tachyon_add,tachyon_abs --backend cuda
  python -m tachyon_ops.runner --group reduction --backend cann

Operator names are canonical ``tachyon_<op>`` names; bare ATen base names
(``add``, ``abs``) are accepted as convenience aliases.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

from .common import (
    clone_inputs,
    device_for,
    is_cuda_available,
    is_npu_available,
    lower_prim_func,
    normalize_backend,
    runtime_available,
)
from .registry import CASES, OpCase, compare_values, merge_config, resolve_op_name

REPO_ROOT = Path(__file__).resolve().parents[1]


class OpTimeout(Exception):
    pass


def _alarm_handler(signum, frame):  # pragma: no cover - signal helper
    raise OpTimeout("operator test exceeded timeout")


def _load_all() -> None:
    import tachyon_ops.ops  # noqa: F401


def selected_cases(args) -> list[OpCase]:
    _load_all()
    names = None
    if args.ops:
        names = []
        for chunk in args.ops:
            names.extend(x.strip() for x in chunk.split(",") if x.strip())
    if args.group:
        groups = set()
        for chunk in args.group:
            groups.update(x.strip() for x in chunk.split(",") if x.strip())
        names = [n for n, c in CASES.items() if c.group in groups]
    if names is None:
        names = sorted(CASES)
    else:
        missing = [n for n in names if resolve_op_name(n) is None]
        if missing:
            print(f"[runner] unknown operators: {missing}", file=sys.stderr)
            raise SystemExit(2)
        names = sorted({resolve_op_name(n) for n in names})
    cases = [CASES[n] for n in names]
    if args.exclude:
        ex = set()
        for chunk in args.exclude:
            ex.update(resolve_op_name(x.strip()) or x.strip() for x in chunk.split(",") if x.strip())
        cases = [c for c in cases if c.name not in ex]
    if args.shard:
        idx, total = (int(x) for x in args.shard.split("/"))
        if total <= 0 or idx < 0 or idx >= total:
            raise SystemExit(f"invalid --shard {args.shard}")
        cases = [c for i, c in enumerate(cases) if i % total == idx]
    return cases


def _lower_check(case: OpCase, cfg: dict[str, Any], backend: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        if case.build_kernels is None:
            if case.cann_mode == "host":
                return {"status": "PASS", "mode": "host", "detail": "host/meta semantics (no device kernel required)",
                        "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
            return {"status": "FAIL", "mode": "lower", "detail": "no device kernel and cann_mode != host"}
        prim_funcs = case.build_kernels(cfg, backend)
        if not prim_funcs:
            if case.cann_mode == "host":
                return {"status": "PASS", "mode": "host", "detail": "host/meta semantics (no device kernel required)",
                        "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
            return {"status": "FAIL", "mode": "lower", "detail": "build_kernels returned no kernels"}
        sizes = []
        for i, prim in enumerate(prim_funcs):
            src = lower_prim_func(prim, backend)
            if not src or len(src) < 16:
                return {"status": "FAIL", "mode": "lower", "detail": f"kernel {i} produced empty device source"}
            sizes.append(len(src))
        return {
            "status": "PASS",
            "mode": "lower",
            "detail": f"lowered {len(prim_funcs)} kernel(s) to AscendC source ({sum(sizes)} chars)",
            "device_source_bytes": sum(sizes),
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }
    except Exception as exc:
        return {
            "status": "FAIL",
            "mode": "lower",
            "detail": f"{type(exc).__name__}: {str(exc).splitlines()[-1][:400] if str(exc) else ''}",
            "traceback": traceback.format_exc()[-2000:],
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }


def _numeric_check(case: OpCase, cfg: dict[str, Any], backend: str, seed: int = 0) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        torch.manual_seed(seed)
        device = device_for(backend)
        inputs = case.make_inputs(device, cfg)
        ref_inputs = clone_inputs(inputs)
        expected = case.reference(ref_inputs, cfg)
        actual = case.impl(inputs, cfg, backend)
        if case.compare is not None:
            result = case.compare(actual, expected, cfg)
            if isinstance(result, tuple):
                ok, detail = result
            else:
                ok, detail = bool(result), ""
        else:
            ok, detail = compare_values(actual, expected, case.tol)
        if ok and case.inplace:
            self_name = "self" if "self" in inputs else next((k for k in inputs if isinstance(inputs[k], torch.Tensor)), None)
            if self_name is not None and isinstance(expected, torch.Tensor):
                ok, detail = compare_values(inputs[self_name], expected, case.tol)
        return {
            "status": "PASS" if ok else "FAIL",
            "detail": detail,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }
    except Exception as exc:
        return {
            "status": "FAIL",
            "detail": f"{type(exc).__name__}: {str(exc).splitlines()[-1][:400] if str(exc) else ''}",
            "traceback": traceback.format_exc()[-3000:],
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }


def run_case(case: OpCase, args) -> dict[str, Any]:
    cfg = merge_config(case)
    record: dict[str, Any] = {"name": case.name, "group": case.group, "cann_mode": case.cann_mode}
    backends = [normalize_backend(b) for b in args.backend]
    for backend in backends:
        if backend == "cuda":
            if not is_cuda_available():
                record["cuda"] = {"status": "SKIP", "detail": "CUDA runtime unavailable"}
            else:
                record["cuda"] = _numeric_check(case, cfg, "cuda", args.seed)
        else:
            mode = args.cann_mode
            if mode == "auto":
                mode = "run" if is_npu_available() else "lower"
            if mode == "run":
                if not is_npu_available():
                    record["cann"] = {"status": "SKIP", "detail": "NPU runtime unavailable"}
                else:
                    record["cann"] = _numeric_check(case, cfg, "cann", args.seed)
            else:
                record["cann"] = _lower_check(case, cfg, "cann")
    return record


def _summary(records: list[dict[str, Any]], backends: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {"total": len(records)}
    for backend in backends:
        counts: dict[str, int] = {}
        for rec in records:
            st = rec.get(backend, {}).get("status", "MISSING")
            counts[st] = counts.get(st, 0) + 1
        summary[backend] = counts
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TachyonOps verification runner")
    p.add_argument("--ops", action="append", help="comma separated operator names (canonical tachyon_<op> or bare ATen alias)")
    p.add_argument("--group", action="append", help="comma separated group names")
    p.add_argument("--exclude", action="append", help="comma separated operator names to skip")
    p.add_argument("--backend", action="append", choices=("auto", "cuda", "cann", "both"), help="backend(s) to verify; default both")
    p.add_argument("--cann-mode", choices=("auto", "lower", "run"), default="auto", help="CANN verification mode: lower source or run on NPU")
    p.add_argument("--shard", help="i/n shard selector for parallel runs")
    p.add_argument("--json", dest="json_path", help="write JSON report")
    p.add_argument("--list", action="store_true", help="list selected operators and exit")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout", type=int, default=300, help="per-op timeout seconds (0 disables)")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--keep-going", action="store_true", default=True)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.backend:
        args.backend = ["both"]
    expanded: list[str] = []
    for b in args.backend:
        if b == "both":
            expanded.extend(["cuda", "cann"])
        elif b == "auto":
            expanded.append("cuda" if is_cuda_available() else "cann")
        else:
            expanded.append(b)
    args.backend = list(dict.fromkeys(expanded))

    # Keep TileLang compile chatter out of the verification report.
    try:
        import logging
        import tilelang

        tilelang.set_log_level("ERROR")
        for _name in list(logging.root.manager.loggerDict):
            if str(_name).startswith("tilelang"):
                logging.getLogger(_name).setLevel(logging.ERROR)
    except Exception:
        pass

    cases = selected_cases(args)
    if args.list:
        for case in cases:
            print(f"{case.name}\t{case.group}\t{case.cann_mode}")
        return 0
    if not cases:
        print("[runner] no operators selected", file=sys.stderr)
        return 2

    if args.timeout and args.timeout > 0 and hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _alarm_handler)

    records: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    for i, case in enumerate(cases, 1):
        if args.timeout and args.timeout > 0 and hasattr(signal, "SIGALRM"):
            signal.alarm(args.timeout)
        try:
            rec = run_case(case, args)
        except OpTimeout:
            rec = {"name": case.name, "group": case.group, "cann_mode": case.cann_mode}
            for b in args.backend:
                rec[b] = {"status": "FAIL", "detail": f"timeout after {args.timeout}s"}
        finally:
            if args.timeout and args.timeout > 0 and hasattr(signal, "SIGALRM"):
                signal.alarm(0)
        records.append(rec)
        if not args.quiet:
            parts = []
            for b in args.backend:
                info = rec.get(b, {})
                st = info.get("status", "?")
                detail = info.get("detail", "")
                if len(detail) > 110:
                    detail = detail[:107] + "..."
                parts.append(f"{b}={st}" + (f"({detail})" if st != "PASS" and detail else ""))
            print(f"[{i:3d}/{len(cases)}] {case.name:38s} " + "  ".join(parts), flush=True)

    summary = _summary(records, args.backend)
    summary["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    report = {"backends": args.backend, "summary": summary, "results": records}
    if args.json_path:
        out = Path(args.json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[runner] report: {out}")
    else:
        print(json.dumps(summary, ensure_ascii=False))
    failed = any(
        rec.get(b, {}).get("status") in ("FAIL", "SKIP") for rec in records for b in args.backend
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())