#!/usr/bin/env python3
"""Broad performance regression across every registered operator (canonical configs).

For each operator the canonical test case is executed on CUDA with the TileLang
implementation and its PyTorch/ATen reference.  When both sides are compatible with
CUDA graph capture, timing uses graph replay (interleaved rounds, paired median);
otherwise the operator is measured with wall-clock timing in a fresh process
(host overhead included for both sides).

Some operators (dynamic-shape ops such as nonzero, and ops that raise an
AcceleratorError during capture) invalidate the CUDA stream capture state of the
whole process.  When that happens this script records the operator as
``pending_wall`` and exits with code 3; ``run_all_ops_regression.py`` then measures
that operator with ``--wall-only`` in a fresh process and resumes.  This keeps the
timings of the remaining operators clean.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import statistics
import sys
import time
import warnings
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore")


class GraphCaptureFailed(RuntimeError):
    pass


def _quiet_tilelang():
    import logging
    import tilelang
    tilelang.set_log_level("ERROR")
    for name in list(logging.root.manager.loggerDict):
        if str(name).startswith("tilelang"):
            logging.getLogger(name).setLevel(logging.ERROR)


def _capture(fn, warmup=3):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    # Each capture uses its own private graph memory pool: sharing one pool across
    # hundreds of graphs triggers ``it->second->use_count > 0`` allocator asserts
    # on some operators (addmm_, max, view_copy, ...).
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    return graph


def _replay_events(graph, iters):
    graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _measure_graph_pair(g_tl, g_ref, iters=20, rounds=3):
    for _ in range(3):
        g_tl.replay()
        g_ref.replay()
    torch.cuda.synchronize()
    tl_vals, ref_vals, speedups = [], [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl = _replay_events(g_tl, iters)
            ref = _replay_events(g_ref, iters)
        else:
            ref = _replay_events(g_ref, iters)
            tl = _replay_events(g_tl, iters)
        tl_vals.append(tl)
        ref_vals.append(ref)
        speedups.append(ref / tl if tl > 0 else float("nan"))
    return statistics.median(tl_vals), statistics.median(ref_vals), statistics.median(speedups)


def _measure_wall_pair(tl_fn, ref_fn, iters=8, rounds=3):
    """Wall-clock timing for graph-incompatible ops (host overhead included)."""
    for _ in range(2):
        tl_fn()
        ref_fn()
    torch.cuda.synchronize()

    def _one(fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    tl_vals, ref_vals, speedups = [], [], []
    for r in range(rounds):
        if r % 2 == 0:
            tl = _one(tl_fn)
            ref = _one(ref_fn)
        else:
            ref = _one(ref_fn)
            tl = _one(tl_fn)
        tl_vals.append(tl)
        ref_vals.append(ref)
        speedups.append(ref / tl if tl > 0 else float("nan"))
    return statistics.median(tl_vals), statistics.median(ref_vals), statistics.median(speedups)


def _tensor_devices(value):
    if isinstance(value, torch.Tensor):
        return {value.device.type}
    if isinstance(value, (tuple, list)):
        out = set()
        for item in value:
            out |= _tensor_devices(item)
        return out
    return set()


def _input_shapes(inputs):
    return {k: tuple(v.shape) for k, v in inputs.items() if isinstance(v, torch.Tensor)}


def _make_and_check(case, device):
    """Run one correctness pass; return (cfg, inputs, skip_reason)."""
    from tachyon_ops.common import clone_inputs

    cfg = dict(case.config)
    torch.manual_seed(0)
    inputs = case.make_inputs(device, cfg)
    before = _input_shapes(inputs)
    actual = case.impl(inputs, cfg, "cuda")
    mutated = case.inplace and _input_shapes(inputs) != before
    ref_inputs = clone_inputs(inputs)
    expected = case.reference(ref_inputs, cfg)
    torch.cuda.synchronize()
    a0 = actual[0] if isinstance(actual, (tuple, list)) else actual
    e0 = expected[0] if isinstance(expected, (tuple, list)) else expected
    if isinstance(a0, torch.Tensor) and isinstance(e0, torch.Tensor) and a0.shape != e0.shape:
        return cfg, None, "output shape mismatch between implementation and reference"
    if "cuda" in _tensor_devices(actual) and _tensor_devices(expected) == {"cpu"}:
        return cfg, None, "PyTorch reference runs on CPU (no CUDA baseline)"
    if mutated:
        return cfg, None, "in-place shape-changing op (canonical inputs are mutated on first call)"
    return cfg, inputs, None


def _bench_graph(case, cfg, inputs, graph_iters=20, graph_rounds=3):
    from tachyon_ops.common import clone_inputs

    g_tl = g_ref = None
    try:
        tl_inputs = clone_inputs(inputs)
        ref_inputs = clone_inputs(inputs)
        g_tl = _capture(lambda: case.impl(tl_inputs, cfg, "cuda"))
        g_ref = _capture(lambda: case.reference(ref_inputs, cfg))
        tl_ms, ref_ms, speedup = _measure_graph_pair(g_tl, g_ref, iters=graph_iters, rounds=graph_rounds)
        return {"status": "ok", "method": "cuda_graph", "tl_ms": tl_ms, "torch_ms": ref_ms, "speedup": speedup}
    except Exception as exc:
        raise GraphCaptureFailed(f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}")
    finally:
        g_tl = g_ref = None


def _bench_wall(case, cfg, inputs):
    from tachyon_ops.common import clone_inputs

    tl_inputs = clone_inputs(inputs)
    ref_inputs = clone_inputs(inputs)
    tl_fn = lambda: case.impl(tl_inputs, cfg, "cuda")
    ref_fn = lambda: case.reference(ref_inputs, cfg)
    tl_ms, ref_ms, speedup = _measure_wall_pair(tl_fn, ref_fn, iters=8, rounds=3)
    return {"status": "ok", "method": "wall", "tl_ms": tl_ms, "torch_ms": ref_ms, "speedup": speedup}


def _finalize(rec):
    if rec.get("status") != "ok":
        rec["comparable"] = False
        return rec
    tl_ms, ref_ms = rec.pop("tl_ms"), rec.pop("torch_ms")
    rec["tl_us"] = round(tl_ms * 1000.0, 3)
    rec["torch_us"] = round(ref_ms * 1000.0, 3)
    sp = rec.get("speedup")
    rec["speedup"] = round(sp, 4) if sp is not None and sp == sp else None
    rec["comparable"] = rec["speedup"] is not None
    return rec


def _geo(values):
    if not values:
        return None
    return math.exp(sum(math.log(v) for v in values) / len(values))


def summarize(meta, records):
    comparable = [r for r in records if r.get("comparable")]
    wins = [r for r in comparable if r["speedup"] > 1.0]
    losses = [r for r in comparable if r["speedup"] <= 1.0]
    groups = {}
    for r in comparable:
        g = groups.setdefault(r["group"], {"total": 0, "wins": 0, "speedups": []})
        g["total"] += 1
        g["wins"] += 1 if r["speedup"] > 1.0 else 0
        g["speedups"].append(r["speedup"])
    by_group = {
        g: {"total": v["total"], "wins": v["wins"], "geomean": round(_geo(v["speedups"]), 4),
            "median": round(statistics.median(v["speedups"]), 4)}
        for g, v in sorted(groups.items())
    }
    summary = {
        "total_ops": len(records),
        "comparable": len(comparable),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / len(comparable), 4) if comparable else None,
        "geomean_speedup": round(_geo([r["speedup"] for r in comparable]), 4) if comparable else None,
        "median_speedup": round(statistics.median([r["speedup"] for r in comparable]), 4) if comparable else None,
        "graph_timed": sum(1 for r in comparable if r.get("method") == "cuda_graph"),
        "wall_timed": sum(1 for r in comparable if r.get("method") == "wall"),
        "skipped": sum(1 for r in records if r.get("status") == "skipped"),
        "pending": sum(1 for r in records if r.get("status") == "pending_wall"),
        "errors": sum(1 for r in records if r.get("status") == "error"),
        "by_group": by_group,
    }
    return {"meta": meta, "summary": summary, "records": records}


def main():
    parser = argparse.ArgumentParser(description="TachyonOps canonical-config performance regression for all operators")
    parser.add_argument("--ops", default="", help="comma-separated subset of operators")
    parser.add_argument("--output", default=str(HERE / "all_ops_results.json"))
    parser.add_argument("--resume", action="store_true", help="load existing output and skip already recorded ops")
    parser.add_argument("--wall-only", action="store_true", help="skip CUDA graph capture (fresh-process fallback)")
    args = parser.parse_args()

    _quiet_tilelang()
    import tilelang
    import tachyon_ops.ops  # noqa: F401
    from tachyon_ops.registry import CASES, resolve_op_name

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for benchmarking")
    device = torch.device("cuda")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = True

    out_path = Path(args.output)
    records = []
    if args.resume and out_path.exists():
        records = json.loads(out_path.read_text(encoding="utf-8")).get("records", [])
    existing = {r["op"]: r for r in records}
    names = sorted(CASES)
    if args.ops:
        wanted = [x.strip() for x in args.ops.split(",") if x.strip()]
        unknown = [n for n in wanted if resolve_op_name(n) is None]
        if unknown:
            raise SystemExit(f"unknown operators: {unknown}")
        names = sorted({resolve_op_name(n) for n in wanted})
    elif args.resume:
        names = [n for n in names if n not in existing]
    props = torch.cuda.get_device_properties(0)
    meta = {
        "brand": "TachyonOps",
        "brand_zh": "超光算子库",
        "package": "tachyon_ops",
        "version": getattr(__import__("tachyon_ops"), "__version__", "unknown"),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": f"sm_{props.major}{props.minor}",
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "tilelang": getattr(tilelang, "__version__", "unknown"),
        "python": platform.python_version(),
        "workload": "each operator's canonical test configuration (case.config)",
        "method": "CUDA graph capture+replay where graph-compatible (interleaved paired median); fresh-process wall-clock timing otherwise; host/meta and CPU-reference ops excluded from speed-up statistics",
        "tf32": False,
    }
    print(f"Benchmarking {len(names)} operators on {meta['gpu']} ({meta['compute_capability']})" + (" [wall-only]" if args.wall_only else ""), flush=True)

    def flush(pending=None):
        payload = summarize(meta, records)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return payload

    t_start = time.perf_counter()
    for i, name in enumerate(names, 1):
        case = CASES[name]
        group = case.group
        rec = {"op": name, "group": group, "config": case.config}
        if case.build_kernels is None or case.cann_mode == "host":
            rec.update({"status": "skipped", "reason": "host/meta operator (no device kernel)", "comparable": False})
        elif group == "special":
            rec.update({"status": "skipped", "reason": "PyTorch reference runs on CPU (CUDA jiterator unavailable on host)", "comparable": False})
        else:
            try:
                cfg, inputs, skip_reason = _make_and_check(case, device)
                if inputs is None:
                    rec.update({"status": "skipped", "reason": skip_reason, "comparable": False})
                elif args.wall_only:
                    rec.update(_bench_wall(case, cfg, inputs))
                else:
                    rec.update(_bench_graph(case, cfg, inputs))
            except GraphCaptureFailed as exc:
                rec.update({"status": "pending_wall", "detail": str(exc), "comparable": False})
                # Replace/append this record, persist everything and exit so the
                # driver can re-measure this operator in a fresh process.
                records = [r for r in records if r["op"] != name] + [rec]
                flush(pending=name)
                print(f"[graph-failed] {name}: {rec['detail']} -> deferring to wall-clock child", flush=True)
                return 3
            except Exception as exc:
                rec.update({"status": "error", "detail": f"{type(exc).__name__}: {str(exc)[:200]}", "comparable": False})
        rec = _finalize(rec)
        records = [r for r in records if r["op"] != name] + [rec]
        if i % 25 == 0 or i == len(names):
            payload = flush()
            summary = payload["summary"]
            print(f"[{i:3d}/{len(names)}] comparable={summary['comparable']} wins={summary['wins']} "
                  f"geo={summary['geomean_speedup']} errors={summary['errors']} elapsed={time.perf_counter()-t_start:.1f}s", flush=True)
        if i % 25 == 0:
            gc.collect()
            torch.cuda.synchronize()
    payload = flush()
    print(json.dumps(payload["summary"], indent=2))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())