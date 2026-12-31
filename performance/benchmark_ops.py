#!/usr/bin/env python3
"""Benchmark common TileLang operators on CUDA and record performance/precision data.

Timing uses CUDA graph capture + replay so Python/host launch overhead is excluded
and both the TileLang operator and its PyTorch/ATen reference are measured the same way.
The resulting JSON is consumed by performance/plot_metrics.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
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
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    return graph


def _replay_time_ms(graph, target_seconds=0.25, min_iters=20, max_iters=4000):
    graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(5):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    est = start.elapsed_time(end) / 5.0
    iters = int(max(min_iters, min(max_iters, target_seconds * 1000.0 / max(est, 1e-4))))
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters, iters


def _first_output(value):
    if isinstance(value, (tuple, list)):
        return value[0]
    return value


def _precision(actual, expected):
    # Evaluate errors on CPU so complex abs / norm never hits CUDA jiterator kernels
    # (this host lacks libnvrtc-builtins.so.13.0).
    a = _first_output(actual).detach().cpu()
    e = _first_output(expected).detach().cpu()
    if isinstance(a, tuple):
        a = a[0]
        e = e[0]
    if a.is_complex() or e.is_complex():
        a = a.to(torch.complex128)
        e = e.to(torch.complex128)
    else:
        a = a.to(torch.float64)
        e = e.to(torch.float64)
    diff = a - e
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    enum = float(torch.linalg.vector_norm(e.reshape(-1)).item()) if e.numel() else 0.0
    dnum = float(torch.linalg.vector_norm(diff.reshape(-1)).item()) if diff.numel() else 0.0
    rel_l2 = dnum / enum if enum > 0 else (0.0 if dnum == 0 else float("inf"))
    return max_abs, rel_l2


# ---------------------------------------------------------------------------
# Benchmark workload definitions
# ---------------------------------------------------------------------------

def _elementwise(op, sizes):
    out = []
    for n in sizes:
        if op == "add":
            cfg = {"in_shapes": [[n], [n]], "out_shape": [n]}
            bytes_ = 3 * n * 4
        else:
            cfg = {"in_shapes": [[n]], "out_shape": [n]}
            bytes_ = 2 * n * 4
        out.append({"op": op, "series": "elementwise", "x": n, "x_label": "Elements N",
                    "config": cfg, "bytes": bytes_, "flops": None})
    return out


def _mm_sizes(sizes):
    recs = []
    for s in sizes:
        recs.append({"op": "mm", "series": "mm", "x": s, "x_label": "Matrix size M=N=K",
                     "config": {"m": s, "k": s, "n": s}, "flops": 2 * s ** 3, "bytes": None})
    return recs


def _bmm_batches(batches, m=128, k=128, n=128):
    recs = []
    for b in batches:
        recs.append({"op": "bmm", "series": "bmm", "x": b, "x_label": "Batch size BS",
                     "config": {"b": b, "m": m, "k": k, "n": n},
                     "flops": 2 * b * m * n * k, "bytes": None})
    return recs


def _conv_batches(batches, c=32, h=32, w=32, k=3):
    recs = []
    for n in batches:
        cfg = {
            "input_shape": [n, c, h, w],
            "weight_shape": [c, c, k, k],
            "bias_shape": [c],
            "stride": [1, 1],
            "padding": [1, 1],
            "dilation": [1, 1],
            "groups": 1,
            "out_shape": [n, c, h, w],
        }
        recs.append({"op": "conv2d", "series": "conv2d", "x": n, "x_label": "Batch size BS",
                     "config": cfg, "flops": 2 * n * c * h * w * (c * k * k), "bytes": None})
    return recs


def _layer_norm_batches(batches, seq=128, dim=256):
    recs = []
    for b in batches:
        recs.append({"op": "native_layer_norm", "series": "layer_norm", "x": b, "x_label": "Batch size BS",
                     "config": {"input_shape": [b, seq, dim], "normalized_shape": [dim]},
                     "flops": None, "bytes": (2 * b * seq * dim + 2 * dim) * 4})
    return recs


def _sum_rows(rows, cols=256):
    recs = []
    for r in rows:
        cfg = {"shape": [r, cols], "in_shapes": [[r, cols]], "out_shapes": [[r]],
               "out_dtypes": ["float32"], "dims": [1], "keepdim": False,
               "work": r, "threads": 256}
        recs.append({"op": "sum", "series": "sum", "x": r, "x_label": "Rows (cols=256)",
                     "config": cfg, "flops": None, "bytes": (r * cols + r) * 4})
    return recs


def _fft_sizes(sizes, batch=4):
    recs = []
    for n in sizes:
        # complex64 I/O: 2 * (re+im) float32 values per element in and out = 16 bytes/elem.
        recs.append({"op": "fft_fft", "series": "fft", "x": n, "x_label": "FFT length N (BS=4)",
                     "config": {"in_shape": [batch, n]}, "flops": None, "bytes": 2 * batch * n * 8})
    return recs


def workloads(quick=False):
    elem_sizes = [1 << 20, 4 << 20, 16 << 20, 64 << 20] if not quick else [1 << 20, 16 << 20]
    recs = []
    recs += _elementwise("add", elem_sizes)
    recs += _elementwise("gelu", elem_sizes)
    recs += _elementwise("exp", elem_sizes)
    recs += _mm_sizes([128, 256, 384, 512] if not quick else [128, 256])
    recs += _bmm_batches([1, 2, 4, 8, 16] if not quick else [2, 8])
    recs += _conv_batches([1, 2, 4, 8, 16] if not quick else [2, 8])
    recs += _layer_norm_batches([1, 2, 4, 8, 16] if not quick else [2, 8])
    recs += _sum_rows([4096, 16384, 32768, 65536] if not quick else [4096, 16384])
    recs += _fft_sizes([32, 64, 128, 256] if not quick else [32, 128])
    return recs


# Precision chart selects one representative workload per operator.
PRECISION_PICKS = {
    "add": 1 << 20,
    "gelu": 1 << 20,
    "exp": 1 << 20,
    "mm": 512,
    "bmm": 8,
    "conv2d": 4,
    "native_layer_norm": 4,
    "sum": 16384,
    "fft_fft": 128,
}


def main():
    parser = argparse.ArgumentParser(description="Benchmark common TileLang operators on CUDA")
    parser.add_argument("--quick", action="store_true", help="smaller workload set for smoke tests")
    parser.add_argument("--output", default=str(HERE / "results.json"))
    args = parser.parse_args()

    _quiet_tilelang()
    import tilelang
    import tilelang_ops.ops  # noqa: F401
    from tilelang_ops.common import clone_inputs
    from tilelang_ops.registry import get_case

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for benchmarking")

    device = torch.device("cuda")
    # Use strict FP32 (no TF32) for both sides so performance and precision are comparable.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    props = torch.cuda.get_device_properties(0)
    meta = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_gb": round(props.total_memory / 1e9, 1),
        "compute_capability": f"sm_{props.major}{props.minor}",
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "tilelang": getattr(tilelang, "__version__", "unknown"),
        "python": platform.python_version(),
        "method": "CUDA graph capture + replay (CUDA events, GPU kernel time; host/Python overhead excluded)",
        "tf32": False,
        "tf32_note": "torch.backends.cudnn.allow_tf32=False, torch.backends.cuda.matmul.allow_tf32=False (strict FP32)",
        "iterations": "adaptive, >=20 replays per measurement; warmup before capture",
    }
    print(f"Benchmarking on {meta['gpu']} ({meta['compute_capability']}) | torch {meta['torch']} | tilelang {meta['tilelang']}", flush=True)

    records = []
    for i, spec in enumerate(workloads(quick=args.quick), 1):
        op, cfg_over, flops, bytes_ = spec["op"], spec["config"], spec["flops"], spec["bytes"]
        case = get_case(op)
        cfg = {**case.config, **cfg_over}
        torch.manual_seed(0)
        inputs = case.make_inputs(device, cfg)
        # Correctness / precision check on the same inputs.
        actual = case.impl(inputs, cfg, "cuda")
        expected = case.reference(clone_inputs(inputs), cfg)
        torch.cuda.synchronize()
        max_abs, rel_l2 = _precision(actual, expected)
        a0, e0 = _first_output(actual), _first_output(expected)
        if isinstance(a0, torch.Tensor) and isinstance(e0, torch.Tensor) and a0.shape != e0.shape:
            raise RuntimeError(f"{op} x={spec['x']}: shape mismatch {tuple(a0.shape)} vs {tuple(e0.shape)}")
        # CUDA graph capture (compile happens during the first call / warmup).
        g_tl = _capture(lambda: case.impl(inputs, cfg, "cuda"), warmup=3)
        g_ref = _capture(lambda: case.reference(inputs, cfg), warmup=3)
        tl_ms, tl_iters = _replay_time_ms(g_tl)
        ref_ms, ref_iters = _replay_time_ms(g_ref)
        rec = {
            "op": op,
            "series": spec["series"],
            "x": spec["x"],
            "x_label": spec["x_label"],
            "config": cfg_over,
            "tl_ms": round(tl_ms, 6),
            "torch_ms": round(ref_ms, 6),
            "speedup": round(ref_ms / tl_ms, 4) if tl_ms > 0 else None,
            "flops": flops,
            "bytes": bytes_,
            "tflops_tl": round(flops / (tl_ms * 1e-3) / 1e12, 6) if flops else None,
            "tflops_torch": round(flops / (ref_ms * 1e-3) / 1e12, 6) if flops else None,
            "gbps_tl": round(bytes_ / (tl_ms * 1e-3) / 1e9, 2) if bytes_ else None,
            "gbps_torch": round(bytes_ / (ref_ms * 1e-3) / 1e9, 2) if bytes_ else None,
            "max_abs_err": max_abs,
            "rel_l2_err": rel_l2,
        }
        records.append(rec)
        metric = ""
        if rec["tflops_tl"] is not None:
            metric = f"TL={rec['tflops_tl']:.3f} TFLOPS"
        elif rec["gbps_tl"] is not None:
            metric = f"TL={rec['gbps_tl']:.1f} GB/s"
        print(f"[{i:2d}/{len(workloads(quick=args.quick)):2d}] {op:18s} x={spec['x']:<9} "
              f"tl={tl_ms*1000:8.2f}us  torch={ref_ms*1000:8.2f}us  {metric}", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "precision_picks": PRECISION_PICKS, "records": records, "quick": bool(args.quick)}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(records)} measurements)")


if __name__ == "__main__":
    main()