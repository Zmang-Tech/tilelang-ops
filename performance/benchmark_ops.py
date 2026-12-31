#!/usr/bin/env python3
"""Benchmark tuned/common TachyonOps operators on CUDA and record performance/precision data.

Timing uses CUDA graph capture + replay (CUDA events, GPU kernel time) so Python/host
launch overhead is excluded and both the TileLang operator and its PyTorch/ATen
reference are measured identically.  Measurements are interleaved and repeated in
rounds; the median per side is reported.  The resulting JSON is consumed by
performance/plot_metrics.py.
"""

from __future__ import annotations

import argparse
import json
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

from tachyon_ops.naming import strip_op_prefix  # noqa: E402

warnings.filterwarnings("ignore")


def _quiet_tilelang():
    import logging
    import tilelang
    tilelang.set_log_level("ERROR")
    for name in list(logging.root.manager.loggerDict):
        if str(name).startswith("tilelang"):
            logging.getLogger(name).setLevel(logging.ERROR)


def _capture(fn, warmup=8):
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


def _measure_pair(g_tl, g_ref, iters=30, rounds=7):
    """Interleaved median GPU time (ms) and paired median speed-up.

    Each round measures the two graphs back-to-back (order alternates) so slow
    GPU clock/thermal drift affects both sides equally; the reported speed-up is
    the median of the per-round ratios.
    """
    # Short warmup on both graphs so clocks settle before timing.
    for _ in range(6):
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
        if strip_op_prefix(op) == "add":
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
        recs.append({"op": "tachyon_mm", "series": "mm", "x": s, "x_label": "Matrix size M=N=K",
                     "config": {"m": s, "k": s, "n": s}, "flops": 2 * s ** 3, "bytes": None})
    return recs


def _bmm_batches(batches, m=128, k=128, n=128):
    recs = []
    for b in batches:
        recs.append({"op": "tachyon_bmm", "series": "bmm", "x": b, "x_label": "Batch size BS",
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
        recs.append({"op": "tachyon_conv2d", "series": "conv2d", "x": n, "x_label": "Batch size BS",
                     "config": cfg, "flops": 2 * n * c * h * w * (c * k * k), "bytes": None})
    return recs


def _layer_norm_batches(batches, seq=128, dim=256):
    recs = []
    for b in batches:
        recs.append({"op": "tachyon_native_layer_norm", "series": "layer_norm", "x": b, "x_label": "Batch size BS",
                     "config": {"input_shape": [b, seq, dim], "normalized_shape": [dim]},
                     "flops": None, "bytes": (2 * b * seq * dim + 2 * dim) * 4})
    return recs


def _sum_rows(rows, cols=256):
    recs = []
    for r in rows:
        cfg = {"shape": [r, cols], "in_shapes": [[r, cols]], "out_shapes": [[r]],
               "out_dtypes": ["float32"], "dims": [1], "keepdim": False,
               "work": r, "threads": 256}
        recs.append({"op": "tachyon_sum", "series": "sum", "x": r, "x_label": "Rows (cols=256)",
                     "config": cfg, "flops": None, "bytes": (r * cols + r) * 4})
    return recs


def _fft_sizes(sizes, batches=(4, 32, 128)):
    recs = []
    for batch in batches:
        for n in sizes:
            # complex64 I/O: 2 * (re+im) float32 values per element in and out = 16 bytes/elem.
            recs.append({"op": "tachyon_fft_fft", "series": "fft", "x": n, "x_label": "FFT length N",
                         "batch": batch, "config": {"in_shape": [batch, n]},
                         "flops": None, "bytes": 2 * batch * n * 8})
    return recs


def workloads(quick=False):
    elem_sizes = [1 << 20, 4 << 20, 16 << 20, 64 << 20] if not quick else [1 << 20, 16 << 20]
    recs = []
    recs += _elementwise("tachyon_add", elem_sizes)
    recs += _elementwise("tachyon_gelu", elem_sizes)
    recs += _elementwise("tachyon_exp", elem_sizes)
    recs += _mm_sizes([128, 256, 384, 512, 1024] if not quick else [128, 256, 512])
    recs += _bmm_batches([1, 2, 4, 8, 16] if not quick else [2, 8])
    recs += _conv_batches([1, 2, 4, 8, 16] if not quick else [2, 8])
    recs += _layer_norm_batches([1, 2, 4, 8, 16] if not quick else [2, 8])
    recs += _sum_rows([4096, 16384, 32768, 65536] if not quick else [4096, 16384])
    recs += _fft_sizes([32, 64, 128, 256, 512, 1024] if not quick else [32, 128, 512],
                       batches=(4, 32, 128) if not quick else (4,))
    return recs


# Mark one representative workload per operator for the precision chart.
def _is_precision_pick(spec):
    op = strip_op_prefix(spec["op"])
    x = spec["x"]
    if op in ("add", "gelu", "exp"):
        return x == (1 << 20)
    if op == "mm":
        return x == 512
    if op == "bmm":
        return x == 8
    if op == "conv2d":
        return x == 4
    if op == "native_layer_norm":
        return x == 4
    if op == "sum":
        return x == 16384
    if op == "fft_fft":
        return spec.get("batch") == 32 and x == 256
    return False


def main():
    parser = argparse.ArgumentParser(description="Benchmark tuned/common TachyonOps operators on CUDA")
    parser.add_argument("--quick", action="store_true", help="smaller workload set for smoke tests")
    parser.add_argument("--output", default=str(HERE / "results.json"))
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()

    _quiet_tilelang()
    import tilelang
    import tachyon_ops.ops  # noqa: F401
    from tachyon_ops.common import clone_inputs
    from tachyon_ops.registry import get_case

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for benchmarking")

    device = torch.device("cuda")
    # Strict FP32 (no TF32) on both sides so performance and precision are comparable.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    # Give PyTorch/cuDNN its best algorithm choice too (TileLang kernels are fixed per shape).
    torch.backends.cudnn.benchmark = True
    props = torch.cuda.get_device_properties(0)
    meta = {
        "brand": "TachyonOps",
        "brand_zh": "超光算子库",
        "package": "tachyon_ops",
        "version": getattr(__import__("tachyon_ops"), "__version__", "unknown"),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_gb": round(props.total_memory / 1e9, 1),
        "compute_capability": f"sm_{props.major}{props.minor}",
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "tilelang": getattr(tilelang, "__version__", "unknown"),
        "python": platform.python_version(),
        "method": "CUDA graph capture + replay; interleaved rounds; median GPU kernel time (host/Python overhead excluded)",
        "tf32": False,
        "tf32_note": "torch.backends.cudnn.allow_tf32=False, torch.backends.cuda.matmul.allow_tf32=False (strict FP32); torch.backends.cudnn.benchmark=True for PyTorch cuDNN",
        "iterations": f"{args.rounds} interleaved rounds x {args.iters} replays per measurement; warmup before capture",
    }
    print(f"Benchmarking on {meta['gpu']} ({meta['compute_capability']}) | torch {meta['torch']} | tilelang {meta['tilelang']}", flush=True)
    # Bring the GPU to a steady boost clock before capturing/timing graphs.
    try:
        wa = torch.randn(2048, 2048, device=device)
        wb = torch.randn(2048, 2048, device=device)
        for _ in range(400):
            wa @ wb
        torch.cuda.synchronize()
        del wa, wb
    except Exception:
        pass

    specs = workloads(quick=args.quick)
    records = []
    for i, spec in enumerate(specs, 1):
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
        # Reference should run on fresh inputs each replay so in-place-free ops are stable.
        ref_inputs = clone_inputs(inputs)
        g_tl = _capture(lambda: case.impl(inputs, cfg, "cuda"))
        g_ref = _capture(lambda: case.reference(ref_inputs, cfg))
        tl_ms, ref_ms, speedup = _measure_pair(g_tl, g_ref, iters=args.iters, rounds=args.rounds)
        rec = {
            "op": op,
            "series": spec["series"],
            "x": spec["x"],
            "x_label": spec["x_label"],
            "config": cfg_over,
            "tl_ms": round(tl_ms, 6),
            "torch_ms": round(ref_ms, 6),
            "speedup": round(speedup, 4) if speedup == speedup else None,
            "flops": flops,
            "bytes": bytes_,
            "tflops_tl": round(flops / (tl_ms * 1e-3) / 1e12, 6) if flops else None,
            "tflops_torch": round(flops / (ref_ms * 1e-3) / 1e12, 6) if flops else None,
            "gbps_tl": round(bytes_ / (tl_ms * 1e-3) / 1e9, 2) if bytes_ else None,
            "gbps_torch": round(bytes_ / (ref_ms * 1e-3) / 1e9, 2) if bytes_ else None,
            "max_abs_err": max_abs,
            "rel_l2_err": rel_l2,
            "precision_pick": _is_precision_pick(spec),
        }
        if "batch" in spec:
            rec["batch"] = spec["batch"]
        records.append(rec)
        metric = ""
        if rec["tflops_tl"] is not None:
            metric = f"TL={rec['tflops_tl']:.3f} TFLOPS"
        elif rec["gbps_tl"] is not None:
            metric = f"TL={rec['gbps_tl']:.1f} GB/s"
        tag = f"{op}" + (f"[BS={spec['batch']}]" if "batch" in spec else "")
        print(f"[{i:2d}/{len(specs):2d}] {tag:22s} x={spec['x']:<9} "
              f"tl={tl_ms*1000:8.2f}us  torch={ref_ms*1000:8.2f}us  sp={speedup:5.2f}  {metric}", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "records": records, "quick": bool(args.quick)}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(records)} measurements)")


if __name__ == "__main__":
    main()