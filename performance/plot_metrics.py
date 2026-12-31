#!/usr/bin/env python3
"""Generate the performance atlas (PNGs) for common TileLang operators from results.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent

# ---- Palette / global style -------------------------------------------------
TL = "#2563eb"          # TileLang blue
PT = "#f59e0b"          # PyTorch amber
INK = "#0f172a"
MUTED = "#64748b"
GRID = "#e2e8f0"
OP_COLORS = {"add": "#2563eb", "gelu": "#10b981", "exp": "#8b5cf6"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "grid.alpha": 0.9,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": INK,
    "axes.labelcolor": "#334155",
    "figure.facecolor": "white",
    "axes.facecolor": "#fbfdff",
    "savefig.facecolor": "white",
})


def _load(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, data["records"]


def _series(recs, op):
    rows = sorted([r for r in recs if r["op"] == op], key=lambda r: r["x"])
    return np.array([r["x"] for r in rows]), rows


def _finish(fig, meta, out: Path, note: str = "", bottom: float = 0.20):
    """Reserve bottom space for notes/footer, then save with tight bbox."""
    fig.tight_layout(rect=(0.0, bottom, 1.0, 0.97))
    if note:
        fig.text(0.008, bottom * 0.50, note, fontsize=7.5, color=MUTED, linespacing=1.45, va="center")
    footer = (
        f"Hardware: {meta['gpu']} ({meta['compute_capability']}) · CUDA {meta['cuda_runtime']} · "
        f"PyTorch {meta['torch']} · TileLang {meta['tilelang']} · strict FP32 (no TF32) · "
        "CUDA-graph replay GPU time (host overhead excluded)"
    )
    fig.text(0.008, 0.012, footer, fontsize=7.2, color=MUTED)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _panel_title(ax, tag, title):
    ax.set_title(f"({tag}) {title}", loc="left", pad=9)


def _annotate_pair(ax, x, tl, pt, fmt="{:.2f}", tl_bold=True):
    """Annotate two curves without colliding with each other or with the x-axis.

    Call this after ``set_ylim`` so the placement can use the final axis range.
    Normally the larger value is labelled above the point and the smaller below.
    When the smaller value sits close to the bottom of the axes, its label is
    moved above the point instead, so it can never run into the tick labels.
    """
    ymin, ymax = ax.get_ylim()
    log_axis = ax.get_yscale() == "log"
    for xi, yt, yp in zip(x, tl, pt):
        if yt >= yp:
            top_y, top_c, top_txt = yt, TL, fmt.format(yt)
            bot_y, bot_c, bot_txt = yp, PT, fmt.format(yp)
        else:
            top_y, top_c, top_txt = yp, PT, fmt.format(yp)
            bot_y, bot_c, bot_txt = yt, TL, fmt.format(yt)
        bold_top = top_c == TL and tl_bold
        bold_bot = bot_c == TL and tl_bold
        if log_axis:
            low = bot_y < ymin * 2.0
            gap_frac = np.log(top_y / bot_y) / max(np.log(ymax / ymin), 1e-9)
        else:
            span = max(ymax - ymin, 1e-9)
            low = bot_y < ymin + 0.18 * span
            gap_frac = (top_y - bot_y) / span
        close = gap_frac < 0.075
        if low and close:
            xy_top, xy_bot = (0, 17), (0, 4)
        elif low:
            xy_top, xy_bot = (0, 8), (0, 4)
        else:
            xy_top, xy_bot = (0, 8), (0, -15)
        ax.annotate(top_txt, (xi, top_y), textcoords="offset points", xytext=xy_top, ha="center",
                    fontsize=8.0, color=top_c, fontweight="bold" if bold_top else "normal")
        ax.annotate(bot_txt, (xi, bot_y), textcoords="offset points", xytext=xy_bot, ha="center",
                    fontsize=7.8, color=bot_c, fontweight="bold" if bold_bot else "normal")


# ---------------------------------------------------------------------------
# 1. GEMM (mm): TFLOPS + latency scaling
# ---------------------------------------------------------------------------
def plot_mm(recs, meta, out: Path):
    x, rows = _series(recs, "mm")
    tl_tf = np.array([r["tflops_tl"] for r in rows])
    pt_tf = np.array([r["tflops_torch"] for r in rows])
    tl_ms = np.array([r["tl_ms"] * 1000 for r in rows])
    pt_ms = np.array([r["torch_ms"] * 1000 for r in rows])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    fig.suptitle("GEMM (mm) Performance Scaling — RTX A5000 (FP32)", fontsize=13.5, fontweight="bold", y=0.99)
    _panel_title(ax1, "a", "Compute throughput vs matrix size")
    ax1.plot(x, tl_tf, "-o", color=TL, lw=2.3, ms=7, label="TileLang (ours)", zorder=3)
    ax1.plot(x, pt_tf, "-s", color=PT, lw=2.0, ms=6.5, label="PyTorch (cuBLAS)", zorder=2)
    ax1.set_xticks(x)
    ax1.set_xlabel("Matrix size  M = N = K")
    ax1.set_ylabel("Achieved throughput (TFLOPS)")
    ax1.set_ylim(0, max(pt_tf.max(), tl_tf.max()) * 1.28)
    _annotate_pair(ax1, x, tl_tf, pt_tf)
    ax1.legend(loc="upper left")

    _panel_title(ax2, "b", "Kernel latency vs matrix size")
    ax2.plot(x, tl_ms, "-o", color=TL, lw=2.3, ms=7, label="TileLang (ours)", zorder=3)
    ax2.plot(x, pt_ms, "-s", color=PT, lw=2.0, ms=6.5, label="PyTorch (cuBLAS)", zorder=2)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xlabel("Matrix size  M = N = K")
    ax2.set_ylabel("Latency (µs, log scale)")
    ax2.set_ylim(min(pt_ms.min(), tl_ms.min()) * 0.62, max(pt_ms.max(), tl_ms.max()) * 1.45)
    _annotate_pair(ax2, x, tl_ms, pt_ms, fmt="{:.1f}")
    ax2.legend(loc="upper left")
    _finish(fig, meta, out, bottom=0.21,
            note="TileLang: correctness-first scalar kernel (v001); PyTorch: cuBLAS SGEMM. FLOPs = 2·M·N·K.")


# ---------------------------------------------------------------------------
# 2. Batch-size scaling: bmm + conv2d
# ---------------------------------------------------------------------------
def plot_batch_scaling(recs, meta, out: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    fig.suptitle("Batch-Size (BS) Scaling — bmm and conv2d on RTX A5000 (FP32)", fontsize=13.5, fontweight="bold", y=0.99)
    for ax, op, tag, label, note in (
        (ax1, "bmm", "a", "Batched GEMM (bmm, BS×128×128×128)", "FLOPs = 2·BS·128³"),
        (ax2, "conv2d", "b", "2D Convolution (conv2d, BS×32×32×32, k=3, pad=1)", "FLOPs = 2·BS·Cin·Cout·H·W·k²"),
    ):
        x, rows = _series(recs, op)
        tl_tf = np.array([r["tflops_tl"] for r in rows])
        pt_tf = np.array([r["tflops_torch"] for r in rows])
        ax.plot(x, tl_tf, "-o", color=TL, lw=2.3, ms=7, label="TileLang (ours)", zorder=3)
        ax.plot(x, pt_tf, "-s", color=PT, lw=2.0, ms=6.5, label="PyTorch", zorder=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(v)) for v in x])
        ax.set_xlabel("Batch size (BS)")
        ax.set_ylabel("Achieved throughput (TFLOPS)")
        ax.set_ylim(0, max(pt_tf.max(), tl_tf.max()) * 1.30)
        _annotate_pair(ax, x, tl_tf, pt_tf)
        ax.legend(loc="upper left")
        _panel_title(ax, tag, label)
    _finish(fig, meta, out, bottom=0.22,
            note="FLOPs: bmm 2·BS·128³ · conv2d 2·BS·Cin·Cout·H·W·k² (Cin=Cout=32, H=W=32, k=3).\nTileLang: correctness-first scalar kernels (v001); PyTorch: cuBLAS / cuDNN FP32. Higher TFLOPS = faster.")


# ---------------------------------------------------------------------------
# 3. Elementwise bandwidth & latency
# ---------------------------------------------------------------------------
def plot_elementwise(recs, meta, out: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    fig.suptitle("Elementwise Operators — Memory Bandwidth & Latency (FP32)", fontsize=13.5, fontweight="bold", y=0.99)
    summary_bw, summary_lat = [], []
    for op in ("add", "gelu", "exp"):
        x, rows = _series(recs, op)
        tl_bw = np.array([r["gbps_tl"] for r in rows])
        pt_bw = np.array([r["gbps_torch"] for r in rows])
        tl_ms = np.array([r["tl_ms"] * 1000 for r in rows])
        pt_ms = np.array([r["torch_ms"] * 1000 for r in rows])
        col = OP_COLORS[op]
        ax1.plot(x, tl_bw, "-o", color=col, lw=2.2, ms=6, label=f"{op} · TileLang")
        ax1.plot(x, pt_bw, "--", color=col, lw=1.5, alpha=0.85, label=f"{op} · PyTorch")
        ax2.plot(x, tl_ms, "-o", color=col, lw=2.2, ms=6, label=f"{op} · TileLang")
        ax2.plot(x, pt_ms, "--", color=col, lw=1.5, alpha=0.85, label=f"{op} · PyTorch")
        summary_bw.append(f"{op} {tl_bw[-1]:.0f}")
        summary_lat.append(f"{op} {tl_ms[-1]:.0f}")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([1 << 20, 4 << 20, 16 << 20, 64 << 20])
    ax1.set_xticklabels(["1M", "4M", "16M", "64M"])
    ax1.set_xlabel("Tensor size (elements N)")
    ax1.set_ylabel("Effective memory bandwidth (GB/s)")
    ax1.set_ylim(0, 860)
    ax1.legend(ncol=2, loc="lower right", fontsize=7.8, handlelength=1.8)
    ax1.text(0.02, 0.97,
             "at N=64M:  " + " · ".join(summary_bw) + " GB/s\nbytes/elem: add 12 B · gelu/exp 8 B",
             transform=ax1.transAxes, va="top", fontsize=8.2, color=INK, linespacing=1.5,
             bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#cbd5e1", alpha=0.95))
    _panel_title(ax1, "a", "Achieved bandwidth (higher is better)")

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks([1 << 20, 4 << 20, 16 << 20, 64 << 20])
    ax2.set_xticklabels(["1M", "4M", "16M", "64M"])
    ax2.set_xlabel("Tensor size (elements N)")
    ax2.set_ylabel("Latency (µs, log scale)")
    ax2.legend(ncol=2, loc="upper left", fontsize=7.8, handlelength=1.8)
    ax2.text(0.98, 0.06, "at N=64M:  " + " · ".join(summary_lat) + " µs", transform=ax2.transAxes, ha="right",
             fontsize=8.2, color=INK, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cbd5e1", alpha=0.95))
    _panel_title(ax2, "b", "Kernel latency (lower is better)")
    _finish(fig, meta, out, bottom=0.21,
            note="TileLang elementwise kernels reach ~645 GB/s at N=64M, matching PyTorch elementwise bandwidth on the RTX A5000.")


# ---------------------------------------------------------------------------
# 4. Precision summary
# ---------------------------------------------------------------------------
def plot_precision(data, recs, meta, out: Path):
    picks = data["precision_picks"]
    rows = [r for r in recs if picks.get(r["op"]) == r["x"]]
    rows.sort(key=lambda r: (r["rel_l2_err"], r["max_abs_err"]), reverse=True)
    labels = [r["op"] for r in rows]
    max_abs = np.array([r["max_abs_err"] for r in rows])
    rel_l2 = np.array([r["rel_l2_err"] for r in rows])
    floor = 1e-10
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.9), sharey=True)
    fig.suptitle("Numerical Precision vs PyTorch/ATen Reference — strict FP32", fontsize=13.5, fontweight="bold", y=0.99)
    y = np.arange(len(labels))[::-1]
    c1, c2 = "#2563eb", "#0d9488"
    ax1.barh(y, np.maximum(max_abs, floor), color=c1, alpha=0.85, height=0.62)
    ax2.barh(y, np.maximum(rel_l2, floor), color=c2, alpha=0.85, height=0.62)
    for ax, vals, col, tag, title in (
        (ax1, max_abs, c1, "a", "Max absolute error"),
        (ax2, rel_l2, c2, "b", "Relative L2 error"),
    ):
        ax.set_xscale("log")
        ax.set_xlim(7e-11, 1.2e-2)
        ax.axvline(floor, color="#94a3b8", lw=0.8, ls=":", zorder=0)
        for yi, v in zip(y, vals):
            label = "0 (exact)" if v == 0 else f"{v:.2e}"
            ax.text(max(v, floor) * 1.35, yi, label, va="center", ha="left", fontsize=7.6, color=col,
                    fontweight="bold" if v > 0 else "normal")
        ax.set_xlabel("Error (log scale)")
        ax.set_title(f"({tag}) {title}", loc="left", pad=9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_ylabel("Operator (representative workload)")
    note = ("Exact zeros (add, exp, bmm) are plotted at the 1e-10 floor and labelled 0 (exact); FFT uses a direct DFT.\n"
            "Workloads: add/gelu/exp N=1M · mm 512³ · bmm BS=8×128³ · conv2d BS=4 (32ch, 32²) · layer_norm [4,128,256] · sum [16384,256] · fft [4,128].")
    _finish(fig, meta, out, bottom=0.23, note=note)


# ---------------------------------------------------------------------------
# 5. Other common ops: layer norm / sum / FFT
# ---------------------------------------------------------------------------
def plot_other(recs, meta, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))
    fig.suptitle("Normalization / Reduction / FFT — Scaling on RTX A5000 (FP32)", fontsize=13.5, fontweight="bold", y=0.99)
    # layer norm latency vs BS
    ax = axes[0]
    x, rows = _series(recs, "native_layer_norm")
    tl = np.array([r["tl_ms"] * 1000 for r in rows])
    pt = np.array([r["torch_ms"] * 1000 for r in rows])
    ax.plot(x, tl, "-o", color=TL, lw=2.2, ms=6, label="TileLang")
    ax.plot(x, pt, "-s", color=PT, lw=2.0, ms=6, label="PyTorch")
    ax.set_xscale("log", base=2)
    ax.set_xticks(x); ax.set_xticklabels([str(int(v)) for v in x])
    ax.set_xlabel("Batch size BS  ([BS,128,256], norm=256)")
    ax.set_ylabel("Latency (µs)")
    ax.set_ylim(0, max(tl.max(), pt.max()) * 1.25)
    ax.legend(loc="upper left")
    _annotate_pair(ax, x, tl, pt, fmt="{:.0f}")
    _panel_title(ax, "a", "native_layer_norm latency vs BS")
    # sum bandwidth vs rows
    ax = axes[1]
    x, rows = _series(recs, "sum")
    tl = np.array([r["gbps_tl"] for r in rows])
    pt = np.array([r["gbps_torch"] for r in rows])
    ax.plot(x, tl, "-o", color=TL, lw=2.2, ms=6, label="TileLang")
    ax.plot(x, pt, "-s", color=PT, lw=2.0, ms=6, label="PyTorch")
    ax.set_xscale("log", base=2)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(v)//1024}K" for v in x])
    ax.set_xlabel("Rows (shape [rows, 256], sum dim=1)")
    ax.set_ylabel("Effective bandwidth (GB/s)")
    ax.set_ylim(0, 920)
    ax.legend(loc="center left")
    _annotate_pair(ax, x, tl, pt, fmt="{:.0f}")
    _panel_title(ax, "b", "sum bandwidth vs rows")
    # fft latency vs N
    ax = axes[2]
    x, rows = _series(recs, "fft_fft")
    tl = np.array([r["tl_ms"] * 1000 for r in rows])
    pt = np.array([r["torch_ms"] * 1000 for r in rows])
    ax.plot(x, tl, "-o", color=TL, lw=2.2, ms=6, label="TileLang (direct DFT)")
    ax.plot(x, pt, "-s", color=PT, lw=2.0, ms=6, label="PyTorch (cuFFT)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(x); ax.set_xticklabels([str(int(v)) for v in x])
    ax.set_xlabel("FFT length N (BS=4, complex64)")
    ax.set_ylabel("Latency (µs)")
    ax.set_ylim(0, max(tl.max(), pt.max()) * 1.25)
    ax.legend(loc="upper left")
    _annotate_pair(ax, x, tl, pt, fmt="{:.1f}")
    _panel_title(ax, "c", "fft_fft latency vs N")
    _finish(fig, meta, out, bottom=0.22,
            note="v001 kernels are correctness-first scalar implementations; layer-norm and FFT optimizations (tiling / FFT algorithm) are planned for later versions.")


def main():
    parser = argparse.ArgumentParser(description="Render performance charts from results.json")
    parser.add_argument("--results", default=str(HERE / "results.json"))
    parser.add_argument("--outdir", default=str(HERE))
    args = parser.parse_args()
    results = Path(args.results)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data, recs = _load(results)
    meta = data["meta"]
    outputs = [
        ("mm_tflops_scaling.png", lambda p: plot_mm(recs, meta, p)),
        ("batch_size_scaling.png", lambda p: plot_batch_scaling(recs, meta, p)),
        ("elementwise_bandwidth.png", lambda p: plot_elementwise(recs, meta, p)),
        ("precision_summary.png", lambda p: plot_precision(data, recs, meta, p)),
        ("other_ops_scaling.png", lambda p: plot_other(recs, meta, p)),
    ]
    for filename, fn in outputs:
        path = outdir / filename
        fn(path)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())