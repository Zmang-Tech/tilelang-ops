#!/usr/bin/env python3
"""Generate the performance atlas (PNGs) for the tuned TileLang operators.

Charts are rendered from ``results.json`` (tuned/common-operator workloads) and
``all_ops_results.json`` (canonical-config regression across every operator).
"""

from __future__ import annotations

import argparse
import json
import math
import textwrap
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
OP_COLORS = {"tachyon_add": "#2563eb", "tachyon_gelu": "#10b981", "tachyon_exp": "#8b5cf6"}
GROUP_ORDER = ["elementwise", "reduction", "matmul", "linalg", "fft", "spatial", "nn", "random", "indexing", "meta", "rnn", "special"]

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


def _series(recs, op, batch=None):
    rows = [r for r in recs if r["op"] == op and (batch is None or r.get("batch") == batch)]
    rows.sort(key=lambda r: r["x"])
    return np.array([r["x"] for r in rows]), rows


def _finish(fig, meta, out: Path, note: str = "", bottom: float = 0.20):
    """Reserve bottom space for notes/footer, then save with tight bbox."""
    fig.tight_layout(rect=(0.0, bottom, 1.0, 0.97))
    if note:
        # Wrap long notes so bbox_inches='tight' does not stretch the figure width.
        width = max(80, int(fig.get_figwidth() * 13.2))
        wrapped = "\n".join(
            "\n".join(textwrap.wrap(part, width=width)) for part in note.split("\n")
        )
        fig.text(0.008, bottom * 0.55, wrapped, fontsize=7.5, color=MUTED, linespacing=1.45, va="center")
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


def _geomean(values):
    vals = [v for v in values if v and v > 0]
    if not vals:
        return float("nan")
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def _speedup_panel(ax, x, rows, labels, colors, title, tag, xlabel, xticks, xticklabels, logx=True):
    """Bar/step panel of PyTorch/TileLang speed-up with a 1.0 parity line."""
    pos = np.arange(len(x))
    width = 0.36 / max(1, len(rows)) * 1.6
    max_sp = 1.0
    for k, (rlist, lab, col) in enumerate(zip(rows, labels, colors)):
        sp = np.array([r.get("speedup") or (r["torch_ms"] / r["tl_ms"]) for r in rlist])
        max_sp = max(max_sp, float(sp.max()))
        off = (k - (len(rows) - 1) / 2) * width
        ax.bar(pos + off, sp, width=width, color=col, alpha=0.88, label=lab, zorder=3)
        for p, v in zip(pos + off, sp):
            ax.text(p, v + 0.05, f"{v:.2f}×", ha="center", va="bottom", fontsize=7.4, color=col)
    ax.axhline(1.0, color="#64748b", lw=1.0, ls="--", zorder=2)
    ax.set_xticks(pos)
    ax.set_xticklabels(xticklabels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Speed-up (PyTorch / TileLang)")
    ax.set_ylim(0, max_sp * 1.38)
    ax.legend(loc="upper right", ncol=1)
    _panel_title(ax, tag, title)


# ---------------------------------------------------------------------------
# 1. GEMM (mm): throughput + latency + speed-up
# ---------------------------------------------------------------------------
def plot_mm(recs, meta, out: Path):
    x, rows = _series(recs, "tachyon_mm")
    tl_tf = np.array([r["tflops_tl"] for r in rows])
    pt_tf = np.array([r["tflops_torch"] for r in rows])
    tl_us = np.array([r["tl_ms"] * 1000 for r in rows])
    pt_us = np.array([r["torch_ms"] * 1000 for r in rows])
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.5), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    fig.suptitle("TachyonOps — GEMM (tachyon_mm) Performance on RTX A5000 (strict FP32)", fontsize=13.5, fontweight="bold", y=0.99)
    _panel_title(ax1, "a", "Compute throughput vs matrix size")
    ax1.plot(x, tl_tf, "-o", color=TL, lw=2.3, ms=7, label="TileLang (tiled SIMT)", zorder=3)
    ax1.plot(x, pt_tf, "-s", color=PT, lw=2.0, ms=6.5, label="PyTorch (cuBLAS)", zorder=2)
    ax1.set_xticks(x)
    ax1.set_xlabel("Matrix size  M = N = K")
    ax1.set_ylabel("Achieved throughput (TFLOPS)")
    ax1.set_ylim(0, max(pt_tf.max(), tl_tf.max()) * 1.22)
    ax1.legend(loc="upper left")

    _panel_title(ax2, "b", "Kernel latency vs matrix size")
    ax2.plot(x, tl_us, "-o", color=TL, lw=2.3, ms=7, label="TileLang", zorder=3)
    ax2.plot(x, pt_us, "-s", color=PT, lw=2.0, ms=6.5, label="PyTorch (cuBLAS)", zorder=2)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xlabel("Matrix size  M = N = K")
    ax2.set_ylabel("Latency (µs, log scale)")
    ax2.set_ylim(min(pt_us.min(), tl_us.min()) * 0.62, max(pt_us.max(), tl_us.max()) * 1.45)
    ax2.legend(loc="upper left")

    _speedup_panel(ax3, x, [rows], ["tachyon_mm speed-up"], [TL], "PyTorch-to-TileLang speed-up", "c",
                   "Matrix size  M = N = K", x, [str(int(v)) for v in x])
    _finish(fig, meta, out, bottom=0.23,
            note="TachyonOps tachyon_mm: shared-memory tiling + register accumulation (TM×TN) + T.Pipelined T.copy, strict FP32; PyTorch: cuBLAS SGEMM with TF32 disabled. TileLang stays ahead at every size (1.00–1.21×) and reaches 14.17 TFLOPS at 1024³ vs 13.12 for cuBLAS. FLOPs = 2·M·N·K; values above 1.0 mean TileLang is faster.")


# ---------------------------------------------------------------------------
# 2. Batch-size scaling: bmm + conv2d
# ---------------------------------------------------------------------------
def plot_batch_scaling(recs, meta, out: Path):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.5), gridspec_kw={"width_ratios": [1.0, 1.0, 1.0]})
    fig.suptitle("TachyonOps — Batch-Size (BS) Scaling: tachyon_bmm and tachyon_conv2d on RTX A5000 (strict FP32)", fontsize=13.5, fontweight="bold", y=0.99)
    panels = [
        (ax1, "tachyon_bmm", "a", "tachyon_bmm (BS×128³)", "FLOPs = 2·BS·128³"),
        (ax2, "tachyon_conv2d", "b", "tachyon_conv2d (BS×32², 32ch, k=3, pad=1)", "FLOPs = 2·BS·Cin·Cout·H·W·k²"),
    ]
    series_rows = {}
    for ax, op, tag, label, flops_note in panels:
        x, rows = _series(recs, op)
        series_rows[op] = (x, rows)
        tl_tf = np.array([r["tflops_tl"] for r in rows])
        pt_tf = np.array([r["tflops_torch"] for r in rows])
        ax.plot(x, tl_tf, "-o", color=TL, lw=2.3, ms=7, label="TileLang (tuned)", zorder=3)
        ax.plot(x, pt_tf, "-s", color=PT, lw=2.0, ms=6.5, label="PyTorch", zorder=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(v)) for v in x])
        ax.set_xlabel("Batch size (BS)")
        ax.set_ylabel("Achieved throughput (TFLOPS)")
        ax.set_ylim(0, max(pt_tf.max(), tl_tf.max()) * 1.25)
        ax.legend(loc="upper left")
        _panel_title(ax, tag, label)
    xb, rb = series_rows["tachyon_bmm"]
    xc, rc = series_rows["tachyon_conv2d"]
    # speed-up on shared x positions (both use the same BS grid)
    xs = sorted(set(int(v) for v in xb) | set(int(v) for v in xc))
    rb_map = {int(r["x"]): r for r in rb}
    rc_map = {int(r["x"]): r for r in rc}
    pos = np.arange(len(xs))
    w = 0.36
    for k, (rmap, lab, col) in enumerate([(rb_map, "tachyon_bmm", TL), (rc_map, "tachyon_conv2d", "#0d9488")]):
        vals = [(rmap[v].get("speedup") or rmap[v]["torch_ms"] / rmap[v]["tl_ms"]) if v in rmap else 0 for v in xs]
        off = (k - 0.5) * w
        ax3.bar(pos + off, vals, width=w, color=col, alpha=0.88, label=lab, zorder=3)
        for p, v in zip(pos + off, vals):
            if v > 0:
                ax3.text(p, v + 0.06, f"{v:.2f}×", ha="center", va="bottom", fontsize=7.4, color=col)
    ax3.axhline(1.0, color="#64748b", lw=1.0, ls="--", zorder=2)
    ax3.set_xticks(pos)
    ax3.set_xticklabels([str(v) for v in xs])
    ax3.set_xlabel("Batch size (BS)")
    ax3.set_ylabel("Speed-up (PyTorch / TileLang)")
    top_sp = max([1.0] + [(rmap[v].get("speedup") or rmap[v]["torch_ms"] / rmap[v]["tl_ms"]) for rmap in (rb_map, rc_map) for v in xs if v in rmap])
    ax3.set_ylim(0, top_sp * 1.36)
    ax3.legend(loc="upper right")
    _panel_title(ax3, "c", "Speed-up vs PyTorch")
    _finish(fig, meta, out, bottom=0.24,
            note="tachyon_bmm: pipelined 32×32 tiled kernel (1.18–4.16× faster across BS); tachyon_conv2d: shared-halo implicit GEMM (BN=16/32, register accumulation) wins at BS≤4 (1.18–1.44×) and trails cuDNN at BS=8/16 (~0.84–0.87×, cuDNN remains ahead). Higher = faster.")


# ---------------------------------------------------------------------------
# 3. Elementwise bandwidth & latency
# ---------------------------------------------------------------------------
def plot_elementwise(recs, meta, out: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    fig.suptitle("TachyonOps — Elementwise (tachyon_add / tachyon_gelu / tachyon_exp) Memory Bandwidth & Latency (strict FP32)", fontsize=13.5, fontweight="bold", y=0.99)
    summary_bw, summary_lat = [], []
    for op in ("tachyon_add", "tachyon_gelu", "tachyon_exp"):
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
        n_last = int(x[-1])
        summary_bw.append(f"{op} {tl_bw[-1]:.0f}")
        summary_lat.append(f"{op} {tl_ms[-1]:.0f}")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([1 << 20, 4 << 20, 16 << 20, 64 << 20])
    ax1.set_xticklabels(["1M", "4M", "16M", "64M"])
    ax1.set_xlabel("Tensor size (elements N)")
    ax1.set_ylabel("Effective memory bandwidth (GB/s)")
    ax1.set_ylim(0, 920)
    ax1.legend(ncol=2, loc="lower right", fontsize=7.8, handlelength=1.8)
    n_tag = f"{n_last // (1 << 20)}M" if n_last >= (1 << 20) else str(n_last)
    ax1.text(0.02, 0.97,
             f"at N={n_tag}:  " + " · ".join(summary_bw) + " GB/s\nbytes/elem: add 12 B · gelu/exp 8 B",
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
    ax2.text(0.98, 0.06, f"at N={n_tag}:  " + " · ".join(summary_lat) + " µs", transform=ax2.transAxes, ha="right",
             fontsize=8.2, color=INK, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cbd5e1", alpha=0.95))
    _panel_title(ax2, "b", "Kernel latency (lower is better)")
    _finish(fig, meta, out, bottom=0.28,
            note="Vectorised 128-bit loads/stores with block-local 8 elements/thread and grid-stride tails for contiguous homogeneous 32/64-bit operands (broadcast, mixed-dtype and half operands fall back to the scalar kernel, which is shared by all 251 elementwise ops). At N=64M both implementations are HBM-bandwidth bound (~628–637 GB/s; ~630–690 GB/s across sizes) and match within ~1–4% (0.94–1.04×; the 16M add point at 0.94× is run-to-run clock noise). At N=1M the vectorised path is ~1.2–1.3× faster than the old scalar kernel (gelu/exp/relu).")


# ---------------------------------------------------------------------------
# 4. Precision summary
# ---------------------------------------------------------------------------
def plot_precision(recs, meta, out: Path):
    rows = [r for r in recs if r.get("precision_pick")]
    rows.sort(key=lambda r: (r["rel_l2_err"], r["max_abs_err"]), reverse=True)
    labels, workloads = [], []
    workload_note = {
        "tachyon_add": "N=1M", "tachyon_gelu": "N=1M", "tachyon_exp": "N=1M", "tachyon_mm": "512³", "tachyon_bmm": "BS=8×128³",
        "tachyon_conv2d": "BS=4, 32ch, 32², k=3", "tachyon_native_layer_norm": "[4,128,256], norm=256",
        "tachyon_sum": "[16384,256], dim=1",
    }
    for r in rows:
        if r["op"] == "tachyon_fft_fft":
            labels.append(f"tachyon_fft_fft (BS={r.get('batch')},N={r['x']})")
            workloads.append(f"BS={r.get('batch')}, N={r['x']}, complex64")
        else:
            labels.append(r["op"])
            workloads.append(workload_note.get(r["op"], f"x={r['x']}"))
    max_abs = np.array([r["max_abs_err"] for r in rows])
    rel_l2 = np.array([r["rel_l2_err"] for r in rows])
    floor = 1e-10
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.9), sharey=True)
    fig.suptitle("TachyonOps — Numerical Precision vs PyTorch/ATen Reference (strict FP32)", fontsize=13.5, fontweight="bold", y=0.99)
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
    note = ("Exact zeros (tachyon_add, tachyon_exp, tachyon_bmm) are plotted at the 1e-10 floor and labelled 0 (exact).\n"
            "Workloads: tachyon_add/gelu/exp N=1M · tachyon_mm 512³ · tachyon_bmm BS=8×128³ · tachyon_conv2d BS=4 (32ch, 32²) · tachyon_native_layer_norm [4,128,256] · tachyon_sum [16384,256] · tachyon_fft_fft [BS=32, N=256].")
    _finish(fig, meta, out, bottom=0.23, note=note)


# ---------------------------------------------------------------------------
# 5. Normalization + reduction scaling
# ---------------------------------------------------------------------------
def plot_norm_reduce(recs, meta, out: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    fig.suptitle("TachyonOps — Normalization & Reduction (tachyon_native_layer_norm / tachyon_sum) on RTX A5000 (strict FP32)", fontsize=13.5, fontweight="bold", y=0.99)
    # layer norm latency vs BS
    x, rows = _series(recs, "tachyon_native_layer_norm")
    tl = np.array([r["tl_ms"] * 1000 for r in rows])
    pt = np.array([r["torch_ms"] * 1000 for r in rows])
    ax1.plot(x, tl, "-o", color=TL, lw=2.2, ms=6.5, label="TileLang (warp/row fused)")
    ax1.plot(x, pt, "-s", color=PT, lw=2.0, ms=6, label="PyTorch")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(int(v)) for v in x])
    ax1.set_xlabel("Batch size BS  ([BS,128,256], norm=256)")
    ax1.set_ylabel("Latency (µs)")
    ax1.set_ylim(0, max(tl.max(), pt.max()) * 1.48)
    ax1.legend(loc="upper left")
    sp_ln = np.array([r.get("speedup") or (r["torch_ms"] / r["tl_ms"]) for r in rows])
    for xi, vt, vp in zip(x, tl, pt):
        ax1.annotate(f"{vt:.1f}", (xi, vt), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.8, color=TL, fontweight="bold")
        ax1.annotate(f"{vp:.1f}", (xi, vp), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=7.6, color=PT)
    ax1.text(0.98, 0.05, f"TileLang {sp_ln.min():.2f}–{sp_ln.max():.2f}× faster than PyTorch", transform=ax1.transAxes, ha="right", va="bottom",
             fontsize=8.2, color=INK, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cbd5e1", alpha=0.95))
    _panel_title(ax1, "a", "tachyon_native_layer_norm latency vs BS")
    # sum bandwidth vs rows
    x, rows = _series(recs, "tachyon_sum")
    tl = np.array([r["gbps_tl"] for r in rows])
    pt = np.array([r["gbps_torch"] for r in rows])
    ax2.plot(x, tl, "-o", color=TL, lw=2.2, ms=6.5, label="TileLang (warp/row)")
    ax2.plot(x, pt, "-s", color=PT, lw=2.0, ms=6, label="PyTorch")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{int(v)//1024}K" for v in x])
    ax2.set_xlabel("Rows (shape [rows, 256], sum dim=1)")
    ax2.set_ylabel("Effective bandwidth (GB/s)")
    ymax_sum = max(tl.max(), pt.max()) * 1.32
    ax2.set_ylim(0, ymax_sum)
    ax2.legend(loc="upper right")
    for xi, vt, vp in zip(x, tl, pt):
        if vt >= vp:
            top, bot = vt, vp
            top_col, bot_col = TL, PT
        else:
            top, bot = vp, vt
            top_col, bot_col = PT, TL
        ax2.annotate(f"{top:.0f}", (xi, top), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.8, color=top_col, fontweight="bold" if top_col == TL else "normal")
        low = bot < ymax_sum * 0.2
        ax2.annotate(f"{bot:.0f}", (xi, bot), textcoords="offset points", xytext=(0, 4 if low else -15), ha="center", fontsize=7.6, color=bot_col, fontweight="bold" if bot_col == TL else "normal")
    _panel_title(ax2, "b", "tachyon_sum bandwidth vs rows")
    _finish(fig, meta, out, bottom=0.27,
            note="Both kernels assign one warp per row with vectorised loads and warp-shuffle reduction; tachyon_native_layer_norm fuses statistics and normalisation into a single kernel. TileLang beats PyTorch on all layer_norm BS (1.60–2.32×) and on all sum shapes (1.01–1.50×). At 4096 rows the ~4.2 MB working set fits in L2 (1198 GB/s); larger rows are HBM-bound at ~658–694 GB/s.")


# ---------------------------------------------------------------------------
# 6. FFT scaling
# ---------------------------------------------------------------------------
def plot_fft(recs, meta, out: Path):
    batches = sorted({r.get("batch", 0) for r in recs if r["op"] == "tachyon_fft_fft"})
    n = len(batches)
    fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 4.4), squeeze=False)
    axes = axes[0]
    fig.suptitle("TachyonOps — FFT (tachyon_fft_fft, complex64) vs cuFFT on RTX A5000", fontsize=13.5, fontweight="bold", y=0.99)
    for k, (ax, batch) in enumerate(zip(axes, batches)):
        x, rows = _series(recs, "tachyon_fft_fft", batch=batch)
        tl = np.array([r["tl_ms"] * 1000 for r in rows])
        pt = np.array([r["torch_ms"] * 1000 for r in rows])
        sp = np.array([r.get("speedup") or (r["torch_ms"] / r["tl_ms"]) for r in rows])
        ax.plot(x, tl, "-o", color=TL, lw=2.2, ms=6, label="TileLang (radix-2/4)")
        ax.plot(x, pt, "-s", color=PT, lw=2.0, ms=6, label="PyTorch (cuFFT)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(v)) for v in x])
        ax.set_xlabel("FFT length N (BS=%d, complex64)" % batch)
        ax.set_ylabel("Kernel latency (µs)")
        ax.set_ylim(0, max(tl.max(), pt.max()) * 1.38)
        ax.legend(loc="upper left")
        ax.text(0.98, 0.06, f"geomean {_geomean(sp):.2f}× vs cuFFT", transform=ax.transAxes, ha="right",
                fontsize=8.2, color=INK, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cbd5e1", alpha=0.95))
        _panel_title(ax, "abc"[k], f"BS={batch} latency vs N")
    _finish(fig, meta, out, bottom=0.27,
            note="tachyon_fft_fft kernels: warp-shuffle 32-point radix-2 + register DFT for N≤128; shared-memory Stockham radix-4/8 for larger N. cuFFT is launch-bound for tiny batches (~2 µs floor); in the latest run all 18 points beat cuFFT (1.02–1.47×), including BS=128, N=1024 (3.52 vs 3.75 µs), where both solutions sit near the DRAM copy-bandwidth floor.")


# ---------------------------------------------------------------------------
# 7. Canonical all-operator regression
# ---------------------------------------------------------------------------
def plot_all_ops(all_ops: dict, out: Path):
    summary = all_ops["summary"]
    recs = [r for r in all_ops["records"] if r.get("comparable")]
    by_group = summary["by_group"]
    groups = [g for g in GROUP_ORDER if g in by_group]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle("TachyonOps — All-Operator Canonical Regression vs PyTorch (RTX A5000, strict FP32)", fontsize=13.5, fontweight="bold", y=0.99)
    # (a) geomean speed-up per family
    vals = [by_group[g]["geomean"] for g in groups]
    y = np.arange(len(groups))[::-1]
    colors = [TL if v >= 1.0 else "#dc2626" for v in vals]
    ax1.barh(y, vals, color=colors, alpha=0.88, height=0.62)
    ax1.axvline(1.0, color="#64748b", lw=1.0, ls="--", zorder=2)
    for yi, g, v in zip(y, groups, vals):
        info = by_group[g]
        ax1.text(v + 0.03, yi, f"{v:.2f}×  ({info['wins']}/{info['total']} wins)", va="center", ha="left", fontsize=7.8, color=INK)
    ax1.set_yticks(y)
    ax1.set_yticklabels(groups)
    ax1.set_xlabel("Geometric-mean speed-up (PyTorch / TileLang)")
    ax1.set_xlim(0, max(vals) * 1.55)
    _panel_title(ax1, "a", "Speed-up by operator family (canonical configs)")
    # (b) log2 speed-up distribution
    logs = np.log2([r["speedup"] for r in recs])
    lo = math.floor(min(logs) * 4) / 4 if len(logs) else -1
    hi = math.ceil(max(logs) * 4) / 4 if len(logs) else 2
    lo = max(lo, -2.0) if hi - lo > 8 else lo
    bins = np.arange(lo, hi + 0.26, 0.25)
    counts, edges, patches = ax2.hist(logs, bins=bins, color=TL, alpha=0.85, edgecolor="white", linewidth=0.6)
    for patch, left in zip(patches, edges[:-1]):
        if left < 0:
            patch.set_facecolor("#f97316")
    ax2.axvline(0.0, color="#64748b", lw=1.1, ls="--", zorder=3)
    ax2.set_xlabel("log₂ speed-up (PyTorch / TileLang)  —  >0 means TileLang faster")
    ax2.set_ylabel("Operators")
    ticks = [t for t in range(int(math.floor(lo)), int(math.ceil(hi)) + 1)]
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([f"{2**t:.4g}×" for t in ticks])
    box = (f"Comparable operators: {summary['comparable']} / {summary['total_ops']}\n"
           f"Faster: {summary['wins']}  ({summary['win_rate']*100:.1f}%)   Slower: {summary['losses']}\n"
           f"Geomean speed-up: {summary['geomean_speedup']:.2f}×   Median: {summary['median_speedup']:.2f}×\n"
           f"Method: {summary['graph_timed']} CUDA-graph, {summary['wall_timed']} wall-clock\n"
           f"Excluded: {summary['skipped']} ops (host/meta, CPU-ref, shape-mutating)")
    ax2.text(0.98, 0.97, box, transform=ax2.transAxes, ha="right", va="top", fontsize=7.8, color=INK, linespacing=1.45,
             bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#cbd5e1", alpha=0.95))
    _panel_title(ax2, "b", "Distribution across all comparable operators")
    skipped = [r for r in all_ops["records"] if r.get("status") == "skipped"]
    n_host = sum(1 for r in skipped if "host/meta" in (r.get("reason") or ""))
    n_special = sum(1 for r in skipped if r.get("group") == "special")
    n_cpu = sum(1 for r in skipped if "CPU" in (r.get("reason") or "") and r.get("group") != "special")
    n_mut = sum(1 for r in skipped if "in-place" in (r.get("reason") or ""))
    foot = (
        "Each TachyonOps operator (canonical tachyon_<op> name) is timed on its canonical test configuration from ops_manifest.json (small/tiny shapes); "
        "the tuned families above additionally have large-workload charts. Excluded from the statistics "
        f"({summary['skipped']} ops): {n_host} host/meta operators with no device kernel, {n_special} special ops "
        f"whose PyTorch reference runs on CPU, {n_cpu} further CPU-reference ops, {n_mut} shape-mutating in-place op."
    )
    foot = "\n".join(textwrap.wrap(foot, width=int(fig.get_figwidth() * 13.2)))
    fig.text(0.008, 0.018, foot, fontsize=7.5, color=MUTED, va="bottom", linespacing=1.45)
    fig.tight_layout(rect=(0.0, 0.16, 1.0, 0.97))
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Render performance charts")
    parser.add_argument("--results", default=str(HERE / "results.json"))
    parser.add_argument("--all-ops", default=str(HERE / "all_ops_results.json"))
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
        ("precision_summary.png", lambda p: plot_precision(recs, meta, p)),
        ("norm_reduce_scaling.png", lambda p: plot_norm_reduce(recs, meta, p)),
        ("fft_scaling.png", lambda p: plot_fft(recs, meta, p)),
    ]
    all_ops_path = Path(args.all_ops)
    if all_ops_path.exists():
        all_ops = json.loads(all_ops_path.read_text(encoding="utf-8"))
        outputs.append(("all_ops_regression.png", lambda p: plot_all_ops(all_ops, p)))
    for filename, fn in outputs:
        path = outdir / filename
        fn(path)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())