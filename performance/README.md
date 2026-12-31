# Performance Atlas — Common Operators on NVIDIA RTX A5000 (FP32)

This folder contains the benchmark harness, raw measurements (`results.json`) and the matplotlib-generated
performance atlas for representative operators from the `ops-v001` release.

| Item | Value |
| :--- | :--- |
| GPU | NVIDIA RTX A5000 (24 GB, `sm_86`, 25.3 GiB reported) |
| CUDA runtime | 13.0 (`torch 2.11.0+cu130`) |
| TileLang | 0.1.16 |
| Python | 3.10.12 |
| Precision mode | strict FP32 — TF32 disabled (`cudnn.allow_tf32 = False`, `cuda.matmul.allow_tf32 = False`) |
| Timing method | CUDA graph capture + replay, CUDA events, GPU kernel time only (host/Python overhead excluded) |
| Measurements | 39 runs across 9 operators (snapshot: 2026-12-31) |

## Methodology

- **Timing** — every `(operator, workload)` pair is warmed up, captured into a CUDA graph and replayed at least 20 times;
  latency is the mean GPU time between CUDA events recorded around the replays. Both the TileLang operator and the
  PyTorch/ATen reference go through exactly the same capture/replay path, so no host launch overhead is counted on either side.
- **Precision** — the TileLang output is compared with the PyTorch/ATen reference on the *same* deterministic inputs:
  `max_abs = max |y - y_ref|` and `rel_l2 = ||y - y_ref||_2 / ||y_ref||_2` (computed on CPU).
- **Baselines** — PyTorch 2.11 ATen: cuBLAS SGEMM for `mm`/`bmm`, cuDNN for `conv2d`, cuFFT for `fft`, and ATen
  elementwise / reduction / normalization kernels otherwise.
- **Scope** — the `ops-v001` kernels are **correctness-first scalar implementations** (one output element or one row per
  thread, no shared-memory tiling, direct DFT for FFT). The charts therefore document the `v001` baseline against
  vendor libraries; they are not tuned peak-performance claims. CANN is not benchmarked here because this host has no
  Ascend hardware or CANN toolkit.

## Charts

### 1. GEMM (`mm`) — throughput (TFLOPS) and latency vs matrix size

![GEMM throughput and latency scaling](mm_tflops_scaling.png)

| M = N = K | TileLang (µs) | PyTorch cuBLAS (µs) | TileLang (TFLOPS) | PyTorch cuBLAS (TFLOPS) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 5.58 | 5.30 | 0.75 | 0.79 |
| 256 | 22.52 | 8.45 | 1.49 | 3.97 |
| 384 | 97.08 | 18.33 | 1.17 | 6.18 |
| 512 | 236.45 | 27.58 | 1.14 | 9.73 |

At 128³ the scalar kernel is close to cuBLAS (0.75 vs 0.79 TFLOPS); the gap grows with matrix size because the
`v001` kernel performs one scalar dot product per thread with no tiling or shared-memory reuse. FLOPs = 2·M·N·K.

### 2. Batch-size (BS) scaling — `bmm` and `conv2d`

![Batch-size scaling for bmm and conv2d](batch_size_scaling.png)

| BS | bmm TileLang (TFLOPS) | bmm PyTorch (TFLOPS) | conv2d TileLang (TFLOPS) | conv2d PyTorch (TFLOPS) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.70 | 0.76 | 1.04 | 1.43 |
| 2 | 1.14 | 0.44 | 1.35 | 2.81 |
| 4 | 1.27 | 0.84 | 1.43 | 5.36 |
| 8 | 1.30 | 1.66 | 1.57 | 9.19 |
| 16 | 1.42 | 3.30 | 1.63 | 11.72 |

Workloads: `bmm` on BS×128×128×128 (`FLOPs = 2·BS·128³`); `conv2d` on BS×32×32×32, 32→32 channels, 3×3 kernel, pad 1,
stride 1 (`FLOPs = 2·BS·Cin·Cout·H·W·k²`). At very small batches the scalar TileLang kernels win on launch/setup cost
(e.g. `bmm` BS=2: 1.14 vs 0.44 TFLOPS); as BS grows, cuBLAS/cuDNN pull ahead.

### 3. Elementwise operators — memory bandwidth and latency

![Elementwise memory bandwidth and latency](elementwise_bandwidth.png)

| Elements N | add TL / PyTorch (GB/s) | gelu TL / PyTorch (GB/s) | exp TL / PyTorch (GB/s) | TileLang latency (µs) |
| ---: | :---: | :---: | :---: | :---: |
| 1M | 625 / 645 | 576 / 732 | 593 / 757 | 20.1 / 14.6 / 14.2 |
| 4M | 622 / 630 | 627 / 616 | 626 / 617 | 81.0 / 53.5 / 53.6 |
| 16M | 643 / 639 | 641 / 632 | 638 / 634 | 313.2 / 209.4 / 210.4 |
| 64M | 648 / 644 | 645 / 637 | 642 / 639 | 1243.4 / 832.6 / 835.9 |

Bytes moved per element: `add` reads 2 floats and writes 1 (12 B/elem); `gelu` and `exp` read 1 and write 1 (8 B/elem).
At 64M elements all three TileLang kernels converge to ~645 GB/s, matching PyTorch elementwise bandwidth on this GPU.
At small sizes (1M) PyTorch's vectorized kernels are faster (e.g. 11.1 µs vs 14.2 µs for `exp`).

### 4. Numerical precision vs PyTorch/ATen reference (strict FP32)

![Precision summary: max absolute error and relative L2 error](precision_summary.png)

| Operator | Representative workload | Max abs error | Relative L2 error |
| :--- | :--- | ---: | ---: |
| `fft_fft` | BS=4, N=128, complex64 | 5.46e-04 | 9.52e-06 |
| `mm` | 512×512×512 | 9.92e-05 | 4.46e-07 |
| `conv2d` | BS=4, 32ch, 32×32, k=3 | 2.10e-05 | 3.64e-07 |
| `sum` | [16384, 256], dim=1 | 3.81e-05 | 3.02e-07 |
| `native_layer_norm` | [4, 128, 256], norm=256 | 2.38e-06 | 9.55e-08 |
| `gelu` | N=1M | 4.77e-07 | 2.27e-08 |
| `add` | N=1M | 0 (exact) | 0 (exact) |
| `exp` | N=1M | 0 (exact) | 0 (exact) |
| `bmm` | BS=8×128³ | 0 (exact) | 0 (exact) |

Exact zeros are drawn at the 1e-10 floor and labelled `0 (exact)`. The largest errors belong to the direct-DFT FFT
(O(N²) summation); all operators are within normal FP32 rounding for their accumulation order.

### 5. Normalization / reduction / FFT scaling

![native_layer_norm, sum and fft scaling](other_ops_scaling.png)

| `native_layer_norm` BS ([BS,128,256], norm=256) | TileLang (µs) | PyTorch (µs) |
| ---: | ---: | ---: |
| 1 | 24.50 | 3.71 |
| 2 | 24.53 | 3.86 |
| 4 | 25.41 | 4.17 |
| 8 | 26.71 | 6.63 |
| 16 | 29.52 | 9.56 |

| `sum` rows ([rows, 256], dim=1) | TileLang (GB/s) | PyTorch (GB/s) |
| ---: | ---: | ---: |
| 4096 | 108.1 | 777.8 |
| 16384 | 303.3 | 598.8 |
| 32768 | 286.4 | 625.2 |
| 65536 | 246.7 | 644.4 |

| `fft_fft` N (BS=4, complex64) | TileLang direct DFT (µs) | PyTorch cuFFT (µs) |
| ---: | ---: | ---: |
| 32 | 8.14 | 2.19 |
| 64 | 14.58 | 2.25 |
| 128 | 28.02 | 2.41 |
| 256 | 54.52 | 2.33 |

`native_layer_norm` assigns one thread per row and `sum` reduces rows with a single accumulator; `fft_fft` is a direct
DFT (O(N²)). These are the clearest optimisation targets for the next release (row-parallel reductions, shared-memory
tiling, radix-2/4 FFT).

## Reproduce

```bash
# from the repository root
python performance/benchmark_ops.py            # run the 39 measurements -> performance/results.json
python performance/plot_metrics.py             # regenerate the 5 PNGs from performance/results.json

# optional helpers
python performance/benchmark_ops.py --quick    # reduced workload set for a smoke test
python performance/benchmark_ops.py --output /tmp/results.json
python performance/plot_metrics.py --results /tmp/results.json --outdir /tmp/charts
```

Requirements: Python 3.10+, PyTorch 2.11 with CUDA, TileLang 0.1.16 and an NVIDIA GPU; matplotlib and numpy for plotting.

## Files

| File | Description |
| :--- | :--- |
| `benchmark_ops.py` | Benchmark harness (CUDA graph timing, strict FP32, precision checks) |
| `results.json` | Raw measurements and environment metadata (39 records) |
| `plot_metrics.py` | Matplotlib chart generator (5 PNGs) |
| `mm_tflops_scaling.png` | GEMM throughput and latency vs matrix size |
| `batch_size_scaling.png` | `bmm` and `conv2d` throughput vs batch size |
| `elementwise_bandwidth.png` | `add`/`gelu`/`exp` bandwidth and latency vs tensor size |
| `precision_summary.png` | Max absolute and relative L2 error vs PyTorch/ATen |
| `other_ops_scaling.png` | `native_layer_norm`, `sum` and `fft_fft` scaling |

## Notes

- **v001 is correctness-first**: these figures are a reproducible baseline, not a tuned peak. Optimizations (tiling,
  vectorized loads, shared-memory reductions, FFT algorithms) are planned for later versions.
- **CUDA only**: the local host is CUDA-only; CANN is verified at the source-lowering level (see the main README).
- **Strict FP32**: TF32 is disabled on both sides. With TF32 enabled, cuDNN convolutions can show ~1e-2 error relative
  to strict-FP32 TileLang output, which would be a precision artefact of the baseline rather than the operator.
- **Small-size noise**: latencies below ~10 µs are close to CUDA-graph replay/event resolution; treat single-digit
  microseconds as approximate.
