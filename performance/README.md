# Performance Atlas — TachyonOps (`tachyon_ops` 0.2.1) on NVIDIA RTX A5000 (strict FP32)

This folder contains the benchmark harnesses, raw measurements and the matplotlib-generated performance atlas for the
**TachyonOps (超光算子库) 0.2.1** release (`tachyon_ops`, repository
[`tilelang-tachyon-ops`](https://github.com/Zmang-Tech/tilelang-tachyon-ops), branch `ops-v001`, tag `v0.2.1`) plus the
post-0.2.1 performance iteration on the same working tree. The release adds family-level CUDA optimizations (tiled GEMM,
implicit-GEMM convolution, vectorized elementwise kernels, warp-level reductions / fused layer norm, radix-2/4/8 FFT,
single-kernel `cat`, and host-side PrimFunc caching); the iteration adds backward-padding gathers, cached index-fill
launches, windowed adaptive pooling, materialised grid-sampler coordinates, fused NLL reduction, fused `stack`, and
nearest-upsample preimage ranges. Operators are measured against PyTorch 2.11 on the same GPU. Operator names in the
data and charts are the canonical `tachyon_<op>` names; bare ATen names (e.g. `add`, `mm`) are only convenience aliases.

| Item | Value |
| :--- | :--- |
| Package / version | `tachyon_ops` 0.2.1 — TachyonOps (超光算子库); 705 canonical `tachyon_<op>` operators |
| GPU | NVIDIA RTX A5000 (24 GB, `sm_86`, 25.3 GiB reported; 64 SMs) |
| CUDA runtime | 13.0 (`torch 2.11.0+cu130`) |
| TileLang | 0.1.16 |
| Python | 3.10.12 |
| Precision mode | strict FP32 — TF32 disabled (`cudnn.allow_tf32 = False`, `cuda.matmul.allow_tf32 = False`), `cudnn.benchmark = True` for the PyTorch baseline |
| Tuned benchmark snapshot | 54 measurements, 2026-12-31 11:02:27 (+0800), `results.json` |
| All-operator regression snapshot | 705 operators, 2026-12-31 14:54:52 (+0800), `all_ops_results.json` |

## Installation and version

The tuned suite in `results.json` was recorded with `tachyon_ops` **0.2.0** (kernel behaviour unchanged since); the all-operator
regression in `all_ops_results.json` was re-run on the post-0.2.1 performance working tree with `tachyon_ops` **0.2.1**. Both
JSON files record `brand`, `brand_zh`, `package`, `version` and a UTC+8 timestamp in their `meta` block.

```bash
# From PyPI (published 0.2.1; PyPI displays the project as tachyon-ops):
pip install tachyon_ops

# Or from the repository root: install the wheel; pip installs torch, tilelang and numpy automatically.
pip install dist/tachyon_ops-0.2.1-py3-none-any.whl

# Editable install with the plotting extras (matplotlib, Pillow) for benchmark_ops.py / plot_metrics.py:
pip install -e ".[bench]"

# Equivalent manual extras install:
# pip install matplotlib Pillow

python -c "import tachyon_ops; print(tachyon_ops.__version__)"   # 0.2.1
tachyon-ops --list                                               # 705 canonical tachyon_<op> names
```

Runtime dependencies (`torch>=2.0`, `tilelang>=0.1.16`, `numpy>=1.24`) are declared in the wheel metadata;
`matplotlib` and `Pillow` are optional `bench`/`dev` extras needed only for benchmarking and plotting.

## Summary

- **Compute-bound families beat PyTorch**: `tachyon_mm` is 1.21 / 1.00 / 1.01 / 1.08 / 1.10× from 128³ to 1024³
  (14.17 vs 13.12 TFLOPS at 1024³), `tachyon_bmm` 1.18–4.16×, `tachyon_conv2d` 1.44 / 1.18 / 1.21× at BS=1/2/4,
  `tachyon_native_layer_norm` 1.60–2.32×, `tachyon_sum` 1.01–1.50× (1198 GB/s at 4K rows), and `tachyon_fft_fft`
  faster at all 18 measured points (1.02–1.47× vs cuFFT).
- **Bandwidth-bound elementwise matches PyTorch**: `tachyon_add` / `tachyon_gelu` / `tachyon_exp` are 0.94–1.04× at
  N=1M–64M. At 64M elements all three are HBM-bandwidth bound at ~628–637 GB/s; at 1M the working set fits partly in L2
  (~676–766 GB/s). The single 0.94× point is `tachyon_add` at 16M, within run-to-run clock variance.
- **All-operator canonical regression**: among 578 comparable operators, **432 are faster (74.7%)**, 22 tie at exactly
  1.00× and 124 are slower (146 not faster in total); geometric-mean speed-up **1.3033×**, median **1.1428×** (556 CUDA-graph, 22 wall-clock;
  127 excluded as host/meta, CPU-reference or shape-mutating). 376 operators are >1.05×, 222 are >1.25× and 60 are >3×
  faster; 148 lie within ±5% of parity.
- **Post-0.2.1 performance iteration** (unreleased code; snapshot 2026-12-31 14:54 +0800): padding backward gathers
  inverse coordinates/intervals (`tachyon_reflection_pad2d_backward` 0.31→1.32×, `tachyon_reflection_pad3d_backward`
  0.08→0.94×, `tachyon_replication_pad3d_backward` 0.30→1.03×), `tachyon_index_fill` / `tachyon_index_fill_` cache the
  compiled launcher and device scratch buffers (0.33→1.75× / 0.12→1.00×), adaptive max pooling iterates only the active
  window (`tachyon_adaptive_max_pool3d` 0.47→1.64×, `tachyon_adaptive_max_pool2d` 0.83→1.53×), grid-sampler backward
  materialises coordinates before the corner loop (3-D 0.22→1.22×, 2-D 0.62→1.20×), NLL forward fuses its reduction
  (`tachyon_nll_loss` 0.67→1.04×), `stack` fuses its copies (0.75→1.16×), and `upsample_nearest2d_backward` uses
  preimage ranges (0.58→0.89×). Details and residual gaps are in [Limitations](#limitations).
- **Not everything is faster** — see [Limitations](#limitations) for the honest list: cuDNN still wins `tachyon_conv2d` at
  BS=8/16 (0.87× / 0.84×); 2-D/N-D and real-FFT fallback transforms (0.30–0.91×), split/unbind/chunk style ops
  (0.21–0.32×), allocation-only metadata ops (~0.49–0.53×) and host-synchronising dynamic-shape ops remain slower;
  batch-norm backward is 0.68–0.86×; the 22 wall-clock operators include host overhead (11 wins / 11 losses). A complete
  per-operator table is in [`all_ops_results.json`](all_ops_results.json).

## Methodology

### Tuned operator suite (`benchmark_ops.py` → `results.json`)

- **Workloads (54 measurements)**: `tachyon_add` / `tachyon_gelu` / `tachyon_exp` at N=1M, 4M, 16M, 64M;
  `tachyon_mm` at 128³…1024³; `tachyon_bmm` at BS=1…16 × 128³; `tachyon_conv2d` at BS=1…16 × 32×32×32
  (32→32 ch, 3×3, pad 1); `tachyon_native_layer_norm` at BS=1…16 × [BS,128,256]; `tachyon_sum` on [rows,256] dim=1
  for rows=4K…64K; `tachyon_fft_fft` for BS=4/32/128 × N=32…1024 (complex64).
- **Timing**: global warm-up (400 × 2048² matmul) to settle GPU clocks, then CUDA-graph capture and replay of both the
  TileLang operator and the PyTorch/ATen baseline. Every measurement is **7 interleaved rounds × 30 replays**
  (alternating TileLang/PyTorch order); the reported latency is the median GPU kernel time and the reported speed-up is
  the **median of paired per-round ratios** `PyTorch / TileLang`. Host/Python launch overhead is excluded on both sides.
- **Precision**: the TileLang output is compared with the ATen reference on the same deterministic inputs on CPU.
  `max_abs = max |y − y_ref|`, `rel_l2 = ‖y − y_ref‖₂ / ‖y_ref‖₂`. Nine representative points are marked with
  `precision_pick` and plotted; all 54 measurements carry error fields.
- **Baselines**: PyTorch 2.11 ATen — cuBLAS SGEMM for `tachyon_mm`/`tachyon_bmm`, cuDNN (benchmark mode) for
  `tachyon_conv2d`, cuFFT for `tachyon_fft_fft`, ATen kernels for elementwise/reduction/normalization. TF32 is disabled
  on both sides, so the comparison is strict FP32.

### All-operator canonical regression (`run_all_ops_regression.py` → `all_ops_results.json`)

- Every one of the 705 registered canonical `tachyon_<op>` operators is executed on its **canonical test configuration**
  (`OpCase.config` in `ops_manifest.json`); these are deliberately small/tiny shapes, so this suite is a breadth and
  regression check rather than a peak-performance claim (the tuned suite above covers large workloads).
- **Timing** uses CUDA-graph capture+replay (3 rounds × 20 replays, paired median) whenever **both** the TileLang
  implementation and the PyTorch reference are graph-compatible. If either side cannot be captured (dynamic output
  shape, cuSOLVER host sync, CPU fallback, …, or capture raises an `AcceleratorError`), the operator is measured with
  **wall-clock timing in a fresh process** (host overhead included for both sides). Dynamic-shape operators invalidate
  the CUDA stream-capture state of the whole process, so `benchmark_all_ops.py` records them as `pending_wall` and the
  driver restarts in a new process for the wall-clock measurement and the remaining operators.
- A **win** is speed-up > 1.0; values that round to exactly 1.0000 are counted as ties (24 operators in this run).
- **Excluded from the statistics (127 operators)**: 49 host/meta operators with no device kernel (45 `meta`, 4
  `indexing` metadata ops: `tachyon_diagonal`, `tachyon_narrow`, `tachyon_select`, `tachyon_slice`), 63 `special`
  operators whose PyTorch reference runs on CPU (CUDA jiterator unavailable on this host), 14 further operators whose
  PyTorch reference runs on CPU (`tachyon_exp2`, `tachyon_exp2_`, `tachyon_gcd`, `tachyon_gcd_`, `tachyon_lcm`,
  `tachyon_lcm_`, `tachyon_sinc`, `tachyon_sinc_`, `tachyon_linspace`, `tachyon_logspace`, `tachyon_tril_indices`,
  `tachyon_triu_indices`, `tachyon_mkldnn_rnn_layer`, `tachyon_mkldnn_rnn_layer_backward`), and 1 in-place
  shape-changing op (`tachyon_resize_as_`, whose canonical input shape mutates on the first call).
- **Measurement noise**: GPU clocks and temperatures drift on this host; paired/interleaved medians keep most
  graph-timed ratios reproducible to a few percent, and single-digit-microsecond differences (~±5%) should be treated
  as ties. Wall-clock ratios are dominated by host dispatch for tiny tensors and are the least precise part of the
  table.

## Optimization summary by family

| Family | What changed | Where |
| :--- | :--- | :--- |
| `matmul` (`tachyon_mm`, `tachyon_bmm`, `tachyon_addmm`, `tachyon_matmul`) | Strict-FP32 SIMT GEMM: shared-memory tiling, `T.Pipelined` + `T.copy` software pipelining, TM×TN register accumulation, vectorized global/shared traffic, size-selected tile configs (32×32×16 for 128–256, 32×32×32 for 384, 64×64×64 for 512, 128×128×32 with 256 threads for ≥768). `tachyon_bmm` adds a batch grid dimension; `tachyon_addmm`/`tachyon_matmul` reuse the same kernel. | `tachyon_ops/ops/matmul/tuned_gemm.py` |
| `spatial` (`tachyon_conv2d`, `tachyon_convolution`) | CUDA implicit GEMM: each block computes BM output positions × BN output channels; shared-memory halo pre-generation (three shifted kw copies), shared im2col tile, register accumulation, unrolled reduction over `Cin×kh×kw`, transpose-through-shared for coalesced NCHW output. Size-selected configs (BN=16, BM=128/256/512, 4–8 output positions per thread). | `tachyon_ops/ops/spatial/tuned_conv.py` |
| `elementwise` (251 ops) | Vectorized 128-bit path (`float4`/`int4`/`double2`/`longlong2`) for contiguous, equal-shape, homogeneous 32/64-bit operands: 4 or 8 elements/thread, block-local vector loop, grid capped at 16,384 blocks with grid-stride loop, scalar tail; small N≤4096 uses 4 elements/thread to fill more SMs. Broadcast, mixed dtype, bool/half and unaligned pointers fall back to the generic scalar kernel. Shared by all elementwise ops via `elementwise_core`. | `tachyon_ops/tuned_elementwise.py`, `elementwise_core.py` |
| `reduction` (18 fast-path ops) | One warp per row: vectorized `float4`/`float2` loads + warp-shuffle reduction for `tachyon_sum`/`tachyon_mean`/`tachyon_prod`/`tachyon_nansum`/`tachyon_count_nonzero`/`tachyon_amax`/`tachyon_amin`/`tachyon_argmax`/`tachyon_argmin`/`tachyon_max`/`tachyon_min`/`tachyon_aminmax`/`tachyon_logsumexp`/`tachyon_norm`/`tachyon_std`/`tachyon_var`/`tachyon_std_mean`/`tachyon_var_mean`. Small-rows/large-R uses a deterministic two-stage split-K (no atomics); `tachyon_std`/`tachyon_var` use shifted-origin moments with Chan merging. Non-contiguous tail dims and non-f32 keep the flat scalar macro. | `tachyon_ops/ops/reduction/fast_reduce.py`, `core.py`, `reduce_ops.py` |
| `nn` (`tachyon_native_layer_norm`) | Single fused CUDA kernel: one warp per row, vectorized read of x/w/b, mean and rstd via warp shuffle, affine write-back in the same launch; fits d≤1024 in registers. CANN and backward/group-norm keep the generic path. | `tachyon_ops/ops/nn/norm.py` |
| `fft` (`tachyon_fft_fft`, `tachyon_fft_ifft`, …) | N≤128: one warp per transform, bit-reversed load, `shfl_xor` 32-point radix-2 FFT in registers, radix-M combine (M=N/32); no shared memory or barriers. N=256/512/1024: fused-first/last-stage Stockham radix-4/8 in shared memory with `float2` ping-pong buffers and cached device twiddle tables. Non-power-of-2, 2-D/N-D and real transforms keep the original direct DFT fallback. | `tachyon_ops/ops/fft/_fast.py`, `_common.py` |
| `indexing` (`tachyon_cat`) | Single-kernel concatenation for ≤8 inputs, nested per-input selection, cached dummy operands for unused slots, host-side PrimFunc cache. | `tachyon_ops/ops/indexing/tuned_cat.py`, `copy_ops.py` |
| Host side (all families) | Host-side PrimFunc caches avoid rebuilding TIR on every eager call (`flat.py`, tuned GEMM/conv/cat, elementwise, gcd/lcm); cached scalar/mask value tensors keep `tachyon_masked_fill` graph-capturable. This cut eager per-call overhead from the millisecond range to tens of microseconds for flat kernels and enabled CUDA-graph measurements for the elementwise family. | `tachyon_ops/flat.py`, modules above, `tachyon_ops/ops/indexing/mask_ops.py` |

## Charts and results

Every table below is derived from the JSON snapshots named in the header (tuned: 2026-12-31 11:02:27 +0800; all-ops:
2026-12-31 14:54:52 +0800). Chart titles, legends and captions use canonical `tachyon_<op>` names.

### 1. GEMM (`tachyon_mm`) — throughput, latency and speed-up vs matrix size

![GEMM throughput and latency scaling](mm_tflops_scaling.png)

| M = N = K | TileLang (µs) | PyTorch cuBLAS (µs) | TileLang (TFLOPS) | PyTorch (TFLOPS) | Speed-up |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 4.30 | 5.15 | 0.98 | 0.81 | 1.21× |
| 256 | 7.13 | 7.17 | 4.70 | 4.68 | 1.00× |
| 384 | 15.36 | 15.49 | 7.37 | 7.31 | 1.01× |
| 512 | 21.49 | 23.17 | 12.49 | 11.58 | 1.08× |
| 1024 | 151.56 | 163.64 | 14.17 | 13.12 | 1.10× |

`tachyon_mm` is at parity or ahead at every measured size (1.00–1.21×). At 512³ and 1024³ the tiled kernel reaches
12.49 and 14.17 TFLOPS vs 11.58 / 13.12 TFLOPS for cuBLAS SGEMM with TF32 disabled. FLOPs = 2·M·N·K.

### 2. Batch-size scaling — `tachyon_bmm` and `tachyon_conv2d`

![Batch-size scaling for bmm and conv2d](batch_size_scaling.png)

| BS | bmm TL (µs) | bmm PyTorch (µs) | bmm TL / PT (TFLOPS) | Speed-up | conv2d TL (µs) | conv2d PyTorch (µs) | conv2d TL / PT (TFLOPS) | Speed-up |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: |
| 1 | 5.63 | 6.62 | 0.74 / 0.63 | 1.18× | 10.62 | 15.26 | 1.78 / 1.24 | 1.44× |
| 2 | 4.92 | 20.44 | 1.71 / 0.41 | 4.16× | 10.68 | 12.60 | 3.53 / 3.00 | 1.18× |
| 4 | 4.54 | 18.32 | 3.70 / 0.92 | 4.03× | 10.82 | 13.14 | 6.98 / 5.75 | 1.21× |
| 8 | 5.19 | 18.23 | 6.47 / 1.84 | 3.51× | 16.83 | 14.58 | 8.97 / 10.36 | 0.87× |
| 16 | 7.92 | 18.30 | 8.47 / 3.67 | 2.31× | 26.18 | 22.02 | 11.54 / 13.72 | 0.84× |

Workloads: `tachyon_bmm` on BS×128×128×128 (`FLOPs = 2·BS·128³`); `tachyon_conv2d` on BS×32×32×32, 32→32 channels,
3×3 kernel, pad 1, stride 1 (`FLOPs = 2·BS·Cin·Cout·H·W·k²`). The tuned `tachyon_bmm` kernel is 1.18–4.16× faster across
all batch sizes because cuBLAS handles small batched GEMMs poorly. For `tachyon_conv2d`, the implicit-GEMM kernel wins
for BS≤4 (1.18–1.44×) where cuDNN has launch/setup overhead; at BS=8/16 cuDNN's larger-tile kernels remain faster
(0.87× and 0.84×).

### 3. Elementwise operators — memory bandwidth and latency

![Elementwise memory bandwidth and latency](elementwise_bandwidth.png)

| Elements N | `tachyon_add` TL / PT (µs) | `tachyon_add` BW TL / PT (GB/s) | `tachyon_gelu` TL / PT (µs) | `tachyon_gelu` BW TL / PT (GB/s) | `tachyon_exp` TL / PT (µs) | `tachyon_exp` BW TL / PT (GB/s) |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1M | 18.61 / 18.64 | 676 / 675 | 11.40 / 10.95 | 736 / 766 | 11.19 / 10.96 | 750 / 766 |
| 4M | 75.16 / 75.13 | 670 / 670 | 50.76 / 50.83 | 661 / 660 | 50.75 / 51.03 | 661 / 658 |
| 16M | 321.40 / 303.79 | 626 / 663 | 206.88 / 206.91 | 649 / 649 | 198.24 / 206.54 | 677 / 650 |
| 64M | 1265.15 / 1270.48 | 637 / 634 | 854.39 / 853.54 | 628 / 629 | 845.34 / 855.38 | 635 / 628 |

Paired speed-ups (`tachyon_add` / `tachyon_gelu` / `tachyon_exp`): add 1.00 / 1.00 / 0.94 / 1.00; gelu 0.96 / 1.00 / 0.96 / 0.99;
exp 0.98 / 1.00 / 1.04 / 1.01. Across N=1M–64M the three kernels stay within 0.94–1.04× of PyTorch. Bytes moved per
element: add reads 2 floats and writes 1 (12 B/elem); gelu/exp read 1 and write 1 (8 B/elem). At 64M elements all kernels
are HBM-bandwidth bound at ~628–637 GB/s and match PyTorch within ~1–2%; at 1M/4M the working sets partly fit in L2 and
effective bandwidth reaches ~676–766 GB/s. The 0.94× point (add, 16M) is the only deviation above 5% and is consistent
with clock/thermal drift between interleaved rounds.

### 4. Numerical precision vs PyTorch/ATen reference (strict FP32)

![Precision summary: max absolute error and relative L2 error](precision_summary.png)

| Operator | Representative workload | Max abs error | Relative L2 error |
| :--- | :--- | ---: | ---: |
| `tachyon_mm` | 512×512×512 | 9.92e-05 | 4.46e-07 |
| `tachyon_conv2d` | BS=4, 32ch, 32×32, k=3 | 2.10e-05 | 3.64e-07 |
| `tachyon_fft_fft` | BS=32, N=256, complex64 | 1.34e-05 | 1.43e-07 |
| `tachyon_sum` | [16384, 256], dim=1 | 9.54e-06 | 1.10e-07 |
| `tachyon_native_layer_norm` | [4, 128, 256], norm=256 | 1.91e-06 | 4.27e-08 |
| `tachyon_gelu` | N=1M | 4.77e-07 | 2.27e-08 |
| `tachyon_add` | N=1M | 0 (exact) | 0 (exact) |
| `tachyon_exp` | N=1M | 0 (exact) | 0 (exact) |
| `tachyon_bmm` | BS=8×128³ | 0 (exact) | 0 (exact) |

Exact zeros are drawn at the 1e-10 floor and labelled `0 (exact)`. All 54 tuned measurements carry error fields; across
them `rel_l2 ≤ 5.47e-7` and the maximum element-wise deviation is `tachyon_mm` at 1024³ with max_abs 1.98e-4 (normal
FP32 accumulation-order difference; the 512³ pick is 9.92e-5). The radix `tachyon_fft_fft` kernels span max_abs
2.4e-6–3.83e-5 and rel_l2 1.1e-7–1.9e-7 over all 18 points. For large reductions compare `rel_l2` rather than
element-wise `max_abs`.

### 5. Normalization and reduction scaling

![native_layer_norm and sum scaling](norm_reduce_scaling.png)

| `tachyon_native_layer_norm` BS ([BS,128,256], norm=256) | TileLang (µs) | PyTorch (µs) | Speed-up |
| ---: | ---: | ---: | ---: |
| 1 | 1.98 | 3.62 | 1.84× |
| 2 | 2.08 | 3.72 | 1.79× |
| 4 | 2.56 | 4.09 | 1.60× |
| 8 | 3.00 | 6.25 | 2.09× |
| 16 | 3.87 | 9.05 | 2.32× |

| `tachyon_sum` rows ([rows, 256], dim=1) | TileLang (µs) | PyTorch (µs) | Speed-up | TileLang / PyTorch BW (GB/s) |
| ---: | ---: | ---: | ---: | :---: |
| 4096 | 3.52 | 5.25 | 1.50× | 1198 / 803 |
| 16384 | 25.60 | 26.39 | 1.03× | 658 / 638 |
| 32768 | 49.39 | 50.04 | 1.01× | 682 / 673 |
| 65536 | 97.11 | 97.62 | 1.01× | 694 / 690 |

Both kernels assign one warp per row with vectorized loads and warp-shuffle reduction; `tachyon_native_layer_norm` fuses
statistics and affine normalization into a single launch and wins at every measured batch size (1.60–2.32×). At 4096
rows the ~4.2 MB working set fits in L2, giving 1198 GB/s effective bandwidth; larger rows are HBM-bound at
~658–694 GB/s. In the canonical all-ops suite the fast-path reductions show `tachyon_logsumexp` 7.13×, `tachyon_std` /
`tachyon_var` 1.74–1.78×, `tachyon_max` / `tachyon_argmax` 1.46–1.49×, `tachyon_sum` 1.33× and `tachyon_mean` /
`tachyon_norm` 1.21–1.31× vs PyTorch.

### 6. FFT scaling (`tachyon_fft_fft`, complex64 vs cuFFT)

![FFT latency vs length and batch size](fft_scaling.png)

| N | BS=4 TL / PT (µs) | BS=4 speed-up | BS=32 TL / PT (µs) | BS=32 speed-up | BS=128 TL / PT (µs) | BS=128 speed-up |
| ---: | :---: | ---: | :---: | ---: | :---: | ---: |
| 32 | 1.75 / 2.25 | 1.29× | 1.77 / 2.56 | 1.45× | 1.74 / 2.56 | 1.47× |
| 64 | 1.74 / 2.08 | 1.20× | 1.78 / 2.14 | 1.19× | 1.78 / 2.15 | 1.21× |
| 128 | 1.78 / 2.35 | 1.32× | 1.87 / 2.32 | 1.24× | 2.07 / 2.36 | 1.15× |
| 256 | 1.78 / 2.21 | 1.25× | 1.95 / 2.19 | 1.13× | 2.36 / 2.42 | 1.03× |
| 512 | 2.25 / 2.29 | 1.02× | 2.19 / 2.28 | 1.04× | 2.80 / 2.90 | 1.03× |
| 1024 | 2.25 / 2.70 | 1.20× | 2.46 / 2.72 | 1.10× | 3.52 / 3.76 | 1.07× |

All 18 measured points beat cuFFT (1.02–1.47×); cuFFT is launch-bound at ~2–3 µs for these tiny batches, and the margin
narrows to 1.02–1.07× where the working set grows (e.g. BS=128, N=1024: 3.52 vs 3.76 µs, still 1.07× ahead). The tuned
radix kernels cover power-of-two 1-D complex `tachyon_fft_fft`; `tachyon_fft_ifft` reuses the same kernels and is
1.79× faster than cuFFT on its canonical configuration. Real and multi-dimensional transforms keep the direct-DFT
fallback (see Limitations).

### 7. All-operator canonical regression (705 operators)

![All-operator canonical regression by family](all_ops_regression.png)

| Family | Comparable | Faster | Geomean speed-up | Median speed-up |
| :--- | ---: | ---: | ---: | ---: |
| `elementwise` | 243 | 177 | 1.10× | 1.08× |
| `reduction` | 48 | 46 | 1.66× | 1.37× |
| `matmul` | 17 | 17 | 1.82× | 1.47× |
| `linalg` | 21 | 20 | 3.58× | 4.55× |
| `fft` | 22 | 9 | 0.86× | 0.88× |
| `spatial` | 53 | 42 | 1.39× | 1.31× |
| `nn` | 37 | 30 | 1.52× | 1.58× |
| `random` | 31 | 31 | 3.32× | 3.25× |
| `indexing` | 60 | 43 | 1.00× | 1.11× |
| `meta` | 39 | 12 | 0.93× | 1.00× |
| `rnn` | 7 | 5 | 1.67× | 1.66× |
| **All comparable** | **578** | **432 (74.7%)** | **1.30×** | **1.14×** |

All 63 `special` operators are excluded from the statistics (CPU reference), so they have no `by_group` row. The 578
comparable operators split into **556 CUDA-graph-timed** and **22 wall-clock-timed** operators; 146 are not faster,
of which 22 tie at exactly 1.00×. Distribution facts: 376 operators are >1.05×, 222 are >1.25×, 60 are >3× and 148 lie
within ±5% of parity. The strongest families are `linalg` (20/21 wins), `random` (31/31), `reduction` (46/48),
`matmul` (17/17; `tachyon_addmm_` moved into the win column), `spatial` (42/53, up from 37/53), `nn` (30/37) and
`elementwise` (177/243, geomean 1.10×).

**Post-0.2.1 iteration gains** (same canonical configs, before → after):

| Operator | Before | After | tl µs / PyTorch µs |
| :--- | ---: | ---: | ---: |
| `tachyon_reflection_pad2d_backward` | 0.310× | **1.318×** | 2.25 / 3.02 |
| `tachyon_reflection_pad3d_backward` | 0.077× | **0.943×** | 3.58 / 3.38 |
| `tachyon_replication_pad3d_backward` | 0.303× | **1.032×** | 3.31 / 3.43 |
| `tachyon_index_fill` | 0.327× | **1.748×** | 12.68 / 22.29 (wall) |
| `tachyon_index_fill_` | 0.119× | **1.002×** | 9.56 / 9.59 (wall) |
| `tachyon_adaptive_max_pool2d` | 0.831× | **1.526×** | 1.95 / 2.97 |
| `tachyon_adaptive_max_pool3d` | 0.472× | **1.636×** | 2.82 / 4.61 |
| `tachyon_grid_sampler_2d_backward` | 0.624× | **1.197×** | 4.30 / 5.12 |
| `tachyon_grid_sampler_3d_backward` | 0.223× | **1.216×** | 4.51 / 5.43 |
| `tachyon_nll_loss` / `_forward` | 0.667× / 0.689× | **1.042× / 1.045×** | 2.46 / 2.56 |
| `tachyon_stack` | 0.750× | **1.163×** | 1.84 / 2.20 |
| `tachyon_upsample_nearest2d_backward` | 0.576× | **0.893×** | 2.97 / 2.65 |

`tachyon_reflection_pad1d_backward` (1.51×), `tachyon_replication_pad1d_backward` (1.62×),
`tachyon_replication_pad2d_backward` (1.32×), `tachyon_adaptive_max_pool2d_backward` (1.46×) and
`tachyon_adaptive_max_pool3d_backward` (1.36×) remained wins; `tachyon_nll_loss2d_forward` stayed above parity (1.05×).

**Timing mode breakdown**: 556 operators were timed with CUDA graphs (421 wins / 113 losses, geomean 1.32×, median 1.15×)
and 22 with wall-clock in a fresh process. The 22 wall-clock operators are those where the reference (or both sides)
cannot be graph-captured on this host:

- Graph-incompatible reference / both sides (16): `tachyon_bincount`, `tachyon_cholesky`, `tachyon_index_fill`,
  `tachyon_index_fill_`, `tachyon_istft`, `tachyon_linalg_eig`, `tachyon_linalg_eigvals`,
  `tachyon_linalg_ldl_factor_ex`, `tachyon_linalg_ldl_solve`, `tachyon_linalg_lu`, `tachyon_linalg_matrix_exp`,
  `tachyon_masked_scatter_backward`, `tachyon_segment_reduce`, `tachyon_svd`, `tachyon_unique_consecutive`,
  `tachyon_unique_dim`.
- TileLang implementation is dynamic-shape / host-synchronizing (4): `tachyon_masked_select`, `tachyon_nonzero`,
  `tachyon_nonzero_numpy`, `tachyon_repeat_interleave`.
- Host-path quantized RNN entrypoints where the baseline also allocates/copies from the host (2):
  `tachyon_quantized_gru`, `tachyon_quantized_lstm`.

Wall-clock timing **includes host overhead on both sides**. TileLang's wall-clock cost on these shapes is ~47–253 µs per
call; PyTorch ATen ranges from ~9.6 µs to ~378 µs. As a result **11 wall ops win and 11 lose (median ratio 0.96×)**.
Wins: `tachyon_index_fill` (1.75×), `tachyon_index_fill_` (1.00×), `tachyon_segment_reduce` (1.06×),
`tachyon_linalg_ldl_solve` (1.06×), `tachyon_linalg_lu` (1.10×), `tachyon_linalg_ldl_factor_ex` (1.36×),
`tachyon_unique_dim` (1.40×), `tachyon_svd` (2.37×), `tachyon_linalg_eigvals` (4.38×), `tachyon_linalg_matrix_exp`
(5.48×) and `tachyon_linalg_eig` (5.94×). Losses: `tachyon_nonzero` (0.11×), `tachyon_nonzero_numpy` (0.13×),
`tachyon_masked_select` (0.18×), `tachyon_repeat_interleave` (0.30×), `tachyon_unique_consecutive` (0.50×),
`tachyon_masked_scatter_backward` (0.62×), `tachyon_cholesky` (0.68×), `tachyon_quantized_lstm` (0.77×),
`tachyon_quantized_gru` (0.81×), `tachyon_bincount` (0.84×) and `tachyon_istft` (0.92×).

## Limitations

This iteration improves the worst canonical regressions and raises the win rate to 74.7%, but **it does not make all
705 operators faster than PyTorch in every case**. Remaining gaps in the latest snapshot (2026-12-31 14:54 +0800):

- **`tachyon_conv2d` at BS=8/16**: 0.87× and 0.84× (8.97 vs 10.36 and 11.54 vs 13.72 TFLOPS) — cuDNN's large-tile kernels
  remain ahead, while BS=1/2/4 win at 1.44 / 1.18 / 1.21× (tuned suite, unchanged).
- **FFT at 2-D/N-D and real transforms**: the tuned 1-D complex sweep wins all 18 points (1.02–1.47×), but
  `tachyon_fft_fft2` (0.43×), `tachyon_fft_ifft2` (0.59×), `tachyon_fft_fftn` (0.34×), `tachyon_fft_ifftn` (0.33×),
  `tachyon_fft_irfftn` (0.30×), `tachyon_fft_rfftn` (0.63×), `tachyon_fft_rfft2` (0.63×), `tachyon_fft_irfft2`
  (0.60×), `tachyon_fft_hfftn` (0.36×), `tachyon_fft_hfft2` (0.74×), `tachyon_fft_ihfftn` (0.86×) and
  `tachyon_fft_rfft` (0.91×) still use the direct-DFT fallback and span 0.30–0.91× vs cuFFT; `tachyon_istft` is
  0.92× in wall mode. The `fft` family geomean is therefore 0.86× even though the tuned 1-D points are 1.02–1.47×.
- **`split`/`unbind`/`chunk` family**: `tachyon_split` 0.22×, `tachyon_split_with_sizes` 0.21×,
  `tachyon_unsafe_split` 0.23×, `tachyon_unbind` 0.22×, `tachyon_tensor_split` 0.22×, `tachyon_unsafe_chunk` 0.22×,
  `tachyon_unsafe_split_with_sizes` 0.32× (~4.1–4.2 µs vs ~0.9 µs): PyTorch returns views, while the TileLang
  implementation materialises each slice with a copy kernel. `tachyon_stack` was fused in this iteration and is now
  1.16×; `tachyon_cat` remains above parity.
- **Empty/allocation and view metadata ops**: `tachyon_empty`, `tachyon_empty_like`, `tachyon_empty_strided`,
  `tachyon_empty_permuted`, `tachyon_new_empty`, `tachyon_new_empty_strided` are ~0.49–0.53× because they launch a
  TileLang zero-fill kernel where PyTorch only allocates; `tachyon_positive` (0.48×) is an alias in PyTorch but a
  kernel here, `tachyon_unfold` (0.49×) materialises a view, and `tachyon_alias_copy` is 0.61×.
- **Dynamic-shape ops in wall mode** (`tachyon_nonzero`, `tachyon_nonzero_numpy`, `tachyon_masked_select`,
  `tachyon_repeat_interleave`) are 0.11–0.30× under wall-clock timing: each call rebuilds descriptors, allocates
  scratch buffers and synchronises once to discover the output length, so eager dispatch/host overhead dominates.
  `tachyon_index_fill` / `tachyon_index_fill_` were optimised in this iteration (0.33→1.75× / 0.12→1.00×) by caching
  descriptors, launchers and scratch buffers.
- **Batch-norm backward variants** are 0.68–0.86× (`tachyon_native_batch_norm_backward` 0.68×,
  `tachyon_miopen_batch_norm_backward` 0.68×, `tachyon_cudnn_batch_norm_backward` 0.85×,
  `tachyon_batch_norm_backward` 0.86×); these use a two-kernel sums+gradient plan on small canonical tensors and
  were not fused in this round. `tachyon_nll_loss` / `tachyon_nll_loss_forward` were fused and now win at
  1.04× / 1.05×.
- **Residual near-parity kernels**: `tachyon_upsample_nearest2d_backward` 0.89× (down from 0.58×; preimage ranges,
  still launch-bound), `tachyon_reflection_pad2d` forward 0.89×, `tachyon_reflection_pad3d_backward` 0.94× (down from
  0.08×; tiny 54-element output), `tachyon_pow_` 0.82× and most ~1.9–2.0 µs elementwise kernels are within run-to-run
  measurement noise. The earlier `tachyon_acos_` 0.16× outlier was transient; it now measures ~1.0×.
- **Wall-clock timing**: host overhead is included; the quantized RNNs, `tachyon_cholesky`, `tachyon_bincount` and the
  dynamic-shape ops are dominated by dispatch/sync cost rather than kernel time. No claim is made that their kernel
  throughput is slower.
- **CANN is not benchmarked**: this is a CUDA-only host. CANN kernels are verified at the source-lowering level and
  retain scalar/generic implementations (no performance claims for Ascend).
- **Tuning scope**: the tuned fast paths cover `tachyon_mm`/`tachyon_bmm`/`tachyon_addmm`/`tachyon_matmul`,
  `tachyon_conv2d`/`tachyon_convolution`, contiguous homogeneous elementwise, 18 reduction ops, forward
  `tachyon_native_layer_norm`, 1-D complex FFT for power-of-two N ≤ 1024, and `tachyon_cat` (≤8 inputs). This iteration
  adds specialised paths for 1-D/2-D/3-D reflection and replication padding backward, `index_fill`/`index_fill_`,
  adaptive max pooling (2-D/3-D forward and backward), 2-D/3-D grid-sampler backward, nearest-2-D upsample backward,
  small-target NLL forward, and equal-shape `stack` (N ≤ 8). Non-contiguous layouts (except explicit copy-back paths),
  mixed dtypes, broadcast shapes, backward layer norm/group norm, 2-D/real FFT, non-power-of-two FFT, and
  `tachyon_convolution_backward` keep the generic kernels.
- **Hardware/clock variance**: this A5000 host shows noticeable run-to-run variation on small kernels and some
  memory-bound/large GEMM workloads (the old `acos_` 13.4 µs point was one such outlier). Paired interleaved medians are
  used, but near-1.0× differences are within noise; a guarantee that every operator beats PyTorch for every input shape,
  dtype, layout, batch size and GPU is not achievable with a fixed kernel set. What is verified here: canonical shapes
  are measured reproducibly, and the semantics/boundaries above are respected.
- **Boundary conditions of the new paths**:
  - Pad backward validation mirrors ATen: reflection padding requires every pad value < its input spatial extent and
    output extents > 0; replication allows arbitrary pads provided output extents > 0. Negative padding is supported
    (crop coordinates fall back to explicit candidates). Verified against ATen on 32 custom configs (asymmetric,
    zero/negative padding, size-1 dimensions, non-contiguous `grad_output`) in addition to the six canonical cases.
  - `index_fill` supports negative indices wrapped as `idx + dim_size`; out-of-range indices leave the output unchanged
    instead of raising a device-side error. In-place non-contiguous `self` is copied back after the kernel.
  - Adaptive-pool backward only visits output windows that contain the input coordinate; this is exact for
    `adaptive_start/adaptive_end` windows, including overlapping windows.
  - NLL forward fuses loss+reduction only when the number of target positions `p <= 256`; larger targets use the
    two-kernel per-position + reduction plan.
  - `stack` fuses only equal-shape inputs with `N <= 8`; other cases (including `N > 8` or mixed shapes) keep the
    multi-kernel fallback.
  - `upsample_nearest2d_backward` preimage tables match ATen's float32 `floor(dst * (in/out))` mapping; when the maximum
    preimage box exceeds 64 elements it falls back to the full output scan.
  - `grid_sampler_{2,3}d_backward` returns `(grad_input, grad_grid)` for `output_mask=[True, True]` and the configured
    interpolation/padding/align mode; nearest mode uses the 2-D/3-D nearest path, and `output_mask` variants outside the
    canonical config are not benchmarked.
- **Precision**: strict FP32; TF32 must stay disabled for the comparison to be meaningful. `tachyon_mm` max_abs is
  9.92e-5 at 512³ and 1.98e-4 at 1024³, while rel_l2 stays 4.46e-7–5.47e-7 (normal FP32 accumulation-order difference).
  All 705 operators pass the numeric comparison against ATen and CANN source lowering.

## Reproduce

```bash
# From the repository root (requires the RTX A5000-class CUDA GPU used above).
python performance/benchmark_ops.py             # 54 tuned measurements -> performance/results.json
python performance/plot_metrics.py              # renders 7 PNGs from results.json + all_ops_results.json

# Full 705-operator canonical regression (~15–20 min on A5000; restarts a fresh process for wall-clock ops):
python performance/run_all_ops_regression.py    # -> performance/all_ops_results.json

# Useful options
python performance/benchmark_ops.py --quick     # reduced workload set for a smoke test
python performance/benchmark_ops.py --output /tmp/results.json
python performance/plot_metrics.py --results /tmp/results.json --all-ops /tmp/all_ops.json --outdir /tmp/charts
```

Requirements: Python 3.10+, PyTorch 2.11 with CUDA, TileLang 0.1.16, an NVIDIA GPU; `matplotlib`, `numpy` and
`Pillow` for plotting. Install the package (`pip install tachyon_ops` from PyPI, or `pip install dist/tachyon_ops-0.2.1-py3-none-any.whl` from the checkout) and plotting extras with
`pip install -e ".[bench]"` (or `pip install matplotlib Pillow`); verify with
`python -c "import tachyon_ops; print(tachyon_ops.__version__)"` → `0.2.1`.

## Files

| File | Description |
| :--- | :--- |
| `README.md` | This atlas: methodology, tables, charts, limitations and reproduction commands |
| `benchmark_ops.py` | Tuned/common-operator benchmark harness (strict FP32, paired CUDA-graph timing, precision checks; canonical `tachyon_*` workloads) |
| `results.json` | 54 tuned measurements + environment/brand metadata (timestamp 2026-12-31 11:02:27 +0800) |
| `benchmark_all_ops.py` | Canonical-config regression for all 705 canonical `tachyon_<op>` operators (graph timing + fresh-process fallback) |
| `run_all_ops_regression.py` | Driver that resumes `benchmark_all_ops.py` in fresh processes for wall-clock ops |
| `all_ops_results.json` | 705 per-operator records, summary and per-family aggregates (timestamp 2026-12-31 14:54:52 +0800; post-0.2.1 iteration) |
| `plot_metrics.py` | Matplotlib chart generator (7 PNGs) for TachyonOps |
| `mm_tflops_scaling.png` | `tachyon_mm` throughput, latency and speed-up vs matrix size |
| `batch_size_scaling.png` | `tachyon_bmm` / `tachyon_conv2d` throughput and speed-up vs batch size |
| `elementwise_bandwidth.png` | `tachyon_add`/`tachyon_gelu`/`tachyon_exp` bandwidth and latency vs tensor size |
| `precision_summary.png` | Max absolute and relative L2 error vs PyTorch/ATen |
| `norm_reduce_scaling.png` | `tachyon_native_layer_norm` latency and `tachyon_sum` bandwidth |
| `fft_scaling.png` | `tachyon_fft_fft` latency vs N for BS=4/32/128 |
| `all_ops_regression.png` | Per-family geomean and speed-up distribution across all comparable operators |

## Notes

- **CUDA only**: the local host is CUDA-only; CANN is verified at the source-lowering level (see the main README).
- **Strict FP32**: TF32 is disabled on both sides. With TF32 enabled, cuDNN convolutions can show ~1e-2 error relative
  to strict-FP32 TileLang output, which would be a precision artefact of the baseline rather than the operator.
- **Small-size noise**: latencies below ~10 µs are close to CUDA-graph replay/event resolution; treat single-digit
  microsecond differences as approximate.
- **Raw data**: every chart is generated from `results.json` / `all_ops_results.json`; the per-operator loss list can be
  reproduced by filtering `records` with `comparable == true` and `speedup <= 1.0`.
- **Brand metadata**: both JSON files record `brand: "TachyonOps"`, `brand_zh: "超光算子库"`, `package: "tachyon_ops"`;
  `results.json` records `version: "0.2.0"` (tuned suite, kernels unchanged) and `all_ops_results.json` records
  `version: "0.2.1"` (post-0.2.1 performance iteration, unreleased). See the main [README](../README.md) and
  [CHANGELOG](../CHANGELOG.md) for the release overview.
