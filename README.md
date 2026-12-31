# TileLang Operators — Dual-Backend (CUDA + CANN) Operator Library

**English** | [简体中文](README_zh.md)

> Repository: <https://github.com/Zmang-Tech/tilelang-ops> · Branch **`ops-v001`** — first operator release of `tilelang-ops`.
> Implements **all 705 ATen base operators** with TileLang kernels that target both **NVIDIA CUDA** and **Huawei Ascend CANN**.

## What is in this release

- **705 / 705** ATen operators (12 families) implemented and registered from `ops_manifest.json`.
- **CUDA backend**: every operator was compiled and executed on a local **NVIDIA RTX A5000 (sm_86)** and numerically verified against PyTorch 2.11 ATen references (shape, dtype, values).
- **CANN backend**: every device kernel is generated from a shared TileLang macro and lowered to **AscendC** source through TileLang's Ascend pipeline. On an Ascend host with CANN `bisheng` and `torch_npu`, the same tests execute on NPU (`./test_ops.sh --backend cann --cann-mode run`).
- **Per-op entrypoints**: `src/<op>/<op>.py` (`build_kernel(config=None, backend=...)`) and `src/<op>/test_<op>.py`, compatible with the original `TileLangOperators` scaffold.
- **Verification & build scripts**: `test_ops.sh` (full numeric + lowering verification) and `build.sh` (compile verification producing CUDA `.so` libraries and AscendC sources).
- **Tuned kernels + performance atlas**: family-level CUDA optimizations (tiled GEMM, implicit-GEMM convolution, vectorized elementwise, warp-level reductions / fused layer norm, radix FFT) measured by a 54-point benchmark suite and a 705-operator canonical regression; charts, methodology and raw data are in [`performance/`](performance/README.md).
- **Documentation**: bilingual README and the [`performance/`](performance/README.md) atlas README. The developer guide, operator catalog, verification report and operator list (`DEV_GUIDE.md`, `OPERATOR_CATALOG.md`, `VERIFICATION.md`, `OPS.md`, `ops_schemas.json`) live in the local `docs/` workspace directory and are intentionally not committed to Git.

### Verification snapshot (`ops-v001`)

| Check | Result |
| :--- | :--- |
| `./test_ops.sh --jobs 8` — operators covered | **705 / 705** (656 TileLang device-kernel ops + 49 host/meta ops) |
| CUDA numeric verification (RTX A5000, sm_86, PyTorch 2.11 ATen references) | **705 / 705 PASS**, 0 failures (12–35 s with 8 shards, warm/cold) |
| CANN source-lowering verification (`target=ascend`, all device kernels) | **705 / 705 PASS**, 0 failures |
| `./build.sh --jobs 8` — compile verification | **705 / 705 PASS** on both backends: CUDA `.so` + host/device source, AscendC `.cu` sources (~13 s) |

The per-operator verification report (`VERIFICATION.md`) and canonical test cases (`OPERATOR_CATALOG.md`) are generated locally from these reports; they are not committed to Git.

### Performance atlas (RTX A5000, strict FP32)

This release adds family-level CUDA optimizations on top of the 705-operator library: shared-memory tiled GEMM with register accumulation, implicit-GEMM convolution with a shared halo, vectorized 128-bit elementwise kernels, warp-level reductions with a fused layer norm, radix-2/4/8 FFT, single-kernel `cat`, and host-side PrimFunc caching. Measurements use CUDA-graph replay (GPU kernel time, host overhead excluded), interleaved paired medians, and TF32 disabled on both sides.

- **`mm`**: 1.00–1.20× vs cuBLAS from 128³ to 1024³; **14.10 TFLOPS** at 1024³ (cuBLAS 13.32).
- **`bmm` / `conv2d` (BS=1…16)**: `bmm` is 1.18–4.15× faster at every batch size; `conv2d` is 1.18–1.44× faster for BS≤4 and ~0.89× at BS=8/16 (cuDNN remains ahead).
- **Elementwise (`add`/`gelu`/`exp`, 1M–64M)**: matches PyTorch within ~1–2% at HBM bandwidth (~630–690 GB/s; the single 0.93× point is clock noise), and is ~1.2–1.3× faster than the previous scalar kernel at 1M elements.
- **`native_layer_norm` / `sum` / `fft_fft`**: layer norm 1.66–2.35×, sum 1.01–1.50×, and FFT faster at 17 of 18 points (1.01–1.59×; only BS=128, N=1024 is 0.95× at the DRAM copy floor).
- **All-operator canonical regression (705 ops)**: 578 comparable, **424 faster (73.4%)**, geomean **1.27×**, median **1.14×**; 556 operators are CUDA-graph timed and 22 wall-clock timed, with 127 excluded as host/meta, CPU-reference or shape-mutating.

![GEMM (mm) throughput and latency scaling](performance/mm_tflops_scaling.png)

*GEMM (`mm`): shared-memory tiling + TM×TN register accumulation + `T.Pipelined` copies; 14.10 vs 13.32 TFLOPS at 1024³.*

![Batch-size scaling for bmm and conv2d](performance/batch_size_scaling.png)

*Batch-size scaling: tuned `bmm` (1.18–4.15×) and shared-halo implicit-GEMM `conv2d` (1.18–1.44× for BS≤4; ~0.89× at BS=8/16).*

![Elementwise memory bandwidth and latency](performance/elementwise_bandwidth.png)

*Elementwise: 128-bit vectorized loads/stores with grid-stride tails, matching PyTorch at HBM bandwidth (~630–690 GB/s at 64M elements).*

![Numerical precision vs PyTorch/ATen reference](performance/precision_summary.png)

*Numerical precision (strict FP32): max_abs ≤ 1e-4 and rel_l2 ≤ 4.5e-7 on the tuned workloads; the radix FFT is 1–2 orders of magnitude more accurate than the old direct DFT.*

![native_layer_norm and sum scaling](performance/norm_reduce_scaling.png)

*One warp per row with vectorized loads and warp-shuffle reductions: fused `native_layer_norm` (1.66–2.35×) and `sum` (1.01–1.50×).*

![FFT latency vs length and batch size](performance/fft_scaling.png)

*Warp-shuffle radix-2 FFT for N≤128 and shared-memory Stockham radix-4/8 for N=256–1024; 17 of 18 points faster than cuFFT.*

![All-operator canonical regression by family](performance/all_ops_regression.png)

*All-operator canonical regression: per-family geomean speed-up and distribution over 578 comparable operators (24 exact ties; 154 not faster).*

**Not every operator is faster**: 2-D/3-D and real FFT transforms still use the direct-DFT fallback (0.30–0.74×), backward padding / grid-sampler kernels and split/unbind style ops are slower on tiny canonical shapes, and 22 graph-incompatible operators are wall-clock timed (host overhead included). See the limitations section of [`performance/README.md`](performance/README.md) for the full list.

The full atlas — methodology, optimization notes by family, result tables for all seven charts, the complete 705-operator breakdown, limitations and reproduce commands — is in [`performance/README.md`](performance/README.md).

### Operator families

| Group | Ops | Scope |
| :--- | ---: | :--- |
| `elementwise` | 251 | unary / binary / ternary formulas, activations, in-place `_` variants, comparisons, bitwise/logical, backward elementwise |
| `special` | 63 | special functions (Airy, Bessel, Chebyshev/Hermite/Laguerre/Legendre polynomials, ndtr/ndtri, zeta, entr, erfcx, gamma/digamma/polygamma, incomplete gamma), complex helpers |
| `reduction` | 48 | reductions/scans (`sum`, `mean`, `std`, `var`, `norm`, `logsumexp`, `cumsum`, `cumprod`, `cummax/cummin`, `argmax/argmin`, `amax/amin/aminmax`), sorting (`sort`, `topk`, `kthvalue`, `median`, `mode`), `histc`, `bincount`, `searchsorted`, `bucketize`, `isin`, `segment_reduce`, `pdist`/`pairwise_distance`, `unique_*` |
| `matmul` | 17 | `mm`, `bmm`, `matmul`, `mv`, `dot`, `vdot`, `addmm`, `addbmm`, `baddbmm`, `addmv`, `addr`, `linear(+_backward)` |
| `linalg` | 21 | Cholesky family, `linalg_inv_ex`, LU/LDL factor & solve, QR, Householder product, `ormqr`, SVD, `eig/eigvals`, triangular solve, matrix exponential, cross product |
| `fft` | 22 | `fft/ifft/rfft/irfft/hfft/ihfft` 1-D/2-D/N-D, `fftshift/ifftshift`, `stft/istft` |
| `spatial` | 53 | `conv2d/convolution(+_backward)`, `im2col/col2im`, 2-D/3-D pooling (+backward), adaptive/max-unpool/fractional pooling, reflection/replication/constant pads, upsampling, grid samplers, affine grid, channel/pixel shuffle, unfold |
| `nn` | 37 | native/cudnn/miopen batch norm (+backward), layer norm, group norm, embedding, BCE/MSE/SmoothL1/Huber/soft-margin/hinge/margin/multi-margin/NLL losses (+backward), log-sigmoid, GLU |
| `random` | 31 | `rand/randn/randint/randperm`, uniform/normal/cauchy/exponential/geometric/log-normal/Poisson/bernoulli/multinomial, dropout family, RReLU-with-noise |
| `indexing` | 66 | `cat/stack/split/chunk/unbind`, gather/scatter/index_* families, masked ops, `diag/diagonal/tril/triu`, `nonzero`, `repeat`, `flip/roll/rot90`, `take`, `tensor_split` |
| `meta` | 87 | creation/fill/copy/cast (`zeros`, `ones`, `full`, `arange`, `linspace`, `logspace`, `eye`, `clone`, `copy_`, `to`, `fill_`, `zero_`, `new_*`), views/layout/metadata (`view`, `reshape`, `permute`, `transpose`, `expand`, `squeeze`, `unsqueeze`, `as_strided`, `size`, `stride`, `numel`, `is_*`, `sym_*`, `item`, ...) |
| `rnn` | 9 | `gru`, `lstm`, `rnn_relu`, `rnn_tanh`, plus legacy/quantized RNN entrypoints |

## Quick start

### Requirements

- Linux, Python 3.10+
- PyTorch 2.11 (tested: `2.11.0+cu130`) and TileLang `0.1.16`
- CUDA toolkit + an NVIDIA GPU for runtime verification (tested on RTX A5000, `sm_86`)
- Optional Ascend host: CANN toolkit (`bisheng`) + `torch_npu` for NPU execution

The repository can be used directly from its checkout; no installation is required.

### Verify all 705 operators

```bash
cd tilelang-ops

# Full verification: CUDA numeric tests + CANN source lowering, parallel shards
./test_ops.sh

# Equivalent explicit form
python -m tilelang_ops.runner --backend both --json logs/verify/report.json

# Subsets / options
./test_ops.sh --backend cuda --jobs 8           # CUDA numeric tests only
./test_ops.sh --ops add,abs,conv2d              # specific operators
./test_ops.sh --group reduction,special         # specific families
./test_ops.sh --cann-mode run                   # run on Ascend NPU (needs torch_npu)
```

`test_ops.sh` first checks that all 705 manifest operators are registered and that generated `src/` entrypoints are up to date, then launches parallel shards and writes `logs/verify/report.json`. The local verification report (`docs/VERIFICATION.md`, not committed) is generated from that JSON with:

```bash
python scripts/make_verification_doc.py logs/verify/report.json --build-report logs/build/report.json
```

### Compile verification

```bash
./build.sh                       # compile CUDA .so + lower AscendC sources for all ops
./build.sh --backend cuda --jobs 8
./build.sh --ops add,matmul --backend both
./build.sh --clean               # remove build/ first
```

Artifacts:

```
build/<op>/cuda/<op>.cu, <op>_host.c, <op>.so, kernel_meta.json
build/<op>/cann/<op>.cu        # AscendC source (compiled to .so when bisheng is available)
logs/build/report.json
```

### Single-operator test entrypoints

```bash
python src/add/test_add.py --backend cuda
# or the generated launcher after ./build.sh:
./build/add/test_add --backend cuda
./build/gelu/test_gelu --backend both --json logs/gelu.json
```

### Benchmark & performance atlas

```bash
python performance/benchmark_ops.py              # 54 tuned measurements -> performance/results.json
python performance/run_all_ops_regression.py     # 705-operator canonical regression -> performance/all_ops_results.json
python performance/plot_metrics.py               # regenerate the 7 charts in performance/
```

The all-operator regression takes ~15–20 min on the RTX A5000 because graph-incompatible operators are re-measured in fresh processes; `benchmark_ops.py --quick` runs a reduced smoke-test workload. See [`performance/README.md`](performance/README.md) for the hardware/software snapshot, measurement methodology, result tables and all charts.

### Library usage

```python
import torch
from tilelang_ops.registry import get_case, run_op

# Run with the operator's canonical test configuration:
y = run_op("abs", "cuda")

# Or drive an operator with explicit inputs:
x = torch.randn(1024, device="cuda")
y = run_op("abs", "cuda", inputs={"self": x})
```

Each `OpCase` also exposes `make_inputs`, `reference`, `impl` and `build_kernels`; see the workspace developer guide `docs/DEV_GUIDE.md` (not committed).

## Design

### Shared TileLang macro, two code generators

Every device operator is written **once** as a TileLang compute body using the common math API. A backend-specific wrapper emits:

- **CUDA**: `with T.Kernel(grid, threads=threads) as bx: for tid in T.Parallel(threads): ...`
- **CANN**: `with T.Kernel(grid) as bx: with T.SimtVF(threads=threads): for tid in T.Parallel(threads): ...`

The compute body uses the fixed **8-input + 4-output flat slot** model (`tilelang_ops/flat.py`): all tensors are passed as 1-D contiguous buffers; unused slots are tiny dummy buffers. This covers unary/binary/ternary operators, reduction outputs, multi-output operators (e.g. `max_pool*_with_indices`, `native_batch_norm`, `frexp`), and backward operators without per-op signature plumbing.

- Elementwise operators are declared in tables (`tilelang_ops/ops/elementwise_*.py`) and generated by `tilelang_ops/elementwise_core.py` with automatic broadcasting, dtype handling, in-place support, and multi-output support.
- Complex operators use interleaved real views (`torch.view_as_real` / `torch.view_as_complex`) so they run on both CUDA and Ascend float pipelines.
- Random operators use TileLang's Philox RNG (`T.rng_init` / `T.rng_rand` / `T.rng_rand_float`) with deterministic seeds.
- Composed operators (e.g. RNN cells, FFT over multiple dimensions, implicit matrix assembly) are built from TileLang kernels; `build_kernels()` returns every PrimFunc so CANN lowering verifies all of them.
- Pure metadata/view operators (`size`, `stride`, `view`, `permute`, `is_*`, ...) use host-side PyTorch view semantics (`cann_mode="host"`); all creation/fill/copy/cast and compute operators use TileLang kernels.

### Repository layout

```
tilelang_ops/
  common.py             # backend targets, lowering/compilation cache, dtype & tensor helpers
  flat.py               # fixed 8-in/4-out flat kernel wrapper for CUDA + CANN
  registry.py           # OpCase registry and comparison utilities
  runner.py             # `python -m tilelang_ops.runner` verification CLI
  elementwise_core.py   # declarative elementwise family builder
  ops/                  # auto-discovered operator families
    elementwise*.py     # 251 elementwise ops
    special/            # special functions + complex ops
    reduction/          # reductions/scans/sorting/search
    matmul/             # matrix products
    linalg/             # factorizations and solves
    fft/                # FFT family + STFT
    spatial/            # conv/pool/pad/upsample/grid/unfold
    nn/                 # norms, losses, embedding, GLU
    random/             # distributions, dropout, RReLU
    indexing/           # gather/scatter/index/cat/diag/tril/nonzero
    meta/               # creation, copy, cast, view, metadata
    rnn/                # RNN/GRU/LSTM and legacy/quantized entrypoints
src/<op>/<op>.py        # generated per-op entrypoint (build_kernel)
src/<op>/test_<op>.py   # generated per-op test entrypoint
scripts/                # manifest/coverage/src generation, build driver, report tools
performance/            # benchmark harnesses, results.json, all_ops_results.json, 7 charts + README
build.sh                # compile verification script
test_ops.sh             # full verification script
ops_manifest.json       # 705 operators -> family mapping
# local-only (not committed, listed in .gitignore):
# docs/                 # OPS.md, schemas, developer guide, catalog, verification report, paradigm notes
# build/ logs/ outputs/ # build artifacts and reports
```

## Verification methodology

| Check | How |
| :--- | :--- |
| CUDA correctness | Each operator creates deterministic inputs, runs the ATen reference on cloned inputs, runs the TileLang implementation on CUDA, and compares shape, dtype and values (`rtol/atol` by dtype; exact for bool/integer). |
| CANN adaptation | `build_kernels(cfg, "cann")` is called for every operator and each PrimFunc is lowered with `tilelang.lower(..., target="ascend")`. The runner requires non-empty AscendC device source. When `torch_npu` is present, `--cann-mode run` executes the same numeric checks on NPU. |
| Compilation | `test_ops.sh` compiles every CUDA kernel through `tvm_ffi` in order to execute it; `build.sh` additionally exports per-op `.so` libraries and lowers/compiles all CANN kernels. |
| Stochastic ops | Deterministic seeds + property checks (range, dtype/shape, moments, mask statistics, permutation validity, formula invariants). |
| Ambiguous outputs | Eigen/SVD use invariant-based comparisons (sorted spectra, reconstruction `A V = V diag(lambda)` / singular values); tie/order-sensitive ops use deterministic inputs. |

The generated per-operator report and platform notes are kept in the local `docs/VERIFICATION.md` (not committed).

## Notes and limitations

- **CANN runtime on this host**: the development machine is a CUDA-only host without the CANN toolkit or `torch_npu`. CANN adaptation is therefore verified at the source-lowering level (every kernel produces AscendC code); NPU runtime execution should be re-run with `./test_ops.sh --backend cann --cann-mode run` on an Ascend host.
- **Vendor/legacy entrypoints** (`cudnn_batch_norm*`, `miopen_*`, `mkldnn_rnn_layer*`, `quantized_gru/lstm`) implement the same mathematical contract as the native equivalent on the canonical test cases documented in the family modules; they do not dispatch to vendor libraries.
- **Random outputs** are statistically verified rather than compared bit-for-bit to PyTorch's RNG stream.
- **Performance**: family-level CUDA fast paths cover the compute-heavy workloads (`mm`/`bmm`/`addmm`, `conv2d`, contiguous elementwise, 18 reductions, forward layer norm, power-of-two 1-D complex FFT, `cat`); CANN keeps the generic kernels and is not benchmarked. On the 705-operator canonical regression, 424 of 578 comparable operators are faster (geomean 1.27×); known gaps include `conv2d` at BS=8/16, 2-D/real FFT, backward padding and split/unbind kernels, and wall-clock-only dynamic ops. See [`performance/README.md`](performance/README.md) for the honest breakdown.
- **Docs**: `docs/` is workspace-local documentation and is not tracked in Git; only the READMEs and the `performance/` atlas are committed.
- No build artifacts (`build/`, `logs/`, `outputs/`) are committed.

## References

- TileLang programming paradigm and operator layout: local `docs/TileLang算子编写范式.md` (not committed), `source_codes/tilelang` (`examples/`, `tilelang/language/`).
- Ascend C pipeline paradigm and CANN engineering conventions: local `docs/AscendC算子编写范式.md` (not committed), `source_codes/tilelang-ascend` (`examples/`, `docs/`, `tilelang/language/`).
- Spec-driven operator/test reference: `source_codes/TileOPs` (`src/tileops/_ops/`, `tests/`).
- Operator list and schemas (local workspace): `docs/OPS.md`, `docs/ops_schemas.json`.

## License

MIT — see [LICENSE](LICENSE).