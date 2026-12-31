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
- **Performance atlas**: a benchmark harness plus matplotlib charts (TFLOPS, bandwidth, batch-size scaling, precision) for common operators in [`performance/`](performance/README.md).
- **Documentation**: bilingual README and the [`performance/`](performance/README.md) atlas README. The developer guide, operator catalog, verification report and operator list (`DEV_GUIDE.md`, `OPERATOR_CATALOG.md`, `VERIFICATION.md`, `OPS.md`, `ops_schemas.json`) live in the local `docs/` workspace directory and are intentionally not committed to Git.

### Verification snapshot (`ops-v001`)

| Check | Result |
| :--- | :--- |
| `./test_ops.sh --jobs 8` — operators covered | **705 / 705** (656 TileLang device-kernel ops + 49 host/meta ops) |
| CUDA numeric verification (RTX A5000, sm_86, PyTorch 2.11 ATen references) | **705 / 705 PASS**, 0 failures (~12 s with 8 shards) |
| CANN source-lowering verification (`target=ascend`, all device kernels) | **705 / 705 PASS**, 0 failures |
| `./build.sh --jobs 8` — compile verification | **705 / 705 PASS** on both backends: CUDA `.so` + host/device source, AscendC `.cu` sources (~13 s) |

The per-operator verification report (`VERIFICATION.md`) and canonical test cases (`OPERATOR_CATALOG.md`) are generated locally from these reports; they are not committed to Git.

### Performance atlas (RTX A5000, strict FP32)

Measured with CUDA-graph replay (GPU kernel time, host overhead excluded) and TF32 disabled on both sides. The `v001` kernels are correctness-first scalar implementations; the charts document this baseline against PyTorch's cuBLAS/cuDNN/cuFFT paths.

![GEMM (mm) throughput and latency scaling](performance/mm_tflops_scaling.png)

*GEMM (`mm`): 0.75 TFLOPS at 128³ (vs 0.79 cuBLAS) and 1.14 TFLOPS at 512³ (vs 9.73 cuBLAS) — correctness-first scalar dot products, no shared-memory tiling yet.*

![Batch-size scaling for bmm and conv2d](performance/batch_size_scaling.png)

*Batch-size scaling: `bmm` reaches 1.42 TFLOPS at BS=16 and `conv2d` 1.63 TFLOPS; at small batches the scalar kernels can beat cuBLAS/cuDNN on launch overhead (e.g. `bmm` BS=2: 1.14 vs 0.44 TFLOPS).*

![Elementwise memory bandwidth and latency](performance/elementwise_bandwidth.png)

*Elementwise `add`/`gelu`/`exp` reach ~645 GB/s at N=64M, matching PyTorch elementwise bandwidth; at 1M elements PyTorch's vectorized kernels are ~25% faster.*

![Numerical precision vs PyTorch/ATen reference](performance/precision_summary.png)

*Numerical precision: all operators stay within FP32 rounding (largest relative L2 error 9.52e-06 for the direct-DFT `fft_fft`); `add`, `exp` and `bmm` match the reference bit-for-bit on the measured workloads.*

The full atlas — including `native_layer_norm` / `sum` / `fft_fft` scaling, methodology, result tables and reproduce commands — is in [`performance/README.md`](performance/README.md).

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
python performance/benchmark_ops.py   # benchmark 9 common operators -> performance/results.json
python performance/plot_metrics.py    # regenerate the 5 matplotlib charts in performance/
```

See [`performance/README.md`](performance/README.md) for the hardware/software snapshot, measurement methodology, result tables and all charts.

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
performance/            # benchmark harness, results.json, matplotlib atlas + README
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
- **Performance**: the v001 kernels prioritise correctness, dual-backend coverage and maintainability; tiled performance tuning is left for later versions. The `performance/` atlas quantifies this baseline (see [`performance/README.md`](performance/README.md)).
- **Docs**: `docs/` is workspace-local documentation and is not tracked in Git; only the READMEs and the `performance/` atlas are committed.
- No build artifacts (`build/`, `logs/`, `outputs/`) are committed.

## References

- TileLang programming paradigm and operator layout: local `docs/TileLang算子编写范式.md` (not committed), `source_codes/tilelang` (`examples/`, `tilelang/language/`).
- Ascend C pipeline paradigm and CANN engineering conventions: local `docs/AscendC算子编写范式.md` (not committed), `source_codes/tilelang-ascend` (`examples/`, `docs/`, `tilelang/language/`).
- Spec-driven operator/test reference: `source_codes/TileOPs` (`src/tileops/_ops/`, `tests/`).
- Operator list and schemas (local workspace): `docs/OPS.md`, `docs/ops_schemas.json`.

## License

MIT — see [LICENSE](LICENSE).