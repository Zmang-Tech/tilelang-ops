# TachyonOps — Dual-Backend (CUDA + CANN) Operator Library

**English** | [简体中文](README_zh.md)

> **TachyonOps (超光算子库)** · Repository: <https://github.com/Zmang-Tech/tilelang-tachyon-ops> · PyPI: <https://pypi.org/project/tachyon-ops/> · Branch **`ops-v001`** · Version **0.2.1** (tag **`v0.2.1`**).
> Implements **all 705 ATen base operators** under canonical `tachyon_<op>` names with TileLang kernels that target both **NVIDIA CUDA** and **Huawei Ascend CANN**.

## What is in this release

- **705 / 705** ATen operators (12 families) implemented and registered from `ops_manifest.json` under canonical **`tachyon_<op>`** names (for example `tachyon_add`, `tachyon_mm`, `tachyon_bmm`, `tachyon_conv2d`, `tachyon_native_layer_norm`, `tachyon_sum`, `tachyon_fft_fft`, `tachyon_logsumexp`). ATen/PyTorch names without the prefix are only the reference/base names; bare names are accepted as convenience aliases by `get_case`, `run_op` and `--ops`, while canonical docs and APIs use `tachyon_<op>`.
- **CUDA backend**: every operator was compiled and executed on a local **NVIDIA RTX A5000 (sm_86)** and numerically verified against PyTorch 2.11 ATen references (shape, dtype, values).
- **CANN backend**: every device kernel is generated from a shared TileLang macro and lowered to **AscendC** source through TileLang's Ascend pipeline. On an Ascend host with CANN `bisheng` and `torch_npu`, the same tests execute on NPU (`./test_ops.sh --backend cann --cann-mode run`).
- **Per-operator entrypoints**: `src/tachyon_<op>/tachyon_<op>.py` (`build_kernel(config=None, backend=...)`) and `src/tachyon_<op>/test_tachyon_<op>.py`; build artifacts are `build/tachyon_<op>/<backend>/tachyon_<op>.{cu,so}` plus the `build/tachyon_<op>/test_tachyon_<op>` launcher.
- **Packaging & install**: published on PyPI as [`tachyon-ops` 0.2.1](https://pypi.org/project/tachyon-ops/) (`pip install tachyon_ops`). `pyproject.toml` (setuptools) builds the wheel `dist/tachyon_ops-0.2.1-py3-none-any.whl`. Runtime dependencies (`torch`, `tilelang`, `numpy`) are declared in the wheel metadata and installed automatically by pip; a `tachyon-ops` console script is included. See [Installation](#installation).
- **Verification & build scripts**: `test_ops.sh` (full numeric + lowering verification) and `build.sh` (compile verification producing CUDA `.so` libraries and AscendC sources).
- **Tuned kernels + performance atlas**: family-level CUDA optimizations (tiled GEMM, implicit-GEMM convolution, vectorized elementwise, warp-level reductions / fused layer norm, radix FFT) measured by a 54-point benchmark suite and a 705-operator canonical regression; charts, methodology and raw data are in [`performance/`](performance/README.md).
- **Documentation**: bilingual README, [CHANGELOG.md](CHANGELOG.md), the [`performance/`](performance/README.md) atlas README, and the project docs committed under [`docs/`](docs/): the [developer guide](docs/DEV_GUIDE.md), [operator catalog](docs/OPERATOR_CATALOG.md), [verification report](docs/VERIFICATION.md), [operator list](docs/OPS.md) and operator schemas ([ops_schemas.json](docs/ops_schemas.json)).

### Verification snapshot (v0.2.1)

| Check | Result |
| :--- | :--- |
| `./test_ops.sh --jobs 8` — operators covered | **705 / 705** (656 TileLang device-kernel ops + 49 host/meta ops) |
| CUDA numeric verification (RTX A5000, sm_86, PyTorch 2.11 ATen references) | **705 / 705 PASS**, 0 failures (12–35 s with 8 shards, warm/cold) |
| CANN source-lowering verification (`target=ascend`, all device kernels) | **705 / 705 PASS**, 0 failures |
| `./build.sh --jobs 8` — compile verification | **705 / 705 PASS** on both backends: CUDA `.so` + host/device source, AscendC `.cu` sources |

The per-operator verification report ([`docs/VERIFICATION.md`](docs/VERIFICATION.md)) and canonical test cases ([`docs/OPERATOR_CATALOG.md`](docs/OPERATOR_CATALOG.md)) are generated from these reports and committed to Git; regenerate them after re-running the verification/build scripts.

### Performance atlas (RTX A5000, strict FP32)

This release adds family-level CUDA optimizations on top of the 705-operator library: shared-memory tiled GEMM with register accumulation, implicit-GEMM convolution with a shared halo, vectorized 128-bit elementwise kernels, warp-level reductions with a fused layer norm, radix-2/4/8 FFT, single-kernel `cat`, and host-side PrimFunc caching. Measurements use CUDA-graph replay (GPU kernel time, host overhead excluded), interleaved paired medians, and TF32 disabled on both sides.

All numbers below come from the **latest strict-FP32 run**: the tuned suite in [`performance/results.json`](performance/results.json) (54 measurements, snapshot **2026-12-31 11:02 +0800**) and the all-operator regression in [`performance/all_ops_results.json`](performance/all_ops_results.json) (705 operators, snapshot **2026-12-31 14:54 +0800**). Statistics separate CUDA-graph timing, wall-clock timing and excluded operators.

- **`tachyon_mm`**: 1.21 / 1.00 / 1.01 / 1.08 / 1.10× vs cuBLAS from 128³ to 1024³; **14.17 TFLOPS** at 1024³ (cuBLAS 13.12).
- **`tachyon_bmm` / `tachyon_conv2d` (BS=1…16)**: `tachyon_bmm` is 1.18–4.16× faster at every batch size; `tachyon_conv2d` is 1.44 / 1.18 / 1.21× faster at BS=1/2/4 and 0.87 / 0.84× at BS=8/16 (cuDNN remains ahead there).
- **Elementwise (`tachyon_add` / `tachyon_gelu` / `tachyon_exp`, 1M–64M)**: matches PyTorch within 0.94–1.04×; at 64M elements all three kernels are HBM-bandwidth bound at ~628–637 GB/s, while the 1M working set fits partly in L2 (~676–766 GB/s). The 0.94× point is `tachyon_add` at 16M.
- **`tachyon_native_layer_norm` / `tachyon_sum` / `tachyon_fft_fft`**: layer norm 1.84 / 1.79 / 1.60 / 2.09 / 2.32× at BS=1/2/4/8/16; sum 1.50 / 1.03 / 1.01 / 1.01× from 4K to 64K rows (1198 GB/s at 4K rows); `tachyon_fft_fft` wins at all 18 measured points (1.02–1.47× vs cuFFT).
- **Post-0.2.1 performance iteration**: padding backward gathers inverse coordinates/intervals (`tachyon_reflection_pad2d_backward` 0.31→1.32×, `tachyon_reflection_pad3d_backward` 0.08→0.94×, `tachyon_replication_pad3d_backward` 0.30→1.03×), `index_fill`/`index_fill_` cache launchers and scratch buffers (0.33→1.75× / 0.12→1.00×), adaptive max pooling iterates only active windows (`tachyon_adaptive_max_pool3d` 0.47→1.64×), grid-sampler backward materialises coordinates (3-D 0.22→1.22×, 2-D 0.62→1.20×), NLL forward fuses its reduction (0.67→1.04×), `stack` fuses its copies (0.75→1.16×), and `upsample_nearest2d_backward` uses preimage ranges (0.58→0.89×).
- **All-operator canonical regression (705 ops)**: 578 comparable, **432 faster (74.7%)**, 22 exact ties and 124 slower (146 not faster in total); geometric mean **1.30×**, median **1.14×**; 556 operators are CUDA-graph timed (421 wins / 113 losses, geomean 1.32×, median 1.15×) and 22 wall-clock timed (11 wins / 11 losses, median 0.96×; host overhead included), with 127 excluded as host/meta (49), CPU-reference (63 special + 14 other), or shape-mutating (1).

![GEMM (tachyon_mm) throughput and latency scaling](performance/mm_tflops_scaling.png)

*GEMM (`tachyon_mm`): shared-memory tiling + TM×TN register accumulation + `T.Pipelined` copies; 1.00–1.21× across 128³–1024³, 14.17 vs 13.12 TFLOPS at 1024³.*

![Batch-size scaling for tachyon_bmm and tachyon_conv2d](performance/batch_size_scaling.png)

*Batch-size scaling: tuned `tachyon_bmm` (1.18–4.16×) and shared-halo implicit-GEMM `tachyon_conv2d` (1.44 / 1.18 / 1.21× for BS=1/2/4; 0.87 / 0.84× at BS=8/16).*

![Elementwise memory bandwidth and latency](performance/elementwise_bandwidth.png)

*Elementwise: 128-bit vectorized loads/stores with grid-stride tails, matching PyTorch at 0.94–1.04×; HBM-bound at ~628–637 GB/s at 64M elements.*

![Numerical precision vs PyTorch/ATen reference](performance/precision_summary.png)

*Numerical precision (strict FP32): the nine precision picks stay within normal FP32 rounding — largest picked error is max_abs 9.92e-5 / rel_l2 4.46e-7 (`tachyon_mm` 512³); `tachyon_fft_fft` spans max_abs 2.4e-6–3.83e-5; `tachyon_add`, `tachyon_exp` and `tachyon_bmm` are exact at the 1e-10 floor.*

![native_layer_norm and sum scaling](performance/norm_reduce_scaling.png)

*One warp per row with vectorized loads and warp-shuffle reductions: fused `tachyon_native_layer_norm` (1.60–2.32×) and `tachyon_sum` (1.01–1.50×, 1198 GB/s at 4K rows).*

![FFT latency vs length and batch size](performance/fft_scaling.png)

*Warp-shuffle radix-2 FFT for N≤128 and shared-memory Stockham radix-4/8 for N=256–1024; all 18 points faster than cuFFT (1.02–1.47×).*

![All-operator canonical regression by family](performance/all_ops_regression.png)

*All-operator canonical regression: per-family geomean speed-up and distribution over 578 comparable operators (22 exact ties; 146 not faster).*

**Not every operator is faster**: 2-D/N-D and real FFT transforms that miss the radix path still use the direct-DFT fallback (0.30–0.91×; `tachyon_fft_rfft` 0.91×), split/unbind/chunk style ops that materialise PyTorch views with copy kernels remain at 0.21–0.32×, empty/allocation metadata ops (`tachyon_empty*` ~0.49–0.53×) and `tachyon_positive` 0.48× / `tachyon_unfold` 0.49× launch a kernel where PyTorch only allocates or returns a view, dynamic-shape host-synchronising wall-clock ops (`tachyon_nonzero` 0.11×, `tachyon_masked_select` 0.18×, `tachyon_repeat_interleave` 0.30×) are dominated by dispatch/sync overhead, batch-norm backward variants are 0.68–0.86×, and `tachyon_upsample_nearest2d_backward` (0.89×) and `tachyon_reflection_pad3d_backward` (0.94×) remain slightly below parity. Of the 22 wall-clock-timed operators, 11 win and 11 lose (median 0.96×) because host overhead is included. See the limitations section of [`performance/README.md`](performance/README.md) for the full list.

The full atlas — methodology, optimization notes by family, result tables for all seven charts, the complete 705-operator breakdown, limitations and reproduce commands — is in [`performance/README.md`](performance/README.md).

### Operator families

Operator names below use the canonical `tachyon_<op>` form; the bare name (e.g. `add` for `tachyon_add`) is the ATen base name accepted as an alias.

| Group | Ops | Scope |
| :--- | ---: | :--- |
| `elementwise` | 251 | unary / binary / ternary formulas (`tachyon_add`, `tachyon_gelu`, `tachyon_exp`, ...), activations, in-place `_` variants, comparisons, bitwise/logical, backward elementwise |
| `special` | 63 | special functions (Airy, Bessel, Chebyshev/Hermite/Laguerre/Legendre polynomials, ndtr/ndtri, zeta, entr, erfcx, gamma/digamma/polygamma, incomplete gamma), complex helpers |
| `reduction` | 48 | reductions/scans (`tachyon_sum`, `tachyon_mean`, `tachyon_std`, `tachyon_var`, `tachyon_norm`, `tachyon_logsumexp`, `tachyon_cumsum`, `tachyon_cumprod`, `tachyon_cummax`/`tachyon_cummin`, `tachyon_argmax`/`tachyon_argmin`, `tachyon_amax`/`tachyon_amin`/`tachyon_aminmax`), sorting (`tachyon_sort`, `tachyon_topk`, `tachyon_kthvalue`, `tachyon_median`, `tachyon_mode`), `tachyon_histc`, `tachyon_bincount`, `tachyon_searchsorted`, `tachyon_bucketize`, `tachyon_isin`, `tachyon_segment_reduce`, `tachyon_pdist`/`tachyon_pairwise_distance`, `tachyon_unique_*` |
| `matmul` | 17 | `tachyon_mm`, `tachyon_bmm`, `tachyon_matmul`, `tachyon_mv`, `tachyon_dot`, `tachyon_vdot`, `tachyon_addmm`, `tachyon_addbmm`, `tachyon_baddbmm`, `tachyon_addmv`, `tachyon_addr`, `tachyon_linear` (+`_backward`) |
| `linalg` | 21 | Cholesky family, `tachyon_linalg_inv_ex`, LU/LDL factor & solve, QR, Householder product, `tachyon_ormqr`, SVD, `tachyon_linalg_eig`/`tachyon_linalg_eigvals`, triangular solve, matrix exponential, cross product |
| `fft` | 22 | `tachyon_fft_fft`/`tachyon_fft_ifft`/`tachyon_fft_rfft`/`tachyon_fft_irfft`/`tachyon_fft_hfft`/`tachyon_fft_ihfft` 1-D/2-D/N-D, `tachyon_fft_fftshift`/`tachyon_fft_ifftshift`, `tachyon_stft`/`tachyon_istft` |
| `spatial` | 53 | `tachyon_conv2d`/`tachyon_convolution` (+`_backward`), `tachyon_im2col`/`tachyon_col2im`, 2-D/3-D pooling (+backward), adaptive/max-unpool/fractional pooling, reflection/replication/constant pads, upsampling, grid samplers, affine grid, channel/pixel shuffle, unfold |
| `nn` | 37 | native/cudnn/miopen batch norm (+backward), layer norm, group norm, embedding, BCE/MSE/SmoothL1/Huber/soft-margin/hinge/margin/multi-margin/NLL losses (+backward), log-sigmoid, GLU |
| `random` | 31 | `tachyon_rand`/`tachyon_randn`/`tachyon_randint`/`tachyon_randperm`, uniform/normal/cauchy/exponential/geometric/log-normal/Poisson/bernoulli/multinomial, dropout family, RReLU-with-noise |
| `indexing` | 66 | `tachyon_cat`/`tachyon_stack`/`tachyon_split`/`tachyon_unbind`/`tachyon_unsafe_chunk`, gather/scatter/index_* families, masked ops, `tachyon_diag`/`tachyon_diagonal`/`tachyon_tril`/`tachyon_triu`, `tachyon_nonzero`, `tachyon_repeat`, `tachyon_flip`/`tachyon_roll`/`tachyon_rot90`, `tachyon_take`, `tachyon_tensor_split` |
| `meta` | 87 | creation/fill/copy/cast (`tachyon_zeros`, `tachyon_ones`, `tachyon_full`, `tachyon_arange`, `tachyon_linspace`, `tachyon_logspace`, `tachyon_eye`, `tachyon_clone`, `tachyon_copy_`, `tachyon_to`, `tachyon_fill_`, `tachyon_zero_`, `tachyon_new_*`), views/layout/metadata (`tachyon_view`, `tachyon_reshape`, `tachyon_permute`, `tachyon_transpose`, `tachyon_expand`, `tachyon_squeeze`, `tachyon_unsqueeze`, `tachyon_as_strided`, `tachyon_size`, `tachyon_stride`, `tachyon_numel`, `tachyon_is_*`, `tachyon_sym_*`, `tachyon_item`, ...) |
| `rnn` | 9 | `tachyon_gru`, `tachyon_lstm`, `tachyon_rnn_relu`, `tachyon_rnn_tanh`, plus legacy/quantized RNN entrypoints |

## Quick start

### Requirements

- Linux, Python 3.10+
- PyTorch 2.11 (tested: `2.11.0+cu130`) and TileLang `0.1.16`
- CUDA toolkit + an NVIDIA GPU for runtime verification (tested on RTX A5000, `sm_86`)
- Optional Ascend host: CANN toolkit (`bisheng`) + `torch_npu` for NPU execution
- Extra plotting dependencies (`matplotlib`, `Pillow`) for the performance scripts; they are not runtime dependencies.

### Installation

```bash
# From PyPI (published 0.2.1; PyPI displays the project as tachyon-ops):
# pip resolves and installs the runtime dependencies declared in the wheel metadata.
pip install tachyon_ops

# Or from the repository root: install the built wheel (same artifact):
pip install dist/tachyon_ops-0.2.1-py3-none-any.whl

# Editable / development install from the checkout:
pip install -e .

# Add plotting extras (matplotlib, Pillow) for performance scripts:
pip install -e ".[bench]"     # or: pip install matplotlib Pillow
```

Verify the installation and the console script:

```bash
python -c "import tachyon_ops; print(tachyon_ops.__version__)"   # 0.2.1
tachyon-ops --list                                               # 705 canonical tachyon_<op> names
```

`tachyon-ops` is the console entry point for `python -m tachyon_ops.runner`. The repository can also be used directly from its checkout without installation: the helper scripts and generated entrypoints locate the Python environment and add the repository root to `sys.path` themselves. Rebuild the wheel after changing packaging metadata with `./scripts/build_wheel.sh` (output: `dist/tachyon_ops-0.2.1-py3-none-any.whl`).

### Verify all 705 operators

```bash
cd tilelang-tachyon-ops

# Full verification: CUDA numeric tests + CANN source lowering, parallel shards
./test_ops.sh

# Equivalent explicit form
python -m tachyon_ops.runner --backend both --json logs/verify/report.json

# Subsets / options (canonical tachyon_<op> names; bare ATen names are accepted aliases)
./test_ops.sh --backend cuda --jobs 8
./test_ops.sh --ops tachyon_add,tachyon_abs,tachyon_conv2d
./test_ops.sh --group reduction,special
./test_ops.sh --cann-mode run                   # run on Ascend NPU (needs torch_npu)
```

`test_ops.sh` first checks that all 705 manifest operators are registered and that generated `src/` entrypoints are up to date, then launches parallel shards and writes `logs/verify/report.json`. The committed verification report ([`docs/VERIFICATION.md`](docs/VERIFICATION.md)) is generated from that JSON with:

```bash
python scripts/make_verification_doc.py logs/verify/report.json --build-report logs/build/report.json
```

### Compile verification

```bash
./build.sh                       # compile CUDA .so + lower AscendC sources for all ops
./build.sh --backend cuda --jobs 8
./build.sh --ops tachyon_add,tachyon_mm --backend both
./build.sh --clean               # remove build/ first
```

Artifacts:

```
build/tachyon_<op>/cuda/tachyon_<op>.cu, tachyon_<op>_host.c, tachyon_<op>.so, kernel_meta.json
build/tachyon_<op>/cann/tachyon_<op>.cu        # AscendC source (compiled to .so when bisheng is available)
build/tachyon_<op>/test_tachyon_<op>           # generated per-op launcher
logs/build/report.json
```

Composed operators may emit additional per-kernel files with `_k1`, `_k2`, ... suffixes.

### Single-operator test entrypoints

```bash
python src/tachyon_add/test_tachyon_add.py --backend cuda
# or the generated launcher after ./build.sh:
./build/tachyon_add/test_tachyon_add --backend cuda
./build/tachyon_gelu/test_tachyon_gelu --backend both --json logs/gelu.json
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
import tachyon_ops
from tachyon_ops.registry import get_case, run_op

print(tachyon_ops.__version__)      # "0.2.1"
print(len(tachyon_ops.list_names()))  # 705 canonical names, e.g. "tachyon_abs"

# Run with the operator's canonical test configuration:
y = run_op("tachyon_abs", "cuda")

# Or drive an operator with explicit inputs:
x = torch.randn(1024, device="cuda")
y = run_op("tachyon_abs", "cuda", inputs={"self": x})

# get_case accepts canonical names; bare ATen names are convenience aliases:
case = get_case("tachyon_add")       # get_case("add") resolves to the same case
```

Operator cases are loaded lazily on the first `list_names()`, `get_case()`, `all_cases()` or `run_op()` call (an explicit `import tachyon_ops.ops` also works). Each `OpCase` exposes `make_inputs`, `reference`, `impl` and `build_kernels`; see the [developer guide](docs/DEV_GUIDE.md). Naming constants and helpers (`BRAND_NAME`, `PACKAGE_NAME`, `prefix_op_name`, `strip_op_prefix`, ...) live in `tachyon_ops/naming.py`.

## Design

### Shared TileLang macro, two code generators

Every device operator is written **once** as a TileLang compute body using the common math API. A backend-specific wrapper emits:

- **CUDA**: `with T.Kernel(grid, threads=threads) as bx: for tid in T.Parallel(threads): ...`
- **CANN**: `with T.Kernel(grid) as bx: with T.SimtVF(threads=threads): for tid in T.Parallel(threads): ...`

The compute body uses the fixed **8-input + 4-output flat slot** model (`tachyon_ops/flat.py`): all tensors are passed as 1-D contiguous buffers; unused slots are tiny dummy buffers. This covers unary/binary/ternary operators, reduction outputs, multi-output operators (e.g. `max_pool*_with_indices`, `native_batch_norm`, `frexp`), and backward operators without per-op signature plumbing.

- Elementwise operators are declared in tables (`tachyon_ops/ops/elementwise_*.py`) and generated by `tachyon_ops/elementwise_core.py` with automatic broadcasting, dtype handling, in-place support, and multi-output support.
- Complex operators use interleaved real views (`torch.view_as_real` / `torch.view_as_complex`) so they run on both CUDA and Ascend float pipelines.
- Random operators use TileLang's Philox RNG (`T.rng_init` / `T.rng_rand` / `T.rng_rand_float`) with deterministic seeds.
- Composed operators (e.g. RNN cells, FFT over multiple dimensions, implicit matrix assembly) are built from TileLang kernels; `build_kernels()` returns every PrimFunc so CANN lowering verifies all of them.
- Pure metadata/view operators (`size`, `stride`, `view`, `permute`, `is_*`, ...) use host-side PyTorch view semantics (`cann_mode="host"`); all creation/fill/copy/cast and compute operators use TileLang kernels.
- Every operator is registered under its canonical `tachyon_<op>` name; registration helpers normalise bare ATen base names through `tachyon_ops.naming.prefix_op_name`. The generated `src/tachyon_<op>` entrypoints and `ops_manifest.json` use the same canonical names.

### Repository layout

```
tachyon_ops/
  __init__.py           # brand/version metadata and registry exports
  _version.py           # __version__ = "0.2.1"
  naming.py             # TachyonOps naming constants and tachyon_* helpers
  common.py             # backend targets, lowering/compilation cache, dtype & tensor helpers
  flat.py               # fixed 8-in/4-out flat kernel wrapper for CUDA + CANN
  registry.py           # OpCase registry and comparison utilities
  runner.py             # `python -m tachyon_ops.runner` / `tachyon-ops` verification CLI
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
src/tachyon_<op>/tachyon_<op>.py       # generated per-op entrypoint (build_kernel)
src/tachyon_<op>/test_tachyon_<op>.py  # generated per-op test entrypoint
scripts/                # manifest/coverage/src generation, build driver, wheel, report tools
performance/            # benchmark harnesses, results.json, all_ops_results.json, 7 charts + README
build.sh                # compile verification script
test_ops.sh             # full verification script
pyproject.toml          # setuptools packaging for tachyon_ops 0.2.1
CHANGELOG.md            # release history
ops_manifest.json       # 705 canonical tachyon_<op> operators -> family mapping
docs/                   # committed project docs: DEV_GUIDE.md, OPERATOR_CATALOG.md, VERIFICATION.md, OPS.md, ops_schemas.json
# local-only (not committed, listed in .gitignore):
# docs/TileLang算子编写范式.md, docs/AscendC算子编写范式.md  # local paradigm reference notes
# build/ logs/ outputs/ # build artifacts and reports (the wheel is built into dist/)
```

## Verification methodology

| Check | How |
| :--- | :--- |
| CUDA correctness | Each operator creates deterministic inputs, runs the ATen reference on cloned inputs, runs the TileLang implementation on CUDA, and compares shape, dtype and values (`rtol/atol` by dtype; exact for bool/integer). |
| CANN adaptation | `build_kernels(cfg, "cann")` is called for every operator and each PrimFunc is lowered with `tilelang.lower(..., target="ascend")`. The runner requires non-empty AscendC device source. When `torch_npu` is present, `--cann-mode run` executes the same numeric checks on NPU. |
| Compilation | `test_ops.sh` compiles every CUDA kernel through `tvm_ffi` in order to execute it; `build.sh` additionally exports per-op `.so` libraries and lowers/compiles all CANN kernels. |
| Stochastic ops | Deterministic seeds + property checks (range, dtype/shape, moments, mask statistics, permutation validity, formula invariants). |
| Ambiguous outputs | Eigen/SVD use invariant-based comparisons (sorted spectra, reconstruction `A V = V diag(lambda)` / singular values); tie/order-sensitive ops use deterministic inputs. |

The generated per-operator report and platform notes are kept in [`docs/VERIFICATION.md`](docs/VERIFICATION.md).

## Notes and limitations

- **CANN runtime on this host**: the development machine is a CUDA-only host without the CANN toolkit or `torch_npu`. CANN adaptation is therefore verified at the source-lowering level (every kernel produces AscendC code); NPU runtime execution should be re-run with `./test_ops.sh --backend cann --cann-mode run` on an Ascend host.
- **Vendor/legacy entrypoints** (`tachyon_cudnn_batch_norm*`, `tachyon_miopen_*`, `tachyon_mkldnn_rnn_layer*`, `tachyon_quantized_gru`/`tachyon_quantized_lstm`) implement the same mathematical contract as the native equivalent on the canonical test cases documented in the family modules; they do not dispatch to vendor libraries.
- **Random outputs** are statistically verified rather than compared bit-for-bit to PyTorch's RNG stream.
- **Performance (latest strict-FP32 run)**: family-level CUDA fast paths cover the compute-heavy workloads (`tachyon_mm`/`tachyon_bmm`/`tachyon_addmm`, `tachyon_conv2d`, contiguous elementwise, 18 reductions, forward layer norm, power-of-two 1-D complex FFT, `tachyon_cat`) plus the post-0.2.1 iteration on backward padding, index fill, adaptive pooling, grid-sampler backward, NLL, `stack` and nearest-upsample backward; CANN keeps the generic kernels and is not benchmarked. On the 705-operator canonical regression, 432 of 578 comparable operators are faster (geomean 1.30×, median 1.14×); known gaps include `tachyon_conv2d` at BS=8/16 (0.87 / 0.84×), 2-D/N-D and real FFT (0.30–0.91×), split/unbind/chunk ops (0.21–0.32×), allocation-only meta ops (~0.49–0.53×), dynamic-shape wall-clock ops, and batch-norm backward (0.68–0.86×). 22 graph-incompatible operators use wall-clock timing with host overhead included (11 wins / 11 losses, median 0.96×); 127 operators are excluded from the statistics (49 host/meta, 63 special with CPU references, 14 other CPU-reference ops, 1 shape-mutating op). See [`performance/README.md`](performance/README.md) for the honest breakdown.
- **Precision**: the tuned run is strict FP32 (TF32 disabled on both sides). Across all 54 tuned measurements, rel_l2 is at most 5.47e-7; the largest element-wise deviation is `tachyon_mm` at 1024³ with max_abs 1.98e-4 (9.92e-5 at 512³), which is normal FP32 accumulation-order difference; `tachyon_fft_fft` spans max_abs 2.4e-6–3.83e-5. Compare large accumulations with rel_l2 rather than element-wise max_abs.
- **Docs**: the developer guide, operator catalog, verification report, operator list and operator schemas are committed under [`docs/`](docs/); the two paradigm reference notes (`TileLang算子编写范式.md`, `AscendC算子编写范式.md`) remain workspace-local and are ignored by Git.
- No build artifacts from `build/`, `logs/` or `outputs/` are committed.

## References

- TileLang programming paradigm and operator layout: local `docs/TileLang算子编写范式.md` (not committed), `source_codes/tilelang` (`examples/`, `tilelang/language/`).
- Ascend C pipeline paradigm and CANN engineering conventions: local `docs/AscendC算子编写范式.md` (not committed), `source_codes/tilelang-ascend` (`examples/`, `docs/`, `tilelang/language/`).
- Spec-driven operator/test reference: `source_codes/TileOPs` (`src/tileops/_ops/`, `tests/`).
- Operator list and schemas: [`docs/OPS.md`](docs/OPS.md), [`docs/ops_schemas.json`](docs/ops_schemas.json).

## License

MIT — see [LICENSE](LICENSE).
