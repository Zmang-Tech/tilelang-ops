# Changelog

All notable changes to **TachyonOps (超光算子库)** are documented in this file. The project follows a
`MAJOR.MINOR.PATCH` version scheme; operator package versions are tracked in `tachyon_ops/_version.py` and
`ops_manifest.json`.

## [Unreleased]

### Performance iteration (post-0.2.1)

Optimises the worst canonical-config regressions while keeping operator semantics, strict-FP32 precision and CANN lowering intact. Package version remains 0.2.1 until a release is cut.

- **Padding backward** (`tachyon_reflection_pad{1,2,3}d_backward`, `tachyon_replication_pad{1,2,3}d_backward`): replaced the full output-gradient scan with inverse-coordinate candidates / per-axis intervals; supports asymmetric, zero and negative padding and non-contiguous gradients, with static-window unrolling on small 1-D/2-D replication windows and a single-loop CANN path.
- **Index fill** (`tachyon_index_fill`, `tachyon_index_fill_`): cached descriptors, compiled launchers, and per-device scratch buffers; added ATen-compatible negative-index wrapping and copy-back for non-contiguous in-place tensors.
- **Adaptive max pooling** (`tachyon_adaptive_max_pool{2,3}d`, `_backward`): forward iterates only the active pooling window; backward scans only output windows that can contain the input position.
- **Grid sampler backward** (`tachyon_grid_sampler_{2,3}d_backward`): materialised coordinates/floors/fractions into local registers to eliminate repeated expression expansion; 32-thread blocks for tiny grids.
- **NLL loss** (`tachyon_nll_loss`, `tachyon_nll_loss_forward`, `tachyon_nll_loss2d_forward`): fused loss+reduction into a single kernel for small canonical targets while keeping the two-kernel plan for larger targets.
- **`tachyon_stack`**: fused equal-shape inputs (N<=8) into a single copy kernel.
- **`tachyon_upsample_nearest2d_backward`**: precomputed preimage ranges per input position with a full-scan fallback for large ranges.

**Measured (RTX A5000, strict FP32, canonical configs, snapshot 2026-12-31 14:54 +0800):** all-operator regression 578 comparable, **432 faster (74.7%)**, 22 ties, 124 slower (146 not faster; previously 422/578, 73.0%, 156 not faster); geometric mean **1.3033×** (was 1.2591×), median **1.1428×** (was 1.1351×); CUDA-graph 421 wins / 113 losses (median 1.15×), wall-clock 11 wins / 11 losses (median 0.96×). Key flips: `reflection_pad2d_backward` 0.31→1.32×, `reflection_pad3d_backward` 0.08→0.94×, `replication_pad3d_backward` 0.30→1.03×, `index_fill` 0.33→1.75×, `index_fill_` 0.12→1.00×, `adaptive_max_pool3d` 0.47→1.64×, `grid_sampler_3d_backward` 0.22→1.22×, `grid_sampler_2d_backward` 0.62→1.20×, `nll_loss` 0.67→1.04×, `stack` 0.75→1.16×, `upsample_nearest2d_backward` 0.58→0.89×.
**Verification:** 705/705 CUDA numeric PASS and 705/705 CANN lowering PASS (`./test_ops.sh --jobs 8`), 705/705 compile verification on both backends (`./build.sh --clean --jobs 8`); custom 32-config padding-backward, multi-shape index-fill, adaptive-pool, grid-sampler, NLL/stack and nearest-upsample checks pass.
**Remaining gaps (not claimed faster in every case):** 2-D/N-D/real FFT direct-DFT fallback (0.30–0.91×), split/unbind/chunk copy kernels vs PyTorch views (0.21–0.32×), allocation/view metadata ops (~0.49–0.53×), host-synchronising dynamic-shape wall ops (`nonzero`, `masked_select`, `repeat_interleave`), batch-norm backward (0.68–0.86×), and a few near-parity kernels; see `performance/README.md` limitations and the boundary notes in each kernel.

## [0.2.1] — 2026-12-31

Patch release publishing the refreshed metadata/documentation as a new PyPI version. **No operator, kernel or
performance behaviour changed**; benchmark JSON snapshots remain those recorded with 0.2.0 (identical kernels).

### Added

- **Committed project documentation**: the developer guide (`docs/DEV_GUIDE.md`), operator catalog
  (`docs/OPERATOR_CATALOG.md`), verification report (`docs/VERIFICATION.md`), operator list (`docs/OPS.md`) and
  operator schemas (`docs/ops_schemas.json`) are tracked in Git. `README.md`/`README_zh.md` link to them;
  `.gitignore` whitelists those five files while keeping the two local paradigm reference notes ignored.
- **PyPI releases**: `tachyon_ops` 0.2.0 (wheel sha256 `e9c7d960…cedb138f`) and 0.2.1 are published at
  <https://pypi.org/project/tachyon-ops/> (`pip install tachyon_ops`); README/README_zh and the performance atlas
  README show the PyPI install command alongside the local wheel/editable installs.

### Changed

- **Version**: `0.2.1` in `tachyon_ops/_version.py`, `ops_manifest.json` and generated docs; tag `v0.2.1`, GitHub
  Release `v0.2.1` with attached `dist/tachyon_ops-0.2.1-py3-none-any.whl`.
- **Package metadata**: author contact `xiaoteng@zmang-tech.com.cn`; wheel long description refreshed from the latest
  README (committed docs links and PyPI install instructions).
- **Docs**: README/README_zh, performance atlas README, developer guide, operator list and paradigm docs updated to
  0.2.1; verification re-run: 705/705 CUDA + 705/705 CANN PASS, build 705/705 on both backends.

## [0.2.0] — 2026-12-31

The first TachyonOps-branded release (`tilelang-tachyon-ops`, branch `ops-v001`, tag `v0.2.0`). It rebrands the
705-operator dual-backend CUDA/CANN library, gives every operator a canonical `tachyon_<op>` name, ships a
`tachyon_ops` Python package/wheel with declared runtime dependencies, and refreshes the strict-FP32 performance atlas
and verification snapshot.

### Added

- **TachyonOps package** `tachyon_ops` with `tachyon_ops.__version__ == "0.2.0"`, brand/version metadata and naming
  helpers in `tachyon_ops/naming.py` (`BRAND_NAME`, `BRAND_NAME_ZH`, `PACKAGE_NAME`, `REPO_NAME`, `OP_PREFIX`,
  `prefix_op_name`, `strip_op_prefix`, `is_prefixed_op_name`).
- **Packaging** via `pyproject.toml` (setuptools): builds `dist/tachyon_ops-0.2.0-py3-none-any.whl` with runtime
  dependencies declared in the wheel metadata (`torch>=2.0`, `tilelang>=0.1.16`, `numpy>=1.24`), so
  `pip install dist/tachyon_ops-0.2.0-py3-none-any.whl` installs them automatically. Optional `bench`/`dev` extras
  provide `matplotlib>=3.7` and `pillow>=9` for the performance scripts. Adds the `tachyon-ops` console script
  (`tachyon-ops --list` lists the 705 canonical operators).
- **`CHANGELOG.md`** (this file) and an **Installation** section in `README.md` / `README_zh.md` covering wheel install,
  editable/dev install (`pip install -e .`), version check, plotting extras and the `tachyon-ops` CLI.
- **Lazy operator loading**: `tachyon_ops.list_names()`, `get_case()`, `all_cases()` and `run_op()` load the 705
  operator cases on first use, so the wheel works with a plain `import tachyon_ops`.
- **Refreshed performance atlas** from the latest strict-FP32 runs on NVIDIA RTX A5000:
  - Tuned suite (`performance/results.json`, 54 measurements, 2026-12-31 11:02:27 +0800): `tachyon_mm` 1.00–1.21×
    (1.21 / 1.00 / 1.01 / 1.08 / 1.10×; 14.17 vs 13.12 TFLOPS at 1024³), `tachyon_bmm` 1.18–4.16×, `tachyon_conv2d`
    1.44 / 1.18 / 1.21× at BS=1/2/4 and 0.87 / 0.84× at BS=8/16, `tachyon_native_layer_norm` 1.60–2.32×, `tachyon_sum`
    1.01–1.50× (1198 GB/s at 4K rows), `tachyon_fft_fft` 18/18 points faster (1.02–1.47×), elementwise
    `tachyon_add`/`tachyon_gelu`/`tachyon_exp` 0.94–1.04× parity.
  - All-operator canonical regression (`performance/all_ops_results.json`, 705 operators, 2026-12-31 11:04:20 +0800):
    578 comparable, **422 faster (73.0%)**, 24 exact ties and 132 slower (156 not faster in total); geomean **1.26×**
    (1.2591), median **1.14×** (1.1351); 556 CUDA-graph timed and 22 wall-clock timed (9 wins / 13 losses, median 0.77×); 127 excluded (49 host/meta,
    63 special CPU references, 14 other CPU references, 1 shape-mutating op).
  - All seven charts regenerated with TachyonOps titles and canonical `tachyon_*` labels; `performance/README.md`
    rewritten from the fresh JSON snapshots (methodology, per-family tables, all-ops breakdown, limitations, files table).
- **Documentation** updates: rebranded `README.md` and `README_zh.md`; refreshed `docs/DEV_GUIDE.md`; TachyonOps
  0.2.0 notes and `tachyon_*` examples in `docs/TileLang算子编写范式.md` and `docs/AscendC算子编写范式.md`; local
  generated docs (`VERIFICATION.md`, `OPERATOR_CATALOG.md`, `OPS.md`) updated with TachyonOps headers and the
  ATen → `tachyon_<op>` mapping; these project docs are now committed under `docs/` (see Unreleased).

### Changed

- **Brand**: TileLang Operators → **TachyonOps** (English) / **超光算子库** (Chinese).
- **Repository**: renamed to <https://github.com/Zmang-Tech/tilelang-tachyon-ops> (branch `ops-v001`, tag `v0.2.0`).
- **Operator names**: all 705 registered operators now use canonical `tachyon_<op>` names in the registry, manifest,
  runner output, generated entrypoints and performance records (e.g. `tachyon_add`, `tachyon_mm`, `tachyon_bmm`,
  `tachyon_conv2d`, `tachyon_native_layer_norm`, `tachyon_sum`, `tachyon_fft_fft`, `tachyon_logsumexp`). ATen/PyTorch
  names without the prefix remain the reference/base names; bare names are accepted as convenience aliases in
  `get_case`, `run_op` and `--ops`, while canonical docs/API use `tachyon_<op>`.
- **Per-operator entrypoints**: `src/<op>/<op>.py` → `src/tachyon_<op>/tachyon_<op>.py`; `src/<op>/test_<op>.py` →
  `src/tachyon_<op>/test_tachyon_<op>.py`.
- **Build artifacts**: `build/<op>/<backend>/<op>.{cu,so}` → `build/tachyon_<op>/<backend>/tachyon_<op>.{cu,so}`
  (plus `tachyon_<op>_host.c`, `kernel_meta.json`, and the `build/tachyon_<op>/test_tachyon_<op>` launcher).
- **Runner/CLI**: `python -m tachyon_ops.runner --ops tachyon_add --backend both`; `tachyon-ops` is the console entry
  point for the same runner.
- **Performance narrative**: numbers in READMEs and chart notes now come from the 2026-12-31 11:02 tuned snapshot and
  11:04 all-ops snapshot; elementwise parity is 0.94–1.04×, FFT is 18/18 wins (1.02–1.47×), and `tachyon_conv2d` at
  BS=8/16 is 0.87 / 0.84×. Limitations now also note the isolated `tachyon_acos_` canonical outlier (0.16×),
  `tachyon_stack` (0.75×), `tachyon_fft_rfft` (0.87×), linalg (20/21 wins) and matmul (16/17; `tachyon_addmm_` tie).

### Verification

- CUDA numeric verification: **705 / 705 PASS** on NVIDIA RTX A5000 (sm_86) against PyTorch 2.11 ATen references.
- CANN source-lowering verification: **705 / 705 PASS** (`target=ascend`, all device kernels; NPU execution available
  via `./test_ops.sh --backend cann --cann-mode run` on an Ascend host with `torch_npu`).
- Compile verification: **705 / 705 PASS** on both backends (CUDA `.so` + host/device source; AscendC `.cu` sources),
  12–35 s with 8 shards warm/cold.
- Coverage: 705 operators in 12 families (656 TileLang device-kernel operators + 49 host/meta operators).

### Migration notes

- Replace `tilelang_ops` imports with `tachyon_ops`; `from tachyon_ops.registry import get_case, run_op` and
  `import tachyon_ops` are sufficient (lazy loading).
- Prefer canonical `tachyon_<op>` names in scripts and configs. Bare ATen names (e.g. `add`) still resolve via the alias
  path; per-op directories and build artifacts use the prefixed names.
- Install with `pip install dist/tachyon_ops-0.2.0-py3-none-any.whl` (dependencies resolved automatically) or
  `pip install -e .`; for the performance scripts also install the plotting extras (`pip install -e ".[bench]"` or
  `pip install matplotlib Pillow`).

## Earlier snapshots

This is the first public TachyonOps-branded release. Earlier `ops-v001` previews under the previous project name are
superseded by 0.2.0.
