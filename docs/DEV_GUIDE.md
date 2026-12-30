# Developer Guide — TileLang Operator Library (CUDA + CANN)

## 1. Mission

This repository implements **all 705 ATen base operators listed in `docs/OPS.md`** with
TileLang kernels that target both **NVIDIA CUDA** and **Huawei Ascend CANN**.
Operators are grouped in `ops_manifest.json` (12 families, 705 entries).
`docs/ops_schemas.json` contains the canonical ATen schema of every operator (the
primary overload is the one listed first in `docs/OPS.md`).

## 2. Layout and ownership

```
tilelang_ops/
  common.py             # backend targets, lowering, dtype and tensor helpers  [CORE]
  flat.py               # fixed 8-input + 4-output slot flat kernel wrapper  [CORE]
  registry.py           # OpCase dataclass, CASES registry, comparisons       [CORE]
  runner.py             # `python -m tilelang_ops.runner` verification CLI    [CORE]
  elementwise_core.py   # declarative elementwise family builder              [CORE]
  ops/                  # auto-discovered operator modules / packages
  ops/elementwise.py    # reference example (unary/binary/ternary)
src/<op>/<op>.py        # generated per-op entrypoints (`build_kernel`)
src/<op>/test_<op>.py   # generated per-op test entrypoints
test_ops.sh             # full verification script
build.sh                # compile verification script
```

**Do not edit core files or another group's files.** Put your implementation in
`tilelang_ops/ops/<group>/__init__.py` (and submodules), or `tilelang_ops/ops/<group>*.py`.
`tilelang_ops/ops/__init__.py` auto-discovers every non-underscore module/package.

## 3. Verification contract

Every operator is registered as an `OpCase`:

```python
from tilelang_ops.registry import OpCase, register

register(OpCase(
    name="abs",                          # exact name from ops_manifest.json
    group="elementwise",
    config={...},                        # JSON-serialisable default test config
    make_inputs=make_inputs,             # (device, cfg) -> dict of inputs (tensors + scalar params)
    reference=reference,                 # (inputs, cfg) -> PyTorch/ATen reference result
    impl=impl,                           # (inputs, cfg, backend) -> our result (backend in {'cuda','cann'})
    build_kernels=build_kernels,         # (cfg, backend) -> list of TileLang PrimFuncs
    compare=None,                        # optional (actual, expected, cfg) -> (ok, detail)
    tol=None,                            # optional (rtol, atol) override
    cann_mode="kernel",                  # "kernel" (default) or "host" for pure metadata/view ops
    inplace=False,
))
```

`make_inputs` receives the active device (`cuda` or `npu`). `reference` receives a clone of
the inputs, so in-place operators can safely call the in-place ATen op on the clone.
`impl` receives the original inputs; it must call the compiled TileLang kernel(s).
`build_kernels` must return every PrimFunc the operator launches for that config; the
runner lowers all of them to AscendC source when verifying the CANN backend.

Rules:

* **Device computation must happen in TileLang.** Python/PyTorch host code is allowed for
  shape metadata, allocation, views/reshape, output slicing and selecting config constants.
  Do not compute the numerical result of a device operator with torch.
* Pure metadata/view operators (`size`, `stride`, `view`, `permute`, `is_*`, ...) are
  legitimately host-side: set `build_kernels=None` and `cann_mode="host"`.
* Creation/copy/cast/fill operators (`zeros`, `arange`, `clone`, `copy_`, `to`, ...) must use
  TileLang fill/copy/cast kernels (a device kernel is expected and lowered for CANN).
* Each op must pass on CUDA (numeric comparison against PyTorch) **and** lower cleanly to
  AscendC source (`--backend both`).
* Use representative, deterministic test cases. For stochastic operators, verify
  distributional/property contracts with a custom `compare` (seeded RNG).
* For ambiguous outputs (eigenvectors, SVD vectors, ties, duplicate indices), either choose
  deterministic inputs or provide a custom `compare` that checks invariants (e.g. A @ V ==
  V @ diag(lambda), reconstruction error, sorted magnitudes).

## 4. Flat kernel model (CUDA + CANN in one macro)

`flat.py` wraps a single `@T.macro` body in both a CUDA `T.Kernel` and an Ascend
`TA.Kernel` + `TA.SimtVF` prim_func. The fixed signature is:

```python
@T.macro
def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
    idx = bx * threads + tid
    if idx < n:
        ...  # scalar TileLang code, loops, conditionals, math
```

* Inputs live in `I0..I7`, outputs in `O0..O3` (8 inputs + 4 outputs, all 1-D flat buffers).
* `make_slots(input_slots, output_slots)` pads unused slots with 1-element dummy buffers.
* `slots = make_slots([Slot(n_in, dtype), ...], [Slot(n_out, dtype), ...])`.
* `grid = ceildiv(n_out, threads)`; each thread handles one output element.
* The body is written once with `tilelang.language` (common dialect) and works on both
  backends. Do not use CUDA-only intrinsics (`__umulhi`, `T.call_extern` CUDA builtins).
* Avoid `from __future__ import annotations` in any module that defines `@T.prim_func`
  directly (TileLang evaluates annotations at parse time; closures would break). The
  `flat.build_flat_prim_func` helper already handles prim_func creation.

### Minimal custom kernel recipe

```python
import torch
import tilelang.language as T
from tilelang_ops.common import (
    compile_prim_func, flatten_tensor, unflatten_tensor, prod, config_key, ceildiv,
)
from tilelang_ops.flat import (
    Slot, alloc_slot_tensor, build_flat_prim_func, make_slots, run_flat_kernel,
)

def _specs(cfg):
    shape = tuple(cfg["shape"])
    dim = int(cfg["dim"])
    # ... compute out_shape, R, inner ...
    return shape, dim, out_shape, R, inner

def _macro_factory(cfg):
    shape, dim, out_shape, R, inner = _specs(cfg)
    n_out = prod(out_shape)
    threads = int(cfg["threads"])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < n_out:
            o = j // inner
            inn = j % inner
            acc = T.alloc_var("float32")
            acc = 0.0
            for k in T.serial(R):
                acc = acc + I0[(o * R + k) * inner + inn]
            O0[j] = acc
    return body

def build_kernels(cfg, backend):
    shape, dim, out_shape, R, inner = _specs(cfg)
    n_out = prod(out_shape)
    threads = int(cfg["threads"])
    grid = max(1, ceildiv(n_out, threads))
    slots = make_slots([Slot(prod(shape), "float32")], [Slot(n_out, "float32")])
    return [build_flat_prim_func(backend, slots, _macro_factory(cfg), grid, threads)]

def impl(inputs, cfg, backend):
    x = inputs["self"]
    shape, dim, out_shape, R, inner = _specs(cfg)
    n_out = prod(out_shape)
    threads = int(cfg["threads"])
    grid = max(1, ceildiv(n_out, threads))
    slots = make_slots([Slot(prod(shape), "float32")], [Slot(n_out, "float32")])
    buffers = [alloc_slot_tensor(s, x.device) for s in slots]
    buffers[0] = flatten_tensor(x)
    key = config_key(cfg) + "|" + "sum_dim|cuda_or_cann"
    run_flat_kernel("sum_dim", backend, key, slots, lambda: _macro_factory(cfg), grid, threads, buffers)
    return unflatten_tensor(buffers[8], out_shape, torch.float32)
```

Useful helpers:

* `tilelang_ops.common.flatten_tensor(t)` — contiguous 1-D view (complex → float view).
* `tilelang_ops.common.unflatten_tensor(buf, shape, dtype)` — reshape/convert back.
* `tilelang_ops.elementwise_core.make_random_tensor(shape, dtype, device, gen)` — input presets.
* `tilelang_ops.elementwise_core._aten(op, overload, *args, **kwargs)` — ATen reference call.
* `tilelang_ops.elementwise_core.ElementwiseSpec` for unary/binary/ternary ops.

## 5. Backend notes

### CUDA

* Target auto-detects the local GPU (RTX A5000 → `sm_86`; override with `TILELANG_ARCH`).
* `tvm_ffi` runtime; torch tensors must be contiguous (flatten helpers handle it).

### CANN (Ascend)

* Local verification is **source lowering** to AscendC via `tilelang.lower(..., target="ascend")`
  (no CANN toolkit / NPU on the development host). The runner performs this for every
  PrimFunc returned by `build_kernels`. On an Ascend host with `torch_npu`, `--cann-mode run`
  executes the same tests on the NPU.
* Use the common math API available in both dialects: `T.exp`, `T.log`, `T.sqrt`, `T.rsqrt`,
  `T.sin`, `T.cos`, `T.tan`, `T.asin`, `T.acos`, `T.atan`, `T.atan2`, `T.sinh`, `T.cosh`,
  `T.tanh`, `T.asinh`, `T.acosh`, `T.atanh`, `T.erf`, `T.sigmoid`, `T.abs`, `T.fabs`,
  `T.floor`, `T.ceil`, `T.trunc`, `T.round`, `T.nearbyint`, `T.copysign`, `T.pow`,
  `T.min`, `T.max`, `T.hypot`, `T.nextafter`, `T.ldexp`, `T.isfinite`, `T.isinf`,
  `T.isnan`, `T.if_then_else`, `T.clamp`, bitwise/shift ops, `T.popcount`? (not supported).
* **Not supported by Ascend lowering:** `T.fmod`, `T.popcount`, `T.clz`. Compose them
  manually (e.g. `x - T.trunc(x / y) * y` for fmod).
* `T.serial` loops, `T.alloc_var`, `if`/`else`, global gathers and scalar arithmetic all lower.
* RNG: `T.rng_init(seed, seq, idx)` + `T.rng_rand()` / `T.rng_rand_float()` lower on both
  backends (Philox). Use deterministic seeds.
* Complex numbers: use the real view convention: `flatten_tensor` turns complex input into
  interleaved floats; allocate `(numel*2,)` float output buffers and wrap with
  `torch.view_as_complex(buf.reshape(*shape, 2))`.
* `bool` slots map to 1-byte bools on CUDA and `int8_t` on Ascend; torch `bool` tensors work.

## 6. Running verification

```bash
PY=/usr/local/anaconda3/envs/trainbase/bin/python
cd /home/xt/VCProjects/TileLangOperators/gitbase/tilelang-ops

# all operators of your group on both backends
$PY -m tilelang_ops.runner --group reduction --backend both --json logs/reduction.json

# specific operators
$PY -m tilelang_ops.runner --ops sum,mean,argmax --backend both

# list registered / group ops
$PY -m tilelang_ops.runner --group reduction --list
$PY scripts/verify_coverage.py
```

Exit code is non-zero when any selected check fails. Debug tracebacks are in the JSON report.

## 7. Definition of done for a group

1. Every op assigned to the group in `ops_manifest.json` is registered with a real kernel
   (or legitimate host/meta semantics for pure view/metadata ops).
2. `$PY -m tilelang_ops.runner --group <group> --backend both` reports 100% PASS.
3. `$PY scripts/verify_coverage.py` shows no missing ops in the group.
4. No core files or other groups' files were modified.
5. Report the files added, test summary, and any known limitations / custom comparisons.