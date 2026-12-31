"""Shared implementation for FFT operators: direct DFT fallback/macros, shifts and STFT/ISTFT.

Power-of-two one-dimensional complex transforms (fft/ifft along the last dim,
complex64) take the optimised CUDA radix-FFT path in _fast.py: warp-shuffle FFT
for N <= 128 and fused shared-memory Stockham radix-4/8 FFT for N = 256..1024.
Every other transform (multi-dimensional, real-valued, non-power-of-two lengths,
complex128 and the whole CANN backend) falls back to the direct discrete Fourier
transform implemented here inside TileLang macros over flat float buffers
(complex values use the interleaved real/imag view).

Unified conventions (verified against PyTorch 2.11):
  * fft/fft2/fftn, rfft*, hfft*  use forward-like normalisation:
      norm=None/"backward" -> 1, norm="forward" -> 1/Ntot, norm="ortho" -> 1/sqrt(Ntot)
  * ifft/ifft2/ifftn, irfft*, ihfft* use inverse-like normalisation:
      norm=None/"backward" -> 1/Ntot, norm="forward" -> 1, norm="ortho" -> 1/sqrt(Ntot)
  * sign is -1 for fft/rfft/hfft and +1 for ifft/irfft/ihfft.
  * rfft*/ihfft* output only k_last = 0 .. N_last//2 along the last transformed dim;
    irfft*/hfft* accept only that onesided half and reconstruct the Hermitian spectrum
    (X_full[k] = X[k], X_full[N-k] = conj(X[k])).
"""

import math

import torch
import tilelang.language as T

from tachyon_ops.naming import strip_op_prefix
from tachyon_ops.common import (
    ceildiv,
    config_key,
    contiguous_strides,
    flatten_tensor,
    normalize_backend,
    prod,
    torch_dtype_of,
    triton_tl_dtype,
    unflatten_tensor,
)
from tachyon_ops.flat import (
    Slot,
    alloc_slot_tensor,
    build_flat_prim_func,
    make_slots,
    run_flat_kernel,
)
from tachyon_ops.registry import OpCase, register

from ._fast import build_fast_prim, fast_plan, run_fast

GROUP = "fft"
THREADS = 64
TWO_PI = 2.0 * math.pi


def aten(op, overload=None, *args, **kwargs):
    packet = getattr(torch.ops.aten, op)
    if overload is None or overload == "":
        fn = packet.default
    else:
        fn = getattr(packet, overload)
    return fn(*args, **kwargs)


def slots_for(input_specs=(), output_specs=()):
    return make_slots(
        [Slot(int(n), tl) for n, tl in input_specs],
        [Slot(int(n), tl) for n, tl in output_specs],
    )


def grid_for(n, threads=THREADS):
    return max(1, ceildiv(max(1, int(n)), int(threads)))


def _random_tensor(device, shape, dtype_name):
    shape = tuple(int(d) for d in shape)
    dt = torch_dtype_of(dtype_name)
    if dt.is_complex:
        real_dt = torch.float64 if dt == torch.complex128 else torch.float32
        re = torch.randn(shape, dtype=real_dt, device=device)
        im = torch.randn(shape, dtype=real_dt, device=device)
        return torch.view_as_complex(torch.stack([re, im], dim=-1))
    return torch.randn(shape, dtype=dt, device=device)


def _fill_macro(n, out_tl, value, threads=THREADS):
    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * threads + tid
        if idx < n:
            O0[idx] = T.Cast(out_tl, value)
    return body


# ---------------------------------------------------------------------------
# Transform descriptor from a JSON-serialisable config.
# ---------------------------------------------------------------------------

def _spec(cfg):
    kind = str(cfg["kind"])
    in_shape = tuple(int(d) for d in cfg["in_shape"])
    ndim = len(in_shape)
    in_dt = torch_dtype_of(cfg["in_dtype"])
    in_is_complex = in_dt.is_complex
    out_is_complex = not kind.startswith(("irfft", "hfft"))
    in_onesided = kind.startswith(("irfft", "hfft"))
    out_onesided = kind.startswith(("rfft", "ihfft"))
    inverse = kind.startswith(("ifft", "irfft", "ihfft"))
    sign = 1 if inverse else -1

    if "dim" in cfg:
        if cfg["dim"] is None:
            dims = tuple(range(ndim))
        else:
            dims = (int(cfg["dim"]) % ndim,)
    else:
        raw_dims = cfg.get("dims")
        if raw_dims is None:
            dims = tuple(range(ndim))
        else:
            dims = tuple(int(d) % ndim for d in raw_dims)
    if not dims or len(set(dims)) != len(dims):
        raise ValueError(f"invalid transform dims {dims}")
    last_t = len(dims) - 1
    last_dim = dims[-1]

    n_override = cfg.get("n")
    s_override = cfg.get("s")
    sizes = []
    for t, d in enumerate(dims):
        base_in = in_shape[d]
        override = None
        if "dim" in cfg:
            if t == last_t and n_override is not None:
                override = int(n_override)
        elif s_override is not None:
            override = int(s_override[t])
        if in_onesided and t == last_t:
            sizes.append(int(override) if override is not None else 2 * (base_in - 1))
        else:
            sizes.append(int(override) if override is not None else base_in)

    out_shape = list(in_shape)
    for t, d in enumerate(dims):
        out_shape[d] = sizes[t]
    if out_onesided:
        out_shape[last_dim] = sizes[last_t] // 2 + 1
    out_shape = tuple(out_shape)

    norm = cfg.get("norm")
    if norm is None:
        norm = "backward"
    ntot = prod(sizes)
    if norm == "backward":
        scale = 1.0 / ntot if inverse else 1.0
    elif norm == "forward":
        scale = 1.0 if inverse else 1.0 / ntot
    elif norm == "ortho":
        scale = 1.0 / math.sqrt(ntot)
    else:
        raise ValueError(f"unsupported norm {norm!r}")

    if in_dt in (torch.complex128, torch.float64):
        real_dt = torch.float64
    else:
        real_dt = torch.float32
    work = "float64" if real_dt == torch.float64 else "float32"
    if out_is_complex:
        out_dtype_name = "complex128" if real_dt == torch.float64 else "complex64"
    else:
        out_dtype_name = "float64" if real_dt == torch.float64 else "float32"
    out_dt = torch_dtype_of(out_dtype_name)

    in_numel = prod(in_shape)
    out_numel = prod(out_shape)
    in_mul = 2 if in_is_complex else 1
    out_mul = 2 if out_is_complex else 1
    return {
        "kind": kind,
        "in_shape": in_shape,
        "out_shape": out_shape,
        "dims": dims,
        "sizes": tuple(sizes),
        "last_t": last_t,
        "last_dim": last_dim,
        "in_is_complex": in_is_complex,
        "out_is_complex": out_is_complex,
        "in_onesided": in_onesided,
        "out_onesided": out_onesided,
        "inverse": inverse,
        "sign": sign,
        "norm": norm,
        "ntot": ntot,
        "scale": scale,
        "work": work,
        "out_dtype_name": out_dtype_name,
        "out_dt": out_dt,
        "in_numel": in_numel,
        "out_numel": out_numel,
        "in_storage": in_numel * in_mul,
        "out_storage": out_numel * out_mul,
    }


# ---------------------------------------------------------------------------
# Direct DFT macro (one thread per output element, loop over full signal grid).
# ---------------------------------------------------------------------------

def _dft_macro(spec):
    ndim = len(spec["in_shape"])
    in_shape = spec["in_shape"]
    out_shape = spec["out_shape"]
    dims = spec["dims"]
    sizes = spec["sizes"]
    last_t = spec["last_t"]
    in_onesided = spec["in_onesided"]
    out_onesided = spec["out_onesided"]
    in_is_complex = spec["in_is_complex"]
    out_is_complex = spec["out_is_complex"]
    sign = spec["sign"]
    work = spec["work"]
    scale = spec["scale"]
    ntot = spec["ntot"]
    out_numel = spec["out_numel"]
    in_strides = contiguous_strides(in_shape)
    out_strides = contiguous_strides(out_shape)
    q_strides = contiguous_strides(sizes)
    threads = THREADS
    dim_index = {d: t for t, d in enumerate(dims)}

    def out_coord(idx, d):
        return (idx // out_strides[d]) % out_shape[d]

    def q_coord(q, t):
        return (q // q_strides[t]) % sizes[t]

    def phase_expr(idx, q):
        total = None
        for t, d in enumerate(dims):
            k = out_coord(idx, d)
            qv = q_coord(q, t)
            coeff = TWO_PI * sign / float(sizes[t])
            term = T.Cast(work, T.Cast(work, k) * T.Cast(work, qv) * coeff)
            total = term if total is None else total + term
        return total

    def in_flat_expr(idx, q):
        expr = 0
        for d in range(ndim):
            if d in dim_index:
                t = dim_index[d]
                qv = q_coord(q, t)
                S = in_shape[d]
                N = sizes[t]
                if in_onesided and t == last_t:
                    half = N // 2
                    coord = T.if_then_else(
                        qv <= half,
                        T.if_then_else(qv < S, qv, 0),
                        T.if_then_else((N - qv) < S, N - qv, 0),
                    )
                elif in_onesided:
                    # Hermitian mirror: for q_last > N_last//2 the whole frequency
                    # tuple is negated, so every transformed dim is reflected.
                    qlast = q_coord(q, last_t)
                    half_last = sizes[last_t] // 2
                    direct = T.if_then_else(qv < S, qv, 0)
                    mirrored = T.if_then_else(qv == 0, 0, N - qv)
                    refl = T.if_then_else(mirrored < S, mirrored, 0)
                    coord = T.if_then_else(qlast <= half_last, direct, refl)
                else:
                    coord = T.if_then_else(qv < S, qv, 0)
            else:
                coord = out_coord(idx, d)
            expr = expr + coord * int(in_strides[d])
        return expr

    def mask_expr(idx, q):
        mask = None
        for t, d in enumerate(dims):
            qv = q_coord(q, t)
            S = in_shape[d]
            N = sizes[t]
            if in_onesided and t == last_t:
                half = N // 2
                m = T.if_then_else(
                    qv <= half,
                    T.if_then_else(qv < S, T.Cast(work, 1.0), T.Cast(work, 0.0)),
                    T.if_then_else((N - qv) < S, T.Cast(work, 1.0), T.Cast(work, 0.0)),
                )
            elif in_onesided:
                qlast = q_coord(q, last_t)
                half_last = sizes[last_t] // 2
                mirrored = T.if_then_else(qv == 0, 0, N - qv)
                m = T.if_then_else(
                    qlast <= half_last,
                    T.if_then_else(qv < S, T.Cast(work, 1.0), T.Cast(work, 0.0)),
                    T.if_then_else(mirrored < S, T.Cast(work, 1.0), T.Cast(work, 0.0)),
                )
            else:
                m = T.if_then_else(qv < S, T.Cast(work, 1.0), T.Cast(work, 0.0))
            mask = m if mask is None else mask * m
        return mask

    def conj_expr(q):
        d = dims[last_t]
        N = sizes[last_t]
        half = N // 2
        qv = q_coord(q, last_t)
        return T.if_then_else(qv <= half, T.Cast(work, 1.0), T.Cast(work, -1.0))

    if in_is_complex and out_is_complex:
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * threads + tid
            if idx < out_numel:
                acc_re = T.alloc_var(work)
                acc_im = T.alloc_var(work)
                acc_re = 0.0
                acc_im = 0.0
                for q in T.serial(ntot):
                    in_flat = in_flat_expr(idx, q)
                    mask = mask_expr(idx, q)
                    phase = phase_expr(idx, q)
                    re = I0[2 * in_flat] * mask
                    im = I0[2 * in_flat + 1] * mask
                    c = T.cos(phase)
                    s = T.sin(phase)
                    acc_re = acc_re + re * c - im * s
                    acc_im = acc_im + re * s + im * c
                O0[2 * idx] = T.Cast(work, acc_re * scale)
                O0[2 * idx + 1] = T.Cast(work, acc_im * scale)
    elif (not in_is_complex) and out_is_complex:
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * threads + tid
            if idx < out_numel:
                acc_re = T.alloc_var(work)
                acc_im = T.alloc_var(work)
                acc_re = 0.0
                acc_im = 0.0
                for q in T.serial(ntot):
                    in_flat = in_flat_expr(idx, q)
                    mask = mask_expr(idx, q)
                    phase = phase_expr(idx, q)
                    xv = I0[in_flat] * mask
                    c = T.cos(phase)
                    s = T.sin(phase)
                    acc_re = acc_re + xv * c
                    acc_im = acc_im + xv * s
                O0[2 * idx] = T.Cast(work, acc_re * scale)
                O0[2 * idx + 1] = T.Cast(work, acc_im * scale)
    elif in_is_complex and (not out_is_complex):
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * threads + tid
            if idx < out_numel:
                acc_re = T.alloc_var(work)
                acc_re = 0.0
                for q in T.serial(ntot):
                    in_flat = in_flat_expr(idx, q)
                    mask = mask_expr(idx, q)
                    conj = conj_expr(q)
                    phase = phase_expr(idx, q)
                    re = I0[2 * in_flat] * mask
                    im = I0[2 * in_flat + 1] * mask * conj
                    c = T.cos(phase)
                    s = T.sin(phase)
                    acc_re = acc_re + re * c - im * s
                O0[idx] = T.Cast(work, acc_re * scale)
    else:
        raise ValueError("real -> real transform is not supported")
    return body


def _register_transform(name, kind, config, *, notes=""):
    config = dict(config)
    config["kind"] = kind
    in_shape = tuple(int(d) for d in config["in_shape"])

    def make_inputs(device, cfg):
        return {"self": _random_tensor(device, cfg["in_shape"], cfg["in_dtype"])}

    def reference(inputs, cfg):
        self_t = inputs["self"]
        aten_name = strip_op_prefix(name)
        if "dim" in cfg:
            return aten(aten_name, None, self_t, cfg.get("n"), int(cfg["dim"]), cfg.get("norm"))
        return aten(aten_name, None, self_t, cfg.get("s"), cfg.get("dims"), cfg.get("norm"))

    def build_kernels(cfg, backend):
        spec = _spec(cfg)
        if normalize_backend(backend) == "cuda":
            plan = fast_plan(spec)
            if plan is not None:
                return [build_fast_prim(plan)]
        slots = slots_for(
            [(spec["in_storage"], spec["work"])], [(spec["out_storage"], spec["work"])]
        )
        macro = _dft_macro(spec)
        return [
            build_flat_prim_func(
                backend, slots, macro, grid_for(spec["out_numel"], THREADS), THREADS
            )
        ]

    def impl(inputs, cfg, backend):
        spec = _spec(cfg)
        self_t = inputs["self"]
        backend_norm = normalize_backend(backend)
        if backend_norm == "cuda":
            plan = fast_plan(spec)
            if plan is not None:
                return run_fast(name, cfg, plan, self_t)
        slots = slots_for(
            [(spec["in_storage"], spec["work"])], [(spec["out_storage"], spec["work"])]
        )
        macro = _dft_macro(spec)
        buffers = [alloc_slot_tensor(s, self_t.device) for s in slots]
        buffers[0] = flatten_tensor(self_t)
        key = config_key(cfg) + "|" + name + "|" + backend
        run_flat_kernel(
            name, backend, key, slots, lambda: macro,
            grid_for(spec["out_numel"], THREADS), THREADS, buffers,
        )
        return unflatten_tensor(buffers[8], spec["out_shape"], spec["out_dt"])

    register(
        OpCase(
            name=name,
            group=GROUP,
            config=config,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            cann_mode="kernel",
            notes=notes,
        )
    )


# ---------------------------------------------------------------------------
# fftshift / ifftshift (reindexing kernel).
# ---------------------------------------------------------------------------

def _shift_offset_fn(in_shape, dims, roll):
    ndim = len(in_shape)
    resolved = tuple(range(ndim)) if dims is None else tuple(int(d) % ndim for d in dims)
    in_strides = contiguous_strides(in_shape)
    shifts = {d: in_shape[d] // 2 for d in resolved}

    def elem_offset(idx):
        expr = 0
        for d in range(ndim):
            coord = (idx // in_strides[d]) % in_shape[d]
            if d in shifts:
                sh = shifts[d]
                # Explicit branch instead of nested modulo: TVM's simplifier
                # miscompiles nested floormod index expressions.
                if roll == "right":  # fftshift: out[c] = in[(c - N//2 + N) % N]
                    coord = T.if_then_else(
                        coord >= sh, coord - sh, coord - sh + in_shape[d]
                    )
                else:  # ifftshift: out[c] = in[(c + N//2) % N]
                    coord = T.if_then_else(
                        coord + sh < in_shape[d], coord + sh, coord + sh - in_shape[d]
                    )
            expr = expr + coord * int(in_strides[d])
        return expr

    return elem_offset


def _register_shift(name, config, *, notes=""):
    in_shape = tuple(int(d) for d in config["in_shape"])
    in_dt = torch_dtype_of(config["in_dtype"])
    mul = 2 if in_dt.is_complex else 1
    n = prod(in_shape)
    n_storage = n * mul
    elem_fn = _shift_offset_fn(in_shape, config["dims"], config["roll"])
    threads = THREADS

    def offset_storage(idx):
        if mul == 1:
            return elem_fn(idx)
        return elem_fn(idx // mul) * mul + (idx % mul)

    def _macro(cfg):
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * threads + tid
            if idx < n_storage:
                O0[idx] = I0[offset_storage(idx)]
        return body

    in_tl = triton_tl_dtype(config["in_dtype"])

    def _slots():
        return slots_for([(n_storage, in_tl)], [(n_storage, in_tl)])

    def build_kernels(cfg, backend):
        slots = _slots()
        return [
            build_flat_prim_func(backend, slots, _macro(cfg), grid_for(n_storage, threads), threads)
        ]

    def impl(inputs, cfg, backend):
        self_t = inputs["self"]
        slots = _slots()
        buffers = [alloc_slot_tensor(s, self_t.device) for s in slots]
        buffers[0] = flatten_tensor(self_t)
        key = config_key(cfg) + "|" + name + "|" + backend
        run_flat_kernel(
            name, backend, key, slots, lambda: _macro(cfg),
            grid_for(n_storage, threads), threads, buffers,
        )
        return unflatten_tensor(buffers[8], in_shape, in_dt)

    register(
        OpCase(
            name=name,
            group=GROUP,
            config=config,
            make_inputs=lambda device, cfg: {
                "self": _random_tensor(device, cfg["in_shape"], cfg["in_dtype"])
            },
            reference=lambda inputs, cfg: aten(strip_op_prefix(name), None, inputs["self"], cfg["dims"]),
            impl=impl,
            build_kernels=build_kernels,
            cann_mode="kernel",
            notes=notes,
        )
    )
