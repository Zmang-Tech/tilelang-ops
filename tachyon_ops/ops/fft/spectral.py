"""STFT / ISTFT implemented with TileLang framing, windowing and DFT kernels.

stft (primary aten::stft overload, uncentred):
  frames = 1 + (T - n_fft) // hop, output shape = batch_dims + (freq_count, frames),
  frame_t[k] = sum_j x[frame*hop + j] * window[j] * exp(-2*pi*i*k*j/n_fft) * scale,
  scale = 1/sqrt(n_fft) when normalized else 1.
  When window is None a TileLang fill kernel materialises a rectangular ones window.

istft (primary aten::istft overload, default center=True):
  per frame, inverse real DFT of the (Hermitian-reconstructed) spectrum with sign +1,
  windowed and overlap-added; each output sample is divided by the sum of squared
  windows covering it; the centre crop removes n_fft//2 samples on both sides
  (or crops to length if length is given).
  When window is None a TileLang fill kernel materialises a rectangular ones window.
"""

import math

import torch
import tilelang.language as T

from tachyon_ops.common import (
    config_key,
    flatten_tensor,
    prod,
    unflatten_tensor,
)
from tachyon_ops.flat import (
    Slot,
    alloc_slot_tensor,
    build_flat_prim_func,
    run_flat_kernel,
)
from tachyon_ops.registry import OpCase, register

from ._common import (
    GROUP,
    THREADS,
    TWO_PI,
    _fill_macro,
    _random_tensor,
    aten,
    grid_for,
    slots_for,
)

_DEFAULT_WINDOW_LEN = 4


def _window_values(win_len):
    if win_len == _DEFAULT_WINDOW_LEN:
        return [0.25, 0.75, 0.75, 0.25]
    return [0.25 + 0.75 * ((i % 3) / 2.0) for i in range(win_len)]


# ---------------------------------------------------------------------------
# STFT
# ---------------------------------------------------------------------------

def _stft_params(cfg):
    n_fft = int(cfg["n_fft"])
    hop = int(cfg["hop_length"]) if cfg.get("hop_length") is not None else n_fft // 2
    win_length = int(cfg["win_length"]) if cfg.get("win_length") is not None else n_fft
    left_pad = (n_fft - win_length) // 2
    normalized = bool(cfg.get("normalized", False))
    onesided = cfg.get("onesided")
    onesided = True if onesided is None else bool(onesided)
    in_shape = tuple(int(d) for d in cfg["in_shape"])
    t_len = in_shape[-1]
    batch_dims = in_shape[:-1]
    batch = prod(batch_dims)
    frames = 1 + (t_len - n_fft) // hop
    freq_count = n_fft // 2 + 1 if onesided else n_fft
    out_shape = batch_dims + (freq_count, frames)
    out_numel = prod(out_shape)
    work = "float64" if cfg["in_dtype"] == "float64" else "float32"
    scale = 1.0 / math.sqrt(n_fft) if normalized else 1.0
    return {
        "n_fft": n_fft,
        "hop": hop,
        "win_length": win_length,
        "left_pad": left_pad,
        "t_len": t_len,
        "batch": batch,
        "frames": frames,
        "freq_count": freq_count,
        "out_shape": out_shape,
        "out_numel": out_numel,
        "in_numel": prod(in_shape),
        "work": work,
        "scale": scale,
        "left_pad": left_pad,
    }


def _stft_macro(p):
    n_fft = p["n_fft"]
    hop = p["hop"]
    win_length = p["win_length"]
    left_pad = p["left_pad"]
    t_len = p["t_len"]
    frames = p["frames"]
    freq_count = p["freq_count"]
    out_numel = p["out_numel"]
    work = p["work"]
    scale = p["scale"]
    threads = THREADS

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * threads + tid
        if idx < out_numel:
            fr = idx % frames
            rest = idx // frames
            k = rest % freq_count
            b = rest // freq_count
            acc_re = T.alloc_var(work)
            acc_im = T.alloc_var(work)
            acc_re = 0.0
            acc_im = 0.0
            for j in T.serial(n_fft):
                pos = fr * hop + j
                wj = j - left_pad
                if wj >= 0:
                    if wj < win_length:
                        if pos < t_len:
                            xv = I0[b * t_len + pos] * I1[wj]
                            ang = T.Cast(work, k) * T.Cast(work, j) * (-TWO_PI / float(n_fft))
                            acc_re = acc_re + xv * T.cos(ang)
                            acc_im = acc_im + xv * T.sin(ang)
            O0[2 * idx] = T.Cast(work, acc_re * scale)
            O0[2 * idx + 1] = T.Cast(work, acc_im * scale)

    return body


def _register_stft():
    config = {
        "n_fft": 4,
        "hop_length": 2,
        "win_length": None,
        "normalized": False,
        "onesided": None,
        "return_complex": True,
        "align_to_window": None,
        "has_window": True,
        "in_shape": [16],
        "in_dtype": "float32",
        "out_shape": [3, 7],
        "out_dtype": "complex64",
    }
    threads = THREADS

    def make_inputs(device, cfg):
        p = _stft_params(cfg)
        inputs = {"self": _random_tensor(device, cfg["in_shape"], cfg["in_dtype"])}
        if cfg.get("has_window", False):
            vals = _window_values(p["win_length"])
            inputs["window"] = torch.tensor(vals, dtype=torch.float32, device=device)
        return inputs

    def reference(inputs, cfg):
        return aten(
            "stft", None, inputs["self"], int(cfg["n_fft"]), cfg.get("hop_length"),
            cfg.get("win_length"), inputs.get("window"), bool(cfg.get("normalized", False)),
            cfg.get("onesided"), cfg.get("return_complex"), cfg.get("align_to_window"),
        )

    def _plans(cfg):
        p = _stft_params(cfg)
        win_len = p["win_length"]
        main_slots = slots_for(
            [(p["in_numel"], p["work"]), (win_len, p["work"])],
            [(2 * p["out_numel"], p["work"])],
        )
        fill_slots = slots_for([], [(win_len, p["work"])])
        return p, main_slots, fill_slots

    def build_kernels(cfg, backend):
        p, main_slots, fill_slots = _plans(cfg)
        prims = []
        if not cfg.get("has_window", False):
            fill_prim = build_flat_prim_func(
                backend, fill_slots, _fill_macro(p["win_length"], p["work"], 1.0, threads),
                grid_for(p["win_length"], threads), threads,
            )
            prims.append(fill_prim)
        main_prim = build_flat_prim_func(
            backend, main_slots, _stft_macro(p),
            grid_for(p["out_numel"], threads), threads,
        )
        prims.append(main_prim)
        return prims

    def impl(inputs, cfg, backend):
        p, main_slots, fill_slots = _plans(cfg)
        self_t = inputs["self"]
        device = self_t.device
        buffers = [alloc_slot_tensor(s, device) for s in main_slots]
        buffers[0] = flatten_tensor(self_t)
        if cfg.get("has_window", False):
            buffers[1] = flatten_tensor(inputs["window"])
        else:
            win_buf = alloc_slot_tensor(Slot(p["win_length"], p["work"]), device)
            fill_bufs = [alloc_slot_tensor(s, device) for s in fill_slots]
            fill_bufs[8] = win_buf
            fill_key = config_key(cfg) + "|stft|winfill|" + backend
            run_flat_kernel(
                "stft", backend, fill_key, fill_slots,
                lambda: _fill_macro(p["win_length"], p["work"], 1.0, threads),
                grid_for(p["win_length"], threads), threads, fill_bufs,
            )
            buffers[1] = win_buf
        key = config_key(cfg) + "|stft|" + backend
        run_flat_kernel(
            "stft", backend, key, main_slots, lambda: _stft_macro(p),
            grid_for(p["out_numel"], threads), threads, buffers,
        )
        out_shape = p["out_shape"]
        if cfg.get("return_complex", False):
            out_dt = torch.complex64 if p["work"] == "float32" else torch.complex128
            return unflatten_tensor(buffers[8], out_shape, out_dt)
        real_dt = torch.float32 if p["work"] == "float32" else torch.float64
        return buffers[8].reshape(tuple(out_shape) + (2,)).to(real_dt)

    register(
        OpCase(
            name="tachyon_stft",
            group=GROUP,
            config=config,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            cann_mode="kernel",
            notes=(
                "Primary aten::stft overload (no centre padding): 1-D float32 signal (16,), "
                "n_fft=4, hop_length=2, custom window [0.25,0.75,0.75,0.25], return_complex=True; "
                "onesided throughput (3,7) complex64 computed by a framing/window/DFT TileLang kernel "
                "(window=None materialises a ones window with a fill kernel)."
            ),
        )
    )


# ---------------------------------------------------------------------------
# ISTFT
# ---------------------------------------------------------------------------

def _istft_params(cfg):
    in_shape = tuple(int(d) for d in cfg["in_shape"])
    n_fft = int(cfg["n_fft"])
    hop = int(cfg["hop_length"]) if cfg.get("hop_length") is not None else n_fft // 2
    win_length = int(cfg["win_length"]) if cfg.get("win_length") is not None else n_fft
    left_pad = (n_fft - win_length) // 2
    center = bool(cfg.get("center", True))
    normalized = bool(cfg.get("normalized", False))
    return_complex = bool(cfg.get("return_complex", False))
    batch_dims = in_shape[:-2]
    freq_count = in_shape[-2]
    frames = in_shape[-1]
    onesided = cfg.get("onesided")
    if onesided is None:
        onesided = (not return_complex) and (freq_count == n_fft // 2 + 1)
    onesided = bool(onesided)
    full_len = (frames - 1) * hop + n_fft
    crop_start = n_fft // 2 if center else 0
    default_len = full_len - 2 * crop_start if center else full_len
    length = cfg.get("length")
    out_len = int(length) if length is not None else default_len
    out_shape = batch_dims + (out_len,)
    out_numel = prod(out_shape)
    work = "float64" if cfg["in_dtype"] == "complex128" else "float32"
    factor = (math.sqrt(n_fft) if normalized else 1.0) / float(n_fft)
    return {
        "n_fft": n_fft,
        "hop": hop,
        "win_length": win_length,
        "left_pad": left_pad,
        "crop_start": crop_start,
        "out_len": out_len,
        "out_shape": out_shape,
        "out_numel": out_numel,
        "in_numel": prod(in_shape),
        "in_storage": 2 * prod(in_shape),
        "frames": frames,
        "freq_count": freq_count,
        "onesided": onesided,
        "work": work,
        "factor": factor,
        "half": n_fft // 2,
    }


def _istft_macro(p):
    n_fft = p["n_fft"]
    hop = p["hop"]
    win_length = p["win_length"]
    left_pad = p["left_pad"]
    crop_start = p["crop_start"]
    out_len = p["out_len"]
    out_numel = p["out_numel"]
    frames = p["frames"]
    freq_count = p["freq_count"]
    onesided = p["onesided"]
    work = p["work"]
    factor = p["factor"]
    half = p["half"]
    threads = THREADS

    if onesided:
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * threads + tid
            if idx < out_numel:
                t = idx % out_len
                b = idx // out_len
                s = t + crop_start
                num = T.alloc_var(work)
                den = T.alloc_var(work)
                acc = T.alloc_var(work)
                x_re = T.alloc_var(work)
                x_im = T.alloc_var(work)
                num = 0.0
                den = 0.0
                for fr in T.serial(frames):
                    j = s - fr * hop
                    if j >= 0:
                        if j < n_fft:
                            wj = j - left_pad
                            if wj >= 0:
                                if wj < win_length:
                                    wv = I1[wj]
                                    acc = 0.0
                                    for k in T.serial(n_fft):
                                        x_re = 0.0
                                        x_im = 0.0
                                        if k <= half:
                                            if k < freq_count:
                                                elem = (b * freq_count + k) * frames + fr
                                                x_re = I0[2 * elem]
                                                x_im = I0[2 * elem + 1]
                                        if k > half:
                                            kk = n_fft - k
                                            if kk < freq_count:
                                                elem = (b * freq_count + kk) * frames + fr
                                                x_re = I0[2 * elem]
                                                x_im = -I0[2 * elem + 1]
                                        ang = T.Cast(work, k) * T.Cast(work, j) * (TWO_PI / float(n_fft))
                                        acc = acc + x_re * T.cos(ang) - x_im * T.sin(ang)
                                    val = acc * factor
                                    num = num + wv * val
                                    den = den + wv * wv
                if den > 0.0:
                    O0[idx] = T.Cast(work, num / den)
                else:
                    O0[idx] = T.Cast(work, 0.0)
    else:
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * threads + tid
            if idx < out_numel:
                t = idx % out_len
                b = idx // out_len
                s = t + crop_start
                num = T.alloc_var(work)
                den = T.alloc_var(work)
                acc = T.alloc_var(work)
                num = 0.0
                den = 0.0
                for fr in T.serial(frames):
                    j = s - fr * hop
                    if j >= 0:
                        if j < n_fft:
                            wj = j - left_pad
                            if wj >= 0:
                                if wj < win_length:
                                    wv = I1[wj]
                                    acc = 0.0
                                    for k in T.serial(n_fft):
                                        if k < freq_count:
                                            elem = (b * freq_count + k) * frames + fr
                                            x_re = I0[2 * elem]
                                            x_im = I0[2 * elem + 1]
                                            ang = T.Cast(work, k) * T.Cast(work, j) * (TWO_PI / float(n_fft))
                                            acc = acc + x_re * T.cos(ang) - x_im * T.sin(ang)
                                    val = acc * factor
                                    num = num + wv * val
                                    den = den + wv * wv
                if den > 0.0:
                    O0[idx] = T.Cast(work, num / den)
                else:
                    O0[idx] = T.Cast(work, 0.0)

    return body


def _register_istft():
    config = {
        "n_fft": 4,
        "hop_length": 2,
        "win_length": None,
        "center": True,
        "normalized": False,
        "onesided": None,
        "length": None,
        "return_complex": False,
        "has_window": False,
        "in_shape": [3, 7],
        "in_dtype": "complex64",
        "out_shape": [12],
        "out_dtype": "float32",
    }
    threads = THREADS

    def make_inputs(device, cfg):
        p = _istft_params(cfg)
        inputs = {"self": _random_tensor(device, cfg["in_shape"], cfg["in_dtype"])}
        if cfg.get("has_window", False):
            vals = _window_values(p["win_length"])
            inputs["window"] = torch.tensor(vals, dtype=torch.float32, device=device)
        return inputs

    def reference(inputs, cfg):
        return aten(
            "istft", None, inputs["self"], int(cfg["n_fft"]), cfg.get("hop_length"),
            cfg.get("win_length"), inputs.get("window"), bool(cfg.get("center", True)),
            bool(cfg.get("normalized", False)), cfg.get("onesided"), cfg.get("length"),
            bool(cfg.get("return_complex", False)),
        )

    def _plans(cfg):
        p = _istft_params(cfg)
        win_len = p["win_length"]
        main_slots = slots_for(
            [(p["in_storage"], p["work"]), (win_len, p["work"])],
            [(p["out_numel"], p["work"])],
        )
        fill_slots = slots_for([], [(win_len, p["work"])])
        return p, main_slots, fill_slots

    def build_kernels(cfg, backend):
        if cfg.get("return_complex", False):
            raise ValueError("istft with return_complex=True is not implemented (default is False)")
        p, main_slots, fill_slots = _plans(cfg)
        prims = []
        if not cfg.get("has_window", False):
            prims.append(build_flat_prim_func(
                backend, fill_slots, _fill_macro(p["win_length"], p["work"], 1.0, threads),
                grid_for(p["win_length"], threads), threads,
            ))
        prims.append(build_flat_prim_func(
            backend, main_slots, _istft_macro(p),
            grid_for(p["out_numel"], threads), threads,
        ))
        return prims

    def impl(inputs, cfg, backend):
        if cfg.get("return_complex", False):
            raise ValueError("istft with return_complex=True is not implemented (default is False)")
        p, main_slots, fill_slots = _plans(cfg)
        self_t = inputs["self"]
        device = self_t.device
        buffers = [alloc_slot_tensor(s, device) for s in main_slots]
        buffers[0] = flatten_tensor(self_t)
        if cfg.get("has_window", False):
            buffers[1] = flatten_tensor(inputs["window"])
        else:
            win_buf = alloc_slot_tensor(Slot(p["win_length"], p["work"]), device)
            fill_bufs = [alloc_slot_tensor(s, device) for s in fill_slots]
            fill_bufs[8] = win_buf
            fill_key = config_key(cfg) + "|istft|winfill|" + backend
            run_flat_kernel(
                "istft", backend, fill_key, fill_slots,
                lambda: _fill_macro(p["win_length"], p["work"], 1.0, threads),
                grid_for(p["win_length"], threads), threads, fill_bufs,
            )
            buffers[1] = win_buf
        key = config_key(cfg) + "|istft|" + backend
        run_flat_kernel(
            "istft", backend, key, main_slots, lambda: _istft_macro(p),
            grid_for(p["out_numel"], threads), threads, buffers,
        )
        real_dt = torch.float32 if p["work"] == "float32" else torch.float64
        return buffers[8].reshape(tuple(p["out_shape"])).to(real_dt)

    register(
        OpCase(
            name="tachyon_istft",
            group=GROUP,
            config=config,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            cann_mode="kernel",
            notes=(
                "Primary aten::istft overload with defaults (center=True, rectangular window, "
                "onesided=None -> True for complex input, length=None, return_complex=False): "
                "complex onesided spectrogram (3,7) -> real (12,). Window=None materialises a "
                "rectangular ones window via a TileLang fill kernel; overlap-add divides by the "
                "sum of squared windows. return_complex=True is not implemented."
            ),
        )
    )


_register_stft()
_register_istft()

__all__ = []
