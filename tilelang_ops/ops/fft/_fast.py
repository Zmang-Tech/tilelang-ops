"""Fast CUDA FFT kernels (warp-shuffle and shared-memory Stockham radix-2/4/8).

These kernels are used only for the CUDA backend; the CANN backend and any layout
that is not a power-of-two one-dimensional complex transform on the last dimension
keep falling back to the generic DFT macro in ``_common.py``.

Two kernel families are generated per configuration:

* ``warp`` (N <= 128): each 32-lane warp computes one transform.  Inputs are
  loaded in bit-reversed lane order, the 32-point sub-FFTs run as ``shfl_xor``
  butterflies and the remaining radix-M combine (M = N / 32) is done in
  registers.  No shared memory or block barrier is used, and several transforms
  are packed into one block (one warp each).
* ``shared`` (N = 256, 512, 1024): Stockham auto-sort FFT with float2-vectorised
  shared ping-pong buffers and radix-8/4 stages.  The first stage reads global
  memory directly and the last stage writes global memory directly, so only the
  middle stages touch shared memory.  The stage twiddles are stored stage-major
  so every warp load from the table is coalesced.

Twiddle tables are precomputed once per (device, layout, N, sign) on the CPU in
float64 and cached as float32 device tensors, so the kernels are deterministic
and read-only with respect to their inputs.  All arithmetic is strict FP32.
"""

import math

import torch
import tilelang.language as T

from tilelang_ops.common import (
    compile_prim_func,
    config_key,
    flatten_tensor,
    prod,
    unflatten_tensor,
)

_TWO_PI = 2.0 * math.pi
_SQRT1_2 = math.sqrt(0.5)
_WARP_MAX_N = 128
_SHARED_MAX_N = 1024


# ---------------------------------------------------------------------------
# Small complex helpers used while tracing the kernels.
# ---------------------------------------------------------------------------

def _cadd(a, b):
    return (a[0] + b[0], a[1] + b[1])


def _csub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def _cmul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _bitrev(x, bits):
    out = 0
    for i in range(bits):
        out = (out << 1) | ((x >> i) & 1)
    return out


def _bitrev_expr(lane, bits):
    out = 0
    for i in range(bits):
        out = out | (((lane >> i) & 1) << (bits - 1 - i))
    return out


def _is_pow2(n):
    return n >= 2 and (n & (n - 1)) == 0


# ---------------------------------------------------------------------------
# Radix decompositions and twiddle tables.
# ---------------------------------------------------------------------------

def _radices(N):
    """Factorisation for the shared-memory kernel (N in 256, 512, 1024)."""
    table = {
        256: [4, 4, 4, 4],
        512: [8, 8, 8],
        1024: [8, 8, 4, 4],
    }
    if N in table:
        return table[N]
    r = []
    n = N
    while n >= 4:
        r.append(4)
        n //= 4
    if n == 2:
        r.append(2)
    return r


def _stage_tw_offsets(radices):
    """Offsets (in complex entries) of each stage twiddle block, stage-major."""
    offs = []
    pos = 0
    m = 1
    for R in radices:
        q = m
        m = q * R
        stage = []
        for _r in range(1, R):
            stage.append(pos)
            pos += q
        offs.append(stage)
    return offs, pos


def _stage_tw_values(N, sign, radices):
    """Stage-major twiddle values (floats, interleaved re/im)."""
    vals = []
    m = 1
    for R in radices:
        q = m
        m = q * R
        for r in range(1, R):
            for j in range(q):
                ang = sign * _TWO_PI * (r * j) / m
                vals.append(math.cos(ang))
                vals.append(math.sin(ang))
    return vals


# ---------------------------------------------------------------------------
# In-register radix DFTs used by both kernel families.
# ---------------------------------------------------------------------------

def _radix2_dft(src):
    a0 = (src[0], src[1])
    a1 = (src[2], src[3])
    s0 = _cadd(a0, a1)
    s1 = _csub(a0, a1)
    return [s0[0], s0[1], s1[0], s1[1]]


def _radix4_dft(src, sign):
    """Radix-4 DFT for a0..a3 in src[0..7] (returns 8 expressions)."""
    s = -1 if sign == -1 else 1
    a0 = (src[0], src[1])
    b1 = (src[2], src[3])
    b2 = (src[4], src[5])
    b3 = (src[6], src[7])
    u = _cadd(a0, b2)
    v = _csub(a0, b2)
    u1 = _cadd(b1, b3)
    v1 = _csub(b1, b3)
    y0 = _cadd(u, u1)
    y2 = _csub(u, u1)
    y1 = (v[0] - s * v1[1], v[1] + s * v1[0])
    y3 = (v[0] + s * v1[1], v[1] - s * v1[0])
    return [y0[0], y0[1], y1[0], y1[1], y2[0], y2[1], y3[0], y3[1]]


def _radix8_dft(src, sign):
    """Radix-8 DFT for b0..b7 in src[0..15] (returns 16 expressions).

    Uses a DIT split into two 4-point DFTs and the w8 constants, so the 8-point
    butterfly itself needs no runtime twiddle table.
    """
    c = _SQRT1_2
    b = [(src[2 * r], src[2 * r + 1]) for r in range(8)]

    def dft4(p0, p1, p2, p3):
        u0 = _cadd(p0, p2)
        u1 = _csub(p0, p2)
        u2 = _cadd(p1, p3)
        d = _csub(p1, p3)
        u3 = (-sign * d[1], sign * d[0])  # d * (i*sign)
        return (_cadd(u0, u2), _cadd(u1, u3), _csub(u0, u2), _csub(u1, u3))

    e = dft4(b[0], b[2], b[4], b[6])
    o = dft4(b[1], b[3], b[5], b[7])
    w8 = (c, sign * c)
    w8_3 = (-c, sign * c)
    o2t = (-sign * o[2][1], sign * o[2][0])
    t1 = _cmul(w8, o[1])
    t3 = _cmul(w8_3, o[3])
    y = [
        _cadd(e[0], o[0]),
        _cadd(e[1], t1),
        _cadd(e[2], o2t),
        _cadd(e[3], t3),
        _csub(e[0], o[0]),
        _csub(e[1], t1),
        _csub(e[2], o2t),
        _csub(e[3], t3),
    ]
    out = []
    for k in range(8):
        out.append(y[k][0])
        out.append(y[k][1])
    return out


# ---------------------------------------------------------------------------
# Warp-shuffle kernel (N <= 128).
# ---------------------------------------------------------------------------

def _warp_layout(N):
    W = min(32, N)
    M = 1 if N < 32 else N // W
    bits = int(round(math.log2(W)))
    return W, M, bits


def _warp_tw_values(N, sign):
    W, M, bits = _warp_layout(N)
    vals = []
    for s in range(bits):
        delta = 1 << s
        for j in range(delta):
            ang = sign * _TWO_PI * j / (2 * delta)
            vals.append(math.cos(ang))
            vals.append(math.sin(ang))
    if M > 1:
        for r in range(1, M):
            for lane in range(32):
                ang = sign * _TWO_PI * (lane * r) / N
                vals.append(math.cos(ang))
                vals.append(math.sin(ang))
    if not vals:
        vals = [1.0, 0.0]
    return vals


def _warp_tw_len(N):
    W, M, bits = _warp_layout(N)
    stage_entries = sum(1 << s for s in range(bits)) if bits > 0 else 0
    comb_entries = (M - 1) * 32 if M > 1 else 0
    return max(1, 2 * (stage_entries + comb_entries))


def warp_warps_per_block(N, batch):
    """Heuristic number of transforms per block for the warp kernel."""
    if N <= 32:
        k = 4
    elif N <= 64:
        if batch <= 8:
            k = 1
        elif batch <= 32:
            k = 2
        else:
            k = 4
    else:
        if batch <= 8 or batch >= 512:
            k = 1
        elif batch >= 128:
            k = 4
        else:
            k = 2
    return max(1, min(k, batch))


def build_warp_kernel(BS, N, sign, scale, warps_per_block):
    W, M, bits = _warp_layout(N)
    K = int(warps_per_block)
    grid = (BS + K - 1) // K
    threads = 32 * K
    stage_entries = sum(1 << s for s in range(bits)) if bits > 0 else 0
    twlen = _warp_tw_len(N)
    has_scale = abs(scale - 1.0) > 1e-12
    mb = int(round(math.log2(M))) if M > 1 else 0

    @T.prim_func
    def kernel(
        X: T.Tensor((BS * N * 2,), "float32"),
        TW: T.Tensor((twlen,), "float32"),
        Y: T.Tensor((BS * N * 2,), "float32"),
    ):
        with T.Kernel(grid, threads=threads) as bx:
            gtid = T.get_thread_binding(0)
            lane = gtid % 32
            warp = gtid // 32
            b = bx * K + warp
            reg_re = T.alloc_local((M,), "float32")
            reg_im = T.alloc_local((M,), "float32")
            for r in list(range(M)):
                reg_re[r] = T.Cast("float32", 0.0)
                reg_im[r] = T.Cast("float32", 0.0)
            if b < BS:
                if lane < W:
                    br = _bitrev_expr(lane, bits)
                    for r in list(range(M)):
                        reg_re[r] = X[b * N * 2 + 2 * (M * br + r)]
                        reg_im[r] = X[b * N * 2 + 2 * (M * br + r) + 1]
            for s in list(range(bits)):
                delta = 1 << s
                off = delta - 1
                j = lane & (delta - 1)
                wr = TW[2 * (off + j)]
                wi = TW[2 * (off + j) + 1]
                for r in list(range(M)):
                    ar = reg_re[r]
                    ai = reg_im[r]
                    pr = T.shfl_xor(ar, delta)
                    pi = T.shfl_xor(ai, delta)
                    if (lane & delta) == 0:
                        reg_re[r] = ar + (wr * pr - wi * pi)
                        reg_im[r] = ai + (wr * pi + wi * pr)
                    else:
                        reg_re[r] = pr - (wr * ar - wi * ai)
                        reg_im[r] = pi - (wr * ai + wi * ar)
            if M == 1:
                if b < BS:
                    if lane < W:
                        if has_scale:
                            Y[b * N * 2 + 2 * lane] = reg_re[0] * scale
                            Y[b * N * 2 + 2 * lane + 1] = reg_im[0] * scale
                        else:
                            Y[b * N * 2 + 2 * lane] = reg_re[0]
                            Y[b * N * 2 + 2 * lane + 1] = reg_im[0]
            else:
                comb_base = stage_entries
                for r in list(range(1, M)):
                    wr = TW[2 * (comb_base + (r - 1) * 32 + lane)]
                    wi = TW[2 * (comb_base + (r - 1) * 32 + lane) + 1]
                    ar = reg_re[r]
                    ai = reg_im[r]
                    reg_re[r] = ar * wr - ai * wi
                    reg_im[r] = ar * wi + ai * wr
                tmp_re = T.alloc_local((M,), "float32")
                tmp_im = T.alloc_local((M,), "float32")
                for r in list(range(M)):
                    br_r = _bitrev(r, mb)
                    tmp_re[br_r] = reg_re[r]
                    tmp_im[br_r] = reg_im[r]
                for s in list(range(mb)):
                    delta = 1 << s
                    for base_i in list(range(0, M, 2 * delta)):
                        for jj in list(range(delta)):
                            ang = sign * _TWO_PI * jj / (2 * delta)
                            c = math.cos(ang)
                            sn = math.sin(ang)
                            a_re = tmp_re[base_i + jj]
                            a_im = tmp_im[base_i + jj]
                            b_re = tmp_re[base_i + jj + delta]
                            b_im = tmp_im[base_i + jj + delta]
                            t_re = c * b_re - sn * b_im
                            t_im = c * b_im + sn * b_re
                            tmp_re[base_i + jj] = a_re + t_re
                            tmp_im[base_i + jj] = a_im + t_im
                            tmp_re[base_i + jj + delta] = a_re - t_re
                            tmp_im[base_i + jj + delta] = a_im - t_im
                if b < BS:
                    if lane < W:
                        for k1 in list(range(M)):
                            out_idx = b * N * 2 + 2 * (lane + 32 * k1)
                            if has_scale:
                                Y[out_idx] = tmp_re[k1] * scale
                                Y[out_idx + 1] = tmp_im[k1] * scale
                            else:
                                Y[out_idx] = tmp_re[k1]
                                Y[out_idx + 1] = tmp_im[k1]
    return kernel


# ---------------------------------------------------------------------------
# Shared-memory Stockham kernel (N = 256, 512, 1024).
# ---------------------------------------------------------------------------

def _shared_threads(N, batch):
    """Heuristic threads per transform for the shared-memory kernel."""
    if N == 256 or N == 512:
        return 64
    return 128 if batch < 128 else 64


def build_shared_kernel(BS, N, sign, scale, threads, radices):
    """Build a Stockham FFT kernel with fused first/last stages.

    The first stage reads global memory directly (its butterflies have unit
    twiddles) and the last stage writes global memory directly (its output
    positions are contiguous across threads), removing two shared-memory
    round-trips and two barriers.
    """
    T_py = int(threads)
    offs, tw_entries = _stage_tw_offsets(radices)
    twlen = max(1, 2 * tw_entries)
    has_scale = abs(scale - 1.0) > 1e-12
    L = len(radices)
    assert L >= 2
    R0 = radices[0]
    Rl = radices[-1]
    q_last = N // Rl
    if R0 not in (2, 4, 8) or Rl not in (2, 4, 8):
        raise ValueError(f"unsupported radix pair {R0}/{Rl}")
    buf_len = max(16, 2 * R0, 2 * Rl)

    @T.prim_func
    def kernel(
        X: T.Tensor((BS * N * 2,), "float32"),
        TW: T.Tensor((twlen,), "float32"),
        Y: T.Tensor((BS * N * 2,), "float32"),
    ):
        with T.Kernel(BS, threads=T_py) as bx:
            tid = T.get_thread_binding(0)
            s0 = T.alloc_shared((2 * N,), "float32")
            s1 = T.alloc_shared((2 * N,), "float32")
            bufs = (s0, s1)
            buf = T.alloc_local((buf_len,), "float32")
            tw = T.alloc_local((14,), "float32")
            out = T.alloc_local((buf_len,), "float32")
            # ---- fused first stage: global -> registers -> shared ----------
            nb0 = N // R0
            for u in T.serial((nb0 + T_py - 1) // T_py):
                p = u * T_py + tid
                if p < nb0:
                    for r in list(range(R0)):
                        for v in T.vectorized(2):
                            buf[2 * r + v] = X[bx * N * 2 + 2 * (p + r * nb0) + v]
                    if R0 == 8:
                        y = _radix8_dft(buf, sign)
                    elif R0 == 4:
                        y = _radix4_dft(buf, sign)
                    else:
                        y = _radix2_dft(buf)
                    for e in list(range(2 * R0)):
                        out[e] = y[e]
                    base = p * R0
                    for k1 in list(range(R0)):
                        for v in T.vectorized(2):
                            s0[2 * (base + k1) + v] = out[2 * k1 + v]
            T.sync_threads()
            # ---- middle stages: shared ping-pong --------------------------
            q = R0
            for stage_i in list(range(1, L - 1)):
                R = radices[stage_i]
                m = q * R
                sin = bufs[(stage_i - 1) & 1]
                sout = bufs[stage_i & 1]
                stw = offs[stage_i]
                nb = N // R
                for u in T.serial((nb + T_py - 1) // T_py):
                    p = u * T_py + tid
                    if p < nb:
                        k = p // q
                        j = p % q
                        for r in list(range(R)):
                            for v in T.vectorized(2):
                                buf[2 * r + v] = sin[2 * (p + r * nb) + v]
                        for r in list(range(1, R)):
                            for v in T.vectorized(2):
                                tw[2 * (r - 1) + v] = TW[2 * (stw[r - 1] + j) + v]
                        out[0] = buf[0]
                        out[1] = buf[1]
                        for r in list(range(1, R)):
                            a = (buf[2 * r], buf[2 * r + 1])
                            w = (tw[2 * (r - 1)], tw[2 * (r - 1) + 1])
                            z = _cmul(a, w)
                            out[2 * r] = z[0]
                            out[2 * r + 1] = z[1]
                        if R == 8:
                            y = _radix8_dft(out, sign)
                        elif R == 4:
                            y = _radix4_dft(out, sign)
                        else:
                            y = _radix2_dft(out)
                        for e in list(range(2 * R)):
                            buf[e] = y[e]
                        base = k * m + j
                        for k1 in list(range(R)):
                            for v in T.vectorized(2):
                                sout[2 * (base + k1 * q) + v] = buf[2 * k1 + v]
                T.sync_threads()
                q = m
            # ---- fused last stage: shared -> registers -> global -----------
            sin = bufs[(L - 2) & 1]
            stw = offs[L - 1]
            for u in T.serial((q_last + T_py - 1) // T_py):
                p = u * T_py + tid
                if p < q_last:
                    for r in list(range(Rl)):
                        for v in T.vectorized(2):
                            buf[2 * r + v] = sin[2 * (p + r * q_last) + v]
                    if q_last == 1:
                        if Rl == 8:
                            y = _radix8_dft(buf, sign)
                        elif Rl == 4:
                            y = _radix4_dft(buf, sign)
                        else:
                            y = _radix2_dft(buf)
                        for e in list(range(2 * Rl)):
                            out[e] = y[e]
                        res = out
                    else:
                        for r in list(range(1, Rl)):
                            for v in T.vectorized(2):
                                tw[2 * (r - 1) + v] = TW[2 * (stw[r - 1] + p) + v]
                        out[0] = buf[0]
                        out[1] = buf[1]
                        for r in list(range(1, Rl)):
                            a = (buf[2 * r], buf[2 * r + 1])
                            w = (tw[2 * (r - 1)], tw[2 * (r - 1) + 1])
                            z = _cmul(a, w)
                            out[2 * r] = z[0]
                            out[2 * r + 1] = z[1]
                        if Rl == 8:
                            y = _radix8_dft(out, sign)
                        elif Rl == 4:
                            y = _radix4_dft(out, sign)
                        else:
                            y = _radix2_dft(out)
                        for e in list(range(2 * Rl)):
                            buf[e] = y[e]
                        res = buf
                    for k1 in list(range(Rl)):
                        gidx = bx * N * 2 + 2 * (p + k1 * q_last)
                        if has_scale:
                            for v in T.vectorized(2):
                                Y[gidx + v] = res[2 * k1 + v] * scale
                        else:
                            for v in T.vectorized(2):
                                Y[gidx + v] = res[2 * k1 + v]
    return kernel


# ---------------------------------------------------------------------------
# Plan selection, twiddle cache and kernel dispatch.
# ---------------------------------------------------------------------------

_TWIDDLE_CACHE = {}
_FAST_KERNEL_CACHE = {}


def fast_plan(spec):
    """Return a fast-path plan for *spec*, or None when the DFT fallback is used."""
    if not (spec["in_is_complex"] and spec["out_is_complex"]):
        return None
    if spec["work"] != "float32":
        return None
    if spec["kind"] not in ("fft", "ifft"):
        return None
    in_shape = spec["in_shape"]
    ndim = len(in_shape)
    if spec["dims"] != (ndim - 1,):
        return None
    N = spec["sizes"][-1]
    if N != in_shape[-1]:
        return None
    if not _is_pow2(N) or N > _SHARED_MAX_N:
        return None
    batch = prod(in_shape[:-1])
    if batch <= 0:
        return None
    plan = {
        "N": int(N),
        "batch": int(batch),
        "sign": int(spec["sign"]),
        "scale": float(spec["scale"]),
        "out_shape": tuple(spec["out_shape"]),
        "out_dt": spec["out_dt"],
        "kind": spec["kind"],
    }
    if N <= _WARP_MAX_N:
        plan["family"] = "warp"
        plan["K"] = warp_warps_per_block(N, batch)
    else:
        plan["family"] = "shared"
        plan["radices"] = _radices(N)
        plan["threads"] = _shared_threads(N, batch)
    return plan


def _twiddle_tensor(plan, device):
    N = plan["N"]
    sign = plan["sign"]
    if plan["family"] == "warp":
        tag = "warp"
        vals = _warp_tw_values(N, sign)
        twlen = _warp_tw_len(N)
    else:
        tag = "shared:" + ",".join(str(r) for r in plan["radices"])
        vals = _stage_tw_values(N, sign, plan["radices"])
        _offs, entries = _stage_tw_offsets(plan["radices"])
        twlen = max(1, 2 * entries)
    cache_key = (str(device), tag, N, sign)
    tensor = _TWIDDLE_CACHE.get(cache_key)
    if tensor is None:
        if len(vals) < twlen:
            vals = list(vals) + [0.0] * (twlen - len(vals))
        tensor = torch.tensor(vals[:twlen], dtype=torch.float32, device=device)
        _TWIDDLE_CACHE[cache_key] = tensor
    return tensor


def build_fast_prim(plan):
    """Build the PrimFunc for a plan (used by both build_kernels and impl)."""
    if plan["family"] == "warp":
        return build_warp_kernel(
            plan["batch"], plan["N"], plan["sign"], plan["scale"], plan["K"]
        )
    return build_shared_kernel(
        plan["batch"],
        plan["N"],
        plan["sign"],
        plan["scale"],
        plan["threads"],
        plan["radices"],
    )


def run_fast(name, cfg, plan, self_t):
    """Run the fast kernel for *plan* on *self_t* and return the output tensor."""
    device = self_t.device
    key = config_key(cfg) + "|" + name + "|" + str(device) + "|cuda|fast"
    cached = _FAST_KERNEL_CACHE.get(key)
    if cached is None:
        tw = _twiddle_tensor(plan, device)
        prim = build_fast_prim(plan)
        kernel = compile_prim_func(name, key, prim, "cuda")
        cached = (kernel, tw)
        _FAST_KERNEL_CACHE[key] = cached
    kernel, tw = cached
    N = plan["N"]
    out_buf = torch.empty(plan["batch"] * N * 2, dtype=torch.float32, device=device)
    x_buf = flatten_tensor(self_t)
    kernel(x_buf, tw, out_buf)
    return unflatten_tensor(out_buf, plan["out_shape"], plan["out_dt"])


__all__ = ["fast_plan", "build_fast_prim", "run_fast"]
