"""Tuned CUDA implicit-GEMM kernel for 3x3 stride-1 pad-1 convolutions (strict FP32).

The v001 conv kernel computes one output scalar per thread.  This kernel tiles the
output positions (BM) and output channels (BN) across a thread block, loads the
input halo once per channel tile into shared memory (with the three kernel-column
shifts pre-materialised), keeps the patch in shared memory as an im2col tile and
accumulates TM x TN outputs per thread in registers, using vectorised 128-bit
shared-memory loads and TileLang's software pipeline for the weight copies.
"""

import torch
import tilelang.language as T

from ...common import compile_prim_func, config_key

NOT_TUNED = None
_PRIM_CACHE = {}


def _cfg(BN, BM, threads, TM, TN, kc):
    return {"BN": BN, "BM": BM, "threads": threads, "TM": TM, "TN": TN, "kc": kc}


def _valid(tile, OH, OW, Cin, Cout):
    BM, BN = tile["BM"], tile["BN"]
    TM, TN, kc = tile["TM"], tile["TN"], tile["kc"]
    if BM % OW != 0 or OW % TM != 0 or OW % 4 != 0:
        return False
    if OH % (BM // OW) != 0:
        return False
    if Cin % kc != 0 or Cout % BN != 0:
        return False
    if TM % 4 != 0 or TN % 4 != 0:
        return False
    threads = tile["threads"]
    n_tx = BN // TN
    if n_tx == 0 or threads % n_tx != 0:
        return False
    m_tx = threads // n_tx
    if m_tx * TM != BM or BM % threads != 0:
        return False
    return True


def pick_conv_config(N, OH, OW, Cin, Cout, kc_pref=None):
    """Pick a tile configuration that satisfies all alignment constraints."""
    if OH == 32 and OW == 32 and Cin == 32 and Cout == 32:
        if N <= 4:
            preferred = [_cfg(16, 128, 128, 4, 4, 8), _cfg(16, 64, 64, 4, 4, 8)]
        elif N <= 8:
            preferred = [_cfg(16, 256, 128, 8, 4, 8), _cfg(16, 128, 128, 4, 4, 8)]
        elif N <= 16:
            preferred = [_cfg(16, 512, 256, 8, 4, 8), _cfg(16, 256, 128, 8, 4, 8)]
        else:
            preferred = [_cfg(16, 512, 256, 8, 4, 4), _cfg(32, 256, 128, 16, 4, 4)]
    else:
        preferred = [
            _cfg(32 if Cout % 32 == 0 else 16, 128, 128, 4, 4, 8 if Cin % 8 == 0 else 4),
            _cfg(16, 64, 64, 4, 4, 8 if Cin % 8 == 0 else 4),
        ]
    for tile in preferred:
        if _valid(tile, OH, OW, Cin, Cout):
            return tile
    return None


def build_tuned_conv_prim(cfg, p):
    if bool(cfg.get("transposed", False)):
        return None
    if p["kH"] != 3 or p["kW"] != 3:
        return None
    if p["sH"] != 1 or p["sW"] != 1 or p["pH"] != 1 or p["pW"] != 1:
        return None
    if p["dH"] != 1 or p["dW"] != 1 or p["groups"] != 1:
        return None
    N, Cin, H, W = p["input_shape"]
    Cout = p["Cout"]
    OH, OW = p["out_shape"][2], p["out_shape"][3]
    if OH != H or OW != W:
        return None
    tile = pick_conv_config(N, OH, OW, Cin, Cout)
    if tile is None:
        return None
    return _build_conv_prim(N, Cin, H, W, Cout, OH, OW, tile)


def _build_conv_prim(N, Cin, H, W, Cout, OH, OW, tile):
    BN, BM, threads = tile["BN"], tile["BM"], tile["threads"]
    TM, TN, kc = tile["TM"], tile["TN"], tile["kc"]
    n_tx = BN // TN
    m_tx = threads // n_tx
    tile_rows = BM // OW
    nk = Cin // kc
    BK = kc * 9
    K = Cin * 9
    halo_rows = tile_rows + 2
    tiles_m = OH // tile_rows
    wvec = OW // 4
    nchunks = kc * halo_rows * wvec
    ppt = BM // threads

    @T.prim_func
    def main(inp: T.Tensor((N, Cin, H, W), "float32"), wt: T.Tensor((Cout, K), "float32"),
             bias: T.Tensor((Cout,), "float32"), out: T.Tensor((N, Cout, OH, OW), "float32")):
        with T.Kernel(N * tiles_m, Cout // BN, threads=threads) as (bx, by):
            Halo = T.alloc_shared((kc, halo_rows, 3, OW), "float32")
            Bs = T.alloc_shared((BK, BN), "float32")
            Cs = T.alloc_shared((BN, BM + 1), "float32")
            acc = T.alloc_local((TM, TN), "float32")
            ra = T.alloc_local((TM,), "float32")
            rb = T.alloc_local((TN,), "float32")
            vin = T.alloc_local((4,), "float32")
            tx = T.get_thread_binding(0)
            tn = tx % n_tx
            tm = tx // n_tx
            col0 = tn * TN
            row0 = tm * TM
            row_tile = row0 // OW
            ow_tile = row0 % OW
            n_idx = bx // tiles_m
            oh0 = (bx % tiles_m) * tile_rows
            co_base = by * BN
            for i in T.unroll(TM):
                for j in T.unroll(TN):
                    acc[i, j] = bias[co_base + col0 + j]
            for ko in T.serial(nk):
                edges = kc * halo_rows
                for r in T.unroll((edges + threads - 1) // threads):
                    e = tx + r * threads
                    if e < edges:
                        ci_e = e // halo_rows
                        hh_e = e % halo_rows
                        Halo[ci_e, hh_e, 0, 0] = 0.0
                        Halo[ci_e, hh_e, 2, OW - 1] = 0.0
                for r in T.unroll((nchunks + threads - 1) // threads):
                    lin = tx + r * threads
                    if lin < nchunks:
                        iw4 = lin % wvec
                        rem = lin // wvec
                        hh = rem % halo_rows
                        ci_l = rem // halo_rows
                        ih = oh0 - 1 + hh
                        if ih >= 0 and ih < H:
                            for v in T.vectorized(4):
                                vin[v] = inp[n_idx, ko * kc + ci_l, ih, iw4 * 4 + v]
                            for v in T.unroll(4):
                                iw = iw4 * 4 + v
                                Halo[ci_l, hh, 1, iw] = vin[v]
                                if iw <= OW - 2:
                                    Halo[ci_l, hh, 0, iw + 1] = vin[v]
                                if iw >= 1:
                                    Halo[ci_l, hh, 2, iw - 1] = vin[v]
                        else:
                            for v in T.unroll(4):
                                iw = iw4 * 4 + v
                                Halo[ci_l, hh, 1, iw] = 0.0
                                if iw <= OW - 2:
                                    Halo[ci_l, hh, 0, iw + 1] = 0.0
                                if iw >= 1:
                                    Halo[ci_l, hh, 2, iw - 1] = 0.0
                for r in T.unroll((BK * BN + threads - 1) // threads):
                    lin = tx + r * threads
                    if lin < BK * BN:
                        kk = lin % BK
                        co_l = lin // BK
                        Bs[kk, co_l] = wt[co_base + co_l, ko * BK + kk]
                T.sync_threads()
                for ci_l in T.unroll(kc):
                    for kh in T.unroll(3):
                        for kw in T.unroll(3):
                            kk = ci_l * 9 + kh * 3 + kw
                            for i4 in T.unroll(TM // 4):
                                for v in T.vectorized(4):
                                    ra[i4 * 4 + v] = Halo[ci_l, row_tile + kh, kw, ow_tile + i4 * 4 + v]
                            for j4 in T.unroll(TN // 4):
                                for v in T.vectorized(4):
                                    rb[j4 * 4 + v] = Bs[kk, col0 + j4 * 4 + v]
                            for i in T.unroll(TM):
                                for j in T.unroll(TN):
                                    acc[i, j] = acc[i, j] + ra[i] * rb[j]
                T.sync_threads()
            for i in T.unroll(TM):
                for j in T.unroll(TN):
                    Cs[col0 + j, row0 + i] = acc[i, j]
            T.sync_threads()
            for p in T.unroll(ppt):
                pos = tx + p * threads
                for co in T.unroll(BN):
                    out[n_idx, co_base + co, oh0 + pos // OW, pos % OW] = Cs[co, pos]

    return main


def run_tuned_conv(inputs, cfg, p):
    _ck = config_key({"cfg": cfg, "input_shape": list(p["input_shape"]), "weight_shape": list(p["weight_shape"]), "out_shape": list(p["out_shape"])})
    prim = _PRIM_CACHE.get(_ck)
    if prim is None:
        prim = build_tuned_conv_prim(cfg, p)
        if prim is None:
            return NOT_TUNED
        _PRIM_CACHE[_ck] = prim
    x, w, b = inputs["input"], inputs["weight"], inputs["bias"]
    if x.device.type != "cuda" or not (x.is_contiguous() and w.is_contiguous() and b.is_contiguous()):
        return NOT_TUNED
    N, Cin, H, W = p["input_shape"]
    Cout = p["Cout"]
    OH, OW = p["out_shape"][2], p["out_shape"][3]
    wf = w.reshape(Cout, Cin * 9)
    out = torch.empty((N, Cout, OH, OW), dtype=torch.float32, device=x.device)
    key = config_key({"input_shape": list(p["input_shape"]), "weight_shape": list(p["weight_shape"]), "tile": pick_conv_config(N, OH, OW, Cin, Cout)}) + "|tuned_conv"
    kernel = compile_prim_func("conv2d", key, prim, "cuda")
    kernel(x, wf, b, out)
    return out


__all__ = [
    "NOT_TUNED",
    "pick_conv_config",
    "build_tuned_conv_prim",
    "run_tuned_conv",
]