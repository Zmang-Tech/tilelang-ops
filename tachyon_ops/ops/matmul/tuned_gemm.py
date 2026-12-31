"""Tuned CUDA kernels for the matmul family (strict FP32).

The v001 baseline computes one scalar dot product per thread.  The kernels here
use shared-memory tiling, register accumulation (TM x TN per thread), vectorised
shared-memory / global accesses and TileLang's software pipeline (``T.Pipelined``
+ ``T.copy``).  They are selected only on CUDA for aligned float32 shapes; CANN
and unaligned / exotic shapes keep using the existing scalar flat kernel.
"""

import torch
import tilelang.language as T

from ...common import compile_prim_func, config_key, normalize_backend

NOT_TUNED = None  # returned by cuda_impl_* when the tuned path does not apply
_PRIM_CACHE = {}  # host-side PrimFunc cache (avoids rebuilding TIR on every eager call)


def _cfg(BM, BN, BK, TM, TN, threads, stages):
    return {"BM": BM, "BN": BN, "BK": BK, "TM": TM, "TN": TN, "threads": threads, "stages": stages}


def pick_gemm_config(M: int, N: int, K: int):
    """Pick a tile configuration for an aligned M x K @ K x N FP32 GEMM."""
    if M == N == K:
        if M <= 128:
            return _cfg(32, 32, 16, 4, 4, 64, 2)
        if M <= 256:
            return _cfg(32, 32, 16, 4, 4, 64, 3)
        if M <= 384:
            return _cfg(32, 32, 32, 4, 4, 64, 2)
        if M <= 512:
            return _cfg(64, 64, 64, 8, 4, 128, 2)
        if M % 128 == 0 and K % 32 == 0:
            return _cfg(128, 128, 32, 8, 8, 256, 2)
        return _cfg(64, 64, 32, 8, 4, 128, 2)
    candidates = [
        _cfg(64, 64, 32, 8, 4, 128, 2),
        _cfg(64, 64, 16, 8, 4, 128, 2),
        _cfg(32, 32, 16, 4, 4, 64, 2),
    ]
    for cfg in candidates:
        if (M % cfg["BM"] == 0 and N % cfg["BN"] == 0 and K % cfg["BK"] == 0
                and N % 4 == 0 and M * N * K >= 32 ** 3):
            return cfg
    return None


def pick_bmm_config(B: int, M: int, N: int, K: int):
    if M == N == K == 128:
        return _cfg(32, 32, 16, 4, 4, 64, 2)
    return pick_gemm_config(M, N, K)


def _build_mm_prim(M, N, K, cfg):
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    TM, TN, threads, stages = cfg["TM"], cfg["TN"], cfg["threads"], cfg["stages"]
    n_tx = BN // TN
    m_tx = threads // n_tx
    assert m_tx * TM == BM and n_tx * TN == BN
    nk = K // BK

    @T.prim_func
    def main(A: T.Tensor((M, K), "float32"), Bm: T.Tensor((K, N), "float32"), C: T.Tensor((M, N), "float32")):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (bx, by):
            As = T.alloc_shared((BM, BK), "float32")
            Bs = T.alloc_shared((BK, BN), "float32")
            acc = T.alloc_local((TM, TN), "float32")
            ra = T.alloc_local((TM,), "float32")
            rb = T.alloc_local((TN,), "float32")
            tx = T.get_thread_binding(0)
            tn = tx % n_tx
            tm = tx // n_tx
            row0 = tm * TM
            col0 = tn * TN
            for i, j in T.grid(TM, TN):
                acc[i, j] = 0.0
            for ko in T.Pipelined(nk, num_stages=stages):
                T.copy(A[by * BM, ko * BK], As)
                T.copy(Bm[ko * BK, bx * BN], Bs)
                T.sync_threads()
                for kk in T.serial(BK):
                    for i in T.unroll(TM):
                        ra[i] = As[row0 + i, kk]
                    for j4 in T.unroll(TN // 4):
                        for v in T.vectorized(4):
                            rb[j4 * 4 + v] = Bs[kk, col0 + j4 * 4 + v]
                    for i in T.unroll(TM):
                        for j in T.unroll(TN):
                            acc[i, j] = acc[i, j] + ra[i] * rb[j]
                T.sync_threads()
            for i in T.unroll(TM):
                for j4 in T.unroll(TN // 4):
                    for v in T.vectorized(4):
                        C[by * BM + row0 + i, bx * BN + col0 + j4 * 4 + v] = acc[i, j4 * 4 + v]

    return main


def _build_bmm_prim(B, M, N, K, cfg):
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    TM, TN, threads, stages = cfg["TM"], cfg["TN"], cfg["threads"], cfg["stages"]
    n_tx = BN // TN
    m_tx = threads // n_tx
    assert m_tx * TM == BM and n_tx * TN == BN
    nk = K // BK

    @T.prim_func
    def main(A: T.Tensor((B, M, K), "float32"), Bm: T.Tensor((B, K, N), "float32"), C: T.Tensor((B, M, N), "float32")):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), B, threads=threads) as (bx, by, bz):
            As = T.alloc_shared((BM, BK), "float32")
            Bs = T.alloc_shared((BK, BN), "float32")
            acc = T.alloc_local((TM, TN), "float32")
            ra = T.alloc_local((TM,), "float32")
            rb = T.alloc_local((TN,), "float32")
            tx = T.get_thread_binding(0)
            tn = tx % n_tx
            tm = tx // n_tx
            row0 = tm * TM
            col0 = tn * TN
            for i, j in T.grid(TM, TN):
                acc[i, j] = 0.0
            for ko in T.Pipelined(nk, num_stages=stages):
                T.copy(A[bz, by * BM, ko * BK], As)
                T.copy(Bm[bz, ko * BK, bx * BN], Bs)
                T.sync_threads()
                for kk in T.serial(BK):
                    for i in T.unroll(TM):
                        ra[i] = As[row0 + i, kk]
                    for j4 in T.unroll(TN // 4):
                        for v in T.vectorized(4):
                            rb[j4 * 4 + v] = Bs[kk, col0 + j4 * 4 + v]
                    for i in T.unroll(TM):
                        for j in T.unroll(TN):
                            acc[i, j] = acc[i, j] + ra[i] * rb[j]
                T.sync_threads()
            for i in T.unroll(TM):
                for j4 in T.unroll(TN // 4):
                    for v in T.vectorized(4):
                        C[bz, by * BM + row0 + i, bx * BN + col0 + j4 * 4 + v] = acc[i, j4 * 4 + v]

    return main


def _build_addmm_prim(M, N, K, cfg, alpha, beta):
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    TM, TN, threads, stages = cfg["TM"], cfg["TN"], cfg["threads"], cfg["stages"]
    n_tx = BN // TN
    m_tx = threads // n_tx
    assert m_tx * TM == BM and n_tx * TN == BN
    nk = K // BK

    @T.prim_func
    def main(A: T.Tensor((M, K), "float32"), Bm: T.Tensor((K, N), "float32"),
             Cin: T.Tensor((M, N), "float32"), Out: T.Tensor((M, N), "float32")):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (bx, by):
            As = T.alloc_shared((BM, BK), "float32")
            Bs = T.alloc_shared((BK, BN), "float32")
            acc = T.alloc_local((TM, TN), "float32")
            ra = T.alloc_local((TM,), "float32")
            rb = T.alloc_local((TN,), "float32")
            tx = T.get_thread_binding(0)
            tn = tx % n_tx
            tm = tx // n_tx
            row0 = tm * TM
            col0 = tn * TN
            for i, j in T.grid(TM, TN):
                acc[i, j] = 0.0
            for ko in T.Pipelined(nk, num_stages=stages):
                T.copy(A[by * BM, ko * BK], As)
                T.copy(Bm[ko * BK, bx * BN], Bs)
                T.sync_threads()
                for kk in T.serial(BK):
                    for i in T.unroll(TM):
                        ra[i] = As[row0 + i, kk]
                    for j4 in T.unroll(TN // 4):
                        for v in T.vectorized(4):
                            rb[j4 * 4 + v] = Bs[kk, col0 + j4 * 4 + v]
                    for i in T.unroll(TM):
                        for j in T.unroll(TN):
                            acc[i, j] = acc[i, j] + ra[i] * rb[j]
                T.sync_threads()
            for i in T.unroll(TM):
                for j4 in T.unroll(TN // 4):
                    for v in T.vectorized(4):
                        Out[by * BM + row0 + i, bx * BN + col0 + j4 * 4 + v] = (
                            alpha * acc[i, j4 * 4 + v]
                            + beta * Cin[by * BM + row0 + i, bx * BN + col0 + j4 * 4 + v]
                        )

    return main


def _eligible(cfg, keys, dtype_keys=("dtype",)):
    for k in dtype_keys:
        if k in cfg and str(cfg[k]) != "float32":
            return False
    return all(k in cfg for k in keys)


def cuda_build_kernels_mm(cfg):
    if not _eligible(cfg, ("m", "k", "n")):
        return None
    M, K, N = int(cfg["m"]), int(cfg["k"]), int(cfg["n"])
    tile = pick_gemm_config(M, N, K)
    if tile is None:
        return None
    return [_build_mm_prim(M, N, K, tile)]


def cuda_impl_mm(inputs, cfg):
    if not _eligible(cfg, ("m", "k", "n")):
        return NOT_TUNED
    M, K, N = int(cfg["m"]), int(cfg["k"]), int(cfg["n"])
    A, B = inputs["self"], inputs["mat2"]
    if A.device.type != "cuda" or not (A.is_contiguous() and B.is_contiguous()):
        return NOT_TUNED
    tile = pick_gemm_config(M, N, K)
    if tile is None:
        return NOT_TUNED
    key = config_key({"m": M, "n": N, "k": K, "tile": tile}) + "|tuned_mm"
    prim = _PRIM_CACHE.get(key)
    if prim is None:
        prim = _build_mm_prim(M, N, K, tile)
        _PRIM_CACHE[key] = prim
    kernel = compile_prim_func("mm", key, prim, "cuda")
    out = torch.empty((M, N), dtype=torch.float32, device=A.device)
    kernel(A, B, out)
    return out


def cuda_build_kernels_bmm(cfg):
    if not _eligible(cfg, ("b", "m", "k", "n")):
        return None
    B, M, K, N = int(cfg["b"]), int(cfg["m"]), int(cfg["k"]), int(cfg["n"])
    tile = pick_bmm_config(B, M, N, K)
    if tile is None:
        return None
    return [_build_bmm_prim(B, M, N, K, tile)]


def cuda_impl_bmm(inputs, cfg):
    if not _eligible(cfg, ("b", "m", "k", "n")):
        return NOT_TUNED
    B, M, K, N = int(cfg["b"]), int(cfg["m"]), int(cfg["k"]), int(cfg["n"])
    A, Bm = inputs["self"], inputs["mat2"]
    if A.device.type != "cuda" or not (A.is_contiguous() and Bm.is_contiguous()):
        return NOT_TUNED
    tile = pick_bmm_config(B, M, N, K)
    if tile is None:
        return NOT_TUNED
    key = config_key({"b": B, "m": M, "n": N, "k": K, "tile": tile}) + "|tuned_bmm"
    prim = _PRIM_CACHE.get(key)
    if prim is None:
        prim = _build_bmm_prim(B, M, N, K, tile)
        _PRIM_CACHE[key] = prim
    kernel = compile_prim_func("bmm", key, prim, "cuda")
    out = torch.empty((B, M, N), dtype=torch.float32, device=A.device)
    kernel(A, Bm, out)
    return out


def cuda_build_kernels_addmm(cfg):
    if not _eligible(cfg, ("m", "k", "n")):
        return None
    M, K, N = int(cfg["m"]), int(cfg["k"]), int(cfg["n"])
    tile = pick_gemm_config(M, N, K)
    if tile is None:
        return None
    return [_build_addmm_prim(M, N, K, tile, float(cfg.get("alpha", 1.0)), float(cfg.get("beta", 1.0)))]


def cuda_impl_addmm(inputs, cfg, inplace=False):
    if inplace or not _eligible(cfg, ("m", "k", "n")):
        return NOT_TUNED
    M, K, N = int(cfg["m"]), int(cfg["k"]), int(cfg["n"])
    C, A, B = inputs["self"], inputs["mat1"], inputs["mat2"]
    if (A.device.type != "cuda" or not (A.is_contiguous() and B.is_contiguous() and C.is_contiguous())
            or tuple(C.shape) != (M, N)):
        return NOT_TUNED
    tile = pick_gemm_config(M, N, K)
    if tile is None:
        return NOT_TUNED
    alpha, beta = float(cfg.get("alpha", 1.0)), float(cfg.get("beta", 1.0))
    key = config_key({"m": M, "n": N, "k": K, "tile": tile, "alpha": alpha, "beta": beta}) + "|tuned_addmm"
    prim = _PRIM_CACHE.get(key)
    if prim is None:
        prim = _build_addmm_prim(M, N, K, tile, alpha, beta)
        _PRIM_CACHE[key] = prim
    kernel = compile_prim_func("addmm", key, prim, "cuda")
    out = torch.empty((M, N), dtype=torch.float32, device=A.device)
    kernel(A, B, C, out)
    return out


def _simple_matmul_shapes(cfg):
    a_shape = tuple(int(d) for d in cfg.get("a_shape", []))
    b_shape = tuple(int(d) for d in cfg.get("b_shape", []))
    if len(a_shape) == 2 and len(b_shape) == 2:
        return (int(a_shape[0]), int(a_shape[1]), int(b_shape[1])), a_shape, b_shape, None
    if len(a_shape) == 3 and len(b_shape) == 3 and a_shape[0] == b_shape[0]:
        return (int(a_shape[0]), int(a_shape[1]), int(a_shape[2])), a_shape, b_shape, int(a_shape[0])
    return None, a_shape, b_shape, None


def cuda_build_kernels_matmul(cfg):
    if str(cfg.get("dtype", "float32")) != "float32":
        return None
    _, a_shape, b_shape, batch = _simple_matmul_shapes(cfg)
    if batch is None and len(a_shape) == 2 and len(b_shape) == 2:
        M, K, N = int(a_shape[0]), int(a_shape[1]), int(b_shape[1])
        tile = pick_gemm_config(M, N, K)
        if tile is not None:
            return [_build_mm_prim(M, N, K, tile)]
    elif batch is not None:
        B, M, K = int(a_shape[0]), int(a_shape[1]), int(a_shape[2])
        N = int(b_shape[2])
        tile = pick_bmm_config(B, M, N, K)
        if tile is not None:
            return [_build_bmm_prim(B, M, N, K, tile)]
    return None


def cuda_impl_matmul(inputs, cfg):
    if str(cfg.get("dtype", "float32")) != "float32":
        return NOT_TUNED
    a_shape = tuple(int(d) for d in cfg.get("a_shape", []))
    b_shape = tuple(int(d) for d in cfg.get("b_shape", []))
    A, B = inputs["self"], inputs["other"]
    if A.device.type != "cuda" or not (A.is_contiguous() and B.is_contiguous()):
        return NOT_TUNED
    if len(a_shape) == 2 and len(b_shape) == 2:
        M, K = int(a_shape[0]), int(a_shape[1])
        N = int(b_shape[1])
        tile = pick_gemm_config(M, N, K)
        if tile is None:
            return NOT_TUNED
        key = config_key({"m": M, "n": N, "k": K, "tile": tile}) + "|tuned_matmul"
        prim = _PRIM_CACHE.get(key)
        if prim is None:
            prim = _build_mm_prim(M, N, K, tile)
            _PRIM_CACHE[key] = prim
        kernel = compile_prim_func("matmul", key, prim, "cuda")
        out = torch.empty((M, N), dtype=torch.float32, device=A.device)
        kernel(A, B, out)
        return out
    if len(a_shape) == 3 and len(b_shape) == 3 and a_shape[0] == b_shape[0]:
        Bn, M, K = int(a_shape[0]), int(a_shape[1]), int(a_shape[2])
        N = int(b_shape[2])
        tile = pick_bmm_config(Bn, M, N, K)
        if tile is None:
            return NOT_TUNED
        key = config_key({"b": Bn, "m": M, "n": N, "k": K, "tile": tile}) + "|tuned_matmul"
        prim = _PRIM_CACHE.get(key)
        if prim is None:
            prim = _build_bmm_prim(Bn, M, N, K, tile)
            _PRIM_CACHE[key] = prim
        kernel = compile_prim_func("matmul", key, prim, "cuda")
        out = torch.empty((Bn, M, N), dtype=torch.float32, device=A.device)
        kernel(A, B, out)
        return out
    return NOT_TUNED


__all__ = [
    "NOT_TUNED",
    "pick_gemm_config",
    "pick_bmm_config",
    "cuda_build_kernels_mm",
    "cuda_impl_mm",
    "cuda_build_kernels_bmm",
    "cuda_impl_bmm",
    "cuda_build_kernels_addmm",
    "cuda_impl_addmm",
    "cuda_build_kernels_matmul",
    "cuda_impl_matmul",
]