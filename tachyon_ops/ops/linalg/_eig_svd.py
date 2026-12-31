"""Eigen, SVD and matrix exponential family.

Covers: linalg_eig, linalg_eigvals, svd, linalg_matrix_exp.

Algorithm notes:
* eig/eigvals: Faddeev-LeVerrier characteristic polynomial (float32) followed by
  Durand-Kerner root finding (complex arithmetic on real/imag pairs). Eigenvectors
  come from a full-pivot Gauss-Jordan nullspace solve of (A - lambda I).  Tested
  for 2x2..3x3; float32 characteristic-polynomial conditioning degrades beyond n=3.
* svd: symmetric Jacobi eigendecomposition of A^T A (m >= n) or A A^T (m < n)
  and U/V reconstruction; singular values sorted descending.
* linalg_matrix_exp: scaling and squaring with a 20-term Taylor series.
"""

import numpy as np
import torch
import tilelang.language as T

from ...common import flatten_tensor, unflatten_tensor
from ...flat import Slot
from ._core import (
    _cpu_c128,
    _cpu_f64,
    check_shapes_dtypes,
    deterministic_tensor,
    make_case,
    match_eigenvalues,
)


def _eig_macro(c, compute_vectors):
    N = int(c["n"])
    ITERS = int(c.get("iters", 100))

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        if bx == 0 and tid == 0:
            A = T.alloc_local((N * N,), "float32")
            Bm = T.alloc_local((N * N,), "float32")
            Cm = T.alloc_local((N * N,), "float32")
            coeff = T.alloc_local((N + 1,), "float32")
            root_re = T.alloc_local((N,), "float32")
            root_im = T.alloc_local((N,), "float32")
            nre = T.alloc_local((N,), "float32")
            nim = T.alloc_local((N,), "float32")
            E_re = T.alloc_local((N * N,), "float32")
            E_im = T.alloc_local((N * N,), "float32")
            colorder = T.alloc_local((N,), "int32")
            vre = T.alloc_local((N,), "float32")
            vim = T.alloc_local((N,), "float32")

            for i in T.serial(N):
                for j in T.serial(N):
                    A[i * N + j] = I0[i * N + j]

            # --- Faddeev-LeVerrier characteristic polynomial ---
            coeff[0] = 1.0
            for i in T.serial(N):
                for j in T.serial(N):
                    Bm[i * N + j] = T.if_then_else(i == j, 1.0, 0.0)
            kf = T.alloc_var("float32")
            kf = 1.0
            for kk in T.serial(N):
                for i in T.serial(N):
                    for j in T.serial(N):
                        s = T.alloc_var("float32")
                        s = 0.0
                        for l in T.serial(N):
                            s = s + A[i * N + l] * Bm[l * N + j]
                        Cm[i * N + j] = s
                tr = T.alloc_var("float32")
                tr = 0.0
                for i in T.serial(N):
                    tr = tr + Cm[i * N + i]
                ck = -tr / kf
                coeff[kk + 1] = ck
                for i in T.serial(N):
                    for j in T.serial(N):
                        if i == j:
                            Bm[i * N + j] = Cm[i * N + j] + ck
                        else:
                            Bm[i * N + j] = Cm[i * N + j]
                kf = kf + 1.0

            # --- Durand-Kerner roots (initial points (0.4 + 0.9i)^k) ---
            for k in T.serial(N):
                pwr_re = T.alloc_var("float32")
                pwr_im = T.alloc_var("float32")
                pwr_re = 1.0
                pwr_im = 0.0
                for p in T.serial(N):
                    if p < k:
                        mre = pwr_re * 0.4 - pwr_im * 0.9
                        mim = pwr_re * 0.9 + pwr_im * 0.4
                        pwr_re = mre
                        pwr_im = mim
                root_re[k] = pwr_re
                root_im[k] = pwr_im
            for it in T.serial(ITERS):
                for k in T.serial(N):
                    pr = T.alloc_var("float32")
                    pi = T.alloc_var("float32")
                    pr = coeff[0]
                    pi = 0.0
                    for d in T.serial(N):
                        hre = pr * root_re[k] - pi * root_im[k] + coeff[d + 1]
                        him = pr * root_im[k] + pi * root_re[k]
                        pr = hre
                        pi = him
                    den_re = T.alloc_var("float32")
                    den_im = T.alloc_var("float32")
                    den_re = 1.0
                    den_im = 0.0
                    for j in T.serial(N):
                        if j != k:
                            xr = root_re[k] - root_re[j]
                            xi = root_im[k] - root_im[j]
                            dre = den_re * xr - den_im * xi
                            dim = den_re * xi + den_im * xr
                            den_re = dre
                            den_im = dim
                    dd = den_re * den_re + den_im * den_im
                    if dd > 1e-20:
                        qre = (pr * den_re + pi * den_im) / dd
                        qim = (pi * den_re - pr * den_im) / dd
                        nre[k] = root_re[k] - qre
                        nim[k] = root_im[k] - qim
                    else:
                        nre[k] = root_re[k]
                        nim[k] = root_im[k]
                for k in T.serial(N):
                    root_re[k] = nre[k]
                    root_im[k] = nim[k]

            for k in T.serial(N):
                O0[2 * k] = root_re[k]
                O0[2 * k + 1] = root_im[k]

            # --- eigenvectors: nullspace of (A - lambda_k I) ---
            if compute_vectors:
                for k in T.serial(N):
                    for i in T.serial(N):
                        for j in T.serial(N):
                            if i == j:
                                E_re[i * N + j] = A[i * N + j] - root_re[k]
                                E_im[i * N + j] = -root_im[k]
                            else:
                                E_re[i * N + j] = A[i * N + j]
                                E_im[i * N + j] = 0.0
                    for cidx in T.serial(N):
                        colorder[cidx] = cidx
                    for s in T.serial(N - 1):
                        best = T.alloc_var("float32")
                        bi = T.alloc_var("int32")
                        bj = T.alloc_var("int32")
                        best = -1.0
                        bi = s
                        bj = s
                        for i in T.serial(N):
                            if i >= s:
                                for j in T.serial(N):
                                    if j >= s:
                                        mag = E_re[i * N + j] * E_re[i * N + j] + E_im[i * N + j] * E_im[i * N + j]
                                        if mag > best:
                                            best = mag
                                            bi = i
                                            bj = j
                        if bi != s:
                            for j in T.serial(N):
                                tr1 = T.alloc_var("float32")
                                tr1 = E_re[s * N + j]
                                E_re[s * N + j] = E_re[bi * N + j]
                                E_re[bi * N + j] = tr1
                                ti1 = T.alloc_var("float32")
                                ti1 = E_im[s * N + j]
                                E_im[s * N + j] = E_im[bi * N + j]
                                E_im[bi * N + j] = ti1
                        if bj != s:
                            for i in T.serial(N):
                                tr2 = T.alloc_var("float32")
                                tr2 = E_re[i * N + s]
                                E_re[i * N + s] = E_re[i * N + bj]
                                E_re[i * N + bj] = tr2
                                ti2 = T.alloc_var("float32")
                                ti2 = E_im[i * N + s]
                                E_im[i * N + s] = E_im[i * N + bj]
                                E_im[i * N + bj] = ti2
                            ctmp = T.alloc_var("int32")
                            ctmp = colorder[s]
                            colorder[s] = colorder[bj]
                            colorder[bj] = ctmp
                        piv_re = E_re[s * N + s]
                        piv_im = E_im[s * N + s]
                        pmag = piv_re * piv_re + piv_im * piv_im
                        if pmag > 1e-24:
                            for j in T.serial(N):
                                ar = E_re[s * N + j]
                                ai = E_im[s * N + j]
                                E_re[s * N + j] = (ar * piv_re + ai * piv_im) / pmag
                                E_im[s * N + j] = (ai * piv_re - ar * piv_im) / pmag
                            for i in T.serial(N):
                                if i != s:
                                    fr = E_re[i * N + s]
                                    fi = E_im[i * N + s]
                                    for j in T.serial(N):
                                        E_re[i * N + j] = E_re[i * N + j] - (fr * E_re[s * N + j] - fi * E_im[s * N + j])
                                        E_im[i * N + j] = E_im[i * N + j] - (fr * E_im[s * N + j] + fi * E_re[s * N + j])
                    for i in T.serial(N):
                        vre[i] = 0.0
                        vim[i] = 0.0
                    freec = T.alloc_var("int32")
                    freec = colorder[N - 1]
                    vre[freec] = 1.0
                    for s in T.serial(N - 1):
                        pcol = T.alloc_var("int32")
                        pcol = colorder[s]
                        vre[pcol] = -E_re[s * N + (N - 1)]
                        vim[pcol] = -E_im[s * N + (N - 1)]
                    vsq = T.alloc_var("float32")
                    vsq = 0.0
                    for i in T.serial(N):
                        vsq = vsq + vre[i] * vre[i] + vim[i] * vim[i]
                    vnrm = T.sqrt(vsq)
                    if vnrm > 1e-20:
                        for i in T.serial(N):
                            vre[i] = vre[i] / vnrm
                            vim[i] = vim[i] / vnrm
                    for i in T.serial(N):
                        O1[2 * (i * N + k)] = vre[i]
                        O1[2 * (i * N + k) + 1] = vim[i]

    return body


def _eig_compare(actual, expected, c, with_vectors):
    n = c["n"]
    if with_vectors:
        ok, msg = check_shapes_dtypes(actual, expected)
        if not ok:
            return False, msg
        w_actual = actual[0]
        w_expected = expected[0]
    else:
        if not isinstance(actual, torch.Tensor):
            return False, f"expected Tensor, got {type(actual).__name__}"
        if tuple(actual.shape) != tuple(expected.shape):
            return False, f"shape mismatch: {tuple(actual.shape)} vs {tuple(expected.shape)}"
        if actual.dtype != expected.dtype:
            return False, f"dtype mismatch: {actual.dtype} vs {expected.dtype}"
        w_actual = actual
        w_expected = expected
    w_act = _cpu_c128(w_actual)
    w_exp = _cpu_c128(w_expected)
    ok, msg, _ = match_eigenvalues(w_act, w_exp, rtol=2e-3, atol=2e-3)
    if not ok:
        return False, msg
    if not with_vectors:
        return True, msg
    a = deterministic_tensor((n, n), torch.device("cpu"), c["a_seed"]).to(torch.float64).numpy()
    v = _cpu_c128(actual[1])
    scale = max(1.0, float(np.linalg.norm(a, "fro")))
    res = 0.0
    norm_dev = 0.0
    for k in range(n):
        vk = v[:, k]
        r = float(np.linalg.norm(a @ vk - w_act[k] * vk))
        res = max(res, r)
        norm_dev = max(norm_dev, abs(float(np.linalg.norm(vk)) - 1.0))
    if res > 2e-3 * scale or norm_dev > 1e-3:
        return False, f"eig invariant failed: residual={res:.3e} (tol {2e-3 * scale:.3e}), norm_dev={norm_dev:.3e}; {msg}"
    return True, f"{msg}; residual={res:.3e} norm_dev={norm_dev:.3e}"


def _register_linalg_eig():
    """linalg_eig(A): test non-symmetric 3x3 A (seed 0) with eigenvalues
    [0.8753, -0.5690+0.9436j, -0.5690-0.9436j]. Ordering and eigenvector phase are
    arbitrary, so the custom compare matches eigenvalue multisets and checks
    A v_k = lambda_k v_k with unit-norm columns."""
    cfg = {"n": 3, "a_seed": 0, "iters": 100}

    def make_inputs(device, c):
        return {"self": deterministic_tensor((c["n"], c["n"]), device, c["a_seed"])}

    def reference(inputs, c):
        return torch.linalg.eig(inputs["self"])

    def slots_fn(c):
        n = c["n"]
        return [Slot(n * n)], [Slot(2 * n, "float32"), Slot(2 * n * n, "float32")]

    def macro_fn(c):
        return _eig_macro(c, True)

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"])]

    def unpack_outputs(out_bufs, c, inputs):
        n = c["n"]
        return (
            unflatten_tensor(out_bufs[0], (n,), torch.complex64),
            unflatten_tensor(out_bufs[1], (n, n), torch.complex64),
        )

    def compare(actual, expected, c):
        return _eig_compare(actual, expected, c, True)

    make_case("tachyon_linalg_eig", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs, compare=compare)


def _register_linalg_eigvals():
    """linalg_eigvals(A): test the same 3x3 A (seed 0); returns complex64 (3,)
    eigenvalues, compared as a multiset with tolerance 2e-3."""
    cfg = {"n": 3, "a_seed": 0, "iters": 100}

    def make_inputs(device, c):
        return {"self": deterministic_tensor((c["n"], c["n"]), device, c["a_seed"])}

    def reference(inputs, c):
        return torch.linalg.eigvals(inputs["self"])

    def slots_fn(c):
        n = c["n"]
        return [Slot(n * n)], [Slot(2 * n, "float32")]

    def macro_fn(c):
        return _eig_macro(c, False)

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"])]

    def unpack_outputs(out_bufs, c, inputs):
        n = c["n"]
        return unflatten_tensor(out_bufs[0], (n,), torch.complex64)

    def compare(actual, expected, c):
        return _eig_compare(actual, expected, c, False)

    make_case("tachyon_linalg_eigvals", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs, compare=compare)


def _register_svd():
    """svd(A, some=True, compute_uv=True): test 4x3 A (seed 0), singular values
    [3.22454, 1.45366, 0.29426]. Signs of singular vectors are arbitrary, so the
    custom compare checks shapes/dtypes, U @ diag(S) @ V^T = A, orthonormality,
    descending S and agreement of S with torch."""
    cfg = {"m": 4, "n": 3, "some": True, "compute_uv": True, "a_seed": 0, "sweeps": 40}

    def make_inputs(device, c):
        return {"self": deterministic_tensor((c["m"], c["n"]), device, c["a_seed"])}

    def reference(inputs, c):
        return torch.svd(inputs["self"], some=c["some"], compute_uv=c["compute_uv"])

    def slots_fn(c):
        m, n = c["m"], c["n"]
        k = min(m, n)
        return [Slot(m * n)], [Slot(m * k), Slot(k), Slot(n * k)]

    def macro_fn(c):
        M, N = c["m"], c["n"]
        K = min(M, N)
        SWEEPS = int(c["sweeps"])
        M_GE_N = M >= N

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                A = T.alloc_local((M * N,), "float32")
                G = T.alloc_local((K * K,), "float32")
                W = T.alloc_local((K * K,), "float32")
                S = T.alloc_local((K,), "float32")
                for i in T.serial(M):
                    for j in T.serial(N):
                        A[i * N + j] = I0[i * N + j]
                if M_GE_N:
                    for i in T.serial(K):
                        for j in T.serial(K):
                            sg = T.alloc_var("float32")
                            sg = 0.0
                            for l in T.serial(M):
                                sg = sg + A[l * N + i] * A[l * N + j]
                            G[i * K + j] = sg
                else:
                    for i in T.serial(K):
                        for j in T.serial(K):
                            sg2 = T.alloc_var("float32")
                            sg2 = 0.0
                            for l in T.serial(N):
                                sg2 = sg2 + A[i * N + l] * A[j * N + l]
                            G[i * K + j] = sg2
                for i in T.serial(K):
                    for j in T.serial(K):
                        W[i * K + j] = T.if_then_else(i == j, 1.0, 0.0)
                for sweep in T.serial(SWEEPS):
                    for p in T.serial(K):
                        for q in T.serial(K):
                            if q > p:
                                off = G[p * K + q]
                                if T.abs(off) > 1e-10:
                                    theta = (G[q * K + q] - G[p * K + p]) / (2.0 * off)
                                    sgn = T.if_then_else(theta >= 0.0, 1.0, -1.0)
                                    tt = sgn / (T.abs(theta) + T.sqrt(theta * theta + 1.0))
                                    cc = 1.0 / T.sqrt(tt * tt + 1.0)
                                    ss = tt * cc
                                    gpp = G[p * K + p]
                                    gqq = G[q * K + q]
                                    gpq = off
                                    G[p * K + p] = cc * cc * gpp - 2.0 * ss * cc * gpq + ss * ss * gqq
                                    G[q * K + q] = ss * ss * gpp + 2.0 * ss * cc * gpq + cc * cc * gqq
                                    G[p * K + q] = 0.0
                                    G[q * K + p] = 0.0
                                    for i in T.serial(K):
                                        if i != p and i != q:
                                            gip = G[i * K + p]
                                            giq = G[i * K + q]
                                            G[i * K + p] = cc * gip - ss * giq
                                            G[p * K + i] = G[i * K + p]
                                            G[i * K + q] = ss * gip + cc * giq
                                            G[q * K + i] = G[i * K + q]
                                    for i in T.serial(K):
                                        vip = W[i * K + p]
                                        viq = W[i * K + q]
                                        W[i * K + p] = cc * vip - ss * viq
                                        W[i * K + q] = ss * vip + cc * viq
                for i in T.serial(K):
                    for j in T.serial(K):
                        if j > i:
                            if G[j * K + j] > G[i * K + i]:
                                ev_tmp = T.alloc_var("float32")
                                ev_tmp = G[i * K + i]
                                G[i * K + i] = G[j * K + j]
                                G[j * K + j] = ev_tmp
                                for row in T.serial(K):
                                    w_tmp = T.alloc_var("float32")
                                    w_tmp = W[row * K + i]
                                    W[row * K + i] = W[row * K + j]
                                    W[row * K + j] = w_tmp
                for i in T.serial(K):
                    if G[i * K + i] > 0.0:
                        S[i] = T.sqrt(G[i * K + i])
                    else:
                        S[i] = 0.0
                for i in T.serial(K):
                    O1[i] = S[i]
                if M_GE_N:
                    for i in T.serial(K):
                        for j in T.serial(K):
                            O2[i * K + j] = W[i * K + j]
                    for i in T.serial(M):
                        for j in T.serial(K):
                            su = T.alloc_var("float32")
                            su = 0.0
                            for l in T.serial(N):
                                su = su + A[i * N + l] * W[l * K + j]
                            if S[j] > 1e-8:
                                O0[i * K + j] = su / S[j]
                            else:
                                O0[i * K + j] = 0.0
                else:
                    for i in T.serial(K):
                        for j in T.serial(K):
                            O0[i * K + j] = W[i * K + j]
                    for i in T.serial(N):
                        for j in T.serial(K):
                            sv = T.alloc_var("float32")
                            sv = 0.0
                            for l in T.serial(M):
                                sv = sv + A[l * N + i] * W[l * K + j]
                            if S[j] > 1e-8:
                                O2[i * K + j] = sv / S[j]
                            else:
                                O2[i * K + j] = 0.0

        return body

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"])]

    def unpack_outputs(out_bufs, c, inputs):
        m, n = c["m"], c["n"]
        k = min(m, n)
        return (
            unflatten_tensor(out_bufs[0], (m, k), torch.float32),
            unflatten_tensor(out_bufs[1], (k,), torch.float32),
            unflatten_tensor(out_bufs[2], (n, k), torch.float32),
        )

    def compare(actual, expected, c):
        ok, msg = check_shapes_dtypes(actual, expected)
        if not ok:
            return False, msg
        m, n = c["m"], c["n"]
        a = deterministic_tensor((m, n), torch.device("cpu"), c["a_seed"]).to(torch.float64).numpy()
        u = _cpu_f64(actual[0])
        s = _cpu_f64(actual[1]).reshape(-1)
        v = _cpu_f64(actual[2])
        s_exp = _cpu_f64(expected[1]).reshape(-1)
        try:
            rec = float(abs(u @ np.diag(s) @ v.T - a).max())
            orth_u = float(abs(u.T @ u - np.eye(u.shape[1])).max())
            orth_v = float(abs(v.T @ v - np.eye(v.shape[1])).max())
            s_err = float(abs(s - s_exp).max()) if s.size else 0.0
            descending = bool(np.all(np.diff(s) <= 1e-4)) if s.size > 1 else True
        except Exception as exc:
            return False, f"invariant computation failed: {exc}"
        tol = 5e-4
        if rec > tol or orth_u > tol or orth_v > tol:
            return False, f"SVD invariants failed: recon={rec:.2e} orth_u={orth_u:.2e} orth_v={orth_v:.2e} (tol {tol})"
        if s_err > 2e-3 or not descending:
            return False, f"SVD singular values failed: s_err={s_err:.2e} descending={descending} actual={s} expected={s_exp}"
        return True, f"recon={rec:.2e} orth_u={orth_u:.2e} orth_v={orth_v:.2e} s_err={s_err:.2e}"

    make_case("tachyon_svd", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs, compare=compare)


def _register_linalg_matrix_exp():
    """linalg_matrix_exp(A): test 3x3 A = 0.6 * randn (seed 0); scaling and
    squaring with a 20-term Taylor series, compared directly with ATen."""
    cfg = {"n": 3, "a_seed": 0, "scale": 0.6, "terms": 20}

    def make_inputs(device, c):
        return {"self": deterministic_tensor((c["n"], c["n"]), device, c["a_seed"], c["scale"])}

    def reference(inputs, c):
        return torch.linalg.matrix_exp(inputs["self"])

    def slots_fn(c):
        n = c["n"]
        return [Slot(n * n)], [Slot(n * n)]

    def macro_fn(c):
        N = c["n"]
        TERMS = int(c["terms"])
        MAX_SQ = 16
        SQUARES = 20

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                A = T.alloc_local((N * N,), "float32")
                Bm = T.alloc_local((N * N,), "float32")
                E = T.alloc_local((N * N,), "float32")
                term = T.alloc_local((N * N,), "float32")
                Cm = T.alloc_local((N * N,), "float32")
                for i in T.serial(N):
                    for j in T.serial(N):
                        A[i * N + j] = I0[i * N + j]
                nrm = T.alloc_var("float32")
                nrm = 0.0
                for i in T.serial(N):
                    rs = T.alloc_var("float32")
                    rs = 0.0
                    for j in T.serial(N):
                        rs = rs + T.abs(A[i * N + j])
                    if rs > nrm:
                        nrm = rs
                sc = T.alloc_var("int32")
                sc = 0
                for it in T.serial(MAX_SQ):
                    if nrm > 0.5:
                        nrm = nrm * 0.5
                        sc = sc + 1
                fac = T.alloc_var("float32")
                fac = 1.0
                for it in T.serial(MAX_SQ):
                    if it < sc:
                        fac = fac * 2.0
                for i in T.serial(N):
                    for j in T.serial(N):
                        Bm[i * N + j] = A[i * N + j] / fac
                        E[i * N + j] = T.if_then_else(i == j, 1.0, 0.0)
                        term[i * N + j] = T.if_then_else(i == j, 1.0, 0.0)
                kf = T.alloc_var("float32")
                kf = 1.0
                for ti in T.serial(TERMS):
                    for i in T.serial(N):
                        for j in T.serial(N):
                            st = T.alloc_var("float32")
                            st = 0.0
                            for l in T.serial(N):
                                st = st + term[i * N + l] * Bm[l * N + j]
                            Cm[i * N + j] = st
                    for i in T.serial(N):
                        for j in T.serial(N):
                            term[i * N + j] = Cm[i * N + j] / kf
                            E[i * N + j] = E[i * N + j] + term[i * N + j]
                    kf = kf + 1.0
                for it in T.serial(SQUARES):
                    if it < sc:
                        for i in T.serial(N):
                            for j in T.serial(N):
                                ssq = T.alloc_var("float32")
                                ssq = 0.0
                                for l in T.serial(N):
                                    ssq = ssq + E[i * N + l] * E[l * N + j]
                                Cm[i * N + j] = ssq
                        for i in T.serial(N):
                            for j in T.serial(N):
                                E[i * N + j] = Cm[i * N + j]
                for i in T.serial(N):
                    for j in T.serial(N):
                        O0[i * N + j] = E[i * N + j]

        return body

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"])]

    def unpack_outputs(out_bufs, c, inputs):
        n = c["n"]
        return unflatten_tensor(out_bufs[0], (n, n), torch.float32)

    make_case("tachyon_linalg_matrix_exp", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def register_all():
    _register_linalg_eig()
    _register_linalg_eigvals()
    _register_svd()
    _register_linalg_matrix_exp()


register_all()
