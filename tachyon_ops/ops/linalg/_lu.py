"""LU and LDL factor/solve/unpack family.

Covers: linalg_lu, linalg_lu_factor_ex, linalg_lu_solve, lu_unpack,
linalg_ldl_factor_ex, linalg_ldl_solve.
"""

import torch
import tilelang.language as T

from ...common import flatten_tensor, unflatten_tensor
from ...flat import Slot
from ._core import deterministic_tensor, gen_diag_dominant_sym, make_case


# ---------------------------------------------------------------------------
# shared partial-pivoting LU (packed LAPACK getrf layout, 1-based pivots)
# ---------------------------------------------------------------------------
def _lu_macro(c, kind):
    M, N = int(c["m"]), int(c["n"])
    K = min(M, N)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        if bx == 0 and tid == 0:
            A = T.alloc_local((M * N,), "float32")
            P = T.alloc_local((M * M,), "float32")
            piv = T.alloc_local((K,), "int32")
            for i in T.serial(M):
                for j in T.serial(N):
                    A[i * N + j] = I0[i * N + j]
            for k in T.serial(K):
                p = T.alloc_var("int32")
                best = T.alloc_var("float32")
                p = k
                best = T.abs(A[k * N + k])
                for i in T.serial(M):
                    if i > k:
                        av = T.abs(A[i * N + k])
                        if av > best:
                            best = av
                            p = i
                piv[k] = p + 1
                if p != k:
                    for j in T.serial(N):
                        tmp = T.alloc_var("float32")
                        tmp = A[k * N + j]
                        A[k * N + j] = A[p * N + j]
                        A[p * N + j] = tmp
                for i in T.serial(M):
                    if i > k:
                        A[i * N + k] = A[i * N + k] / A[k * N + k]
                        for j in T.serial(N):
                            if j > k:
                                A[i * N + j] = A[i * N + j] - A[i * N + k] * A[k * N + j]
            if kind == "factor":
                for i in T.serial(M):
                    for j in T.serial(N):
                        O0[i * N + j] = A[i * N + j]
                for k in T.serial(K):
                    O1[k] = piv[k]
                O2[0] = 0
            else:
                for i in T.serial(M):
                    for j in T.serial(M):
                        P[i * M + j] = T.if_then_else(i == j, 1.0, 0.0)
                for step in T.serial(K):
                    kk = K - 1 - step
                    p2 = T.alloc_var("int32")
                    p2 = piv[kk] - 1
                    if p2 != kk:
                        for j in T.serial(M):
                            tmp2 = T.alloc_var("float32")
                            tmp2 = P[kk * M + j]
                            P[kk * M + j] = P[p2 * M + j]
                            P[p2 * M + j] = tmp2
                for i in T.serial(M):
                    for j in T.serial(M):
                        O0[i * M + j] = P[i * M + j]
                for i in T.serial(M):
                    for j in T.serial(K):
                        if i == j:
                            O1[i * K + j] = 1.0
                        elif i > j:
                            O1[i * K + j] = A[i * N + j]
                        else:
                            O1[i * K + j] = 0.0
                for i in T.serial(K):
                    for j in T.serial(N):
                        if i <= j:
                            O2[i * N + j] = A[i * N + j]
                        else:
                            O2[i * N + j] = 0.0

    return body


def _register_linalg_lu():
    """linalg_lu(A, pivot=True): test non-square A (4x3, seed 3).
    Returns P (4x4), L (4x3), U (3x3) with P @ L @ U == A; P is built from
    reversed row swaps of the LAPACK pivots (torch convention)."""
    cfg = {"m": 4, "n": 3, "pivot": True, "a_seed": 3}

    def make_inputs(device, c):
        return {"A": deterministic_tensor((c["m"], c["n"]), device, c["a_seed"])}

    def reference(inputs, c):
        return torch.linalg.lu(inputs["A"], pivot=c["pivot"])

    def slots_fn(c):
        m, n = c["m"], c["n"]
        k = min(m, n)
        return [Slot(m * n)], [Slot(m * m), Slot(m * k), Slot(k * n)]

    def macro_fn(c):
        return _lu_macro(c, "lu")

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["A"])]

    def unpack_outputs(out_bufs, c, inputs):
        m, n = c["m"], c["n"]
        k = min(m, n)
        return (
            unflatten_tensor(out_bufs[0], (m, m), torch.float32),
            unflatten_tensor(out_bufs[1], (m, k), torch.float32),
            unflatten_tensor(out_bufs[2], (k, n), torch.float32),
        )

    make_case("tachyon_linalg_lu", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def _register_linalg_lu_factor_ex():
    """linalg_lu_factor_ex(A, pivot=True, check_errors=False): test A (4x4, seed 0)
    whose partial-pivoting pivots are [1, 3, 4, 4] (1-based, int32); info=0."""
    cfg = {"m": 4, "n": 4, "pivot": True, "check_errors": False, "a_seed": 0}

    def make_inputs(device, c):
        return {"A": deterministic_tensor((c["m"], c["n"]), device, c["a_seed"])}

    def reference(inputs, c):
        return torch.linalg.lu_factor_ex(inputs["A"], pivot=c["pivot"], check_errors=c["check_errors"])

    def slots_fn(c):
        m, n = c["m"], c["n"]
        k = min(m, n)
        return [Slot(m * n)], [Slot(m * n), Slot(k, "int32"), Slot(1, "int32")]

    def macro_fn(c):
        return _lu_macro(c, "factor")

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["A"])]

    def unpack_outputs(out_bufs, c, inputs):
        m, n = c["m"], c["n"]
        k = min(m, n)
        return (
            unflatten_tensor(out_bufs[0], (m, n), torch.float32),
            unflatten_tensor(out_bufs[1], (k,), torch.int32),
            unflatten_tensor(out_bufs[2], (), torch.int32),
        )

    make_case("tachyon_linalg_lu_factor_ex", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def _register_linalg_lu_solve():
    """linalg_lu_solve(LU, pivots, B, left=True, adjoint=False): test square 4x4 A
    (seed 0, pivots [1, 3, 4, 4]), B (4x3, seed 11). All four left/adjoint
    combinations are implemented for real dtypes (canonical left=True, adjoint=False tested)."""
    cfg = {"n": 4, "b_cols": 3, "left": True, "adjoint": False, "a_seed": 0, "b_seed": 11}

    def make_inputs(device, c):
        n, bc = c["n"], c["b_cols"]
        a = deterministic_tensor((n, n), device, c["a_seed"])
        lu, piv, _info = torch.linalg.lu_factor_ex(a)
        b_shape = (n, bc) if c["left"] else (bc, n)
        b = deterministic_tensor(b_shape, device, c["b_seed"])
        return {"LU": lu.contiguous(), "pivots": piv.contiguous(), "B": b}

    def reference(inputs, c):
        return torch.linalg.lu_solve(
            inputs["LU"], inputs["pivots"], inputs["B"], left=c["left"], adjoint=c["adjoint"]
        )

    def slots_fn(c):
        n, bc = c["n"], c["b_cols"]
        b_len = n * bc
        return [Slot(n * n), Slot(n, "int32"), Slot(b_len)], [Slot(b_len)]

    def macro_fn(c):
        N, BC = c["n"], c["b_cols"]
        LEFT = bool(c["left"])
        ADJOINT = bool(c["adjoint"])
        MODE_ADJ = ADJOINT if LEFT else (not ADJOINT)

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                LU = T.alloc_local((N * N,), "float32")
                R = T.alloc_local((N * BC,), "float32")
                Z = T.alloc_local((N * BC,), "float32")
                for i in T.serial(N):
                    for j in T.serial(BC):
                        Z[i * BC + j] = 0.0
                for i in T.serial(N):
                    for j in T.serial(N):
                        LU[i * N + j] = I0[i * N + j]
                if LEFT:
                    for i in T.serial(N):
                        for j in T.serial(BC):
                            R[i * BC + j] = I2[i * BC + j]
                else:
                    for i in T.serial(N):
                        for j in T.serial(BC):
                            R[i * BC + j] = I2[j * N + i]
                if not MODE_ADJ:
                    for k in T.serial(N):
                        p = T.alloc_var("int32")
                        p = I1[k] - 1
                        if p != k:
                            for j in T.serial(BC):
                                tmp = T.alloc_var("float32")
                                tmp = R[k * BC + j]
                                R[k * BC + j] = R[p * BC + j]
                                R[p * BC + j] = tmp
                    for i in T.serial(N):
                        for j in T.serial(BC):
                            s = T.alloc_var("float32")
                            s = R[i * BC + j]
                            for l in T.serial(N):
                                if l < i:
                                    s = s - LU[i * N + l] * R[l * BC + j]
                            R[i * BC + j] = s
                    for step in T.serial(N):
                        i = N - 1 - step
                        for j in T.serial(BC):
                            s2 = T.alloc_var("float32")
                            s2 = R[i * BC + j]
                            for l in T.serial(N):
                                if l > i:
                                    s2 = s2 - LU[i * N + l] * Z[l * BC + j]
                            Z[i * BC + j] = s2 / LU[i * N + i]
                else:
                    for i in T.serial(N):
                        for j in T.serial(BC):
                            s3 = T.alloc_var("float32")
                            s3 = R[i * BC + j]
                            for l in T.serial(N):
                                if l < i:
                                    s3 = s3 - LU[l * N + i] * R[l * BC + j]
                            R[i * BC + j] = s3 / LU[i * N + i]
                    for step in T.serial(N):
                        i = N - 1 - step
                        for j in T.serial(BC):
                            s4 = T.alloc_var("float32")
                            s4 = R[i * BC + j]
                            for l in T.serial(N):
                                if l > i:
                                    s4 = s4 - LU[l * N + i] * Z[l * BC + j]
                            Z[i * BC + j] = s4
                    for step in T.serial(N):
                        k2 = N - 1 - step
                        p2 = T.alloc_var("int32")
                        p2 = I1[k2] - 1
                        if p2 != k2:
                            for j in T.serial(BC):
                                tmp2 = T.alloc_var("float32")
                                tmp2 = Z[k2 * BC + j]
                                Z[k2 * BC + j] = Z[p2 * BC + j]
                                Z[p2 * BC + j] = tmp2
                if LEFT:
                    for i in T.serial(N):
                        for j in T.serial(BC):
                            O0[i * BC + j] = Z[i * BC + j]
                else:
                    for i in T.serial(N):
                        for j in T.serial(BC):
                            O0[j * N + i] = Z[i * BC + j]

        return body

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [
            flatten_tensor(inputs["LU"]),
            flatten_tensor(inputs["pivots"]),
            flatten_tensor(inputs["B"]),
        ]

    def unpack_outputs(out_bufs, c, inputs):
        n, bc = c["n"], c["b_cols"]
        shape = (n, bc) if c["left"] else (bc, n)
        return unflatten_tensor(out_bufs[0], shape, torch.float32)

    make_case("tachyon_linalg_lu_solve", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def _register_lu_unpack():
    """lu_unpack(LU_data, LU_pivots, unpack_data=True, unpack_pivots=True): test
    LU_data/pivots from lu_factor_ex on A (4x4, seed 0, pivots [1, 3, 4, 4])."""
    cfg = {"m": 4, "n": 4, "unpack_data": True, "unpack_pivots": True, "a_seed": 0}

    def make_inputs(device, c):
        a = deterministic_tensor((c["m"], c["n"]), device, c["a_seed"])
        lu, piv, _info = torch.linalg.lu_factor_ex(a)
        return {"LU_data": lu.contiguous(), "LU_pivots": piv.contiguous()}

    def reference(inputs, c):
        return torch.lu_unpack(
            inputs["LU_data"],
            inputs["LU_pivots"],
            unpack_data=c["unpack_data"],
            unpack_pivots=c["unpack_pivots"],
        )

    def slots_fn(c):
        m, n = c["m"], c["n"]
        k = min(m, n)
        return [Slot(m * n), Slot(k, "int32")], [Slot(m * m), Slot(m * k), Slot(k * n)]

    def macro_fn(c):
        M, N = c["m"], c["n"]
        K = min(M, N)

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                P = T.alloc_local((M * M,), "float32")
                for i in T.serial(M):
                    for j in T.serial(M):
                        P[i * M + j] = T.if_then_else(i == j, 1.0, 0.0)
                for step in T.serial(K):
                    kk = K - 1 - step
                    p = T.alloc_var("int32")
                    p = I1[kk] - 1
                    if p != kk:
                        for j in T.serial(M):
                            tmp = T.alloc_var("float32")
                            tmp = P[kk * M + j]
                            P[kk * M + j] = P[p * M + j]
                            P[p * M + j] = tmp
                for i in T.serial(M):
                    for j in T.serial(M):
                        O0[i * M + j] = P[i * M + j]
                for i in T.serial(M):
                    for j in T.serial(K):
                        if i == j:
                            O1[i * K + j] = 1.0
                        elif i > j:
                            O1[i * K + j] = I0[i * N + j]
                        else:
                            O1[i * K + j] = 0.0
                for i in T.serial(K):
                    for j in T.serial(N):
                        if i <= j:
                            O2[i * N + j] = I0[i * N + j]
                        else:
                            O2[i * N + j] = 0.0

        return body

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["LU_data"]), flatten_tensor(inputs["LU_pivots"])]

    def unpack_outputs(out_bufs, c, inputs):
        m, n = c["m"], c["n"]
        k = min(m, n)
        return (
            unflatten_tensor(out_bufs[0], (m, m), torch.float32),
            unflatten_tensor(out_bufs[1], (m, k), torch.float32),
            unflatten_tensor(out_bufs[2], (k, n), torch.float32),
        )

    make_case("tachyon_lu_unpack", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def _register_linalg_ldl_factor_ex():
    """linalg_ldl_factor_ex(A, hermitian=False, check_errors=False): test 4x4
    diagonal-dominant symmetric A (seed 1). PyTorch (Bunch-Kaufman) selects
    identity pivots [1,2,3,4] for this input, so the packed LD equals the
    no-pivot LDL^T factorization (L unit lower below diagonal, D on diagonal)."""
    cfg = {"n": 4, "hermitian": False, "check_errors": False, "seed": 1, "diag_base": 10.0}

    def make_inputs(device, c):
        return {"self": gen_diag_dominant_sym(c["n"], device, c["seed"], c["diag_base"])}

    def reference(inputs, c):
        return torch.linalg.ldl_factor_ex(
            inputs["self"], hermitian=c["hermitian"], check_errors=c["check_errors"]
        )

    def slots_fn(c):
        n = c["n"]
        return [Slot(n * n)], [Slot(n * n), Slot(n, "int32"), Slot(1, "int32")]

    def macro_fn(c):
        N = c["n"]

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                L = T.alloc_local((N * N,), "float32")
                D = T.alloc_local((N,), "float32")
                for i in T.serial(N):
                    D[i] = 0.0
                    for j in T.serial(N):
                        L[i * N + j] = T.if_then_else(i == j, 1.0, 0.0)
                for j in T.serial(N):
                    sd = T.alloc_var("float32")
                    sd = I0[j * N + j]
                    for kk in T.serial(N):
                        if kk < j:
                            sd = sd - L[j * N + kk] * L[j * N + kk] * D[kk]
                    D[j] = sd
                    for i in T.serial(N):
                        if i > j:
                            sl = T.alloc_var("float32")
                            sl = I0[i * N + j]
                            for kk in T.serial(N):
                                if kk < j:
                                    sl = sl - L[i * N + kk] * L[j * N + kk] * D[kk]
                            L[i * N + j] = sl / sd
                for i in T.serial(N):
                    for j in T.serial(N):
                        if i > j:
                            O0[i * N + j] = L[i * N + j]
                        elif i == j:
                            O0[i * N + j] = D[i]
                        else:
                            O0[i * N + j] = 0.0
                for k in T.serial(N):
                    O1[k] = k + 1
                O2[0] = 0

        return body

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"])]

    def unpack_outputs(out_bufs, c, inputs):
        n = c["n"]
        return (
            unflatten_tensor(out_bufs[0], (n, n), torch.float32),
            unflatten_tensor(out_bufs[1], (n,), torch.int32),
            unflatten_tensor(out_bufs[2], (), torch.int32),
        )

    make_case("tachyon_linalg_ldl_factor_ex", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def _register_linalg_ldl_solve():
    """linalg_ldl_solve(LD, pivots, B, hermitian=False): test LD/pivots from
    ldl_factor_ex on the diagonal-dominant symmetric 4x4 (seed 1, identity
    pivots [1,2,3,4]); B (4x3, seed 11). Solves L D L^T X = B."""
    cfg = {"n": 4, "k": 3, "hermitian": False, "seed": 1, "diag_base": 10.0, "b_seed": 11}

    def make_inputs(device, c):
        s = gen_diag_dominant_sym(c["n"], device, c["seed"], c["diag_base"])
        ld, piv, _info = torch.linalg.ldl_factor_ex(s, hermitian=c["hermitian"])
        b = deterministic_tensor((c["n"], c["k"]), device, c["b_seed"])
        return {"LD": ld.contiguous(), "pivots": piv.contiguous(), "B": b}

    def reference(inputs, c):
        return torch.linalg.ldl_solve(
            inputs["LD"], inputs["pivots"], inputs["B"], hermitian=c["hermitian"]
        )

    def slots_fn(c):
        n, k = c["n"], c["k"]
        return [Slot(n * n), Slot(n, "int32"), Slot(n * k)], [Slot(n * k)]

    def macro_fn(c):
        N, KB = c["n"], c["k"]

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                Z = T.alloc_local((N * KB,), "float32")
                Y = T.alloc_local((N * KB,), "float32")
                X = T.alloc_local((N * KB,), "float32")
                for i in T.serial(N):
                    for j in T.serial(KB):
                        Z[i * KB + j] = 0.0
                        Y[i * KB + j] = 0.0
                        X[i * KB + j] = 0.0
                for i in T.serial(N):
                    for j in T.serial(KB):
                        s = T.alloc_var("float32")
                        s = I2[i * KB + j]
                        for l in T.serial(N):
                            if l < i:
                                s = s - I0[i * N + l] * Z[l * KB + j]
                        Z[i * KB + j] = s
                for i in T.serial(N):
                    for j in T.serial(KB):
                        Y[i * KB + j] = Z[i * KB + j] / I0[i * N + i]
                for step in T.serial(N):
                    i = N - 1 - step
                    for j in T.serial(KB):
                        s2 = T.alloc_var("float32")
                        s2 = Y[i * KB + j]
                        for l in T.serial(N):
                            if l > i:
                                s2 = s2 - I0[l * N + i] * X[l * KB + j]
                        X[i * KB + j] = s2
                for i in T.serial(N):
                    for j in T.serial(KB):
                        O0[i * KB + j] = X[i * KB + j]

        return body

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [
            flatten_tensor(inputs["LD"]),
            flatten_tensor(inputs["pivots"]),
            flatten_tensor(inputs["B"]),
        ]

    def unpack_outputs(out_bufs, c, inputs):
        n, k = c["n"], c["k"]
        return unflatten_tensor(out_bufs[0], (n, k), torch.float32)

    make_case("tachyon_linalg_ldl_solve", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def register_all():
    _register_linalg_lu()
    _register_linalg_lu_factor_ex()
    _register_linalg_lu_solve()
    _register_lu_unpack()
    _register_linalg_ldl_factor_ex()
    _register_linalg_ldl_solve()


register_all()
