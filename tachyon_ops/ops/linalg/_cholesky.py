"""Cholesky family: cholesky, cholesky_inverse, cholesky_solve, linalg_cholesky_ex."""

import torch
import tilelang.language as T

from ...common import flatten_tensor, unflatten_tensor
from ...flat import Slot
from ._core import deterministic_tensor, gen_spd, make_case


def _register_cholesky():
    """cholesky(A, upper=False): test A = X @ X.T + 4*I (4x4, seed 0), lower factor."""
    cfg = {"n": 4, "upper": False, "seed": 0, "shift": 4.0}

    def make_inputs(device, c):
        return {"self": gen_spd(c["n"], device, c["seed"], c["shift"])}

    def reference(inputs, c):
        return torch.linalg.cholesky(inputs["self"], upper=c["upper"])

    def slots_fn(c):
        n = c["n"]
        return [Slot(n * n)], [Slot(n * n)]

    def macro_fn(c):
        N = c["n"]
        UPPER = bool(c["upper"])

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                A = T.alloc_local((N * N,), "float32")
                L = T.alloc_local((N * N,), "float32")
                for i in T.serial(N):
                    for j in T.serial(N):
                        A[i * N + j] = I0[i * N + j]
                        L[i * N + j] = 0.0
                for i in T.serial(N):
                    for j in T.serial(N):
                        if i >= j:
                            s = T.alloc_var("float32")
                            s = A[i * N + j]
                            for kk in T.serial(N):
                                if kk < j:
                                    s = s - L[i * N + kk] * L[j * N + kk]
                            if i == j:
                                L[i * N + j] = T.sqrt(s)
                            else:
                                L[i * N + j] = s / L[j * N + j]
                        else:
                            L[i * N + j] = 0.0
                for i in T.serial(N):
                    for j in T.serial(N):
                        if UPPER:
                            O0[i * N + j] = L[j * N + i]
                        else:
                            O0[i * N + j] = L[i * N + j]

        return body

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"])]

    def unpack_outputs(out_bufs, c, inputs):
        n = c["n"]
        return unflatten_tensor(out_bufs[0], (n, n), torch.float32)

    make_case("tachyon_cholesky", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def _register_cholesky_inverse():
    """cholesky_inverse(L_or_U, upper=False): test upper=True with U = chol(A, upper=True),
    A = X @ X.T + 4*I (4x4, seed 0). Computes (L L^T)^-1 from inv(L)^T inv(L)."""
    cfg = {"n": 4, "upper": True, "seed": 0, "shift": 4.0}

    def make_inputs(device, c):
        a = gen_spd(c["n"], device, c["seed"], c["shift"])
        factor = torch.linalg.cholesky(a, upper=c["upper"])
        return {"self": factor.contiguous()}

    def reference(inputs, c):
        return torch.cholesky_inverse(inputs["self"], upper=c["upper"])

    def slots_fn(c):
        n = c["n"]
        return [Slot(n * n)], [Slot(n * n)]

    def macro_fn(c):
        N = c["n"]
        UPPER = bool(c["upper"])

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                A = T.alloc_local((N * N,), "float32")
                Linv = T.alloc_local((N * N,), "float32")
                for i in T.serial(N):
                    for j in T.serial(N):
                        if i >= j:
                            if UPPER:
                                A[i * N + j] = I0[j * N + i]
                            else:
                                A[i * N + j] = I0[i * N + j]
                        else:
                            A[i * N + j] = 0.0
                        Linv[i * N + j] = 0.0
                for j in T.serial(N):
                    Linv[j * N + j] = 1.0 / A[j * N + j]
                    for i in T.serial(N):
                        if i > j:
                            s = T.alloc_var("float32")
                            s = 0.0
                            for kk in T.serial(N):
                                if kk >= j and kk < i:
                                    s = s + A[i * N + kk] * Linv[kk * N + j]
                            Linv[i * N + j] = -s / A[i * N + i]
                for i in T.serial(N):
                    for j in T.serial(N):
                        s2 = T.alloc_var("float32")
                        s2 = 0.0
                        for kk in T.serial(N):
                            s2 = s2 + Linv[kk * N + i] * Linv[kk * N + j]
                        O0[i * N + j] = s2

        return body

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"])]

    def unpack_outputs(out_bufs, c, inputs):
        n = c["n"]
        return unflatten_tensor(out_bufs[0], (n, n), torch.float32)

    make_case("tachyon_cholesky_inverse", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def _register_cholesky_solve():
    """cholesky_solve(B, chol_factor, upper=False): test upper=True, n=4, k=3,
    chol_factor = chol(A, upper=True), A = X @ X.T + 4*I (seed 0), B random (seed 5)."""
    cfg = {"n": 4, "k": 3, "upper": True, "seed": 0, "shift": 4.0, "b_seed": 5}

    def make_inputs(device, c):
        a = gen_spd(c["n"], device, c["seed"], c["shift"])
        factor = torch.linalg.cholesky(a, upper=c["upper"])
        b = deterministic_tensor((c["n"], c["k"]), device, c["b_seed"])
        return {"self": b, "input2": factor.contiguous()}

    def reference(inputs, c):
        return torch.cholesky_solve(inputs["self"], inputs["input2"], upper=c["upper"])

    def slots_fn(c):
        n, k = c["n"], c["k"]
        return [Slot(n * k), Slot(n * n)], [Slot(n * k)]

    def macro_fn(c):
        N, KB = c["n"], c["k"]
        UPPER = bool(c["upper"])

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                L = T.alloc_local((N * N,), "float32")
                Y = T.alloc_local((N * KB,), "float32")
                X = T.alloc_local((N * KB,), "float32")
                for i in T.serial(N):
                    for j in T.serial(N):
                        if i >= j:
                            if UPPER:
                                L[i * N + j] = I1[j * N + i]
                            else:
                                L[i * N + j] = I1[i * N + j]
                        else:
                            L[i * N + j] = 0.0
                for i in T.serial(N):
                    for j in T.serial(KB):
                        Y[i * KB + j] = I0[i * KB + j]
                        X[i * KB + j] = 0.0
                for i in T.serial(N):
                    for j in T.serial(KB):
                        s = T.alloc_var("float32")
                        s = Y[i * KB + j]
                        for l in T.serial(N):
                            if l < i:
                                s = s - L[i * N + l] * Y[l * KB + j]
                        Y[i * KB + j] = s / L[i * N + i]
                for step in T.serial(N):
                    i = N - 1 - step
                    for j in T.serial(KB):
                        s2 = T.alloc_var("float32")
                        s2 = Y[i * KB + j]
                        for l in T.serial(N):
                            if l > i:
                                s2 = s2 - L[l * N + i] * X[l * KB + j]
                        X[i * KB + j] = s2 / L[i * N + i]
                for i in T.serial(N):
                    for j in T.serial(KB):
                        O0[i * KB + j] = X[i * KB + j]

        return body

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["input2"])]

    def unpack_outputs(out_bufs, c, inputs):
        n, k = c["n"], c["k"]
        return unflatten_tensor(out_bufs[0], (n, k), torch.float32)

    make_case("tachyon_cholesky_solve", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def _register_linalg_cholesky_ex():
    """linalg_cholesky_ex(A, upper=False, check_errors=False): test 4x4 SPD (seed 0);
    returns (L, info) with info a 0-dim int32 tensor equal to 0."""
    cfg = {"n": 4, "upper": False, "check_errors": False, "seed": 0, "shift": 4.0}

    def make_inputs(device, c):
        return {"self": gen_spd(c["n"], device, c["seed"], c["shift"])}

    def reference(inputs, c):
        return torch.linalg.cholesky_ex(inputs["self"], upper=c["upper"], check_errors=c["check_errors"])

    def slots_fn(c):
        n = c["n"]
        return [Slot(n * n)], [Slot(n * n), Slot(1, "int32")]

    def macro_fn(c):
        N = c["n"]
        UPPER = bool(c["upper"])

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                A = T.alloc_local((N * N,), "float32")
                L = T.alloc_local((N * N,), "float32")
                for i in T.serial(N):
                    for j in T.serial(N):
                        A[i * N + j] = I0[i * N + j]
                        L[i * N + j] = 0.0
                for i in T.serial(N):
                    for j in T.serial(N):
                        if i >= j:
                            s = T.alloc_var("float32")
                            s = A[i * N + j]
                            for kk in T.serial(N):
                                if kk < j:
                                    s = s - L[i * N + kk] * L[j * N + kk]
                            if i == j:
                                L[i * N + j] = T.sqrt(s)
                            else:
                                L[i * N + j] = s / L[j * N + j]
                        else:
                            L[i * N + j] = 0.0
                for i in T.serial(N):
                    for j in T.serial(N):
                        if UPPER:
                            O0[i * N + j] = L[j * N + i]
                        else:
                            O0[i * N + j] = L[i * N + j]
                O1[0] = 0

        return body

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"])]

    def unpack_outputs(out_bufs, c, inputs):
        n = c["n"]
        return (
            unflatten_tensor(out_bufs[0], (n, n), torch.float32),
            unflatten_tensor(out_bufs[1], (), torch.int32),
        )

    make_case("tachyon_linalg_cholesky_ex", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def register_all():
    _register_cholesky()
    _register_cholesky_inverse()
    _register_cholesky_solve()
    _register_linalg_cholesky_ex()


register_all()
