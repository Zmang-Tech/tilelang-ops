"""Triangular solve and general matrix inverse family.

Covers: triangular_solve, linalg_solve_triangular, linalg_inv_ex.
"""

import torch
import tilelang.language as T

from ...common import flatten_tensor, unflatten_tensor
from ...flat import Slot
from ._core import deterministic_tensor, make_case


def _triangular_coeff(device, n, seed, upper):
    """Deterministic well-conditioned triangular matrix on *device*."""
    gen = torch.Generator().manual_seed(int(seed))
    x = torch.randn((n, n), generator=gen, dtype=torch.float32)
    if upper:
        a = torch.triu(x)
    else:
        a = torch.tril(x)
    a = a + torch.diag(torch.arange(n, dtype=torch.float32) + 3.0)
    return a.contiguous().to(device)


def _register_triangular_solve():
    """triangular_solve(B, A, upper=True, transpose=False, unitriangular=False):
    test B (4x3, seed 3), upper-triangular A (4x4, diag 3..6, seed 2).
    Returns (solution, cloned_coefficient) where cloned_coefficient is A itself."""
    cfg = {
        "n": 4,
        "k": 3,
        "upper": True,
        "transpose": False,
        "unitriangular": False,
        "a_seed": 2,
        "b_seed": 3,
    }

    def make_inputs(device, c):
        return {
            "self": deterministic_tensor((c["n"], c["k"]), device, c["b_seed"]),
            "A": _triangular_coeff(device, c["n"], c["a_seed"], c["upper"]),
        }

    def reference(inputs, c):
        return torch.triangular_solve(
            inputs["self"],
            inputs["A"],
            upper=c["upper"],
            transpose=c["transpose"],
            unitriangular=c["unitriangular"],
        )

    def slots_fn(c):
        n, k = c["n"], c["k"]
        return [Slot(n * k), Slot(n * n)], [Slot(n * k), Slot(n * n)]

    def macro_fn(c):
        N, KB = c["n"], c["k"]
        TRANSPOSE = bool(c["transpose"])
        UNIT = bool(c["unitriangular"])
        UPPER_EFF = bool(c["upper"]) if not TRANSPOSE else (not bool(c["upper"]))

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                Mtx = T.alloc_local((N * N,), "float32")
                X = T.alloc_local((N * KB,), "float32")
                for i in T.serial(N):
                    for j in T.serial(KB):
                        X[i * KB + j] = 0.0
                for i in T.serial(N):
                    for j in T.serial(N):
                        if TRANSPOSE:
                            Mtx[i * N + j] = I1[j * N + i]
                        else:
                            Mtx[i * N + j] = I1[i * N + j]
                        O1[i * N + j] = I1[i * N + j]
                if UNIT:
                    for i in T.serial(N):
                        Mtx[i * N + i] = 1.0
                if UPPER_EFF:
                    for step in T.serial(N):
                        i = N - 1 - step
                        for j in T.serial(KB):
                            s = T.alloc_var("float32")
                            s = I0[i * KB + j]
                            for l in T.serial(N):
                                if l > i:
                                    s = s - Mtx[i * N + l] * X[l * KB + j]
                            X[i * KB + j] = s / Mtx[i * N + i]
                else:
                    for i in T.serial(N):
                        for j in T.serial(KB):
                            s2 = T.alloc_var("float32")
                            s2 = I0[i * KB + j]
                            for l in T.serial(N):
                                if l < i:
                                    s2 = s2 - Mtx[i * N + l] * X[l * KB + j]
                            X[i * KB + j] = s2 / Mtx[i * N + i]
                for i in T.serial(N):
                    for j in T.serial(KB):
                        O0[i * KB + j] = X[i * KB + j]

        return body

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["A"])]

    def unpack_outputs(out_bufs, c, inputs):
        n, k = c["n"], c["k"]
        return (
            unflatten_tensor(out_bufs[0], (n, k), torch.float32),
            unflatten_tensor(out_bufs[1], (n, n), torch.float32),
        )

    make_case("tachyon_triangular_solve", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def _register_linalg_solve_triangular():
    """linalg_solve_triangular(A, B, upper=True, left=True, unitriangular=False):
    test upper-triangular A (4x4, diag 3..6, seed 2), B (4x3, seed 3); solves A X = B."""
    cfg = {
        "n": 4,
        "kb": 3,
        "upper": True,
        "left": True,
        "unitriangular": False,
        "a_seed": 2,
        "b_seed": 3,
    }

    def make_inputs(device, c):
        n, kb = c["n"], c["kb"]
        bshape = (n, kb) if c["left"] else (kb, n)
        return {
            "self": _triangular_coeff(device, n, c["a_seed"], c["upper"]),
            "B": deterministic_tensor(bshape, device, c["b_seed"]),
        }

    def reference(inputs, c):
        return torch.linalg.solve_triangular(
            inputs["self"],
            inputs["B"],
            upper=c["upper"],
            left=c["left"],
            unitriangular=c["unitriangular"],
        )

    def slots_fn(c):
        n, kb = c["n"], c["kb"]
        return [Slot(n * n), Slot(n * kb)], [Slot(n * kb)]

    def macro_fn(c):
        N, KB = c["n"], c["kb"]
        LEFT = bool(c["left"])
        UPPER = bool(c["upper"])
        UNIT = bool(c["unitriangular"])

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                Mtx = T.alloc_local((N * N,), "float32")
                X = T.alloc_local((N * KB,), "float32")
                for i in T.serial(N):
                    for j in T.serial(N):
                        Mtx[i * N + j] = I0[i * N + j]
                for i in T.serial(N):
                    for j in T.serial(KB):
                        X[i * KB + j] = 0.0
                if UNIT:
                    for i in T.serial(N):
                        Mtx[i * N + i] = 1.0
                if LEFT:
                    if UPPER:
                        for step in T.serial(N):
                            i = N - 1 - step
                            for j in T.serial(KB):
                                s = T.alloc_var("float32")
                                s = I1[i * KB + j]
                                for l in T.serial(N):
                                    if l > i:
                                        s = s - Mtx[i * N + l] * X[l * KB + j]
                                X[i * KB + j] = s / Mtx[i * N + i]
                    else:
                        for i in T.serial(N):
                            for j in T.serial(KB):
                                s2 = T.alloc_var("float32")
                                s2 = I1[i * KB + j]
                                for l in T.serial(N):
                                    if l < i:
                                        s2 = s2 - Mtx[i * N + l] * X[l * KB + j]
                                X[i * KB + j] = s2 / Mtx[i * N + i]
                    for i in T.serial(N):
                        for j in T.serial(KB):
                            O0[i * KB + j] = X[i * KB + j]
                else:
                    if UPPER:
                        for rr in T.serial(KB):
                            for j in T.serial(N):
                                s3 = T.alloc_var("float32")
                                s3 = I1[rr * N + j]
                                for l in T.serial(N):
                                    if l < j:
                                        s3 = s3 - X[rr * N + l] * Mtx[l * N + j]
                                X[rr * N + j] = s3 / Mtx[j * N + j]
                    else:
                        for rr in T.serial(KB):
                            for step in T.serial(N):
                                j = N - 1 - step
                                s4 = T.alloc_var("float32")
                                s4 = I1[rr * N + j]
                                for l in T.serial(N):
                                    if l > j:
                                        s4 = s4 - X[rr * N + l] * Mtx[l * N + j]
                                X[rr * N + j] = s4 / Mtx[j * N + j]
                    for rr in T.serial(KB):
                        for j in T.serial(N):
                            O0[rr * N + j] = X[rr * N + j]

        return body

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["B"])]

    def unpack_outputs(out_bufs, c, inputs):
        n, kb = c["n"], c["kb"]
        shape = (n, kb) if c["left"] else (kb, n)
        return unflatten_tensor(out_bufs[0], shape, torch.float32)

    make_case("tachyon_linalg_solve_triangular", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def _register_linalg_inv_ex():
    """linalg_inv_ex(A, check_errors=False): test well-conditioned A = R + 3*I
    (4x4, seed 4, cond ~5.4); returns (inverse, info) with info=0 (0-dim int32)."""
    cfg = {"n": 4, "seed": 4, "shift": 3.0, "check_errors": False}

    def make_inputs(device, c):
        n = c["n"]
        a = deterministic_tensor((n, n), device, c["seed"]) + float(c["shift"]) * torch.eye(
            n, dtype=torch.float32, device=device
        )
        return {"A": a.contiguous()}

    def reference(inputs, c):
        return torch.linalg.inv_ex(inputs["A"], check_errors=c["check_errors"])

    def slots_fn(c):
        n = c["n"]
        return [Slot(n * n)], [Slot(n * n), Slot(1, "int32")]

    def macro_fn(c):
        N = c["n"]

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                A = T.alloc_local((N * N,), "float32")
                Inv = T.alloc_local((N * N,), "float32")
                info = T.alloc_var("int32")
                info = 0
                for i in T.serial(N):
                    for j in T.serial(N):
                        A[i * N + j] = I0[i * N + j]
                        Inv[i * N + j] = T.if_then_else(i == j, 1.0, 0.0)
                for k in T.serial(N):
                    p = T.alloc_var("int32")
                    best = T.alloc_var("float32")
                    p = k
                    best = T.abs(A[k * N + k])
                    for i in T.serial(N):
                        if i > k:
                            av = T.abs(A[i * N + k])
                            if av > best:
                                best = av
                                p = i
                    if p != k:
                        for j in T.serial(N):
                            tmp = T.alloc_var("float32")
                            tmp = A[k * N + j]
                            A[k * N + j] = A[p * N + j]
                            A[p * N + j] = tmp
                            tmp2 = T.alloc_var("float32")
                            tmp2 = Inv[k * N + j]
                            Inv[k * N + j] = Inv[p * N + j]
                            Inv[p * N + j] = tmp2
                    piv = A[k * N + k]
                    if T.abs(piv) > 1e-12:
                        invp = 1.0 / piv
                        for j in T.serial(N):
                            A[k * N + j] = A[k * N + j] * invp
                            Inv[k * N + j] = Inv[k * N + j] * invp
                        for i in T.serial(N):
                            if i != k:
                                f = A[i * N + k]
                                for j in T.serial(N):
                                    A[i * N + j] = A[i * N + j] - f * A[k * N + j]
                                    Inv[i * N + j] = Inv[i * N + j] - f * Inv[k * N + j]
                    else:
                        if info == 0:
                            info = k + 1
                for i in T.serial(N):
                    for j in T.serial(N):
                        O0[i * N + j] = Inv[i * N + j]
                O1[0] = info

        return body

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["A"])]

    def unpack_outputs(out_bufs, c, inputs):
        n = c["n"]
        return (
            unflatten_tensor(out_bufs[0], (n, n), torch.float32),
            unflatten_tensor(out_bufs[1], (), torch.int32),
        )

    make_case("tachyon_linalg_inv_ex", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def register_all():
    _register_triangular_solve()
    _register_linalg_solve_triangular()
    _register_linalg_inv_ex()


register_all()
