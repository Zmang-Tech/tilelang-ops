"""QR / Householder / ormqr / cross family."""

import numpy as np
import torch
import tilelang.language as T

from ...common import ceildiv, flatten_tensor, prod, unflatten_tensor
from ...flat import Slot
from ._core import (
    _cpu_f64,
    check_shapes_dtypes,
    deterministic_tensor,
    make_case,
)

THREADS = 64


def _register_linalg_qr():
    """linalg_qr(A, mode="reduced"): test 4x3 A (seed 0). Returns Q (4x3), R (3x3).
    Sign conventions of Q columns/R rows are not fixed by ATen, so the custom
    compare checks shapes/dtypes, A = Q @ R reconstruction, Q^T Q = I and R upper triangular."""
    cfg = {"m": 4, "n": 3, "mode": "reduced", "a_seed": 0}

    def make_inputs(device, c):
        return {"A": deterministic_tensor((c["m"], c["n"]), device, c["a_seed"])}

    def reference(inputs, c):
        return torch.linalg.qr(inputs["A"], mode=c["mode"])

    def slots_fn(c):
        m, n = c["m"], c["n"]
        k = min(m, n)
        return [Slot(m * n)], [Slot(m * k), Slot(k * n)]

    def macro_fn(c):
        M, N = c["m"], c["n"]
        K = min(M, N)

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                Rloc = T.alloc_local((M * N,), "float32")
                Qloc = T.alloc_local((M * M,), "float32")
                v = T.alloc_local((M,), "float32")
                for i in T.serial(M):
                    for j in T.serial(N):
                        Rloc[i * N + j] = I0[i * N + j]
                for i in T.serial(M):
                    for j in T.serial(M):
                        Qloc[i * M + j] = T.if_then_else(i == j, 1.0, 0.0)
                for kk in T.serial(K):
                    nrm = T.alloc_var("float32")
                    nrm = 0.0
                    for i in T.serial(M):
                        if i >= kk:
                            nrm = nrm + Rloc[i * N + kk] * Rloc[i * N + kk]
                    norm = T.sqrt(nrm)
                    x0 = Rloc[kk * N + kk]
                    alpha = T.if_then_else(x0 >= 0.0, -norm, norm)
                    for i in T.serial(M):
                        if i == kk:
                            v[i] = x0 - alpha
                        elif i > kk:
                            v[i] = Rloc[i * N + kk]
                        else:
                            v[i] = 0.0
                    vtv = T.alloc_var("float32")
                    vtv = 0.0
                    for i in T.serial(M):
                        vtv = vtv + v[i] * v[i]
                    if vtv > 1e-12:
                        beta = 2.0 / vtv
                        for j in T.serial(N):
                            if j >= kk:
                                dot = T.alloc_var("float32")
                                dot = 0.0
                                for i in T.serial(M):
                                    if i >= kk:
                                        dot = dot + v[i] * Rloc[i * N + j]
                                for i in T.serial(M):
                                    if i >= kk:
                                        Rloc[i * N + j] = Rloc[i * N + j] - beta * dot * v[i]
                        for i in T.serial(M):
                            dot2 = T.alloc_var("float32")
                            dot2 = 0.0
                            for j in T.serial(M):
                                if j >= kk:
                                    dot2 = dot2 + Qloc[i * M + j] * v[j]
                            for j in T.serial(M):
                                if j >= kk:
                                    Qloc[i * M + j] = Qloc[i * M + j] - beta * dot2 * v[j]
                    for i in T.serial(M):
                        if i > kk:
                            Rloc[i * N + kk] = 0.0
                for i in T.serial(M):
                    for j in T.serial(K):
                        O0[i * K + j] = Qloc[i * M + j]
                for i in T.serial(K):
                    for j in T.serial(N):
                        if i <= j:
                            O1[i * N + j] = Rloc[i * N + j]
                        else:
                            O1[i * N + j] = 0.0

        return body

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["A"])]

    def unpack_outputs(out_bufs, c, inputs):
        m, n = c["m"], c["n"]
        k = min(m, n)
        return (
            unflatten_tensor(out_bufs[0], (m, k), torch.float32),
            unflatten_tensor(out_bufs[1], (k, n), torch.float32),
        )

    def compare(actual, expected, c):
        ok, msg = check_shapes_dtypes(actual, expected)
        if not ok:
            return False, msg
        m, n = c["m"], c["n"]
        k = min(m, n)
        a = deterministic_tensor((m, n), torch.device("cpu"), c["a_seed"]).to(torch.float64).numpy()
        q = _cpu_f64(actual[0])
        r = _cpu_f64(actual[1])
        try:
            rec = float(abs(q @ r - a).max())
            orth = float(abs(q.T @ q - np.eye(q.shape[1])).max())
            tri = float(abs(np.tril(r, -1)).max())
        except Exception as exc:
            return False, f"invariant computation failed: {exc}"
        tol = 5e-4
        if rec > tol or orth > tol or tri > tol:
            return False, f"QR invariants failed: recon={rec:.2e} orth={orth:.2e} tri={tri:.2e} (tol {tol})"
        return True, f"recon={rec:.2e} orth={orth:.2e} tri={tri:.2e}"

    make_case("tachyon_linalg_qr", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs, compare=compare)


def _householder_qfull_macro(c, other_kind):
    M, N = int(c["m"]), int(c["n"])
    K = int(c["k"])
    C = int(c.get("other_cols", 2))
    LEFT = bool(c.get("left", True))
    TRANSPOSE = bool(c.get("transpose", False))

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        if bx == 0 and tid == 0:
            Qf = T.alloc_local((M * M,), "float32")
            v = T.alloc_local((M,), "float32")
            for i in T.serial(M):
                for j in T.serial(M):
                    Qf[i * M + j] = T.if_then_else(i == j, 1.0, 0.0)
            for ii in T.serial(K):
                for i in T.serial(M):
                    if i == ii:
                        v[i] = 1.0
                    elif i > ii:
                        v[i] = I0[i * N + ii]
                    else:
                        v[i] = 0.0
                taui = I1[ii]
                for r in T.serial(M):
                    dot = T.alloc_var("float32")
                    dot = 0.0
                    for l in T.serial(M):
                        dot = dot + Qf[r * M + l] * v[l]
                    for l in T.serial(M):
                        Qf[r * M + l] = Qf[r * M + l] - taui * dot * v[l]
            if other_kind == "product":
                for i in T.serial(M):
                    for j in T.serial(N):
                        O0[i * N + j] = Qf[i * M + j]
            else:
                OT = T.alloc_local((M * C,), "float32")
                if LEFT:
                    for i in T.serial(M):
                        for j in T.serial(C):
                            OT[i * C + j] = I2[i * C + j]
                    for r in T.serial(M):
                        for cidx in T.serial(C):
                            s = T.alloc_var("float32")
                            s = 0.0
                            for l in T.serial(M):
                                if TRANSPOSE:
                                    s = s + Qf[l * M + r] * OT[l * C + cidx]
                                else:
                                    s = s + Qf[r * M + l] * OT[l * C + cidx]
                            O0[r * C + cidx] = s
                else:
                    for i in T.serial(C):
                        for j in T.serial(M):
                            OT[i * M + j] = I2[i * M + j]
                    for r in T.serial(C):
                        for cidx in T.serial(M):
                            s2 = T.alloc_var("float32")
                            s2 = 0.0
                            for l in T.serial(M):
                                if TRANSPOSE:
                                    s2 = s2 + OT[r * M + l] * Qf[cidx * M + l]
                                else:
                                    s2 = s2 + OT[r * M + l] * Qf[l * M + cidx]
                            O0[r * M + cidx] = s2

    return body


def _register_linalg_householder_product():
    """linalg_householder_product(input, tau): test H (4x3, seed 0) and tau (3, seed 7).
    Computes first n columns of H_0 H_1 ... H_{k-1} with H_i = I - tau_i v_i v_i^T,
    v_i = e_i + H[i+1:, i]; matches ATen/ormqr convention."""
    cfg = {"m": 4, "n": 3, "k": 3, "h_seed": 0, "tau_seed": 7, "left": True, "transpose": False}

    def make_inputs(device, c):
        return {
            "input": deterministic_tensor((c["m"], c["n"]), device, c["h_seed"]),
            "tau": deterministic_tensor((c["k"],), device, c["tau_seed"]),
        }

    def reference(inputs, c):
        return torch.linalg.householder_product(inputs["input"], inputs["tau"])

    def slots_fn(c):
        m, n, k = c["m"], c["n"], c["k"]
        return [Slot(m * n), Slot(k)], [Slot(m * n)]

    def macro_fn(c):
        return _householder_qfull_macro(c, "product")

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["input"]), flatten_tensor(inputs["tau"])]

    def unpack_outputs(out_bufs, c, inputs):
        m, n = c["m"], c["n"]
        return unflatten_tensor(out_bufs[0], (m, n), torch.float32)

    make_case("tachyon_linalg_householder_product", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def _register_ormqr():
    """ormqr(H, tau, other, left=True, transpose=False): test H (4x3, seed 0),
    tau (3, seed 7), other (4x2, seed 8); returns Q @ other with Q = H_0 H_1 H_2."""
    cfg = {
        "m": 4,
        "n": 3,
        "k": 3,
        "other_cols": 2,
        "left": True,
        "transpose": False,
        "h_seed": 0,
        "tau_seed": 7,
        "other_seed": 8,
    }

    def make_inputs(device, c):
        oshape = (c["m"], c["other_cols"]) if c["left"] else (c["other_cols"], c["m"])
        return {
            "self": deterministic_tensor((c["m"], c["n"]), device, c["h_seed"]),
            "input2": deterministic_tensor((c["k"],), device, c["tau_seed"]),
            "input3": deterministic_tensor(oshape, device, c["other_seed"]),
        }

    def reference(inputs, c):
        return torch.ormqr(
            inputs["self"],
            inputs["input2"],
            inputs["input3"],
            left=c["left"],
            transpose=c["transpose"],
        )

    def slots_fn(c):
        m, n, k, cc = c["m"], c["n"], c["k"], c["other_cols"]
        return [Slot(m * n), Slot(k), Slot(m * cc)], [Slot(m * cc)]

    def macro_fn(c):
        return _householder_qfull_macro(c, "ormqr")

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [
            flatten_tensor(inputs["self"]),
            flatten_tensor(inputs["input2"]),
            flatten_tensor(inputs["input3"]),
        ]

    def unpack_outputs(out_bufs, c, inputs):
        oshape = (c["m"], c["other_cols"]) if c["left"] else (c["other_cols"], c["m"])
        return unflatten_tensor(out_bufs[0], oshape, torch.float32)

    make_case("tachyon_ormqr", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def _register_linalg_cross():
    """linalg_cross(self, other, dim=-1): test shape (2, 3, 5), dim=1 (exercises
    a non-last axis), seeds 0/1."""
    cfg = {"shape": [2, 3, 5], "dim": 1, "a_seed": 0, "b_seed": 1, "threads": THREADS}

    def make_inputs(device, c):
        shape = tuple(c["shape"])
        return {
            "self": deterministic_tensor(shape, device, c["a_seed"]),
            "other": deterministic_tensor(shape, device, c["b_seed"]),
        }

    def reference(inputs, c):
        return torch.linalg.cross(inputs["self"], inputs["other"], dim=c["dim"])

    def slots_fn(c):
        n = prod(c["shape"])
        return [Slot(n), Slot(n)], [Slot(n)]

    def macro_fn(c):
        shape = tuple(c["shape"])
        dim = int(c["dim"])
        if dim < 0:
            dim += len(shape)
        if shape[dim] != 3:
            raise ValueError("linalg_cross requires size 3 along dim")
        inner = prod(shape[dim + 1 :])
        outer = prod(shape[:dim])
        n_out = prod(shape)
        TH = int(c["threads"])

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * TH + tid
            if idx < n_out:
                inn = idx % inner
                outer_idx = idx // (3 * inner)
                comp = (idx // inner) % 3
                base = outer_idx * 3 * inner + inn
                if comp == 0:
                    O0[idx] = I0[base + inner] * I1[base + 2 * inner] - I0[base + 2 * inner] * I1[base + inner]
                elif comp == 1:
                    O0[idx] = I0[base + 2 * inner] * I1[base] - I0[base] * I1[base + 2 * inner]
                else:
                    O0[idx] = I0[base] * I1[base + inner] - I0[base + inner] * I1[base]

        return body

    def grid_threads_fn(c):
        n = prod(c["shape"])
        return max(1, ceildiv(n, c["threads"])), c["threads"]

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["other"])]

    def unpack_outputs(out_bufs, c, inputs):
        return unflatten_tensor(out_bufs[0], tuple(c["shape"]), torch.float32)

    make_case("tachyon_linalg_cross", "linalg", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def register_all():
    _register_linalg_qr()
    _register_linalg_householder_product()
    _register_ormqr()
    _register_linalg_cross()


register_all()
