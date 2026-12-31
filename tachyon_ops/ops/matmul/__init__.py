"""matmul operator family (CUDA + CANN).

Covers: mm, bmm, matmul, mv, dot, vdot, addmm(+_), addbmm(+_), baddbmm(+_),
addmv(+_), addr, linear, linear_backward.
"""

import torch
import tilelang.language as T

from ...common import broadcast_shapes, ceildiv, contiguous_strides, flatten_tensor, prod, unflatten_tensor
from ...flat import Slot
from ._core import deterministic_complex, deterministic_tensor, make_case
from .tuned_gemm import (
    cuda_build_kernels_addmm,
    cuda_build_kernels_bmm,
    cuda_build_kernels_matmul,
    cuda_build_kernels_mm,
    cuda_impl_addmm,
    cuda_impl_bmm,
    cuda_impl_matmul,
    cuda_impl_mm,
)

THREADS = 64


# ---------------------------------------------------------------------------
# mm
# ---------------------------------------------------------------------------
def _register_mm():
    cfg = {"m": 4, "k": 5, "n": 3, "a_seed": 0, "b_seed": 1, "dtype": "float32", "threads": THREADS}

    def make_inputs(device, c):
        return {
            "self": deterministic_tensor((c["m"], c["k"]), device, c["a_seed"]),
            "mat2": deterministic_tensor((c["k"], c["n"]), device, c["b_seed"]),
        }

    def reference(inputs, c):
        return torch.mm(inputs["self"], inputs["mat2"])

    def slots_fn(c):
        M, K, N = c["m"], c["k"], c["n"]
        return [Slot(M * K), Slot(K * N)], [Slot(M * N)]

    def macro_fn(c):
        M, K, N, TH = c["m"], c["k"], c["n"], c["threads"]
        NOUT = M * N

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * TH + tid
            if idx < NOUT:
                mi = idx // N
                ni = idx % N
                acc = T.alloc_var("float32")
                acc = 0.0
                for kk in T.serial(K):
                    acc = acc + I0[mi * K + kk] * I1[kk * N + ni]
                O0[idx] = acc

        return body

    def grid_threads_fn(c):
        return ceildiv(c["m"] * c["n"], c["threads"]), c["threads"]

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["mat2"])]

    def unpack_outputs(out_bufs, c, inputs):
        return unflatten_tensor(out_bufs[0], (c["m"], c["n"]), torch.float32)

    make_case("tachyon_mm", "matmul", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs,
              cuda_impl=cuda_impl_mm, cuda_build_kernels=cuda_build_kernels_mm)


# ---------------------------------------------------------------------------
# bmm
# ---------------------------------------------------------------------------
def _register_bmm():
    cfg = {"b": 2, "m": 3, "k": 4, "n": 5, "a_seed": 0, "b_seed": 1, "dtype": "float32", "threads": THREADS}

    def make_inputs(device, c):
        return {
            "self": deterministic_tensor((c["b"], c["m"], c["k"]), device, c["a_seed"]),
            "mat2": deterministic_tensor((c["b"], c["k"], c["n"]), device, c["b_seed"]),
        }

    def reference(inputs, c):
        return torch.bmm(inputs["self"], inputs["mat2"])

    def slots_fn(c):
        B, M, K, N = c["b"], c["m"], c["k"], c["n"]
        return [Slot(B * M * K), Slot(B * K * N)], [Slot(B * M * N)]

    def macro_fn(c):
        B, M, K, N, TH = c["b"], c["m"], c["k"], c["n"], c["threads"]
        NOUT = B * M * N
        MN = M * N

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * TH + tid
            if idx < NOUT:
                bi = idx // MN
                rem = idx % MN
                mi = rem // N
                ni = rem % N
                acc = T.alloc_var("float32")
                acc = 0.0
                for kk in T.serial(K):
                    acc = acc + I0[(bi * M + mi) * K + kk] * I1[(bi * K + kk) * N + ni]
                O0[idx] = acc

        return body

    def grid_threads_fn(c):
        return ceildiv(c["b"] * c["m"] * c["n"], c["threads"]), c["threads"]

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["mat2"])]

    def unpack_outputs(out_bufs, c, inputs):
        return unflatten_tensor(out_bufs[0], (c["b"], c["m"], c["n"]), torch.float32)

    make_case("tachyon_bmm", "matmul", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs,
              cuda_impl=cuda_impl_bmm, cuda_build_kernels=cuda_build_kernels_bmm)


# ---------------------------------------------------------------------------
# matmul (general batched / broadcast / 1-D semantics)
# ---------------------------------------------------------------------------
def _matmul_layout(c):
    a_shape = tuple(int(s) for s in c["a_shape"])
    b_shape = tuple(int(s) for s in c["b_shape"])
    a_1d = len(a_shape) == 1
    b_1d = len(b_shape) == 1
    a_s = ((1,) + a_shape) if a_1d else a_shape
    b_s = (b_shape + (1,)) if b_1d else b_shape
    M, K, N = a_s[-2], a_s[-1], b_s[-1]
    out_batch = broadcast_shapes(a_s[:-2], b_s[:-2])
    if a_1d and b_1d:
        out_shape = ()
    elif a_1d:
        out_shape = tuple(out_batch) + (N,)
    elif b_1d:
        out_shape = tuple(out_batch) + (M,)
    else:
        out_shape = tuple(out_batch) + (M, N)
    return a_shape, b_shape, a_1d, b_1d, a_s, b_s, M, K, N, tuple(out_batch), out_shape


def _batch_aligned_strides(in_shape, out_batch):
    in_batch = tuple(in_shape[:-2])
    nd = len(out_batch)
    pad = nd - len(in_batch)
    padded = (1,) * pad + in_batch
    base = contiguous_strides(in_shape)
    aligned = []
    for i in range(nd):
        if padded[i] == 1:
            aligned.append(0)
        else:
            aligned.append(base[i - pad])
    return aligned


def _register_matmul():
    cfg = {
        "a_shape": [2, 3, 4],
        "b_shape": [1, 4, 5],
        "a_seed": 0,
        "b_seed": 1,
        "dtype": "float32",
        "threads": THREADS,
    }

    def make_inputs(device, c):
        return {
            "self": deterministic_tensor(tuple(c["a_shape"]), device, c["a_seed"]),
            "other": deterministic_tensor(tuple(c["b_shape"]), device, c["b_seed"]),
        }

    def reference(inputs, c):
        return torch.matmul(inputs["self"], inputs["other"])

    def slots_fn(c):
        a_shape, b_shape = tuple(c["a_shape"]), tuple(c["b_shape"])
        _, _, _, _, _, _, M, K, N, _, out_shape = _matmul_layout(c)
        n_out = prod(out_shape) if out_shape else 1
        return [Slot(prod(a_shape)), Slot(prod(b_shape))], [Slot(n_out)]

    def macro_fn(c):
        a_shape, b_shape, a_1d, b_1d, a_s, b_s, M, K, N, out_batch, out_shape = _matmul_layout(c)
        a_aligned = _batch_aligned_strides(a_s, out_batch)
        b_aligned = _batch_aligned_strides(b_s, out_batch)
        out_strides = contiguous_strides(out_shape)
        n_out = prod(out_shape) if out_shape else 1
        TH = int(c["threads"])

        def _coords(idx):
            coords = []
            for d, stride in enumerate(out_strides):
                coords.append((idx // stride) % out_shape[d])
            return coords

        def a_base(idx):
            coords = _coords(idx)
            if a_1d and b_1d:
                mi = 0
                batch_coords = []
            elif a_1d:
                mi = 0
                batch_coords = coords[:-1]
            elif b_1d:
                mi = coords[-1]
                batch_coords = coords[:-1]
            else:
                mi = coords[-2]
                batch_coords = coords[:-2]
            expr = 0
            for d, coord in enumerate(batch_coords):
                expr = expr + coord * a_aligned[d]
            return expr + mi * K

        def b_base(idx):
            coords = _coords(idx)
            if a_1d and b_1d:
                ni = 0
                batch_coords = []
            elif a_1d:
                ni = coords[-1]
                batch_coords = coords[:-1]
            elif b_1d:
                ni = 0
                batch_coords = coords[:-1]
            else:
                ni = coords[-1]
                batch_coords = coords[:-2]
            expr = 0
            for d, coord in enumerate(batch_coords):
                expr = expr + coord * b_aligned[d]
            return expr + ni

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * TH + tid
            if idx < n_out:
                ab = a_base(idx)
                bb = b_base(idx)
                acc = T.alloc_var("float32")
                acc = 0.0
                for kk in T.serial(K):
                    acc = acc + I0[ab + kk] * I1[bb + kk * N]
                O0[idx] = acc

        return body

    def grid_threads_fn(c):
        out_shape = _matmul_layout(c)[-1]
        n_out = prod(out_shape) if out_shape else 1
        return max(1, ceildiv(n_out, c["threads"])), c["threads"]

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["other"])]

    def unpack_outputs(out_bufs, c, inputs):
        out_shape = _matmul_layout(c)[-1]
        return unflatten_tensor(out_bufs[0], out_shape, torch.float32)

    make_case("tachyon_matmul", "matmul", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs,
              cuda_impl=cuda_impl_matmul, cuda_build_kernels=cuda_build_kernels_matmul)


# ---------------------------------------------------------------------------
# mv
# ---------------------------------------------------------------------------
def _register_mv():
    cfg = {"m": 4, "k": 5, "a_seed": 0, "v_seed": 1, "dtype": "float32", "threads": THREADS}

    def make_inputs(device, c):
        return {
            "self": deterministic_tensor((c["m"], c["k"]), device, c["a_seed"]),
            "vec": deterministic_tensor((c["k"],), device, c["v_seed"]),
        }

    def reference(inputs, c):
        return torch.mv(inputs["self"], inputs["vec"])

    def slots_fn(c):
        return [Slot(c["m"] * c["k"]), Slot(c["k"])], [Slot(c["m"])]

    def macro_fn(c):
        M, K, TH = c["m"], c["k"], c["threads"]
        NOUT = M

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * TH + tid
            if idx < NOUT:
                acc = T.alloc_var("float32")
                acc = 0.0
                for kk in T.serial(K):
                    acc = acc + I0[idx * K + kk] * I1[kk]
                O0[idx] = acc

        return body

    def grid_threads_fn(c):
        return max(1, ceildiv(c["m"], c["threads"])), c["threads"]

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["vec"])]

    def unpack_outputs(out_bufs, c, inputs):
        return unflatten_tensor(out_bufs[0], (c["m"],), torch.float32)

    make_case("tachyon_mv", "matmul", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


# ---------------------------------------------------------------------------
# dot
# ---------------------------------------------------------------------------
def _register_dot():
    cfg = {"n": 7, "a_seed": 0, "b_seed": 1, "dtype": "float32"}

    def make_inputs(device, c):
        return {
            "self": deterministic_tensor((c["n"],), device, c["a_seed"]),
            "tensor": deterministic_tensor((c["n"],), device, c["b_seed"]),
        }

    def reference(inputs, c):
        return torch.dot(inputs["self"], inputs["tensor"])

    def slots_fn(c):
        return [Slot(c["n"]), Slot(c["n"])], [Slot(1)]

    def macro_fn(c):
        N = c["n"]

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                acc = T.alloc_var("float32")
                acc = 0.0
                for kk in T.serial(N):
                    acc = acc + I0[kk] * I1[kk]
                O0[0] = acc

        return body

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["tensor"])]

    def unpack_outputs(out_bufs, c, inputs):
        return unflatten_tensor(out_bufs[0], (), torch.float32)

    make_case("tachyon_dot", "matmul", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


# ---------------------------------------------------------------------------
# vdot (complex conjugate dot product; real dtypes also supported)
# ---------------------------------------------------------------------------
def _register_vdot():
    cfg = {"n": 6, "a_seed": 0, "b_seed": 1, "dtype": "complex64"}

    def make_inputs(device, c):
        if c["dtype"] == "complex64":
            return {
                "self": deterministic_complex((c["n"],), device, c["a_seed"]),
                "other": deterministic_complex((c["n"],), device, c["b_seed"]),
            }
        return {
            "self": deterministic_tensor((c["n"],), device, c["a_seed"]),
            "other": deterministic_tensor((c["n"],), device, c["b_seed"]),
        }

    def reference(inputs, c):
        return torch.vdot(inputs["self"], inputs["other"])

    def slots_fn(c):
        if c["dtype"] == "complex64":
            return [Slot(2 * c["n"], "float32"), Slot(2 * c["n"], "float32")], [Slot(2, "float32")]
        return [Slot(c["n"]), Slot(c["n"])], [Slot(1)]

    def macro_fn(c):
        N = c["n"]
        is_complex = c["dtype"] == "complex64"

        if is_complex:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                if bx == 0 and tid == 0:
                    acc_re = T.alloc_var("float32")
                    acc_im = T.alloc_var("float32")
                    acc_re = 0.0
                    acc_im = 0.0
                    for kk in T.serial(N):
                        ar = I0[2 * kk]
                        ai = I0[2 * kk + 1]
                        br = I1[2 * kk]
                        bi = I1[2 * kk + 1]
                        acc_re = acc_re + ar * br + ai * bi
                        acc_im = acc_im + ar * bi - ai * br
                    O0[0] = acc_re
                    O0[1] = acc_im
            return body

        @T.macro
        def body_real(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            if bx == 0 and tid == 0:
                acc = T.alloc_var("float32")
                acc = 0.0
                for kk in T.serial(N):
                    acc = acc + I0[kk] * I1[kk]
                O0[0] = acc

        return body_real

    def grid_threads_fn(c):
        return 1, 1

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["other"])]

    def unpack_outputs(out_bufs, c, inputs):
        if c["dtype"] == "complex64":
            return unflatten_tensor(out_bufs[0], (), torch.complex64)
        return unflatten_tensor(out_bufs[0], (), torch.float32)

    make_case("tachyon_vdot", "matmul", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


# ---------------------------------------------------------------------------
# addmm / addmm_
# ---------------------------------------------------------------------------
def _register_addmm(name, inplace):
    cfg = {"m": 3, "k": 4, "n": 5, "beta": 0.5, "alpha": 0.7, "a_seed": 0, "b_seed": 1, "c_seed": 2, "threads": THREADS}

    def make_inputs(device, c):
        return {
            "self": deterministic_tensor((c["m"], c["n"]), device, c["c_seed"]),
            "mat1": deterministic_tensor((c["m"], c["k"]), device, c["a_seed"]),
            "mat2": deterministic_tensor((c["k"], c["n"]), device, c["b_seed"]),
        }

    def reference(inputs, c):
        if inplace:
            return inputs["self"].addmm_(inputs["mat1"], inputs["mat2"], beta=c["beta"], alpha=c["alpha"])
        return torch.addmm(inputs["self"], inputs["mat1"], inputs["mat2"], beta=c["beta"], alpha=c["alpha"])

    def slots_fn(c):
        M, K, N = c["m"], c["k"], c["n"]
        ins = [Slot(M * N), Slot(M * K), Slot(K * N)]
        return ins, ([] if inplace else [Slot(M * N)])

    def macro_fn(c):
        M, K, N, TH = c["m"], c["k"], c["n"], c["threads"]
        beta, alpha = float(c["beta"]), float(c["alpha"])
        NOUT = M * N

        if inplace:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * TH + tid
                if idx < NOUT:
                    mi = idx // N
                    ni = idx % N
                    acc = T.alloc_var("float32")
                    acc = 0.0
                    for kk in T.serial(K):
                        acc = acc + I1[mi * K + kk] * I2[kk * N + ni]
                    I0[idx] = beta * I0[idx] + alpha * acc
            return body

        @T.macro
        def body_out(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * TH + tid
            if idx < NOUT:
                mi = idx // N
                ni = idx % N
                acc = T.alloc_var("float32")
                acc = 0.0
                for kk in T.serial(K):
                    acc = acc + I1[mi * K + kk] * I2[kk * N + ni]
                O0[idx] = beta * I0[idx] + alpha * acc

        return body_out

    def grid_threads_fn(c):
        return max(1, ceildiv(c["m"] * c["n"], c["threads"])), c["threads"]

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["mat1"]), flatten_tensor(inputs["mat2"])]

    def unpack_outputs(out_bufs, c, inputs):
        return unflatten_tensor(out_bufs[0], (c["m"], c["n"]), torch.float32)

    make_case(name, "matmul", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs, inplace=inplace,
              cuda_impl=(None if inplace else cuda_impl_addmm),
              cuda_build_kernels=(None if inplace else cuda_build_kernels_addmm))


# ---------------------------------------------------------------------------
# addbmm / addbmm_ (batch sum, 2-D result)
# ---------------------------------------------------------------------------
def _register_addbmm(name, inplace):
    cfg = {"b": 2, "m": 3, "k": 4, "n": 5, "beta": 0.5, "alpha": 0.7, "a_seed": 0, "b_seed": 1, "c_seed": 2, "threads": THREADS}

    def make_inputs(device, c):
        return {
            "self": deterministic_tensor((c["m"], c["n"]), device, c["c_seed"]),
            "batch1": deterministic_tensor((c["b"], c["m"], c["k"]), device, c["a_seed"]),
            "batch2": deterministic_tensor((c["b"], c["k"], c["n"]), device, c["b_seed"]),
        }

    def reference(inputs, c):
        if inplace:
            return inputs["self"].addbmm_(inputs["batch1"], inputs["batch2"], beta=c["beta"], alpha=c["alpha"])
        return torch.addbmm(inputs["self"], inputs["batch1"], inputs["batch2"], beta=c["beta"], alpha=c["alpha"])

    def slots_fn(c):
        B, M, K, N = c["b"], c["m"], c["k"], c["n"]
        ins = [Slot(M * N), Slot(B * M * K), Slot(B * K * N)]
        return ins, ([] if inplace else [Slot(M * N)])

    def macro_fn(c):
        B, M, K, N, TH = c["b"], c["m"], c["k"], c["n"], c["threads"]
        beta, alpha = float(c["beta"]), float(c["alpha"])
        NOUT = M * N

        if inplace:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * TH + tid
                if idx < NOUT:
                    mi = idx // N
                    ni = idx % N
                    acc = T.alloc_var("float32")
                    acc = 0.0
                    for bi in T.serial(B):
                        for kk in T.serial(K):
                            acc = acc + I1[(bi * M + mi) * K + kk] * I2[(bi * K + kk) * N + ni]
                    I0[idx] = beta * I0[idx] + alpha * acc
            return body

        @T.macro
        def body_out(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * TH + tid
            if idx < NOUT:
                mi = idx // N
                ni = idx % N
                acc = T.alloc_var("float32")
                acc = 0.0
                for bi in T.serial(B):
                    for kk in T.serial(K):
                        acc = acc + I1[(bi * M + mi) * K + kk] * I2[(bi * K + kk) * N + ni]
                O0[idx] = beta * I0[idx] + alpha * acc

        return body_out

    def grid_threads_fn(c):
        return max(1, ceildiv(c["m"] * c["n"], c["threads"])), c["threads"]

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["batch1"]), flatten_tensor(inputs["batch2"])]

    def unpack_outputs(out_bufs, c, inputs):
        return unflatten_tensor(out_bufs[0], (c["m"], c["n"]), torch.float32)

    make_case(name, "matmul", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs, inplace=inplace)


# ---------------------------------------------------------------------------
# baddbmm / baddbmm_ (batched, 3-D result)
# ---------------------------------------------------------------------------
def _register_baddbmm(name, inplace):
    cfg = {"b": 2, "m": 3, "k": 4, "n": 5, "beta": 0.5, "alpha": 0.7, "a_seed": 0, "b_seed": 1, "c_seed": 2, "threads": THREADS}

    def make_inputs(device, c):
        return {
            "self": deterministic_tensor((c["b"], c["m"], c["n"]), device, c["c_seed"]),
            "batch1": deterministic_tensor((c["b"], c["m"], c["k"]), device, c["a_seed"]),
            "batch2": deterministic_tensor((c["b"], c["k"], c["n"]), device, c["b_seed"]),
        }

    def reference(inputs, c):
        if inplace:
            return inputs["self"].baddbmm_(inputs["batch1"], inputs["batch2"], beta=c["beta"], alpha=c["alpha"])
        return torch.baddbmm(inputs["self"], inputs["batch1"], inputs["batch2"], beta=c["beta"], alpha=c["alpha"])

    def slots_fn(c):
        B, M, K, N = c["b"], c["m"], c["k"], c["n"]
        ins = [Slot(B * M * N), Slot(B * M * K), Slot(B * K * N)]
        return ins, ([] if inplace else [Slot(B * M * N)])

    def macro_fn(c):
        B, M, K, N, TH = c["b"], c["m"], c["k"], c["n"], c["threads"]
        beta, alpha = float(c["beta"]), float(c["alpha"])
        NOUT = B * M * N
        MN = M * N

        if inplace:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * TH + tid
                if idx < NOUT:
                    bi = idx // MN
                    rem = idx % MN
                    mi = rem // N
                    ni = rem % N
                    acc = T.alloc_var("float32")
                    acc = 0.0
                    for kk in T.serial(K):
                        acc = acc + I1[(bi * M + mi) * K + kk] * I2[(bi * K + kk) * N + ni]
                    I0[idx] = beta * I0[idx] + alpha * acc
            return body

        @T.macro
        def body_out(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * TH + tid
            if idx < NOUT:
                bi = idx // MN
                rem = idx % MN
                mi = rem // N
                ni = rem % N
                acc = T.alloc_var("float32")
                acc = 0.0
                for kk in T.serial(K):
                    acc = acc + I1[(bi * M + mi) * K + kk] * I2[(bi * K + kk) * N + ni]
                O0[idx] = beta * I0[idx] + alpha * acc

        return body_out

    def grid_threads_fn(c):
        return max(1, ceildiv(c["b"] * c["m"] * c["n"], c["threads"])), c["threads"]

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["batch1"]), flatten_tensor(inputs["batch2"])]

    def unpack_outputs(out_bufs, c, inputs):
        return unflatten_tensor(out_bufs[0], (c["b"], c["m"], c["n"]), torch.float32)

    make_case(name, "matmul", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs, inplace=inplace)


# ---------------------------------------------------------------------------
# addmv / addmv_
# ---------------------------------------------------------------------------
def _register_addmv(name, inplace):
    cfg = {"m": 4, "k": 5, "beta": 0.4, "alpha": 0.8, "a_seed": 0, "b_seed": 1, "c_seed": 2, "threads": THREADS}

    def make_inputs(device, c):
        return {
            "self": deterministic_tensor((c["m"],), device, c["c_seed"]),
            "mat": deterministic_tensor((c["m"], c["k"]), device, c["a_seed"]),
            "vec": deterministic_tensor((c["k"],), device, c["b_seed"]),
        }

    def reference(inputs, c):
        if inplace:
            return inputs["self"].addmv_(inputs["mat"], inputs["vec"], beta=c["beta"], alpha=c["alpha"])
        return torch.addmv(inputs["self"], inputs["mat"], inputs["vec"], beta=c["beta"], alpha=c["alpha"])

    def slots_fn(c):
        M, K = c["m"], c["k"]
        ins = [Slot(M), Slot(M * K), Slot(K)]
        return ins, ([] if inplace else [Slot(M)])

    def macro_fn(c):
        M, K, TH = c["m"], c["k"], c["threads"]
        beta, alpha = float(c["beta"]), float(c["alpha"])
        NOUT = M

        if inplace:
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                idx = bx * TH + tid
                if idx < NOUT:
                    acc = T.alloc_var("float32")
                    acc = 0.0
                    for kk in T.serial(K):
                        acc = acc + I1[idx * K + kk] * I2[kk]
                    I0[idx] = beta * I0[idx] + alpha * acc
            return body

        @T.macro
        def body_out(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * TH + tid
            if idx < NOUT:
                acc = T.alloc_var("float32")
                acc = 0.0
                for kk in T.serial(K):
                    acc = acc + I1[idx * K + kk] * I2[kk]
                O0[idx] = beta * I0[idx] + alpha * acc

        return body_out

    def grid_threads_fn(c):
        return max(1, ceildiv(c["m"], c["threads"])), c["threads"]

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["mat"]), flatten_tensor(inputs["vec"])]

    def unpack_outputs(out_bufs, c, inputs):
        return unflatten_tensor(out_bufs[0], (c["m"],), torch.float32)

    make_case(name, "matmul", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs, inplace=inplace)


# ---------------------------------------------------------------------------
# addr
# ---------------------------------------------------------------------------
def _register_addr():
    cfg = {"m": 4, "n": 5, "beta": 0.5, "alpha": 0.7, "a_seed": 0, "b_seed": 1, "c_seed": 2, "threads": THREADS}

    def make_inputs(device, c):
        return {
            "self": deterministic_tensor((c["m"], c["n"]), device, c["c_seed"]),
            "vec1": deterministic_tensor((c["m"],), device, c["a_seed"]),
            "vec2": deterministic_tensor((c["n"],), device, c["b_seed"]),
        }

    def reference(inputs, c):
        return torch.addr(inputs["self"], inputs["vec1"], inputs["vec2"], beta=c["beta"], alpha=c["alpha"])

    def slots_fn(c):
        M, N = c["m"], c["n"]
        return [Slot(M * N), Slot(M), Slot(N)], [Slot(M * N)]

    def macro_fn(c):
        M, N, TH = c["m"], c["n"], c["threads"]
        beta, alpha = float(c["beta"]), float(c["alpha"])
        NOUT = M * N

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * TH + tid
            if idx < NOUT:
                mi = idx // N
                ni = idx % N
                O0[idx] = beta * I0[idx] + alpha * I1[mi] * I2[ni]

        return body

    def grid_threads_fn(c):
        return max(1, ceildiv(c["m"] * c["n"], c["threads"])), c["threads"]

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["vec1"]), flatten_tensor(inputs["vec2"])]

    def unpack_outputs(out_bufs, c, inputs):
        return unflatten_tensor(out_bufs[0], (c["m"], c["n"]), torch.float32)

    make_case("tachyon_addr", "matmul", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


# ---------------------------------------------------------------------------
# linear
# ---------------------------------------------------------------------------
def _register_linear():
    cfg = {"m": 3, "k": 4, "n": 5, "has_bias": True, "x_seed": 0, "w_seed": 1, "b_seed": 2, "threads": THREADS}

    def make_inputs(device, c):
        ins = {
            "input": deterministic_tensor((c["m"], c["k"]), device, c["x_seed"]),
            "weight": deterministic_tensor((c["n"], c["k"]), device, c["w_seed"]),
        }
        if c["has_bias"]:
            ins["bias"] = deterministic_tensor((c["n"],), device, c["b_seed"])
        return ins

    def reference(inputs, c):
        return torch.nn.functional.linear(inputs["input"], inputs["weight"], inputs.get("bias"))

    def slots_fn(c):
        M, K, N = c["m"], c["k"], c["n"]
        ins = [Slot(M * K), Slot(N * K), Slot(N if c["has_bias"] else 1)]
        return ins, [Slot(M * N)]

    def macro_fn(c):
        M, K, N, TH = c["m"], c["k"], c["n"], c["threads"]
        has_bias = bool(c["has_bias"])
        NOUT = M * N

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * TH + tid
            if idx < NOUT:
                mi = idx // N
                ni = idx % N
                acc = T.alloc_var("float32")
                acc = 0.0
                if has_bias:
                    acc = I2[ni]
                for kk in T.serial(K):
                    acc = acc + I0[mi * K + kk] * I1[ni * K + kk]
                O0[idx] = acc

        return body

    def grid_threads_fn(c):
        return max(1, ceildiv(c["m"] * c["n"], c["threads"])), c["threads"]

    def pack_inputs(inputs, c):
        out = [flatten_tensor(inputs["input"]), flatten_tensor(inputs["weight"])]
        if c["has_bias"]:
            out.append(flatten_tensor(inputs["bias"]))
        else:
            out.append(torch.empty(1, dtype=torch.float32, device=inputs["input"].device))
        return out

    def unpack_outputs(out_bufs, c, inputs):
        return unflatten_tensor(out_bufs[0], (c["m"], c["n"]), torch.float32)

    make_case("tachyon_linear", "matmul", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


# ---------------------------------------------------------------------------
# linear_backward
# ---------------------------------------------------------------------------
def _register_linear_backward():
    cfg = {"m": 3, "k": 4, "n": 5, "output_mask": [True, True, True], "x_seed": 0, "g_seed": 1, "w_seed": 2, "threads": THREADS}

    def make_inputs(device, c):
        return {
            "self": deterministic_tensor((c["m"], c["k"]), device, c["x_seed"]),
            "grad_output": deterministic_tensor((c["m"], c["n"]), device, c["g_seed"]),
            "weight": deterministic_tensor((c["n"], c["k"]), device, c["w_seed"]),
        }

    def reference(inputs, c):
        x = inputs["self"].detach().clone().requires_grad_(True)
        w = inputs["weight"].detach().clone().requires_grad_(True)
        go = inputs["grad_output"]
        y = torch.nn.functional.linear(x, w)
        grad_input, grad_weight = torch.autograd.grad(y, (x, w), grad_outputs=go)
        grad_bias = go.sum(0)
        mask = c["output_mask"]
        return (
            grad_input if mask[0] else None,
            grad_weight if mask[1] else None,
            grad_bias if mask[2] else None,
        )

    def slots_fn(c):
        M, K, N = c["m"], c["k"], c["n"]
        return [Slot(M * K), Slot(M * N), Slot(N * K)], [Slot(M * K), Slot(N * K), Slot(N)]

    def macro_fn(c):
        M, K, N, TH = c["m"], c["k"], c["n"], c["threads"]
        GI = M * K
        GW = N * K
        GB = N
        TOTAL = GI + GW + GB

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * TH + tid
            if idx < TOTAL:
                if idx < GI:
                    mi = idx // K
                    ki = idx % K
                    acc_gi = T.alloc_var("float32")
                    acc_gi = 0.0
                    for nn in T.serial(N):
                        acc_gi = acc_gi + I1[mi * N + nn] * I2[nn * K + ki]
                    O0[idx] = acc_gi
                elif idx < GI + GW:
                    jj = idx - GI
                    nw = jj // K
                    kw = jj % K
                    acc_gw = T.alloc_var("float32")
                    acc_gw = 0.0
                    for mm in T.serial(M):
                        acc_gw = acc_gw + I1[mm * N + nw] * I0[mm * K + kw]
                    O1[jj] = acc_gw
                else:
                    nb = idx - GI - GW
                    acc_gb = T.alloc_var("float32")
                    acc_gb = 0.0
                    for mm in T.serial(M):
                        acc_gb = acc_gb + I1[mm * N + nb]
                    O2[nb] = acc_gb

        return body

    def grid_threads_fn(c):
        M, K, N = c["m"], c["k"], c["n"]
        total = M * K + N * K + N
        return max(1, ceildiv(total, c["threads"])), c["threads"]

    def pack_inputs(inputs, c):
        return [flatten_tensor(inputs["self"]), flatten_tensor(inputs["grad_output"]), flatten_tensor(inputs["weight"])]

    def unpack_outputs(out_bufs, c, inputs):
        M, K, N = c["m"], c["k"], c["n"]
        return (
            unflatten_tensor(out_bufs[0], (M, K), torch.float32),
            unflatten_tensor(out_bufs[1], (N, K), torch.float32),
            unflatten_tensor(out_bufs[2], (N,), torch.float32),
        )

    make_case("tachyon_linear_backward", "matmul", cfg, make_inputs, reference, slots_fn, macro_fn, grid_threads_fn, pack_inputs, unpack_outputs)


def register_all():
    _register_mm()
    _register_bmm()
    _register_matmul()
    _register_mv()
    _register_dot()
    _register_vdot()
    _register_addmm("tachyon_addmm", False)
    _register_addmm("tachyon_addmm_", True)
    _register_addbmm("tachyon_addbmm", False)
    _register_addbmm("tachyon_addbmm_", True)
    _register_baddbmm("tachyon_baddbmm", False)
    _register_baddbmm("tachyon_baddbmm_", True)
    _register_addmv("tachyon_addmv", False)
    _register_addmv("tachyon_addmv_", True)
    _register_addr()
    _register_linear()
    _register_linear_backward()


register_all()
