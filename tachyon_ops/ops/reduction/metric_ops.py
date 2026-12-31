"""Distance operators: dist, pdist and pairwise_distance."""

import torch
import tilelang.language as T

from .core import aten, base_config, register_flat_op


def _randn(device, shape):
    return torch.randn(tuple(int(d) for d in shape), dtype=torch.float32, device=device)


def _prod(shape):
    n = 1
    for d in shape:
        n = n * int(d)
    return n


# ---------------------------------------------------------------------------
# dist
# ---------------------------------------------------------------------------


def _dist_macro(cfg):
    n = _prod(cfg["in_shapes"][0])
    p = float(cfg["p"])
    is_l2 = p == 2.0
    inv_p = 1.0 / p
    threads = int(cfg["threads"])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j == 0:
            acc = T.alloc_var("float32")
            acc = 0.0
            for r in T.serial(n):
                d = I0[r] - I1[r]
                if is_l2:
                    acc = acc + d * d
                else:
                    acc = acc + T.pow(T.abs(d), p)
            res = T.alloc_var("float32")
            if is_l2:
                res = T.sqrt(acc)
            else:
                res = T.pow(acc, inv_p)
            O0[0] = res

    return body


register_flat_op(
    "tachyon_dist",
    base_config(
        (3, 4, 5),
        input_names=("self", "other"),
        in_shapes=[(3, 4, 5), (3, 4, 5)],
        in_dtypes=["float32", "float32"],
        out_shapes=[()],
        out_dtypes=["float32"],
        work=1,
        p=2.0,
    ),
    lambda device, cfg: {
        "self": _randn(device, cfg["in_shapes"][0]),
        "other": _randn(device, cfg["in_shapes"][1]),
    },
    lambda inputs, cfg: aten("dist", None, inputs["self"], inputs["other"], 2.0),
    _dist_macro,
    notes="Default p=2 full-tensor distance on two (3,4,5) tensors; returns a 0-d tensor.",
)


# ---------------------------------------------------------------------------
# pdist
# ---------------------------------------------------------------------------


def _pdist_macro(cfg):
    shape = cfg["shape"]
    n_rows = int(shape[0])
    dim = int(shape[1])
    n_pairs = n_rows * (n_rows - 1) // 2
    p = float(cfg["p"])
    is_l2 = p == 2.0
    inv_p = 1.0 / p
    threads = int(cfg["threads"])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * threads + tid
        if j < n_pairs:
            ii = T.alloc_var("int32")
            jj = T.alloc_var("int32")
            cum = T.alloc_var("int32")
            found = T.alloc_var("int32")
            ii = 0
            jj = 1
            cum = 0
            found = 0
            for i in T.serial(n_rows):
                cnt = n_rows - 1 - i
                if found == 0:
                    if j < cum + cnt:
                        ii = i
                        jj = i + 1 + (j - cum)
                        found = 1
                    else:
                        cum = cum + cnt
            acc = T.alloc_var("float32")
            acc = 0.0
            for c in T.serial(dim):
                d = I0[ii * dim + c] - I0[jj * dim + c]
                if is_l2:
                    acc = acc + d * d
                else:
                    acc = acc + T.pow(T.abs(d), p)
            res = T.alloc_var("float32")
            if is_l2:
                res = T.sqrt(acc)
            else:
                res = T.pow(acc, inv_p)
            O0[j] = res

    return body


register_flat_op(
    "tachyon_pdist",
    base_config(
        (5, 6),
        out_shapes=[(10,)],
        out_dtypes=["float32"],
        work=10,
        p=2.0,
    ),
    lambda device, cfg: {"self": _randn(device, cfg["shape"])},
    lambda inputs, cfg: aten("pdist", None, inputs["self"], 2.0),
    _pdist_macro,
    notes="p=2 on a (5,6) matrix: 10 pairwise row distances in ATen upper-triangle order.",
)


# ---------------------------------------------------------------------------
# pairwise_distance
# ---------------------------------------------------------------------------


def _pairwise_macro(cfg):
    n_rows = int(cfg["shape"][0])
    dim = int(cfg["shape"][1])
    p = float(cfg["p"])
    eps = float(cfg["eps"])
    is_l2 = p == 2.0
    inv_p = 1.0 / p
    threads = int(cfg["threads"])

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        o = bx * threads + tid
        if o < n_rows:
            acc = T.alloc_var("float32")
            acc = 0.0
            for c in T.serial(dim):
                d = I0[o * dim + c] - I1[o * dim + c] + eps
                if is_l2:
                    acc = acc + d * d
                else:
                    acc = acc + T.pow(T.abs(d), p)
            res = T.alloc_var("float32")
            if is_l2:
                res = T.sqrt(acc)
            else:
                res = T.pow(acc, inv_p)
            O0[o] = res

    return body


register_flat_op(
    "tachyon_pairwise_distance",
    base_config(
        (3, 5),
        input_names=("x1", "x2"),
        in_shapes=[(3, 5), (3, 5)],
        in_dtypes=["float32", "float32"],
        out_shapes=[(3,)],
        out_dtypes=["float32"],
        work=3,
        p=2.0,
        eps=1e-6,
    ),
    lambda device, cfg: {
        "x1": _randn(device, cfg["in_shapes"][0]),
        "x2": _randn(device, cfg["in_shapes"][1]),
    },
    lambda inputs, cfg: aten(
        "pairwise_distance", None, inputs["x1"], inputs["x2"], 2.0, 1e-6, False
    ),
    _pairwise_macro,
    notes=(
        "Default p=2, eps=1e-6, keepdim=False; matches ATen norm(x1 - x2 + eps, p, dim=-1)."
    ),
)
