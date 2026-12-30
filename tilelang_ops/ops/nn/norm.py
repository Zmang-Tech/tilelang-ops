"""Layer norm and group norm operators (forward and backward).

Each op runs TileLang kernels only:
  * forward: statistics kernel (mean / rstd per row or per (N, group) slice)
    then a normalization kernel applying weight and bias.
  * backward: parameter-gradient kernel (grad_weight / grad_bias) then a
    grad_input kernel; both recompute the small per-row / per-group sums in the
    kernel (test shapes are small).
Mean / rstd inputs of the backward ops are prepared in make_inputs from the
input tensor (they are inputs of those ATen ops, not computed by this library).
"""

import torch
import tilelang.language as T

from tilelang_ops.common import (
    ceildiv,
    flatten_tensor,
    normalize_backend,
    prod,
    unflatten_tensor,
)
from tilelang_ops.flat import Slot, make_slots
from tilelang_ops.registry import OpCase, register

from .common import (
    FLOAT_TL,
    _aten,
    execute_plan,
    make_kernel,
    make_random_tensor,
    plan_prim,
)


def _normal(shape, device):
    return make_random_tensor(tuple(shape), torch.float32, device, "normal")


def _uniform(shape, lo, hi, device):
    return make_random_tensor(tuple(shape), torch.float32, device, "uniform", lo=lo, hi=hi)


# ---------------------------------------------------------------------------
# Layer norm
# ---------------------------------------------------------------------------


def _ln_dims(c):
    shape = tuple(int(d) for d in c["input_shape"])
    nshape = tuple(int(d) for d in c["normalized_shape"])
    d = prod(nshape)
    total = prod(shape)
    rows = total // d
    mean_shape = shape[: len(shape) - len(nshape)] + (1,) * len(nshape)
    return shape, nshape, d, rows, total, mean_shape


def _ln_fwd_plan(c):
    shape, nshape, d, rows, total, mean_shape = _ln_dims(c)
    eps = float(c["eps"])
    thr = int(c["threads"])

    slots0 = make_slots([Slot(total, FLOAT_TL)], [Slot(rows, FLOAT_TL), Slot(rows, FLOAT_TL)])

    @T.macro
    def stats0(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        r = bx * thr + tid
        if r < rows:
            base = r * d
            acc = T.alloc_var("float32")
            acc = 0.0
            for j in T.serial(d):
                acc = acc + I0[base + j]
            mean = acc / d
            v = T.alloc_var("float32")
            v = 0.0
            for j in T.serial(d):
                diff = I0[base + j] - mean
                v = v + diff * diff
            O0[r] = mean
            O1[r] = T.rsqrt(v / d + eps)

    slots1 = make_slots(
        [
            Slot(total, FLOAT_TL),
            Slot(rows, FLOAT_TL),
            Slot(rows, FLOAT_TL),
            Slot(d, FLOAT_TL),
            Slot(d, FLOAT_TL),
        ],
        [Slot(total, FLOAT_TL)],
    )

    @T.macro
    def norm1(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr + tid
        if idx < total:
            r = idx // d
            j = idx % d
            O0[idx] = (I0[idx] - I1[r]) * I2[r] * I3[j] + I4[j]

    return [
        make_kernel(slots0, stats0, ceildiv(rows, thr), thr),
        make_kernel(slots1, norm1, ceildiv(total, thr), thr),
    ]


def _ln_inputs(device, c):
    shape, nshape, d, rows, total, mean_shape = _ln_dims(c)
    return {
        "input": _normal(shape, device),
        "weight": _normal(nshape, device),
        "bias": _normal(nshape, device),
    }


def _ln_ref(inputs, c):
    return _aten(
        "native_layer_norm",
        None,
        inputs["input"],
        [int(d) for d in c["normalized_shape"]],
        inputs["weight"],
        inputs["bias"],
        float(c["eps"]),
    )


def _ln_fwd_build(c, backend):
    backend = normalize_backend(backend)
    return [plan_prim(backend, k) for k in _ln_fwd_plan(c)]


def _ln_fwd_impl(inputs, c, backend):
    backend = normalize_backend(backend)
    plan = _ln_fwd_plan(c)
    device = inputs["input"].device
    shape, nshape, d, rows, total, mean_shape = _ln_dims(c)

    def bind(i, results):
        if i == 0:
            return {0: flatten_tensor(inputs["input"])}
        return {
            0: flatten_tensor(inputs["input"]),
            1: results[0][8],
            2: results[0][9],
            3: flatten_tensor(inputs["weight"]),
            4: flatten_tensor(inputs["bias"]),
        }

    results = execute_plan("native_layer_norm", backend, c, plan, bind, device)
    out = unflatten_tensor(results[1][8], shape, torch.float32)
    mean = results[0][8].reshape(mean_shape).to(torch.float32)
    rstd = results[0][9].reshape(mean_shape).to(torch.float32)
    return (out, mean, rstd)


register(
    OpCase(
        name="native_layer_norm",
        group="nn",
        config={
            "input_shape": [2, 4, 8],
            "normalized_shape": [8],
            "eps": 1e-5,
            "threads": 64,
        },
        make_inputs=_ln_inputs,
        reference=_ln_ref,
        impl=_ln_fwd_impl,
        build_kernels=_ln_fwd_build,
        cann_mode="kernel",
        notes="normalized_shape=[8], weight and bias given, eps=1e-5; returns (out, mean, rstd) with mean/rstd shape (2,4,1)",
    )
)


def _ln_bwd_plan(c):
    shape, nshape, d, rows, total, mean_shape = _ln_dims(c)
    thr = int(c["threads"])

    slots_a = make_slots(
        [Slot(total, FLOAT_TL), Slot(total, FLOAT_TL), Slot(rows, FLOAT_TL), Slot(rows, FLOAT_TL)],
        [Slot(d, FLOAT_TL), Slot(d, FLOAT_TL)],
    )

    @T.macro
    def params_a(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        j = bx * thr + tid
        if j < d:
            gw = T.alloc_var("float32")
            gw = 0.0
            gb = T.alloc_var("float32")
            gb = 0.0
            for r in T.serial(rows):
                pos = r * d + j
                xhat = (I1[pos] - I2[r]) * I3[r]
                dy = I0[pos]
                gw = gw + dy * xhat
                gb = gb + dy
            O0[j] = gw
            O1[j] = gb

    slots_b = make_slots(
        [
            Slot(total, FLOAT_TL),
            Slot(total, FLOAT_TL),
            Slot(rows, FLOAT_TL),
            Slot(rows, FLOAT_TL),
            Slot(d, FLOAT_TL),
        ],
        [Slot(total, FLOAT_TL)],
    )

    @T.macro
    def input_b(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr + tid
        if idx < total:
            r = idx // d
            j = idx % d
            xhat = (I1[idx] - I2[r]) * I3[r]
            dxhat = I0[idx] * I4[j]
            s1 = T.alloc_var("float32")
            s1 = 0.0
            s2 = T.alloc_var("float32")
            s2 = 0.0
            for k in T.serial(d):
                pos = r * d + k
                xh = (I1[pos] - I2[r]) * I3[r]
                dk = I0[pos] * I4[k]
                s1 = s1 + dk
                s2 = s2 + dk * xh
            O0[idx] = I3[r] * (dxhat - s1 / d - xhat * s2 / d)

    return [
        make_kernel(slots_a, params_a, ceildiv(d, thr), thr),
        make_kernel(slots_b, input_b, ceildiv(total, thr), thr),
    ]


def _ln_bwd_inputs(device, c):
    shape, nshape, d, rows, total, mean_shape = _ln_dims(c)
    eps = float(c["eps"])
    x = _normal(shape, device)
    go = _normal(shape, device)
    weight = _normal(nshape, device)
    bias = _normal(nshape, device)
    nd = len(nshape)
    norm_dims = list(range(len(shape) - nd, len(shape)))
    mean = x.mean(dim=norm_dims, keepdim=True)
    var = x.var(dim=norm_dims, unbiased=False, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    return {
        "grad_out": go,
        "input": x,
        "mean": mean.contiguous(),
        "rstd": rstd.contiguous(),
        "weight": weight,
        "bias": bias,
    }


def _ln_bwd_ref(inputs, c):
    return _aten(
        "native_layer_norm_backward",
        None,
        inputs["grad_out"],
        inputs["input"],
        [int(d) for d in c["normalized_shape"]],
        inputs["mean"],
        inputs["rstd"],
        inputs["weight"],
        inputs["bias"],
        list(c["output_mask"]),
    )


def _ln_bwd_build(c, backend):
    backend = normalize_backend(backend)
    return [plan_prim(backend, k) for k in _ln_bwd_plan(c)]


def _ln_bwd_impl(inputs, c, backend):
    backend = normalize_backend(backend)
    plan = _ln_bwd_plan(c)
    device = inputs["input"].device
    shape, nshape, d, rows, total, mean_shape = _ln_dims(c)

    def bind(i, results):
        if i == 0:
            return {
                0: flatten_tensor(inputs["grad_out"]),
                1: flatten_tensor(inputs["input"]),
                2: flatten_tensor(inputs["mean"]),
                3: flatten_tensor(inputs["rstd"]),
            }
        return {
            0: flatten_tensor(inputs["grad_out"]),
            1: flatten_tensor(inputs["input"]),
            2: flatten_tensor(inputs["mean"]),
            3: flatten_tensor(inputs["rstd"]),
            4: flatten_tensor(inputs["weight"]),
        }

    results = execute_plan("native_layer_norm_backward", backend, c, plan, bind, device)
    grad_input = unflatten_tensor(results[1][8], shape, torch.float32)
    grad_weight = results[0][8].reshape(nshape).to(torch.float32)
    grad_bias = results[0][9].reshape(nshape).to(torch.float32)
    mask = list(c.get("output_mask", [True, True, True]))
    outs = (grad_input, grad_weight, grad_bias)
    return tuple(t if mask[i] else None for i, t in enumerate(outs))


register(
    OpCase(
        name="native_layer_norm_backward",
        group="nn",
        config={
            "input_shape": [2, 4, 8],
            "normalized_shape": [8],
            "eps": 1e-5,
            "output_mask": [True, True, True],
            "threads": 64,
        },
        make_inputs=_ln_bwd_inputs,
        reference=_ln_bwd_ref,
        impl=_ln_bwd_impl,
        build_kernels=_ln_bwd_build,
        cann_mode="kernel",
        notes="normalized_shape=[8], weight/bias given, output_mask all true; mean/rstd prepared in make_inputs",
    )
)

# ---------------------------------------------------------------------------
# Group norm
# ---------------------------------------------------------------------------


def _gn_dims(c):
    n = int(c["N"])
    ch = int(c["C"])
    hw = int(c["HxW"])
    group = int(c["group"])
    cpg = ch // group
    gsize = cpg * hw
    total = n * ch * hw
    return n, ch, hw, group, cpg, gsize, total


def _gn_fwd_plan(c):
    n, ch, hw, group, cpg, gsize, total = _gn_dims(c)
    eps = float(c["eps"])
    thr = int(c["threads"])
    ng = n * group

    slots0 = make_slots([Slot(total, FLOAT_TL)], [Slot(ng, FLOAT_TL), Slot(ng, FLOAT_TL)])

    @T.macro
    def stats0(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        q = bx * thr + tid
        if q < ng:
            ni = q // group
            gi = q % group
            acc = T.alloc_var("float32")
            acc = 0.0
            for cc in T.serial(cpg):
                for sp in T.serial(hw):
                    acc = acc + I0[(ni * ch + gi * cpg + cc) * hw + sp]
            mean = acc / gsize
            v = T.alloc_var("float32")
            v = 0.0
            for cc in T.serial(cpg):
                for sp in T.serial(hw):
                    d = I0[(ni * ch + gi * cpg + cc) * hw + sp] - mean
                    v = v + d * d
            O0[q] = mean
            O1[q] = T.rsqrt(v / gsize + eps)

    slots1 = make_slots(
        [
            Slot(total, FLOAT_TL),
            Slot(ng, FLOAT_TL),
            Slot(ng, FLOAT_TL),
            Slot(ch, FLOAT_TL),
            Slot(ch, FLOAT_TL),
        ],
        [Slot(total, FLOAT_TL)],
    )

    @T.macro
    def norm1(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr + tid
        if idx < total:
            ni = idx // (ch * hw)
            rem = idx % (ch * hw)
            cidx = rem // hw
            gi = cidx // cpg
            q = ni * group + gi
            O0[idx] = (I0[idx] - I1[q]) * I2[q] * I3[cidx] + I4[cidx]

    return [
        make_kernel(slots0, stats0, ceildiv(ng, thr), thr),
        make_kernel(slots1, norm1, ceildiv(total, thr), thr),
    ]


def _gn_inputs(device, c):
    inp_shape = tuple(int(d) for d in c["input_shape"])
    ch = int(c["C"])
    return {
        "input": _normal(inp_shape, device),
        "weight": _normal((ch,), device),
        "bias": _normal((ch,), device),
    }


def _gn_ref(inputs, c):
    return _aten(
        "native_group_norm",
        None,
        inputs["input"],
        inputs["weight"],
        inputs["bias"],
        int(c["N"]),
        int(c["C"]),
        int(c["HxW"]),
        int(c["group"]),
        float(c["eps"]),
    )


def _gn_fwd_build(c, backend):
    backend = normalize_backend(backend)
    return [plan_prim(backend, k) for k in _gn_fwd_plan(c)]


def _gn_fwd_impl(inputs, c, backend):
    backend = normalize_backend(backend)
    plan = _gn_fwd_plan(c)
    device = inputs["input"].device
    n, ch, hw, group, cpg, gsize, total = _gn_dims(c)
    inp_shape = tuple(int(d) for d in c["input_shape"])
    ng = n * group

    def bind(i, results):
        if i == 0:
            return {0: flatten_tensor(inputs["input"])}
        return {
            0: flatten_tensor(inputs["input"]),
            1: results[0][8],
            2: results[0][9],
            3: flatten_tensor(inputs["weight"]),
            4: flatten_tensor(inputs["bias"]),
        }

    results = execute_plan("native_group_norm", backend, c, plan, bind, device)
    out = unflatten_tensor(results[1][8], inp_shape, torch.float32)
    mean = results[0][8].reshape(n, group).to(torch.float32)
    rstd = results[0][9].reshape(n, group).to(torch.float32)
    return (out, mean, rstd)


register(
    OpCase(
        name="native_group_norm",
        group="nn",
        config={
            "input_shape": [2, 4, 3, 5],
            "N": 2,
            "C": 4,
            "HxW": 15,
            "group": 2,
            "eps": 1e-5,
            "threads": 64,
        },
        make_inputs=_gn_inputs,
        reference=_gn_ref,
        impl=_gn_fwd_impl,
        build_kernels=_gn_fwd_build,
        cann_mode="kernel",
        notes="N=2,C=4,HxW=15,group=2, eps=1e-5; returns (out, mean, rstd) with mean/rstd shape (2,2)",
    )
)


def _gn_bwd_plan(c):
    n, ch, hw, group, cpg, gsize, total = _gn_dims(c)
    thr = int(c["threads"])
    ng = n * group

    slots_a = make_slots(
        [Slot(total, FLOAT_TL), Slot(total, FLOAT_TL), Slot(ng, FLOAT_TL), Slot(ng, FLOAT_TL)],
        [Slot(ch, FLOAT_TL), Slot(ch, FLOAT_TL)],
    )

    @T.macro
    def params_a(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        cidx = bx * thr + tid
        if cidx < ch:
            gi = cidx // cpg
            gw = T.alloc_var("float32")
            gw = 0.0
            gb = T.alloc_var("float32")
            gb = 0.0
            for ni in T.serial(n):
                q = ni * group + gi
                for sp in T.serial(hw):
                    pos = (ni * ch + cidx) * hw + sp
                    xhat = (I1[pos] - I2[q]) * I3[q]
                    dy = I0[pos]
                    gw = gw + dy * xhat
                    gb = gb + dy
            O0[cidx] = gw
            O1[cidx] = gb

    slots_b = make_slots(
        [
            Slot(total, FLOAT_TL),
            Slot(total, FLOAT_TL),
            Slot(ng, FLOAT_TL),
            Slot(ng, FLOAT_TL),
            Slot(ch, FLOAT_TL),
        ],
        [Slot(total, FLOAT_TL)],
    )

    @T.macro
    def input_b(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr + tid
        if idx < total:
            ni = idx // (ch * hw)
            rem = idx % (ch * hw)
            cidx = rem // hw
            gi = cidx // cpg
            q = ni * group + gi
            si = I3[q]
            mi = I2[q]
            xhat = (I1[idx] - mi) * si
            dxhat = I0[idx] * I4[cidx]
            s1 = T.alloc_var("float32")
            s1 = 0.0
            s2 = T.alloc_var("float32")
            s2 = 0.0
            for cc in T.serial(cpg):
                for sp in T.serial(hw):
                    pos = (ni * ch + gi * cpg + cc) * hw + sp
                    xh = (I1[pos] - mi) * si
                    dk = I0[pos] * I4[gi * cpg + cc]
                    s1 = s1 + dk
                    s2 = s2 + dk * xh
            O0[idx] = si * (dxhat - s1 / gsize - xhat * s2 / gsize)

    return [
        make_kernel(slots_a, params_a, ceildiv(ch, thr), thr),
        make_kernel(slots_b, input_b, ceildiv(total, thr), thr),
    ]


def _gn_bwd_inputs(device, c):
    n, ch, hw, group, cpg, gsize, total = _gn_dims(c)
    inp_shape = tuple(int(d) for d in c["input_shape"])
    eps = float(c["eps"])
    x = _normal(inp_shape, device)
    go = _normal(inp_shape, device)
    weight = _normal((ch,), device)
    xg = x.reshape(n, group, -1)
    mean = xg.mean(dim=-1)
    var = xg.var(dim=-1, unbiased=False)
    rstd = torch.rsqrt(var + eps)
    return {
        "grad_out": go,
        "input": x,
        "mean": mean.contiguous(),
        "rstd": rstd.contiguous(),
        "weight": weight,
    }


def _gn_bwd_ref(inputs, c):
    return _aten(
        "native_group_norm_backward",
        None,
        inputs["grad_out"],
        inputs["input"],
        inputs["mean"],
        inputs["rstd"],
        inputs["weight"],
        int(c["N"]),
        int(c["C"]),
        int(c["HxW"]),
        int(c["group"]),
        list(c["output_mask"]),
    )


def _gn_bwd_build(c, backend):
    backend = normalize_backend(backend)
    return [plan_prim(backend, k) for k in _gn_bwd_plan(c)]


def _gn_bwd_impl(inputs, c, backend):
    backend = normalize_backend(backend)
    plan = _gn_bwd_plan(c)
    device = inputs["input"].device
    n, ch, hw, group, cpg, gsize, total = _gn_dims(c)
    inp_shape = tuple(int(d) for d in c["input_shape"])

    def bind(i, results):
        if i == 0:
            return {
                0: flatten_tensor(inputs["grad_out"]),
                1: flatten_tensor(inputs["input"]),
                2: flatten_tensor(inputs["mean"]),
                3: flatten_tensor(inputs["rstd"]),
            }
        return {
            0: flatten_tensor(inputs["grad_out"]),
            1: flatten_tensor(inputs["input"]),
            2: flatten_tensor(inputs["mean"]),
            3: flatten_tensor(inputs["rstd"]),
            4: flatten_tensor(inputs["weight"]),
        }

    results = execute_plan("native_group_norm_backward", backend, c, plan, bind, device)
    grad_input = unflatten_tensor(results[1][8], inp_shape, torch.float32)
    grad_weight = results[0][8].reshape(ch).to(torch.float32)
    grad_bias = results[0][9].reshape(ch).to(torch.float32)
    mask = list(c.get("output_mask", [True, True, True]))
    outs = (grad_input, grad_weight, grad_bias)
    return tuple(t if mask[i] else None for i, t in enumerate(outs))


register(
    OpCase(
        name="native_group_norm_backward",
        group="nn",
        config={
            "input_shape": [2, 4, 3, 5],
            "N": 2,
            "C": 4,
            "HxW": 15,
            "group": 2,
            "eps": 1e-5,
            "output_mask": [True, True, True],
            "threads": 64,
        },
        make_inputs=_gn_bwd_inputs,
        reference=_gn_bwd_ref,
        impl=_gn_bwd_impl,
        build_kernels=_gn_bwd_build,
        cann_mode="kernel",
        notes="N=2,C=4,HxW=15,group=2, weight given, output_mask all true; mean/rstd prepared in make_inputs",
    )
)


__all__ = []
