"""Pooling operators: average, max, adaptive max, max-unpool and fractional max pooling."""

import numpy as np
import torch
import tilelang.language as T

from ...common import prod
from ._common import (
    _aten,
    adaptive_end,
    adaptive_start,
    as_pair,
    as_triple,
    decode_flat,
    make_flat_plan,
    pool_output_size,
    rand_tensor,
    register_flat_op,
)

NEG_INF = -3.4028234663852886e38


def _out_size(in_size, kernel, pad, stride, dilation, ceil_mode):
    return pool_output_size(in_size, kernel, pad, stride, dilation, ceil_mode)


def _parse_pool_geom(cfg, ndim):
    in_shape = tuple(cfg["input_shape"])
    spatial = in_shape[-ndim:]
    kernel = as_pair(cfg["kernel"]) if ndim == 2 else as_triple(cfg["kernel"])
    padding = as_pair(cfg["padding"]) if ndim == 2 else as_triple(cfg["padding"])
    dilation = as_pair(cfg["dilation"]) if ndim == 2 else as_triple(cfg["dilation"])
    stride_raw = cfg.get("stride")
    if stride_raw is None or len(stride_raw) == 0:
        stride = kernel
    else:
        stride = as_pair(stride_raw) if ndim == 2 else as_triple(stride_raw)
    ceil_mode = bool(cfg.get("ceil_mode", False))
    out_spatial = tuple(
        _out_size(spatial[i], kernel[i], padding[i], stride[i], dilation[i], ceil_mode)
        for i in range(ndim)
    )
    return in_shape, spatial, kernel, padding, dilation, stride, ceil_mode, out_spatial


# ---------------------------------------------------------------------------
# Average pooling
# ---------------------------------------------------------------------------

def _register_avg_pool(ndim, name, cfg, backward=False):
    in_shape, spatial, kernel, padding, dilation, stride, ceil_mode, out_spatial = _parse_pool_geom(cfg, ndim)
    N, C = in_shape[0], in_shape[1]
    out_shape = (N, C) + out_spatial
    cip = bool(cfg["count_include_pad"])
    divo = cfg.get("divisor_override")
    if ndim == 2:
        H, W = spatial
        kH, kW = kernel
        pH, pW = padding
        sH, sW = stride
        OH, OW = out_spatial
    else:
        D, H, W = spatial
        kD, kH, kW = kernel
        pD, pH, pW = padding
        sD, sH, sW = stride
        OD, OH, OW = out_spatial

    def div_expr(pool_size, valid_size):
        if divo is not None:
            return T.cast(int(divo), "float32")
        if cip:
            return T.cast(pool_size, "float32")
        return T.cast(valid_size, "float32")

    if not backward:
        n_out = prod(out_shape)
        threads = 128

        def make_inputs(device, c):
            return {"self": rand_tensor(in_shape, device, scale=0.8)}

        def reference(inputs, c):
            op = "avg_pool2d" if ndim == 2 else "avg_pool3d"
            return _aten(
                op, None, inputs["self"], list(kernel), list(stride), list(padding),
                ceil_mode, cip, divo,
            )

        def build_plan(c, backend):
            def factory():
                if ndim == 2:
                    @T.macro
                    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                        j = bx * threads + tid
                        if j < n_out:
                            n, c0, oh, ow = decode_flat(j, out_shape)
                            hstart = oh * sH - pH
                            wstart = ow * sW - pW
                            hend = T.min(hstart + kH, H + pH)
                            wend = T.min(wstart + kW, W + pW)
                            hs = T.max(hstart, 0)
                            ws = T.max(wstart, 0)
                            he = T.min(hend, H)
                            we = T.min(wend, W)
                            div = div_expr((hend - hstart) * (wend - wstart), (he - hs) * (we - ws))
                            acc = T.alloc_var("float32")
                            acc = 0.0
                            for kh in T.serial(kH):
                                ih = hs + kh
                                if ih < he:
                                    for kw in T.serial(kW):
                                        iw = ws + kw
                                        if iw < we:
                                            acc = acc + I0[((n * C + c0) * H + ih) * W + iw]
                            O0[j] = acc / div
                    return body
                else:
                    @T.macro
                    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                        j = bx * threads + tid
                        if j < n_out:
                            n, c0, od, oh, ow = decode_flat(j, out_shape)
                            dstart = od * sD - pD
                            hstart = oh * sH - pH
                            wstart = ow * sW - pW
                            dend = T.min(dstart + kD, D + pD)
                            hend = T.min(hstart + kH, H + pH)
                            wend = T.min(wstart + kW, W + pW)
                            ds = T.max(dstart, 0)
                            hs = T.max(hstart, 0)
                            ws = T.max(wstart, 0)
                            de = T.min(dend, D)
                            he = T.min(hend, H)
                            we = T.min(wend, W)
                            div = div_expr(
                                (dend - dstart) * (hend - hstart) * (wend - wstart),
                                (de - ds) * (he - hs) * (we - ws),
                            )
                            acc = T.alloc_var("float32")
                            acc = 0.0
                            for kd in T.serial(kD):
                                id_ = ds + kd
                                if id_ < de:
                                    for kh in T.serial(kH):
                                        ih = hs + kh
                                        if ih < he:
                                            for kw in T.serial(kW):
                                                iw = ws + kw
                                                if iw < we:
                                                    acc = acc + I0[(((n * C + c0) * D + id_) * H + ih) * W + iw]
                            O0[j] = acc / div
                    return body

            return make_flat_plan(
                input_specs=[(prod(in_shape), "float32")],
                out_specs=[(out_shape, torch.float32, "float32")],
                macro_factory=factory,
                work=n_out,
                threads=threads,
                input_getters=[lambda inp: inp["self"]],
            )

        return register_flat_op(name=name, config=cfg, make_inputs=make_inputs, reference=reference, build_plan=build_plan)

    # --- backward ---
    n_out = prod(in_shape)
    threads = 128

    def make_inputs(device, c):
        return {
            "grad_output": rand_tensor(out_shape, device, scale=0.8),
            "self": rand_tensor(in_shape, device, scale=0.8),
        }

    def reference(inputs, c):
        op = "avg_pool2d_backward" if ndim == 2 else "avg_pool3d_backward"
        return _aten(
            op, None, inputs["grad_output"], inputs["self"], list(kernel), list(stride),
            list(padding), ceil_mode, cip, divo,
        )

    def build_plan(c, backend):
        def factory():
            if ndim == 2:
                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        n, c0, h, w = decode_flat(j, in_shape)
                        acc = T.alloc_var("float32")
                        acc = 0.0
                        for oh in T.serial(OH):
                            hstart = oh * sH - pH
                            hend = T.min(hstart + kH, H + pH)
                            hs = T.max(hstart, 0)
                            he = T.min(hend, H)
                            if (h >= hs) and (h < he):
                                for ow in T.serial(OW):
                                    wstart = ow * sW - pW
                                    wend = T.min(wstart + kW, W + pW)
                                    ws = T.max(wstart, 0)
                                    we = T.min(wend, W)
                                    if (w >= ws) and (w < we):
                                        div = div_expr((hend - hstart) * (wend - wstart), (he - hs) * (we - ws))
                                        acc = acc + I0[((n * C + c0) * OH + oh) * OW + ow] / div
                        O0[j] = acc
                return body
            else:
                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        n, c0, d, h, w = decode_flat(j, in_shape)
                        acc = T.alloc_var("float32")
                        acc = 0.0
                        for od in T.serial(OD):
                            dstart = od * sD - pD
                            dend = T.min(dstart + kD, D + pD)
                            ds = T.max(dstart, 0)
                            de = T.min(dend, D)
                            if (d >= ds) and (d < de):
                                for oh in T.serial(OH):
                                    hstart = oh * sH - pH
                                    hend = T.min(hstart + kH, H + pH)
                                    hs = T.max(hstart, 0)
                                    he = T.min(hend, H)
                                    if (h >= hs) and (h < he):
                                        for ow in T.serial(OW):
                                            wstart = ow * sW - pW
                                            wend = T.min(wstart + kW, W + pW)
                                            ws = T.max(wstart, 0)
                                            we = T.min(wend, W)
                                            if (w >= ws) and (w < we):
                                                div = div_expr(
                                                    (dend - dstart) * (hend - hstart) * (wend - wstart),
                                                    (de - ds) * (he - hs) * (we - ws),
                                                )
                                                acc = acc + I0[(((n * C + c0) * OD + od) * OH + oh) * OW + ow] / div
                        O0[j] = acc
                return body

        return make_flat_plan(
            input_specs=[(prod(out_shape), "float32")],
            out_specs=[(in_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["grad_output"]],
        )

    return register_flat_op(name=name, config=cfg, make_inputs=make_inputs, reference=reference, build_plan=build_plan)


# ---------------------------------------------------------------------------
# Max pooling with indices
# ---------------------------------------------------------------------------

def _register_max_pool(ndim, name, cfg, backward=False):
    in_shape, spatial, kernel, padding, dilation, stride, ceil_mode, out_spatial = _parse_pool_geom(cfg, ndim)
    N, C = in_shape[0], in_shape[1]
    out_shape = (N, C) + out_spatial
    if ndim == 2:
        H, W = spatial
        kH, kW = kernel
        pH, pW = padding
        dH, dW = dilation
        sH, sW = stride
        OH, OW = out_spatial
    else:
        D, H, W = spatial
        kD, kH, kW = kernel
        pD, pH, pW = padding
        dD, dH, dW = dilation
        sD, sH, sW = stride
        OD, OH, OW = out_spatial

    if not backward:
        n_out = prod(out_shape)
        threads = 128

        def make_inputs(device, c):
            return {"self": rand_tensor(in_shape, device, scale=0.9)}

        def reference(inputs, c):
            op = "max_pool2d_with_indices" if ndim == 2 else "max_pool3d_with_indices"
            return _aten(
                op, None, inputs["self"], list(kernel), list(stride), list(padding),
                list(dilation), ceil_mode,
            )

        def build_plan(c, backend):
            def factory():
                if ndim == 2:
                    @T.macro
                    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                        j = bx * threads + tid
                        if j < n_out:
                            n, c0, oh, ow = decode_flat(j, out_shape)
                            best = T.alloc_var("float32")
                            best = NEG_INF
                            bi = T.alloc_var("int32")
                            bi = 0
                            for kh in T.serial(kH):
                                ih = oh * sH - pH + kh * dH
                                if (ih >= 0) and (ih < H):
                                    for kw in T.serial(kW):
                                        iw = ow * sW - pW + kw * dW
                                        if (iw >= 0) and (iw < W):
                                            v = I0[((n * C + c0) * H + ih) * W + iw]
                                            if v > best:
                                                best = v
                                                bi = ih * W + iw
                            O0[j] = best
                            O1[j] = T.cast(bi, "int64")
                    return body
                else:
                    @T.macro
                    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                        j = bx * threads + tid
                        if j < n_out:
                            n, c0, od, oh, ow = decode_flat(j, out_shape)
                            best = T.alloc_var("float32")
                            best = NEG_INF
                            bi = T.alloc_var("int32")
                            bi = 0
                            for kd in T.serial(kD):
                                id_ = od * sD - pD + kd * dD
                                if (id_ >= 0) and (id_ < D):
                                    for kh in T.serial(kH):
                                        ih = oh * sH - pH + kh * dH
                                        if (ih >= 0) and (ih < H):
                                            for kw in T.serial(kW):
                                                iw = ow * sW - pW + kw * dW
                                                if (iw >= 0) and (iw < W):
                                                    v = I0[(((n * C + c0) * D + id_) * H + ih) * W + iw]
                                                    if v > best:
                                                        best = v
                                                        bi = (id_ * H + ih) * W + iw
                            O0[j] = best
                            O1[j] = T.cast(bi, "int64")
                    return body

            return make_flat_plan(
                input_specs=[(prod(in_shape), "float32")],
                out_specs=[(out_shape, torch.float32, "float32"), (out_shape, torch.int64, "int64")],
                macro_factory=factory,
                work=n_out,
                threads=threads,
                input_getters=[lambda inp: inp["self"]],
            )

        return register_flat_op(name=name, config=cfg, make_inputs=make_inputs, reference=reference, build_plan=build_plan)

    # --- backward ---
    n_out = prod(in_shape)
    threads = 128

    def make_inputs(device, c):
        self_t = rand_tensor(in_shape, device, scale=0.9)
        fwd = "max_pool2d_with_indices" if ndim == 2 else "max_pool3d_with_indices"
        _, indices = _aten(
            fwd, None, self_t, list(kernel), list(stride), list(padding), list(dilation), ceil_mode
        )
        return {
            "grad_output": rand_tensor(out_shape, device, scale=0.8),
            "self": self_t,
            "indices": indices,
        }

    def reference(inputs, c):
        op = "max_pool2d_with_indices_backward" if ndim == 2 else "max_pool3d_with_indices_backward"
        return _aten(
            op, None, inputs["grad_output"], inputs["self"], list(kernel), list(stride),
            list(padding), list(dilation), ceil_mode, inputs["indices"],
        )

    def build_plan(c, backend):
        def factory():
            if ndim == 2:
                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        n, c0, h, w = decode_flat(j, in_shape)
                        target = T.cast(h * W + w, "int64")
                        acc = T.alloc_var("float32")
                        acc = 0.0
                        for oh in T.serial(OH):
                            for ow in T.serial(OW):
                                oidx = ((n * C + c0) * OH + oh) * OW + ow
                                if I1[oidx] == target:
                                    acc = acc + I0[oidx]
                        O0[j] = acc
                return body
            else:
                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        n, c0, d, h, w = decode_flat(j, in_shape)
                        target = T.cast((d * H + h) * W + w, "int64")
                        acc = T.alloc_var("float32")
                        acc = 0.0
                        for od in T.serial(OD):
                            for oh in T.serial(OH):
                                for ow in T.serial(OW):
                                    oidx = (((n * C + c0) * OD + od) * OH + oh) * OW + ow
                                    if I1[oidx] == target:
                                        acc = acc + I0[oidx]
                        O0[j] = acc
                return body

        return make_flat_plan(
            input_specs=[(prod(out_shape), "float32"), (prod(out_shape), "int64")],
            out_specs=[(in_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["grad_output"], lambda inp: inp["indices"]],
        )

    return register_flat_op(name=name, config=cfg, make_inputs=make_inputs, reference=reference, build_plan=build_plan)


# ---------------------------------------------------------------------------
# Adaptive max pooling
# ---------------------------------------------------------------------------

def _register_adaptive_max_pool(ndim, name, cfg, backward=False):
    in_shape = tuple(cfg["input_shape"])
    N, C = in_shape[0], in_shape[1]
    spatial = in_shape[-ndim:]
    out_spatial = as_pair(cfg["output_size"]) if ndim == 2 else as_triple(cfg["output_size"])
    out_shape = (N, C) + out_spatial
    if ndim == 2:
        H, W = spatial
        OH, OW = out_spatial
    else:
        D, H, W = spatial
        OD, OH, OW = out_spatial

    if not backward:
        n_out = prod(out_shape)
        threads = 128

        def make_inputs(device, c):
            return {"self": rand_tensor(in_shape, device, scale=0.9)}

        def reference(inputs, c):
            op = "adaptive_max_pool2d" if ndim == 2 else "adaptive_max_pool3d"
            return _aten(op, None, inputs["self"], list(out_spatial))

        if ndim == 2:
            max_h = max(adaptive_end(o, OH, H) - adaptive_start(o, OH, H) for o in range(OH))
            max_w = max(adaptive_end(o, OW, W) - adaptive_start(o, OW, W) for o in range(OW))
        else:
            max_d = max(adaptive_end(o, OD, D) - adaptive_start(o, OD, D) for o in range(OD))
            max_h = max(adaptive_end(o, OH, H) - adaptive_start(o, OH, H) for o in range(OH))
            max_w = max(adaptive_end(o, OW, W) - adaptive_start(o, OW, W) for o in range(OW))

        def build_plan(c, backend):
            def factory():
                if ndim == 2:
                    @T.macro
                    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                        j = bx * threads + tid
                        if j < n_out:
                            n, c0, oh, ow = decode_flat(j, out_shape)
                            hs = adaptive_start(oh, OH, H)
                            he = adaptive_end(oh, OH, H)
                            ws = adaptive_start(ow, OW, W)
                            we = adaptive_end(ow, OW, W)
                            best = T.alloc_var("float32")
                            best = NEG_INF
                            bi = T.alloc_var("int32")
                            bi = 0
                            for kh in T.serial(max_h):
                                if kh < he - hs:
                                    ih = hs + kh
                                    for kw in T.serial(max_w):
                                        if kw < we - ws:
                                            iw = ws + kw
                                            v = I0[((n * C + c0) * H + ih) * W + iw]
                                            if v > best:
                                                best = v
                                                bi = ih * W + iw
                            O0[j] = best
                            O1[j] = T.cast(bi, "int64")
                    return body
                else:
                    @T.macro
                    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                        j = bx * threads + tid
                        if j < n_out:
                            n, c0, od, oh, ow = decode_flat(j, out_shape)
                            ds = adaptive_start(od, OD, D)
                            de = adaptive_end(od, OD, D)
                            hs = adaptive_start(oh, OH, H)
                            he = adaptive_end(oh, OH, H)
                            ws = adaptive_start(ow, OW, W)
                            we = adaptive_end(ow, OW, W)
                            best = T.alloc_var("float32")
                            best = NEG_INF
                            bi = T.alloc_var("int32")
                            bi = 0
                            for kd in T.serial(max_d):
                                if kd < de - ds:
                                    id_ = ds + kd
                                    for kh in T.serial(max_h):
                                        if kh < he - hs:
                                            ih = hs + kh
                                            for kw in T.serial(max_w):
                                                if kw < we - ws:
                                                    iw = ws + kw
                                                    v = I0[(((n * C + c0) * D + id_) * H + ih) * W + iw]
                                                    if v > best:
                                                        best = v
                                                        bi = (id_ * H + ih) * W + iw
                            O0[j] = best
                            O1[j] = T.cast(bi, "int64")
                    return body

            return make_flat_plan(
                input_specs=[(prod(in_shape), "float32")],
                out_specs=[(out_shape, torch.float32, "float32"), (out_shape, torch.int64, "int64")],
                macro_factory=factory,
                work=n_out,
                threads=threads,
                input_getters=[lambda inp: inp["self"]],
            )

        return register_flat_op(name=name, config=cfg, make_inputs=make_inputs, reference=reference, build_plan=build_plan)

    # --- backward ---
    n_out = prod(in_shape)
    threads = 128

    def make_inputs(device, c):
        self_t = rand_tensor(in_shape, device, scale=0.9)
        fwd = "adaptive_max_pool2d" if ndim == 2 else "adaptive_max_pool3d"
        _, indices = _aten(fwd, None, self_t, list(out_spatial))
        return {
            "grad_output": rand_tensor(out_shape, device, scale=0.8),
            "self": self_t,
            "indices": indices,
        }

    def reference(inputs, c):
        op = "adaptive_max_pool2d_backward" if ndim == 2 else "adaptive_max_pool3d_backward"
        return _aten(op, None, inputs["grad_output"], inputs["self"], inputs["indices"])

    if ndim == 2:
        max_oh = max(((h + 1) * OH - 1) // H - (h * OH) // H + 1 for h in range(H))
        max_ow = max(((w + 1) * OW - 1) // W - (w * OW) // W + 1 for w in range(W))
    else:
        max_od = max(((d + 1) * OD - 1) // D - (d * OD) // D + 1 for d in range(D))
        max_oh = max(((h + 1) * OH - 1) // H - (h * OH) // H + 1 for h in range(H))
        max_ow = max(((w + 1) * OW - 1) // W - (w * OW) // W + 1 for w in range(W))

    def build_plan(c, backend):
        def factory():
            if ndim == 2:
                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        n, c0, h, w = decode_flat(j, in_shape)
                        target = T.cast(h * W + w, "int64")
                        acc = T.alloc_var("float32")
                        acc = 0.0
                        oh0 = (h * OH) // H
                        oh1 = ((h + 1) * OH - 1) // H
                        ow0 = (w * OW) // W
                        ow1 = ((w + 1) * OW - 1) // W
                        for kh in T.serial(max_oh):
                            if kh < oh1 - oh0 + 1:
                                oh = oh0 + kh
                                for kw in T.serial(max_ow):
                                    if kw < ow1 - ow0 + 1:
                                        ow = ow0 + kw
                                        oidx = ((n * C + c0) * OH + oh) * OW + ow
                                        if I1[oidx] == target:
                                            acc = acc + I0[oidx]
                        O0[j] = acc
                return body
            else:
                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        n, c0, d, h, w = decode_flat(j, in_shape)
                        target = T.cast((d * H + h) * W + w, "int64")
                        acc = T.alloc_var("float32")
                        acc = 0.0
                        od0 = (d * OD) // D
                        od1 = ((d + 1) * OD - 1) // D
                        oh0 = (h * OH) // H
                        oh1 = ((h + 1) * OH - 1) // H
                        ow0 = (w * OW) // W
                        ow1 = ((w + 1) * OW - 1) // W
                        for kd in T.serial(max_od):
                            if kd < od1 - od0 + 1:
                                od = od0 + kd
                                for kh in T.serial(max_oh):
                                    if kh < oh1 - oh0 + 1:
                                        oh = oh0 + kh
                                        for kw in T.serial(max_ow):
                                            if kw < ow1 - ow0 + 1:
                                                ow = ow0 + kw
                                                oidx = (((n * C + c0) * OD + od) * OH + oh) * OW + ow
                                                if I1[oidx] == target:
                                                    acc = acc + I0[oidx]
                        O0[j] = acc
                return body

        return make_flat_plan(
            input_specs=[(prod(out_shape), "float32"), (prod(out_shape), "int64")],
            out_specs=[(in_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["grad_output"], lambda inp: inp["indices"]],
        )

    return register_flat_op(name=name, config=cfg, make_inputs=make_inputs, reference=reference, build_plan=build_plan)


# ---------------------------------------------------------------------------
# Max unpool
# ---------------------------------------------------------------------------

def _register_max_unpool(ndim, name, cfg):
    self_shape = tuple(cfg["self_shape"])
    out_size_spatial = as_pair(cfg["output_size"]) if ndim == 2 else as_triple(cfg["output_size"])
    out_shape = tuple(cfg["out_shape"])
    stride = as_pair(cfg.get("stride", [1, 1])) if ndim == 2 else as_triple(cfg.get("stride", [1, 1, 1]))
    padding = as_pair(cfg.get("padding", [0, 0])) if ndim == 2 else as_triple(cfg.get("padding", [0, 0, 0]))
    N, C = self_shape[0], self_shape[1]
    if ndim == 2:
        OH, OW = self_shape[2], self_shape[3]
        H, W = out_size_spatial
    else:
        OD, OH, OW = self_shape[2], self_shape[3], self_shape[4]
        D, H, W = out_size_spatial
    n_out = prod(out_shape)
    threads = 128

    def make_inputs(device, c):
        raw_shape = (N, C) + tuple(out_size_spatial)
        raw = rand_tensor(raw_shape, device, scale=0.9)
        fwd = "max_pool2d_with_indices" if ndim == 2 else "max_pool3d_with_indices"
        kernel = [2] * ndim
        if ndim == 2:
            values, indices = _aten(fwd, None, raw, kernel, [2, 2], [0, 0], [1, 1], False)
        else:
            values, indices = _aten(fwd, None, raw, kernel, [2, 2, 2], [0, 0, 0], [1, 1, 1], False)
        return {"self": values, "indices": indices}

    def reference(inputs, c):
        if ndim == 2:
            return _aten("max_unpool2d", None, inputs["self"], inputs["indices"], list(out_size_spatial))
        return _aten(
            "max_unpool3d", None, inputs["self"], inputs["indices"], list(out_size_spatial),
            list(stride), list(padding),
        )

    def build_plan(c, backend):
        def factory():
            if ndim == 2:
                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        n, c0, h, w = decode_flat(j, out_shape)
                        target = T.cast(h * W + w, "int64")
                        val = T.alloc_var("float32")
                        val = 0.0
                        for oh in T.serial(OH):
                            for ow in T.serial(OW):
                                oidx = ((n * C + c0) * OH + oh) * OW + ow
                                if I1[oidx] == target:
                                    val = I0[oidx]
                        O0[j] = val
                return body
            else:
                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        n, c0, d, h, w = decode_flat(j, out_shape)
                        target = T.cast((d * H + h) * W + w, "int64")
                        val = T.alloc_var("float32")
                        val = 0.0
                        for od in T.serial(OD):
                            for oh in T.serial(OH):
                                for ow in T.serial(OW):
                                    oidx = (((n * C + c0) * OD + od) * OH + oh) * OW + ow
                                    if I1[oidx] == target:
                                        val = I0[oidx]
                        O0[j] = val
                return body

        return make_flat_plan(
            input_specs=[(prod(self_shape), "float32"), (prod(self_shape), "int64")],
            out_specs=[(out_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["self"], lambda inp: inp["indices"]],
        )

    return register_flat_op(name=name, config=cfg, make_inputs=make_inputs, reference=reference, build_plan=build_plan)


# ---------------------------------------------------------------------------
# Fractional max pooling (deterministic given random_samples)
# ---------------------------------------------------------------------------

def _frac_start(i, n_out, in_size, k_size, sample):
    last = in_size - k_size
    if n_out <= 1:
        return last
    alpha = float(np.float32(in_size - k_size) / np.float32(n_out - 1))
    base = T.cast(T.trunc(sample * T.cast(alpha, "float32")), "int32")
    cur = T.cast(T.trunc((T.cast(i, "float32") + sample) * T.cast(alpha, "float32")), "int32") - base
    return T.if_then_else(i == n_out - 1, last, cur)


def register_fractional_max_pool2d():
    cfg = {
        "input_shape": [1, 2, 6, 7],
        "kernel": [2, 2],
        "output_size": [3, 4],
        "random_samples_shape": [1, 2, 2],
    }
    in_shape = tuple(cfg["input_shape"])
    N, C, H, W = in_shape
    kH, kW = as_pair(cfg["kernel"])
    OH, OW = as_pair(cfg["output_size"])
    out_shape = (N, C, OH, OW)
    n_out = prod(out_shape)
    threads = 128
    rs_values = [[[0.25, 0.75], [0.5, 0.125]]]

    def make_inputs(device, c):
        return {
            "self": rand_tensor(in_shape, device, scale=0.9),
            "random_samples": torch.tensor(rs_values, dtype=torch.float32, device=device),
        }

    def reference(inputs, c):
        return _aten(
            "fractional_max_pool2d", None, inputs["self"], list(cfg["kernel"]),
            list(cfg["output_size"]), inputs["random_samples"],
        )

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    n, c0, oh, ow = decode_flat(j, out_shape)
                    plane = n * C + c0
                    sw = I1[plane * 2 + 0]
                    sh = I1[plane * 2 + 1]
                    row0 = _frac_start(oh, OH, H, kH, sh)
                    col0 = _frac_start(ow, OW, W, kW, sw)
                    best = T.alloc_var("float32")
                    best = NEG_INF
                    bi = T.alloc_var("int32")
                    bi = 0
                    for kh in T.serial(kH):
                        ih = row0 + kh
                        for kw in T.serial(kW):
                            iw = col0 + kw
                            v = I0[(plane * H + ih) * W + iw]
                            if v > best:
                                best = v
                                bi = ih * W + iw
                    O0[j] = best
                    O1[j] = T.cast(bi, "int64")
            return body

        return make_flat_plan(
            input_specs=[(prod(in_shape), "float32"), (2 * N * C, "float32")],
            out_specs=[(out_shape, torch.float32, "float32"), (out_shape, torch.int64, "int64")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["self"], lambda inp: inp["random_samples"]],
        )

    return register_flat_op(
        name="tachyon_fractional_max_pool2d",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
        notes="random_samples ordering follows ATen: [...,0] -> width, [...,1] -> height",
    )


def register_all():
    avg2d = {
        "input_shape": [1, 2, 5, 6],
        "kernel": [3, 2],
        "stride": [2, 2],
        "padding": [1, 1],
        "dilation": [1, 1],
        "ceil_mode": True,
        "count_include_pad": False,
        "divisor_override": None,
        "out_shape": [1, 2, 3, 4],
    }
    avg2d_bwd = dict(avg2d)
    _register_avg_pool(2, "tachyon_avg_pool2d", avg2d, backward=False)
    _register_avg_pool(2, "tachyon_avg_pool2d_backward", avg2d_bwd, backward=True)

    avg3d = {
        "input_shape": [1, 2, 4, 5, 5],
        "kernel": [2, 2, 2],
        "stride": [2, 2, 2],
        "padding": [0, 1, 1],
        "dilation": [1, 1, 1],
        "ceil_mode": True,
        "count_include_pad": False,
        "divisor_override": None,
        "out_shape": [1, 2, 2, 3, 3],
    }
    avg3d_bwd = dict(avg3d)
    _register_avg_pool(3, "tachyon_avg_pool3d", avg3d, backward=False)
    _register_avg_pool(3, "tachyon_avg_pool3d_backward", avg3d_bwd, backward=True)

    max2d = {
        "input_shape": [1, 2, 5, 6],
        "kernel": [2, 2],
        "stride": [2, 2],
        "padding": [0, 0],
        "dilation": [1, 1],
        "ceil_mode": True,
        "out_shape": [1, 2, 3, 3],
    }
    _register_max_pool(2, "tachyon_max_pool2d_with_indices", max2d, backward=False)
    _register_max_pool(2, "tachyon_max_pool2d_with_indices_backward", max2d, backward=True)

    max3d = {
        "input_shape": [1, 2, 4, 5, 5],
        "kernel": [2, 2, 2],
        "stride": [2, 2, 2],
        "padding": [0, 1, 1],
        "dilation": [1, 1, 1],
        "ceil_mode": True,
        "out_shape": [1, 2, 2, 3, 3],
    }
    _register_max_pool(3, "tachyon_max_pool3d_with_indices", max3d, backward=False)
    _register_max_pool(3, "tachyon_max_pool3d_with_indices_backward", max3d, backward=True)

    adapt2d = {
        "input_shape": [1, 2, 5, 6],
        "output_size": [3, 3],
        "out_shape": [1, 2, 3, 3],
    }
    _register_adaptive_max_pool(2, "tachyon_adaptive_max_pool2d", adapt2d, backward=False)
    _register_adaptive_max_pool(2, "tachyon_adaptive_max_pool2d_backward", adapt2d, backward=True)

    adapt3d = {
        "input_shape": [1, 2, 4, 5, 5],
        "output_size": [2, 3, 3],
        "out_shape": [1, 2, 2, 3, 3],
    }
    _register_adaptive_max_pool(3, "tachyon_adaptive_max_pool3d", adapt3d, backward=False)
    _register_adaptive_max_pool(3, "tachyon_adaptive_max_pool3d_backward", adapt3d, backward=True)

    unpool2d = {
        "self_shape": [1, 2, 2, 3],
        "output_size": [5, 6],
        "out_shape": [1, 2, 5, 6],
    }
    _register_max_unpool(2, "tachyon_max_unpool2d", unpool2d)

    unpool3d = {
        "self_shape": [1, 2, 2, 2, 2],
        "output_size": [4, 4, 4],
        "stride": [2, 2, 2],
        "padding": [0, 0, 0],
        "out_shape": [1, 2, 4, 4, 4],
    }
    _register_max_unpool(3, "tachyon_max_unpool3d", unpool3d)

    register_fractional_max_pool2d()
