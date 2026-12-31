"""Upsampling operators: linear, bilinear, bicubic, trilinear and nearest variants."""

import numpy as np
import torch
import tilelang.language as T

from ...common import prod
from ...naming import strip_op_prefix
from ._common import (
    _aten,
    clamp_int,
    decode_flat,
    make_flat_plan,
    rand_tensor,
    register_flat_op,
)


def _f32_div(a, b):
    return float(np.float32(a) / np.float32(b))


def _linear_coords(dst, in_size, out_size, align_corners):
    """ATen compute_source_index_and_lambda semantics (2-tap linear interpolation)."""
    if int(out_size) == int(in_size):
        return dst, dst, 1.0, 0.0
    df = T.cast(dst, "float32")
    if align_corners:
        if out_size > 1:
            scale = _f32_div(in_size - 1, out_size - 1)
            src = T.cast(scale, "float32") * df
        else:
            src = T.cast(0.0, "float32") * df
    else:
        scale = _f32_div(in_size, out_size)
        src = T.max(T.cast(scale, "float32") * (df + 0.5) - 0.5, T.cast(0.0, "float32"))
    i0f = T.min(T.floor(src), T.cast(in_size - 1, "float32"))
    i0 = T.cast(i0f, "int32")
    lam1 = T.min(T.max(src - i0f, T.cast(0.0, "float32")), T.cast(1.0, "float32"))
    i1 = T.min(i0 + 1, in_size - 1)
    lam0 = T.cast(1.0, "float32") - lam1
    return i0, i1, lam0, lam1


def _nearest_index(dst, in_size, out_size):
    scale = _f32_div(in_size, out_size)
    df = T.cast(dst, "float32")
    val = T.cast(T.floor(df * T.cast(scale, "float32")), "int32")
    return T.min(val, in_size - 1)


def _cubic_coeffs(t):
    A = -0.75
    one = T.cast(1.0, "float32")
    x1 = t
    x0 = x1 + one
    c0 = ((T.cast(A, "float32") * x0 - T.cast(5.0 * A, "float32")) * x0 + T.cast(8.0 * A, "float32")) * x0 - T.cast(4.0 * A, "float32")
    c1 = ((T.cast(A + 2.0, "float32") * x1 - T.cast(A + 3.0, "float32")) * x1) * x1 + one
    x2 = one - t
    c2 = ((T.cast(A + 2.0, "float32") * x2 - T.cast(A + 3.0, "float32")) * x2) * x2 + one
    x3 = x2 + one
    c3 = ((T.cast(A, "float32") * x3 - T.cast(5.0 * A, "float32")) * x3 + T.cast(8.0 * A, "float32")) * x3 - T.cast(4.0 * A, "float32")
    return [c0, c1, c2, c3]


def _cubic_src(dst, in_size, out_size, align_corners):
    df = T.cast(dst, "float32")
    if align_corners:
        if out_size > 1:
            scale = _f32_div(in_size - 1, out_size - 1)
            return T.cast(scale, "float32") * df
        return T.cast(0.0, "float32") * df
    scale = _f32_div(in_size, out_size)
    return T.cast(scale, "float32") * (df + 0.5) - 0.5


def _register_linear_upsample(name, cfg):
    base_name = strip_op_prefix(name)
    in_shape = tuple(cfg["input_shape"])
    N, C = in_shape[0], in_shape[1]
    out_spatial = tuple(int(v) for v in cfg["output_size"])
    out_shape = (N, C) + out_spatial
    align = bool(cfg["align_corners"])
    n_out = prod(out_shape)
    threads = 128

    def make_inputs(device, c):
        return {"self": rand_tensor(in_shape, device, scale=0.8)}

    def reference(inputs, c):
        if base_name == "upsample_linear1d":
            return _aten("upsample_linear1d", None, inputs["self"], list(out_spatial), align, None)
        if base_name == "upsample_bilinear2d":
            return _aten("upsample_bilinear2d", None, inputs["self"], list(out_spatial), align, None, None)
        if base_name == "upsample_bicubic2d":
            return _aten("upsample_bicubic2d", None, inputs["self"], list(out_spatial), align, None, None)
        return _aten("upsample_trilinear3d", None, inputs["self"], list(out_spatial), align, None, None, None)

    def build_plan(c, backend):
        def factory():
            if base_name == "upsample_linear1d":
                W = in_shape[2]
                OW = out_spatial[0]

                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        n, c0, ow = decode_flat(j, out_shape)
                        i0, i1, l0, l1 = _linear_coords(ow, W, OW, align)
                        base = (n * C + c0) * W
                        O0[j] = l0 * I0[base + i0] + l1 * I0[base + i1]
                return body
            if base_name == "upsample_bilinear2d":
                H, W = in_shape[2], in_shape[3]
                OH, OW = out_spatial

                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        n, c0, oh, ow = decode_flat(j, out_shape)
                        h0, h1, hl0, hl1 = _linear_coords(oh, H, OH, align)
                        w0, w1, wl0, wl1 = _linear_coords(ow, W, OW, align)
                        base = (n * C + c0) * H * W
                        v00 = I0[base + h0 * W + w0]
                        v01 = I0[base + h0 * W + w1]
                        v10 = I0[base + h1 * W + w0]
                        v11 = I0[base + h1 * W + w1]
                        O0[j] = hl0 * (wl0 * v00 + wl1 * v01) + hl1 * (wl0 * v10 + wl1 * v11)
                return body
            if base_name == "upsample_bicubic2d":
                H, W = in_shape[2], in_shape[3]
                OH, OW = out_spatial

                def bicubic_expr(buf, base, bh, bw, ch, cw):
                    acc = None
                    for dh in range(4):
                        ih = clamp_int(bh + dh - 1, 0, H - 1)
                        for dw in range(4):
                            iw = clamp_int(bw + dw - 1, 0, W - 1)
                            term = buf[base + ih * W + iw] * ch[dh] * cw[dw]
                            acc = term if acc is None else acc + term
                    return acc

                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        n, c0, oh, ow = decode_flat(j, out_shape)
                        srch = _cubic_src(oh, H, OH, align)
                        srcw = _cubic_src(ow, W, OW, align)
                        bh = T.cast(T.floor(srch), "int32")
                        bw = T.cast(T.floor(srcw), "int32")
                        th = srch - T.cast(bh, "float32")
                        tw = srcw - T.cast(bw, "float32")
                        ch = _cubic_coeffs(th)
                        cw = _cubic_coeffs(tw)
                        base = (n * C + c0) * H * W
                        O0[j] = bicubic_expr(I0, base, bh, bw, ch, cw)
                return body
            # trilinear
            D, H, W = in_shape[2], in_shape[3], in_shape[4]
            OD, OH, OW = out_spatial

            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    n, c0, od, oh, ow = decode_flat(j, out_shape)
                    d0, d1, dl0, dl1 = _linear_coords(od, D, OD, align)
                    h0, h1, hl0, hl1 = _linear_coords(oh, H, OH, align)
                    w0, w1, wl0, wl1 = _linear_coords(ow, W, OW, align)
                    base = (n * C + c0) * D * H * W
                    v000 = I0[base + (d0 * H + h0) * W + w0]
                    v001 = I0[base + (d0 * H + h0) * W + w1]
                    v010 = I0[base + (d0 * H + h1) * W + w0]
                    v011 = I0[base + (d0 * H + h1) * W + w1]
                    v100 = I0[base + (d1 * H + h0) * W + w0]
                    v101 = I0[base + (d1 * H + h0) * W + w1]
                    v110 = I0[base + (d1 * H + h1) * W + w0]
                    v111 = I0[base + (d1 * H + h1) * W + w1]
                    c00 = wl0 * v000 + wl1 * v001
                    c01 = wl0 * v010 + wl1 * v011
                    c10 = wl0 * v100 + wl1 * v101
                    c11 = wl0 * v110 + wl1 * v111
                    c0v = hl0 * c00 + hl1 * c01
                    c1v = hl0 * c10 + hl1 * c11
                    O0[j] = dl0 * c0v + dl1 * c1v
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


def _register_nearest_upsample(name, cfg):
    in_shape = tuple(cfg["input_shape"])
    N, C = in_shape[0], in_shape[1]
    out_spatial = tuple(int(v) for v in cfg["output_size"])
    out_shape = (N, C) + out_spatial
    ndim = len(out_spatial)
    in_spatial = in_shape[2:]
    n_out = prod(out_shape)
    threads = 128

    def make_inputs(device, c):
        return {"self": rand_tensor(in_shape, device, scale=0.8)}

    def reference(inputs, c):
        if ndim == 1:
            return _aten("upsample_nearest1d", None, inputs["self"], list(out_spatial), None)
        if ndim == 2:
            return _aten("upsample_nearest2d", None, inputs["self"], list(out_spatial), None, None)
        return _aten("upsample_nearest3d", None, inputs["self"], list(out_spatial), None, None, None)

    def build_plan(c, backend):
        def factory():
            if ndim == 1:
                W = in_spatial[0]
                OW = out_spatial[0]

                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        n, c0, ow = decode_flat(j, out_shape)
                        iw = _nearest_index(ow, W, OW)
                        O0[j] = I0[(n * C + c0) * W + iw]
                return body
            if ndim == 2:
                H, W = in_spatial[0], in_spatial[1]
                OH, OW = out_spatial

                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        n, c0, oh, ow = decode_flat(j, out_shape)
                        ih = _nearest_index(oh, H, OH)
                        iw = _nearest_index(ow, W, OW)
                        O0[j] = I0[((n * C + c0) * H + ih) * W + iw]
                return body
            D, H, W = in_spatial[0], in_spatial[1], in_spatial[2]
            OD, OH, OW = out_spatial

            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    n, c0, od, oh, ow = decode_flat(j, out_shape)
                    id_ = _nearest_index(od, D, OD)
                    ih = _nearest_index(oh, H, OH)
                    iw = _nearest_index(ow, W, OW)
                    O0[j] = I0[(((n * C + c0) * D + id_) * H + ih) * W + iw]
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


def register_all():
    _register_linear_upsample(
        "tachyon_upsample_linear1d",
        {"input_shape": [1, 2, 4], "output_size": [7], "align_corners": True},
    )
    _register_linear_upsample(
        "tachyon_upsample_bilinear2d",
        {"input_shape": [1, 2, 4, 5], "output_size": [7, 9], "align_corners": False},
    )
    _register_linear_upsample(
        "tachyon_upsample_bicubic2d",
        {"input_shape": [1, 2, 4, 5], "output_size": [7, 9], "align_corners": False},
    )
    _register_linear_upsample(
        "tachyon_upsample_trilinear3d",
        {"input_shape": [1, 2, 3, 4, 4], "output_size": [5, 6, 7], "align_corners": True},
    )
    _register_nearest_upsample(
        "tachyon_upsample_nearest1d",
        {"input_shape": [1, 2, 5], "output_size": [7]},
    )
    _register_nearest_upsample(
        "tachyon_upsample_nearest2d",
        {"input_shape": [1, 2, 4, 5], "output_size": [7, 9]},
    )
    _register_nearest_upsample(
        "tachyon_upsample_nearest3d",
        {"input_shape": [1, 2, 3, 4, 4], "output_size": [5, 6, 7]},
    )

    # nearest 2d backward
    cfg = {"input_size": [1, 2, 4, 5], "output_size": [7, 9]}
    N, C, H, W = cfg["input_size"]
    OH, OW = cfg["output_size"]
    go_shape = (N, C, OH, OW)
    out_shape = (N, C, H, W)
    n_out = prod(out_shape)
    threads = 32

    def make_inputs(device, c):
        return {"grad_output": rand_tensor(go_shape, device, scale=0.8)}

    def reference(inputs, c):
        return _aten(
            "upsample_nearest2d_backward", None, inputs["grad_output"],
            list(cfg["output_size"]), list(cfg["input_size"]), None, None,
        )

    def _reverse_ranges(in_size, out_size):
        """Preimage ranges of the ATen nearest source index, matching float32 scale."""
        scale = np.float32(np.float32(in_size) / np.float32(out_size))
        buckets = [[] for _ in range(in_size)]
        for o in range(out_size):
            idx = int(np.floor(np.float32(o) * scale))
            buckets[min(idx, in_size - 1)].append(o)
        starts = [b[0] if b else 0 for b in buckets]
        counts = [len(b) for b in buckets]
        return starts, counts

    oh_starts, oh_counts = _reverse_ranges(H, OH)
    ow_starts, ow_counts = _reverse_ranges(W, OW)
    max_oh = max(oh_counts) if oh_counts else 0
    max_ow = max(ow_counts) if ow_counts else 0
    use_inverse = max_oh * max_ow <= 64

    def _select_expr(coord, values):
        expr = values[-1]
        for idx in range(len(values) - 2, -1, -1):
            expr = T.if_then_else(coord == idx, values[idx], expr)
        return expr

    def build_plan(c, backend):
        def factory():
            if not use_inverse:
                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        n, c0, h, w = decode_flat(j, out_shape)
                        acc = T.alloc_var("float32")
                        acc = 0.0
                        for oh in T.serial(OH):
                            ih = _nearest_index(oh, H, OH)
                            if ih == h:
                                for ow in T.serial(OW):
                                    iw = _nearest_index(ow, W, OW)
                                    if iw == w:
                                        acc = acc + I0[((n * C + c0) * OH + oh) * OW + ow]
                        O0[j] = acc
                return body

            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    n, c0, h, w = decode_flat(j, out_shape)
                    acc = T.alloc_var("float32")
                    acc = 0.0
                    oh0 = _select_expr(h, oh_starts)
                    oh_n = _select_expr(h, oh_counts)
                    ow0 = _select_expr(w, ow_starts)
                    ow_n = _select_expr(w, ow_counts)
                    for kh in T.serial(max_oh):
                        if kh < oh_n:
                            oh = oh0 + kh
                            for kw in T.serial(max_ow):
                                if kw < ow_n:
                                    ow = ow0 + kw
                                    acc = acc + I0[((n * C + c0) * OH + oh) * OW + ow]
                    O0[j] = acc
            return body

        return make_flat_plan(
            input_specs=[(prod(go_shape), "float32")],
            out_specs=[(out_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["grad_output"]],
        )

    register_flat_op(
        name="tachyon_upsample_nearest2d_backward",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
    )
