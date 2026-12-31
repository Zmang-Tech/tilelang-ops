"""Convolution, im2col/col2im and channel/pixel reordering operators."""

import torch
import tilelang.language as T

from ...common import prod
from ...naming import strip_op_prefix
from ._common import (
    _aten,
    clamp_int,
    decode_flat,
    as_pair,
    make_flat_plan,
    pool_output_size,
    rand_tensor,
    register_flat_op,
)


def _conv_out_hw(input_shape, weight_shape, stride, padding, dilation):
    _, _, H, W = input_shape
    _, _, kH, kW = weight_shape
    sH, sW = as_pair(stride)
    pH, pW = as_pair(padding)
    dH, dW = as_pair(dilation)
    OH = (H + 2 * pH - dH * (kH - 1) - 1) // sH + 1
    OW = (W + 2 * pW - dW * (kW - 1) - 1) // sW + 1
    return OH, OW


def _conv_params(c):
    """Derive all convolution shapes and hyper-parameters from a config dict."""
    input_shape = tuple(int(d) for d in c["input_shape"])
    weight_shape = tuple(int(d) for d in c["weight_shape"])
    bias_shape = tuple(int(d) for d in c["bias_shape"])
    stride = c["stride"]
    padding = c["padding"]
    dilation = c["dilation"]
    groups = int(c["groups"])
    N, Cin, H, W = input_shape
    Cout, Cin_g, kH, kW = weight_shape
    sH, sW = as_pair(stride)
    pH, pW = as_pair(padding)
    dH, dW = as_pair(dilation)
    cpg = Cout // groups
    cin_g = Cin // groups
    if c.get("out_shape") is not None:
        out_shape = tuple(int(d) for d in c["out_shape"])
    else:
        OH, OW = _conv_out_hw(input_shape, weight_shape, stride, padding, dilation)
        out_shape = (N, Cout, OH, OW)
    threads = int(c.get("threads", 128))
    return {
        "input_shape": input_shape,
        "weight_shape": weight_shape,
        "bias_shape": bias_shape,
        "stride": stride,
        "padding": padding,
        "dilation": dilation,
        "groups": groups,
        "out_shape": out_shape,
        "N": N, "Cin": Cin, "H": H, "W": W,
        "Cout": Cout, "kH": kH, "kW": kW,
        "sH": sH, "sW": sW, "pH": pH, "pW": pW, "dH": dH, "dW": dW,
        "cpg": cpg, "cin_g": cin_g,
        "n_out": prod(out_shape),
        "threads": threads,
    }


def _register_conv_like(name, cfg):
    base_name = strip_op_prefix(name)

    def make_inputs(device, c):
        p = _conv_params(c)
        return {
            "input": rand_tensor(p["input_shape"], device, scale=0.7),
            "weight": rand_tensor(p["weight_shape"], device, scale=0.5),
            "bias": rand_tensor(p["bias_shape"], device, scale=0.5),
        }

    def reference(inputs, c):
        p = _conv_params(c)
        if base_name == "conv2d":
            return _aten(
                "conv2d", None, inputs["input"], inputs["weight"], inputs["bias"],
                list(p["stride"]), list(p["padding"]), list(p["dilation"]), p["groups"],
            )
        return _aten(
            "convolution", None, inputs["input"], inputs["weight"], inputs["bias"],
            list(p["stride"]), list(p["padding"]), list(p["dilation"]),
            bool(c.get("transposed", False)), list(c.get("output_padding", [0, 0])), p["groups"],
        )

    def build_plan(c, backend):
        p = _conv_params(c)
        input_shape = p["input_shape"]
        weight_shape = p["weight_shape"]
        bias_shape = p["bias_shape"]
        out_shape = p["out_shape"]
        N, Cin, H, W = p["N"], p["Cin"], p["H"], p["W"]
        Cout, kH, kW = p["Cout"], p["kH"], p["kW"]
        sH, sW = p["sH"], p["sW"]
        pH, pW = p["pH"], p["pW"]
        dH, dW = p["dH"], p["dW"]
        cpg, cin_g = p["cpg"], p["cin_g"]
        n_out, threads = p["n_out"], p["threads"]

        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    n, co, oh, ow = decode_flat(j, out_shape)
                    g = co // cpg
                    acc = T.alloc_var("float32")
                    acc = I2[co]
                    for ci in T.serial(cin_g):
                        for kh in T.serial(kH):
                            ih = oh * sH - pH + kh * dH
                            if (ih >= 0) and (ih < H):
                                for kw in T.serial(kW):
                                    iw = ow * sW - pW + kw * dW
                                    if (iw >= 0) and (iw < W):
                                        acc = acc + I0[(((n * Cin + g * cin_g + ci) * H + ih) * W + iw)] * I1[(((co * cin_g + ci) * kH + kh) * kW + kw)]
                    O0[j] = acc
            return body

        return make_flat_plan(
            input_specs=[(prod(input_shape), "float32"), (prod(weight_shape), "float32"), (prod(bias_shape), "float32")],
            out_specs=[(out_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["input"], lambda inp: inp["weight"], lambda inp: inp["bias"]],
        )

    config = dict(cfg)
    case = register_flat_op(
        name=name,
        config=config,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
        notes="2D convolution (dense, stride/padding/dilation/groups supported; bias required)",
    )
    if base_name in ("conv2d", "convolution"):
        from ...common import normalize_backend
        from .tuned_conv import build_tuned_conv_prim, run_tuned_conv

        base_impl = case.impl
        base_build = case.build_kernels

        def build_kernels(cfg, backend):
            if normalize_backend(backend) == "cuda":
                prim = build_tuned_conv_prim(cfg, _conv_params(cfg))
                if prim is not None:
                    return [prim]
            return base_build(cfg, backend)

        def impl(inputs, cfg, backend):
            if normalize_backend(backend) == "cuda":
                res = run_tuned_conv(inputs, cfg, _conv_params(cfg))
                if res is not None:
                    return res
            return base_impl(inputs, cfg, backend)

        case.build_kernels = build_kernels
        case.impl = impl
    return case


CONV2D_CFG = {
    "input_shape": [2, 3, 5, 5],
    "weight_shape": [4, 3, 3, 2],
    "bias_shape": [4],
    "stride": [1, 2],
    "padding": [1, 1],
    "dilation": [1, 1],
    "groups": 1,
    "out_shape": [2, 4, 5, 3],
}

CONVOLUTION_CFG = {
    "input_shape": [1, 2, 6, 6],
    "weight_shape": [3, 2, 2, 2],
    "bias_shape": [3],
    "stride": [1, 1],
    "padding": [1, 1],
    "dilation": [2, 2],
    "groups": 1,
    "transposed": False,
    "output_padding": [0, 0],
    "out_shape": [1, 3, 6, 6],
}


def register_conv2d():
    _register_conv_like("tachyon_conv2d", CONV2D_CFG)


def register_convolution():
    _register_conv_like("tachyon_convolution", CONVOLUTION_CFG)


def register_convolution_backward():
    cfg = {
        "input_shape": [1, 2, 4, 4],
        "weight_shape": [3, 2, 2, 2],
        "bias_shape": [3],
        "grad_output_shape": [1, 3, 5, 5],
        "stride": [1, 1],
        "padding": [1, 1],
        "dilation": [1, 1],
        "groups": 1,
        "transposed": False,
        "output_padding": [0, 0],
        "output_mask": [True, True, True],
    }
    input_shape = tuple(cfg["input_shape"])
    weight_shape = tuple(cfg["weight_shape"])
    bias_shape = tuple(cfg["bias_shape"])
    grad_output_shape = tuple(cfg["grad_output_shape"])
    N, Cin, H, W = input_shape
    Cout, Cin_g, kH, kW = weight_shape
    OH, OW = grad_output_shape[2], grad_output_shape[3]
    stride = cfg["stride"]
    padding = cfg["padding"]
    dilation = cfg["dilation"]
    groups = int(cfg["groups"])
    sH, sW = as_pair(stride)
    pH, pW = as_pair(padding)
    dH, dW = as_pair(dilation)
    cpg = Cout // groups
    cin_g = Cin // groups
    n_gi = prod(input_shape)
    n_gw = prod(weight_shape)
    n_gb = prod(bias_shape)
    n_out = len(input_shape)
    work = max(n_gi, n_gw, n_gb)
    threads = 128

    def make_inputs(device, c):
        return {
            "grad_output": rand_tensor(grad_output_shape, device, scale=0.7),
            "input": rand_tensor(input_shape, device, scale=0.7),
            "weight": rand_tensor(weight_shape, device, scale=0.5),
            "bias_sizes": [int(v) for v in bias_shape],
        }

    def reference(inputs, c):
        return _aten(
            "convolution_backward", None,
            inputs["grad_output"], inputs["input"], inputs["weight"],
            inputs["bias_sizes"], list(stride), list(padding), list(dilation),
            False, [0, 0], groups, list(cfg["output_mask"]),
        )

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_gi:
                    n, ci, h, w = decode_flat(j, input_shape)
                    acc = T.alloc_var("float32")
                    acc = 0.0
                    for co in T.serial(Cout):
                        for kh in T.serial(kH):
                            hn = h + pH - kh * dH
                            if hn >= 0:
                                if hn % sH == 0:
                                    oh = hn // sH
                                    if oh < OH:
                                        for kw in T.serial(kW):
                                            wn = w + pW - kw * dW
                                            if wn >= 0:
                                                if wn % sW == 0:
                                                    ow = wn // sW
                                                    if ow < OW:
                                                        acc = acc + I0[((n * Cout + co) * OH + oh) * OW + ow] * I2[((co * cin_g + ci) * kH + kh) * kW + kw]
                    O0[j] = acc
                if j < n_gw:
                    co, ci, kh, kw = decode_flat(j, weight_shape)
                    g = co // cpg
                    acc2 = T.alloc_var("float32")
                    acc2 = 0.0
                    for n in T.serial(N):
                        for oh in T.serial(OH):
                            ih = oh * sH - pH + kh * dH
                            if (ih >= 0) and (ih < H):
                                for ow in T.serial(OW):
                                    iw = ow * sW - pW + kw * dW
                                    if (iw >= 0) and (iw < W):
                                        acc2 = acc2 + I0[((n * Cout + co) * OH + oh) * OW + ow] * I1[((n * Cin + g * cin_g + ci) * H + ih) * W + iw]
                    O1[j] = acc2
                if j < n_gb:
                    acc3 = T.alloc_var("float32")
                    acc3 = 0.0
                    for n in T.serial(N):
                        for oh in T.serial(OH):
                            for ow in T.serial(OW):
                                acc3 = acc3 + I0[((n * Cout + j) * OH + oh) * OW + ow]
                    O2[j] = acc3
            return body

        return make_flat_plan(
            input_specs=[
                (prod(grad_output_shape), "float32"),
                (prod(input_shape), "float32"),
                (prod(weight_shape), "float32"),
            ],
            out_specs=[
                (input_shape, torch.float32, "float32"),
                (weight_shape, torch.float32, "float32"),
                (bias_shape, torch.float32, "float32"),
            ],
            macro_factory=factory,
            work=work,
            threads=threads,
            input_getters=[lambda inp: inp["grad_output"], lambda inp: inp["input"], lambda inp: inp["weight"]],
        )

    return register_flat_op(
        name="tachyon_convolution_backward",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
        notes="Dense 2D convolution backward -> (grad_input, grad_weight, grad_bias), output_mask all true",
    )


def register_im2col():
    cfg = {
        "input_shape": [1, 2, 5, 6],
        "kernel": [2, 2],
        "dilation": [1, 1],
        "padding": [1, 1],
        "stride": [2, 2],
    }
    N, C, H, W = cfg["input_shape"]
    kH, kW = as_pair(cfg["kernel"])
    dH, dW = as_pair(cfg["dilation"])
    pH, pW = as_pair(cfg["padding"])
    sH, sW = as_pair(cfg["stride"])
    OH = pool_output_size(H, kH, pH, sH, dH, False)
    OW = pool_output_size(W, kW, pW, sW, dW, False)
    out_shape = (N, C * kH * kW, OH * OW)
    n_out = prod(out_shape)
    threads = 128

    def make_inputs(device, c):
        return {"self": rand_tensor(cfg["input_shape"], device, scale=0.8)}

    def reference(inputs, c):
        return _aten(
            "im2col", None, inputs["self"], list(cfg["kernel"]), list(cfg["dilation"]),
            list(cfg["padding"]), list(cfg["stride"]),
        )

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    n, col, l = decode_flat(j, out_shape)
                    cidx = col // (kH * kW)
                    rem = col % (kH * kW)
                    kh = rem // kW
                    kw = rem % kW
                    oh = l // OW
                    ow = l % OW
                    ih = oh * sH - pH + kh * dH
                    iw = ow * sW - pW + kw * dW
                    ihc = clamp_int(ih, 0, H - 1)
                    iwc = clamp_int(iw, 0, W - 1)
                    idx = ((n * C + cidx) * H + ihc) * W + iwc
                    O0[j] = T.if_then_else((ih >= 0) and (ih < H) and (iw >= 0) and (iw < W), I0[idx], 0.0)
            return body

        return make_flat_plan(
            input_specs=[(prod(cfg["input_shape"]), "float32")],
            out_specs=[(out_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["self"]],
        )

    return register_flat_op(
        name="tachyon_im2col",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
        notes="im2col output layout (N, C*kH*kW, OH*OW) with zero padding",
    )


def register_col2im():
    cfg = {
        "cols_shape": [1, 8, 12],
        "spatial_size": [5, 6],
        "kernel": [2, 2],
        "dilation": [1, 1],
        "padding": [1, 1],
        "stride": [2, 2],
    }
    N, Ck, L = cfg["cols_shape"]
    H, W = cfg["spatial_size"]
    kH, kW = as_pair(cfg["kernel"])
    dH, dW = as_pair(cfg["dilation"])
    pH, pW = as_pair(cfg["padding"])
    sH, sW = as_pair(cfg["stride"])
    C = Ck // (kH * kW)
    OH = pool_output_size(H, kH, pH, sH, dH, False)
    OW = pool_output_size(W, kW, pW, sW, dW, False)
    out_shape = (N, C, H, W)
    n_out = prod(out_shape)
    threads = 128

    def make_inputs(device, c):
        return {"self": rand_tensor(cfg["cols_shape"], device, scale=0.8)}

    def reference(inputs, c):
        return _aten(
            "col2im", None, inputs["self"], [H, W], list(cfg["kernel"]), list(cfg["dilation"]),
            list(cfg["padding"]), list(cfg["stride"]),
        )

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    n, cidx, h, w = decode_flat(j, out_shape)
                    acc = T.alloc_var("float32")
                    acc = 0.0
                    for kh in T.serial(kH):
                        hn = h + pH - kh * dH
                        if hn >= 0:
                            if hn % sH == 0:
                                oh = hn // sH
                                if oh < OH:
                                    for kw in T.serial(kW):
                                        wn = w + pW - kw * dW
                                        if wn >= 0:
                                            if wn % sW == 0:
                                                ow = wn // sW
                                                if ow < OW:
                                                    acc = acc + I0[((n * Ck + cidx * kH * kW + kh * kW + kw) * L) + (oh * OW + ow)]
                    O0[j] = acc
            return body

        return make_flat_plan(
            input_specs=[(prod(cfg["cols_shape"]), "float32")],
            out_specs=[(out_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["self"]],
        )

    return register_flat_op(
        name="tachyon_col2im",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
        notes="col2im adjoint of im2col (scatter-add over sliding windows)",
    )


def register_channel_shuffle():
    cfg = {"input_shape": [2, 6, 3, 4], "groups": 3}
    in_shape = tuple(cfg["input_shape"])
    N, C, H, W = in_shape
    G = int(cfg["groups"])
    Cg = C // G
    out_shape = in_shape
    n_out = prod(out_shape)
    threads = 128

    def make_inputs(device, c):
        return {"self": rand_tensor(in_shape, device)}

    def reference(inputs, c):
        return _aten("channel_shuffle", None, inputs["self"], G)

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    n, co, h, w = decode_flat(j, out_shape)
                    a = co % G
                    b = co // G
                    ci = a * Cg + b
                    O0[j] = I0[((n * C + ci) * H + h) * W + w]
            return body

        return make_flat_plan(
            input_specs=[(prod(in_shape), "float32")],
            out_specs=[(out_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["self"]],
        )

    return register_flat_op(
        name="tachyon_channel_shuffle",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
    )


def register_pixel_shuffle():
    cfg = {"input_shape": [1, 8, 3, 4], "upscale_factor": 2}
    in_shape = tuple(cfg["input_shape"])
    r = int(cfg["upscale_factor"])
    N, Cin, H, W = in_shape
    C = Cin // (r * r)
    out_shape = (N, C, H * r, W * r)
    n_out = prod(out_shape)
    threads = 128

    def make_inputs(device, c):
        return {"self": rand_tensor(in_shape, device)}

    def reference(inputs, c):
        return _aten("pixel_shuffle", None, inputs["self"], r)

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    n, co, oh, ow = decode_flat(j, out_shape)
                    h = oh // r
                    i = oh % r
                    w = ow // r
                    j2 = ow % r
                    ci = co * r * r + i * r + j2
                    O0[j] = I0[((n * Cin + ci) * H + h) * W + w]
            return body

        return make_flat_plan(
            input_specs=[(prod(in_shape), "float32")],
            out_specs=[(out_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["self"]],
        )

    return register_flat_op(
        name="tachyon_pixel_shuffle",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
    )


def register_pixel_unshuffle():
    cfg = {"input_shape": [1, 2, 6, 8], "downscale_factor": 2}
    in_shape = tuple(cfg["input_shape"])
    r = int(cfg["downscale_factor"])
    N, C, Hr, Wr = in_shape
    H = Hr // r
    W = Wr // r
    Cin = C * r * r
    out_shape = (N, Cin, H, W)
    n_out = prod(out_shape)
    threads = 128

    def make_inputs(device, c):
        return {"self": rand_tensor(in_shape, device)}

    def reference(inputs, c):
        return _aten("pixel_unshuffle", None, inputs["self"], r)

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    n, co, h, w = decode_flat(j, out_shape)
                    cidx = co // (r * r)
                    rem = co % (r * r)
                    i = rem // r
                    j2 = rem % r
                    O0[j] = I0[((n * C + cidx) * Hr + (h * r + i)) * Wr + (w * r + j2)]
            return body

        return make_flat_plan(
            input_specs=[(prod(in_shape), "float32")],
            out_specs=[(out_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["self"]],
        )

    return register_flat_op(
        name="tachyon_pixel_unshuffle",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
    )


def register_all():
    register_conv2d()
    register_convolution()
    register_convolution_backward()
    register_im2col()
    register_col2im()
    register_channel_shuffle()
    register_pixel_shuffle()
    register_pixel_unshuffle()
