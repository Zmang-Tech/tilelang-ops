"""Padding operators: constant_pad_nd, pad_sequence, reflection/replication pads and their backwards."""

import torch
import tilelang.language as T

from ...common import prod
from ._common import (
    _aten,
    clamp_int,
    decode_flat,
    flat_index,
    make_flat_plan,
    rand_tensor,
    register_flat_op,
    spatial_pads,
)


def _pad_out_shape(input_shape, pad):
    ndim = len(input_shape)
    out = list(int(s) for s in input_shape)
    for pair in range(len(pad) // 2):
        axis = ndim - 1 - pair
        out[axis] += int(pad[2 * pair]) + int(pad[2 * pair + 1])
    return tuple(out)


def _map_spatial(coords, spatial, pads, kind):
    mapped = []
    for c, s, (pl, pr) in zip(coords, spatial, pads):
        x = c - pl
        if kind == "reflection":
            x1 = T.if_then_else(x < 0, -x, x)
            x2 = T.if_then_else(x1 >= s, 2 * (s - 1) - x1, x1)
            mapped.append(x2)
        else:
            mapped.append(T.max(0, T.min(x, s - 1)))
    return mapped


def _register_spatial_pad(ndim, name, cfg, kind, backward=False):
    input_shape = tuple(cfg["input_shape"])
    spatial = input_shape[2:]
    pad = [int(p) for p in cfg["padding"]]
    pads = spatial_pads(pad, ndim)
    out_spatial = tuple(spatial[i] + pads[i][0] + pads[i][1] for i in range(ndim))
    outer = prod(input_shape[:2])
    in_flat_shape = (outer,) + spatial
    out_flat_shape = (outer,) + out_spatial
    S_in = prod(spatial)
    S_out = prod(out_spatial)
    out_shape = tuple(input_shape[:2]) + out_spatial
    n_out = prod(input_shape) if backward else prod(out_shape)
    threads = 128

    def map_coords(coords):
        return _map_spatial(coords, spatial, pads, kind)

    if not backward:
        def make_inputs(device, c):
            return {"self": rand_tensor(input_shape, device, scale=0.8)}

        def reference(inputs, c):
            return _aten(kind + "_pad" + str(ndim) + "d", None, inputs["self"], list(pad))

        def build_plan(c, backend):
            def factory():
                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        coords = decode_flat(j, out_flat_shape)
                        nc = coords[0]
                        mapped = map_coords(coords[1:])
                        O0[j] = I0[nc * S_in + flat_index(mapped, spatial)]
                return body

            return make_flat_plan(
                input_specs=[(prod(input_shape), "float32")],
                out_specs=[(out_shape, torch.float32, "float32")],
                macro_factory=factory,
                work=n_out,
                threads=threads,
                input_getters=[lambda inp: inp["self"]],
            )

        return register_flat_op(name=name, config=cfg, make_inputs=make_inputs, reference=reference, build_plan=build_plan)

    # backward
    def make_inputs(device, c):
        return {
            "grad_output": rand_tensor(out_shape, device, scale=0.8),
            "self": rand_tensor(input_shape, device, scale=0.8),
        }

    def reference(inputs, c):
        return _aten(kind + "_pad" + str(ndim) + "d_backward", None, inputs["grad_output"], inputs["self"], list(pad))

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    nc = j // S_in
                    sp = j % S_in
                    acc = T.alloc_var("float32")
                    acc = 0.0
                    for k in T.serial(S_out):
                        out_coords = decode_flat(k, out_spatial)
                        mapped = map_coords(out_coords)
                        if flat_index(mapped, spatial) == sp:
                            acc = acc + I0[nc * S_out + k]
                    O0[j] = acc
            return body

        return make_flat_plan(
            input_specs=[(prod(out_shape), "float32")],
            out_specs=[(input_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["grad_output"]],
        )

    return register_flat_op(name=name, config=cfg, make_inputs=make_inputs, reference=reference, build_plan=build_plan)


def register_constant_pad_nd():
    cfg = {"input_shape": [1, 2, 3, 4], "pad": [1, 2, 1, 2], "value": 0.5}
    input_shape = tuple(cfg["input_shape"])
    ndim = len(input_shape)
    pad = [int(p) for p in cfg["pad"]]
    out_shape = _pad_out_shape(input_shape, pad)
    pads_per_axis = [(0, 0)] * ndim
    for pair in range(len(pad) // 2):
        axis = ndim - 1 - pair
        pads_per_axis[axis] = (pad[2 * pair], pad[2 * pair + 1])
    fill = float(cfg["value"])
    n_out = prod(out_shape)
    threads = 128

    def pad_expr(buf, coords):
        in_coords = [coords[d] - pads_per_axis[d][0] for d in range(ndim)]
        safe_coords = [clamp_int(in_coords[d], 0, input_shape[d] - 1) for d in range(ndim)]
        expr = buf[flat_index(safe_coords, input_shape)]
        for d in range(ndim - 1, -1, -1):
            c = in_coords[d]
            expr = T.if_then_else(c >= 0, T.if_then_else(c < input_shape[d], expr, fill), fill)
        return expr

    def make_inputs(device, c):
        return {"self": rand_tensor(input_shape, device, scale=0.8)}

    def reference(inputs, c):
        return _aten("constant_pad_nd", None, inputs["self"], list(pad), float(cfg["value"]))

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    coords = decode_flat(j, out_shape)
                    O0[j] = pad_expr(I0, coords)
            return body

        return make_flat_plan(
            input_specs=[(prod(input_shape), "float32")],
            out_specs=[(out_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["self"]],
        )

    return register_flat_op(name="tachyon_constant_pad_nd", config=cfg, make_inputs=make_inputs, reference=reference, build_plan=build_plan)


def register_pad_sequence():
    cfg = {
        "seq_shapes": [[3, 4], [5, 4], [2, 4]],
        "batch_first": False,
        "padding_value": 0.5,
        "padding_side": "right",
    }
    seq_shapes = [tuple(int(d) for d in s) for s in cfg["seq_shapes"]]
    B = len(seq_shapes)
    batch_first = bool(cfg["batch_first"])
    pad_val = float(cfg["padding_value"])
    pad_side = str(cfg["padding_side"])
    max_len = max(s[0] for s in seq_shapes)
    feat_shape = seq_shapes[0][1:]
    feat_size = prod(feat_shape)
    if batch_first:
        out_shape = (B, max_len) + feat_shape
    else:
        out_shape = (max_len, B) + feat_shape
    n_out = prod(out_shape)
    threads = 128

    def seq_expr(b0, b1, b2, coords):
        bufs = (b0, b1, b2)
        if batch_first:
            b = coords[0]
            t = coords[1]
            feat = coords[2:]
        else:
            t = coords[0]
            b = coords[1]
            feat = coords[2:]
        feat_flat = flat_index(feat, feat_shape) if feat_shape else 0
        expr = None
        for bi in range(B):
            length = seq_shapes[bi][0]
            offset = 0 if pad_side == "right" else (max_len - length)
            t2 = t - offset
            t2c = clamp_int(t2, 0, length - 1)
            idx = t2c * feat_size + feat_flat
            val = T.if_then_else(t2 >= 0, T.if_then_else(t2 < length, bufs[bi][idx], pad_val), pad_val)
            if expr is None:
                expr = val
            else:
                expr = T.if_then_else(b == bi, val, expr)
        return expr

    def make_inputs(device, c):
        return {"sequences": [rand_tensor(shape, device, scale=0.8) for shape in seq_shapes]}

    def reference(inputs, c):
        return _aten(
            "pad_sequence", None, inputs["sequences"], batch_first, pad_val, pad_side,
        )

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    coords = decode_flat(j, out_shape)
                    O0[j] = seq_expr(I0, I1, I2, coords)
            return body

        return make_flat_plan(
            input_specs=[(prod(shape), "float32") for shape in seq_shapes],
            out_specs=[(out_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp, i=i: inp["sequences"][i] for i in range(B)],
        )

    return register_flat_op(
        name="tachyon_pad_sequence",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
        notes="supports batch_first / padding_side; post-padding behaviour follows ATen",
    )


def register_all():
    register_constant_pad_nd()
    register_pad_sequence()

    configs = {
        1: {"input_shape": [1, 2, 6], "padding": [2, 3]},
        2: {"input_shape": [1, 2, 3, 4], "padding": [1, 2, 1, 2]},
        3: {"input_shape": [1, 2, 3, 3, 3], "padding": [1, 2, 1, 2, 1, 2]},
    }
    for kind in ("reflection", "replication"):
        for ndim in (1, 2, 3):
            cfg = dict(configs[ndim])
            _register_spatial_pad(ndim, "tachyon_" + kind + "_pad" + str(ndim) + "d", cfg, kind, backward=False)
            _register_spatial_pad(ndim, "tachyon_" + kind + "_pad" + str(ndim) + "d_backward", cfg, kind, backward=True)
