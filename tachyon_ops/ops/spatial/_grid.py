"""affine_grid_generator and grid_sampler (2D/3D forward + backward)."""

import torch
import tilelang.language as T

from ...common import prod
from ._common import (
    _aten,
    clamp_int,
    decode_flat,
    make_flat_plan,
    rand_tensor,
    register_flat_op,
)


def _f32(x):
    return T.cast(float(x), "float32")


def _band(a, b):
    return T.if_then_else(a, b, False)


def _in2(iy, ix, H, W):
    return _band(_band(iy >= 0, iy < H), _band(ix >= 0, ix < W))


def _in3(iz, iy, ix, D, H, W):
    return _band(_band(iz >= 0, iz < D), _band(_band(iy >= 0, iy < H), _band(ix >= 0, ix < W)))


def _reflect_coord(c, mn, span):
    if span == 0.0:
        return _f32(0.0)
    x = T.abs(c - _f32(mn))
    q = T.floor(x / _f32(span))
    extra = x - q * _f32(span)
    flips = T.cast(q, "int32")
    even = (flips % 2) == 0
    return T.if_then_else(even, extra + _f32(mn), _f32(span) - extra + _f32(mn))


def _grid_coord_and_grad(g, size, padding, align):
    if align:
        coord = ((g + _f32(1.0)) * _f32(0.5)) * _f32(size - 1)
        grad = _f32((size - 1) / 2.0)
    else:
        coord = ((g + _f32(1.0)) * _f32(size) - _f32(1.0)) * _f32(0.5)
        grad = _f32(size / 2.0)
    if padding == 1:
        inside = T.if_then_else(coord > 0.0, T.if_then_else(coord < _f32(size - 1), _f32(1.0), _f32(0.0)), _f32(0.0))
        coord = T.min(T.max(coord, _f32(0.0)), _f32(size - 1))
        grad = grad * inside
    elif padding == 2:
        if align:
            mn, span = 0.0, float(size - 1)
        else:
            mn, span = -0.5, float(size)
        if span == 0.0:
            coord = _f32(0.0)
            grad_refl = _f32(0.0)
        else:
            x = coord - _f32(mn)
            neg = x < 0.0
            xa = T.if_then_else(neg, -x, x)
            mult = T.if_then_else(neg, _f32(-1.0), _f32(1.0))
            q = T.floor(xa / _f32(span))
            extra = xa - q * _f32(span)
            flips = T.cast(q, "int32")
            even = (flips % 2) == 0
            coord = T.if_then_else(even, extra + _f32(mn), _f32(span) - extra + _f32(mn))
            grad_refl = T.if_then_else(even, mult, -mult)
            grad = grad * grad_refl
        inside = T.if_then_else(coord > 0.0, T.if_then_else(coord < _f32(size - 1), _f32(1.0), _f32(0.0)), _f32(0.0))
        coord = T.min(T.max(coord, _f32(0.0)), _f32(size - 1))
        grad = grad * inside
    return coord, grad


def _grid_coord(g, size, padding, align):
    return _grid_coord_and_grad(g, size, padding, align)[0]


def _grid_weights_2d(go, buf, base, ix0, iy0, fx, fy, H, W):
    one = _f32(1.0)
    zero = _f32(0.0)
    gix = None
    giy = None
    for dy in (0, 1):
        for dx in (0, 1):
            xx = ix0 + dx
            yy = iy0 + dy
            wx = fx if dx else (one - fx)
            wy = fy if dy else (one - fy)
            sx = one if dx else -one
            sy = one if dy else -one
            dwx = sx * wy
            dwy = wx * sy
            inb = _in2(yy, xx, H, W)
            safe = clamp_int(yy, 0, H - 1) * W + clamp_int(xx, 0, W - 1)
            v = buf[base + safe]
            tx = T.if_then_else(inb, go * v * dwx, zero)
            ty = T.if_then_else(inb, go * v * dwy, zero)
            gix = tx if gix is None else gix + tx
            giy = ty if giy is None else giy + ty
    return gix, giy


def _grid_weights_3d(go, buf, base, ix0, iy0, iz0, fx, fy, fz, D, H, W):
    one = _f32(1.0)
    zero = _f32(0.0)
    gix = None
    giy = None
    giz = None
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                xx = ix0 + dx
                yy = iy0 + dy
                zz = iz0 + dz
                wx = fx if dx else (one - fx)
                wy = fy if dy else (one - fy)
                wz = fz if dz else (one - fz)
                sx = one if dx else -one
                sy = one if dy else -one
                sz = one if dz else -one
                inb = _in3(zz, yy, xx, D, H, W)
                safe = (clamp_int(zz, 0, D - 1) * H + clamp_int(yy, 0, H - 1)) * W + clamp_int(xx, 0, W - 1)
                v = buf[base + safe]
                tx = T.if_then_else(inb, go * v * (sx * wy * wz), zero)
                ty = T.if_then_else(inb, go * v * (wx * sy * wz), zero)
                tz = T.if_then_else(inb, go * v * (wx * wy * sz), zero)
                gix = tx if gix is None else gix + tx
                giy = ty if giy is None else giy + ty
                giz = tz if giz is None else giz + tz
    return gix, giy, giz


def _trilinear_sample_expr(buf, base, ix0, iy0, iz0, fx, fy, fz, D, H, W):
    one = _f32(1.0)
    zero = _f32(0.0)
    acc = None
    for dz in (0, 1):
        wz = fz if dz else (one - fz)
        zz = iz0 + dz
        for dy in (0, 1):
            wy = fy if dy else (one - fy)
            yy = iy0 + dy
            for dx in (0, 1):
                wx = fx if dx else (one - fx)
                xx = ix0 + dx
                wgt = wz * wy * wx
                inb = _in3(zz, yy, xx, D, H, W)
                safe = (clamp_int(zz, 0, D - 1) * H + clamp_int(yy, 0, H - 1)) * W + clamp_int(xx, 0, W - 1)
                term = T.if_then_else(inb, buf[base + safe] * wgt, zero)
                acc = term if acc is None else acc + term
    return acc


def _match3_weight_expr(ix0, iy0, iz0, d, h, w, fx, fy, fz):
    one = _f32(1.0)
    zero = _f32(0.0)
    acc = None
    for dz in (0, 1):
        wz = fz if dz else (one - fz)
        zz = iz0 + dz
        for dy in (0, 1):
            wy = fy if dy else (one - fy)
            yy = iy0 + dy
            for dx in (0, 1):
                wx = fx if dx else (one - fx)
                xx = ix0 + dx
                cond = _band(_band(zz == d, yy == h), xx == w)
                term = T.if_then_else(cond, wz * wy * wx, zero)
                acc = term if acc is None else acc + term
    return acc


# ---------------------------------------------------------------------------
# affine_grid_generator
# ---------------------------------------------------------------------------

def register_affine_grid_generator():
    cfg = {
        "theta_shape": [2, 2, 3],
        "size": [2, 3, 4, 5],
        "align_corners": False,
    }
    theta_shape = tuple(cfg["theta_shape"])
    size = [int(v) for v in cfg["size"]]
    align = bool(cfg["align_corners"])
    N = size[0]
    is_3d = len(size) == 5
    if is_3d:
        D, H, W = size[2], size[3], size[4]
        out_shape = (N, D, H, W, 3)
        stride_theta = 12
        rows = 3
    else:
        H, W = size[2], size[3]
        out_shape = (N, H, W, 2)
        stride_theta = 6
        rows = 2
    n_out = prod(out_shape)
    threads = 128

    def make_inputs(device, c):
        return {"theta": rand_tensor(theta_shape, device, scale=0.8)}

    def reference(inputs, c):
        return _aten("affine_grid_generator", None, inputs["theta"], list(size), align)

    def build_plan(c, backend):
        def factory():
            if not is_3d:
                @T.macro
                def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                    j = bx * threads + tid
                    if j < n_out:
                        n, oh, ow, q = decode_flat(j, out_shape)
                        ohf = T.cast(oh, "float32")
                        owf = T.cast(ow, "float32")
                        if align:
                            yo = T.cast(2.0 / (H - 1), "float32") if H > 1 else T.cast(0.0, "float32")
                            xo = T.cast(2.0 / (W - 1), "float32") if W > 1 else T.cast(0.0, "float32")
                            y = yo * ohf - T.cast(1.0, "float32")
                            x = xo * owf - T.cast(1.0, "float32")
                        else:
                            y = (T.cast(2.0, "float32") * ohf + T.cast(1.0, "float32")) / T.cast(H, "float32") - T.cast(1.0, "float32")
                            x = (T.cast(2.0, "float32") * owf + T.cast(1.0, "float32")) / T.cast(W, "float32") - T.cast(1.0, "float32")
                        tb = n * 6 + q * 3
                        O0[j] = I0[tb] * x + I0[tb + 1] * y + I0[tb + 2]
                return body
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    n, od, oh, ow, q = decode_flat(j, out_shape)
                    odf = T.cast(od, "float32")
                    ohf = T.cast(oh, "float32")
                    owf = T.cast(ow, "float32")
                    if align:
                        zo = T.cast(2.0 / (D - 1), "float32") if D > 1 else T.cast(0.0, "float32")
                        yo = T.cast(2.0 / (H - 1), "float32") if H > 1 else T.cast(0.0, "float32")
                        xo = T.cast(2.0 / (W - 1), "float32") if W > 1 else T.cast(0.0, "float32")
                        z = zo * odf - T.cast(1.0, "float32")
                        y = yo * ohf - T.cast(1.0, "float32")
                        x = xo * owf - T.cast(1.0, "float32")
                    else:
                        z = (T.cast(2.0, "float32") * odf + T.cast(1.0, "float32")) / T.cast(D, "float32") - T.cast(1.0, "float32")
                        y = (T.cast(2.0, "float32") * ohf + T.cast(1.0, "float32")) / T.cast(H, "float32") - T.cast(1.0, "float32")
                        x = (T.cast(2.0, "float32") * owf + T.cast(1.0, "float32")) / T.cast(W, "float32") - T.cast(1.0, "float32")
                    tb = n * 12 + q * 4
                    O0[j] = I0[tb] * x + I0[tb + 1] * y + I0[tb + 2] * z + I0[tb + 3]
            return body

        return make_flat_plan(
            input_specs=[(prod(theta_shape), "float32")],
            out_specs=[(out_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["theta"]],
        )

    return register_flat_op(
        name="tachyon_affine_grid_generator",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
    )


# ---------------------------------------------------------------------------
# grid_sampler_2d
# ---------------------------------------------------------------------------

def register_grid_sampler_2d():
    cfg = {
        "input_shape": [1, 3, 4, 5],
        "grid_shape": [1, 4, 5, 2],
        "interpolation_mode": 0,
        "padding_mode": 0,
        "align_corners": False,
    }
    in_shape = tuple(cfg["input_shape"])
    grid_shape = tuple(cfg["grid_shape"])
    N, C, H, W = in_shape
    _, OH, OW, _ = grid_shape
    interp = int(cfg["interpolation_mode"])
    padding = int(cfg["padding_mode"])
    align = bool(cfg["align_corners"])
    out_shape = (N, C, OH, OW)
    n_out = prod(out_shape)
    threads = 128

    def make_inputs(device, c):
        return {
            "input": rand_tensor(in_shape, device, scale=0.8),
            "grid": rand_tensor(grid_shape, device, lo=-1.2, hi=1.2),
        }

    def reference(inputs, c):
        return _aten("grid_sampler_2d", None, inputs["input"], inputs["grid"], interp, padding, align)

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    n, c0, oh, ow = decode_flat(j, out_shape)
                    gb = ((n * OH + oh) * OW + ow) * 2
                    ix = _grid_coord(I1[gb], W, padding, align)
                    iy = _grid_coord(I1[gb + 1], H, padding, align)
                    if interp == 1:
                        ixn = T.cast(T.nearbyint(ix), "int32")
                        iyn = T.cast(T.nearbyint(iy), "int32")
                        val = T.alloc_var("float32")
                        val = 0.0
                        if (iyn >= 0) and (iyn < H) and (ixn >= 0) and (ixn < W):
                            val = I0[((n * C + c0) * H + iyn) * W + ixn]
                        O0[j] = val
                    else:
                        ix0 = T.cast(T.floor(ix), "int32")
                        iy0 = T.cast(T.floor(iy), "int32")
                        fx = ix - T.cast(ix0, "float32")
                        fy = iy - T.cast(iy0, "float32")
                        acc = T.alloc_var("float32")
                        acc = 0.0
                        if (iy0 >= 0) and (iy0 < H) and (ix0 >= 0) and (ix0 < W):
                            acc = acc + I0[((n * C + c0) * H + iy0) * W + ix0] * ((1.0 - fx) * (1.0 - fy))
                        if (iy0 >= 0) and (iy0 < H) and (ix0 + 1 >= 0) and (ix0 + 1 < W):
                            acc = acc + I0[((n * C + c0) * H + iy0) * W + (ix0 + 1)] * (fx * (1.0 - fy))
                        if (iy0 + 1 >= 0) and (iy0 + 1 < H) and (ix0 >= 0) and (ix0 < W):
                            acc = acc + I0[((n * C + c0) * H + (iy0 + 1)) * W + ix0] * ((1.0 - fx) * fy)
                        if (iy0 + 1 >= 0) and (iy0 + 1 < H) and (ix0 + 1 >= 0) and (ix0 + 1 < W):
                            acc = acc + I0[((n * C + c0) * H + (iy0 + 1)) * W + (ix0 + 1)] * (fx * fy)
                        O0[j] = acc
            return body

        return make_flat_plan(
            input_specs=[(prod(in_shape), "float32"), (prod(grid_shape), "float32")],
            out_specs=[(out_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["input"], lambda inp: inp["grid"]],
        )

    return register_flat_op(
        name="tachyon_grid_sampler_2d",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
        notes="bilinear/nearest interpolation, zeros/border/reflection padding, align_corners",
    )


def register_grid_sampler_2d_backward():
    cfg = {
        "input_shape": [1, 3, 4, 5],
        "grid_shape": [1, 4, 5, 2],
        "grad_output_shape": [1, 3, 4, 5],
        "interpolation_mode": 0,
        "padding_mode": 0,
        "align_corners": False,
        "output_mask": [True, True],
    }
    in_shape = tuple(cfg["input_shape"])
    grid_shape = tuple(cfg["grid_shape"])
    go_shape = tuple(cfg["grad_output_shape"])
    N, C, H, W = in_shape
    _, OH, OW, _ = grid_shape
    interp = int(cfg["interpolation_mode"])
    padding = int(cfg["padding_mode"])
    align = bool(cfg["align_corners"])
    n_gi = prod(in_shape)
    n_gg = prod(grid_shape)
    work = max(n_gi, n_gg)
    threads = 32

    def make_inputs(device, c):
        return {
            "grad_output": rand_tensor(go_shape, device, scale=0.8),
            "input": rand_tensor(in_shape, device, scale=0.8),
            "grid": rand_tensor(grid_shape, device, lo=-0.9, hi=0.9),
        }

    def reference(inputs, c):
        return _aten(
            "grid_sampler_2d_backward", None, inputs["grad_output"], inputs["input"],
            inputs["grid"], interp, padding, align, list(cfg["output_mask"]),
        )

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_gi:
                    n, c0, h, w = decode_flat(j, in_shape)
                    acc = T.alloc_var("float32")
                    acc = 0.0
                    for oh in T.serial(OH):
                        for ow in T.serial(OW):
                            gb = ((n * OH + oh) * OW + ow) * 2
                            ix = _grid_coord(I2[gb], W, padding, align)
                            iy = _grid_coord(I2[gb + 1], H, padding, align)
                            ix0 = T.alloc_var("int32")
                            ix0 = T.cast(T.floor(ix), "int32")
                            iy0 = T.alloc_var("int32")
                            iy0 = T.cast(T.floor(iy), "int32")
                            fx = T.alloc_var("float32")
                            fx = ix - T.cast(ix0, "float32")
                            fy = T.alloc_var("float32")
                            fy = iy - T.cast(iy0, "float32")
                            go = I0[((n * C + c0) * OH + oh) * OW + ow]
                            if (iy0 == h) and (ix0 == w):
                                acc = acc + go * ((1.0 - fx) * (1.0 - fy))
                            if (iy0 == h) and (ix0 + 1 == w):
                                acc = acc + go * (fx * (1.0 - fy))
                            if (iy0 + 1 == h) and (ix0 == w):
                                acc = acc + go * ((1.0 - fx) * fy)
                            if (iy0 + 1 == h) and (ix0 + 1 == w):
                                acc = acc + go * (fx * fy)
                    O0[j] = acc
                if j < n_gg:
                    n, oh, ow, q = decode_flat(j, grid_shape)
                    gb = ((n * OH + oh) * OW + ow) * 2
                    ix, gx_grad = _grid_coord_and_grad(I2[gb], W, padding, align)
                    iy, gy_grad = _grid_coord_and_grad(I2[gb + 1], H, padding, align)
                    ix0 = T.alloc_var("int32")
                    ix0 = T.cast(T.floor(ix), "int32")
                    iy0 = T.alloc_var("int32")
                    iy0 = T.cast(T.floor(iy), "int32")
                    fx = T.alloc_var("float32")
                    fx = ix - T.cast(ix0, "float32")
                    fy = T.alloc_var("float32")
                    fy = iy - T.cast(iy0, "float32")
                    gix = T.alloc_var("float32")
                    giy = T.alloc_var("float32")
                    gix = 0.0
                    giy = 0.0
                    for c0 in T.serial(C):
                        go = I0[((n * C + c0) * OH + oh) * OW + ow]
                        base = (n * C + c0) * H * W
                        tx, ty = _grid_weights_2d(go, I1, base, ix0, iy0, fx, fy, H, W)
                        gix = gix + tx
                        giy = giy + ty
                    if q == 0:
                        O1[j] = gix * gx_grad
                    else:
                        O1[j] = giy * gy_grad
            return body

        return make_flat_plan(
            input_specs=[(prod(go_shape), "float32"), (prod(in_shape), "float32"), (prod(grid_shape), "float32")],
            out_specs=[(in_shape, torch.float32, "float32"), (grid_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=work,
            threads=threads,
            input_getters=[lambda inp: inp["grad_output"], lambda inp: inp["input"], lambda inp: inp["grid"]],
        )

    return register_flat_op(
        name="tachyon_grid_sampler_2d_backward",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
        tol=(1e-4, 1e-4),
        notes="bilinear backward -> (grad_input, grad_grid) with output_mask=[True, True]",
    )


# ---------------------------------------------------------------------------
# grid_sampler_3d
# ---------------------------------------------------------------------------

def register_grid_sampler_3d():
    cfg = {
        "input_shape": [1, 2, 3, 4, 4],
        "grid_shape": [1, 2, 3, 4, 3],
        "interpolation_mode": 0,
        "padding_mode": 0,
        "align_corners": False,
    }
    in_shape = tuple(cfg["input_shape"])
    grid_shape = tuple(cfg["grid_shape"])
    N, C, D, H, W = in_shape
    _, OD, OH, OW, _ = grid_shape
    interp = int(cfg["interpolation_mode"])
    padding = int(cfg["padding_mode"])
    align = bool(cfg["align_corners"])
    out_shape = (N, C, OD, OH, OW)
    n_out = prod(out_shape)
    threads = 128

    def make_inputs(device, c):
        return {
            "input": rand_tensor(in_shape, device, scale=0.8),
            "grid": rand_tensor(grid_shape, device, lo=-1.2, hi=1.2),
        }

    def reference(inputs, c):
        return _aten("grid_sampler_3d", None, inputs["input"], inputs["grid"], interp, padding, align)

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    n, c0, od, oh, ow = decode_flat(j, out_shape)
                    gb = (((n * OD + od) * OH + oh) * OW + ow) * 3
                    ix = _grid_coord(I1[gb], W, padding, align)
                    iy = _grid_coord(I1[gb + 1], H, padding, align)
                    iz = _grid_coord(I1[gb + 2], D, padding, align)
                    if interp == 1:
                        ixn = T.cast(T.nearbyint(ix), "int32")
                        iyn = T.cast(T.nearbyint(iy), "int32")
                        izn = T.cast(T.nearbyint(iz), "int32")
                        val = T.alloc_var("float32")
                        val = 0.0
                        if (izn >= 0) and (izn < D) and (iyn >= 0) and (iyn < H) and (ixn >= 0) and (ixn < W):
                            val = I0[(((n * C + c0) * D + izn) * H + iyn) * W + ixn]
                        O0[j] = val
                    else:
                        ix0 = T.cast(T.floor(ix), "int32")
                        iy0 = T.cast(T.floor(iy), "int32")
                        iz0 = T.cast(T.floor(iz), "int32")
                        fx = ix - T.cast(ix0, "float32")
                        fy = iy - T.cast(iy0, "float32")
                        fz = iz - T.cast(iz0, "float32")
                        base = (n * C + c0) * D * H * W
                        O0[j] = _trilinear_sample_expr(I0, base, ix0, iy0, iz0, fx, fy, fz, D, H, W)
            return body

        return make_flat_plan(
            input_specs=[(prod(in_shape), "float32"), (prod(grid_shape), "float32")],
            out_specs=[(out_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["input"], lambda inp: inp["grid"]],
        )

    return register_flat_op(
        name="tachyon_grid_sampler_3d",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
        notes="trilinear/nearest 3D grid sampling, zeros/border/reflection padding",
    )


def register_grid_sampler_3d_backward():
    cfg = {
        "input_shape": [1, 2, 3, 4, 4],
        "grid_shape": [1, 2, 3, 4, 3],
        "grad_output_shape": [1, 2, 2, 3, 4],
        "interpolation_mode": 0,
        "padding_mode": 0,
        "align_corners": False,
        "output_mask": [True, True],
    }
    in_shape = tuple(cfg["input_shape"])
    grid_shape = tuple(cfg["grid_shape"])
    go_shape = tuple(cfg["grad_output_shape"])
    N, C, D, H, W = in_shape
    _, OD, OH, OW, _ = grid_shape
    interp = int(cfg["interpolation_mode"])
    padding = int(cfg["padding_mode"])
    align = bool(cfg["align_corners"])
    n_gi = prod(in_shape)
    n_gg = prod(grid_shape)
    work = max(n_gi, n_gg)
    threads = 32

    def make_inputs(device, c):
        return {
            "grad_output": rand_tensor(go_shape, device, scale=0.8),
            "input": rand_tensor(in_shape, device, scale=0.8),
            "grid": rand_tensor(grid_shape, device, lo=-0.9, hi=0.9),
        }

    def reference(inputs, c):
        return _aten(
            "grid_sampler_3d_backward", None, inputs["grad_output"], inputs["input"],
            inputs["grid"], interp, padding, align, list(cfg["output_mask"]),
        )

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_gi:
                    n, c0, d, h, w = decode_flat(j, in_shape)
                    acc = T.alloc_var("float32")
                    acc = 0.0
                    for od in T.serial(OD):
                        for oh in T.serial(OH):
                            for ow in T.serial(OW):
                                gb = (((n * OD + od) * OH + oh) * OW + ow) * 3
                                ix = _grid_coord(I2[gb], W, padding, align)
                                iy = _grid_coord(I2[gb + 1], H, padding, align)
                                iz = _grid_coord(I2[gb + 2], D, padding, align)
                                ix0 = T.alloc_var("int32")
                                ix0 = T.cast(T.floor(ix), "int32")
                                iy0 = T.alloc_var("int32")
                                iy0 = T.cast(T.floor(iy), "int32")
                                iz0 = T.alloc_var("int32")
                                iz0 = T.cast(T.floor(iz), "int32")
                                fx = T.alloc_var("float32")
                                fx = ix - T.cast(ix0, "float32")
                                fy = T.alloc_var("float32")
                                fy = iy - T.cast(iy0, "float32")
                                fz = T.alloc_var("float32")
                                fz = iz - T.cast(iz0, "float32")
                                go = I0[(((n * C + c0) * OD + od) * OH + oh) * OW + ow]
                                acc = acc + go * _match3_weight_expr(ix0, iy0, iz0, d, h, w, fx, fy, fz)
                    O0[j] = acc
                if j < n_gg:
                    n, od, oh, ow, q = decode_flat(j, grid_shape)
                    gb = (((n * OD + od) * OH + oh) * OW + ow) * 3
                    ix, gx_grad = _grid_coord_and_grad(I2[gb], W, padding, align)
                    iy, gy_grad = _grid_coord_and_grad(I2[gb + 1], H, padding, align)
                    iz, gz_grad = _grid_coord_and_grad(I2[gb + 2], D, padding, align)
                    ix0 = T.alloc_var("int32")
                    ix0 = T.cast(T.floor(ix), "int32")
                    iy0 = T.alloc_var("int32")
                    iy0 = T.cast(T.floor(iy), "int32")
                    iz0 = T.alloc_var("int32")
                    iz0 = T.cast(T.floor(iz), "int32")
                    fx = T.alloc_var("float32")
                    fx = ix - T.cast(ix0, "float32")
                    fy = T.alloc_var("float32")
                    fy = iy - T.cast(iy0, "float32")
                    fz = T.alloc_var("float32")
                    fz = iz - T.cast(iz0, "float32")
                    gix = T.alloc_var("float32")
                    giy = T.alloc_var("float32")
                    giz = T.alloc_var("float32")
                    gix = 0.0
                    giy = 0.0
                    giz = 0.0
                    for c0 in T.serial(C):
                        go = I0[(((n * C + c0) * OD + od) * OH + oh) * OW + ow]
                        base = (n * C + c0) * D * H * W
                        tx, ty, tz = _grid_weights_3d(go, I1, base, ix0, iy0, iz0, fx, fy, fz, D, H, W)
                        gix = gix + tx
                        giy = giy + ty
                        giz = giz + tz
                    if q == 0:
                        O1[j] = gix * gx_grad
                    elif q == 1:
                        O1[j] = giy * gy_grad
                    else:
                        O1[j] = giz * gz_grad
            return body

        return make_flat_plan(
            input_specs=[(prod(go_shape), "float32"), (prod(in_shape), "float32"), (prod(grid_shape), "float32")],
            out_specs=[(in_shape, torch.float32, "float32"), (grid_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=work,
            threads=threads,
            input_getters=[lambda inp: inp["grad_output"], lambda inp: inp["input"], lambda inp: inp["grid"]],
        )

    return register_flat_op(
        name="tachyon_grid_sampler_3d_backward",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
        tol=(1e-4, 1e-4),
        notes="trilinear backward -> (grad_input, grad_grid) with output_mask=[True, True]",
    )


def register_all():
    register_affine_grid_generator()
    register_grid_sampler_2d()
    register_grid_sampler_2d_backward()
    register_grid_sampler_3d()
    register_grid_sampler_3d_backward()
