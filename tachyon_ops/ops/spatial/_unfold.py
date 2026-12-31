"""unfold family: unfold (view semantics, materialised), unfold_copy and unfold_backward."""

import torch
import tilelang.language as T

from ...common import prod
from ...naming import strip_op_prefix
from ._common import (
    _aten,
    decode_flat,
    flat_index,
    make_flat_plan,
    rand_tensor,
    register_flat_op,
)


def _unfold_geom(input_shape, dim, size, step):
    ndim = len(input_shape)
    dim = int(dim)
    if dim < 0:
        dim += ndim
    in_dim = int(input_shape[dim])
    num = (in_dim - int(size)) // int(step) + 1
    out_shape = tuple(input_shape[:dim]) + (num,) + tuple(input_shape[dim + 1:]) + (int(size),)
    return dim, num, out_shape


def _unfold_forward(name, cfg):
    base_name = strip_op_prefix(name)
    input_shape = tuple(cfg["input_shape"])
    dim = int(cfg["dim"])
    size = int(cfg["size"])
    step = int(cfg["step"])
    dim_n, num, out_shape = _unfold_geom(input_shape, dim, size, step)
    n_out = prod(out_shape)
    threads = 128

    def in_index(out_coords):
        in_coords = list(out_coords[:-1])
        in_coords[dim_n] = out_coords[dim_n] * step + out_coords[-1]
        return flat_index(in_coords, input_shape)

    def make_inputs(device, c):
        return {"self": rand_tensor(input_shape, device, scale=0.8)}

    def reference(inputs, c):
        return _aten("unfold_copy" if base_name == "unfold_copy" else "unfold", None, inputs["self"], dim, size, step)

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    coords = decode_flat(j, out_shape)
                    O0[j] = I0[in_index(coords)]
            return body

        return make_flat_plan(
            input_specs=[(prod(input_shape), "float32")],
            out_specs=[(out_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["self"]],
        )

    return register_flat_op(
        name=name,
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
        notes="materialises the unfolded window tensor with contiguous layout",
    )


def register_all():
    unfold_cfg = {"input_shape": [2, 3, 5], "dim": 2, "size": 3, "step": 2}
    _unfold_forward("tachyon_unfold", dict(unfold_cfg))
    _unfold_forward("tachyon_unfold_copy", dict(unfold_cfg))

    cfg = {"input_shape": [2, 3, 5], "dim": 2, "size": 3, "step": 2}
    input_shape = tuple(cfg["input_shape"])
    dim = int(cfg["dim"])
    size = int(cfg["size"])
    step = int(cfg["step"])
    dim_n, num, out_shape = _unfold_geom(input_shape, dim, size, step)
    n_out = prod(input_shape)
    threads = 128

    def make_inputs(device, c):
        return {"grad_in": rand_tensor(out_shape, device, scale=0.8)}

    def reference(inputs, c):
        return _aten("unfold_backward", None, inputs["grad_in"], list(input_shape), dim, size, step)

    def build_plan(c, backend):
        def factory():
            @T.macro
            def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
                j = bx * threads + tid
                if j < n_out:
                    in_coords = decode_flat(j, input_shape)
                    idx_dim = in_coords[dim_n]
                    acc = T.alloc_var("float32")
                    acc = 0.0
                    for k in T.serial(num):
                        s = idx_dim - k * step
                        if (s >= 0) and (s < size):
                            out_coords = list(in_coords)
                            out_coords[dim_n] = k
                            out_coords.append(s)
                            acc = acc + I0[flat_index(out_coords, out_shape)]
                    O0[j] = acc
            return body

        return make_flat_plan(
            input_specs=[(prod(out_shape), "float32")],
            out_specs=[(input_shape, torch.float32, "float32")],
            macro_factory=factory,
            work=n_out,
            threads=threads,
            input_getters=[lambda inp: inp["grad_in"]],
        )

    register_flat_op(
        name="tachyon_unfold_backward",
        config=cfg,
        make_inputs=make_inputs,
        reference=reference,
        build_plan=build_plan,
    )
