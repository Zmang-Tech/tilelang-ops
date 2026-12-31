"""Complex-number helper operators (complex64 via float32 real views).

Test cases (all shape (256,), seed=0, float32 real view, tolerance 1e-4/1e-5):
  * angle / real / imag: complex64 input with re,im ~ N(0,1); output float32.
  * conj / conj_physical / conj_physical_: complex64 -> complex64.
  * complex / polar: two float32 inputs -> complex64.
  * sgn / sgn_: complex64 -> complex64, with element 0 set to 0+0j.
"""

import tilelang.language as T

from tachyon_ops.common import prod

from ._common import aten_cpu, register_complex_case


def _n_thr(cfg):
    return prod(cfg["shape"]), int(cfg["threads"])


def _angle_body(cfg):
    n_, thr_ = _n_thr(cfg)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr_ + tid
        if idx < n_:
            O0[idx] = T.atan2(I0[2 * idx + 1], I0[2 * idx])

    return body


def _component_body(cfg, offset):
    n_, thr_ = _n_thr(cfg)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr_ + tid
        if idx < n_:
            O0[idx] = I0[2 * idx + offset]

    return body


def _conj_body(cfg):
    n_, thr_ = _n_thr(cfg)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr_ + tid
        if idx < n_:
            O0[2 * idx] = I0[2 * idx]
            O0[2 * idx + 1] = -I0[2 * idx + 1]

    return body


def _conj_inplace_body(cfg):
    n_, thr_ = _n_thr(cfg)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr_ + tid
        if idx < n_:
            I0[2 * idx + 1] = -I0[2 * idx + 1]

    return body


def _complex_body(cfg):
    n_, thr_ = _n_thr(cfg)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr_ + tid
        if idx < n_:
            O0[2 * idx] = I0[idx]
            O0[2 * idx + 1] = I1[idx]

    return body


def _polar_body(cfg):
    n_, thr_ = _n_thr(cfg)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr_ + tid
        if idx < n_:
            a = I0[idx]
            ang = I1[idx]
            O0[2 * idx] = a * T.cos(ang)
            O0[2 * idx + 1] = a * T.sin(ang)

    return body


def _sgn_body(cfg):
    n_, thr_ = _n_thr(cfg)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr_ + tid
        if idx < n_:
            r = I0[2 * idx]
            im = I0[2 * idx + 1]
            norm = T.sqrt(r * r + im * im)
            O0[2 * idx] = T.if_then_else(norm == 0.0, 0.0, r / norm)
            O0[2 * idx + 1] = T.if_then_else(norm == 0.0, 0.0, im / norm)

    return body


def _sgn_inplace_body(cfg):
    n_, thr_ = _n_thr(cfg)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr_ + tid
        if idx < n_:
            r = I0[2 * idx]
            im = I0[2 * idx + 1]
            norm = T.sqrt(r * r + im * im)
            out_r = T.if_then_else(norm == 0.0, 0.0, r / norm)
            out_im = T.if_then_else(norm == 0.0, 0.0, im / norm)
            I0[2 * idx] = out_r
            I0[2 * idx + 1] = out_im

    return body


def _ref_conj(inputs, cfg):
    # aten::conj returns a lazy conjugate view; materialize it for comparison.
    return aten_cpu("conj", None, inputs["self"]).resolve_conj()


def _zero_first_element(values):
    values["self"][0] = 0


COMPLEX_IN = {"name": "self", "kind": "complex_normal"}


def register_ops():
    register_complex_case(
        "tachyon_angle",
        _angle_body,
        ref_fn=lambda inputs, cfg: aten_cpu("angle", None, inputs["self"]),
        inputs=[COMPLEX_IN],
        out_kind="float32",
        notes="complex64 -> float32 atan2(imag, real); re,im ~ N(0,1).",
        tags=("complex",),
    )
    register_complex_case(
        "tachyon_real",
        lambda cfg: _component_body(cfg, 0),
        ref_fn=lambda inputs, cfg: aten_cpu("real", None, inputs["self"]),
        inputs=[COMPLEX_IN],
        out_kind="float32",
        notes="complex64 -> float32 real component.",
        tags=("complex",),
    )
    register_complex_case(
        "tachyon_imag",
        lambda cfg: _component_body(cfg, 1),
        ref_fn=lambda inputs, cfg: aten_cpu("imag", None, inputs["self"]),
        inputs=[COMPLEX_IN],
        out_kind="float32",
        notes="complex64 -> float32 imaginary component.",
        tags=("complex",),
    )
    register_complex_case(
        "tachyon_conj",
        _conj_body,
        ref_fn=_ref_conj,
        inputs=[COMPLEX_IN],
        out_kind="complex64",
        notes="complex64 conjugate (physical output values).",
        tags=("complex",),
    )
    register_complex_case(
        "tachyon_conj_physical",
        _conj_body,
        ref_fn=lambda inputs, cfg: aten_cpu("conj_physical", None, inputs["self"]),
        inputs=[COMPLEX_IN],
        out_kind="complex64",
        notes="complex64 physical conjugate.",
        tags=("complex",),
    )
    register_complex_case(
        "tachyon_conj_physical_",
        _conj_inplace_body,
        ref_fn=lambda inputs, cfg: aten_cpu("conj_physical_", None, inputs["self"]),
        inputs=[COMPLEX_IN],
        out_kind="complex64",
        inplace=True,
        notes="in-place complex64 physical conjugate.",
        tags=("complex", "inplace"),
    )
    register_complex_case(
        "tachyon_complex",
        _complex_body,
        ref_fn=lambda inputs, cfg: aten_cpu("complex", None, inputs["self"], inputs["other"]),
        inputs=[
            {"name": "self", "kind": "uniform", "lo": -2.0, "hi": 2.0},
            {"name": "other", "kind": "uniform", "lo": -2.0, "hi": 2.0},
        ],
        out_kind="complex64",
        notes="real, imag in [-2, 2] float32 -> complex64.",
        tags=("complex",),
    )
    register_complex_case(
        "tachyon_polar",
        _polar_body,
        ref_fn=lambda inputs, cfg: aten_cpu("polar", None, inputs["self"], inputs["other"]),
        inputs=[
            {"name": "self", "kind": "uniform", "lo": 0.1, "hi": 2.0},
            {"name": "other", "kind": "uniform", "lo": -3.0, "hi": 3.0},
        ],
        out_kind="complex64",
        notes="abs in [0.1, 2], angle in [-pi, pi] -> complex64.",
        tags=("complex",),
    )
    register_complex_case(
        "tachyon_sgn",
        _sgn_body,
        ref_fn=lambda inputs, cfg: aten_cpu("sgn", None, inputs["self"]),
        inputs=[COMPLEX_IN],
        out_kind="complex64",
        post=_zero_first_element,
        notes="complex sgn x/|x|; element 0 set to exactly 0.",
        tags=("complex",),
    )
    register_complex_case(
        "tachyon_sgn_",
        _sgn_inplace_body,
        ref_fn=lambda inputs, cfg: aten_cpu("sgn_", None, inputs["self"]),
        inputs=[COMPLEX_IN],
        out_kind="complex64",
        inplace=True,
        post=_zero_first_element,
        notes="in-place complex sgn x/|x|; element 0 set to exactly 0.",
        tags=("complex", "inplace"),
    )


__all__ = ["register_ops"]
