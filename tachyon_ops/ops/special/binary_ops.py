"""Binary special functions, parameterised gamma ops and orthogonal polynomials.

Test cases (shape (256,), float32, seed=0, rtol=1e-4 / atol=1e-5):
  * igamma / igamma_ / igammac / igammac_:
      self = a ~ U[0.5, 4], other = x ~ U[0.1, 6]; series for x < a+1,
      continued fraction for x >= a+1.
  * special_xlog1py: x ~ U[-1.5, 1.5] (x[0] = 0), y ~ U[-0.9, 2].
  * special_zeta: s = self ~ U[1.5, 4], q = other ~ U[0.5, 3];
      8 terms + Euler-Maclaurin tail (6 Bernoulli terms).
  * mvlgamma / mvlgamma_: p = 2, x ~ U[1, 5] (requires x > (p-1)/2).
  * polygamma: n = 1 (trigamma), x ~ U[0.5, 5].
  * Chebyshev T/U/V/W, Hermite H/He, Legendre P: x ~ U[-0.9, 0.9];
    shifted Chebyshev T/U/V/W: x ~ U[0.05, 0.95];
    Laguerre L: x ~ U[0.05, 2]; n ~ Uniform{0..5} float32 (ATen truncates n).
"""

from ...naming import strip_op_prefix
from ._common import aten_cpu, register_binary, register_unary
from ._formulas import (
    chebyshev_t_formula,
    chebyshev_u_formula,
    chebyshev_v_formula,
    chebyshev_w_formula,
    hermite_h_formula,
    hermite_he_formula,
    igamma_m,
    igammac_m,
    laguerre_l_formula,
    legendre_p_formula,
    make_mvlgamma_formula,
    make_polygamma_formula,
    shifted_chebyshev_t_formula,
    shifted_chebyshev_u_formula,
    shifted_chebyshev_v_formula,
    shifted_chebyshev_w_formula,
    xlog1py_expr,
    zeta_expr,
)


def _zero_first(values):
    values["self"][0] = 0.0


def register_ops():
    # --- incomplete gamma ---
    ig_a = {"kind": "uniform", "lo": 0.5, "hi": 4.0}
    ig_x = {"kind": "uniform", "lo": 0.1, "hi": 6.0}
    register_binary("tachyon_igamma", igamma_m, ref_op="igamma", a=ig_a, b=ig_x,
                    notes="regularized lower incomplete gamma a~U[.5,4], x~U[.1,6].")
    register_binary("tachyon_igamma_", igamma_m, ref_op="igamma_", a=ig_a, b=ig_x, inplace=True,
                    notes="in-place igamma; other must match self shape.")
    register_binary("tachyon_igammac", igammac_m, ref_op="igammac", a=ig_a, b=ig_x,
                    notes="regularized upper incomplete gamma a~U[.5,4], x~U[.1,6].")
    register_binary("tachyon_igammac_", igammac_m, ref_op="igammac_", a=ig_a, b=ig_x, inplace=True,
                    notes="in-place igammac; other must match self shape.")
    # --- xlog1py / zeta ---
    register_binary("tachyon_special_xlog1py", xlog1py_expr, ref_op="special_xlog1py",
                    a={"kind": "uniform", "lo": -1.5, "hi": 1.5},
                    b={"kind": "uniform", "lo": -0.9, "hi": 2.0},
                    post=_zero_first,
                    notes="x*log1p(y), x in [-1.5,1.5] (x[0]=0), y in [-0.9,2].")
    register_binary("tachyon_special_zeta", zeta_expr, ref_op="special_zeta",
                    a={"kind": "uniform", "lo": 1.5, "hi": 4.0},
                    b={"kind": "uniform", "lo": 0.5, "hi": 3.0},
                    notes="Hurwitz zeta(s=self~U[1.5,4], q=other~U[0.5,3]).")
    # --- mvlgamma ---
    p = 2
    register_unary("tachyon_mvlgamma", make_mvlgamma_formula(p),
                   ref_fn=lambda inputs, cfg: aten_cpu("mvlgamma", None, inputs["self"], p),
                   lo=1.0, hi=5.0,
                   notes="mvlgamma p=2, x ~ U[1, 5]; sum_{j=0}^{p-1} lgamma(x-j/2)+const.")
    register_unary("tachyon_mvlgamma_", make_mvlgamma_formula(p),
                   ref_fn=lambda inputs, cfg: aten_cpu("mvlgamma_", None, inputs["self"], p),
                   lo=1.0, hi=5.0, inplace=True,
                   notes="in-place mvlgamma p=2, x ~ U[1, 5].")
    # --- polygamma ---
    order = 1
    register_unary("tachyon_polygamma", make_polygamma_formula(order),
                   ref_fn=lambda inputs, cfg: aten_cpu("polygamma", None, order, inputs["self"]),
                   lo=0.5, hi=5.0,
                   notes="polygamma n=1 (trigamma), x ~ U[0.5, 5]; shift + asymptotic.")
    # --- classical orthogonal polynomials ---
    n_spec = {"kind": "int_uniform", "lo": 0, "hi": 6}
    center = {"kind": "uniform", "lo": -0.9, "hi": 0.9}
    shifted = {"kind": "uniform", "lo": 0.05, "hi": 0.95}
    lag = {"kind": "uniform", "lo": 0.05, "hi": 2.0}
    poly_specs = [
        ("special_chebyshev_polynomial_t", chebyshev_t_formula(), center),
        ("special_chebyshev_polynomial_u", chebyshev_u_formula(), center),
        ("special_chebyshev_polynomial_v", chebyshev_v_formula(), center),
        ("special_chebyshev_polynomial_w", chebyshev_w_formula(), center),
        ("special_shifted_chebyshev_polynomial_t", shifted_chebyshev_t_formula(), shifted),
        ("special_shifted_chebyshev_polynomial_u", shifted_chebyshev_u_formula(), shifted),
        ("special_shifted_chebyshev_polynomial_v", shifted_chebyshev_v_formula(), shifted),
        ("special_shifted_chebyshev_polynomial_w", shifted_chebyshev_w_formula(), shifted),
        ("special_hermite_polynomial_h", hermite_h_formula(), center),
        ("special_hermite_polynomial_he", hermite_he_formula(), center),
        ("special_laguerre_polynomial_l", laguerre_l_formula(), lag),
        ("special_legendre_polynomial_p", legendre_p_formula(), center),
    ]
    for name, formula, x_spec in poly_specs:
        register_binary(
            f"tachyon_{name}",
            formula,
            ref_op=strip_op_prefix(name),
            a=x_spec,
            b=n_spec,
            notes=f"{name}: 3-term recurrence, integer n in 0..5 (float32 input).",
        )


__all__ = ["register_ops"]
