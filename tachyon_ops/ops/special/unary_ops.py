"""Real unary special functions (out-of-place and in-place).

All tests use shape (256,), float32, seed=0, tolerance rtol=1e-4 / atol=1e-5
against the PyTorch CPU ATen reference.  Input ranges are chosen where the
approximations in ``_formulas`` are accurate:

  digamma / digamma_        x ~ U[0.1, 6]    shift-to-8 + asymptotic
  lgamma / lgamma_          x ~ U[0.1, 10]   shift-to-8 + Stirling
  erf / erf_                x ~ U[-4, 4]     T.erf (erff)
  erfc / erfc_              x ~ U[-5, 5]     Numerical Recipes erfc
  erfinv / erfinv_          x ~ U[-0.95, .95] Winitzki + 5 Newton steps
  i0 / i0_                  x ~ U[-4, 4]     Cephes I0 rational fit
  special_airy_ai           x ~ U[-3, 2.5]   Taylor series around 0
  special_bessel_j0/j1      x ~ U[-10, 10]   Cephes rational fits
  special_bessel_y0/y1      x ~ U[0.2, 10]   Cephes rational fits
  special_entr              x ~ U[0, 4]      -x log x (x[0] = 0)
  special_erfcx             x ~ U[-2, 5]     NR erfcx
  special_i0e/i1/i1e        x ~ U[-4, 4]     Cephes fits
  special_log_ndtr          x ~ U[-8, 8]     erfcx-based stable log CDF
  special_modified_bessel_i0/i1  x ~ U[-4, 4] (same fits as i0/i1)
  special_modified_bessel_k0/k1  x ~ U[0.1, 6] Cephes fits
  special_scaled_modified_bessel_k0/k1 x ~ U[0.1, 6] Cephes fits
  special_ndtr              x ~ U[-6, 6]     0.5*erfc(-x/sqrt2)
  special_ndtri             x ~ U[0.02, 0.98] sqrt2*erfinv(2p-1)
  special_spherical_bessel_j0 x ~ U[0.05, 10] sin(x)/x (x[0] = 0)
"""

import tilelang.language as T

from ._common import register_unary
from ._formulas import (
    airy_ai_expr,
    digamma_m,
    erfc_expr,
    entr_expr,
    erfcx_expr,
    erfinv_m,
    i0_expr,
    i0e_expr,
    i1_expr,
    i1e_expr,
    j0_expr,
    j1_expr,
    k0_expr,
    k1_expr,
    lgamma_m,
    log_ndtr_expr,
    ndtr_expr,
    ndtri_m,
    scaled_k0_expr,
    scaled_k1_expr,
    spherical_bessel_j0_expr,
    y0_expr,
    y1_expr,
)


def _zero_first(values):
    values["self"][0] = 0.0


def register_ops():
    # --- gamma / error functions ---
    register_unary("tachyon_digamma", digamma_m, ref_op="digamma", lo=0.1, hi=6.0,
                   notes="digamma x ~ U[0.1, 6]; shift-to-8 + asymptotic series.")
    register_unary("tachyon_digamma_", digamma_m, ref_op="digamma_", lo=0.1, hi=6.0, inplace=True,
                   notes="in-place digamma x ~ U[0.1, 6].")
    register_unary("tachyon_erf", lambda x: T.erf(x), ref_op="erf", lo=-4.0, hi=4.0,
                   notes="erf x ~ U[-4, 4] via T.erf.")
    register_unary("tachyon_erf_", lambda x: T.erf(x), ref_op="erf_", lo=-4.0, hi=4.0, inplace=True,
                   notes="in-place erf x ~ U[-4, 4] via T.erf.")
    register_unary("tachyon_erfc", erfc_expr, ref_op="erfc", lo=-5.0, hi=5.0,
                   notes="erfc x ~ U[-5, 5] via Numerical Recipes approximation.")
    register_unary("tachyon_erfc_", erfc_expr, ref_op="erfc_", lo=-5.0, hi=5.0, inplace=True,
                   notes="in-place erfc x ~ U[-5, 5].")
    register_unary("tachyon_erfinv", erfinv_m, ref_op="erfinv", lo=-0.95, hi=0.95,
                   notes="erfinv x ~ U[-0.95, 0.95]; Winitzki guess + 5 Newton steps.")
    register_unary("tachyon_erfinv_", erfinv_m, ref_op="erfinv_", lo=-0.95, hi=0.95, inplace=True,
                   notes="in-place erfinv x ~ U[-0.95, 0.95].")
    register_unary("tachyon_lgamma", lgamma_m, ref_op="lgamma", lo=0.1, hi=10.0,
                   notes="lgamma x ~ U[0.1, 10]; shift-to-8 + Stirling series.")
    register_unary("tachyon_lgamma_", lgamma_m, ref_op="lgamma_", lo=0.1, hi=10.0, inplace=True,
                   notes="in-place lgamma x ~ U[0.1, 10].")
    # --- modified Bessel I ---
    register_unary("tachyon_i0", i0_expr, ref_op="i0", lo=-4.0, hi=4.0,
                   notes="i0 x ~ U[-4, 4]; Cephes rational fit.")
    register_unary("tachyon_i0_", i0_expr, ref_op="i0_", lo=-4.0, hi=4.0, inplace=True,
                   notes="in-place i0 x ~ U[-4, 4].")
    register_unary("tachyon_special_i0e", i0e_expr, ref_op="special_i0e", lo=-4.0, hi=4.0,
                   notes="scaled i0e x ~ U[-4, 4]; Cephes rational fit.")
    register_unary("tachyon_special_i1", i1_expr, ref_op="special_i1", lo=-4.0, hi=4.0,
                   notes="i1 x ~ U[-4, 4]; Cephes rational fit.")
    register_unary("tachyon_special_i1e", i1e_expr, ref_op="special_i1e", lo=-4.0, hi=4.0,
                   notes="scaled i1e x ~ U[-4, 4]; Cephes rational fit.")
    register_unary("tachyon_special_modified_bessel_i0", i0_expr, ref_op="special_modified_bessel_i0",
                   lo=-4.0, hi=4.0, notes="modified Bessel I0 x ~ U[-4, 4].")
    register_unary("tachyon_special_modified_bessel_i1", i1_expr, ref_op="special_modified_bessel_i1",
                   lo=-4.0, hi=4.0, notes="modified Bessel I1 x ~ U[-4, 4].")
    # --- modified Bessel K ---
    register_unary("tachyon_special_modified_bessel_k0", k0_expr, ref_op="special_modified_bessel_k0",
                   lo=0.1, hi=6.0, notes="modified Bessel K0 x ~ U[0.1, 6].")
    register_unary("tachyon_special_modified_bessel_k1", k1_expr, ref_op="special_modified_bessel_k1",
                   lo=0.1, hi=6.0, notes="modified Bessel K1 x ~ U[0.1, 6].")
    register_unary("tachyon_special_scaled_modified_bessel_k0", scaled_k0_expr,
                   ref_op="special_scaled_modified_bessel_k0", lo=0.1, hi=6.0,
                   notes="exp(x)*K0(x) x ~ U[0.1, 6].")
    register_unary("tachyon_special_scaled_modified_bessel_k1", scaled_k1_expr,
                   ref_op="special_scaled_modified_bessel_k1", lo=0.1, hi=6.0,
                   notes="exp(x)*K1(x) x ~ U[0.1, 6].")
    # --- Bessel J/Y and spherical j0 ---
    register_unary("tachyon_special_bessel_j0", j0_expr, ref_op="special_bessel_j0", lo=-10.0, hi=10.0,
                   notes="Bessel J0 x ~ U[-10, 10]; Cephes |x|<8 and asymptotic branches.")
    register_unary("tachyon_special_bessel_j1", j1_expr, ref_op="special_bessel_j1", lo=-10.0, hi=10.0,
                   notes="Bessel J1 x ~ U[-10, 10]; Cephes |x|<8 and asymptotic branches.")
    register_unary("tachyon_special_bessel_y0", y0_expr, ref_op="special_bessel_y0", lo=0.2, hi=10.0,
                   notes="Bessel Y0 x ~ U[0.2, 10]; Cephes fits.")
    register_unary("tachyon_special_bessel_y1", y1_expr, ref_op="special_bessel_y1", lo=0.2, hi=10.0,
                   notes="Bessel Y1 x ~ U[0.2, 10]; Cephes fits.")
    register_unary("tachyon_special_spherical_bessel_j0", spherical_bessel_j0_expr,
                   ref_op="special_spherical_bessel_j0", lo=0.05, hi=10.0, post=_zero_first,
                   notes="sin(x)/x with x ~ U[0.05, 10], x[0] = 0 (limit 1).")
    # --- normal distribution ---
    register_unary("tachyon_special_ndtr", ndtr_expr, ref_op="special_ndtr", lo=-6.0, hi=6.0,
                   notes="normal CDF x ~ U[-6, 6] via 0.5*erfc(-x/sqrt2).")
    register_unary("tachyon_special_ndtri", ndtri_m, ref_op="special_ndtri", lo=0.02, hi=0.98,
                   notes="inverse normal CDF p ~ U[0.02, 0.98] via sqrt2*erfinv(2p-1).")
    register_unary("tachyon_special_log_ndtr", log_ndtr_expr, ref_op="special_log_ndtr", lo=-8.0, hi=8.0,
                   notes="log normal CDF x ~ U[-8, 8]; erfcx-based stable formula.")
    # --- misc ---
    register_unary("tachyon_special_erfcx", erfcx_expr, ref_op="special_erfcx", lo=-2.0, hi=5.0,
                   notes="exp(x^2)*erfc(x) x ~ U[-2, 5]; NR approximation.")
    register_unary("tachyon_special_airy_ai", airy_ai_expr, ref_op="special_airy_ai", lo=-3.0, hi=2.5,
                   notes="Airy Ai x ~ U[-3, 2.5]; 10-term Taylor series per parity.")
    register_unary("tachyon_special_entr", entr_expr,
                   ref_op="special_entr", lo=0.0, hi=4.0, post=_zero_first,
                   notes="entr x ~ U[0, 4] with x[0] = 0.")


__all__ = ["register_ops"]
