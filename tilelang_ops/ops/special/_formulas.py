"""Scalar formulas for the special-function family (TileLang, CUDA + CANN).

Every formula is implemented from scratch with arithmetic and the common
math API available on both CUDA and AscendC (`T.exp`, `T.log`, `T.sqrt`,
`T.sin`, `T.cos`, `T.erf`, `T.log1p`, `T.pow`, ...).  Statement-heavy pieces
(recurrences, series, Newton iterations) are `@T.macro` helpers; pure
expressions are plain Python builder functions.

Approximations and validated domains (see individual op docstrings):
  * erfc / erfcx / ndtr / log_ndtr: Numerical Recipes erfc approximation
    (relative error ~1e-6 in float32).
  * erfinv / ndtri: Winitzki initial guess + 5 Newton steps with T.erf.
  * i0/i0e/i1/i1e/k0/k1/scaled-k: Cephes single-precision rational fits.
  * j0/j1/y0/y1: Cephes single-precision rational fits (|x|<8 / x>=8).
  * airy_ai: Taylor series around 0 (10 terms per parity), |x| <= 3.
  * digamma/lgamma/polygamma: shift-to-10/8 recurrence + asymptotic series.
  * igamma/igammac: series (x < a+1) / continued fraction (x >= a+1).
  * zeta: 8-term sum + Euler-Maclaurin tail (6 Bernoulli terms).
"""

import math

import tilelang.language as T

LOG2 = math.log(2.0)
SQRT2 = math.sqrt(2.0)
INV_SQRT2 = 1.0 / SQRT2
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)


def _horner(t, coeffs):
    """Evaluate sum_i coeffs[i] * t**i with Horner evaluation."""
    acc = float(coeffs[-1])
    for c in reversed(coeffs[:-1]):
        acc = acc * t + float(c)
    return acc


def _pow_int(x, n):
    """Non-negative integer power by repeated multiplication."""
    if n < 0:
        raise ValueError("negative exponent")
    if n == 0:
        return 1.0
    acc = x
    for _ in range(n - 1):
        acc = acc * x
    return acc


# ---------------------------------------------------------------------------
# erf / erfc / erfcx / erfinv / ndtr / ndtri / log_ndtr
# ---------------------------------------------------------------------------

def _erfc_poly(t):
    return t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))


def erfc_expr(x):
    ax = T.abs(x)
    t = 1.0 / (1.0 + 0.5 * ax)
    ans = t * T.exp(-x * x - 1.26551223 + _erfc_poly(t))
    return T.if_then_else(x < 0.0, 2.0 - ans, ans)


def erfcx_pos_expr(a):
    """erfcx(a) for a >= 0 (no overflow even for large a)."""
    t = 1.0 / (1.0 + 0.5 * a)
    return t * T.exp(-1.26551223 + _erfc_poly(t))


def erfcx_expr(x):
    pos = erfcx_pos_expr(T.abs(x))
    return T.if_then_else(x < 0.0, 2.0 * T.exp(x * x) - pos, pos)


@T.macro
def erfinv_m(x):
    a = 0.147
    ln = T.log(1.0 - x * x)
    t1 = 2.0 / (math.pi * a) + 0.5 * ln
    t2 = ln / a
    y = T.alloc_var("float32")
    y = T.if_then_else(x < 0.0, -1.0, T.if_then_else(x > 0.0, 1.0, 0.0)) * T.sqrt(T.sqrt(t1 * t1 - t2) - t1)
    for k in T.serial(5):
        y = y - (T.erf(y) - x) / (TWO_OVER_SQRT_PI * T.exp(-y * y))
    return y


@T.macro
def ndtri_m(p):
    return SQRT2 * erfinv_m(2.0 * p - 1.0)


def ndtr_expr(x):
    return 0.5 * erfc_expr(-x * INV_SQRT2)


def log_ndtr_expr(x):
    # Stable for all x: for x<0 use erfcx(a) with a=-x/sqrt2; for x>=0 use
    # log(1 - 0.5*exp(-x^2/2)*erfcx(x/sqrt2)).
    a = T.abs(x) * INV_SQRT2
    ex = erfcx_pos_expr(a)
    neg = -LOG2 + T.log(ex) - 0.5 * x * x
    pos = T.log1p(-0.5 * T.exp(-0.5 * x * x) * ex)
    return T.if_then_else(x < 0.0, neg, pos)


# ---------------------------------------------------------------------------
# Modified Bessel functions I0, I1 (Cephes single precision)
# ---------------------------------------------------------------------------

_I0_POLY = (3.5156229, 3.0899424, 1.2067492, 0.2659732, 0.0360768, 0.0045813)
_I0_LARGE = (
    0.39894228, 0.01328592, 0.00225319, -0.00157565, 0.00916281,
    -0.02057706, 0.02635537, -0.01647633, 0.00392377,
)
_I1_POLY = (0.5, 0.87890594, 0.51498869, 0.15084934, 0.02658733, 0.00301532, 0.00032411)
_I1_LARGE = (
    0.39894228, -0.03988024, -0.00362018, 0.00163801, -0.01031555,
    0.02282967, -0.02895312, 0.01787654, -0.00420059,
)


def _i0_small(ax):
    t = ax * (1.0 / 3.75)
    y = t * t
    return 1.0 + y * _horner(y, _I0_POLY)


def i0_expr(x):
    ax = T.abs(x)
    t = ax * (1.0 / 3.75)
    y = t * t
    small = 1.0 + y * _horner(y, _I0_POLY)
    z = 3.75 / ax
    large = (T.exp(ax) / T.sqrt(ax)) * _horner(z, _I0_LARGE)
    return T.if_then_else(ax <= 3.75, small, large)


def i0e_expr(x):
    ax = T.abs(x)
    t = ax * (1.0 / 3.75)
    y = t * t
    small = (1.0 + y * _horner(y, _I0_POLY)) * T.exp(-ax)
    z = 3.75 / ax
    large = _horner(z, _I0_LARGE) / T.sqrt(ax)
    return T.if_then_else(ax <= 3.75, small, large)


def _i1_small_signed(x):
    ax = T.abs(x)
    t = ax * (1.0 / 3.75)
    y = t * t
    return x * _horner(y, _I1_POLY)


def _sign_expr(x):
    return T.if_then_else(x < 0.0, -1.0, 1.0)


def i1_expr(x):
    ax = T.abs(x)
    t = ax * (1.0 / 3.75)
    y = t * t
    small = x * _horner(y, _I1_POLY)
    z = 3.75 / ax
    large = _sign_expr(x) * (T.exp(ax) / T.sqrt(ax)) * _horner(z, _I1_LARGE)
    return T.if_then_else(ax <= 3.75, small, large)


def i1e_expr(x):
    ax = T.abs(x)
    t = ax * (1.0 / 3.75)
    y = t * t
    small = x * _horner(y, _I1_POLY) * T.exp(-ax)
    z = 3.75 / ax
    large = _sign_expr(x) * _horner(z, _I1_LARGE) / T.sqrt(ax)
    return T.if_then_else(ax <= 3.75, small, large)


# ---------------------------------------------------------------------------
# Modified Bessel functions K0, K1 and scaled K0, K1 (Cephes single precision)
# ---------------------------------------------------------------------------

_K0_POLY = (-0.57721566, 0.42278420, 0.23069756, 0.03488590, 0.00262698, 0.00010750, 0.00000740)
_K0_LARGE = (1.25331414, -0.07832358, 0.02189568, -0.01062446, 0.00587872, -0.00251540, 0.00053208)
_K1_POLY = (1.0, 0.15443144, -0.67278579, -0.18156897, -0.01919402, -0.00110404, -0.00004686)
_K1_LARGE = (1.25331414, 0.23498619, -0.03655620, 0.01504268, -0.00780353, 0.00325614, -0.00068245)


def _k0_small(x):
    y = 0.25 * x * x
    return -T.log(0.5 * x) * _i0_small(x) + _horner(y, _K0_POLY)


def _k1_small(x):
    y = 0.25 * x * x
    return T.log(0.5 * x) * _i1_small_signed(x) + (1.0 / x) * _horner(y, _K1_POLY)


def k0_expr(x):
    small = _k0_small(x)
    z = 2.0 / x
    large = (T.exp(-x) / T.sqrt(x)) * _horner(z, _K0_LARGE)
    return T.if_then_else(x <= 2.0, small, large)


def k1_expr(x):
    small = _k1_small(x)
    z = 2.0 / x
    large = (T.exp(-x) / T.sqrt(x)) * _horner(z, _K1_LARGE)
    return T.if_then_else(x <= 2.0, small, large)


def scaled_k0_expr(x):
    small = T.exp(x) * _k0_small(x)
    z = 2.0 / x
    large = _horner(z, _K0_LARGE) / T.sqrt(x)
    return T.if_then_else(x <= 2.0, small, large)


def scaled_k1_expr(x):
    small = T.exp(x) * _k1_small(x)
    z = 2.0 / x
    large = _horner(z, _K1_LARGE) / T.sqrt(x)
    return T.if_then_else(x <= 2.0, small, large)


# ---------------------------------------------------------------------------
# Bessel J0, J1, Y0, Y1 (Cephes single precision)
# ---------------------------------------------------------------------------

_J0_N = (57568490574.0, -13362590354.0, 651619640.7, -11214424.18, 77392.33017, -184.9052456)
_J0_D = (57568490411.0, 1029532985.0, 9494680.718, 59272.64853, 267.8532712, 1.0)
_J0_A = (1.0, -0.1098628627e-2, 0.2734510407e-4, -0.2073370639e-5, 0.2093887211e-6)
_J0_B = (-0.1562499995e-1, 0.1430488765e-3, -0.6911147651e-5, 0.7621095161e-6, -0.934945152e-7)
_J1_N = (72362614232.0, -7895059235.0, 242396853.1, -2972611.439, 15704.48260, -30.16036606)
_J1_D = (144725228442.0, 2300535178.0, 18583304.74, 99447.43394, 376.9991397, 1.0)
_J1_A = (1.0, 0.183105e-2, -0.3516396496e-4, 0.2457520174e-5, -0.240337019e-6)
_J1_B = (0.04687499995, -0.2002690873e-3, 0.8449199096e-5, -0.88228987e-6, 0.105787412e-6)
_Y0_N = (-2957821389.0, 7062834065.0, -512359803.6, 10879881.29, -86327.92757, 228.4622733)
_Y0_D = (40076544269.0, 745249964.8, 7189466.438, 47447.26470, 226.1030244, 1.0)
_Y1_N = (-4900604943000.0, 1275274390000.0, -51534381390.0, 734926455.1, -4237922.726, 8511.937935)
_Y1_D = (24995805700000.0, 424441966400.0, 3733650367.0, 22459040.02, 102042.605, 354.0637140, 1.0)


def j0_expr(x):
    ax = T.abs(x)
    y = ax * ax
    small = _horner(y, _J0_N) / _horner(y, _J0_D)
    z = 8.0 / ax
    y2 = z * z
    xx = ax - 0.785398164
    large = T.sqrt(0.636619772 / ax) * (T.cos(xx) * _horner(y2, _J0_A) - z * T.sin(xx) * _horner(y2, _J0_B))
    return T.if_then_else(ax < 8.0, small, large)


def j1_expr(x):
    ax = T.abs(x)
    y = ax * ax
    small = x * _horner(y, _J1_N) / _horner(y, _J1_D)
    z = 8.0 / ax
    y2 = z * z
    xx = ax - 2.356194491
    large = _sign_expr(x) * T.sqrt(0.636619772 / ax) * (T.cos(xx) * _horner(y2, _J1_A) - z * T.sin(xx) * _horner(y2, _J1_B))
    return T.if_then_else(ax < 8.0, small, large)


def y0_expr(x):
    y = x * x
    small = _horner(y, _Y0_N) / _horner(y, _Y0_D) + 0.636619772 * j0_expr(x) * T.log(x)
    z = 8.0 / x
    y2 = z * z
    xx = x - 0.785398164
    large = T.sqrt(0.636619772 / x) * (T.sin(xx) * _horner(y2, _J0_A) + z * T.cos(xx) * _horner(y2, _J0_B))
    return T.if_then_else(x < 8.0, small, large)


def y1_expr(x):
    y = x * x
    small = x * _horner(y, _Y1_N) / _horner(y, _Y1_D) + 0.636619772 * (j1_expr(x) * T.log(x) - 1.0 / x)
    z = 8.0 / x
    y2 = z * z
    xx = x - 2.356194491
    large = T.sqrt(0.636619772 / x) * (T.sin(xx) * _horner(y2, _J1_A) + z * T.cos(xx) * _horner(y2, _J1_B))
    return T.if_then_else(x < 8.0, small, large)


def spherical_bessel_j0_expr(x):
    return T.if_then_else(T.abs(x) < 1e-6, 1.0 - x * x / 6.0, T.sin(x) / x)


# ---------------------------------------------------------------------------
# Airy Ai (Taylor series around 0)
# ---------------------------------------------------------------------------

_AIRY_A0 = 0.35502805388781723926
_AIRY_A1 = -0.25881940379280679840


def airy_ai_expr(x, kmax=10):
    x3 = x * x * x
    f = 1.0
    term = 1.0
    for k in range(1, kmax + 1):
        term = term * x3 / float((3 * k) * (3 * k - 1))
        f = f + term
    g = 1.0
    term = 1.0
    for k in range(1, kmax + 1):
        term = term * x3 / float((3 * k + 1) * (3 * k))
        g = g + term
    return _AIRY_A0 * f + _AIRY_A1 * x * g


# ---------------------------------------------------------------------------
# entr / xlog1py / zeta
# ---------------------------------------------------------------------------

def entr_expr(x):
    return T.if_then_else(
        T.isnan(x),
        x,
        T.if_then_else(
            x > 0.0,
            -x * T.log(x),
            T.if_then_else(x == 0.0, 0.0, float("-inf")),
        ),
    )


def xlog1py_expr(x, y):
    return T.if_then_else(x == 0.0, 0.0, x * T.log1p(y))


_ZETA_B = (
    1.0 / 12.0,
    -1.0 / 720.0,
    1.0 / 30240.0,
    -1.0 / 1209600.0,
    1.0 / 47900160.0,
    -691.0 / 1307674368000.0,
)


def zeta_expr(s, q):
    """Hurwitz zeta sum_{k>=0} (q+k)^(-s): 8 terms + Euler-Maclaurin."""
    total = 0.0
    for k in range(8):
        total = total + T.pow(q + float(k), -s)
    t = q + 8.0
    total = total + T.pow(t, 1.0 - s) / (s - 1.0) + 0.5 * T.pow(t, -s)
    rising = s
    for r in range(1, 7):
        if r > 1:
            rising = rising * (s + float(2 * r - 3)) * (s + float(2 * r - 2))
        total = total + _ZETA_B[r - 1] * rising * T.pow(t, -(s + float(2 * r - 1)))
    return total


# ---------------------------------------------------------------------------
# Gamma family: digamma, lgamma, polygamma, mvlgamma, igamma, igammac
# ---------------------------------------------------------------------------

@T.macro
def digamma_m(x):
    y = T.alloc_var("float32")
    res = T.alloc_var("float32")
    y = x
    res = 0.0
    for k in T.serial(8):
        if y < 8.0:
            res = res - 1.0 / y
            y = y + 1.0
    inv = 1.0 / y
    inv2 = inv * inv
    asym = T.log(y) - 0.5 * inv + inv2 * (-1.0 / 12.0 + inv2 * (1.0 / 120.0 + inv2 * (-1.0 / 252.0 + inv2 * (1.0 / 240.0 + inv2 * (-1.0 / 132.0 + inv2 * (691.0 / 32760.0 - inv2 / 12.0))))))
    return res + asym


@T.macro
def lgamma_m(x):
    y = T.alloc_var("float32")
    res = T.alloc_var("float32")
    y = x
    res = 0.0
    for k in T.serial(10):
        if y < 8.0:
            res = res - T.log(y)
            y = y + 1.0
    inv = 1.0 / y
    inv2 = inv * inv
    st = (y - 0.5) * T.log(y) - y + LOG_SQRT_2PI + inv * (1.0 / 12.0 + inv2 * (-1.0 / 360.0 + inv2 * (1.0 / 1260.0 + inv2 * (-1.0 / 1680.0 + inv2 * (1.0 / 1188.0 + inv2 * (-691.0 / 360360.0))))))
    return res + st


_POLYGAMMA_B = (
    (2, 1.0 / 6.0),
    (4, -1.0 / 30.0),
    (6, 1.0 / 42.0),
    (8, -1.0 / 30.0),
    (10, 5.0 / 66.0),
    (12, -691.0 / 2730.0),
)


def make_polygamma_formula(m):
    """Build the polygamma(m, x) formula for a compile-time order m >= 0."""
    if m == 0:
        return digamma_m
    sign = -1.0 if (m % 2 == 0) else 1.0
    fact = float(math.factorial(m))
    prev = float(math.factorial(m - 1))
    # Leading 0.0 makes Horner evaluate c1*inv2 + c2*inv2^2 + ..., i.e. the
    # B_{2k} terms z^{-(m+2k)} with k = 1, 2, ... (first term z^{-(m+2)}).
    coeffs = (0.0,) + tuple(
        Bk * math.factorial(k + m - 1) / math.factorial(k)
        for (k, Bk) in _POLYGAMMA_B
    )

    @T.macro
    def polygamma_m(x):
        y = T.alloc_var("float32")
        acc = T.alloc_var("float32")
        y = x
        acc = 0.0
        for k in T.serial(10):
            if y < 10.0:
                acc = acc + fact / _pow_int(y, m + 1)
                y = y + 1.0
        inv = 1.0 / y
        inv2 = inv * inv
        bern = _horner(inv2, coeffs)
        invm = _pow_int(inv, m)
        bracket = prev * invm + 0.5 * fact * invm * inv + invm * bern
        return sign * (acc + bracket)

    return polygamma_m


def make_mvlgamma_formula(p):
    """Build the multivariate log-gamma formula for compile-time p in 1..4."""
    const = p * (p - 1) / 4.0 * math.log(math.pi)
    if p == 1:
        @T.macro
        def mvlgamma_m(x):
            return lgamma_m(x) + const
    elif p == 2:
        @T.macro
        def mvlgamma_m(x):
            return lgamma_m(x) + lgamma_m(x - 0.5) + const
    elif p == 3:
        @T.macro
        def mvlgamma_m(x):
            return lgamma_m(x) + lgamma_m(x - 0.5) + lgamma_m(x - 1.0) + const
    elif p == 4:
        @T.macro
        def mvlgamma_m(x):
            return lgamma_m(x) + lgamma_m(x - 0.5) + lgamma_m(x - 1.0) + lgamma_m(x - 1.5) + const
    else:
        raise ValueError(f"mvlgamma formula supports p in 1..4, got {p}")
    return mvlgamma_m


@T.macro
def igamma_series_m(a, x):
    """Regularized lower incomplete gamma P(a, x) via power series."""
    lg = lgamma_m(a)
    pre = T.exp(-x + a * T.log(x) - lg)
    ap = T.alloc_var("float32")
    term = T.alloc_var("float32")
    s = T.alloc_var("float32")
    ap = a
    term = 1.0 / a
    s = term
    for n in T.serial(1, 46):
        ap = ap + 1.0
        term = term * x / ap
        s = s + term
    return pre * s


@T.macro
def igammac_cf_m(a, x):
    """Regularized upper incomplete gamma Q(a, x) via continued fraction."""
    lg = lgamma_m(a)
    pre = T.exp(-x + a * T.log(x) - lg)
    t = T.alloc_var("float32")
    t = x + 61.0 - a
    for j in T.serial(30):
        kf = T.cast(29 - j, "float32")
        ak = (kf + 1.0) * (a - (kf + 1.0))
        t = x + (2.0 * kf + 1.0) - a + ak / t
    return pre / t


@T.macro
def igamma_m(a, x):
    P = igamma_series_m(a, x)
    Q = igammac_cf_m(a, x)
    return T.if_then_else(x < a + 1.0, P, 1.0 - Q)


@T.macro
def igammac_m(a, x):
    P = igamma_series_m(a, x)
    Q = igammac_cf_m(a, x)
    return T.if_then_else(x < a + 1.0, 1.0 - P, Q)


# ---------------------------------------------------------------------------
# Classical orthogonal polynomials (integer degree n, runtime recurrence)
# ---------------------------------------------------------------------------

def recurrence_formula(first_fn, step_fn):
    """Build a macro evaluating P_n(x) for integer n with a 3-term recurrence.

    ``first_fn(x)`` gives P_1(x); ``step_fn(k, x, t0, t1)`` gives P_k from
    P_{k-2} and P_{k-1}.  Negative degrees return 0 (matches ATen).
    """

    @T.macro
    def poly_m(x, n):
        t0 = T.alloc_var("float32")
        t1 = T.alloc_var("float32")
        t2 = T.alloc_var("float32")
        nv = T.cast(n, "int32")
        t0 = 1.0
        t1 = first_fn(x)
        t2 = 1.0
        if nv < 0:
            t2 = 0.0
        elif nv == 0:
            t2 = 1.0
        elif nv == 1:
            t2 = t1
        else:
            for k in T.serial(2, nv + 1):
                t2 = step_fn(k, x, t0, t1)
                t0 = t1
                t1 = t2
        return t2

    return poly_m


def _step_cheb(k, x, t0, t1):
    return 2.0 * x * t1 - t0


def _step_shifted_cheb(k, x, t0, t1):
    z = 2.0 * x - 1.0
    return 2.0 * z * t1 - t0


def _step_hermite_h(k, x, t0, t1):
    return 2.0 * x * t1 - 2.0 * T.cast(k - 1, "float32") * t0


def _step_hermite_he(k, x, t0, t1):
    return x * t1 - T.cast(k - 1, "float32") * t0


def _step_laguerre(k, x, t0, t1):
    kf = T.cast(k, "float32")
    return ((2.0 * kf - 1.0 - x) * t1 - (kf - 1.0) * t0) / kf


def _step_legendre(k, x, t0, t1):
    kf = T.cast(k, "float32")
    return ((2.0 * kf - 1.0) * x * t1 - (kf - 1.0) * t0) / kf


def chebyshev_t_formula():
    return recurrence_formula(lambda x: x, _step_cheb)


def chebyshev_u_formula():
    return recurrence_formula(lambda x: 2.0 * x, _step_cheb)


def chebyshev_v_formula():
    return recurrence_formula(lambda x: 2.0 * x - 1.0, _step_cheb)


def chebyshev_w_formula():
    return recurrence_formula(lambda x: 2.0 * x + 1.0, _step_cheb)


def shifted_chebyshev_t_formula():
    return recurrence_formula(lambda x: 2.0 * x - 1.0, _step_shifted_cheb)


def shifted_chebyshev_u_formula():
    return recurrence_formula(lambda x: 4.0 * x - 2.0, _step_shifted_cheb)


def shifted_chebyshev_v_formula():
    return recurrence_formula(lambda x: 4.0 * x - 3.0, _step_shifted_cheb)


def shifted_chebyshev_w_formula():
    return recurrence_formula(lambda x: 4.0 * x - 1.0, _step_shifted_cheb)


def hermite_h_formula():
    return recurrence_formula(lambda x: 2.0 * x, _step_hermite_h)


def hermite_he_formula():
    return recurrence_formula(lambda x: x, _step_hermite_he)


def laguerre_l_formula():
    return recurrence_formula(lambda x: 1.0 - x, _step_laguerre)


def legendre_p_formula():
    return recurrence_formula(lambda x: x, _step_legendre)


__all__ = [
    "erfc_expr", "erfcx_expr", "erfcx_pos_expr", "erfinv_m", "ndtr_expr", "ndtri_m",
    "log_ndtr_expr", "i0_expr", "i0e_expr", "i1_expr", "i1e_expr",
    "k0_expr", "k1_expr", "scaled_k0_expr", "scaled_k1_expr",
    "j0_expr", "j1_expr", "y0_expr", "y1_expr", "spherical_bessel_j0_expr",
    "airy_ai_expr", "entr_expr", "xlog1py_expr", "zeta_expr",
    "digamma_m", "lgamma_m", "make_polygamma_formula", "make_mvlgamma_formula",
    "igamma_m", "igammac_m",
    "chebyshev_t_formula", "chebyshev_u_formula", "chebyshev_v_formula",
    "chebyshev_w_formula", "shifted_chebyshev_t_formula",
    "shifted_chebyshev_u_formula", "shifted_chebyshev_v_formula",
    "shifted_chebyshev_w_formula", "hermite_h_formula", "hermite_he_formula",
    "laguerre_l_formula", "legendre_p_formula",
]
