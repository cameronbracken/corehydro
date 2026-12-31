// ported from: Numerics/Mathematics/Special Functions/Beta.cs @ f97fb00
//
// Beta function, Algorithm 708 BETALN/ALGDIV/BCORR log_function, regularized incomplete
// beta with BUP + BGRAT asymptotic expansion, inverse incomplete beta with underflow_root,
// reflection-loop guard and log-tail Newton refinement, AS 63 incomplete_ratio, internal
// helpers exposed for Wave 3 distributions (log_gamma_ratio, asymptotic_incomplete,
// asymptotic_minimum_shape, asymptotic_minimum_log_variable, incbcf, incbd, product_error),
// and vector overloads.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/math/special/erf.hpp"
#include "corehydro/numerics/math/special/evaluate.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::math::special {

// Alias for gamma-namespace functions used by beta (preserved for compatibility).
namespace gamma_sf = corehydro::numerics::math::special;

namespace beta {

// Constants for Algorithm 708 BGRAT asymptotic incomplete beta (exposed for StudentT).
inline constexpr double kAsymptoticMinimumShape = 15.0;
inline constexpr double asymptotic_minimum_shape = kAsymptoticMinimumShape;
inline constexpr double kAsymptoticMinimumLogVariable = -0.35667494393873238;
inline constexpr double asymptotic_minimum_log_variable = kAsymptoticMinimumLogVariable;

namespace detail {

inline constexpr double kLogMin = -745.13321910194122;
inline constexpr double kLogMax = 709.782712893384;
inline constexpr double kGammaMax = 171.62437695630271;

// Coefficients of the Stirling correction delta(x) = sum c_k / x^(2k+1), k = 0..5,
// of Algorithm 708, listed from c_5 down to c_0.
inline constexpr double kStirlingCorrection[6] = {
    -0.00165322962780713, 8.37308034031215E-4, -5.9520293135187E-4,
    7.9365066682539E-4,   -0.00277777777760991, 0.0833333333333333
};

// Computes delta(b) - delta(a + b) for b >= 8 and positive increment a (ALGDIV/BCORR).
inline double stirling_correction_difference(double b, double c, double x) {
    double x2 = x * x;
    double s3 = x + x2 + 1.0;
    double s5 = x + x2 * s3 + 1.0;
    double s7 = x + x2 * s5 + 1.0;
    double s9 = x + x2 * s7 + 1.0;
    double s11 = x + x2 * s9 + 1.0;
    double t = 1.0 / (b * b);
    const double* k = kStirlingCorrection;
    double w =
        ((((k[0] * s11 * t + k[1] * s9) * t + k[2] * s7) * t + k[3] * s5) * t + k[4] * s3) * t +
        k[5];
    return w * c / b;
}

// Computes delta(a) + delta(b) - delta(a + b) for 8 <= a <= b (routine BCORR).
inline double log_beta_stirling_correction(double a, double b) {
    double h = a / b;
    double w = stirling_correction_difference(b, h / (h + 1.0), 1.0 / (h + 1.0));
    double t = 1.0 / (a * a);
    return gamma_sf::evaluate_polynomial_rev(kStirlingCorrection, 6, t) / a + w;
}

}  // namespace detail

// Computes ln(Gamma(b) / Gamma(a + b)) for b >= 8 (routine ALGDIV of Algorithm 708).
// Ported from internal Beta.LogGammaRatio(double, double).
inline double log_gamma_ratio(double a, double b) {
    double h;
    double c;
    double x;
    double d;
    if (a > b) {
        h = b / a;
        c = 1.0 / (h + 1.0);
        x = h / (h + 1.0);
        d = a + (b - 0.5);
    } else {
        h = a / b;
        c = h / (h + 1.0);
        x = 1.0 / (h + 1.0);
        d = b + (a - 0.5);
    }

    double w = detail::stirling_correction_difference(b, c, x);
    double u = d * corehydro::numerics::log1p(a / b);
    double v = a * (std::log(b) - 1.0);
    return u > v ? w - v - u : w - u - v;
}

// Computes ln B(a, b) = ln Gamma(a) + ln Gamma(b) - ln Gamma(a + b) via Algorithm 708
// BETALN/ALGDIV/BCORR. Ported from Beta.LogFunction(double, double) @ f97fb00.
inline double log_function(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
    if (a <= 0.0 || b <= 0.0) {
        return gamma_sf::log_gamma(a) + gamma_sf::log_gamma(b) - gamma_sf::log_gamma(a + b);
    }
    if ((std::isinf(a) && a > 0.0) || (std::isinf(b) && b > 0.0)) {
        return -std::numeric_limits<double>::infinity();
    }

    double p = std::min(a, b);
    double q = std::max(a, b);

    if (p >= 8.0) {
        double w = detail::log_beta_stirling_correction(p, q);
        double h = p / q;
        double u = -(p - 0.5) * std::log(h / (h + 1.0));
        double v = q * corehydro::numerics::log1p(h);
        return u > v ? -0.5 * std::log(q) + corehydro::numerics::kLogSqrt2PI + w - v - u
                     : -0.5 * std::log(q) + corehydro::numerics::kLogSqrt2PI + w - u - v;
    }

    double log_product = 0.0;
    if (p < 1.0) {
        if (q >= 8.0) return gamma_sf::log_gamma(p) + log_gamma_ratio(p, q);
        if (q <= 2.0) {
            return gamma_sf::log_gamma(p) +
                   (gamma_sf::log_gamma(q) - gamma_sf::log_gamma(p + q));
        }
    } else if (p < 2.0) {
        if (q <= 2.0) {
            return gamma_sf::log_gamma(p) + gamma_sf::log_gamma(q) - gamma_sf::log_gamma(p + q);
        }
    } else {
        int n = static_cast<int>(p - 1.0);
        double product = 1.0;
        if (q > 1000.0) {
            for (int i = 1; i <= n; ++i) {
                p -= 1.0;
                product *= p / (p / q + 1.0);
            }
            return std::log(product) - static_cast<double>(n) * std::log(q) +
                   (gamma_sf::log_gamma(p) + log_gamma_ratio(p, q));
        }
        for (int i = 1; i <= n; ++i) {
            p -= 1.0;
            double h = p / q;
            product *= h / (h + 1.0);
        }
        log_product = std::log(product);
    }

    if (q >= 8.0) return log_product + gamma_sf::log_gamma(p) + log_gamma_ratio(p, q);

    int m = static_cast<int>(q - 1.0);
    double z = 1.0;
    for (int i = 1; i <= m; ++i) {
        q -= 1.0;
        z *= q / (p + q);
    }
    return log_product + std::log(z) +
           (gamma_sf::log_gamma(p) + (gamma_sf::log_gamma(q) - gamma_sf::log_gamma(p + q)));
}

// Complete Beta function B(a, b) = exp(ln B(a, b)). Ported from Beta.Function(double, double).
inline double function(double a, double b) { return std::exp(log_function(a, b)); }

// Returns the exact rounding error a * b - product via Dekker's two-product with scaling
// above 2^996. Ported from internal Beta.ProductError(double, double, double).
inline double product_error(double a, double b, double product) {
    constexpr double kSplitter = 134217729.0;          // 2^27 + 1
    constexpr double kLarge = 6.696928794914171E+299;  // 2^996
    constexpr double kDown = 3.725290298461914E-09;    // 2^-28
    constexpr double kUp = 268435456.0;                // 2^28
    if (std::fabs(a) > kLarge && !std::isinf(a)) {
        return kUp * product_error(a * kDown, b, product * kDown);
    }
    if (std::fabs(b) > kLarge && !std::isinf(b)) {
        return kUp * product_error(a, b * kDown, product * kDown);
    }
    double ca = kSplitter * a;
    double a_high = ca - (ca - a);
    double a_low = a - a_high;
    double cb = kSplitter * b;
    double b_high = cb - (cb - b);
    double b_low = b - b_high;
    return ((a_high * b_high - product) + a_high * b_low + a_low * b_high) + a_low * b_low;
}

// Routine BGRAT of Algorithm 708: asymptotic expansion of Ix(a, b) or ln Ix(a, b) for large
// a >= 15 and small b in (0, 1]. Ported from internal Beta.AsymptoticIncomplete.
inline double asymptotic_incomplete(double a, double b, double log_x, double log_x_low,
                                    bool logarithm) {
    double bm1 = (b - 0.5) - 0.5;
    double nu = a + 0.5 * bm1;
    double nu_low = (a - nu) + 0.5 * bm1;
    double product = nu * log_x;
    double z_high = -product;
    double z_low = -(product_error(nu, log_x, product) + nu * log_x_low + nu_low * log_x);
    if (!(z_high > 0.0)) return logarithm ? 0.0 : 1.0;

    double h = b / a;
    double log_ratio = a * corehydro::numerics::log1p_minus_x(h) +
                       (b - 0.5) * corehydro::numerics::log1p(h) -
                       b * corehydro::numerics::log1p(bm1 / (2.0 * a)) -
                       detail::stirling_correction_difference(a, h / (h + 1.0), 1.0 / (h + 1.0));

    bool half = (b == 0.5);
    double w = std::sqrt(z_high);
    double q = 0.0;
    double r = 0.0;
    double j0;
    if (half) {
        j0 = erf::kSqrtPi * erf::scaled_erfc(w) / w;
    } else {
        q = gamma_sf::upper_incomplete(b, z_high);
        r = std::exp(-z_high + b * std::log(z_high) - gamma_sf::log_gamma(b));
        if (r == 0.0) {
            double value = std::exp(log_ratio) * q;
            return logarithm ? std::log(value) : value;
        }
        j0 = q / r;
    }

    double v = 0.25 / (nu * nu);
    double t2 = 0.25 * log_x * log_x;
    double c[31]{};
    double d[31]{};
    double jn = j0;
    double sum = 0.0;
    double t = 1.0;
    double cn = 1.0;
    double n2 = 0.0;
    for (int n = 1; n <= 30; ++n) {
        double bp2n = b + n2;
        jn = (bp2n * (bp2n + 1.0) * jn + (z_high + bp2n + 1.0) * t) * v;
        n2 += 2.0;
        t *= t2;
        cn /= n2 * (n2 + 1.0);
        c[n] = cn;
        double s = 0.0;
        double coef = b - static_cast<double>(n);
        for (int i = 1; i < n; ++i) {
            s += coef * c[i] * d[n - i];
            coef += b;
        }
        d[n] = bm1 * cn + s / static_cast<double>(n);
        double dj = d[n] * jn;
        sum += dj;
        if (std::fabs(dj) <= 1E-17 * (j0 + sum)) break;
    }

    if (half) {
        double e = erf::scaled_erfc(w) + w * sum / erf::kSqrtPi;
        if (logarithm) return log_ratio - z_high - z_low + std::log(e);
        double scale = std::exp(-z_high);
        return scale == 0.0 ? 0.0 : scale * std::exp(log_ratio) * (1.0 - z_low) * e;
    }

    double result = std::exp(log_ratio) * (q + r * sum);
    return logarithm ? std::log(result) : result;
}

// Continued fraction expansion #1 for incomplete beta integral. Ported from Beta.Incbcf.
inline double incbcf(double a, double b, double x) {
    double xk, pk, pkm1, pkm2, qk, qkm1, qkm2;
    double k1, k2, k3, k4, k5, k6, k7, k8;
    double r, t, ans, thresh;
    constexpr double big = 4503599627370496.0;
    constexpr double biginv = 2.2204460492503131e-16;
    k1 = a;
    k2 = a + b;
    k3 = a;
    k4 = a + 1.0;
    k5 = 1.0;
    k6 = b - 1.0;
    k7 = k4;
    k8 = a + 2.0;
    pkm2 = 0.0;
    qkm2 = 1.0;
    pkm1 = 1.0;
    qkm1 = 1.0;
    ans = 1.0;
    r = 1.0;
    thresh = 3.0 * corehydro::numerics::kDoubleMachineEpsilon;
    for (int i = 1; i <= 300; ++i) {
        xk = -(x * k1 * k2) / (k3 * k4);
        pk = pkm1 + pkm2 * xk;
        qk = qkm1 + qkm2 * xk;
        pkm2 = pkm1;
        pkm1 = pk;
        qkm2 = qkm1;
        qkm1 = qk;
        xk = x * k5 * k6 / (k7 * k8);
        pk = pkm1 + pkm2 * xk;
        qk = qkm1 + qkm2 * xk;
        pkm2 = pkm1;
        pkm1 = pk;
        qkm2 = qkm1;
        qkm1 = qk;
        if (qk != 0.0) r = pk / qk;
        if (r != 0.0) {
            t = std::fabs((ans - r) / r);
            ans = r;
        } else {
            t = 1.0;
        }
        if (t < thresh) return ans;
        k1 += 1.0;
        k2 += 1.0;
        k3 += 2.0;
        k4 += 2.0;
        k5 += 1.0;
        k6 -= 1.0;
        k7 += 2.0;
        k8 += 2.0;
        if (std::fabs(qk) + std::fabs(pk) > big) {
            pkm2 *= biginv;
            pkm1 *= biginv;
            qkm2 *= biginv;
            qkm1 *= biginv;
        }
        if (std::fabs(qk) < biginv || std::fabs(pk) < biginv) {
            pkm2 *= big;
            pkm1 *= big;
            qkm2 *= big;
            qkm1 *= big;
        }
    }
    return ans;
}

// Continued fraction expansion #2 for incomplete beta integral. Ported from Beta.Incbd.
inline double incbd(double a, double b, double x) {
    double xk, pk, pkm1, pkm2, qk, qkm1, qkm2;
    double k1, k2, k3, k4, k5, k6, k7, k8;
    double r, t, ans, z, thresh;
    constexpr double big = 4503599627370496.0;
    constexpr double biginv = 2.2204460492503131e-16;
    k1 = a;
    k2 = b - 1.0;
    k3 = a;
    k4 = a + 1.0;
    k5 = 1.0;
    k6 = a + b;
    k7 = a + 1.0;
    k8 = a + 2.0;
    pkm2 = 0.0;
    qkm2 = 1.0;
    pkm1 = 1.0;
    qkm1 = 1.0;
    z = x / (1.0 - x);
    ans = 1.0;
    r = 1.0;
    thresh = 3.0 * corehydro::numerics::kDoubleMachineEpsilon;
    for (int i = 1; i <= 300; ++i) {
        xk = -(z * k1 * k2) / (k3 * k4);
        pk = pkm1 + pkm2 * xk;
        qk = qkm1 + qkm2 * xk;
        pkm2 = pkm1;
        pkm1 = pk;
        qkm2 = qkm1;
        qkm1 = qk;
        xk = z * k5 * k6 / (k7 * k8);
        pk = pkm1 + pkm2 * xk;
        qk = qkm1 + qkm2 * xk;
        pkm2 = pkm1;
        pkm1 = pk;
        qkm2 = qkm1;
        qkm1 = qk;
        if (qk != 0.0) r = pk / qk;
        if (r != 0.0) {
            t = std::fabs((ans - r) / r);
            ans = r;
        } else {
            t = 1.0;
        }
        if (t < thresh) return ans;
        k1 += 1.0;
        k2 -= 1.0;
        k3 += 2.0;
        k4 += 2.0;
        k5 += 1.0;
        k6 += 1.0;
        k7 += 2.0;
        k8 += 2.0;
        if (std::fabs(qk) + std::fabs(pk) > big) {
            pkm2 *= biginv;
            pkm1 *= biginv;
            qkm2 *= biginv;
            qkm1 *= biginv;
        }
        if (std::fabs(qk) < biginv || std::fabs(pk) < biginv) {
            pkm2 *= big;
            pkm1 *= big;
            qkm2 *= big;
            qkm1 *= big;
        }
    }
    return ans;
}

// Power series for incomplete beta integral. Ported from Beta.PowerSeries @ f97fb00.
inline double power_series(double a, double b, double x) {
    double s, t, u, v, n, t1, z, ai;
    ai = 1.0 / a;
    u = (1.0 - b) * x;
    v = u / (a + 1.0);
    t1 = v;
    t = u;
    n = 2.0;
    s = 0.0;
    z = corehydro::numerics::kDoubleMachineEpsilon * ai;
    while (std::fabs(v) > z) {
        u = (n - b) * x / n;
        t *= u;
        v = t / (a + n);
        s += v;
        n += 1.0;
    }
    s += t1;
    s += ai;
    u = a * std::log(x);
    if (a + b < detail::kGammaMax && std::fabs(u) < detail::kLogMax) {
        t = gamma_sf::function(a + b) / (gamma_sf::function(a) * gamma_sf::function(b));
        s = s * t * std::pow(x, a);
    } else {
        t = -log_function(a, b) + u + std::log(s);
        s = (t < detail::kLogMin) ? 0.0 : std::exp(t);
    }
    return s;
}

namespace detail {

// Compatibility forwarding wrappers for existing callers (e.g. test_fixtures.cpp).
inline double incbcf(double a, double b, double x) { return beta::incbcf(a, b, x); }
inline double incbd(double a, double b, double x) { return beta::incbd(a, b, x); }
inline double power_series(double a, double b, double x) { return beta::power_series(a, b, x); }

// Routine BUP + BGRAT of Algorithm 708 for a > 1, b in (0, 1], x >= 0.7.
inline double shifted_asymptotic_incomplete(double a, double b, double x, double log_x) {
    if (a >= kAsymptoticMinimumShape) return asymptotic_incomplete(a, b, log_x, 0.0, false);
    int n = static_cast<int>(std::ceil(kAsymptoticMinimumShape - a));
    double term = std::exp(a * log_x + b * corehydro::numerics::log1p(-x) - std::log(a) -
                           log_function(a, b));
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += term;
        term *= x * (a + b + static_cast<double>(i)) / (a + static_cast<double>(i) + 1.0);
    }
    return sum + asymptotic_incomplete(a + static_cast<double>(n), b, log_x, 0.0, false);
}

inline double underflow_root(double a, double b, double y) {
    if (y <= 0.5) {
        double log_root = (std::log(y) + std::log(a) + log_function(a, b)) / a;
        if (log_root < -708.0) return std::exp(log_root);
    }
    throw std::underflow_error("beta::incomplete_inverse: underflow");
}

}  // namespace detail

// Regularized incomplete beta function Ix(a, b). Ported from Beta.Incomplete @ f97fb00.
inline double incomplete(double a, double b, double x) {
    if (a <= 0.0) throw std::out_of_range("beta::incomplete: a must be > 0");
    if (b <= 0.0) throw std::out_of_range("beta::incomplete: b must be > 0");
    if (x == 0.0) return 0.0;
    if (x == 1.0) return 1.0;
    if (x < 0.0 || x > 1.0) throw std::out_of_range("beta::incomplete: x must be in [0,1]");
    if (std::isnan(a) || std::isnan(b) || std::isnan(x)) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    double small = std::min(a, b);
    double large = std::max(a, b);
    if (small <= 1.0 && (large >= kAsymptoticMinimumShape || (large > 1.0 && small < 0.1))) {
        if (a >= b) {
            double log_x = std::log(x);
            if (log_x >= kAsymptoticMinimumLogVariable) {
                return detail::shifted_asymptotic_incomplete(a, b, x, log_x);
            }
        } else {
            double log_complement = corehydro::numerics::log1p(-x);
            if (log_complement >= kAsymptoticMinimumLogVariable) {
                double complement =
                    detail::shifted_asymptotic_incomplete(b, a, 1.0 - x, log_complement);
                if (complement <= 0.5) return 1.0 - complement;
            }
        }
    }

    double aa, bb, t, xx, xc, w, y;
    bool flag = false;

    if (b * x <= 1.0 && x <= 0.95) {
        return power_series(a, b, x);
    }

    w = 1.0 - x;
    if (x > a / (a + b)) {
        flag = true;
        aa = b;
        bb = a;
        xc = x;
        xx = w;
    } else {
        aa = a;
        bb = b;
        xc = w;
        xx = x;
    }

    if (flag && bb * xx <= 1.0 && xx <= 0.95) {
        t = power_series(aa, bb, xx);
        t = (t <= corehydro::numerics::kDoubleMachineEpsilon)
                ? 1.0 - corehydro::numerics::kDoubleMachineEpsilon
                : 1.0 - t;
        return t;
    }

    y = xx * (aa + bb - 2.0) - (aa - 1.0);
    if (y < 0.0) {
        w = incbcf(aa, bb, xx);
    } else {
        w = incbd(aa, bb, xx) / xc;
    }

    y = aa * std::log(xx);
    t = bb * std::log(xc);
    if (aa + bb < detail::kGammaMax && std::fabs(y) < detail::kLogMax &&
        std::fabs(t) < detail::kLogMax) {
        t = std::pow(xc, bb);
        t *= std::pow(xx, aa);
        t /= aa;
        t *= w;
        t *= gamma_sf::function(aa + bb) / (gamma_sf::function(aa) * gamma_sf::function(bb));
        if (flag) {
            t = (t <= corehydro::numerics::kDoubleMachineEpsilon)
                    ? 1.0 - corehydro::numerics::kDoubleMachineEpsilon
                    : 1.0 - t;
        }
        return t;
    }

    y += t - log_function(aa, bb);
    y += std::log(w / aa);
    t = (y < detail::kLogMin) ? 0.0 : std::exp(y);
    if (flag) {
        t = (t <= corehydro::numerics::kDoubleMachineEpsilon)
                ? 1.0 - corehydro::numerics::kDoubleMachineEpsilon
                : 1.0 - t;
    }
    return t;
}

namespace detail {

// Refines a root of Ix(a, b) = y by Newton's method on the logarithm of the smaller tail.
// Ported from private Beta.RefineIncompleteInverse @ f97fb00.
inline double refine_incomplete_inverse(double a, double b, double y, double x) {
    if (!(x > 0.0 && x < 1.0)) return x;
    bool lower = y <= 0.5;
    double log_target = lower ? std::log(y) : corehydro::numerics::log1p(-y);
    double log_beta = log_function(a, b);
    double current = x;
    for (int i = 0; i < 20; ++i) {
        double log_density = (a - 1.0) * std::log(current) +
                             (b - 1.0) * corehydro::numerics::log1p(-current) - log_beta;
        double tail =
            lower ? incomplete(a, b, current)
                  : ((current >= 0.5 || log_density < 0.0) ? incomplete(b, a, 1.0 - current)
                                                           : 1.0 - incomplete(a, b, current));
        if (!(tail > 0.0)) return i == 0 ? x : current;
        double g = std::log(tail) - log_target;
        double step = g * std::exp(std::log(tail) - log_density);
        if (!lower) step = -step;
        if (std::isnan(step) || std::isinf(step)) return i == 0 ? x : current;
        bool small_step =
            std::fabs(step) < 64.0 * corehydro::numerics::kDoubleMachineEpsilon * current;
        if (small_step || std::fabs(g) <= 1E-13) {
            if (i == 0) return x;
            return small_step ? current - step : current;
        }
        double next = current - step;
        while (!(next > 0.0 && next < 1.0)) {
            step *= 0.5;
            next = current - step;
        }
        current = next;
    }
    return current;
}

}  // namespace detail

// Inverse regularized incomplete beta integral. Ported from Beta.IncompleteInverse @ f97fb00.
inline double incomplete_inverse(double aa, double bb, double yy0) {
    if (std::isnan(aa) || std::isnan(bb) || std::isnan(yy0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (yy0 <= 0.0) return 0.0;
    if (yy0 >= 1.0) return 1.0;

    double a, b, y0, d, y, x, x0, x1, lgm, yp, di, dithresh, yl, yh;
    int i, dir;
    bool nflg, rflg;

    if (aa <= 1.0 || bb <= 1.0) {
        nflg = true;
        dithresh = 4.0 * corehydro::numerics::kDoubleMachineEpsilon;
        rflg = false;
        a = aa;
        b = bb;
        y0 = yy0;
        x = a / (a + b);
        y = incomplete(a, b, x);
        goto ihalve;
    } else {
        nflg = false;
        dithresh = 0.0001;
    }

    yp = -corehydro::numerics::math::special::detail::normal_standard_z(yy0);
    if (yy0 > 0.5) {
        rflg = true;
        a = bb;
        b = aa;
        y0 = 1.0 - yy0;
        yp = -yp;
    } else {
        rflg = false;
        a = aa;
        b = bb;
        y0 = yy0;
    }

    lgm = (yp * yp - 3.0) / 6.0;
    x0 = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
    y = yp * std::sqrt(x0 + lgm) / x0 -
        (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (lgm + 5.0 / 6.0 - 2.0 / (3.0 * x0));
    y = 2.0 * y;
    if (y < detail::kLogMin) {
        return detail::underflow_root(aa, bb, yy0);
    }

    x = a / (a + b * std::exp(y));
    y = incomplete(a, b, x);
    yp = (y - y0) / y0;
    if (std::fabs(yp) < 0.01) goto newt;

ihalve:
    x0 = 0.0;
    yl = 0.0;
    x1 = 1.0;
    yh = 1.0;
    di = 0.5;
    dir = 0;
    for (i = 0; i < 400; ++i) {
        if (i != 0) {
            x = x0 + di * (x1 - x0);
            if (x == 1.0) x = 1.0 - corehydro::numerics::kDoubleMachineEpsilon;
            y = incomplete(a, b, x);
            yp = (x1 - x0) / (x1 + x0);
            if (std::fabs(yp) < dithresh) {
                x0 = x;
                goto newt;
            }
        }
        if (y < y0) {
            x0 = x;
            yl = y;
            if (dir < 0) {
                dir = 0;
                di = 0.5;
            } else if (dir > 1) {
                di = 0.5 * di + 0.5;
            } else {
                di = (y0 - y) / (yh - yl);
            }
            dir += 1;
            if (x0 > 0.75 && 1.0 - y0 < 1.0) {
                if (rflg) {
                    rflg = false;
                    a = aa;
                    b = bb;
                    y0 = yy0;
                } else {
                    rflg = true;
                    a = bb;
                    b = aa;
                    y0 = 1.0 - yy0;
                }
                x = 1.0 - x;
                y = incomplete(a, b, x);
                goto ihalve;
            }
        } else {
            x1 = x;
            if (rflg && x1 < corehydro::numerics::kDoubleMachineEpsilon) {
                x0 = 0.0;
                goto done;
            }
            yh = y;
            if (dir > 0) {
                dir = 0;
                di = 0.5;
            } else if (dir < -1) {
                di = 0.5 * di;
            } else {
                di = (y - y0) / (yh - yl);
            }
            dir -= 1;
        }
    }

    if (x0 >= 1.0) {
        x0 = 1.0 - corehydro::numerics::kDoubleMachineEpsilon;
        goto done;
    }
    if (x == 0.0) return detail::underflow_root(aa, bb, yy0);

newt:
    if (nflg) goto done;
    x0 = x;
    lgm = -log_function(a, b);
    for (i = 0; i < 10; ++i) {
        if (i != 0) y = incomplete(a, b, x0);
        d = (a - 1.0) * std::log(x0) + (b - 1.0) * std::log(1.0 - x0) + lgm;
        if (d < detail::kLogMin) return detail::underflow_root(aa, bb, yy0);
        d = std::exp(d);
        d = (y - y0) / d;
        x = x0;
        x0 -= d;
        if (x0 <= 0.0) return detail::underflow_root(aa, bb, yy0);
        if (x0 >= 1.0) {
            x0 = 1.0 - corehydro::numerics::kDoubleMachineEpsilon;
            goto done;
        }
        if (std::fabs(d / x0) < 64.0 * corehydro::numerics::kDoubleMachineEpsilon) goto done;
    }

done:
    if (rflg) {
        constexpr double kDenormMin = std::numeric_limits<double>::denorm_min();
        if (x0 <= kDenormMin) {
            x0 = 1.0 - kDenormMin;
        } else {
            x0 = 1.0 - x0;
        }
    }
    return y0 > 0.5 ? detail::refine_incomplete_inverse(aa, bb, yy0, x0) : x0;
}

// Incomplete beta function ratio (Algorithm AS 63).
// Ported from Beta.IncompleteRatio(double, double, double, double).
inline double incomplete_ratio(double x, double p, double q, double log_beta) {
    constexpr double kAcu = 0.000000000000001;
    if (p <= 0.0 || q <= 0.0) {
        throw std::out_of_range("beta::incomplete_ratio: p and q must be positive");
    }
    if (x < 0.0 || x > 1.0) {
        throw std::out_of_range("beta::incomplete_ratio: x must be in [0, 1]");
    }
    if (std::isnan(x) || std::isnan(p) || std::isnan(q)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x == 0.0 || x == 1.0) return x;

    double psq = p + q;
    double cx = 1.0 - x;
    double xx;
    double pp;
    double qq;
    bool indx;
    if (p < psq * x) {
        xx = cx;
        cx = x;
        pp = q;
        qq = p;
        indx = true;
    } else {
        xx = x;
        pp = p;
        qq = q;
        indx = false;
    }

    double term = 1.0;
    double ai = 1.0;
    double b = 1.0;
    const double ns_raw = qq + cx * psq;
    if (!std::isfinite(ns_raw) ||
        ns_raw > static_cast<double>(std::numeric_limits<int>::max())) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    int ns = static_cast<int>(ns_raw);

    double rx = xx / cx;
    double temp = qq - ai;
    if (ns == 0) rx = xx;
    rx = xx / cx;
three:
    temp = qq - ai;
    if (ns == 0) rx = xx;
four:
    term = term * temp * rx / (pp + ai);
    b += term;
    temp = std::fabs(term);
    if (temp <= kAcu && temp <= kAcu * b) goto five;
    ai += 1.0;
    ns -= 1;
    if (ns >= 0) goto three;
    temp = psq;
    psq += 1.0;
    goto four;

five:
    b = b * std::exp(pp * std::log(xx) + (qq - 1.0) * std::log(cx) - log_beta) / pp;
    if (indx) b = 1.0 - b;
    return b;
}

// Vector overloads (mirroring Beta.cs #region List Overloads).
inline std::vector<double> function(const std::vector<double>& a, const std::vector<double>& b) {
    if (b.size() != a.size()) {
        throw std::invalid_argument("beta::function: lists must have the same number of values");
    }
    std::vector<double> r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = function(a[i], b[i]);
    return r;
}

inline std::vector<double> log_function(const std::vector<double>& a,
                                        const std::vector<double>& b) {
    if (b.size() != a.size()) {
        throw std::invalid_argument(
            "beta::log_function: lists must have the same number of values");
    }
    std::vector<double> r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = log_function(a[i], b[i]);
    return r;
}

inline std::vector<double> incomplete(const std::vector<double>& a, const std::vector<double>& b,
                                      const std::vector<double>& x) {
    if (b.size() != a.size() || x.size() != a.size()) {
        throw std::invalid_argument("beta::incomplete: lists must have the same number of values");
    }
    std::vector<double> r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = incomplete(a[i], b[i], x[i]);
    return r;
}

inline std::vector<double> incbcf(const std::vector<double>& a, const std::vector<double>& b,
                                  const std::vector<double>& x) {
    if (b.size() != a.size() || x.size() != a.size()) {
        throw std::invalid_argument("beta::incbcf: lists must have the same number of values");
    }
    std::vector<double> r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = incbcf(a[i], b[i], x[i]);
    return r;
}

inline std::vector<double> incbd(const std::vector<double>& a, const std::vector<double>& b,
                                 const std::vector<double>& x) {
    if (b.size() != a.size() || x.size() != a.size()) {
        throw std::invalid_argument("beta::incbd: lists must have the same number of values");
    }
    std::vector<double> r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = incbd(a[i], b[i], x[i]);
    return r;
}

inline std::vector<double> incomplete_inverse(const std::vector<double>& aa,
                                              const std::vector<double>& bb,
                                              const std::vector<double>& yy0) {
    if (bb.size() != aa.size() || yy0.size() != aa.size()) {
        throw std::invalid_argument(
            "beta::incomplete_inverse: lists must have the same number of values");
    }
    std::vector<double> r(aa.size());
    for (std::size_t i = 0; i < aa.size(); ++i) r[i] = incomplete_inverse(aa[i], bb[i], yy0[i]);
    return r;
}

inline std::vector<double> power_series(const std::vector<double>& a, const std::vector<double>& b,
                                        const std::vector<double>& x) {
    if (b.size() != a.size() || x.size() != a.size()) {
        throw std::invalid_argument(
            "beta::power_series: lists must have the same number of values");
    }
    std::vector<double> r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = power_series(a[i], b[i], x[i]);
    return r;
}

inline std::vector<double> incomplete_ratio(const std::vector<double>& x,
                                            const std::vector<double>& p,
                                            const std::vector<double>& q,
                                            const std::vector<double>& log_beta) {
    if (p.size() != x.size() || q.size() != x.size() || log_beta.size() != x.size()) {
        throw std::invalid_argument(
            "beta::incomplete_ratio: lists must have the same number of values");
    }
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        r[i] = incomplete_ratio(x[i], p[i], q[i], log_beta[i]);
    }
    return r;
}

}  // namespace beta

}  // namespace corehydro::numerics::math::special
