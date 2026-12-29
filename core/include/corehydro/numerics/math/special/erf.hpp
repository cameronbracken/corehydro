// ported from: Numerics/Mathematics/Special Functions/Erf.cs @ f97fb00
//
// Error function, complementary error function (Schonfelder Chebyshev + Cody split),
// inverse error function (Halley refinement), inverse complementary error function,
// exposed internal Cody/Schonfelder helpers for Normal and MultivariateNormal, and
// vector overloads.
#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/math/special/evaluate.hpp"
#include "corehydro/numerics/tools.hpp"

// Forward declaration satisfied by gamma.hpp included at the bottom of this header.
namespace corehydro::numerics::math::special {
inline double lower_incomplete(double a, double x);
}  // namespace corehydro::numerics::math::special

namespace corehydro::numerics::math::special::erf {

// 2 / sqrt(pi), the slope of erf at the origin.
inline constexpr double kTwoOverSqrtPi = 1.1283791670955126;

// 2^-27, below which erfc(x) = 1 - 2x / sqrt(pi) to double precision.
inline constexpr double kTaylorLimit = 7.450580596923828E-09;
inline constexpr double taylor_limit = kTaylorLimit;

// Argument above which erfc(x) underflows to zero in binary64.
inline constexpr double kErfcUnderflow = 27.3;

// Argument from which scaled_erfc switches to the asymptotic polynomial in 1 / x^2.
inline constexpr double kScaledErfcSplit = 3.0;
inline constexpr double scaled_erfc_split = kScaledErfcSplit;

// sqrt(pi).
inline constexpr double kSqrtPi = 1.7724538509055160273;
inline constexpr double sqrt_pi = kSqrtPi;

// Number of Chebyshev terms summed by scaled_erfc on [0, 3).
inline constexpr int kScaledErfcTerms = 27;

// Chebyshev coefficients of Schonfelder (1978) for erfcx(x) = exp(x^2) erfc(x)
// in t = (8x - 30) / (4x + 15) (44 coefficients; MultivariateNormal uses the first 25).
inline constexpr std::size_t kScaledErfcCoefficientsSize = 44;
inline constexpr double kScaledErfcCoefficients[44] = {
    6.10143081923200417926465815756E-1,
    -4.34841272712577471828182820888E-1,
    1.76351193643605501125840298123E-1,
    -6.0710795609249414860051215825E-2,
    1.7712068995694114486147141191E-2,
    -4.321119385567293818599864968E-3,
    8.54216676887098678819832055E-4,
    -1.27155090609162742628893940E-4,
    1.1248167243671189468847072E-5,
    3.13063885421820972630152E-7,
    -2.70988068537762022009086E-7,
    3.0737622701407688440959E-8,
    2.515620384817622937314E-9,
    -1.028929921320319127590E-9,
    2.9944052119949939363E-11,
    2.6051789687266936290E-11,
    -2.634839924171969386E-12,
    -6.43404509890636443E-13,
    1.12457401801663447E-13,
    1.7281533389986098E-14,
    -4.264101694942375E-15,
    -5.45371977880191E-16,
    1.58697607761671E-16,
    2.0899837844334E-17,
    -5.900526869409E-18,
    -9.41893387554E-19,
    2.14977356470E-19,
    4.6660985008E-20,
    -7.243011862E-21,
    -2.387966824E-21,
    1.91177535E-22,
    1.20482568E-22,
    -6.72377E-25,
    -5.747997E-24,
    -4.28493E-25,
    2.44856E-25,
    4.3793E-26,
    -8.151E-27,
    -3.089E-27,
    9.3E-29,
    1.74E-28,
    1.6E-29,
    -8.0E-30,
    -2.0E-30
};

inline const double* scaled_erfc_coefficients() { return kScaledErfcCoefficients; }

namespace detail {

// Coefficients of g(s) = sqrt(pi) x erfcx(x) in powers of s = 1 / x^2, highest degree first.
inline constexpr double kScaledErfcAsymptoticCoefficients[22] = {
    -12407552698613.125,
    16137455100736.809,
    -9905325518072.896,
    3825478120604.5835,
    -1046965049244.0111,
    217275927511.00812,
    -35847526752.09136,
    4893068876.67497,
    -575171732.2155399,
    60945642.98519396,
    -6139944.585513929,
    622665.1497328572,
    -66909.49745838967,
    7910.721267393985,
    -1055.6366634952337,
    162.42074314166672,
    -29.531241309060057,
    6.562499954955915,
    -1.874999999855718,
    0.7499999999997532,
    -0.49999999999999983,
    1.0
};

inline double r8poly_value(int n, const double a[], double x) {
    double v = 0.0;
    for (int i = n - 1; 0 <= i; --i) v = v * x + a[i];
    return v;
}

// Mirrors Normal.StandardZ (validates [0, 1], maps 0 -> denorm_min, 1 -> 1 - denorm_min,
// propagates NaN, then evaluates Wichura AS241 r8_normal_01_cdf_inverse).
inline double standard_z(double p) {
    if (p < 0.0 || p > 1.0) {
        throw std::out_of_range("standard_z: probability must be between 0 and 1");
    }
    if (p == 0.0) {
        p = std::numeric_limits<double>::denorm_min();
    } else if (p == 1.0) {
        p = 1.0 - std::numeric_limits<double>::denorm_min();
    }

    static constexpr double a[8] = {3.3871328727963666080,    1.3314166789178437745e+2,
                                    1.9715909503065514427e+3, 1.3731693765509461125e+4,
                                    4.5921953931549871457e+4, 6.7265770927008700853e+4,
                                    3.3430575583588128105e+4, 2.5090809287301226727e+3};
    static constexpr double b[8] = {1.0,                      4.2313330701600911252e+1,
                                    6.8718700749205790830e+2, 5.3941960214247511077e+3,
                                    2.1213794301586595867e+4, 3.9307895800092710610e+4,
                                    2.8729085735721942674e+4, 5.2264952788528545610e+3};
    static constexpr double c[8] = {1.42343711074968357734,    4.63033784615654529590,
                                    5.76949722146069140550,    3.64784832476320460504,
                                    1.27045825245236838258,    2.41780725177450611770e-1,
                                    2.27238449892691845833e-2, 7.74545014278341407640e-4};
    static constexpr double d[8] = {1.0,                       2.05319162663775882187,
                                    1.67638483018380384940,    6.89767334985100004550e-1,
                                    1.48103976427480074590e-1, 1.51986665636164571966e-2,
                                    5.47593808499534494600e-4, 1.05075007164441684324e-9};
    static constexpr double e[8] = {6.65790464350110377720,    5.46378491116411436990,
                                    1.78482653991729133580,    2.96560571828504891230e-1,
                                    2.65321895265761230930e-2, 1.24266094738807843860e-3,
                                    2.71155556874348757815e-5, 2.01033439929228813265e-7};
    static constexpr double f[8] = {1.0,                       5.99832206555887937690e-1,
                                    1.36929880922735805310e-1, 1.48753612908506148525e-2,
                                    7.86869131145613259100e-4, 1.84631831751005468180e-5,
                                    1.42151175831644588870e-7, 2.04426310338993978564e-15};
    if (p <= 0.0) return -std::numeric_limits<double>::infinity();
    if (1.0 <= p) return std::numeric_limits<double>::infinity();
    double q = p - 0.5;
    double r;
    double value;
    if (std::fabs(q) <= 0.425) {
        r = 0.180625 - q * q;
        value = q * r8poly_value(8, a, r) / r8poly_value(8, b, r);
    } else {
        r = q < 0.0 ? p : 1.0 - p;
        r = std::sqrt(-std::log(r));
        if (r <= 5.0) {
            r = r - 1.6;
            value = r8poly_value(8, c, r) / r8poly_value(8, d, r);
        } else {
            r = r - 5.0;
            value = r8poly_value(8, e, r) / r8poly_value(8, f, r);
        }
        if (q < 0.0) value = -value;
    }
    return value;
}

}  // namespace detail

// Returns exp(-scale * x^2) for 0 <= x < 64 and scale = 1 or 0.5 without the rounding error
// of x^2 (Cody 1969 split). Ported from Erf.ExpNegativeScaledSquare.
inline double exp_negative_scaled_square(double x, double scale) {
    constexpr double kSplit = 1048576.0;
    double h = std::trunc(x * kSplit) / kSplit;
    double v = -scale * ((x - h) * (x + h));
    return std::exp(-scale * (h * h)) * (1.0 + v * (1.0 + v * (0.5 + v / 6.0)));
}

// Returns g(s) = sqrt(pi) * x * erfcx(x) at s = 1 / x^2 for x >= 3.
// Ported from Erf.ScaledErfcAsymptotic.
inline double scaled_erfc_asymptotic(double s) {
    double v = detail::kScaledErfcAsymptoticCoefficients[0];
    for (std::size_t i = 1; i < 22; ++i) {
        v = v * s + detail::kScaledErfcAsymptoticCoefficients[i];
    }
    return v;
}

// Returns erfcx(x) = exp(x^2) erfc(x) for finite x >= 0. Ported from Erf.ScaledErfc.
inline double scaled_erfc(double x) {
    if (x >= kScaledErfcSplit) {
        return scaled_erfc_asymptotic(1.0 / (x * x)) / (x * kSqrtPi);
    }
    double t = (8.0 * x - 30.0) / (4.0 * x + 15.0);
    return corehydro::numerics::math::special::chebyshev(
        kScaledErfcCoefficients, kScaledErfcCoefficientsSize, t, kScaledErfcTerms);
}

// Computes the error function erf(x). Ported from Erf.Function(double).
inline double function(double x) {
    if (std::fabs(x) < 1E-8) {
        return kTwoOverSqrtPi * x;
    }
    if (x < 0.0) {
        return -corehydro::numerics::math::special::lower_incomplete(0.5, x * x);
    }
    return corehydro::numerics::math::special::lower_incomplete(0.5, x * x);
}

// Computes the complementary error function erfc(x). Ported from Erf.Erfc(double).
inline double erfc(double x) {
    if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
    double ax = std::fabs(x);
    double tail;
    if (ax < kTaylorLimit)
        tail = 1.0 - kTwoOverSqrtPi * ax;
    else if (ax >= kErfcUnderflow)
        tail = 0.0;
    else
        tail = exp_negative_scaled_square(ax, 1.0) * scaled_erfc(ax);
    return x < 0.0 ? 2.0 - tail : tail;
}

// Computes the inverse complementary error function erfc^-1(y).
// Ported from Erf.InverseErfc(double).
inline double inverse_erfc(double y) {
    return -detail::standard_z(0.5 * y) / corehydro::numerics::kSqrt2;
}

// Computes the inverse error function erf^-1(y) with Halley refinement for |y| < 0.5.
// Ported from Erf.InverseErf(double).
inline double inverse_erf(double y) {
    if (std::isnan(y)) return std::numeric_limits<double>::quiet_NaN();
    double ay = std::fabs(y);
    double r;
    if (ay == 1.0) {
        r = std::numeric_limits<double>::infinity();
    } else if (ay >= 0.5) {
        r = inverse_erfc(1.0 - ay);
    } else {
        r = detail::standard_z(0.5 * ay + 0.5) * corehydro::numerics::kSqrt2 / 2.0;
        for (int i = 0; i < 2; ++i) {
            double u = (function(r) - ay) / (kTwoOverSqrtPi * std::exp(-r * r));
            r -= u / (1.0 + r * u);
        }
    }
    return y < 0.0 ? -r : r;
}

// Vector overloads (mirroring Erf.cs #region List Overloads).
inline std::vector<double> function(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = function(x[i]);
    return r;
}

inline std::vector<double> erfc(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = erfc(x[i]);
    return r;
}

inline std::vector<double> inverse_erf(const std::vector<double>& y) {
    std::vector<double> r(y.size());
    for (std::size_t i = 0; i < y.size(); ++i) r[i] = inverse_erf(y[i]);
    return r;
}

inline std::vector<double> inverse_erfc(const std::vector<double>& y) {
    std::vector<double> r(y.size());
    for (std::size_t i = 0; i < y.size(); ++i) r[i] = inverse_erfc(y[i]);
    return r;
}

}  // namespace corehydro::numerics::math::special::erf

#include "corehydro/numerics/math/special/gamma.hpp"
