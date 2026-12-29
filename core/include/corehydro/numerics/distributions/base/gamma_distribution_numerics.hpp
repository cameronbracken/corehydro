// ported from: Numerics/Distributions/Univariate/Base/GammaDistributionNumerics.cs @ f97fb00
//
// Gamma log-tail, log-density, and quantile shape derivative helpers for univariate distributions.
// v2.3.0 sync (@ f97fb00): delegates gamma_log_cdf / gamma_log_survival to
// math::special::log_incomplete_ratio and gamma_quantile_shape_derivative to
// math::special::log_incomplete_ratio + math::special::log_incomplete_factor; keeps
// gamma_log_kernel separate (using tools::log1p_minus_x and math::special::stirling_remainder)
// because it defines the gamma-family density reference values. Thin backward-compatibility
// wrappers (gamma_inverse_cdf, accurate_trigamma, log1p_minus_x, log_gamma_one_plus,
// zeta_integer) delegate to Wave 1-2 gamma.hpp / tools.hpp so downstream callers and existing
// tests continue compiling unchanged.
#pragma once
#include <cmath>
#include <limits>
#include <stdexcept>

#include "corehydro/numerics/distributions/base/distribution_numerics.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions::distribution_numerics {

namespace detail {

inline void validate_gamma_shape(double shape) {
    if (!(shape > 0.0) || !finite(shape))
        throw std::out_of_range("Gamma shape must be positive and finite.");
}

// Log(x^a exp(-x) / Gamma(a)) without subtracting large near-equal terms.
// Kept separate from Gamma::log_incomplete_factor (different branch split a < 16 vs a <= 20,
// |delta| < 0.25 vs x >= a/2) because this kernel defines gamma-family density reference values.
inline double gamma_log_kernel(double a, double x) {
    if (a < 16.0) return a * std::log(x) - x - math::special::log_gamma(a);
    const double delta = (x - a) / a;
    const double deviance = std::fabs(delta) < 0.25
                                ? a * corehydro::numerics::log1p_minus_x(delta)
                                : a * (std::log(x) - std::log(a)) - (x - a);
    return deviance + 0.5 * std::log(a) - kLogSqrt2PI - math::special::stirling_remainder(a);
}

inline double gamma_log_tail_value(double a, double x, bool upper) {
    validate_gamma_shape(a);
    if (std::isnan(x)) return x;
    if (x <= 0.0) return upper ? 0.0 : -std::numeric_limits<double>::infinity();
    if (x == std::numeric_limits<double>::infinity())
        return upper ? -std::numeric_limits<double>::infinity() : 0.0;
    return math::special::log_incomplete_ratio(a, x, upper);
}

}  // namespace detail

inline double gamma_log_cdf(double shape, double x) {
    return detail::gamma_log_tail_value(shape, x, false);
}

inline double gamma_log_survival(double shape, double x) {
    return detail::gamma_log_tail_value(shape, x, true);
}

inline double gamma_log_density(double shape, double x) {
    detail::validate_gamma_shape(shape);
    if (std::isnan(x)) return x;
    if (x < 0.0 || x == std::numeric_limits<double>::infinity())
        return -std::numeric_limits<double>::infinity();
    if (x == 0.0)
        return shape == 1.0 ? 0.0
                            : (shape < 1.0 ? std::numeric_limits<double>::infinity()
                                           : -std::numeric_limits<double>::infinity());
    return shape == 1.0 ? -x : detail::gamma_log_kernel(shape, x) - std::log(x);
}

inline double gamma_quantile_shape_derivative(double shape, double unit_quantile) {
    detail::validate_gamma_shape(shape);
    if (unit_quantile == 0.0) return 0.0;
    if (!(unit_quantile > 0.0) || !finite(unit_quantile))
        throw std::out_of_range("unit quantile must be positive and finite");
    const bool upper = unit_quantile >= shape;
    double derivative = 0.0;
    const double log_val =
        math::special::log_incomplete_ratio(shape, unit_quantile, upper, derivative);
    if (derivative == 0.0) return 0.0;
    return (upper ? std::copysign(1.0, derivative) : -std::copysign(1.0, derivative)) *
           std::exp(std::log(std::fabs(derivative)) + log_val -
                    (math::special::log_incomplete_factor(shape, unit_quantile) -
                     std::log(unit_quantile)));
}

// Backward-compatible wrappers delegating to Wave 1-2 gamma.hpp / tools.hpp.
inline double accurate_trigamma(double shape) {
    detail::validate_gamma_shape(shape);
    double sum = 0.0;
    while (shape < 32.0) {
        const double inverse = 1.0 / shape;
        sum += inverse * inverse;
        shape += 1.0;
    }
    const double r = 1.0 / shape;
    const double s = r * r;
    return sum + r + 0.5 * s +
           r * s *
               (1.0 / 6.0 +
                s * (-1.0 / 30.0 +
                     s * (1.0 / 42.0 +
                          s * (-1.0 / 30.0 + s * (5.0 / 66.0 - s * 691.0 / 2730.0)))));
}

inline double gamma_inverse_cdf(double shape, double probability, bool upper_tail = false) {
    detail::validate_gamma_shape(shape);
    if (!(probability >= 0.0 && probability <= 1.0))
        throw std::out_of_range("probability outside closed unit interval");
    return math::special::inverse_incomplete_ratio(shape, probability, upper_tail);
}

inline double log1p_minus_x(double x) { return corehydro::numerics::log1p_minus_x(x); }
inline double log_gamma_one_plus(double a) { return math::special::log_gamma_one_plus(a); }
inline double zeta_integer(int n) { return math::special::zeta_integer(n); }

}  // namespace corehydro::numerics::distributions::distribution_numerics
