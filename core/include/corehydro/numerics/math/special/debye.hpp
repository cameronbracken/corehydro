// ported from: Numerics/Mathematics/Special Functions/Debye.cs @ f97fb00
//
// Order-3 and order-1 Debye functions:
//   D_n(x) = (n / x^n) * integral_0^x t^n / (e^t - 1) dt
//
// v2.3.0 sync (@ f97fb00):
// - Order-3 `debye_function(double)` replaced with 50-digit Maclaurin Horner expansion
//   on (0, 3] and exponential-sum remainder on (3, 60), with NaN -> NaN and chained
//   division by x to avoid x^3 overflow.
// - Vector overloads added for both `debye_function` and `debye_function_order_one`.
#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::math::special {

namespace detail {

// Maclaurin coefficients of D_3(x) for x^2, x^4, ..., x^52: 3 * B(2k) / ((2k + 3) * (2k)!),
// evaluated at 50 digits and rounded once to double.
inline constexpr double kDebye3SeriesCoefficients[26] = {
    0.05,                    -0.0005952380952380953,  1.1022927689594357E-05,
    -2.2546897546897547E-07, 4.8177131510464845E-09,  -1.0568380277374986E-10,
    2.3616240936502374E-12,  -5.352126783667236E-14,  1.2265802937539779E-15,
    -2.8367852589887764E-17, 6.610803394032275E-19,   -1.5504960762013913E-20,
    3.656593489271863E-22,   -8.664694284229884E-24,  2.061774956670621E-25,
    -4.924106287604745E-27,  1.1798695748228635E-28,  -2.8353807235887003E-30,
    6.831756773484179E-32,   -1.6500156388609047E-33, 3.99378117498809E-35,
    -9.68588224128696E-37,   2.3533213012984824E-38,  -5.727266513321583E-40,
    1.3959888929437818E-41,  -3.4074964046294964E-43
};

// Limit of the order-3 Debye integral: integral_0^inf t^3 / (e^t - 1) dt = pi^4 / 15.
inline constexpr double kDebye3Limit = 6.493939402266829;

// Maclaurin coefficients of D_1(x) for x^2, x^4, ..., x^24: B(2k) / ((2k + 1) * (2k)!).
inline constexpr double kDebye1SeriesCoefficients[12] = {
    2.7777777777777776e-02,  -2.7777777777777778e-04, 4.7241118669690098e-06,
    -9.1857730746619641e-08, 1.8978869988971000e-09,  -4.0647616451442256e-11,
    8.9216910204564523e-13,  -1.9939295860721074e-14, 4.5189800296199183e-16,
    -1.0356517612181247e-17, 2.3952186210261870e-19,  -5.5817858743250090e-21
};

inline constexpr int kDebyeMaximumTerms = 1000;
inline constexpr double kDebyeTermTolerance = 1E-20;

}  // namespace detail

// Computes the order-3 Debye function D_3(x). Ported from Debye.Function(double).
inline double debye_function(double x) {
    if (x < 0.0) throw std::out_of_range("debye_function: x must be positive");
    if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
    if (x == 0.0) return 1.0;

    if (x <= 3.0) {
        double z = x * x;
        double sum = 0.0;
        for (int k = 25; k >= 0; --k) {
            sum = sum * z + detail::kDebye3SeriesCoefficients[k];
        }
        return 1.0 - 0.375 * x + sum * z;
    }

    double remainder = 0.0;
    if (x < 60.0) {
        double e = std::exp(-x);
        double ek = 1.0;
        for (int k = 1; k <= detail::kDebyeMaximumTerms; ++k) {
            ek *= e;
            double kd = static_cast<double>(k);
            double term = ek * (((x / kd + 3.0 / (kd * kd)) * x + 6.0 / (kd * kd * kd)) * x +
                                6.0 / (kd * kd * kd * kd));
            remainder += term;
            if (term < 1E-18 * detail::kDebye3Limit) break;
        }
    }
    return 3.0 * (detail::kDebye3Limit - remainder) / x / x / x;
}

// Computes the order-1 Debye function D_1(x) for any real argument.
// Ported from Debye.FunctionOrderOne(double).
inline double debye_function_order_one(double x) {
    if (x == 0.0) return 1.0;
    if (x < 0.0) return debye_function_order_one(-x) - 0.5 * x;

    if (x <= 1.0) {
        const double squared = x * x;
        double power = 1.0;
        double sum = 0.0;
        for (double coefficient : detail::kDebye1SeriesCoefficients) {
            power *= squared;
            sum += coefficient * power;
        }
        return 1.0 - 0.25 * x + sum;
    }

    double remainder = 0.0;
    for (int k = 1; k <= detail::kDebyeMaximumTerms; ++k) {
        const double kd = static_cast<double>(k);
        const double term = std::exp(-kd * x) * (1.0 / kd + 1.0 / (kd * kd * x));
        remainder += term;
        if (term < detail::kDebyeTermTolerance) break;
    }
    return corehydro::numerics::kPi * corehydro::numerics::kPi / (6.0 * x) - remainder;
}

// Vector overload of debye_function (mirrors Debye.Function(IList<double>)).
inline std::vector<double> debye_function(const std::vector<double>& x) {
    std::vector<double> result(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        result[i] = debye_function(x[i]);
    }
    return result;
}

// Vector overload of debye_function_order_one (mirrors Debye.FunctionOrderOne(IList<double>)).
inline std::vector<double> debye_function_order_one(const std::vector<double>& x) {
    std::vector<double> result(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        result[i] = debye_function_order_one(x[i]);
    }
    return result;
}

}  // namespace corehydro::numerics::math::special
