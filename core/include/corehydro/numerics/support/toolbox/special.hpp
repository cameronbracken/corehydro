// corehydro ADDITION -- toolbox group header, no upstream C# counterpart.
//
// Holds the `special` group's dispatch arms over debye_function, polynomial and Chebyshev
// evaluation (evaluate.hpp), exponentially scaled modified Bessel functions (bessel_i0e,
// bessel_i1e), log-beta (beta_log), and numerical stability primitives from tools.hpp
// (compensated_sum, log_sum_exp, log_sum_exp_axis, hypot, log1p, expm1).
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/math/special/bessel.hpp"
#include "corehydro/numerics/math/special/beta.hpp"
#include "corehydro/numerics/math/special/debye.hpp"
#include "corehydro/numerics/math/special/evaluate.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/support/toolbox/common.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::support::detail {

// debye (data [x]) -> Debye function values per x.
// polynomial / polynomial_rev / polynomial_rev_1 / chebyshev (data [coefficients, x]) -> values
// per x evaluated with shared `coefficients`; `polynomial_rev` reads optional int `n`,
// `chebyshev` reads optional int `terms`.
// bessel_i0e / bessel_i1e / log1p / expm1 (data [x]) -> vectorized per x.
// beta_log / hypot (data [a, b]) -> vectorized elementwise over equal-length [a, b].
// compensated_sum (data [x], optional bool `kahan`) -> scalar.
// log_sum_exp (data [x]) -> scalar.
// log_sum_exp_axis (data [matrix_flat], options {rows, cols, axis}) -> vector across axis 0/1.
inline ToolboxResult run_special(const std::string& method,
                                 const std::vector<std::vector<double>>& data,
                                 const JsonValue& options) {
    namespace sp = corehydro::numerics::math::special;

    if (method == "debye") {
        ToolboxResult r;
        for (double x : data_at(data, 0, "special", method))
            r.values.push_back(sp::debye_function(x));
        return r;
    }

    if (method == "polynomial" || method == "polynomial_rev" || method == "polynomial_rev_1" ||
        method == "chebyshev") {
        const std::vector<double>& coefficients = data_at(data, 0, "special", method);
        const std::vector<double>& xs = data_at(data, 1, "special", method);
        ToolboxResult r;
        r.values.reserve(xs.size());
        if (method == "polynomial") {
            for (double x : xs) r.values.push_back(sp::evaluate_polynomial(coefficients, x));
        } else if (method == "polynomial_rev") {
            int n = options.value_or("n", -1);
            for (double x : xs)
                r.values.push_back(sp::evaluate_polynomial_rev(coefficients, x, n));
        } else if (method == "polynomial_rev_1") {
            for (double x : xs)
                r.values.push_back(sp::evaluate_polynomial_rev_1(coefficients, x));
        } else {
            if (options.contains("terms") && !options.at("terms").is_null()) {
                int terms = options.at("terms").as_int();
                for (double x : xs)
                    r.values.push_back(sp::evaluate_chebyshev(coefficients, x, terms));
            } else {
                for (double x : xs) r.values.push_back(sp::evaluate_chebyshev(coefficients, x));
            }
        }
        return r;
    }

    if (method == "bessel_i0e") {
        ToolboxResult r;
        r.values = sp::bessel::i0e(data_at(data, 0, "special", method));
        return r;
    }

    if (method == "bessel_i1e") {
        ToolboxResult r;
        r.values = sp::bessel::i1e(data_at(data, 0, "special", method));
        return r;
    }

    if (method == "beta_log") {
        const std::vector<double>& a = data_at(data, 0, "special", method);
        const std::vector<double>& b = data_at(data, 1, "special", method);
        ToolboxResult r;
        r.values = sp::beta::log_function(a, b);
        return r;
    }

    if (method == "beta_incomplete") {
        const std::vector<double>& a = data_at(data, 0, "special", method);
        const std::vector<double>& b = data_at(data, 1, "special", method);
        const std::vector<double>& x = data_at(data, 2, "special", method);
        ToolboxResult r;
        r.values = sp::beta::incomplete(a, b, x);
        return r;
    }

    if (method == "beta_incomplete_inverse") {
        const std::vector<double>& a = data_at(data, 0, "special", method);
        const std::vector<double>& b = data_at(data, 1, "special", method);
        const std::vector<double>& y = data_at(data, 2, "special", method);
        ToolboxResult r;
        r.values = sp::beta::incomplete_inverse(a, b, y);
        return r;
    }

    if (method == "gamma") {
        ToolboxResult r;
        r.values = sp::function(data_at(data, 0, "special", method));
        return r;
    }

    if (method == "log_gamma") {
        ToolboxResult r;
        r.values = sp::log_gamma(data_at(data, 0, "special", method));
        return r;
    }

    if (method == "digamma") {
        ToolboxResult r;
        r.values = sp::digamma(data_at(data, 0, "special", method));
        return r;
    }

    if (method == "trigamma") {
        ToolboxResult r;
        r.values = sp::trigamma(data_at(data, 0, "special", method));
        return r;
    }

    if (method == "lower_incomplete_gamma") {
        const std::vector<double>& a = data_at(data, 0, "special", method);
        const std::vector<double>& x = data_at(data, 1, "special", method);
        ToolboxResult r;
        r.values = sp::lower_incomplete(a, x);
        return r;
    }

    if (method == "upper_incomplete_gamma") {
        const std::vector<double>& a = data_at(data, 0, "special", method);
        const std::vector<double>& x = data_at(data, 1, "special", method);
        ToolboxResult r;
        r.values = sp::upper_incomplete(a, x);
        return r;
    }

    if (method == "inverse_lower_incomplete_gamma") {
        const std::vector<double>& a = data_at(data, 0, "special", method);
        const std::vector<double>& y = data_at(data, 1, "special", method);
        ToolboxResult r;
        r.values = sp::inverse_lower_incomplete(a, y);
        return r;
    }

    if (method == "inverse_upper_incomplete_gamma") {
        const std::vector<double>& a = data_at(data, 0, "special", method);
        const std::vector<double>& y = data_at(data, 1, "special", method);
        ToolboxResult r;
        r.values = sp::inverse_upper_incomplete(a, y);
        return r;
    }

    if (method == "compensated_sum") {
        const std::vector<double>& x = data_at(data, 0, "special", method);
        bool kahan = options.value_or("kahan", false);
        return scalar(corehydro::numerics::compensated_sum(x, kahan));
    }

    if (method == "compensated_cumulative_sum") {
        const std::vector<double>& x = data_at(data, 0, "special", method);
        bool kahan = options.value_or("kahan", false);
        ToolboxResult r;
        r.values = corehydro::numerics::compensated_cumulative_sum(x, kahan);
        return r;
    }

    if (method == "log_sum_exp") {
        return scalar(corehydro::numerics::log_sum_exp(data_at(data, 0, "special", method)));
    }

    if (method == "log_sum_exp_axis") {
        if (!options.contains("rows") || !options.contains("cols") || !options.contains("axis"))
            throw std::runtime_error(
                "toolbox method 'special.log_sum_exp_axis' needs 'rows', 'cols', and 'axis' "
                "options");
        int rows = options.at("rows").as_int();
        int cols = options.at("cols").as_int();
        int axis = options.at("axis").as_int();
        if (rows < 0 || cols < 0)
            throw std::invalid_argument(
                "toolbox method 'special.log_sum_exp_axis' matrix dimensions must be non-negative");
        const std::vector<double>& flat = data_at(data, 0, "special", method);
        ToolboxResult r;
        r.values = corehydro::numerics::log_sum_exp(flat, static_cast<std::size_t>(rows),
                                                    static_cast<std::size_t>(cols), axis);
        return r;
    }

    if (method == "hypot") {
        const std::vector<double>& a = data_at(data, 0, "special", method);
        const std::vector<double>& b = data_at(data, 1, "special", method);
        if (a.size() != b.size())
            throw std::invalid_argument(
                "toolbox method 'special.hypot' requires equal-length vectors");
        ToolboxResult r;
        r.values.reserve(a.size());
        for (std::size_t i = 0; i < a.size(); ++i)
            r.values.push_back(corehydro::numerics::hypot(a[i], b[i]));
        return r;
    }

    if (method == "log1p") {
        ToolboxResult r;
        r.values = corehydro::numerics::log1p(data_at(data, 0, "special", method));
        return r;
    }

    if (method == "expm1") {
        ToolboxResult r;
        r.values = corehydro::numerics::expm1(data_at(data, 0, "special", method));
        return r;
    }

    throw std::runtime_error("unknown special method: " + method);
}

}  // namespace corehydro::numerics::support::detail
