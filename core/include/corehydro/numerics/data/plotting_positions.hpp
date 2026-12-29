// ported from: Numerics/Data/Statistics/PlottingPositions.cs @ f97fb00
//
// Affine-symmetric plotting position formulas (i - alpha) / (N + 1 - 2*alpha),
// Kaplan-Meier i / N, the PlottingPositionType alpha lookup table, and the weighted
// plotting position overloads (added in v2.3.0 @ f97fb00).
//
// Nested under its own `plotting_positions` namespace (mirroring erf.hpp's `special::erf`
// pattern) rather than living bare in `corehydro::numerics::data`, since "function" is too
// generic a name to place unqualified in a namespace shared with statistics.hpp,
// correlation.hpp, histogram.hpp, and search.hpp.
#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::data::plotting_positions {

// Enumeration of plotting position formula types.
// Mirrors C# PlottingPositions.PlottingPostionType (upstream spelling aliased below).
enum class PlottingPositionType {
    Weibull,
    Median,
    Blom,
    Cunnane,
    Gringorten,
    Hazen,
    KaplanMeier
};

// Alias preserving upstream C#'s exact enum spelling.
using PlottingPostionType = PlottingPositionType;

// Returns the alpha coefficient of a named plotting position formula:
// 0 for Weibull, 0.3175 for Median, 0.375 for Blom, 0.4 for Cunnane, 0.44 for Gringorten,
// and 0.5 for Hazen. Throws std::out_of_range for KaplanMeier (which is i / n) or unknown.
inline double alpha(PlottingPositionType type) {
    switch (type) {
        case PlottingPositionType::Weibull:
            return 0.0;
        case PlottingPositionType::Median:
            return 0.3175;
        case PlottingPositionType::Blom:
            return 0.375;
        case PlottingPositionType::Cunnane:
            return 0.4;
        case PlottingPositionType::Gringorten:
            return 0.44;
        case PlottingPositionType::Hazen:
            return 0.5;
        case PlottingPositionType::KaplanMeier:
            throw std::out_of_range("The Kaplan-Meier formula i / n has no alpha coefficient.");
        default:
            throw std::out_of_range("Unknown plotting position type.");
    }
}

// The general affine-symmetric plotting position formula:
// PP[i] = (i - alpha) / (N + 1 - 2*alpha) for i = 1..N (1-based in the source formula; the
// returned vector is 0-based, PP[i-1]). Assumes uncensored, complete data. `n` must be >= 1;
// `alpha` must be in [0, 1]; `n == 1 && alpha == 1.0` throws (0 / 0).
inline std::vector<double> function(int n, double alpha_val) {
    if (n < 1) throw std::out_of_range("The sample size N must be at least 1.");
    if (std::isnan(alpha_val) || alpha_val < 0.0 || alpha_val > 1.0)
        throw std::out_of_range("The alpha coefficient must be between 0 and 1.");
    if (n == 1 && alpha_val == 1.0)
        throw std::out_of_range("The alpha coefficient must be less than 1 for a single value.");
    std::vector<double> pp(static_cast<std::size_t>(n));
    for (int i = 1; i <= n; ++i)
        pp[static_cast<std::size_t>(i - 1)] = (i - alpha_val) / (n + 1 - 2.0 * alpha_val);
    return pp;
}

// The general plotting position formula for weighted observations:
// F_i = (c_i - alpha * w_i) / (W + mean - 2 * alpha * mean), where c_i is the sequential
// cumulative weight, W is the total weight, and mean = W / n. `alpha` must lie in [0, 0.5].
inline std::vector<double> function(const std::vector<double>& weights, double alpha_val) {
    if (weights.empty()) throw std::invalid_argument("At least one weight is required.");
    if (std::isnan(alpha_val) || alpha_val < 0.0 || alpha_val > 0.5)
        throw std::out_of_range("The alpha coefficient must be between 0 and 0.5.");

    const std::size_t n = weights.size();
    std::vector<double> cumulative(n);
    double run = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double weight = weights[i];
        if (!corehydro::numerics::is_finite(weight) || weight < 0.0)
            throw std::out_of_range("Each weight must be finite and non-negative.");
        run += weight;
        cumulative[i] = run;
    }
    const double total = run;
    if (std::isinf(total)) throw std::out_of_range("The total weight must be finite.");
    if (total <= 0.0) throw std::invalid_argument("The weights must not all be zero.");

    const double mean_w = total / static_cast<double>(n);
    const double denominator = total + mean_w - 2.0 * alpha_val * mean_w;
    std::vector<double> pp(n);
    for (std::size_t i = 0; i < n; ++i)
        pp[i] = (cumulative[i] - alpha_val * weights[i]) / denominator;
    return pp;
}

// The Weibull plotting position formula (alpha = 0). Recommended for the uniform
// distribution; this is the entry point SNIS's output resampling uses.
inline std::vector<double> weibull(int n) {
    return function(n, alpha(PlottingPositionType::Weibull));
}

// The median (APL) plotting position formula (alpha = 0.3175); approximately
// median-unbiased for a wide range of distributions.
inline std::vector<double> median(int n) {
    return function(n, alpha(PlottingPositionType::Median));
}

// The Blom plotting position formula (alpha = 0.375); approximately unbiased for the
// Normal distribution.
inline std::vector<double> blom(int n) {
    return function(n, alpha(PlottingPositionType::Blom));
}

// The Cunnane plotting position formula (alpha = 0.4); approximately unbiased for the
// Gumbel and GEV distributions.
inline std::vector<double> cunnane(int n) {
    return function(n, alpha(PlottingPositionType::Cunnane));
}

// The Gringorten plotting position formula (alpha = 0.44); approximately unbiased for
// the Weibull distribution.
inline std::vector<double> gringorten(int n) {
    return function(n, alpha(PlottingPositionType::Gringorten));
}

// The Hazen plotting position formula (alpha = 0.5); the median, distribution-agnostic
// formula.
inline std::vector<double> hazen(int n) {
    return function(n, alpha(PlottingPositionType::Hazen));
}

// The Kaplan-Meier plotting position formula for uncensored data (i / n). `n` must be >= 1.
inline std::vector<double> kaplan_meier(int n) {
    if (n < 1) throw std::out_of_range("The sample size N must be at least 1.");
    std::vector<double> pp(static_cast<std::size_t>(n));
    for (int i = 1; i <= n; ++i)
        pp[static_cast<std::size_t>(i - 1)] = static_cast<double>(i) / static_cast<double>(n);
    return pp;
}

// Named plotting position formula for unweighted observations of size `n`.
inline std::vector<double> function(int n, PlottingPositionType type) {
    switch (type) {
        case PlottingPositionType::Blom:
            return blom(n);
        case PlottingPositionType::Cunnane:
            return cunnane(n);
        case PlottingPositionType::Gringorten:
            return gringorten(n);
        case PlottingPositionType::Hazen:
            return hazen(n);
        case PlottingPositionType::KaplanMeier:
            return kaplan_meier(n);
        case PlottingPositionType::Median:
            return median(n);
        case PlottingPositionType::Weibull:
            return weibull(n);
        default:
            throw std::out_of_range("Unknown plotting position type.");
    }
}

// Named plotting position formula for weighted observations. Alpha formulas delegate to
// function(weights, alpha(type)); Kaplan-Meier computes cumulative[i] / total.
inline std::vector<double> function(const std::vector<double>& weights, PlottingPositionType type) {
    if (type != PlottingPositionType::KaplanMeier) return function(weights, alpha(type));
    if (weights.empty()) throw std::invalid_argument("At least one weight is required.");
    const std::size_t n = weights.size();
    std::vector<double> cumulative(n);
    double run = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double weight = weights[i];
        if (!corehydro::numerics::is_finite(weight) || weight < 0.0)
            throw std::out_of_range("Each weight must be finite and non-negative.");
        run += weight;
        cumulative[i] = run;
    }
    if (std::isinf(run)) throw std::out_of_range("The total weight must be finite.");
    if (run <= 0.0) throw std::invalid_argument("The weights must not all be zero.");
    std::vector<double> pp(n);
    for (std::size_t i = 0; i < n; ++i) pp[i] = cumulative[i] / run;
    return pp;
}

}  // namespace corehydro::numerics::data::plotting_positions
