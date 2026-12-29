// ported from: Numerics/Distributions/Univariate/Base/DistributionModeSearch.cs @ f97fb00
//
// Locates the global maximum of a density on [lower, upper] from its values on an equally spaced
// grid, then polishes the top-3 grid peaks (at least 0.9 * max) with a bounded BrentSearch.
#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

#include "corehydro/numerics/math/optimization/brent_search.hpp"

namespace corehydro::numerics::distributions::distribution_numerics {

// Locates the global maximum of `pdf` on [lower, upper] from its values on an equally spaced
// grid `grid_density` of length n >= 2 (at lower + i * (upper - lower) / (n - 1), i = 0..n-1).
// Up to three highest grid local maxima with value >= 0.9 * best are polished with BrentSearch
// over the two adjacent grid cells; a grid point beats its polish only when its exact density
// is strictly larger.
template <class PdfFunc>
inline double grid_mode(PdfFunc&& pdf, double lower, double upper,
                        const std::vector<double>& grid_density, bool exact_grid = false) {
    const std::size_t n = grid_density.size();
    const double step = (upper - lower) / static_cast<double>(n - 1);

    // Grid peaks: points no lower than their left neighbour and strictly higher than their right
    // neighbour (end points compare with their single neighbour). Keep top three in decreasing
    // value, breaking ties by earlier index.
    int first = -1, second = -1, third = -1;
    double first_value = 0.0, second_value = 0.0, third_value = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = grid_density[i];
        if (!(d >= 0.0)) continue;
        const bool left = i == 0 || d >= grid_density[i - 1];
        const bool right = i == n - 1 || d > grid_density[i + 1];
        if (!(left && right)) continue;
        const int idx = static_cast<int>(i);
        // Strictly greater so equal values keep the earlier index ahead.
        if (first < 0 || d > first_value) {
            third = second;
            third_value = second_value;
            second = first;
            second_value = first_value;
            first = idx;
            first_value = d;
        } else if (second < 0 || d > second_value) {
            third = second;
            third_value = second_value;
            second = idx;
            second_value = d;
        } else if (third < 0 || d > third_value) {
            third = idx;
            third_value = d;
        }
    }
    if (first < 0) return lower + 0.5 * (upper - lower);
    const double best = first_value;

    double mode = std::numeric_limits<double>::quiet_NaN();
    double mode_density = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < 3; ++k) {
        const int i = k == 0 ? first : (k == 1 ? second : third);
        if (i < 0) break;
        if (k > 0 && grid_density[static_cast<std::size_t>(i)] < 0.9 * best) break;
        const double x = lower + static_cast<double>(i) * step;
        const double a = std::max(lower, x - step);
        const double b = std::min(upper, x + step);
        math::optimization::BrentSearch polish(
            [&pdf](double t) { return pdf(t); }, a, b);
        polish.report_failure = false;
        polish.compute_hessian = false;
        polish.record_traces = false;
        polish.maximize();
        double candidate = polish.best_parameter_set().values[0];
        // Maximize minimizes the negated density, so best fitness is -density(candidate).
        double candidate_density = -polish.best_parameter_set().fitness;
        const double grid_point_density =
            exact_grid ? grid_density[static_cast<std::size_t>(i)] : pdf(x);
        if (grid_point_density > candidate_density) {
            candidate = x;
            candidate_density = grid_point_density;
        }
        if (candidate_density > mode_density) {
            mode = candidate;
            mode_density = candidate_density;
        }
    }
    return mode;
}

}  // namespace corehydro::numerics::distributions::distribution_numerics
