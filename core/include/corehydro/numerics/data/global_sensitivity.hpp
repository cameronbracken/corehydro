// ported from: Numerics/Data/Statistics/GlobalSensitivity.cs @ f97fb00
//
// v2.3.0 sync (@ f97fb00):
//   - pawn() delegates to hypothesis_tests::two_sample_kolmogorov_smirnov_sorted() for exact
//     64-bit integer counts.
//   - borgonovo_delta() assigns each run of tied output values to the class of the run's
//     first rank (so constant/discrete outputs do not split ties by sample index).
#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/data/hypothesis_tests.hpp"
#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::data::global_sensitivity {

namespace detail {

inline void validate_samples(const std::vector<double>& x, const std::vector<double>& y,
                             int bins) {
    if (x.size() != y.size()) throw std::invalid_argument("input and output must have equal length");
    if (bins < 2) throw std::out_of_range("bin count must be at least two");
    if (x.size() < static_cast<std::size_t>(bins)) {
        throw std::invalid_argument("sample must be at least as long as the bin count");
    }
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!corehydro::numerics::is_finite(x[i]) || !corehydro::numerics::is_finite(y[i])) {
            throw std::out_of_range("sample values must be finite");
        }
    }
}

inline std::vector<std::size_t> sort_indices_by(const std::vector<double>& values) {
    std::vector<std::size_t> order(values.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&values](std::size_t first, std::size_t second) {
        if (values[first] < values[second]) return true;
        if (values[second] < values[first]) return false;
        return first < second;
    });
    return order;
}

}  // namespace detail

inline double first_order_sobol(const std::vector<double>& x, const std::vector<double>& y,
                                int bins = 20) {
    detail::validate_samples(x, y, bins);
    const std::size_t n = x.size();
    const auto order = detail::sort_indices_by(x);
    double overall_mean = 0.0;
    for (double value : y) overall_mean += value;
    overall_mean /= static_cast<double>(n);
    double total_variance = 0.0;
    for (double value : y) {
        const double difference = value - overall_mean;
        total_variance += difference * difference;
    }
    total_variance /= static_cast<double>(n);
    if (total_variance <= 0.0) return 0.0;

    double between_variance = 0.0;
    for (int bin = 0; bin < bins; ++bin) {
        const std::size_t start = static_cast<std::size_t>(bin) * n / static_cast<std::size_t>(bins);
        const std::size_t end =
            static_cast<std::size_t>(bin + 1) * n / static_cast<std::size_t>(bins);
        double bin_mean = 0.0;
        for (std::size_t i = start; i < end; ++i) bin_mean += y[order[i]];
        bin_mean /= static_cast<double>(end - start);
        const double difference = bin_mean - overall_mean;
        between_variance += static_cast<double>(end - start) * difference * difference;
    }
    between_variance /= static_cast<double>(n);
    return corehydro::numerics::clamp(between_variance / total_variance, 0.0, 1.0);
}

inline std::vector<double> pawn(const std::vector<double>& x, const std::vector<double>& y,
                                int bins = 20) {
    detail::validate_samples(x, y, bins);
    const std::size_t n = x.size();
    const auto order = detail::sort_indices_by(x);
    std::vector<double> sorted_y(y);
    std::sort(sorted_y.begin(), sorted_y.end());
    std::vector<double> result(static_cast<std::size_t>(bins));
    for (int bin = 0; bin < bins; ++bin) {
        const std::size_t start = static_cast<std::size_t>(bin) * n / static_cast<std::size_t>(bins);
        const std::size_t end =
            static_cast<std::size_t>(bin + 1) * n / static_cast<std::size_t>(bins);
        std::vector<double> bin_y;
        bin_y.reserve(end - start);
        for (std::size_t i = start; i < end; ++i) bin_y.push_back(y[order[i]]);
        std::sort(bin_y.begin(), bin_y.end());
        result[static_cast<std::size_t>(bin)] =
            hypothesis_tests::two_sample_kolmogorov_smirnov_sorted(bin_y, sorted_y);
    }
    return result;
}

inline double pawn_median(const std::vector<double>& x, const std::vector<double>& y,
                          int bins = 20) {
    return corehydro::numerics::data::percentile(pawn(x, y, bins), 0.5);
}

inline double borgonovo_delta(const std::vector<double>& x, const std::vector<double>& y,
                              int x_bins = 20, int y_bins = 20) {
    detail::validate_samples(x, y, x_bins);
    if (y_bins < 2) throw std::out_of_range("class count must be at least two");
    const std::size_t n = x.size();
    if (n < static_cast<std::size_t>(y_bins)) {
        throw std::invalid_argument("sample must be at least as long as the class count");
    }
    const auto x_order = detail::sort_indices_by(x);
    const auto y_order = detail::sort_indices_by(y);

    // Assign each rank its equal-frequency output class.
    std::vector<int> rank_class(n);
    for (int class_index = 0; class_index < y_bins; ++class_index) {
        const std::size_t start =
            static_cast<std::size_t>(class_index) * n / static_cast<std::size_t>(y_bins);
        const std::size_t end =
            static_cast<std::size_t>(class_index + 1) * n / static_cast<std::size_t>(y_bins);
        for (std::size_t i = start; i < end; ++i) rank_class[i] = class_index;
    }

    // Tied outputs are one value, so a run of equal outputs takes the class of its first rank.
    std::vector<int> y_class(n);
    std::vector<int> class_counts(static_cast<std::size_t>(y_bins), 0);
    std::size_t run_start = 0;
    for (std::size_t r = 0; r < n; ++r) {
        if (y[y_order[r]] != y[y_order[run_start]]) run_start = r;
        const int c = rank_class[run_start];
        y_class[y_order[r]] = c;
        ++class_counts[static_cast<std::size_t>(c)];
    }

    double delta = 0.0;
    std::vector<int> conditional_counts(static_cast<std::size_t>(y_bins));
    for (int bin = 0; bin < x_bins; ++bin) {
        const std::size_t start =
            static_cast<std::size_t>(bin) * n / static_cast<std::size_t>(x_bins);
        const std::size_t end =
            static_cast<std::size_t>(bin + 1) * n / static_cast<std::size_t>(x_bins);
        const std::size_t size = end - start;
        std::fill(conditional_counts.begin(), conditional_counts.end(), 0);
        for (std::size_t i = start; i < end; ++i) {
            ++conditional_counts[static_cast<std::size_t>(y_class[x_order[i]])];
        }
        double total_variation = 0.0;
        for (int class_index = 0; class_index < y_bins; ++class_index) {
            total_variation += std::fabs(
                static_cast<double>(conditional_counts[static_cast<std::size_t>(class_index)]) /
                    static_cast<double>(size) -
                static_cast<double>(class_counts[static_cast<std::size_t>(class_index)]) /
                    static_cast<double>(n));
        }
        delta += static_cast<double>(size) / static_cast<double>(n) * total_variation;
    }
    return 0.5 * delta;
}

}  // namespace corehydro::numerics::data::global_sensitivity
