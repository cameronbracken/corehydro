// ported from: Numerics/Data/Statistics/Correlation.cs @ f97fb00
//
// Pearson, Spearman, and Kendall's Tau correlation coefficients for two equal-length
// samples, plus the Pearson and Spearman column-pairwise correlation MATRIX overloads
// (Pearson(double[,]) / Spearman(double[,])) over a set of p columns of n observations each.
//
// v2.3.0 sync (@ f97fb00):
//   - Chan-Golub-LeVeque corrected two-pass sums in pearson() and pearson_matrix().
//   - kendalls_tau(): NaN propagation, overflow/infinity-safe compare_sign, 64-bit counts,
//     and Knight's O(n log n) merge-sort inversion algorithm for n >= 48 (exact same counts
//     as the O(n^2) pair loop).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"

namespace corehydro::numerics::data {

namespace detail {

inline constexpr int kKnightMinimumSize = 48;

// Returns the sign of a - b by comparison (-1, 0, +1); exact for infinities and values
// whose difference would overflow or underflow (for non-NaN inputs).
inline int compare_sign(double a, double b) { return a > b ? 1 : (a < b ? -1 : 0); }

// Counts concordant minus discordant untied pairs (`score`) and pairs not tied in sample1 /
// sample2 (`untied1` / `untied2`) via the O(n^2) pair loop, for NaN-free inputs.
inline void kendall_pair_counts(const std::vector<double>& sample1,
                                const std::vector<double>& sample2, std::int64_t& score,
                                std::int64_t& untied1, std::int64_t& untied2) {
    const int n = static_cast<int>(sample1.size());
    std::int64_t i = 0;
    std::int64_t n1 = 0;
    std::int64_t n2 = 0;
    for (int j = 0; j <= n - 2; ++j) {
        const double xj = sample1[static_cast<std::size_t>(j)];
        const double yj = sample2[static_cast<std::size_t>(j)];
        for (int k = j + 1; k <= n - 1; ++k) {
            const int a1 = compare_sign(xj, sample1[static_cast<std::size_t>(k)]);
            const int a2 = compare_sign(yj, sample2[static_cast<std::size_t>(k)]);
            if (a1 != 0 && a2 != 0) {
                n1 += 1;
                n2 += 1;
                i += (a1 == a2) ? 1 : -1;
            } else {
                if (a1 != 0) n1 += 1;
                if (a2 != 0) n2 += 1;
            }
        }
    }
    score = i;
    untied1 = n1;
    untied2 = n2;
}

// Counts tied pairs sum(t*(t-1)/2) over runs of equal values in ascending values[start..end).
inline std::int64_t kendall_tied_pairs(const std::vector<double>& values, std::size_t start,
                                       std::size_t end) {
    std::int64_t tied = 0;
    std::size_t r0 = start;
    while (r0 < end) {
        std::size_t r1 = r0 + 1;
        while (r1 < end && values[r1] == values[r0]) ++r1;
        const std::int64_t run = static_cast<std::int64_t>(r1 - r0);
        tied += run * (run - 1) / 2;
        r0 = r1;
    }
    return tied;
}

// Bottom-up merge sort counting strict inversions (a < b with values[b] < values[a]).
inline std::int64_t kendall_merge_sort_inversions(std::vector<double>& values,
                                                  std::vector<double>& work) {
    const std::size_t n = values.size();
    std::int64_t swaps = 0;
    for (std::size_t width = 1; width < n; width *= 2) {
        for (std::size_t lo = 0; lo + width < n; lo += 2 * width) {
            const std::size_t mid = lo + width;
            const std::size_t hi = std::min(lo + 2 * width, n);
            std::size_t a = lo;
            std::size_t b = mid;
            std::size_t k = lo;
            while (a < mid && b < hi) {
                if (values[b] < values[a]) {
                    work[k++] = values[b++];
                    swaps += static_cast<std::int64_t>(mid - a);
                } else {
                    work[k++] = values[a++];
                }
            }
            while (a < mid) work[k++] = values[a++];
            while (b < hi) work[k++] = values[b++];
            for (std::size_t idx = lo; idx < hi; ++idx) values[idx] = work[idx];
        }
    }
    return swaps;
}

// Counts the pairs of tau-b by Knight's O(n log n) algorithm (1966), for NaN-free inputs.
inline void kendall_knight_counts(const std::vector<double>& sample1,
                                  const std::vector<double>& sample2, std::int64_t& score,
                                  std::int64_t& untied1, std::int64_t& untied2) {
    const std::size_t n = sample1.size();
    std::vector<std::pair<double, double>> pairs(n);
    for (std::size_t r = 0; r < n; ++r) pairs[r] = {sample1[r], sample2[r]};

    // Sort by sample1 ascending, then by sample2 ascending within each tie run of sample1.
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });

    std::vector<double> y(n);
    for (std::size_t r = 0; r < n; ++r) y[r] = pairs[r].second;

    std::int64_t tied1 = 0;
    std::int64_t tied12 = 0;
    std::size_t start = 0;
    while (start < n) {
        std::size_t end = start + 1;
        while (end < n && pairs[end].first == pairs[start].first) ++end;
        const std::int64_t run = static_cast<std::int64_t>(end - start);
        tied1 += run * (run - 1) / 2;
        if (run > 1) tied12 += kendall_tied_pairs(y, start, end);
        start = end;
    }

    std::vector<double> work(n);
    const std::int64_t swaps = kendall_merge_sort_inversions(y, work);
    const std::int64_t tied2 = kendall_tied_pairs(y, 0, n);
    const std::int64_t total = static_cast<std::int64_t>(n) * static_cast<std::int64_t>(n - 1) / 2;
    untied1 = total - tied1;
    untied2 = total - tied2;
    score = total - tied1 - tied2 + tied12 - 2 * swaps;
}

// Reference O(n^2) pair-loop Kendall's tau-b (for testing parity against Knight's path).
inline double kendalls_tau_pairs(const std::vector<double>& sample1,
                                 const std::vector<double>& sample2) {
    std::int64_t score = 0, untied1 = 0, untied2 = 0;
    kendall_pair_counts(sample1, sample2, score, untied1, untied2);
    return static_cast<double>(score) /
           (std::sqrt(static_cast<double>(untied1)) * std::sqrt(static_cast<double>(untied2)));
}

}  // namespace detail

// Computes the Pearson correlation coefficient using the Chan-Golub-LeVeque corrected
// two-pass algorithm (v2.3.0).
inline double pearson(const std::vector<double>& sample1, const std::vector<double>& sample2) {
    if (sample2.size() != sample1.size())
        throw std::invalid_argument("The sample arrays must be the same length.");

    const int n = static_cast<int>(sample1.size());
    double ax = 0.0, ay = 0.0;
    for (int i = 0; i < n; ++i) {
        ax += sample1[static_cast<std::size_t>(i)];
        ay += sample2[static_cast<std::size_t>(i)];
    }
    ax /= n;
    ay /= n;

    double sxx = 0.0, syy = 0.0, sxy = 0.0, sx = 0.0, sy = 0.0;
    for (int i = 0; i < n; ++i) {
        const double xt = sample1[static_cast<std::size_t>(i)] - ax;
        const double yt = sample2[static_cast<std::size_t>(i)] - ay;
        sxx += xt * xt;
        syy += yt * yt;
        sxy += xt * yt;
        sx += xt;
        sy += yt;
    }
    sxx -= sx * sx / n;
    syy -= sy * sy / n;
    sxy -= sx * sy / n;
    return sxy / std::sqrt(sxx * syy);
}

// Computes the Spearman ranked correlation coefficient.
inline double spearman(const std::vector<double>& sample1, const std::vector<double>& sample2) {
    if (sample2.size() != sample1.size())
        throw std::invalid_argument("The sample arrays must be the same length.");

    std::vector<double> rank1 = ranks_in_place(sample1);
    std::vector<double> rank2 = ranks_in_place(sample2);
    return pearson(rank1, rank2);
}

// Computes the Pearson correlation coefficient matrix for a set of p columns of n
// observations each, using the Chan-Golub-LeVeque corrected two-pass sums (v2.3.0).
inline std::vector<std::vector<double>> pearson_matrix(
    const std::vector<std::vector<double>>& columns) {
    if (columns.empty()) throw std::invalid_argument("Input must have at least one column.");

    const int p = static_cast<int>(columns.size());
    const int n = static_cast<int>(columns[0].size());
    for (const auto& col : columns) {
        if (static_cast<int>(col.size()) != n)
            throw std::invalid_argument("All columns must have the same length.");
    }

    // 1) Compute means for each column.
    std::vector<double> means(static_cast<std::size_t>(p), 0.0);
    for (int j = 0; j < p; ++j) {
        for (int i = 0; i < n; ++i)
            means[static_cast<std::size_t>(j)] +=
                columns[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
    }
    for (int j = 0; j < p; ++j) means[static_cast<std::size_t>(j)] /= n;

    // 2) Compute sum of squares (ss), deviation sums, and upper-triangle cross-products (cov).
    std::vector<double> ss(static_cast<std::size_t>(p), 0.0);
    std::vector<double> deviation_sums(static_cast<std::size_t>(p), 0.0);
    std::vector<std::vector<double>> cov(static_cast<std::size_t>(p),
                                         std::vector<double>(static_cast<std::size_t>(p), 0.0));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < p; ++j) {
            const double dx = columns[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] -
                              means[static_cast<std::size_t>(j)];
            ss[static_cast<std::size_t>(j)] += dx * dx;
            deviation_sums[static_cast<std::size_t>(j)] += dx;
            for (int k = j; k < p; ++k) {
                const double dy =
                    columns[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] -
                    means[static_cast<std::size_t>(k)];
                cov[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] += dx * dy;
            }
        }
    }
    // Chan-Golub-LeVeque first-order mean rounding correction.
    for (int j = 0; j < p; ++j) {
        const std::size_t jj = static_cast<std::size_t>(j);
        ss[jj] -= deviation_sums[jj] * deviation_sums[jj] / n;
        for (int k = j; k < p; ++k) {
            const std::size_t kk = static_cast<std::size_t>(k);
            cov[jj][kk] -= deviation_sums[jj] * deviation_sums[kk] / n;
        }
    }
    // Mirror upper triangle to lower triangle.
    for (int j = 0; j < p; ++j)
        for (int k = j + 1; k < p; ++k)
            cov[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)] =
                cov[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)];

    // 3) Build correlation matrix.
    std::vector<std::vector<double>> corr(static_cast<std::size_t>(p),
                                          std::vector<double>(static_cast<std::size_t>(p), 0.0));
    for (int j = 0; j < p; ++j) {
        for (int k = 0; k < p; ++k) {
            corr[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] =
                cov[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] /
                std::sqrt(ss[static_cast<std::size_t>(j)] * ss[static_cast<std::size_t>(k)]);
        }
    }

    return corr;
}

// Computes the Spearman correlation coefficient matrix by rank-transforming each column
// and delegating to pearson_matrix().
inline std::vector<std::vector<double>> spearman_matrix(
    const std::vector<std::vector<double>>& columns) {
    if (columns.empty()) throw std::invalid_argument("Input must have at least one column.");

    std::vector<std::vector<double>> ranks;
    ranks.reserve(columns.size());
    for (const auto& col : columns) ranks.push_back(ranks_in_place(col));
    return pearson_matrix(ranks);
}

// Computes Kendall's Tau-b ranked correlation coefficient. Propagates NaN, handles
// infinities and extreme magnitudes safely, uses 64-bit counts, and dispatches to
// Knight's O(n log n) algorithm for n >= 48 (v2.3.0).
inline double kendalls_tau(const std::vector<double>& sample1, const std::vector<double>& sample2) {
    if (sample2.size() != sample1.size())
        throw std::invalid_argument("The sample arrays must be the same length.");

    const int n = static_cast<int>(sample1.size());
    for (int r = 0; r < n; ++r) {
        if (std::isnan(sample1[static_cast<std::size_t>(r)]) ||
            std::isnan(sample2[static_cast<std::size_t>(r)]))
            return std::numeric_limits<double>::quiet_NaN();
    }

    std::int64_t score = 0;
    std::int64_t untied1 = 0;
    std::int64_t untied2 = 0;
    if (n >= detail::kKnightMinimumSize)
        detail::kendall_knight_counts(sample1, sample2, score, untied1, untied2);
    else
        detail::kendall_pair_counts(sample1, sample2, score, untied1, untied2);
    return static_cast<double>(score) /
           (std::sqrt(static_cast<double>(untied1)) * std::sqrt(static_cast<double>(untied2)));
}

}  // namespace corehydro::numerics::data
