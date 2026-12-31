// ported from: Numerics/Data/Statistics/Statistics.cs @ f97fb00
//
// Sample statistics: location, spread, higher moments, linear (L-)moments, ranks, median,
// percentiles (Type 7 and plotting-position, unweighted and weighted), column-wise matrix
// statistics over finite entries, Wilson score interval, Kish effective sample size,
// jackknife, weighted statistics, standardize (from Tools.cs), and entropy.
//
// v2.3.0 sync (@ f97fb00):
//   - Chan-Golub-LeVeque corrected two-pass central_cross_product_sum in variance,
//     population_variance, covariance, population_covariance, and weighted_central_sums
//     (`s2 -= s1 * s1 / total`).
//   - minimum() and maximum() return min/max directly without collapsing all-Inf to NaN.
//   - kurtosis() (unweighted) uses double denominator `(n - 1.0) * (n - 2.0) * (n - 3.0)`.
//   - ranks_in_place() (both overloads) use exact `==` tie comparison (matching C#).
//   - Stable sorted copy in percentile() preserving -0/+0 and NaN payload order.
//   - Added linear_moments(data, nmom), linear_coefficient_of_variation(data),
//     median(data, data_is_sorted), median_in_place(values, count),
//     plotting-position percentile (unweighted + weighted, scalar + vector),
//     column_percentiles (Type 7 + plotting-position), column_means, column_variances,
//     column_standard_deviations, column_linear_moments (flat row-major + 2D vector),
//     wilson_score_interval, and effective_sample_size(weights).
//
// Header-dependency note: `distributions/normal.hpp` includes THIS header, so
// `wilson_score_interval` evaluates the standard normal inverse CDF via a local copy of
// Wichura's AS241 routine in `detail::standard_normal_inverse_cdf` (bit-identical to
// `Normal(0, 1).inverse_cdf`) rather than creating an include cycle.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "corehydro/numerics/data/plotting_positions.hpp"
#include "corehydro/numerics/data/weight_type.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::data {

// Computes the arithmetic sample mean. Returns NaN for an empty sequence (mirrors
// Statistics.Mean's `IList<double>` overload).
inline double mean(const std::vector<double>& data) {
    if (data.empty()) return std::numeric_limits<double>::quiet_NaN();
    double sum = 0.0;
    for (double x : data) sum += x;
    return sum / static_cast<double>(data.size());
}

namespace detail {

// Corrected two-pass sum of cross products of deviations from the means:
// sum((x - mx)*(y - my)) - sum(x - mx) * sum(y - my) / n (Chan, Golub, LeVeque 1983).
inline double central_cross_product_sum(const std::vector<double>& data1,
                                        const std::vector<double>& data2) {
    const std::size_t n = data1.size();
    const double mean1 = mean(data1);
    const double mean2 = (&data1 == &data2) ? mean1 : mean(data2);
    double sum = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d1 = data1[i] - mean1;
        const double d2 = data2[i] - mean2;
        volatile double prod = d1 * d2;
        sum += prod;
        sum1 += d1;
        sum2 += d2;
    }
    return sum - sum1 * sum2 / static_cast<double>(n);
}

inline double central_sum_of_squares(const std::vector<double>& data) {
    return central_cross_product_sum(data, data);
}

// Stable ascending copy with NaNs first, preserving relative order of -0.0/+0.0 and NaN
// payloads (bitwise identical to C# Statistics.SortedCopy / LINQ OrderBy).
inline std::vector<double> sorted_copy(const std::vector<double>& data) {
    std::vector<double> sorted(data);
    std::stable_sort(sorted.begin(), sorted.end(), nan_safe_less);
    return sorted;
}

inline double sorted_median(const std::vector<double>& sorted_data, std::size_t n) {
    if (n % 2 == 1) return sorted_data[n / 2];
    const double lo = sorted_data[n / 2 - 1];
    const double hi = sorted_data[n / 2];
    double mid = 0.5 * (lo + hi);
    if (std::isinf(mid) && !std::isinf(lo) && !std::isinf(hi)) mid = 0.5 * lo + 0.5 * hi;
    return mid;
}

inline bool is_valid_plotting_position_type(plotting_positions::PlottingPositionType type) {
    switch (type) {
        case plotting_positions::PlottingPositionType::Weibull:
        case plotting_positions::PlottingPositionType::Median:
        case plotting_positions::PlottingPositionType::Blom:
        case plotting_positions::PlottingPositionType::Cunnane:
        case plotting_positions::PlottingPositionType::Gringorten:
        case plotting_positions::PlottingPositionType::Hazen:
        case plotting_positions::PlottingPositionType::KaplanMeier:
            return true;
        default:
            return false;
    }
}

inline double plotting_position_rank(std::size_t n, double k,
                                     plotting_positions::PlottingPositionType type,
                                     double& alpha_out) {
    alpha_out = 0.0;
    if (type == plotting_positions::PlottingPositionType::KaplanMeier)
        return static_cast<double>(n) * k;
    if (!is_valid_plotting_position_type(type))
        throw std::out_of_range("Unknown plotting position type.");
    alpha_out = plotting_positions::alpha(type);
    volatile double prod = (static_cast<double>(n) + 1.0 - 2.0 * alpha_out) * k;
    return prod + alpha_out;
}

inline double interpolate_rank(const std::vector<double>& sorted_data, double h) {
    const std::size_t n = sorted_data.size();
    if (h <= 1.0) return sorted_data[0];
    if (h >= static_cast<double>(n)) return sorted_data[n - 1];
    const std::size_t lower = static_cast<std::size_t>(std::floor(h));
    const double w = h - static_cast<double>(lower);
    const double lower_val = sorted_data[lower - 1];
    volatile double delta = w * (sorted_data[lower] - lower_val);
    return lower_val + delta;
}

inline double interpolate_plotting_position(const std::vector<double>& sorted_data, double k,
                                            double h, double alpha_val) {
    const std::size_t n = sorted_data.size();
    if (h <= 1.0) return sorted_data[0];
    if (h >= static_cast<double>(n)) return sorted_data[n - 1];
    const std::size_t lower = static_cast<std::size_t>(std::floor(h));
    const double d = static_cast<double>(n) + 1.0 - 2.0 * alpha_val;
    const double p_lower = (static_cast<double>(lower) - alpha_val) / d;
    const double p_upper = (static_cast<double>(lower + 1) - alpha_val) / d;
    const double w = corehydro::numerics::clamp((k - p_lower) / (p_upper - p_lower), 0.0, 1.0);
    const double lower_val = sorted_data[lower - 1];
    volatile double delta = w * (sorted_data[lower] - lower_val);
    return lower_val + delta;
}

// Local copy of Wichura AS241 (identical to Normal::r8_normal_01_cdf_inverse in normal.hpp)
// so wilson_score_interval does not introduce a circular header include with normal.hpp.
inline double r8poly_value_stats(int n, const double a[], double x) {
    double value = 0.0;
    for (int i = n - 1; 0 <= i; --i) value = value * x + a[i];
    return value;
}

inline double standard_normal_inverse_cdf(double p) {
    static const double a[8] = {3.3871328727963666080,    1.3314166789178437745e+2,
                                1.9715909503065514427e+3, 1.3731693765509461125e+4,
                                4.5921953931549871457e+4, 6.7265770927008700853e+4,
                                3.3430575583588128105e+4, 2.5090809287301226727e+3};
    static const double b[8] = {1.0,                      4.2313330701600911252e+1,
                                6.8718700749205790830e+2, 5.3941960214247511077e+3,
                                2.1213794301586595867e+4, 3.9307895800092710610e+4,
                                2.8729085735721942674e+4, 5.2264952788528545610e+3};
    static const double c[8] = {1.42343711074968357734,    4.63033784615654529590,
                                5.76949722146069140550,    3.64784832476320460504,
                                1.27045825245236838258,    2.41780725177450611770e-1,
                                2.27238449892691845833e-2, 7.74545014278341407640e-4};
    static const double d[8] = {1.0,                       2.05319162663775882187,
                                1.67638483018380384940,    6.89767334985100004550e-1,
                                1.48103976427480074590e-1, 1.51986665636164571966e-2,
                                5.47593808499534494600e-4, 1.05075007164441684324e-9};
    static const double e[8] = {6.65790464350110377720,    5.46378491116411436990,
                                1.78482653991729133580,    2.96560571828504891230e-1,
                                2.65321895265761230930e-2, 1.24266094738807843860e-3,
                                2.71155556874348757815e-5, 2.01033439929228813265e-7};
    static const double f[8] = {1.0,                       5.99832206555887937690e-1,
                                1.36929880922735805310e-1, 1.48753612908506148525e-2,
                                7.86869131145613259100e-4, 1.84631831751005468180e-5,
                                1.42151175831644588870e-7, 2.04426310338993978564e-15};
    if (p <= 0.0) return -std::numeric_limits<double>::infinity();
    if (1.0 <= p) return std::numeric_limits<double>::infinity();

    const double q = p - 0.5;
    double r = 0.0;
    double value = 0.0;
    if (std::fabs(q) <= 0.425) {
        r = 0.180625 - q * q;
        value = q * r8poly_value_stats(8, a, r) / r8poly_value_stats(8, b, r);
    } else {
        r = q < 0.0 ? p : 1.0 - p;
        r = std::sqrt(-std::log(r));
        if (r <= 5.0) {
            r = r - 1.6;
            value = r8poly_value_stats(8, c, r) / r8poly_value_stats(8, d, r);
        } else {
            r = r - 5.0;
            value = r8poly_value_stats(8, e, r) / r8poly_value_stats(8, f, r);
        }
        if (q < 0.0) value = -value;
    }
    return value;
}

inline std::vector<double> sample_linear_moments(const std::vector<double>& data, int nmom) {
    const int n_int = static_cast<int>(data.size());
    const double N = static_cast<double>(n_int);

    std::vector<double> sorted(data);
    std::sort(sorted.begin(), sorted.end(), nan_safe_less);

    double B0 = 0.0, B1 = 0.0, B2 = 0.0, B3 = 0.0;
    for (int i = 1; i <= n_int; ++i) {
        const double di = static_cast<double>(i);
        const double x = sorted[static_cast<std::size_t>(i - 1)];
        B0 += x;
        if (i > 1) B1 += (di - 1.0) / (N - 1.0) * x;
        if (i > 2) B2 += (di - 2.0) * (di - 1.0) / ((N - 2.0) * (N - 1.0)) * x;
        if (i > 3)
            B3 += (di - 3.0) * (di - 2.0) * (di - 1.0) / ((N - 3.0) * (N - 2.0) * (N - 1.0)) * x;
    }
    std::vector<double> b(static_cast<std::size_t>(std::max(nmom, 4)), 0.0);
    b[0] = B0;
    b[1] = B1;
    b[2] = B2;
    b[3] = B3;

    // Higher orders in a second pass, with the coefficient products in the same order.
    for (int r = 4; r < nmom; ++r) {
        double denominator = N - static_cast<double>(r);
        for (int j = r - 1; j >= 1; --j) denominator *= (N - static_cast<double>(j));
        double sum = 0.0;
        for (int i = r + 1; i <= n_int; ++i) {
            const double di = static_cast<double>(i);
            double product = di - static_cast<double>(r);
            for (int j = r - 1; j >= 1; --j) product *= (di - static_cast<double>(j));
            sum += product / denominator * sorted[static_cast<std::size_t>(i - 1)];
        }
        b[static_cast<std::size_t>(r)] = sum;
    }
    for (int r = 0; r < nmom; ++r) b[static_cast<std::size_t>(r)] /= N;

    std::vector<double> moments(static_cast<std::size_t>(nmom));
    moments[0] = b[0];
    if (nmom > 1) moments[1] = 2.0 * b[1] - b[0];
    if (nmom > 2) moments[2] = 2.0 * (3.0 * b[2] - b[0]) / (2.0 * b[1] - b[0]) - 3.0;
    if (nmom > 3)
        moments[3] = 5.0 * (2.0 * (2.0 * b[3] - 3.0 * b[2]) + b[0]) / (2.0 * b[1] - b[0]) + 6.0;

    // Higher orders: lambda_(r+1) = sum_k p*_(r,k) b_k, divided by lambda_2.
    for (int r = 4; r < nmom; ++r) {
        const double ak = static_cast<double>(r + 1);
        double p = (r % 2 == 0) ? 1.0 : -1.0;
        double lambda = p * b[0];
        for (int k = 1; k <= r; ++k) {
            const double ai = static_cast<double>(k);
            p = -p * (ak + ai - 1.0) * (ak - ai) / (ai * ai);
            lambda += p * b[static_cast<std::size_t>(k)];
        }
        moments[static_cast<std::size_t>(r)] = lambda / moments[1];
    }
    return moments;
}

// Flatten a rectangular 2D row-major matrix to flat row-major storage.
inline std::vector<double> flatten_matrix_2d(const std::vector<std::vector<double>>& data,
                                             std::size_t& rows, std::size_t& cols) {
    rows = data.size();
    cols = rows == 0 ? 0 : data[0].size();
    std::vector<double> flat;
    flat.reserve(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
        if (data[r].size() != cols)
            throw std::invalid_argument("Matrix rows must all have the same length.");
        flat.insert(flat.end(), data[r].begin(), data[r].end());
    }
    return flat;
}

template <typename Fn>
inline std::vector<std::vector<double>> finite_column_statistics(
    const std::vector<double>& data_flat, std::size_t rows, std::size_t cols, std::size_t outputs,
    Fn&& statistic, std::vector<int>& excluded) {
    if (rows != 0 && cols > std::numeric_limits<std::size_t>::max() / rows)
        throw std::invalid_argument("Matrix dimensions overflow.");
    if (data_flat.size() != rows * cols)
        throw std::invalid_argument("Flat matrix size must equal rows * cols.");

    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::vector<double>> result(outputs, std::vector<double>(cols, kNaN));
    excluded.assign(cols, 0);

    std::vector<double> column;
    column.reserve(rows);
    for (std::size_t j = 0; j < cols; ++j) {
        column.clear();
        for (std::size_t r = 0; r < rows; ++r) {
            const double value = data_flat[r * cols + j];
            if (!std::isnan(value) && !std::isinf(value)) column.push_back(value);
        }
        excluded[j] = static_cast<int>(rows - column.size());
        if (column.empty()) continue;
        const std::vector<double> values = statistic(column);
        for (std::size_t i = 0; i < outputs; ++i) result[i][j] = values[i];
    }
    return result;
}

}  // namespace detail

// Estimates the unbiased sample variance (N-1 normalizer / Bessel's correction) via the
// Chan-Golub-LeVeque corrected two-pass algorithm. Returns NaN for fewer than two entries.
inline double variance(const std::vector<double>& data) {
    if (data.size() <= 1) return std::numeric_limits<double>::quiet_NaN();
    return detail::central_sum_of_squares(data) / static_cast<double>(data.size() - 1);
}

// Sample standard deviation (sqrt of `variance`). Mirrors Statistics.StandardDeviation.
inline double standard_deviation(const std::vector<double>& data) { return std::sqrt(variance(data)); }

// Evaluates the population variance (N normalizer) via the Chan-Golub-LeVeque corrected
// two-pass algorithm. Returns NaN for an empty sequence, 0.0 for a single finite entry.
inline double population_variance(const std::vector<double>& data) {
    if (data.empty()) return std::numeric_limits<double>::quiet_NaN();
    return detail::central_sum_of_squares(data) / static_cast<double>(data.size());
}

// Population standard deviation (sqrt of `population_variance`, Statistics.cs).
inline double population_standard_deviation(const std::vector<double>& data) {
    return std::sqrt(population_variance(data));
}

// Estimates the unbiased sample covariance (N-1 normalizer) via Chan-Golub-LeVeque
// corrected two-pass sums. Returns NaN if fewer than two entries or any entry is NaN.
inline double covariance(const std::vector<double>& data1, const std::vector<double>& data2) {
    if (data1.size() != data2.size())
        throw std::invalid_argument("All vectors must have the same dimensionality.");
    if (data1.size() <= 1) return std::numeric_limits<double>::quiet_NaN();
    return detail::central_cross_product_sum(data1, data2) / static_cast<double>(data1.size() - 1);
}

// Evaluates the population covariance (N normalizer) via Chan-Golub-LeVeque corrected
// two-pass sums. Returns NaN if empty or any entry is NaN.
inline double population_covariance(const std::vector<double>& data1,
                                    const std::vector<double>& data2) {
    if (data1.size() != data2.size())
        throw std::invalid_argument("All vectors must have the same dimensionality.");
    if (data1.empty()) return std::numeric_limits<double>::quiet_NaN();
    return detail::central_cross_product_sum(data1, data2) / static_cast<double>(data1.size());
}

// Deterministic fixed-chunk reduction used by v2.2.0+ ParallelMean. C++ executes the chunks
// serially, preserving the shipped association order: 64 balanced chunk sums followed by a
// chunk-order reduction. Small samples use the ordinary sequential mean.
inline double parallel_mean(const std::vector<double>& data) {
    if (data.empty()) return std::numeric_limits<double>::quiet_NaN();
    constexpr std::size_t kChunks = 64;
    constexpr std::size_t kSequentialThreshold = 8192;
    if (data.size() < kSequentialThreshold) return mean(data);
    const std::size_t chunks = std::min(kChunks, data.size());
    std::vector<double> chunk_sums(chunks, 0.0);
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
        const std::size_t start = chunk * data.size() / chunks;
        const std::size_t end = (chunk + 1) * data.size() / chunks;
        for (std::size_t i = start; i < end; ++i) chunk_sums[chunk] += data[i];
    }
    double total = 0.0;
    for (double chunk_sum : chunk_sums) total += chunk_sum;
    return total / static_cast<double>(data.size());
}

// Estimates the arithmetic sample mean and the unbiased (N-1) sample variance in one call.
inline std::pair<double, double> mean_variance(const std::vector<double>& data) {
    return {mean(data), variance(data)};
}

// Estimates the arithmetic sample mean and the unbiased (N-1) sample standard deviation.
inline std::pair<double, double> mean_standard_deviation(const std::vector<double>& data) {
    return {mean(data), standard_deviation(data)};
}

// Estimates the coefficient of variation of the sample (sd / mean).
inline double coefficient_of_variation(const std::vector<double>& data) {
    return standard_deviation(data) / mean(data);
}

// Estimates the adjusted Fisher-Pearson sample skewness coefficient.
inline double skewness(const std::vector<double>& data) {
    if (data.empty()) return std::numeric_limits<double>::quiet_NaN();
    const double m = mean(data);
    const double n = static_cast<double>(data.size());
    double s2 = 0.0;
    double s3 = 0.0;
    for (double x : data) {
        const double xm = x - m;
        s2 += xm * xm;
        s3 += xm * xm * xm;
    }
    const double m2 = s2 / n;
    const double m3 = s3 / n;
    const double g = m3 / std::pow(m2, 1.5);
    const double a = std::sqrt(n * (n - 1.0));
    const double b = n - 2.0;
    return a / b * g;
}

// Estimates the unbiased excess kurtosis using double-precision denominators (avoiding
// int32 overflow in (n - 1)*(n - 2)*(n - 3) at n >= 1,293).
inline double kurtosis(const std::vector<double>& data) {
    if (data.empty()) return std::numeric_limits<double>::quiet_NaN();
    const double m = mean(data);
    const double n = static_cast<double>(data.size());
    double s2 = 0.0;
    double s4 = 0.0;
    for (double x : data) {
        const double xm = x - m;
        s2 += xm * xm;
        s4 += xm * xm * xm * xm;
    }
    const double v = s2 / (n - 1.0);
    const double a = n * (n + 1.0) / ((n - 1.0) * (n - 2.0) * (n - 3.0));
    const double b = s4 / (v * v);
    const double c = (n - 1.0) * (n - 1.0) / ((n - 2.0) * (n - 3.0));
    return a * b - 3.0 * c;
}

inline double jackknife_standard_error(
    const std::vector<double>& data,
    const std::function<double(const std::vector<double>&)>& statistic) {
    if (!statistic) throw std::invalid_argument("statistic callback must be provided");
    if (data.empty()) return std::numeric_limits<double>::quiet_NaN();
    if (data.size() == 1) return 0.0;
    const double theta = statistic(data);
    constexpr std::size_t kChunks = 64;
    const std::size_t chunks = std::min(kChunks, data.size());
    std::vector<double> chunk_sums(chunks, 0.0);
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
        const std::size_t start = chunk * data.size() / chunks;
        const std::size_t end = (chunk + 1) * data.size() / chunks;
        for (std::size_t i = start; i < end; ++i) {
            std::vector<double> sample;
            sample.reserve(data.size() - 1);
            sample.insert(sample.end(), data.begin(),
                          data.begin() + static_cast<std::ptrdiff_t>(i));
            sample.insert(sample.end(), data.begin() + static_cast<std::ptrdiff_t>(i + 1),
                          data.end());
            const double difference = statistic(sample) - theta;
            chunk_sums[chunk] += difference * difference;
        }
    }
    double sum_squares = 0.0;
    for (double chunk_sum : chunk_sums) sum_squares += chunk_sum;
    return std::sqrt((static_cast<double>(data.size()) - 1.0) /
                     static_cast<double>(data.size()) * sum_squares);
}

inline std::vector<double> jackknife_sample(
    const std::vector<double>& data,
    const std::function<double(const std::vector<double>&)>& statistic) {
    if (!statistic) throw std::invalid_argument("statistic callback must be provided");
    std::vector<double> result(data.size());
    for (std::size_t i = 0; i < data.size(); ++i) {
        std::vector<double> sample;
        sample.reserve(data.size() - 1);
        sample.insert(sample.end(), data.begin(), data.begin() + static_cast<std::ptrdiff_t>(i));
        sample.insert(sample.end(), data.begin() + static_cast<std::ptrdiff_t>(i + 1), data.end());
        result[i] = statistic(sample);
    }
    return result;
}

// Returns the smallest value of the unsorted data array. Returns NaN if data is empty or
// any entry is NaN. All-infinity samples return that infinity (v2.3.0).
inline double minimum(const std::vector<double>& data) {
    if (data.empty()) return std::numeric_limits<double>::quiet_NaN();
    double min_val = std::numeric_limits<double>::infinity();
    for (double x : data) {
        if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
        if (x < min_val) min_val = x;
    }
    return min_val;
}

// Returns the largest value of the unsorted data array. Returns NaN if data is empty or
// any entry is NaN. All-infinity samples return that infinity (v2.3.0).
inline double maximum(const std::vector<double>& data) {
    if (data.empty()) return std::numeric_limits<double>::quiet_NaN();
    double max_val = -std::numeric_limits<double>::infinity();
    for (double x : data) {
        if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
        if (x > max_val) max_val = x;
    }
    return max_val;
}

// Returns {mean, stdev (sample), bias-corrected skewness, bias-corrected excess kurtosis}.
inline std::vector<double> product_moments(const std::vector<double>& data) {
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    const double N = static_cast<double>(data.size());
    if (N < 4) return {kNaN, kNaN, kNaN, kNaN};

    const double shift = data[0];
    double X1 = 0.0, X2 = 0.0, X3 = 0.0, X4 = 0.0;
    for (double x : data) {
        const double y = x - shift;
        const double y2 = y * y;
        X1 += y;
        X2 += y2;
        X3 += y2 * y;
        X4 += y2 * y2;
    }
    const double U1 = X1 / N, U2 = X2 / N, U3 = X3 / N, U4 = X4 / N;
    const double m2 = (U2 - U1 * U1) * (N / (N - 1.0));  // sample variance
    const double S = std::sqrt(m2);
    const double U1_2 = U1 * U1, U1_3 = U1_2 * U1, U1_4 = U1_3 * U1;
    const double S3 = S * S * S, S4 = S3 * S;
    const double c3 = U3 - 3.0 * U1 * U2 + 2.0 * U1_3;
    const double c4 = U4 - 4.0 * U1 * U3 + 6.0 * U2 * U1_2 - 3.0 * U1_4;
    const double G = (N * N) / ((N - 1.0) * (N - 2.0)) * (c3 / S3);
    const double K = ((N * N) * (N + 1.0)) / ((N - 1.0) * (N - 2.0) * (N - 3.0)) * (c4 / S4) -
                     3.0 * (N - 1.0) * (N - 1.0) / ((N - 2.0) * (N - 3.0));
    return {shift + U1, S, G, K};
}

// Returns {L1 (L-mean), L2 (L-scale), T3 (L-skewness), T4 (L-kurtosis)}.
inline std::vector<double> linear_moments(const std::vector<double>& data) {
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    if (data.size() < 4) return {kNaN, kNaN, kNaN, kNaN};
    return detail::sample_linear_moments(data, 4);
}

// Returns the first `nmom` unbiased sample L-moments {L1, L2, T3, ..., T_nmom}
// (Hosking 1990 / SAMLMR). Throws std::out_of_range if nmom < 1; returns `nmom` NaNs if
// data.size() < nmom.
inline std::vector<double> linear_moments(const std::vector<double>& data, int nmom) {
    if (nmom < 1) throw std::out_of_range("The number of L-moments must be at least 1.");
    if (static_cast<int>(data.size()) < nmom)
        return std::vector<double>(static_cast<std::size_t>(nmom),
                                   std::numeric_limits<double>::quiet_NaN());
    return detail::sample_linear_moments(data, nmom);
}

// Returns the sample L-coefficient of variation (L-CV): L2 / L1.
inline double linear_coefficient_of_variation(const std::vector<double>& data) {
    const auto moments = linear_moments(data);
    return moments[1] / moments[0];
}

// Returns the median of a sample. For even counts, uses overflow-safe 0.5 * (lo + hi)
// (falling back to 0.5 * lo + 0.5 * hi only if lo + hi overflows). Returns NaN if any
// entry is NaN; throws std::invalid_argument on empty data.
inline double median(const std::vector<double>& data, bool data_is_sorted = false) {
    const std::size_t n = data.size();
    if (n == 0) throw std::invalid_argument("Sequence contains no elements.");
    if (data_is_sorted) {
        for (double v : data)
            if (std::isnan(v)) return std::numeric_limits<double>::quiet_NaN();
        return detail::sorted_median(data, n);
    }
    const auto sorted = detail::sorted_copy(data);
    if (std::isnan(sorted[0])) return std::numeric_limits<double>::quiet_NaN();
    return detail::sorted_median(sorted, n);
}

// Sorts the first `count` values of `values` in place and returns their median.
inline double median_in_place(std::vector<double>& values, int count) {
    if (count < 1 || static_cast<std::size_t>(count) > values.size())
        throw std::out_of_range("count must be in [1, values.size()].");
    std::sort(values.begin(), values.begin() + count, nan_safe_less);
    if (std::isnan(values[0])) return std::numeric_limits<double>::quiet_NaN();
    return detail::sorted_median(values, static_cast<std::size_t>(count));
}

// Returns the rank of each entry of the unsorted data array. Tied values (exact `==`
// equality, infinities included) receive the average rank of their run.
inline std::vector<double> ranks_in_place(const std::vector<double>& data) {
    const int n = static_cast<int>(data.size());
    std::vector<double> ranks(static_cast<std::size_t>(n), 0.0);
    if (n == 0) return ranks;

    std::vector<int> index(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) index[static_cast<std::size_t>(i)] = i;
    std::sort(index.begin(), index.end(), [&data](int a, int b) {
        return nan_safe_less(data[static_cast<std::size_t>(a)],
                             data[static_cast<std::size_t>(b)]);
    });

    std::vector<double> work(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        work[static_cast<std::size_t>(i)] =
            data[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])];

    auto ranks_ties = [&ranks, &index](int a, int b) {
        double rank = (b + a - 1) / 2.0 + 1.0;
        for (int k = a; k < b; ++k)
            ranks[static_cast<std::size_t>(index[static_cast<std::size_t>(k)])] = rank;
    };

    int previous_index = 0;
    for (int i = 1; i < n; ++i) {
        if (work[static_cast<std::size_t>(i)] == work[static_cast<std::size_t>(previous_index)])
            continue;

        if (i == previous_index + 1) {
            ranks[static_cast<std::size_t>(index[static_cast<std::size_t>(previous_index)])] =
                static_cast<double>(i);
        } else {
            ranks_ties(previous_index, i);
        }
        previous_index = i;
    }
    ranks_ties(previous_index, n);

    return ranks;
}

// Returns the rank of each entry of the unsorted data array using exact `==` equality
// (v2.3.0 removes the former DoubleMachineEpsilon tolerance test) and records each tie
// run's count minus one in the sparse output vector `ties`.
inline std::vector<double> ranks_in_place(const std::vector<double>& data,
                                          std::vector<double>& ties) {
    const int n = static_cast<int>(data.size());
    std::vector<double> ranks(static_cast<std::size_t>(n), 0.0);
    ties.assign(static_cast<std::size_t>(n), 0.0);
    if (n == 0) return ranks;

    std::vector<int> index(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) index[static_cast<std::size_t>(i)] = i;
    std::sort(index.begin(), index.end(), [&data](int a, int b) {
        return nan_safe_less(data[static_cast<std::size_t>(a)],
                             data[static_cast<std::size_t>(b)]);
    });

    std::vector<double> work(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        work[static_cast<std::size_t>(i)] =
            data[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])];

    auto ranks_ties = [&ranks, &index](int a, int b) {
        double rank = (b + a - 1) / 2.0 + 1.0;
        for (int k = a; k < b; ++k)
            ranks[static_cast<std::size_t>(index[static_cast<std::size_t>(k)])] = rank;
    };

    int previous_index = 0;
    int t = 0;
    for (int i = 1; i < n; ++i) {
        if (work[static_cast<std::size_t>(i)] == work[static_cast<std::size_t>(previous_index)]) {
            t += 1;
            continue;
        }

        if (i == previous_index + 1) {
            ranks[static_cast<std::size_t>(index[static_cast<std::size_t>(previous_index)])] =
                static_cast<double>(i);
            t = 0;
        } else {
            ranks_ties(previous_index, i);
            ties[static_cast<std::size_t>(i - 1)] = static_cast<double>(t);
            t = 0;
        }
        previous_index = i;
    }
    ranks_ties(previous_index, n);
    if (t > 0) ties[static_cast<std::size_t>(n - 1)] = static_cast<double>(t);

    return ranks;
}

// Returns the k-th percentile of `data` (k in [0, 1]) using zero-based linear
// interpolation (R `quantile()` Type 7). Uses stable sort when `!data_is_sorted`.
inline double percentile(const std::vector<double>& data, double k, bool data_is_sorted = false) {
    const int n = static_cast<int>(data.size());
    if (n == 0) throw std::invalid_argument("Sequence contains no elements.");
    if (std::isnan(k) || k < 0.0 || k > 1.0) throw std::out_of_range("k must be in [0,1].");

    std::vector<double> sorted_copy_buf;
    const std::vector<double>* sorted = &data;
    if (!data_is_sorted) {
        sorted_copy_buf = detail::sorted_copy(data);
        sorted = &sorted_copy_buf;
    }

    if (n == 1 || k == 0.0) return (*sorted)[0];
    if (k == 1.0) return (*sorted)[static_cast<std::size_t>(n - 1)];

    const double h = (n - 1) * k;
    const int lower = static_cast<int>(std::floor(h));
    const int upper = static_cast<int>(std::ceil(h));
    const double w = h - lower;
    const double lower_value = (*sorted)[static_cast<std::size_t>(lower)];
    // Preserve separate multiply and add matching C# non-FMA expression.
    volatile double interpolation =
        w * ((*sorted)[static_cast<std::size_t>(upper)] - lower_value);
    return lower_value + interpolation;
}

// Returns the k-th percentile of `data` for every k in `k`, sorting `data` once.
inline std::vector<double> percentile(const std::vector<double>& data,
                                      const std::vector<double>& k, bool data_is_sorted = false) {
    std::vector<double> sorted_copy_buf;
    const std::vector<double>* sorted = &data;
    if (!data_is_sorted) {
        sorted_copy_buf = detail::sorted_copy(data);
        sorted = &sorted_copy_buf;
    }

    std::vector<double> result(k.size());
    for (std::size_t i = 0; i < k.size(); ++i) result[i] = percentile(*sorted, k[i], true);
    return result;
}

// Returns the k-th percentile of `data` by linear interpolation between order statistics
// placed at the given plotting positions (Hyndman & Fan types 4/5/6 and named formulas).
inline double percentile(const std::vector<double>& data, double k,
                         plotting_positions::PlottingPositionType plotting_position_type,
                         bool data_is_sorted = false) {
    const std::size_t n = data.size();
    if (n == 0) throw std::invalid_argument("Sequence contains no elements.");
    if (std::isnan(k) || k < 0.0 || k > 1.0) throw std::out_of_range("k must be in [0,1].");
    double alpha_val = 0.0;
    const double h = detail::plotting_position_rank(n, k, plotting_position_type, alpha_val);

    std::vector<double> sorted_copy_buf;
    const std::vector<double>* sorted = &data;
    if (!data_is_sorted) {
        sorted_copy_buf = detail::sorted_copy(data);
        sorted = &sorted_copy_buf;
    }

    if (plotting_position_type == plotting_positions::PlottingPositionType::Weibull ||
        plotting_position_type == plotting_positions::PlottingPositionType::Blom ||
        plotting_position_type == plotting_positions::PlottingPositionType::Hazen) {
        return detail::interpolate_plotting_position(*sorted, k, h, alpha_val);
    }
    return detail::interpolate_rank(*sorted, h);
}

// Vector overload of plotting-position percentile, sorting `data` once.
inline std::vector<double> percentile(
    const std::vector<double>& data, const std::vector<double>& k,
    plotting_positions::PlottingPositionType plotting_position_type, bool data_is_sorted = false) {
    std::vector<double> result(k.size());
    if (k.empty()) return result;

    std::vector<double> sorted_copy_buf;
    const std::vector<double>* sorted = &data;
    if (!data_is_sorted) {
        sorted_copy_buf = detail::sorted_copy(data);
        sorted = &sorted_copy_buf;
    }

    for (std::size_t i = 0; i < k.size(); ++i)
        result[i] = percentile(*sorted, k[i], plotting_position_type, true);
    return result;
}

// Column-wise Type-7 percentiles over finite entries of a flat row-major (rows x cols)
// matrix. Returns a (k.size() x cols) matrix and sets `excluded` to non-finite counts.
inline std::vector<std::vector<double>> column_percentiles(const std::vector<double>& data_flat,
                                                           std::size_t rows, std::size_t cols,
                                                           const std::vector<double>& k,
                                                           std::vector<int>& excluded) {
    for (double ki : k) {
        if (std::isnan(ki) || ki < 0.0 || ki > 1.0)
            throw std::out_of_range("k must be in [0,1].");
    }
    return detail::finite_column_statistics(
        data_flat, rows, cols, k.size(),
        [&k](const std::vector<double>& col) { return percentile(col, k, false); }, excluded);
}

inline std::vector<std::vector<double>> column_percentiles(const std::vector<double>& data_flat,
                                                           std::size_t rows, std::size_t cols,
                                                           const std::vector<double>& k) {
    std::vector<int> excluded;
    return column_percentiles(data_flat, rows, cols, k, excluded);
}

inline std::vector<std::vector<double>> column_percentiles(
    const std::vector<std::vector<double>>& data, const std::vector<double>& k,
    std::vector<int>& excluded) {
    std::size_t rows = 0, cols = 0;
    const auto flat = detail::flatten_matrix_2d(data, rows, cols);
    return column_percentiles(flat, rows, cols, k, excluded);
}

inline std::vector<std::vector<double>> column_percentiles(
    const std::vector<std::vector<double>>& data, const std::vector<double>& k) {
    std::vector<int> excluded;
    return column_percentiles(data, k, excluded);
}

// Column-wise plotting-position percentiles over finite entries (flat row-major + 2D).
inline std::vector<std::vector<double>> column_percentiles(
    const std::vector<double>& data_flat, std::size_t rows, std::size_t cols,
    const std::vector<double>& k, plotting_positions::PlottingPositionType plotting_position_type,
    std::vector<int>& excluded) {
    if (!detail::is_valid_plotting_position_type(plotting_position_type))
        throw std::out_of_range("Unknown plotting position type.");
    for (double ki : k) {
        if (std::isnan(ki) || ki < 0.0 || ki > 1.0)
            throw std::out_of_range("k must be in [0,1].");
    }
    return detail::finite_column_statistics(
        data_flat, rows, cols, k.size(),
        [&k, plotting_position_type](const std::vector<double>& col) {
            return percentile(col, k, plotting_position_type, false);
        },
        excluded);
}

inline std::vector<std::vector<double>> column_percentiles(
    const std::vector<double>& data_flat, std::size_t rows, std::size_t cols,
    const std::vector<double>& k, plotting_positions::PlottingPositionType plotting_position_type) {
    std::vector<int> excluded;
    return column_percentiles(data_flat, rows, cols, k, plotting_position_type, excluded);
}

inline std::vector<std::vector<double>> column_percentiles(
    const std::vector<std::vector<double>>& data, const std::vector<double>& k,
    plotting_positions::PlottingPositionType plotting_position_type, std::vector<int>& excluded) {
    std::size_t rows = 0, cols = 0;
    const auto flat = detail::flatten_matrix_2d(data, rows, cols);
    return column_percentiles(flat, rows, cols, k, plotting_position_type, excluded);
}

inline std::vector<std::vector<double>> column_percentiles(
    const std::vector<std::vector<double>>& data, const std::vector<double>& k,
    plotting_positions::PlottingPositionType plotting_position_type) {
    std::vector<int> excluded;
    return column_percentiles(data, k, plotting_position_type, excluded);
}

// Column-wise arithmetic means over finite entries (flat row-major + 2D).
inline std::vector<double> column_means(const std::vector<double>& data_flat, std::size_t rows,
                                        std::size_t cols, std::vector<int>& excluded) {
    auto res = detail::finite_column_statistics(
        data_flat, rows, cols, 1,
        [](const std::vector<double>& col) { return std::vector<double>{mean(col)}; }, excluded);
    return res[0];
}

inline std::vector<double> column_means(const std::vector<double>& data_flat, std::size_t rows,
                                        std::size_t cols) {
    std::vector<int> excluded;
    return column_means(data_flat, rows, cols, excluded);
}

inline std::vector<double> column_means(const std::vector<std::vector<double>>& data,
                                        std::vector<int>& excluded) {
    std::size_t rows = 0, cols = 0;
    const auto flat = detail::flatten_matrix_2d(data, rows, cols);
    return column_means(flat, rows, cols, excluded);
}

inline std::vector<double> column_means(const std::vector<std::vector<double>>& data) {
    std::vector<int> excluded;
    return column_means(data, excluded);
}

// Column-wise unbiased sample variances over finite entries (flat row-major + 2D).
inline std::vector<double> column_variances(const std::vector<double>& data_flat, std::size_t rows,
                                            std::size_t cols, std::vector<int>& excluded) {
    auto res = detail::finite_column_statistics(
        data_flat, rows, cols, 1,
        [](const std::vector<double>& col) { return std::vector<double>{variance(col)}; },
        excluded);
    return res[0];
}

inline std::vector<double> column_variances(const std::vector<double>& data_flat, std::size_t rows,
                                            std::size_t cols) {
    std::vector<int> excluded;
    return column_variances(data_flat, rows, cols, excluded);
}

inline std::vector<double> column_variances(const std::vector<std::vector<double>>& data,
                                            std::vector<int>& excluded) {
    std::size_t rows = 0, cols = 0;
    const auto flat = detail::flatten_matrix_2d(data, rows, cols);
    return column_variances(flat, rows, cols, excluded);
}

inline std::vector<double> column_variances(const std::vector<std::vector<double>>& data) {
    std::vector<int> excluded;
    return column_variances(data, excluded);
}

// Column-wise unbiased sample standard deviations over finite entries (flat row-major + 2D).
inline std::vector<double> column_standard_deviations(const std::vector<double>& data_flat,
                                                      std::size_t rows, std::size_t cols,
                                                      std::vector<int>& excluded) {
    auto res = detail::finite_column_statistics(
        data_flat, rows, cols, 1,
        [](const std::vector<double>& col) {
            return std::vector<double>{standard_deviation(col)};
        },
        excluded);
    return res[0];
}

inline std::vector<double> column_standard_deviations(const std::vector<double>& data_flat,
                                                      std::size_t rows, std::size_t cols) {
    std::vector<int> excluded;
    return column_standard_deviations(data_flat, rows, cols, excluded);
}

inline std::vector<double> column_standard_deviations(
    const std::vector<std::vector<double>>& data, std::vector<int>& excluded) {
    std::size_t rows = 0, cols = 0;
    const auto flat = detail::flatten_matrix_2d(data, rows, cols);
    return column_standard_deviations(flat, rows, cols, excluded);
}

inline std::vector<double> column_standard_deviations(
    const std::vector<std::vector<double>>& data) {
    std::vector<int> excluded;
    return column_standard_deviations(data, excluded);
}

// Column-wise L-moments over finite entries (4 x cols: L1, L2, T3, T4; flat row-major + 2D).
inline std::vector<std::vector<double>> column_linear_moments(const std::vector<double>& data_flat,
                                                              std::size_t rows, std::size_t cols,
                                                              std::vector<int>& excluded) {
    return detail::finite_column_statistics(
        data_flat, rows, cols, 4,
        [](const std::vector<double>& col) { return linear_moments(col); }, excluded);
}

inline std::vector<std::vector<double>> column_linear_moments(const std::vector<double>& data_flat,
                                                              std::size_t rows, std::size_t cols) {
    std::vector<int> excluded;
    return column_linear_moments(data_flat, rows, cols, excluded);
}

inline std::vector<std::vector<double>> column_linear_moments(
    const std::vector<std::vector<double>>& data, std::vector<int>& excluded) {
    std::size_t rows = 0, cols = 0;
    const auto flat = detail::flatten_matrix_2d(data, rows, cols);
    return column_linear_moments(flat, rows, cols, excluded);
}

inline std::vector<std::vector<double>> column_linear_moments(
    const std::vector<std::vector<double>>& data) {
    std::vector<int> excluded;
    return column_linear_moments(data, excluded);
}

// Returns the Wilson score confidence interval {lower, upper} clamped to [0, 1] for a
// binomial proportion (Wilson 1927). Operation order matches Statistics.WilsonScoreInterval.
inline std::pair<double, double> wilson_score_interval(double successes, double trials,
                                                       double confidence_level) {
    if (!corehydro::numerics::is_finite(trials) || trials <= 0.0)
        throw std::out_of_range("The number of trials must be positive and finite.");
    if (std::isnan(successes) || successes < 0.0 || successes > trials)
        throw std::out_of_range(
            "The number of successes must be between zero and the number of trials.");
    if (std::isnan(confidence_level) || confidence_level <= 0.0 || confidence_level >= 1.0)
        throw std::out_of_range("The confidence level must be between 0 and 1.");

    const double z = detail::standard_normal_inverse_cdf(0.5 + confidence_level / 2.0);
    const double p_hat = successes / trials;
    const double z_squared_over_n = z * z / trials;
    const double denominator = 1.0 + z_squared_over_n;
    const double center = (p_hat + z_squared_over_n / 2.0) / denominator;
    const double half_width =
        z * std::sqrt(p_hat * (1.0 - p_hat) / trials + z_squared_over_n / (4.0 * trials)) /
        denominator;
    return {corehydro::numerics::nan_max(0.0, center - half_width),
            corehydro::numerics::nan_min(1.0, center + half_width)};
}

// Estimates the 5-number summary {min, 25th, 50th, 75th, max}.
inline std::vector<double> five_number_summary(const std::vector<double>& data) {
    if (data.empty()) throw std::invalid_argument("Sequence contains no elements.");
    std::vector<double> sorted(data);
    std::sort(sorted.begin(), sorted.end(), nan_safe_less);
    return {sorted.front(), percentile(sorted, 0.25, true), percentile(sorted, 0.50, true),
            percentile(sorted, 0.75, true), sorted.back()};
}

namespace detail {

inline double validate_weights(const std::vector<double>& data,
                               const std::vector<double>& weights) {
    if (data.size() != weights.size()) {
        throw std::invalid_argument("data and weights must have the same length");
    }
    double total = 0.0;
    for (double weight : weights) {
        if (!corehydro::numerics::is_finite(weight) || weight < 0.0) {
            throw std::out_of_range("weights must be finite and non-negative");
        }
        total += weight;
    }
    return total;
}

struct WeightedCentralSums {
    double mean;
    double s2;
    double s3;
    double s4;
};

inline WeightedCentralSums weighted_central_sums(const std::vector<double>& data,
                                                 const std::vector<double>& weights,
                                                 double total) {
    double sum = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) sum += weights[i] * data[i];
    const double weighted_mean = sum / total;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;
    double s4 = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        const double centered = data[i] - weighted_mean;
        const double w = weights[i];
        const double centered2 = centered * centered;
        volatile double w_c1 = w * centered;
        volatile double w_c2 = w * centered2;
        s1 += w_c1;
        s2 += w_c2;
        s3 += w * centered2 * centered;
        s4 += w * centered2 * centered2;
    }
    s2 -= s1 * s1 / total;
    return {weighted_mean, s2, s3, s4};
}

inline double effective_sample_size(const std::vector<double>& weights, double total,
                                    WeightType weight_type) {
    if (weight_type == WeightType::Frequency) return total;
    double sum_squares = 0.0;
    for (double weight : weights) {
        volatile double w2 = weight * weight;
        sum_squares += w2;
    }
    return total * total / sum_squares;
}

struct WeightedSample {
    std::vector<double> values;
    std::vector<double> weights;
    std::vector<double> prefix;
    double total;
};

inline WeightedSample prepare_weighted_sample(const std::vector<double>& data,
                                              const std::vector<double>& weights,
                                              bool data_is_sorted) {
    std::vector<std::pair<double, double>> pairs;
    pairs.reserve(data.size());
    for (std::size_t i = 0; i < data.size(); ++i) {
        if (weights[i] > 0.0) pairs.emplace_back(data[i], weights[i]);
    }
    if (!data_is_sorted) {
        std::sort(pairs.begin(), pairs.end(), [](const auto& left, const auto& right) {
            return nan_safe_less(left.first, right.first);
        });
    }
    WeightedSample sample;
    sample.values.reserve(pairs.size());
    sample.weights.reserve(pairs.size());
    sample.prefix.reserve(pairs.size());
    double running = 0.0;
    for (const auto& [value, weight] : pairs) {
        sample.values.push_back(value);
        sample.weights.push_back(weight);
        sample.prefix.push_back(running);
        running += weight;
    }
    sample.total = running;
    return sample;
}

inline double weighted_percentile(const WeightedSample& sample, double k) {
    const std::size_t n = sample.values.size();
    if (n == 1 || k == 0.0) return sample.values.front();
    if (k == 1.0) return sample.values.back();
    auto position = [&sample](std::size_t i) {
        const double denominator = sample.total - sample.weights[i];
        return denominator > 0.0 ? sample.prefix[i] / denominator : (i == 0 ? 0.0 : 1.0);
    };
    std::size_t low = 0;
    std::size_t high = n - 1;
    while (high - low > 1) {
        const std::size_t middle = (low + high) >> 1;
        if (position(middle) <= k)
            low = middle;
        else
            high = middle;
    }
    const double p_low = position(low);
    const double p_high = position(high);
    if (k <= p_low) return sample.values[low];
    if (k >= p_high) return sample.values[high];
    const double fraction = (k - p_low) / (p_high - p_low);
    return sample.values[low] + fraction * (sample.values[high] - sample.values[low]);
}

// Weighted plotting-position percentile helpers (Statistics.cs:2250-2386).
inline void validate_weighted_pp_sample(const std::vector<double>& data,
                                        const std::vector<double>& weights, double& total,
                                        bool& has_nan) {
    const std::size_t n = data.size();
    if (n != weights.size())
        throw std::invalid_argument("The data and weights must have the same length.");
    double sum = 0.0;
    double probe = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double weight = weights[i];
        if (!(weight >= 0.0 && weight <= std::numeric_limits<double>::max()))
            throw std::out_of_range("Weights must be finite and non-negative.");
        sum += weight;
        probe += data[i] - data[i];
    }
    total = sum;
    has_nan = false;
    if (std::isnan(probe)) {
        for (std::size_t i = 0; i < n && !has_nan; ++i) has_nan = std::isnan(data[i]);
    }
}

inline void check_weighted_pp_total(double total, bool has_nan) {
    if (std::isinf(total)) throw std::out_of_range("The total weight must be finite.");
    if (total <= 0.0) throw std::invalid_argument("The weights must not all be zero.");
    if (has_nan) throw std::invalid_argument("The data must not contain NaN.");
}

inline double sort_weighted_sample(const std::vector<double>& data,
                                   const std::vector<double>& weights, std::vector<double>& xs,
                                   std::vector<double>& ws) {
    const std::size_t n = data.size();
    std::vector<std::size_t> order(n);
    for (std::size_t i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&data](std::size_t a, std::size_t b) {
        const int cmp = compare_double_total(data[a], data[b]);
        return cmp != 0 ? cmp < 0 : a < b;
    });
    xs.resize(n);
    ws.resize(n);
    double sorted_total = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        xs[i] = data[order[i]];
        ws[i] = weights[order[i]];
        sorted_total += ws[i];
    }
    if (std::isinf(sorted_total)) throw std::out_of_range("The total weight must be finite.");
    return sorted_total;
}

inline double weighted_position_share(plotting_positions::PlottingPositionType type,
                                      double& alpha_out) {
    switch (type) {
        case plotting_positions::PlottingPositionType::KaplanMeier:
            alpha_out = 0.0;
            return 1.0;
        case plotting_positions::PlottingPositionType::Weibull:
        case plotting_positions::PlottingPositionType::Median:
        case plotting_positions::PlottingPositionType::Blom:
        case plotting_positions::PlottingPositionType::Cunnane:
        case plotting_positions::PlottingPositionType::Gringorten:
        case plotting_positions::PlottingPositionType::Hazen:
            alpha_out = plotting_positions::alpha(type);
            return 1.0 - alpha_out;
        default:
            throw std::out_of_range("Unknown plotting position type.");
    }
}

inline double weighted_position_denominator(double total, std::size_t n, double alpha_val,
                                            bool kaplan_meier) {
    return kaplan_meier ? total : total + (1.0 - 2.0 * alpha_val) * (total / static_cast<double>(n));
}

inline double weighted_pp_percentile_step(const std::vector<double>& x,
                                          const std::vector<double>& w, double denominator,
                                          double k, double share, std::size_t& index,
                                          double& before, double& previous_position,
                                          double& previous_value) {
    const std::size_t n = x.size();
    for (; index < n; ++index) {
        volatile double weighted_term = share * w[index];
        const double position = (before + weighted_term) / denominator;
        if (k <= position) {
            if (index == 0) return x[0];
            const double span = position - previous_position;
            if (span <= 0.0) return x[index];
            volatile double delta = (x[index] - previous_value) * (k - previous_position) / span;
            return previous_value + delta;
        }
        previous_position = position;
        previous_value = x[index];
        before += w[index];
    }
    return x[n - 1];
}

}  // namespace detail

// Computes the Kish effective sample size of a weight vector, (sum w)^2 / sum(w^2).
// Returns NaN for an empty vector; throws on negative/non-finite or all-zero weights.
inline double effective_sample_size(const std::vector<double>& weights) {
    const double total = detail::validate_weights(weights, weights);
    if (weights.empty()) return std::numeric_limits<double>::quiet_NaN();
    if (total <= 0.0) throw std::invalid_argument("The weights must not all be zero.");
    return detail::effective_sample_size(weights, total, WeightType::Reliability);
}

inline double mean(const std::vector<double>& data, const std::vector<double>& weights) {
    const double total = detail::validate_weights(data, weights);
    if (data.empty()) return std::numeric_limits<double>::quiet_NaN();
    if (total <= 0.0) throw std::invalid_argument("weights must not all be zero");
    double sum = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) sum += weights[i] * data[i];
    return sum / total;
}

inline double variance(const std::vector<double>& data, const std::vector<double>& weights,
                       WeightType weight_type = WeightType::Frequency) {
    const double total = detail::validate_weights(data, weights);
    if (data.size() <= 1) return std::numeric_limits<double>::quiet_NaN();
    if (total <= 0.0) throw std::invalid_argument("weights must not all be zero");
    const auto sums = detail::weighted_central_sums(data, weights, total);
    double denominator;
    if (weight_type == WeightType::Frequency) {
        denominator = total - 1.0;
    } else {
        double sum_squares = 0.0;
        for (double weight : weights) {
            volatile double w2 = weight * weight;
            sum_squares += w2;
        }
        denominator = total - sum_squares / total;
    }
    if (denominator <= 0.0) return std::numeric_limits<double>::quiet_NaN();
    return sums.s2 / denominator;
}

inline double standard_deviation(const std::vector<double>& data,
                                 const std::vector<double>& weights,
                                 WeightType weight_type = WeightType::Frequency) {
    return std::sqrt(variance(data, weights, weight_type));
}

inline double skewness(const std::vector<double>& data, const std::vector<double>& weights,
                       WeightType weight_type = WeightType::Frequency) {
    const double total = detail::validate_weights(data, weights);
    if (data.empty()) return std::numeric_limits<double>::quiet_NaN();
    if (total <= 0.0) throw std::invalid_argument("weights must not all be zero");
    const auto sums = detail::weighted_central_sums(data, weights, total);
    const double n = detail::effective_sample_size(weights, total, weight_type);
    if (n <= 2.0) return std::numeric_limits<double>::quiet_NaN();
    const double m2 = sums.s2 / total;
    const double m3 = sums.s3 / total;
    const double g = m3 / std::pow(m2, 1.5);
    return std::sqrt(n * (n - 1.0)) / (n - 2.0) * g;
}

inline double kurtosis(const std::vector<double>& data, const std::vector<double>& weights,
                       WeightType weight_type = WeightType::Frequency) {
    const double total = detail::validate_weights(data, weights);
    if (data.empty()) return std::numeric_limits<double>::quiet_NaN();
    if (total <= 0.0) throw std::invalid_argument("weights must not all be zero");
    const auto sums = detail::weighted_central_sums(data, weights, total);
    const double n = detail::effective_sample_size(weights, total, weight_type);
    if (n <= 3.0) return std::numeric_limits<double>::quiet_NaN();
    const double m2 = sums.s2 / total;
    const double m4 = sums.s4 / total;
    const double a = n * (n + 1.0) / ((n - 1.0) * (n - 2.0) * (n - 3.0));
    const double b = m4 / (m2 * m2) * ((n - 1.0) * (n - 1.0) / n);
    const double c = (n - 1.0) * (n - 1.0) / ((n - 2.0) * (n - 3.0));
    return a * b - 3.0 * c;
}

inline double percentile(const std::vector<double>& data, double k,
                         const std::vector<double>& weights, bool data_is_sorted = false) {
    const double total = detail::validate_weights(data, weights);
    if (data.empty()) throw std::invalid_argument("Sequence contains no elements.");
    if (std::isnan(k) || k < 0.0 || k > 1.0) throw std::out_of_range("k must be in [0,1].");
    if (total <= 0.0) throw std::invalid_argument("weights must not all be zero");
    return detail::weighted_percentile(
        detail::prepare_weighted_sample(data, weights, data_is_sorted), k);
}

inline std::vector<double> percentile(const std::vector<double>& data,
                                      const std::vector<double>& k,
                                      const std::vector<double>& weights,
                                      bool data_is_sorted = false) {
    const double total = detail::validate_weights(data, weights);
    if (k.empty()) return {};
    if (data.empty()) throw std::invalid_argument("Sequence contains no elements.");
    if (total <= 0.0) throw std::invalid_argument("weights must not all be zero");
    const auto sample = detail::prepare_weighted_sample(data, weights, data_is_sorted);
    std::vector<double> result;
    result.reserve(k.size());
    for (double probability : k) {
        if (std::isnan(probability) || probability < 0.0 || probability > 1.0) {
            throw std::out_of_range("k must be in [0,1].");
        }
        result.push_back(detail::weighted_percentile(sample, probability));
    }
    return result;
}

// Weighted k-th percentile at weighted plotting positions (e.g. weighted Hazen).
inline double percentile(const std::vector<double>& data, double k,
                         const std::vector<double>& weights,
                         plotting_positions::PlottingPositionType plotting_position_type,
                         bool data_is_sorted = false) {
    double total = 0.0;
    bool has_nan = false;
    detail::validate_weighted_pp_sample(data, weights, total, has_nan);
    if (data.empty()) throw std::invalid_argument("Sequence contains no elements.");
    if (std::isnan(k) || k < 0.0 || k > 1.0) throw std::out_of_range("k must be in [0,1].");
    double alpha_val = 0.0;
    const double share = detail::weighted_position_share(plotting_position_type, alpha_val);
    detail::check_weighted_pp_total(total, has_nan);
    const bool kaplan_meier =
        (plotting_position_type == plotting_positions::PlottingPositionType::KaplanMeier);

    std::vector<double> xs_buf, ws_buf;
    const std::vector<double>* x_ptr = &data;
    const std::vector<double>* w_ptr = &weights;
    if (!data_is_sorted) {
        total = detail::sort_weighted_sample(data, weights, xs_buf, ws_buf);
        x_ptr = &xs_buf;
        w_ptr = &ws_buf;
    }
    const double denominator =
        detail::weighted_position_denominator(total, x_ptr->size(), alpha_val, kaplan_meier);
    std::size_t index = 0;
    double before = 0.0;
    double previous_position = std::numeric_limits<double>::quiet_NaN();
    double previous_value = std::numeric_limits<double>::quiet_NaN();
    return detail::weighted_pp_percentile_step(*x_ptr, *w_ptr, denominator, k, share, index, before,
                                               previous_position, previous_value);
}

// Vector overload of weighted plotting-position percentile (one sweep in ascending k order).
inline std::vector<double> percentile(
    const std::vector<double>& data, const std::vector<double>& k,
    const std::vector<double>& weights,
    plotting_positions::PlottingPositionType plotting_position_type, bool data_is_sorted = false) {
    double total = 0.0;
    bool has_nan = false;
    detail::validate_weighted_pp_sample(data, weights, total, has_nan);
    const std::size_t m = k.size();
    if (m == 0) return {};
    if (data.empty()) throw std::invalid_argument("Sequence contains no elements.");
    bool ascending = true;
    for (std::size_t j = 0; j < m; ++j) {
        const double kj = k[j];
        if (std::isnan(kj) || kj < 0.0 || kj > 1.0)
            throw std::out_of_range("k must be in [0,1].");
        if (j > 0 && kj < k[j - 1]) ascending = false;
    }
    double alpha_val = 0.0;
    const double share = detail::weighted_position_share(plotting_position_type, alpha_val);
    detail::check_weighted_pp_total(total, has_nan);
    const bool kaplan_meier =
        (plotting_position_type == plotting_positions::PlottingPositionType::KaplanMeier);

    std::vector<double> xs_buf, ws_buf;
    const std::vector<double>* x_ptr = &data;
    const std::vector<double>* w_ptr = &weights;
    if (!data_is_sorted) {
        total = detail::sort_weighted_sample(data, weights, xs_buf, ws_buf);
        x_ptr = &xs_buf;
        w_ptr = &ws_buf;
    }
    const double denominator =
        detail::weighted_position_denominator(total, x_ptr->size(), alpha_val, kaplan_meier);

    std::vector<std::size_t> order;
    if (!ascending) {
        order.resize(m);
        for (std::size_t j = 0; j < m; ++j) order[j] = j;
        std::sort(order.begin(), order.end(),
                  [&k](std::size_t a, std::size_t b) { return k[a] < k[b]; });
    }
    std::vector<double> result(m);
    std::size_t index = 0;
    double before = 0.0;
    double previous_position = std::numeric_limits<double>::quiet_NaN();
    double previous_value = std::numeric_limits<double>::quiet_NaN();
    for (std::size_t j = 0; j < m; ++j) {
        const std::size_t target = ascending ? j : order[j];
        result[target] = detail::weighted_pp_percentile_step(
            *x_ptr, *w_ptr, denominator, k[target], share, index, before, previous_position,
            previous_value);
    }
    return result;
}

// Returns the standardized values (x - mean) / sd (from Tools.cs; lives here to avoid
// a circular include with tools.hpp).
inline std::vector<double> standardize(const std::vector<double>& values) {
    std::vector<double> result(values.size(), 0.0);
    const double mu = mean(values);
    const double sd = standard_deviation(values);
    if (sd <= 0.0 || std::isnan(sd)) return result;
    for (std::size_t i = 0; i < values.size(); ++i) result[i] = (values[i] - mu) / sd;
    return result;
}

// Computes the entropy of `data` under `pdf`: -sum(p * log(p)) for p > 0.
inline double entropy(const std::vector<double>& data,
                      const std::function<double(double)>& pdf) {
    double sum = 0.0;
    for (double x : data) {
        const double p = pdf(x);
        if (p > 0.0) sum += p * std::log(p);
    }
    return -sum;
}

}  // namespace corehydro::numerics::data
