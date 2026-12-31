// ported from: Numerics/Utilities/Tools.cs @ f97fb00
// Shared numerical constants, compensated summation, log-sum-exp, hypot, log1p/expm1
// (scalar + vector), and general scalar/vector utility functions.
//
// Notes on history and scope:
// - `clamped_log10` mirrors Tools.Log10 (NaN-safe `x >= 0.0` floor at 1E-16).
// - `Tools.ParallelAdd` is intentionally omitted: the C++ core performs serial reductions
//   by design (no interlocked parallel accumulation).
// - `Tools.Standardize` lives in `numerics/data/statistics.hpp` rather than here to avoid
//   a circular include with `Statistics.MeanStandardDeviation`.
// - v2.3.0 sync (@ f97fb00): adds kSingleMachineEpsilon (exact 2^-24), kGoldenRatio,
//   clamp, hypot, compensated log1p over all finite x > -1, updated expm1 (|x| > 0.5 direct
//   branch), vector overloads of log1p/expm1, internal log-space helpers (log1mexp,
//   expm1_minus_x, log1p_minus_x), Neumaier/Kahan primitives and compensated_sum /
//   compensated_cumulative_sum, and Blanchard-Higham-Higham log_sum_exp (pair, vector,
//   flat row-major matrix, and 2D vector overloads).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace corehydro::numerics {

inline constexpr double kDoubleMachineEpsilon = 1.11022302462516E-16;
inline constexpr float kSingleMachineEpsilon = 5.9604644775390625E-08f;  // exact 2^-24
inline constexpr double kPi = 3.14159265358979323846;  // M_PI is non-standard (absent on MSVC)
inline constexpr double kEuler = 0.5772156649015328606065120;  // Euler-Mascheroni gamma
inline constexpr double kGoldenRatio = 1.61803398874989484820;
inline constexpr double kSqrt2 = 1.4142135623730950488016887;
inline constexpr double kSqrt2PI = 2.50662827463100050242E0;
inline constexpr double kLogSqrt2PI = 0.91893853320467274178032973640562;
inline constexpr double kLogSqrt2Pi = kLogSqrt2PI;  // case alias for downstream callers
inline constexpr double kLog2 = 0.69314718055994530941723212145818;  // ln(2)
inline constexpr double kE    = 2.71828182845904523536028747135266;  // e = exp(1)

// Returns true iff x is neither NaN nor +-infinity (mirrors Tools.IsFinite).
inline bool is_finite(double x) { return !(std::isnan(x) || std::isinf(x)); }

// NaN-safe strict weak ordering matching C# double.CompareTo (NaN < all numbers, NaN == NaN).
inline int compare_double_total(double a, double b) {
    const bool a_nan = std::isnan(a);
    const bool b_nan = std::isnan(b);
    if (a_nan || b_nan) return a_nan == b_nan ? 0 : (a_nan ? -1 : 1);
    return a < b ? -1 : (a > b ? 1 : 0);
}

inline bool nan_safe_less(double a, double b) { return compare_double_total(a, b) < 0; }
inline bool nan_safe_greater(double a, double b) { return compare_double_total(a, b) > 0; }

// NaN-propagating min/max matching C# Math.Min / Math.Max.
inline double nan_min(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
    return std::min(a, b);
}

inline double nan_max(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
    return std::max(a, b);
}

// Returns true iff n is a positive power of two (mirrors Tools.IsPowerOfTwo).
inline bool is_power_of_two(int n) { return n > 0 && (n & (n - 1)) == 0; }

// Returns x clamped to [min_val, max_val], preserving signed zero and propagating NaN
// (mirrors Tools.Clamp).
inline double clamp(double x, double min_val, double max_val) {
    return x < min_val ? min_val : (x > max_val ? max_val : x);
}

// Returns sqrt(a^2 + b^2) without destructive underflow or overflow (mirrors Tools.Hypot).
// Follows IEEE 754 / C99: an infinite argument returns +inf even when the other is NaN.
inline double hypot(double a, double b) {
    double absa = std::fabs(a);
    double absb = std::fabs(b);
    if ((std::isinf(absa) && absa > 0.0) || (std::isinf(absb) && absb > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    if (std::isnan(absa) || std::isnan(absb)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (absa > absb) {
        double r = absb / absa;
        return absa * std::sqrt(1.0 + r * r);
    }
    if (absb == 0.0) return 0.0;
    double s = absa / absb;
    return absb * std::sqrt(1.0 + s * s);
}

// Returns the squared value of a (mirrors Tools.Sqr).
inline double sqr(double a) { return a * a; }

// Returns the value of a with the sign of b (mirrors Tools.Sign).
inline double sign(double a, double b) {
    return b >= 0.0 ? (a >= 0.0 ? a : -a) : (a >= 0.0 ? -a : a);
}

// Integer exponentiation via binary squaring (mirrors Tools.Pow).
inline double pow(double a, int b) {
    if (b == 0) return 1.0;
    if (a == 1.0) return 1.0;
    if (a == -1.0) return (b & 1) == 0 ? 1.0 : -1.0;
    bool neg = b < 0;
    long long n = b;
    if (neg) n = -n;
    double result = 1.0;
    double base_val = a;
    while (n > 0) {
        if ((n & 1LL) != 0) result *= base_val;
        base_val *= base_val;
        n >>= 1;
    }
    if (neg) {
        if (result == 0.0) return std::numeric_limits<double>::infinity();
        return 1.0 / result;
    }
    return result;
}

// Clamped base-10 logarithm: ported from Tools.Log10. Values in [0, 1E-16) are raised to
// 1E-16 before taking std::log10; negative values and NaN propagate through std::log10.
inline double clamped_log10(double x) {
    if (x < 1E-16 && x >= 0.0) x = 1E-16;
    return std::log10(x);
}

// Computes log(1 + x) without cancellation using compensated evaluation at every finite
// x > -1 (mirrors Tools.Log1p @ f97fb00).
inline double log1p(double x) {
    double y = 1.0 + x;
    if (!(y > 0.0) || std::isinf(y)) return std::log(y);
    return std::log(y) - ((y - 1.0) - x) / y;
}

// Computes exp(x) - 1 without cancellation near zero (mirrors Tools.Expm1 @ f97fb00).
inline double expm1(double x) {
    if (std::fabs(x) > 0.5) return std::exp(x) - 1.0;
    double u = std::exp(x);
    if (u == 1.0) return x;
    return (u - 1.0) * x / std::log(u);
}

// Vector overload of log1p (mirrors Tools.Log1p(IList<double>) @ f97fb00).
inline std::vector<double> log1p(const std::vector<double>& values) {
    std::vector<double> result(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        result[i] = log1p(values[i]);
    }
    return result;
}

// Vector overload of expm1 (mirrors Tools.Expm1(IList<double>) @ f97fb00).
inline std::vector<double> expm1(const std::vector<double>& values) {
    std::vector<double> result(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        result[i] = expm1(values[i]);
    }
    return result;
}

// Computes log(1 - exp(a)) for a <= 0, returning NaN for a > 0 or NaN
// (mirrors internal Tools.Log1mExp @ f97fb00).
inline double log1mexp(double a) {
    if (a > 0.0 || std::isnan(a)) return std::numeric_limits<double>::quiet_NaN();
    return a < -0.69314718055994530942 ? log1p(-std::exp(a)) : std::log(-expm1(a));
}

// Cancellation-free exp(x) - 1 - x (mirrors internal Tools.Expm1MinusX @ f97fb00).
inline double expm1_minus_x(double x) {
    if (std::fabs(x) >= 0.5) return expm1(x) - x;
    double term = x * x / 2.0;
    double sum = term;
    for (int n = 3; n < 60; ++n) {
        term *= x / static_cast<double>(n);
        sum += term;
        if (std::fabs(term) <= std::fabs(sum) * 1E-17) break;
    }
    return sum;
}

// Cancellation-free log(1 + x) - x (mirrors internal Tools.Log1pMinusX @ f97fb00).
inline double log1p_minus_x(double x) {
    if (std::fabs(x) >= 0.25) return log1p(x) - x;
    double power = -x * x;
    double sum = power / 2.0;
    for (int n = 3; n < 100; ++n) {
        power *= -x;
        double term = power / static_cast<double>(n);
        sum += term;
        if (std::fabs(term) <= std::fabs(sum) * 1E-17) break;
    }
    return sum;
}

// Adds one value to a Neumaier running sum and compensation (mirrors Tools.NeumaierAdd).
inline void neumaier_add(double& sum, double& compensation, double value) {
    double t = sum + value;
    if (std::fabs(sum) >= std::fabs(value)) {
        compensation += (sum - t) + value;
    } else {
        compensation += (value - t) + sum;
    }
    sum = t;
}

// Returns the final value of a Neumaier running sum (mirrors Tools.NeumaierResult).
inline double neumaier_result(double sum, double compensation) {
    return is_finite(sum) ? sum + compensation : sum;
}

// Adds one value to a classic Kahan running sum and compensation (mirrors Tools.KahanAdd).
inline void kahan_add(double& sum, double& compensation, double value) {
    double a = value - compensation;
    double f = sum + a;
    compensation = (f - sum) - a;
    sum = f;
}

namespace detail {

inline double compensated_result(double sum, double correction, bool kahan) {
    return kahan ? sum : neumaier_result(sum, correction);
}

inline double log_sum_exp_result(double max_val, int count, double rest) {
    if (count > 1) rest /= static_cast<double>(count);
    return log1p(rest) + std::log(static_cast<double>(count)) + max_val;
}

}  // namespace detail

// Returns the compensated sum of a contiguous raw buffer (Neumaier by default, or Kahan).
// Returns NaN when count is 0.
inline double compensated_sum(const double* data, std::size_t count, bool kahan = false) {
    if (count == 0) return std::numeric_limits<double>::quiet_NaN();
    if (data == nullptr) throw std::invalid_argument("compensated_sum: data must not be null");
    double sum = 0.0;
    double correction = 0.0;
    if (kahan) {
        for (std::size_t i = 0; i < count; ++i) kahan_add(sum, correction, data[i]);
    } else {
        for (std::size_t i = 0; i < count; ++i) neumaier_add(sum, correction, data[i]);
    }
    return detail::compensated_result(sum, correction, kahan);
}

// Returns the compensated sum over a strided raw buffer slice:
// data[offset + i * stride] for i in [0, count). Returns NaN when count is 0.
inline double compensated_sum(const double* data, std::size_t offset, std::size_t count,
                              std::size_t stride, bool kahan = false) {
    if (count == 0) return std::numeric_limits<double>::quiet_NaN();
    if (data == nullptr) throw std::invalid_argument("compensated_sum: data must not be null");
    if (stride == 0) throw std::invalid_argument("compensated_sum: stride must be positive");
    double sum = 0.0;
    double correction = 0.0;
    if (kahan) {
        for (std::size_t i = 0; i < count; ++i) {
            kahan_add(sum, correction, data[offset + i * stride]);
        }
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            neumaier_add(sum, correction, data[offset + i * stride]);
        }
    }
    return detail::compensated_result(sum, correction, kahan);
}

// Returns the compensated sum of a vector (mirrors Tools.CompensatedSum(IList<double>, bool)).
// Returns NaN when values is empty.
inline double compensated_sum(const std::vector<double>& values, bool kahan = false) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    return compensated_sum(values.data(), values.size(), kahan);
}

// Returns the compensated sum over a bounds-checked strided slice of a vector:
// values[offset + i * stride] for i in [0, count). Returns NaN when count is 0.
inline double compensated_sum(const std::vector<double>& values, std::size_t offset,
                              std::size_t count, std::size_t stride, bool kahan = false) {
    if (offset > values.size()) {
        throw std::out_of_range("compensated_sum: offset out of range");
    }
    if (count == 0) return std::numeric_limits<double>::quiet_NaN();
    if (offset >= values.size()) {
        throw std::out_of_range("compensated_sum: offset out of range");
    }
    if (stride == 0) throw std::invalid_argument("compensated_sum: stride must be positive");
    if (count - 1 > (values.size() - 1 - offset) / stride) {
        throw std::out_of_range("compensated_sum: strided slice exceeds vector length");
    }
    return compensated_sum(values.data(), offset, count, stride, kahan);
}

// Returns the compensated sum of indicator-selected entries
// (mirrors Tools.CompensatedSum(IList<double>, IList<int>, bool, bool)).
// Returns 0 when none is selected, or NaN when values is empty or lengths differ.
inline double compensated_sum(const std::vector<double>& values,
                              const std::vector<int>& indicators, bool use_complement = false,
                              bool kahan = false) {
    if (values.empty() || indicators.size() != values.size()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    int selected = use_complement ? 0 : 1;
    double sum = 0.0;
    double correction = 0.0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (indicators[i] != selected) continue;
        if (kahan)
            kahan_add(sum, correction, values[i]);
        else
            neumaier_add(sum, correction, values[i]);
    }
    return detail::compensated_result(sum, correction, kahan);
}

// Returns the compensated sum of gathered indices values[indices[i]] for i in
// [start, start + count) (mirrors Tools.CompensatedSum(IList<double>, IList<int>, int, int, bool)).
// Returns NaN when count is 0. Throws std::out_of_range on invalid start/count or gathered index.
inline double compensated_sum(const std::vector<double>& values, const std::vector<int>& indices,
                              int start, int count, bool kahan = false) {
    if (start < 0) {
        throw std::out_of_range("compensated_sum: start must not be negative");
    }
    const std::size_t ustart = static_cast<std::size_t>(start);
    if (count < 0 || ustart > indices.size() ||
        static_cast<std::size_t>(count) > indices.size() - ustart) {
        throw std::out_of_range("compensated_sum: range must lie within indices");
    }
    if (count == 0) return std::numeric_limits<double>::quiet_NaN();
    const std::size_t n = values.size();
    const std::size_t end = ustart + static_cast<std::size_t>(count);
    double sum = 0.0;
    double correction = 0.0;
    for (std::size_t i = ustart; i < end; ++i) {
        int j = indices[i];
        if (j < 0 || static_cast<std::size_t>(j) >= n) {
            throw std::out_of_range("compensated_sum: gathered index out of range");
        }
        if (kahan)
            kahan_add(sum, correction, values[static_cast<std::size_t>(j)]);
        else
            neumaier_add(sum, correction, values[static_cast<std::size_t>(j)]);
    }
    return detail::compensated_result(sum, correction, kahan);
}

// Returns the compensated cumulative sums of values
// (mirrors Tools.CompensatedCumulativeSum(IList<double>, bool)).
inline std::vector<double> compensated_cumulative_sum(const std::vector<double>& values,
                                                      bool kahan = false) {
    std::vector<double> result(values.size());
    double sum = 0.0;
    double correction = 0.0;
    if (kahan) {
        for (std::size_t i = 0; i < values.size(); ++i) {
            kahan_add(sum, correction, values[i]);
            result[i] = sum;
        }
    } else {
        for (std::size_t i = 0; i < values.size(); ++i) {
            neumaier_add(sum, correction, values[i]);
            result[i] = neumaier_result(sum, correction);
        }
    }
    return result;
}

// Returns the sum product of two lists of values (mirrors Tools.SumProduct).
// Empty or length-mismatched inputs return NaN.
inline double sum_product(const std::vector<double>& values1, const std::vector<double>& values2) {
    if (values1.empty()) return std::numeric_limits<double>::quiet_NaN();
    if (values2.size() != values1.size()) return std::numeric_limits<double>::quiet_NaN();
    double sum = 0.0;
    for (std::size_t i = 0; i < values1.size(); ++i) sum += values1[i] * values2[i];
    return sum;
}

// Returns the Euclidean distance between two points after min-max normalization
// (mirrors Tools.NormalizedDistance).
inline double normalized_distance(const std::vector<double>& x, const std::vector<double>& y,
                                  const std::vector<double>& lower,
                                  const std::vector<double>& upper) {
    double d = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        double range = upper[i] - lower[i];
        if (range <= 0.0 || std::isnan(range)) {
            continue;
        }
        double xi = (x[i] - lower[i]) / range;
        double yi = (y[i] - lower[i]) / range;
        double dx = xi - yi;
        d += dx * dx;
    }
    return std::sqrt(d);
}

// Returns the Euclidean distance between two 2-D points (mirrors Tools.Distance 4-arg).
inline double distance(double x1, double y1, double x2, double y2) {
    double dx = x2 - x1;
    double dy = y2 - y1;
    return std::sqrt(dx * dx + dy * dy);
}

// Returns the Euclidean distance between two points (mirrors Tools.Distance IList overload).
inline double distance(const std::vector<double>& x, const std::vector<double>& y) {
    double d = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        double dx = x[i] - y[i];
        d += dx * dx;
    }
    return std::sqrt(d);
}

// Log-sum-exponential for two values using Blanchard-Higham-Higham shifted log1p
// (mirrors Tools.LogSumExp(double, double) @ f97fb00).
inline double log_sum_exp(double u, double v) {
    if (std::isnan(u) || std::isnan(v)) return std::numeric_limits<double>::quiet_NaN();
    double max_val = std::max(u, v);
    if (std::isinf(max_val)) return max_val;
    if (u == v) return detail::log_sum_exp_result(max_val, 2, 0.0);
    return detail::log_sum_exp_result(max_val, 1, std::exp(std::min(u, v) - max_val));
}

// Log-sum-exponential for a list of values using Neumaier compensated sum + shifted log1p
// (mirrors Tools.LogSumExp(IList<double>) @ f97fb00).
// Returns -inf for an empty list or all -inf, +inf if any entry is +inf (and none NaN),
// and NaN if any entry is NaN.
inline double log_sum_exp(const std::vector<double>& values) {
    if (values.empty()) return -std::numeric_limits<double>::infinity();
    double max_val = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < values.size(); ++i) {
        double v = values[i];
        if (std::isnan(v)) return std::numeric_limits<double>::quiet_NaN();
        if (v > max_val) max_val = v;
    }
    if (std::isinf(max_val)) return max_val;
    int count = 0;
    double sum = 0.0;
    double compensation = 0.0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        double v = values[i];
        if (v == max_val)
            ++count;
        else
            neumaier_add(sum, compensation, std::exp(v - max_val));
    }
    return detail::log_sum_exp_result(max_val, count, neumaier_result(sum, compensation));
}

// Log-sum-exponential across axis 0 (columns, returning cols values) or axis 1 (rows,
// returning rows values) of a row-major flat matrix (mirrors Tools.LogSumExp(double[,], int)).
inline std::vector<double> log_sum_exp(const std::vector<double>& matrix_flat, std::size_t rows,
                                       std::size_t cols, int axis) {
    if (axis != 0 && axis != 1) {
        throw std::out_of_range("log_sum_exp: axis must be 0 or 1");
    }
    if (rows != 0 && cols > std::numeric_limits<std::size_t>::max() / rows) {
        throw std::invalid_argument("log_sum_exp: matrix dimensions overflow");
    }
    if (matrix_flat.size() != rows * cols) {
        throw std::invalid_argument("log_sum_exp: matrix_flat size must equal rows * cols");
    }

    const double kNegInf = -std::numeric_limits<double>::infinity();
    const double kNaN = std::numeric_limits<double>::quiet_NaN();

    if (axis == 1) {
        std::vector<double> row_result(rows);
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t base = r * cols;
            double max_val = kNegInf;
            for (std::size_t c = 0; c < cols; ++c) {
                double v = matrix_flat[base + c];
                if (std::isnan(v)) {
                    max_val = kNaN;
                    break;
                }
                if (v > max_val) max_val = v;
            }
            if (std::isnan(max_val) || std::isinf(max_val)) {
                row_result[r] = max_val;
                continue;
            }
            int count = 0;
            double sum = 0.0;
            double compensation = 0.0;
            for (std::size_t c = 0; c < cols; ++c) {
                double v = matrix_flat[base + c];
                if (v == max_val)
                    ++count;
                else
                    neumaier_add(sum, compensation, std::exp(v - max_val));
            }
            row_result[r] =
                detail::log_sum_exp_result(max_val, count, neumaier_result(sum, compensation));
        }
        return row_result;
    }

    std::vector<double> maxima(cols, kNegInf);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t base = r * cols;
        for (std::size_t c = 0; c < cols; ++c) {
            if (std::isnan(maxima[c])) continue;
            double v = matrix_flat[base + c];
            if (std::isnan(v))
                maxima[c] = kNaN;
            else if (v > maxima[c])
                maxima[c] = v;
        }
    }
    std::vector<int> counts(cols, 0);
    std::vector<double> sums(cols, 0.0);
    std::vector<double> compensations(cols, 0.0);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t base = r * cols;
        for (std::size_t c = 0; c < cols; ++c) {
            double max_val = maxima[c];
            if (std::isnan(max_val) || std::isinf(max_val)) continue;
            double v = matrix_flat[base + c];
            if (v == max_val)
                ++counts[c];
            else
                neumaier_add(sums[c], compensations[c], std::exp(v - max_val));
        }
    }
    std::vector<double> result(cols);
    for (std::size_t c = 0; c < cols; ++c) {
        double max_val = maxima[c];
        result[c] = (std::isnan(max_val) || std::isinf(max_val))
                        ? max_val
                        : detail::log_sum_exp_result(
                              max_val, counts[c], neumaier_result(sums[c], compensations[c]));
    }
    return result;
}

// Convenience 2D-vector overload of log_sum_exp (rectangular matrix, no Matrix include).
inline std::vector<double> log_sum_exp(const std::vector<std::vector<double>>& matrix, int axis) {
    if (axis != 0 && axis != 1) {
        throw std::out_of_range("log_sum_exp: axis must be 0 or 1");
    }
    const std::size_t rows = matrix.size();
    const std::size_t cols = rows == 0 ? 0 : matrix[0].size();
    std::vector<double> flat;
    flat.reserve(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
        if (matrix[r].size() != cols) {
            throw std::invalid_argument("log_sum_exp: matrix rows must have equal length");
        }
        flat.insert(flat.end(), matrix[r].begin(), matrix[r].end());
    }
    return log_sum_exp(flat, rows, cols, axis);
}

}  // namespace corehydro::numerics
