// ported from: Numerics/Distributions/Univariate/Base/DistributionNumerics.cs @ f97fb00
//           +  Numerics/Distributions/Univariate/Base/DistributionParameterBounds.cs @ 7e8e8d1
//           +  Numerics/Distributions/Univariate/Base/DistributionTailTransform.cs @ f97fb00
//           +  Numerics/Distributions/Univariate/Base/DistributionUncertaintyNumerics.cs @ f97fb00
//
// Note: XML configuration attribute helpers (WriteConfigurationAttributes/ReadConfigurationAttributes)
// and Parallel.For element-range helpers (ForEachElementRange) in DistributionNumerics.cs are
// desktop/threading plumbing omitted in this serial header-only C++17 core.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "corehydro/numerics/distributions/base/i_standard_error.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions::distribution_numerics {

using Constraints = std::tuple<std::vector<double>, std::vector<double>, std::vector<double>>;

// Typed subclass of std::out_of_range for sample-validation errors (mirrors C#
// ArgumentOutOfRangeException(..., "sample") / ArgumentException(..., "sample") so BestFit's
// TryGetDefaultParameterConstraints can distinguish sample-domain rejections from unrelated
// runtime errors without breaking any caller that catches std::out_of_range).
class SampleValidationError : public std::out_of_range {
   public:
    using std::out_of_range::out_of_range;
};

inline bool finite(double value) { return std::isfinite(value); }

template <class Legacy, class Fallback>
Constraints prefer_legacy_constraints(Legacy&& legacy, Fallback&& fallback) {
    try {
        Constraints result = legacy();
        const auto& initial = std::get<0>(result);
        const auto& lower = std::get<1>(result);
        const auto& upper = std::get<2>(result);
        bool usable = initial.size() == lower.size() && lower.size() == upper.size();
        for (std::size_t i = 0; usable && i < initial.size(); ++i)
            usable = finite(initial[i]) && finite(lower[i]) && finite(upper[i]) &&
                     lower[i] < upper[i] && lower[i] <= initial[i] && initial[i] <= upper[i];
        if (usable) return result;
    } catch (const std::exception&) {
    }
    return fallback();
}

inline double sample_min(const std::vector<double>& values) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    double min_val = std::numeric_limits<double>::infinity();
    for (double v : values) {
        if (std::isnan(v)) return std::numeric_limits<double>::quiet_NaN();
        if (v < min_val) min_val = v;
    }
    return min_val;
}

inline double sample_max(const std::vector<double>& values) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    double max_val = -std::numeric_limits<double>::infinity();
    for (double v : values) {
        if (std::isnan(v)) return std::numeric_limits<double>::quiet_NaN();
        if (v > max_val) max_val = v;
    }
    return max_val;
}

inline double sample_mean(const std::vector<double>& values) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    double sum = 0.0;
    for (double v : values) sum += v;
    return sum / static_cast<double>(values.size());
}

template <class MomentMode>
Constraints legacy_min_mode_max_constraints(const std::vector<double>& sample,
                                            MomentMode&& moment_mode) {
    const double min_val = sample_min(sample);
    const double max_val = sample_max(sample);
    const double mean_val = sample_mean(sample);
    const double mode_val = moment_mode(mean_val, min_val, max_val);
    std::vector<double> initial = {min_val - kDoubleMachineEpsilon, mode_val,
                                   max_val + kDoubleMachineEpsilon};
    std::vector<double> lower = {
        -std::pow(10.0, std::ceil(std::log10(std::fabs(min_val)) + 1.0)), min_val, max_val};
    std::vector<double> upper = {
        min_val, max_val, std::pow(10.0, std::ceil(std::log10(std::fabs(max_val)) + 1.0))};
    return Constraints(std::move(initial), std::move(lower), std::move(upper));
}

template <class MomentMode>
Constraints robust_min_mode_max_constraints(const std::vector<double>& sample,
                                            MomentMode&& moment_mode) {
    const double min_val = sample_min(sample);
    const double max_val = sample_max(sample);
    const double mean_val = sample_mean(sample);
    const double mode_val = clamp(moment_mode(mean_val, min_val, max_val), min_val, max_val);
    double scale = std::max(std::max(std::fabs(min_val), std::fabs(max_val)), max_val - min_val);
    if (!(scale > 0.0)) scale = 1.0;
    const double bound = std::pow(10.0, std::ceil(std::log10(scale) + 1.0));
    std::vector<double> initial = {min_val - kDoubleMachineEpsilon, mode_val,
                                   max_val + kDoubleMachineEpsilon};
    std::vector<double> lower = {-bound, min_val, max_val};
    std::vector<double> upper = {min_val, max_val, bound};
    return Constraints(std::move(initial), std::move(lower), std::move(upper));
}

// Initial values and bounds of a three-parameter (min, mode, max) distribution fitted to a
// sample (Triangular, Pert). Mirrors DistributionNumerics.MinModeMaxConstraints @ f97fb00.
template <class MomentMode>
Constraints min_mode_max_constraints(const std::vector<double>& sample, MomentMode&& moment_mode) {
    return prefer_legacy_constraints(
        [&]() { return legacy_min_mode_max_constraints(sample, moment_mode); },
        [&]() { return robust_min_mode_max_constraints(sample, moment_mode); });
}

inline double standardize(double x, double location, double scale) {
    double difference = x - location;
    return std::isinf(difference) && finite(x) && finite(location)
               ? x / scale - location / scale
               : difference / scale;
}

inline double log1m_exp(double a) { return corehydro::numerics::log1mexp(a); }

inline double log_difference(double a, double b) {
    if (std::isnan(a) || std::isnan(b) || b > a) return std::numeric_limits<double>::quiet_NaN();
    if (a == b) return -std::numeric_limits<double>::infinity();
    return a + log1m_exp(b - a);
}

inline double log_sum(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
    if (a == std::numeric_limits<double>::infinity() ||
        b == std::numeric_limits<double>::infinity())
        return std::numeric_limits<double>::infinity();
    if (a == -std::numeric_limits<double>::infinity()) return b;
    if (b == -std::numeric_limits<double>::infinity()) return a;
    double larger = std::max(a, b);
    return larger + std::log1p(std::exp(std::min(a, b) - larger));
}

inline double normal_log_cdf(double z) {
    if (std::isnan(z)) return z;
    if (z > 0.0) return log1m_exp(normal_log_cdf(-z));
    if (z >= -10.0) return std::log(0.5 * std::erfc(-z / kSqrt2));
    if (z == -std::numeric_limits<double>::infinity()) return z;
    double x = -z;
    double fraction = 0.0;
    for (int i = 64; i >= 1; --i) fraction = i / (x + fraction);
    return -(0.5 * x) * x - kLogSqrt2PI - std::log(x + fraction);
}

inline double normal_log_survival(double z) { return normal_log_cdf(-z); }

inline double exprel(double x) { return x == 0.0 ? 1.0 : std::expm1(x) / x; }

inline double exprel_derivative(double x) {
    if (std::fabs(x) >= 0.1) return ((x - 1.0) * std::exp(x) + 1.0) / (x * x);
    double sum = 0.5;
    double term = 0.5;
    for (int n = 1; n < 20; ++n) {
        term *= x * (n + 1.0) / n / (n + 2.0);
        sum += term;
        if (std::fabs(term) <= std::fabs(sum) * 1e-17) break;
    }
    return sum;
}

inline void validate_probability(double probability) {
    if (!(probability > 0.0 && probability < 1.0))
        throw std::out_of_range("probability must be finite and strictly between zero and one");
}

inline void validate_sample_size(int sample_size) {
    if (sample_size <= 0) throw std::out_of_range("sample size must be positive");
}

inline void validate_confidence_inputs(int sample_size, const std::vector<double>& quantiles,
                                       const std::vector<double>& percentiles,
                                       int minimum_sample_size = 1) {
    if (sample_size < minimum_sample_size || quantiles.empty() || percentiles.empty())
        throw std::out_of_range("insufficient observations or empty probability list");
    for (double p : quantiles) validate_probability(p);
    for (double p : percentiles) validate_probability(p);
}

inline void validate_sample(const std::vector<double>& sample, int minimum_count = 2,
                            bool positive = false) {
    if (sample.size() < static_cast<std::size_t>(minimum_count))
        throw SampleValidationError("insufficient observations to initialize the distribution");
    bool distinct = false;
    for (double value : sample) {
        if (!finite(value) || (positive && value <= 0.0))
            throw SampleValidationError("observations do not satisfy the initialization domain");
        distinct = distinct || value != sample.front();
    }
    if (!distinct) throw SampleValidationError("a constant sample cannot initialize a positive scale");
}

inline math::linalg::Matrix2D quantile_gradient_matrix(
    const IStandardError& distribution, int parameter_count,
    const std::vector<double>& probabilities) {
    if (probabilities.empty() || probabilities.size() != static_cast<std::size_t>(parameter_count))
        throw std::out_of_range("provide one probability per distribution parameter");
    math::linalg::Matrix2D matrix(probabilities.size(),
                                  std::vector<double>(probabilities.size()));
    for (std::size_t i = 0; i < probabilities.size(); ++i) {
        validate_probability(probabilities[i]);
        auto gradient = distribution.quantile_gradient(probabilities[i]);
        if (gradient.size() != probabilities.size())
            throw std::out_of_range("quantile Jacobian must be square");
        for (std::size_t j = 0; j < gradient.size(); ++j) {
            if (!finite(gradient[j])) throw std::runtime_error("nonfinite quantile derivative");
            matrix[i][j] = gradient[j];
        }
    }
    return matrix;
}

namespace detail {

// Compact header-only arbitrary-precision signed integer (base 2^32) for exact
// dyadic Bareiss determinant evaluation (DistributionNumerics.ExactDyadicLogDeterminant).
class BigInt {
   public:
    BigInt() = default;

    static BigInt from_signed_magnitude(std::uint64_t magnitude, bool negative) {
        BigInt result;
        if (magnitude == 0ULL) return result;
        result.negative_ = negative;
        result.limbs_.push_back(static_cast<std::uint32_t>(magnitude & 0xFFFFFFFFULL));
        const std::uint32_t hi = static_cast<std::uint32_t>(magnitude >> 32);
        if (hi != 0U) result.limbs_.push_back(hi);
        return result;
    }

    static BigInt from_int64(std::int64_t value) {
        if (value == 0) return BigInt();
        const bool neg = value < 0;
        const std::uint64_t mag =
            neg ? (static_cast<std::uint64_t>(-(value + 1)) + 1ULL)
                : static_cast<std::uint64_t>(value);
        return from_signed_magnitude(mag, neg);
    }

    bool is_zero() const { return limbs_.empty(); }
    int sign() const { return limbs_.empty() ? 0 : (negative_ ? -1 : 1); }

    BigInt operator<<(int shift) const {
        if (is_zero() || shift <= 0) return *this;
        const std::size_t word_shift = static_cast<std::size_t>(shift / 32);
        const int bit_shift = shift % 32;
        BigInt result;
        result.negative_ = negative_;
        result.limbs_.assign(word_shift + limbs_.size() + (bit_shift != 0 ? 1U : 0U), 0U);
        if (bit_shift == 0) {
            for (std::size_t i = 0; i < limbs_.size(); ++i)
                result.limbs_[word_shift + i] = limbs_[i];
        } else {
            std::uint32_t carry = 0U;
            for (std::size_t i = 0; i < limbs_.size(); ++i) {
                result.limbs_[word_shift + i] = (limbs_[i] << bit_shift) | carry;
                carry = limbs_[i] >> (32 - bit_shift);
            }
            if (carry != 0U) result.limbs_[word_shift + limbs_.size()] = carry;
        }
        result.normalize();
        return result;
    }

    BigInt operator+(const BigInt& rhs) const {
        if (is_zero()) return rhs;
        if (rhs.is_zero()) return *this;
        BigInt result;
        if (negative_ == rhs.negative_) {
            result.limbs_ = add_mag(limbs_, rhs.limbs_);
            result.negative_ = negative_;
        } else {
            const int cmp = cmp_mag(limbs_, rhs.limbs_);
            if (cmp == 0) return result;
            if (cmp > 0) {
                result.limbs_ = sub_mag(limbs_, rhs.limbs_);
                result.negative_ = negative_;
            } else {
                result.limbs_ = sub_mag(rhs.limbs_, limbs_);
                result.negative_ = rhs.negative_;
            }
        }
        result.normalize();
        return result;
    }

    BigInt operator-(const BigInt& rhs) const {
        if (rhs.is_zero()) return *this;
        BigInt neg_rhs = rhs;
        neg_rhs.negative_ = !neg_rhs.negative_;
        return *this + neg_rhs;
    }

    BigInt operator*(const BigInt& rhs) const {
        if (is_zero() || rhs.is_zero()) return BigInt();
        BigInt result;
        result.negative_ = (negative_ != rhs.negative_);
        result.limbs_.assign(limbs_.size() + rhs.limbs_.size(), 0U);
        for (std::size_t i = 0; i < limbs_.size(); ++i) {
            std::uint64_t carry = 0ULL;
            const std::uint64_t a = limbs_[i];
            for (std::size_t j = 0; j < rhs.limbs_.size(); ++j) {
                const std::uint64_t cur =
                    result.limbs_[i + j] + a * static_cast<std::uint64_t>(rhs.limbs_[j]) + carry;
                result.limbs_[i + j] = static_cast<std::uint32_t>(cur & 0xFFFFFFFFULL);
                carry = cur >> 32;
            }
            result.limbs_[i + rhs.limbs_.size()] = static_cast<std::uint32_t>(carry);
        }
        result.normalize();
        return result;
    }

    BigInt operator/(const BigInt& rhs) const {
        if (rhs.is_zero()) throw std::domain_error("BigInt division by zero");
        if (is_zero()) return BigInt();
        BigInt result;
        result.limbs_ = div_mag(limbs_, rhs.limbs_);
        result.negative_ = !result.limbs_.empty() && (negative_ != rhs.negative_);
        return result;
    }

    double log_abs() const {
        if (limbs_.empty()) return -std::numeric_limits<double>::infinity();
        const std::size_t top_idx = limbs_.size() - 1;
        const std::uint32_t top = limbs_[top_idx];
        int top_bits = 0;
        for (std::uint32_t x = top; x != 0U; x >>= 1) ++top_bits;
        const std::size_t total_bits = top_idx * 32U + static_cast<std::size_t>(top_bits);
        if (total_bits <= 64U) {
            std::uint64_t val = top;
            if (top_idx >= 1U) val = (val << 32) | limbs_[top_idx - 1];
            return std::log(static_cast<double>(val));
        }
        const std::size_t shift = total_bits - 64U;
        const std::size_t word_shift = shift / 32U;
        const int bit_shift = static_cast<int>(shift % 32U);
        auto get_limb = [&](std::size_t idx) -> std::uint64_t {
            return idx < limbs_.size() ? static_cast<std::uint64_t>(limbs_[idx]) : 0ULL;
        };
        std::uint64_t lo = get_limb(word_shift) >> bit_shift;
        const std::uint64_t mid = get_limb(word_shift + 1U);
        const std::uint64_t hi = get_limb(word_shift + 2U);
        std::uint64_t top64 = 0ULL;
        if (bit_shift == 0) {
            top64 = (mid << 32) | lo;
        } else {
            lo |= (mid << (32 - bit_shift)) & 0xFFFFFFFFULL;
            const std::uint64_t mid_shifted =
                (mid >> bit_shift) | ((hi << (32 - bit_shift)) & 0xFFFFFFFFULL);
            top64 = (mid_shifted << 32) | lo;
        }
        return std::log(static_cast<double>(top64)) +
               static_cast<double>(shift) * std::log(2.0);
    }

   private:
    std::vector<std::uint32_t> limbs_;
    bool negative_ = false;

    static void trim(std::vector<std::uint32_t>& v) {
        while (!v.empty() && v.back() == 0U) v.pop_back();
    }

    void normalize() {
        trim(limbs_);
        if (limbs_.empty()) negative_ = false;
    }

    static int cmp_mag(const std::vector<std::uint32_t>& a,
                       const std::vector<std::uint32_t>& b) {
        if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
        for (std::size_t i = a.size(); i-- > 0;)
            if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
        return 0;
    }

    static std::vector<std::uint32_t> add_mag(const std::vector<std::uint32_t>& a,
                                              const std::vector<std::uint32_t>& b) {
        const std::size_t n = std::max(a.size(), b.size());
        std::vector<std::uint32_t> out(n, 0U);
        std::uint64_t carry = 0ULL;
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t av = i < a.size() ? a[i] : 0ULL;
            const std::uint64_t bv = i < b.size() ? b[i] : 0ULL;
            const std::uint64_t sum = av + bv + carry;
            out[i] = static_cast<std::uint32_t>(sum & 0xFFFFFFFFULL);
            carry = sum >> 32;
        }
        if (carry != 0ULL) out.push_back(static_cast<std::uint32_t>(carry));
        return out;
    }

    // Precondition: |a| >= |b|.
    static std::vector<std::uint32_t> sub_mag(const std::vector<std::uint32_t>& a,
                                              const std::vector<std::uint32_t>& b) {
        std::vector<std::uint32_t> out(a.size(), 0U);
        std::uint64_t borrow = 0ULL;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const std::uint64_t av = a[i];
            const std::uint64_t bv = (i < b.size() ? static_cast<std::uint64_t>(b[i]) : 0ULL) + borrow;
            if (av >= bv) {
                out[i] = static_cast<std::uint32_t>(av - bv);
                borrow = 0ULL;
            } else {
                out[i] = static_cast<std::uint32_t>((1ULL << 32) + av - bv);
                borrow = 1ULL;
            }
        }
        trim(out);
        return out;
    }

    // Knuth Algorithm D (base 2^32 unsigned integer division).
    static std::vector<std::uint32_t> div_mag(const std::vector<std::uint32_t>& u_in,
                                              const std::vector<std::uint32_t>& v_in) {
        if (cmp_mag(u_in, v_in) < 0) return {};
        const std::size_t n = v_in.size();
        if (n == 1U) {
            std::vector<std::uint32_t> q(u_in.size(), 0U);
            std::uint64_t rem = 0ULL;
            const std::uint64_t d = v_in[0];
            for (std::size_t i = u_in.size(); i-- > 0;) {
                const std::uint64_t cur = (rem << 32) | u_in[i];
                q[i] = static_cast<std::uint32_t>(cur / d);
                rem = cur % d;
            }
            trim(q);
            return q;
        }
        constexpr std::uint64_t kBase = 1ULL << 32;
        const std::size_t m = u_in.size() - n;
        int s = 0;
        for (std::uint32_t top = v_in[n - 1]; (top & 0x80000000U) == 0U; top <<= 1) ++s;

        std::vector<std::uint32_t> v(n, 0U);
        std::vector<std::uint32_t> u(u_in.size() + 1U, 0U);
        if (s == 0) {
            v = v_in;
            for (std::size_t i = 0; i < u_in.size(); ++i) u[i] = u_in[i];
        } else {
            for (std::size_t i = n; i-- > 1U;)
                v[i] = (v_in[i] << s) | (v_in[i - 1] >> (32 - s));
            v[0] = v_in[0] << s;
            u[u_in.size()] = u_in.back() >> (32 - s);
            for (std::size_t i = u_in.size(); i-- > 1U;)
                u[i] = (u_in[i] << s) | (u_in[i - 1] >> (32 - s));
            u[0] = u_in[0] << s;
        }

        std::vector<std::uint32_t> q(m + 1U, 0U);
        for (std::size_t j = m + 1U; j-- > 0;) {
            const std::uint64_t num =
                (static_cast<std::uint64_t>(u[j + n]) << 32) | u[j + n - 1];
            std::uint64_t qhat = num / v[n - 1];
            std::uint64_t rhat = num % v[n - 1];
            while (qhat >= kBase || qhat * v[n - 2] > (rhat << 32) + u[j + n - 2]) {
                --qhat;
                rhat += v[n - 1];
                if (rhat >= kBase) break;
            }
            std::uint64_t borrow = 0ULL;
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint64_t t = qhat * v[i] + borrow;
                const std::uint32_t lo = static_cast<std::uint32_t>(t & 0xFFFFFFFFULL);
                const std::uint64_t hi = t >> 32;
                if (u[j + i] >= lo) {
                    u[j + i] -= lo;
                    borrow = hi;
                } else {
                    u[j + i] = static_cast<std::uint32_t>((kBase + u[j + i]) - lo);
                    borrow = hi + 1ULL;
                }
            }
            if (u[j + n] >= borrow) {
                u[j + n] -= static_cast<std::uint32_t>(borrow);
            } else {
                u[j + n] = static_cast<std::uint32_t>((kBase + u[j + n]) - borrow);
                --qhat;
                std::uint64_t carry = 0ULL;
                for (std::size_t i = 0; i < n; ++i) {
                    const std::uint64_t sum =
                        static_cast<std::uint64_t>(u[j + i]) + v[i] + carry;
                    u[j + i] = static_cast<std::uint32_t>(sum & 0xFFFFFFFFULL);
                    carry = sum >> 32;
                }
                u[j + n] = static_cast<std::uint32_t>(u[j + n] + carry);
            }
            q[j] = static_cast<std::uint32_t>(qhat);
        }
        trim(q);
        return q;
    }
};

// Fraction-free Bareiss integer elimination for a determinant whose floating-point pivot
// is unresolved or underflows during equilibration (DistributionNumerics.cs:492-541).
inline double exact_dyadic_log_determinant(const math::linalg::Matrix2D& matrix, int& sign) {
    const std::size_t n = matrix.size();
    std::int64_t binary_exponent = 0;
    std::vector<std::vector<BigInt>> integers(n, std::vector<BigInt>(n));
    for (std::size_t i = 0; i < n; ++i) {
        int minimum_exponent = std::numeric_limits<int>::max();
        for (std::size_t j = 0; j < n; ++j) {
            if (matrix[i][j] == 0.0) continue;
            std::uint64_t bits = 0ULL;
            std::memcpy(&bits, &matrix[i][j], sizeof(bits));
            const int exponent = static_cast<int>((bits >> 52) & 0x7ffULL);
            minimum_exponent = std::min(minimum_exponent, exponent == 0 ? -1074 : exponent - 1075);
        }
        if (minimum_exponent == std::numeric_limits<int>::max()) {
            sign = 0;
            return -std::numeric_limits<double>::infinity();
        }
        binary_exponent += minimum_exponent;
        for (std::size_t j = 0; j < n; ++j) {
            std::uint64_t bits = 0ULL;
            std::memcpy(&bits, &matrix[i][j], sizeof(bits));
            const int exponent = static_cast<int>((bits >> 52) & 0x7ffULL);
            std::uint64_t mantissa = bits & 0xfffffffffffffULL;
            if (exponent != 0) mantissa |= 0x10000000000000ULL;
            if (mantissa == 0ULL) continue;
            const int power = exponent == 0 ? -1074 : exponent - 1075;
            const bool negative = (bits >> 63) != 0ULL;
            integers[i][j] =
                BigInt::from_signed_magnitude(mantissa, negative) << (power - minimum_exponent);
        }
    }
    sign = 1;
    BigInt previous = BigInt::from_int64(1);
    for (std::size_t k = 0; k + 1 < n; ++k) {
        std::size_t pivot = k;
        while (pivot < n && integers[pivot][k].is_zero()) ++pivot;
        if (pivot == n) {
            sign = 0;
            return -std::numeric_limits<double>::infinity();
        }
        if (pivot != k) {
            for (std::size_t j = k; j < n; ++j) std::swap(integers[k][j], integers[pivot][j]);
            sign = -sign;
        }
        const BigInt diagonal = integers[k][k];
        for (std::size_t i = k + 1; i < n; ++i) {
            for (std::size_t j = k + 1; j < n; ++j) {
                integers[i][j] =
                    (diagonal * integers[i][j] - integers[i][k] * integers[k][j]) / previous;
            }
            integers[i][k] = BigInt();
        }
        previous = diagonal;
    }
    const BigInt determinant = integers[n - 1][n - 1];
    sign *= determinant.sign();
    return sign == 0
               ? -std::numeric_limits<double>::infinity()
               : determinant.log_abs() + static_cast<double>(binary_exponent) * std::log(2.0);
}

}  // namespace detail

inline double log_abs_determinant(const math::linalg::Matrix2D& matrix, int& sign) {
    const std::size_t n = matrix.size();
    for (const auto& row : matrix)
        if (row.size() != n) throw std::invalid_argument("The matrix must be square.");
    if (n == 0) {
        sign = 1;
        return 0.0;
    }
    math::linalg::Matrix2D a = matrix;
    double log_value = 0.0;
    sign = 1;
    for (std::size_t i = 0; i < n; ++i) {
        double scale = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            if (!finite(a[i][j]))
                throw std::runtime_error("The determinant requires finite matrix entries.");
            scale = std::max(scale, std::fabs(a[i][j]));
        }
        if (scale == 0.0) {
            sign = 0;
            return -std::numeric_limits<double>::infinity();
        }
        log_value += std::log(scale);
        for (std::size_t j = 0; j < n; ++j) {
            a[i][j] /= scale;
            if (a[i][j] == 0.0 && matrix[i][j] != 0.0)
                return detail::exact_dyadic_log_determinant(matrix, sign);
        }
    }
    for (std::size_t j = 0; j < n; ++j) {
        double scale = 0.0;
        for (std::size_t i = 0; i < n; ++i) scale = std::max(scale, std::fabs(a[i][j]));
        if (scale == 0.0) return detail::exact_dyadic_log_determinant(matrix, sign);
        log_value += std::log(scale);
        for (std::size_t i = 0; i < n; ++i) a[i][j] /= scale;
    }
    for (std::size_t j = 0; j < n; ++j) {
        std::size_t pivot = j;
        for (std::size_t i = j + 1; i < n; ++i)
            if (std::fabs(a[i][j]) > std::fabs(a[pivot][j])) pivot = i;
        if (std::fabs(a[pivot][j]) < 1e-10)
            return detail::exact_dyadic_log_determinant(matrix, sign);
        if (pivot != j) {
            for (std::size_t k = j; k < n; ++k) std::swap(a[j][k], a[pivot][k]);
            sign = -sign;
        }
        const double diagonal = a[j][j];
        sign *= (diagonal < 0.0 ? -1 : (diagonal > 0.0 ? 1 : 0));
        log_value += std::log(std::fabs(diagonal));
        for (std::size_t i = j + 1; i < n; ++i) {
            const double ratio = a[i][j] / diagonal;
            for (std::size_t k = j + 1; k < n; ++k) a[i][k] -= ratio * a[j][k];
        }
    }
    return log_value;
}

inline math::linalg::Matrix2D quantile_jacobian(const IStandardError& distribution,
                                                 int parameter_count,
                                                 const std::vector<double>& probabilities,
                                                 double& determinant) {
    auto matrix = quantile_gradient_matrix(distribution, parameter_count, probabilities);
    int sign = 0;
    double logarithm = log_abs_determinant(matrix, sign);
    determinant = sign == 0 ? 0.0 : sign * std::exp(logarithm);
    return matrix;
}

inline double initialization_scale(const std::vector<double>& sample) {
    double scale = 0.0;
    for (double value : sample) scale = std::max(scale, std::fabs(value));
    if (!(scale > 0.0) || !finite(scale))
        throw std::out_of_range("finite nonzero sample magnitude required");
    return scale;
}

inline void positive_parameter_bounds(double initial, double& lower, double& upper) {
    if (!(initial > 0.0) || !finite(initial))
        throw std::out_of_range("initial parameter must be finite and positive");
    lower = std::max(std::numeric_limits<double>::denorm_min(),
                     std::min(kDoubleMachineEpsilon, initial / 10.0));
    double decade = std::pow(10.0, std::ceil(std::log10(initial) + 1.0));
    upper = finite(decade) ? std::max(initial, decade) : std::numeric_limits<double>::max();
    if (!(lower < upper)) throw std::out_of_range("ordered parameter bounds cannot be represented");
}

inline void location_parameter_bounds(double& initial, double scale, double data_minimum,
                                      double data_maximum, bool upper_at_minimum, double& lower,
                                      double& upper) {
    if (!finite(initial) || !(scale > 0.0) || !finite(scale))
        throw std::out_of_range("finite location and positive scale required");
    double magnitude = std::max(
        std::fabs(initial),
        std::max(scale, std::max(std::fabs(data_minimum), std::fabs(data_maximum))));
    double radius = std::pow(10.0, std::ceil(std::log10(magnitude) + 1.0));
    if (!finite(radius)) radius = std::numeric_limits<double>::max();
    lower = -radius;
    upper = upper_at_minimum ? data_minimum : radius;
    if (!(lower < upper)) throw std::out_of_range("ordered location bounds cannot be represented");
    if (initial < lower || initial > upper) initial = lower / 2.0 + upper / 2.0;
}

inline double hosking_shape_transform(double x, double location, double scale, double shape) {
    double standardized = standardize(x, location, scale);
    if (shape == 0.0 || std::isnan(standardized)) return standardized;
    double product = shape * standardized;
    if (finite(product)) return product == 0.0 ? standardized : -std::log1p(-product) / shape;
    if (!finite(x) || !finite(location)) return -std::log1p(-product) / shape;
    double difference = x - location;
    double log_difference_value;
    if (finite(difference)) {
        log_difference_value = std::log(std::fabs(difference));
    } else {
        double magnitude = std::max(std::fabs(x), std::fabs(location));
        log_difference_value =
            std::log(magnitude) + std::log(std::fabs(x / magnitude - location / magnitude));
    }
    double log_product = std::log(std::fabs(shape)) + log_difference_value - std::log(scale);
    bool negative_product = shape > 0.0 ? x < location : x > location;
    double log_support = negative_product ? log_sum(0.0, log_product) : log1m_exp(log_product);
    return -log_support / shape;
}

inline double scaled_quantile_variance(const math::linalg::Matrix2D& covariance,
                                       const std::vector<double>& gradient, double scale = 1.0) {
    if (!(scale > 0.0) || !finite(scale) || covariance.size() != gradient.size())
        throw std::out_of_range("invalid covariance, gradient, or scale");
    for (const auto& row : covariance)
        if (row.size() != gradient.size()) throw std::out_of_range("dimensions must agree");
    std::vector<double> logs(gradient.size());
    for (std::size_t i = 0; i < gradient.size(); ++i) {
        if (!finite(gradient[i])) throw std::runtime_error("quantile gradient is nonfinite");
        logs[i] = std::log(std::fabs(gradient[i]));
        for (double value : covariance[i])
            if (!finite(value)) throw std::runtime_error("covariance is nonfinite");
    }
    double largest = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < gradient.size(); ++i)
        for (std::size_t j = 0; j < gradient.size(); ++j)
            if (covariance[i][j] != 0.0 && gradient[i] != 0.0 && gradient[j] != 0.0)
                largest = std::max(largest, std::log(std::fabs(covariance[i][j])) + logs[i] + logs[j]);
    if (largest == -std::numeric_limits<double>::infinity()) return 0.0;
    double quadratic = 0.0;
    double correction = 0.0;
    for (std::size_t i = 0; i < gradient.size(); ++i) {
        for (std::size_t j = 0; j < gradient.size(); ++j) {
            if (covariance[i][j] == 0.0 || gradient[i] == 0.0 || gradient[j] == 0.0) continue;
            double term = std::copysign(1.0, covariance[i][j] * gradient[i] * gradient[j]) *
                          std::exp(std::log(std::fabs(covariance[i][j])) + logs[i] + logs[j] - largest);
            corehydro::numerics::neumaier_add(quadratic, correction, term);
        }
    }
    quadratic = corehydro::numerics::neumaier_result(quadratic, correction);
    if (!finite(quadratic) || quadratic < 0.0)
        throw std::runtime_error("quantile variance is not a nonnegative quadratic form");
    if (quadratic == 0.0) return 0.0;
    return std::exp(2.0 * std::log(scale) + largest + std::log(quadratic));
}

inline double gamma_scaled_fisher_residual(double shape) {
    if (!(shape > 0.0) || !finite(shape)) throw std::out_of_range("shape must be positive");
    double shifted = shape;
    double recurrence = 0.0;
    while (shifted < 32.0) {
        double ratio = shape / shifted;
        recurrence += ratio * ratio;
        shifted += 1.0;
    }
    double r = 1.0 / shifted;
    double s = r * r;
    double residual = 0.5 + r * (1.0 / 6.0 + s * (-1.0 / 30.0 + s * (1.0 / 42.0 +
        s * (-1.0 / 30.0 + s * (5.0 / 66.0 - s * 691.0 / 2730.0)))));
    if (shifted == shape) return residual;
    double scale_ratio = shape / shifted;
    return recurrence - shape + shape * scale_ratio + scale_ratio * scale_ratio * residual;
}

inline double scaled_exprel_product_core(double scale, double value, double argument,
                                         bool derivative) {
    if (value == 0.0) return 0.0;
    if (argument == std::numeric_limits<double>::infinity())
        return derivative ? argument : std::copysign(argument, value);
    if (argument == -std::numeric_limits<double>::infinity()) return 0.0;
    double divided = derivative ? exprel_derivative(argument) : exprel(argument);
    double factor = derivative ? value * value : value;
    double result = scale * (factor * divided);
    if (finite(result) && result != 0.0) return result;
    double log_divided;
    if (argument > 50.0)
        log_divided = derivative
                          ? argument + std::log(argument - 1.0) +
                                std::log1p(std::exp(-argument) / (argument - 1.0)) -
                                2.0 * std::log(argument)
                          : argument + std::log1p(-std::exp(-argument)) - std::log(argument);
    else if (argument < -50.0)
        log_divided = derivative
                          ? std::log1p((argument - 1.0) * std::exp(argument)) -
                                2.0 * std::log(-argument)
                          : std::log(-std::expm1(argument)) - std::log(-argument);
    else
        log_divided = std::log(divided);
    double logarithm = std::log(scale) + (derivative ? 2.0 : 1.0) * std::log(std::fabs(value)) +
                       log_divided;
    return (derivative ? 1.0 : std::copysign(1.0, value)) * std::exp(logarithm);
}

inline double scaled_exprel_product(double scale, double value, double argument) {
    return scaled_exprel_product_core(scale, value, argument, false);
}

inline double scaled_exprel_derivative_product(double scale, double value, double argument) {
    return scaled_exprel_product_core(scale, value, argument, true);
}

inline bool is_continuous(UnivariateDistributionType type) {
    switch (type) {
        case UnivariateDistributionType::Normal:
        case UnivariateDistributionType::Logistic:
        case UnivariateDistributionType::LnNormal:
        case UnivariateDistributionType::LogNormal:
        case UnivariateDistributionType::PearsonTypeIII:
        case UnivariateDistributionType::LogPearsonTypeIII:
        case UnivariateDistributionType::Exponential:
        case UnivariateDistributionType::GammaDistribution:
        case UnivariateDistributionType::Weibull:
        case UnivariateDistributionType::Gumbel:
        case UnivariateDistributionType::GeneralizedExtremeValue:
        case UnivariateDistributionType::GeneralizedPareto:
        case UnivariateDistributionType::GeneralizedNormal:
        case UnivariateDistributionType::GeneralizedLogistic:
        case UnivariateDistributionType::KappaFour:
        case UnivariateDistributionType::Uniform:
            return true;
        default:
            return false;
    }
}

template <class Distribution>
inline bool is_continuous(const Distribution& distribution) {
    return distribution.is_continuous();
}

template <class Distribution>
double collapsed_continuous_log_interval(const Distribution& distribution, double lower,
                                         double upper) {
    if (!is_continuous(distribution)) return -std::numeric_limits<double>::infinity();
    lower = std::max(lower, distribution.minimum());
    upper = std::min(upper, distribution.maximum());
    const double width = upper - lower;
    if (!(width > 0.0) || !finite(width)) return -std::numeric_limits<double>::infinity();
    constexpr double nodes[] = {0.019855071751231884, 0.10166676129318663,
                                0.23723379504183551,  0.4082826787521751,
                                0.5917173212478249,   0.7627662049581645,
                                0.8983332387068134,   0.9801449282487681};
    constexpr double weights[] = {0.05061426814518813, 0.11119051722668724,
                                  0.15685332293894365, 0.181341891689181,
                                  0.181341891689181,   0.15685332293894365,
                                  0.11119051722668724, 0.05061426814518813};
    double sum = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < 8; ++i)
        sum = log_sum(sum, std::log(weights[i]) +
                               distribution.log_pdf(lower + width * nodes[i]));
    return std::log(width) + sum;
}

}  // namespace corehydro::numerics::distributions::distribution_numerics
