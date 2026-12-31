// ported from: Numerics/Distributions/Univariate/EmpiricalDistribution.cs @ f97fb00
//
// Univariate Empirical distribution: a piecewise-linear CDF defined by (x, p) pairs.
// CDF and InverseCDF use linear interpolation in transformed space (default: NormalZ
// transform on probability values, mirroring C# ProbabilityTransform = Transform.NormalZ).
// PDF is the numerical first derivative of CDF using a two-point finite-difference with
// adaptive step size (mirrors C# NumericalDerivative.CalculateStepSize).
// Moments delegate to UnivariateDistributionBase::central_moments(300).
// Convolution uses the ported Numerics FFT implementation.
// v2.3.0 sync (@ f97fb00):
// - mode(): cached highest_atom_or_bin() (largest point-mass atom on repeated x, else
//   midpoint of highest density bin |dp| / |dx|), replacing BrentSearch over finite-diff PDF.
// - strict_x_values(), strict_probabilities(), probability_order(), use_smart_search(),
//   and full-config constructor; clone() preserves strict_x/order_x/strict_y/order_y/
//   use_smart_search plus transforms and extrapolation.
// - inverse_cdf() rejects NaN and throws on SortOrder::None probability tables;
//   inverse_ccdf() looks up survival probability q directly on descending tables when
//   0 < q < 0.5; base vector overloads re-exposed.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/data/interpolation/sort_order.hpp"
#include "corehydro/numerics/data/interpolation/transform.hpp"
#include "corehydro/numerics/data/paired_data/extrapolation_sides.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/math/fourier/fourier.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

/// Transform applied to probability values during CDF/InverseCDF interpolation.
/// Mirrors the C# Transform enum (only the two variants used by EmpiricalDistribution).
enum class EmpiricalTransform {
    None,     ///< No transform -- linear interpolation in raw probability space.
    NormalZ,  ///< Normal probability paper -- interpolate in Normal.StandardZ space.
};

/// Univariate Empirical distribution.
/// Stores an ordered (x, p) CDF table and interpolates with optional transforms.
class EmpiricalDistribution : public UnivariateDistributionBase {
    // KernelDensity's internal CDF table is a genuine C# architectural exception: real C#
    // KernelDensity.CreateCDF builds a raw OrderedPairedData directly (never an
    // EmpiricalDistribution), so its CDF/InverseCDF never run ValidateData and can never throw
    // on tied cumulative probabilities -- which DOES happen for any compact-support kernel
    // (Epanechnikov/Triangular/Uniform) with a small bandwidth, since the density is exactly
    // zero over long stretches between sample clusters. This port has no separate
    // OrderedPairedData type, so KernelDensity is friended to reach the private
    // create_raw_table() factory below (bypassing validate_data() entirely, mirroring the raw
    // OPD's total lack of a ValidateData concept) instead of going through the normal, checked
    // public constructor every OTHER internal consumer (Mixture/CompetingRisks's
    // CreateEmpiricalCDF, which DOES construct a real EmpiricalDistribution in C# too, so they
    // correctly keep using the checked constructor -- see kernel_density.hpp's header note).
    friend class KernelDensity;

   public:
    using UnivariateDistributionBase::pdf;
    using UnivariateDistributionBase::cdf;
    using UnivariateDistributionBase::ccdf;
    using UnivariateDistributionBase::log_pdf;
    using UnivariateDistributionBase::log_cdf;
    using UnivariateDistributionBase::log_ccdf;
    using UnivariateDistributionBase::inverse_cdf;
    using UnivariateDistributionBase::inverse_ccdf;

    // --- Construction ------------------------------------------------------------------

    /// Default constructor: x = {-0.5, 0, 0.5}, p = {0.1, 0.5, 0.9}, NormalZ transform.
    EmpiricalDistribution() {
        set_xy({-0.5, 0.0, 0.5}, {0.1, 0.5, 0.9});
    }

    EmpiricalDistribution(std::vector<double> x_values, std::vector<double> p_values,
                          EmpiricalTransform p_transform = EmpiricalTransform::NormalZ,
                          bool p_descending = false) {
        if (x_values.size() != p_values.size())
            throw std::invalid_argument(
                "EmpiricalDistribution: x and p arrays must have the same length");
        p_transform_ = p_transform;
        p_descending_ = p_descending;
        strict_x_ = false;
        order_x_ = data::SortOrder::Ascending;
        strict_y_ = true;
        order_y_ = p_descending ? data::SortOrder::Descending : data::SortOrder::Ascending;
        use_smart_search_ = true;
        set_xy(std::move(x_values), std::move(p_values));
    }

    /// Full configuration constructor (preserving strictness, sort orders, and smart search).
    EmpiricalDistribution(std::vector<double> x_values, std::vector<double> p_values,
                          bool strict_x, data::SortOrder order_x, bool strict_y,
                          data::SortOrder order_y, bool use_smart_search = true,
                          EmpiricalTransform p_transform = EmpiricalTransform::NormalZ) {
        if (x_values.size() != p_values.size())
            throw std::invalid_argument(
                "EmpiricalDistribution: x and p arrays must have the same length");
        p_transform_ = p_transform;
        strict_x_ = strict_x;
        order_x_ = order_x;
        strict_y_ = strict_y;
        order_y_ = order_y;
        p_descending_ = (order_y == data::SortOrder::Descending);
        use_smart_search_ = use_smart_search;
        set_xy(std::move(x_values), std::move(p_values));
    }

    // --- Property accessors ---

    EmpiricalTransform probability_transform() const { return p_transform_; }
    void set_probability_transform(EmpiricalTransform t) {
        p_transform_ = t;
        moments_computed_ = false;
    }

    data::Transform x_transform() const { return x_transform_; }
    void set_x_transform(data::Transform t) {
        x_transform_ = t;
        moments_computed_ = false;
    }

    data::paired_data::ExtrapolationSides extrapolation() const { return extrapolation_; }
    void set_extrapolation(data::paired_data::ExtrapolationSides value) {
        extrapolation_ = value;
        moments_computed_ = false;
    }

    bool strict_x_values() const { return strict_x_; }
    bool strict_probabilities() const { return strict_y_; }
    data::SortOrder x_order() const { return order_x_; }
    data::SortOrder probability_order() const { return order_y_; }
    bool use_smart_search() const { return use_smart_search_; }
    void set_use_smart_search(bool value) { use_smart_search_ = value; }

    const std::vector<double>& x_values() const { return x_; }
    const std::vector<double>& p_values() const { return p_; }

    // --- Identity / parameters ---------------------------------------------------------

    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::Empirical;
    }

    /// Returns 2 (the parameter count attribute; the actual storage is the x/p arrays).
    int number_of_parameters() const override { return 2; }

    /// Returns empty: the distribution cannot be represented as a flat numeric vector.
    /// Mirrors C# GetParameters -> return [].
    std::vector<double> get_parameters() const override { return {}; }

    /// Throws -- EmpiricalDistribution cannot be set from a flat parameter vector.
    /// Mirrors C# SetParameters(IList<double>) -> throw NotImplementedException().
    void set_parameters(const std::vector<double>& /*params*/) override {
        throw std::logic_error("EmpiricalDistribution::set_parameters(vector) is not supported; "
                               "use the (x, p) constructor.");
    }

    void capture_snapshot_state(
        std::vector<std::uint64_t>& scalar_bits,
        std::vector<const UnivariateDistributionBase*>& /*children*/) const override {
        scalar_bits.push_back(static_cast<std::uint64_t>(x_transform_));
        scalar_bits.push_back(static_cast<std::uint64_t>(p_transform_));
        scalar_bits.push_back(static_cast<std::uint64_t>(extrapolation_));
        scalar_bits.push_back(p_descending_ ? 1ULL : 0ULL);
        scalar_bits.push_back(static_cast<std::uint64_t>(x_.size()));
        for (double v : x_) scalar_bits.push_back(double_to_bits(v));
        scalar_bits.push_back(static_cast<std::uint64_t>(p_.size()));
        for (double v : p_) scalar_bits.push_back(double_to_bits(v));
    }

    // --- Support -----------------------------------------------------------------------

    /// Mirrors C# Minimum = XValues.First().
    double minimum() const override {
        if (x_.empty()) throw std::out_of_range("EmpiricalDistribution: no values are defined.");
        return x_.front();
    }

    /// Mirrors C# Maximum = XValues.Last().
    double maximum() const override {
        if (x_.empty()) throw std::out_of_range("EmpiricalDistribution: no values are defined.");
        return x_.back();
    }

    // --- Moments -----------------------------------------------------------------------

    double mean() const override {
        if (!moments_computed_) compute_moments();
        return u_[0];
    }
    double median() const override { return inverse_cdf(0.5); }
    double mode() const override {
        if (!parameters_valid_)
            throw std::invalid_argument("EmpiricalDistribution: invalid parameters");
        if (mode_computed_) return cached_mode_;
        cached_mode_ = highest_atom_or_bin(x_, p_);
        mode_computed_ = true;
        return cached_mode_;
    }
    double standard_deviation() const override {
        if (!moments_computed_) compute_moments();
        return u_[1];
    }
    double skewness() const override {
        if (!moments_computed_) compute_moments();
        return u_[2];
    }
    double kurtosis() const override {
        if (!moments_computed_) compute_moments();
        return u_[3];
    }

    // --- Distribution functions --------------------------------------------------------

    /// Mirrors C# CDF(X): lazily throws if invalid (ValidateData, v2.1.4), then GetYFromX with
    /// XTransform=None, ProbabilityTransform, clamped [0,1]. A descending probability order
    /// (survival-function encoding) flips via 1-p, exactly as C# CDF does for
    /// `OrderY == SortOrder.Descending`.
    double cdf(double x) const override {
        if (!parameters_valid_)
            throw std::invalid_argument("EmpiricalDistribution: invalid parameters (nondecreasing "
                                        "x, matching-length finite p in [0,1], strictly monotonic p)");
        double raw = get_y_from_x(x, extrapolation_);
        double p = p_descending_ ? 1.0 - raw : raw;
        return p < 0.0 ? 0.0 : p > 1.0 ? 1.0 : p;
    }

    double inverse_cdf(double probability) const override {
        if (!parameters_valid_)
            throw std::invalid_argument("EmpiricalDistribution: invalid parameters (nondecreasing "
                                        "x, matching-length finite p in [0,1], monotonic p)");
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        if (order_y_ == data::SortOrder::None)
            throw std::runtime_error(
                "The empirical inverse CDF requires ascending or descending probability values; "
                "this table has no probability order.");
        using data::paired_data::ExtrapolationSides;
        using data::paired_data::includes;
        if (probability <= 1e-16) {
            if (!includes(extrapolation_, ExtrapolationSides::Below)) return minimum();
            probability = 1e-16;
        }
        if (probability >= 1.0 - 1e-16) {
            if (!includes(extrapolation_, ExtrapolationSides::Above)) return maximum();
            probability = 1.0 - 1e-16;
        }
        ExtrapolationSides mapped = extrapolation_;
        if (p_descending_) {
            mapped = ExtrapolationSides::None;
            if (includes(extrapolation_, ExtrapolationSides::Below))
                mapped = static_cast<ExtrapolationSides>(static_cast<int>(mapped) |
                                                         static_cast<int>(ExtrapolationSides::Above));
            if (includes(extrapolation_, ExtrapolationSides::Above))
                mapped = static_cast<ExtrapolationSides>(static_cast<int>(mapped) |
                                                         static_cast<int>(ExtrapolationSides::Below));
        }
        double x = p_descending_ ? get_x_from_y(1.0 - probability, mapped)
                                 : get_x_from_y(probability, mapped);
        double lo = minimum(), hi = maximum();
        if (x < lo && !includes(extrapolation_, ExtrapolationSides::Below)) return lo;
        if (x > hi && !includes(extrapolation_, ExtrapolationSides::Above)) return hi;
        return x;
    }

    double inverse_ccdf(double probability) const override {
        if (!parameters_valid_)
            throw std::invalid_argument("EmpiricalDistribution: invalid parameters (nondecreasing "
                                        "x, matching-length finite p in [0,1], monotonic p)");
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        if (order_y_ != data::SortOrder::Descending || probability == 0.0 || probability >= 0.5)
            return inverse_cdf(1.0 - probability);

        using data::paired_data::ExtrapolationSides;
        using data::paired_data::includes;
        ExtrapolationSides mapped = ExtrapolationSides::None;
        if (includes(extrapolation_, ExtrapolationSides::Below))
            mapped = static_cast<ExtrapolationSides>(static_cast<int>(mapped) |
                                                     static_cast<int>(ExtrapolationSides::Above));
        if (includes(extrapolation_, ExtrapolationSides::Above))
            mapped = static_cast<ExtrapolationSides>(static_cast<int>(mapped) |
                                                     static_cast<int>(ExtrapolationSides::Below));
        double x = get_x_from_y(probability, mapped);
        double lo = minimum(), hi = maximum();
        if (x < lo && !includes(extrapolation_, ExtrapolationSides::Below)) return lo;
        if (x > hi && !includes(extrapolation_, ExtrapolationSides::Above)) return hi;
        return x;
    }

    /// Mirrors C# PDF(X): numerical derivative of CDF with adaptive step size.
    double pdf(double x) const override {
        if (x < minimum() || x > maximum()) return 0.0;
        double h = calculate_step_size(x);
        double dFdx = 0.0;
        if (x <= x_.front()) {
            // One-sided forward difference at left boundary
            double xb = x_.front();
            double hb = calculate_step_size(xb);
            dFdx = (cdf(xb + hb) - cdf(xb)) / hb;
        } else if (x >= x_.back()) {
            // One-sided backward difference at right boundary
            double xe = x_.back();
            double he = calculate_step_size(xe);
            dFdx = (cdf(xe) - cdf(xe - he)) / he;
        } else {
            // Central difference
            dFdx = (cdf(x + h) - cdf(x - h)) / (2.0 * h);
        }
        return dFdx < 0.0 ? 0.0 : dFdx;
    }

    // --- Parameter display names (X1; C# EmpiricalDistribution.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"X Values", "P Values"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"X()", "P()"};
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        auto c = std::make_unique<EmpiricalDistribution>(x_, p_, strict_x_, order_x_, strict_y_,
                                                         order_y_, use_smart_search_, p_transform_);
        c->x_transform_ = x_transform_;
        c->extrapolation_ = extrapolation_;
        return c;
    }

    static EmpiricalDistribution convolve(
        const EmpiricalDistribution& first, const EmpiricalDistribution& second,
        int number_of_points = 1024, bool log_spaced_output = false) {
        if (number_of_points < 2)
            throw std::invalid_argument("convolution requires at least two output points");
        const double support_minimum = first.minimum() + second.minimum();
        const double support_maximum = first.maximum() + second.maximum();
        if (log_spaced_output &&
            (!std::isfinite(support_minimum) || !std::isfinite(support_maximum) ||
             support_minimum <= 0.0 || support_maximum <= support_minimum))
            throw std::invalid_argument(
                "logarithmic convolution output requires finite positive support");

        const int fft_points = next_power_of_two(std::max(number_of_points * 8, 2048));
        const double dx = (support_maximum - support_minimum) / fft_points;
        std::vector<double> pdf1(static_cast<std::size_t>(fft_points));
        std::vector<double> pdf2(static_cast<std::size_t>(fft_points));
        for (int i = 0; i < fft_points; ++i) {
            const double x1 = first.minimum() + i * dx;
            const double x2 = second.minimum() + i * dx;
            if (x1 <= first.maximum()) pdf1[static_cast<std::size_t>(i)] = first.pdf(x1);
            if (x2 <= second.maximum()) pdf2[static_cast<std::size_t>(i)] = second.pdf(x2);
        }
        auto trapezoid = [dx](const std::vector<double>& density) {
            double integral = 0.0;
            for (std::size_t i = 0; i + 1 < density.size(); ++i)
                integral += 0.5 * (density[i] + density[i + 1]) * dx;
            return integral;
        };
        const double integral1 = trapezoid(pdf1);
        const double integral2 = trapezoid(pdf2);
        if (integral1 > 0.01)
            for (double& value : pdf1) value /= integral1;
        if (integral2 > 0.01)
            for (double& value : pdf2) value /= integral2;

        const int fft_size = next_power_of_two(fft_points * 2);
        std::vector<double> fft1(static_cast<std::size_t>(2 * fft_size), 0.0);
        std::vector<double> fft2(static_cast<std::size_t>(2 * fft_size), 0.0);
        for (int i = 0; i < fft_points; ++i) {
            fft1[static_cast<std::size_t>(2 * i)] = pdf1[static_cast<std::size_t>(i)] * dx;
            fft2[static_cast<std::size_t>(2 * i)] = pdf2[static_cast<std::size_t>(i)] * dx;
        }
        math::fourier::fft(fft1);
        math::fourier::fft(fft2);
        std::vector<double> product(static_cast<std::size_t>(2 * fft_size), 0.0);
        for (int i = 0; i < fft_size; ++i) {
            const std::size_t j = static_cast<std::size_t>(2 * i);
            product[j] = fft1[j] * fft2[j] - fft1[j + 1] * fft2[j + 1];
            product[j + 1] = fft1[j] * fft2[j + 1] + fft1[j + 1] * fft2[j];
        }
        math::fourier::fft(product, true);
        std::vector<double> cdf(static_cast<std::size_t>(fft_size), 0.0);
        double previous_density = std::max(0.0, product[0] / fft_size);
        for (int i = 1; i < fft_size; ++i) {
            const double density =
                std::max(0.0, product[static_cast<std::size_t>(2 * i)] / fft_size);
            cdf[static_cast<std::size_t>(i)] =
                cdf[static_cast<std::size_t>(i - 1)] +
                0.5 * (previous_density + density) * dx;
            previous_density = density;
        }
        if (cdf.back() > 1e-10)
            for (double& value : cdf) value /= cdf.back();

        std::vector<double> output_x;
        std::vector<double> output_p;
        output_x.reserve(static_cast<std::size_t>(number_of_points));
        output_p.reserve(static_cast<std::size_t>(number_of_points));
        const double log_minimum = log_spaced_output ? std::log10(support_minimum) : 0.0;
        const double log_maximum = log_spaced_output ? std::log10(support_maximum) : 0.0;
        double last_probability = -kInf;
        for (int i = 0; i < number_of_points; ++i) {
            const double fraction = static_cast<double>(i) / (number_of_points - 1.0);
            const double x = log_spaced_output
                                 ? std::pow(10.0, log_minimum +
                                                      (log_maximum - log_minimum) * fraction)
                                 : support_minimum +
                                       (support_maximum - support_minimum) * fraction;
            const double position = (x - support_minimum) / dx;
            std::size_t lower = position <= 0.0
                                    ? 0U
                                    : std::min(static_cast<std::size_t>(position),
                                               cdf.size() - 2U);
            const double weight = std::clamp(position - static_cast<double>(lower), 0.0, 1.0);
            double probability = cdf[lower] + weight * (cdf[lower + 1] - cdf[lower]);
            probability = std::clamp(probability, 0.0, 1.0);
            if (!log_spaced_output || probability > last_probability) {
                output_x.push_back(x);
                output_p.push_back(probability);
                last_probability = probability;
            }
        }
        if (output_x.size() < 2)
            throw std::invalid_argument(
                "convolution produced fewer than two distinct probabilities");
        EmpiricalDistribution result(std::move(output_x), std::move(output_p));
        result.set_probability_transform(first.probability_transform());
        result.set_x_transform(first.x_transform());
        return result;
    }

    static void convolve_discrete(
        const std::vector<double>& values1, const std::vector<double>& masses1,
        const std::vector<double>& values2, const std::vector<double>& masses2,
        int lattice_points, std::vector<double>& values, std::vector<double>& masses) {
        const double total1 = validate_atoms(values1, masses1);
        const double total2 = validate_atoms(values2, masses2);
        const int n = next_power_of_two(std::max(lattice_points, 8));
        const auto bounds1 = positive_mass_bounds(values1, masses1);
        const auto bounds2 = positive_mass_bounds(values2, masses2);
        const double span = (bounds1.second - bounds1.first) +
                            (bounds2.second - bounds2.first);
        const double expected = total1 * total2;
        if (span == 0.0) {
            values = {bounds1.first + bounds2.first};
            masses = {expected};
            return;
        }
        const double step = span / (n - 1.0);
        auto lattice1 = deposit_atoms(values1, masses1, bounds1.first, step, n);
        auto lattice2 = deposit_atoms(values2, masses2, bounds2.first, step, n);
        const int fft_size = next_power_of_two(2 * n);
        std::vector<double> fft1(static_cast<std::size_t>(2 * fft_size), 0.0);
        std::vector<double> fft2(static_cast<std::size_t>(2 * fft_size), 0.0);
        for (int i = 0; i < n; ++i) {
            fft1[static_cast<std::size_t>(2 * i)] = lattice1[static_cast<std::size_t>(i)];
            fft2[static_cast<std::size_t>(2 * i)] = lattice2[static_cast<std::size_t>(i)];
        }
        math::fourier::fft(fft1);
        math::fourier::fft(fft2);
        std::vector<double> product(static_cast<std::size_t>(2 * fft_size), 0.0);
        for (int i = 0; i < fft_size; ++i) {
            const std::size_t j = static_cast<std::size_t>(2 * i);
            product[j] = fft1[j] * fft2[j] - fft1[j + 1] * fft2[j + 1];
            product[j + 1] = fft1[j] * fft2[j + 1] + fft1[j + 1] * fft2[j];
        }
        math::fourier::fft(product, true);
        const int count = last_positive_index(lattice1) + last_positive_index(lattice2) + 1;
        values.resize(static_cast<std::size_t>(count));
        masses.resize(static_cast<std::size_t>(count));
        double total = 0.0;
        for (int i = 0; i < count; ++i) {
            values[static_cast<std::size_t>(i)] =
                bounds1.first + bounds2.first + i * step;
            masses[static_cast<std::size_t>(i)] =
                std::max(0.0, product[static_cast<std::size_t>(2 * i)] / fft_size);
            total += masses[static_cast<std::size_t>(i)];
        }
        if (!(total > 0.0) || !std::isfinite(total))
            throw std::runtime_error("discrete convolution produced no positive mass");
        for (double& mass : masses) mass *= expected / total;
    }

   private:
    std::vector<double> x_;  // nondecreasing x values (duplicates allowed, v2.1.4)
    std::vector<double> p_;  // strictly monotonic probability values (ascending or descending)
    EmpiricalTransform p_transform_ = EmpiricalTransform::NormalZ;
    data::Transform x_transform_ = data::Transform::None;  // mirrors C# XTransform (default None)
    data::paired_data::ExtrapolationSides extrapolation_ =
        data::paired_data::ExtrapolationSides::None;

    bool p_descending_ = false;
    bool strict_x_ = false;
    data::SortOrder order_x_ = data::SortOrder::Ascending;
    bool strict_y_ = true;
    data::SortOrder order_y_ = data::SortOrder::Ascending;
    bool use_smart_search_ = true;

    mutable bool moments_computed_ = false;
    mutable double u_[4] = {kNaN, kNaN, kNaN, kNaN};  // [mean, sd, skew, kurt]
    mutable bool mode_computed_ = false;
    mutable double cached_mode_ = kNaN;

    static double highest_atom_or_bin(const std::vector<double>& x, const std::vector<double>& p) {
        double mode = x[0], best = -kInf, atom = 0.0;
        bool has_atom = false;
        constexpr double kSkipFactor = 1.0 - 1E-12;
        constexpr double kSmallestNormal = 2.2250738585072014E-308;
        for (std::size_t i = 0; i + 1 < x.size(); ++i) {
            double a = x[i], b = x[i + 1];
            if (b == a) {
                std::size_t end = i + 1;
                while (end + 1 < x.size() && x[end + 1] == a) ++end;
                double run_mass = std::fabs(p[end] - p[i]);
                if (run_mass > atom) {
                    atom = run_mass;
                    mode = a;
                    has_atom = true;
                }
                i = end - 1;
                continue;
            }
            if (has_atom) continue;
            double width = std::fabs(b - a);
            double mass = std::fabs(p[i + 1] - p[i]);
            double threshold = best * width * kSkipFactor;
            if (mass < threshold && threshold >= kSmallestNormal) continue;
            double density = mass / width;
            if (density > best) {
                best = density;
                mode = 0.5 * (a + b);
            }
        }
        return mode;
    }

    static int next_power_of_two(int value) {
        int result = 1;
        while (result < value) result <<= 1;
        return result;
    }

    static double validate_atoms(
        const std::vector<double>& values, const std::vector<double>& masses) {
        if (values.empty() || values.size() != masses.size())
            throw std::invalid_argument("atom values and masses must be nonempty and aligned");
        double total = 0.0;
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (!std::isfinite(values[i]) || !std::isfinite(masses[i]) || masses[i] < 0.0)
                throw std::invalid_argument("atom values and masses must be finite and nonnegative");
            total += masses[i];
        }
        if (!(total > 0.0) || !std::isfinite(total))
            throw std::invalid_argument("atom mass must have a finite positive total");
        return total;
    }

    static std::pair<double, double> positive_mass_bounds(
        const std::vector<double>& values, const std::vector<double>& masses) {
        double minimum = std::numeric_limits<double>::max();
        double maximum = std::numeric_limits<double>::lowest();
        for (std::size_t i = 0; i < values.size(); ++i)
            if (masses[i] > 0.0) {
                minimum = std::min(minimum, values[i]);
                maximum = std::max(maximum, values[i]);
            }
        return {minimum, maximum};
    }

    static int last_positive_index(const std::vector<double>& masses) {
        for (int i = static_cast<int>(masses.size()) - 1; i >= 0; --i)
            if (masses[static_cast<std::size_t>(i)] > 0.0) return i;
        throw std::runtime_error("lattice contains no positive mass");
    }

    static std::vector<double> deposit_atoms(
        const std::vector<double>& values, const std::vector<double>& masses,
        double origin, double step, int n) {
        std::vector<double> lattice(static_cast<std::size_t>(n), 0.0);
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double position = (values[i] - origin) / step;
            int lower = std::clamp(static_cast<int>(std::floor(position)), 0, n - 1);
            const int upper = lower + 1;
            if (upper > n - 1) {
                lattice.back() += masses[i];
                continue;
            }
            const double fraction = std::clamp(position - lower, 0.0, 1.0);
            lattice[static_cast<std::size_t>(lower)] += masses[i] * (1.0 - fraction);
            lattice[static_cast<std::size_t>(upper)] += masses[i] * fraction;
        }
        return lattice;
    }

    void set_xy(std::vector<double> x, std::vector<double> p) {
        x_ = std::move(x);
        p_ = std::move(p);
        moments_computed_ = false;
        mode_computed_ = false;
        parameters_valid_ = validate_data();
    }

    // --- Raw/trusted construction (KernelDensity only; see the friend declaration above) -----

    // Tag distinguishing the raw-table constructor below from the normal, checked public one
    // (same argument types otherwise). Private: only reachable via create_raw_table(), which is
    // itself private + friended to KernelDensity.
    struct RawTableTag {};

    // Skips validate_data() entirely and always reports parameters_valid() == true -- mirrors
    // the real C# KernelDensity.CreateCDF building a raw OrderedPairedData directly (which has
    // no ValidateData concept at all, so it can never throw on ties). x/p are trusted as-is;
    // the interpolation code (get_y_from_x/get_x_from_y/bisect_p) already tolerates ties
    // gracefully (the `if (y2 == y1) return ...` guards), matching what raw OPD interpolation
    // would do.
    EmpiricalDistribution(RawTableTag, std::vector<double> x, std::vector<double> p,
                          EmpiricalTransform p_transform, bool p_descending)
        : p_transform_(p_transform),
          p_descending_(p_descending),
          strict_x_(false),
          order_x_(data::SortOrder::Ascending),
          strict_y_(false),
          order_y_(p_descending ? data::SortOrder::Descending : data::SortOrder::Ascending) {
        x_ = std::move(x);
        p_ = std::move(p);
        parameters_valid_ = true;
    }

    // Private factory KernelDensity actually calls (the constructor itself is private, and
    // std::make_unique can't reach a private constructor even through a friend, so this
    // wraps `new` directly).
    static std::unique_ptr<EmpiricalDistribution> create_raw_table(
        std::vector<double> x, std::vector<double> p, EmpiricalTransform p_transform,
        bool p_descending) {
        return std::unique_ptr<EmpiricalDistribution>(new EmpiricalDistribution(
            RawTableTag{}, std::move(x), std::move(p), p_transform, p_descending));
    }

    // Mirrors C# EmpiricalDistribution.ValidateData (v2.1.4): at least two ordinates, matching
    // x/p lengths, nondecreasing x (strictX = false), finite probabilities in [0, 1], and
    // probabilities strictly monotonic in the DECLARED direction (p_descending_; strictY = true
    // always -- C# rejects anything else via its `OrderedPairedData.IsValid`/`GetErrors`
    // machinery, validated against the caller-declared `probabilityOrder`, not the data's actual
    // direction). cdf()/inverse_cdf() throw std::invalid_argument (mirrors C#'s lazily-thrown
    // ArgumentOutOfRangeException) rather than validating eagerly here -- EXCEPT the length
    // check just below, which can never actually be false when this is reached (the public
    // constructor already throws EAGERLY on a length mismatch, before set_xy()/validate_data()
    // ever run); it's kept only because C#'s own ValidateData has this exact same redundant
    // check (structural mirroring), not because it's reachable in this port.
    bool validate_data() const {
        const std::size_t n = x_.size();
        if (n < 2 || p_.size() != n) return false;
        if (order_x_ != data::SortOrder::Ascending) return false;

        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(x_[i])) return false;
            if (i > 0) {
                bool x_ok = strict_x_ ? (x_[i] > x_[i - 1]) : (x_[i] >= x_[i - 1]);
                if (!x_ok) return false;
            }
        }
        for (double v : p_) {
            if (!std::isfinite(v) || v < 0.0 || v > 1.0) return false;
        }
        if (order_y_ != data::SortOrder::None) {
            for (std::size_t i = 1; i < n; ++i) {
                bool ok = false;
                if (order_y_ == data::SortOrder::Descending) {
                    ok = strict_y_ ? (p_[i] < p_[i - 1]) : (p_[i] <= p_[i - 1]);
                } else {
                    ok = strict_y_ ? (p_[i] > p_[i - 1]) : (p_[i] >= p_[i - 1]);
                }
                if (!ok) return false;
            }
        }
        return true;
    }

    // --- Interpolation helpers ---------------------------------------------------------

    // Apply probability transform (going into the interpolation space).
    double transform_p(double p) const {
        if (p_transform_ == EmpiricalTransform::NormalZ) {
            return Normal::standard_z(p);
        }
        return p;
    }

    // Invert probability transform (coming out of the interpolation space).
    double untransform_p(double z) const {
        if (p_transform_ == EmpiricalTransform::NormalZ) {
            return Normal::standard_cdf(z);
        }
        return z;
    }

    // Apply the x-value transform (going into the interpolation space). Mirrors the
    // OrderedPairedData.BaseInterpolate x-transform branch (None / Logarithmic via Tools.Log10 /
    // NormalZ via Normal.StandardZ).
    double transform_x(double x) const {
        switch (x_transform_) {
            case data::Transform::Logarithmic:
                return corehydro::numerics::clamped_log10(x);
            case data::Transform::NormalZ:
                return Normal::standard_z(x);
            default:
                return x;
        }
    }

    // Invert the x-value transform (coming out of the interpolation space).
    double untransform_x(double v) const {
        switch (x_transform_) {
            case data::Transform::Logarithmic:
                return std::pow(10.0, v);
            case data::Transform::NormalZ:
                return Normal::standard_cdf(v);
            default:
                return v;
        }
    }

    // Binary search: returns index i such that x_[i] <= query < x_[i+1].
    // Precondition: x_.front() < query < x_.back().
    int bisect_x(double query) const {
        int lo = 0, hi = static_cast<int>(x_.size()) - 1;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            if (query >= x_[mid]) lo = mid; else hi = mid;
        }
        return lo;
    }

    // Binary search on p_ array. Direction-aware (p_descending_): ascending p_ compares
    // query >= p_[mid], descending p_ compares query <= p_[mid].
    int bisect_p(double query) const {
        int lo = 0, hi = static_cast<int>(p_.size()) - 1;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            bool advance = p_descending_ ? (query <= p_[mid]) : (query >= p_[mid]);
            if (advance) lo = mid; else hi = mid;
        }
        return lo;
    }

    /// Mirrors OrderedPairedData.GetYFromX(x, XTransform=None, ProbabilityTransform).
    /// Boundary: x <= x[0] -> p[0]; x >= x[n-1] -> p[n-1]; otherwise linear interpolate.
    double get_y_from_x(double x, data::paired_data::ExtrapolationSides extrapolation) const {
        int n = static_cast<int>(x_.size());
        if (n == 0) return kNaN;
        if (n == 1) return p_[0];
        int i = 0;
        if (x <= x_[0]) {
            if (!data::paired_data::includes(extrapolation,
                                             data::paired_data::ExtrapolationSides::Below) ||
                x == x_[0])
                return p_[0];
        } else if (x >= x_[n - 1]) {
            if (!data::paired_data::includes(extrapolation,
                                             data::paired_data::ExtrapolationSides::Above) ||
                x == x_[n - 1])
                return p_[n - 1];
            i = n - 2;
        } else {
            i = bisect_x(x);
        }
        // Apply the x-transform (transforms are monotonic increasing, so bisect_x on raw x
        // still selects the correct bracketing interval).
        double tx = transform_x(x);
        double x1 = transform_x(x_[i]), x2 = transform_x(x_[i + 1]);
        double y1 = transform_p(p_[i]), y2 = transform_p(p_[i + 1]);
        if (x2 == x1) return untransform_p(y1);
        double y = y1 + (tx - x1) / (x2 - x1) * (y2 - y1);
        return untransform_p(y);
    }

    /// Mirrors OrderedPairedData.GetXFromY(p, XTransform=None, ProbabilityTransform).
    /// Boundary depends on p_'s direction (p_descending_): ascending -> p<=p[0] gives x[0],
    /// p>=p[n-1] gives x[n-1]; descending -> the comparisons flip. Otherwise linear interpolate.
    double get_x_from_y(double prob,
                        data::paired_data::ExtrapolationSides extrapolation) const {
        int n = static_cast<int>(p_.size());
        if (n == 0) return kNaN;
        if (n == 1) return x_[0];
        if (!p_descending_) {
            if (prob <= p_[0] &&
                (!data::paired_data::includes(extrapolation,
                                              data::paired_data::ExtrapolationSides::Below) ||
                 prob == p_[0]))
                return x_[0];
            if (prob >= p_[n - 1] &&
                (!data::paired_data::includes(extrapolation,
                                              data::paired_data::ExtrapolationSides::Above) ||
                 prob == p_[n - 1]))
                return x_[n - 1];
        } else {
            if (prob >= p_[0] &&
                (!data::paired_data::includes(extrapolation,
                                              data::paired_data::ExtrapolationSides::Above) ||
                 prob == p_[0]))
                return x_[0];
            if (prob <= p_[n - 1] &&
                (!data::paired_data::includes(extrapolation,
                                              data::paired_data::ExtrapolationSides::Below) ||
                 prob == p_[n - 1]))
                return x_[n - 1];
        }
        // Transform the query into the interpolation space.
        double y = transform_p(prob);
        int i;
        if ((!p_descending_ && prob <= p_[0]) || (p_descending_ && prob >= p_[0]))
            i = 0;
        else if ((!p_descending_ && prob >= p_[n - 1]) ||
                 (p_descending_ && prob <= p_[n - 1]))
            i = n - 2;
        else
            i = bisect_p(prob);
        double y1 = transform_p(p_[i]), y2 = transform_p(p_[i + 1]);
        double x1 = transform_x(x_[i]), x2 = transform_x(x_[i + 1]);
        if (y2 == y1) return untransform_x(x1);
        double x = x1 + (y - y1) / (y2 - y1) * (x2 - x1);
        // Back-transform out of the x interpolation space.
        return untransform_x(x);
    }

    // --- Numerical derivative step size -----------------------------------------------

    /// Mirrors NumericalDerivative.CalculateStepSize(x, order=1).
    /// h = eps^(1/(1+order)) * (1 + |x|) = sqrt(eps) * (1 + |x|) for first derivative.
    static double calculate_step_size(double x, int order = 1) {
        return std::pow(kDoubleMachineEpsilon, 1.0 / (1.0 + order)) * (1.0 + std::fabs(x));
    }

    // --- Moments (CentralMoments(300) from C# base class) ------------------------------

    void compute_moments() const {
        auto mom = UnivariateDistributionBase::central_moments(300);
        for (int i = 0; i < 4; ++i) u_[i] = mom[static_cast<std::size_t>(i)];
        moments_computed_ = true;
    }
};

}  // namespace corehydro::numerics::distributions
