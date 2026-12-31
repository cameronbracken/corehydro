// ported from: Numerics/Distributions/Univariate/KernelDensity.cs @ f97fb00
//
// Kernel density estimation distribution. Mirrors the C# source method-for-method.
// v2.3.0 sync (@ f97fb00): mode() via linearly binned grid density (65..4097 points,
// spacing <= 0.25*h, re-ranking top 8 peaks by exact pdf when 4097-pt cap binds) +
// distribution_numerics::grid_mode, plus base vector overloads.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/distribution_mode_search.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/distributions/empirical_distribution.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/triangular.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

/// Kernel type enumeration (mirrors C# KernelDensity.KernelType).
enum class KernelType {
    Epanechnikov,  ///< 0.75(1-u^2) for |u|<=1, else 0.
    Gaussian,      ///< Standard normal PDF. Default.
    Triangular,    ///< Triangular(-1,0,1) PDF = (1-|u|) for |u|<=1, else 0.
    Uniform        ///< Uniform(-1,1) PDF = 0.5 for |u|<=1, else 0.
};

/// Kernel density estimation distribution.
/// Construct from sample data, an optional kernel type, and an optional bandwidth.
/// When bandwidth is omitted, Silverman's rule of thumb is applied.
class KernelDensity : public UnivariateDistributionBase {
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

    /// Constructs a Gaussian kernel density distribution from 30 random samples of a
    /// standard Normal distribution, using the default (Silverman) bandwidth. Mirrors C#
    /// `KernelDensity()` -- non-deterministic by design (an unseeded/clock-seeded draw), same
    /// as the C# default constructor; needed so `UnivariateDistributionFactory::create_distribution`
    /// has a default-constructible case for `KernelDensity` (v2.1.4 factory completeness --
    /// see univariate_distribution_factory.hpp). Not used by any oracle fixture.
    KernelDensity() : kernel_type_(KernelType::Gaussian) {
        init_sample(Normal().generate_random_values(30));
        bandwidth_ = bandwidth_rule(sample_data_);
        parameters_valid_ = validate_bandwidth(bandwidth_) && !sample_data_.empty();
    }

    /// Construct with Gaussian kernel and auto bandwidth.
    explicit KernelDensity(std::vector<double> sample_data)
        : kernel_type_(KernelType::Gaussian) {
        init_sample(std::move(sample_data));
        bandwidth_ = bandwidth_rule(sample_data_);
        parameters_valid_ = validate_bandwidth(bandwidth_) && !sample_data_.empty();
    }

    /// Construct with specified kernel and auto bandwidth.
    KernelDensity(std::vector<double> sample_data, KernelType kernel)
        : kernel_type_(kernel) {
        init_sample(std::move(sample_data));
        bandwidth_ = bandwidth_rule(sample_data_);
        parameters_valid_ = validate_bandwidth(bandwidth_) && !sample_data_.empty();
    }

    /// Construct with specified kernel and explicit bandwidth.
    KernelDensity(std::vector<double> sample_data, KernelType kernel, double bandwidth)
        : kernel_type_(kernel), bandwidth_(bandwidth) {
        init_sample(std::move(sample_data));
        if (!validate_bandwidth(bandwidth_))
            throw std::out_of_range("bandwidth must be finite and strictly positive");
        parameters_valid_ = true;
    }

    // --- Property accessors ------------------------------------------------------------

    KernelType kernel_type() const { return kernel_type_; }
    double bandwidth() const { return bandwidth_; }
    bool bounded_by_data() const { return bounded_by_data_; }

    /// Set whether Minimum/Maximum are clamped to the sample range.
    /// When true (default), Minimum=min(data), Maximum=max(data).
    /// When false, Minimum=min(data)-3*h, Maximum=max(data)+3*h.
    /// Changing this invalidates the internal CDF table.
    void set_bounded_by_data(bool v) {
        bounded_by_data_ = v;
        cdf_created_ = false;
    }

    const std::vector<double>& sample_data() const { return sample_data_; }
    int sample_size() const { return static_cast<int>(sample_data_.size()); }

    // --- Identity / parameters ---------------------------------------------------------

    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::KernelDensity;
    }

    /// Mirrors C# NumberOfParameters = 3 (data, kernel, bandwidth).
    int number_of_parameters() const override { return 3; }

    /// Returns empty: mirrors C# GetParameters -> [].
    std::vector<double> get_parameters() const override { return {}; }

    /// Throws: KernelDensity cannot be set from a flat parameter vector.
    void set_parameters(const std::vector<double>& /*params*/) override {
        throw std::logic_error(
            "KernelDensity::set_parameters(vector) is not supported; "
            "use the sample-data constructor.");
    }

    // --- Support -----------------------------------------------------------------------

    /// Mirrors C# Minimum: data min when BoundedByData, else data min - 3*h.
    double minimum() const override {
        if (sample_data_.empty()) return kNaN;
        double mn = *std::min_element(sample_data_.begin(), sample_data_.end());
        return bounded_by_data_ ? mn : mn - 3.0 * bandwidth_;
    }

    /// Mirrors C# Maximum: data max when BoundedByData, else data max + 3*h.
    double maximum() const override {
        if (sample_data_.empty()) return kNaN;
        double mx = *std::max_element(sample_data_.begin(), sample_data_.end());
        return bounded_by_data_ ? mx : mx + 3.0 * bandwidth_;
    }

    // --- Moments -----------------------------------------------------------------------

    /// Sample mean (matches C# u1 from ProductMoments).
    double mean() const override { return u_[0]; }

    /// Sample standard deviation (matches C# u2 from ProductMoments).
    double standard_deviation() const override { return u_[1]; }

    /// Bias-corrected sample skewness (matches C# u3 from ProductMoments).
    double skewness() const override { return u_[2]; }

    /// Bias-corrected excess kurtosis (matches C# u4 from ProductMoments).
    double kurtosis() const override { return u_[3]; }

    /// Median via InverseCDF(0.5).
    double median() const override { return inverse_cdf(0.5); }

    /// Global mode on [InverseCDF(0.001), InverseCDF(0.999)] via linearly binned grid density
    /// + distribution_numerics::grid_mode (v2.3.0 @ f97fb00).
    double mode() const override {
        double lower = inverse_cdf(0.001), upper = inverse_cdf(0.999);
        if (!(upper > lower)) return lower;
        std::vector<double> grid = binned_grid_density(lower, upper);
        if ((upper - lower) / static_cast<double>(grid.size() - 1) > 0.25 * bandwidth_) {
            double step = (upper - lower) / static_cast<double>(grid.size() - 1);
            std::vector<int> peaks;
            double highest = 0.0;
            for (std::size_t i = 0; i < grid.size(); ++i) {
                bool left = i == 0 || grid[i] >= grid[i - 1];
                bool right = i == grid.size() - 1 || grid[i] > grid[i + 1];
                if (left && right) peaks.push_back(static_cast<int>(i));
                if (grid[i] > highest) highest = grid[i];
            }
            std::sort(peaks.begin(), peaks.end(), [&](int a, int b) {
                return grid[static_cast<std::size_t>(a)] > grid[static_cast<std::size_t>(b)];
            });
            std::vector<double> exact = grid;
            for (std::size_t k = 0;
                 k < peaks.size() && k < 8 &&
                 grid[static_cast<std::size_t>(peaks[k])] >= 0.5 * highest;
                 ++k) {
                int idx = peaks[k];
                exact[static_cast<std::size_t>(idx)] =
                    pdf(lower + static_cast<double>(idx) * step);
            }
            grid = std::move(exact);
        }
        return distribution_numerics::grid_mode(
            [this](double x) { return pdf(x); }, lower, upper, grid);
    }

    // --- Silverman bandwidth rule ------------------------------------------------------

    /// Silverman's rule of thumb: h = sigma * (4/(3n))^(1/5).
    /// Mirrors C# BandwidthRule(IList<double> sampleData) using Statistics.StandardDeviation.
    static double bandwidth_rule(const std::vector<double>& data) {
        validate_sample_data(data);
        const double sigma = data::standard_deviation(data);
        const double factor =
            std::pow(4.0 / (3.0 * static_cast<double>(data.size())), 0.2);
        return ensure_positive_bandwidth(sigma, factor, data);
    }

    // --- Distribution functions --------------------------------------------------------

    /// PDF: (1/(n*h)) * sum_i K((x-xi)/h).
    /// Mirrors C# PDF(double x) -- no bounds check; the sum is always computed.
    double pdf(double x) const override {
        if (sample_data_.empty()) return kNaN;
        double total = 0.0;
        const double h = bandwidth_;
        for (const double xi : sample_data_) {
            total += kernel_function((x - xi) / h);
        }
        return total / (static_cast<double>(sample_size()) * h);
    }

    /// CDF: boundary clamp then interpolation in the internal NormalZ table.
    /// Mirrors C# CDF(double x): x<Minimum->0, x>Maximum->1, else table lookup.
    double cdf(double x) const override {
        double lo = minimum(), hi = maximum();
        if (lo == hi) return kNaN;
        if (x < lo) return 0.0;
        if (x > hi) return 1.0;
        if (!cdf_created_) create_cdf();
        return cdf_table_->cdf(x);
    }

    /// InverseCDF: boundary guards then table lookup.
    /// Mirrors C# InverseCDF(double probability).
    double inverse_cdf(double probability) const override {
        if (probability < 0.0 || probability > 1.0)
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        double lo = minimum(), hi = maximum();
        if (lo == hi) return kNaN;
        if (!cdf_created_) create_cdf();
        return cdf_table_->inverse_cdf(probability);
    }

    // --- Parameter display names (X1; C# KernelDensity.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Sample Data", "Kernel Type", "Bandwidth"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"Data()", "Kernel", "BW"};
    }

    void capture_snapshot_state(
        std::vector<std::uint64_t>& scalar_bits,
        std::vector<const UnivariateDistributionBase*>& /*children*/) const override {
        scalar_bits.push_back(static_cast<std::uint64_t>(kernel_type_));
        scalar_bits.push_back(double_to_bits(bandwidth_));
        scalar_bits.push_back(bounded_by_data_ ? 1ULL : 0ULL);
        scalar_bits.push_back(static_cast<std::uint64_t>(sample_data_.size()));
        for (double v : sample_data_) scalar_bits.push_back(double_to_bits(v));
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        auto c = std::make_unique<KernelDensity>(sample_data_, kernel_type_, bandwidth_);
        c->set_bounded_by_data(bounded_by_data_);
        return c;
    }

   private:
    std::vector<double> sample_data_;
    KernelType kernel_type_;
    double bandwidth_ = 1.0;
    bool bounded_by_data_ = true;
    double u_[4] = {kNaN, kNaN, kNaN, kNaN};

    mutable bool cdf_created_ = false;
    mutable std::unique_ptr<EmpiricalDistribution> cdf_table_;

    // Mirrors C# KernelDensity's private Bandwidth ValidateParameters(double, bool): the
    // bandwidth must be finite and strictly positive. Shared by all three constructors so
    // the NaN/Infinity rejection lives in exactly one place.
    static bool validate_bandwidth(double value) {
        return !std::isnan(value) && !std::isinf(value) && value > 0.0;
    }

    static void validate_sample_data(const std::vector<double>& values) {
        if (values.empty()) throw std::invalid_argument("sample must not be empty");
        for (double value : values)
            if (!std::isfinite(value))
                throw std::invalid_argument("sample values must be finite");
    }

    static double ensure_positive_bandwidth(
        double dispersion, double factor, const std::vector<double>& values) {
        constexpr double kDegenerateRelativeBandwidth = 1e-9;
        constexpr double kDegenerateAbsoluteBandwidth = 1e-9;
        if (!std::isfinite(dispersion) || dispersion <= 0.0) {
            const bool constant =
                std::all_of(values.begin() + 1, values.end(),
                            [&](double value) { return value == values.front(); });
            if (constant) {
                const double degenerate =
                    std::fabs(values.front()) * kDegenerateRelativeBandwidth;
                return degenerate >= std::numeric_limits<double>::min() &&
                               std::isfinite(degenerate)
                           ? degenerate
                           : kDegenerateAbsoluteBandwidth;
            }
        }
        double scale = dispersion;
        if (!std::isfinite(scale)) {
            scale = 0.0;
            for (double value : values) scale = std::max(scale, std::fabs(value));
            if (!(scale > 0.0)) scale = 1.0;
        }
        if (factor > 1.0 && scale > std::numeric_limits<double>::max() / factor)
            return std::numeric_limits<double>::max();
        const double bandwidth = scale * factor;
        return bandwidth > 0.0 && std::isfinite(bandwidth)
                   ? bandwidth
                   : std::numeric_limits<double>::denorm_min();
    }

    // Initialise from sample data: store and compute product moments.
    void init_sample(std::vector<double> data) {
        validate_sample_data(data);
        sample_data_ = std::move(data);
        auto m = data::product_moments(sample_data_);
        u_[0] = m[0]; u_[1] = m[1]; u_[2] = m[2]; u_[3] = m[3];
        cdf_created_ = false;
    }

    // Kernel function K(u) -- mirrors the C# private nested kernel classes.
    double kernel_function(double u) const {
        switch (kernel_type_) {
            case KernelType::Epanechnikov:
                // Mirrors C# EpanechnikovKernel: 0.75(1-u^2) for |u|<=1, else 0.
                return (std::fabs(u) <= 1.0) ? 0.75 * (1.0 - u * u) : 0.0;
            case KernelType::Gaussian:
                // Mirrors C# GaussianKernel: Normal.StandardPDF(u) = exp(-u^2/2)/sqrt(2pi).
                return std::exp(-0.5 * u * u) / corehydro::numerics::kSqrt2PI;
            case KernelType::Triangular:
                // Mirrors C# TriangularKernel: Triangular(-1,0,1).PDF(u).
                return Triangular(-1.0, 0.0, 1.0).pdf(u);
            case KernelType::Uniform:
                // Mirrors C# UniformKernel: Uniform(-1,1).PDF(u) = 0.5 for |u|<=1, else 0.
                return Uniform(-1.0, 1.0).pdf(u);
            default:
                return 0.0;
        }
    }

    // Linearly binned KDE on an equally spaced grid over [lower, upper] (Wand & Jones 1995).
    std::vector<double> binned_grid_density(double lower, double upper) const {
        double h = bandwidth_;
        int points = static_cast<int>(
            std::min(4097.0, std::max(65.0, std::ceil((upper - lower) / (0.25 * h)) + 1.0)));
        double step = (upper - lower) / static_cast<double>(points - 1);
        double reach = kernel_type_ == KernelType::Gaussian ? 8.0 : 1.0;
        const double raw_offset = std::ceil(reach * h / step);
        if (!std::isfinite(raw_offset) || raw_offset < 0.0 ||
            raw_offset > static_cast<double>((std::numeric_limits<int>::max() - points - 1) / 2)) {
            throw std::overflow_error("KernelDensity: binned grid offset overflow");
        }
        int offset = static_cast<int>(raw_offset);
        int bins = points + 2 * offset;
        double bin_lower = lower - static_cast<double>(offset) * step;
        std::vector<double> counts(static_cast<std::size_t>(bins + 1), 0.0);
        for (double xi : sample_data_) {
            double position = (xi - bin_lower) / step;
            if (!(position >= 0.0 && position <= static_cast<double>(bins - 1))) continue;
            int k = static_cast<int>(position);
            double fraction = position - static_cast<double>(k);
            counts[static_cast<std::size_t>(k)] += (1.0 - fraction);
            counts[static_cast<std::size_t>(k + 1)] += fraction;
        }
        std::vector<double> kernel(static_cast<std::size_t>(2 * offset + 1));
        for (int d = -offset; d <= offset; ++d)
            kernel[static_cast<std::size_t>(d + offset)] =
                kernel_function(static_cast<double>(d) * step / h);
        std::vector<double> density(static_cast<std::size_t>(points), 0.0);
        double scale = 1.0 / (static_cast<double>(sample_data_.size()) * h);
        for (int j = 0; j < points; ++j) {
            double sum = 0.0;
            int center = j + offset;
            for (int d = -offset; d <= offset; ++d)
                sum += kernel[static_cast<std::size_t>(d + offset)] *
                       counts[static_cast<std::size_t>(center + d)];
            density[static_cast<std::size_t>(j)] = sum * scale;
        }
        return density;
    }

    // Build the internal CDF table. Mirrors C# CreateCDF():
    //   1. 1000 equal-width bins [Minimum, Maximum], midpoint-rule integration.
    //   2. Cumulative sum, normalized to 1.
    //   3. Stored as a raw (x, p) table -- real C# CreateCDF builds an OrderedPairedData
    //      directly here, NEVER an EmpiricalDistribution, so its CDF/InverseCDF never run
    //      EmpiricalDistribution's v2.1.4 ValidateData and can never throw on ties. This port
    //      has no separate OrderedPairedData type, so cdf_table_ uses EmpiricalDistribution's
    //      private create_raw_table() factory (KernelDensity is friended for exactly this) to
    //      reproduce that: for a compact-support kernel (Epanechnikov/Triangular/Uniform) with
    //      a small bandwidth, the density is exactly zero over long stretches between sample
    //      clusters, so this cumulative-sum p array WILL have tied runs -- the checked public
    //      EmpiricalDistribution constructor would (correctly, for every OTHER caller) mark
    //      that invalid and throw on use; that would be a corehydro-introduced divergence here,
    //      since real C# never throws for this case. See test_kernel_density.cpp for the
    //      regression coverage.
    void create_cdf() const {
        constexpr int kBins = 1000;
        const double lo = minimum(), hi = maximum();
        const double width = (hi - lo) / kBins;

        std::vector<double> xv(kBins), pv(kBins);

        // bin[i].Midpoint = lo + (i+0.5)*width, bin[i].Weight = width
        xv[0] = lo + 0.5 * width;
        pv[0] = pdf(xv[0]) * width;
        for (int i = 1; i < kBins; ++i) {
            xv[i] = lo + (i + 0.5) * width;
            pv[i] = pv[i - 1] + pdf(xv[i]) * width;
        }

        // Normalize so pv.back() = 1.
        const double total = pv[kBins - 1];
        if (total > 0.0) {
            for (double& p : pv) p /= total;
        }

        cdf_table_ = EmpiricalDistribution::create_raw_table(
            std::move(xv), std::move(pv), EmpiricalTransform::NormalZ, /*p_descending=*/false);
        cdf_created_ = true;
    }
};

}  // namespace corehydro::numerics::distributions
