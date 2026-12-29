// ported from: Numerics/Distributions/Univariate/UniformDiscrete.cs @ f97fb00
//
// The discrete Uniform distribution on integer support [min, max]. Logic mirrors the
// C# source method-for-method. v2.3.0 sync (@ f97fb00): enforces integer min/max validation,
// returns NaN kurtosis on point mass (min == max), returns 0 pdf on non-integers (NaN on NaN),
// floors k in cdf, computes exact smallest-k inverse_cdf, and implements IEstimation,
// IMaximumLikelihoodEstimation, and IBootstrappable.
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/i_bootstrappable.hpp"
#include "corehydro/numerics/distributions/base/i_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

class UniformDiscrete : public UnivariateDistributionBase,
                        public IEstimation,
                        public IMaximumLikelihoodEstimation,
                        public IBootstrappable {
   public:
    using UnivariateDistributionBase::pdf;
    using UnivariateDistributionBase::cdf;
    using UnivariateDistributionBase::ccdf;
    using UnivariateDistributionBase::log_pdf;
    using UnivariateDistributionBase::log_cdf;
    using UnivariateDistributionBase::log_ccdf;
    using UnivariateDistributionBase::inverse_cdf;
    using UnivariateDistributionBase::inverse_ccdf;

    UniformDiscrete() { set_parameters(0.0, 1.0); }
    UniformDiscrete(double min, double max) { set_parameters(min, max); }

    double min() const { return min_; }
    double max() const { return max_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::UniformDiscrete;
    }
    int number_of_parameters() const override { return 2; }
    std::vector<double> get_parameters() const override { return {min_, max_}; }

    void set_parameters(double min, double max) {
        min_ = min;
        max_ = max;
        parameters_valid_ = validate(min, max);
    }
    void set_parameters(const std::vector<double>& p) override {
        require_parameter_count(p);
        set_parameters(p[0], p[1]);
    }

    // --- Derived quantity: N = Max - Min + 1 ---
    double n() const { return max_ - min_ + 1.0; }

    // --- Moments / support ---
    double mean() const override { return (min_ + max_) / 2.0; }
    double median() const override { return (min_ + max_) / 2.0; }
    double mode() const override { return kNaN; }
    double standard_deviation() const override {
        double nn = max_ - min_ + 1.0;
        return std::sqrt((nn * nn - 1.0) / 12.0);
    }
    double skewness() const override { return 0.0; }
    double kurtosis() const override {
        if (min_ == max_) return kNaN;
        double nn = n();
        return 3.0 - 6.0 * (nn * nn + 1.0) / (5.0 * (nn * nn - 1.0));
    }
    double minimum() const override { return min_; }
    double maximum() const override { return max_; }

    // --- Estimation ---
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        validate_sample(sample);
        if (method == ParameterEstimationMethod::MaximumLikelihood) {
            set_parameters(mle(sample));
        } else {
            throw std::logic_error("UniformDiscrete: unsupported estimation method");
        }
    }

    std::unique_ptr<UnivariateDistributionBase> bootstrap(ParameterEstimationMethod method,
                                                          int sample_size,
                                                          int seed = -1) const override {
        auto new_distribution = std::make_unique<UniformDiscrete>(min_, max_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

    void get_parameter_constraints(const std::vector<double>& sample,
                                   std::vector<double>& initials, std::vector<double>& lowers,
                                   std::vector<double>& uppers) const override {
        initials = mle(sample);
        lowers.resize(2);
        uppers.resize(2);
        double scale = std::max(1.0, initials[1] - initials[0]);
        distribution_numerics::location_parameter_bounds(initials[0], scale, initials[0],
                                                         initials[1], true, lowers[0], uppers[0]);
        double ignored = 0.0;
        distribution_numerics::location_parameter_bounds(initials[1], scale, initials[0],
                                                         initials[1], false, ignored, uppers[1]);
        lowers[1] = initials[1];
    }

    std::vector<double> mle(const std::vector<double>& sample) const {
        validate_sample(sample);
        return {data::minimum(sample), data::maximum(sample)};
    }

    // --- Distribution functions ---
    double pdf(double k) const override {
        if (!parameters_valid_)
            throw std::out_of_range("UniformDiscrete: invalid parameters");
        if (std::isnan(k)) return kNaN;
        if (k < minimum() || k > maximum()) return 0.0;
        if (k != std::floor(k)) return 0.0;
        return 1.0 / n();
    }

    double cdf(double k) const override {
        if (!parameters_valid_)
            throw std::out_of_range("UniformDiscrete: invalid parameters");
        if (k < minimum()) return 0.0;
        if (k > maximum()) return 1.0;
        return (std::floor(k) - min_ + 1.0) / n();
    }

    double inverse_cdf(double probability) const override {
        if (probability < 0.0 || probability > 1.0)
            throw std::out_of_range("probability must be between 0 and 1");
        if (!parameters_valid_)
            throw std::out_of_range("UniformDiscrete: invalid parameters");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        double nn = n();
        double j = clamp(std::ceil(probability * nn), 1.0, nn);
        while (j > 1.0 && (j - 1.0) / nn >= probability) --j;
        while (j < nn && j / nn < probability) ++j;
        return min_ + j - 1.0;
    }

    // --- Parameter display names (X1; C# UniformDiscrete.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Min", "Max"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"Min", "Max"};
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<UniformDiscrete>(min_, max_);
    }

   private:
    static void validate_sample(const std::vector<double>& sample) {
        if (sample.empty())
            throw distribution_numerics::SampleValidationError(
                "Insufficient observations to initialize the distribution.");
        for (double v : sample) {
            if (!is_finite(v) || v != std::floor(v))
                throw distribution_numerics::SampleValidationError(
                    "Observations must be finite integers.");
        }
    }

    static bool validate(double min, double max) {
        if (std::isnan(min) || std::isinf(min) || std::isnan(max) || std::isinf(max) || min > max)
            return false;
        if (min != std::floor(min) || max != std::floor(max)) return false;
        return true;
    }

    double min_ = 0.0;
    double max_ = 1.0;
};

}  // namespace corehydro::numerics::distributions
