// ported from: Numerics/Distributions/Univariate/Uniform.cs @ f97fb00
//
// The continuous Uniform distribution on [min, max]. Logic mirrors the C# source
// method-for-method. v2.3.0 sync (@ f97fb00): pdf(NaN) returns NaN, point-mass cdf
// returns 0 below min and 1 at/above min (NaN on NaN), inverse_cdf validates parameters
// before the 0/1 endpoints, and implements IEstimation, IMaximumLikelihoodEstimation,
// and IBootstrappable.
#pragma once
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

namespace corehydro::numerics::distributions {

class Uniform : public UnivariateDistributionBase,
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

    Uniform() { set_parameters(0.0, 1.0); }
    Uniform(double min, double max) { set_parameters(min, max); }

    double min() const { return min_; }
    double max() const { return max_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override { return UnivariateDistributionType::Uniform; }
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

    // --- Moments / support ---
    double mean() const override { return (min_ + max_) / 2.0; }
    double median() const override { return (min_ + max_) / 2.0; }
    double mode() const override { return kNaN; }
    double standard_deviation() const override { return (max_ - min_) / std::sqrt(12.0); }
    double skewness() const override { return 0.0; }
    double kurtosis() const override { return 9.0 / 5.0; }
    double minimum() const override { return min_; }
    double maximum() const override { return max_; }

    // --- Estimation ---
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        distribution_numerics::validate_sample(sample, 2);
        if (method == ParameterEstimationMethod::MethodOfMoments) {
            set_parameters(
                parameters_from_moments({data::mean(sample), data::standard_deviation(sample)}));
        } else if (method == ParameterEstimationMethod::MaximumLikelihood) {
            set_parameters(mle(sample));
        } else {
            throw std::logic_error("Uniform: unsupported estimation method");
        }
    }

    std::unique_ptr<UnivariateDistributionBase> bootstrap(ParameterEstimationMethod method,
                                                          int sample_size,
                                                          int seed = -1) const override {
        auto new_distribution = std::make_unique<Uniform>(min_, max_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

    std::vector<double> parameters_from_moments(const std::vector<double>& moments) const {
        double half_width = std::sqrt(3.0) * moments[1];
        return {moments[0] - half_width, moments[0] + half_width};
    }

    std::vector<double> moments_from_parameters(const std::vector<double>& parameters) const {
        require_parameter_count(parameters);
        if (!validate(parameters[0], parameters[1]))
            throw std::out_of_range("The min cannot be greater than the max.");
        Uniform dist(parameters[0], parameters[1]);
        return {dist.mean(), dist.standard_deviation(), dist.skewness(), dist.kurtosis()};
    }

    void get_parameter_constraints(const std::vector<double>& sample,
                                   std::vector<double>& initials, std::vector<double>& lowers,
                                   std::vector<double>& uppers) const override {
        initials = mle(sample);
        lowers.resize(2);
        uppers.resize(2);
        double range = initials[1] - initials[0];
        distribution_numerics::location_parameter_bounds(initials[0], range, initials[0],
                                                         initials[1], true, lowers[0], uppers[0]);
        double ignored = 0.0;
        distribution_numerics::location_parameter_bounds(initials[1], range, initials[0],
                                                         initials[1], false, ignored, uppers[1]);
        lowers[1] = initials[1];
    }

    std::vector<double> mle(const std::vector<double>& sample) const {
        distribution_numerics::validate_sample(sample, 2);
        return {data::minimum(sample), data::maximum(sample)};
    }

    // --- Distribution functions ---
    double pdf(double x) const override {
        if (!parameters_valid_)
            throw std::out_of_range("The min cannot be greater than the max.");
        if (std::isnan(x)) return kNaN;
        if (min_ == max_) return 0.0;
        if (x < minimum() || x > maximum()) return 0.0;
        return 1.0 / (max_ - min_);
    }

    double cdf(double x) const override {
        if (!parameters_valid_)
            throw std::out_of_range("The min cannot be greater than the max.");
        if (min_ == max_) return std::isnan(x) ? kNaN : (x < min_ ? 0.0 : 1.0);
        if (x <= minimum()) return 0.0;
        if (x >= maximum()) return 1.0;
        return (x - min_) / (max_ - min_);
    }

    double inverse_cdf(double probability) const override {
        if (probability < 0.0 || probability > 1.0)
            throw std::out_of_range("probability must be between 0 and 1");
        if (!parameters_valid_)
            throw std::out_of_range("The min cannot be greater than the max.");
        if (min_ == max_) return min_;
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        return min_ + probability * (max_ - min_);
    }

    // --- Parameter display names (X1; C# Uniform.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Min", "Max"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"Min", "Max"};
    }

    bool try_endpoint_tail_expansion(bool /*lower*/, double& power, double& log_power,
                                     double& log_coefficient) const override {
        power = 1.0;
        log_power = 0.0;
        log_coefficient = -std::log(max_ - min_);
        return true;
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<Uniform>(min_, max_);
    }

   private:
    static bool validate(double min, double max) {
        if (std::isnan(min) || std::isinf(min) || std::isnan(max) || std::isinf(max) || min > max)
            return false;
        return true;
    }

    double min_ = 0.0;
    double max_ = 1.0;
};

}  // namespace corehydro::numerics::distributions
