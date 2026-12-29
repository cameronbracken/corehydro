// ported from: Numerics/Distributions/Univariate/Rayleigh.cs @ f97fb00
//
// The Rayleigh distribution with scale sigma. Logic mirrors the C# source method-for-method.
// v2.3.0 sync (@ f97fb00): implements IBootstrappable, adds sample validation in estimate()
// (accepts n >= 1 nonnegative finite with at least one positive value), evaluates PDF/CDF/
// CCDF/LogPDF/LogCCDF via z = x/sigma and expm1, and InverseCDF via log1p(-p).
#pragma once
#include <string>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/i_bootstrappable.hpp"
#include "corehydro/numerics/distributions/base/i_estimation.hpp"
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

class Rayleigh : public UnivariateDistributionBase,
                 public IEstimation,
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

    Rayleigh() { set_parameters(10.0); }
    explicit Rayleigh(double scale) { set_parameters(scale); }

    double sigma() const { return sigma_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::Rayleigh;
    }
    int number_of_parameters() const override { return 1; }
    std::vector<double> get_parameters() const override { return {sigma_}; }

    void set_parameters(double scale) {
        sigma_ = scale;
        parameters_valid_ = validate(scale);
    }
    void set_parameters(const std::vector<double>& p) override { require_parameter_count(p); set_parameters(p[0]); }

    // --- Moments / support ---
    double mean() const override { return sigma_ * std::sqrt(kPi / 2.0); }
    double median() const override { return sigma_ * std::sqrt(std::log(4.0)); }
    double mode() const override { return sigma_; }
    double standard_deviation() const override {
        return std::sqrt((4.0 - kPi) / 2.0 * sigma_ * sigma_);
    }
    double skewness() const override {
        return 2.0 * std::sqrt(kPi) * (kPi - 3.0) / std::pow(4.0 - kPi, 1.5);
    }
    double kurtosis() const override {
        double num = -(6.0 * kPi * kPi - 24.0 * kPi + 16.0);
        double den = (4.0 - kPi) * (4.0 - kPi);
        return 3.0 + num / den;
    }
    double minimum() const override { return 0.0; }
    double maximum() const override { return kInf; }

    // --- Distribution functions ---
    double pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("Rayleigh: invalid parameters");
        if (x < minimum() || x == kInf) return 0.0;
        const double z = x / sigma_;
        return z / sigma_ * std::exp(-0.5 * z * z);
    }

    double log_pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("Rayleigh: invalid parameters");
        if (x < minimum() || x == kInf) return -kInf;
        const double z = x / sigma_;
        return std::log(x) - 2.0 * std::log(sigma_) - 0.5 * z * z;
    }

    double cdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("Rayleigh: invalid parameters");
        if (x <= minimum()) return 0.0;
        const double z = x / sigma_;
        return -corehydro::numerics::expm1(-0.5 * z * z);
    }

    double ccdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("Rayleigh: invalid parameters");
        if (x <= minimum()) return 1.0;
        const double z = x / sigma_;
        return std::exp(-0.5 * z * z);
    }

    double log_ccdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("Rayleigh: invalid parameters");
        if (x <= minimum()) return 0.0;
        const double z = x / sigma_;
        return -0.5 * z * z;
    }

    double inverse_cdf(double probability) const override {
        if (probability < 0.0 || probability > 1.0)
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        if (!parameters_valid_) throw std::out_of_range("Rayleigh: invalid parameters");
        return sigma_ * std::sqrt(-2.0 * corehydro::numerics::log1p(-probability));
    }

    // --- Parameter display names (X1; C# Rayleigh.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Scale (\xCF\x83)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"\xCF\x83"};
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<Rayleigh>(sigma_);
    }

    // --- Estimation ---
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        validate_sample(sample);
        if (method == ParameterEstimationMethod::MethodOfMoments) {
            set_parameters(data::mean(sample) / std::sqrt(kPi / 2.0));
        } else if (method == ParameterEstimationMethod::MaximumLikelihood) {
            // biased MLE estimator, then bias-corrected via Gamma::log_gamma
            double sum = 0.0;
            for (double v : sample) sum += v * v;
            double n = static_cast<double>(sample.size());
            double biased = std::sqrt(sum / (2.0 * n));
            double log_num = math::special::log_gamma(n) + 0.5 * std::log(n);
            double log_den = math::special::log_gamma(n + 0.5);
            double correction;
            if (std::isinf(log_num) && log_num > 0.0 && std::isinf(log_den) && log_den > 0.0) {
                correction = 1.0;
            } else {
                correction = std::exp(log_num - log_den);
            }
            set_parameters(biased * correction);
        } else {
            throw std::invalid_argument("estimation method not implemented for Rayleigh");
        }
    }

    std::unique_ptr<UnivariateDistributionBase> bootstrap(ParameterEstimationMethod method,
                                                          int sample_size,
                                                          int seed = -1) const override {
        auto new_distribution = std::make_unique<Rayleigh>(sigma_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

   private:
    static void validate_sample(const std::vector<double>& sample) {
        if (sample.empty())
            throw distribution_numerics::SampleValidationError(
                "Insufficient observations to initialize the distribution.");
        bool positive = false;
        for (double v : sample) {
            if (!is_finite(v) || v < 0.0)
                throw distribution_numerics::SampleValidationError(
                    "Observations must be finite and nonnegative.");
            positive = positive || (v > 0.0);
        }
        if (!positive)
            throw distribution_numerics::SampleValidationError(
                "At least one observation must be positive.");
    }

    static bool validate(double scale) {
        if (std::isnan(scale) || std::isinf(scale) || scale <= 0.0) return false;
        return true;
    }

    double sigma_ = 0.0;
};

}  // namespace corehydro::numerics::distributions
