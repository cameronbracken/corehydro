// ported from: Numerics/Distributions/Univariate/Pareto.cs @ f97fb00
//
// The Pareto distribution with scale Xm and shape alpha. Logic mirrors the C# source
// method-for-method. v2.3.0 sync (@ f97fb00) adds IEstimation, IMaximumLikelihoodEstimation,
// IBootstrappable (closed-form MLE: Xm = min(x), alpha = n / sum(ln(x_i / Xm))), and
// overflow/cancellation-safe PDF/LogPDF/CDF/CCDF/LogCCDF via log_scaled_excess.
#pragma once
#include <string>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/i_bootstrappable.hpp"
#include "corehydro/numerics/distributions/base/i_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

class Pareto : public UnivariateDistributionBase,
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

    Pareto() { set_parameters(1.0, 10.0); }
    Pareto(double scale, double shape) { set_parameters(scale, shape); }

    double xm() const { return xm_; }
    double alpha() const { return alpha_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::Pareto;
    }
    int number_of_parameters() const override { return 2; }
    std::vector<double> get_parameters() const override { return {xm_, alpha_}; }

    void set_parameters(double scale, double shape) {
        xm_ = scale;
        alpha_ = shape;
        parameters_valid_ = validate(scale, shape);
    }
    void set_parameters(const std::vector<double>& p) override { require_parameter_count(p); set_parameters(p[0], p[1]); }

    // --- Moments / support ---
    double mean() const override {
        if (alpha_ <= 1.0) return kInf;
        return alpha_ * xm_ / (alpha_ - 1.0);
    }
    double median() const override { return xm_ * std::pow(2.0, 1.0 / alpha_); }
    double mode() const override { return xm_; }
    double standard_deviation() const override {
        if (alpha_ <= 2.0) return kInf;
        return xm_ * std::sqrt(alpha_) / (std::fabs(alpha_ - 1.0) * std::sqrt(alpha_ - 2.0));
    }
    double skewness() const override {
        if (alpha_ <= 3.0) return kNaN;
        return 2.0 * (alpha_ + 1.0) / (alpha_ - 3.0) * std::sqrt((alpha_ - 2.0) / alpha_);
    }
    double kurtosis() const override {
        if (alpha_ <= 4.0) return kNaN;
        double num = 6.0 * (alpha_ * alpha_ * alpha_ + alpha_ * alpha_ - 6.0 * alpha_ - 2.0);
        double den = alpha_ * (alpha_ - 3.0) * (alpha_ - 4.0);
        return 3.0 + num / den;
    }
    double minimum() const override { return xm_; }
    double maximum() const override { return kInf; }

    // --- Distribution functions ---
    double pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("Pareto: invalid parameters");
        if (x < minimum() || x > maximum()) return 0.0;
        return alpha_ / x * std::pow(xm_ / x, alpha_);
    }

    double log_pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("Pareto: invalid parameters");
        if (x < minimum() || x > maximum()) return -kInf;
        return std::log(alpha_) - alpha_ * log_scaled_excess(x) - std::log(x);
    }

    double cdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("Pareto: invalid parameters");
        if (x <= minimum()) return 0.0;
        if (x >= maximum()) return 1.0;
        return -corehydro::numerics::expm1(-alpha_ * log_scaled_excess(x));
    }

    double ccdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("Pareto: invalid parameters");
        if (x <= minimum()) return 1.0;
        return std::exp(-alpha_ * log_scaled_excess(x));
    }

    double log_ccdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("Pareto: invalid parameters");
        if (x <= minimum()) return 0.0;
        return -alpha_ * log_scaled_excess(x);
    }

    double inverse_cdf(double probability) const override {
        if (probability < 0.0 || probability > 1.0)
            throw std::out_of_range("probability must be between 0 and 1");
        if (!parameters_valid_) throw std::out_of_range("Pareto: invalid parameters");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        return xm_ * std::pow(1.0 - probability, -1.0 / alpha_);
    }

    // --- Estimation ---
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        distribution_numerics::validate_sample(sample, 2, true);
        if (method == ParameterEstimationMethod::MaximumLikelihood) {
            set_parameters(mle(sample));
        } else {
            throw std::logic_error("Pareto: only MaximumLikelihood estimation is implemented.");
        }
    }

    std::unique_ptr<UnivariateDistributionBase> bootstrap(ParameterEstimationMethod method,
                                                          int sample_size,
                                                          int seed = -1) const override {
        auto new_distribution = std::make_unique<Pareto>(xm_, alpha_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

    void get_parameter_constraints(const std::vector<double>& sample, std::vector<double>& initials,
                                   std::vector<double>& lowers,
                                   std::vector<double>& uppers) const override {
        initials = mle(sample);
        lowers.resize(2);
        uppers.resize(2);
        double unused_upper = 0.0;
        distribution_numerics::positive_parameter_bounds(initials[0], lowers[0], unused_upper);
        uppers[0] = initials[0];
        distribution_numerics::positive_parameter_bounds(initials[1], lowers[1], uppers[1]);
    }

    std::vector<double> mle(const std::vector<double>& sample) const {
        distribution_numerics::validate_sample(sample, 2, true);
        const double scale = data::minimum(sample);
        double sum = 0.0;
        for (double v : sample) sum += std::log(v / scale);
        return {scale, static_cast<double>(sample.size()) / sum};
    }

    // --- Parameter display names (X1; C# Pareto.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Scale (Xm)", "Shape (\xCE\xB1)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"Xm", "\xCE\xB1"};
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<Pareto>(xm_, alpha_);
    }

   private:
    double log_scaled_excess(double x) const {
        const double excess = (x - xm_) / xm_;
        if (excess <= 1.0) return corehydro::numerics::log1p(excess);
        const double ratio = x / xm_;
        return (std::isinf(ratio) && ratio > 0.0) ? std::log(x) - std::log(xm_) : std::log(ratio);
    }

    static bool validate(double scale, double shape) {
        if (std::isnan(scale) || std::isinf(scale) || scale <= 0.0) return false;
        if (std::isnan(shape) || std::isinf(shape) || shape <= 0.0) return false;
        return true;
    }

    double xm_ = 0.0;
    double alpha_ = 0.0;
};

}  // namespace corehydro::numerics::distributions
