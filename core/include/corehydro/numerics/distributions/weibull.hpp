// ported from: Numerics/Distributions/Univariate/Weibull.cs @ f97fb00
//
// Weibull distribution with scale lambda (lambda) and shape kappa (kappa). Logic mirrors the C#
// source method-for-method. The WPF helpers, IBootstrappable, and IStandardError
// interfaces are not ported (desktop / uncertainty-analysis concerns).
#pragma once
#include <string>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/i_bootstrappable.hpp"
#include "corehydro/numerics/distributions/base/i_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_standard_error.hpp"
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/generalized_extreme_value.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

namespace sf_wb = corehydro::numerics::math::special;

class Weibull : public UnivariateDistributionBase,
                public IEstimation,
                public IMaximumLikelihoodEstimation,
                public IStandardError,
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

    // Constructs a Weibull distribution with scale = 10 and shape = 2.
    Weibull() { set_parameters(10.0, 2.0); }

    // Constructs a Weibull distribution with given scale lambda and shape kappa.
    Weibull(double scale, double shape) { set_parameters(scale, shape); }

    double lambda() const { return lambda_; }
    double kappa()  const { return kappa_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::Weibull;
    }
    int number_of_parameters() const override { return 2; }
    std::vector<double> get_parameters() const override { return {lambda_, kappa_}; }

    void set_parameters(double scale, double shape) {
        lambda_ = scale;
        kappa_  = shape;
        parameters_valid_ = validate(scale, shape);
    }
    void set_parameters(const std::vector<double>& p) override { require_parameter_count(p); set_parameters(p[0], p[1]); }

    // --- Moments / support (mirrors Weibull.cs:135-199 @ 7e8e8d1) ---
    double mean() const override {
        if (kappa_ == 1.0) return lambda_;
        return std::exp(std::log(lambda_) + sf_wb::log_gamma(1.0 + 1.0 / kappa_));
    }

    double median() const override {
        return lambda_ * std::pow(std::log(2.0), 1.0 / kappa_);
    }

    double mode() const override {
        if (kappa_ <= 1.0)
            return 0.0;
        return lambda_ * std::pow((kappa_ - 1.0) / kappa_, 1.0 / kappa_);
    }

    double standard_deviation() const override {
        if (kappa_ == 1.0) return lambda_;
        const double power = 1.0 / kappa_;
        if (std::isinf(power) && power > 0.0) return kInf;
        const double logarithm =
            power <= 0.05
                ? std::log(power) + std::log(GeneralizedExtremeValue(0.0, 1.0, power).standard_deviation())
                : 0.5 * log_power_variance(power);
        return std::exp(std::log(lambda_) + logarithm);
    }

    double skewness() const override {
        const double power = 1.0 / kappa_;
        return (std::isinf(power) && power > 0.0)
                   ? kInf
                   : -GeneralizedExtremeValue(0.0, 1.0, power).skewness();
    }

    double kurtosis() const override {
        const double power = 1.0 / kappa_;
        return (std::isinf(power) && power > 0.0)
                   ? kInf
                   : GeneralizedExtremeValue(0.0, 1.0, power).kurtosis();
    }

    double minimum() const override { return 0.0; }
    double maximum() const override { return kInf; }

    // --- Distribution functions ---
    double pdf(double x) const override { return std::exp(log_pdf(x)); }

    double log_pdf(double x) const override {
        if (!parameters_valid_) throw std::invalid_argument("Weibull: invalid parameters");
        if (x < minimum() || x == kInf) return -kInf;
        if (x == 0.0)
            return kappa_ == 1.0 ? -std::log(lambda_)
                                 : kappa_ < 1.0 ? kInf : -kInf;
        const double logarithm = log_standardized_value(x);
        const double power = std::exp(kappa_ * logarithm);
        if (power == kInf) return -kInf;
        const double value = std::log(kappa_) - std::log(lambda_) +
                             (kappa_ - 1.0) * logarithm - power;
        return std::isnan(value) ? -kInf : value;
    }

    double cdf(double x) const override {
        if (!parameters_valid_) throw std::invalid_argument("Weibull: invalid parameters");
        if (x <= minimum()) return 0.0;
        return -std::expm1(-std::exp(kappa_ * log_standardized_value(x)));
    }

    double log_cdf(double x) const override {
        if (!parameters_valid_) throw std::invalid_argument("Weibull: invalid parameters");
        if (x <= 0.0) return -kInf;
        const double logarithm = kappa_ * log_standardized_value(x);
        const double power = std::exp(logarithm);
        return power == 0.0 ? logarithm : corehydro::numerics::log1mexp(-power);
    }

    double ccdf(double x) const override { return std::exp(log_ccdf(x)); }

    double log_ccdf(double x) const override {
        if (!parameters_valid_) throw std::invalid_argument("Weibull: invalid parameters");
        return x <= 0.0 ? 0.0 : -std::exp(kappa_ * log_standardized_value(x));
    }

    double inverse_cdf(double probability) const override {
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        if (!parameters_valid_) throw std::invalid_argument("Weibull: invalid parameters");
        if (kappa_ == 1.0) return -lambda_ * std::log1p(-probability);
        const double logarithm = std::log(-std::log1p(-probability)) / kappa_;
        const double unit_quantile = std::exp(logarithm);
        return unit_quantile < 1e-200 || std::isinf(unit_quantile)
                   ? std::exp(std::log(lambda_) + logarithm)
                   : lambda_ * unit_quantile;
    }

    // --- Parameter display names (X1; C# Weibull.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Scale (\xCE\xBB)", "Shape (\xCE\xBA)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"\xCE\xBB", "\xCE\xBA"};
    }

    bool try_endpoint_tail_expansion(bool lower, double& power, double& log_power,
                                     double& log_coefficient) const override {
        if (!lower) return false;
        power = kappa_;
        log_power = 0.0;
        log_coefficient = -power * std::log(lambda_);
        return true;
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<Weibull>(lambda_, kappa_);
    }

    // --- IBootstrappable (Weibull.cs:242) ---
    std::unique_ptr<UnivariateDistributionBase> bootstrap(
        ParameterEstimationMethod estimation_method, int sample_size,
        int seed = -1) const override {
        auto new_distribution = std::make_unique<Weibull>(lambda_, kappa_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, estimation_method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

    // --- IStandardError (Weibull.cs:608-666) ---
    math::linalg::Matrix2D parameter_covariance(
        int sample_size, ParameterEstimationMethod estimation_method) const override {
        distribution_numerics::validate_sample_size(sample_size);
        if (estimation_method != ParameterEstimationMethod::MaximumLikelihood)
            throw std::logic_error(
                "Weibull::parameter_covariance is only implemented for maximum likelihood.");
        if (!parameters_valid_)
            throw std::out_of_range("Weibull: invalid parameters");
        const double a = lambda_;
        const double b = kappa_;
        const double n = static_cast<double>(sample_size);
        const double scaled_a = (a / b) / std::sqrt(n);
        const double scaled_b = b / std::sqrt(n);
        const double cov01 = 0.257022 * a / n;
        return {{1.108665 * (scaled_a * scaled_a), cov01},
                {cov01, 0.607927 * (scaled_b * scaled_b)}};
    }

    double quantile_variance(double probability, int sample_size,
                             ParameterEstimationMethod estimation_method) const override {
        distribution_numerics::validate_probability(probability);
        if (!parameters_valid_)
            throw std::out_of_range("Weibull: invalid parameters");
        auto covar = Weibull(1.0, kappa_).parameter_covariance(sample_size, estimation_method);
        auto grad = quantile_gradient(probability);
        return distribution_numerics::scaled_quantile_variance(
            covar, {inverse_cdf(probability), grad[1]});
    }

    std::vector<double> quantile_gradient(double probability) const override {
        distribution_numerics::validate_probability(probability);
        if (!parameters_valid_)
            throw std::out_of_range("Weibull: invalid parameters");
        const double log_t = std::log(-corehydro::numerics::log1p(-probability));
        const double quantile = inverse_cdf(probability);
        return {std::exp(log_t / kappa_), -(quantile / kappa_) * (log_t / kappa_)};
    }

    math::linalg::Matrix2D quantile_jacobian(const std::vector<double>& probabilities,
                                             double& determinant) const override {
        return distribution_numerics::quantile_jacobian(*this, 2, probabilities, determinant);
    }

    // --- Estimation ---
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        if (method == ParameterEstimationMethod::MaximumLikelihood) {
            set_parameters(mle(sample));
        } else {
            throw std::invalid_argument("Weibull: only MaximumLikelihood estimation is supported");
        }
    }

    // GetParameterConstraints: uses SolveMLE for initial values
    void get_parameter_constraints(const std::vector<double>& sample,
                                   std::vector<double>& initials,
                                   std::vector<double>& lowers,
                                   std::vector<double>& uppers) const override {
        distribution_numerics::validate_sample(sample, 2);
        auto constraints = distribution_numerics::prefer_legacy_constraints(
            [&]() { return legacy_parameter_constraints(sample); },
            [&]() { return robust_parameter_constraints(sample); });
        initials = std::move(std::get<0>(constraints));
        lowers = std::move(std::get<1>(constraints));
        uppers = std::move(std::get<2>(constraints));
    }

   private:
    distribution_numerics::Constraints legacy_parameter_constraints(
        const std::vector<double>& sample) const {
        auto initials = legacy_constraint_solve_mle(sample);
        std::vector<double> lowers(2), uppers(2);
        lowers[0] = kDoubleMachineEpsilon;
        uppers[0] = std::pow(10.0, std::ceil(std::log10(initials[0]) + 1.0));
        lowers[1] = kDoubleMachineEpsilon;
        uppers[1] = std::pow(10.0, std::ceil(std::log10(initials[1]) + 1.0));
        return {initials, lowers, uppers};
    }

    distribution_numerics::Constraints robust_parameter_constraints(
        const std::vector<double>& sample) const {
        distribution_numerics::validate_sample(sample, 2, true);
        auto initials = solve_mle(sample);
        std::vector<double> lowers(2), uppers(2);
        distribution_numerics::positive_parameter_bounds(
            initials[0], lowers[0], uppers[0]);
        distribution_numerics::positive_parameter_bounds(
            initials[1], lowers[1], uppers[1]);
        return {initials, lowers, uppers};
    }

   public:
    std::vector<double> mle(const std::vector<double>& sample) const {
        std::vector<double> initials, lowers, uppers;
        get_parameter_constraints(sample, initials, lowers, uppers);
        auto log_lh = [&sample](const std::vector<double>& x) {
            Weibull w;
            w.set_parameters(x[0], x[1]);
            return w.log_likelihood(sample);
        };
        math::optimization::NelderMead solver(log_lh, 2, initials, lowers, uppers);
        solver.maximize();
        return solver.best_parameters();
    }

    // SolveMLE: iterative closed-form Weibull MLE
    // (Qiao & Tsokos 1994 / Math.NET)
    std::vector<double> legacy_constraint_solve_mle(
        const std::vector<double>& samples) const {
        double n = static_cast<double>(samples.size());
        if (n <= 1.0)
            throw std::invalid_argument("Weibull::solve_mle: need more than 1 data point");

        double s1 = 0.0, s2 = 0.0, s3 = 0.0;
        double previous_c = static_cast<double>(std::numeric_limits<int>::min());
        double c = 10.0;  // initial shape
        double b = 0.0;   // scale

        while (std::fabs(c - previous_c) >= 0.0001) {
            s1 = 0.0; s2 = 0.0; s3 = 0.0;
            for (double x : samples) {
                if (x > 0.0) {
                    s1 += std::log(x);
                    s2 += std::pow(x, c);
                    s3 += std::pow(x, c) * std::log(x);
                }
            }
            double q_of_c = n * s2 / (n * s3 - s1 * s2);
            previous_c = c;
            c = (c + q_of_c) / 2.0;
        }

        b = 0.0;
        for (double x : samples) {
            if (x > 0.0) b += std::pow(x, c);
        }
        b = std::pow(b / n, 1.0 / c);

        return {b, c};
    }

    std::vector<double> solve_mle(const std::vector<double>& samples) const {
        distribution_numerics::validate_sample(samples, 2, true);
        const double n = static_cast<double>(samples.size());
        const double scale = distribution_numerics::initialization_scale(samples);
        std::vector<double> log_ratios(samples.size());
        for (std::size_t i = 0; i < samples.size(); ++i) {
            const double ratio = samples[i] / scale;
            log_ratios[i] = ratio > 0.0 ? std::log(ratio)
                                        : std::log(samples[i]) - std::log(scale);
        }
        double previous_c = static_cast<double>(std::numeric_limits<int>::min());
        double c = 10.0;
        while (std::fabs(c - previous_c) >= 0.0001) {
            double s1 = 0.0;
            double s2 = 0.0;
            double s3 = 0.0;
            for (double logarithm : log_ratios) {
                const double weight = std::exp(c * logarithm);
                s1 += logarithm;
                s2 += weight;
                s3 += weight * logarithm;
            }
            const double q_of_c = n * s2 / (n * s3 - s1 * s2);
            previous_c = c;
            c = (c + q_of_c) / 2.0;
            if (!(c > 0.0) || !std::isfinite(c))
                throw std::runtime_error(
                    "Weibull initialization did not produce a finite positive shape");
        }
        double b = 0.0;
        for (double logarithm : log_ratios) b += std::exp(c * logarithm);
        b = scale * std::pow(b / n, 1.0 / c);
        return {b, c};
    }

   private:
    static double log_power_variance(double power) {
        const double first = sf_wb::log_gamma(1.0 + power);
        const double second = sf_wb::log_gamma(1.0 + 2.0 * power);
        return (std::isinf(second) && second > 0.0)
                   ? kInf
                   : second + distribution_numerics::log1m_exp(2.0 * first - second);
    }

    double log_standardized_value(double x) const {
        const double ratio = x / lambda_;
        return ratio > 0.0 && !std::isinf(ratio) ? std::log(ratio)
                                                 : std::log(x) - std::log(lambda_);
    }

    static bool validate(double scale, double shape) {
        if (std::isnan(scale) || std::isinf(scale) || scale <= 0.0) return false;
        if (std::isnan(shape) || std::isinf(shape) || shape <= 0.0) return false;
        return true;
    }

    double lambda_ = 10.0;
    double kappa_  = 2.0;
};

}  // namespace corehydro::numerics::distributions
