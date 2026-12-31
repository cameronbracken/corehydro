// ported from: Numerics/Distributions/Univariate/LogPearsonTypeIII.cs @ f97fb00
//
// Log-Pearson Type III distribution parameterized by mean mu, standard deviation sigma,
// and skew gamma of the log-transformed (default base-10) data. Wraps PearsonTypeIII in
// log space. Standard USACE flood-frequency distribution (Bulletin 17C).
// v2.3.0 sync (@ f97fb00):
// - small_scale_standardized_moments (skewness/kurtosis below kSmallScaleLimit = 0.15)
//   using finite-difference series + corehydro::numerics::expm1_minus_x.
// - parameters_from_linear_moments & linear_moments_from_parameters delegate directly to
//   PearsonTypeIII (inheriting exact ratio_half).
// - Caches log_base_ / log_log_base_ / boundary_ (with base() / set_base(double)).
// - Implements IStandardError (parameter_covariance/quantile_variance/quantile_gradient/
//   quantile_jacobian), IBootstrappable, and base vector overloads.
#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/i_bootstrappable.hpp"
#include "corehydro/numerics/distributions/base/i_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_linear_moment_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_standard_error.hpp"
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/pearson_type_iii.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/math/special/erf.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

namespace sf = corehydro::numerics::math::special;

class LogPearsonTypeIII : public UnivariateDistributionBase,
                          public IEstimation,
                          public ILinearMomentEstimation,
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

    // Constructs a LogPearsonTypeIII with mean(log)=3, sd(log)=0.5, skew(log)=0.
    LogPearsonTypeIII() { set_parameters(3.0, 0.5, 0.0); }

    // Constructs a LogPearsonTypeIII with given mean, sd, and skew of log10(X).
    LogPearsonTypeIII(double mean_of_log, double sd_of_log, double skew_of_log) {
        set_parameters(mean_of_log, sd_of_log, skew_of_log);
    }

    double mu() const { return mu_; }
    double sigma() const { return sigma_; }
    double gamma_param() const { return gamma_; }

    // Derived gamma-parameterization (log-space shifted Gamma) -- mirrors C# Xi/Beta/Alpha.
    double xi() const { return mu_ - sigma_ * (2.0 / gamma_); }
    double beta() const { return 0.5 * sigma_ * gamma_; }
    double alpha() const { return std::pow(2.0 / gamma_, 2.0); }

    double base() const { return base_; }
    void set_base(double value) {
        if (!(value > 1.0) || std::isinf(value))
            throw std::out_of_range("The logarithm base must be finite and greater than one.");
        base_ = value;
        update_log_base_cache();
    }

    // Log-correction factor: K = 1 / ln(base).
    double k_factor() const { return 1.0 / log_base_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::LogPearsonTypeIII;
    }
    int number_of_parameters() const override { return 3; }
    std::vector<double> get_parameters() const override { return {mu_, sigma_, gamma_}; }

    void set_parameters(double mean_of_log, double sd_of_log, double skew_of_log) {
        parameters_valid_ = validate(mean_of_log, sd_of_log, skew_of_log);
        mu_ = mean_of_log;
        sigma_ = sd_of_log;
        gamma_ = skew_of_log;
        update_log_base_cache();
    }
    void set_parameters(const std::vector<double>& p) override {
        require_parameter_count(p);
        set_parameters(p[0], p[1], p[2]);
    }

    // --- Moments / support ---
    double mean() const override { return std::exp(mu_ * log_base_ + log_moment_shape(1)); }

    double median() const override { return inverse_cdf(0.5); }

    double mode() const override {
        const double log_base = log_base_;
        const double scale = sigma_ * log_base;
        if (gamma_ == 0.0) return std::exp(mu_ * log_base - scale * scale);
        const double beta_log = beta() * log_base;
        const double shape = alpha();
        if (gamma_ > 0.0 && shape <= 1.0) return minimum();
        if (gamma_ < 0.0) {
            if (shape < 1.0) return maximum();
            if (shape == 1.0) return beta_log < -1.0 ? 0.0 : maximum();
            if (beta_log <= -1.0) return 0.0;
        }
        return std::exp(mu_ * log_base - (scale * scale + beta_log) / (1.0 + beta_log));
    }

    double standard_deviation() const override {
        const double first = log_moment_shape(1);
        const double second = log_moment_shape(2);
        if (std::isinf(first) || std::isinf(second)) return kInf;
        const double delta = second - 2.0 * first;
        const double log_excess = delta > 0.5
                                      ? delta + corehydro::numerics::log1p(-std::exp(-delta))
                                      : std::log(corehydro::numerics::expm1(delta));
        return std::exp(mu_ * log_base_ + first + 0.5 * log_excess);
    }

    double skewness() const override {
        if (std::isinf(log_moment_shape(3)))
            return std::isinf(log_moment_shape(2)) ? kNaN : kInf;
        const double scale = sigma_ * log_base_;
        if (std::fabs(scale) * (1.0 + std::fabs(gamma_)) < kSmallScaleLimit) {
            double skew_val = 0.0, kurt_val = 0.0;
            small_scale_standardized_moments(skew_val, kurt_val);
            return skew_val;
        }
        const double first = log_moment_shape(1);
        const double d2 = log_moment_shape(2) - 2.0 * first;
        const double d3 = log_moment_shape(3) - 3.0 * first;
        const double log_variance = d2 > 0.5 ? d2 + corehydro::numerics::log1p(-std::exp(-d2))
                                             : std::log(corehydro::numerics::expm1(d2));
        const double normalized_third =
            -corehydro::numerics::expm1(-d3) -
            3.0 * std::exp(d2 - d3) * -corehydro::numerics::expm1(-d2);
        if (normalized_third == 0.0) return 0.0;
        return std::copysign(
            std::exp(d3 - 1.5 * log_variance + std::log(std::fabs(normalized_third))),
            normalized_third);
    }

    double kurtosis() const override {
        if (std::isinf(log_moment_shape(4)))
            return std::isinf(log_moment_shape(2)) ? kNaN : kInf;
        const double scale = sigma_ * log_base_;
        if (std::fabs(scale) * (1.0 + std::fabs(gamma_)) < kSmallScaleLimit) {
            double skew_val = 0.0, kurt_val = 0.0;
            small_scale_standardized_moments(skew_val, kurt_val);
            return kurt_val;
        }
        const double first = log_moment_shape(1);
        const double d2 = log_moment_shape(2) - 2.0 * first;
        const double d3 = log_moment_shape(3) - 3.0 * first;
        const double d4 = log_moment_shape(4) - 4.0 * first;
        const double log_variance = d2 > 0.5 ? d2 + corehydro::numerics::log1p(-std::exp(-d2))
                                             : std::log(corehydro::numerics::expm1(d2));
        const double normalized_fourth =
            -corehydro::numerics::expm1(-d4) -
            4.0 * std::exp(d3 - d4) * -corehydro::numerics::expm1(-d3) +
            6.0 * std::exp(d2 - d4) * -corehydro::numerics::expm1(-d2);
        return std::exp(d4 - 2.0 * log_variance + std::log(normalized_fourth));
    }

    double minimum() const override { return gamma_ > 0.0 ? boundary_ : 0.0; }

    double maximum() const override { return gamma_ < 0.0 ? boundary_ : kInf; }

    // --- Distribution functions ---
    double pdf(double x) const override { return std::exp(log_pdf(x)); }

    double log_pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("LogPearsonTypeIII: invalid parameters");
        const double log_base = log_base_;
        const double boundary = gamma_ == 0.0 ? kNaN : boundary_;
        const double lower = gamma_ > 0.0 ? boundary : 0.0;
        const double upper = gamma_ < 0.0 ? boundary : kInf;
        if (x < lower || x > upper || (std::isinf(x) && x > 0.0)) return -kInf;
        if (x == 0.0) {
            if (gamma_ >= 0.0) return -kInf;
            const double rate = -1.0 / (beta() * log_base);
            if (rate > 1.0) return -kInf;
            if (rate < 1.0 || alpha() > 1.0) return kInf;
            return alpha() == 1.0 ? -xi() * log_base : -kInf;
        }
        const double log_x = std::log(x);
        const double transformed =
            ((gamma_ > 0.0 && x == boundary) || (gamma_ < 0.0 && x == boundary))
                ? xi()
                : log_x / log_base;
        return PearsonTypeIII::log_pdf_static(mu_, sigma_, gamma_, transformed) - log_log_base_ -
               log_x;
    }

    double cdf(double x) const override { return std::exp(log_cdf(x)); }

    double log_cdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("LogPearsonTypeIII: invalid parameters");
        if (x <= minimum()) return -kInf;
        if (x >= maximum()) return 0.0;
        return PearsonTypeIII::log_tail_static(mu_, sigma_, gamma_, std::log(x) / log_base_, false);
    }

    double ccdf(double x) const override { return std::exp(log_ccdf(x)); }

    double log_ccdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("LogPearsonTypeIII: invalid parameters");
        if (x <= minimum()) return 0.0;
        if (x >= maximum()) return -kInf;
        return PearsonTypeIII::log_tail_static(mu_, sigma_, gamma_, std::log(x) / log_base_, true);
    }

    double inverse_cdf(double probability) const override {
        if (std::isnan(probability) || probability < 0.0 || probability > 1.0)
            throw std::out_of_range("probability must be between 0 and 1");
        if (!parameters_valid_) throw std::out_of_range("LogPearsonTypeIII: invalid parameters");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        return std::exp(
            PearsonTypeIII::inverse_cdf_static(mu_, sigma_, gamma_, probability) * log_base_);
    }

    // --- Parameter display names (X1; C# LogPearsonTypeIII.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Mean (of log) (\xC2\xB5)", "Std Dev (of log) (\xCF\x83)",
                "Skew (of log) (\xCE\xB3)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"\xC2\xB5", "\xCF\x83", "\xCE\xB3"};
    }

    bool try_endpoint_tail_expansion(bool lower, double& power, double& log_power,
                                     double& log_coefficient) const override {
        power = 0.0;
        log_power = 0.0;
        log_coefficient = 0.0;
        if (gamma_ == 0.0) {
            power = kInf;
            return true;
        }
        if (lower && gamma_ < 0.0) {
            power = 1.0 / (std::fabs(beta()) * std::log(base_));
            log_power = alpha() - 1.0;
            log_coefficient = -power * xi() * std::log(base_) + log_power * std::log(power) -
                              sf::log_gamma(alpha());
        } else {
            power = alpha();
            const double log_endpoint = xi() * std::log(base_);
            log_coefficient =
                -sf::log_gamma(power + 1.0) -
                power * (std::log(std::fabs(beta())) + std::log(std::log(base_)) + log_endpoint);
        }
        return true;
    }

    void capture_snapshot_state(
        std::vector<std::uint64_t>& scalar_bits,
        std::vector<const UnivariateDistributionBase*>& /*children*/) const override {
        scalar_bits.push_back(double_to_bits(mu_));
        scalar_bits.push_back(double_to_bits(sigma_));
        scalar_bits.push_back(double_to_bits(gamma_));
        scalar_bits.push_back(double_to_bits(base_));
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        auto copy = std::make_unique<LogPearsonTypeIII>(mu_, sigma_, gamma_);
        copy->set_base(base_);
        return copy;
    }

    // --- Estimation ---
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        distribution_numerics::validate_sample(sample, 4, true);
        if (method == ParameterEstimationMethod::MethodOfMoments) {
            auto log_sample = transform_log(sample);
            auto moments = data::product_moments(log_sample);
            set_parameters(moments[0], moments[1], moments[2]);
        } else if (method == ParameterEstimationMethod::MethodOfLinearMoments) {
            auto log_sample = transform_log(sample);
            auto lmom = data::linear_moments(log_sample);
            set_parameters(parameters_from_linear_moments(lmom));
        } else if (method == ParameterEstimationMethod::MaximumLikelihood) {
            set_parameters(mle(sample));
        } else {
            throw std::logic_error("LogPearsonTypeIII: unsupported estimation method");
        }
    }

    std::unique_ptr<UnivariateDistributionBase> bootstrap(ParameterEstimationMethod method,
                                                          int sample_size,
                                                          int seed = -1) const override {
        auto new_distribution = std::make_unique<LogPearsonTypeIII>(mu_, sigma_, gamma_);
        new_distribution->set_base(base_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

    std::vector<double> parameters_from_moments(const std::vector<double>& moments) const {
        return {moments[0], moments[1], moments[2]};
    }

    std::vector<double> moments_from_parameters(const std::vector<double>& parameters) const {
        LogPearsonTypeIII dist;
        dist.set_base(base_);
        dist.set_parameters(parameters);
        return {dist.mean(), dist.standard_deviation(), dist.skewness(), dist.kurtosis()};
    }

    // Delegates directly to PearsonTypeIII (inheriting exact Gamma::ratio_half).
    std::vector<double> parameters_from_linear_moments(
        const std::vector<double>& moments) const override {
        return PearsonTypeIII().parameters_from_linear_moments(moments);
    }

    std::vector<double> linear_moments_from_parameters(
        const std::vector<double>& parameters) const override {
        return PearsonTypeIII().linear_moments_from_parameters(parameters);
    }

    void get_parameter_constraints(const std::vector<double>& sample,
                                   std::vector<double>& initials, std::vector<double>& lowers,
                                   std::vector<double>& uppers) const override {
        distribution_numerics::validate_sample(sample, 4);
        auto constraints = distribution_numerics::prefer_legacy_constraints(
            [&] { return legacy_parameter_constraints(sample); },
            [&] { return robust_parameter_constraints(sample); });
        initials = std::get<0>(constraints);
        lowers = std::get<1>(constraints);
        uppers = std::get<2>(constraints);
    }

    distribution_numerics::Constraints robust_parameter_constraints(
        const std::vector<double>& sample) const {
        distribution_numerics::validate_sample(sample, 4, true);
        return PearsonTypeIII().robust_parameter_constraints(transform_log(sample));
    }

    std::vector<double> mle(const std::vector<double>& sample) const {
        std::vector<double> initials, lowers, uppers;
        get_parameter_constraints(sample, initials, lowers, uppers);
        double b = base_;
        auto log_lh = [&sample, b](const std::vector<double>& x) {
            LogPearsonTypeIII lp3;
            lp3.set_base(b);
            lp3.set_parameters(x[0], x[1], x[2]);
            return lp3.log_likelihood(sample);
        };
        math::optimization::NelderMead solver(log_lh, 3, initials, lowers, uppers);
        solver.maximize();
        return solver.best_parameters();
    }

    // --- IStandardError ---
    math::linalg::Matrix2D parameter_covariance(
        int sample_size, ParameterEstimationMethod method) const override {
        distribution_numerics::validate_sample_size(sample_size);
        if (!parameters_valid_) throw std::out_of_range("LogPearsonTypeIII: invalid parameters");
        return PearsonTypeIII(mu_, sigma_, gamma_).parameter_covariance(sample_size, method);
    }

    double quantile_variance(double probability, int sample_size,
                             ParameterEstimationMethod method) const override {
        distribution_numerics::validate_probability(probability);
        distribution_numerics::validate_sample_size(sample_size);
        if (method != ParameterEstimationMethod::MethodOfMoments &&
            method != ParameterEstimationMethod::MaximumLikelihood)
            return kNaN;
        if (!parameters_valid_) throw std::out_of_range("LogPearsonTypeIII: invalid parameters");
        PearsonTypeIII standardized(0.0, 1.0, gamma_);
        double variance = standardized.quantile_variance(probability, sample_size, method);
        double log_quantile =
            PearsonTypeIII(mu_, sigma_, gamma_).inverse_cdf(probability) * log_base_;
        return std::exp(2.0 * (log_quantile + log_log_base_ + std::log(sigma_)) +
                        std::log(variance));
    }

    std::vector<double> quantile_gradient(double probability) const override {
        distribution_numerics::validate_probability(probability);
        if (!parameters_valid_) throw std::out_of_range("LogPearsonTypeIII: invalid parameters");
        std::vector<double> gradient =
            PearsonTypeIII(mu_, sigma_, gamma_).quantile_gradient(probability);
        double quantile = std::exp((mu_ + sigma_ * gradient[1]) * log_base_);
        double factor = quantile * log_base_;
        for (double& g : gradient) g *= factor;
        return gradient;
    }

    std::vector<double> quantile_gradient_for_moments(double probability) const {
        return quantile_gradient(probability);
    }

    math::linalg::Matrix2D quantile_jacobian(const std::vector<double>& probabilities,
                                             double& determinant) const override {
        return distribution_numerics::quantile_jacobian(*this, number_of_parameters(),
                                                        probabilities, determinant);
    }

   private:
    static constexpr double kSmallScaleLimit = 0.15;

    void update_log_base_cache() {
        log_base_ = std::log(base_);
        log_log_base_ = std::log(log_base_);
        boundary_ = std::exp(xi() * log_base_);
    }

    distribution_numerics::Constraints legacy_parameter_constraints(
        const std::vector<double>& sample) const {
        std::vector<double> transformed(sample.size());
        for (std::size_t i = 0; i < sample.size(); ++i)
            transformed[i] = std::log(sample[i] > 0.0 ? sample[i] : 0.01) / log_base_;
        auto mom = data::product_moments(transformed);
        std::vector<double> initials = {mom[0], mom[1], mom[2]};
        std::vector<double> lowers(3);
        std::vector<double> uppers(3);
        double K = k_factor();
        double real_mu = std::exp(initials[0] / K);
        if (initials[0] == 0.0) initials[0] = kDoubleMachineEpsilon;
        lowers[0] = std::floor(
            std::log(std::pow(10.0, std::floor(std::log10(real_mu)) - 1.0)) / log_base_);
        uppers[0] = std::ceil(
            std::log(std::pow(10.0, std::ceil(std::log10(real_mu)) + 1.0)) / log_base_);
        double real_sigma = std::exp(initials[1] / K);
        lowers[1] = kDoubleMachineEpsilon;
        uppers[1] = std::ceil(
            std::log(std::pow(10.0, std::ceil(std::log10(real_sigma) + 1.0))) / log_base_);
        if (std::isnan(uppers[1])) uppers[1] = 4.0;
        lowers[2] = -6.0;
        uppers[2] = 6.0;
        if (initials[2] <= lowers[2] || initials[2] >= uppers[2]) {
            initials[2] = 0.01;
        }
        return {initials, lowers, uppers};
    }

    double log_moment_shape(int order) const {
        const double scale = order * sigma_ * log_base_;
        const double argument = gamma_ * scale / 2.0;
        if (!(argument < 1.0)) return kInf;
        if (std::fabs(argument) < 0.01) {
            double sum = 0.5;
            double term = 1.0;
            for (int k = 1; k <= 12; ++k) {
                term *= argument;
                sum += term / (k + 2.0);
            }
            return scale * scale * sum;
        }
        return alpha() * -corehydro::numerics::log1p_minus_x(-argument);
    }

    void small_scale_standardized_moments(double& skewness_out, double& kurtosis_out) const {
        double scale = sigma_ * log_base_;
        double u = gamma_ * scale / 2.0;
        double scale2 = scale * scale;
        double d2 = 0.0, d3 = 0.0, d4 = 0.0, delta3 = 0.0, delta4 = 0.0;
        if (4.0 * std::fabs(u) < 0.5) {
            double sum2 = 0.0, sum3 = 0.0, sum4 = 0.0, diff3 = 0.0, diff4 = 0.0;
            double power = 1.0, two = 4.0, three = 9.0, four = 16.0;
            for (int k = 2; k < 200; ++k) {
                double t2 = (two - 2.0) / k * power;
                double t3 = (three - 3.0) / k * power;
                double t4 = (four - 4.0) / k * power;
                double s3 = (three - 3.0 * two + 3.0) / k * power;
                double s4 = (four - 4.0 * three + 6.0 * two - 4.0) / k * power;
                sum2 += t2;
                sum3 += t3;
                sum4 += t4;
                diff3 += s3;
                diff4 += s4;
                if (k >= 4 && std::fabs(t4) <= 1E-17 * std::fabs(sum4) &&
                    std::fabs(s3) <= 1E-17 * std::fabs(diff3) &&
                    std::fabs(s4) <= 1E-17 * std::fabs(diff4))
                    break;
                power *= u;
                two *= 2.0;
                three *= 3.0;
                four *= 4.0;
            }
            d2 = scale2 * sum2;
            d3 = scale2 * sum3;
            d4 = scale2 * sum4;
            delta3 = scale2 * diff3;
            delta4 = scale2 * diff4;
        } else {
            double k1 = log_moment_shape(1), k2 = log_moment_shape(2);
            double k3 = log_moment_shape(3), k4 = log_moment_shape(4);
            d2 = k2 - 2.0 * k1;
            d3 = k3 - 3.0 * k1;
            d4 = k4 - 4.0 * k1;
            delta3 = k3 - 3.0 * k2 + 3.0 * k1;
            delta4 = k4 - 4.0 * k3 + 6.0 * k2 - 4.0 * k1;
        }
        double variance = corehydro::numerics::expm1(d2);
        double f2 = corehydro::numerics::expm1_minus_x(d2);
        double f3 = corehydro::numerics::expm1_minus_x(d3);
        skewness_out = (f3 - 3.0 * f2 + delta3) / std::pow(variance, 1.5);
        kurtosis_out =
            (corehydro::numerics::expm1_minus_x(d4) - 4.0 * f3 + 6.0 * f2 + delta4) /
            (variance * variance);
    }

    std::vector<double> transform_log(const std::vector<double>& sample) const {
        distribution_numerics::validate_sample(sample, 4, true);
        std::vector<double> result;
        result.reserve(sample.size());
        for (double v : sample) result.push_back(std::log(v) / log_base_);
        return result;
    }

    static bool validate(double mu, double sigma, double gamma) {
        if (std::isnan(mu) || std::isinf(mu)) return false;
        if (std::isnan(sigma) || std::isinf(sigma) || sigma <= 0.0) return false;
        if (std::isnan(gamma) || std::isinf(gamma)) return false;
        if (gamma > 6.0 || gamma < -6.0) return false;
        return true;
    }

    double mu_ = 3.0;
    double sigma_ = 0.5;
    double gamma_ = 0.0;
    double base_ = 10.0;
    double log_base_ = std::log(10.0);
    double log_log_base_ = std::log(std::log(10.0));
    double boundary_ = kNaN;
};

}  // namespace corehydro::numerics::distributions
