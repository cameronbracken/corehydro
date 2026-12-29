// ported from: Numerics/Distributions/Univariate/Poisson.cs @ f97fb00
//
// Poisson distribution with rate lambda. Discrete; support {0, 1, 2, ...}.
// v2.3.0 sync (@ f97fb00):
// - Implements IEstimation, IMaximumLikelihoodEstimation, IBootstrappable (closed-form MoM/MLE
//   lambda = mean(sample), accepting nonnegative integer counts with at least one positive).
// - Log-space log_pdf / pdf returning -inf / 0 away from integers, using gamma_log_density for
//   k > int_max or rate >= 1e5.
// - CDF uses gamma_log_survival for rate >= 1e5; adds direct CCDF / LogCCDF via gamma_log_cdf.
// - InverseCDF uses Cornish-Fisher started search for rate < 1e5 and bracket+bisection
//   large_rate_quantile for rate >= 1e5 (handling rates beyond int range).
// - Adds static array overloads log_pdf(rates, k), cdf(rates, k), inverse_cdf(rates, probs).
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/gamma_distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/i_bootstrappable.hpp"
#include "corehydro/numerics/distributions/base/i_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/math/special/factorial.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

namespace sf_po = corehydro::numerics::math::special;

class Poisson : public UnivariateDistributionBase,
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

    // Constructs a Poisson distribution with lambda = 1.
    Poisson() { set_parameters({1.0}); }

    // Constructs a Poisson distribution with a given rate lambda.
    explicit Poisson(double rate) { set_parameters({rate}); }

    double lambda() const { return lambda_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::Poisson;
    }
    int number_of_parameters() const override { return 1; }
    std::vector<double> get_parameters() const override { return {lambda_}; }

    void set_parameters(const std::vector<double>& p) override {
        require_parameter_count(p);
        lambda_ = p[0];
        parameters_valid_ = validate(lambda_);
    }

    // --- Moments / support ---
    double mean() const override { return lambda_; }
    double median() const override { return inverse_cdf(0.5); }
    double mode() const override { return std::floor(lambda_); }
    double standard_deviation() const override { return std::sqrt(lambda_); }
    double skewness() const override { return 1.0 / std::sqrt(lambda_); }
    double kurtosis() const override { return 3.0 + 1.0 / lambda_; }
    double minimum() const override { return 0.0; }
    double maximum() const override { return kInf; }

    // --- Estimation ---
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        validate_sample(sample);
        if (method == ParameterEstimationMethod::MethodOfMoments) {
            set_parameters(parameters_from_moments({data::mean(sample)}));
        } else if (method == ParameterEstimationMethod::MaximumLikelihood) {
            set_parameters(mle(sample));
        } else {
            throw std::logic_error("Poisson: unsupported estimation method.");
        }
    }

    std::unique_ptr<UnivariateDistributionBase> bootstrap(ParameterEstimationMethod method,
                                                          int sample_size,
                                                          int seed = -1) const override {
        auto new_distribution = std::make_unique<Poisson>(lambda_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

    std::vector<double> parameters_from_moments(const std::vector<double>& moments) const {
        if (moments.empty())
            throw std::out_of_range("Poisson: moments must contain at least the mean.");
        return {moments[0]};
    }

    std::vector<double> moments_from_parameters(const std::vector<double>& parameters) const {
        require_parameter_count(parameters);
        if (!validate(parameters[0]))
            throw std::out_of_range("Poisson: invalid parameters.");
        Poisson dist(parameters[0]);
        return {dist.mean(), dist.standard_deviation(), dist.skewness(), dist.kurtosis()};
    }

    void get_parameter_constraints(const std::vector<double>& sample, std::vector<double>& initials,
                                   std::vector<double>& lowers,
                                   std::vector<double>& uppers) const override {
        initials = mle(sample);
        lowers.resize(1);
        uppers.resize(1);
        distribution_numerics::positive_parameter_bounds(initials[0], lowers[0], uppers[0]);
    }

    std::vector<double> mle(const std::vector<double>& sample) const {
        validate_sample(sample);
        return {data::mean(sample)};
    }

    // --- Distribution functions ---
    double pdf(double k) const override { return std::exp(log_pdf(k)); }

    double log_pdf(double k) const override {
        if (!parameters_valid_) throw std::invalid_argument("Poisson: invalid parameters");
        return log_mass(lambda_, k);
    }

    double cdf(double k) const override {
        if (!parameters_valid_) throw std::invalid_argument("Poisson: invalid parameters");
        return distribution(lambda_, k);
    }

    double ccdf(double k) const override { return std::exp(log_ccdf(k)); }

    double log_ccdf(double k) const override {
        if (!parameters_valid_) throw std::invalid_argument("Poisson: invalid parameters");
        if (std::isnan(k)) return kNaN;
        k = std::floor(k);
        if (k < minimum()) return 0.0;
        if (k >= maximum()) return -kInf;
        return distribution_numerics::gamma_log_cdf(k + 1.0, lambda_);
    }

    double inverse_cdf(double probability) const override {
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        if (!parameters_valid_) throw std::invalid_argument("Poisson: invalid parameters");
        return started_quantile(lambda_, probability);
    }

    // --- Static array overloads (mirrors Poisson.LogPDF / CDF / InverseCDF @ f97fb00) ---
    static std::vector<double> log_pdf(const std::vector<double>& rates,
                                       const std::vector<double>& k) {
        validate_element_rates(rates, k);
        std::vector<double> result(rates.size());
        for (std::size_t i = 0; i < rates.size(); ++i) result[i] = log_mass(rates[i], k[i]);
        return result;
    }

    static std::vector<double> cdf(const std::vector<double>& rates,
                                   const std::vector<double>& k) {
        validate_element_rates(rates, k);
        std::vector<double> result(rates.size());
        for (std::size_t i = 0; i < rates.size(); ++i) result[i] = distribution(rates[i], k[i]);
        return result;
    }

    static std::vector<double> inverse_cdf(const std::vector<double>& rates,
                                           const std::vector<double>& probabilities) {
        validate_element_rates(rates, probabilities);
        for (double p : probabilities) {
            if (!(p >= 0.0 && p <= 1.0))
                throw std::out_of_range("Probability must be between 0 and 1.");
        }
        std::vector<double> result(rates.size());
        for (std::size_t i = 0; i < rates.size(); ++i)
            result[i] = started_quantile(rates[i], probabilities[i]);
        return result;
    }

    // --- Parameter display names (X1; C# Poisson.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Rate (\xCE\xBB)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"\xCE\xBB"};
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<Poisson>(lambda_);
    }

   private:
    static constexpr double kMinimumStartedProbability = 1e-300;
    static constexpr double kMaximumStartedProbability = 1.0 - 1e-10;
    static constexpr double kLargeRate = 1e5;

    static void validate_sample(const std::vector<double>& sample) {
        if (sample.empty())
            throw distribution_numerics::SampleValidationError(
                "Insufficient observations to initialize the distribution.");
        bool positive = false;
        for (double v : sample) {
            if (!is_finite(v) || v < 0.0 || v != std::floor(v))
                throw distribution_numerics::SampleValidationError(
                    "Observations must be nonnegative integer counts.");
            positive = positive || (v > 0.0);
        }
        if (!positive)
            throw distribution_numerics::SampleValidationError(
                "At least one count must be positive.");
    }

    static void validate_element_rates(const std::vector<double>& rates,
                                       const std::vector<double>& values) {
        if (rates.size() != values.size())
            throw std::invalid_argument("The rates and values must have the same length.");
        for (double r : rates) {
            if (!is_finite(r) || r <= 0.0)
                throw std::out_of_range("The rate (lambda) must be positive.");
        }
    }

    static double log_mass(double rate, double k) {
        if (std::isnan(k)) return kNaN;
        if (k < 0.0 || (std::isinf(k) && k > 0.0)) return -kInf;
        if (k != std::floor(k)) return -kInf;
        if (k > static_cast<double>(std::numeric_limits<int>::max()) || rate >= kLargeRate)
            return distribution_numerics::gamma_log_density(k + 1.0, rate);
        return -rate + k * std::log(rate) -
               sf_po::factorial::log_factorial(static_cast<int>(k));
    }

    static double distribution(double rate, double k) {
        if (std::isnan(k)) return kNaN;
        k = std::floor(k);
        if (k < 0.0) return 0.0;
        if (std::isinf(k) && k > 0.0) return 1.0;
        if (rate >= kLargeRate)
            return std::exp(distribution_numerics::gamma_log_survival(k + 1.0, rate));
        return sf_po::upper_incomplete(k + 1.0, rate);
    }

    static double large_rate_quantile(double rate, double probability) {
        const double start = std::floor(rate);
        double step = std::ceil(std::sqrt(rate));
        double lower = 0.0;
        double upper = 0.0;
        if (distribution(rate, start) >= probability) {
            upper = start;
            lower = upper - step;
            while (lower >= 0.0 && distribution(rate, lower) >= probability) {
                upper = lower;
                step *= 2.0;
                lower = upper - step;
            }
            if (lower < 0.0) lower = -1.0;
        } else {
            lower = start;
            upper = lower + step;
            while (distribution(rate, upper) < probability) {
                lower = upper;
                step *= 2.0;
                upper = lower + step;
            }
        }
        while (upper - lower > 1.0) {
            const double middle = std::floor(lower + (upper - lower) / 2.0);
            if (middle <= lower || middle >= upper) break;
            if (distribution(rate, middle) >= probability)
                upper = middle;
            else
                lower = middle;
        }
        return upper;
    }

    static double quantile(double rate, double probability) {
        if (probability == 0.0) return 0.0;
        if (probability == 1.0) return kInf;
        if (rate >= kLargeRate) return large_rate_quantile(rate, probability);

        int k = static_cast<int>(std::max(0.0, std::floor(rate)));
        while (k > 0 && distribution(rate, static_cast<double>(k - 1)) >= probability) --k;
        while (distribution(rate, static_cast<double>(k)) < probability) ++k;
        return static_cast<double>(k);
    }

    static double started_quantile(double rate, double probability) {
        if (rate >= kLargeRate ||
            !(probability >= kMinimumStartedProbability &&
              probability <= kMaximumStartedProbability))
            return quantile(rate, probability);
        const double z = Normal::standard_z(probability);
        const double start = std::floor(rate + std::sqrt(rate) * z + (z * z - 1.0) / 6.0 + 0.5);
        int k = start > 0.0 ? static_cast<int>(start) : 0;
        if (distribution(rate, static_cast<double>(k)) >= probability) {
            while (k > 0 && distribution(rate, static_cast<double>(k - 1)) >= probability) --k;
            return static_cast<double>(k);
        }
        do {
            ++k;
        } while (distribution(rate, static_cast<double>(k)) < probability);
        return static_cast<double>(k);
    }

    static bool validate(double lam) {
        if (std::isnan(lam) || std::isinf(lam) || lam <= 0.0) return false;
        return true;
    }

    double lambda_ = 1.0;
};

}  // namespace corehydro::numerics::distributions
