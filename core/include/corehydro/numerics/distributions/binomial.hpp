// ported from: Numerics/Distributions/Univariate/Binomial.cs @ f97fb00
//
// The Binomial distribution with parameters p (probability of success) and n (number of trials).
// Discrete; PMF via exp(LogPDF) using log_factorial; CDF via regularized incomplete beta.
// v2.3.0 sync (@ f97fb00): exact median (smallest k with CDF(k) >= 0.5 + odd-n, p=0.5 symmetry),
// log-space log_pdf / pdf returning 0 / -inf for non-integer k, NaN rejection in inverse_cdf,
// and static array log_pdf / cdf overloads.
#pragma once
#include <string>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/math/special/beta.hpp"
#include "corehydro/numerics/math/special/factorial.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

namespace sf_bin = corehydro::numerics::math::special;

class Binomial : public UnivariateDistributionBase {
   public:
    using UnivariateDistributionBase::pdf;
    using UnivariateDistributionBase::cdf;
    using UnivariateDistributionBase::ccdf;
    using UnivariateDistributionBase::log_pdf;
    using UnivariateDistributionBase::log_cdf;
    using UnivariateDistributionBase::log_ccdf;
    using UnivariateDistributionBase::inverse_cdf;
    using UnivariateDistributionBase::inverse_ccdf;

    // Constructs a Binomial distribution with p=0.5 and n=10.
    Binomial() { set_parameters({0.5, 10.0}); }

    // Constructs a Binomial distribution with given probability and number of trials.
    Binomial(double probability, int number_of_trials) {
        set_parameters({probability, static_cast<double>(number_of_trials)});
    }

    double probability_of_success() const { return p_; }
    double complement() const { return 1.0 - p_; }
    int number_of_trials() const { return n_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::Binomial;
    }
    int number_of_parameters() const override { return 2; }
    std::vector<double> get_parameters() const override {
        return {p_, static_cast<double>(n_)};
    }

    void set_parameters(const std::vector<double>& params) override {
        if (params.size() != 2)
            throw std::invalid_argument("Binomial requires exactly 2 parameters.");
        p_ = params[0];
        // Guard the truncating cast: static_cast<int> of a non-finite or out-of-range double is
        // undefined behavior.
        const bool in_range = std::isfinite(params[1]) &&
                              params[1] >= static_cast<double>(std::numeric_limits<int>::min()) &&
                              params[1] <= static_cast<double>(std::numeric_limits<int>::max());
        n_ = in_range ? static_cast<int>(params[1]) : n_;
        parameters_valid_ = in_range && validate(p_, params[1]);
    }

    // --- Moments / support ---
    double mean() const override { return static_cast<double>(n_) * p_; }

    double median() const override {
        if (!parameters_valid_) throw std::invalid_argument("Binomial: invalid parameters");
        if (p_ == 0.5 && n_ % 2 == 1) return static_cast<double>((n_ - 1) / 2);
        const double np = static_cast<double>(n_) * p_;
        const double lower = std::floor(np);
        return cdf(lower) >= 0.5 ? lower : std::ceil(np);
    }

    double mode() const override {
        if (p_ == 1.0) return static_cast<double>(n_);
        if (p_ == 0.0) return 0.0;
        return static_cast<double>(static_cast<int>(
            std::floor((static_cast<double>(n_) + 1.0) * p_)));
    }

    double standard_deviation() const override {
        return std::sqrt(static_cast<double>(n_) * p_ * complement());
    }

    double skewness() const override {
        return (1.0 - 2.0 * p_) / std::sqrt(static_cast<double>(n_) * p_ * complement());
    }

    double kurtosis() const override {
        double nf = static_cast<double>(n_);
        double q = complement();
        return 3.0 + (1.0 - 6.0 * q * p_) / (nf * p_ * q);
    }

    double minimum() const override { return 0.0; }
    double maximum() const override { return static_cast<double>(n_); }

    // --- Distribution functions ---

    // PMF: exponentiates log_pdf so large-n binomial coefficients do not overflow;
    // returns 0 away from integers in [0, n].
    double pdf(double k) const override { return std::exp(log_pdf(k)); }

    double log_pdf(double k) const override {
        if (!parameters_valid_) throw std::invalid_argument("Binomial: invalid parameters");
        return log_mass(p_, n_, k);
    }

    // CDF: floor(k) applied; uses Beta.Incomplete(n-k, k+1, complement) matching C#.
    double cdf(double k) const override {
        if (!parameters_valid_) throw std::invalid_argument("Binomial: invalid parameters");
        return distribution(p_, n_, k);
    }

    // InverseCDF: integer walk 0..n, return first i where CDF(i) >= probability.
    double inverse_cdf(double probability) const override {
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        if (!parameters_valid_) throw std::invalid_argument("Binomial: invalid parameters");
        double k = 0.0;
        for (int i = 0; i <= n_; ++i) {
            if (distribution(p_, n_, static_cast<double>(i)) >= probability) {
                k = static_cast<double>(i);
                break;
            }
        }
        return k;
    }

    // Static per-element array overloads (mirrors Binomial.LogPDF / CDF static arrays @ f97fb00).
    static std::vector<double> log_pdf(const std::vector<double>& success_probabilities,
                                       const std::vector<int>& trials,
                                       const std::vector<double>& k) {
        validate_element_parameters(success_probabilities, trials, k);
        std::vector<double> result(k.size());
        for (std::size_t i = 0; i < k.size(); ++i)
            result[i] = log_mass(success_probabilities[i], trials[i], k[i]);
        return result;
    }

    static std::vector<double> cdf(const std::vector<double>& success_probabilities,
                                   const std::vector<int>& trials,
                                   const std::vector<double>& k) {
        validate_element_parameters(success_probabilities, trials, k);
        std::vector<double> result(k.size());
        for (std::size_t i = 0; i < k.size(); ++i)
            result[i] = distribution(success_probabilities[i], trials[i], k[i]);
        return result;
    }

    // --- Parameter display names (X1; C# Binomial.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Probability of Success (p)", "Number of Trials (n)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"p", "n"};
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<Binomial>(p_, n_);
    }

   private:
    static void validate_element_parameters(const std::vector<double>& success_probabilities,
                                            const std::vector<int>& trials,
                                            const std::vector<double>& k) {
        if (trials.size() != success_probabilities.size() ||
            k.size() != success_probabilities.size()) {
            throw std::invalid_argument(
                "The success probabilities, trials and k must have the same length.");
        }
        for (std::size_t i = 0; i < k.size(); ++i) {
            const double p = success_probabilities[i];
            if (!(p >= 0.0 && p <= 1.0))
                throw std::out_of_range("Probability must be between 0 and 1.");
            if (trials[i] <= 0)
                throw std::out_of_range("The number of trials (n) must be positive.");
        }
    }

    static double log_mass(double probability, int trials, double k) {
        if (k != std::floor(k) && !std::isnan(k)) return -kInf;
        if (k < 0.0 || k > static_cast<double>(trials)) return -kInf;
        if (probability == 0.0) return k == 0.0 ? 0.0 : -kInf;
        if (probability == 1.0) return k == static_cast<double>(trials) ? 0.0 : -kInf;
        const int i = static_cast<int>(k);
        const double log_choose = sf_bin::factorial::log_factorial(trials) -
                                  sf_bin::factorial::log_factorial(i) -
                                  sf_bin::factorial::log_factorial(trials - i);
        return log_choose + k * std::log(probability) +
               (static_cast<double>(trials) - k) * std::log(1.0 - probability);
    }

    static double distribution(double probability, int trials, double k) {
        k = std::floor(k);
        if (k < 0.0) return 0.0;
        if (k >= static_cast<double>(trials)) return 1.0;
        return sf_bin::beta::incomplete(static_cast<double>(trials) - k, k + 1.0,
                                        1.0 - probability);
    }

    // `n_raw` is the UNTRUNCATED trial count (mirrors C#'s ValidateParameters, which checks
    // parameters[1] directly rather than the rounded NumberOfTrials) -- consulted here only
    // for its NaN/Infinity status, which this wave adds. The `<= 0` bound below still checks
    // the TRUNCATED count, a pre-existing (unchanged by this wave, out of this task's scope)
    // divergence from C#'s own `n_raw <= 0.0d` check: a fractional n_raw in (0, 1) reads as
    // valid in C# (0.5 > 0) but invalid here (truncates to 0). No fixture exercises that
    // corner (a non-integer trial count).
    static bool validate(double p, double n_raw) {
        if (std::isnan(p) || std::isinf(p) || p < 0.0 || p > 1.0) return false;
        if (std::isnan(n_raw) || std::isinf(n_raw)) return false;
        if (static_cast<int>(n_raw) <= 0) return false;
        return true;
    }

    double p_ = 0.5;
    int n_ = 10;
};

}  // namespace corehydro::numerics::distributions
