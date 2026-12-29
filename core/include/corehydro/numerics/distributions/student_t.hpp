// ported from: Numerics/Distributions/Univariate/StudentT.cs @ f97fb00
//
// The Student's t distribution with parameters mu (location), sigma (scale), and nu (degrees of
// freedom >= 1).
// v2.3.0 sync (@ f97fb00):
// - Removes nu >= 1e8 Normal snap in cdf (kept in pdf/log_pdf); adds cancellation-free w,
//   0.5 - 0.5 * beta::incomplete(0.5, nu/2, ...) for z^2 < 0.5, asymptotic_two_sided_tail via
//   beta::asymptotic_incomplete for nu >= 30 & x >= 0.7, and standard_log_lower_tail for extreme
//   tails; adds ccdf/log_cdf/log_ccdf/log_pdf overrides.
// - inverse_cdf rejects NaN, uses Normal quantile for nu >= 1e16 in center, Cauchy asymptotic for
//   nu == 1 far tail, and Brent on standard_log_cdf (tail_quantile) for nu >= 30 tails or
//   subnormal 2 * min(p, 1 - p).
// - Implements IEstimation (MLE), IMaximumLikelihoodEstimation, IBootstrappable, and base vector
//   overloads.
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
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"
#include "corehydro/numerics/math/special/beta.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

namespace sf_st = corehydro::numerics::math::special;

class StudentT : public UnivariateDistributionBase,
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

    // Constructs a standard Student's t distribution with 10 degrees of freedom (mu=0, sigma=1).
    StudentT() { set_parameters(0.0, 1.0, 10.0); }

    // Constructs a standard Student's t with given degrees of freedom (mu=0, sigma=1).
    explicit StudentT(double degrees_of_freedom) { set_parameters(0.0, 1.0, degrees_of_freedom); }

    // Constructs a Student's t distribution with given location, scale, and degrees of freedom.
    StudentT(double mu, double sigma, double degrees_of_freedom) {
        set_parameters(mu, sigma, degrees_of_freedom);
    }

    double mu() const { return mu_; }
    double sigma() const { return sigma_; }
    double degrees_of_freedom() const { return nu_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::StudentT;
    }
    int number_of_parameters() const override { return 3; }
    std::vector<double> get_parameters() const override { return {mu_, sigma_, nu_}; }

    void set_parameters(double mu, double sigma, double v) {
        mu_ = mu;
        sigma_ = sigma;
        nu_ = v;
        update_density_constants();
        parameters_valid_ = validate(mu, sigma, v);
    }
    void set_parameters(const std::vector<double>& p) override {
        require_parameter_count(p);
        set_parameters(p[0], p[1], p[2]);
    }

    // --- Moments / support ---
    double mean() const override {
        if (nu_ > 1.0) return mu_;
        return kNaN;
    }
    double median() const override { return mu_; }
    double mode() const override { return mu_; }

    double standard_deviation() const override {
        if (nu_ > 2.0) return std::sqrt(sigma_ * sigma_ * nu_ / (nu_ - 2.0));
        if (nu_ > 1.0) return kInf;
        return kNaN;
    }

    double skewness() const override {
        if (nu_ > 3.0) return 0.0;
        return kNaN;
    }

    double kurtosis() const override {
        if (nu_ > 4.0) return 3.0 + 6.0 / (nu_ - 4.0);
        if (nu_ > 2.0) return kInf;
        return kNaN;
    }

    double minimum() const override { return -kInf; }
    double maximum() const override { return kInf; }

    // --- Estimation ---
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        distribution_numerics::validate_sample(sample, 4);
        if (method == ParameterEstimationMethod::MaximumLikelihood) {
            set_parameters(mle(sample));
        } else {
            throw std::logic_error("StudentT: only MaximumLikelihood estimation is implemented");
        }
    }

    std::unique_ptr<UnivariateDistributionBase> bootstrap(ParameterEstimationMethod method,
                                                          int sample_size,
                                                          int seed = -1) const override {
        auto new_distribution = std::make_unique<StudentT>(mu_, sigma_, nu_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

    void get_parameter_constraints(const std::vector<double>& sample,
                                   std::vector<double>& initials, std::vector<double>& lowers,
                                   std::vector<double>& uppers) const override {
        distribution_numerics::validate_sample(sample, 4);
        auto moments = data::product_moments(sample);
        double location = data::percentile(sample, 0.5);
        double std_dev = moments[1];
        if (!(std_dev > 0.0) || std::isinf(std_dev) || !is_finite(location))
            throw std::invalid_argument(
                "Sample moments must be finite with positive dispersion.");
        double v = moments[3] > 0.0 ? clamp(4.0 + 6.0 / moments[3], 2.5, 100.0) : 30.0;
        double scale = std_dev * std::sqrt((v - 2.0) / v);
        double location_bound =
            std::pow(10.0, std::ceil(std::log10(std::max(std::fabs(location), std_dev)) + 1.0));
        double scale_bound = std::pow(10.0, std::ceil(std::log10(std_dev) + 1.0));
        initials = {location, scale, v};
        lowers = {-location_bound, std::min(kDoubleMachineEpsilon, scale / 10.0), 1.0};
        uppers = {location_bound, scale_bound, 1000.0};
    }

    std::vector<double> mle(const std::vector<double>& sample) const {
        std::vector<double> initials, lowers, uppers;
        get_parameter_constraints(sample, initials, lowers, uppers);
        auto log_lh = [&sample](const std::vector<double>& x) {
            StudentT t;
            t.set_parameters(x);
            return t.log_likelihood(sample);
        };
        math::optimization::NelderMead solver(log_lh, 3, initials, lowers, uppers);
        solver.maximize();
        return solver.best_parameters();
    }

    // --- Distribution functions ---
    double pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("StudentT: invalid parameters");
        double inverse_sigma = 1.0 / sigma_;
        double z = (x - mu_) * inverse_sigma;
        if (nu_ >= 100000000.0) {
            return Normal::standard_pdf(z) * inverse_sigma;
        }
        return density_constant_ * std::pow(1.0 + z * z / nu_, -0.5 * (nu_ + 1.0)) * inverse_sigma /
               sqrt_nu_pi_;
    }

    double log_pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("StudentT: invalid parameters");
        double z = (x - mu_) / sigma_;
        if (nu_ >= 100000000.0) {
            return Normal::standard_log_pdf(z) - std::log(sigma_);
        }
        double ratio = z * z / nu_;
        double log_kernel = std::isinf(ratio)
                                ? 2.0 * std::log(std::fabs(z)) - std::log(nu_)
                                : corehydro::numerics::log1p(ratio);
        return log_density_constant_ - 0.5 * (nu_ + 1.0) * log_kernel - std::log(sigma_);
    }

    double cdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("StudentT: invalid parameters");
        double z = (x - mu_) / sigma_;
        if (std::isnan(z)) return kNaN;
        return standard_cdf(z);
    }

    double ccdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("StudentT: invalid parameters");
        double z = (x - mu_) / sigma_;
        if (std::isnan(z)) return kNaN;
        return standard_cdf(-z);
    }

    double log_cdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("StudentT: invalid parameters");
        double z = (x - mu_) / sigma_;
        if (std::isnan(z)) return kNaN;
        return standard_log_cdf(z);
    }

    double log_ccdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("StudentT: invalid parameters");
        double z = (x - mu_) / sigma_;
        if (std::isnan(z)) return kNaN;
        return standard_log_cdf(-z);
    }

    double inverse_cdf(double probability) const override {
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        if (!parameters_valid_) throw std::out_of_range("StudentT: invalid parameters");

        if (probability > 0.25 && probability < 0.75) {
            if (probability == 0.5) return mu_;
            if (nu_ >= 1E16) {
                return mu_ + sigma_ * Normal::standard_z(probability);
            }
            double z = sf_st::beta::incomplete_inverse(0.5, 0.5 * nu_,
                                                       std::fabs(1.0 - 2.0 * probability));
            double t = std::sqrt(nu_ * z / (1.0 - z));
            if (probability < 0.5) t = -t;
            return mu_ + sigma_ * t;
        } else if (nu_ == 1.0 && std::min(probability, 1.0 - probability) < 1E-150) {
            double t = 1.0 / kPi / std::min(probability, 1.0 - probability);
            return mu_ + sigma_ * (probability < 0.5 ? -t : t);
        } else if (nu_ >= kLargeDegreesOfFreedom ||
                   std::min(probability, 1.0 - probability) < kSubnormalTail) {
            return mu_ + sigma_ * tail_quantile(probability);
        } else {
            int rflg = -1;
            double p = probability;
            if (p >= 0.5) {
                p = 1.0 - p;
                rflg = 1;
            }
            double z = sf_st::beta::incomplete_inverse(0.5 * nu_, 0.5, 2.0 * p);
            double t = std::sqrt(nu_) * std::sqrt(1.0 - z) / std::sqrt(z);
            return mu_ + sigma_ * static_cast<double>(rflg) * t;
        }
    }

    // --- Parameter display names (X1; C# StudentT.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Location (\xC2\xB5)", "Scale (\xCF\x83)", "Degrees of Freedom (\xCE\xBD)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"\xC2\xB5", "\xCF\x83", "\xCE\xBD"};
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<StudentT>(mu_, sigma_, nu_);
    }

    // Preserved static helper for existing C++ callers.
    static double standard_z_cdf(double z) { return Normal::standard_cdf(z); }

   private:
    static constexpr double kLargeDegreesOfFreedom = 2.0 * sf_st::beta::kAsymptoticMinimumShape;
    static constexpr double kSubnormalTail = 1.1125369292536007E-308;

    void update_density_constants() {
        double log_gamma_ratio =
            sf_st::log_gamma(0.5) - sf_st::beta::log_function(nu_ / 2.0, 0.5);
        density_constant_ = std::exp(log_gamma_ratio);
        sqrt_nu_pi_ = std::sqrt(nu_ * kPi);
        log_density_constant_ = log_gamma_ratio - std::log(sqrt_nu_pi_);
    }

    double standard_cdf(double z) const {
        if (z == 0.0) return 0.5;
        if (z > 0.0) return 1.0 - standard_cdf(-z);
        if (std::isinf(z) && z < 0.0) return 0.0;
        double v = nu_;
        double tail = asymptotic_two_sided_tail(-z, false);
        if (!std::isnan(tail)) return 0.5 * tail;
        double s = -z / std::sqrt(v);
        if (z * z < 0.5)
            return 0.5 - 0.5 * sf_st::beta::incomplete(0.5, v / 2.0, s * s / (1.0 + s * s));
        if (s > 1E150) return std::exp(standard_log_lower_tail(z));
        double q = std::sqrt(1.0 + s * s);
        return sf_st::beta::incomplete(v / 2.0, v / 2.0, 1.0 / (2.0 * q * (s + q)));
    }

    double asymptotic_two_sided_tail(double s, bool logarithm) const {
        double v = nu_;
        double a = 0.5 * v;
        double s2 = s * s;
        if (a < sf_st::beta::kAsymptoticMinimumShape || !(s2 < kInf)) return kNaN;
        double s2_low = sf_st::beta::product_error(s, s, s2);
        double u = s2 / v;
        double u_low = (s2 - u * v - sf_st::beta::product_error(u, v, u * v) + s2_low) / v;
        double log_x = -corehydro::numerics::log1p(u);
        if (log_x < sf_st::beta::kAsymptoticMinimumLogVariable) return kNaN;
        return sf_st::beta::asymptotic_incomplete(a, 0.5, log_x, -u_low / (1.0 + u), logarithm);
    }

    double standard_log_cdf(double z) const {
        if (z > 0.0) return corehydro::numerics::log1p(-standard_cdf(-z));
        double probability = standard_cdf(z);
        if (probability >= 1E-290) return std::log(probability);
        if (std::isinf(z) && z < 0.0) return -kInf;
        return standard_log_lower_tail(z);
    }

    double standard_log_lower_tail(double z) const {
        double log_tail = asymptotic_two_sided_tail(-z, true);
        if (!std::isnan(log_tail)) return log_tail - kLog2;
        double a = nu_ / 2.0;
        constexpr double b = 0.5;
        double log_r = 0.5 * std::log(nu_) - std::log(-z);
        double r2 = std::exp(2.0 * log_r);
        double log_one_minus_y = -corehydro::numerics::log1p(r2);
        double log_y = 2.0 * log_r + log_one_minus_y;
        double y = std::exp(log_y);
        double fraction = y * (a + b - 2.0) - (a - 1.0) < 0.0
                              ? sf_st::beta::incbcf(a, b, y)
                              : sf_st::beta::incbd(a, b, y) / std::exp(log_one_minus_y);
        return a * log_y + b * log_one_minus_y + sf_st::log_gamma(a + b) - sf_st::log_gamma(a) -
               sf_st::log_gamma(b) + std::log(fraction / a) - std::log(2.0);
    }

    double tail_quantile(double probability) const {
        if (probability == 0.5) return 0.0;
        double q = probability < 0.5 ? probability : 1.0 - probability;
        double target = std::log(q);
        double upper = Normal::standard_z(q);
        while (standard_log_cdf(upper) < target) upper *= 0.5;
        double lower = 2.0 * upper - 1.0;
        while (standard_log_cdf(lower) > target) lower *= 2.0;
        double t = math::rootfinding::solve(
            [this, target](double x) { return standard_log_cdf(x) - target; }, lower, upper,
            1E-15 * std::fabs(upper), 200, false);
        return probability < 0.5 ? t : -t;
    }

    static bool validate(double mu, double sigma, double v) {
        if (std::isnan(mu) || std::isinf(mu)) return false;
        if (std::isnan(sigma) || std::isinf(sigma) || sigma <= 0.0) return false;
        if (std::isnan(v) || std::isinf(v) || v < 1.0) return false;
        return true;
    }

    double mu_ = 0.0;
    double sigma_ = 1.0;
    double nu_ = 10.0;
    double density_constant_ = 0.0;
    double sqrt_nu_pi_ = 0.0;
    double log_density_constant_ = 0.0;
};

}  // namespace corehydro::numerics::distributions
