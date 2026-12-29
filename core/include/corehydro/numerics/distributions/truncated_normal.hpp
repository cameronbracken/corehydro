// ported from: Numerics/Distributions/Univariate/TruncatedNormal.cs @ f97fb00
//
// The Truncated Normal (Gaussian) distribution with parameters mu, sigma, min, max.
// v2.3.0 sync (@ f97fb00): nested-Brent MethodOfMoments estimation (moment_parameters) with
// constant-sample point mass & validate_sample(4), one-tail log-space evaluation
// (update_standardized_bounds, tail_density_ratios, tail_quantile) whenever alpha > 0 ||
// beta < 0 across moments/pdf/cdf/inverse_cdf, point-mass (min == max) handling,
// IBootstrappable, and base vector overloads.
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
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/math/optimization/brent_search.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

class TruncatedNormal : public UnivariateDistributionBase,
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

    // Default constructor: mu=0.5, sigma=0.2, min=0, max=1 (mirrors C# default).
    TruncatedNormal() { set_parameters(0.5, 0.2, 0.0, 1.0); }
    TruncatedNormal(double mean, double standard_deviation, double min_val, double max_val) {
        set_parameters(mean, standard_deviation, min_val, max_val);
    }

    double mu() const { return mu_; }
    double sigma() const { return sigma_; }
    double min_param() const { return min_; }
    double max_param() const { return max_; }

    void set_mu(double value) {
        parameters_valid_ = validate(value, sigma_, min_, max_);
        mu_ = value;
        update_standardized_bounds();
    }
    void set_sigma(double value) {
        if (value < 1E-16 && !std::signbit(value)) value = 1E-16;
        parameters_valid_ = validate(mu_, value, min_, max_);
        sigma_ = value;
        update_standardized_bounds();
    }
    void set_min(double value) {
        parameters_valid_ = validate(mu_, sigma_, value, max_);
        min_ = value;
        update_standardized_bounds();
    }
    void set_max(double value) {
        parameters_valid_ = validate(mu_, sigma_, min_, value);
        max_ = value;
        update_standardized_bounds();
    }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::TruncatedNormal;
    }
    int number_of_parameters() const override { return 4; }
    std::vector<double> get_parameters() const override { return {mu_, sigma_, min_, max_}; }

    void set_parameters(double mean, double sigma, double min_val, double max_val) {
        if (sigma < 1E-16 && !std::signbit(sigma)) sigma = 1E-16;
        mu_ = mean;
        sigma_ = sigma;
        min_ = min_val;
        max_ = max_val;
        parameters_valid_ = validate(mu_, sigma_, min_, max_);
        update_standardized_bounds();
    }
    void set_parameters(const std::vector<double>& p) override {
        require_parameter_count(p);
        set_parameters(p[0], p[1], p[2], p[3]);
    }

    // --- Moments / support ---
    double mean() const override {
        if (min_ == max_) return min_;
        if (tail_ != 0) {
            double ratio_alpha = 0.0, ratio_beta = 0.0;
            tail_density_ratios(ratio_alpha, ratio_beta);
            return mu_ + sigma_ * (ratio_alpha - ratio_beta);
        }
        if (z_ == 0.0) return mu_;
        return mu_ + sigma_ * ((Normal::standard_pdf(alpha_) - Normal::standard_pdf(beta_)) / z_);
    }

    double median() const override {
        if (min_ == max_) return min_;
        if (tail_ != 0) return tail_quantile(0.5);
        if (z_ == 0.0) return mu_;
        return mu_ + sigma_ * Normal::standard_z((cdf_alpha_ + Normal::standard_cdf(beta_)) / 2.0);
    }

    double mode() const override {
        if (mu_ < min_) return min_;
        if (mu_ >= min_ && mu_ <= max_) return mu_;
        if (mu_ > max_) return max_;
        return 0.0;
    }

    double standard_deviation() const override {
        if (min_ == max_) return 0.0;
        if (tail_ != 0) {
            double ratio_alpha = 0.0, ratio_beta = 0.0;
            tail_density_ratios(ratio_alpha, ratio_beta);
            double diff = ratio_alpha - ratio_beta;
            return std::sqrt(sigma_ * sigma_ *
                             (1.0 + (alpha_ * ratio_alpha - beta_ * ratio_beta) - diff * diff));
        }
        if (z_ == 0.0) return sigma_;
        double term1 = (alpha_ * Normal::standard_pdf(alpha_) - beta_ * Normal::standard_pdf(beta_)) / z_;
        double term2 = (Normal::standard_pdf(alpha_) - Normal::standard_pdf(beta_)) / z_;
        return std::sqrt(sigma_ * sigma_ * (1.0 + term1 - term2 * term2));
    }

    // Skewness: Sugiura & Gomi 1985 formula
    double skewness() const override {
        if (min_ == max_) return kNaN;
        double k0 = (min_ - mu_) / sigma_;
        double k1 = (max_ - mu_) / sigma_;
        double z0 = 0.0, z1 = 0.0;
        if (tail_ != 0) {
            tail_density_ratios(z0, z1);
        } else {
            if (z_ == 0.0) return 0.0;
            z0 = Normal::standard_pdf(k0) / z_;
            z1 = Normal::standard_pdf(k1) / z_;
        }
        double dz = z1 - z0;
        double v = 1.0 - (k1 * z1 - k0 * z0) - dz * dz;
        return -(1.0 / std::pow(v, 1.5)) *
               (2.0 * dz * dz * dz + (3.0 * k1 * z1 - 3.0 * k0 * z0 - 1.0) * dz +
                k1 * k1 * z1 - k0 * k0 * z0);
    }

    // Kurtosis: Sugiura & Gomi 1985 formula
    double kurtosis() const override {
        if (min_ == max_) return kNaN;
        double k0 = (min_ - mu_) / sigma_;
        double k1 = (max_ - mu_) / sigma_;
        double z0 = 0.0, z1 = 0.0;
        if (tail_ != 0) {
            tail_density_ratios(z0, z1);
        } else {
            if (z_ == 0.0) return 3.0;
            z0 = Normal::standard_pdf(k0) / z_;
            z1 = Normal::standard_pdf(k1) / z_;
        }
        double dz = z1 - z0;
        double v = 1.0 - (k1 * z1 - k0 * z0) - dz * dz;
        return (1.0 / (v * v)) *
               (-3.0 * std::pow(dz, 4.0) - 6.0 * (k1 * z1 - k0 * z0) * dz * dz -
                2.0 * dz * dz - 4.0 * (k1 * k1 * z1 - k0 * k0 * z0) * dz -
                3.0 * (k1 * z1 - k0 * z0) - (k1 * k1 * k1 * z1 - k0 * k0 * k0 * z0) + 3.0);
    }

    double minimum() const override { return min_; }
    double maximum() const override { return max_; }

    // --- Distribution functions ---
    double pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("TruncatedNormal: invalid parameters");
        if (x < minimum() || x > maximum()) return 0.0;
        if (min_ == max_) return 1.0;
        double xi = (x - mu_) / sigma_;
        if (tail_ != 0) return std::exp(Normal::standard_log_pdf(xi) - log_z_) / sigma_;
        if (z_ == 0.0) return Normal::standard_pdf(xi);
        return Normal::standard_pdf(xi) / (sigma_ * z_);
    }

    double cdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("TruncatedNormal: invalid parameters");
        if (min_ == max_) return x < min_ ? 0.0 : 1.0;
        if (x <= minimum()) return 0.0;
        if (x >= maximum()) return 1.0;
        double xi = (x - mu_) / sigma_;
        if (tail_ != 0) {
            double log_tail = clamp(distribution_numerics::normal_log_cdf(tail_ > 0 ? -xi : xi),
                                    log_tail_a_, log_tail_b_);
            double log_mass =
                tail_ > 0 ? distribution_numerics::log_difference(log_tail_b_, log_tail)
                          : distribution_numerics::log_difference(log_tail, log_tail_a_);
            return std::min(1.0, std::exp(log_mass - log_z_));
        }
        if (z_ == 0.0) return Normal::standard_cdf(xi);
        return (Normal::standard_cdf(xi) - cdf_alpha_) / z_;
    }

    double inverse_cdf(double probability) const override {
        if (probability < 0.0 || probability > 1.0)
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        if (!parameters_valid_) throw std::out_of_range("TruncatedNormal: invalid parameters");
        if (min_ == max_) return min_;
        if (tail_ != 0) return tail_quantile(probability);
        if (z_ == 0.0) return mu_ + sigma_ * Normal::standard_z(probability);
        return mu_ + sigma_ * Normal::standard_z(cdf_alpha_ + probability * z_);
    }

    // --- Parameter display names (X1; C# TruncatedNormal.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Mean (\xC2\xB5)", "Std Dev (\xCF\x83)", "Min", "Max"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"\xC2\xB5", "\xCF\x83", "Min", "Max"};
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<TruncatedNormal>(mu_, sigma_, min_, max_);
    }

    // --- Estimation ---
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        if (method == ParameterEstimationMethod::MethodOfMoments) {
            if (sample.size() >= 4 && is_finite(sample[0])) {
                bool constant = true;
                for (std::size_t i = 1; i < sample.size() && constant; ++i)
                    constant = (sample[i] == sample[0]);
                if (constant) {
                    set_parameters(sample[0], 0.0, sample[0], sample[0]);
                    return;
                }
            }
            distribution_numerics::validate_sample(sample, 4);
            auto mom = data::product_moments(sample);
            double mn = data::minimum(sample);
            double mx = data::maximum(sample);
            set_parameters(moment_parameters(mom[0], mom[1], mn, mx));
        } else {
            throw std::logic_error("TruncatedNormal only supports MethodOfMoments");
        }
    }

    std::unique_ptr<UnivariateDistributionBase> bootstrap(ParameterEstimationMethod method,
                                                          int sample_size,
                                                          int seed = -1) const override {
        auto new_distribution = std::make_unique<TruncatedNormal>(mu_, sigma_, min_, max_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

    // --- Standard Normal helpers (preserved for existing C++ callers) ---
    static double std_cdf(double x) { return Normal::standard_cdf(x); }
    static double std_pdf(double x) { return Normal::standard_pdf(x); }
    static double std_z(double p) { return Normal::standard_z(p); }

   private:
    static std::vector<double> moment_parameters(double mean_val, double standard_deviation,
                                                 double min_val, double max_val) {
        double center = min_val / 2.0 + max_val / 2.0;
        double half = max_val / 2.0 - min_val / 2.0;
        double target_mean = (mean_val - center) / half;
        double target_sd = standard_deviation / half;
        TruncatedNormal unit(target_mean, target_sd, -1.0, 1.0);
        constexpr double kMaximumSigma = 10.0;

        auto mean_residual = [&](double mu) {
            unit.set_mu(mu);
            return unit.mean() - target_mean;
        };

        auto mu_for_mean = [&](double sigma) {
            unit.set_sigma(sigma);
            double step = std::max(sigma, 1.0);
            double lower = target_mean - step;
            double upper = target_mean + step;
            for (int i = 0; i < 2000 && mean_residual(lower) > 0.0; ++i) {
                lower -= step;
                step *= 2.0;
            }
            step = std::max(sigma, 1.0);
            for (int i = 0; i < 2000 && mean_residual(upper) < 0.0; ++i) {
                upper += step;
                step *= 2.0;
            }
            return math::rootfinding::solve(
                mean_residual, lower, upper, 1E-14 * std::max(1.0, std::fabs(target_mean)), 1000,
                false);
        };

        auto sd_residual = [&](double log_sigma) {
            double sigma = std::exp(log_sigma);
            double mu = mu_for_mean(sigma);
            unit.set_parameters(mu, sigma, -1.0, 1.0);
            return unit.standard_deviation() - target_sd;
        };

        double log_lower = std::log(target_sd);
        double log_upper = log_lower;
        for (int i = 0; i < 100 && sd_residual(log_lower) > 0.0; ++i)
            log_lower -= std::log(2.0);
        double upper_residual = sd_residual(log_upper);
        double log_max_sigma = std::log(kMaximumSigma);
        while (upper_residual < 0.0 && log_upper < log_max_sigma) {
            log_upper = std::min(log_upper + std::log(4.0), log_max_sigma);
            upper_residual = sd_residual(log_upper);
        }

        double mu_unit = 0.0, sigma_unit = 0.0;
        if (upper_residual >= 0.0) {
            sigma_unit = std::exp(
                math::rootfinding::solve(sd_residual, log_lower, log_upper, 1E-14, 1000, false));
            mu_unit = mu_for_mean(sigma_unit);
        } else {
            sigma_unit = kMaximumSigma;
            double matched = mu_for_mean(sigma_unit);
            auto least_squares = [&](double mu) {
                unit.set_parameters(mu, sigma_unit, -1.0, 1.0);
                double dm = unit.mean() - target_mean;
                double ds = unit.standard_deviation() - target_sd;
                return dm * dm + ds * ds;
            };
            if (matched == 0.0) {
                mu_unit = 0.0;
            } else {
                math::optimization::BrentSearch search(least_squares, std::min(matched, 0.0),
                                                       std::max(matched, 0.0));
                search.relative_tolerance = 1E-12;
                search.compute_hessian = false;
                search.record_traces = false;
                search.minimize();
                mu_unit = search.best_parameter_set().values[0];
            }
        }
        return {center + half * mu_unit, half * sigma_unit, min_val, max_val};
    }

    void update_standardized_bounds() {
        alpha_ = (min_ - mu_) / sigma_;
        beta_ = (max_ - mu_) / sigma_;
        cdf_alpha_ = Normal::standard_cdf(alpha_);
        z_ = Normal::standard_cdf(beta_) - cdf_alpha_;
        tail_ = alpha_ > 0.0 ? 1 : (beta_ < 0.0 ? -1 : 0);
        if (tail_ == 0) return;
        tail_a_ = tail_ > 0 ? -beta_ : alpha_;
        tail_b_ = tail_ > 0 ? -alpha_ : beta_;
        log_tail_a_ = distribution_numerics::normal_log_cdf(tail_a_);
        log_tail_b_ = distribution_numerics::normal_log_cdf(tail_b_);
        log_z_ = distribution_numerics::log_difference(log_tail_b_, log_tail_a_);
        if (!(log_z_ > -kInf))
            log_z_ = Normal::standard_log_pdf(tail_a_ / 2.0 + tail_b_ / 2.0) +
                     std::log(tail_b_ - tail_a_);
    }

    void tail_density_ratios(double& ratio_alpha, double& ratio_beta) const {
        ratio_alpha = std::exp(Normal::standard_log_pdf(alpha_) - log_z_);
        ratio_beta = std::exp(Normal::standard_log_pdf(beta_) - log_z_);
    }

    double tail_quantile(double probability) const {
        double q = tail_ > 0 ? 1.0 - probability : probability;
        double complement = tail_ > 0 ? probability : 1.0 - probability;
        double log_target =
            q <= 0.5
                ? distribution_numerics::log_sum(log_tail_a_, std::log(q) + log_z_)
                : distribution_numerics::log_difference(
                      log_tail_b_, std::min(std::log(complement) + log_z_, log_tail_b_));
        log_target = clamp(log_target, log_tail_a_, log_tail_b_);
        double u =
            log_target > -700.0
                ? Normal::standard_z(std::exp(log_target))
                : math::rootfinding::solve(
                      [log_target](double t) {
                          return distribution_numerics::normal_log_cdf(t) - log_target;
                      },
                      tail_a_, tail_b_, 1E-15 * std::fabs(tail_b_), 1000, false);
        u = clamp(u, tail_a_, tail_b_);
        double x = mu_ + sigma_ * (tail_ > 0 ? -u : u);
        return clamp(x, min_, max_);
    }

    static bool validate(double mean, double sigma, double min_val, double max_val) {
        if (std::isnan(mean) || std::isinf(mean)) return false;
        if (std::isnan(sigma) || std::isinf(sigma) || sigma <= 0.0) return false;
        if (std::isnan(min_val) || std::isnan(max_val) || std::isinf(min_val) ||
            std::isinf(max_val) || min_val > max_val)
            return false;
        return true;
    }

    double mu_ = 0.5;
    double sigma_ = 0.2;
    double min_ = 0.0;
    double max_ = 1.0;
    double alpha_ = 0.0;
    double beta_ = 0.0;
    double cdf_alpha_ = 0.0;
    double z_ = 1.0;
    int tail_ = 0;
    double tail_a_ = 0.0;
    double tail_b_ = 0.0;
    double log_tail_a_ = 0.0;
    double log_tail_b_ = 0.0;
    double log_z_ = 0.0;
};

}  // namespace corehydro::numerics::distributions
