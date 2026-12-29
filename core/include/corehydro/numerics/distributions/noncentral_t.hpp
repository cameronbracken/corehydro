// ported from: Numerics/Distributions/Univariate/NoncentralT.cs @ f97fb00
//
// The Noncentral t probability distribution with parameters nu (degrees of freedom >= 1) and
// mu (noncentrality).
// v2.3.0 sync (@ f97fb00):
// - mean/standard_deviation via math::special::ratio_half; closed-form skewness (NaN for nu <= 3)
//   and kurtosis (NaN for nu <= 4) replacing central_moments(1e-8).
// - log_pdf & pdf via log-concave AGK integral (log_density, pdf(0) via ratio_half).
// - cdf & ccdf via modal-started Benton-Krishnamoorthy poisson_mixture_series +
//   negative_tail_integral (x < 0, mu > 0).
// - inverse_cdf rejects NaN, tightens Brent solve to 1e-300, solves upper tail for p > 0.5.
// - Implements IEstimation (MLE), IMaximumLikelihoodEstimation, IBootstrappable, and base vector
//   overloads.
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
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
#include "corehydro/numerics/distributions/student_t.hpp"
#include "corehydro/numerics/math/integration/adaptive_gauss_kronrod.hpp"
#include "corehydro/numerics/math/optimization/brent_search.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"
#include "corehydro/numerics/math/special/beta.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

namespace sf_nct = corehydro::numerics::math::special;

class NoncentralT : public UnivariateDistributionBase,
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

    // Default: 10 degrees of freedom, noncentrality = 0.
    NoncentralT() { set_parameters(10.0, 0.0); }

    // Constructs NCT with given degrees of freedom and noncentrality parameter.
    NoncentralT(double degrees_of_freedom, double noncentrality) {
        set_parameters(degrees_of_freedom, noncentrality);
    }

    double degrees_of_freedom() const { return nu_; }
    double noncentrality() const { return lambda_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::NoncentralT;
    }
    int number_of_parameters() const override { return 2; }
    std::vector<double> get_parameters() const override { return {nu_, lambda_}; }

    void set_parameters(double v, double mu) {
        nu_ = v;
        lambda_ = mu;
        parameters_valid_ = validate(v, mu);
    }
    void set_parameters(const std::vector<double>& p) override {
        require_parameter_count(p);
        set_parameters(p[0], p[1]);
    }

    // --- Moments / support ---
    double mean() const override {
        if (nu_ > 1.0) {
            return lambda_ * std::sqrt(nu_ / 2.0) * sf_nct::ratio_half((nu_ - 1.0) / 2.0);
        }
        return kNaN;
    }

    double median() const override { return inverse_cdf(0.5); }

    double mode() const override {
        math::optimization::BrentSearch brent(
            [this](double x) { return pdf(x); }, inverse_cdf(0.001), inverse_cdf(0.999));
        brent.compute_hessian = false;
        brent.record_traces = false;
        brent.maximize();
        return brent.best_parameter_set().values[0];
    }

    double standard_deviation() const override {
        if (nu_ > 2.0) {
            double a = nu_ * (1.0 + lambda_ * lambda_) / (nu_ - 2.0);
            double b = nu_ * lambda_ * lambda_ / 2.0;
            double c = sf_nct::ratio_half((nu_ - 1.0) / 2.0);
            return std::sqrt(a - b * c * c);
        }
        return kNaN;
    }

    double skewness() const override {
        double v = nu_;
        if (!(v > 3.0)) return kNaN;
        double d2 = lambda_ * lambda_;
        double mu = lambda_ * std::sqrt(v / 2.0) * sf_nct::ratio_half((v - 1.0) / 2.0);
        double variance = v * (1.0 + d2) / (v - 2.0) - mu * mu;
        double m3 = mu * (v * (2.0 * v - 3.0 + d2) / ((v - 2.0) * (v - 3.0)) - 2.0 * variance);
        return m3 / std::pow(variance, 1.5);
    }

    double kurtosis() const override {
        double v = nu_;
        if (!(v > 4.0)) return kNaN;
        double d2 = lambda_ * lambda_;
        double mu = lambda_ * std::sqrt(v / 2.0) * sf_nct::ratio_half((v - 1.0) / 2.0);
        double variance = v * (1.0 + d2) / (v - 2.0) - mu * mu;
        double e4 = v * v * (d2 * d2 + 6.0 * d2 + 3.0) / ((v - 2.0) * (v - 4.0));
        double m4 = e4 - mu * mu *
                             (v * ((v + 1.0) * d2 + 3.0 * (3.0 * v - 5.0)) /
                                  ((v - 2.0) * (v - 3.0)) -
                              3.0 * variance);
        return m4 / (variance * variance);
    }

    double minimum() const override { return -kInf; }
    double maximum() const override { return kInf; }

    // --- Estimation ---
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        distribution_numerics::validate_sample(sample, 4);
        if (method == ParameterEstimationMethod::MaximumLikelihood) {
            set_parameters(mle(sample));
        } else {
            throw std::logic_error(
                "NoncentralT: only MaximumLikelihood estimation is implemented");
        }
    }

    std::unique_ptr<UnivariateDistributionBase> bootstrap(ParameterEstimationMethod method,
                                                          int sample_size,
                                                          int seed = -1) const override {
        auto new_distribution = std::make_unique<NoncentralT>(nu_, lambda_);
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
        double mean_val = moments[0];
        double second_moment = moments[1] * moments[1] + mean_val * mean_val;
        if (!is_finite(mean_val) || !is_finite(second_moment))
            throw std::invalid_argument("Sample moments must be finite.");
        double v = 30.0;
        double noncentrality = mean_val;
        for (int i = 0; i < 20; ++i) {
            noncentrality = mean_val / (std::sqrt(v / 2.0) * sf_nct::ratio_half((v - 1.0) / 2.0));
            double denominator = second_moment - 1.0 - noncentrality * noncentrality;
            v = denominator > 0.0 ? clamp(2.0 * second_moment / denominator, 2.5, 1000.0) : 1000.0;
        }
        noncentrality = mean_val / (std::sqrt(v / 2.0) * sf_nct::ratio_half((v - 1.0) / 2.0));
        double noncentrality_bound =
            std::pow(10.0, std::ceil(std::log10(std::max(std::fabs(noncentrality), 1.0)) + 1.0));
        initials = {v, noncentrality};
        lowers = {1.0, -noncentrality_bound};
        uppers = {1000.0, noncentrality_bound};
    }

    std::vector<double> mle(const std::vector<double>& sample) const {
        std::vector<double> initials, lowers, uppers;
        get_parameter_constraints(sample, initials, lowers, uppers);
        auto log_lh = [&sample](const std::vector<double>& x) {
            NoncentralT t;
            t.set_parameters(x);
            return t.log_likelihood(sample);
        };
        math::optimization::NelderMead solver(log_lh, 2, initials, lowers, uppers);
        solver.maximize();
        return solver.best_parameters();
    }

    // --- Distribution functions ---
    double pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("NoncentralT: invalid parameters");
        if (x != 0.0) {
            return std::exp(log_density(x, nu_, lambda_));
        } else {
            return std::exp(-(lambda_ * lambda_) / 2.0) /
                   (sf_nct::ratio_half(nu_ / 2.0) * std::sqrt(kPi * nu_));
        }
    }

    double log_pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("NoncentralT: invalid parameters");
        if (x == 0.0) return std::log(pdf(0.0));
        return log_density(x, nu_, lambda_);
    }

    double cdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("NoncentralT: invalid parameters");
        return lower_tail(x, nu_, lambda_);
    }

    double ccdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("NoncentralT: invalid parameters");
        return lower_tail(-x, nu_, -lambda_);
    }

    double inverse_cdf(double probability) const override {
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        if (!parameters_valid_) throw std::out_of_range("NoncentralT: invalid parameters");
        return inverse_cdf_impl(probability, nu_, lambda_);
    }

    // --- Parameter display names (X1; C# NoncentralT.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Degrees of Freedom (\xCE\xBD)", "Noncentrality (\xCE\xBC)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"\xCE\xBD", "\xCE\xBC"};
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<NoncentralT>(nu_, lambda_);
    }

   private:
    static bool validate(double v, double mu) {
        if (std::isnan(v) || std::isinf(v) || v < 1.0) return false;
        if (std::isnan(mu) || std::isinf(mu)) return false;
        return true;
    }

    static double log_density(double t, double df, double delta) {
        if (std::isnan(t)) return kNaN;
        if (std::isinf(t)) return -kInf;
        double abs_t = std::fabs(t);
        double sign = t > 0.0 ? 1.0 : -1.0;

        double s_star = 0.0;
        double sqrt_curvature_term = 0.0;
        if (abs_t >= 1.0) {
            double ratio = df / (abs_t * abs_t);
            double root = std::sqrt(delta * delta + 4.0 * df * (1.0 + ratio));
            s_star = sign * delta >= 0.0
                         ? (sign * delta + root) / (2.0 * abs_t * (1.0 + ratio))
                         : 2.0 * df / (abs_t * (root - sign * delta));
            sqrt_curvature_term = abs_t * std::sqrt(1.0 + ratio);
        } else {
            double sum = t * t + df;
            double root = std::sqrt(t * t * delta * delta + 4.0 * df * sum);
            s_star = t * delta >= 0.0 ? (t * delta + root) / (2.0 * sum)
                                      : 2.0 * df / (root - t * delta);
            sqrt_curvature_term = std::sqrt(sum);
        }

        double c = std::sqrt(df) / s_star;
        double m = std::max(sqrt_curvature_term, c);
        double sigma = 1.0 / (m * std::sqrt((sqrt_curvature_term / m) * (sqrt_curvature_term / m) +
                                            (c / m) * (c / m)));

        double a = df / 2.0;
        double w = a * s_star * s_star;
        double log_kernel =
            w >= 1E-300 ? distribution_numerics::gamma_log_density(a, w) + std::log(w)
                        : a * (std::log(a) + 2.0 * std::log(s_star)) - w - sf_nct::log_gamma(a);
        double residual = t * s_star - delta;
        double g_star = log_kernel - 0.5 * residual * residual;

        double lower = std::max(-s_star / sigma, -std::sqrt(90.0));
        double upper = std::sqrt(90.0) / (sigma * sqrt_curvature_term);
        auto integrand = [df, t, delta, s_star, sigma](double d) {
            double step = sigma * d;
            double g = df * (corehydro::numerics::log1p(step / s_star) -
                             0.5 * step * (2.0 * s_star + step)) -
                       0.5 * t * step * (t * (2.0 * s_star + step) - 2.0 * delta);
            return std::exp(g);
        };
        double integral = integrate_agk(integrand, lower, upper);
        return std::log(2.0) - kLogSqrt2PI + g_star + std::log(sigma) + std::log(integral);
    }

    static double integrate_agk(const std::function<double(double)>& function, double min_val,
                                double max_val) {
        if (!(max_val > min_val)) return 0.0;
        math::integration::AdaptiveGaussKronrod quadrature(function, min_val, max_val);
        quadrature.relative_tolerance = 1E-14;
        quadrature.absolute_tolerance = 1E-15;
        quadrature.report_failure = false;
        quadrature.integrate();
        return quadrature.result();
    }

    static double lower_tail(double t, double df, double delta) {
        if (std::isnan(t)) return kNaN;
        if (std::isinf(t)) return t > 0.0 ? 1.0 : 0.0;
        if (t == 0.0) return Normal::standard_cdf(-delta);
        if (t > 0.0) {
            double normal_part = Normal::standard_cdf(-delta);
            return std::min(1.0,
                            normal_part + poisson_mixture_series(t, df, delta, false, normal_part));
        }
        if (delta <= 0.0) return poisson_mixture_series(-t, df, -delta, true, 0.0);
        return negative_tail_integral(t, df, delta);
    }

    static double poisson_mixture_series(double t, double df, double delta, bool upper,
                                         double offset) {
        double y = 0.0, yc = 0.0;
        if (t * t > df) {
            double ratio = df / (t * t);
            y = 1.0 / (1.0 + ratio);
            yc = ratio / (1.0 + ratio);
        } else {
            double ratio = t * t / df;
            y = ratio / (1.0 + ratio);
            yc = 1.0 / (1.0 + ratio);
        }
        double b = df / 2.0;
        double lambda = delta * delta / 2.0;
        if (y == 0.0 || yc == 0.0) {
            bool full = (y == 0.0) == upper;
            return full ? Normal::standard_cdf(delta) : 0.0;
        }
        constexpr double kEpsilon = 1E-16;
        double log_lambda = std::log(lambda);
        double log_y = std::log(y);
        double log_yc = std::log(yc);
        double log_gamma_b = sf_nct::log_gamma(b);
        double sign = delta < 0.0 ? -1.0 : 1.0;
        double log_abs_delta = std::log(std::fabs(delta));

        auto log_recurrence_term = [b, log_gamma_b, log_y, log_yc](double a) {
            return sf_nct::log_gamma(a + b) - sf_nct::log_gamma(a + 1.0) - log_gamma_b +
                   a * log_y + b * log_yc;
        };

        auto incomplete_beta = [b, y, yc, upper](double a) {
            bool lower_is_small = y <= a / (a + b);
            if (upper)
                return lower_is_small ? 1.0 - sf_nct::beta::incomplete(a, b, y)
                                      : sf_nct::beta::incomplete(b, a, yc);
            return lower_is_small ? sf_nct::beta::incomplete(a, b, y)
                                  : 1.0 - sf_nct::beta::incomplete(b, a, yc);
        };

        auto recurrence_step = [&incomplete_beta](double current, double change, double a) {
            if (change < 0.0 && -change > 0.5 * current) return incomplete_beta(a);
            return current + change;
        };

        if (lambda == 0.0) return 0.5 * incomplete_beta(0.5);

        int k = static_cast<int>(
            std::min(std::floor(lambda), static_cast<double>(std::numeric_limits<int>::max() - 1)));
        if (!upper && incomplete_beta(k + 0.5) < 1E-280) {
            int low = 0, high = k;
            while (high - low > 1) {
                int middle = low + (high - low) / 2;
                if (log_recurrence_term(middle + 0.5) >= -600.0)
                    low = middle;
                else
                    high = middle;
            }
            k = low;
        }
        int max_terms = 1000 + static_cast<int>(std::min(100.0 * std::sqrt(lambda), 1E8));

        double p0 = std::exp(-lambda + k * log_lambda - sf_nct::log_gamma(k + 1.0));
        double q0 = sign * std::exp(-lambda + k * log_lambda + log_abs_delta -
                                    0.5 * std::log(2.0) - sf_nct::log_gamma(k + 1.5));
        double a_p = k + 0.5, a_q = k + 1.0;
        double i_p0 = incomplete_beta(a_p);
        double i_q0 = incomplete_beta(a_q);
        double g_p0 = std::exp(log_recurrence_term(a_p));
        double g_q0 = std::exp(log_recurrence_term(a_q));
        double direction = upper ? 1.0 : -1.0;
        double sum = p0 * i_p0 + q0 * i_q0;

        // Forward from the starting index.
        double p = p0, q = q0, i_p = i_p0, i_q = i_q0, g_p = g_p0, g_q = g_q0;
        for (int j = k;; ++j) {
            if (j - k > max_terms)
                throw std::runtime_error("The noncentral t series did not converge.");
            double next_p = p * lambda / (j + 1.0);
            double next_q = q * lambda / (j + 1.5);
            i_p = recurrence_step(i_p, direction * g_p, j + 1.5);
            i_q = recurrence_step(i_q, direction * g_q, j + 2.0);
            g_p *= y * (j + 0.5 + b) / (j + 1.5);
            g_q *= y * (j + 1.0 + b) / (j + 2.0);
            p = next_p;
            q = next_q;
            double term = p * i_p + q * i_q;
            sum += term;
            double rate = lambda / (j + 2.0);
            double bound = upper ? kInf : i_p + i_q;
            if (rate < 1.0)
                bound = std::min(bound, (p + std::fabs(q)) * (upper ? 1.0 : std::max(i_p, i_q)) *
                                            rate / (1.0 - rate));
            if (bound <= kEpsilon * (std::fabs(sum) + offset)) break;
        }

        // Backward from the starting index.
        p = p0;
        q = q0;
        i_p = i_p0;
        i_q = i_q0;
        g_p = g_p0 * a_p / ((a_p - 1.0 + b) * y);
        g_q = g_q0 * a_q / ((a_q - 1.0 + b) * y);
        for (int j = k - 1; j >= 0; --j) {
            if (k - j > max_terms)
                throw std::runtime_error("The noncentral t series did not converge.");
            p *= (j + 1.0) / lambda;
            q *= (j + 1.5) / lambda;
            i_p = recurrence_step(i_p, -direction * g_p, j + 0.5);
            i_q = recurrence_step(i_q, -direction * g_q, j + 1.0);
            g_p *= (j + 0.5) / ((j - 0.5 + b) * y);
            g_q *= (j + 1.0) / ((j + b) * y);
            double term = p * i_p + q * i_q;
            sum += term;
            double rate = j / lambda;
            double bound =
                (p + std::fabs(q)) * (upper ? std::max(i_p, i_q) : 1.0) * rate / (1.0 - rate);
            if (bound <= kEpsilon * (std::fabs(sum) + offset)) break;
        }
        return 0.5 * sum;
    }

    static double negative_tail_integral(double t, double df, double delta) {
        double a = df / 2.0;
        double scale = df / (2.0 * t * t);
        if (std::isinf(scale) && scale > 0.0) return Normal::standard_cdf(-delta);

        auto log_integrand = [a, scale, delta](double u) {
            double value = -0.5 * (delta + u) * (delta + u) +
                           distribution_numerics::gamma_log_cdf(a, scale * u * u);
            return std::max(value, -1E300);
        };

        double upper_bound = 2.0 * df / (delta + std::sqrt(delta * delta + 4.0 * df));
        math::optimization::BrentSearch search(log_integrand, 0.0, upper_bound);
        search.report_failure = false;
        search.compute_hessian = false;
        search.record_traces = false;
        search.maximize();
        double u_hat = search.best_parameter_set().values[0];
        double h_hat = log_integrand(u_hat);
        if (h_hat <= -1E300) return 0.0;

        double lower = std::max(0.0, u_hat - 10.0);
        double upper = u_hat + 10.0;
        double split = clamp(std::fabs(t) * (1.0 + 12.0 / std::sqrt(df)), lower, upper);
        auto shifted = [&log_integrand, h_hat](double u) {
            return std::exp(log_integrand(u) - h_hat);
        };
        double integral = integrate_agk(shifted, lower, split) + integrate_agk(shifted, split, upper);
        return std::exp(h_hat - kLogSqrt2PI + std::log(integral));
    }

    static double inverse_cdf_impl(double p, double df, double delta) {
        double guess = initial_inverse_cdf_estimate(p, df, delta);
        if (!is_finite(guess)) guess = delta;
        double lower = guess, upper = guess;
        double step = std::max(1.0, 0.1 * std::fabs(guess));
        if (lower_tail(guess, df, delta) < p) {
            upper = guess + step;
            while (lower_tail(upper, df, delta) < p && !std::isinf(upper)) {
                lower = upper;
                step *= 2.0;
                upper += step;
            }
        } else {
            lower = guess - step;
            while (lower_tail(lower, df, delta) > p && !std::isinf(lower)) {
                upper = lower;
                step *= 2.0;
                lower -= step;
            }
        }
        if (std::isinf(lower) || std::isinf(upper)) return std::isinf(lower) ? lower : upper;
        if (p > 0.5)
            return math::rootfinding::solve(
                [p, df, delta](double x) { return (1.0 - p) - lower_tail(-x, df, -delta); }, lower,
                upper, 1E-300, 1000, false);
        return math::rootfinding::solve(
            [p, df, delta](double x) { return lower_tail(x, df, delta) - p; }, lower, upper, 1E-300,
            1000, false);
    }

    static double initial_inverse_cdf_estimate(double probability, double degrees_of_freedom,
                                               double noncentrality) {
        double z = Normal::standard_z(probability);
        double gamma_ratio =
            std::sqrt(2.0 / degrees_of_freedom) / sf_nct::ratio_half(degrees_of_freedom / 2.0);
        double z_squared = z * z;
        double gamma_ratio_squared = gamma_ratio * gamma_ratio;
        double denominator = gamma_ratio_squared - z_squared * (1.0 - gamma_ratio_squared);
        double discriminant =
            gamma_ratio_squared +
            (1.0 - gamma_ratio_squared) * (noncentrality * noncentrality - z_squared);
        if (discriminant > 0.0 && std::fabs(denominator) > 1e-12) {
            return (noncentrality * gamma_ratio + z * std::sqrt(discriminant)) / denominator;
        }
        StudentT student_t(degrees_of_freedom);
        return student_t.inverse_cdf(probability) + noncentrality;
    }

    double nu_ = 10.0;
    double lambda_ = 0.0;
};

}  // namespace corehydro::numerics::distributions
