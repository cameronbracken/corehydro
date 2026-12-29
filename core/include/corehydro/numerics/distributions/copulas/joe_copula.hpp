// ported from: Numerics/Distributions/Bivariate Copulas/JoeCopula.cs @ f97fb00
//
// The Joe copula. theta in [1, +inf). No PDF/CDF override -- both resolve through
// ArchimedeanCopula's generic Genest-1986 forms built from the generator functions below.
// generator_prime_inverse has no closed form (Brent.Solve on [0, 1], mirroring
// AMH/Gumbel). InverseCDF also has no closed form: it solves the conditional distribution
// C(v|u) = p for v via a second, distinct Brent root-find over [0, 1] (mirroring
// GumbelCopula's InverseCDF override, not the generic ArchimedeanCopula::inverse_cdf).
// Like ClaytonCopula/GumbelCopula (and unlike AMH/Frank), JoeCopula does NOT override
// ValidateParameter, so it inherits ArchimedeanCopula's validate_parameter directly --
// including the v2.1.4 fix that makes ParametersValid report true for an in-range theta
// (previously always false; see clayton_copula.hpp / archimedean_copula.hpp /
// docs/upstream-csharp-issues.md). Clone() deep-copies attached marginals via
// BivariateCopula::clone_marginal (v2.1.4, Task 8).
//
// Numerics v2.2.0 adds SetThetaFromTau using the Joe tau series and Brent inversion.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "corehydro/numerics/data/correlation.hpp"
#include "corehydro/numerics/distributions/copulas/base/archimedean_copula.hpp"
#include "corehydro/numerics/distributions/copulas/base/copula_type.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions::copulas {

class JoeCopula : public ArchimedeanCopula {
   public:
    // Constructs a Joe copula with a dependency theta = 2.
    JoeCopula() { set_theta(2.0); }

    // Constructs a Joe copula with a specified theta.
    explicit JoeCopula(double theta) { set_theta(theta); }

    // Constructs a Joe copula with a specified theta and marginal distributions.
    JoeCopula(double theta, std::shared_ptr<UnivariateDistributionBase> marginal_distribution_x_,
              std::shared_ptr<UnivariateDistributionBase> marginal_distribution_y_) {
        set_theta(theta);
        marginal_distribution_x = std::move(marginal_distribution_x_);
        marginal_distribution_y = std::move(marginal_distribution_y_);
    }

    CopulaType type() const override { return CopulaType::Joe; }

    double theta_minimum() const override { return 1.0; }
    double theta_maximum() const override { return std::numeric_limits<double>::infinity(); }

    using BivariateCopula::pdf;
    using BivariateCopula::cdf;
    using BivariateCopula::conditional_cdf;
    using BivariateCopula::inverse_conditional_cdf;

    double generator(double t) const override {
        return -corehydro::numerics::log1mexp(theta() * corehydro::numerics::log1p(-t));
    }

    double generator_inverse(double t) const override {
        double log_w = t < kLn2 ? std::log(2.0 * std::sinh(0.5 * t)) - 0.5 * t
                                : corehydro::numerics::log1p(-std::exp(-t));
        double y = log_w / theta();
        if (y < -0.5) return 1.0 - std::exp(y);
        if (y > -1E-300) return -y;
        double tau = std::tanh(0.5 * y);
        return -2.0 * tau / (1.0 - tau);
    }

    double generator_prime(double t) const override {
        double th = theta();
        double log_bar = corehydro::numerics::log1p(-t);
        double x = th * log_bar;
        double power = std::exp((th - 1.0) * log_bar);
        double denominator;
        if (x < -0.5) {
            denominator = 1.0 - power * (1.0 - t);
        } else {
            double tau = std::tanh(0.5 * x);
            denominator = -2.0 * tau / (1.0 - tau);
        }
        return -th * power / denominator;
    }

    double generator_prime2(double t) const override {
        double th = theta();
        double log_bar = corehydro::numerics::log1p(-t);
        double denominator = -corehydro::numerics::expm1(th * log_bar);
        return th * std::exp((th - 2.0) * log_bar) * ((th - 1.0) + std::exp(th * log_bar)) /
               (denominator * denominator);
    }

    double generator_prime_inverse(double t) const override {
        double th = theta();
        if (!(t < 0.0)) return t >= 0.0 ? 1.0 : std::numeric_limits<double>::quiet_NaN();
        if (th == 1.0) return std::min(1.0, -1.0 / t);
        double c = std::log(th) - std::log(-t);
        double small = -1.0 / t, large = c / (th - 1.0);
        double start = std::log(large > 0.0 ? std::min(small, large) : small);
        double z = solve_increasing(
            [th, c](double w) -> std::pair<double, double> {
                double x = std::exp(w), a = th * x;
                double q, one_minus_q, log_one_minus_q;
                if (a > kLn2) {
                    q = std::exp(-a);
                    one_minus_q = 1.0 - q;
                    log_one_minus_q = corehydro::numerics::log1p(-q);
                } else if (a < 1E-300) {
                    q = 1.0;
                    one_minus_q = a;
                    log_one_minus_q = std::log(a);
                } else {
                    double tau = std::tanh(0.5 * a), scale = 1.0 / (1.0 + tau);
                    q = (1.0 - tau) * scale;
                    one_minus_q = 2.0 * tau * scale;
                    log_one_minus_q = std::log(one_minus_q);
                }
                return {(th - 1.0) * x + log_one_minus_q - c,
                        (th - 1.0) * x + a * q / one_minus_q};
            },
            start);
        return -corehydro::numerics::expm1(-std::exp(z));
    }

    double pdf(double u, double v) const override {
        if (!(u > 0.0 && u < 1.0 && v > 0.0 && v < 1.0)) return ArchimedeanCopula::pdf(u, v);
        return std::exp(log_pdf(u, v));
    }

    double log_pdf(double u, double v) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        if (!(u > 0.0 && u < 1.0 && v > 0.0 && v < 1.0)) return ArchimedeanCopula::log_pdf(u, v);
        double th = theta();
        double log_u_bar = corehydro::numerics::log1p(-u);
        double log_v_bar = corehydro::numerics::log1p(-v);
        double la_val = log_a(th, log_u_bar, log_v_bar);
        return (1.0 / th - 2.0) * la_val + (th - 1.0) * (log_u_bar + log_v_bar) +
               std::log(th - 1.0 + std::exp(la_val));
    }

    double conditional_cdf(double u, double v) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        if (v == 0.0) return 0.0;
        if (v == 1.0) return 1.0;
        if (!(u > 0.0 && u < 1.0 && v > 0.0 && v < 1.0))
            return ArchimedeanCopula::conditional_cdf(u, v);
        return std::exp(log_conditional_cdf(u, v));
    }

    // Safeguarded Newton inversion on the closed-form conditional CDF, plus exact u in {0, 1}
    // limits (@ f97fb00).
    double inverse_conditional_cdf(double u, double t) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        if (u == 0.0)
            return -corehydro::numerics::expm1(corehydro::numerics::log1p(-t) / theta());
        if (u == 1.0) {
            if (theta() == 1.0 || !(t > 0.0 && t < 1.0)) return t;
            return 1.0;
        }
        if (!(t > 0.0 && t < 1.0))
            return t >= 1.0 ? 1.0 : (t <= 0.0 ? 0.0 : std::numeric_limits<double>::quiet_NaN());
        if (theta() == 1.0) return t;
        return invert_conditional_cdf(u, t, t);
    }

    std::array<double, 2> inverse_cdf(double u, double v) const override {
        return {u, inverse_conditional_cdf(u, v)};
    }

    // Gets the upper tail dependence coefficient lambda_U = 2 - 2^(1/theta).
    double upper_tail_dependence() const override { return 2.0 - std::pow(2.0, 1.0 / theta()); }

    // Gets the lower tail dependence coefficient lambda_L = 0. The Joe copula has no lower
    // tail dependence.
    double lower_tail_dependence() const override { return 0.0; }

    std::unique_ptr<BivariateCopula> clone() const override {
        return std::make_unique<JoeCopula>(theta(), clone_marginal(marginal_distribution_x),
                                            clone_marginal(marginal_distribution_y));
    }

    static double kendalls_tau_from_theta(double theta_value) {
        if (theta_value < 1.0 || !std::isfinite(theta_value))
            throw std::out_of_range(
                "The dependency parameter theta must be finite and greater than or equal to 1.");
        double sum = 0.0;
        for (int k = kTauSeriesTerms; k >= 1; --k) {
            sum += 1.0 / (static_cast<double>(k) * (theta_value * k + 2.0) *
                          (theta_value * (k - 1.0) + 2.0));
        }
        return 1.0 - 4.0 * (sum + tau_series_tail(theta_value));
    }

    void set_theta_from_tau(const std::vector<double>& sample_data_x,
                            const std::vector<double>& sample_data_y) {
        double tau = corehydro::numerics::data::kendalls_tau(sample_data_x, sample_data_y);
        constexpr double lower = 1.0;
        constexpr double upper = 100.0;
        if (tau < 0.0 || tau > kendalls_tau_from_theta(upper))
            throw std::invalid_argument(
                "For the Joe copula, tau is outside the fitting range [0, 0.98025].");
        if (tau <= kendalls_tau_from_theta(lower)) {
            set_theta(lower);
            return;
        }
        set_theta(corehydro::numerics::math::rootfinding::solve(
            [tau](double value) { return kendalls_tau_from_theta(value) - tau; }, lower,
            upper));
    }

    math::linalg::Matrix2D parameter_constraints(const std::vector<double>&,
                                                  const std::vector<double>&) const override {
        return {{1.0, 100.0}};
    }

   protected:
    double log_conditional_and_density(double u, double v, double& density) const override {
        if (!(u > 0.0 && u < 1.0 && v > 0.0 && v < 1.0))
            return ArchimedeanCopula::log_conditional_and_density(u, v, density);
        double th = theta();
        double log_u_bar = corehydro::numerics::log1p(-u);
        double log_v_bar = corehydro::numerics::log1p(-v);
        double la = th * log_u_bar, lb = th * log_v_bar;
        double log_r = lb - la + corehydro::numerics::log1mexp(la);
        double log1p_r = log_r > 30.0 ? log_r + corehydro::numerics::log1p(std::exp(-log_r))
                                      : corehydro::numerics::log1p(std::exp(log_r));
        double log_big_a = la + log1p_r;
        density = std::exp((1.0 / th - 2.0) * log_big_a + (th - 1.0) * (log_u_bar + log_v_bar) +
                           std::log(th - 1.0 + std::exp(log_big_a)));
        return corehydro::numerics::log1mexp(lb) - (1.0 - 1.0 / th) * log1p_r;
    }

    double log_conditional_cdf(double u, double v) const override {
        if (!(u > 0.0 && u < 1.0 && v > 0.0 && v < 1.0)) return std::log(conditional_cdf(u, v));
        double th = theta();
        double la = th * corehydro::numerics::log1p(-u);
        double lb = th * corehydro::numerics::log1p(-v);
        double log_r = lb - la + corehydro::numerics::log1mexp(la);
        double log1p_r = log_r > 30.0 ? log_r + corehydro::numerics::log1p(std::exp(-log_r))
                                      : corehydro::numerics::log1p(std::exp(log_r));
        return corehydro::numerics::log1mexp(lb) - (1.0 - 1.0 / th) * log1p_r;
    }

   private:
    static constexpr double kLn2 = 0.69314718055994530942;
    static constexpr int kTauSeriesTerms = 1000;
    static constexpr int kTauSeriesTailOrder = 6;

    static double log_a(double th, double log_u_bar, double log_v_bar) {
        double high = std::max(th * log_u_bar, th * log_v_bar);
        double low = std::min(th * log_u_bar, th * log_v_bar);
        return high +
               corehydro::numerics::log1p(std::exp(low - high) * -corehydro::numerics::expm1(high));
    }

    static double tau_series_tail(double theta_value) {
        double a = kTauSeriesTerms + 1.0;
        double inverse = 1.0 / a;
        double p = 2.0 / theta_value;
        double q = (2.0 - theta_value) / theta_value;
        double h = 1.0;
        double q_power = 1.0;
        double a_power = inverse * inverse * inverse;
        double sign_value = 1.0;
        double tail = 0.0;
        for (int j = 0; j <= kTauSeriesTailOrder; ++j) {
            double m = 3.0 + j;
            double zeta = a_power * a / (m - 1.0) + 0.5 * a_power +
                          m / 12.0 * a_power * inverse -
                          m * (m + 1.0) * (m + 2.0) / 720.0 * a_power * inverse * inverse *
                              inverse;
            tail += sign_value * h * zeta;
            sign_value = -sign_value;
            q_power *= q;
            h = p * h + q_power;
            a_power *= inverse;
        }
        return tail / (theta_value * theta_value);
    }
};

}  // namespace corehydro::numerics::distributions::copulas
