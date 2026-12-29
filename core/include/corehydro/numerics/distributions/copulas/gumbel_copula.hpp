// ported from: Numerics/Distributions/Bivariate Copulas/GumbelCopula.cs @ f97fb00
//
// The Gumbel (Gumbel-Hougaard) copula. theta in [1, +inf). No PDF/CDF override -- both
// resolve through ArchimedeanCopula's generic Genest-1986 forms built from the generator
// functions below. InverseCDF has no closed form: it solves the conditional distribution
// C(v|u) = p for v via Brent.Solve on [0, 1] (a nested/different root-solve from the
// generic ArchimedeanCopula::inverse_cdf, which instead composes
// generator/generator_prime/generator_prime_inverse -- Gumbel overrides InverseCDF outright
// with this closed conditional-probability solve, matching the C# source). Like
// ClaytonCopula (and unlike AMH/Frank), GumbelCopula does NOT override ValidateParameter,
// so it inherits ArchimedeanCopula's validate_parameter directly -- including the v2.1.4 fix
// that makes ParametersValid report true for an in-range theta (previously always false; see
// clayton_copula.hpp / archimedean_copula.hpp / docs/upstream-csharp-issues.md). Clone()
// deep-copies attached marginals via BivariateCopula::clone_marginal (v2.1.4, Task 8).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "corehydro/numerics/data/correlation.hpp"
#include "corehydro/numerics/distributions/copulas/base/archimedean_copula.hpp"
#include "corehydro/numerics/distributions/copulas/base/copula_type.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions::copulas {

class GumbelCopula : public ArchimedeanCopula {
   public:
    // Constructs a Gumbel copula with a dependency theta = 2.
    GumbelCopula() { set_theta(2.0); }

    // Constructs a Gumbel copula with a specified theta.
    explicit GumbelCopula(double theta) { set_theta(theta); }

    // Constructs a Gumbel copula with a specified theta and marginal distributions.
    GumbelCopula(double theta, std::shared_ptr<UnivariateDistributionBase> marginal_distribution_x_,
                 std::shared_ptr<UnivariateDistributionBase> marginal_distribution_y_) {
        set_theta(theta);
        marginal_distribution_x = std::move(marginal_distribution_x_);
        marginal_distribution_y = std::move(marginal_distribution_y_);
    }

    CopulaType type() const override { return CopulaType::Gumbel; }

    double theta_minimum() const override { return 1.0; }
    double theta_maximum() const override { return std::numeric_limits<double>::infinity(); }

    using BivariateCopula::pdf;
    using BivariateCopula::cdf;
    using BivariateCopula::conditional_cdf;
    using BivariateCopula::inverse_conditional_cdf;

    double generator(double t) const override {
        return std::pow(-std::log(t), theta());
    }

    double generator_inverse(double t) const override {
        return std::exp(-std::pow(t, 1.0 / theta()));
    }

    // phi'(t) = -theta * (-ln t)^(theta - 1) / t (negative on (0, 1); sign-flip fix @ f97fb00).
    double generator_prime(double t) const override {
        return -theta() * std::pow(-std::log(t), theta() - 1.0) / t;
    }

    // phi''(t) = theta * (-ln t)^(theta - 2) * ((theta - 1) - ln t) / t^2 (positive on (0, 1)).
    double generator_prime2(double t) const override {
        double y = -std::log(t);
        return theta() * std::pow(y, theta() - 2.0) * ((theta() - 1.0) + y) / (t * t);
    }

    double generator_prime_inverse(double t) const override {
        double th = theta();
        if (!(t < 0.0)) return t >= 0.0 ? 1.0 : std::numeric_limits<double>::quiet_NaN();
        double c = std::log(-t) - std::log(th);
        if (th == 1.0) return c > 0.0 ? std::exp(-c) : 1.0;
        double start = c > 0.0 ? std::log(c) : std::max(c / (th - 1.0), -745.0);
        double z = solve_increasing(
            [th, c](double w) -> std::pair<double, double> {
                double e = std::exp(w);
                return {(th - 1.0) * w + e - c, (th - 1.0) + e};
            },
            start);
        return std::exp(-std::exp(z));
    }

    double pdf(double u, double v) const override {
        if (!(u > 0.0 && u < 1.0 && v > 0.0 && v < 1.0)) return ArchimedeanCopula::pdf(u, v);
        return std::exp(log_pdf(u, v));
    }

    double log_pdf(double u, double v) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        if (!(u > 0.0 && u < 1.0 && v > 0.0 && v < 1.0)) return ArchimedeanCopula::log_pdf(u, v);
        double th = theta();
        double x = -std::log(u), y = -std::log(v);
        double high = std::max(x, y), low = std::min(x, y);
        double g = corehydro::numerics::log1p(std::pow(low / high, th)) / th;
        double w = high * std::exp(g);
        double exponent = low - high * corehydro::numerics::expm1(g);
        return exponent + (th - 1.0) * (std::log(x) + std::log(y)) +
               (1.0 - 2.0 * th) * (std::log(high) + g) + std::log(w + (th - 1.0));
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
        if (u == 0.0 || u == 1.0) {
            if (theta() == 1.0 || !(t > 0.0 && t < 1.0)) return t;
            return u == 0.0 ? 0.0 : 1.0;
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

    // Gets the lower tail dependence coefficient lambda_L = 0. The Gumbel copula has no
    // lower tail dependence.
    double lower_tail_dependence() const override { return 0.0; }

    std::unique_ptr<BivariateCopula> clone() const override {
        return std::make_unique<GumbelCopula>(theta(), clone_marginal(marginal_distribution_x),
                                               clone_marginal(marginal_distribution_y));
    }

    // Estimates the dependency parameter using the method of moments.
    void set_theta_from_tau(const std::vector<double>& sample_data_x,
                             const std::vector<double>& sample_data_y) {
        double tau = corehydro::numerics::data::kendalls_tau(sample_data_x, sample_data_y);
        set_theta(1.0 / (1.0 - tau));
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
        double x = -std::log(u), y = -std::log(v);
        double high = std::max(x, y), low = std::min(x, y);
        double g = corehydro::numerics::log1p(std::pow(low / high, th)) / th;
        double expm1_g = corehydro::numerics::expm1(g);
        double log_x = std::log(x), log_y = std::log(y), log_high = std::log(high);
        double log_c = (low - high * expm1_g) + (th - 1.0) * (log_x + log_y) +
                       (1.0 - 2.0 * th) * (log_high + g) +
                       std::log(high * std::exp(g) + (th - 1.0));
        density = std::exp(log_c);
        return (x - high) - high * expm1_g + (1.0 - th) * (log_high - log_x + g);
    }

    double log_conditional_cdf(double u, double v) const override {
        if (!(u > 0.0 && u < 1.0 && v > 0.0 && v < 1.0)) return std::log(conditional_cdf(u, v));
        double th = theta();
        double x = -std::log(u), y = -std::log(v);
        double high = std::max(x, y), low = std::min(x, y);
        double g = corehydro::numerics::log1p(std::pow(low / high, th)) / th;
        return (x - high) - high * corehydro::numerics::expm1(g) +
               (1.0 - th) * (std::log(high) - std::log(x) + g);
    }
};

}  // namespace corehydro::numerics::distributions::copulas
