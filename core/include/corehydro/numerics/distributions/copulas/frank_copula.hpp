// ported from: Numerics/Distributions/Bivariate Copulas/FrankCopula.cs @ f97fb00
//
// The Frank copula. theta unbounded (-inf, +inf); custom closed-form PDF/CDF/InverseCDF
// (all five generator functions also have closed forms, including generator_prime_inverse
// -- no Brent root-solve is needed anywhere in this file, unlike AMH/Gumbel/Joe). Like
// AMHCopula, FrankCopula OVERRIDES ValidateParameter with a CORRECT implementation (`return
// null;` in range) -- it does NOT inherit ArchimedeanCopula's "always-false ParametersValid"
// bug, RESOLVED upstream in v2.1.4 (see amh_copula.hpp / clayton_copula.hpp /
// docs/upstream-csharp-issues.md). v2.1.4 also added a NaN/Inf check ahead of the range check
// here (mirrored below). Clone() deep-copies attached marginals via
// BivariateCopula::clone_marginal (v2.1.4, Task 8).
//
// Numerics v2.2.0 adds SetThetaFromTau using the Debye order-one relation and Brent inversion.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/data/correlation.hpp"
#include "corehydro/numerics/distributions/copulas/base/archimedean_copula.hpp"
#include "corehydro/numerics/distributions/copulas/base/copula_type.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"
#include "corehydro/numerics/math/special/debye.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions::copulas {

class FrankCopula : public ArchimedeanCopula {
   public:
    // Constructs a Frank copula with a dependency theta = 2.
    FrankCopula() { set_theta(2.0); }

    // Constructs a Frank copula with a specified theta.
    explicit FrankCopula(double theta) { set_theta(theta); }

    // Constructs a Frank copula with a specified theta and marginal distributions.
    FrankCopula(double theta, std::shared_ptr<UnivariateDistributionBase> marginal_distribution_x_,
                std::shared_ptr<UnivariateDistributionBase> marginal_distribution_y_) {
        set_theta(theta);
        marginal_distribution_x = std::move(marginal_distribution_x_);
        marginal_distribution_y = std::move(marginal_distribution_y_);
    }

    CopulaType type() const override { return CopulaType::Frank; }

    double theta_minimum() const override { return -std::numeric_limits<double>::infinity(); }
    double theta_maximum() const override { return std::numeric_limits<double>::infinity(); }

    // Correct override (does NOT reproduce ArchimedeanCopula's now-resolved ParametersValid
    // bug -- see file header).
    std::optional<std::string> validate_parameter(double parameter,
                                                    bool throw_exception) const override {
        if (std::isnan(parameter) || std::isinf(parameter)) {
            std::string msg = "The dependency parameter must be finite.";
            if (throw_exception) throw std::out_of_range(msg);
            return msg;
        }
        if (parameter < theta_minimum()) {
            std::string msg = "The dependency parameter theta (theta) must be greater than or "
                               "equal to " +
                               std::to_string(theta_minimum()) + ".";
            if (throw_exception) throw std::out_of_range(msg);
            return msg;
        }
        if (parameter > theta_maximum()) {
            std::string msg =
                "The dependency parameter theta (theta) must be less than or equal to " +
                std::to_string(theta_maximum()) + ".";
            if (throw_exception) throw std::out_of_range(msg);
            return msg;
        }
        return std::nullopt;
    }

    using BivariateCopula::pdf;
    using BivariateCopula::cdf;
    using BivariateCopula::conditional_cdf;
    using BivariateCopula::inverse_conditional_cdf;

    double generator(double t) const override {
        double th = theta();
        if (th == 0.0) return -std::log(t);
        const ThetaTerms& terms = get_theta_terms(th);
        double x = -th * t;
        if (t <= terms.generator_cut)
            return -std::log(corehydro::numerics::expm1(x) * terms.inverse_exp_minus_one);
        double y = -th * (1.0 - t);
        double exp_x = std::exp(x);
        if (std::fabs(y) > 0.5 && std::fabs(x) <= 64.0)
            return -corehydro::numerics::log1p((exp_x - terms.exp_val) *
                                               terms.inverse_exp_minus_one);
        return -corehydro::numerics::log1p(-exp_x * corehydro::numerics::expm1(y) *
                                           terms.inverse_exp_minus_one);
    }

    double generator_inverse(double t) const override {
        double th = theta();
        if (th == 0.0) return std::exp(-t);
        const ThetaTerms& terms = get_theta_terms(th);
        if (t < terms.inverse_cut) {
            double tau = std::tanh(0.5 * t);
            return -std::log((terms.exp_val + terms.two_minus_exp * tau) / (1.0 + tau)) *
                   terms.inverse_theta;
        }
        return -corehydro::numerics::log1p(std::exp(-t) * terms.exp_minus_one) *
               terms.inverse_theta;
    }

    double generator_prime(double t) const override {
        double th = theta();
        double x = th * t;
        if (std::fabs(x) > 0.5) return -th / (std::exp(x) - 1.0);
        if (std::fabs(x) < 1E-8) return 0.5 * th - 1.0 / t;
        double half = 0.5 * th;
        return half - half / std::tanh(half * t);
    }

    double generator_prime2(double t) const override {
        double th = theta();
        if (th == 0.0) return 1.0 / (t * t);
        double x = th * t;
        double ratio = x > 0.0 ? th / corehydro::numerics::expm1(-x)
                               : th / corehydro::numerics::expm1(x);
        return ratio * ratio * std::exp(-std::fabs(x));
    }

    double generator_prime_inverse(double t) const override {
        double th = theta();
        if (std::fabs(t) < 2.0 * std::fabs(th)) return std::log((t - th) / t) / th;
        if (th == 0.0) return -1.0 / t;
        return corehydro::numerics::log1p(-th / t) / th;
    }

    double pdf(double u, double v) const override { return std::exp(log_pdf(u, v)); }

    double log_pdf(double u, double v) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        double th = theta(), w = v;
        if (th == 0.0) return 0.0;
        if (th < 0.0) {
            th = -th;
            w = 1.0 - v;
        }
        return std::log(th) + std::log(-corehydro::numerics::expm1(-th)) - th * (u + w) -
               2.0 * log_d(th, u, w);
    }

    double cdf(double u, double v) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        double th = theta();
        if (th == 0.0) return u * v;
        double r = corehydro::numerics::expm1(-th * u) * corehydro::numerics::expm1(-th * v) /
                   corehydro::numerics::expm1(-th);
        if (th < 0.0 || r > -0.5) return -corehydro::numerics::log1p(r) / th;
        return -(log_d(th, u, v) - std::log(-corehydro::numerics::expm1(-th))) / th;
    }

    double conditional_cdf(double u, double v) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        if (v == 0.0) return 0.0;
        if (v == 1.0) return 1.0;
        double th = theta();
        if (th == 0.0) return v;
        if (th > 0.0)
            return std::exp(-th * u + std::log(-corehydro::numerics::expm1(-th * v)) -
                            log_d(th, u, v));
        double eu = corehydro::numerics::expm1(-th * u);
        double ev = corehydro::numerics::expm1(-th * v);
        return (1.0 + eu) * ev / (corehydro::numerics::expm1(-th) + eu * ev);
    }

    double inverse_conditional_cdf(double u, double t) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        double th = theta();
        if (th == 0.0) return t;
        if (th < 0.0)
            return corehydro::numerics::log1p(
                       t * corehydro::numerics::expm1(-th) /
                       (1.0 + (1.0 - t) * corehydro::numerics::expm1(-th * u))) /
                   -th;
        double denominator = t + (1.0 - t) * std::exp(-th * u);
        double r = t * corehydro::numerics::expm1(-th) / denominator;
        if (r > -0.5) return -corehydro::numerics::log1p(r) / th;
        return -(-th * u + std::log((1.0 - t) + t * std::exp(-th * (1.0 - u))) -
                 std::log(denominator)) /
               th;
    }

    std::array<double, 2> inverse_cdf(double u, double v) const override {
        return {u, inverse_conditional_cdf(u, v)};
    }

    // Gets the upper tail dependence coefficient lambda_U = 0. The Frank copula has no tail
    // dependence.
    double upper_tail_dependence() const override { return 0.0; }

    // Gets the lower tail dependence coefficient lambda_L = 0. The Frank copula has no tail
    // dependence.
    double lower_tail_dependence() const override { return 0.0; }

    std::unique_ptr<BivariateCopula> clone() const override {
        return std::make_unique<FrankCopula>(theta(), clone_marginal(marginal_distribution_x),
                                              clone_marginal(marginal_distribution_y));
    }

    static double kendalls_tau_from_theta(double theta_value) {
        if (theta_value == 0.0 || !std::isfinite(theta_value))
            throw std::out_of_range(
                "The dependency parameter theta must be finite and non-zero.");
        return 1.0 - 4.0 / theta_value *
                         (1.0 - corehydro::numerics::math::special::debye_function_order_one(
                                    theta_value));
    }

    void set_theta_from_tau(const std::vector<double>& sample_data_x,
                            const std::vector<double>& sample_data_y) {
        double tau = corehydro::numerics::data::kendalls_tau(sample_data_x, sample_data_y);
        if (std::fabs(tau) > kendalls_tau_from_theta(100.0))
            throw std::invalid_argument(
                "For the Frank copula, tau is outside the fitting range [-0.96065, 0.96065].");
        double near_independence = tau > 0.0 ? 0.001 : -0.001;
        if (std::fabs(tau) <= std::fabs(kendalls_tau_from_theta(near_independence))) {
            set_theta(near_independence);
            return;
        }
        double lower = tau > 0.0 ? 0.001 : -100.0;
        double upper = tau > 0.0 ? 100.0 : -0.001;
        set_theta(corehydro::numerics::math::rootfinding::solve(
            [tau](double value) { return kendalls_tau_from_theta(value) - tau; }, lower,
            upper));
    }

    math::linalg::Matrix2D parameter_constraints(const std::vector<double>& sample_data_x,
                                                  const std::vector<double>& sample_data_y) const override {
        double tau = corehydro::numerics::data::kendalls_tau(sample_data_x, sample_data_y);
        double L = tau > 0.0 ? 0.001 : -100.0;
        double U = tau > 0.0 ? 100.0 : -0.001;
        return {{L, U}};
    }

   private:
    struct ThetaTerms {
        double theta;
        double inverse_theta;
        double exp_minus_one;
        double inverse_exp_minus_one;
        double exp_val;
        double two_minus_exp;
        double generator_cut;
        double inverse_cut;

        explicit ThetaTerms(double th)
            : theta(th),
              inverse_theta(1.0 / th),
              exp_minus_one(corehydro::numerics::expm1(-th)),
              inverse_exp_minus_one(1.0 / exp_minus_one),
              exp_val(std::exp(-th)),
              two_minus_exp(1.0 - exp_minus_one),
              generator_cut(-corehydro::numerics::log1p(0.5 * exp_minus_one) / th),
              inverse_cut(-exp_minus_one > 0.5 ? std::log(-2.0 * exp_minus_one) : -kInf) {}
    };

    const ThetaTerms& get_theta_terms(double th) const {
        if (!theta_terms_.has_value() || theta_terms_->theta != th) {
            theta_terms_.emplace(th);
        }
        return *theta_terms_;
    }

    static double log_d(double th, double u, double w) {
        double low = std::min(u, w), high = std::max(u, w);
        return -th * low +
               std::log(-corehydro::numerics::expm1(-th * (1.0 - low)) +
                        std::exp(-th * (high - low)) * -corehydro::numerics::expm1(-th * low));
    }

    mutable std::optional<ThetaTerms> theta_terms_;
};

}  // namespace corehydro::numerics::distributions::copulas
