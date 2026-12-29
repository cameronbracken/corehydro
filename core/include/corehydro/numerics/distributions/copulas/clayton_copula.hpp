// ported from: Numerics/Distributions/Bivariate Copulas/ClaytonCopula.cs @ f97fb00
//
// The Clayton copula. theta in [-1, +inf); closed-form CDF/InverseCDF (overriding
// ArchimedeanCopula's generic Genest-1986 forms, which PDF still uses via virtual CDF
// dispatch). set_theta_from_tau is the method-of-moments fit: theta = 2*tau/(1-tau),
// Kendall's tau closed form for Clayton (not part of the shared BivariateCopula API --
// C# does not declare it on IBivariateCopula/IArchimedeanCopula either, it is a member of
// the concrete ClaytonCopula class only; the fixture/glue "tau" fit mode therefore
// dynamic_casts to ClaytonCopula, mirroring how the C# BivariateCopulaEstimation test flow
// calls `copula.SetThetaFromTau(...)` directly on a concrete ClaytonCopula, not through
// BivariateCopulaEstimation.Estimate).
//
// ClaytonCopula does NOT override ValidateParameter, so it inherits ArchimedeanCopula's
// (NaN/Inf-first, then range-checked) validate_parameter directly -- including the v2.1.4 fix
// that makes ParametersValid report true for an in-range theta (previously always false; see
// archimedean_copula.hpp / docs/upstream-csharp-issues.md). Clone() deep-copies attached
// marginals via BivariateCopula::clone_marginal (v2.1.4, Task 8).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "corehydro/numerics/data/correlation.hpp"
#include "corehydro/numerics/distributions/copulas/base/archimedean_copula.hpp"
#include "corehydro/numerics/distributions/copulas/base/copula_type.hpp"
#include "corehydro/numerics/math/special/beta.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions::copulas {

class ClaytonCopula : public ArchimedeanCopula {
   public:
    // Constructs a Clayton copula with a dependency theta = 2.
    ClaytonCopula() { set_theta(2.0); }

    // Constructs a Clayton copula with a specified theta.
    explicit ClaytonCopula(double theta) { set_theta(theta); }

    // Constructs a Clayton copula with a specified theta and marginal distributions.
    ClaytonCopula(double theta, std::shared_ptr<UnivariateDistributionBase> marginal_distribution_x_,
                  std::shared_ptr<UnivariateDistributionBase> marginal_distribution_y_) {
        set_theta(theta);
        marginal_distribution_x = std::move(marginal_distribution_x_);
        marginal_distribution_y = std::move(marginal_distribution_y_);
    }

    CopulaType type() const override { return CopulaType::Clayton; }

    double theta_minimum() const override { return -1.0; }
    double theta_maximum() const override { return std::numeric_limits<double>::infinity(); }

    using BivariateCopula::pdf;
    using BivariateCopula::cdf;
    using BivariateCopula::conditional_cdf;
    using BivariateCopula::inverse_conditional_cdf;

    // Nelsen (2006, Table 4.1) rescaled generator family: phi(t) = (t^(-theta) - 1) / theta.
    double generator(double t) const override {
        double th = theta();
        double log_t = std::log(t);
        if (th == 0.0) return -log_t;
        double x = -th * log_t;
        return corehydro::numerics::expm1(x) / th;
    }

    double generator_inverse(double t) const override {
        double th = theta();
        if (th == 0.0) return std::exp(-t);
        double y = th * t;
        if (y < -0.5) {
            double sum = (1.0 + y) + math::special::beta::product_error(th, t, y);
            return sum > 0.0 ? std::exp(-std::log(sum) / th) : 0.0;
        }
        if (!(y > -1.0)) return std::numeric_limits<double>::quiet_NaN();
        return std::exp(-corehydro::numerics::log1p(y) / th);
    }

    double generator_prime(double t) const override {
        return -std::pow(t, -theta() - 1.0);
    }

    double generator_prime2(double t) const override {
        return (theta() + 1.0) * std::pow(t, -theta() - 2.0);
    }

    double generator_prime_inverse(double t) const override {
        return std::pow(-t, -1.0 / (theta() + 1.0));
    }

    double cdf(double u, double v) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        double th = theta();
        if (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) {
            if (th == 0.0) return u * v;
            if (u == 0.0 || v == 0.0) return 0.0;
            return std::exp(-log_s(-th * std::log(u), -th * std::log(v)) / th);
        }
        return std::pow(std::max(std::pow(u, -th) + std::pow(v, -th) - 1.0, 0.0), -1.0 / th);
    }

    double pdf(double u, double v) const override {
        if (theta() == 0.0 && u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) {
            if (!parameters_valid()) validate_parameter(theta(), true);
            return 1.0;
        }
        if (!(u > 0.0 && u < 1.0 && v > 0.0 && v < 1.0)) return ArchimedeanCopula::pdf(u, v);
        return std::exp(log_pdf(u, v));
    }

    double log_pdf(double u, double v) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        if (theta() == 0.0 && u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) return 0.0;
        if (!(u > 0.0 && u < 1.0 && v > 0.0 && v < 1.0)) return ArchimedeanCopula::log_pdf(u, v);
        double th = theta();
        double log_u = std::log(u), log_v = std::log(v);
        double ls = log_s(-th * log_u, -th * log_v);
        if (std::isinf(ls) && ls < 0.0) return -kInf;
        return corehydro::numerics::log1p(th) - (th + 1.0) * (log_u + log_v) - 2.0 * ls - ls / th;
    }

    double conditional_cdf(double u, double v) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        if (v == 0.0) return 0.0;
        if (v == 1.0) return 1.0;
        double th = theta();
        if (th == 0.0) return v;
        if (!(u > 0.0 && u < 1.0 && v > 0.0 && v < 1.0))
            return ArchimedeanCopula::conditional_cdf(u, v);
        double log_u = std::log(u);
        double ls = log_s(-th * log_u, -th * std::log(v));
        if (std::isinf(ls) && ls < 0.0) return 0.0;
        return std::exp(-(th + 1.0) * log_u - ls - ls / th);
    }

    double inverse_conditional_cdf(double u, double t) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        if (t == 1.0) return 1.0;
        double th = theta();
        if (th == 0.0) return t;
        if (!(u >= 0.0 && u <= 1.0 && t >= 0.0 && t <= 1.0))
            return std::pow(std::pow(u, -th) * (std::pow(t, -th / (th + 1.0)) - 1.0) + 1.0,
                            -1.0 / th);
        double a = -th * std::log(u);
        double c = -th / (th + 1.0) * std::log(t);
        double e = corehydro::numerics::expm1(c);
        double log_val;
        double z = e > 0.0 ? a + std::log(e) : -kInf;
        if (z > 0.0)
            log_val = z + corehydro::numerics::log1p(std::exp(-z));
        else if (a < 700.0 && !(th < 0.0 && std::exp(a) * e < -0.5))
            log_val = corehydro::numerics::log1p(std::exp(a) * e);
        else if (th < 0.0)
            log_val = std::log(-corehydro::numerics::expm1(a) + std::exp(a + c));
        else
            log_val = corehydro::numerics::log1p(std::exp(z));
        return std::exp(-log_val / th);
    }

    std::array<double, 2> inverse_cdf(double u, double v) const override {
        return {u, inverse_conditional_cdf(u, v)};
    }

    // Gets the upper tail dependence coefficient lambda_U = 0. The Clayton copula has no
    // upper tail dependence.
    double upper_tail_dependence() const override { return 0.0; }

    // Gets the lower tail dependence coefficient lambda_L = 2^(-1/theta).
    double lower_tail_dependence() const override {
        if (theta() <= 0.0) return 0.0;
        return std::pow(2.0, -1.0 / theta());
    }

    std::unique_ptr<BivariateCopula> clone() const override {
        return std::make_unique<ClaytonCopula>(theta(), clone_marginal(marginal_distribution_x),
                                                clone_marginal(marginal_distribution_y));
    }

    // Estimates the dependency parameter using the method of moments.
    void set_theta_from_tau(const std::vector<double>& sample_data_x,
                             const std::vector<double>& sample_data_y) {
        double tau = corehydro::numerics::data::kendalls_tau(sample_data_x, sample_data_y);
        set_theta((2.0 * tau) / (1.0 - tau));
    }

    math::linalg::Matrix2D parameter_constraints(const std::vector<double>&,
                                                  const std::vector<double>&) const override {
        return {{-1.0, 100.0}};
    }

   private:
    // Returns ln S for S = u^(-theta) + v^(-theta) - 1, given a = -theta*ln u and
    // b = -theta*ln v; -inf where S <= 0.
    static double log_s(double a, double b) {
        double m = std::max(a, b), n = std::min(a, b);
        if (m > 1.0) return m + std::log(std::exp(a - m) + std::exp(b - m) - std::exp(-m));
        if (n >= -0.5)
            return corehydro::numerics::log1p(corehydro::numerics::expm1(a) +
                                              corehydro::numerics::expm1(b));
        double s = std::exp(n) + corehydro::numerics::expm1(m);
        return s > 0.0 ? std::log(s) : -kInf;
    }
};

}  // namespace corehydro::numerics::distributions::copulas
