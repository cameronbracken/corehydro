// ported from: Numerics/Distributions/Bivariate Copulas/Base/ArchimedeanCopula.cs @ f97fb00
//
// Abstract base for every Archimedean copula (Clayton, AMH, Frank, Gumbel, Joe). Folds
// IArchimedeanCopula's members directly into the base, matching the IBivariateCopula/
// BivariateCopula precedent. Declares the five generator-function pure virtuals and
// promotes the shared 1-parameter plumbing (NumberOfCopulaParameters/GetCopulaParameters/
// SetCopulaParameters/ValidateParameter) plus the generic Genest et al. 1986 PDF/CDF/
// InverseCDF built from the generator alone -- concrete copulas that have a closed form
// (e.g. Clayton's CDF/InverseCDF) override just those methods; PDF still resolves through
// the generic formula here via virtual dispatch on the (possibly overridden) CDF.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/numerics/distributions/copulas/base/bivariate_copula.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions::copulas {

class ArchimedeanCopula : public BivariateCopula {
   public:
    // The generator function of the copula.
    virtual double generator(double t) const = 0;
    // The first derivative of the generator function.
    virtual double generator_prime(double t) const = 0;
    // The second derivative of the generator function.
    virtual double generator_prime2(double t) const = 0;
    // The inverse of the generator function.
    virtual double generator_inverse(double t) const = 0;
    // The inverse of the first derivative of the generator function.
    virtual double generator_prime_inverse(double t) const = 0;

    int number_of_copula_parameters() const override { return 1; }
    std::vector<double> get_copula_parameters() const override { return {theta()}; }
    void set_copula_parameters(const std::vector<double>& parameters) override {
        if (parameters.size() != 1)
            throw std::invalid_argument("Archimedean copula requires exactly 1 parameter (theta).");
        set_theta(parameters[0]);
    }

    // NOTE (upstream bug, RESOLVED in Numerics v2.1.4 / 2a0357a -- see
    // docs/upstream-csharp-issues.md): the C# ArchimedeanCopula.ValidateParameter final branch
    // used to do `return new ArgumentOutOfRangeException(nameof(Theta), "Parameter is
    // valid");` instead of `return null;` -- i.e. it constructed and returned a NON-NULL
    // exception object even when theta WAS in range. Because BivariateCopula.Theta's setter is
    // `_parametersValid = ValidateParameter(value, false) is null;`, this left `ParametersValid`
    // unconditionally FALSE for every Archimedean-derived copula that does not override this
    // method (Clayton, Gumbel, Joe -- AMH and Frank each carry their own always-correct
    // override, see amh_copula.hpp/frank_copula.hpp). v2.1.4 fixed the final branch to
    // `return null;`, flipping ParametersValid from false to true for every in-range
    // Clayton/Gumbel/Joe instance (Task 8; see fixtures/distributions/copulas/*.json's
    // `parameters_valid` cases). This never affected PDF/CDF/InverseCDF or any fit (the branch
    // below never threw for a valid theta either before or after the fix) -- only the
    // ParametersValid getter's return value changed.
    //
    // v2.1.4 also added a NaN/Inf check ahead of the range check (mirrored below): theta must
    // be finite before it is compared against theta_minimum()/theta_maximum() at all.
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

    // The Genest et al. (1986) copula density: c(u,v) = -psi''(C(u,v)) psi'(u) psi'(v) /
    // psi'(C(u,v))^3, where psi is the generator. C(u,v) resolves through the (possibly
    // overridden) virtual cdf(), so a concrete class with a closed-form CDF (e.g. Clayton)
    // still gets a consistent PDF here without overriding PDF itself.
    double pdf(double u, double v) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        double num = -generator_prime2(cdf(u, v)) * generator_prime(u) * generator_prime(v);
        double den = std::pow(generator_prime(cdf(u, v)), 3.0);
        return num / den;
    }

    double cdf(double u, double v) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        return generator_inverse(generator(u) + generator(v));
    }

    double conditional_cdf(double u, double v) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        if (v == 0.0) return 0.0;
        if (v == 1.0) return 1.0;
        return generator_prime(u) / generator_prime(cdf(u, v));
    }

    // Genest et al. 1986 conditional-sampling inverse:
    // 1) s = psi'(u) / v; w = (psi')^-1(s).
    // 2) v' = psi^-1(psi(w) - psi(u)).
    // 3) (u, v') is the simulated pair, preserving the dependence structure.
    double inverse_conditional_cdf(double u, double t) const override {
        if (!parameters_valid()) validate_parameter(theta(), true);
        double s = generator_prime(u) / t;
        double w = generator_prime_inverse(s);
        return generator_inverse(generator(w) - generator(u));
    }

    std::array<double, 2> inverse_cdf(double u, double v) const override {
        return {u, inverse_conditional_cdf(u, v)};
    }

   protected:
    // Solves g(z) = 0 for an increasing function g with a safeguarded Newton iteration.
    // g(z) returns std::pair<double, double>{value, slope}. Mirrors SolveIncreasing @ f97fb00.
    template <typename Func>
    static double solve_increasing(Func&& g, double start) {
        double lower = -kInf, upper = kInf;
        double z = start;
        for (int i = 0; i < 200; ++i) {
            auto [value, slope] = g(z);
            if (value == 0.0) return z;
            if (value < 0.0)
                lower = z;
            else
                upper = z;
            double next = z - value / slope;
            if (std::fabs(next - z) <= 4.4E-16 * std::max(1.0, std::fabs(next))) return next;
            if (!(next > lower && next < upper)) {
                if (std::isinf(lower))
                    next = std::max(z - 8.0, upper - 8.0);
                else if (std::isinf(upper))
                    next = std::min(z + 8.0, lower + 8.0);
                else
                    next = 0.5 * (lower + upper);
            }
            double tolerance = 4.4E-16 * std::max(1.0, std::fabs(next));
            if (std::fabs(next - z) <= tolerance || upper - lower <= tolerance) return next;
            z = next;
        }
        return z;
    }

    // Returns ln h(v|u), the log of conditional_cdf(u, v).
    virtual double log_conditional_cdf(double u, double v) const {
        return std::log(conditional_cdf(u, v));
    }

    // Returns ln h(v|u) and the density c(u, v) together for safeguarded Newton inversion.
    virtual double log_conditional_and_density(double u, double v, double& density) const {
        density = pdf(u, v);
        return log_conditional_cdf(u, v);
    }

    // Solves h(v|u) = t for v in (0, 1) with safeguarded Newton (derivative = density) and
    // full-precision Brent fallback. Mirrors InvertConditionalCDF @ f97fb00.
    double invert_conditional_cdf(double u, double t, double start) const {
        double lower = 0.0, upper = 1.0, v = start;
        bool upper_tail = t > 0.5;
        double complement = 1.0 - t;
        for (int i = 0; i < 100; ++i) {
            double density = 0.0;
            double log_h = log_conditional_and_density(u, v, density);
            double residual =
                upper_tail ? complement + corehydro::numerics::expm1(log_h) : std::exp(log_h) - t;
            if (residual == 0.0) return v;
            if (std::isnan(residual)) return std::numeric_limits<double>::quiet_NaN();
            if (residual < 0.0)
                lower = v;
            else
                upper = v;
            double next = v - residual / density;
            if (next > lower && next < upper) {
                if (std::fabs(next - v) <= 1E-9 * std::min(next, 1.0 - next)) return next;
            } else {
                next = lower > 0.0 && upper > 4.0 * lower
                           ? std::sqrt(lower * upper)
                           : (lower == 0.0 ? 0.25 * upper : 0.5 * (lower + upper));
            }
            if (upper - lower <= 2.2E-16 * upper) return next;
            v = next;
        }
        std::function<double(double)> residual_at;
        if (upper_tail) {
            residual_at = [this, u, complement](double x) {
                return complement + corehydro::numerics::expm1(log_conditional_cdf(u, x));
            };
        } else {
            residual_at = [this, u, t](double x) {
                return std::exp(log_conditional_cdf(u, x)) - t;
            };
        }
        return corehydro::numerics::math::rootfinding::solve(
            residual_at, lower, upper, 0.0,
            corehydro::numerics::math::rootfinding::kMinimumRelativeTolerance, 1000, false);
    }
};

}  // namespace corehydro::numerics::distributions::copulas
