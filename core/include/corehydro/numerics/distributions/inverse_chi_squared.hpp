// ported from: Numerics/Distributions/Univariate/InverseChiSquared.cs @ f97fb00
//
// Scaled Inverse Chi-Squared distribution with degrees of freedom nu and scale tau^2 (stored
// in sigma_). Mirrors the C# source method-for-method. No estimation interfaces upstream.
// CDF = UpperIncomplete(nu/2, nu*sigma/(2x)); InverseCDF = nu*sigma / (2*InverseUpperIncomplete(nu/2, p)).
// Re-audited against v2.1.4's "Harden distribution parameter validation" wave: C#'s
// SetParameters assigns the backing fields directly then validates once from the raw
// (unrounded) `parameters[0]`/`parameters[1]`, and ValidateParameters now rejects
// NaN/Infinity in the degrees-of-freedom parameter explicitly (previously only `< 1.0d`,
// which is false for both NaN and +Infinity -- the old check silently accepted them).
// set_parameters below mirrors this: sigma_ is always assigned; dof_ is assigned via a
// UB-safe guarded truncation (`static_cast<int>` of a non-finite double is undefined
// behavior in C++, unlike C#'s merely-unspecified int cast); parameters_valid_ is computed
// from the RAW `dof` double (matching C#'s parameters[0]-based check) so NaN/Infinity are
// rejected regardless of what the truncated int would have been.
#pragma once
#include <string>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/distributions/base/gamma_distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

namespace sf_ics = corehydro::numerics::math::special;

class InverseChiSquared : public UnivariateDistributionBase {
   public:
    using UnivariateDistributionBase::pdf;
    using UnivariateDistributionBase::cdf;
    using UnivariateDistributionBase::ccdf;
    using UnivariateDistributionBase::log_pdf;
    using UnivariateDistributionBase::log_cdf;
    using UnivariateDistributionBase::log_ccdf;
    using UnivariateDistributionBase::inverse_cdf;
    using UnivariateDistributionBase::inverse_ccdf;

    // Constructs an Inverse Chi-Squared distribution with 10 degrees of freedom and sigma = 1.
    InverseChiSquared() { set_parameters(10.0, 1.0); }

    // Constructs an Inverse Chi-Squared distribution with given degrees of freedom and scale sigma.
    InverseChiSquared(int degrees_of_freedom, double scale) {
        set_parameters(static_cast<double>(degrees_of_freedom), scale);
    }

    int    degrees_of_freedom() const { return dof_; }
    double sigma()              const { return sigma_; }
    // Precision = 1/sigma^2
    double precision()          const { return 1.0 / (sigma_ * sigma_); }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::InverseChiSquared;
    }
    int number_of_parameters() const override { return 2; }
    std::vector<double> get_parameters() const override {
        return {static_cast<double>(dof_), sigma_};
    }

    void set_parameters(double dof, double sigma) {
        // Guard the truncating cast: static_cast<int> of a non-finite or out-of-range double is
        // undefined behavior. Leave dof_ unchanged when dof is invalid (parameters_valid_ below
        // will be false either way).
        const bool in_range = std::isfinite(dof) &&
                              dof >= static_cast<double>(std::numeric_limits<int>::min()) &&
                              dof <= static_cast<double>(std::numeric_limits<int>::max());
        dof_   = in_range ? static_cast<int>(dof) : dof_;
        sigma_ = sigma;
        parameters_valid_ = in_range && validate(dof_, sigma_);
    }
    void set_parameters(const std::vector<double>& p) override {
        if (p.size() != 2)
            throw std::invalid_argument("InverseChiSquared requires exactly 2 parameters.");
        set_parameters(p[0], p[1]);
    }

    // --- Moments / support ---
    double mean() const override {
        if (dof_ <= 2) return std::numeric_limits<double>::quiet_NaN();
        double v = static_cast<double>(dof_);
        return v * sigma_ / (v - 2.0);
    }

    double median() const override { return inverse_cdf(0.5); }

    double mode() const override {
        double v = static_cast<double>(dof_);
        return v * sigma_ / (v + 2.0);
    }

    double standard_deviation() const override {
        if (dof_ <= 4) return std::numeric_limits<double>::quiet_NaN();
        double v = static_cast<double>(dof_);
        double t2 = sigma_;
        return std::sqrt(2.0 * v * v * t2 * t2 / ((v - 2.0) * (v - 2.0) * (v - 4.0)));
    }

    double skewness() const override {
        if (dof_ <= 6) return std::numeric_limits<double>::quiet_NaN();
        double v = static_cast<double>(dof_);
        return 4.0 / (v - 6.0) * std::sqrt(2.0 * (v - 4.0));
    }

    double kurtosis() const override {
        if (dof_ <= 8) return std::numeric_limits<double>::quiet_NaN();
        double v = static_cast<double>(dof_);
        return 3.0 + 12.0 * (5.0 * v - 22.0) / ((v - 6.0) * (v - 8.0));
    }

    double minimum() const override { return 0.0; }
    double maximum() const override { return kInf; }

    // --- Distribution functions ---
    double pdf(double x) const override { return std::exp(log_pdf(x)); }

    double log_pdf(double x) const override {
        if (!parameters_valid_) throw std::invalid_argument("InverseChiSquared: invalid parameters");
        if (x <= minimum() || x == kInf) return -kInf;
        const double v = static_cast<double>(dof_);
        const double t2 = sigma_;
        const double scale = v * t2 / 2.0;
        const double y = scale / x;
        if (y == kInf) return -kInf;
        // When the scaled variate underflows, exp(-y) is one and the power-law tail remains.
        if (y == 0.0)
            return v / 2.0 * std::log(scale) - sf_ics::log_gamma(v / 2.0) -
                   (v / 2.0 + 1.0) * std::log(x);
        return distribution_numerics::gamma_log_density(v / 2.0, y) + std::log(y) - std::log(x);
    }

    double cdf(double x) const override {
        if (!parameters_valid_) throw std::invalid_argument("InverseChiSquared: invalid parameters");
        if (x <= minimum()) return 0.0;
        double v  = static_cast<double>(dof_);
        double t2 = sigma_;
        return sf_ics::upper_incomplete(v / 2.0, v * t2 / (2.0 * x));
    }

    double log_cdf(double x) const override {
        if (!parameters_valid_) throw std::invalid_argument("InverseChiSquared: invalid parameters");
        if (x <= minimum()) return -kInf;
        if (x >= maximum()) return 0.0;
        const double v = static_cast<double>(dof_);
        const double y = v * sigma_ / (2.0 * x);
        return y == 0.0 ? corehydro::numerics::log1mexp(log_ccdf(x))
                        : distribution_numerics::gamma_log_survival(v / 2.0, y);
    }

    double ccdf(double x) const override { return std::exp(log_ccdf(x)); }

    double log_ccdf(double x) const override {
        if (!parameters_valid_) throw std::invalid_argument("InverseChiSquared: invalid parameters");
        if (x <= minimum()) return 0.0;
        if (x >= maximum()) return -kInf;
        const double v = static_cast<double>(dof_);
        const double scale = v * sigma_ / 2.0;
        const double y = v * sigma_ / (2.0 * x);
        // When the scaled variate underflows, P(a, y) = y^a / Gamma(a + 1).
        return y == 0.0 ? v / 2.0 * (std::log(scale) - std::log(x)) -
                              sf_ics::log_gamma_one_plus(v / 2.0)
                        : distribution_numerics::gamma_log_cdf(v / 2.0, y);
    }

    double inverse_cdf(double probability) const override {
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        if (!parameters_valid_) throw std::invalid_argument("InverseChiSquared: invalid parameters");
        double v  = static_cast<double>(dof_);
        double t2 = sigma_;
        return v * t2 / (2.0 * sf_ics::inverse_upper_incomplete(v / 2.0, probability));
    }

    // --- Parameter display names (X1; C# InverseChiSquared.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Degrees of Freedom (\xCE\xBD)", "Scale (\xCF\x83)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"\xCE\xBD", "\xCF\x83"};
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<InverseChiSquared>(dof_, sigma_);
    }

   private:
    static bool validate(int dof, double sigma) {
        if (dof < 1) return false;
        if (std::isnan(sigma) || std::isinf(sigma) || sigma <= 0.0) return false;
        return true;
    }

    int    dof_   = 10;
    double sigma_ = 1.0;
};

}  // namespace corehydro::numerics::distributions
