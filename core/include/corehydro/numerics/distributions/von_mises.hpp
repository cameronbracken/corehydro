// ported from: Numerics/Distributions/Univariate/VonMises.cs @ f97fb00
//
// The von Mises distribution for circular data.
// Parameters: mu (mean direction, in radians, in [-pi, pi]) and
//             kappa (concentration, >= 0).
// v2.3.0 sync (@ f97fb00): switches standard_deviation/mle/pdf/cdf to scaled Bessel
// bessel::i0e/i1e with half-angle kernel exp(-2*kappa*sin^2((x-mu)/2)), split-breakpoint
// AGK cdf with c = min(kappa, 700) and w = 8 / sqrt(max(kappa, 1)), mle validation
// (count < 2, non-finite, constant / rBar >= 1), Best-Fisher GenerateRandomValues,
// and IBootstrappable.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/distributions/base/distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/i_bootstrappable.hpp"
#include "corehydro/numerics/distributions/base/i_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/math/integration/adaptive_gauss_kronrod.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"
#include "corehydro/numerics/math/special/bessel.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

class VonMises : public UnivariateDistributionBase,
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

    // Constructs a von Mises distribution with mu = 0 and kappa = 1.
    VonMises() { set_parameters(0.0, 1.0); }

    // Constructs a von Mises distribution with given mu and kappa.
    VonMises(double mu, double kappa) { set_parameters(mu, kappa); }

    double mu() const { return mu_; }
    double kappa() const { return kappa_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::VonMises;
    }
    int number_of_parameters() const override { return 2; }
    std::vector<double> get_parameters() const override { return {mu_, kappa_}; }

    void set_parameters(double mu, double kappa) {
        mu_ = mu;
        kappa_ = kappa;
        parameters_valid_ = validate(mu, kappa);
    }
    void set_parameters(const std::vector<double>& p) override {
        require_parameter_count(p);
        set_parameters(p[0], p[1]);
    }

    // --- Moments / support ---
    double mean() const override { return mu_; }
    double median() const override { return mu_; }
    double mode() const override { return mu_; }

    // Square root of circular variance: sqrt(1 - I1e(kappa) / I0e(kappa)).
    double standard_deviation() const override {
        return std::sqrt(1.0 -
                         math::special::bessel::i1e(kappa_) / math::special::bessel::i0e(kappa_));
    }

    double skewness() const override { return 0.0; }

    // Circular kurtosis is not directly comparable to linear kurtosis (C# returns NaN).
    double kurtosis() const override { return kNaN; }

    double minimum() const override { return -kPi; }
    double maximum() const override { return kPi; }

    // --- Distribution functions ---
    double pdf(double x) const override {
        if (!parameters_valid_)
            throw std::out_of_range("VonMises: invalid parameters");
        if (x < -kPi || x > kPi) return 0.0;
        double half_angle = std::sin(0.5 * (x - mu_));
        return std::exp(-2.0 * kappa_ * half_angle * half_angle) /
               (2.0 * kPi * math::special::bessel::i0e(kappa_));
    }

    // CDF via split-breakpoint AdaptiveGaussKronrod integration from -pi to x.
    double cdf(double x) const override {
        if (!parameters_valid_)
            throw std::out_of_range("VonMises: invalid parameters");
        if (x <= -kPi) return 0.0;
        if (x >= kPi) return 1.0;

        double c = std::min(kappa_, 700.0);
        double mu = mu_;
        double kappa = kappa_;
        auto kernel = [mu, kappa, c](double t) {
            double s = std::sin(0.5 * (t - mu));
            return std::exp(c - 2.0 * kappa * s * s);
        };
        double w = 8.0 / std::sqrt(std::max(kappa_, 1.0));
        double lower = -kPi;
        double integral = 0.0;
        const double breakpoints[4] = {mu_ - w, mu_, mu_ + w, x};
        for (double breakpoint : breakpoints) {
            if (breakpoint <= lower || breakpoint > x) continue;
            math::integration::AdaptiveGaussKronrod integrator(kernel, lower, breakpoint);
            integrator.integrate();
            integral += integrator.result();
            lower = breakpoint;
        }
        return integral / (2.0 * kPi * math::special::bessel::i0e(kappa_) * std::exp(c));
    }

    // InverseCDF via Brent's method on CDF (mirrors C# InverseCDF).
    double inverse_cdf(double probability) const override {
        if (probability < 0.0 || probability > 1.0)
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        if (!parameters_valid_)
            throw std::out_of_range("VonMises: invalid parameters");
        auto f = [this, probability](double x) { return cdf(x) - probability; };
        return math::rootfinding::solve(f, -kPi, kPi);
    }

    // Generates random values using Best and Fisher (1979) algorithm.
    std::vector<double> generate_random_values(int sample_size, int seed = -1) const override {
        if (!parameters_valid_)
            throw std::out_of_range("VonMises: invalid parameters");
        if (sample_size < 0)
            throw std::out_of_range("Sample size must be non-negative.");

        sampling::MersenneTwister rng =
            seed < 0 ? sampling::MersenneTwister()
                     : sampling::MersenneTwister(static_cast<std::uint32_t>(seed));
        std::vector<double> values(static_cast<std::size_t>(sample_size));

        if (kappa_ < 1e-10) {
            for (int i = 0; i < sample_size; ++i)
                values[static_cast<std::size_t>(i)] = -kPi + 2.0 * kPi * rng.next_double();
            return values;
        }

        double tau = 1.0 + std::sqrt(1.0 + 4.0 * kappa_ * kappa_);
        double rho = (tau - std::sqrt(2.0 * tau)) / (2.0 * kappa_);
        double r = (1.0 + rho * rho) / (2.0 * rho);

        for (int i = 0; i < sample_size; ++i) {
            double f = 0.0, c = 0.0;
            while (true) {
                double u1 = rng.next_double();
                double z = std::cos(kPi * u1);
                f = (1.0 + r * z) / (r + z);
                c = kappa_ * (r - f);

                double u2 = rng.next_double();
                if (c * (2.0 - c) > u2 || std::log(c / u2) + 1.0 >= c) break;
            }

            double u3 = rng.next_double();
            double theta = (u3 > 0.5 ? 1.0 : -1.0) * std::acos(f) + mu_;
            theta = std::fmod(std::fmod(theta + kPi, 2.0 * kPi) + 2.0 * kPi, 2.0 * kPi) - kPi;
            values[static_cast<std::size_t>(i)] = theta;
        }
        return values;
    }

    // --- Parameter display names (X1; C# VonMises.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Mean Direction (\xCE\xBC)", "Concentration (\xCE\xBA)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"\xCE\xBC", "\xCE\xBA"};
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<VonMises>(mu_, kappa_);
    }

    // --- Estimation (MLE only; C# throws NotImplementedException for other methods) ---
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        if (method != ParameterEstimationMethod::MaximumLikelihood) {
            throw std::logic_error(
                "VonMises: only MaximumLikelihood estimation is implemented");
        }
        set_parameters(mle(sample));
    }

    std::unique_ptr<UnivariateDistributionBase> bootstrap(ParameterEstimationMethod method,
                                                          int sample_size,
                                                          int seed = -1) const override {
        auto new_distribution = std::make_unique<VonMises>(mu_, kappa_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

    // GetParameterConstraints mirrors C#: initialVals from MLE; bounds [-pi, pi] x [0, upper].
    void get_parameter_constraints(const std::vector<double>& sample,
                                   std::vector<double>& initials,
                                   std::vector<double>& lowers,
                                   std::vector<double>& uppers) const override {
        initials = mle(sample);
        lowers = {-kPi, 0.0};
        double kappa_upper = std::max(initials[1] * 10.0, 100.0);
        uppers = {kPi, kappa_upper};
    }

    // MLE: closed-form for mu (circular mean), Newton-Raphson for kappa using scaled Bessel.
    std::vector<double> mle(const std::vector<double>& sample) const {
        if (sample.size() < 2)
            throw distribution_numerics::SampleValidationError(
                "At least two observations are required to estimate the von Mises distribution.");

        double sum_sin = 0.0, sum_cos = 0.0;
        bool distinct = false;
        for (std::size_t i = 0; i < sample.size(); ++i) {
            if (!is_finite(sample[i]))
                throw distribution_numerics::SampleValidationError("Observations must be finite.");
            distinct = distinct || (sample[i] != sample[0]);
            sum_sin += std::sin(sample[i]);
            sum_cos += std::cos(sample[i]);
        }
        double n = static_cast<double>(sample.size());
        double mu = std::atan2(sum_sin, sum_cos);

        double r_bar = std::sqrt(sum_sin * sum_sin + sum_cos * sum_cos) / n;
        if (!distinct || r_bar >= 1.0)
            throw std::invalid_argument(
                "The sample has no angular dispersion (mean resultant length of one), so the "
                "maximum likelihood concentration kappa is unbounded.");

        double kappa;
        if (r_bar < 0.53) {
            kappa = 2.0 * r_bar + r_bar * r_bar * r_bar + (5.0 / 6.0) * std::pow(r_bar, 5.0);
        } else if (r_bar < 0.85) {
            kappa = -0.4 + 1.39 * r_bar + 0.43 / (1.0 - r_bar);
        } else {
            kappa = 1.0 / (r_bar * r_bar * r_bar - 4.0 * r_bar * r_bar + 3.0 * r_bar);
        }

        if (r_bar > 0.0 && r_bar < 1.0) {
            for (int i = 0; i < 20; ++i) {
                double a = math::special::bessel::i1e(kappa) / math::special::bessel::i0e(kappa);
                double a_prime = 1.0 - a * a - a / kappa;
                if (std::fabs(a_prime) < 1e-30) break;
                double delta = (a - r_bar) / a_prime;
                kappa -= delta;
                if (kappa < 0.0) kappa = kDoubleMachineEpsilon;
                if (std::fabs(delta) < 1e-12) break;
            }
        } else {
            kappa = 0.0;
        }

        return {mu, kappa};
    }

   private:
    static bool validate(double mu, double kappa) {
        if (std::isnan(mu) || std::isinf(mu)) return false;
        if (mu < -kPi || mu > kPi) return false;
        if (std::isnan(kappa) || std::isinf(kappa) || kappa < 0.0) return false;
        return true;
    }

    double mu_ = 0.0;
    double kappa_ = 1.0;
};

}  // namespace corehydro::numerics::distributions
