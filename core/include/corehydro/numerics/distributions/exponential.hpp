// ported from: Numerics/Distributions/Univariate/Exponential.cs @ f97fb00
//
// The (two-parameter) Exponential distribution, location xi and scale alpha. Logic mirrors
// the C# source method-for-method. B4 adds QuantileGradient and the ConditionalMoments
// override for the Bulletin 17C GMM track.
#pragma once
#include <string>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/i_bootstrappable.hpp"
#include "corehydro/numerics/distributions/base/i_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_linear_moment_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_standard_error.hpp"
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/math/special/factorial.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

class Exponential : public UnivariateDistributionBase,
                    public IEstimation,
                    public ILinearMomentEstimation,
                    public IMaximumLikelihoodEstimation,
                    public IStandardError,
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

    Exponential() { set_parameters(100.0, 10.0); }
    Exponential(double location, double scale) { set_parameters(location, scale); }

    double xi() const { return xi_; }
    double alpha() const { return alpha_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::Exponential;
    }
    int number_of_parameters() const override { return 2; }
    std::vector<double> get_parameters() const override { return {xi_, alpha_}; }

    void set_parameters(double location, double scale) {
        xi_ = location;
        alpha_ = scale;
        parameters_valid_ = validate(location, scale);
    }
    void set_parameters(const std::vector<double>& p) override { require_parameter_count(p); set_parameters(p[0], p[1]); }

    // --- Moments / support ---
    double mean() const override { return xi_ + alpha_; }
    double median() const override { return xi_ - std::log(0.5) * alpha_; }
    double mode() const override { return xi_; }
    double standard_deviation() const override { return alpha_; }
    double skewness() const override { return 2.0; }
    double kurtosis() const override { return 9.0; }
    double minimum() const override { return xi_; }
    double maximum() const override { return kInf; }

    // --- Distribution functions ---
    double pdf(double x) const override { return std::exp(log_pdf(x)); }

    double log_pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("Exponential: invalid parameters");
        if (x < minimum() || x > maximum()) return -kInf;
        const double value = -std::log(alpha_) -
                             distribution_numerics::standardize(x, xi_, alpha_);
        return std::isnan(value) ? -kInf : value;
    }

    double cdf(double x) const override {
        if (x <= minimum()) return 0.0;
        if (x >= maximum()) return 1.0;
        return -std::expm1(-distribution_numerics::standardize(x, xi_, alpha_));
    }

    double log_cdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("Exponential: invalid parameters");
        if (x <= xi_) return -kInf;
        return corehydro::numerics::log1mexp(
            -distribution_numerics::standardize(x, xi_, alpha_));
    }

    double ccdf(double x) const override { return std::exp(log_ccdf(x)); }

    double log_ccdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("Exponential: invalid parameters");
        return x <= xi_ ? 0.0 : -distribution_numerics::standardize(x, xi_, alpha_);
    }

    double inverse_cdf(double probability) const override {
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        if (!parameters_valid_) throw std::out_of_range("Exponential: invalid parameters");
        const double unit_quantile = -std::log1p(-probability);
        const double displacement = alpha_ * unit_quantile;
        return std::isinf(displacement) && std::isfinite(unit_quantile)
                   ? alpha_ * (xi_ / alpha_ + unit_quantile)
                   : xi_ + displacement;
    }

    bool try_endpoint_tail_expansion(bool lower, double& power, double& log_power,
                                     double& log_coefficient) const override {
        if (!lower) return false;
        power = 1.0;
        log_power = 0.0;
        log_coefficient = -std::log(alpha_);
        return true;
    }

    // --- Parameter display names (X1; C# Exponential.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Location (\xCE\xBE)", "Scale (\xCE\xB1)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"\xCE\xBE", "\xCE\xB1"};
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<Exponential>(xi_, alpha_);
    }

    // --- Estimation ---
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        distribution_numerics::validate_sample(sample, 4);
        if (method == ParameterEstimationMethod::MethodOfMoments) {
            set_parameters(parameters_from_moments(data::product_moments(sample)));
        } else if (method == ParameterEstimationMethod::MethodOfLinearMoments) {
            set_parameters(parameters_from_linear_moments(data::linear_moments(sample)));
        } else {
            set_parameters(mle(sample));
        }
    }

    std::vector<double> parameters_from_moments(const std::vector<double>& moments) const {
        return {moments[0] - moments[1], moments[1]};
    }

    std::vector<double> parameters_from_linear_moments(
        const std::vector<double>& moments) const override {
        double L1 = moments[0], L2 = moments[1];
        double alpha = 2.0 * L2;
        double xi = L1 - alpha;
        return {xi, alpha};
    }

    std::vector<double> linear_moments_from_parameters(
        const std::vector<double>& parameters) const override {
        double xi = parameters[0], alpha = parameters[1];
        return {xi + alpha, 0.5 * alpha, 1.0 / 3.0, 1.0 / 6.0};
    }

    void get_parameter_constraints(const std::vector<double>& sample, std::vector<double>& initials,
                                   std::vector<double>& lowers,
                                   std::vector<double>& uppers) const override {
        distribution_numerics::validate_sample(sample, 4);
        auto constraints = distribution_numerics::prefer_legacy_constraints(
            [&]() { return legacy_parameter_constraints(sample); },
            [&]() { return robust_parameter_constraints(sample); });
        initials = std::move(std::get<0>(constraints));
        lowers = std::move(std::get<1>(constraints));
        uppers = std::move(std::get<2>(constraints));
    }

   private:
    distribution_numerics::Constraints legacy_parameter_constraints(
        const std::vector<double>& sample) const {
        auto moments = data::product_moments(sample);
        double N = static_cast<double>(sample.size());
        double min_data = *std::min_element(sample.begin(), sample.end());
        std::vector<double> initials = {
            (N * min_data - moments[0]) / (N - 1.0),
            N * (moments[0] - min_data) / (N - 1.0)};
        std::vector<double> lowers(2), uppers(2);
        if (initials[0] == 0.0) initials[0] = kDoubleMachineEpsilon;
        lowers[0] = initials[0] - std::pow(10.0, std::ceil(std::log10(std::fabs(initials[0]))));
        uppers[0] = min_data + kDoubleMachineEpsilon;
        lowers[1] = kDoubleMachineEpsilon;
        uppers[1] = std::pow(10.0, std::ceil(std::log10(initials[1]) + 1.0));
        if (initials[0] <= lowers[0] || initials[0] >= uppers[0])
            initials[0] = 0.5 * (lowers[0] + uppers[0]);
        if (initials[1] <= lowers[1] || initials[1] >= uppers[1])
            initials[1] = 0.5 * (lowers[1] + uppers[1]);
        return {initials, lowers, uppers};
    }

    distribution_numerics::Constraints robust_parameter_constraints(
        const std::vector<double>& sample) const {
        const double normalization = distribution_numerics::initialization_scale(sample);
        std::vector<double> normalized(sample.size());
        for (std::size_t i = 0; i < sample.size(); ++i)
            normalized[i] = sample[i] / normalization;
        const auto moments = data::product_moments(normalized);
        const auto [minimum_it, maximum_it] =
            std::minmax_element(sample.begin(), sample.end());
        const double unit_minimum = *minimum_it / normalization;
        const double n = static_cast<double>(sample.size());
        std::vector<double> initials = {
            (unit_minimum - (moments[0] - unit_minimum) / (n - 1.0)) * normalization,
            (n / (n - 1.0)) * (moments[0] - unit_minimum) * normalization};
        std::vector<double> lowers(2), uppers(2);
        distribution_numerics::location_parameter_bounds(
            initials[0], initials[1], *minimum_it, *maximum_it, true,
            lowers[0], uppers[0]);
        distribution_numerics::positive_parameter_bounds(
            initials[1], lowers[1], uppers[1]);
        return {initials, lowers, uppers};
    }

   public:
    std::vector<double> mle(const std::vector<double>& sample) const {
        std::vector<double> initials, lowers, uppers;
        get_parameter_constraints(sample, initials, lowers, uppers);
        auto log_lh = [&sample](const std::vector<double>& x) {
            Exponential e;
            e.set_parameters(x[0], x[1]);
            return e.log_likelihood(sample);
        };
        math::optimization::NelderMead solver(log_lh, 2, initials, lowers, uppers);
        solver.maximize();
        return solver.best_parameters();
    }

    // --- IBootstrappable (Exponential.cs:219) ---
    std::unique_ptr<UnivariateDistributionBase> bootstrap(
        ParameterEstimationMethod estimation_method, int sample_size,
        int seed = -1) const override {
        auto new_distribution = std::make_unique<Exponential>(xi_, alpha_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, estimation_method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

    // --- IStandardError (Exponential.cs:502-567) ---
    math::linalg::Matrix2D parameter_covariance(
        int sample_size, ParameterEstimationMethod estimation_method) const override {
        distribution_numerics::validate_sample_size(sample_size);
        if (estimation_method != ParameterEstimationMethod::MethodOfMoments &&
            estimation_method != ParameterEstimationMethod::MaximumLikelihood)
            throw std::logic_error(
                "Exponential::parameter_covariance is only implemented for method of moments and "
                "maximum likelihood.");
        if (!parameters_valid_)
            throw std::out_of_range("Exponential: invalid parameters");
        const double n = static_cast<double>(sample_size);
        const double a = alpha_ / std::sqrt(n);
        if (estimation_method == ParameterEstimationMethod::MethodOfMoments) {
            const double a2 = a * a;
            return {{a2, -a2}, {-a2, 2.0 * a2}};
        }
        const double location_scale = alpha_ / n;
        return {{location_scale * location_scale, 0.0}, {0.0, (a * a) * ((n - 1.0) / n)}};
    }

    double quantile_variance(double probability, int sample_size,
                             ParameterEstimationMethod estimation_method) const override {
        distribution_numerics::validate_probability(probability);
        if (!parameters_valid_)
            throw std::out_of_range("Exponential: invalid parameters");
        Exponential unit(0.0, 1.0);
        return distribution_numerics::scaled_quantile_variance(
            unit.parameter_covariance(sample_size, estimation_method),
            unit.quantile_gradient(probability), alpha_);
    }

    // Gradient of the quantile function wrt {location, scale} (C#
    // IStandardError.QuantileGradient, Exponential.cs:549). Q(p) = xi - alpha*log(1-p).
    std::vector<double> quantile_gradient(double probability) const override {
        distribution_numerics::validate_probability(probability);
        // Validate parameters
        if (!parameters_valid_) throw std::out_of_range("Exponential: invalid parameters");
        return {
            1.0,                           // location
            -std::log1p(-probability)  // scale
        };
    }

    math::linalg::Matrix2D quantile_jacobian(const std::vector<double>& probabilities,
                                             double& determinant) const override {
        return distribution_numerics::quantile_jacobian(*this, 2, probabilities, determinant);
    }

    // ConditionalMoments override (C# Exponential.cs:495): closed-form truncated-
    // exponential raw moments via lower incomplete gamma partial sums, converted to
    // central moments about the UNCONDITIONAL mean mu = xi + alpha.
    std::vector<double> conditional_moments(double a, double b) const override {
        if (a >= b) return {kNaN, kNaN, kNaN, kNaN};

        double xi = xi_;
        double alpha = alpha_;
        if (!(alpha > 0.0)) return {kNaN, kNaN, kNaN, kNaN};

        // Map to Y = X - xi, truncated on (A, B)
        // Note: support is y >= 0; propagate NaN matching C# Math.Max
        double a_shifted = a - xi;
        double A = std::isnan(a_shifted) ? kNaN : std::max(0.0, a_shifted);
        double B = b - xi;

        // interval entirely left of support or invalid
        if (std::isnan(A) || std::isnan(B) || B <= 0.0) return {kNaN, kNaN, kNaN, kNaN};

        // Standardized limits t = y/alpha
        double tA = A / alpha;
        double tB = std::isinf(B) ? kInf : (B / alpha);

        // Normalizing probability Z = P(A < Y < B) = e^{-tA} - e^{-tB}
        double eA = std::exp(-tA);
        double eB = std::isinf(tB) ? 0.0 : std::exp(-tB);
        double Z = eA - eB;
        if (Z <= 1e-15) return {kNaN, kNaN, kNaN, kNaN};

        // Helper: S_n(t) = e^{-t} * sum_{k=0}^n t^k/k!
        // (appears in lower incomplete gamma(n+1, t) = n! * (1 - S_n(t)))
        auto Sn = [](double t, int n) {
            if (std::isinf(t)) return 0.0;
            double term = 1.0;  // t^0/0!
            double sum = term;
            for (int k = 1; k <= n; k++) {
                term *= t / k;  // t^k/k!
                sum += term;
            }
            return std::exp(-t) * sum;
        };

        // Precompute factorials for n = 0..4
        const double fact[5] = {1.0, 1.0, 2.0, 6.0, 24.0};

        // Raw truncated moments of Y: E[Y^n | A<Y<B] for n = 0..4
        // Using: int_A^B y^n (1/alpha) e^{-y/alpha} dy
        //          = alpha^n * [g(n+1, B/alpha) - g(n+1, A/alpha)]
        // and g(n+1, t) = n! * (1 - S_n(t)).
        double EY[5];
        EY[0] = 1.0;  // by definition under conditioning

        for (int n = 1; n <= 4; n++) {
            double SnA = Sn(tA, n);
            double SnB = Sn(tB, n);
            // alpha^n n! [S_n(tA) - S_n(tB)]
            double numer = std::pow(alpha, n) * fact[n] * (SnA - SnB);
            EY[n] = numer / Z;
        }

        // Convert to raw moments of X via binomial expansion:
        // E[X^k] = sum_{r=0}^k C(k,r) xi^(k-r) E[Y^r]
        double EX[5];
        for (int k = 0; k <= 4; k++) {
            double sum = 0.0;
            for (int r = 0; r <= k; r++) {
                double bc = math::special::factorial::binomial_coefficient(k, r);
                sum += bc * std::pow(xi, k - r) * EY[r];
            }
            EX[k] = sum;
        }

        // Central moments about the *unconditional* mean mu = xi + alpha
        double mu = xi + alpha;
        double m1 = EX[1];
        double m2 = EX[2] - 2.0 * mu * EX[1] + mu * mu;
        double m3 = EX[3] - 3.0 * mu * EX[2] + 3.0 * mu * mu * EX[1] - mu * mu * mu;
        double m4 = EX[4]
                  - 4.0 * mu * EX[3]
                  + 6.0 * mu * mu * EX[2]
                  - 4.0 * mu * mu * mu * EX[1]
                  + mu * mu * mu * mu;

        return {m1, m2, m3, m4};
    }

   private:
    static bool validate(double location, double scale) {
        if (std::isnan(location) || std::isinf(location)) return false;
        if (std::isnan(scale) || std::isinf(scale) || scale <= 0.0) return false;
        return true;
    }

    double xi_ = 0.0;
    double alpha_ = 0.0;
};

}  // namespace corehydro::numerics::distributions
