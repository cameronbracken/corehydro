// ported from: Numerics/Distributions/Univariate/GeneralizedPareto.cs @ f97fb00
//
// Generalized Pareto distribution: parameters xi (location), alpha (scale), kappa (shape).
// Mirrors the C# source method-for-method. The IBootstrappable and WPF helpers are not
// ported (desktop / uncertainty-analysis concerns).
// kappa->0 limit branch: exponential distribution on [xi, inf).
// kappa > 0: bounded above at xi + alpha/kappa.
// kappa < 0: heavy tail, unbounded above.
// v2.3.0 sync (@ f97fb00): implements IFixedParameterEstimation, adds static
// from_poisson_generalized_extreme_value, known-location mle(sample, location), smooth
// direct_method_of_moments + parameters_from_moments/moments_from_parameters, extended
// solve_for_kappa bracket [1/3, 250] with 1e-15 / kMinimumRelativeTolerance Brent solve,
// and closed-form survival-space inverse_ccdf().
#pragma once
#include <string>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/i_bootstrappable.hpp"
#include "corehydro/numerics/distributions/base/i_fixed_parameter_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_linear_moment_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_standard_error.hpp"
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

class GeneralizedPareto : public UnivariateDistributionBase,
                          public IFixedParameterEstimation,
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

    GeneralizedPareto() { set_parameters(100.0, 10.0, 0.0); }
    GeneralizedPareto(double location, double scale, double shape) {
        set_parameters(location, scale, shape);
    }

    // Creates the GPD of threshold exceedances whose Poisson annual count (rate) gives a
    // stated GEV annual maximum (location, scale, shape). Inverse of
    // GeneralizedExtremeValue::from_poisson_generalized_pareto.
    static GeneralizedPareto from_poisson_generalized_extreme_value(double rate, double location,
                                                                    double scale, double shape) {
        if (!is_finite(rate) || rate <= 0.0)
            throw std::out_of_range("The Poisson rate must be positive and finite.");
        if (!is_finite(location))
            throw std::out_of_range("The location parameter xi must be a number.");
        if (!is_finite(scale) || scale <= 0.0)
            throw std::out_of_range("The scale parameter alpha must be positive.");
        if (!is_finite(shape))
            throw std::out_of_range("The shape parameter kappa must be a number.");

        const double log_rate = std::log(rate);
        double gpd_location = 0.0;
        double gpd_scale = 0.0;
        if (shape == 0.0) {
            gpd_location = location - scale * log_rate;
            gpd_scale = scale;
        } else {
            gpd_location = location - scale * (corehydro::numerics::expm1(shape * log_rate) / shape);
            gpd_scale = scale * std::pow(rate, shape);
        }
        if (!is_finite(gpd_location) || !is_finite(gpd_scale) || gpd_scale <= 0.0)
            throw std::out_of_range(
                "The rate and shape give a GPD location or scale outside the range of a double.");
        return GeneralizedPareto(gpd_location, gpd_scale, shape);
    }

    double xi() const { return xi_; }
    double alpha() const { return alpha_; }
    double kappa() const { return kappa_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::GeneralizedPareto;
    }
    int number_of_parameters() const override { return 3; }
    std::vector<double> get_parameters() const override { return {xi_, alpha_, kappa_}; }

    void set_parameters(double location, double scale, double shape) {
        xi_ = location;
        alpha_ = scale;
        kappa_ = shape;
        parameters_valid_ = validate(location, scale, shape);
    }
    void set_parameters(const std::vector<double>& p) override { require_parameter_count(p);
        set_parameters(p[0], p[1], p[2]);
    }

    // --- Moments / support ---
    double mean() const override {
        return kappa_ > -1.0 ? xi_ + alpha_ / (1.0 + kappa_) : kNaN;
    }

    double median() const override {
        return inverse_cdf(0.5);
    }

    double mode() const override {
        return kappa_ < 1.0 ? xi_ : kappa_ == 1.0 ? kNaN : maximum();
    }

    double standard_deviation() const override {
        return kappa_ > -0.5
                   ? (alpha_ / (1.0 + kappa_)) / std::sqrt(1.0 + 2.0 * kappa_)
                   : kNaN;
    }

    double skewness() const override {
        if (kappa_ <= -1.0 / 3.0) return kNaN;
        if (kappa_ > 1.0) {
            const double inverse = 1.0 / kappa_;
            return (2.0 * (inverse - 1.0) / (inverse + 3.0)) *
                   std::sqrt(kappa_) * std::sqrt(inverse + 2.0);
        }
        return 2.0 * (1.0 - kappa_) * std::sqrt(1.0 + 2.0 * kappa_) /
               (1.0 + 3.0 * kappa_);
    }

    double kurtosis() const override {
        if (kappa_ <= -0.25) return kNaN;
        if (kappa_ > 1.0) {
            const double inverse = 1.0 / kappa_;
            const double coefficient =
                3.0 * (inverse + 2.0) *
                (3.0 * inverse * inverse - inverse + 2.0) /
                ((inverse + 3.0) * (inverse + 4.0));
            return kappa_ * coefficient;
        }
        return 3.0 * (1.0 + 2.0 * kappa_) *
               (3.0 - kappa_ + 2.0 * kappa_ * kappa_) /
               ((1.0 + 3.0 * kappa_) * (1.0 + 4.0 * kappa_));
    }

    double minimum() const override { return xi_; }

    double maximum() const override {
        if (kappa_ <= 0.0) return kInf;
        const double shift = alpha_ / kappa_;
        return std::isinf(shift) && std::signbit(xi_) != std::signbit(shift)
                   ? (xi_ * kappa_ + alpha_) / kappa_
                   : xi_ + shift;
    }

    // --- Distribution functions ---
    double pdf(double x) const override { return std::exp(log_pdf(x)); }

    double log_pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("GeneralizedPareto: invalid parameters");
        if (x < minimum() || x > maximum() || std::isinf(x)) return -kInf;
        if (kappa_ > 0.0 && x == maximum())
            return kappa_ < 1.0 ? -kInf : kappa_ == 1.0 ? -std::log(alpha_) : kInf;
        const double y = distribution_numerics::hosking_shape_transform(x, xi_, alpha_, kappa_);
        const double value = -(1.0 - kappa_) * y - std::log(alpha_);
        return std::isnan(value) ? -kInf : value;
    }

    double cdf(double x) const override { return -corehydro::numerics::expm1(log_ccdf(x)); }

    double log_cdf(double x) const override {
        return corehydro::numerics::log1mexp(log_ccdf(x));
    }

    double ccdf(double x) const override { return std::exp(log_ccdf(x)); }

    double log_ccdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("GeneralizedPareto: invalid parameters");
        if (x <= minimum()) return 0.0;
        if (x >= maximum()) return -kInf;
        return -distribution_numerics::hosking_shape_transform(x, xi_, alpha_, kappa_);
    }

    double inverse_cdf(double probability) const override {
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        if (!parameters_valid_) throw std::out_of_range("GeneralizedPareto: invalid parameters");
        return quantile_from_log_survival(corehydro::numerics::log1p(-probability));
    }

    double inverse_ccdf(double probability) const override {
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return maximum();
        if (probability == 1.0) return minimum();
        if (!parameters_valid_) throw std::out_of_range("GeneralizedPareto: invalid parameters");
        const double logarithm = -std::log(probability);
        const double quantile =
            kappa_ == 0.0
                ? xi_ + alpha_ * logarithm
                : xi_ + alpha_ * (corehydro::numerics::expm1(-kappa_ * logarithm) / -kappa_);
        return is_finite(quantile) ? quantile : quantile_from_log_survival(-logarithm);
    }

    // --- Parameter display names (X1; C# GeneralizedPareto.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Location (\xCE\xBE)", "Scale (\xCE\xB1)", "Shape (\xCE\xBA)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"\xCE\xBE", "\xCE\xB1", "\xCE\xBA"};
    }

    bool try_endpoint_tail_expansion(bool lower, double& power, double& log_power,
                                     double& log_coefficient) const override {
        power = lower ? 1.0 : 1.0 / kappa_;
        log_power = 0.0;
        log_coefficient =
            lower ? -std::log(alpha_) : power * (std::log(kappa_) - std::log(alpha_));
        return true;
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<GeneralizedPareto>(xi_, alpha_, kappa_);
    }

    // --- IBootstrappable (GeneralizedPareto.cs) ---
    std::unique_ptr<UnivariateDistributionBase> bootstrap(
        ParameterEstimationMethod estimation_method, int sample_size,
        int seed = -1) const override {
        auto new_distribution = std::make_unique<GeneralizedPareto>(xi_, alpha_, kappa_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, estimation_method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

    // Parameter covariance matrix, 3x3 over {location, scale, shape} (C#
    // ParameterCovariance, line 635). Closed-form asymptotic formulas; only the
    // MethodOfMoments and MaximumLikelihood branches exist upstream (anything else
    // throws, C# NotImplementedException -> std::logic_error).
    math::linalg::Matrix2D parameter_covariance(
        int sample_size, ParameterEstimationMethod estimation_method) const override {
        distribution_numerics::validate_sample_size(sample_size);
        if (estimation_method != ParameterEstimationMethod::MethodOfMoments &&
            estimation_method != ParameterEstimationMethod::MaximumLikelihood) {
            throw std::logic_error(
                "GeneralizedPareto::parameter_covariance is only implemented for the "
                "method of moments and maximum likelihood estimation methods.");
        }
        if (!parameters_valid_)
            throw std::out_of_range("GeneralizedPareto: invalid parameters");
        if (estimation_method == ParameterEstimationMethod::MaximumLikelihood &&
            kappa_ >= 0.5)
            throw std::out_of_range(
                "regular maximum-likelihood uncertainty requires kappa below one half");
        if (estimation_method == ParameterEstimationMethod::MethodOfMoments &&
            kappa_ <= -0.25)
            throw std::out_of_range(
                "method-of-moments uncertainty requires kappa above negative one fourth");
        double a = alpha_;
        double k = kappa_;
        double n = static_cast<double>(sample_size);
        if (!(n + 2.0 * k > 0.0))
            throw std::out_of_range(
                "location covariance requires sample size plus twice kappa to be positive");
        math::linalg::Matrix2D covar(3, std::vector<double>(3, 0.0));
        const double location_scale = a / (n + k);
        covar[0][0] = (n / (n + 2.0 * k)) * location_scale * location_scale;
        const double scale_variance = (a / std::sqrt(n)) * (a / std::sqrt(n));
        if (estimation_method == ParameterEstimationMethod::MethodOfMoments) {
            double num = std::pow(1.0 + k, 2.0) * (1.0 + 6.0 * k + 12.0 * std::pow(k, 2.0));
            double den = (1.0 + 2.0 * k) * (1.0 + 3.0 * k) * (1.0 + 4.0 * k);
            covar[1][1] = 2.0 * scale_variance * num / den;
            //
            num = std::pow(1.0 + k, 2.0) * std::pow(1.0 + 2.0 * k, 2.0) *
                  (1.0 + k + 6.0 * std::pow(k, 2.0));
            covar[2][2] = 1.0 / n * num / den;  // shape
            //
            covar[0][1] = 0.0;
            covar[0][2] = 0.0;
            covar[1][0] = 0.0;
            covar[2][0] = 0.0;
            //
            num = std::pow(1.0 + k, 2.0) * (1.0 + 2.0 * k) *
                  (1.0 + 4.0 * k + 12.0 * std::pow(k, 2.0));
            den = (1.0 + 2.0 * k) * (1.0 + 3.0 * k) * (1.0 + 4.0 * k);
            covar[2][1] = a / n * num / den;  // scale & shape
            covar[1][2] = covar[2][1];
        } else {
            covar[1][1] = (1.0 - k) * (2.0 * scale_variance);  // scale
            covar[2][2] = 1.0 / n * std::pow(1.0 - k, 2.0);   // shape
            //
            covar[0][1] = 0.0;
            covar[0][2] = 0.0;
            covar[1][0] = 0.0;
            covar[2][0] = 0.0;
            //
            covar[2][1] = a / n * (1.0 - k);  // scale & shape
            covar[1][2] = covar[2][1];
        }
        return covar;
    }

    double quantile_variance(double probability, int sample_size,
                             ParameterEstimationMethod method) const override {
        distribution_numerics::validate_probability(probability);
        if (!parameters_valid_)
            throw std::out_of_range("GeneralizedPareto: invalid parameters");
        GeneralizedPareto unit(0.0, 1.0, kappa_);
        const auto covariance = unit.parameter_covariance(sample_size, method);
        const double logarithm = std::log1p(-probability);
        const double product = kappa_ * logarithm;
        const double scale_gradient = distribution_numerics::scaled_exprel_product(
            alpha_, -logarithm, product);
        const double shape_gradient =
            -distribution_numerics::scaled_exprel_derivative_product(
                alpha_, logarithm, product);
        return distribution_numerics::scaled_quantile_variance(
            {{covariance[1][1], covariance[1][2]},
             {covariance[2][1], covariance[2][2]}},
            {scale_gradient, shape_gradient});
    }

    std::vector<double> quantile_gradient(double probability) const override {
        distribution_numerics::validate_probability(probability);
        if (!parameters_valid_)
            throw std::out_of_range("GeneralizedPareto: invalid parameters");
        const double logarithm = std::log1p(-probability);
        const double product = kappa_ * logarithm;
        return {1.0,
                product == -kInf
                    ? 1.0 / kappa_
                    : distribution_numerics::scaled_exprel_product(
                          1.0, -logarithm, product),
                product == -kInf
                    ? -(alpha_ / kappa_) / kappa_
                    : -distribution_numerics::scaled_exprel_derivative_product(
                          alpha_, logarithm, product)};
    }

    math::linalg::Matrix2D quantile_jacobian(
        const std::vector<double>& probabilities, double& determinant) const override {
        return distribution_numerics::quantile_jacobian(
            *this, number_of_parameters(), probabilities, determinant);
    }

    // --- Estimation ---
    void estimate(const std::vector<double>& sample,
                  ParameterEstimationMethod method) override {
        distribution_numerics::validate_sample(sample, 4);
        if (method == ParameterEstimationMethod::MethodOfMoments) {
            set_parameters(direct_method_of_moments(data::product_moments(sample)));
        } else if (method == ParameterEstimationMethod::MethodOfLinearMoments) {
            set_parameters(parameters_from_linear_moments(data::linear_moments(sample)));
        } else {
            set_parameters(mle(sample));
        }
    }

    // IFixedParameterEstimation: supports no fixed parameters (any method) or fixed location
    // with MaximumLikelihood. Mirrors GeneralizedPareto.Estimate(sample, method, fixed).
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method,
                  const std::vector<double>& fixed_parameters) override {
        if (static_cast<int>(fixed_parameters.size()) != number_of_parameters())
            throw std::invalid_argument("One entry per parameter {xi, alpha, kappa} is required.");
        for (double v : fixed_parameters) {
            if (std::isinf(v))
                throw std::invalid_argument(
                    "A fixed parameter must be finite; NaN marks a parameter to estimate.");
        }
        const bool location_fixed = !std::isnan(fixed_parameters[0]);
        const bool scale_fixed = !std::isnan(fixed_parameters[1]);
        const bool shape_fixed = !std::isnan(fixed_parameters[2]);
        if (!location_fixed && !scale_fixed && !shape_fixed) {
            estimate(sample, method);
            return;
        }
        if (location_fixed && !scale_fixed && !shape_fixed &&
            method == ParameterEstimationMethod::MaximumLikelihood) {
            set_parameters(known_location_mle(sample, fixed_parameters[0]));
            return;
        }
        throw std::logic_error(
            "The generalized Pareto distribution supports a fixed location with maximum "
            "likelihood only.");
    }

    // Solve for the shape kappa given a skewness coefficient using Brent's method.
    // Covers [-1/3, 1/3] for skew >= skewness(1/3) and [1/3, 250] for lower/negative skews
    // down to -10; returns NaN for |skew| >= 10.
    double solve_for_kappa(double skew) const {
        if (std::fabs(skew) < 10.0) {
            auto skewness_fn = [](double x) {
                return 2.0 * (1.0 - x) * std::sqrt(1.0 + 2.0 * x) / (1.0 + 3.0 * x);
            };
            constexpr double third = 1.0 / 3.0;
            if (skew >= skewness_fn(third))
                return math::rootfinding::solve(
                    [skew, skewness_fn](double x) { return skewness_fn(x) - skew; }, -third,
                    third, 1e-15, math::rootfinding::kMinimumRelativeTolerance);
            return math::rootfinding::solve(
                [skew, skewness_fn](double x) { return skewness_fn(x) - skew; }, third, 250.0,
                1e-15, math::rootfinding::kMinimumRelativeTolerance);
        }
        return kNaN;
    }

    // Direct method of moments using product moments (smooth through kappa = 0).
    std::vector<double> direct_method_of_moments(const std::vector<double>& moments) const {
        const double k = solve_for_kappa(moments[2]);
        const double a =
            std::sqrt(moments[1] * moments[1] * std::pow(1.0 + k, 2.0) * (1.0 + 2.0 * k));
        const double x = moments[0] - a / (1.0 + k);
        return {x, a, k};
    }

    std::vector<double> parameters_from_moments(const std::vector<double>& moments) const {
        return direct_method_of_moments(moments);
    }

    std::vector<double> moments_from_parameters(const std::vector<double>& parameters) const {
        if (static_cast<int>(parameters.size()) != number_of_parameters() ||
            !validate(parameters[0], parameters[1], parameters[2]))
            throw std::out_of_range("GeneralizedPareto: invalid parameters");
        GeneralizedPareto dist(parameters[0], parameters[1], parameters[2]);
        return {dist.mean(), dist.standard_deviation(), dist.skewness(), dist.kurtosis()};
    }

    std::vector<double> parameters_from_linear_moments(
        const std::vector<double>& moments) const override {
        double L1 = moments[0];
        double L2 = moments[1];
        double T3 = moments[2];
        double kappa = (1.0 - 3.0 * T3) / (1.0 + T3);
        double alpha = (1.0 + kappa) * (2.0 + kappa) * L2;
        double xi = L1 - (2.0 + kappa) * L2;
        return {xi, alpha, kappa};
    }

    std::vector<double> linear_moments_from_parameters(
        const std::vector<double>& parameters) const override {
        double xi = parameters[0];
        double alpha = parameters[1];
        double kappa = parameters[2];
        if (kappa <= -1.0)
            throw std::out_of_range("L-moments can only be defined for kappa > -1");
        double L1 = xi + alpha / (1.0 + kappa);
        double L2 = alpha / ((1.0 + kappa) * (2.0 + kappa));
        double T3 = (1.0 - kappa) / (3.0 + kappa);
        double T4 = (1.0 - kappa) * (2.0 - kappa) / ((3.0 + kappa) * (4.0 + kappa));
        return {L1, L2, T3, T4};
    }

    // Initial values and bounds for MLE optimization.
    // C# returns the FULL NumberOfParameters-length (xi, alpha, kappa) arrays here
    // (GeneralizedPareto.cs 515-549); the xi-is-fixed 2-parameter slice belongs to MLE,
    // which applies `.Subset(1)` at the NelderMead call (line 570). Folding that slice
    // into this method truncated the arrays to 2 for every OTHER caller of the
    // IMaximumLikelihoodEstimation interface -- see mle() below.
    void get_parameter_constraints(const std::vector<double>& sample,
                                   std::vector<double>& initials,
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

    std::vector<double> mle(const std::vector<double>& sample) const {
        std::vector<double> all_initials, all_lowers, all_uppers;
        get_parameter_constraints(sample, all_initials, all_lowers, all_uppers);
        // C# 570: `Initials.Subset(1)` / `Lowers.Subset(1)` / `Uppers.Subset(1)` -- xi is
        // fixed at min(sample), so only (alpha, kappa) reach the optimizer.
        std::vector<double> initials(all_initials.begin() + 1, all_initials.end());
        std::vector<double> lowers(all_lowers.begin() + 1, all_lowers.end());
        std::vector<double> uppers(all_uppers.begin() + 1, all_uppers.end());
        double xi_fixed = *std::min_element(sample.begin(), sample.end());
        auto log_lh = [&sample, xi_fixed](const std::vector<double>& x) {
            GeneralizedPareto g;
            g.set_parameters(xi_fixed, x[0], x[1]);
            return g.log_likelihood(sample);
        };
        math::optimization::NelderMead solver(log_lh, 2, initials, lowers, uppers);
        solver.maximize();
        auto best = solver.best_parameters();
        return {xi_fixed, best[0], best[1]};
    }

    // Known-location MLE for peaks-over-threshold exceedances (mirrors
    // GeneralizedPareto.MLE(IList<double>, double) @ f97fb00).
    std::vector<double> mle(const std::vector<double>& sample, double location) const {
        return known_location_mle(sample, location);
    }

   private:
    static std::vector<double> known_location_mle(const std::vector<double>& sample,
                                                  double location) {
        if (!is_finite(location))
            throw std::out_of_range("The location must be finite.");
        if (sample.size() < 2)
            throw std::out_of_range("At least two observations are required.");
        double excess_sum = 0.0;
        bool distinct = false;
        for (double v : sample) {
            distinct = distinct || (v != sample[0]);
            if (!is_finite(v)) throw std::out_of_range("Observations must be finite.");
            if (v < location)
                throw std::out_of_range("Every observation must be at or above the location.");
            excess_sum += v - location;
        }
        if (!distinct) throw std::out_of_range("A constant sample cannot be fitted.");
        const double mean_excess = excess_sum / static_cast<double>(sample.size());

        auto log_lh = [&sample, location](const std::vector<double>& x) {
            GeneralizedPareto g;
            g.set_parameters(location, x[0], x[1]);
            return g.log_likelihood(sample);
        };

        // Start from known-location L-moment estimate, falling back to exponential estimate.
        const auto moments = data::linear_moments(sample);
        double kappa0 = (moments[0] - location) / moments[1] - 2.0;
        double alpha0 = (1.0 + kappa0) * (moments[0] - location);
        bool feasible = is_finite(kappa0) && is_finite(alpha0) && alpha0 > 0.0 &&
                        kappa0 > -10.0 && kappa0 < 10.0;
        if (feasible && !is_finite(log_lh({alpha0, kappa0}))) feasible = false;
        if (!feasible) {
            kappa0 = 0.0;
            alpha0 = mean_excess;
        }

        const std::vector<double> initials = {alpha0, kappa0};
        const std::vector<double> lowers = {kDoubleMachineEpsilon, -10.0};
        const std::vector<double> uppers = {
            std::pow(10.0, std::ceil(std::log10(alpha0) + 1.0)), 10.0};
        if (!(alpha0 >= lowers[0] && uppers[0] > lowers[0]))
            throw std::out_of_range(
                "The excesses over the location are too small to fit: the starting scale or its "
                "upper bound is below the lower scale bound (machine epsilon).");
        math::optimization::NelderMead solver(log_lh, 2, initials, lowers, uppers);
        solver.maximize();
        const auto best = solver.best_parameters();
        return {location, best[0], best[1]};
    }

    double quantile_from_log_survival(double logarithm) const {
        const double product = kappa_ * logarithm;
        const double unit_quantile =
            product == -kInf ? 1.0 / kappa_
                             : distribution_numerics::scaled_exprel_product(
                                   1.0, -logarithm, product);
        const double displacement =
            product == -kInf ? alpha_ / kappa_
                             : distribution_numerics::scaled_exprel_product(
                                   alpha_, -logarithm, product);
        return std::isinf(displacement) && std::isfinite(unit_quantile)
                   ? alpha_ * (xi_ / alpha_ + unit_quantile)
                   : xi_ + displacement;
    }
    distribution_numerics::Constraints legacy_parameter_constraints(
        const std::vector<double>& sample) const {
        auto all_initials = parameters_from_linear_moments(data::linear_moments(sample));
        double min_data = *std::min_element(sample.begin(), sample.end());
        // Location bound (upper = min_data so xi <= min_data)
        if (all_initials[0] == 0.0) all_initials[0] = kDoubleMachineEpsilon;
        double loc_lower = all_initials[0] -
                           std::pow(10.0, std::ceil(std::log10(std::fabs(all_initials[0]))));
        double loc_upper = min_data + kDoubleMachineEpsilon;
        // Scale bounds
        double scl_lower = kDoubleMachineEpsilon;
        double scl_upper = std::pow(10.0,
                               std::ceil(std::log10(std::fabs(all_initials[1])) + 1.0));
        // Correct xi initial if out of range
        if (all_initials[0] <= loc_lower || all_initials[0] >= loc_upper)
            all_initials[0] = 0.5 * (loc_lower + loc_upper);
        if (all_initials[1] <= scl_lower || all_initials[1] >= scl_upper)
            all_initials[1] = 0.5 * (scl_lower + scl_upper);
        if (all_initials[2] <= -10.0 || all_initials[2] >= 10.0) all_initials[2] = 0.0;
        return {{all_initials[0], all_initials[1], all_initials[2]},
                {loc_lower, scl_lower, -10.0},
                {loc_upper, scl_upper, 10.0}};
    }

    distribution_numerics::Constraints robust_parameter_constraints(
        const std::vector<double>& sample) const {
        const double normalization = distribution_numerics::initialization_scale(sample);
        std::vector<double> normalized(sample.size());
        for (std::size_t i = 0; i < sample.size(); ++i)
            normalized[i] = sample[i] / normalization;
        auto initials = parameters_from_linear_moments(data::linear_moments(normalized));
        initials[0] *= normalization;
        initials[1] *= normalization;
        std::vector<double> lowers(3), uppers(3);
        const auto [minimum_it, maximum_it] =
            std::minmax_element(sample.begin(), sample.end());
        distribution_numerics::location_parameter_bounds(
            initials[0], initials[1], *minimum_it, *maximum_it, true, lowers[0], uppers[0]);
        distribution_numerics::positive_parameter_bounds(
            initials[1], lowers[1], uppers[1]);
        lowers[2] = -10.0;
        uppers[2] = 10.0;
        if (!std::isfinite(initials[2]) || initials[2] <= lowers[2] ||
            initials[2] >= uppers[2])
            initials[2] = 0.0;
        return {initials, lowers, uppers};
    }

    static bool validate(double location, double scale, double shape) {
        if (std::isnan(location) || std::isinf(location)) return false;
        if (std::isnan(scale) || std::isinf(scale) || scale <= 0.0) return false;
        if (std::isnan(shape) || std::isinf(shape)) return false;
        return true;
    }

    double xi_ = 0.0;
    double alpha_ = 0.0;
    double kappa_ = 0.0;
};

}  // namespace corehydro::numerics::distributions
