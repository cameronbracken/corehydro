// ported from: Numerics/Distributions/Univariate/GeneralizedExtremeValue.cs @ f97fb00
//
// Generalized Extreme Value distribution: parameters xi (location), alpha (scale),
// kappa (shape) in the Hosking sign convention (kappa > 0 bounds the upper tail at xi + alpha/kappa).
// v2.3.0 sync (@ f97fb00):
// - Adds static from_poisson_generalized_pareto(rate, location, scale, shape).
// - Adds parameters_from_moments / moments_from_parameters and prefer_legacy_constraints /
//   robust_parameter_constraints.
// - Updates solve_for_kappa with Brent::solve for 3.7 < skew < 10 and skew < -2.
// - Updates parameters_from_linear_moments to PELGEV + 1 Newton refinement (validating
//   moments.size() >= 3, L2 > 0, |T3| < 1) and linear_moments_from_parameters to
//   cancellation-free log_gamma_one_plus + exprel evaluation.
// - Adds closed-form survival-space inverse_ccdf() and fast parameter_set_quantiles() override
//   sharing interior_quantile() with inverse_cdf().
#pragma once
#include <string>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/i_bootstrappable.hpp"
#include "corehydro/numerics/distributions/base/i_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_linear_moment_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_standard_error.hpp"
#include "corehydro/numerics/distributions/base/kappa_expected_information.hpp"
#include "corehydro/numerics/distributions/base/gamma_distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

// GEV-specific estimation-method enum (predates the shared ParameterEstimationMethod;
// kept so the GEV bindings/fixtures continue to resolve "mom"/"lmom"/"mle" unchanged).
enum class EstimationMethod { MethodOfMoments, MethodOfLinearMoments, MaximumLikelihood };

// Mirrors the C# class declaration: `GeneralizedExtremeValue : UnivariateDistributionBase,
// IEstimation, IMaximumLikelihoodEstimation, ILinearMomentEstimation, ...` -- the IEstimation
// and ILinearMomentEstimation mixins postdate the Phase-0 GEV port and were retrofitted so the
// factory-dispatched public API (dist_fit / dist_lmoments) treats GEV like every other family.
class GeneralizedExtremeValue : public UnivariateDistributionBase,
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

    GeneralizedExtremeValue() { set_parameters(100.0, 10.0, 0.0); }
    GeneralizedExtremeValue(double location, double scale, double shape) {
        set_parameters(location, scale, shape);
    }

    // Creates the GEV distribution of the annual maximum of a Poisson(rate) number of
    // independent GPD(location, scale, shape) exceedances (peaks-over-threshold model).
    static GeneralizedExtremeValue from_poisson_generalized_pareto(double rate, double location,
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
        double gev_location = 0.0;
        double gev_scale = 0.0;
        if (shape == 0.0) {
            gev_location = location + scale * log_rate;
            gev_scale = scale;
        } else {
            const double tail = -shape;
            gev_location =
                location + scale * (corehydro::numerics::expm1(tail * log_rate) / tail);
            gev_scale = scale * std::pow(rate, tail);
        }
        if (!is_finite(gev_location) || !is_finite(gev_scale) || gev_scale <= 0.0)
            throw std::out_of_range(
                "The rate and shape give a GEV location or scale outside the range of a double.");
        return GeneralizedExtremeValue(gev_location, gev_scale, shape);
    }

    double xi() const { return xi_; }
    double alpha() const { return alpha_; }
    double kappa() const { return kappa_; }

    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::GeneralizedExtremeValue;
    }
    int number_of_parameters() const override { return 3; }
    std::vector<double> get_parameters() const override { return {xi_, alpha_, kappa_}; }

    void set_parameters(double location, double scale, double shape) {
        xi_ = location;
        alpha_ = scale;
        kappa_ = shape;
        parameters_valid_ = validate(location, scale, shape);
    }

    void set_parameters(const std::vector<double>& p) override { require_parameter_count(p); set_parameters(p[0], p[1], p[2]); }

    // --- Parameter display names (X1; C# GeneralizedExtremeValue.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Location (\xCE\xBE)", "Scale (\xCE\xB1)", "Shape (\xCE\xBA)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"\xCE\xBE", "\xCE\xB1", "\xCE\xBA"};
    }

    bool try_endpoint_tail_expansion(bool lower, double& power, double& log_power,
                                     double& log_coefficient) const override {
        power = lower ? kInf : 1.0 / kappa_;
        log_power = 0.0;
        log_coefficient = lower ? 0.0 : power * (std::log(kappa_) - std::log(alpha_));
        return true;
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<GeneralizedExtremeValue>(xi_, alpha_, kappa_);
    }

    // --- IBootstrappable (GeneralizedExtremeValue.cs) ---
    std::unique_ptr<UnivariateDistributionBase> bootstrap(
        ParameterEstimationMethod estimation_method, int sample_size,
        int seed = -1) const override {
        auto new_distribution = std::make_unique<GeneralizedExtremeValue>(xi_, alpha_, kappa_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, estimation_method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

    // --- Estimation ---
    // IEstimation override (the shared enum); forwards to the legacy GEV-specific enum path.
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        switch (method) {
            case ParameterEstimationMethod::MethodOfMoments:
                estimate(sample, EstimationMethod::MethodOfMoments);
                break;
            case ParameterEstimationMethod::MethodOfLinearMoments:
                estimate(sample, EstimationMethod::MethodOfLinearMoments);
                break;
            default:
                estimate(sample, EstimationMethod::MaximumLikelihood);
                break;
        }
    }

    void estimate(const std::vector<double>& sample, EstimationMethod method) {
        distribution_numerics::validate_sample(sample, 4);
        if (method == EstimationMethod::MethodOfMoments) {
            set_parameters(direct_method_of_moments(data::product_moments(sample)));
        } else if (method == EstimationMethod::MethodOfLinearMoments) {
            set_parameters(parameters_from_linear_moments(data::linear_moments(sample)));
        } else {
            set_parameters(mle(sample));
        }
    }

    // Solve for the shape parameter kappa given the skewness coefficient.
    double solve_for_kappa(double skew) const {
        namespace g = math::special;
        if (skew > 3.7 && skew < 10.0) {
            return math::rootfinding::solve(
                [skew](double x) {
                    return GeneralizedExtremeValue(0.0, 1.0, x).skewness() - skew;
                },
                -1.0 / 3.0 + 1e-12, 0.0);
        } else if (skew > 1.14 && skew <= 3.7) {
            return 0.2858221 - 0.357983 * skew + 0.116659 * std::pow(skew, 2) -
                   0.022725 * std::pow(skew, 3) + 0.002604 * std::pow(skew, 4) -
                   0.000161 * std::pow(skew, 5) + 0.000004 * std::pow(skew, 6);
        } else if (skew == 1.14) {
            return 0.0;
        } else if (skew >= 0.0 && skew < 1.14) {
            return 0.277648 - 0.322016 * skew + 0.060278 * std::pow(skew, 2) +
                   0.016759 * std::pow(skew, 3) - 0.005873 * std::pow(skew, 4) -
                   0.00244 * std::pow(skew, 5) - 0.00005 * std::pow(skew, 6);
        } else if (skew < 0.0 && skew >= -2.0) {
            return math::rootfinding::solve(
                [skew](double x) {
                    double U1 = g::lanczos(1.0 + x);
                    double U2 = g::lanczos(1.0 + 2.0 * x);
                    double U3 = g::lanczos(1.0 + 3.0 * x);
                    double k = sign(x) * (-U3 + 3.0 * U1 * U2 - 2.0 * std::pow(U1, 3)) /
                               std::pow(U2 - U1 * U1, 1.5);
                    return k - skew;
                },
                -(1.0 / 3.0), 1.0);
        } else if (skew < -2.0) {
            return math::rootfinding::solve(
                [skew](double x) {
                    return GeneralizedExtremeValue(0.0, 1.0, x).skewness() - skew;
                },
                1.0, 100.0);
        }
        return kNaN;
    }

    std::vector<double> direct_method_of_moments(const std::vector<double>& moments) const {
        namespace g = math::special;
        double k = solve_for_kappa(moments[2]);
        double a, x;
        if (std::fabs(k) <= kNearZero) {
            a = std::sqrt(6.0) / kPi * moments[1];
            x = moments[0] - a * kEuler;
        } else {
            double U1 = g::function(1.0 + k);
            double U2 = g::function(1.0 + 2.0 * k);
            a = std::sqrt(moments[1] * moments[1] * k * k / (U2 - U1 * U1));
            x = moments[0] - a / k * (1.0 - U1);
        }
        return {x, a, k};
    }

    std::vector<double> parameters_from_moments(const std::vector<double>& moments) const {
        return direct_method_of_moments(moments);
    }

    std::vector<double> moments_from_parameters(const std::vector<double>& parameters) const {
        if (static_cast<int>(parameters.size()) != number_of_parameters() ||
            !validate(parameters[0], parameters[1], parameters[2]))
            throw std::out_of_range("GEV: invalid parameters");
        GeneralizedExtremeValue dist(parameters[0], parameters[1], parameters[2]);
        return {dist.mean(), dist.standard_deviation(), dist.skewness(), dist.kurtosis()};
    }

    // Hosking PELGEV + 1 Newton refinement (mirrors GeneralizedExtremeValue.cs @ f97fb00).
    std::vector<double> parameters_from_linear_moments(
        const std::vector<double>& moments) const override {
        namespace g = math::special;
        if (moments.size() < 3 || !is_finite(moments[0]) || !is_finite(moments[1]) ||
            moments[1] <= 0.0 || !is_finite(moments[2]) || std::fabs(moments[2]) >= 1.0)
            throw std::out_of_range(
                "Finite L-moments require positive L-scale and absolute L-skewness below one.");
        const double L1 = moments[0];
        const double L2 = moments[1];
        const double T3 = moments[2];
        const double ln2 = std::log(2.0);
        const double ln3 = std::log(3.0);
        double shape = 0.0;
        if (T3 > 0.0) {
            const double z = 1.0 - T3;
            shape = (-1.0 + z * (1.59921491 + z * (-0.48832213 + z * 0.01573152))) /
                    (1.0 + z * (-0.64363929 + z * 0.08985247));
        } else {
            shape = (0.28377530 +
                     T3 * (-1.21096399 +
                           T3 * (-2.50728214 + T3 * (-1.13455566 + T3 * -0.07138022)))) /
                    (1.0 + T3 * (2.06189696 + T3 * (1.31912239 + T3 * 0.25077104)));
            if (T3 < -0.8) {
                if (T3 <= -0.97) shape = 1.0 - std::log(1.0 + T3) / ln2;
                const double t0 = (T3 + 3.0) * 0.5;
                for (int iteration = 0; iteration < 20; ++iteration) {
                    const double x2 = std::pow(2.0, -shape);
                    const double x3 = std::pow(3.0, -shape);
                    const double xx2 = 1.0 - x2;
                    const double xx3 = 1.0 - x3;
                    const double deriv = (xx2 * x3 * ln3 - xx3 * x2 * ln2) / (xx2 * xx2);
                    const double previous = shape;
                    shape -= (xx3 / xx2 - t0) / deriv;
                    if (std::fabs(shape - previous) <= 1e-6 * shape) break;
                }
            }
        }
        shape = refine_linear_moment_shape(shape, T3, ln2, ln3);
        if (std::fabs(shape) <= 0.05) {
            const double logarithm = g::log_gamma_one_plus(shape);
            const double standard_mean =
                shape == 0.0 ? kEuler
                             : -(logarithm / shape) * distribution_numerics::exprel(logarithm);
            const double small_alpha =
                L2 / (std::exp(logarithm) * ln2 * distribution_numerics::exprel(-shape * ln2));
            return {L1 - small_alpha * standard_mean, small_alpha, shape};
        }
        const double gamma_val = g::function(1.0 + shape);
        const double alpha = L2 * shape / (gamma_val * (1.0 - std::pow(2.0, -shape)));
        const double xi = L1 - alpha * (1.0 - gamma_val) / shape;
        return {xi, alpha, shape};
    }

    // Cancellation-free L-moments from parameters via log_gamma_one_plus + exprel.
    std::vector<double> linear_moments_from_parameters(
        const std::vector<double>& parameters) const override {
        namespace g = math::special;
        if (static_cast<int>(parameters.size()) != number_of_parameters() ||
            !validate(parameters[0], parameters[1], parameters[2]))
            throw std::out_of_range("GEV: invalid parameters");
        const double xi = parameters[0];
        const double alpha = parameters[1];
        const double kappa = parameters[2];
        if (kappa <= -1.0)
            throw std::out_of_range("L-moments can only be defined for kappa > -1.");
        const double ln2 = std::log(2.0);
        const double ln3 = std::log(3.0);
        const double ln4 = 2.0 * ln2;
        const double logarithm = g::log_gamma_one_plus(kappa);
        const double standard_mean =
            kappa == 0.0 ? kEuler
                         : -(logarithm / kappa) * distribution_numerics::exprel(logarithm);
        const double b2 = ln2 * distribution_numerics::exprel(-kappa * ln2);
        const double b3 = ln3 * distribution_numerics::exprel(-kappa * ln3);
        const double b4 = ln4 * distribution_numerics::exprel(-kappa * ln4);
        const double L1 = xi + alpha * standard_mean;
        const double L2 = alpha * std::exp(logarithm) * b2;
        const double T3 = 2.0 * b3 / b2 - 3.0;
        const double T4 = (5.0 * b4 - 10.0 * b3 + 6.0 * b2) / b2;
        return {L1, L2, T3, T4};
    }

    // Initial values + bounds for MLE (location/scale/shape).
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

    std::vector<double> mle(const std::vector<double>& sample) const {
        std::vector<double> initials, lowers, uppers;
        get_parameter_constraints(sample, initials, lowers, uppers);
        auto log_lh = [&sample](const std::vector<double>& x) {
            GeneralizedExtremeValue g;
            g.set_parameters(x[0], x[1], x[2]);
            return g.log_likelihood(sample);
        };
        math::optimization::NelderMead solver(log_lh, 3, initials, lowers, uppers);
        solver.maximize();
        return solver.best_parameters();
    }

    // --- Standard error / quantile uncertainty (MLE) ---

    // Expected Fisher information matrix (3x3) for the given sample size.
    math::linalg::Matrix2D expected_information_matrix(int sample_size) const {
        distribution_numerics::validate_sample_size(sample_size);
        if (!parameters_valid_) throw std::out_of_range("GEV: invalid parameters");
        std::vector<double> means, mean_errors;
        math::linalg::Matrix2D errors;
        auto information =
            distribution_numerics::KappaExpectedInformation::expected_information(
                kappa_, 0.0, 3, means, mean_errors, errors);
        for (int i = 0; i < 3; ++i)
            for (int j = i; j < 3; ++j) {
                double value = information[static_cast<std::size_t>(i)]
                                          [static_cast<std::size_t>(j)];
                if (value != 0.0) {
                    const double logarithm =
                        std::log(std::fabs(value)) + std::log(sample_size) -
                        (i < 2 ? std::log(alpha_) : 0.0) -
                        (j < 2 ? std::log(alpha_) : 0.0);
                    value = std::copysign(std::exp(logarithm), value);
                    if (!std::isfinite(value))
                        throw std::runtime_error(
                            "GEV expected information is outside the finite range");
                }
                information[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = value;
                information[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = value;
            }
        return information;
    }

    // Parameter covariance = inverse of the expected information matrix (MLE only).
    math::linalg::Matrix2D parameter_covariance(int sample_size) const {
        return distribution_numerics::KappaExpectedInformation::parameter_covariance(
            alpha_, kappa_, 0.0, sample_size, 3);
    }

    math::linalg::Matrix2D parameter_covariance(
        int sample_size, ParameterEstimationMethod method) const override {
        if (method != ParameterEstimationMethod::MaximumLikelihood)
            throw std::logic_error("GEV covariance is implemented only for maximum likelihood");
        if (!parameters_valid_) throw std::out_of_range("GEV: invalid parameters");
        return parameter_covariance(sample_size);
    }

    // Gradient of the quantile (InverseCDF) wrt {location, scale, shape}.
    std::vector<double> quantile_gradient(double probability) const override {
        distribution_numerics::validate_probability(probability);
        if (!parameters_valid_) throw std::out_of_range("GEV: invalid parameters");
        const double logarithm = std::log(-std::log(probability));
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

    // Jacobian of the quantile transformation for a set of probabilities (one per
    // parameter), plus its determinant (C# IStandardError.QuantileJacobian, line 747;
    // ported additively in M12 -- PointProcessModel's multi-quantile prior branch needs the
    // determinant). C# ArgumentOutOfRangeException -> std::out_of_range.
    math::linalg::Matrix2D quantile_jacobian(const std::vector<double>& probabilities,
                                             double& determinant) const override {
        return distribution_numerics::quantile_jacobian(
            *this, number_of_parameters(), probabilities, determinant);
    }

    // Delta-method variance of the quantile (MLE).
    double quantile_variance(double probability, int sample_size) const {
        return quantile_variance(probability, sample_size,
                                 ParameterEstimationMethod::MaximumLikelihood);
    }

    double quantile_variance(double probability, int sample_size,
                             ParameterEstimationMethod method) const override {
        distribution_numerics::validate_probability(probability);
        if (!parameters_valid_) throw std::out_of_range("GEV: invalid parameters");
        GeneralizedExtremeValue unit(0.0, 1.0, kappa_);
        const double logarithm = std::log(-std::log(probability));
        const double product = kappa_ * logarithm;
        const double scale_gradient = distribution_numerics::scaled_exprel_product(
            alpha_, -logarithm, product);
        const double shape_gradient =
            -distribution_numerics::scaled_exprel_derivative_product(
                alpha_, logarithm, product);
        return distribution_numerics::scaled_quantile_variance(
            unit.parameter_covariance(sample_size, method),
            {alpha_, scale_gradient, shape_gradient});
    }

    // --- Moments ---
    double mean() const override {
        if (kappa_ <= -1.0) return kNaN;
        if (std::fabs(kappa_) <= 0.05) return xi_ + alpha_ * small_shape_standardized_moments()[0];
        const double logarithm = math::special::log_gamma(1.0 + kappa_);
        if (logarithm == 0.0) return xi_;
        const double magnitude =
            logarithm > 0.0
                ? logarithm + corehydro::numerics::log1mexp(-logarithm)
                : corehydro::numerics::log1mexp(logarithm);
        return xi_ - std::copysign(1.0, kappa_) * std::copysign(1.0, logarithm) *
                         std::exp(std::log(alpha_) + magnitude - std::log(std::fabs(kappa_)));
    }

    double median() const override {
        return inverse_cdf(0.5);
    }

    double mode() const override {
        if (kappa_ >= 1.0) return maximum();
        const double logarithm = std::log1p(-kappa_);
        return xi_ - alpha_ * logarithm * distribution_numerics::exprel(kappa_ * logarithm);
    }

    double standard_deviation() const override {
        if (kappa_ <= -0.5) return kNaN;
        if (std::fabs(kappa_) <= 0.05)
            return alpha_ * small_shape_standardized_moments()[1];
        if (kappa_ == 1.0) return alpha_;
        return std::exp(std::log(alpha_) + 0.5 * log_power_variance(kappa_) -
                        std::log(std::fabs(kappa_)));
    }

    double skewness() const override {
        if (kappa_ <= -1.0 / 3.0) return kNaN;
        if (std::fabs(kappa_) <= 0.05) return small_shape_standardized_moments()[2];
        if (kappa_ == 1.0) return -2.0;
        const double l1 = math::special::log_gamma(1.0 + kappa_);
        const double l2 = math::special::log_gamma(1.0 + 2.0 * kappa_);
        const double l3 = math::special::log_gamma(1.0 + 3.0 * kappa_);
        if (std::isinf(l3) && l3 > 0.0) return -kInf;
        const double largest = std::max(l3, std::max(l1 + l2, 3.0 * l1));
        const double centered = std::exp(l3 - largest) -
                                3.0 * std::exp(l1 + l2 - largest) +
                                2.0 * std::exp(3.0 * l1 - largest);
        return centered == 0.0
                   ? 0.0
                   : -std::copysign(1.0, kappa_) * std::copysign(1.0, centered) *
                         std::exp(largest + std::log(std::fabs(centered)) -
                                  1.5 * log_power_variance(kappa_));
    }

    double kurtosis() const override {
        if (kappa_ <= -0.25) return kNaN;
        if (std::fabs(kappa_) <= 0.05) return small_shape_standardized_moments()[3];
        if (kappa_ == 1.0) return 9.0;
        const double l1 = math::special::log_gamma(1.0 + kappa_);
        const double l2 = math::special::log_gamma(1.0 + 2.0 * kappa_);
        const double l3 = math::special::log_gamma(1.0 + 3.0 * kappa_);
        const double l4 = math::special::log_gamma(1.0 + 4.0 * kappa_);
        if (std::isinf(l4) && l4 > 0.0) return kInf;
        const double largest = std::max(std::max(l4, l1 + l3),
                                        std::max(2.0 * l1 + l2, 4.0 * l1));
        const double centered =
            std::exp(l4 - largest) - 4.0 * std::exp(l1 + l3 - largest) +
            6.0 * std::exp(2.0 * l1 + l2 - largest) -
            3.0 * std::exp(4.0 * l1 - largest);
        return std::exp(largest + std::log(centered) -
                        2.0 * log_power_variance(kappa_));
    }

    double minimum() const override {
        if (kappa_ >= 0.0) return -kInf;
        return xi_ + alpha_ / kappa_;
    }
    double maximum() const override {
        if (kappa_ <= 0.0) return kInf;
        return xi_ + alpha_ / kappa_;
    }

    // --- Distribution functions ---
    double pdf(double x) const override { return std::exp(log_pdf(x)); }

    double log_pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("GEV: invalid parameters");
        if (x < minimum() || x > maximum() || std::isinf(x)) return -kInf;
        if (kappa_ > 0.0 && x == maximum())
            return kappa_ < 1.0 ? -kInf : kappa_ == 1.0 ? -std::log(alpha_) : kInf;
        if (kappa_ < 0.0 && x == minimum()) return -kInf;
        const double y = distribution_numerics::hosking_shape_transform(x, xi_, alpha_, kappa_);
        const double value = -(1.0 - kappa_) * y - std::exp(-y) - std::log(alpha_);
        return std::isnan(value) ? -kInf : value;
    }

    double cdf(double x) const override { return std::exp(log_cdf(x)); }

    double log_cdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("GEV: invalid parameters");
        if (x <= minimum()) return -kInf;
        if (x >= maximum()) return 0.0;
        return -std::exp(-distribution_numerics::hosking_shape_transform(
            x, xi_, alpha_, kappa_));
    }

    double ccdf(double x) const override { return -corehydro::numerics::expm1(log_cdf(x)); }

    double log_ccdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("GEV: invalid parameters");
        if (x <= minimum()) return 0.0;
        if (x >= maximum()) return -kInf;
        const double y =
            distribution_numerics::hosking_shape_transform(x, xi_, alpha_, kappa_);
        const double exponential = std::exp(-y);
        return exponential == 0.0 ? -y : corehydro::numerics::log1mexp(-exponential);
    }

    double inverse_cdf(double probability) const override {
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        if (!parameters_valid_) throw std::out_of_range("GEV: invalid parameters");
        return interior_quantile(xi_, alpha_, kappa_, std::log(-std::log(probability)));
    }

    double inverse_ccdf(double probability) const override {
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return maximum();
        if (probability == 1.0) return minimum();
        if (!parameters_valid_) throw std::out_of_range("GEV: invalid parameters");
        return interior_quantile(
            xi_, alpha_, kappa_, std::log(-corehydro::numerics::log1p(-probability)));
    }

    std::vector<std::vector<double>> parameter_set_quantiles(
        const std::vector<std::vector<double>>& parameter_sets,
        const std::vector<double>& probabilities, std::vector<bool>& valid_flags) const override {
        const std::size_t count = parameter_sets.size();
        const int arity = number_of_parameters();
        for (std::size_t i = 0; i < count; ++i) {
            if (static_cast<int>(parameter_sets[i].size()) != arity) {
                throw std::invalid_argument("Each parameter set must have exactly " +
                                            std::to_string(arity) + " parameters.");
            }
        }
        const std::size_t m = probabilities.size();
        std::vector<double> logarithms(m, 0.0);
        std::vector<bool> interior(m, false);
        for (std::size_t k = 0; k < m; ++k) {
            const double p = probabilities[k];
            interior[k] = p > 0.0 && p < 1.0;
            if (interior[k]) logarithms[k] = std::log(-std::log(p));
        }

        std::vector<std::vector<double>> result(count, std::vector<double>(m, kNaN));
        valid_flags.assign(count, false);
        GeneralizedExtremeValue probe(xi_, alpha_, kappa_);
        for (std::size_t i = 0; i < count; ++i) {
            const double xi = parameter_sets[i][0];
            const double alpha = parameter_sets[i][1];
            const double kappa = parameter_sets[i][2];
            valid_flags[i] = validate(xi, alpha, kappa);
            if (!valid_flags[i]) continue;
            bool applied = false;
            for (std::size_t k = 0; k < m; ++k) {
                if (interior[k]) {
                    result[i][k] = interior_quantile(xi, alpha, kappa, logarithms[k]);
                    continue;
                }
                if (!applied) {
                    probe.set_parameters(xi, alpha, kappa);
                    applied = true;
                }
                result[i][k] = probe.inverse_cdf(probabilities[k]);
            }
        }
        return result;
    }

    double log_likelihood(const std::vector<double>& sample) const {
        double ll = 0.0;
        for (double v : sample) ll += log_pdf(v);
        if (std::isnan(ll) || std::isinf(ll)) return -kInf;
        return ll;
    }

   private:
    static double refine_linear_moment_shape(double k, double tau3, double ln2, double ln3) {
        double ratio = 0.0;
        double derivative = 0.0;
        if (k == 0.0) {
            ratio = ln3 / ln2;
            derivative = 2.0 * ln3 * (ln2 - ln3) / ln2;
        } else {
            const double a = -corehydro::numerics::expm1(-k * ln3);
            const double b = -corehydro::numerics::expm1(-k * ln2);
            ratio = a / b;
            derivative =
                2.0 * (ln3 * std::exp(-k * ln3) * b - ln2 * std::exp(-k * ln2) * a) / (b * b);
        }
        const double refined = k - (2.0 * ratio - 3.0 - tau3) / derivative;
        return is_finite(refined) ? refined : k;
    }

    static double interior_quantile(double xi, double alpha, double kappa, double logarithm) {
        const double product = kappa * logarithm;
        const double unit_quantile =
            product == -kInf
                ? 1.0 / kappa
                : distribution_numerics::scaled_exprel_product(1.0, -logarithm, product);
        const double displacement =
            product == -kInf
                ? alpha / kappa
                : distribution_numerics::scaled_exprel_product(alpha, -logarithm, product);
        return std::isinf(displacement) && is_finite(unit_quantile)
                   ? alpha * (xi / alpha + unit_quantile)
                   : xi + displacement;
    }

    distribution_numerics::Constraints legacy_parameter_constraints(
        const std::vector<double>& sample) const {
        auto initials = parameters_from_linear_moments(data::linear_moments(sample));
        std::vector<double> lowers(3, 0.0);
        std::vector<double> uppers(3, 0.0);
        if (initials[0] == 0.0) initials[0] = kDoubleMachineEpsilon;
        const double loc_exp = std::ceil(std::log10(std::fabs(initials[0])) + 1.0);
        lowers[0] = -std::pow(10.0, loc_exp);
        uppers[0] = std::pow(10.0, loc_exp);
        lowers[1] = kDoubleMachineEpsilon;
        uppers[1] = std::pow(10.0, std::ceil(std::log10(std::fabs(initials[1])) + 1.0));
        lowers[2] = -10.0;
        uppers[2] = 10.0;
        if (initials[2] <= lowers[2] || initials[2] >= uppers[2]) initials[2] = 0.0;
        return {initials, lowers, uppers};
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
        std::vector<double> lowers(3, 0.0);
        std::vector<double> uppers(3, 0.0);
        const auto [minimum_it, maximum_it] =
            std::minmax_element(sample.begin(), sample.end());
        distribution_numerics::location_parameter_bounds(
            initials[0], initials[1], *minimum_it, *maximum_it, false, lowers[0], uppers[0]);
        distribution_numerics::positive_parameter_bounds(initials[1], lowers[1], uppers[1]);
        lowers[2] = -10.0;
        uppers[2] = 10.0;
        if (!is_finite(initials[2]) || initials[2] <= lowers[2] || initials[2] >= uppers[2])
            initials[2] = 0.0;
        return {initials, lowers, uppers};
    }

    static double log_power_variance(double power) {
        const double first = math::special::log_gamma(1.0 + power);
        const double second = math::special::log_gamma(1.0 + 2.0 * power);
        return std::isinf(second) && second > 0.0
                   ? kInf
                   : second + corehydro::numerics::log1mexp(2.0 * first - second);
    }

    static double normalized_log_gamma_difference(double kappa, int order) {
        double sum = 0.0;
        double power = 1.0;
        for (int n = order; n <= 32; ++n) {
            const double factor =
                order == 2 ? std::pow(2.0, n) - 2.0
                           : order == 3
                                 ? std::pow(3.0, n) - 3.0 * std::pow(2.0, n) + 3.0
                                 : std::pow(4.0, n) - 4.0 * std::pow(3.0, n) +
                                       6.0 * std::pow(2.0, n) - 4.0;
            sum += (n % 2 == 0 ? 1.0 : -1.0) * math::special::zeta_integer(n) * factor * power / n;
            power *= kappa;
        }
        return sum;
    }

    std::vector<double> small_shape_standardized_moments() const {
        const double k = kappa_;
        if (k == 0.0)
            return {kEuler, kPi / std::sqrt(6.0), 1.1395470994046487, 5.4};
        const double logarithm = math::special::log_gamma_one_plus(k);
        const double mean_value =
            -(logarithm / k) * distribution_numerics::exprel(logarithm);
        const double a = normalized_log_gamma_difference(k, 2);
        const double b = normalized_log_gamma_difference(k, 3);
        const double c = normalized_log_gamma_difference(k, 4);
        const double a2 = k * k * a;
        const double b3 = k * k * k * b;
        const double c4 = k * k * k * k * c;
        const double u = std::expm1(a2);
        const double v = std::expm1(b3);
        const double variance = a * distribution_numerics::exprel(a2);
        const double third = b * distribution_numerics::exprel(b3);
        const double fourth = c * distribution_numerics::exprel(c4);
        const double skew_value =
            -(k * variance * variance * (3.0 + u) +
              std::exp(3.0 * a2) * third) /
            (variance * std::sqrt(variance));
        const double kurtosis_value =
            (variance * variance *
                 (3.0 + u * (16.0 + u * (15.0 + u * (6.0 + u)))) +
             12.0 * k * third * std::exp(3.0 * a2) * a *
                 distribution_numerics::exprel(3.0 * a2) +
             std::exp(6.0 * a2) *
                 (k * k * third * third * (6.0 + v * (4.0 + v)) +
                  std::exp(4.0 * b3) * fourth)) /
            (variance * variance);
        return {mean_value, std::exp(logarithm) * std::sqrt(variance), skew_value,
                kurtosis_value};
    }

    // kNearZero / kNaN / kInf are inherited (protected) from UnivariateDistributionBase.
    static double sign(double x) { return (x > 0) - (x < 0); }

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
