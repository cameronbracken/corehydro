// ported from: Numerics/Distributions/Univariate/GammaDistribution.cs @ f97fb00
//
// Gamma distribution with scale theta and shape kappa. Logic mirrors the C# source
// method-for-method. The WPF helpers and IBootstrappable are not ported (desktop concerns).
// v2.3.0 sync (@ f97fb00):
// - mode() returns 0.0 when kappa <= 1.0 (was NaN).
// - linear_moments_from_parameters() uses Gamma::ratio_half(alpha) to avoid large-shape overflow.
// - Adds mle_nr(sample) with the new_theta = mean / new_k fix (was dividing by old kappa_).
// - cdf()/ccdf()/inverse_cdf() delegate directly to Gamma::lower_incomplete / upper_incomplete /
//   inverse_incomplete_ratio (with Gamma::log_gamma_one_plus and tools::log1mexp for tiny units).
// - frequency_factor_kp() / partial_kp() remove the |C| < 0.0001 snap, use Horner-form
//   cornish_fisher_frequency_factor(), and use reflected signed Wilson-Hilferty for |C| > 2.
// - quantile_gradient() uses the exact incomplete-gamma quantile shape derivative.
#pragma once
#include <string>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/i_bootstrappable.hpp"
#include "corehydro/numerics/distributions/base/i_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_linear_moment_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_standard_error.hpp"
#include "corehydro/numerics/distributions/base/gamma_distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/math/differentiation/numerical_derivative.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/math/rootfinding/newton_raphson.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

namespace sf = corehydro::numerics::math::special;

class GammaDistribution : public UnivariateDistributionBase,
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

    // Constructs a Gamma distribution with scale theta = 10 and shape kappa = 2.
    GammaDistribution() { set_parameters(10.0, 2.0); }

    // Constructs a Gamma distribution with given scale theta and shape kappa.
    GammaDistribution(double scale, double shape) { set_parameters(scale, shape); }

    double theta() const { return theta_; }
    double kappa() const { return kappa_; }
    double rate()  const { return 1.0 / theta_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::GammaDistribution;
    }
    int number_of_parameters() const override { return 2; }
    std::vector<double> get_parameters() const override { return {theta_, kappa_}; }

    void set_parameters(double scale, double shape) {
        parameters_valid_ = validate(scale, shape);
        theta_ = scale;
        kappa_ = shape;
    }
    void set_parameters(const std::vector<double>& p) override { require_parameter_count(p); set_parameters(p[0], p[1]); }

    // --- Moments / support ---
    double mean() const override { return kappa_ * theta_; }

    double median() const override { return inverse_cdf(0.5); }

    double mode() const override {
        if (kappa_ > 1.0)
            return (kappa_ - 1.0) * theta_;
        // For shape <= 1 the density is nonincreasing on (0, inf), so the mode is the lower bound.
        return 0.0;
    }

    double standard_deviation() const override {
        return theta_ * std::sqrt(kappa_);
    }

    double skewness() const override { return 2.0 / std::sqrt(kappa_); }

    double kurtosis() const override { return 3.0 + 6.0 / kappa_; }

    double minimum() const override { return 0.0; }
    double maximum() const override { return kInf; }

    // --- Distribution functions ---
    double pdf(double x) const override { return std::exp(log_pdf(x)); }

    double log_pdf(double x) const override {
        if (!parameters_valid_) throw std::invalid_argument("GammaDistribution: invalid parameters");
        if (x < 0.0 || x == kInf) return -kInf;
        if (x == 0.0)
            return kappa_ == 1.0 ? -std::log(theta_)
                                 : kappa_ < 1.0 ? kInf : -kInf;
        const double unit = x / theta_;
        const double value = unit == 0.0 && x > 0.0
                                 ? (kappa_ - 1.0) * (std::log(x) - std::log(theta_)) -
                                       sf::log_gamma(kappa_) - std::log(theta_)
                                 : distribution_numerics::gamma_log_density(kappa_, unit) -
                                       std::log(theta_);
        return std::isnan(value) ? -kInf : value;
    }

    double cdf(double x) const override {
        if (!parameters_valid_) throw std::invalid_argument("GammaDistribution: invalid parameters");
        if (x <= 0.0) return 0.0;
        const double unit = x / theta_;
        return unit == 0.0 ? std::exp(log_cdf(x)) : sf::lower_incomplete(kappa_, unit);
    }

    double log_cdf(double x) const override {
        if (!parameters_valid_) throw std::invalid_argument("GammaDistribution: invalid parameters");
        if (x <= 0.0) return -kInf;
        const double unit = x / theta_;
        return unit == 0.0
                   ? kappa_ * (std::log(x) - std::log(theta_)) -
                         sf::log_gamma_one_plus(kappa_)
                   : distribution_numerics::gamma_log_cdf(kappa_, unit);
    }

    double ccdf(double x) const override {
        if (!parameters_valid_) throw std::invalid_argument("GammaDistribution: invalid parameters");
        if (x <= 0.0) return 1.0;
        const double unit = x / theta_;
        return unit == 0.0 ? std::exp(log_ccdf(x)) : sf::upper_incomplete(kappa_, unit);
    }

    double log_ccdf(double x) const override {
        if (!parameters_valid_) throw std::invalid_argument("GammaDistribution: invalid parameters");
        if (x <= 0.0) return 0.0;
        const double unit = x / theta_;
        return unit == 0.0 ? corehydro::numerics::log1mexp(log_cdf(x))
                           : distribution_numerics::gamma_log_survival(kappa_, unit);
    }

    double inverse_cdf(double probability) const override {
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        if (!parameters_valid_) throw std::invalid_argument("GammaDistribution: invalid parameters");
        if (kappa_ == 1.0) return -theta_ * corehydro::numerics::log1p(-probability);
        const double unit_quantile =
            sf::inverse_incomplete_ratio(kappa_, probability, false);
        return unit_quantile < 1e-200
                   ? std::exp(std::log(theta_) +
                              (std::log(probability) + sf::log_gamma_one_plus(kappa_)) /
                                  kappa_)
                   : unit_quantile * theta_;
    }

    // --- Parameter display names (X1; C# GammaDistribution.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Scale (\xCE\xB8)", "Shape (\xCE\xBA)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"\xCE\xB8", "\xCE\xBA"};
    }

    bool try_endpoint_tail_expansion(bool lower, double& power, double& log_power,
                                     double& log_coefficient) const override {
        if (!lower) return false;
        power = kappa_;
        log_power = 0.0;
        log_coefficient = -sf::log_gamma(power + 1.0) - power * std::log(theta_);
        return true;
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<GammaDistribution>(theta_, kappa_);
    }

    // --- Estimation ---
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        distribution_numerics::validate_sample(sample, 4, true);
        if (method == ParameterEstimationMethod::MethodOfMoments) {
            set_parameters(parameters_from_moments(data::product_moments(sample)));
        } else if (method == ParameterEstimationMethod::MethodOfLinearMoments) {
            set_parameters(parameters_from_linear_moments(data::linear_moments(sample)));
        } else if (method == ParameterEstimationMethod::MaximumLikelihood) {
            set_parameters(mle(sample));
        } else {
            throw std::invalid_argument("GammaDistribution: unsupported estimation method");
        }
    }

    // ParametersFromMoments: theta = sd^2 / mean, kappa = mean^2 / sd^2
    std::vector<double> parameters_from_moments(const std::vector<double>& moments) const {
        double mean = moments[0];
        double sd   = moments[1];
        double theta = sd * (sd / mean);
        double ratio = mean / sd;
        double kappa = ratio * ratio;
        return {theta, kappa};
    }

    // ParametersFromLinearMoments: rational-function approximation (Hosking)
    std::vector<double> parameters_from_linear_moments(
        const std::vector<double>& moments) const override {
        constexpr double A1 = -0.3080, A2 = -0.05812, A3 = 0.01765;
        constexpr double B1 = 0.7213,  B2 = -0.5947, B3 = -2.1817, B4 = 1.2113;
        double L1 = moments[0];
        double L2 = moments[1];
        double CV = L2 / L1;
        double T, theta, kappa;
        if (CV < 0.5) {
            T = kPi * CV * CV;
            kappa = (1.0 + A1 * T) / (T * (1.0 + T * (A2 + T * A3)));
        } else {
            T = 1.0 - CV;
            kappa = T * (B1 + T * B2) / (1.0 + T * (B3 + T * B4));
        }
        theta = L1 / kappa;
        return {theta, kappa};
    }

    // LinearMomentsFromParameters: L2 via Gamma::ratio_half (overflow-free), T3/T4 Hosking
    // approximation accurate to ~1e-6.
    std::vector<double> linear_moments_from_parameters(
        const std::vector<double>& parameters) const override {
        require_parameter_count(parameters);
        double alpha = parameters[1];  // shape
        double beta  = parameters[0];  // scale
        if (!validate(beta, alpha))
            throw std::out_of_range("GammaDistribution: invalid parameters");
        double L1 = alpha * beta;
        double L2 = std::fabs(beta / (std::sqrt(kPi) * sf::ratio_half(alpha)));
        constexpr double A0 = 0.32573501, A1 = 0.1686915,  A2 = 0.078327243, A3 = -0.0029120539;
        constexpr double B1 = 0.46697102, B2 = 0.24255406;
        constexpr double C0 = 0.12260172, C1 = 0.05373013,  C2 = 0.043384378, C3 = 0.011101277;
        constexpr double D1 = 0.18324466, D2 = 0.20166036;
        constexpr double E1 = 2.3807576,  E2 = 1.5931792,   E3 = 0.11618371;
        constexpr double F1 = 5.1533299,  F2 = 7.142526,    F3 = 1.9745056;
        constexpr double G1 = 2.1235833,  G2 = 4.1670213,   G3 = 3.1925299;
        constexpr double H1 = 9.0551443,  H2 = 26.649995,   H3 = 26.193668;
        double T3, T4;
        if (alpha >= 1.0) {
            T3 = std::pow(alpha, -0.5)
                 * (A0 + A1 * std::pow(alpha, -1) + A2 * std::pow(alpha, -2) + A3 * std::pow(alpha, -3))
                 / (1.0 + B1 * std::pow(alpha, -1) + B2 * std::pow(alpha, -2));
            T4 = (C0 + C1 * std::pow(alpha, -1) + C2 * std::pow(alpha, -2) + C3 * std::pow(alpha, -3))
                 / (1.0 + D1 * std::pow(alpha, -1) + D2 * std::pow(alpha, -2));
        } else {
            T3 = (1.0 + E1 * alpha + E2 * alpha * alpha + E3 * alpha * alpha * alpha)
                 / (1.0 + F1 * alpha + F2 * alpha * alpha + F3 * alpha * alpha * alpha);
            T4 = (1.0 + G1 * alpha + G2 * alpha * alpha + G3 * alpha * alpha * alpha)
                 / (1.0 + H1 * alpha + H2 * alpha * alpha + H3 * alpha * alpha * alpha);
        }
        return {L1, L2, T3, T4};
    }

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

   private:
    distribution_numerics::Constraints legacy_parameter_constraints(
        const std::vector<double>& sample) const {
        auto initials = parameters_from_moments(data::product_moments(sample));
        std::vector<double> lowers(2), uppers(2);
        lowers[0] = kDoubleMachineEpsilon;
        uppers[0] = std::pow(10.0, std::ceil(std::log10(initials[0]) + 1.0));
        lowers[1] = kDoubleMachineEpsilon;
        uppers[1] = std::pow(10.0, std::ceil(std::log10(initials[1]) + 1.0));
        return {initials, lowers, uppers};
    }

    distribution_numerics::Constraints robust_parameter_constraints(
        const std::vector<double>& sample) const {
        distribution_numerics::validate_sample(sample, 4, true);
        const double normalization = distribution_numerics::initialization_scale(sample);
        std::vector<double> normalized(sample.size());
        for (std::size_t i = 0; i < sample.size(); ++i)
            normalized[i] = sample[i] / normalization;
        auto initials = parameters_from_moments(data::product_moments(normalized));
        initials[0] *= normalization;
        std::vector<double> lowers(2), uppers(2);
        distribution_numerics::positive_parameter_bounds(
            initials[0], lowers[0], uppers[0]);
        distribution_numerics::positive_parameter_bounds(
            initials[1], lowers[1], uppers[1]);
        return {initials, lowers, uppers};
    }

   public:
    std::vector<double> mle(const std::vector<double>& sample) const {
        std::vector<double> initials, lowers, uppers;
        get_parameter_constraints(sample, initials, lowers, uppers);
        auto log_lh = [&sample](const std::vector<double>& x) {
            GammaDistribution g;
            g.set_parameters(x[0], x[1]);
            return g.log_likelihood(sample);
        };
        math::optimization::NelderMead solver(log_lh, 2, initials, lowers, uppers);
        solver.maximize();
        return solver.best_parameters();
    }

    // Estimates parameters via Newton-Raphson MLE (mirrors GammaDistribution.MLE_NR @ f97fb00).
    void mle_nr(const std::vector<double>& sample) {
        distribution_numerics::validate_sample(sample, 2, true);
        double ln_sum = 0.0;
        for (double v : sample) ln_sum += std::log(v);
        const double mean_val = data::mean(sample);
        const double s = std::log(mean_val) - ln_sum / static_cast<double>(sample.size());
        if (std::isnan(s))
            throw std::invalid_argument("Observation vector contains negative values.");
        const double k_hat =
            (3.0 - s + std::sqrt((s - 3.0) * (s - 3.0) + 24.0 * s)) / (12.0 * s);
        const double new_k = math::rootfinding::newton_raphson_solve(
            [s](double k) { return std::log(k) - sf::digamma(k) - s; },
            [](double k) { return 1.0 / k - sf::trigamma(k); }, k_hat, 0.000001, 100, true);
        const double new_theta = mean_val / new_k;
        set_parameters(new_theta, new_k);
    }

    // Gets the K frequency factor given the skewness coefficient through Cornish-Fisher
    // transformation (Fisher and Cornish, 1960) for abs(skew) <= 2, or Modified
    // Wilson-Hilferty transformation (Kirby, 1972) for abs(skew) > 2.
    static double frequency_factor_kp(double skewness, double probability) {
        if (!is_finite(skewness)) throw std::out_of_range("skewness must be finite");
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        double C = skewness;
        double absC = std::fabs(C);
        if (C == 0.0 || (absC < 1e-4 && (probability == 0.0 || probability == 1.0)))
            return Normal::standard_z(probability);

        if (absC <= 2.0) {
            double unused_deriv = 0.0;
            return cornish_fisher_frequency_factor(C, Normal::standard_z(probability), unused_deriv);
        } else {
            double sign = C > 0.0 ? 1.0 : (C < 0.0 ? -1.0 : 0.0);
            C = std::min(absC, 9.75);
            absC = std::fabs(C);

            double C2 = std::pow(absC, 2.0);
            double C3 = std::pow(absC, 3.0);
            double C4 = std::pow(absC, 4.0);
            double C5 = std::pow(absC, 5.0);
            double a0 = 0.00199447;
            double a1 = 0.48489;
            double a2 = 0.0230935;
            double a3 = -0.0152435;
            double a4 = 0.00160597;
            double a5 = -0.000055869;
            double A = 1.0 / (a0 + a1 * C + a2 * C2 + a3 * C3 + a4 * C4 + a5 * C5);
            double b0 = 0.990562;
            double b1 = 0.0319647;
            double b2 = -0.0274231;
            double b3 = 0.00777405;
            double b4 = -0.000571184;
            double b5 = 0.0000142077;
            double B = b0 + b1 * C + b2 * C2 + b3 * C3 + b4 * C4 + b5 * C5;
            double g0 = -0.00385205;
            double g1 = 1.00426;
            double g2 = 0.00651207;
            double g3 = -0.0149166;
            double g4 = 0.00163945;
            double g5 = -0.0000583804;
            double G = g0 + g1 * C + g2 * C2 + g3 * C3 + g4 * C4 + g5 * C5;
            double H = std::pow(B - 2.0 / absC / A, 1.0 / 3.0);
            return sign * A *
                   (std::pow(std::max(H, 1.0 - std::pow(G / 6.0, 2.0) +
                                             G / 6.0 * sign * Normal::standard_z(probability)),
                             3.0) -
                    B);
        }
    }

    // Gets the partial derivative of the frequency factor Kp with respect to skew.
    static double partial_kp(double skewness, double probability) {
        if (!is_finite(skewness)) throw std::out_of_range("skewness must be finite");
        distribution_numerics::validate_probability(probability);
        double C = skewness;
        double absC = std::fabs(C);
        if (absC <= 2.0) {
            double derivative = 0.0;
            cornish_fisher_frequency_factor(C, Normal::standard_z(probability), derivative);
            return derivative;
        } else {
            return math::differentiation::derivative(
                [probability](double x) { return frequency_factor_kp(x, probability); },
                skewness, 0.0001);
        }
    }

    // --- IBootstrappable (GammaDistribution.cs:315) ---
    std::unique_ptr<UnivariateDistributionBase> bootstrap(
        ParameterEstimationMethod estimation_method, int sample_size,
        int seed = -1) const override {
        auto new_distribution = std::make_unique<GammaDistribution>(theta_, kappa_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, estimation_method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

    // --- IStandardError (GammaDistribution.cs:894-1004) ---
    math::linalg::Matrix2D parameter_covariance(
        int sample_size, ParameterEstimationMethod estimation_method) const override {
        distribution_numerics::validate_sample_size(sample_size);
        if (estimation_method != ParameterEstimationMethod::MethodOfMoments &&
            estimation_method != ParameterEstimationMethod::MaximumLikelihood)
            throw std::logic_error(
                "GammaDistribution::parameter_covariance is only implemented for method of "
                "moments and maximum likelihood.");
        if (!parameters_valid_)
            throw std::out_of_range("GammaDistribution: invalid parameters");
        const double t = theta_;
        const double k = kappa_;
        const double n = static_cast<double>(sample_size);
        if (estimation_method == ParameterEstimationMethod::MethodOfMoments) {
            const double scaled = t / std::sqrt(n);
            const double cov01 = -2.0 * (t / n) * (k + 1.0);
            return {{(scaled * scaled) * (2.0 + 3.0 / k), cov01},
                    {cov01, 2.0 * (k / n) * (k + 1.0)}};
        }
        const double log_residual = std::log(distribution_numerics::gamma_scaled_fisher_residual(k));
        const double log_scale = std::log(t);
        const double log_shape = std::log(k);
        const double log_count = std::log(n);
        const double cov01 = -std::exp(log_scale + log_shape - log_count - log_residual);
        return {{std::exp(2.0 * log_scale - log_count +
                          distribution_numerics::log_sum(-log_residual, -log_shape)),
                 cov01},
                {cov01, std::exp(2.0 * log_shape - log_count - log_residual)}};
    }

    double quantile_variance(double probability, int sample_size,
                             ParameterEstimationMethod estimation_method) const override {
        distribution_numerics::validate_probability(probability);
        if (!parameters_valid_)
            throw std::out_of_range("GammaDistribution: invalid parameters");
        distribution_numerics::validate_sample_size(sample_size);
        double log_coefficient = 0.0;
        if (estimation_method == ParameterEstimationMethod::MaximumLikelihood) {
            log_coefficient = -std::log(distribution_numerics::gamma_scaled_fisher_residual(kappa_));
        } else if (estimation_method == ParameterEstimationMethod::MethodOfMoments) {
            log_coefficient = std::log(2.0) + distribution_numerics::log_sum(0.0, -std::log(kappa_));
        } else {
            throw std::logic_error(
                "GammaDistribution::quantile_variance is only implemented for method of moments "
                "and maximum likelihood.");
        }
        const double unit_quantile = sf::inverse_incomplete_ratio(kappa_, probability, false);
        double log_quantile = 0.0;
        double log_difference = 0.0;
        if (unit_quantile < 1e-200) {
            log_quantile = (std::log(probability) + sf::log_gamma_one_plus(kappa_)) / kappa_;
            if (std::isinf(log_quantile) && log_quantile < 0.0) return 0.0;
            log_difference =
                log_quantile + std::log(std::fabs(1.0 - sf::digamma(1.0 + kappa_) + log_quantile));
        } else {
            log_quantile = std::log(unit_quantile);
            const double deriv =
                distribution_numerics::gamma_quantile_shape_derivative(kappa_, unit_quantile);
            log_difference = std::log(std::fabs(unit_quantile - kappa_ * deriv));
        }
        const double log_variance = distribution_numerics::log_sum(
            2.0 * log_quantile - std::log(kappa_), log_coefficient + 2.0 * log_difference);
        return std::exp(2.0 * std::log(theta_) - std::log(static_cast<double>(sample_size)) +
                        log_variance);
    }

    // Gradient of the quantile function wrt {theta, kappa}: [unit-scale quantile,
    // theta * implicit shape derivative] (mirrors GammaDistribution.QuantileGradient @ f97fb00).
    std::vector<double> quantile_gradient(double probability) const override {
        distribution_numerics::validate_probability(probability);
        if (!parameters_valid_)
            throw std::out_of_range("GammaDistribution: invalid parameters");
        const double unit_quantile = sf::inverse_incomplete_ratio(kappa_, probability, false);
        double shape_derivative = 0.0;
        if (unit_quantile < 1e-200) {
            const double log_quantile =
                (std::log(probability) + sf::log_gamma_one_plus(kappa_)) / kappa_;
            const double logarithmic_derivative =
                (sf::digamma(1.0 + kappa_) - log_quantile) / kappa_;
            shape_derivative =
                std::exp(std::log(theta_) + log_quantile + std::log(logarithmic_derivative));
        } else {
            shape_derivative =
                theta_ * distribution_numerics::gamma_quantile_shape_derivative(
                             kappa_, unit_quantile);
        }
        return {unit_quantile, shape_derivative};
    }

    math::linalg::Matrix2D quantile_jacobian(const std::vector<double>& probabilities,
                                             double& determinant) const override {
        return distribution_numerics::quantile_jacobian(*this, 2, probabilities, determinant);
    }

    // ConditionalMoments override (C# GammaDistribution.cs:889): truncated-Gamma raw
    // moments via regularized lower incomplete gamma differences, converted to central
    // moments about the UNCONDITIONAL mean mu = alpha*beta.
    std::vector<double> conditional_moments(double a, double b) const override {
        if (a >= b) return {kNaN, kNaN, kNaN, kNaN};

        double alpha = kappa_;  // shape > 0
        double beta = theta_;   // scale > 0
        if (!(alpha > 0.0) || !(beta > 0.0)) return {kNaN, kNaN, kNaN, kNaN};

        // Effective bounds within support [0, inf)
        double A = std::max(0.0, a);
        double B = b;

        // Standardized bounds in z = x / beta
        double zA = A / beta;
        double zB = std::isinf(B) ? kInf : (B / beta);

        // Regularized lower incomplete gamma CDF P(s, z)
        auto Pg = [](double s, double z) {
            if (std::isinf(z) && z < 0.0) return 0.0;
            if (z <= 0.0) return 0.0;
            if (std::isinf(z)) return 1.0;
            return sf::lower_incomplete(s, z);  // P(s,z)
        };

        // Normalizing probability over (a,b): P0 = P(alpha, zB) - P(alpha, zA)
        double P0 = Pg(alpha, zB) - Pg(alpha, zA);
        if (P0 <= 1e-15) return {kNaN, kNaN, kNaN, kNaN};

        // For stability: Gamma(alpha+k)/Gamma(alpha) via log-gamma differences
        double lgAlpha = sf::log_gamma(alpha);
        double gr[5];  // gr[k] = Gamma(alpha+k)/Gamma(alpha)
        for (int k = 0; k <= 4; k++)
            gr[k] = std::exp(sf::log_gamma(alpha + k) - lgAlpha);

        // Truncated raw moments E[X^k | a < X < b], k = 1..4
        double EX[5];
        EX[0] = 1.0;  // by definition under conditioning
        for (int k = 1; k <= 4; k++) {
            double deltaPk = Pg(alpha + k, zB) - Pg(alpha + k, zA);
            EX[k] = std::pow(beta, k) * gr[k] * (deltaPk / P0);
        }

        // Central moments about the *unconditional* mean mu = alpha*beta
        double mu = alpha * beta;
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
    static double cornish_fisher_frequency_factor(double skew, double u, double& derivative) {
        const double u2 = u * u, u4 = u2 * u2, u6 = u4 * u2;
        const double p1 = (u2 - 1.0) / 6.0;
        const double p2 = u * (u2 - 7.0) / 144.0;
        const double p3 = -(6.0 * u4 + 14.0 * u2 - 32.0) / 12960.0;
        const double p4 = u * (9.0 * u4 + 256.0 * u2 - 433.0) / 622080.0;
        const double p5 = (12.0 * u6 - 143.0 * u4 - 923.0 * u2 + 1472.0) / 6531840.0;
        const double p6 = -u * (3753.0 * u6 + 4353.0 * u4 - 289517.0 * u2 - 289717.0) / 9405849600.0;
        derivative =
            p1 + skew * (2.0 * p2 + skew * (3.0 * p3 + skew * (4.0 * p4 + skew * (5.0 * p5 + skew * 6.0 * p6))));
        return u + skew * (p1 + skew * (p2 + skew * (p3 + skew * (p4 + skew * (p5 + skew * p6)))));
    }

    static bool validate(double scale, double shape) {
        if (std::isnan(scale) || std::isinf(scale) || scale <= 0.0) return false;
        if (std::isnan(shape) || std::isinf(shape) || shape <= 0.0) return false;
        return true;
    }

    double theta_ = 10.0;
    double kappa_ = 2.0;
};

}  // namespace corehydro::numerics::distributions
