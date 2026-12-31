// ported from: Numerics/Distributions/Univariate/PearsonTypeIII.cs @ f97fb00
//
// Pearson Type III distribution parameterized by mean mu, standard deviation sigma,
// and skew gamma. Reparameterizes to a shifted Gamma distribution.
// v2.3.0 sync (@ f97fb00):
// - conditional_moments: for |gamma| < 0.6 (kStandardizedMomentSkewLimit), exact
//   standardized_conditional_moments boundary recurrence replacing blended path.
// - log_pdf & log_tail: Knuth two-sum rounding residual (centered_unit_gamma_value) below
//   kCenteredGammaSkewLimit = 0.1.
// - inverse_cdf & quantile_gradient: widened use_local_quantile_expansion to
//   kLocalQuantileSkewLimit = 0.03 with order-8 Cornish-Fisher polynomial; calls
//   math::special::inverse_incomplete_ratio.
// - parameters_from_linear_moments & linear_moments_from_parameters: exact
//   math::special::ratio_half(alpha) (removes alpha >= 100 2-term branch).
// - parameter_covariance (IStandardError): kFisherSeriesLimit = 0.15 with B2..B36 Bernoulli
//   table and math::special::trigamma above; quantile_variance, quantile_gradient,
//   quantile_jacobian, IBootstrappable, and base vector overloads.
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/gamma_distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/i_bootstrappable.hpp"
#include "corehydro/numerics/distributions/base/i_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_linear_moment_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_standard_error.hpp"
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/gamma_distribution.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/math/special/factorial.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

namespace sf = corehydro::numerics::math::special;

class PearsonTypeIII : public UnivariateDistributionBase,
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

    // Constructs a Pearson Type III distribution with mean=100, sd=10, skew=0.
    PearsonTypeIII() { set_parameters(100.0, 10.0, 0.0); }

    // Constructs a Pearson Type III distribution with given mean, sd, and skew.
    PearsonTypeIII(double mean, double standard_deviation, double skew) {
        set_parameters(mean, standard_deviation, skew);
    }

    double mu() const { return mu_; }
    double sigma() const { return sigma_; }
    double gamma_param() const { return gamma_; }

    // Derived gamma-parameterization accessors (mirrors C# Xi/Beta/Alpha properties).
    double xi() const { return mu_ - sigma_ * (2.0 / gamma_); }
    double beta() const { return 0.5 * sigma_ * gamma_; }
    double alpha() const { return std::pow(2.0 / gamma_, 2.0); }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::PearsonTypeIII;
    }
    int number_of_parameters() const override { return 3; }
    std::vector<double> get_parameters() const override { return {mu_, sigma_, gamma_}; }

    void set_parameters(double mean, double standard_deviation, double skew) {
        parameters_valid_ = validate(mean, standard_deviation, skew);
        mu_ = mean;
        sigma_ = standard_deviation;
        gamma_ = skew;
    }
    void set_parameters(const std::vector<double>& p) override {
        require_parameter_count(p);
        set_parameters(p[0], p[1], p[2]);
    }

    // --- Moments / support ---
    double mean() const override { return mu_; }

    double median() const override { return inverse_cdf(0.5); }

    double mode() const override {
        return std::fabs(gamma_) >= 2.0 ? xi() : mu_ - sigma_ * (gamma_ / 2.0);
    }

    double standard_deviation() const override { return sigma_; }

    double skewness() const override { return gamma_; }

    double kurtosis() const override { return 3.0 + 6.0 / alpha(); }

    double minimum() const override { return gamma_ > 0.0 ? xi() : -kInf; }

    double maximum() const override { return gamma_ < 0.0 ? xi() : kInf; }

    // --- Distribution functions ---
    double pdf(double x) const override { return std::exp(log_pdf(x)); }

    double log_pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("PearsonTypeIII: invalid parameters");
        return log_pdf_static(mu_, sigma_, gamma_, x);
    }

    double cdf(double x) const override { return std::exp(log_cdf(x)); }

    double log_cdf(double x) const override { return log_tail(x, false); }

    double ccdf(double x) const override { return std::exp(log_ccdf(x)); }

    double log_ccdf(double x) const override { return log_tail(x, true); }

    double log_tail(double x, bool upper) const {
        if (!parameters_valid_) throw std::out_of_range("PearsonTypeIII: invalid parameters");
        return log_tail_static(mu_, sigma_, gamma_, x, upper);
    }

    double inverse_cdf(double probability) const override {
        if (std::isnan(probability) || probability < 0.0 || probability > 1.0)
            throw std::out_of_range("probability must be between 0 and 1");
        if (!parameters_valid_) throw std::out_of_range("PearsonTypeIII: invalid parameters");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        return inverse_cdf_static(mu_, sigma_, gamma_, probability);
    }

    // Static evaluators shared with LogPearsonTypeIII (mirrors C# internal statics).
    static double log_tail_static(double mu, double sigma, double gamma, double x, bool upper) {
        return log_tail_impl(mu, sigma, gamma, x, upper, use_centered_gamma_offset(gamma));
    }

    static double log_pdf_static(double mu, double sigma, double gamma, double x) {
        return log_pdf_impl(mu, sigma, gamma, x, use_centered_gamma_offset(gamma));
    }

    static double inverse_cdf_static(double mu, double sigma, double gamma, double probability) {
        const double z = Normal::standard_z(probability);
        if (gamma == 0.0) return mu + sigma * z;
        if (use_local_quantile_expansion(gamma, z))
            return mu + sigma * local_standard_quantile(gamma, z);
        const double shape = std::pow(2.0 / gamma, 2.0);
        const double unit = sf::inverse_incomplete_ratio(shape, probability, gamma < 0.0);
        return mu + sigma * ((gamma / 2.0) * (unit - shape));
    }

    // --- Parameter display names (X1; C# PearsonTypeIII.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Mean (\xC2\xB5)", "Std Dev (\xCF\x83)", "Skew (\xCE\xB3)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"\xC2\xB5", "\xCF\x83", "\xCE\xB3"};
    }

    bool try_endpoint_tail_expansion(bool /*lower*/, double& power, double& log_power,
                                     double& log_coefficient) const override {
        power = alpha();
        log_power = 0.0;
        log_coefficient = -sf::log_gamma(power + 1.0) - power * std::log(std::fabs(beta()));
        return true;
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<PearsonTypeIII>(mu_, sigma_, gamma_);
    }

    // --- Estimation ---
    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        distribution_numerics::validate_sample(sample, 4);
        if (method == ParameterEstimationMethod::MethodOfMoments) {
            auto moments = data::product_moments(sample);
            set_parameters(moments[0], moments[1], moments[2]);
        } else if (method == ParameterEstimationMethod::MethodOfLinearMoments) {
            set_parameters(parameters_from_linear_moments(data::linear_moments(sample)));
        } else if (method == ParameterEstimationMethod::MaximumLikelihood) {
            set_parameters(mle(sample));
        } else {
            throw std::logic_error("PearsonTypeIII: unsupported estimation method");
        }
    }

    std::unique_ptr<UnivariateDistributionBase> bootstrap(ParameterEstimationMethod method,
                                                          int sample_size,
                                                          int seed = -1) const override {
        auto new_distribution = std::make_unique<PearsonTypeIII>(mu_, sigma_, gamma_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

    std::vector<double> parameters_from_moments(const std::vector<double>& moments) const {
        return {moments[0], moments[1], moments[2]};
    }

    std::vector<double> moments_from_parameters(const std::vector<double>& parameters) const {
        PearsonTypeIII dist;
        dist.set_parameters(parameters);
        return {dist.mean(), dist.standard_deviation(), dist.skewness(), dist.kurtosis()};
    }

    // ParametersFromLinearMoments: rational-function approximation (Hosking) with exact
    // Gamma::ratio_half(alpha) (v2.3.0 @ f97fb00).
    std::vector<double> parameters_from_linear_moments(
        const std::vector<double>& moments) const override {
        double L1 = moments[0];
        double L2 = moments[1];
        double T3 = moments[2];
        if (T3 == 0.0) {
            return {L1, L2 * std::sqrt(kPi), 0.0};
        }
        double alpha_val = 0.0;
        double z = 0.0;
        if (std::fabs(T3) > 0.0 && std::fabs(T3) < 1.0 / 3.0) {
            z = 3.0 * kPi * T3 * T3;
            alpha_val = (1.0 + 0.2906 * z) / (z + 0.1882 * z * z + 0.0442 * z * z * z);
        } else if (std::fabs(T3) >= 1.0 / 3.0 && std::fabs(T3) < 1.0) {
            z = 1.0 - std::fabs(T3);
            alpha_val = (0.36067 * z - 0.59567 * z * z + 0.25361 * z * z * z) /
                        (1.0 - 2.78861 * z + 2.56096 * z * z - 0.77045 * z * z * z);
        }
        double gamma_val = 2.0 * std::pow(alpha_val, -0.5) * (T3 > 0.0 ? 1.0 : -1.0);
        double scaled_ratio = (std::isinf(alpha_val) && alpha_val > 0.0)
                                  ? 1.0
                                  : std::sqrt(alpha_val) * sf::ratio_half(alpha_val);
        double sigma_val = L2 * std::sqrt(kPi) * scaled_ratio;
        double mu_val = L1;
        return {mu_val, sigma_val, gamma_val};
    }

    // LinearMomentsFromParameters: rational-function approximation (Hosking) with exact
    // Gamma::ratio_half(alpha) (v2.3.0 @ f97fb00).
    std::vector<double> linear_moments_from_parameters(
        const std::vector<double>& parameters) const override {
        double mu_val = parameters[0];
        double sigma_val = parameters[1];
        double gamma_val = parameters[2];
        if (gamma_val == 0.0) {
            return {mu_val, sigma_val / std::sqrt(kPi), 0.0, 0.12260172};
        }
        double alpha_val = 4.0 / (gamma_val * gamma_val);
        double L1 = mu_val;
        double scaled_ratio = (std::isinf(alpha_val) && alpha_val > 0.0)
                                  ? 1.0
                                  : std::sqrt(alpha_val) * sf::ratio_half(alpha_val);
        double L2 = std::fabs(sigma_val) / (std::sqrt(kPi) * scaled_ratio);
        constexpr double A0 = 0.32573501, A1 = 0.1686915, A2 = 0.078327243, A3 = -0.0029120539;
        constexpr double B1 = 0.46697102, B2 = 0.24255406;
        constexpr double C0 = 0.12260172, C1 = 0.05373013, C2 = 0.043384378, C3 = 0.011101277;
        constexpr double D1 = 0.18324466, D2 = 0.20166036;
        constexpr double E1 = 2.3807576, E2 = 1.5931792, E3 = 0.11618371;
        constexpr double F1 = 5.1533299, F2 = 7.142526, F3 = 1.9745056;
        constexpr double G1 = 2.1235833, G2 = 4.1670213, G3 = 3.1925299;
        constexpr double H1 = 9.0551443, H2 = 26.649995, H3 = 26.193668;
        double T3 = 0.0, T4 = 0.0;
        if (alpha_val >= 1.0) {
            T3 = std::pow(alpha_val, -0.5) *
                 (A0 + A1 * std::pow(alpha_val, -1) + A2 * std::pow(alpha_val, -2) +
                  A3 * std::pow(alpha_val, -3)) /
                 (1.0 + B1 * std::pow(alpha_val, -1) + B2 * std::pow(alpha_val, -2));
            T4 = (C0 + C1 * std::pow(alpha_val, -1) + C2 * std::pow(alpha_val, -2) +
                  C3 * std::pow(alpha_val, -3)) /
                 (1.0 + D1 * std::pow(alpha_val, -1) + D2 * std::pow(alpha_val, -2));
        } else {
            T3 = (1.0 + E1 * alpha_val + E2 * alpha_val * alpha_val +
                  E3 * alpha_val * alpha_val * alpha_val) /
                 (1.0 + F1 * alpha_val + F2 * alpha_val * alpha_val +
                  F3 * alpha_val * alpha_val * alpha_val);
            T4 = (1.0 + G1 * alpha_val + G2 * alpha_val * alpha_val +
                  G3 * alpha_val * alpha_val * alpha_val) /
                 (1.0 + H1 * alpha_val + H2 * alpha_val * alpha_val +
                  H3 * alpha_val * alpha_val * alpha_val);
        }
        T3 *= (gamma_val > 0.0) - (gamma_val < 0.0);

        return {L1, L2, T3, T4};
    }

    void get_parameter_constraints(const std::vector<double>& sample,
                                   std::vector<double>& initials, std::vector<double>& lowers,
                                   std::vector<double>& uppers) const override {
        distribution_numerics::validate_sample(sample, 4);
        auto constraints = distribution_numerics::prefer_legacy_constraints(
            [&] { return legacy_parameter_constraints(sample); },
            [&] { return robust_parameter_constraints(sample); });
        initials = std::get<0>(constraints);
        lowers = std::get<1>(constraints);
        uppers = std::get<2>(constraints);
    }

    distribution_numerics::Constraints robust_parameter_constraints(
        const std::vector<double>& sample) const {
        distribution_numerics::validate_sample(sample, 4);
        const auto normal = Normal().robust_parameter_constraints(sample);
        const auto& normal_initials = std::get<0>(normal);
        std::vector<double> scaled(sample.size());
        for (std::size_t i = 0; i < sample.size(); ++i)
            scaled[i] = distribution_numerics::standardize(sample[i], normal_initials[0],
                                                           normal_initials[1]);
        double skew = data::product_moments(scaled)[2];
        if (!std::isfinite(skew) || skew <= -6.0 || skew >= 6.0) skew = 0.01;
        return {{normal_initials[0], normal_initials[1], skew},
                {std::get<1>(normal)[0], std::get<1>(normal)[1], -6.0},
                {std::get<2>(normal)[0], std::get<2>(normal)[1], 6.0}};
    }

    std::vector<double> mle(const std::vector<double>& sample) const {
        std::vector<double> initials, lowers, uppers;
        get_parameter_constraints(sample, initials, lowers, uppers);
        auto log_lh = [&sample](const std::vector<double>& x) {
            PearsonTypeIII p3;
            p3.set_parameters(x[0], x[1], x[2]);
            return p3.log_likelihood(sample);
        };
        math::optimization::NelderMead solver(log_lh, 3, initials, lowers, uppers);
        solver.maximize();
        return solver.best_parameters();
    }

    // --- IStandardError ---
    math::linalg::Matrix2D parameter_covariance(
        int sample_size, ParameterEstimationMethod method) const override {
        distribution_numerics::validate_sample_size(sample_size);
        if (method != ParameterEstimationMethod::MethodOfMoments &&
            method != ParameterEstimationMethod::MaximumLikelihood)
            throw std::logic_error(
                "PearsonTypeIII: parameter_covariance only supports MoM and MLE");
        if (!parameters_valid_) throw std::out_of_range("PearsonTypeIII: invalid parameters");

        double h = gamma_ * gamma_ / 4.0;
        double scaled_sigma = sigma_ / std::sqrt(static_cast<double>(sample_size));
        double s2 = scaled_sigma * scaled_sigma;
        math::linalg::Matrix2D covariance(3, std::vector<double>(3, 0.0));
        covariance[0][0] = s2;
        covariance[0][1] = covariance[1][0] = gamma_ * s2 / 2.0;

        if (method == ParameterEstimationMethod::MethodOfMoments) {
            covariance[1][1] = s2 * (0.5 + 1.5 * h);
            covariance[1][2] = covariance[2][1] =
                1.5 * sigma_ * gamma_ * (1.0 + h) / static_cast<double>(sample_size);
            covariance[2][2] =
                6.0 * (1.0 + h) * (1.0 + 5.0 * h) / static_cast<double>(sample_size);
        } else {
            if (!(std::fabs(gamma_) < kSqrt2))
                throw std::out_of_range(
                    "Regular three-parameter maximum-likelihood covariance requires absolute skew "
                    "below sqrt(2), equivalently gamma shape above two.");
            double t = 0.0;
            if (h < kFisherSeriesLimit) {
                double h2 = h * h, sum = 0.0;
                for (int k = 17; k >= 0; --k) sum = sum * h2 + kFisherBernoulli[k];
                t = sum + h / (2.0 * (1.0 - h) * (1.0 - h));
            } else {
                double shape = 1.0 / h;
                t = (sf::trigamma(shape) - 1.0 / (shape - 1.0) +
                     0.5 / ((shape - 1.0) * (shape - 1.0))) /
                    (h * h * h);
            }
            covariance[1][1] = s2 * (0.5 + h / (4.0 * (1.0 - h) * (1.0 - h) * t));
            covariance[1][2] = covariance[2][1] =
                sigma_ * gamma_ / (4.0 * (1.0 - h) * t * static_cast<double>(sample_size));
            covariance[2][2] = 1.0 / (t * static_cast<double>(sample_size));
        }
        return covariance;
    }

    double quantile_variance(double probability, int sample_size,
                             ParameterEstimationMethod method) const override {
        distribution_numerics::validate_probability(probability);
        distribution_numerics::validate_sample_size(sample_size);
        if (method != ParameterEstimationMethod::MethodOfMoments &&
            method != ParameterEstimationMethod::MaximumLikelihood)
            return kNaN;
        if (!parameters_valid_) throw std::out_of_range("PearsonTypeIII: invalid parameters");
        PearsonTypeIII standardized(0.0, 1.0, gamma_);
        auto covariance = standardized.parameter_covariance(sample_size, method);
        return distribution_numerics::scaled_quantile_variance(
            covariance, standardized.quantile_gradient(probability), sigma_);
    }

    std::vector<double> quantile_gradient(double probability) const override {
        distribution_numerics::validate_probability(probability);
        if (!parameters_valid_) throw std::out_of_range("PearsonTypeIII: invalid parameters");
        double z = Normal::standard_z(probability);
        if (gamma_ == 0.0) return {1.0, z, sigma_ * (z * z - 1.0) / 6.0};
        if (use_local_quantile_expansion(gamma_, z)) {
            double derivative = 0.0;
            double quantile = local_standard_quantile(gamma_, z, &derivative);
            return {1.0, quantile, sigma_ * derivative};
        }
        double a = alpha();
        double unit = sf::inverse_incomplete_ratio(a, probability, gamma_ < 0.0);
        double shape_derivative = distribution_numerics::gamma_quantile_shape_derivative(a, unit);
        double standardized = gamma_ / 2.0 * (unit - a);
        double skew_derivative = (unit + a) / 2.0 - a * shape_derivative;
        return {1.0, standardized, sigma_ * skew_derivative};
    }

    std::vector<double> quantile_gradient_for_moments(double probability) const {
        return quantile_gradient(probability);
    }

    math::linalg::Matrix2D quantile_jacobian(const std::vector<double>& probabilities,
                                             double& determinant) const override {
        return distribution_numerics::quantile_jacobian(*this, number_of_parameters(),
                                                        probabilities, determinant);
    }

    // ConditionalMoments override (v2.3.0 @ f97fb00): exact standardized boundary recurrence
    // for |gamma| < 0.6, blended truncated-gamma path for |gamma| >= 0.6.
    std::vector<double> conditional_moments(double a, double b) const override {
        if (a >= b) return {kNaN, kNaN, kNaN, kNaN};

        if (std::fabs(gamma_) < kStandardizedMomentSkewLimit)
            return standardized_conditional_moments(a, b, 1e-15);

        std::vector<double> m_pearson;
        auto pearson = try_pearson_conditional_moments(a, b, m_pearson, 1e-15);
        if (!pearson.first || !pearson.second) return {kNaN, kNaN, kNaN, kNaN};
        return m_pearson;
    }

   private:
    static constexpr double kCenteredGammaSkewLimit = 0.1;
    static constexpr double kLocalQuantileSkewLimit = 0.03;
    static constexpr double kLocalQuantileProductLimit = 0.2;
    static constexpr double kFisherSeriesLimit = 0.15;
    static constexpr double kStandardizedMomentSkewLimit = 0.6;

    static constexpr double kFisherBernoulli[18] = {
        1.0 / 6.0,
        -1.0 / 30.0,
        1.0 / 42.0,
        -1.0 / 30.0,
        5.0 / 66.0,
        -691.0 / 2730.0,
        7.0 / 6.0,
        -3617.0 / 510.0,
        43867.0 / 798.0,
        -174611.0 / 330.0,
        854513.0 / 138.0,
        -236364091.0 / 2730.0,
        8553103.0 / 6.0,
        -23749461029.0 / 870.0,
        8615841276005.0 / 14322.0,
        -7709321041217.0 / 510.0,
        2577687858367.0 / 6.0,
        -26315271553053477373.0 / 1919190.0,
    };

    static bool use_centered_gamma_offset(double gamma) {
        return std::fabs(gamma) < kCenteredGammaSkewLimit;
    }

    static double centered_unit_gamma_value(double mu, double sigma, double gamma, double shape,
                                            double x, double z, double& residual) {
        residual = 0.0;
        if (x == mu - sigma * (2.0 / gamma)) return 0.0;
        double offset = (2.0 / gamma) * z;
        double unit = shape + offset;
        double carried = unit - shape;
        residual = (shape - (unit - carried)) + (offset - carried);
        return unit;
    }

    static double log_tail_impl(double mu, double sigma, double gamma, double x, bool upper,
                                bool centered) {
        if (x <= (gamma > 0.0 ? mu - sigma * (2.0 / gamma) : -kInf)) return upper ? 0.0 : -kInf;
        if (x >= (gamma < 0.0 ? mu - sigma * (2.0 / gamma) : kInf)) return upper ? -kInf : 0.0;
        const double z = distribution_numerics::standardize(x, mu, sigma);
        const double normal = upper ? distribution_numerics::normal_log_survival(z)
                                    : distribution_numerics::normal_log_cdf(z);
        if (gamma == 0.0) return normal;
        if (use_local_tail_expansion(gamma, z)) {
            const double z2 = z * z;
            const double g2 = gamma * gamma;
            const double h2 = z2 - 1.0;
            const double h3 = z * (z2 - 3.0);
            const double h4 = z2 * z2 - 6.0 * z2 + 3.0;
            const double h5 = z * (z2 * z2 - 10.0 * z2 + 15.0);
            const double h6 = z2 * z2 * z2 - 15.0 * z2 * z2 + 45.0 * z2 - 15.0;
            const double h8 = z2 * z2 * z2 * z2 - 28.0 * z2 * z2 * z2 + 210.0 * z2 * z2 -
                              420.0 * z2 + 105.0;
            const double correction = gamma * h2 / 6.0 + g2 * (h3 / 16.0 + h5 / 72.0) +
                                      g2 * gamma * (h4 / 40.0 + h6 / 96.0 + h8 / 1296.0);
            const double relative =
                std::exp(-0.5 * z2 - std::log(kSqrt2PI) - normal) * correction;
            return normal + corehydro::numerics::log1p(upper ? relative : -relative);
        }
        if (centered) {
            double shape = std::pow(2.0 / gamma, 2.0);
            double residual = 0.0;
            double representable = centered_unit_gamma_value(mu, sigma, gamma, shape, x, z, residual);
            bool gamma_upper = (upper == (gamma > 0.0));
            double log_val = gamma_upper
                                 ? distribution_numerics::gamma_log_survival(shape, representable)
                                 : distribution_numerics::gamma_log_cdf(shape, representable);
            if (residual == 0.0 || !(representable > 0.0) || !is_finite(log_val)) return log_val;
            double hazard =
                std::exp(distribution_numerics::gamma_log_density(shape, representable) - log_val);
            double corrected = log_val + (gamma_upper ? -hazard : hazard) * residual;
            return is_finite(corrected) ? std::min(corrected, 0.0) : log_val;
        }
        const double unit = unit_gamma_value(mu, sigma, gamma, x, z);
        const double shape = std::pow(2.0 / gamma, 2.0);
        return upper == (gamma > 0.0) ? distribution_numerics::gamma_log_survival(shape, unit)
                                      : distribution_numerics::gamma_log_cdf(shape, unit);
    }

    static double log_pdf_impl(double mu, double sigma, double gamma, double x, bool centered) {
        if (x < (gamma > 0.0 ? mu - sigma * (2.0 / gamma) : -kInf) ||
            x > (gamma < 0.0 ? mu - sigma * (2.0 / gamma) : kInf) || std::isinf(x))
            return -kInf;
        const double z = distribution_numerics::standardize(x, mu, sigma);
        if (gamma == 0.0) return -0.5 * z * z - std::log(sigma) - std::log(kSqrt2PI);
        if (use_local_tail_expansion(gamma, z)) {
            const double z2 = z * z;
            const double g2 = gamma * gamma;
            const double correction =
                gamma * z * (z2 / 6.0 - 0.5) + g2 * (-z2 * z2 / 16.0 + z2 / 8.0 - 1.0 / 48.0) +
                g2 * gamma * z * z2 * (z2 / 40.0 - 1.0 / 24.0) +
                g2 * g2 * z2 * z2 * (1.0 / 64.0 - z2 / 96.0);
            return -0.5 * z2 - std::log(sigma) - std::log(kSqrt2PI) + correction;
        }
        if (centered) {
            double shape = std::pow(2.0 / gamma, 2.0);
            double residual = 0.0;
            double representable = centered_unit_gamma_value(mu, sigma, gamma, shape, x, z, residual);
            double log_val = distribution_numerics::gamma_log_density(shape, representable) -
                             std::log(sigma) - std::log(std::fabs(gamma) / 2.0);
            if (residual == 0.0 || !(representable > 0.0) || !is_finite(log_val)) return log_val;
            return log_val + residual * ((shape - representable) - 1.0) / representable;
        }
        const double unit = unit_gamma_value(mu, sigma, gamma, x, z);
        return distribution_numerics::gamma_log_density(std::pow(2.0 / gamma, 2.0), unit) -
               std::log(sigma) - std::log(std::fabs(gamma) / 2.0);
    }

    distribution_numerics::Constraints legacy_parameter_constraints(
        const std::vector<double>& sample) const {
        auto moments = data::product_moments(sample);
        std::vector<double> initials = {moments[0], moments[1], moments[2]};
        std::vector<double> lowers(3);
        std::vector<double> uppers(3);
        lowers[0] = -std::pow(10.0, std::ceil(std::log10(initials[0]) + 1.0));
        uppers[0] = std::pow(10.0, std::ceil(std::log10(initials[0]) + 1.0));
        lowers[1] = kDoubleMachineEpsilon;
        uppers[1] = std::pow(10.0, std::ceil(std::log10(initials[1]) + 1.0));
        lowers[2] = -6.0;
        uppers[2] = 6.0;
        if (initials[2] <= lowers[2] || initials[2] >= uppers[2]) {
            initials[2] = 0.01;
        }
        return {initials, lowers, uppers};
    }

    std::vector<double> standardized_conditional_moments(double a, double b, double p_min) const {
        const std::vector<double> undefined = {kNaN, kNaN, kNaN, kNaN};
        if (!parameters_valid_) return undefined;
        double g = gamma_;
        double za = distribution_numerics::standardize(a, mu_, sigma_);
        double zb = distribution_numerics::standardize(b, mu_, sigma_);

        bool upper_half = za > 0.0;
        auto tail = [g, upper_half](double z) {
            if (std::isinf(z)) return (z < 0.0) ? (upper_half ? 1.0 : 0.0)
                                                : (upper_half ? 0.0 : 1.0);
            return std::exp(log_tail_impl(0.0, 1.0, g, z, upper_half, true));
        };
        double mass = upper_half ? tail(za) - tail(zb) : tail(zb) - tail(za);
        if (!(mass > p_min)) return undefined;

        double h = g / 2.0;
        auto weight = [g, h](double z) {
            return std::isinf(z) ? 0.0 : (1.0 + h * z) * std::exp(log_pdf_impl(0.0, 1.0, g, z, true));
        };
        double wa = weight(za), wb = weight(zb);
        auto boundary = [](double power, double w) { return w == 0.0 ? 0.0 : power * w; };

        double J[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        J[0] = mass;
        J[1] = wa - wb;
        double pa = 1.0, pb = 1.0;
        for (int k = 1; k <= 3; ++k) {
            pa *= za;
            pb *= zb;
            J[k + 1] = k * h * J[k] + k * J[k - 1] + boundary(pa, wa) - boundary(pb, wb);
        }

        double s = sigma_, s2 = s * s;
        std::vector<double> moments = {mu_ + s * (J[1] / mass), s2 * (J[2] / mass),
                                       s2 * s * (J[3] / mass), s2 * s2 * (J[4] / mass)};
        for (double v : moments)
            if (!is_finite(v)) return undefined;
        return moments;
    }

    std::pair<bool, bool> try_pearson_conditional_moments(double a, double b,
                                                          std::vector<double>& moments,
                                                          double p_min) const {
        namespace fct = math::special::factorial;
        moments.clear();

        auto Phi = [](double x) { return 0.5 * (1.0 + std::erf(x / kSqrt2)); };
        auto phi = [](double x) { return std::exp(-0.5 * x * x) / kSqrt2PI; };

        auto trunc_std_normal_j = [&](double a_star, double b_star, int N, double* J) {
            bool a_neg_inf = std::isinf(a_star) && a_star < 0.0;
            bool b_pos_inf = std::isinf(b_star) && b_star > 0.0;
            double phiA = a_neg_inf ? 0.0 : phi(a_star);
            double phiB = b_pos_inf ? 0.0 : phi(b_star);
            double PhiA = a_neg_inf ? 0.0 : Phi(a_star);
            double PhiB = b_pos_inf ? 1.0 : Phi(b_star);

            J[0] = PhiB - PhiA;
            if (N == 0) return;
            J[1] = phiA - phiB;
            for (int n = 2; n <= N; n++) {
                double termA = a_neg_inf ? 0.0 : std::pow(a_star, n - 1) * phiA;
                double termB = b_pos_inf ? 0.0 : std::pow(b_star, n - 1) * phiB;
                J[n] = termA - termB + (n - 1) * J[n - 2];
            }
        };

        auto ez_pow = [](int n, double mu, double sigma, const double* J) {
            double D = J[0];
            if (!(D > 0)) return kNaN;

            double sum = 0.0;
            for (int j = 0; j <= n; j++) {
                double bin = fct::binomial_coefficient(n, j);
                double Ej = J[j] / D;
                sum += bin * std::pow(mu, n - j) * std::pow(sigma, j) * Ej;
            }
            return sum;
        };

        auto sigmoid = [](double x, double x0, double s) {
            return 1.0 / (1.0 + std::exp((x - x0) / s));
        };

        double lg_alpha = sf::log_gamma(alpha());
        if (std::isnan(lg_alpha) || std::isinf(lg_alpha)) return {false, false};

        try {
            bool pos = beta() > 0.0;
            double abs_beta = std::fabs(beta());

            double L, U;
            if (pos) {
                L = std::max(0.0, (a - xi()) / abs_beta);
                U = (std::isinf(b) && b > 0.0) ? kInf : std::max(0.0, (b - xi()) / abs_beta);
            } else {
                L = std::max(0.0, (xi() - b) / abs_beta);
                U = (std::isinf(a) && a > 0.0) ? kInf : std::max(0.0, (xi() - a) / abs_beta);
            }

            bool exact_ok = true;
            double EX_exact = kNaN, m2_exact = kNaN, m3_exact = kNaN, m4_exact = kNaN;

            auto cdf_gamma = [&](int r, double x) {
                double y = (pos ? (x - xi()) : (xi() - x)) / abs_beta;
                double P = sf::lower_incomplete(alpha() + r, y);
                return pos ? P : (1.0 - P);
            };

            double EY[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
            {
                double dP[5];
                for (int r = 0; r <= 4; r++) dP[r] = cdf_gamma(r, b) - cdf_gamma(r, a);

                double P0 = dP[0];
                if (!(P0 > p_min)) {
                    exact_ok = false;
                } else {
                    double gr[5];
                    for (int r = 0; r <= 4; r++)
                        gr[r] = std::exp(sf::log_gamma(alpha() + r) - lg_alpha);

                    for (int r = 0; r <= 4; r++) EY[r] = gr[r] * (dP[r] / P0);
                }
            }

            if (exact_ok) {
                double EY1 = EY[1], EY2 = EY[2], EY3 = EY[3], EY4 = EY[4];
                EX_exact = xi() + beta() * EY1;

                double c2Y = std::max(0.0, EY2 - EY1 * EY1);
                double c3Y = EY3 - 3.0 * EY1 * EY2 + 2.0 * EY1 * EY1 * EY1;
                double c4Y =
                    EY4 - 4.0 * EY1 * EY3 + 6.0 * EY1 * EY1 * EY2 - 3.0 * std::pow(EY1, 4);

                double dY = EY1 - alpha();

                double b1 = beta();
                double b2 = b1 * b1;
                double b3 = b2 * b1;
                double b4 = b3 * b1;
                m2_exact = b2 * (c2Y + dY * dY);
                m3_exact = b3 * (c3Y + 3.0 * dY * c2Y + dY * dY * dY);
                m4_exact =
                    b4 * (c4Y + 4.0 * dY * c3Y + 6.0 * dY * dY * c2Y + std::pow(dY, 4));
            }

            bool wh_ok = true;
            double EX_wh = kNaN, m2_wh = kNaN, m3_wh = kNaN, m4_wh = kNaN;

            if (!(alpha() > 0.0) || std::isinf(alpha()) || std::isnan(alpha())) {
                wh_ok = false;
            } else {
                double muZ = 1.0 - 1.0 / (9.0 * alpha());
                double sigZ = std::sqrt(1.0 / (9.0 * alpha()));

                double ell = (L <= 0.0) ? 0.0 : std::pow(L / alpha(), 1.0 / 3.0);
                double uuu = (std::isinf(U) && U > 0.0)
                                 ? kInf
                                 : (U <= 0.0 ? 0.0 : std::pow(U / alpha(), 1.0 / 3.0));

                double a_star_z = (std::isinf(ell) && ell < 0.0) ? -kInf : (ell - muZ) / sigZ;
                double b_star_z = (std::isinf(uuu) && uuu > 0.0) ? kInf : (uuu - muZ) / sigZ;

                double Jz[13];
                trunc_std_normal_j(a_star_z, b_star_z, 12, Jz);
                double Dz = Jz[0];
                if (!(Dz > p_min) || std::isnan(Dz)) {
                    wh_ok = false;
                } else {
                    double EZ3 = ez_pow(3, muZ, sigZ, Jz);
                    double EZ6 = ez_pow(6, muZ, sigZ, Jz);
                    double EZ9 = ez_pow(9, muZ, sigZ, Jz);
                    double EZ12 = ez_pow(12, muZ, sigZ, Jz);

                    if (!is_finite(EZ3) || !is_finite(EZ6) || !is_finite(EZ9) ||
                        !is_finite(EZ12)) {
                        wh_ok = false;
                    } else {
                        EX_wh = xi() + beta() * (alpha() * EZ3);

                        double EW2 = (EZ6 - 2.0 * EZ3 + 1.0);
                        double EW3 = (EZ9 - 3.0 * EZ6 + 3.0 * EZ3 - 1.0);
                        double EW4 = (EZ12 - 4.0 * EZ9 + 6.0 * EZ6 - 4.0 * EZ3 + 1.0);

                        double BA = beta() * alpha();
                        double BA2 = BA * BA, BA3 = BA2 * BA, BA4 = BA3 * BA;
                        m2_wh = BA2 * EW2;
                        m3_wh = BA3 * EW3;
                        m4_wh = BA4 * EW4;
                    }
                }
            }

            bool normal_ok = true;
            double EX_n = kNaN, m2_n = kNaN, m3_n = kNaN, m4_n = kNaN;

            {
                if (!(alpha() > 0.0) || std::isnan(alpha()) || std::isinf(alpha())) {
                    normal_ok = false;
                } else {
                    double s = std::sqrt(alpha());
                    double a_star = (L - alpha()) / s;
                    double b_star = (std::isinf(U) && U > 0.0) ? kInf : (U - alpha()) / s;

                    double J[5];
                    trunc_std_normal_j(a_star, b_star, 4, J);
                    double D = J[0];
                    if (!(D > p_min)) {
                        normal_ok = false;
                    } else {
                        double ET[5];
                        for (int m = 0; m <= 4; m++) ET[m] = J[m] / D;

                        double EYnorm[5];
                        EYnorm[0] = 1.0;
                        for (int j = 1; j <= 4; j++) {
                            double sum = 0.0;
                            for (int m = 0; m <= j; m++) {
                                double bin = fct::binomial_coefficient(j, m);
                                sum += bin * std::pow(alpha(), j - m) * std::pow(s, m) * ET[m];
                            }
                            EYnorm[j] = sum;
                        }

                        EX_n = xi() + beta() * EYnorm[1];

                        double CY[5];
                        CY[0] = 1.0;
                        CY[1] = 0.0;
                        for (int k = 2; k <= 4; k++) {
                            double sum = 0.0;
                            for (int m = 0; m <= k; m++) {
                                double bin = fct::binomial_coefficient(k, m);
                                sum += bin * std::pow(-alpha(), k - m) * EYnorm[m];
                            }
                            CY[k] = sum;
                        }

                        double b1 = beta(), b2 = b1 * b1, b3 = b2 * b1, b4 = b3 * b1;
                        m2_n = b2 * CY[2];
                        m3_n = b3 * CY[3];
                        m4_n = b4 * CY[4];

                        if (!(is_finite(EX_n) && is_finite(m2_n) && is_finite(m3_n) &&
                              is_finite(m4_n)))
                            normal_ok = false;
                    }
                }
            }

            if (!exact_ok && !wh_ok && !normal_ok) return {true, false};

            double abs_gamma1 = 2.0 / std::sqrt(alpha());

            double wWH = sigmoid(abs_gamma1, 0.10, 0.03);
            if (!wh_ok) wWH = 0.0;
            if (!exact_ok) wWH = 1.0;

            double EX_we = wWH * EX_wh + (1.0 - wWH) * EX_exact;
            double m2_we = wWH * m2_wh + (1.0 - wWH) * m2_exact;
            double m3_we = wWH * m3_wh + (1.0 - wWH) * m3_exact;
            double m4_we = wWH * m4_wh + (1.0 - wWH) * m4_exact;

            double wN = sigmoid(abs_gamma1, 1e-3, 3e-4);
            if (!normal_ok) wN = 0.0;

            double EX = wN * EX_n + (1.0 - wN) * EX_we;
            double m2 = wN * m2_n + (1.0 - wN) * m2_we;
            double m3 = wN * m3_n + (1.0 - wN) * m3_we;
            double m4 = wN * m4_n + (1.0 - wN) * m4_we;

            moments = {EX, m2, m3, m4};
            return {true, true};
        } catch (...) {
            return {false, true};
        }
    }

    static bool validate(double mean, double sd, double skew) {
        if (std::isnan(mean) || std::isinf(mean)) return false;
        if (std::isnan(sd) || std::isinf(sd) || sd <= 0.0) return false;
        if (std::isnan(skew) || std::isinf(skew)) return false;
        if (skew > 6.0 || skew < -6.0) return false;
        return true;
    }

    static double unit_gamma_value(double mean, double sd, double skew, double x, double z) {
        if (x == mean - sd * (2.0 / skew)) return 0.0;
        return std::fabs(skew) < 1.0
                   ? std::pow(2.0 / skew, 2.0) * (1.0 + (skew / 2.0) * z)
                   : distribution_numerics::standardize(x, mean - sd * (2.0 / skew),
                                                        0.5 * sd * skew);
    }

    static bool use_local_tail_expansion(double skew, double z) {
        return std::fabs(skew) <= 1e-3 &&
               std::fabs(skew) * std::pow(1.0 + std::fabs(z), 3.0) <= 1e-3;
    }

    static bool use_local_quantile_expansion(double skew, double z) {
        double abs_gamma = std::fabs(skew);
        return abs_gamma <= kLocalQuantileSkewLimit &&
               abs_gamma * (1.0 + std::fabs(z)) <= kLocalQuantileProductLimit;
    }

    static double local_standard_quantile(double gamma, double z, double* derivative = nullptr) {
        const double z2 = z * z, z4 = z2 * z2, z6 = z4 * z2, z8 = z4 * z4;
        const double p1 = (z2 - 1.0) / 6.0;
        const double p2 = z * (z2 - 7.0) / 144.0;
        const double p3 = -(3.0 * z4 + 7.0 * z2 - 16.0) / 6480.0;
        const double p4 = z * (9.0 * z4 + 256.0 * z2 - 433.0) / 622080.0;
        const double p5 = (12.0 * z6 - 243.0 * z4 - 923.0 * z2 + 1472.0) / 6531840.0;
        const double p6 =
            -z * (3753.0 * z6 + 4353.0 * z4 - 289517.0 * z2 - 289717.0) / 9405849600.0;
        const double p7 =
            (270.0 * z8 + 4614.0 * z6 - 9513.0 * z4 - 104989.0 * z2 + 35968.0) / 7054387200.0;
        const double p8 = -z *
                          (5139.0 * z8 + 547848.0 * z6 + 2742210.0 * z4 - 7016224.0 * z2 -
                           37501325.0) /
                          5417769369600.0;
        if (derivative != nullptr) {
            *derivative =
                p1 + gamma * (2.0 * p2 +
                              gamma * (3.0 * p3 +
                                       gamma * (4.0 * p4 +
                                                gamma * (5.0 * p5 +
                                                         gamma * (6.0 * p6 +
                                                                  gamma * (7.0 * p7 +
                                                                           gamma * 8.0 * p8))))));
        }
        return z +
               gamma *
                   (p1 +
                    gamma *
                        (p2 +
                         gamma * (p3 +
                                  gamma * (p4 +
                                           gamma * (p5 +
                                                    gamma * (p6 +
                                                             gamma * (p7 + gamma * p8)))))));
    }

    double mu_ = 100.0;
    double sigma_ = 10.0;
    double gamma_ = 0.0;
};

}  // namespace corehydro::numerics::distributions
