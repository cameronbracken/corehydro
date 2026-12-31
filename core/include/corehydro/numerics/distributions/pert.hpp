// ported from: Numerics/Distributions/Univariate/Pert.cs @ f97fb00
//
// The PERT distribution defined by min (a), most likely / mode (c) and max (b). It is a
// transformation of the four-parameter Beta distribution: an underlying GeneralizedBeta is
// built via the PERT parameterization and PDF/CDF/InverseCDF delegate to it.
// v2.3.0 sync (@ f97fb00): exact median() = inverse_cdf(0.5), MethodOfPercentiles in estimate()
// with constant-sample guard, get_parameter_constraints via min_mode_max_constraints, base
// vector overloads, and IBootstrappable.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/i_bootstrappable.hpp"
#include "corehydro/numerics/distributions/base/i_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/generalized_beta.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

class Pert : public UnivariateDistributionBase,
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

    // Constructs a PERT distribution with min = 0, mode = 0.5, max = 1.
    Pert() { set_parameters(0.0, 0.5, 1.0); }
    // Constructs a PERT distribution with the given min, mode and max.
    Pert(double min, double mode, double max) { set_parameters(min, mode, max); }

    const GeneralizedBeta& beta() const { return beta_; }
    double min_val() const { return min_; }
    double most_likely() const { return mode_; }
    double max_val() const { return max_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::Pert;
    }
    int number_of_parameters() const override { return 3; }
    std::vector<double> get_parameters() const override { return {min_, mode_, max_}; }

    void set_parameters(double min, double mode, double max) {
        parameters_valid_ = validate(min, mode, max);
        min_ = min;
        mode_ = mode;
        max_ = max;
        if (parameters_valid_) beta_ = GeneralizedBeta::pert(min_, mode_, max_);
    }
    void set_parameters(const std::vector<double>& p) override {
        require_parameter_count(p);
        set_parameters(p[0], p[1], p[2]);
    }

    // --- Moments / support ---
    double mean() const override {
        if (almost_equals(min_, max_) && almost_equals(min_, mode_)) return min_;
        return (min_ + 4.0 * mode_ + max_) / 6.0;
    }

    double median() const override {
        if (almost_equals(min_, max_) && almost_equals(min_, mode_)) return min_;
        return inverse_cdf(0.5);
    }

    double mode() const override { return mode_; }

    double standard_deviation() const override {
        return std::sqrt((mean() - min_) * (max_ - mean()) / 7.0);
    }

    double skewness() const override { return beta_.skewness(); }
    double kurtosis() const override { return beta_.kurtosis(); }
    double minimum() const override { return min_; }
    double maximum() const override { return max_; }

    // --- Distribution functions ---
    double pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("Pert: invalid parameters");
        // Guard for the application case where min == max == mode.
        if (almost_equals(min_, max_) && almost_equals(min_, mode_)) return 0.0;
        if (std::isnan(mode_)) return 0.0;
        return beta_.pdf(x);
    }

    double cdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("Pert: invalid parameters");
        if (almost_equals(min_, max_) && almost_equals(min_, mode_)) return 1.0;
        if (std::isnan(mode_)) return 1.0;
        return beta_.cdf(x);
    }

    double inverse_cdf(double probability) const override {
        if (!parameters_valid_) throw std::out_of_range("Pert: invalid parameters");
        if (almost_equals(min_, max_) && almost_equals(min_, mode_)) return min_;
        if (std::isnan(mode_)) return min_;
        return beta_.inverse_cdf(probability);
    }

    // --- Parameter display names (X1; C# Pert.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"Min (a)", "Most Likely (c)", "Max (b)"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"a", "c", "b"};
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<Pert>(min_, mode_, max_);
    }

    // --- Estimation ---
    // Fits PERT via the 5th, 50th, and 95th sample percentiles (C#
    // ParameterEstimationMethod.MethodOfPercentiles; exposed directly while
    // ParameterEstimationMethod carries only MoM/LMoM/MLE).
    void estimate_method_of_percentiles(const std::vector<double>& sample) {
        std::vector<double> sorted = sample;
        std::sort(sorted.begin(), sorted.end(), corehydro::numerics::nan_safe_less);
        double five = data::percentile(sorted, 0.05, true);
        double fifty = data::percentile(sorted, 0.5, true);
        double ninety_five = data::percentile(sorted, 0.95, true);
        // Equal 5th and 95th percentiles define the fixed-value PERT.
        if (five == ninety_five) {
            set_parameters(five, five, five);
            return;
        }
        GeneralizedBeta seed_beta = GeneralizedBeta::pert(five, fifty, ninety_five);
        double min_bound = five - (ninety_five - five) * 2.0;
        double max_bound = ninety_five + (ninety_five - five) * 2.0;
        std::vector<double> initials = {seed_beta.min_val(), seed_beta.mode(),
                                        seed_beta.max_val()};
        std::vector<double> lowers = {min_bound, min_bound, min_bound};
        std::vector<double> uppers = {max_bound, max_bound, max_bound};
        auto sse = [five, fifty, ninety_five](const std::vector<double>& x) -> double {
            try {
                Pert dist(x[0], x[1], x[2]);
                if (!dist.parameters_valid()) return std::numeric_limits<double>::max();
                double s = 0.0;
                s += std::pow(five - dist.inverse_cdf(0.05), 2.0);
                s += std::pow(fifty - dist.inverse_cdf(0.5), 2.0);
                s += std::pow(ninety_five - dist.inverse_cdf(0.95), 2.0);
                return s;
            } catch (...) {
                return std::numeric_limits<double>::max();
            }
        };
        math::optimization::NelderMead solver(sse, 3, initials, lowers, uppers);
        solver.relative_tolerance = 1E-8;
        solver.absolute_tolerance = 1E-8;
        solver.minimize();
        auto sol = solver.best_parameters();
        GeneralizedBeta fitted = GeneralizedBeta::pert(sol[0], sol[1], sol[2]);
        set_parameters(fitted.min_val(), fitted.mode(), fitted.max_val());
    }

    void estimate(const std::vector<double>& sample, ParameterEstimationMethod method) override {
        if (method == ParameterEstimationMethod::MethodOfMoments) {
            double s_min = *std::min_element(sample.begin(), sample.end());
            double s_max = *std::max_element(sample.begin(), sample.end());
            double s_mean = std::accumulate(sample.begin(), sample.end(), 0.0) /
                            static_cast<double>(sample.size());
            double s_mode = (s_mean * 6.0 - s_max - s_min) / 4.0;
            s_mode = std::max(s_min, s_mode);
            s_mode = std::min(s_max, s_mode);
            set_parameters(s_min, s_mode, s_max);
        } else if (method == ParameterEstimationMethod::MaximumLikelihood) {
            set_parameters(mle(sample));
        } else {
            throw std::logic_error("Pert: unsupported estimation method");
        }
    }

    std::unique_ptr<UnivariateDistributionBase> bootstrap(ParameterEstimationMethod method,
                                                          int sample_size,
                                                          int seed = -1) const override {
        auto new_distribution = std::make_unique<Pert>(min_, mode_, max_);
        auto sample = new_distribution->generate_random_values(sample_size, seed);
        new_distribution->estimate(sample, method);
        if (!new_distribution->parameters_valid())
            throw std::runtime_error("Bootstrapped distribution parameters are invalid.");
        return new_distribution;
    }

    void get_parameter_constraints(const std::vector<double>& sample,
                                   std::vector<double>& initials, std::vector<double>& lowers,
                                   std::vector<double>& uppers) const override {
        auto constraints = distribution_numerics::min_mode_max_constraints(
            sample, [](double mean_val, double min_v, double max_v) {
                return (mean_val * 6.0 - max_v - min_v) / 4.0;
            });
        initials = std::move(std::get<0>(constraints));
        lowers = std::move(std::get<1>(constraints));
        uppers = std::move(std::get<2>(constraints));
    }

    std::vector<double> mle(const std::vector<double>& sample) const {
        std::vector<double> initials, lowers, uppers;
        get_parameter_constraints(sample, initials, lowers, uppers);
        auto log_lh = [&sample](const std::vector<double>& x) {
            Pert n;
            n.set_parameters(x[0], x[1], x[2]);
            return n.log_likelihood(sample);
        };
        math::optimization::NelderMead solver(log_lh, 3, initials, lowers, uppers);
        solver.maximize();
        return solver.best_parameters();
    }

   private:
    static bool almost_equals(double a, double b) { return std::fabs(a - b) <= 1E-15; }

    static bool validate(double min, double mode, double max) {
        if (std::isnan(min) || std::isinf(min) || std::isnan(max) || std::isinf(max) ||
            min > max)
            return false;
        if (std::isnan(mode) || std::isinf(mode) || mode < min || mode > max) return false;
        return true;
    }

    GeneralizedBeta beta_;
    double min_ = 0.0;
    double mode_ = 0.0;
    double max_ = 0.0;
};

}  // namespace corehydro::numerics::distributions
