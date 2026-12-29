// ported from: Numerics/Distributions/Univariate/PertPercentile.cs @ f97fb00
//
// PERT distribution parameterized by its 5th, 50th, and 95th percentiles, with optional
// censoring bounds MinAllowableValue / MaxAllowableValue. An underlying GeneralizedBeta
// (PERT parameterization) is solved lazily via NelderMead minimizing SSE at the three
// percentiles. v2.3.0 sync (@ f97fb00): lazy solve_parameters() on all moment/bound/to_pert
// getters, censoring bounds in pdf/cdf/inverse_cdf/minimum/maximum, AGK censored_moments()
// with boundary point masses, to_pert() equal-percentiles support, and base vector overloads.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/generalized_beta.hpp"
#include "corehydro/numerics/distributions/pert.hpp"
#include "corehydro/numerics/math/integration/adaptive_gauss_kronrod.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

class PertPercentile : public UnivariateDistributionBase {
   public:
    using UnivariateDistributionBase::pdf;
    using UnivariateDistributionBase::cdf;
    using UnivariateDistributionBase::ccdf;
    using UnivariateDistributionBase::log_pdf;
    using UnivariateDistributionBase::log_cdf;
    using UnivariateDistributionBase::log_ccdf;
    using UnivariateDistributionBase::inverse_cdf;
    using UnivariateDistributionBase::inverse_ccdf;

    // Constructs a PERT-Percentile distribution with 5th = 0.05, 50th = 0.5, 95th = 0.95.
    PertPercentile() { set_parameters(0.05, 0.5, 0.95); }
    // Constructs a PERT-Percentile distribution with specified 5th, 50th, 95th percentile values.
    PertPercentile(double fifth, double fiftieth, double ninety_fifth) {
        set_parameters(fifth, fiftieth, ninety_fifth);
    }

    double percentile_5th() const { return fifth_; }
    double percentile_50th() const { return fiftieth_; }
    double percentile_95th() const { return ninety_fifth_; }

    void set_percentile_5th(double value) {
        if (fifth_ != value) {
            fifth_ = value;
            parameters_valid_ = validate(fifth_, fiftieth_, ninety_fifth_);
            parameters_solved_ = false;
        }
    }
    void set_percentile_50th(double value) {
        if (fiftieth_ != value) {
            fiftieth_ = value;
            parameters_valid_ = validate(fifth_, fiftieth_, ninety_fifth_);
            parameters_solved_ = false;
        }
    }
    void set_percentile_95th(double value) {
        if (ninety_fifth_ != value) {
            ninety_fifth_ = value;
            parameters_valid_ = validate(fifth_, fiftieth_, ninety_fifth_);
            parameters_solved_ = false;
        }
    }

    double min_allowable_value() const { return min_allowable_value_; }
    void set_min_allowable_value(double value) { min_allowable_value_ = value; }
    double max_allowable_value() const { return max_allowable_value_; }
    void set_max_allowable_value(double value) { max_allowable_value_ = value; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::PertPercentile;
    }
    int number_of_parameters() const override { return 3; }
    std::vector<double> get_parameters() const override {
        return {fifth_, fiftieth_, ninety_fifth_};
    }

    void set_parameters(double fifth, double fiftieth, double ninety_fifth) {
        set_percentile_5th(fifth);
        set_percentile_50th(fiftieth);
        set_percentile_95th(ninety_fifth);
        parameters_valid_ = validate(fifth_, fiftieth_, ninety_fifth_);
    }
    void set_parameters(const std::vector<double>& p) override {
        require_parameter_count(p);
        set_parameters(p[0], p[1], p[2]);
    }

    // Solve for the underlying PERT (min, mode, max) via NelderMead, mirroring SolveParameters().
    void solve_parameters() const {
        if (!parameters_valid_ || parameters_solved_) return;

        double fifth = fifth_, fiftieth = fiftieth_, ninety_fifth = ninety_fifth_;

        if (fifth == fiftieth && fiftieth == ninety_fifth) {
            beta_ = GeneralizedBeta::pert(fifth, fiftieth, ninety_fifth);
            parameters_solved_ = true;
            return;
        }

        beta_ = GeneralizedBeta::pert(fifth, fiftieth, ninety_fifth);

        double range = ninety_fifth - fifth;
        double min_bound = fifth - range * 2.0;
        double max_bound = ninety_fifth + range * 2.0;
        std::vector<double> initials = {beta_.min_val(), beta_.mode(), beta_.max_val()};
        std::vector<double> lowers = {min_bound, min_bound, min_bound};
        std::vector<double> uppers = {max_bound, max_bound, max_bound};

        int evals = 0;
        bool cancel = false;
        auto sse = [fifth, fiftieth, ninety_fifth, &evals,
                    &cancel](const std::vector<double>& x) -> double {
            if (++evals >= 200) cancel = true;
            try {
                Pert dist(x[0], x[1], x[2]);
                if (!dist.parameters_valid()) return std::numeric_limits<double>::max();
                double s = 0.0;
                s += std::pow(fifth - dist.inverse_cdf(0.05), 2.0);
                s += std::pow(fiftieth - dist.inverse_cdf(0.5), 2.0);
                s += std::pow(ninety_fifth - dist.inverse_cdf(0.95), 2.0);
                return s;
            } catch (...) {
                return std::numeric_limits<double>::max();
            }
        };

        math::optimization::NelderMead solver(sse, 3, initials, lowers, uppers);
        solver.relative_tolerance = 1E-8;
        solver.absolute_tolerance = 1E-8;
        solver.cancel = &cancel;
        solver.minimize();
        auto sol = solver.best_parameters();
        beta_ = GeneralizedBeta::pert(sol[0], sol[1], sol[2]);
        parameters_solved_ = true;
    }

    // --- Moments / support ---
    double mean() const override {
        if (!parameters_solved_) solve_parameters();
        if (almost_equals(beta_.min_val(), beta_.max_val())) return beta_.min_val();
        if (bounds_censor()) return censored_moments()[0];
        double m = beta_.mean();
        return m < min_allowable_value_ ? min_allowable_value_
             : (m > max_allowable_value_ ? max_allowable_value_ : m);
    }
    double median() const override {
        if (!parameters_solved_) solve_parameters();
        if (almost_equals(beta_.min_val(), beta_.max_val())) return beta_.min_val();
        double m = beta_.median();
        return m < min_allowable_value_ ? min_allowable_value_
             : (m > max_allowable_value_ ? max_allowable_value_ : m);
    }
    double mode() const override {
        if (!parameters_solved_) solve_parameters();
        if (almost_equals(beta_.min_val(), beta_.max_val())) return beta_.min_val();
        double m = beta_.mode();
        return m < min_allowable_value_ ? min_allowable_value_
             : (m > max_allowable_value_ ? max_allowable_value_ : m);
    }
    double standard_deviation() const override {
        if (!parameters_solved_) solve_parameters();
        if (bounds_censor()) return censored_moments()[1];
        return beta_.standard_deviation();
    }
    double skewness() const override {
        if (!parameters_solved_) solve_parameters();
        if (bounds_censor()) return censored_moments()[2];
        return beta_.skewness();
    }
    double kurtosis() const override {
        if (!parameters_solved_) solve_parameters();
        if (bounds_censor()) return censored_moments()[3];
        return beta_.kurtosis();
    }
    double minimum() const override {
        if (!parameters_solved_) solve_parameters();
        return std::max(beta_.minimum(), min_allowable_value_);
    }
    double maximum() const override {
        if (!parameters_solved_) solve_parameters();
        return std::min(beta_.maximum(), max_allowable_value_);
    }

    // --- Distribution functions ---
    double pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("PertPercentile: invalid parameters");
        if (!parameters_solved_) solve_parameters();
        if (almost_equals(beta_.min_val(), beta_.max_val()) &&
            almost_equals(beta_.min_val(), beta_.mode()))
            return 0.0;
        if (std::isnan(beta_.mode())) return 0.0;
        if (x < min_allowable_value_ || x > max_allowable_value_) return 0.0;
        return beta_.pdf(x);
    }

    double cdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("PertPercentile: invalid parameters");
        if (!parameters_solved_) solve_parameters();
        if (almost_equals(beta_.min_val(), beta_.max_val()) &&
            almost_equals(beta_.min_val(), beta_.mode()))
            return 1.0;
        if (std::isnan(beta_.mode())) return 1.0;
        if (x < min_allowable_value_) return 0.0;
        if (x >= max_allowable_value_) return 1.0;
        return beta_.cdf(x);
    }

    double inverse_cdf(double probability) const override {
        if (!parameters_valid_) throw std::out_of_range("PertPercentile: invalid parameters");
        if (!parameters_solved_) solve_parameters();
        double x = beta_.min_val();
        if (x < min_allowable_value_) x = min_allowable_value_;
        if (x > max_allowable_value_) x = max_allowable_value_;
        if (almost_equals(beta_.min_val(), beta_.max_val()) &&
            almost_equals(beta_.min_val(), beta_.mode()))
            return x;
        if (std::isnan(beta_.mode())) return x;
        x = beta_.inverse_cdf(probability);
        if (x < min_allowable_value_) x = min_allowable_value_;
        if (x > max_allowable_value_) x = max_allowable_value_;
        return x;
    }

    Pert to_pert() const {
        if (!parameters_solved_) solve_parameters();
        if (parameters_valid_ && fifth_ == ninety_fifth_)
            return Pert(fifth_, fifth_, fifth_);
        return Pert(beta_.min_val(), beta_.mode(), beta_.max_val());
    }

    // --- Parameter display names (X1; C# PertPercentile.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"5%", "50%", "95%"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"5%", "50%", "95%"};
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        auto copy = std::make_unique<PertPercentile>(fifth_, fiftieth_, ninety_fifth_);
        copy->min_allowable_value_ = min_allowable_value_;
        copy->max_allowable_value_ = max_allowable_value_;
        copy->parameters_solved_ = parameters_solved_;
        copy->parameters_valid_ = parameters_valid_;
        copy->beta_ = beta_;
        return copy;
    }

   private:
    bool bounds_censor() const {
        return min_allowable_value_ > beta_.min_val() || max_allowable_value_ < beta_.max_val();
    }

    std::array<double, 4> censored_moments() const {
        double lower = std::max(beta_.min_val(), min_allowable_value_);
        double upper = std::min(beta_.max_val(), max_allowable_value_);
        double lower_mass =
            min_allowable_value_ > beta_.min_val() ? beta_.cdf(min_allowable_value_) : 0.0;
        double upper_mass =
            max_allowable_value_ < beta_.max_val() ? beta_.ccdf(max_allowable_value_) : 0.0;

        auto expectation = [&](const std::function<double(double)>& h) -> double {
            double result = lower_mass * h(lower) + upper_mass * h(upper);
            if (upper > lower) {
                math::integration::AdaptiveGaussKronrod agk(
                    [&](double x) { return h(x) * beta_.pdf(x); }, lower, upper);
                agk.relative_tolerance = 1E-12;
                agk.absolute_tolerance = 1E-15;
                agk.report_failure = false;
                agk.integrate();
                result += agk.status() != math::integration::IntegrationStatus::Failure
                              ? agk.result()
                              : kNaN;
            }
            return result;
        };

        double m = expectation([](double x) { return x; });
        double sd = std::sqrt(expectation([m](double x) { return (x - m) * (x - m); }));
        if (!(sd > 0.0)) return {m, 0.0, kNaN, kNaN};
        double skew = expectation([m, sd](double x) { return std::pow((x - m) / sd, 3.0); });
        double kurt = expectation([m, sd](double x) { return std::pow((x - m) / sd, 4.0); });
        return {m, sd, skew, kurt};
    }

    static bool almost_equals(double a, double b) { return std::fabs(a - b) <= 1E-15; }

    static bool validate(double fifth, double fiftieth, double ninety_fifth) {
        if (std::isnan(fifth) || std::isinf(fifth) || std::isnan(ninety_fifth) ||
            std::isinf(ninety_fifth) || fifth > ninety_fifth)
            return false;
        if (std::isnan(fiftieth) || std::isinf(fiftieth) || fiftieth < fifth ||
            fiftieth > ninety_fifth)
            return false;
        return true;
    }

    mutable GeneralizedBeta beta_;
    double fifth_ = 0.0;
    double fiftieth_ = 0.0;
    double ninety_fifth_ = 0.0;
    double min_allowable_value_ = -kInf;
    double max_allowable_value_ = kInf;
    mutable bool parameters_solved_ = false;
};

}  // namespace corehydro::numerics::distributions
