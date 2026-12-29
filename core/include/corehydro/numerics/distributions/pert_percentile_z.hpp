// ported from: Numerics/Distributions/Univariate/PertPercentileZ.cs @ f97fb00
//
// PERT distribution parameterized by its 5th, 50th, and 95th percentiles in Normal Z space.
// The variable is X = Phi(Z) in (0, 1), where Z follows a PERT distribution fitted to the
// z-scores of the three percentiles. v2.3.0 sync (@ f97fb00): full X-space rewrite -- pdf
// includes Jacobian 1 / phi(z) and returns 0 for x <= 0 || x >= 1, cdf returns 0/1 at
// <= 0 / >= 1, mean/sd/skewness/kurtosis via AGK central_moments_of_x(), mode() via
// mode_of_x() (101-point grid + BrentSearch + 3 Newton steps), validate_parameters strictly
// in (0, 1), set_parameters revalidates full triple, lazy solve_parameters(), and base
// vector overloads.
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
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/pert.hpp"
#include "corehydro/numerics/math/integration/adaptive_gauss_kronrod.hpp"
#include "corehydro/numerics/math/optimization/brent_search.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

class PertPercentileZ : public UnivariateDistributionBase {
   public:
    using UnivariateDistributionBase::pdf;
    using UnivariateDistributionBase::cdf;
    using UnivariateDistributionBase::ccdf;
    using UnivariateDistributionBase::log_pdf;
    using UnivariateDistributionBase::log_cdf;
    using UnivariateDistributionBase::log_ccdf;
    using UnivariateDistributionBase::inverse_cdf;
    using UnivariateDistributionBase::inverse_ccdf;

    // Constructs a PERT-Percentile-Z with 5th = 0.05, 50th = 0.5, 95th = 0.95.
    PertPercentileZ() { set_parameters(0.05, 0.5, 0.95); }
    // Constructs a PERT-Percentile-Z with specified 5th, 50th, 95th probability values in (0, 1).
    PertPercentileZ(double fifth, double fiftieth, double ninety_fifth) {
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

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::PertPercentileZ;
    }
    int number_of_parameters() const override { return 3; }
    std::vector<double> get_parameters() const override {
        return {fifth_, fiftieth_, ninety_fifth_};
    }

    void set_parameters(double fifth, double fiftieth, double ninety_fifth) {
        set_percentile_5th(fifth);
        set_percentile_50th(fiftieth);
        set_percentile_95th(ninety_fifth);
        // Revalidate full triple even if no setter saw a change.
        parameters_valid_ = validate(fifth_, fiftieth_, ninety_fifth_);
    }
    void set_parameters(const std::vector<double>& p) override {
        require_parameter_count(p);
        set_parameters(p[0], p[1], p[2]);
    }

    // Solve for the underlying PERT in Z-space via NelderMead, mirroring SolveParameters().
    void solve_parameters() const {
        if (!parameters_valid_ || parameters_solved_) return;

        double fifth = fifth_, fiftieth = fiftieth_, ninety_fifth = ninety_fifth_;

        if (fifth == fiftieth && fiftieth == ninety_fifth) {
            beta_ = GeneralizedBeta::pert(Normal::standard_z(fifth), Normal::standard_z(fiftieth),
                                          Normal::standard_z(ninety_fifth));
            parameters_solved_ = true;
            return;
        }

        double fifth_z = Normal::standard_z(fifth);
        double fiftieth_z = Normal::standard_z(fiftieth);
        double ninety_fifth_z = Normal::standard_z(ninety_fifth);

        beta_ = GeneralizedBeta::pert(fifth_z, fiftieth_z, ninety_fifth_z);

        double range_z = ninety_fifth_z - fifth_z;
        double z_floor = Normal::standard_z(1E-16);
        double z_ceil = Normal::standard_z(1.0 - 1E-16);
        double min_bound = std::max(z_floor, fifth_z - range_z * 2.0);
        double max_bound = std::min(z_ceil, ninety_fifth_z + range_z * 2.0);
        std::vector<double> initials = {beta_.min_val(), beta_.mode(), beta_.max_val()};
        std::vector<double> lowers = {min_bound, min_bound, min_bound};
        std::vector<double> uppers = {max_bound, max_bound, max_bound};

        int evals = 0;
        bool cancel = false;
        auto sse = [fifth_z, fiftieth_z, ninety_fifth_z, &evals,
                    &cancel](const std::vector<double>& x) -> double {
            if (++evals >= 200) cancel = true;
            try {
                Pert dist(x[0], x[1], x[2]);
                if (!dist.parameters_valid()) return std::numeric_limits<double>::max();
                double s = 0.0;
                s += std::pow(fifth_z - dist.inverse_cdf(0.05), 2.0);
                s += std::pow(fiftieth_z - dist.inverse_cdf(0.5), 2.0);
                s += std::pow(ninety_fifth_z - dist.inverse_cdf(0.95), 2.0);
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

    // --- Moments / support (all in X = Phi(Z) space) ---
    double mean() const override {
        if (!parameters_solved_) solve_parameters();
        if (almost_equals(beta_.min_val(), beta_.max_val()))
            return Normal::standard_cdf(beta_.min_val());
        return central_moments_of_x()[0];
    }
    double median() const override {
        if (!parameters_solved_) solve_parameters();
        if (almost_equals(beta_.min_val(), beta_.max_val()))
            return Normal::standard_cdf(beta_.min_val());
        return Normal::standard_cdf(beta_.median());
    }
    double mode() const override {
        if (!parameters_solved_) solve_parameters();
        if (almost_equals(beta_.min_val(), beta_.max_val()))
            return Normal::standard_cdf(beta_.min_val());
        return mode_of_x();
    }
    double standard_deviation() const override { return central_moments_of_x()[1]; }
    double skewness() const override { return central_moments_of_x()[2]; }
    double kurtosis() const override { return central_moments_of_x()[3]; }
    double minimum() const override {
        if (!parameters_solved_) solve_parameters();
        return Normal::standard_cdf(beta_.minimum());
    }
    double maximum() const override {
        if (!parameters_solved_) solve_parameters();
        return Normal::standard_cdf(beta_.maximum());
    }

    // --- Distribution functions (X-space density with Jacobian 1 / phi(z)) ---
    double pdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("PertPercentileZ: invalid parameters");
        if (!parameters_solved_) solve_parameters();
        if (x <= 0.0 || x >= 1.0) return 0.0;
        if (almost_equals(beta_.min_val(), beta_.max_val()) &&
            almost_equals(beta_.min_val(), beta_.mode()))
            return 0.0;
        if (std::isnan(beta_.mode())) return 0.0;
        double z = Normal::standard_z(x);
        double density = beta_.pdf(z);
        if (density == 0.0) return 0.0;
        return density / Normal::standard_pdf(z);
    }

    double cdf(double x) const override {
        if (!parameters_valid_) throw std::out_of_range("PertPercentileZ: invalid parameters");
        if (!parameters_solved_) solve_parameters();
        if (x <= 0.0) return 0.0;
        if (x >= 1.0) return 1.0;
        if (almost_equals(beta_.min_val(), beta_.max_val()) &&
            almost_equals(beta_.min_val(), beta_.mode()))
            return 1.0;
        if (std::isnan(beta_.mode())) return 1.0;
        return beta_.cdf(Normal::standard_z(x));
    }

    double inverse_cdf(double probability) const override {
        if (!parameters_valid_) throw std::out_of_range("PertPercentileZ: invalid parameters");
        if (!parameters_solved_) solve_parameters();
        double x = Normal::standard_cdf(beta_.min_val());
        if (almost_equals(beta_.min_val(), beta_.max_val()) &&
            almost_equals(beta_.min_val(), beta_.mode()))
            return x;
        if (std::isnan(beta_.mode())) return x;
        return Normal::standard_cdf(beta_.inverse_cdf(probability));
    }

    Pert to_pert() const {
        if (!parameters_solved_) solve_parameters();
        if (parameters_valid_ && fifth_ == ninety_fifth_) {
            double z = Normal::standard_z(fifth_);
            return Pert(z, z, z);
        }
        return Pert(beta_.min_val(), beta_.mode(), beta_.max_val());
    }

    // --- Parameter display names (X1; C# PertPercentileZ.cs ParametersToString col0 +
    // ParameterNamesShortForm) ---
    std::vector<std::string> parameter_names() const override {
        return {"5%", "50%", "95%"};
    }
    std::vector<std::string> parameter_names_short_form() const override {
        return {"5%", "50%", "95%"};
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        auto copy = std::make_unique<PertPercentileZ>(fifth_, fiftieth_, ninety_fifth_);
        copy->parameters_solved_ = parameters_solved_;
        copy->parameters_valid_ = parameters_valid_;
        copy->beta_ = beta_;
        return copy;
    }

   private:
    std::array<double, 4> central_moments_of_x() const {
        if (!parameters_solved_) solve_parameters();
        double a = beta_.min_val(), b = beta_.max_val();
        if (almost_equals(a, b)) return {Normal::standard_cdf(a), 0.0, kNaN, kNaN};

        auto expectation = [&](const std::function<double(double)>& h) -> double {
            math::integration::AdaptiveGaussKronrod agk(
                [&](double z) { return h(Normal::standard_cdf(z)) * beta_.pdf(z); }, a, b);
            agk.relative_tolerance = 1E-12;
            agk.absolute_tolerance = 1E-15;
            agk.report_failure = false;
            agk.integrate();
            return agk.status() != math::integration::IntegrationStatus::Failure ? agk.result()
                                                                                 : kNaN;
        };

        double m = expectation([](double x) { return x; });
        double sd = std::sqrt(expectation([m](double x) { return (x - m) * (x - m); }));
        double skew = expectation([m, sd](double x) { return std::pow((x - m) / sd, 3.0); });
        double kurt = expectation([m, sd](double x) { return std::pow((x - m) / sd, 4.0); });
        return {m, sd, skew, kurt};
    }

    double mode_of_x() const {
        double a = beta_.min_val(), b = beta_.max_val();
        auto log_density = [&](double z) { return beta_.log_pdf(z) - Normal::standard_log_pdf(z); };
        constexpr int kIntervals = 100;
        double h = (b - a) / static_cast<double>(kIntervals);
        int best = 0;
        double best_value = -kInf;
        for (int i = 0; i <= kIntervals; ++i) {
            double value = log_density(i == kIntervals ? b : a + static_cast<double>(i) * h);
            if (value > best_value) {
                best_value = value;
                best = i;
            }
        }
        double z_mode = best == kIntervals ? b : a + static_cast<double>(best) * h;
        double lower = best == 0 ? a : a + static_cast<double>(best - 1) * h;
        double upper = best >= kIntervals - 1 ? b : a + static_cast<double>(best + 1) * h;
        math::optimization::BrentSearch brent(log_density, lower, upper);
        brent.relative_tolerance = 1E-12;
        brent.report_failure = false;
        brent.compute_hessian = false;
        brent.record_traces = false;
        brent.maximize();
        if (brent.status() == math::optimization::OptimizationStatus::Success &&
            -brent.best_parameter_set().fitness >= best_value) {
            z_mode = brent.best_parameter_set().values[0];
        }
        double alpha1 = beta_.alpha() - 1.0, beta1 = beta_.beta() - 1.0;
        for (int k = 0; k < 3; ++k) {
            double left = z_mode - a, right = b - z_mode;
            double d1 = alpha1 / left - beta1 / right + z_mode;
            double d2 = 1.0 - alpha1 / (left * left) - beta1 / (right * right);
            if (!is_finite(d1) || !(d2 < 0.0)) break;
            double next = z_mode - d1 / d2;
            if (!(next > lower && next < upper)) break;
            z_mode = next;
        }
        return Normal::standard_cdf(z_mode);
    }

    static bool almost_equals(double a, double b) { return std::fabs(a - b) <= 1E-15; }

    static bool validate(double fifth, double fiftieth, double ninety_fifth) {
        if (std::isnan(fifth) || std::isinf(fifth) || std::isnan(ninety_fifth) ||
            std::isinf(ninety_fifth) || fifth > ninety_fifth)
            return false;
        if (std::isnan(fiftieth) || std::isinf(fiftieth) || fiftieth < fifth ||
            fiftieth > ninety_fifth)
            return false;
        if (fifth <= 0.0 || fifth >= 1.0) return false;
        if (fiftieth <= 0.0 || fiftieth >= 1.0) return false;
        if (ninety_fifth <= 0.0 || ninety_fifth >= 1.0) return false;
        return true;
    }

    mutable GeneralizedBeta beta_;
    double fifth_ = 0.0;
    double fiftieth_ = 0.0;
    double ninety_fifth_ = 0.0;
    mutable bool parameters_solved_ = false;
};

}  // namespace corehydro::numerics::distributions
