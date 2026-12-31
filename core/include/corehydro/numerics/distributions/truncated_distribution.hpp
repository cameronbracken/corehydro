// ported from: Numerics/Distributions/Univariate/TruncatedDistribution.cs @ f97fb00
//
// A general truncated probability distribution. Wraps any UnivariateDistributionBase
// and restricts it to [min, max].
// v2.3.0 sync (@ f97fb00):
// - Replaces central_moments(1000) with AGK truncated_moments() (rel=1e-12, abs=1e-15 over
//   [-1, 1]), cached per live base-parameter snapshot.
// - mode() via unimodal shortcut (19 exact unimodal base types with interior mode) or 65-pt
//   grid_mode(base_dist->pdf, exact_grid=true) + base mode + bounds comparison.
// - Upper-tail survival-difference path (lower_probability > 0.5) in pdf/cdf/ccdf/inverse_cdf
//   (Brent on base_dist->ccdf).
// - Live base-parameter mutation detection via DistributionSnapshot; deep clone(); base vector
//   overloads re-exposed.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/distributions/base/distribution_mode_search.hpp"
#include "corehydro/numerics/distributions/base/distribution_snapshot.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/math/integration/adaptive_gauss_kronrod.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"

namespace corehydro::numerics::distributions {

class TruncatedDistribution : public UnivariateDistributionBase {
   public:
    using UnivariateDistributionBase::pdf;
    using UnivariateDistributionBase::cdf;
    using UnivariateDistributionBase::ccdf;
    using UnivariateDistributionBase::log_pdf;
    using UnivariateDistributionBase::log_cdf;
    using UnivariateDistributionBase::log_ccdf;
    using UnivariateDistributionBase::inverse_cdf;
    using UnivariateDistributionBase::inverse_ccdf;

    /// Construct a truncated distribution from a cloned base + bounds.
    TruncatedDistribution(const UnivariateDistributionBase& base, double min_val, double max_val)
        : base_dist_(base.clone()), min_(min_val), max_(max_val) {
        init_from_current_state();
    }

    /// Construct from an rvalue unique_ptr (takes ownership).
    TruncatedDistribution(std::unique_ptr<UnivariateDistributionBase> base,
                          double min_val, double max_val)
        : base_dist_(std::move(base)), min_(min_val), max_(max_val) {
        init_from_current_state();
    }

    // Accessors matching C# properties
    const UnivariateDistributionBase& base_distribution() const { return *base_dist_; }
    UnivariateDistributionBase& base_distribution() { return *base_dist_; }
    double min_bound() const { return min_; }
    double max_bound() const { return max_; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override { return base_dist_->type(); }
    int number_of_parameters() const override { return base_dist_->number_of_parameters() + 2; }

    bool is_continuous() const override { return base_dist_ && base_dist_->is_continuous(); }

    void capture_snapshot_state(
        std::vector<std::uint64_t>& scalar_bits,
        std::vector<const UnivariateDistributionBase*>& children) const override {
        scalar_bits.push_back(double_to_bits(min_));
        scalar_bits.push_back(double_to_bits(max_));
        children.push_back(base_dist_.get());
    }

    std::vector<double> get_parameters() const override {
        auto p = base_dist_->get_parameters();
        p.push_back(min_);
        p.push_back(max_);
        return p;
    }

    void set_parameters(const std::vector<double>& params) override {
        if (static_cast<int>(params.size()) != number_of_parameters()) {
            throw std::invalid_argument(
                "TruncatedDistribution: the length of the parameter array is invalid");
        }
        int n_base = base_dist_->number_of_parameters();
        std::vector<double> base_params(params.begin(), params.begin() + n_base);
        base_dist_->set_parameters(base_params);
        min_ = params[params.size() - 2];
        max_ = params[params.size() - 1];
        state_ = create_state(params);
        parameters_valid_ = state_.valid;
    }

    // --- Moments / support ---
    double mean() const override { return truncated_moments()[0]; }
    double median() const override { return inverse_cdf(0.5); }

    double mode() const override {
        const auto& state = current_state();
        if (!state.valid) throw std::out_of_range("TruncatedDistribution: invalid parameters");
        if (is_unimodal_base(*base_dist_)) {
            double peak = base_dist_->mode();
            if (peak > base_dist_->minimum() && peak < base_dist_->maximum()) {
                double lo_b = minimum(), hi_b = maximum();
                return peak < lo_b ? lo_b : (peak > hi_b ? hi_b : peak);
            }
        }
        double lower = inverse_cdf(0.001), upper = inverse_cdf(0.999);
        double best_mode = lower;
        if (upper > lower) {
            constexpr int kPoints = 65;
            std::vector<double> grid(kPoints);
            double step = (upper - lower) / static_cast<double>(kPoints - 1);
            for (int i = 0; i < kPoints; ++i)
                grid[static_cast<std::size_t>(i)] =
                    base_dist_->pdf(lower + static_cast<double>(i) * step);
            best_mode = distribution_numerics::grid_mode(
                [this](double x) { return base_dist_->pdf(x); }, lower, upper, grid, true);
        }
        double density = pdf(best_mode);
        double base_mode = base_dist_->mode();
        if (base_mode >= minimum() && base_mode <= maximum()) {
            double base_mode_density = pdf(base_mode);
            if (base_mode_density > density) {
                best_mode = base_mode;
                density = base_mode_density;
            }
        }
        double lower_bound = minimum(), lower_bound_density = pdf(lower_bound);
        if (lower_bound_density > density) {
            best_mode = lower_bound;
            density = lower_bound_density;
        }
        double upper_bound = maximum();
        if (pdf(upper_bound) > density) best_mode = upper_bound;
        return best_mode;
    }

    double standard_deviation() const override { return truncated_moments()[1]; }
    double skewness() const override { return truncated_moments()[2]; }
    double kurtosis() const override { return truncated_moments()[3]; }

    double minimum() const override { return std::max(base_dist_->minimum(), min_); }
    double maximum() const override { return std::min(base_dist_->maximum(), max_); }

    // --- Distribution functions ---
    double pdf(double x) const override {
        const auto& state = current_state();
        if (!state.valid) throw std::out_of_range("TruncatedDistribution: invalid parameters");
        if (x < min_ || x > max_) return 0.0;
        return base_dist_->pdf(x) / state.mass;
    }

    double cdf(double x) const override {
        const auto& state = current_state();
        if (!state.valid) throw std::out_of_range("TruncatedDistribution: invalid parameters");
        if (x <= min_) return 0.0;
        if (x >= max_) return 1.0;
        if (state.upper_tail) return (state.lower_survival - base_dist_->ccdf(x)) / state.mass;
        return (base_dist_->cdf(x) - state.lower_probability) / state.mass;
    }

    double ccdf(double x) const override {
        const auto& state = current_state();
        if (!state.valid) throw std::out_of_range("TruncatedDistribution: invalid parameters");
        if (!state.upper_tail) return 1.0 - cdf(x);
        if (x <= min_) return 1.0;
        if (x >= max_) return 0.0;
        return (base_dist_->ccdf(x) - state.upper_survival) / state.mass;
    }

    double inverse_cdf(double probability) const override {
        const auto& state = current_state();
        if (!state.valid) throw std::out_of_range("TruncatedDistribution: invalid parameters");
        if (probability < 0.0 || probability > 1.0)
            throw std::out_of_range("probability must be between 0 and 1");
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        if (state.upper_tail) {
            double target = state.upper_survival + (1.0 - probability) * state.mass;
            double lower = minimum(), upper = maximum();
            return math::rootfinding::solve(
                [this, target](double x) { return base_dist_->ccdf(x) - target; }, lower, upper,
                1E-15 * (upper - lower), 1000, false);
        }
        return base_dist_->inverse_cdf(probability * state.mass + state.lower_probability);
    }

    // --- Parameter display names ---
    std::vector<std::string> parameter_names() const override {
        std::vector<std::string> names = base_dist_->parameter_names();
        names.push_back("Min");
        names.push_back("Max");
        return names;
    }
    std::vector<std::string> parameter_names_short_form() const override {
        std::vector<std::string> names = base_dist_->parameter_names_short_form();
        names.push_back("Min");
        names.push_back("Max");
        return names;
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<TruncatedDistribution>(base_dist_->clone(), min_, max_);
    }

   private:
    struct TruncationState {
        std::optional<DistributionSnapshot> snapshot;
        double lower_probability = kNaN;
        double lower_survival = kNaN;
        double upper_survival = kNaN;
        bool upper_tail = false;
        double mass = kNaN;
        bool valid = false;
        bool moments_computed = false;
        std::array<double, 4> moments = {kNaN, kNaN, kNaN, kNaN};

        bool matches(const UnivariateDistributionBase* dist) const {
            return snapshot.has_value() && snapshot->matches(dist);
        }
    };

    static bool is_unimodal_base(const UnivariateDistributionBase& dist) {
        if (dynamic_cast<const TruncatedDistribution*>(&dist) != nullptr) return false;
        switch (dist.type()) {
            case UnivariateDistributionType::Normal:
            case UnivariateDistributionType::LogNormal:
            case UnivariateDistributionType::LnNormal:
            case UnivariateDistributionType::Gumbel:
            case UnivariateDistributionType::Logistic:
            case UnivariateDistributionType::Rayleigh:
            case UnivariateDistributionType::Weibull:
            case UnivariateDistributionType::GammaDistribution:
            case UnivariateDistributionType::ChiSquared:
            case UnivariateDistributionType::Triangular:
            case UnivariateDistributionType::Pert:
            case UnivariateDistributionType::TruncatedNormal:
            case UnivariateDistributionType::GeneralizedExtremeValue:
            case UnivariateDistributionType::GeneralizedLogistic:
            case UnivariateDistributionType::GeneralizedNormal:
            case UnivariateDistributionType::PearsonTypeIII:
            case UnivariateDistributionType::LogPearsonTypeIII:
            case UnivariateDistributionType::StudentT:
            case UnivariateDistributionType::Cauchy:
                return true;
            default:
                return false;
        }
    }

    void init_from_current_state() {
        std::vector<double> params = base_dist_->get_parameters();
        params.push_back(min_);
        params.push_back(max_);
        state_ = create_state(params);
        parameters_valid_ = state_.valid;
    }

    TruncationState create_state(const std::vector<double>& params) const {
        double lower_prob = kNaN, upper_prob = kNaN;
        double lower_surv = kNaN, upper_surv = kNaN;
        bool valid =
            validate_parameters_core(params, lower_prob, upper_prob, lower_surv, upper_surv);
        TruncationState st;
        st.snapshot = DistributionSnapshot::try_capture(base_dist_.get());
        st.lower_probability = lower_prob;
        st.lower_survival = lower_surv;
        st.upper_survival = upper_surv;
        st.upper_tail = lower_prob > 0.5;
        st.mass = st.upper_tail ? (lower_surv - upper_surv) : (upper_prob - lower_prob);
        st.valid = valid;
        return st;
    }

    TruncationState& current_state() const {
        if (state_.matches(base_dist_.get())) return state_;
        state_ = create_state(get_parameters());
        const_cast<TruncatedDistribution*>(this)->parameters_valid_ = state_.valid;
        return state_;
    }

    const std::array<double, 4>& truncated_moments() const {
        auto& state = current_state();
        if (state.moments_computed) return state.moments;
        if (!state.valid) throw std::out_of_range("TruncatedDistribution: invalid parameters");
        double lower = minimum(), upper = maximum();
        double center = lower / 2.0 + upper / 2.0;
        double half = upper / 2.0 - lower / 2.0;

        auto integrate = [&](const std::function<double(double)>& weight) -> double {
            math::integration::AdaptiveGaussKronrod agk(
                [&](double t) { return weight(t) * pdf(center + half * t) * half; }, -1.0, 1.0);
            agk.relative_tolerance = 1E-12;
            agk.absolute_tolerance = 1E-15;
            agk.report_failure = false;
            agk.integrate();
            return agk.status() != math::integration::IntegrationStatus::Failure ? agk.result()
                                                                                 : kNaN;
        };

        double mean_t = integrate([](double t) { return t; });
        double sd_t =
            std::sqrt(integrate([mean_t](double t) { return (t - mean_t) * (t - mean_t); }));
        double skew =
            integrate([mean_t, sd_t](double t) { return std::pow((t - mean_t) / sd_t, 3.0); });
        double kurt =
            integrate([mean_t, sd_t](double t) { return std::pow((t - mean_t) / sd_t, 4.0); });
        state.moments = {center + half * mean_t, half * sd_t, skew, kurt};
        state.moments_computed = true;
        return state.moments;
    }

    bool validate_parameters_core(const std::vector<double>& params, double& lower_prob,
                                  double& upper_prob, double& lower_surv,
                                  double& upper_surv) const {
        lower_prob = kNaN;
        upper_prob = kNaN;
        lower_surv = kNaN;
        upper_surv = kNaN;
        if (static_cast<int>(params.size()) != number_of_parameters()) return false;
        int n_base = base_dist_->number_of_parameters();
        std::vector<double> base_params(params.begin(), params.begin() + n_base);
        auto candidate = base_dist_->clone();
        candidate->set_parameters(base_params);
        if (!candidate->parameters_valid()) return false;
        double lo = params[params.size() - 2];
        double hi = params[params.size() - 1];
        if (std::isnan(lo) || std::isnan(hi) || std::isinf(lo) || std::isinf(hi) || lo >= hi)
            return false;
        lower_prob = candidate->cdf(lo);
        upper_prob = candidate->cdf(hi);
        double mass = lower_prob - upper_prob;
        if (lower_prob > 0.5) {
            lower_surv = candidate->ccdf(lo);
            upper_surv = candidate->ccdf(hi);
            mass = lower_surv - upper_surv;
        }
        if (std::fabs(mass) < 1e-15) return false;
        return true;
    }

    std::unique_ptr<UnivariateDistributionBase> base_dist_;
    double min_;
    double max_;
    mutable TruncationState state_;
};

}  // namespace corehydro::numerics::distributions
