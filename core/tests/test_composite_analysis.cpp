// Structural / deterministic-aggregation tests for corehydro::analyses::CompositeAnalysis and its
// child-wrapper DTO corehydro::analyses::WeightedUnivariateAnalysis (X5).
//
// The composite has NO MCMC of its own: given fixed child posteriors the model-weight estimation
// and the CompetingRisks/Mixture aggregation are fully deterministic. These tests transcribe the
// ported surface from CompositeAnalysis.cs / WeightedUnivariateAnalysis.cs (RMC-BestFit @ fc28c0c),
// hand-deriving small-grid oracles where the upstream test file does not cover a ported member.
//
// Child analyses are supplied by a lightweight test double (FakeChild) that implements
// IUnivariateAnalysis with fully controllable is_estimated / analysis_results (AIC/BIC/RMSE) and a
// real injected BayesianAnalysis (DIC/WAIC/LOOIC computed from a synthetic posterior). The child
// distributions are LnNormal (strictly positive support) so the composite's XTransform=Logarithmic
// empirical-CDF path is exercised on valid (positive) x-values, exactly as a flood-frequency
// composite would be.
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "corehydro/analyses/support/analysis_base.hpp"
#include "corehydro/analyses/support/i_univariate_analysis.hpp"
#include "corehydro/analyses/support/posterior_index_resampler.hpp"
#include "corehydro/analyses/support/weighted_univariate_analysis.hpp"
#include "corehydro/analyses/univariate/bulletin17c_analysis.hpp"
#include "corehydro/analyses/univariate/composite_analysis.hpp"
#include "corehydro/analyses/univariate/univariate_analysis.hpp"
#include "corehydro/estimation/bayesian_analysis.hpp"
#include "corehydro/models/data_frame/data_collections/exact_series.hpp"
#include "corehydro/models/data_frame/data_frame.hpp"
#include "corehydro/models/univariate_distribution/bulletin17c_distribution.hpp"
#include "corehydro/models/univariate_distribution/univariate_distribution_model.hpp"
#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/data/interpolation/transform.hpp"
#include "corehydro/numerics/data/probability.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/distributions/competing_risks.hpp"
#include "corehydro/numerics/distributions/log_normal.hpp"
#include "corehydro/numerics/distributions/mixture.hpp"
#include "corehydro/numerics/math/optimization/support/parameter_set.hpp"
#include "corehydro/numerics/sampling/mcmc/support/mcmc_results.hpp"
#include "check.hpp"

using corehydro::analyses::AnalysisBase;
using corehydro::analyses::AverageMethod;
using corehydro::analyses::Bulletin17CAnalysis;
using corehydro::analyses::CompositeAnalysis;
using corehydro::analyses::CompositeType;
using corehydro::analyses::IUnivariateAnalysis;
using corehydro::analyses::PosteriorIndexResampler;
using corehydro::analyses::UnivariateAnalysis;
using corehydro::analyses::WeightedUnivariateAnalysis;
using corehydro::estimation::BayesianAnalysis;
using corehydro::estimation::PointEstimateType;
using corehydro::models::Bulletin17CDistribution;
using corehydro::models::DataFrame;
using corehydro::models::ExactSeries;
using corehydro::models::UnivariateDistributionModel;
using corehydro::models::ValidationResult;
using corehydro::numerics::data::GoodnessOfFit;
using corehydro::numerics::data::Transform;
using corehydro::numerics::distributions::CompetingRisks;
using corehydro::numerics::distributions::LogNormal;
using corehydro::numerics::distributions::Mixture;
using corehydro::numerics::distributions::UnivariateDistributionBase;
using corehydro::numerics::distributions::UnivariateDistributionType;
using corehydro::numerics::math::optimization::ParameterSet;
using corehydro::numerics::sampling::mcmc::MCMCResults;
namespace prob = corehydro::numerics::data::probability;

namespace {

// Positive flow record (LnNormal-friendly), same shape as the A5 structural data.
const std::vector<double>& flow_data() {
    static const std::vector<double> v = {12500, 15300, 8900,  22100, 18700,
                                          14200, 9800,  28500, 17400, 11600};
    return v;
}

// A synthetic LnNormal(mean, sd) posterior with a deterministic spread (no RNG). MAP = (mean, sd).
MCMCResults build_synthetic_results(double mean, double sd, int sample_size) {
    std::vector<ParameterSet> output;
    output.reserve(static_cast<std::size_t>(sample_size));
    for (int i = 0; i < sample_size; ++i) {
        double t = sample_size == 1 ? 0.5
                                    : static_cast<double>(i) / static_cast<double>(sample_size - 1);
        double m = mean + 0.05 * mean * (2.0 * t - 1.0);  // mean +/- 5%
        double s = sd * (0.9 + 0.2 * t);                  // [0.9, 1.1] * sd, strictly positive
        output.emplace_back(std::vector<double>{m, s}, 0.0);
    }
    ParameterSet map(std::vector<double>{mean, sd}, 0.0);
    return MCMCResults(map, std::move(output), 0.10);
}

// Controllable IUnivariateAnalysis test double. Owns an LnNormal model + BayesianAnalysis with an
// injected posterior (real DIC/WAIC/LOOIC), plus a settable analysis-level IsEstimated and a
// settable AnalysisResults (AIC/BIC/RMSE). GetDistribution / GetPointEstimateDistribution return
// LnNormal draws from the injected posterior.
class FakeChild : public AnalysisBase, public IUnivariateAnalysis {
   public:
    using UAR = corehydro::numerics::distributions::UncertaintyAnalysisResults;

    FakeChild(double mean, double sd, int output_length)
        : model_(std::make_unique<UnivariateDistributionModel>(UnivariateDistributionType::LnNormal,
                                                               flow_data())),
          bayesian_(*model_) {
        model_->set_parameter_values({mean, sd});
        bayesian_.set_output_length(output_length);
        bayesian_.set_custom_mcmc_results(build_synthetic_results(mean, sd, output_length),
                                          /*skip_information_criteria=*/false);
    }

    // IBayesianAnalysis
    BayesianAnalysis& bayesian_analysis() override { return bayesian_; }
    const BayesianAnalysis& bayesian_analysis() const { return bayesian_; }
    const UAR* analysis_results() const override { return results_ ? &*results_ : nullptr; }

    // IProbabilityOrdinates
    corehydro::numerics::data::ProbabilityOrdinates& probability_ordinates() override {
        return ordinates_;
    }

    // IUnivariateAnalysis
    UnivariateDistributionBase* get_distribution(int index) override {
        if (!bayesian_.is_estimated() || !bayesian_.results()) return nullptr;
        auto d = model_->distribution().clone();
        d->set_parameters(bayesian_.results()->output[static_cast<std::size_t>(index)].values);
        cache_.push_back(std::move(d));
        return cache_.back().get();
    }
    UnivariateDistributionBase* get_point_estimate_distribution() override {
        return get_point_estimate_distribution(bayesian_.point_estimator());
    }
    UnivariateDistributionBase* get_point_estimate_distribution(PointEstimateType est) override {
        if (!bayesian_.is_estimated() || !bayesian_.results()) return nullptr;
        const std::vector<double>& parms = est == PointEstimateType::PosteriorMean
                                               ? bayesian_.results()->posterior_mean.values
                                               : bayesian_.results()->map.values;
        auto d = model_->distribution().clone();
        d->set_parameters(parms);
        cache_.push_back(std::move(d));
        return cache_.back().get();
    }

    // IAnalysis
    void run() override {}
    ValidationResult validate() const override { return ValidationResult{}; }

    // Test controls.
    void set_estimated(bool v) { set_is_estimated(v); }
    void set_analysis_results(double aic, double bic, double rmse) {
        UAR r;
        r.aic = aic;
        r.bic = bic;
        r.rmse = rmse;
        results_ = std::move(r);
    }

   private:
    std::unique_ptr<UnivariateDistributionModel> model_;
    BayesianAnalysis bayesian_;
    corehydro::numerics::data::ProbabilityOrdinates ordinates_;
    std::optional<UAR> results_;
    std::vector<std::unique_ptr<UnivariateDistributionBase>> cache_;
};

std::unique_ptr<FakeChild> make_child(double mean, double sd, int outlen = 50) {
    auto c = std::make_unique<FakeChild>(mean, sd, outlen);
    c->set_estimated(true);
    c->set_analysis_results(/*aic=*/100.0, /*bic=*/110.0, /*rmse=*/5.0);
    return c;
}

// ---------------------------------------------------------------------------------------------
// WeightedUnivariateAnalysis
// ---------------------------------------------------------------------------------------------

void test_wua_ctor_stores_analysis_and_weight() {
    auto child = make_child(15000, 5000);
    WeightedUnivariateAnalysis w(child.get(), 0.42);
    CHECK_TRUE(w.univariate_analysis() == child.get());
    CHECK_NEAR(w.weight(), 0.42, 1e-15);
}

void test_wua_setter_rejects_composite() {
    CompositeAnalysis composite;
    WeightedUnivariateAnalysis w;
    // Setter rejects a CompositeAnalysis child (C# ArgumentException).
    CHECK_THROWS(w.set_univariate_analysis(&composite));
    // Same rejection via the two-arg ctor.
    CHECK_THROWS(WeightedUnivariateAnalysis(&composite, 0.5));
}

void test_wua_validate() {
    // Valid: an estimated child with a valid inner Validate().
    auto child = make_child(15000, 5000);
    WeightedUnivariateAnalysis w(child.get(), 0.5);
    auto [ok, msg] = w.validate();
    CHECK_TRUE(ok);
    CHECK_TRUE(msg.empty());

    // Invalid: no analysis set.
    WeightedUnivariateAnalysis empty;
    auto [ok2, msg2] = empty.validate();
    CHECK_TRUE(!ok2);
    CHECK_TRUE(!msg2.empty());

    // Invalid: analysis present but not estimated.
    auto unfit = make_child(15000, 5000);
    unfit->set_estimated(false);
    WeightedUnivariateAnalysis w3(unfit.get(), 0.5);
    auto [ok3, msg3] = w3.validate();
    CHECK_TRUE(!ok3);
}

// ---------------------------------------------------------------------------------------------
// CompositeAnalysis: enum defaults
// ---------------------------------------------------------------------------------------------

void test_composite_defaults() {
    CompositeAnalysis c;
    CHECK_TRUE(c.composite_distribution_type() == CompositeType::CompetingRisks);
    CHECK_TRUE(c.model_average_method() == AverageMethod::DIC);
    CHECK_TRUE(c.dependency() == prob::DependencyType::Independent);
    CHECK_TRUE(c.is_maximum());
    CHECK_TRUE(c.probability_ordinates().count() > 0);
    CHECK_TRUE(c.analysis_results() == nullptr);
    CHECK_TRUE(!c.is_estimated());
    // Composite point-estimate distribution query is null when there are no children.
    CHECK_TRUE(c.get_point_estimate_distribution() == nullptr);
    // GetDistribution always returns null (composite can't yield a single component).
    CHECK_TRUE(c.get_distribution(0) == nullptr);
}

// ---------------------------------------------------------------------------------------------
// CompositeAnalysis: EstimateModelWeights
// ---------------------------------------------------------------------------------------------

void test_estimate_weights_equal() {
    auto c0 = make_child(15000, 5000);
    auto c1 = make_child(16000, 4000);
    auto c2 = make_child(14000, 6000);
    CompositeAnalysis c;
    c.analyses().push_back(WeightedUnivariateAnalysis(c0.get(), 0.0));
    c.analyses().push_back(WeightedUnivariateAnalysis(c1.get(), 0.0));
    c.analyses().push_back(WeightedUnivariateAnalysis(c2.get(), 0.0));
    c.set_model_average_method(AverageMethod::Equal);
    c.set_composite_distribution_type(CompositeType::ModelAverage);

    double sum = 0.0;
    for (auto& wua : c.analyses()) {
        CHECK_NEAR(wua.weight(), 1.0 / 3.0, 1e-12);
        sum += wua.weight();
    }
    CHECK_NEAR(sum, 1.0, 1e-12);
}

void test_estimate_weights_aic_bic_rmse() {
    // Two fit children with distinct AIC/BIC/RMSE; a third unfit child must get weight 0.
    auto c0 = make_child(15000, 5000);
    c0->set_analysis_results(/*aic=*/100.0, /*bic=*/120.0, /*rmse=*/5.0);
    auto c1 = make_child(16000, 4000);
    c1->set_analysis_results(/*aic=*/104.0, /*bic=*/126.0, /*rmse=*/8.0);
    auto c2 = make_child(14000, 6000);
    c2->set_estimated(false);  // unfit -> weight 0

    CompositeAnalysis c;
    c.analyses().push_back(WeightedUnivariateAnalysis(c0.get(), 0.0));
    c.analyses().push_back(WeightedUnivariateAnalysis(c1.get(), 0.0));
    c.analyses().push_back(WeightedUnivariateAnalysis(c2.get(), 0.0));

    // AIC.
    c.set_model_average_method(AverageMethod::AIC);
    c.set_composite_distribution_type(CompositeType::ModelAverage);
    {
        std::vector<double> exp = GoodnessOfFit::aic_weights({100.0, 104.0});
        CHECK_NEAR(c.analyses()[0].weight(), exp[0], 1e-9);
        CHECK_NEAR(c.analyses()[1].weight(), exp[1], 1e-9);
        CHECK_NEAR(c.analyses()[2].weight(), 0.0, 1e-12);
        CHECK_NEAR(c.analyses()[0].weight() + c.analyses()[1].weight(), 1.0, 1e-9);
    }

    // BIC (also routed through AIC weights per C#).
    c.set_model_average_method(AverageMethod::BIC);
    {
        std::vector<double> exp = GoodnessOfFit::aic_weights({120.0, 126.0});
        CHECK_NEAR(c.analyses()[0].weight(), exp[0], 1e-9);
        CHECK_NEAR(c.analyses()[1].weight(), exp[1], 1e-9);
        CHECK_NEAR(c.analyses()[2].weight(), 0.0, 1e-12);
    }

    // RMSE (inverse-MSE weights).
    c.set_model_average_method(AverageMethod::RMSE);
    {
        std::vector<double> exp = GoodnessOfFit::rmse_weights({5.0, 8.0});
        CHECK_NEAR(c.analyses()[0].weight(), exp[0], 1e-9);
        CHECK_NEAR(c.analyses()[1].weight(), exp[1], 1e-9);
        CHECK_NEAR(c.analyses()[2].weight(), 0.0, 1e-12);
    }
}

void test_estimate_weights_dic() {
    auto c0 = make_child(15000, 5000);
    auto c1 = make_child(16000, 4000);
    CompositeAnalysis c;
    c.analyses().push_back(WeightedUnivariateAnalysis(c0.get(), 0.0));
    c.analyses().push_back(WeightedUnivariateAnalysis(c1.get(), 0.0));
    c.set_model_average_method(AverageMethod::DIC);
    c.set_composite_distribution_type(CompositeType::ModelAverage);

    double d0 = c0->bayesian_analysis().dic();
    double d1 = c1->bayesian_analysis().dic();
    CHECK_TRUE(std::isfinite(d0) && std::isfinite(d1));
    std::vector<double> exp = GoodnessOfFit::aic_weights({d0, d1});
    CHECK_NEAR(c.analyses()[0].weight(), exp[0], 1e-9);
    CHECK_NEAR(c.analyses()[1].weight(), exp[1], 1e-9);
    CHECK_NEAR(c.analyses()[0].weight() + c.analyses()[1].weight(), 1.0, 1e-9);
}

// ---------------------------------------------------------------------------------------------
// CompositeAnalysis: aggregation
// ---------------------------------------------------------------------------------------------

void test_competing_risks_aggregation() {
    auto c0 = make_child(15000, 5000);
    auto c1 = make_child(20000, 6000);
    CompositeAnalysis c;
    c.set_composite_distribution_type(CompositeType::CompetingRisks);
    c.analyses().push_back(WeightedUnivariateAnalysis(c0.get(), 0.5));
    c.analyses().push_back(WeightedUnivariateAnalysis(c1.get(), 0.5));

    c.create_frequency_analysis_results();
    const auto* r = c.analysis_results();
    CHECK_TRUE(r != nullptr);
    std::size_t n = c.probability_ordinates().count();
    CHECK_EQ(r->confidence_intervals.size(), n);
    CHECK_EQ(r->mode_curve.size(), n);
    CHECK_TRUE(!r->mean_curve.empty());
    bool all_finite = true;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(r->mode_curve[i]) || r->mode_curve[i] <= 0.0) all_finite = false;
        if (r->confidence_intervals[i][0] > r->confidence_intervals[i][1] + 1e-6) all_finite = false;
    }
    CHECK_TRUE(all_finite);

    // Determinism: a second aggregation reproduces the mode curve bit-for-bit (no RNG).
    double first0 = r->mode_curve[0];
    c.create_frequency_analysis_results();
    CHECK_TRUE(c.analysis_results()->mode_curve[0] == first0);
}

void test_mixture_aggregation() {
    auto c0 = make_child(15000, 5000);
    auto c1 = make_child(20000, 6000);
    CompositeAnalysis c;
    c.set_composite_distribution_type(CompositeType::Mixture);
    c.analyses().push_back(WeightedUnivariateAnalysis(c0.get(), 0.5));
    c.analyses().push_back(WeightedUnivariateAnalysis(c1.get(), 0.5));

    c.create_frequency_analysis_results();
    const auto* r = c.analysis_results();
    CHECK_TRUE(r != nullptr);
    std::size_t n = c.probability_ordinates().count();
    CHECK_EQ(r->confidence_intervals.size(), n);
    CHECK_EQ(r->mode_curve.size(), n);
    bool ok = true;
    for (std::size_t i = 0; i < n; ++i)
        if (!std::isfinite(r->mode_curve[i]) || r->mode_curve[i] <= 0.0) ok = false;
    CHECK_TRUE(ok);
}

void test_mixture_zero_inflation() {
    // Child weights summing to < 1 -> the composite point-estimate Mixture is zero-inflated.
    auto c0 = make_child(15000, 5000);
    auto c1 = make_child(20000, 6000);
    CompositeAnalysis c;
    c.set_composite_distribution_type(CompositeType::Mixture);
    c.analyses().push_back(WeightedUnivariateAnalysis(c0.get(), 0.3));
    c.analyses().push_back(WeightedUnivariateAnalysis(c1.get(), 0.3));

    UnivariateDistributionBase* pe = c.get_point_estimate_distribution();
    CHECK_TRUE(pe != nullptr);
    auto* mix = dynamic_cast<Mixture*>(pe);
    CHECK_TRUE(mix != nullptr);
    CHECK_TRUE(mix->is_zero_inflated());
    CHECK_NEAR(mix->zero_weight(), 0.4, 1e-12);
}

// ---------------------------------------------------------------------------------------------
// CompositeAnalysis: run() guard + Validate
// ---------------------------------------------------------------------------------------------

void test_run_guard_throws_when_child_unfit() {
    auto c0 = make_child(15000, 5000);
    auto c1 = make_child(20000, 6000);
    c1->set_estimated(false);  // one child not estimated
    CompositeAnalysis c;
    c.analyses().push_back(WeightedUnivariateAnalysis(c0.get(), 0.5));
    c.analyses().push_back(WeightedUnivariateAnalysis(c1.get(), 0.5));
    CHECK_THROWS(c.run());
}

void test_validate_empty_children() {
    CompositeAnalysis c;
    ValidationResult v = c.validate();
    CHECK_TRUE(!v.is_valid);
    CHECK_TRUE(!v.validation_messages.empty());
}

void test_run_populates_results() {
    auto c0 = make_child(15000, 5000);
    auto c1 = make_child(20000, 6000);
    CompositeAnalysis c;
    c.set_composite_distribution_type(CompositeType::CompetingRisks);
    // Mixture-weight validation only applies for the Mixture type; CompetingRisks accepts any.
    c.analyses().push_back(WeightedUnivariateAnalysis(c0.get(), 0.5));
    c.analyses().push_back(WeightedUnivariateAnalysis(c1.get(), 0.5));

    c.run();
    CHECK_TRUE(c.is_estimated());
    CHECK_TRUE(c.analysis_results() != nullptr);
}

// ---------------------------------------------------------------------------------------------
// v2.0.1 regressions: CompositeWeightingAndResamplingTests + CompositeChildTypeWideningTests
// ---------------------------------------------------------------------------------------------

// Flexible child allowing arbitrary distribution family and per-index posterior draws.
class FlexibleChild : public AnalysisBase, public IUnivariateAnalysis {
   public:
    using UAR = corehydro::numerics::distributions::UncertaintyAnalysisResults;

    FlexibleChild(UnivariateDistributionType type, const std::vector<double>& data,
                  const std::vector<double>& map_params,
                  std::vector<ParameterSet> output)
        : model_(std::make_unique<UnivariateDistributionModel>(type, data)), bayesian_(*model_) {
        model_->set_parameter_values(map_params);
        bayesian_.set_output_length(static_cast<int>(output.size()));
        bayesian_.set_custom_mcmc_results(
            MCMCResults(ParameterSet(map_params, 0.0), std::move(output), 0.10),
            /*skip_information_criteria=*/true);
        set_is_estimated(true);
        UAR r;
        r.aic = 100.0;
        r.bic = 100.0;
        r.rmse = 100.0;
        results_ = std::move(r);
    }

    BayesianAnalysis& bayesian_analysis() override { return bayesian_; }
    const UAR* analysis_results() const override { return results_ ? &*results_ : nullptr; }
    corehydro::numerics::data::ProbabilityOrdinates& probability_ordinates() override {
        return ordinates_;
    }

    UnivariateDistributionBase* get_distribution(int index) override {
        if (!bayesian_.is_estimated() || !bayesian_.results()) return nullptr;
        auto d = model_->distribution().clone();
        d->set_parameters(bayesian_.results()->output[static_cast<std::size_t>(index)].values);
        cache_.push_back(std::move(d));
        return cache_.back().get();
    }
    UnivariateDistributionBase* get_point_estimate_distribution() override {
        return get_point_estimate_distribution(bayesian_.point_estimator());
    }
    UnivariateDistributionBase* get_point_estimate_distribution(PointEstimateType est) override {
        if (!bayesian_.is_estimated() || !bayesian_.results()) return nullptr;
        const std::vector<double>& parms = est == PointEstimateType::PosteriorMean
                                               ? bayesian_.results()->posterior_mean.values
                                               : bayesian_.results()->map.values;
        auto d = model_->distribution().clone();
        d->set_parameters(parms);
        cache_.push_back(std::move(d));
        return cache_.back().get();
    }

    void run() override {}
    ValidationResult validate() const override { return ValidationResult{}; }

   private:
    std::unique_ptr<UnivariateDistributionModel> model_;
    BayesianAnalysis bayesian_;
    corehydro::numerics::data::ProbabilityOrdinates ordinates_;
    std::optional<UAR> results_;
    std::vector<std::unique_ptr<UnivariateDistributionBase>> cache_;
};

std::unique_ptr<FlexibleChild> make_normal_child(double mean, double sd, int count = 50) {
    std::vector<double> data;
    for (int i = 0; i < 12; ++i) data.push_back(mean + sd * (i - 5.5) / 5.0);
    std::vector<ParameterSet> out;
    out.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) out.emplace_back(std::vector<double>{mean, sd}, 0.0);
    return std::make_unique<FlexibleChild>(UnivariateDistributionType::Normal, data,
                                           std::vector<double>{mean, sd}, std::move(out));
}

void test_mixed_invalid_criteria_warns_and_excludes() {
    auto c0 = make_child(15000, 5000);
    c0->set_analysis_results(100.0, 100.0, 100.0);
    auto c1 = make_child(16000, 4000);
    c1->set_analysis_results(std::numeric_limits<double>::quiet_NaN(), 100.0, 100.0);
    auto c2 = make_child(17000, 3000);
    c2->set_analysis_results(110.0, 110.0, 110.0);

    CompositeAnalysis c;
    c.analyses().push_back(WeightedUnivariateAnalysis(c0.get(), 1.0 / 3.0));
    c.analyses().push_back(WeightedUnivariateAnalysis(c1.get(), 1.0 / 3.0));
    c.analyses().push_back(WeightedUnivariateAnalysis(c2.get(), 1.0 / 3.0));
    c.set_composite_distribution_type(CompositeType::ModelAverage);
    c.set_model_average_method(AverageMethod::AIC);

    c.estimate_model_weights();
    ValidationResult v = c.validate();

    CHECK_TRUE(v.is_valid);
    CHECK_EQ(c.analyses()[1].weight(), 0.0);
    CHECK_NEAR(c.analyses()[0].weight() + c.analyses()[1].weight() + c.analyses()[2].weight(),
               1.0, 1e-12);
    bool has_warning = false;
    for (const auto& msg : v.validation_messages) {
        if (msg.rfind("Warning: Sub-analysis 2", 0) == 0 &&
            msg.find("assigned zero weight") != std::string::npos) {
            has_warning = true;
        }
    }
    CHECK_TRUE(has_warning);
}

void test_all_invalid_criteria_fails_validation_and_zero_weights() {
    auto c0 = make_child(15000, 5000);
    c0->set_analysis_results(std::numeric_limits<double>::quiet_NaN(), 100.0, 100.0);
    auto c1 = make_child(16000, 4000);
    c1->set_analysis_results(std::numeric_limits<double>::infinity(), 100.0, 100.0);

    CompositeAnalysis c;
    c.analyses().push_back(WeightedUnivariateAnalysis(c0.get(), 0.5));
    c.analyses().push_back(WeightedUnivariateAnalysis(c1.get(), 0.5));
    c.set_composite_distribution_type(CompositeType::ModelAverage);
    c.set_model_average_method(AverageMethod::AIC);

    c.estimate_model_weights();
    ValidationResult v = c.validate();

    CHECK_TRUE(!v.is_valid);
    CHECK_EQ(c.analyses()[0].weight(), 0.0);
    CHECK_EQ(c.analyses()[1].weight(), 0.0);
    bool err1 = false, err2 = false;
    for (const auto& msg : v.validation_messages) {
        if (msg.rfind("Error: Sub-analysis 1", 0) == 0) err1 = true;
        if (msg.rfind("Error: Sub-analysis 2", 0) == 0) err2 = true;
    }
    CHECK_TRUE(err1);
    CHECK_TRUE(err2);
}

void test_exact_zero_rmse_splits_weight_and_excludes_negative_rmse() {
    auto c0 = make_child(15000, 5000);
    c0->set_analysis_results(100.0, 100.0, 0.0);
    auto c1 = make_child(16000, 4000);
    c1->set_analysis_results(100.0, 100.0, 0.0);
    auto c2 = make_child(17000, 3000);
    c2->set_analysis_results(100.0, 100.0, 2.0);
    auto c3 = make_child(18000, 3500);
    c3->set_analysis_results(100.0, 100.0, std::numeric_limits<double>::quiet_NaN());
    auto c4 = make_child(19000, 4500);
    c4->set_analysis_results(100.0, 100.0, -1.0);

    CompositeAnalysis c;
    c.analyses().push_back(WeightedUnivariateAnalysis(c0.get(), 0.2));
    c.analyses().push_back(WeightedUnivariateAnalysis(c1.get(), 0.2));
    c.analyses().push_back(WeightedUnivariateAnalysis(c2.get(), 0.2));
    c.analyses().push_back(WeightedUnivariateAnalysis(c3.get(), 0.2));
    c.analyses().push_back(WeightedUnivariateAnalysis(c4.get(), 0.2));
    c.set_composite_distribution_type(CompositeType::ModelAverage);
    c.set_model_average_method(AverageMethod::RMSE);

    c.estimate_model_weights();
    ValidationResult v = c.validate();

    CHECK_TRUE(v.is_valid);
    CHECK_EQ(c.analyses()[0].weight(), 0.5);
    CHECK_EQ(c.analyses()[1].weight(), 0.5);
    CHECK_EQ(c.analyses()[2].weight(), 0.0);
    CHECK_EQ(c.analyses()[3].weight(), 0.0);
    CHECK_EQ(c.analyses()[4].weight(), 0.0);
    for (const auto& entry : c.analyses()) CHECK_TRUE(std::isfinite(entry.weight()));
}

void test_b17c_child_criterion_availability_policy() {
    auto ua = make_child(15000, 5000);
    ua->set_analysis_results(100.0, 100.0, 1.0);

    DataFrame df;
    df.set_exact_series(
        ExactSeries(LogNormal(8.0, 0.4).generate_random_values(40, 12345)));
    df.calculate_plotting_positions();
    auto b17c = std::make_unique<Bulletin17CAnalysis>(
        std::make_unique<Bulletin17CDistribution>(std::move(df),
                                                  UnivariateDistributionType::LogPearsonTypeIII));
    b17c->bayesian_analysis().set_output_length(30);
    b17c->run();
    CHECK_TRUE(b17c->is_estimated());

    // DIC, WAIC, LOOIC: composite stays valid; B17C gets weight 0 + named warning.
    for (AverageMethod method : {AverageMethod::DIC, AverageMethod::WAIC, AverageMethod::LOOIC}) {
        CompositeAnalysis c;
        c.analyses().push_back(WeightedUnivariateAnalysis(ua.get(), 0.5));
        c.analyses().push_back(WeightedUnivariateAnalysis(b17c.get(), 0.5));
        c.set_composite_distribution_type(CompositeType::ModelAverage);
        c.set_model_average_method(method);

        c.estimate_model_weights();
        ValidationResult v = c.validate();
        CHECK_TRUE(v.is_valid);
        CHECK_NEAR(c.analyses()[0].weight(), 1.0, 1e-12);
        CHECK_EQ(c.analyses()[1].weight(), 0.0);
        bool has_b17c_warning = false;
        for (const auto& m : v.validation_messages) {
            if (m.rfind("Warning: Sub-analysis 2 (Bulletin17CAnalysis)", 0) == 0 &&
                m.find("assigned zero weight") != std::string::npos) {
                has_b17c_warning = true;
            }
        }
        CHECK_TRUE(has_b17c_warning);
    }

    // AIC, BIC, RMSE, Equal: B17C participates with positive weight and no warning.
    for (AverageMethod method :
         {AverageMethod::AIC, AverageMethod::BIC, AverageMethod::RMSE, AverageMethod::Equal}) {
        CompositeAnalysis c;
        c.analyses().push_back(WeightedUnivariateAnalysis(ua.get(), 0.5));
        c.analyses().push_back(WeightedUnivariateAnalysis(b17c.get(), 0.5));
        c.set_composite_distribution_type(CompositeType::ModelAverage);
        c.set_model_average_method(method);

        c.estimate_model_weights();
        ValidationResult v = c.validate();
        CHECK_TRUE(v.is_valid);
        CHECK_TRUE(c.analyses()[1].weight() >= 0.0);
        if (method == AverageMethod::Equal || method == AverageMethod::RMSE) {
            CHECK_TRUE(c.analyses()[1].weight() > 0.0);
        }
        for (const auto& m : v.validation_messages) {
            CHECK_TRUE(m.find("Bulletin17CAnalysis") == std::string::npos);
        }
    }

    // Only a B17C child under DIC -> no valid child -> validation fails with Error.
    {
        CompositeAnalysis only_b17c;
        only_b17c.analyses().push_back(WeightedUnivariateAnalysis(b17c.get(), 1.0));
        only_b17c.set_composite_distribution_type(CompositeType::ModelAverage);
        only_b17c.set_model_average_method(AverageMethod::DIC);

        only_b17c.estimate_model_weights();
        ValidationResult v = only_b17c.validate();
        CHECK_TRUE(!v.is_valid);
        CHECK_EQ(only_b17c.analyses()[0].weight(), 0.0);
    }
}

void test_correlation_matrix_defensive_copy_validation_and_propagation() {
    CompositeAnalysis c;
    CHECK_TRUE(!c.correlation_matrix().has_value());

    // Defensive copies on set and get.
    CompositeAnalysis::Matrix2D source = {{1.0, 0.4}, {0.4, 1.0}};
    c.set_correlation_matrix(source);
    source[0][1] = 0.9;
    auto exposed = c.correlation_matrix();
    CHECK_TRUE(exposed.has_value());
    (*exposed)[1][0] = 0.8;
    CHECK_EQ((*c.correlation_matrix())[0][1], 0.4);
    CHECK_EQ((*c.correlation_matrix())[1][0], 0.4);

    // Invalid structures rejected.
    CHECK_THROWS(c.set_correlation_matrix(CompositeAnalysis::Matrix2D{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}));
    CHECK_THROWS(c.set_correlation_matrix(CompositeAnalysis::Matrix2D{{0.9, 0.0}, {0.0, 1.0}}));
    CHECK_THROWS(c.set_correlation_matrix(CompositeAnalysis::Matrix2D{{1.0, 0.2}, {0.3, 1.0}}));
    CHECK_THROWS(c.set_correlation_matrix(CompositeAnalysis::Matrix2D{{1.0, 1.0}, {1.0, 1.0}}));
    CHECK_THROWS(c.set_correlation_matrix(
        CompositeAnalysis::Matrix2D{{1.0, std::numeric_limits<double>::quiet_NaN()},
                                    {std::numeric_limits<double>::quiet_NaN(), 1.0}}));

    // Active CorrelationMatrix dependency requires a matching-dimension matrix.
    auto c0 = make_normal_child(100.0, 10.0);
    auto c1 = make_normal_child(110.0, 12.0);
    CompositeAnalysis cr_comp;
    cr_comp.analyses().push_back(WeightedUnivariateAnalysis(c0.get(), 0.5));
    cr_comp.analyses().push_back(WeightedUnivariateAnalysis(c1.get(), 0.5));
    cr_comp.set_dependency(prob::DependencyType::CorrelationMatrix);

    ValidationResult missing = cr_comp.validate();
    CHECK_TRUE(!missing.is_valid);

    cr_comp.set_correlation_matrix(
        CompositeAnalysis::Matrix2D{{1.0, 0.2, 0.1}, {0.2, 1.0, 0.3}, {0.1, 0.3, 1.0}});
    ValidationResult mismatched = cr_comp.validate();
    CHECK_TRUE(!mismatched.is_valid);

    // Valid 2x2 propagates onto built CompetingRisks distribution and frequency results.
    cr_comp.set_correlation_matrix(CompositeAnalysis::Matrix2D{{1.0, 0.6}, {0.6, 1.0}});
    CHECK_TRUE(cr_comp.validate().is_valid);

    auto* pe = dynamic_cast<CompetingRisks*>(cr_comp.get_point_estimate_distribution());
    CHECK_TRUE(pe != nullptr);
    CHECK_TRUE(pe->dependency() == prob::DependencyType::CorrelationMatrix);
    CHECK_EQ(pe->correlation_matrix()[0][1], 0.6);
    CHECK_TRUE(pe->x_transform == Transform::None);

    cr_comp.create_frequency_analysis_results();
    CHECK_TRUE(cr_comp.analysis_results() != nullptr);
    for (double v : cr_comp.analysis_results()->mode_curve) CHECK_TRUE(std::isfinite(v));
}

void test_mixture_roundoff_weights_not_zero_inflated_and_negative_quantiles() {
    auto c0 = make_normal_child(0.0, 10.0);
    auto c1 = make_normal_child(5.0, 12.0);
    auto c2 = make_normal_child(-5.0, 8.0);
    CompositeAnalysis c;
    c.probability_ordinates().clear();
    c.probability_ordinates().add(0.01);
    c.probability_ordinates().add(0.5);
    c.probability_ordinates().add(0.99);
    c.set_composite_distribution_type(CompositeType::Mixture);
    c.analyses().push_back(WeightedUnivariateAnalysis(c0.get(), 0.7));
    c.analyses().push_back(WeightedUnivariateAnalysis(c1.get(), 0.2));
    c.analyses().push_back(WeightedUnivariateAnalysis(c2.get(), 0.1));

    double sum = 0.7 + 0.2 + 0.1;
    CHECK_TRUE(std::fabs(1.0 - sum) < 1e-12);

    auto* pe = dynamic_cast<Mixture*>(c.get_point_estimate_distribution());
    CHECK_TRUE(pe != nullptr);
    CHECK_TRUE(pe->x_transform == Transform::None);
    CHECK_TRUE(!pe->is_zero_inflated());
    CHECK_TRUE(pe->inverse_cdf(0.05) < 0.0);

    c.create_frequency_analysis_results();
    CHECK_TRUE(c.analysis_results() != nullptr);
    CHECK_TRUE(c.analysis_results()->mode_curve[2] < 0.0);
}

void test_competing_risks_heavy_tailed_x_transform_none() {
    std::vector<double> d0, d1;
    for (int i = 0; i < 12; ++i) {
        d0.push_back(100.0 + 20.0 * (i - 5.5) / 5.0);
        d1.push_back(130.0 + 25.0 * (i - 5.5) / 5.0);
    }
    std::vector<ParameterSet> out0(20, ParameterSet({100.0, 20.0, -0.2}, 0.0));
    std::vector<ParameterSet> out1(20, ParameterSet({130.0, 25.0, -0.15}, 0.0));
    auto c0 = std::make_unique<FlexibleChild>(UnivariateDistributionType::GeneralizedExtremeValue,
                                              d0, std::vector<double>{100.0, 20.0, -0.2}, out0);
    auto c1 = std::make_unique<FlexibleChild>(UnivariateDistributionType::GeneralizedExtremeValue,
                                              d1, std::vector<double>{130.0, 25.0, -0.15}, out1);

    CompositeAnalysis c;
    c.set_composite_distribution_type(CompositeType::CompetingRisks);
    c.analyses().push_back(WeightedUnivariateAnalysis(c0.get(), 0.5));
    c.analyses().push_back(WeightedUnivariateAnalysis(c1.get(), 0.5));

    auto* pe = dynamic_cast<CompetingRisks*>(c.get_point_estimate_distribution());
    CHECK_TRUE(pe != nullptr);
    CHECK_TRUE(pe->x_transform == Transform::None);

    // Compare against un-tabulated root-solved CompetingRisks reference.
    std::vector<UnivariateDistributionBase*> raw_dists = {c0->get_distribution(0),
                                                          c1->get_distribution(0)};
    CompetingRisks ref(raw_dists);
    ref.minimum_of_random_variables = pe->minimum_of_random_variables;
    ref.set_dependency(pe->dependency());

    for (double p : {0.5, 0.9, 0.99, 0.999}) {
        double expected = ref.inverse_cdf(p);
        double actual = pe->inverse_cdf(p);
        CHECK_NEAR(actual, expected, std::fabs(expected) * 0.005);
    }
}

void test_posterior_index_resampling_seed_contract_and_negative_seed() {
    std::vector<double> d0, d1;
    for (int i = 0; i < 12; ++i) {
        d0.push_back(100.0 + 6.0 * (i - 5.5) / 5.0);
        d1.push_back(180.0 + 9.0 * (i - 5.5) / 5.0);
    }
    std::vector<ParameterSet> out0;
    for (int i = 0; i < 120; ++i) out0.emplace_back(std::vector<double>{80.0 + 0.4 * i, 6.0}, 0.0);
    std::vector<ParameterSet> out1;
    for (int i = 0; i < 190; ++i) out1.emplace_back(std::vector<double>{230.0 - 0.5 * i, 9.0}, 0.0);

    auto c0 = std::make_unique<FlexibleChild>(UnivariateDistributionType::Normal, d0,
                                              std::vector<double>{100.0, 6.0}, out0);
    auto c1 = std::make_unique<FlexibleChild>(UnivariateDistributionType::Normal, d1,
                                              std::vector<double>{180.0, 9.0}, out1);

    CompositeAnalysis c;
    c.probability_ordinates().clear();
    c.probability_ordinates().add(0.01);
    c.probability_ordinates().add(0.5);
    c.probability_ordinates().add(0.99);
    c.set_composite_distribution_type(CompositeType::Mixture);
    c.analyses().push_back(WeightedUnivariateAnalysis(c0.get(), 0.5));
    c.analyses().push_back(WeightedUnivariateAnalysis(c1.get(), 0.5));
    c.bayesian_analysis().set_prng_seed(271828);

    c.create_frequency_analysis_results();
    std::vector<double> first_mean = c.analysis_results()->mean_curve;
    std::vector<double> first_mode = c.analysis_results()->mode_curve;

    // Repeat with same seed -> identical.
    c.create_frequency_analysis_results();
    for (std::size_t i = 0; i < first_mean.size(); ++i) {
        CHECK_EQ(c.analysis_results()->mean_curve[i], first_mean[i]);
        CHECK_EQ(c.analysis_results()->mode_curve[i], first_mode[i]);
    }

    // Different seed changes finite mean curve while preserving mode curve.
    c.bayesian_analysis().set_prng_seed(271829);
    c.create_frequency_analysis_results();
    bool mean_changed = false;
    for (std::size_t i = 0; i < first_mean.size(); ++i) {
        if (std::fabs(c.analysis_results()->mean_curve[i] - first_mean[i]) > 1e-8) {
            mean_changed = true;
        }
        CHECK_EQ(c.analysis_results()->mode_curve[i], first_mode[i]);
    }
    CHECK_TRUE(mean_changed);

    // Negative seed rejected by validate().
    c.bayesian_analysis().set_prng_seed(-1);
    ValidationResult v = c.validate();
    CHECK_TRUE(!v.is_valid);
    bool has_seed_msg = false;
    for (const auto& m : v.validation_messages) {
        if (m.find("PRNG seed") != std::string::npos) has_seed_msg = true;
    }
    CHECK_TRUE(has_seed_msg);
}

}  // namespace

int main() {
    test_wua_ctor_stores_analysis_and_weight();
    test_wua_setter_rejects_composite();
    test_wua_validate();

    test_composite_defaults();

    test_estimate_weights_equal();
    test_estimate_weights_aic_bic_rmse();
    test_estimate_weights_dic();

    test_competing_risks_aggregation();
    test_mixture_aggregation();
    test_mixture_zero_inflation();

    test_run_guard_throws_when_child_unfit();
    test_validate_empty_children();
    test_run_populates_results();

    // v2.0.1 regressions
    test_mixed_invalid_criteria_warns_and_excludes();
    test_all_invalid_criteria_fails_validation_and_zero_weights();
    test_exact_zero_rmse_splits_weight_and_excludes_negative_rmse();
    test_b17c_child_criterion_availability_policy();
    test_correlation_matrix_defensive_copy_validation_and_propagation();
    test_mixture_roundoff_weights_not_zero_inflated_and_negative_quantiles();
    test_competing_risks_heavy_tailed_x_transform_none();
    test_posterior_index_resampling_seed_contract_and_negative_seed();

    return chtest::summary("composite_analysis");
}
