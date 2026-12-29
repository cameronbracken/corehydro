// Structural / behavioral tests for the TimeSeries analyses (D2):
//   corehydro::analyses::ARAnalysis, MAAnalysis, ARIMAAnalysis, ARIMAXAnalysis.
//
// These transcribe the STRUCTURAL C# tests from
//   RMC.BestFit.Tests/TimeSeriesAnalysis/ARAnalysisTests.cs
//   RMC.BestFit.Tests/TimeSeriesAnalysis/MAAnalysisTests.cs
//   RMC.BestFit.Tests/TimeSeriesAnalysis/ARIMAAnalysisTests.cs
//   RMC.BestFit.Tests/TimeSeriesAnalysis/ARIMAXAnalysisTests.cs
// There are NO numeric MCMC oracles for these analyses (the real parity lives in the absent
// RMC.BestFit.Verification project); every assertion here is a constructor-validity check, a
// same-instance identity, a config default, a model-order property, a ForecastingTimeSteps clamp,
// a Validate() outcome, or a return-null / is_estimated()==false-when-unestimated check. TimeSeries
// data fixtures are regenerated with the ported bit-exact Mersenne Twister (the C# fixtures draw
// from System.Random, so the exact data VALUES are unreproducible -- structural shape matches).
//
// SKIPPED / ADAPTED C# test methods (reasons in task-D2-report.md):
//   * XmlSerialization_RoundTrip_PreservesConfiguration, XmlSerialization_NullXElement_*,
//     ToXElement_CreatesValidStructure, XmlSerialization_PreservesBayesianSettings -- XML
//     (de)serialization surface, dropped project-wide. The round-trip config-preservation intent
//     is covered by the ForecastingTimeSteps set/get + clamp tests instead.
//   * PropertyChange_ForecastingTimeSteps_RaisesPropertyChanged,
//     PropertyChange_SameValue_DoesNotRaisePropertyChanged -- INotifyPropertyChanged; no
//     notification system in this port (the clamp/dedup logic they lean on IS ported and tested
//     via the set/get + clamp checks).
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "corehydro/analyses/time_series/ar_analysis.hpp"
#include "corehydro/analyses/time_series/arima_analysis.hpp"
#include "corehydro/analyses/time_series/arimax_analysis.hpp"
#include "corehydro/analyses/time_series/ma_analysis.hpp"
#include "corehydro/models/time_series/arima.hpp"
#include "corehydro/models/time_series/arimax.hpp"
#include "corehydro/models/time_series/auto_regressive.hpp"
#include "corehydro/models/time_series/moving_average.hpp"
#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/data/time_series/time_series.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/math/optimization/support/parameter_set.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/sampling/mcmc/support/mcmc_results.hpp"
#include "check.hpp"

using corehydro::analyses::ARAnalysis;
using corehydro::analyses::ARIMAAnalysis;
using corehydro::analyses::ARIMAXAnalysis;
using corehydro::analyses::MAAnalysis;
using corehydro::estimation::PointEstimateType;
using corehydro::models::ARIMA;
using corehydro::models::ARIMAX;
using corehydro::models::AutoRegressive;
using corehydro::models::MovingAverage;
using corehydro::numerics::data::GoodnessOfFit;
using corehydro::numerics::data::TimeInterval;
using corehydro::numerics::data::TimeSeries;
using corehydro::numerics::distributions::Normal;
using corehydro::numerics::math::optimization::ParameterSet;
using corehydro::numerics::sampling::MersenneTwister;
using corehydro::numerics::sampling::mcmc::MCMCResults;

namespace {
// P6 index swap: the TimeSeries container indexes by DateTime rather than by an integer offset.
// Nothing in this suite reads the index for meaning (the ARMA families index by POSITION, the
// rating curve by date EQUALITY), so every series here is anchored at one arbitrary date; the
// mapping is monotone, so every oracle below is unchanged by the swap.
const corehydro::numerics::data::DateTime kT0(1900, 1, 1);
// The (interval, start, end) constructor takes an END DATE since the P6 index swap; these suites
// expressed the span as a step count, so this walks the interval that many times.
inline corehydro::numerics::data::DateTime t0_plus(int steps,
                                                   corehydro::numerics::data::TimeInterval ti) {
    corehydro::numerics::data::DateTime d = kT0;
    for (int i = 0; i < steps; ++i)
        d = corehydro::numerics::data::TimeSeries::add_time_interval(d, ti);
    return d;
}



// ---- Deterministic fixtures (ported Mersenne Twister is bit-exact) ----------------------

// 60-observation annual streamflow, AR(1)-ish (mean ~5000, phi ~0.6, sigma ~600). Mirrors the
// C# CreateAnnualStreamflowTimeSeries shape; data regenerated with the ported RNG.
TimeSeries annual_streamflow() {
    TimeSeries ts(TimeInterval::OneYear, kT0, t0_plus(59, TimeInterval::OneYear));
    MersenneTwister rng(12345);
    const double mean = 5000.0, phi = 0.6, sigma = 600.0;
    double prev = mean;
    for (int i = 0; i < ts.count(); ++i) {
        double innovation = (rng.next_double() * 2.0 - 1.0) * sigma;
        double value = std::max(100.0, mean + phi * (prev - mean) + innovation);
        ts[i].set_value(value);
        prev = value;
    }
    return ts;
}

std::unique_ptr<AutoRegressive> make_ar_model(int order = 1) {
    return std::make_unique<AutoRegressive>(annual_streamflow(), order);
}
std::unique_ptr<MovingAverage> make_ma_model(int order = 1) {
    return std::make_unique<MovingAverage>(annual_streamflow(), order);
}
std::unique_ptr<ARIMA> make_arima_model(int p = 1, int d = 0, int q = 1) {
    return std::make_unique<ARIMA>(annual_streamflow(), p, d, q);
}
std::unique_ptr<ARIMAX> make_arimax_model() {
    return std::make_unique<ARIMAX>(annual_streamflow());
}

// =========================================================================================
// ARAnalysis
// =========================================================================================

// C# Test_Constructor_ValidModel_InitializesCorrectly (+ ForecastingTimeSteps default,
// IsEstimated false, AnalysisResults null).
void test_ar_constructor_initializes() {
    auto model = make_ar_model(1);
    AutoRegressive* raw = model.get();
    ARAnalysis analysis(std::move(model));
    CHECK_TRUE(&analysis.auto_regressive() == raw);
    CHECK_EQ(analysis.forecasting_time_steps(), 0);
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
}

// C# Test_Constructor_NullModel_ThrowsArgumentNullException.
void test_ar_null_model_throws() {
    CHECK_THROWS(ARAnalysis(std::unique_ptr<AutoRegressive>{}));
}

// C# Test_Constructor_BayesianAnalysis_HasCorrectModel.
void test_ar_bayesian_has_correct_model() {
    auto model = make_ar_model(1);
    AutoRegressive* raw = model.get();
    ARAnalysis analysis(std::move(model));
    CHECK_TRUE(&analysis.bayesian_analysis().model() == raw);
}

// C# Test_Validate_ValidConfiguration_ReturnsTrue / Test_EdgeCase_HigherOrderAR / NoIntercept.
void test_ar_validate_valid() {
    ARAnalysis analysis(make_ar_model(1));
    CHECK_TRUE(analysis.validate().is_valid);
    ARAnalysis higher(make_ar_model(5));
    CHECK_TRUE(higher.validate().is_valid);
}

// C# Test_Validate_InvalidModel_PropagatesModelValidation (no time series).
void test_ar_validate_invalid_model() {
    ARAnalysis analysis(std::make_unique<AutoRegressive>());
    CHECK_TRUE(!analysis.validate().is_valid);
}

// C# Test_ForecastingTimeSteps_SetAndGet + the [0,100] setter clamp (Validate rejects <0 / >100).
void test_ar_forecasting_clamp() {
    ARAnalysis analysis(make_ar_model(1));
    analysis.set_forecasting_time_steps(20);
    CHECK_EQ(analysis.forecasting_time_steps(), 20);
    analysis.set_forecasting_time_steps(-5);  // clamps up to 0
    CHECK_EQ(analysis.forecasting_time_steps(), 0);
    analysis.set_forecasting_time_steps(150);  // clamps down to 100
    CHECK_EQ(analysis.forecasting_time_steps(), 100);
}

// C# Test_ClearResults_ResetsAllResults.
void test_ar_clear_results() {
    ARAnalysis analysis(make_ar_model(1));
    analysis.clear_results();
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
}

// C# Test_AutoRegressive_ReturnsCorrectModelReference (model-order property).
void test_ar_model_order() {
    ARAnalysis analysis(make_ar_model(2));
    CHECK_EQ(analysis.auto_regressive().order(), 2);
}

// C# Test_BayesianAnalysis_Iterations_CanBeConfigure + HasDefaultSettings.
void test_ar_bayesian_config() {
    ARAnalysis analysis(make_ar_model(1));
    CHECK_TRUE(analysis.bayesian_analysis().iterations() > 0);
    analysis.bayesian_analysis().set_iterations(10000);
    CHECK_EQ(analysis.bayesian_analysis().iterations(), 10000);
}

// =========================================================================================
// MAAnalysis
// =========================================================================================

void test_ma_constructor_initializes() {
    auto model = make_ma_model(1);
    MovingAverage* raw = model.get();
    MAAnalysis analysis(std::move(model));
    CHECK_TRUE(&analysis.moving_average() == raw);
    CHECK_EQ(analysis.forecasting_time_steps(), 0);
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
}

void test_ma_null_model_throws() {
    CHECK_THROWS(MAAnalysis(std::unique_ptr<MovingAverage>{}));
}

void test_ma_bayesian_has_correct_model() {
    auto model = make_ma_model(1);
    MovingAverage* raw = model.get();
    MAAnalysis analysis(std::move(model));
    CHECK_TRUE(&analysis.bayesian_analysis().model() == raw);
}

void test_ma_validate_valid() {
    MAAnalysis analysis(make_ma_model(1));
    CHECK_TRUE(analysis.validate().is_valid);
}

void test_ma_validate_invalid_model() {
    MAAnalysis analysis(std::make_unique<MovingAverage>());
    CHECK_TRUE(!analysis.validate().is_valid);
}

void test_ma_forecasting_clamp() {
    MAAnalysis analysis(make_ma_model(1));
    analysis.set_forecasting_time_steps(20);
    CHECK_EQ(analysis.forecasting_time_steps(), 20);
    analysis.set_forecasting_time_steps(-5);
    CHECK_EQ(analysis.forecasting_time_steps(), 0);
    analysis.set_forecasting_time_steps(150);
    CHECK_EQ(analysis.forecasting_time_steps(), 100);
}

void test_ma_clear_results() {
    MAAnalysis analysis(make_ma_model(1));
    analysis.clear_results();
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
}

// C# Test_MovingAverage_ReturnsCorrectModelReference: analysis.MovingAverage.Order == 2.
void test_ma_model_order() {
    MAAnalysis analysis(make_ma_model(2));
    CHECK_EQ(analysis.moving_average().order(), 2);
}

void test_ma_bayesian_config() {
    MAAnalysis analysis(make_ma_model(1));
    CHECK_TRUE(analysis.bayesian_analysis().iterations() > 0);
    analysis.bayesian_analysis().set_iterations(10000);
    CHECK_EQ(analysis.bayesian_analysis().iterations(), 10000);
}

// =========================================================================================
// ARIMAAnalysis
// =========================================================================================

void test_arima_constructor_initializes() {
    auto model = make_arima_model(1, 0, 1);
    ARIMA* raw = model.get();
    ARIMAAnalysis analysis(std::move(model));
    CHECK_TRUE(&analysis.arima() == raw);
    CHECK_EQ(analysis.forecasting_time_steps(), 0);
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
}

void test_arima_null_model_throws() {
    CHECK_THROWS(ARIMAAnalysis(std::unique_ptr<ARIMA>{}));
}

void test_arima_bayesian_has_correct_model() {
    auto model = make_arima_model();
    ARIMA* raw = model.get();
    ARIMAAnalysis analysis(std::move(model));
    CHECK_TRUE(&analysis.bayesian_analysis().model() == raw);
}

void test_arima_validate_valid() {
    ARIMAAnalysis analysis(make_arima_model(1, 0, 1));
    CHECK_TRUE(analysis.validate().is_valid);
}

void test_arima_validate_invalid_model() {
    ARIMAAnalysis analysis(std::make_unique<ARIMA>());
    CHECK_TRUE(!analysis.validate().is_valid);
}

void test_arima_forecasting_clamp() {
    ARIMAAnalysis analysis(make_arima_model());
    analysis.set_forecasting_time_steps(20);
    CHECK_EQ(analysis.forecasting_time_steps(), 20);
    analysis.set_forecasting_time_steps(-5);
    CHECK_EQ(analysis.forecasting_time_steps(), 0);
    analysis.set_forecasting_time_steps(150);
    CHECK_EQ(analysis.forecasting_time_steps(), 100);
}

void test_arima_clear_results() {
    ARIMAAnalysis analysis(make_arima_model());
    analysis.clear_results();
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
}

// C# Test_ARIMA_ReturnsCorrectModelReference: POrder == 2, QOrder == 1.
void test_arima_model_order() {
    ARIMAAnalysis analysis(make_arima_model(2, 1, 1));
    CHECK_EQ(analysis.arima().p_order(), 2);
    CHECK_EQ(analysis.arima().q_order(), 1);
    CHECK_EQ(analysis.arima().d_order(), 1);
}

void test_arima_bayesian_config() {
    ARIMAAnalysis analysis(make_arima_model());
    CHECK_TRUE(analysis.bayesian_analysis().iterations() > 0);
    analysis.bayesian_analysis().set_iterations(10000);
    CHECK_EQ(analysis.bayesian_analysis().iterations(), 10000);
}

// =========================================================================================
// ARIMAXAnalysis
// =========================================================================================

void test_arimax_constructor_initializes() {
    auto model = make_arimax_model();
    ARIMAX* raw = model.get();
    ARIMAXAnalysis analysis(std::move(model));
    CHECK_TRUE(&analysis.arimax() == raw);
    CHECK_EQ(analysis.forecasting_time_steps(), 0);
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
}

void test_arimax_null_model_throws() {
    CHECK_THROWS(ARIMAXAnalysis(std::unique_ptr<ARIMAX>{}));
}

void test_arimax_bayesian_has_correct_model() {
    auto model = make_arimax_model();
    ARIMAX* raw = model.get();
    ARIMAXAnalysis analysis(std::move(model));
    CHECK_TRUE(&analysis.bayesian_analysis().model() == raw);
}

void test_arimax_validate_valid() {
    ARIMAXAnalysis analysis(make_arimax_model());
    CHECK_TRUE(analysis.validate().is_valid);
}

void test_arimax_validate_invalid_model() {
    ARIMAXAnalysis analysis(std::make_unique<ARIMAX>());
    CHECK_TRUE(!analysis.validate().is_valid);
}

void test_arimax_forecasting_clamp() {
    ARIMAXAnalysis analysis(make_arimax_model());
    analysis.set_forecasting_time_steps(20);
    CHECK_EQ(analysis.forecasting_time_steps(), 20);
    analysis.set_forecasting_time_steps(-1);  // C# Validate_WithNegativeForecastingSteps clamps to 0
    CHECK_EQ(analysis.forecasting_time_steps(), 0);
    analysis.set_forecasting_time_steps(150);
    CHECK_EQ(analysis.forecasting_time_steps(), 100);
}

void test_arimax_clear_results() {
    ARIMAXAnalysis analysis(make_arimax_model());
    analysis.clear_results();
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
}

// C# WithARComponent / WithMAComponent / WithDifferencing: AROrderP / MAOrderQ / DiffOrderD.
void test_arimax_model_orders() {
    auto model = make_arimax_model();
    model->set_ar_order_p(2);
    model->set_ma_order_q(1);
    model->set_diff_order_d(1);
    ARIMAXAnalysis analysis(std::move(model));
    CHECK_EQ(analysis.arimax().ar_order_p(), 2);
    CHECK_EQ(analysis.arimax().ma_order_q(), 1);
    CHECK_EQ(analysis.arimax().diff_order_d(), 1);
}

void test_arimax_bayesian_config() {
    ARIMAXAnalysis analysis(make_arimax_model());
    CHECK_TRUE(analysis.bayesian_analysis().iterations() > 0);
    analysis.bayesian_analysis().set_iterations(10000);
    CHECK_EQ(analysis.bayesian_analysis().iterations(), 10000);
}

// =========================================================================================
// v2.0.1: DataLogLikelihood routing for AIC/BIC + negative forecast_steps clamping
// =========================================================================================

TimeSeries short_series() {
    std::vector<double> vals = {9.0, 11.0, 10.0, 12.0, 8.0, 10.0};
    TimeSeries ts(TimeInterval::OneDay, kT0, t0_plus(5, TimeInterval::OneDay));
    for (int i = 0; i < ts.count(); ++i) ts[i].set_value(vals[static_cast<std::size_t>(i)]);
    return ts;
}

class CountingAutoRegressive : public AutoRegressive {
   public:
    CountingAutoRegressive(const TimeSeries& series, double fixed_data_ll)
        : AutoRegressive(series, /*order=*/0, /*include_intercept=*/true),
          fixed_data_ll_(fixed_data_ll) {}

    mutable int data_calls = 0;
    mutable int prior_calls = 0;
    mutable int posterior_calls = 0;
    mutable std::vector<double> last_data_params;

    double data_log_likelihood(std::vector<double>& parameters) const override {
        ++data_calls;
        last_data_params = parameters;
        return fixed_data_ll_;
    }
    double prior_log_likelihood(std::vector<double>& /*parameters*/) const override {
        ++prior_calls;
        return 7.0;
    }
    double log_likelihood(std::vector<double>& /*parameters*/) const override {
        ++posterior_calls;
        return fixed_data_ll_ + 7.0;
    }

   private:
    double fixed_data_ll_;
};

// Mirrors C# AnalysisInformationCriteriaRoutingTests.TimeSeriesCriteria_UseOneDataLikelihoodCallAtMap.
void test_ar_criteria_routing_counting_probe() {
    constexpr double kDataLl = -12.5;
    std::vector<double> map_values = {10.0, 1.5};
    auto probe = std::make_unique<CountingAutoRegressive>(short_series(), kDataLl);
    probe->set_default_parameters();
    CountingAutoRegressive* raw = probe.get();

    ARAnalysis analysis(std::move(probe));
    analysis.bayesian_analysis().set_point_estimator(PointEstimateType::PosteriorMean);
    analysis.bayesian_analysis().set_output_length(6);

    std::vector<ParameterSet> draws = {
        ParameterSet({9.2, 1.2}, -20.0),  ParameterSet({9.6, 1.3}, -19.5),
        ParameterSet({9.9, 1.4}, -19.0),  ParameterSet({10.1, 1.6}, -19.0),
        ParameterSet({10.4, 1.7}, -19.5), ParameterSet({10.8, 1.8}, -20.0),
    };
    analysis.bayesian_analysis().set_custom_mcmc_results(
        MCMCResults(ParameterSet(map_values, kDataLl + 7.0), draws, 0.1),
        /*skip_information_criteria=*/true);

    analysis.create_uncertainty_analysis_results();

    CHECK_EQ(raw->data_calls, 1);
    CHECK_EQ(raw->prior_calls, 0);
    CHECK_EQ(raw->posterior_calls, 0);
    CHECK_EQ(raw->last_data_params.size(), map_values.size());
    CHECK_NEAR(raw->last_data_params[0], map_values[0], 1e-12);
    CHECK_NEAR(raw->last_data_params[1], map_values[1], 1e-12);

    const auto* res = analysis.analysis_results();
    CHECK_TRUE(res != nullptr);
    int k = raw->number_of_parameters();
    int n = raw->time_series().count();
    CHECK_NEAR(res->aic, -2.0 * kDataLl + 2.0 * k, 1e-12);
    CHECK_NEAR(res->bic, -2.0 * kDataLl + k * std::log(static_cast<double>(n)), 1e-12);
}

// Verifies all four time-series analyses (AR, MA, ARIMA, ARIMAX) use data_log_likelihood at MAP
// even when an informative prior makes log_likelihood(MAP) != data_log_likelihood(MAP).
void test_all_four_ic_use_data_log_likelihood() {
    auto build_draws = [](const std::vector<double>& map) {
        std::vector<ParameterSet> draws;
        for (int i = -2; i <= 3; ++i) {
            std::vector<double> p = map;
            p[0] += 0.05 * static_cast<double>(i);
            draws.emplace_back(std::move(p), -10.0);
        }
        return draws;
    };

    // AR(1)
    {
        auto model = make_ar_model(1);
        model->set_use_default_flat_priors(false);
        model->parameters()[0].set_prior_distribution(std::make_unique<Normal>(5000.0, 100.0));
        std::vector<double> map = {5000.0, 0.5, 500.0};
        double data_ll = model->data_log_likelihood(map);
        double full_ll = model->log_likelihood(map);
        CHECK_TRUE(std::fabs(full_ll - data_ll) > 1e-3);

        ARAnalysis analysis(std::move(model));
        analysis.bayesian_analysis().set_output_length(6);
        analysis.bayesian_analysis().set_custom_mcmc_results(
            MCMCResults(ParameterSet(map, full_ll), build_draws(map), 0.1), true);
        analysis.create_uncertainty_analysis_results();

        const auto* res = analysis.analysis_results();
        CHECK_TRUE(res != nullptr);
        int k = analysis.auto_regressive().number_of_parameters();
        int n = analysis.auto_regressive().time_series().count();
        CHECK_NEAR(res->aic, GoodnessOfFit::aic(k, data_ll), 1e-10);
        CHECK_NEAR(res->bic, GoodnessOfFit::bic(n, k, data_ll), 1e-10);
        CHECK_TRUE(std::fabs(res->aic - GoodnessOfFit::aic(k, full_ll)) > 1e-3);
    }

    // MA(1)
    {
        auto model = make_ma_model(1);
        model->set_use_default_flat_priors(false);
        model->parameters()[0].set_prior_distribution(std::make_unique<Normal>(5000.0, 100.0));
        std::vector<double> map = {5000.0, 0.4, 500.0};
        double data_ll = model->data_log_likelihood(map);
        double full_ll = model->log_likelihood(map);
        CHECK_TRUE(std::fabs(full_ll - data_ll) > 1e-3);

        MAAnalysis analysis(std::move(model));
        analysis.bayesian_analysis().set_output_length(6);
        analysis.bayesian_analysis().set_custom_mcmc_results(
            MCMCResults(ParameterSet(map, full_ll), build_draws(map), 0.1), true);
        analysis.create_uncertainty_analysis_results();

        const auto* res = analysis.analysis_results();
        CHECK_TRUE(res != nullptr);
        int k = analysis.moving_average().number_of_parameters();
        int n = analysis.moving_average().time_series().count();
        CHECK_NEAR(res->aic, GoodnessOfFit::aic(k, data_ll), 1e-10);
        CHECK_NEAR(res->bic, GoodnessOfFit::bic(n, k, data_ll), 1e-10);
        CHECK_TRUE(std::fabs(res->aic - GoodnessOfFit::aic(k, full_ll)) > 1e-3);
    }

    // ARIMA(1,0,1)
    {
        auto model = make_arima_model(1, 0, 1);
        model->set_use_default_flat_priors(false);
        model->parameters()[0].set_prior_distribution(std::make_unique<Normal>(5000.0, 100.0));
        std::vector<double> map = {5000.0, 0.5, 0.3, 500.0};
        double data_ll = model->data_log_likelihood(map);
        double full_ll = model->log_likelihood(map);
        CHECK_TRUE(std::fabs(full_ll - data_ll) > 1e-3);

        ARIMAAnalysis analysis(std::move(model));
        analysis.bayesian_analysis().set_output_length(6);
        analysis.bayesian_analysis().set_custom_mcmc_results(
            MCMCResults(ParameterSet(map, full_ll), build_draws(map), 0.1), true);
        analysis.create_uncertainty_analysis_results();

        const auto* res = analysis.analysis_results();
        CHECK_TRUE(res != nullptr);
        int k = analysis.arima().number_of_parameters();
        int n = analysis.arima().time_series().count();
        CHECK_NEAR(res->aic, GoodnessOfFit::aic(k, data_ll), 1e-10);
        CHECK_NEAR(res->bic, GoodnessOfFit::bic(n, k, data_ll), 1e-10);
        CHECK_TRUE(std::fabs(res->aic - GoodnessOfFit::aic(k, full_ll)) > 1e-3);
    }

    // ARIMAX (uses training_time_steps as BIC n)
    {
        auto model = make_arimax_model();
        model->set_use_default_flat_priors(false);
        model->parameters()[0].set_prior_distribution(std::make_unique<Normal>(5000.0, 100.0));
        std::vector<double> map;
        for (const auto& p : model->parameters()) map.push_back(p.value());
        map[0] = 5000.0;
        double data_ll = model->data_log_likelihood(map);
        double full_ll = model->log_likelihood(map);
        CHECK_TRUE(std::fabs(full_ll - data_ll) > 1e-3);

        ARIMAXAnalysis analysis(std::move(model));
        analysis.bayesian_analysis().set_output_length(6);
        analysis.bayesian_analysis().set_custom_mcmc_results(
            MCMCResults(ParameterSet(map, full_ll), build_draws(map), 0.1), true);
        analysis.create_uncertainty_analysis_results();

        const auto* res = analysis.analysis_results();
        CHECK_TRUE(res != nullptr);
        int k = analysis.arimax().number_of_parameters();
        int n_train = analysis.arimax().training_time_steps();
        CHECK_NEAR(res->aic, GoodnessOfFit::aic(k, data_ll), 1e-10);
        CHECK_NEAR(res->bic, GoodnessOfFit::bic(n_train, k, data_ll), 1e-10);
        CHECK_TRUE(std::fabs(res->aic - GoodnessOfFit::aic(k, full_ll)) > 1e-3);
    }
}

// Verifies v2.0.1 negative forecastStepsForPredict clamping and trimming to leading n values
// across ARAnalysis, MAAnalysis, ARIMAAnalysis, and ARIMAXAnalysis when injected state has
// training_time_steps > time_series.count() + forecasting_time_steps.
void test_all_four_clamp_negative_forecast_steps_and_trim() {
    auto build_draws = [](const std::vector<double>& map) {
        std::vector<ParameterSet> draws;
        for (int i = 0; i < 6; ++i) {
            std::vector<double> p = map;
            p[0] += 0.01 * static_cast<double>(i);
            draws.emplace_back(std::move(p), -10.0);
        }
        return draws;
    };

    const int n_expected = short_series().count();  // 6, with forecasting_time_steps = 0

    // ARAnalysis: training = 9 > data_length = 6 => forecastStepsForPredict = -3
    {
        auto model = std::make_unique<AutoRegressive>(short_series(), 1);
        model->set_use_default_training_steps(false);
        model->set_training_time_steps(9);
        std::vector<double> map = {10.0, 0.3, 1.0};
        CHECK_THROWS(model->predict_components(map, -3));

        ARAnalysis analysis(std::move(model));
        analysis.bayesian_analysis().set_output_length(6);
        analysis.bayesian_analysis().set_custom_mcmc_results(
            MCMCResults(ParameterSet(map, -10.0), build_draws(map), 0.1), true);
        analysis.create_uncertainty_analysis_results();

        const auto* res = analysis.analysis_results();
        CHECK_TRUE(res != nullptr);
        CHECK_EQ(res->mode_curve.size(), static_cast<std::size_t>(n_expected));
        CHECK_EQ(res->mean_curve.size(), static_cast<std::size_t>(n_expected));
        CHECK_EQ(res->confidence_intervals.size(), static_cast<std::size_t>(n_expected));
    }

    // MAAnalysis: training = 9 > data_length = 6 => forecastStepsForPredict = -3
    {
        auto model = std::make_unique<MovingAverage>(short_series(), 1);
        model->set_use_default_training_steps(false);
        model->set_training_time_steps(9);
        std::vector<double> map = {10.0, 0.3, 1.0};
        CHECK_THROWS(model->predict_components(map, -3));

        MAAnalysis analysis(std::move(model));
        analysis.bayesian_analysis().set_output_length(6);
        analysis.bayesian_analysis().set_custom_mcmc_results(
            MCMCResults(ParameterSet(map, -10.0), build_draws(map), 0.1), true);
        analysis.create_uncertainty_analysis_results();

        const auto* res = analysis.analysis_results();
        CHECK_TRUE(res != nullptr);
        CHECK_EQ(res->mode_curve.size(), static_cast<std::size_t>(n_expected));
        CHECK_EQ(res->mean_curve.size(), static_cast<std::size_t>(n_expected));
        CHECK_EQ(res->confidence_intervals.size(), static_cast<std::size_t>(n_expected));
    }

    // ARIMAAnalysis (d=0): training = 9 > data_length = 6 => forecastStepsForPredict = -3
    {
        auto model = std::make_unique<ARIMA>(short_series(), 1, 0, 1);
        model->set_use_default_training_steps(false);
        model->set_training_time_steps(9);
        std::vector<double> map = {10.0, 0.3, 0.2, 1.0};
        CHECK_THROWS(model->predict_components(map, -3));

        ARIMAAnalysis analysis(std::move(model));
        analysis.bayesian_analysis().set_output_length(6);
        analysis.bayesian_analysis().set_custom_mcmc_results(
            MCMCResults(ParameterSet(map, -10.0), build_draws(map), 0.1), true);
        analysis.create_uncertainty_analysis_results();

        const auto* res = analysis.analysis_results();
        CHECK_TRUE(res != nullptr);
        CHECK_EQ(res->mode_curve.size(), static_cast<std::size_t>(n_expected));
        CHECK_EQ(res->mean_curve.size(), static_cast<std::size_t>(n_expected));
        CHECK_EQ(res->confidence_intervals.size(), static_cast<std::size_t>(n_expected));
    }

    // ARIMAXAnalysis (d=0): training = 9 > data_length = 6 => forecastStepsForPredict = -3
    {
        auto model = std::make_unique<ARIMAX>(short_series());
        model->set_ar_order_p(1);
        model->set_diff_order_d(0);
        model->set_ma_order_q(0);
        model->set_use_default_training_steps(false);
        model->set_training_time_steps(9);
        std::vector<double> map;
        for (const auto& p : model->parameters()) map.push_back(p.value());
        CHECK_THROWS(model->predict_components(map, -3));

        ARIMAXAnalysis analysis(std::move(model));
        analysis.bayesian_analysis().set_output_length(6);
        analysis.bayesian_analysis().set_custom_mcmc_results(
            MCMCResults(ParameterSet(map, -10.0), build_draws(map), 0.1), true);
        analysis.create_uncertainty_analysis_results();

        const auto* res = analysis.analysis_results();
        CHECK_TRUE(res != nullptr);
        CHECK_EQ(res->mode_curve.size(), static_cast<std::size_t>(n_expected));
        CHECK_EQ(res->mean_curve.size(), static_cast<std::size_t>(n_expected));
        CHECK_EQ(res->confidence_intervals.size(), static_cast<std::size_t>(n_expected));
    }
}

}  // namespace

int main() {
    // ARAnalysis
    test_ar_constructor_initializes();
    test_ar_null_model_throws();
    test_ar_bayesian_has_correct_model();
    test_ar_validate_valid();
    test_ar_validate_invalid_model();
    test_ar_forecasting_clamp();
    test_ar_clear_results();
    test_ar_model_order();
    test_ar_bayesian_config();

    // MAAnalysis
    test_ma_constructor_initializes();
    test_ma_null_model_throws();
    test_ma_bayesian_has_correct_model();
    test_ma_validate_valid();
    test_ma_validate_invalid_model();
    test_ma_forecasting_clamp();
    test_ma_clear_results();
    test_ma_model_order();
    test_ma_bayesian_config();

    // ARIMAAnalysis
    test_arima_constructor_initializes();
    test_arima_null_model_throws();
    test_arima_bayesian_has_correct_model();
    test_arima_validate_valid();
    test_arima_validate_invalid_model();
    test_arima_forecasting_clamp();
    test_arima_clear_results();
    test_arima_model_order();
    test_arima_bayesian_config();

    // ARIMAXAnalysis
    test_arimax_constructor_initializes();
    test_arimax_null_model_throws();
    test_arimax_bayesian_has_correct_model();
    test_arimax_validate_valid();
    test_arimax_validate_invalid_model();
    test_arimax_forecasting_clamp();
    test_arimax_clear_results();
    test_arimax_model_orders();
    test_arimax_bayesian_config();

    // v2.0.1 contracts
    test_ar_criteria_routing_counting_probe();
    test_all_four_ic_use_data_log_likelihood();
    test_all_four_clamp_negative_forecast_steps_and_trim();

    return chtest::summary("time_series_analyses");
}
