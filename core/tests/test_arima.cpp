// T2 support ctest (C++-only): the ARIMA(p,d,q) TimeSeries model built on top of the T1 ARMA
// leaf models and the P2 TimeSeries adapter. ARIMA is a ModelBase family; its full-fit
// likelihood / MLE / MAP / posterior oracles come from the P4 dotnet emitter, NOT T2, so this
// file transcribes only the STRUCTURAL / DETERMINISM / TRIVIALLY-ANALYTIC assertions (internal
// support test territory -- hardcoded oracles are correct here; public-API oracle values stay
// in fixtures/).
//
// Structural oracles transcribed (values unaltered where they exist) from
//   upstream/RMC-BestFit/src/RMC.BestFit.Tests/TimeSeriesModels/ARIMATests.cs @ fc28c0c
//
// The C# fixtures draw their data from System.Random (a .NET LCG, not the ported Mersenne
// Twister), so the exact data VALUES are unreproducible in C++. This file regenerates
// structurally-equivalent data (same AR(1)-with-noise / monthly seasonal+trend shapes, ported
// bit-exact MersenneTwister, positive mean ~1000 so the log/Box-Cox transforms are well
// defined), then applies the same STRUCTURAL assertions (parameter counts/names/bounds,
// finiteness, sentinels, stationarity/invertibility predicates, differencing lengths,
// seeded-stream determinism, validation outcomes). No data-value oracle is claimed for the
// generated fixtures.
//
// Skipped C# test methods (see task-T2-report.md for the full list + reasons):
//   - XML tests (Test_Constructor_XElement_RestoresModel, Test_ToXElement_*,
//     Test_RoundTrip_PreservesAllProperties, *_XmlSerialization): XML is a project-wide non-port.
//   - Clone tests (Test_Clone_*): the C++ core has no virtual IModel::Clone (see model_base.hpp);
//     no fit path in T2 needs a clone, so clone() is omitted (T1 / S4 precedent).
//   - Test_SetParameterValues_NullParameters_ThrowsException: VACUOUS (const-ref vector; no null).
//   - Test_GenerateRandomSeries_* assert on the heavy TimeSeries container return; the REQUIRED
//     simulation entry point is generate_random_values (ISimulatable), tested here for length +
//     seeded determinism. GenerateRandomSeries itself is deferred (mirrors T1).
//
// P4 landed (see test_arima_p4_fixed_param_oracles below + fixtures/estimation/*):
//   - exact ARIMA DataLogLikelihood + Residuals at fixed parameters, dumped from the real
//     RMC.BestFit via the dotnet emitter and asserted here (route b, C++-only, 1e-9 abs);
//   - the exact MLE fit (parameters, log-likelihood, AIC) and the seeded cross-language
//     GenerateRandomValues draw are oracle-verified against the real C# in
//     time_series_arima_smoke.json.
// Still deferred (severable follow-up): exact Residuals under the Log/BoxCox/YeoJohnson
//   transforms and exact Predict() forecast values (the reverse-differencing integration).
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/models/support/model_base.hpp"
#include "corehydro/models/support/prior_component.hpp"
#include "corehydro/models/support/simulatable.hpp"
#include "corehydro/models/time_series/arima.hpp"
#include "corehydro/models/time_series/time_series_prediction_integrator.hpp"
#include "corehydro/models/time_series/transform_type.hpp"
#include "corehydro/numerics/data/box_cox.hpp"
#include "corehydro/numerics/data/time_series/time_series.hpp"
#include "corehydro/numerics/data/yeo_johnson.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"
#include "check.hpp"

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



using corehydro::models::ARIMA;
using corehydro::models::Transform;
using corehydro::numerics::data::TimeInterval;
using corehydro::numerics::data::TimeSeries;
using corehydro::numerics::sampling::MersenneTwister;

// Compile-time mirror of Model_InheritsFromModelBase / Model_ImplementsISimulatable.
static_assert(std::is_base_of<corehydro::models::ModelBase, ARIMA>::value,
              "ARIMA must derive from ModelBase");
static_assert(std::is_base_of<corehydro::models::ISimulatable<std::vector<double>>, ARIMA>::value,
              "ARIMA must implement ISimulatable<std::vector<double>>");

// ---- Test-data helpers (mirror the C# private fixtures; data regenerated with the ported RNG) ----

// 50 annual observations, AR(1)-with-noise, positive mean ~1000 (mirrors CreateSampleTimeSeries).
TimeSeries make_sample_series() {
    TimeSeries ts(TimeInterval::OneYear, kT0, t0_plus(49, TimeInterval::OneYear));
    MersenneTwister rng(12345);
    const double mean = 1000.0, phi = 0.6, sigma = 100.0;
    double prev = mean;
    for (int i = 0; i < ts.count(); ++i) {
        double innovation = rng.next_double() * 2.0 - 1.0;
        double value = mean + phi * (prev - mean) + sigma * innovation;
        ts[i].set_value(value);
        prev = value;
    }
    return ts;
}

// 15 annual observations, deterministic 100 + 10i (mirrors CreateShortTimeSeries).
TimeSeries make_short_series() {
    TimeSeries ts(TimeInterval::OneYear, kT0, t0_plus(14, TimeInterval::OneYear));
    for (int i = 0; i < ts.count(); ++i) ts[i].set_value(100.0 + i * 10.0);
    return ts;
}

// 240 monthly observations, seasonal + trend + noise (mirrors CreateMonthlyTimeSeries).
TimeSeries make_monthly_series() {
    TimeSeries ts(TimeInterval::OneMonth, kT0, t0_plus(239, TimeInterval::OneMonth));
    MersenneTwister rng(54321);
    for (int i = 0; i < ts.count(); ++i) {
        double seasonal = 50.0 * std::sin(2.0 * corehydro::numerics::kPi * i / 12.0);
        double trend = 0.5 * i;
        double noise = rng.next_double() * 20.0 - 10.0;
        ts[i].set_value(500.0 + seasonal + trend + noise);
    }
    return ts;
}

// 5 annual observations -> too short for the 10-observation validation guard.
TimeSeries make_tiny_series() {
    TimeSeries ts(TimeInterval::OneYear, kT0, t0_plus(4, TimeInterval::OneYear));
    for (int i = 0; i < ts.count(); ++i) ts[i].set_value(i);
    return ts;
}

bool messages_contain(const corehydro::models::ValidationResult& r, const std::string& needle) {
    for (const auto& m : r.validation_messages)
        if (m.find(needle) != std::string::npos) return true;
    return false;
}

// 60 annual observations that make the Box-Cox lambda objective non-finite: a zero at index 0
// fails can_fit_lambda's positivity requirement (mirrors C#'s
// CreateBoxCoxLambdaFailureTimeSeries).
TimeSeries make_box_cox_lambda_failure_series() {
    TimeSeries ts(TimeInterval::OneYear, kT0, t0_plus(59, TimeInterval::OneYear));
    for (int i = 0; i < ts.count(); ++i) ts[i].set_value(i == 0 ? 0.0 : 10.0);
    return ts;
}

// 60 annual observations, all -DBL_MAX: a degenerate constant sample fails can_fit_lambda's
// non-degeneracy requirement for Yeo-Johnson (mirrors C#'s
// CreateYeoJohnsonLambdaFailureTimeSeries).
TimeSeries make_yeo_johnson_lambda_failure_series() {
    TimeSeries ts(TimeInterval::OneYear, kT0, t0_plus(59, TimeInterval::OneYear));
    for (int i = 0; i < ts.count(); ++i) ts[i].set_value(-std::numeric_limits<double>::max());
    return ts;
}

// ============================ Constructors ============================

void test_arima_constructors() {
    ARIMA empty;
    CHECK_EQ(empty.p_order(), 1);
    CHECK_EQ(empty.q_order(), 0);
    CHECK_EQ(empty.d_order(), 0);
    CHECK_TRUE(empty.include_intercept());

    TimeSeries ts = make_sample_series();
    ARIMA m1(ts);
    CHECK_EQ(m1.time_series().count(), ts.count());  // adapted AreSame -> structural equality
    CHECK_EQ(m1.p_order(), 1);
    CHECK_EQ(m1.q_order(), 0);

    ARIMA mo(ts, 2, 0, 1);
    CHECK_EQ(mo.p_order(), 2);
    CHECK_EQ(mo.q_order(), 1);

    ARIMA mni(ts, 1, 0, 0, false);
    CHECK_TRUE(!mni.include_intercept());
}

// ============================ Properties ============================

void test_arima_properties() {
    TimeSeries ts = make_sample_series();

    ARIMA m;
    m.set_time_series(ts);
    CHECK_EQ(m.time_series().count(), ts.count());

    ARIMA mp(ts);
    mp.set_p_order(3);
    CHECK_EQ(mp.p_order(), 3);

    ARIMA mpc(ts, 1, 0, 0);
    int initial = mpc.number_of_parameters();
    mpc.set_p_order(3);
    CHECK_EQ(mpc.number_of_parameters(), initial + 2);

    ARIMA mq(ts);
    mq.set_q_order(2);
    CHECK_EQ(mq.q_order(), 2);

    ARIMA mqc(ts, 1, 0, 0);
    int initialq = mqc.number_of_parameters();
    mqc.set_q_order(2);
    CHECK_EQ(mqc.number_of_parameters(), initialq + 2);

    ARIMA mi(ts);
    mi.set_include_intercept(false);
    CHECK_TRUE(!mi.include_intercept());

    ARIMA mic(ts, 1, 0, 0, true);
    int initial2 = mic.number_of_parameters();
    mic.set_include_intercept(false);
    CHECK_EQ(mic.number_of_parameters(), initial2 - 1);
}

// ============================ SetDefaultParameters ============================

void test_arima_set_default_parameters() {
    TimeSeries ts = make_sample_series();

    ARIMA ar1_ni(ts, 1, 0, 0, false);
    CHECK_EQ(ar1_ni.number_of_parameters(), 2);  // phi + sigma

    ARIMA ar1(ts, 1, 0, 0, true);
    CHECK_EQ(ar1.number_of_parameters(), 3);  // mu + phi + sigma

    ARIMA a21(ts, 2, 0, 1, true);
    CHECK_EQ(a21.number_of_parameters(), 5);  // mu + phi1 + phi2 + theta1 + sigma

    CHECK_TRUE(a21.parameters()[0].name().find("Intercept") != std::string::npos);
    CHECK_TRUE(a21.parameters()[1].name().find("AR") != std::string::npos);
    CHECK_TRUE(a21.parameters()[2].name().find("AR") != std::string::npos);
    CHECK_TRUE(a21.parameters()[3].name().find("MA") != std::string::npos);
    CHECK_TRUE(a21.parameters()[4].name().find("Scale") != std::string::npos);

    // AR coefficient bounds [-2, 2]; phi at index 1 (after intercept).
    CHECK_NEAR(ar1.parameters()[1].lower_bound(), -2.0, 0.0);
    CHECK_NEAR(ar1.parameters()[1].upper_bound(), 2.0, 0.0);

    // MA coefficient bounds [-2, 2]; pure MA(1) -> theta at index 1.
    ARIMA ma1(ts, 0, 0, 1);
    CHECK_NEAR(ma1.parameters()[1].lower_bound(), -2.0, 0.0);
    CHECK_NEAR(ma1.parameters()[1].upper_bound(), 2.0, 0.0);

    // Scale is positive with a strictly positive lower bound (last parameter).
    const auto& scale = ar1.parameters().back();
    CHECK_TRUE(scale.is_positive());
    CHECK_TRUE(scale.lower_bound() > 0.0);
}

// ============================ LogLikelihood ============================

void test_arima_log_likelihood() {
    TimeSeries ts = make_sample_series();

    ARIMA a10(ts, 1, 0, 0);
    auto p1 = a10.parameter_values();
    double d1 = a10.data_log_likelihood(p1);
    CHECK_TRUE(!std::isnan(d1));
    CHECK_TRUE(!(std::isinf(d1) && d1 > 0.0));  // not +inf

    ARIMA a20(ts, 2, 0, 0);
    auto p2 = a20.parameter_values();
    CHECK_TRUE(!std::isnan(a20.data_log_likelihood(p2)));

    ARIMA a11(ts, 1, 0, 1);
    auto p11 = a11.parameter_values();
    CHECK_TRUE(!std::isnan(a11.data_log_likelihood(p11)));

    // Null time series -> -inf sentinel.
    ARIMA nullm;
    std::vector<double> pnull = {0, 0, 1};
    double rn = nullm.data_log_likelihood(pnull);
    CHECK_TRUE(std::isinf(rn) && rn < 0.0);

    // NaN parameter -> -inf sentinel.
    std::vector<double> pnan = {std::numeric_limits<double>::quiet_NaN(), 0, 1};
    double rnan = a10.data_log_likelihood(pnan);
    CHECK_TRUE(std::isinf(rnan) && rnan < 0.0);

    // Prior finite.
    double pr = a10.prior_log_likelihood(p1);
    CHECK_TRUE(!std::isnan(pr));
    CHECK_TRUE(!(std::isinf(pr) && pr > 0.0));

    // Pointwise count = TrainingTimeSteps - maxOrder (full-series training, p=2).
    ARIMA ap(ts, 2, 0, 0);
    ap.set_use_default_training_steps(false);
    ap.set_training_time_steps(ts.count());
    auto pp = ap.parameter_values();
    auto pw = ap.pointwise_data_log_likelihood(pp);
    CHECK_EQ(static_cast<int>(pw.size()), ts.count() - 2);

    // Sum of pointwise == total data log-likelihood.
    ARIMA as(ts, 1, 0, 0);
    as.set_use_default_training_steps(false);
    as.set_training_time_steps(ts.count());
    auto ps = as.parameter_values();
    auto pws = as.pointwise_data_log_likelihood(ps);
    double sum = 0.0;
    for (double v : pws) sum += v;
    CHECK_NEAR(sum, as.data_log_likelihood(ps), 1e-6);

    // Components all Exact.
    auto comps = a10.pointwise_data_log_likelihood_components(p1);
    for (const auto& c : comps)
        CHECK_TRUE(c.type() == corehydro::models::DataComponentType::Exact);
}

// ============================ Predict ============================

void test_arima_predict() {
    TimeSeries ts = make_sample_series();

    ARIMA m(ts);
    m.set_use_default_training_steps(false);
    m.set_training_time_steps(ts.count());

    CHECK_EQ(static_cast<int>(m.predict(0).size()), ts.count());
    CHECK_EQ(static_cast<int>(m.predict(10).size()), ts.count() + 10);

    // Deterministic (seed -1) reproducible.
    ARIMA d(ts, 1, 0, 0);
    d.set_use_default_training_steps(false);
    d.set_training_time_steps(ts.count());
    auto a = d.predict(5, -1);
    auto b = d.predict(5, -1);
    for (std::size_t i = 0; i < a.size(); ++i) CHECK_NEAR(a[i], b[i], 1e-10);

    // Seeded reproducible.
    auto s1 = d.predict(5, 12345);
    auto s2 = d.predict(5, 12345);
    for (std::size_t i = 0; i < s1.size(); ++i) CHECK_NEAR(s1[i], s2[i], 1e-10);

    // Different seeds differ somewhere in the forecast tail.
    auto d1 = d.predict(5, 12345);
    auto d2 = d.predict(5, 54321);
    bool any_diff = false;
    for (int i = d.training_time_steps(); i < static_cast<int>(d1.size()); ++i)
        if (std::fabs(d1[i] - d2[i]) > 1e-10) any_diff = true;
    CHECK_TRUE(any_diff);

    // Differencing round-trips through Predict (ARIMA(1,1,0) integration path).
    ARIMA di(ts, 1, 0, 0);
    di.set_use_default_training_steps(false);
    di.set_training_time_steps(ts.count());
    di.set_d_order(1);
    auto pi0 = di.predict(0);
    CHECK_EQ(static_cast<int>(pi0.size()), ts.count());
    for (double v : pi0) CHECK_TRUE(!std::isnan(v));

    // Null time series -> throws.
    ARIMA nullm;
    CHECK_THROWS(nullm.predict());
}

// ============================ GenerateRandomValues ============================

void test_arima_generate_random_values() {
    TimeSeries ts = make_sample_series();
    ARIMA m(ts);

    CHECK_EQ(static_cast<int>(m.generate_random_values(100, 12345).size()), 100);

    auto g1 = m.generate_random_values(50, 12345);
    auto g2 = m.generate_random_values(50, 12345);
    for (std::size_t i = 0; i < g1.size(); ++i) CHECK_NEAR(g1[i], g2[i], 1e-10);

    CHECK_THROWS(m.generate_random_values(0, 12345));
}

// ============================ Stationarity / Invertibility ============================

void test_arima_stationarity_invertibility() {
    TimeSeries ts = make_sample_series();

    // AR(1): phi at index (intercept?1:0).
    ARIMA a10(ts, 1, 0, 0);
    int idx = a10.include_intercept() ? 1 : 0;
    a10.parameters()[idx].set_value(0.5);
    CHECK_TRUE(a10.is_stationary());
    a10.parameters()[idx].set_value(1.1);
    CHECK_TRUE(!a10.is_stationary());

    // MA(1): theta at index (intercept?1:0).
    ARIMA m01(ts, 0, 0, 1);
    int idxm = m01.include_intercept() ? 1 : 0;
    m01.parameters()[idxm].set_value(0.5);
    CHECK_TRUE(m01.is_invertible());
    m01.parameters()[idxm].set_value(1.1);
    CHECK_TRUE(!m01.is_invertible());

    // No AR component -> IsStationary true.
    ARIMA noAr(ts, 0, 0, 1);
    CHECK_TRUE(noAr.is_stationary());

    // No MA component -> IsInvertible true.
    ARIMA noMa(ts, 1, 0, 0);
    CHECK_TRUE(noMa.is_invertible());
}

// ============================ Validation ============================

void test_arima_validate() {
    TimeSeries ts = make_sample_series();

    ARIMA valid(ts);
    CHECK_TRUE(valid.validate().is_valid);

    ARIMA nullm;
    auto rn = nullm.validate();
    CHECK_TRUE(!rn.is_valid);
    CHECK_TRUE(messages_contain(rn, "Time series"));

    TimeSeries tiny = make_tiny_series();
    auto rs = ARIMA(tiny).validate();
    CHECK_TRUE(!rs.is_valid);
    CHECK_TRUE(messages_contain(rs, "10 observations"));

    ARIMA bp(ts);
    bp.set_p_order(-1);
    CHECK_TRUE(!bp.validate().is_valid);

    ARIMA bq(ts);
    bq.set_q_order(-1);
    CHECK_TRUE(!bq.validate().is_valid);

    ARIMA both(ts, 0, 0, 0);
    auto rb = both.validate();
    CHECK_TRUE(!rb.is_valid);
    CHECK_TRUE(messages_contain(rb, "greater than 0"));

    // Non-stationary parameters produce a warning mentioning "stationar".
    ARIMA ns(ts, 1, 0, 0);
    int idx = ns.include_intercept() ? 1 : 0;
    ns.parameters()[idx].set_value(1.5);
    CHECK_TRUE(messages_contain(ns.validate(), "stationar"));
}

// Transcribes ARIMATests.cs's Test_{BoxCoxTransform,YeoJohnsonTransform}Transform_
// LambdaFitFailure_ReturnsValidationError (BestFit v2.0.0, f140c4d).
void test_arima_transform_lambda_failure() {
    ARIMA bc(make_box_cox_lambda_failure_series(), 1, 0, 0);
    bc.set_transform_type(Transform::BoxCox);
    auto rbc = bc.validate();
    CHECK_TRUE(!rbc.is_valid);
    CHECK_TRUE(messages_contain(rbc, "Box-Cox lambda estimation failed"));

    ARIMA yj(make_yeo_johnson_lambda_failure_series(), 1, 0, 0);
    yj.set_transform_type(Transform::YeoJohnson);
    auto ryj = yj.validate();
    CHECK_TRUE(!ryj.is_valid);
    CHECK_TRUE(messages_contain(ryj, "Yeo-Johnson lambda estimation failed"));
}

// ============================ SetParameterValues ============================

void test_arima_set_parameter_values() {
    TimeSeries ts = make_sample_series();
    ARIMA m(ts, 1, 0, 0);
    std::vector<double> nv = {1000.0, 0.5, 50.0};
    m.set_parameter_values(nv);
    CHECK_NEAR(m.parameters()[0].value(), 1000.0, 0.0);
    CHECK_NEAR(m.parameters()[1].value(), 0.5, 0.0);
    CHECK_NEAR(m.parameters()[2].value(), 50.0, 0.0);

    CHECK_THROWS(m.set_parameter_values(std::vector<double>{1.0}));
}

// ============================ Engineering / edge cases ============================

void test_arima_engineering_and_edges() {
    TimeSeries ts = make_sample_series();

    // Streamflow persistence: AR(1) valid + finite (not -inf) data log-likelihood.
    ARIMA sp(ts, 1, 0, 0);
    CHECK_TRUE(sp.validate().is_valid);
    auto psp = sp.parameter_values();
    double dsp = sp.data_log_likelihood(psp);
    CHECK_TRUE(!(std::isinf(dsp) && dsp < 0.0));

    // Monthly analysis: ARIMA(1,0,1) valid.
    TimeSeries monthly = make_monthly_series();
    ARIMA ma(monthly, 1, 0, 1);
    CHECK_TRUE(ma.validate().is_valid);

    // Higher-order ARIMA(3,0,2): 7 parameters, valid.
    ARIMA ho(ts, 3, 0, 2);
    CHECK_TRUE(ho.validate().is_valid);
    CHECK_EQ(ho.number_of_parameters(), 7);  // mu + phi1..3 + theta1..2 + sigma

    // Minimum valid time series (15 obs, full training).
    TimeSeries shortts = make_short_series();
    ARIMA mv(shortts, 1, 0, 0);
    mv.set_use_default_training_steps(false);
    mv.set_training_time_steps(shortts.count());
    CHECK_TRUE(mv.validate().is_valid);

    // Large orders.
    ARIMA lo(ts, 5, 0, 5);
    CHECK_EQ(lo.p_order(), 5);
    CHECK_EQ(lo.q_order(), 5);

    // Pure MA / pure AR both valid.
    ARIMA pma(ts, 0, 0, 2);
    CHECK_TRUE(pma.validate().is_valid);
    ARIMA par(ts, 2, 0, 0);
    CHECK_TRUE(par.validate().is_valid);
}

// ============================ DOrder (differencing) ============================

void test_arima_dorder() {
    TimeSeries ts = make_sample_series();

    ARIMA m(ts);
    m.set_d_order(1);
    CHECK_EQ(m.d_order(), 1);

    // ARIMA(1,1,0) validates.
    ARIMA a110(ts, 1, 0, 0);
    a110.set_d_order(1);
    CHECK_TRUE(a110.validate().is_valid);

    // ARIMA(1,2,1) validates.
    ARIMA a121(ts, 1, 0, 1);
    a121.set_d_order(2);
    CHECK_TRUE(a121.validate().is_valid);

    // DifferencedSeries length = TrainingTimeSteps - DOrder (full training, d=1).
    ARIMA d1(ts, 1, 0, 0);
    d1.set_use_default_training_steps(false);
    d1.set_training_time_steps(ts.count());
    d1.set_d_order(1);
    CHECK_EQ(d1.differenced_series().count(), ts.count() - 1);

    // DifferencedSeries with d=0 == training length.
    ARIMA d0(ts, 1, 0, 0);
    d0.set_use_default_training_steps(false);
    d0.set_training_time_steps(ts.count());
    d0.set_d_order(0);
    CHECK_EQ(d0.differenced_series().count(), ts.count());
}

// ============================ Transform / training / Jeffreys ============================

void test_arima_transform_training_jeffreys() {
    TimeSeries ts = make_sample_series();

    ARIMA tt(ts);
    tt.set_transform_type(Transform::Logarithmic);
    CHECK_TRUE(tt.transform_type() == Transform::Logarithmic);

    ARIMA lt(ts, 1, 0, 0);
    lt.set_transform_type(Transform::Logarithmic);
    CHECK_TRUE(lt.validate().is_valid);

    ARIMA bc(ts, 1, 0, 0);
    bc.set_transform_type(Transform::BoxCox);
    CHECK_TRUE(bc.validate().is_valid);

    // TrainingTimeSteps get/set + ForecastingTimeSteps derived.
    ARIMA tr(ts);
    tr.set_use_default_training_steps(false);
    tr.set_training_time_steps(35);
    CHECK_EQ(tr.training_time_steps(), 35);

    ARIMA fc(ts);
    fc.set_use_default_training_steps(false);
    fc.set_training_time_steps(40);
    CHECK_EQ(fc.forecasting_time_steps(), ts.count() - 40);

    ARIMA ud(ts);
    ud.set_use_default_training_steps(false);
    CHECK_TRUE(!ud.use_default_training_steps());

    // Jeffreys rule toggle + finite prior both ways.
    ARIMA jr(ts, 1, 0, 0);
    jr.set_use_jeffreys_rule_for_scale(false);
    CHECK_TRUE(!jr.use_jeffreys_rule_for_scale());

    ARIMA j1(ts, 1, 0, 0);
    j1.set_use_jeffreys_rule_for_scale(true);
    auto pj1 = j1.parameter_values();
    double prj1 = j1.prior_log_likelihood(pj1);
    CHECK_TRUE(!std::isnan(prj1) && !(std::isinf(prj1) && prj1 > 0.0));

    ARIMA j0(ts, 1, 0, 0);
    j0.set_use_jeffreys_rule_for_scale(false);
    auto pj0 = j0.parameter_values();
    double prj0 = j0.prior_log_likelihood(pj0);
    CHECK_TRUE(!std::isnan(prj0) && !(std::isinf(prj0) && prj0 > 0.0));
}

// v2.0.0 ResetDefaultTrainingStepsForNewTimeSeries (ARIMA.cs:411): attaching a DIFFERENT response
// series discards the previous manual training-window edit and restores the default 80% split.
//
// PROVENANCE, stated exactly: the C# regression test
// TimeSeries_NewSeries_ResetsTrainingSplitToDefault exists ONLY in ARIMAXTests.cs (line 211);
// ARIMATests.cs has no such test. The C# PRODUCTION method, by contrast, is present verbatim in
// all four model files, so this block is an EXTRAPOLATION of the ARIMAX test to ARIMA, whose
// production code is identical -- not a transcription of a test that exists for ARIMA. The
// expected values follow the same C# default-split formula the ARIMAX test asserts.
//
// The manual window (25) is deliberately NOT the default the 240-observation replacement produces
// (floor(0.8*240) = 192), so this fails on the pre-port code path.
void test_arima_new_series_resets_training_split() {
    TimeSeries original = make_sample_series();      // 50 annual obs
    TimeSeries replacement = make_monthly_series();  // 240 monthly obs
    TimeSeries empty(TimeInterval::OneYear);

    ARIMA m(original, 1, 0, 0);
    m.set_use_default_training_steps(false);
    m.set_training_time_steps(25);
    CHECK_EQ(m.training_time_steps(), 25);
    m.set_time_series(replacement);
    CHECK_TRUE(m.use_default_training_steps());
    CHECK_EQ(m.training_time_steps(), 192);

    // Empty-series arm: attaching a series with no observations zeroes the window. Default
    // flat priors are turned OFF first only to keep the assertion on the reset itself -- the
    // trailing SetDefaultParameters call indexes the STALE differenced series at
    // TrainingTimeSteps-1 == -1, which is an IndexOutOfRangeException in C# and UB here (a
    // pre-existing shared hazard on a path the C# regression suite never drives).
    ARIMA me(original, 1, 0, 0);
    me.set_use_default_flat_priors(false);
    me.set_use_default_training_steps(false);
    me.set_training_time_steps(25);
    me.set_time_series(empty);
    CHECK_TRUE(me.use_default_training_steps());
    CHECK_EQ(me.training_time_steps(), 0);
}

// v2.0.0 TimeInterval.Irregular Validate guard (ARIMA.cs:1269). Transcribed from the new
// Test_Validate_IrregularTimeSeries_ReturnsFalse regression test; the cross-language oracle lives
// in fixtures/estimation/time_series_irregular_interval.json.
void test_arima_irregular_interval_validate() {
    // C# `new TimeSeries(TimeInterval.Irregular)` + Add: the (interval, start, end) ctor
    // rejects Irregular in BOTH C# and this port, so build it ordinate-by-ordinate with the
    // C# test's own i*i+1 index spacing.
    TimeSeries irregular(TimeInterval::Irregular);
    for (int i = 0; i < 50; ++i)
        irregular.add(TimeSeries::Ordinate(kT0.add_days(static_cast<double>(i) * i + 1), i + 1.0));

    auto r = ARIMA(irregular, 1, 0, 0).validate();
    CHECK_TRUE(!r.is_valid);
    CHECK_TRUE(messages_contain(r, "regular time interval"));

    CHECK_TRUE(ARIMA(make_sample_series(), 1, 0, 0).validate().is_valid);
}

}  // namespace

// P4 oracles (route b): exact fixed-parameter DataLogLikelihood + Residuals dumped from the REAL
// RMC.BestFit ARIMA via tools/oracle_emitter (Numerics @ a2c4dbf, RMC-BestFit @ fc28c0c) on the
// shared 20-point fixture series. Deterministic (no fit) -> hardcoded C++-only oracles at 1e-9 abs.
// The exact MLE fit + seeded draw are oracle-verified cross-language in
// fixtures/estimation/time_series_arima_smoke.json.
void test_arima_p4_fixed_param_oracles() {
    // ARIMA(1,1,1)+intercept, params [diff-intercept, phi1, theta1, sigma] = [0.0, -0.5, 0.5, 1.3].
    // v2.0.1 changed the default training window on a 20-point series from 30 (effective 20)
    // to 16; pin explicit full-20-point training to retain these fixed-param oracles.
    TimeSeries series(TimeInterval::OneDay, kT0,
                      std::vector<double>{10.2, 11.5, 9.8, 12.1, 13.4, 11.9, 10.6, 12.8, 14.0,
                                          13.1, 11.7, 12.5, 13.9, 15.2, 14.1, 12.9, 13.6, 15.0,
                                          16.2, 14.8});
    ARIMA arima(series, 1, 1, 1, true);
    arima.set_use_default_training_steps(false);
    arima.set_training_time_steps(20);
    arima.set_transform_type(Transform::None);
    std::vector<double> p{0.0, -0.5, 0.5, 1.3};
    CHECK_NEAR(arima.data_log_likelihood(p), -31.02818097335498, 1e-9);
    std::vector<double> res = arima.residuals(p);
    CHECK_NEAR(res[0], 0.0, 1e-9);
    CHECK_NEAR(res[8], -0.9050781250000004, 1e-9);
}

// ===================== v2.0.1 regression tests =====================

namespace v201_arima {

using corehydro::models::PriorComponentType;
namespace integrator = corehydro::models::time_series_prediction_integrator;
using corehydro::numerics::data::BoxCox;
using corehydro::numerics::data::DateTime;
using corehydro::numerics::data::YeoJohnson;

TimeSeries make_series_n(int count) {
    TimeSeries ts(TimeInterval::OneYear, DateTime(1980, 1, 1),
                  DateTime(1980 + count - 1, 1, 1));
    for (int i = 0; i < ts.count(); ++i)
        ts[i].set_value(100.0 + 10.0 * std::sin(i / 2.0) + i);
    return ts;
}

TimeSeries make_daily(const std::vector<double>& values, DateTime start = DateTime(2002, 3, 4)) {
    return TimeSeries(TimeInterval::OneDay, start, values);
}

template <typename Ex, typename Fn>
bool throws_type(Fn&& fn) {
    try {
        fn();
    } catch (const Ex&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

void test_prediction_integrator_unit() {
    TimeSeries levels = make_daily({10.0, 14.0, 15.0, 999.0});
    CHECK_TRUE(throws_type<std::out_of_range>(
        [&] { integrator::reconstruct_conditional_levels({2.0, 2.0}, levels, 3, 0); }));
    CHECK_TRUE(throws_type<std::out_of_range>(
        [&] { integrator::reconstruct_conditional_levels({2.0, 2.0}, levels, 0, 1); }));
    CHECK_TRUE(throws_type<std::out_of_range>(
        [&] { integrator::reconstruct_conditional_levels({2.0, 2.0}, levels, 4, 1); }));
    CHECK_THROWS(
        integrator::reconstruct_conditional_levels({2.0, 2.0, 2.0, 2.0}, levels, 5, 1));

    auto d1 = integrator::reconstruct_conditional_levels({2.0, 2.0, 2.0, 2.0}, levels, 3, 1);
    const std::vector<double> d1_exp = {10.0, 12.0, 16.0, 17.0, 19.0};
    CHECK_EQ(d1.size(), d1_exp.size());
    for (std::size_t i = 0; i < d1_exp.size(); ++i) CHECK_NEAR(d1[i], d1_exp[i], 1e-12);

    TimeSeries levels2 = make_daily({1.0, 4.0, 10.0, 999.0});
    auto d2 = integrator::reconstruct_conditional_levels({2.0, 2.0, 2.0}, levels2, 3, 2);
    const std::vector<double> d2_exp = {1.0, 4.0, 9.0, 18.0, 28.0};
    CHECK_EQ(d2.size(), d2_exp.size());
    for (std::size_t i = 0; i < d2_exp.size(); ++i) CHECK_NEAR(d2[i], d2_exp[i], 1e-12);
}

void test_arima_default_training_window() {
    // Floor d + max(p,q) + k + 10 wins on 20-step series.
    CHECK_EQ(ARIMA(make_series_n(20), 1, 1, 2, true).training_time_steps(), 18);   // 1+2+5+10
    CHECK_EQ(ARIMA(make_series_n(20), 2, 2, 1, false).training_time_steps(), 18);  // 2+2+4+10

    // Structural setters recompute default window.
    ARIMA m(make_series_n(20), 2, 0, 0, true);
    CHECK_EQ(m.training_time_steps(), 16);
    m.set_d_order(2);
    CHECK_EQ(m.training_time_steps(), 18);

    // Window assigned while default is on is recomputed by next structural change;
    // manual window with use_default_training_steps == false is preserved.
    ARIMA m2(make_series_n(20), 1, 0, 0, true);
    m2.set_training_time_steps(12);
    CHECK_TRUE(m2.use_default_training_steps());
    m2.set_p_order(2);
    CHECK_EQ(m2.training_time_steps(), 16);

    m2.set_use_default_training_steps(false);
    m2.set_training_time_steps(12);
    m2.set_p_order(3);
    CHECK_EQ(m2.training_time_steps(), 12);

    // 12-step series too short -> validation names minimum (14 for ARIMA(1,0,0)+intercept).
    auto r12 = ARIMA(make_series_n(12), 1, 0, 0, true).validate();
    CHECK_TRUE(!r12.is_valid);
    CHECK_TRUE(messages_contain(r12, "needs at least 14 training steps"));
}

void test_arima_conditional_likelihood_and_empty_sum() {
    // Transcribed from ARIMAConditionalLikelihoodTests.cs @ 0d478ef: exact hand-calculated
    // ARIMA(1,1,1) Logarithmic recurrence + Jacobian over raw indices 2..5.
    const std::vector<double> diffs = {0.10, -0.05, 0.20, 0.03, -0.08};
    std::vector<double> transformed(diffs.size() + 1);
    transformed[0] = std::log(10.0);
    for (std::size_t i = 0; i < diffs.size(); ++i) transformed[i + 1] = transformed[i] + diffs[i];
    std::vector<double> raw(transformed.size());
    for (std::size_t i = 0; i < transformed.size(); ++i) raw[i] = std::exp(transformed[i]);

    TimeSeries ts = make_daily(raw, DateTime(2000, 1, 1));
    ARIMA model(ts, 1, 1, 1, false);
    model.set_use_default_training_steps(false);
    model.set_transform_type(Transform::Logarithmic);
    model.set_training_time_steps(ts.count());
    model.set_default_parameters();

    const double phi = 0.4, theta = -0.2, sigma = 0.3;
    std::vector<double> params = {phi, theta, sigma};
    std::vector<double> exp_res(diffs.size(), 0.0);
    for (std::size_t i = 1; i < diffs.size(); ++i)
        exp_res[i] = diffs[i] - phi * diffs[i - 1] - theta * exp_res[i - 1];

    auto act_res = model.residuals(params);
    CHECK_EQ(act_res.size(), exp_res.size());
    for (std::size_t i = 0; i < exp_res.size(); ++i) CHECK_NEAR(act_res[i], exp_res[i], 1e-12);

    double exp_ll = 0.0;
    for (std::size_t i = 1; i < exp_res.size(); ++i) {
        double z = exp_res[i] / sigma;
        exp_ll += -std::log(sigma) - 0.5 * std::log(2.0 * corehydro::numerics::kPi) - 0.5 * z * z;
    }
    for (std::size_t raw_i = 2; raw_i < raw.size(); ++raw_i) exp_ll -= std::log(raw[raw_i]);
    CHECK_NEAR(model.data_log_likelihood(params), exp_ll, 1e-12);

    // Empty conditional sum (trainingDifferenceCount <= maxOrder) -> -inf + validation error.
    ARIMA empty_sum(make_series_n(20), 2, 1, 1, true);
    empty_sum.set_use_default_training_steps(false);
    empty_sum.set_training_time_steps(3);  // 3 - 1 = 2 differences <= max(2, 1) = 2
    auto ep = empty_sum.parameter_values();
    CHECK_TRUE(empty_sum.data_log_likelihood(ep) == -std::numeric_limits<double>::infinity());
    auto ev = empty_sum.validate();
    CHECK_TRUE(!ev.is_valid);
    CHECK_TRUE(messages_contain(ev, "differenced model steps, which must exceed the conditional"));
}

void test_arima_transform_state_pointwise_jacobian_and_clone() {
    const std::vector<double> raw = {12.0, 15.5, 14.2, 18.9, 21.3, 19.8,
                                     24.6, 23.1, 27.4, 26.0, 30.2, 29.5};
    std::vector<double> logged(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) logged[i] = std::log(raw[i]);

    // Logarithmic pointwise Jacobian attribution (first raw index = d + max(p,q) = 2).
    {
        ARIMA m_log(make_daily(raw), 1, 1, 1, true);
        m_log.set_use_default_training_steps(false);
        m_log.set_transform_type(Transform::Logarithmic);
        m_log.set_training_time_steps(static_cast<int>(raw.size()));

        ARIMA m_plain(make_daily(logged), 1, 1, 1, true);
        m_plain.set_use_default_training_steps(false);
        m_plain.set_training_time_steps(static_cast<int>(raw.size()));

        std::vector<double> p = {0.05, 0.4, -0.2, 0.3};
        auto pw = m_log.pointwise_data_log_likelihood(p);
        auto pl = m_plain.pointwise_data_log_likelihood(p);
        auto comps = m_log.pointwise_data_log_likelihood_components(p);
        CHECK_EQ(pw.size(), raw.size() - 2);
        double sum = 0.0;
        for (std::size_t i = 0; i < pw.size(); ++i) {
            double expected = pl[i] - std::log(raw[2 + i]);
            CHECK_NEAR(pw[i], expected, 1e-12);
            CHECK_NEAR(comps[i].log_likelihood(), expected, 1e-12);
            sum += pw[i];
        }
        CHECK_NEAR(sum, m_log.data_log_likelihood(p), 1e-10);
    }

    // Box-Cox pointwise Jacobian attribution + manual lambda rebuilds differenced series + clone.
    {
        const double lambda = 0.5;
        std::vector<double> bc(raw.size());
        for (std::size_t i = 0; i < raw.size(); ++i) bc[i] = BoxCox::transform(raw[i], lambda);

        ARIMA m_bc(make_daily(raw), 1, 1, 1, true);
        m_bc.set_use_default_training_steps(false);
        m_bc.set_transform_type(Transform::BoxCox);
        m_bc.set_training_time_steps(static_cast<int>(raw.size()));
        m_bc.set_transform_parameters(lambda, std::numeric_limits<double>::quiet_NaN());

        ARIMA m_plain(make_daily(bc), 1, 1, 1, true);
        m_plain.set_use_default_training_steps(false);
        m_plain.set_training_time_steps(static_cast<int>(raw.size()));

        std::vector<double> p = {0.05, 0.4, -0.2, 0.3};
        auto pw = m_bc.pointwise_data_log_likelihood(p);
        auto pl = m_plain.pointwise_data_log_likelihood(p);
        for (std::size_t i = 0; i < pw.size(); ++i)
            CHECK_NEAR(pw[i], pl[i] + (lambda - 1.0) * std::log(raw[2 + i]), 1e-12);

        // Changing manual lambda rebuilds differenced_series().
        double diff0_before = m_bc.differenced_series()[0].value();
        m_bc.set_transform_parameters(0.25, std::numeric_limits<double>::infinity());
        CHECK_NEAR(m_bc.transform_lambda(), 0.25, 1e-12);
        CHECK_TRUE(std::fabs(m_bc.differenced_series()[0].value() - diff0_before) > 1e-6);

        // Clone preserves manual lambda and independent parameters.
        m_bc.set_parameter_values(p);
        ARIMA c = m_bc.clone();
        CHECK_NEAR(c.transform_lambda(), 0.25, 1e-12);
        CHECK_EQ(c.training_time_steps(), m_bc.training_time_steps());
        m_bc.parameters()[0].set_value(99.0);
        CHECK_NEAR(c.parameters()[0].value(), 0.05, 1e-12);

        CHECK_TRUE(throws_type<std::out_of_range>(
            [&] { c.set_transform_parameters(std::numeric_limits<double>::quiet_NaN()); }));
    }

    // Holdout isolation for automatic Box-Cox fit.
    {
        std::vector<double> a = {1.1, 1.3, 1.8, 2.7, 5.0, 12.0, 18.0, 31.0, 54.0, 80.0};
        std::vector<double> b = {1.1, 1.3, 1.8, 2.7, 5.0, 12.0, 18.0, 31.0, 5400.0, 0.031};
        ARIMA ma(make_daily(a), 1, 0, 0, false);
        ma.set_use_default_training_steps(false);
        ma.set_training_time_steps(8);
        ma.set_transform_type(Transform::BoxCox);
        ARIMA mb(make_daily(b), 1, 0, 0, false);
        mb.set_use_default_training_steps(false);
        mb.set_training_time_steps(8);
        mb.set_transform_type(Transform::BoxCox);
        CHECK_NEAR(ma.transform_lambda(), mb.transform_lambda(), 1e-12);
    }
}

void test_arima_invalid_scale_and_prior_metadata() {
    TimeSeries ts = make_daily({1.25, -0.5, 2.0, 0.75, -1.5});
    ARIMA m(ts, 1, 0, 0, false);
    m.set_use_jeffreys_rule_for_scale(true);

    std::vector<double> valid_p = {0.0, 1.75};
    auto valid_pw = m.pointwise_data_log_likelihood(valid_p);
    auto valid_dc = m.pointwise_data_log_likelihood_components(valid_p);
    auto valid_pc = m.pointwise_prior_log_likelihood(valid_p);

    int jeff = 0;
    for (const auto& c : valid_pc)
        if (c.type() == PriorComponentType::JeffreysScalePrior) ++jeff;
    CHECK_EQ(jeff, 1);

    for (double bad : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity()}) {
        std::vector<double> bad_p = {0.0, bad};
        CHECK_TRUE(m.data_log_likelihood(bad_p) == -std::numeric_limits<double>::infinity());
        CHECK_TRUE(m.prior_log_likelihood(bad_p) == -std::numeric_limits<double>::infinity());
        CHECK_TRUE(m.log_likelihood(bad_p) == -std::numeric_limits<double>::infinity());
        auto pw = m.pointwise_data_log_likelihood(bad_p);
        CHECK_EQ(pw.size(), valid_pw.size());
        for (double v : pw) CHECK_TRUE(v == -std::numeric_limits<double>::infinity());
        auto dc = m.pointwise_data_log_likelihood_components(bad_p);
        CHECK_EQ(dc.size(), valid_dc.size());
        for (const auto& c : dc)
            CHECK_TRUE(c.log_likelihood() == -std::numeric_limits<double>::infinity());
        auto pc = m.pointwise_prior_log_likelihood(bad_p);
        CHECK_EQ(pc.size(), valid_pc.size());
        CHECK_TRUE(pc[1].log_likelihood() == -std::numeric_limits<double>::infinity());
        double s = 0.0;
        for (const auto& c : pc) s += c.log_likelihood();
        CHECK_TRUE(s == -std::numeric_limits<double>::infinity());
    }
}

void test_arima_prediction_reintegration_and_guards() {
    // d=1 boundary conditioning + component alignment.
    {
        ARIMA m(make_daily({10, 14, 15, 999}), 0, 1, 0, true);
        m.set_use_default_training_steps(false);
        m.set_training_time_steps(3);
        auto r = m.predict_components({2.0, 1.0}, 2, -1);
        const std::vector<double> exp_y = {10.0, 12.0, 16.0, 17.0, 19.0};
        CHECK_EQ(r.y.size(), exp_y.size());
        for (std::size_t i = 0; i < exp_y.size(); ++i) CHECK_NEAR(r.y[i], exp_y[i], 1e-12);
        CHECK_NEAR(r.intercept_part[0], 0.0, 1e-12);
        for (std::size_t i = 1; i < exp_y.size(); ++i)
            CHECK_NEAR(r.intercept_part[i], 2.0, 1e-12);
    }

    // d=2 boundary conditioning + quadratic exact reintegration.
    {
        ARIMA m(make_daily({1, 4, 9, 16, 25, 36}), 0, 2, 0, true);
        m.set_use_default_training_steps(false);
        m.set_training_time_steps(6);
        auto r = m.predict_components({2.0, 1.0}, 2, -1);
        const std::vector<double> exp_y = {1, 4, 9, 16, 25, 36, 49, 64};
        CHECK_EQ(r.y.size(), exp_y.size());
        for (std::size_t i = 0; i < exp_y.size(); ++i) CHECK_NEAR(r.y[i], exp_y[i], 1e-12);
        CHECK_NEAR(r.intercept_part[0], 0.0, 1e-12);
        CHECK_NEAR(r.intercept_part[1], 0.0, 1e-12);
        for (std::size_t i = 2; i < exp_y.size(); ++i)
            CHECK_NEAR(r.intercept_part[i], 2.0, 1e-12);
    }

    // Log ARIMA(1,1,1) model-scale differences -> single inverse transform.
    {
        std::vector<double> raw = {std::exp(1.0), std::exp(1.5), std::exp(1.6), std::exp(9.0)};
        ARIMA m(make_daily(raw), 1, 1, 1, true);
        m.set_use_default_training_steps(false);
        m.set_transform_type(Transform::Logarithmic);
        m.set_training_time_steps(3);
        auto y = m.predict_components({0.05, 0.5, 0.25, 0.2}, 2, -1).y;
        const std::vector<double> exp_t = {1.0, 1.5, 1.775, 1.63125, 1.671875};
        for (std::size_t i = 0; i < exp_t.size(); ++i)
            CHECK_NEAR(y[i], std::exp(exp_t[i]), 1e-12);
    }

    // Negative forecast_steps guard + short generate_random_series clamp on differenced ARIMA(1,1,0).
    {
        const std::vector<double> raw = {12.0, 15.5, 14.2, 18.9, 21.3, 19.8,
                                         24.6, 23.1, 27.4, 26.0, 30.2, 29.5};
        const std::vector<double> params = {0.5, 0.3, 1.2};
        ARIMA m(make_daily(raw), 1, 1, 0, true);
        m.set_use_default_training_steps(false);
        m.set_training_time_steps(static_cast<int>(raw.size()));
        m.set_parameter_values(params);

        CHECK_TRUE(throws_type<std::out_of_range>([&] { m.predict_components(params, -1, -1); }));
        CHECK_TRUE(throws_type<std::out_of_range>([&] { m.predict(-1); }));
        CHECK_TRUE(throws_type<std::out_of_range>([&] { m.generate_random_series(0); }));
        CHECK_TRUE(throws_type<std::out_of_range>([&] { m.generate_random_series(-1); }));

        int short_steps = m.training_time_steps() - 5;
        auto exp_y = m.predict_components(params, 0, 4242).y;
        auto gen = m.generate_random_series(short_steps, 4242);
        CHECK_EQ(gen.count(), short_steps);
        for (int i = 0; i < short_steps; ++i)
            CHECK_NEAR(gen[i].value(), exp_y[static_cast<std::size_t>(i)], 0.0);
    }
}

void test_arima_generation_integration_and_transform() {
    // Bit-for-bit C# MersenneTwister golden from TimeSeriesGenerationTransformTests.cs @ 0d478ef.
    const std::vector<double> arima_model_scale = {
        1.5504888464633453, 2.245464762138672,  0.2062780780166804,
        0.49593324179260784, 0.9224018499700285, 0.8145819937498172,
        2.459490777492791,  -0.4843239510513987};

    ARIMA m0;
    m0.set_p_order(1);
    m0.set_d_order(0);
    m0.set_q_order(1);
    m0.set_include_intercept(true);
    m0.set_parameter_values({1.1, 0.4, -0.25, 0.7});
    auto g0 = m0.generate_random_values(8, 13581);
    for (std::size_t i = 0; i < arima_model_scale.size(); ++i)
        CHECK_NEAR(g0[i], arima_model_scale[i], 1e-12);

    // Yeo-Johnson d=1 generation: integrates from observed transformed anchor, then inverse-transforms.
    const double lambda = 0.6;
    std::vector<double> t_data = {2, 3, 4, 5, 6};
    std::vector<double> raw_data(t_data.size());
    for (std::size_t i = 0; i < t_data.size(); ++i)
        raw_data[i] = YeoJohnson::inverse_transform(t_data[i], lambda);
    ARIMA m1(make_daily(raw_data), 1, 1, 1, true);
    m1.set_transform_type(Transform::YeoJohnson);
    m1.set_transform_parameters(lambda, std::numeric_limits<double>::quiet_NaN());
    m1.set_parameter_values({1.1, 0.4, -0.25, 0.7});

    std::vector<double> exp_t(8);
    exp_t[0] = t_data[0];
    for (std::size_t i = 1; i < exp_t.size(); ++i) exp_t[i] = exp_t[i - 1] + arima_model_scale[i - 1];
    auto g1 = m1.generate_random_values(8, 13581);
    for (std::size_t i = 0; i < exp_t.size(); ++i)
        CHECK_NEAR(g1[i], YeoJohnson::inverse_transform(exp_t[i], lambda), 1e-12);

    // d=2 observed vs zero anchors.
    ARIMA att(make_daily({4.0, 7.0, 12.0, 19.0, 28.0}), 0, 2, 0, true);
    att.set_parameter_values({0.5, 1.0});
    ARIMA unatt;
    unatt.set_p_order(0);
    unatt.set_d_order(2);
    unatt.set_q_order(0);
    unatt.set_include_intercept(true);
    unatt.set_parameter_values({0.5, 1.0});
    auto ga = att.generate_random_values(7, 24680);
    auto gu = unatt.generate_random_values(7, 24680);
    for (int i = 0; i < 7; ++i)
        CHECK_NEAR(ga[static_cast<std::size_t>(i)] - gu[static_cast<std::size_t>(i)],
                   4.0 + 3.0 * i, 1e-12);

    // sample_size <= d returns requested anchors after inverse transform.
    std::vector<double> raw_exp = {std::exp(2.0), std::exp(3.0), std::exp(4.0)};
    ARIMA log_att(make_daily(raw_exp), 0, 2, 0, true);
    log_att.set_transform_type(Transform::Logarithmic);
    log_att.set_parameter_values({0.5, 1.0});
    auto la1 = log_att.generate_random_values(1, 9876);
    auto la2 = log_att.generate_random_values(2, 9876);
    CHECK_EQ(la1.size(), 1u);
    CHECK_NEAR(la1[0], raw_exp[0], 1e-12);
    CHECK_EQ(la2.size(), 2u);
    CHECK_NEAR(la2[0], raw_exp[0], 1e-12);
    CHECK_NEAR(la2[1], raw_exp[1], 1e-12);

    ARIMA log_unatt;
    log_unatt.set_p_order(0);
    log_unatt.set_d_order(2);
    log_unatt.set_q_order(0);
    log_unatt.set_include_intercept(true);
    log_unatt.set_transform_type(Transform::Logarithmic);
    log_unatt.set_parameter_values({0.5, 1.0});
    auto lu2 = log_unatt.generate_random_values(2, 9876);
    CHECK_NEAR(lu2[0], 1.0, 1e-12);
    CHECK_NEAR(lu2[1], 1.0, 1e-12);
}

}  // namespace v201_arima

int main() {
    test_arima_constructors();
    test_arima_properties();
    test_arima_set_default_parameters();
    test_arima_log_likelihood();
    test_arima_predict();
    test_arima_generate_random_values();
    test_arima_stationarity_invertibility();
    test_arima_validate();
    test_arima_transform_lambda_failure();
    test_arima_set_parameter_values();
    test_arima_engineering_and_edges();
    test_arima_dorder();
    test_arima_transform_training_jeffreys();

    test_arima_new_series_resets_training_split();
    test_arima_irregular_interval_validate();

    test_arima_p4_fixed_param_oracles();

    // v2.0.1 regressions.
    v201_arima::test_prediction_integrator_unit();
    v201_arima::test_arima_default_training_window();
    v201_arima::test_arima_conditional_likelihood_and_empty_sum();
    v201_arima::test_arima_transform_state_pointwise_jacobian_and_clone();
    v201_arima::test_arima_invalid_scale_and_prior_metadata();
    v201_arima::test_arima_prediction_reintegration_and_guards();
    v201_arima::test_arima_generation_integration_and_transform();

    return chtest::summary("arima");
}
