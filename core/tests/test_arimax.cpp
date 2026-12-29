// T3 support ctest (C++-only): the ARIMAX TimeSeries model -- the richest ModelBase family in
// the TimeSeries slice (ARIMA differenced+transformed mean PLUS an inline polynomial trend, an
// inline Fourier seasonality term, and exogenous covariate regression). Its full-fit likelihood
// / MLE / MAP / posterior oracles come from the P4 dotnet emitter, NOT T3, so this file
// transcribes only the STRUCTURAL / DETERMINISM / TRIVIALLY-ANALYTIC assertions (internal
// support test territory -- hardcoded oracles are correct here; public-API oracle values stay
// in fixtures/).
//
// Structural oracles transcribed (values unaltered where they exist) from
//   upstream/RMC-BestFit/src/RMC.BestFit.Tests/TimeSeriesModels/ARIMAXTests.cs @ fc28c0c
//
// The C# fixtures draw their data from System.Random (a .NET LCG, not the ported Mersenne
// Twister), so the exact data VALUES are unreproducible in C++. This file regenerates
// structurally-equivalent data (same AR(1)+trend / monthly seasonal+trend shapes, ported
// bit-exact MersenneTwister, positive mean ~1000 so the log/Box-Cox transforms are well
// defined), then applies the same STRUCTURAL assertions (parameter counts/names/bounds,
// finiteness, sentinels, differencing/seasonality/trend layout, seeded-stream determinism,
// validation outcomes). No data-value oracle is claimed for the generated fixtures.
//
// Skipped C# test methods (see task-T3-report.md for the full list + reasons):
//   - XML tests (Test_Constructor_XElement_RestoresModel, Test_ToXElement_*,
//     Test_RoundTrip_PreservesAllProperties, Test_CovariateExtension_XmlSerialization):
//     XML is a project-wide non-port.
//   - Clone tests (Test_Clone_*): the C++ core has no virtual IModel::Clone (see model_base.hpp);
//     no fit path in T3 needs a clone, so clone() is omitted (T1 / T2 / S4 precedent).
//   - Test_SetParameterValues_NullParameters_ThrowsException: VACUOUS (const-ref vector; no null).
//   - Test_Predict_ExplicitForecastCovariates_OverridesExtensionSetting /
//     Test_GenerateRandomValues_ExplicitCovariates_OverridesExtensionSetting: the ported
//     predict/generate entry points take no explicit forecast-covariate argument (no caller in
//     scope supplies one), so there is no override to test. The other five CovariateExtension
//     tests, skipped through P5 with the container they needed, ARE transcribed -- see
//     "P6: the covariate forecast-tail extension" at the end of this file.
//
// P4 landed (see test_arimax_p4_fixed_param_oracles below + fixtures/estimation/*):
//   - exact ARIMAX DataLogLikelihood + Residuals at fixed parameters (intercept + linear trend +
//     AR(1)), dumped from the real RMC.BestFit via the dotnet emitter and asserted here (route b,
//     C++-only, 1e-9 abs);
//   - the exact MLE fit (parameters, log-likelihood, AIC) and the seeded cross-language
//     GenerateRandomValues draw are oracle-verified against the real C# in
//     time_series_arimax_smoke.json.
// Still deferred (severable follow-up): exact Residuals under the seasonality / covariate /
//   Transform / differencing configs and exact Predict() forecast values.
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/models/support/model_base.hpp"
#include "corehydro/models/support/prior_component.hpp"
#include "corehydro/models/support/simulatable.hpp"
#include "corehydro/models/time_series/arimax.hpp"
#include "corehydro/models/time_series/transform_type.hpp"
#include "corehydro/numerics/data/box_cox.hpp"
#include "corehydro/numerics/data/time_series/time_series.hpp"
#include "corehydro/numerics/data/yeo_johnson.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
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



using corehydro::models::ARIMAX;
using corehydro::models::Transform;
using corehydro::numerics::data::TimeInterval;
using corehydro::numerics::data::TimeSeries;
using corehydro::numerics::sampling::MersenneTwister;

// Compile-time mirror of Model_InheritsFromModelBase / Model_ImplementsISimulatable.
static_assert(std::is_base_of<corehydro::models::ModelBase, ARIMAX>::value,
              "ARIMAX must derive from ModelBase");
static_assert(std::is_base_of<corehydro::models::ISimulatable<std::vector<double>>, ARIMAX>::value,
              "ARIMAX must implement ISimulatable<std::vector<double>>");

// ---- Test-data helpers (mirror the C# private fixtures; data regenerated with the ported RNG) ----

// 60 annual observations, AR(1)-with-trend, positive mean ~1000 (mirrors CreateSampleTimeSeries).
TimeSeries make_sample_series() {
    TimeSeries ts(TimeInterval::OneYear, kT0, t0_plus(59, TimeInterval::OneYear));
    MersenneTwister rng(12345);
    const double mean = 1000.0, phi = 0.6, sigma = 100.0, trend_slope = 5.0;
    double prev = mean;
    for (int i = 0; i < ts.count(); ++i) {
        double innovation = rng.next_double() * 2.0 - 1.0;
        double trend = trend_slope * i;
        double value = mean + trend + phi * (prev - mean - trend_slope * (i - 1)) + sigma * innovation;
        ts[i].set_value(value);
        prev = value;
    }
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

// 15 annual observations, deterministic 100 + 10i (mirrors CreateShortTimeSeries).
TimeSeries make_short_series() {
    TimeSeries ts(TimeInterval::OneYear, kT0, t0_plus(14, TimeInterval::OneYear));
    for (int i = 0; i < ts.count(); ++i) ts[i].set_value(100.0 + i * 10.0);
    return ts;
}

// Covariate aligned to the target series (mirrors CreateCovariateTimeSeries).
TimeSeries make_covariate_series(const TimeSeries& target) {
    TimeSeries ts(target.time_interval(), kT0,
                  t0_plus(target.count() - 1, target.time_interval()));
    MersenneTwister rng(67890);
    for (int i = 0; i < ts.count(); ++i)
        ts[i].set_value(0.5 * target[i].value() + rng.next_double() * 50.0);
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

void test_arimax_constructors() {
    ARIMAX empty;
    CHECK_EQ(empty.ar_order_p(), 1);
    CHECK_EQ(empty.diff_order_d(), 0);
    CHECK_EQ(empty.ma_order_q(), 0);
    CHECK_TRUE(empty.include_intercept());

    TimeSeries ts = make_sample_series();
    ARIMAX m(ts);
    CHECK_EQ(m.time_series().count(), ts.count());  // adapted AreSame -> structural equality
    CHECK_EQ(m.ar_order_p(), 1);
}

// ============================ Properties ============================

void test_arimax_properties() {
    TimeSeries ts = make_sample_series();

    ARIMAX m;
    m.set_time_series(ts);
    CHECK_EQ(m.time_series().count(), ts.count());

    ARIMAX mp(ts);
    mp.set_ar_order_p(3);
    CHECK_EQ(mp.ar_order_p(), 3);

    ARIMAX mq(ts);
    mq.set_ma_order_q(2);
    CHECK_EQ(mq.ma_order_q(), 2);

    ARIMAX md(ts);
    md.set_diff_order_d(1);
    CHECK_EQ(md.diff_order_d(), 1);

    ARIMAX mx(ts);
    mx.set_x_order_b(2);
    CHECK_EQ(mx.x_order_b(), 2);

    ARIMAX mi(ts);
    mi.set_include_intercept(false);
    CHECK_TRUE(!mi.include_intercept());

    ARIMAX mtr(ts);
    mtr.set_trend_type(ARIMAX::Trend::Quadratic);
    CHECK_TRUE(mtr.trend_type() == ARIMAX::Trend::Quadratic);

    TimeSeries monthly = make_monthly_series();
    ARIMAX ms(monthly);
    ms.set_include_seasonality(true);
    CHECK_TRUE(ms.include_seasonality());

    ARIMAX mt(ts);
    mt.set_transform_type(Transform::Logarithmic);
    CHECK_TRUE(mt.transform_type() == Transform::Logarithmic);
}

// ============================ Parameter layout ============================

void test_arimax_number_of_parameters() {
    TimeSeries ts = make_sample_series();

    // AR(1) with intercept: mu + phi + sigma = 3.
    ARIMAX ar1(ts);
    ar1.set_ar_order_p(1);
    ar1.set_ma_order_q(0);
    ar1.set_trend_type(ARIMAX::Trend::None);
    ar1.set_include_seasonality(false);
    CHECK_EQ(ar1.number_of_parameters(), 3);

    // ARMA(1,1) with intercept: mu + phi + theta + sigma = 4.
    ARIMAX arma11(ts);
    arma11.set_ar_order_p(1);
    arma11.set_ma_order_q(1);
    arma11.set_trend_type(ARIMAX::Trend::None);
    CHECK_EQ(arma11.number_of_parameters(), 4);

    // AR(1) + linear trend: mu + gamma + phi + sigma = 4.
    ARIMAX lin(ts);
    lin.set_ar_order_p(1);
    lin.set_ma_order_q(0);
    lin.set_trend_type(ARIMAX::Trend::Linear);
    CHECK_EQ(lin.number_of_parameters(), 4);

    // AR(1) + quadratic trend: mu + gamma1 + gamma2 + phi + sigma = 5.
    ARIMAX quad(ts);
    quad.set_ar_order_p(1);
    quad.set_ma_order_q(0);
    quad.set_trend_type(ARIMAX::Trend::Quadratic);
    CHECK_EQ(quad.number_of_parameters(), 5);

    // Trend increments: +1 linear, +2 quadratic, +3 cubic.
    ARIMAX tr(ts);
    tr.set_trend_type(ARIMAX::Trend::None);
    int base = tr.number_of_parameters();
    tr.set_trend_type(ARIMAX::Trend::Linear);
    CHECK_EQ(tr.number_of_parameters(), base + 1);
    tr.set_trend_type(ARIMAX::Trend::None);
    tr.set_trend_type(ARIMAX::Trend::Quadratic);
    CHECK_EQ(tr.number_of_parameters(), base + 2);
    tr.set_trend_type(ARIMAX::Trend::None);
    tr.set_trend_type(ARIMAX::Trend::Cubic);
    CHECK_EQ(tr.number_of_parameters(), base + 3);

    // Seasonality adds a sin/cos Fourier pair.
    TimeSeries monthly = make_monthly_series();
    ARIMAX seas(monthly);
    seas.set_include_seasonality(false);
    int base_s = seas.number_of_parameters();
    seas.set_include_seasonality(true);
    CHECK_TRUE(seas.number_of_parameters() > base_s);

    // Removing the intercept drops exactly one parameter.
    ARIMAX ni(ts);
    ni.set_include_intercept(false);
    int without = ni.number_of_parameters();
    ni.set_include_intercept(true);
    CHECK_EQ(ni.number_of_parameters(), without + 1);
}

void test_arimax_parameter_names_bounds() {
    TimeSeries ts = make_sample_series();

    ARIMAX m(ts);
    m.set_ar_order_p(2);
    m.set_ma_order_q(1);
    m.set_trend_type(ARIMAX::Trend::None);
    // Layout: Intercept, AR1, AR2, MA1, Scale.
    CHECK_TRUE(m.parameters()[0].name().find("Intercept") != std::string::npos);
    CHECK_TRUE(m.parameters()[1].name().find("AR") != std::string::npos);
    CHECK_TRUE(m.parameters()[2].name().find("AR") != std::string::npos);
    CHECK_TRUE(m.parameters()[3].name().find("MA") != std::string::npos);
    CHECK_TRUE(m.parameters().back().name().find("Scale") != std::string::npos);

    // AR coefficient bounds [-2, 2] (index 1, after intercept).
    CHECK_NEAR(m.parameters()[1].lower_bound(), -2.0, 0.0);
    CHECK_NEAR(m.parameters()[1].upper_bound(), 2.0, 0.0);

    // Scale is positive with a strictly positive lower bound (last parameter).
    const auto& scale = m.parameters().back();
    CHECK_TRUE(scale.is_positive());
    CHECK_TRUE(scale.lower_bound() > 0.0);

    // Trend / seasonality parameter names.
    ARIMAX tr(ts);
    tr.set_trend_type(ARIMAX::Trend::Linear);
    CHECK_TRUE(tr.parameters()[1].name().find("Trend") != std::string::npos);

    TimeSeries monthly = make_monthly_series();
    ARIMAX seas(monthly);
    seas.set_include_seasonality(true);
    bool has_seasonality = false;
    for (const auto& p : seas.parameters())
        if (p.name().find("Seasonality") != std::string::npos) has_seasonality = true;
    CHECK_TRUE(has_seasonality);
}

// ============================ SetParameterValues ============================

void test_arimax_set_parameter_values() {
    TimeSeries ts = make_sample_series();
    ARIMAX m(ts);
    m.set_ar_order_p(1);
    m.set_ma_order_q(0);
    m.set_trend_type(ARIMAX::Trend::None);

    std::vector<double> nv = {1000.0, 0.5, 50.0};
    m.set_parameter_values(nv);
    CHECK_NEAR(m.parameters()[0].value(), 1000.0, 0.0);
    CHECK_NEAR(m.parameters()[1].value(), 0.5, 0.0);
    CHECK_NEAR(m.parameters()[2].value(), 50.0, 0.0);

    CHECK_THROWS(m.set_parameter_values(std::vector<double>{1.0}));
}

// ============================ LogLikelihood ============================

void test_arimax_log_likelihood() {
    TimeSeries ts = make_sample_series();

    ARIMAX m(ts);
    auto p = m.parameter_values();
    double d = m.data_log_likelihood(p);
    CHECK_TRUE(!std::isnan(d));
    CHECK_TRUE(!(std::isinf(d) && d > 0.0));  // not +inf

    // With a linear trend, still finite (not NaN).
    ARIMAX tr(ts);
    tr.set_trend_type(ARIMAX::Trend::Linear);
    auto ptr = tr.parameter_values();
    CHECK_TRUE(!std::isnan(tr.data_log_likelihood(ptr)));

    // ARMA(2,1) finite.
    ARIMAX a21(ts);
    a21.set_ar_order_p(2);
    a21.set_ma_order_q(1);
    auto p21 = a21.parameter_values();
    CHECK_TRUE(!std::isnan(a21.data_log_likelihood(p21)));

    // Null time series -> DataLogLikelihood is -inf (v2.0.1; was 0.0 in v2.0.0).
    ARIMAX nullm;
    auto pnull = nullm.parameter_values();
    double rn = nullm.data_log_likelihood(pnull);
    CHECK_TRUE(rn == -std::numeric_limits<double>::infinity());

    // Prior finite.
    double pr = m.prior_log_likelihood(p);
    CHECK_TRUE(!std::isnan(pr));
    CHECK_TRUE(!(std::isinf(pr) && pr > 0.0));

    // Pointwise: positive count not exceeding the series length.
    ARIMAX ap(ts);
    ap.set_ar_order_p(2);
    auto pap = ap.parameter_values();
    auto pw = ap.pointwise_data_log_likelihood(pap);
    CHECK_TRUE(static_cast<int>(pw.size()) > 0);
    CHECK_TRUE(static_cast<int>(pw.size()) <= ts.count());

    // Sum of pointwise == total data log-likelihood.
    auto pws = m.pointwise_data_log_likelihood(p);
    double sum = 0.0;
    for (double v : pws) sum += v;
    CHECK_NEAR(sum, m.data_log_likelihood(p), 1e-6);

    // Components all Exact.
    auto comps = m.pointwise_data_log_likelihood_components(p);
    for (const auto& c : comps)
        CHECK_TRUE(c.type() == corehydro::models::DataComponentType::Exact);
}

// ============================ Predict ============================

void test_arimax_predict() {
    TimeSeries ts = make_sample_series();

    ARIMAX m(ts);
    auto p = m.parameter_values();

    auto r0 = m.predict_components(p);
    CHECK_TRUE(r0.y.size() > 0);
    CHECK_TRUE(static_cast<int>(r0.y.size()) >= m.training_time_steps());

    // Same-seed reproducible.
    auto s1 = m.predict_components(p, 0, 12345).y;
    auto s2 = m.predict_components(p, 0, 12345).y;
    for (std::size_t i = 0; i < s1.size(); ++i) CHECK_NEAR(s1[i], s2[i], 1e-10);

    // All tuple components present with equal length.
    ARIMAX m11(ts);
    m11.set_ar_order_p(1);
    m11.set_ma_order_q(1);
    auto p11 = m11.parameter_values();
    auto rc = m11.predict_components(p11);
    std::size_t n = rc.y.size();
    CHECK_EQ(rc.intercept_part.size(), n);
    CHECK_EQ(rc.trend_part.size(), n);
    CHECK_EQ(rc.seasonality_part.size(), n);
    CHECK_EQ(rc.covariate_part.size(), n);
    CHECK_EQ(rc.ar_part.size(), n);
    CHECK_EQ(rc.ma_part.size(), n);
}

// ============================ GenerateRandomValues ============================

void test_arimax_generate_random_values() {
    TimeSeries ts = make_sample_series();
    ARIMAX m(ts);

    CHECK_EQ(static_cast<int>(m.generate_random_values(100, 12345).size()), 100);

    auto g1 = m.generate_random_values(50, 12345);
    auto g2 = m.generate_random_values(50, 12345);
    for (std::size_t i = 0; i < g1.size(); ++i) CHECK_NEAR(g1[i], g2[i], 1e-10);

    // Different seeds diverge somewhere.
    auto d1 = m.generate_random_values(50, 12345);
    auto d2 = m.generate_random_values(50, 54321);
    bool any_diff = false;
    for (std::size_t i = 0; i < d1.size(); ++i)
        if (std::fabs(d1[i] - d2[i]) > 1e-10) any_diff = true;
    CHECK_TRUE(any_diff);

    CHECK_THROWS(m.generate_random_values(0, 12345));
}

// ============================ Validation ============================

void test_arimax_validate() {
    TimeSeries ts = make_sample_series();

    ARIMAX valid(ts);
    CHECK_TRUE(valid.validate().is_valid);

    ARIMAX nullm;
    auto rn = nullm.validate();
    CHECK_TRUE(!rn.is_valid);
    CHECK_TRUE(messages_contain(rn, "Time series"));

    TimeSeries tiny = make_tiny_series();
    auto rs = ARIMAX(tiny).validate();
    CHECK_TRUE(!rs.is_valid);
    CHECK_TRUE(messages_contain(rs, "10 observations"));

    // 15-obs short series with AR(3): default training window needs 3 + 5 + 10 = 18 > 15 -> invalid
    // (matches v2.0.1 ARIMAXTests.cs Test_ARIMAX_ShortTimeSeries_FailsValidation).
    TimeSeries shortts = make_short_series();
    ARIMAX short_ar3(shortts);
    short_ar3.set_ar_order_p(3);
    auto rsh = short_ar3.validate();
    CHECK_TRUE(!rsh.is_valid);
    CHECK_TRUE(messages_contain(rsh, "needs at least 18 training steps"));

    // Bad AR order.
    ARIMAX bp(ts);
    bp.set_ar_order_p(-1);
    CHECK_TRUE(!bp.validate().is_valid);

    // Non-stationary AR parameters produce a warning mentioning "stationarity".
    ARIMAX ns(ts);
    ns.set_ar_order_p(1);
    int idx = ns.include_intercept() ? 1 : 0;
    ns.parameters()[idx].set_value(1.5);
    CHECK_TRUE(messages_contain(ns.validate(), "stationarity"));
}

// Transcribes ARIMAXTests.cs's Test_{BoxCoxTransform,YeoJohnsonTransform}Transform_
// LambdaFitFailure_ReturnsValidationError (BestFit v2.0.0, f140c4d).
void test_arimax_transform_lambda_failure() {
    ARIMAX bc(make_box_cox_lambda_failure_series());
    bc.set_transform_type(Transform::BoxCox);
    auto rbc = bc.validate();
    CHECK_TRUE(!rbc.is_valid);
    CHECK_TRUE(messages_contain(rbc, "Box-Cox lambda estimation failed"));

    ARIMAX yj(make_yeo_johnson_lambda_failure_series());
    yj.set_transform_type(Transform::YeoJohnson);
    auto ryj = yj.validate();
    CHECK_TRUE(!ryj.is_valid);
    CHECK_TRUE(messages_contain(ryj, "Yeo-Johnson lambda estimation failed"));
}

// ============================ Trend / seasonality / differencing / transform ============================

void test_arimax_trend_seasonality_diff_transform() {
    TimeSeries ts = make_sample_series();

    // Streamflow with AR(1) + linear trend: valid + DataLL not -inf.
    ARIMAX sp(ts);
    sp.set_ar_order_p(1);
    sp.set_trend_type(ARIMAX::Trend::Linear);
    CHECK_TRUE(sp.validate().is_valid);
    auto psp = sp.parameter_values();
    double dsp = sp.data_log_likelihood(psp);
    CHECK_TRUE(!(std::isinf(dsp) && dsp < 0.0));

    // Monthly with AR(1) + seasonality: valid + DataLL finite.
    TimeSeries monthly = make_monthly_series();
    ARIMAX ms(monthly);
    ms.set_ar_order_p(1);
    ms.set_include_seasonality(true);
    CHECK_TRUE(ms.validate().is_valid);
    auto pms = ms.parameter_values();
    CHECK_TRUE(!std::isnan(ms.data_log_likelihood(pms)));

    // ARIMA(1,1,1) valid.
    ARIMAX a111(ts);
    a111.set_ar_order_p(1);
    a111.set_diff_order_d(1);
    a111.set_ma_order_q(1);
    CHECK_TRUE(a111.validate().is_valid);

    // First / second differencing: DataLL not NaN.
    ARIMAX d1(ts);
    d1.set_diff_order_d(1);
    auto pd1 = d1.parameter_values();
    CHECK_TRUE(!std::isnan(d1.data_log_likelihood(pd1)));

    ARIMAX d2(ts);
    d2.set_diff_order_d(2);
    auto pd2 = d2.parameter_values();
    CHECK_TRUE(!std::isnan(d2.data_log_likelihood(pd2)));

    // Log transform: DataLL not NaN.
    ARIMAX lt(ts);
    lt.set_transform_type(Transform::Logarithmic);
    auto plt = lt.parameter_values();
    CHECK_TRUE(!std::isnan(lt.data_log_likelihood(plt)));

    // No transform: DataLL not NaN.
    ARIMAX nt(ts);
    nt.set_transform_type(Transform::None);
    auto pnt = nt.parameter_values();
    CHECK_TRUE(!std::isnan(nt.data_log_likelihood(pnt)));

    // High orders can be set.
    ARIMAX ho(ts);
    ho.set_ar_order_p(5);
    ho.set_ma_order_q(3);
    CHECK_EQ(ho.ar_order_p(), 5);
    CHECK_EQ(ho.ma_order_q(), 3);
}

// ============================ Covariates ============================

void test_arimax_covariates() {
    TimeSeries ts = make_sample_series();

    ARIMAX m(ts);
    m.set_ar_order_p(1);
    m.set_ma_order_q(0);
    m.set_x_order_b(0);
    m.set_use_default_training_steps(false);
    m.set_training_time_steps(ts.count());
    m.set_default_parameters();
    int base = m.number_of_parameters();

    TimeSeries cov = make_covariate_series(ts);
    m.set_covariates(std::vector<TimeSeries>{cov});
    CHECK_TRUE(m.number_of_parameters() > base);

    // DataLogLikelihood remains finite after attaching a covariate.
    auto p = m.parameter_values();
    double d = m.data_log_likelihood(p);
    CHECK_TRUE(!std::isnan(d));
    CHECK_TRUE(!(std::isinf(d) && d > 0.0));
}

// P4 oracles (route b): exact fixed-parameter DataLogLikelihood + Residuals dumped from the REAL
// RMC.BestFit ARIMAX via tools/oracle_emitter (Numerics @ a2c4dbf, RMC-BestFit @ fc28c0c) on the
// shared 20-point fixture series. Deterministic (no fit) -> hardcoded C++-only oracles at 1e-9 abs.
// The exact MLE fit + seeded draw are oracle-verified cross-language in
// fixtures/estimation/time_series_arimax_smoke.json.
void test_arimax_p4_fixed_param_oracles() {
    // ARIMAX(1,0,0)+intercept+linear trend, params [intercept, trend, phi1, sigma] =
    // [10.9, 0.05, 0.3, 1.0]; v2.0.1 changed the default window on 20 points from 30 (effective 20)
    // to 16, so pin full-20-point training to retain these fixed-param oracles.
    TimeSeries series(TimeInterval::OneDay, kT0,
                      std::vector<double>{10.2, 11.5, 9.8, 12.1, 13.4, 11.9, 10.6, 12.8, 14.0,
                                          13.1, 11.7, 12.5, 13.9, 15.2, 14.1, 12.9, 13.6, 15.0,
                                          16.2, 14.8});
    ARIMAX arimax(series);
    arimax.set_use_default_training_steps(false);
    arimax.set_training_time_steps(20);
    arimax.set_transform_type(Transform::None);
    arimax.set_include_intercept(true);
    arimax.set_trend_type(ARIMAX::Trend::Linear);
    arimax.set_ar_order_p(1);
    arimax.set_diff_order_d(0);
    arimax.set_ma_order_q(0);
    arimax.set_x_order_b(0);
    std::vector<double> p{10.9, 0.05, 0.3, 1.0};
    CHECK_NEAR(arimax.data_log_likelihood(p), -46.43434463088877, 1e-9);
    std::vector<double> res = arimax.residuals(p);
    CHECK_NEAR(res[0], 0.0, 1e-9);
    CHECK_NEAR(res[7], 1.7300000000000004, 1e-9);
}

// v2.0.0 ResetDefaultTrainingStepsForNewTimeSeries (ARIMAX.cs:591). Transcribed from the new
// TimeSeries_NewSeries_ResetsTrainingSplitToDefault regression test (which uses exactly this
// original/replacement pair): attaching a DIFFERENT response series discards the manual
// training-window edit and restores floor(0.8 * count) = 192 for the 240-observation monthly
// replacement. The manual window (40) is the C# test's own value and is not the new default.
void test_arimax_new_series_resets_training_split() {
    TimeSeries original = make_sample_series();      // 60 annual obs
    TimeSeries replacement = make_monthly_series();  // 240 monthly obs
    TimeSeries empty(TimeInterval::OneYear);

    ARIMAX m(original);
    m.set_use_default_training_steps(false);
    m.set_training_time_steps(40);
    CHECK_EQ(m.training_time_steps(), 40);
    m.set_time_series(replacement);
    CHECK_TRUE(m.use_default_training_steps());
    CHECK_EQ(m.training_time_steps(), 192);

    // Empty-series arm: attaching a series with no observations zeroes the window. Default
    // flat priors are turned OFF first only to keep the assertion on the reset itself -- the
    // trailing SetDefaultParameters call indexes the STALE differenced series at
    // TrainingTimeSteps-1 == -1, which is an IndexOutOfRangeException in C# and UB here (a
    // pre-existing shared hazard on a path the C# regression suite never drives).
    ARIMAX me(original);
    me.set_use_default_flat_priors(false);
    me.set_use_default_training_steps(false);
    me.set_training_time_steps(40);
    me.set_time_series(empty);
    CHECK_TRUE(me.use_default_training_steps());
    CHECK_EQ(me.training_time_steps(), 0);
}

// Task 21 review item 1: the empty-series path with default flat priors LEFT ON -- the arm the
// other empty-series blocks in this file deliberately dodge.
// reset_default_training_steps_for_new_time_series() zeroes TrainingTimeSteps while the STALE
// differenced series survives, so the trailing set_default_parameters() reaches the trend-scale
// block with last_idx = min(TrainingTimeSteps - 1, count - 1) = min(-1, count - 1) = -1.
// TimeSeries::operator[] is unchecked, so before the clamp that read ordinates_[SIZE_MAX] --
// undefined behavior, and this test aborted (exit 139) rather than failing an assertion. C#
// raises IndexOutOfRangeException on the same expression (ARIMAX.cs:929). With the clamp the call
// simply completes with a zeroed training window; see the divergence note at the clamp.
void test_arimax_empty_series_with_default_priors_is_index_safe() {
    ARIMAX m(make_sample_series());
    CHECK_TRUE(m.use_default_flat_priors());  // deliberately NOT disabled -- that is the point
    m.set_time_series(TimeSeries(TimeInterval::OneYear));
    CHECK_TRUE(m.use_default_training_steps());
    CHECK_EQ(m.training_time_steps(), 0);

    // Trend ON drives the clamped index all the way through the delta1/delta2/delta3 trend-parameter
    // scales, the only consumer of the clamped read.
    ARIMAX t(make_sample_series());
    t.set_trend_type(ARIMAX::Trend::Linear);
    t.set_time_series(TimeSeries(TimeInterval::OneYear));
    CHECK_EQ(t.training_time_steps(), 0);

    // A manual window on top of the same path (use_default_training_steps false -> reset forces it
    // back on and zeroes the window), still with default flat priors on.
    ARIMAX u(make_sample_series());
    u.set_use_default_training_steps(false);
    u.set_training_time_steps(40);
    u.set_time_series(TimeSeries(TimeInterval::OneYear));
    CHECK_TRUE(u.use_default_training_steps());
    CHECK_EQ(u.training_time_steps(), 0);
}

// v2.0.0 InferSeasonalPeriod: the OneYear cycle length changed 1 -> 10 (ARIMAX.cs:880), so annual
// records now carry a DECADAL Fourier cycle instead of a degenerate one-step cycle. Transcribed
// from the new MonthlyTimeSeries_SeasonalPeriod_IsTwelve / AnnualTimeSeries_SeasonalPeriod_IsTen /
// AnnualSeasonality_FourierTerms_AreNonDegenerate regression tests. At the old S = 1 the Fourier
// pair collapses (sin(2*pi*t) == 0, cos(2*pi*t) == 1 at integer t), so the seasonality part is
// flat and the range check below fails -- that is the RED/GREEN discriminator.
void test_arimax_annual_seasonal_period() {
    CHECK_EQ(ARIMAX(make_monthly_series()).seasonal_period(), 12);
    CHECK_EQ(ARIMAX(make_sample_series()).seasonal_period(), 10);

    ARIMAX annual(make_sample_series());
    annual.set_include_seasonality(true);
    std::vector<double> p = annual.parameter_values();
    int sin_index = -1, cos_index = -1;
    for (std::size_t i = 0; i < annual.parameters().size(); ++i) {
        const std::string& name = annual.parameters()[i].name();
        if (name.rfind("Seasonality Sin", 0) == 0) sin_index = static_cast<int>(i);
        if (name.rfind("Seasonality Cos", 0) == 0) cos_index = static_cast<int>(i);
    }
    CHECK_TRUE(sin_index >= 0 && cos_index >= 0);
    p[static_cast<std::size_t>(sin_index)] = 1.0;
    p[static_cast<std::size_t>(cos_index)] = 0.0;

    ARIMAX::PredictResult result = annual.predict_components(p, 0, -1);
    double lo = result.seasonality_part[0], hi = result.seasonality_part[0];
    for (int t = 0; t < 10; ++t) {
        lo = std::min(lo, result.seasonality_part[static_cast<std::size_t>(t)]);
        hi = std::max(hi, result.seasonality_part[static_cast<std::size_t>(t)]);
    }
    CHECK_TRUE(hi - lo > 1.0);
}

// v2.0.0 TimeInterval.Irregular Validate guard (ARIMAX.cs:2016). Transcribed from the new
// Test_Validate_IrregularTimeSeries_ReturnsFalse regression test; the cross-language oracle lives
// in fixtures/estimation/time_series_irregular_interval.json.
void test_arimax_irregular_interval_validate() {
    // C# `new TimeSeries(TimeInterval.Irregular)` + Add: the (interval, start, end) ctor
    // rejects Irregular in BOTH C# and this port, so build it ordinate-by-ordinate with the
    // C# test's own i*i+1 index spacing.
    TimeSeries irregular(TimeInterval::Irregular);
    for (int i = 0; i < 50; ++i)
        irregular.add(TimeSeries::Ordinate(kT0.add_days(static_cast<double>(i) * i + 1), i + 1.0));

    auto r = ARIMAX(irregular).validate();
    CHECK_TRUE(!r.is_valid);
    CHECK_TRUE(messages_contain(r, "regular time interval"));

    CHECK_TRUE(ARIMAX(make_sample_series()).validate().is_valid);
}

// ===================== P6: the covariate forecast-tail extension =====================
// The five CovariateExtension tests that could not run through P5, transcribed from
// src/RMC.BestFit.Tests/TimeSeriesModels/ARIMAXTests.cs @ c2e6192.
//
// DEVIATION, documented: the C# fixtures build their response series with
// `new Random(i).NextDouble()`, a .NET LCG with no ported equivalent, so this uses the ported
// MersenneTwister for that noise instead. Every assertion in these five tests is structural (a
// length, a non-zero covariate effect, a throw), so the substitution costs nothing; the covariate
// series itself is deterministic in the C# and is transcribed exactly.
namespace p6_covariate_extension {

using corehydro::numerics::data::DateTime;
using corehydro::numerics::data::TimeInterval;

ARIMAX build(ARIMAX::CovariateExtensionMethod extension) {
    corehydro::numerics::sampling::MersenneTwister rng(7);
    std::vector<double> values(100);
    for (int i = 0; i < 100; ++i) values[static_cast<std::size_t>(i)] = 50.0 + i * 0.1 + rng.next_double() * 5;
    std::vector<double> cov_values(100);
    for (int i = 0; i < 100; ++i) cov_values[static_cast<std::size_t>(i)] = 10.0 + i * 0.5;

    TimeSeries ts(TimeInterval::OneMonth, DateTime(2000, 1, 1), values);
    TimeSeries covariate(TimeInterval::OneMonth, DateTime(2000, 1, 1), cov_values);

    ARIMAX model(ts);
    model.set_include_intercept(true);
    model.set_ar_order_p(1);
    model.set_ma_order_q(0);
    model.set_use_default_training_steps(false);
    model.set_covariate_extension(extension);
    model.set_training_time_steps(100);
    model.set_covariates({covariate});
    model.set_default_parameters();
    model.set_parameter_values({50.0, 0.1, 0.5, 1.0});   // mu, beta, phi, sigma
    return model;
}

std::vector<double> parameter_values(const ARIMAX& model) {
    std::vector<double> p;
    for (const auto& param : model.parameters()) p.push_back(param.value());
    return p;
}

// C# Test_Predict_CovariateExtensionNone_ThrowsWhenInsufficient.
void test_predict_extension_none_throws_when_insufficient() {
    ARIMAX model = build(ARIMAX::CovariateExtensionMethod::None);
    CHECK_THROWS(model.predict_components(parameter_values(model), 10));
    CHECK_THROWS_MSG(model.predict_components(parameter_values(model), 10), "are required");
}

// C# Test_Predict_CovariateExtensionBlockBootstrap_ExtendsCovariates and
// Test_Predict_CovariateExtensionKNN_ExtendsCovariates.
void test_predict_extension_extends_covariates() {
    for (auto extension : {ARIMAX::CovariateExtensionMethod::BlockBootstrap,
                           ARIMAX::CovariateExtensionMethod::KNN}) {
        ARIMAX model = build(extension);
        auto result = model.predict_components(parameter_values(model), 20, 12345);
        CHECK_EQ(static_cast<int>(result.y.size()), 120);
        bool any_nonzero = false;
        for (std::size_t i = 100; i < result.covariate_part.size(); ++i)
            if (result.covariate_part[i] != 0) any_nonzero = true;
        CHECK_TRUE(any_nonzero);

        // corehydro supplement: the OBSERVED span is untouched by the extension -- that is the
        // whole point of extending only the tail -- and a seeded run repeats.
        ARIMAX shorter = build(extension);
        auto observed_only = shorter.predict_components(parameter_values(shorter), 0, 12345);
        for (std::size_t i = 0; i < observed_only.covariate_part.size(); ++i)
            CHECK_NEAR(result.covariate_part[i], observed_only.covariate_part[i], 1e-12);
        auto again = model.predict_components(parameter_values(model), 20, 12345);
        for (std::size_t i = 0; i < result.y.size(); ++i)
            CHECK_NEAR(again.y[i], result.y[i], 0.0);

        // ... and WITHOUT a seed the tail is the covariate's mean, not a resampled path, so the
        // two extension methods agree with each other (the deterministic branch).
        ARIMAX knn = build(ARIMAX::CovariateExtensionMethod::KNN);
        ARIMAX boot = build(ARIMAX::CovariateExtensionMethod::BlockBootstrap);
        auto d1 = knn.predict_components(parameter_values(knn), 20, -1);
        auto d2 = boot.predict_components(parameter_values(boot), 20, -1);
        for (std::size_t i = 0; i < d1.y.size(); ++i) CHECK_NEAR(d1.y[i], d2.y[i], 1e-12);
    }
}

// C# Test_GenerateRandomValues_CovariateExtensionNone_ThrowsWhenInsufficient,
// _BlockBootstrap_ExtendsCovariates and _KNN_ExtendsCovariates.
void test_generate_random_values_extension() {
    ARIMAX none = build(ARIMAX::CovariateExtensionMethod::None);
    CHECK_THROWS(none.generate_random_values(120, 12345));
    CHECK_THROWS_MSG(none.generate_random_values(120, 12345), "are required");

    for (auto extension : {ARIMAX::CovariateExtensionMethod::BlockBootstrap,
                           ARIMAX::CovariateExtensionMethod::KNN}) {
        ARIMAX model = build(extension);
        std::vector<double> values = model.generate_random_values(120, 12345);
        CHECK_EQ(static_cast<int>(values.size()), 120);
        for (double v : values) CHECK_TRUE(std::isfinite(v));
        std::vector<double> again = model.generate_random_values(120, 12345);
        CHECK_TRUE(values == again);
    }
}

}  // namespace p6_covariate_extension

// ===================== v2.0.1 regression tests =====================

namespace v201_arimax {

using corehydro::models::PriorComponentType;
using corehydro::numerics::data::BoxCox;
using corehydro::numerics::data::DateTime;
using corehydro::numerics::data::YeoJohnson;

const std::string kCovariateHint =
    "Warning: Covariates are paired with the response by date. RMC-BestFit 2.0.0 paired them by "
    "position, so a covariate that worked there can fail this check; give each covariate a value "
    "at every response date in the training window, plus the b preceding dates when the exogenous "
    "lag order b is above 0.";

TimeSeries make_series_n(int count) {
    TimeSeries ts(TimeInterval::OneYear, DateTime(1980, 1, 1),
                  DateTime(1980 + count - 1, 1, 1));
    for (int i = 0; i < ts.count(); ++i)
        ts[i].set_value(100.0 + 10.0 * std::sin(i / 2.0) + i);
    return ts;
}

TimeSeries make_skewed_series_n(int count) {
    TimeSeries ts(TimeInterval::OneYear, DateTime(1980, 1, 1),
                  DateTime(1980 + count - 1, 1, 1));
    for (int i = 0; i < ts.count(); ++i)
        ts[i].set_value(std::exp(4.0 + 0.6 * std::sin(i / 3.0) + 0.02 * i));
    return ts;
}

TimeSeries make_daily(const std::vector<double>& values, DateTime start = DateTime(2002, 3, 4)) {
    return TimeSeries(TimeInterval::OneDay, start, values);
}

TimeSeries make_aligned_cov(const TimeSeries& resp) {
    TimeSeries cov(resp.time_interval(), resp.first().index(), resp.last().index());
    for (int i = 0; i < cov.count(); ++i) cov[i].set_value(50.0 + 10.0 * std::cos(i / 4.0));
    return cov;
}

std::vector<double> diff_vec(const std::vector<double>& v, int order) {
    std::vector<double> cur = v;
    for (int d = 0; d < order; ++d) {
        std::vector<double> next(cur.size() - 1);
        for (std::size_t i = 0; i < next.size(); ++i) next[i] = cur[i + 1] - cur[i];
        cur = std::move(next);
    }
    return cur;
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

void test_default_training_window_and_clone_and_covariate_reset() {
    // Structural setters all recompute the default window on a 20-step series.
    {
        ARIMAX m(make_series_n(20));
        m.set_ar_order_p(3);
        CHECK_EQ(m.training_time_steps(), 18);  // 0 + 3 + 5 + 10
    }
    {
        ARIMAX m(make_series_n(20));
        m.set_ma_order_q(3);
        CHECK_EQ(m.training_time_steps(), 19);  // 0 + 3 + 6 + 10
    }
    {
        ARIMAX m(make_series_n(20));
        m.set_ar_order_p(2);
        m.set_diff_order_d(2);
        CHECK_EQ(m.training_time_steps(), 18);  // 2 + 2 + 4 + 10
    }
    {
        ARIMAX m(make_series_n(20));
        m.set_ar_order_p(3);
        m.set_include_intercept(false);
        CHECK_EQ(m.training_time_steps(), 17);  // 0 + 3 + 4 + 10
    }
    {
        ARIMAX m(make_series_n(20));
        m.set_ar_order_p(2);
        m.set_include_seasonality(true);
        CHECK_EQ(m.training_time_steps(), 18);  // 0 + 2 + 6 + 10
    }
    {
        ARIMAX m(make_series_n(20));
        m.set_trend_type(ARIMAX::Trend::Cubic);
        CHECK_EQ(m.training_time_steps(), 17);  // 0 + 1 + 6 + 10
    }
    {
        TimeSeries s = make_series_n(20);
        ARIMAX m(s);
        m.set_x_order_b(2);
        CHECK_EQ(m.training_time_steps(), 16);  // no covariates -> b has no role
        m.set_covariates({make_aligned_cov(s)});
        CHECK_EQ(m.training_time_steps(), 19);  // K = 1+2 = 3, k = 6 -> 3+6+10 = 19
    }

    // Structural change moving window refits automatic Box-Cox exponent and preserves manual one.
    {
        ARIMAX automatic(make_skewed_series_n(20));
        automatic.set_transform_type(Transform::BoxCox);
        double before = automatic.transform_lambda();
        automatic.set_ar_order_p(3);
        CHECK_EQ(automatic.training_time_steps(), 18);
        CHECK_TRUE(std::fabs(automatic.transform_lambda() - before) > 1e-9);

        ARIMAX manual(make_skewed_series_n(20));
        manual.set_transform_type(Transform::BoxCox);
        manual.set_transform_parameters(0.5, std::numeric_limits<double>::quiet_NaN());
        manual.set_ar_order_p(3);
        CHECK_EQ(manual.training_time_steps(), 18);
        CHECK_NEAR(manual.transform_lambda(), 0.5, 0.0);
    }

    // set_covariates(covs, false) keeps saved window & custom parameter priors when layout matches;
    // rebuilds defaults when layout changes; clone() preserves custom priors, window, lambda & Jacobian.
    {
        TimeSeries ts = make_sample_series();
        TimeSeries cov = make_covariate_series(ts);
        ARIMAX model(ts);
        model.set_ar_order_p(1);
        model.set_ma_order_q(0);
        model.set_x_order_b(0);
        model.set_covariates({cov});
        model.set_use_default_flat_priors(false);
        model.parameters()[1].set_value(0.42);
        model.parameters()[1].set_lower_bound(-3.0);
        model.parameters()[1].set_upper_bound(3.0);
        model.parameters()[1].set_prior_distribution(
            std::make_unique<corehydro::numerics::distributions::Normal>(0.5, 0.1));

        // Clone preserves custom covariate coefficient, bounds, and Normal prior.
        ARIMAX cloned = model.clone();
        CHECK_NEAR(cloned.parameters()[1].value(), 0.42, 0.0);
        CHECK_NEAR(cloned.parameters()[1].lower_bound(), -3.0, 0.0);
        CHECK_NEAR(cloned.parameters()[1].upper_bound(), 3.0, 0.0);
        auto* cloned_norm = dynamic_cast<const corehydro::numerics::distributions::Normal*>(
            &cloned.parameters()[1].prior_distribution());
        CHECK_TRUE(cloned_norm != nullptr);
        if (cloned_norm != nullptr) {
            CHECK_NEAR(cloned_norm->mu(), 0.5, 0.0);
            CHECK_NEAR(cloned_norm->sigma(), 0.1, 0.0);
        }
        model.parameters()[1].set_value(99.0);
        CHECK_NEAR(cloned.parameters()[1].value(), 0.42, 0.0);

        // set_covariates(..., false) with matching layout keeps custom prior & window.
        cloned.set_training_time_steps(30);
        cloned.set_covariates({cov}, /*reset_parameters=*/false);
        CHECK_EQ(cloned.training_time_steps(), 30);
        CHECK_NEAR(cloned.parameters()[1].value(), 0.42, 0.0);
        CHECK_TRUE(dynamic_cast<const corehydro::numerics::distributions::Normal*>(
                       &cloned.parameters()[1].prior_distribution()) != nullptr);

        // set_covariates(..., false) with changed layout (2 covariates) rebuilds defaults.
        cloned.set_covariates({cov, cov}, /*reset_parameters=*/false);
        CHECK_EQ(cloned.number_of_parameters(), 5);
        CHECK_TRUE(dynamic_cast<const corehydro::numerics::distributions::Uniform*>(
                       &cloned.parameters()[1].prior_distribution()) != nullptr);

        // Default reset_parameters=true rebuilds defaults even for same count.
        ARIMAX reset_test = model.clone();
        reset_test.parameters()[1].set_value(0.42);
        reset_test.set_covariates({cov});
        CHECK_NEAR(reset_test.parameters()[1].value(), 0.0, 0.0);
        CHECK_TRUE(dynamic_cast<const corehydro::numerics::distributions::Uniform*>(
                       &reset_test.parameters()[1].prior_distribution()) != nullptr);
    }
}

void test_conditioning_order_and_jacobian_window() {
    const std::vector<double> y = {3.0, 4.5, 2.5, 5.0, 4.0, 6.5, 5.5, 7.0, 6.0, 8.0};
    const std::vector<double> x = {1.0, 2.0, 0.5, 1.5, 3.0, 2.5, 1.0, 2.0, 1.5, 0.5};

    // Hand-derived distributed-lag ARIMAX(1,0,0) with b=2, K = p + b = 3.
    {
        ARIMAX model;
        model.set_include_intercept(true);
        model.set_ar_order_p(1);
        model.set_diff_order_d(0);
        model.set_ma_order_q(0);
        model.set_x_order_b(2);
        model.set_covariate_extension(ARIMAX::CovariateExtensionMethod::None);
        model.set_time_series(make_daily(y));
        model.set_use_default_training_steps(false);
        model.set_training_time_steps(6);
        model.set_covariates({make_daily(x)});

        std::vector<double> params = {1.0, 0.8, 0.3, -0.2, 0.4, 1.5};
        auto res = model.residuals(params);
        const std::vector<double> exp_res = {0.0, 0.0, 0.0, 2.77, -0.97, 2.8};
        CHECK_EQ(res.size(), exp_res.size());
        for (std::size_t i = 0; i < exp_res.size(); ++i) CHECK_NEAR(res[i], exp_res[i], 1e-12);

        auto pred = model.predict_components(params, 1, -1);
        const std::vector<double> exp_y = {3.0, 4.5, 2.5, 2.23, 4.97, 3.7, 3.11};
        CHECK_EQ(pred.y.size(), exp_y.size());
        for (std::size_t i = 0; i < exp_y.size(); ++i) CHECK_NEAR(pred.y[i], exp_y[i], 1e-12);
        CHECK_NEAR(pred.covariate_part[3], 0.95, 1e-12);
        CHECK_NEAR(pred.covariate_part[4], 2.75, 1e-12);
        CHECK_NEAR(pred.covariate_part[5], 2.6, 1e-12);
        CHECK_NEAR(pred.covariate_part[6], 0.95, 1e-12);

        // Validate trainingDifferenceCount <= K error at K=3, absent at K+1=4.
        model.set_training_time_steps(3);
        auto v_at = model.validate();
        CHECK_TRUE(!v_at.is_valid);
        CHECK_TRUE(messages_contain(v_at, "conditioning order (3)"));
        model.set_training_time_steps(4);
        auto v_above = model.validate();
        CHECK_TRUE(!messages_contain(v_above, "differenced model steps"));
    }

    // Without covariates, b has no role: K = max(p, q) = 1 even when b = 2.
    {
        ARIMAX model;
        model.set_include_intercept(true);
        model.set_ar_order_p(1);
        model.set_diff_order_d(0);
        model.set_ma_order_q(0);
        model.set_x_order_b(2);
        model.set_time_series(make_daily(y));
        model.set_use_default_training_steps(false);
        model.set_training_time_steps(static_cast<int>(y.size()));
        std::vector<double> params = {1.0, 0.4, 1.5};
        auto pw = model.pointwise_data_log_likelihood(params);
        CHECK_EQ(pw.size(), y.size() - 1);
    }

    // Changing x_order_b and adding/removing covariates refreshes Jacobian window accurately.
    {
        std::vector<double> p2 = {1.0, 0.8, 0.3, -0.2, 0.4, 1.5};
        std::vector<double> p0 = {1.0, 0.8, 0.4, 1.5};
        std::vector<double> p_nocov = {1.0, 0.4, 1.5};

        auto make_rebuilt = [&](bool with_cov, int b) {
            ARIMAX m;
            m.set_include_intercept(true);
            m.set_ar_order_p(1);
            m.set_diff_order_d(0);
            m.set_ma_order_q(0);
            m.set_x_order_b(b);
            m.set_time_series(make_daily(y));
            m.set_use_default_training_steps(false);
            m.set_training_time_steps(static_cast<int>(y.size()));
            if (with_cov) m.set_covariates({make_daily(x)});
            m.set_transform_type(Transform::Logarithmic);
            return m;
        };

        ARIMAX changed = make_rebuilt(true, 0);
        changed.set_x_order_b(2);
        ARIMAX ref2 = make_rebuilt(true, 2);
        CHECK_NEAR(changed.data_log_likelihood(p2), ref2.data_log_likelihood(p2), 1e-12);

        changed.set_x_order_b(0);
        ARIMAX ref0 = make_rebuilt(true, 0);
        CHECK_NEAR(changed.data_log_likelihood(p0), ref0.data_log_likelihood(p0), 1e-12);

        ARIMAX added = make_rebuilt(false, 2);
        added.set_covariates({make_daily(x)});
        CHECK_NEAR(added.data_log_likelihood(p2), ref2.data_log_likelihood(p2), 1e-12);

        ARIMAX removed = make_rebuilt(true, 2);
        removed.set_covariates({});
        ARIMAX ref_nc = make_rebuilt(false, 2);
        CHECK_NEAR(removed.data_log_likelihood(p_nocov), ref_nc.data_log_likelihood(p_nocov), 1e-12);
    }

    // Cloned Box-Cox ARIMAX with lagged covariate preserves exponent and K=p+b Jacobian window.
    {
        const double lambda = 0.4;
        std::vector<double> p = {1.0, 0.8, 0.3, -0.2, 0.4, 1.5};
        ARIMAX src;
        src.set_include_intercept(true);
        src.set_ar_order_p(1);
        src.set_diff_order_d(0);
        src.set_ma_order_q(0);
        src.set_x_order_b(2);
        src.set_transform_type(Transform::BoxCox);
        src.set_transform_parameters(lambda);
        src.set_time_series(make_daily(y));
        src.set_use_default_training_steps(false);
        src.set_training_time_steps(static_cast<int>(y.size()));
        src.set_covariates({make_daily(x)});
        src.set_transform_parameters(lambda);

        ARIMAX cloned = src.clone();
        CHECK_NEAR(cloned.transform_lambda(), lambda, 0.0);
        CHECK_NEAR(cloned.data_log_likelihood(p), src.data_log_likelihood(p), 1e-12);
        auto pw_s = src.pointwise_data_log_likelihood(p);
        auto pw_c = cloned.pointwise_data_log_likelihood(p);
        CHECK_EQ(pw_s.size(), pw_c.size());
        for (std::size_t i = 0; i < pw_s.size(); ++i) CHECK_NEAR(pw_s[i], pw_c[i], 1e-12);
    }
}

void test_exact_date_alignment_and_holdout_isolation() {
    const DateTime start(2001, 2, 3);
    const std::vector<double> raw = {1.2, 1.9, 3.1, 4.8, 7.4, 10.9, 15.7, 22.0, 30.2, 41.0};
    const std::vector<double> cov = {2.0, -1.0, 0.5, 3.0, -2.0, 1.5, 4.0, -0.5, 8.0, -7.0};

    auto make_model = [&](int d, const TimeSeries& resp, const TimeSeries& c, Transform tr) {
        ARIMAX m;
        m.set_include_intercept(true);
        m.set_ar_order_p(1);
        m.set_diff_order_d(d);
        m.set_ma_order_q(1);
        m.set_x_order_b(0);
        m.set_transform_type(tr);
        if (tr == Transform::BoxCox)
            m.set_transform_parameters(0.4, std::numeric_limits<double>::quiet_NaN());
        m.set_time_series(resp);
        m.set_use_default_training_steps(false);
        m.set_training_time_steps(8);
        m.set_covariates({c});
        return m;
    };

    // Differencing preserves later raw dates and exact training boundary (d = 0, 1, 2).
    for (int d = 0; d <= 2; ++d) {
        ARIMAX m = make_model(d, make_daily(raw, start), make_daily(cov, start), Transform::BoxCox);
        CHECK_EQ(m.differenced_series().count(), static_cast<int>(raw.size()) - d);
        CHECK_EQ(m.training_time_series().count(), 8 - d);
        CHECK_TRUE(m.differenced_series()[0].index() == start.add_days(d));
        CHECK_TRUE(m.training_time_series().last().index() == start.add_days(7));
    }

    // Holdout mutations on response and covariate cannot enter training values, default parameters
    // (which read training_time_series_, not diff_series_), residuals, or likelihood.
    {
        std::vector<double> alt_raw = raw;
        alt_raw[8] = 3002.0;
        alt_raw[9] = 0.041;
        std::vector<double> alt_cov = cov;
        alt_cov[8] = -900.0;
        alt_cov[9] = 1200.0;

        ARIMAX base = make_model(1, make_daily(raw, start), make_daily(cov, start), Transform::BoxCox);
        ARIMAX mut =
            make_model(1, make_daily(alt_raw, start), make_daily(alt_cov, start), Transform::BoxCox);
        std::vector<double> p = {0.25, 1.1, 0.3, -0.2, 0.75};
        CHECK_TRUE(base.training_time_series().values_to_array() ==
                   mut.training_time_series().values_to_array());
        auto bp = base.parameter_values();
        auto mp = mut.parameter_values();
        for (std::size_t i = 0; i < bp.size(); ++i) CHECK_NEAR(bp[i], mp[i], 1e-12);
        CHECK_NEAR(base.data_log_likelihood(p), mut.data_log_likelihood(p), 1e-12);
    }

    // Shifted covariate rejected without positional fallback; hint appears ONCE after missing errors.
    {
        TimeSeries shifted = make_daily(cov, start.add_days(1));
        ARIMAX m = make_model(0, make_daily(raw, start), shifted, Transform::None);
        auto v = m.validate();
        CHECK_TRUE(!v.is_valid);
        CHECK_TRUE(messages_contain(v, "missing required timestamp"));
        int last_missing = -1, hint_idx = -1, hint_count = 0;
        for (int i = 0; i < static_cast<int>(v.validation_messages.size()); ++i) {
            if (v.validation_messages[static_cast<std::size_t>(i)].find("missing required timestamp") !=
                std::string::npos)
                last_missing = i;
            if (v.validation_messages[static_cast<std::size_t>(i)] == kCovariateHint) {
                hint_idx = i;
                ++hint_count;
            }
        }
        CHECK_EQ(hint_count, 1);
        CHECK_TRUE(hint_idx > last_missing);

        std::vector<double> p = {0.25, 1.1, 0.3, -0.2, 0.75};
        CHECK_TRUE(m.data_log_likelihood(p) == -std::numeric_limits<double>::infinity());
        auto pw = m.pointwise_data_log_likelihood(p);
        CHECK_EQ(pw.size(), 7u);
        for (double val : pw) CHECK_TRUE(val == -std::numeric_limits<double>::infinity());
        auto comps = m.pointwise_data_log_likelihood_components(p);
        CHECK_EQ(comps.size(), 7u);
        for (const auto& c : comps)
            CHECK_TRUE(c.log_likelihood() == -std::numeric_limits<double>::infinity());

        // Two covariates missing dates -> hint still appears ONCE.
        m.set_covariates({shifted, make_daily(cov, start.add_days(2))});
        auto v2 = m.validate();
        int hint_count2 = 0;
        for (const auto& msg : v2.validation_messages)
            if (msg == kCovariateHint) ++hint_count2;
        CHECK_EQ(hint_count2, 1);
    }

    // Duplicate required timestamp rejected with NO hint; extra outside dates allowed.
    {
        TimeSeries dup = make_daily(cov, start);
        dup[9].set_index(dup[0].index());  // duplicates day 0 while all days 0..7 remain covered
        ARIMAX dm = make_model(0, make_daily(raw, start), dup, Transform::None);
        auto dv = dm.validate();
        CHECK_TRUE(!dv.is_valid);
        CHECK_TRUE(messages_contain(dv, "duplicate required timestamp"));
        CHECK_TRUE(!messages_contain(dv, kCovariateHint));

        std::vector<double> ext_vals = {99.0, 2.0, -1.0, 0.5, 3.0, -2.0,
                                        1.5,  4.0, -0.5, 8.0, -7.0, 101.0};
        TimeSeries ext = make_daily(ext_vals, start.add_days(-1));
        ARIMAX em = make_model(0, make_daily(raw, start), ext, Transform::None);
        auto ev = em.validate();
        CHECK_TRUE(ev.is_valid);
        CHECK_TRUE(!messages_contain(ev, kCovariateHint));
        std::vector<double> p = {0.25, 1.1, 0.3, -0.2, 0.75};
        CHECK_TRUE(std::isfinite(em.data_log_likelihood(p)));
    }

    // Differenced response uses level covariate at later raw date + aligned Jacobian.
    {
        ARIMAX m = make_model(1, make_daily(raw, start), make_daily(cov, start), Transform::BoxCox);
        std::vector<double> p = {0.25, 1.1, 0.3, -0.2, 0.75};
        auto res = m.residuals(p);
        std::vector<double> tr(raw.size());
        for (std::size_t i = 0; i < raw.size(); ++i) tr[i] = BoxCox::transform(raw[i], 0.4);
        auto diffs = diff_vec(tr, 1);
        double mean0 = 0.25 + 1.1 * cov[1];
        double mean1 = 0.25 + 1.1 * cov[2];
        double exp_r1 = diffs[1] - (mean1 + 0.3 * (diffs[0] - mean0));
        CHECK_NEAR(res[0], 0.0, 1e-12);
        CHECK_NEAR(res[1], exp_r1, 1e-12);

        auto pw = m.pointwise_data_log_likelihood(p);
        auto comps = m.pointwise_data_log_likelihood_components(p);
        CHECK_EQ(pw.size(), 6u);
        double pw_sum = 0.0, c_sum = 0.0;
        for (std::size_t i = 0; i < pw.size(); ++i) {
            pw_sum += pw[i];
            c_sum += comps[i].log_likelihood();
        }
        CHECK_NEAR(pw_sum, m.data_log_likelihood(p), 1e-12);
        CHECK_NEAR(c_sum, pw_sum, 1e-12);
        CHECK_NEAR(comps[0].value(), m.training_time_series()[1].value(), 1e-12);
    }
}

void test_invalid_scale_pointwise_jacobian_and_prior_metadata() {
    // Invalid scales across all 5 methods.
    {
        ARIMAX m(make_daily({1.25, -0.5, 2.0, 0.75, -1.5}));
        m.set_include_intercept(false);
        m.set_ar_order_p(1);
        m.set_diff_order_d(0);
        m.set_ma_order_q(0);
        m.set_x_order_b(0);
        m.set_use_jeffreys_rule_for_scale(true);

        std::vector<double> valid_p = {0.0, 1.75};
        auto valid_pc = m.pointwise_prior_log_likelihood(valid_p);
        bool found_jeff = false;
        for (const auto& c : valid_pc) {
            if (c.type() == PriorComponentType::JeffreysScalePrior) {
                found_jeff = true;
                CHECK_TRUE(c.name() == "Jeffreys Scale: \xCF\x83");
                CHECK_NEAR(c.log_likelihood(), -std::log(1.75), 1e-12);
            }
        }
        CHECK_TRUE(found_jeff);

        for (double bad : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()}) {
            std::vector<double> bad_p = {0.0, bad};
            CHECK_TRUE(m.data_log_likelihood(bad_p) == -std::numeric_limits<double>::infinity());
            CHECK_TRUE(m.prior_log_likelihood(bad_p) == -std::numeric_limits<double>::infinity());
            CHECK_TRUE(m.log_likelihood(bad_p) == -std::numeric_limits<double>::infinity());
            for (double v : m.pointwise_data_log_likelihood(bad_p))
                CHECK_TRUE(v == -std::numeric_limits<double>::infinity());
            for (const auto& c : m.pointwise_data_log_likelihood_components(bad_p))
                CHECK_TRUE(c.log_likelihood() == -std::numeric_limits<double>::infinity());
            auto pc = m.pointwise_prior_log_likelihood(bad_p);
            CHECK_TRUE(pc[1].log_likelihood() == -std::numeric_limits<double>::infinity());
            double s = 0.0;
            for (const auto& c : pc) s += c.log_likelihood();
            CHECK_TRUE(s == -std::numeric_limits<double>::infinity());
        }
    }

    // Per-observation Logarithmic Jacobian attribution for ARIMAX(1,1,0) with covariate.
    {
        const std::vector<double> raw = {12.0, 15.5, 14.2, 18.9, 21.3, 19.8,
                                         24.6, 23.1, 27.4, 26.0, 30.2, 29.5};
        const std::vector<double> cov = {0.4, -1.2, 0.8, 1.5, -0.3, 0.9,
                                         2.1, -0.7, 1.1, 0.2, -1.6, 0.6};
        std::vector<double> logged(raw.size());
        for (std::size_t i = 0; i < raw.size(); ++i) logged[i] = std::log(raw[i]);

        auto build = [&](const std::vector<double>& v, Transform tr) {
            ARIMAX m;
            m.set_include_intercept(true);
            m.set_ar_order_p(1);
            m.set_diff_order_d(1);
            m.set_ma_order_q(0);
            m.set_x_order_b(0);
            m.set_covariate_extension(ARIMAX::CovariateExtensionMethod::None);
            m.set_transform_type(tr);
            m.set_time_series(make_daily(v));
            m.set_use_default_training_steps(false);
            m.set_training_time_steps(static_cast<int>(v.size()));
            m.set_covariates({make_daily(cov)});
            return m;
        };

        ARIMAX m_log = build(raw, Transform::Logarithmic);
        ARIMAX m_plain = build(logged, Transform::None);
        std::vector<double> p = {0.05, 0.2, 0.4, 0.3};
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
}

void test_prediction_reintegration_and_guards() {
    // d=1 boundary conditioning with level covariate.
    {
        ARIMAX m;
        m.set_include_intercept(false);
        m.set_ar_order_p(0);
        m.set_diff_order_d(1);
        m.set_ma_order_q(0);
        m.set_x_order_b(0);
        m.set_covariate_extension(ARIMAX::CovariateExtensionMethod::None);
        m.set_time_series(make_daily({10, 14, 15, 999}));
        m.set_use_default_training_steps(false);
        m.set_training_time_steps(3);
        m.set_covariates({make_daily({0, 1, 1, 1, 1})});

        auto r = m.predict_components({2.0, 1.0}, 2, -1);
        const std::vector<double> exp_y = {10.0, 12.0, 16.0, 17.0, 19.0};
        const std::vector<double> exp_c = {0.0, 2.0, 2.0, 2.0, 2.0};
        for (std::size_t i = 0; i < exp_y.size(); ++i) {
            CHECK_NEAR(r.y[i], exp_y[i], 1e-12);
            CHECK_NEAR(r.covariate_part[i], exp_c[i], 1e-12);
        }
    }

    // Log ARIMAX(1,1,1) model-scale differences -> single inverse transform.
    {
        std::vector<double> raw = {std::exp(1.0), std::exp(1.5), std::exp(1.6), std::exp(9.0)};
        ARIMAX m;
        m.set_include_intercept(true);
        m.set_ar_order_p(1);
        m.set_diff_order_d(1);
        m.set_ma_order_q(1);
        m.set_x_order_b(0);
        m.set_transform_type(Transform::Logarithmic);
        m.set_time_series(make_daily(raw));
        m.set_use_default_training_steps(false);
        m.set_training_time_steps(3);
        auto y = m.predict_components({0.05, 0.5, 0.25, 0.2}, 2, -1).y;
        const std::vector<double> exp_t = {1.0, 1.5, 1.775, 1.63125, 1.671875};
        for (std::size_t i = 0; i < exp_t.size(); ++i)
            CHECK_NEAR(y[i], std::exp(exp_t[i]), 1e-12);
    }

    // Forecast-step guards & short generate_random_series on differenced ARIMAX(1,1,0).
    {
        const std::vector<double> raw = {12.0, 15.5, 14.2, 18.9, 21.3, 19.8,
                                         24.6, 23.1, 27.4, 26.0, 30.2, 29.5};
        const std::vector<double> params = {0.5, 0.3, 1.2};
        ARIMAX m;
        m.set_include_intercept(true);
        m.set_ar_order_p(1);
        m.set_diff_order_d(1);
        m.set_ma_order_q(0);
        m.set_x_order_b(0);
        m.set_time_series(make_daily(raw));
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

void test_generation_v201() {
    // Bit-for-bit C# MersenneTwister golden from TimeSeriesArimaxGenerationTests.cs @ 0d478ef.
    const DateTime start(2005, 6, 7);
    const std::vector<double> model_scale_golden = {
        2.2620632327954455, -0.6690412732355178, 2.2364682873083486,
        2.718481409956337,  -3.097232432613497,  1.0828631290683435,
        3.8879909176213205, 0.179815385903625};

    // Transform::None, d=0 golden.
    {
        ARIMAX m(make_daily({10.0, 12, 15, 19, 24, 30, 37, 45}, start));
        m.set_include_intercept(true);
        m.set_ar_order_p(1);
        m.set_diff_order_d(0);
        m.set_ma_order_q(1);
        m.set_x_order_b(0);
        m.set_transform_type(Transform::None);
        m.set_covariate_extension(ARIMAX::CovariateExtensionMethod::None);
        m.set_covariates({make_daily({2.0, -1, 0.5, 3, -2, 1.5, 4, -0.5}, start)});
        m.set_parameter_values({0.25, 1.1, 0.3, -0.2, 0.75});

        auto g = m.generate_random_values(8, 24682);
        CHECK_EQ(g.size(), model_scale_golden.size());
        for (std::size_t i = 0; i < model_scale_golden.size(); ++i)
            CHECK_NEAR(g[i], model_scale_golden[i], 1e-12);
    }

    // YeoJohnson d=1 date-aligned model-scale recurrence + single inverse transform.
    {
        const double lambda = 0.6;
        std::vector<double> t_data = {2, 3, 4, 5, 6};
        std::vector<double> raw_data(t_data.size());
        for (std::size_t i = 0; i < t_data.size(); ++i)
            raw_data[i] = YeoJohnson::inverse_transform(t_data[i], lambda);
        ARIMAX m(make_daily(raw_data, start));
        m.set_include_intercept(true);
        m.set_ar_order_p(1);
        m.set_diff_order_d(1);
        m.set_ma_order_q(1);
        m.set_x_order_b(0);
        m.set_transform_type(Transform::YeoJohnson);
        m.set_covariate_extension(ARIMAX::CovariateExtensionMethod::None);
        m.set_covariates({make_daily({99.0, 2, -1, 0.5, 3, -2, 1.5, 4.0}, start)});
        m.set_transform_parameters(lambda, std::numeric_limits<double>::quiet_NaN());
        m.set_parameter_values({0.25, 1.1, 0.3, -0.2, 0.75});

        std::vector<double> exp_t(8);
        exp_t[0] = t_data[0];
        for (std::size_t i = 1; i < exp_t.size(); ++i)
            exp_t[i] = exp_t[i - 1] + model_scale_golden[i - 1];
        auto g = m.generate_random_values(8, 24682);
        for (std::size_t i = 0; i < exp_t.size(); ++i)
            CHECK_NEAR(g[i], YeoJohnson::inverse_transform(exp_t[i], lambda), 1e-12);
    }

    // Log generation: deterministic components remain additive on log model scale (no double-transform).
    {
        std::vector<double> cov_vals = {-2, 1, 3, -1, 0.5, 4, -3, 2};
        auto build_comp = [&]() {
            ARIMAX m(make_daily(std::vector<double>(8, 10.0), start));
            m.set_include_intercept(true);
            m.set_trend_type(ARIMAX::Trend::Linear);
            m.set_include_seasonality(true);
            m.set_ar_order_p(0);
            m.set_diff_order_d(0);
            m.set_ma_order_q(0);
            m.set_x_order_b(0);
            m.set_transform_type(Transform::Logarithmic);
            m.set_covariate_extension(ARIMAX::CovariateExtensionMethod::None);
            m.set_covariates({make_daily(cov_vals, start)});
            return m;
        };
        ARIMAX base = build_comp();
        ARIMAX shifted = build_comp();
        base.set_parameter_values({0.0, 0.0, 0.0, 0.0, 0.0, 0.4});
        shifted.set_parameter_values({0.2, 0.03, 0.15, -0.08, 0.1, 0.4});
        auto vb = base.generate_random_values(8, 24683);
        auto vs = shifted.generate_random_values(8, 24683);
        for (int t = 0; t < 8; ++t) {
            double angle = 2.0 * corehydro::numerics::kPi * t / shifted.seasonal_period();
            double expected_shift = 0.2 + 0.03 * t + 0.15 * std::sin(angle) -
                                    0.08 * std::cos(angle) + 0.1 * cov_vals[static_cast<std::size_t>(t)];
            CHECK_NEAR(std::log(vs[static_cast<std::size_t>(t)]) -
                           std::log(vb[static_cast<std::size_t>(t)]),
                       expected_shift, 1e-12);
        }
    }

    // Observed vs zero anchors (d=1) and sample_size <= d (d=2).
    {
        TimeSeries cov = make_daily({1.0, 2, 3, 4, 5, 6, 7, 8}, start);
        ARIMAX att(make_daily({5.0, 6, 7, 8, 9}, start));
        att.set_ar_order_p(0);
        att.set_diff_order_d(1);
        att.set_covariate_extension(ARIMAX::CovariateExtensionMethod::None);
        att.set_covariates({cov});
        att.set_parameter_values({0.25, 1.1, 0.75});

        ARIMAX unatt;
        unatt.set_ar_order_p(0);
        unatt.set_diff_order_d(1);
        unatt.set_covariate_extension(ARIMAX::CovariateExtensionMethod::None);
        unatt.set_covariates({cov});
        unatt.set_parameter_values({0.25, 1.1, 0.75});

        auto ga = att.generate_random_values(8, 24684);
        auto gu = unatt.generate_random_values(8, 24684);
        for (std::size_t i = 0; i < 8; ++i) CHECK_NEAR(ga[i] - gu[i], 5.0, 1e-12);

        ARIMAX d2_att(make_daily({7.0, 9.0, 12.0}, start));
        d2_att.set_ar_order_p(0);
        d2_att.set_diff_order_d(2);
        ARIMAX d2_unatt;
        d2_unatt.set_ar_order_p(0);
        d2_unatt.set_diff_order_d(2);
        auto r_att = d2_att.generate_random_values(2, 24685);
        auto r_unatt = d2_unatt.generate_random_values(2, 24685);
        CHECK_NEAR(r_att[0], 7.0, 0.0);
        CHECK_NEAR(r_att[1], 9.0, 0.0);
        CHECK_NEAR(r_unatt[0], 0.0, 0.0);
        CHECK_NEAR(r_unatt[1], 0.0, 0.0);
    }

    // Explicit covariates matched by exact response date even when ordinate order is reversed;
    // missing required timestamp throws with message naming raw response index.
    {
        TimeSeries resp = make_daily(std::vector<double>(8, 10.0), start);
        TimeSeries cfg = make_daily({2.0, -1, 0.5, 3, -2, 1.5, 4, -0.5}, start);
        TimeSeries ord = make_daily({3.0, 1, 4, 1.5, -2, 5, 0.25, 2}, start);
        TimeSeries rev(ord.time_interval());
        for (int i = ord.count() - 1; i >= 0; --i) rev.add(ord[i].clone());

        ARIMAX m(resp);
        m.set_ar_order_p(0);
        m.set_diff_order_d(0);
        m.set_covariate_extension(ARIMAX::CovariateExtensionMethod::None);
        m.set_covariates({cfg});
        m.set_parameter_values({0.25, 1.1, 0.75});

        auto go = m.generate_random_values(8, 24686, std::vector<TimeSeries>{ord});
        auto gr = m.generate_random_values(8, 24686, std::vector<TimeSeries>{rev});
        CHECK_TRUE(go == gr);

        TimeSeries bad_cov = make_daily({1.0, 2, 3, 4, 5, 6}, start);
        bad_cov[2].set_index(start.add_days(20));
        ARIMAX mb(make_daily({10.0, 11, 12, 13, 14, 15}, start));
        mb.set_ar_order_p(0);
        mb.set_diff_order_d(1);
        mb.set_covariate_extension(ARIMAX::CovariateExtensionMethod::None);
        mb.set_covariates({bad_cov});
        mb.set_parameter_values({0.25, 1.1, 0.75});
        CHECK_THROWS_MSG(mb.generate_random_values(6, 24687), "missing required timestamp");
        CHECK_THROWS_MSG(mb.generate_random_values(6, 24687), "raw response index 2");
    }
}

}  // namespace v201_arimax

}  // namespace

int main() {
    test_arimax_constructors();
    test_arimax_properties();
    test_arimax_number_of_parameters();
    test_arimax_parameter_names_bounds();
    test_arimax_set_parameter_values();
    test_arimax_log_likelihood();
    test_arimax_predict();
    test_arimax_generate_random_values();
    test_arimax_validate();
    test_arimax_transform_lambda_failure();
    test_arimax_trend_seasonality_diff_transform();
    test_arimax_covariates();

    test_arimax_new_series_resets_training_split();
    test_arimax_empty_series_with_default_priors_is_index_safe();
    test_arimax_annual_seasonal_period();
    test_arimax_irregular_interval_validate();

    test_arimax_p4_fixed_param_oracles();

    // P6: the covariate forecast-tail extension.
    p6_covariate_extension::test_predict_extension_none_throws_when_insufficient();
    p6_covariate_extension::test_predict_extension_extends_covariates();
    p6_covariate_extension::test_generate_random_values_extension();

    // v2.0.1 regressions.
    v201_arimax::test_default_training_window_and_clone_and_covariate_reset();
    v201_arimax::test_conditioning_order_and_jacobian_window();
    v201_arimax::test_exact_date_alignment_and_holdout_isolation();
    v201_arimax::test_invalid_scale_pointwise_jacobian_and_prior_metadata();
    v201_arimax::test_prediction_reintegration_and_guards();
    v201_arimax::test_generation_v201();

    return chtest::summary("arimax");
}
