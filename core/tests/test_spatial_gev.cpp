// S4 support ctest (C++-only): SpatialGEV -- Renard's Bayesian hierarchical spatial GEV model
// (per-site GEV level, spatial-trend level, spatial-error + copula-dependence level, and a
// hyperparameter-prior level). SpatialGEV assembles the S1 correlation models, the S2
// GaussianCopula, and the S3 SpatialRegressionErrors on top of the ported GeneralLinearFunction
// trends and the GeneralizedExtremeValue leaf distribution. Full-fit likelihood / MLE / MAP /
// posterior oracles come from the P4 dotnet emitter, NOT S4; this file transcribes only the
// STRUCTURAL / DETERMINISM / TRIVIALLY-ANALYTIC assertions (this is internal-support test
// territory, so hardcoded oracles are correct here; public-API oracle values stay in fixtures/).
//
// Structural oracles transcribed (values unaltered where they exist) from
//   upstream/RMC-BestFit/src/RMC.BestFit.Tests/SpatialExtremes/SpatialGEVTests.cs @ fc28c0c
//
// The C# fixtures draw their at-site data from System.Random (a .NET LCG, not the ported
// Mersenne Twister), so the exact data VALUES are unreproducible in C++. This file regenerates
// equivalent homogeneous GEV data with the ported bit-exact MersenneTwister + GEV inverse-CDF,
// then applies the same STRUCTURAL assertions (counts, ordering, finiteness, bounds, trivially
// analytic closed forms). No data-value oracle is claimed for the generated fixtures.
//
// Skipped C# methods (see task-S4-report.md for the full list + reasons):
//   - All XML / ToXElement tests (ToXElement_*): XML serialization is a project-wide non-port.
//   - All SpatialGEVAnalysis_* tests: SpatialGEVAnalysis is a separate class (not ported in S4).
//   - The four Constructor_WithNull*_ThrowsArgumentNullException tests: VACUOUS in this port
//     (the ported ctor takes std::vector<...> / GeneralLinearFunction by value, none nullable).
//   - SetParameterValues_NullParameters_ThrowsArgumentNullException: VACUOUS (const-ref vector).
//   - Model_ImplementsISimulatable / Model_InheritsFromModelBase: mirrored as compile-time
//     static_assert (below) rather than a runtime IsInstanceOfType.
//
// The full-fit numeric quantities P4 will fill in are named in the // P4 pending block at the end.
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "corehydro/models/spatial_extremes/spatial_distance_metric.hpp"
#include "corehydro/models/spatial_extremes/spatial_gev.hpp"
#include "corehydro/models/support/model_base.hpp"
#include "corehydro/models/support/simulatable.hpp"
#include "corehydro/models/trend_functions/general_linear_function.hpp"
#include "corehydro/numerics/data/correlation.hpp"
#include "corehydro/numerics/distributions/generalized_extreme_value.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"
#include "check.hpp"

namespace {

using corehydro::models::spatial_extremes::CorrelationFunctionType;
using corehydro::models::spatial_extremes::GaussianCopula;
using corehydro::models::spatial_extremes::SpatialDistanceMetric;
using corehydro::models::spatial_extremes::SpatialGEV;
using corehydro::models::spatial_extremes::SpatialRegressionErrors;
using corehydro::models::trend_functions::GeneralLinearFunction;
using corehydro::numerics::distributions::GeneralizedExtremeValue;
using corehydro::numerics::distributions::Normal;
using corehydro::numerics::math::linalg::Matrix;
using corehydro::numerics::sampling::MersenneTwister;

using Grid = std::vector<std::vector<double>>;

// Compile-time mirror of Model_InheritsFromModelBase / Model_ImplementsISimulatable.
static_assert(std::is_base_of<corehydro::models::ModelBase, SpatialGEV>::value,
              "SpatialGEV must derive from ModelBase");
static_assert(
    std::is_base_of<corehydro::models::ISimulatable<std::vector<double>>, SpatialGEV>::value,
    "SpatialGEV must implement ISimulatable<std::vector<double>>");

// ---- Test data helpers (mirror the C# private fixtures; data regenerated with the ported RNG) ----

// 30 observations x 5 sites, homogeneous GEV(10000, 2500, 0). Row-major [year][site].
Grid create_test_at_site_data() {
    Grid data(30, std::vector<double>(5, 0.0));
    MersenneTwister rng(12345);
    GeneralizedExtremeValue gev(10000, 2500, 0.0);
    for (int site = 0; site < 5; ++site)
        for (int year = 0; year < 30; ++year)
            data[year][site] = gev.inverse_cdf(rng.next_double());
    return data;
}

Grid create_test_coordinates() {
    return Grid{{0.0, 0.0}, {10.0, 5.0}, {22.0, 8.0}, {35.0, 12.0}, {50.0, 15.0}};
}

std::pair<Grid, Grid> create_minimal_test_data() {
    Grid data(10, std::vector<double>(2, 0.0));
    MersenneTwister rng(54321);
    GeneralizedExtremeValue gev(6000, 1500, 0.0);
    for (int i = 0; i < 10; ++i) {
        data[i][0] = gev.inverse_cdf(rng.next_double());
        data[i][1] = gev.inverse_cdf(rng.next_double());
    }
    Grid coords{{0.0, 0.0}, {10.0, 0.0}};
    return {data, coords};
}

Grid create_data_with_missing_values() {
    Grid data = create_test_at_site_data();
    data[5][2] = std::numeric_limits<double>::quiet_NaN();
    data[10][0] = std::numeric_limits<double>::quiet_NaN();
    data[15][4] = std::numeric_limits<double>::quiet_NaN();
    data[20][1] = std::numeric_limits<double>::quiet_NaN();
    data[25][3] = std::numeric_limits<double>::quiet_NaN();
    return data;
}

SpatialGEV create_test_model() {
    return SpatialGEV(create_test_at_site_data(), create_test_coordinates(),
                      GeneralLinearFunction("Location"), GeneralLinearFunction("Scale"),
                      GeneralLinearFunction("Shape"));
}

SpatialGEV create_model_with_copula() {
    SpatialGEV model = create_test_model();
    model.set_spatial_dependence(
        GaussianCopula(model.coordinates(), CorrelationFunctionType::Exponential));
    model.set_use_copula_dependence(true);
    model.set_default_parameters();
    return model;
}

SpatialGEV create_model_with_spatial_errors() {
    SpatialGEV model = create_test_model();
    model.set_location_errors(
        SpatialRegressionErrors(model.coordinates(), CorrelationFunctionType::Exponential));
    model.set_scale_errors(
        SpatialRegressionErrors(model.coordinates(), CorrelationFunctionType::Exponential));
    model.set_use_location_errors(true);
    model.set_use_scale_errors(true);
    model.set_default_parameters();
    return model;
}

std::vector<double> current_values(const SpatialGEV& model) {
    std::vector<double> v;
    v.reserve(model.parameters().size());
    for (const auto& p : model.parameters()) v.push_back(p.value());
    return v;
}

// =====================================================================================
// Constructor Tests
// =====================================================================================

void constructor_with_valid_inputs_initializes_correctly() {
    SpatialGEV model = create_test_model();
    CHECK_EQ(model.sites(), 5);
    CHECK_EQ(model.observations(), 30);
}

void constructor_mismatched_dimensions_throws() {
    Grid data = create_test_at_site_data();  // 5 sites
    Grid coords{{0.0, 0.0}, {10.0, 0.0}, {20.0, 0.0}};  // 3 sites
    CHECK_THROWS(SpatialGEV(data, coords, GeneralLinearFunction("Location"),
                            GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape")));
}

void constructor_default_options_are_correct() {
    SpatialGEV model = create_test_model();
    CHECK_TRUE(!model.use_copula_dependence());
    CHECK_TRUE(!model.use_location_errors());
    CHECK_TRUE(!model.use_scale_errors());
    CHECK_TRUE(!model.use_shape_errors());
    CHECK_TRUE(model.use_log_link_for_location());
    CHECK_TRUE(model.use_log_link_for_scale());
}

void constructor_site_weights_initialized_to_one() {
    SpatialGEV model = create_test_model();
    CHECK_EQ(static_cast<int>(model.site_weights().size()), 5);
    for (int i = 0; i < model.sites(); ++i) CHECK_NEAR(model.site_weights()[i], 1.0, 1e-10);
}

void constructor_minimal_sites_initializes_correctly() {
    auto [data, coords] = create_minimal_test_data();
    SpatialGEV model(data, coords, GeneralLinearFunction("Location"),
                     GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    CHECK_EQ(model.sites(), 2);
    CHECK_EQ(model.observations(), 10);
}

// =====================================================================================
// Parameter Tests
// =====================================================================================

void parameters_basic_model_has_correct_count() {
    SpatialGEV model = create_test_model();
    CHECK_EQ(model.number_of_parameters(), 3);
}

void parameters_with_copula_has_additional_parameters() {
    SpatialGEV model = create_model_with_copula();
    CHECK_TRUE(model.number_of_parameters() > 3);
}

void parameters_with_spatial_errors_has_additional_parameters() {
    SpatialGEV model = create_model_with_spatial_errors();
    CHECK_TRUE(model.number_of_parameters() > 3);
}

void set_parameter_values_valid_parameters_updates_values() {
    SpatialGEV model = create_test_model();
    std::vector<double> values;
    for (const auto& p : model.parameters()) values.push_back(p.value() * 1.1);
    model.set_parameter_values(values);
    for (std::size_t i = 0; i < values.size(); ++i)
        CHECK_NEAR(model.parameters()[i].value(), values[i], 1e-10);
}

void set_parameter_values_wrong_count_throws() {
    SpatialGEV model = create_test_model();
    std::vector<double> values{1.0, 2.0};
    CHECK_THROWS(model.set_parameter_values(values));
}

void set_default_parameters_creates_valid_initial_values() {
    SpatialGEV model = create_test_model();
    model.set_default_parameters();
    CHECK_EQ(static_cast<int>(model.parameters().size()), 3);
    for (const auto& p : model.parameters()) {
        CHECK_TRUE(!std::isnan(p.value()) && !std::isinf(p.value()));
        CHECK_TRUE(p.value() >= p.lower_bound());
        CHECK_TRUE(p.value() <= p.upper_bound());
    }
}

// =====================================================================================
// GetGEVParameters Tests
// =====================================================================================

void get_gev_parameters_valid_site_returns_valid_parameters() {
    SpatialGEV model = create_test_model();
    for (int site = 0; site < model.sites(); ++site) {
        std::vector<double> gev = model.get_gev_parameters(site);
        CHECK_EQ(static_cast<int>(gev.size()), 3);
        CHECK_TRUE(!std::isnan(gev[0]) && gev[0] > 0);  // log-link location => positive
        CHECK_TRUE(!std::isnan(gev[1]) && gev[1] > 0);  // scale positive
        CHECK_TRUE(!std::isnan(gev[2]));
    }
}

void get_gev_parameters_negative_site_throws() {
    SpatialGEV model = create_test_model();
    CHECK_THROWS(model.get_gev_parameters(-1));
}

void get_gev_parameters_site_beyond_range_throws() {
    SpatialGEV model = create_test_model();
    CHECK_THROWS(model.get_gev_parameters(model.sites()));
}

void get_gev_parameters_identity_link_location_returns_valid_parameters() {
    SpatialGEV model = create_test_model();
    model.set_use_log_link_for_location(false);
    model.set_default_parameters();
    std::vector<double> gev = model.get_gev_parameters(0);
    CHECK_TRUE(!std::isnan(gev[0]));
}

void get_gev_parameters_identity_link_scale_returns_valid_parameters() {
    SpatialGEV model = create_test_model();
    model.set_use_log_link_for_scale(false);
    model.set_default_parameters();
    std::vector<double> gev = model.get_gev_parameters(0);
    CHECK_TRUE(!std::isnan(gev[1]) && gev[1] > 0);
}

void get_gev_parameters_with_location_errors_includes_error_contribution() {
    SpatialGEV model = create_model_with_spatial_errors();
    std::vector<double> p0 = model.get_gev_parameters(0);
    std::vector<double> p1 = model.get_gev_parameters(1);
    CHECK_TRUE(!std::isnan(p0[0]) && !std::isnan(p1[0]));
}

// =====================================================================================
// LogLikelihood Tests
// =====================================================================================

void log_likelihood_valid_parameters_returns_finite_value() {
    SpatialGEV model = create_test_model();
    std::vector<double> p = current_values(model);
    double ll = model.log_likelihood(p);
    CHECK_TRUE(std::isfinite(ll));
    CHECK_TRUE(ll < 0);
}

void log_likelihood_invalid_parameter_count_returns_negative_infinity() {
    SpatialGEV model = create_test_model();
    std::vector<double> p{1.0};
    double ll = model.log_likelihood(p);
    CHECK_EQ(ll, -std::numeric_limits<double>::infinity());
}

void log_likelihood_better_fit_has_higher_likelihood() {
    SpatialGEV model = create_test_model();
    std::vector<double> good = current_values(model);
    double good_ll = model.log_likelihood(good);
    CHECK_TRUE(std::isfinite(good_ll));
    std::vector<double> bad = good;
    bad[bad.size() - 1] += 0.5;  // perturb shape
    double bad_ll = model.log_likelihood(bad);
    CHECK_TRUE(good_ll > bad_ll);
}

void log_likelihood_with_copula_returns_finite_value() {
    SpatialGEV model = create_model_with_copula();
    std::vector<double> p = current_values(model);
    double ll = model.log_likelihood(p);
    CHECK_TRUE(std::isfinite(ll));
}

void log_likelihood_with_spatial_errors_returns_finite_value() {
    SpatialGEV model = create_model_with_spatial_errors();
    std::vector<double> p = current_values(model);
    double ll = model.log_likelihood(p);
    CHECK_TRUE(std::isfinite(ll));
}

void log_likelihood_with_missing_data_handles_nan_correctly() {
    SpatialGEV model(create_data_with_missing_values(), create_test_coordinates(),
                     GeneralLinearFunction("Location"), GeneralLinearFunction("Scale"),
                     GeneralLinearFunction("Shape"));
    std::vector<double> p = current_values(model);
    double ll = model.log_likelihood(p);
    CHECK_TRUE(std::isfinite(ll));
}

void log_likelihood_site_weights_affect_result() {
    SpatialGEV model = create_test_model();
    std::vector<double> p = current_values(model);
    double ll1 = model.log_likelihood(p);
    CHECK_TRUE(std::isfinite(ll1));
    model.site_weights()[0] = 0.5;
    model.site_weights()[1] = 1.5;
    double ll2 = model.log_likelihood(p);
    CHECK_TRUE(std::isfinite(ll2));
    CHECK_TRUE(std::fabs(ll1 - ll2) > 1e-10);
}

// =====================================================================================
// DataLogLikelihood / Pointwise Tests
// =====================================================================================

void data_log_likelihood_verify_composition() {
    SpatialGEV model = create_test_model();
    std::vector<double> p = current_values(model);
    double data_ll = model.data_log_likelihood(p);
    double prior_ll = model.prior_log_likelihood(p);
    double total_ll = model.log_likelihood(p);
    CHECK_NEAR(data_ll + prior_ll, total_ll, 1e-10);
}

void data_log_likelihood_valid_parameters_returns_finite_value() {
    SpatialGEV model = create_test_model();
    std::vector<double> p = current_values(model);
    CHECK_TRUE(std::isfinite(model.data_log_likelihood(p)));
}

void pointwise_data_log_likelihood_returns_correct_count() {
    SpatialGEV model = create_test_model();
    std::vector<double> p = current_values(model);
    std::vector<double> pw = model.pointwise_data_log_likelihood(p);
    CHECK_EQ(static_cast<int>(pw.size()), model.observations());
}

void pointwise_data_log_likelihood_values_are_finite() {
    SpatialGEV model = create_test_model();
    std::vector<double> p = current_values(model);
    std::vector<double> pw = model.pointwise_data_log_likelihood(p);
    for (double v : pw) CHECK_TRUE(!std::isnan(v));
}

void pointwise_data_log_likelihood_sums_to_data_log_likelihood() {
    SpatialGEV model = create_test_model();
    std::vector<double> p = current_values(model);
    double data_ll = model.data_log_likelihood(p);
    CHECK_TRUE(std::isfinite(data_ll));
    std::vector<double> pw = model.pointwise_data_log_likelihood(p);
    double sum = 0.0;
    for (double v : pw) sum += v;
    CHECK_NEAR(data_ll, sum, 1e-6);
}

void pointwise_data_log_likelihood_components_returns_correct_count() {
    SpatialGEV model = create_test_model();
    std::vector<double> p = current_values(model);
    auto comps = model.pointwise_data_log_likelihood_components(p);
    CHECK_EQ(static_cast<int>(comps.size()), model.observations());
}

void pointwise_data_log_likelihood_components_has_correct_properties() {
    SpatialGEV model = create_test_model();
    std::vector<double> p = current_values(model);
    auto comps = model.pointwise_data_log_likelihood_components(p);
    CHECK_EQ(comps[0].index(), 0);
    CHECK_TRUE(!std::isnan(comps[0].log_likelihood()));
    CHECK_TRUE(comps[0].type() == corehydro::models::DataComponentType::Exact);
}

void pointwise_prior_log_likelihood_returns_prior_components() {
    SpatialGEV model = create_test_model();
    std::vector<double> p = current_values(model);
    auto comps = model.pointwise_prior_log_likelihood(p);
    CHECK_TRUE(static_cast<int>(comps.size()) >= model.number_of_parameters());
}

void pointwise_prior_log_likelihood_components_have_valid_log_likelihoods() {
    SpatialGEV model = create_test_model();
    std::vector<double> p = current_values(model);
    auto comps = model.pointwise_prior_log_likelihood(p);
    for (const auto& c : comps) CHECK_TRUE(!std::isnan(c.log_likelihood()));
}

// Canonical hierarchical decomposition (BestFit v2.0.1): with spatial errors enabled,
// PointwisePriorLogLikelihood emits SpatialError components in addition to the parameter priors,
// and their sum equals PriorLogLikelihood whenever every process density is finite.
void pointwise_prior_log_likelihood_emits_spatial_error_components() {
    SpatialGEV model = create_model_with_spatial_errors();
    std::vector<double> p = current_values(model);
    auto comps = model.pointwise_prior_log_likelihood(p);
    CHECK_TRUE(static_cast<int>(comps.size()) > model.number_of_parameters());
    int spatial_error_count = 0;
    double sum = 0.0;
    for (const auto& c : comps) {
        if (c.type() == corehydro::models::PriorComponentType::SpatialError) ++spatial_error_count;
        sum += c.log_likelihood();
    }
    CHECK_TRUE(spatial_error_count >= 2);  // location + scale errors enabled
    CHECK_NEAR(sum, model.prior_log_likelihood(p), 1e-10);
}

// =====================================================================================
// PDF / CDF / InverseCDF Tests
// =====================================================================================

void pdf_valid_input_returns_positive_value() {
    SpatialGEV model = create_test_model();
    for (int site = 0; site < model.sites(); ++site) {
        std::vector<double> gev = model.get_gev_parameters(site);
        double pdf = model.pdf(gev[0], site);
        CHECK_TRUE(pdf > 0 && !std::isnan(pdf));
    }
}

void cdf_valid_input_returns_value_between_zero_and_one() {
    SpatialGEV model = create_test_model();
    for (int site = 0; site < model.sites(); ++site) {
        std::vector<double> gev = model.get_gev_parameters(site);
        double cdf = model.cdf(gev[0], site);
        CHECK_TRUE(cdf >= 0 && cdf <= 1 && !std::isnan(cdf));
    }
}

void inverse_cdf_consistent_with_cdf() {
    SpatialGEV model = create_test_model();
    double probs[] = {0.1, 0.25, 0.5, 0.75, 0.9};
    for (int site = 0; site < model.sites(); ++site) {
        for (double pr : probs) {
            double q = model.inverse_cdf(pr, site);
            CHECK_NEAR(model.cdf(q, site), pr, 1e-6);
        }
    }
}

void inverse_cdf_increasing_probabilities_returns_increasing_quantiles() {
    SpatialGEV model = create_test_model();
    double probs[] = {0.1, 0.5, 0.9};
    for (int site = 0; site < model.sites(); ++site) {
        double prev = -std::numeric_limits<double>::infinity();
        for (double pr : probs) {
            double q = model.inverse_cdf(pr, site);
            CHECK_TRUE(q > prev);
            prev = q;
        }
    }
}

// =====================================================================================
// GenerateRandomValues Tests
// =====================================================================================

void generate_random_values_returns_correct_count() {
    SpatialGEV model = create_test_model();
    int sample_size = 100;
    std::vector<double> samples = model.generate_random_values(sample_size, 12345);
    CHECK_EQ(static_cast<int>(samples.size()), sample_size * model.sites());
}

void generate_random_values_zero_sample_size_throws() {
    SpatialGEV model = create_test_model();
    CHECK_THROWS(model.generate_random_values(0));
}

void generate_random_values_negative_sample_size_throws() {
    SpatialGEV model = create_test_model();
    CHECK_THROWS(model.generate_random_values(-10));
}

void generate_random_values_different_seeds_produce_different_values() {
    SpatialGEV model = create_test_model();
    std::vector<double> s1 = model.generate_random_values(50, 111);
    std::vector<double> s2 = model.generate_random_values(50, 222);
    bool any_different = false;
    for (std::size_t i = 0; i < s1.size(); ++i)
        if (std::fabs(s1[i] - s2[i]) > 1e-10) {
            any_different = true;
            break;
        }
    CHECK_TRUE(any_different);
}

void generate_random_values_same_seed_produces_reproducible_values() {
    SpatialGEV model = create_test_model();
    std::vector<double> s1 = model.generate_random_values(50, 12345);
    std::vector<double> s2 = model.generate_random_values(50, 12345);
    CHECK_EQ(s1.size(), s2.size());
    for (std::size_t i = 0; i < s1.size(); ++i) CHECK_NEAR(s1[i], s2[i], 0.0);  // bit-for-bit
}

void generate_random_values_produces_positive_values() {
    SpatialGEV model = create_test_model();
    std::vector<double> samples = model.generate_random_values(1000, 12345);
    int positive = 0;
    for (double s : samples)
        if (s > 0) ++positive;
    double ratio = static_cast<double>(positive) / static_cast<double>(samples.size());
    CHECK_TRUE(ratio > 0.95);
}

// =====================================================================================
// Clone Tests
// =====================================================================================

void clone_creates_independent_copy() {
    SpatialGEV original = create_test_model();
    original.site_weights()[0] = 2.0;
    SpatialGEV clone = original.clone();
    original.site_weights()[0] = 5.0;
    CHECK_NEAR(clone.site_weights()[0], 2.0, 1e-10);
}

void clone_preserves_configuration() {
    SpatialGEV original = create_test_model();
    original.set_use_log_link_for_location(false);
    original.set_use_log_link_for_scale(false);
    SpatialGEV clone = original.clone();
    CHECK_EQ(clone.use_log_link_for_location(), original.use_log_link_for_location());
    CHECK_EQ(clone.use_log_link_for_scale(), original.use_log_link_for_scale());
    CHECK_EQ(clone.use_copula_dependence(), original.use_copula_dependence());
    CHECK_EQ(clone.use_location_errors(), original.use_location_errors());
}

void clone_preserves_dimensions() {
    SpatialGEV original = create_test_model();
    SpatialGEV clone = original.clone();
    CHECK_EQ(clone.sites(), original.sites());
    CHECK_EQ(clone.observations(), original.observations());
    CHECK_EQ(clone.number_of_parameters(), original.number_of_parameters());
}

void clone_with_copula_preserves_copula() {
    SpatialGEV original = create_model_with_copula();
    SpatialGEV clone = original.clone();
    CHECK_TRUE(clone.use_copula_dependence());
    CHECK_TRUE(clone.spatial_dependence() != nullptr);
}

void clone_with_spatial_errors_preserves_errors() {
    SpatialGEV original = create_model_with_spatial_errors();
    SpatialGEV clone = original.clone();
    CHECK_TRUE(clone.use_location_errors());
    CHECK_TRUE(clone.use_scale_errors());
    CHECK_TRUE(clone.location_errors() != nullptr);
    CHECK_TRUE(clone.scale_errors() != nullptr);
}

// =====================================================================================
// Validation Tests
// =====================================================================================

void validate_valid_model_returns_valid() {
    SpatialGEV model = create_test_model();
    CHECK_TRUE(model.validate().is_valid);
}

void validate_copula_enabled_but_null_returns_invalid() {
    SpatialGEV model = create_test_model();
    model.set_use_copula_dependence(true);
    auto result = model.validate();
    CHECK_TRUE(!result.is_valid);
    bool mentions_copula = false;
    for (const auto& m : result.validation_messages)
        if (m.find("Copula") != std::string::npos) mentions_copula = true;
    CHECK_TRUE(mentions_copula);
}

void validate_location_errors_enabled_but_null_returns_invalid() {
    SpatialGEV model = create_test_model();
    model.set_use_location_errors(true);
    CHECK_TRUE(!model.validate().is_valid);
}

void validate_scale_errors_enabled_but_null_returns_invalid() {
    SpatialGEV model = create_test_model();
    model.set_use_scale_errors(true);
    CHECK_TRUE(!model.validate().is_valid);
}

void validate_shape_errors_enabled_but_null_returns_invalid() {
    SpatialGEV model = create_test_model();
    model.set_use_shape_errors(true);
    CHECK_TRUE(!model.validate().is_valid);
}

void validate_with_copula_returns_valid() {
    SpatialGEV model = create_model_with_copula();
    CHECK_TRUE(model.validate().is_valid);
}

void validate_with_spatial_errors_returns_valid() {
    SpatialGEV model = create_model_with_spatial_errors();
    CHECK_TRUE(model.validate().is_valid);
}

// =====================================================================================
// Edge Cases
// =====================================================================================

void model_with_two_sites_works_correctly() {
    auto [data, coords] = create_minimal_test_data();
    SpatialGEV model(data, coords, GeneralLinearFunction("Location"),
                     GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    CHECK_TRUE(model.validate().is_valid);
    std::vector<double> p = current_values(model);
    CHECK_TRUE(std::isfinite(model.log_likelihood(p)));
}

void model_zero_weight_excludes_site() {
    SpatialGEV model = create_test_model();
    std::vector<double> p = current_values(model);
    double all_sites = model.log_likelihood(p);
    CHECK_TRUE(std::isfinite(all_sites));
    model.site_weights()[0] = 0.0;
    double exclude_one = model.log_likelihood(p);
    CHECK_TRUE(std::isfinite(exclude_one));
    CHECK_TRUE(std::fabs(all_sites - exclude_one) > 1e-10);
}

void model_all_nan_at_one_site_handles_correctly() {
    Grid data = create_test_at_site_data();
    for (int i = 0; i < 30; ++i) data[i][2] = std::numeric_limits<double>::quiet_NaN();
    SpatialGEV model(data, create_test_coordinates(), GeneralLinearFunction("Location"),
                     GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    std::vector<double> p = current_values(model);
    CHECK_TRUE(std::isfinite(model.log_likelihood(p)));
}

// =====================================================================================
// Link Function Tests
// =====================================================================================

void log_link_location_produces_positive_values() {
    SpatialGEV model = create_test_model();
    for (int site = 0; site < model.sites(); ++site)
        CHECK_TRUE(model.get_gev_parameters(site)[0] > 0);
}

void log_link_scale_produces_positive_values() {
    SpatialGEV model = create_test_model();
    for (int site = 0; site < model.sites(); ++site)
        CHECK_TRUE(model.get_gev_parameters(site)[1] > 0);
}

void identity_link_scale_enforces_positive_constraint() {
    SpatialGEV model = create_test_model();
    model.set_use_log_link_for_scale(false);
    model.set_default_parameters();
    CHECK_TRUE(model.get_gev_parameters(0)[1] > 0);
}

// =====================================================================================
// Uncertainty / Effective-Sample-Size Helpers
// =====================================================================================

void compute_intersite_correlation_returns_valid_matrix() {
    SpatialGEV model = create_test_model();
    Grid corr = model.compute_intersite_correlation();
    CHECK_EQ(static_cast<int>(corr.size()), model.sites());
    CHECK_EQ(static_cast<int>(corr[0].size()), model.sites());
    for (int i = 0; i < model.sites(); ++i) CHECK_NEAR(corr[i][i], 1.0, 1e-10);
    for (int i = 0; i < model.sites(); ++i)
        for (int j = i + 1; j < model.sites(); ++j) CHECK_NEAR(corr[i][j], corr[j][i], 1e-10);
    for (int i = 0; i < model.sites(); ++i)
        for (int j = 0; j < model.sites(); ++j)
            CHECK_TRUE(corr[i][j] >= -1 && corr[i][j] <= 1);
}

void compute_effective_sample_size_returns_positive_value() {
    SpatialGEV model = create_test_model();
    double n_eff = model.compute_effective_sample_size();
    CHECK_TRUE(n_eff > 0);
    CHECK_TRUE(n_eff <= model.observations() * model.sites());
}

void compute_effective_sample_size_with_custom_matrix_works_correctly() {
    SpatialGEV model = create_test_model();
    Grid corr(model.sites(), std::vector<double>(model.sites(), 0.0));
    for (int i = 0; i < model.sites(); ++i)
        for (int j = 0; j < model.sites(); ++j) corr[i][j] = (i == j) ? 1.0 : 0.5;
    double n_eff = model.compute_effective_sample_size(corr);
    // n_eff = 30*5 / (1 + 4*0.5) = 150 / 3 = 50
    double expected =
        (model.observations() * model.sites()) / (1.0 + (model.sites() - 1) * 0.5);
    CHECK_NEAR(n_eff, expected, 1e-6);
}

void compute_variance_inflation_factor_returns_valid_value() {
    SpatialGEV model = create_test_model();
    CHECK_TRUE(model.compute_variance_inflation_factor() >= 1.0);
}

void compute_variance_inflation_factor_with_known_correlation_returns_correct_value() {
    SpatialGEV model = create_test_model();
    Grid corr(model.sites(), std::vector<double>(model.sites(), 0.0));
    for (int i = 0; i < model.sites(); ++i)
        for (int j = 0; j < model.sites(); ++j) corr[i][j] = (i == j) ? 1.0 : 0.3;
    double vif = model.compute_variance_inflation_factor(corr);
    // VIF = 1 + (Sites-1)*0.3 = 1 + 4*0.3 = 2.2
    double expected = 1.0 + (model.sites() - 1) * 0.3;
    CHECK_NEAR(vif, expected, 1e-6);
}

void compute_effective_sample_size_weights_updates_site_weights() {
    SpatialGEV model = create_test_model();
    model.compute_effective_sample_size_weights();
    CHECK_EQ(static_cast<int>(model.site_weights().size()), model.sites());
    double sum = 0.0;
    for (int i = 0; i < model.sites(); ++i) {
        CHECK_TRUE(model.site_weights()[i] > 0);
        sum += model.site_weights()[i];
    }
    CHECK_NEAR(sum, static_cast<double>(model.sites()), 1e-6);
}

void compute_effective_sample_size_weights_with_custom_matrix_works_correctly() {
    SpatialGEV model = create_test_model();
    Grid corr(model.sites(), std::vector<double>(model.sites(), 0.0));
    for (int i = 0; i < model.sites(); ++i)
        for (int j = 0; j < model.sites(); ++j) corr[i][j] = (i == j) ? 1.0 : 0.0;
    model.compute_effective_sample_size_weights(corr);
    for (int i = 0; i < model.sites(); ++i) CHECK_NEAR(model.site_weights()[i], 1.0, 1e-6);
}

void compute_effective_sample_size_weights_mismatched_matrix_throws() {
    SpatialGEV model = create_test_model();
    Grid wrong(3, std::vector<double>(3, 0.0));
    CHECK_THROWS(model.compute_effective_sample_size_weights(wrong));
}

void configure_for_proper_coverage_enables_required_components() {
    SpatialGEV model = create_test_model();
    model.configure_for_proper_coverage();
    CHECK_TRUE(model.use_copula_dependence());
    CHECK_TRUE(model.spatial_dependence() != nullptr);
    CHECK_TRUE(model.use_location_errors());
    CHECK_TRUE(model.location_errors() != nullptr);
}

void configure_for_proper_coverage_with_optional_errors_enables_all_components() {
    SpatialGEV model = create_test_model();
    model.configure_for_proper_coverage(CorrelationFunctionType::Spherical, true, true);
    CHECK_TRUE(model.use_copula_dependence());
    CHECK_TRUE(model.use_location_errors());
    CHECK_TRUE(model.use_scale_errors());
    CHECK_TRUE(model.use_shape_errors());
    CHECK_TRUE(model.scale_errors() != nullptr);
    CHECK_TRUE(model.shape_errors() != nullptr);
}

void configure_for_proper_coverage_rebuilds_parameter_list() {
    SpatialGEV model = create_test_model();
    int original = model.number_of_parameters();
    model.configure_for_proper_coverage(CorrelationFunctionType::Exponential, true, false);
    CHECK_TRUE(model.number_of_parameters() > original);
}

// =====================================================================================
// PredictAtUngauged / GetGEVAtUngauged
// =====================================================================================

void predict_at_ungauged_returns_valid_gev_parameters() {
    SpatialGEV model = create_test_model();
    std::vector<double> new_coords{25.0, 10.0};
    auto [gev_params, err_var] = model.predict_at_ungauged(new_coords);
    CHECK_EQ(static_cast<int>(gev_params.size()), 3);
    CHECK_TRUE(!std::isnan(gev_params[0]) && gev_params[0] > 0);
    CHECK_TRUE(!std::isnan(gev_params[1]) && gev_params[1] > 0);
    CHECK_TRUE(!std::isnan(gev_params[2]));
}

void predict_at_ungauged_returns_error_variances() {
    SpatialGEV model = create_test_model();
    std::vector<double> new_coords{25.0, 10.0};
    auto [gev_params, err_var] = model.predict_at_ungauged(new_coords);
    CHECK_EQ(static_cast<int>(err_var.size()), 3);
    CHECK_NEAR(err_var[0], 0.0, 1e-10);
    CHECK_NEAR(err_var[1], 0.0, 1e-10);
    CHECK_NEAR(err_var[2], 0.0, 1e-10);
}

void predict_at_ungauged_with_spatial_errors_returns_non_negative_variances() {
    SpatialGEV model = create_model_with_spatial_errors();
    std::vector<double> new_coords{25.0, 10.0};
    auto [gev_params, err_var] = model.predict_at_ungauged(new_coords);
    CHECK_TRUE(err_var[0] >= 0);
    CHECK_TRUE(err_var[1] >= 0);
}

void predict_at_ungauged_invalid_coordinates_throws() {
    SpatialGEV model = create_test_model();
    std::vector<double> bad{1.0};
    CHECK_THROWS(model.predict_at_ungauged(bad));
}

void get_gev_at_ungauged_returns_valid_distribution() {
    SpatialGEV model = create_test_model();
    std::vector<double> new_coords{25.0, 10.0};
    GeneralizedExtremeValue gev = model.get_gev_at_ungauged(new_coords);
    double q = gev.inverse_cdf(0.99);
    CHECK_TRUE(!std::isnan(q) && q > 0);
    CHECK_NEAR(gev.cdf(q), 0.99, 1e-6);
}

void get_gev_at_ungauged_at_existing_site_matches_site_gev() {
    SpatialGEV model = create_test_model();
    Grid coords = create_test_coordinates();
    std::vector<double> site0{coords[0][0], coords[0][1]};
    GeneralizedExtremeValue predicted = model.get_gev_at_ungauged(site0);
    std::vector<double> site0_params = model.get_gev_parameters(0);
    CHECK_NEAR(predicted.xi(), site0_params[0], 1e-6);
    CHECK_NEAR(predicted.alpha(), site0_params[1], 1e-6);
    CHECK_NEAR(predicted.kappa(), site0_params[2], 1e-6);
}

// =====================================================================================
// BestFit v2.0.1 Tests: Clone Fixes, Canonical Hierarchical Decomposition,
// Observed-Site Copula Marginalization, Finite Site-Parameter Guard, Log-Space Error
// Bounds, Reduced/Resampled Model Factories, Dependent Copula Simulation, Correlation-
// Heuristic Weights, and Distance Metric Propagation
// =====================================================================================

void clone_with_copula_preserves_parameter_structure() {
    SpatialGEV original = create_model_with_copula();
    std::vector<double> values = current_values(original);

    SpatialGEV clone = original.clone();

    CHECK_EQ(clone.number_of_parameters(), original.number_of_parameters());
    clone.set_parameter_values(values);
    for (std::size_t i = 0; i < values.size(); ++i)
        CHECK_NEAR(clone.parameters()[i].value(), values[i], 0.0);
    CHECK_NEAR(clone.data_log_likelihood(values), original.data_log_likelihood(values), 1e-10);
}

void clone_with_spatial_errors_preserves_parameter_structure() {
    SpatialGEV original = create_model_with_spatial_errors();
    std::vector<double> values = current_values(original);

    SpatialGEV clone = original.clone();

    CHECK_EQ(clone.number_of_parameters(), original.number_of_parameters());
    clone.set_parameter_values(values);
    for (std::size_t i = 0; i < values.size(); ++i)
        CHECK_NEAR(clone.parameters()[i].value(), values[i], 0.0);
    CHECK_NEAR(clone.log_likelihood(values), original.log_likelihood(values), 1e-10);
}

void clone_preserves_parameter_values_bounds_and_priors() {
    SpatialGEV original = create_model_with_copula();
    original.parameters()[0].set_value(17.5);
    double v1 = original.parameters()[1].value() + 0.25;
    original.parameters()[1].set_value(v1);
    original.parameters()[1].set_lower_bound(v1 - 2.0);
    original.parameters()[1].set_upper_bound(v1 + 2.0);
    original.parameters()[1].set_prior_distribution(std::make_unique<Normal>(v1, 0.5));
    std::vector<double> values = current_values(original);
    original.set_parameter_values(values);

    SpatialGEV clone = original.clone();

    for (int i = 0; i < original.number_of_parameters(); ++i) {
        CHECK_NEAR(clone.parameters()[i].value(), original.parameters()[i].value(), 0.0);
        CHECK_NEAR(clone.parameters()[i].lower_bound(), original.parameters()[i].lower_bound(),
                   0.0);
        CHECK_NEAR(clone.parameters()[i].upper_bound(), original.parameters()[i].upper_bound(),
                   0.0);
    }
    CHECK_TRUE(dynamic_cast<const Normal*>(&clone.parameters()[1].prior_distribution()) != nullptr);
    CHECK_NEAR(clone.log_likelihood(values), original.log_likelihood(values), 1e-10);
    clone.parameters()[0].set_value(99.0);
    CHECK_NEAR(original.parameters()[0].value(), 17.5, 0.0);
}

void compute_correlation_heuristic_site_weights_pins_formula_and_alias() {
    SpatialGEV model = create_test_model();
    Grid corr{{1.0, 0.8, 0.2, 0.1, 0.0},
              {0.8, 1.0, 0.3, 0.2, 0.1},
              {0.2, 0.3, 1.0, 0.6, 0.2},
              {0.1, 0.2, 0.6, 1.0, 0.4},
              {0.0, 0.1, 0.2, 0.4, 1.0}};

    model.compute_correlation_heuristic_site_weights(corr);
    std::vector<double> weights = model.site_weights();

    std::vector<double> expected(5, 0.0);
    double sum = 0.0;
    for (int j = 0; j < 5; ++j) {
        double mean_abs = 0.0;
        for (int k = 0; k < 5; ++k) {
            if (k != j) mean_abs += std::fabs(corr[j][k]);
        }
        mean_abs /= 4.0;
        expected[j] = 1.0 / (1.0 + 4.0 * mean_abs);
        sum += expected[j];
    }
    for (int j = 0; j < 5; ++j) CHECK_NEAR(weights[j], expected[j] * 5.0 / sum, 1e-12);
    CHECK_TRUE(weights[0] < weights[4]);

    model.compute_effective_sample_size_weights(corr);
    for (int j = 0; j < 5; ++j) CHECK_NEAR(model.site_weights()[j], weights[j], 0.0);
}

void model_large_data_matrix_returns_finite_likelihood() {
    Grid data(100, std::vector<double>(10, 0.0));
    Grid coords(10, std::vector<double>(2, 0.0));
    MersenneTwister rng(12345);
    GeneralizedExtremeValue dist(100.0, 20.0, 0.0);

    for (int site = 0; site < 10; ++site) {
        coords[site][0] = site * 10.0;
        coords[site][1] = rng.next_double() * 5.0;
    }
    for (int obs = 0; obs < 100; ++obs) {
        for (int site = 0; site < 10; ++site) data[obs][site] = dist.inverse_cdf(rng.next_double());
    }

    SpatialGEV model(data, coords, GeneralLinearFunction("Location"),
                     GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    std::vector<double> p = current_values(model);
    double ll = model.log_likelihood(p);
    CHECK_EQ(model.sites(), 10);
    CHECK_EQ(model.observations(), 100);
    CHECK_TRUE(std::isfinite(ll));
}

std::pair<SpatialGEV, std::vector<double>> create_copula_model_with_missing_sites() {
    Grid data = create_test_at_site_data();
    data[3][1] = std::numeric_limits<double>::quiet_NaN();
    data[7][0] = std::numeric_limits<double>::quiet_NaN();
    data[7][4] = std::numeric_limits<double>::quiet_NaN();
    Grid coords = create_test_coordinates();
    SpatialGEV model(data, coords, GeneralLinearFunction("Location"),
                     GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    model.set_spatial_dependence(GaussianCopula(coords, CorrelationFunctionType::Exponential));
    model.set_use_copula_dependence(true);
    model.set_default_parameters();
    std::vector<double> params = current_values(model);
    params[0] = 20.0;
    model.set_parameter_values(params);
    return {std::move(model), std::move(params)};
}

std::pair<double, double> expected_row_log_likelihood(SpatialGEV& model, int row) {
    std::vector<int> observed;
    std::vector<double> z(static_cast<std::size_t>(model.sites()), 0.0);
    double marginals = 0.0;
    for (int j = 0; j < model.sites(); ++j) {
        double value = model.at_site_data()[row][j];
        if (std::isnan(value)) continue;
        GeneralizedExtremeValue gev;
        gev.set_parameters(model.get_gev_parameters(j));
        marginals += gev.log_pdf(value);
        z[j] = Normal::standard_z(gev.cdf(value));
        observed.push_back(j);
    }
    double placeholder =
        observed.empty() ? 0.0 : marginals + model.spatial_dependence()->log_pdf(z);
    double expected = observed.size() >= 2
                          ? marginals + model.spatial_dependence()->log_pdf(z, observed)
                          : marginals;
    return {expected, placeholder};
}

void data_log_likelihood_with_copula_and_missing_sites_uses_observed_site_copula_submatrix() {
    auto [model, params] = create_copula_model_with_missing_sites();
    std::vector<double> pointwise = model.pointwise_data_log_likelihood(params);
    double expected_total = 0.0;
    for (int i = 0; i < model.observations(); ++i) {
        auto [expected, placeholder] = expected_row_log_likelihood(model, i);
        CHECK_NEAR(pointwise[i], expected, 1e-10);
        if (i == 3 || i == 7) {
            CHECK_TRUE(std::fabs(pointwise[i] - placeholder) > 1e-6);
        }
        expected_total += expected;
    }
    double scalar = model.data_log_likelihood(params);
    CHECK_NEAR(scalar, expected_total, 1e-8);
    double pw_sum = 0.0;
    for (double v : pointwise) pw_sum += v;
    CHECK_NEAR(pw_sum, scalar, 1e-8);
}

void data_log_likelihood_with_copula_single_observed_site_row_has_no_dependence_term() {
    Grid data = create_test_at_site_data();
    for (int j = 0; j < 5; ++j) {
        if (j != 2) data[5][j] = std::numeric_limits<double>::quiet_NaN();
    }
    Grid coords = create_test_coordinates();
    SpatialGEV model(data, coords, GeneralLinearFunction("Location"),
                     GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    model.set_spatial_dependence(GaussianCopula(coords, CorrelationFunctionType::Exponential));
    model.set_use_copula_dependence(true);
    model.set_default_parameters();
    std::vector<double> params = current_values(model);
    params[0] = 20.0;
    model.set_parameter_values(params);

    GeneralizedExtremeValue gev;
    gev.set_parameters(model.get_gev_parameters(2));
    double expected = gev.log_pdf(data[5][2]);

    std::vector<double> pointwise = model.pointwise_data_log_likelihood(params);
    CHECK_NEAR(pointwise[5], expected, 1e-12);
    double pw_sum = 0.0;
    for (double v : pointwise) pw_sum += v;
    CHECK_NEAR(pw_sum, model.data_log_likelihood(params), 1e-8);
}

void data_log_likelihood_with_copula_fully_missing_row_contributes_nothing() {
    Grid full = create_test_at_site_data();
    Grid with_missing_row = full;
    for (int j = 0; j < 5; ++j) with_missing_row[9][j] = std::numeric_limits<double>::quiet_NaN();
    Grid reduced;
    reduced.reserve(29);
    for (int i = 0; i < 30; ++i) {
        if (i != 9) reduced.push_back(full[i]);
    }
    Grid coords = create_test_coordinates();

    SpatialGEV model_with_row(with_missing_row, coords, GeneralLinearFunction("Location"),
                              GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    model_with_row.set_spatial_dependence(
        GaussianCopula(coords, CorrelationFunctionType::Exponential));
    model_with_row.set_use_copula_dependence(true);
    model_with_row.set_default_parameters();

    SpatialGEV model_without_row(reduced, coords, GeneralLinearFunction("Location"),
                                 GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    model_without_row.set_spatial_dependence(
        GaussianCopula(coords, CorrelationFunctionType::Exponential));
    model_without_row.set_use_copula_dependence(true);
    model_without_row.set_default_parameters();

    std::vector<double> params = current_values(model_with_row);
    params[0] = 20.0;

    std::vector<double> pointwise = model_with_row.pointwise_data_log_likelihood(params);
    CHECK_EQ(static_cast<int>(pointwise.size()), 30);
    CHECK_NEAR(pointwise[9], 0.0, 0.0);
    CHECK_NEAR(model_with_row.data_log_likelihood(params),
               model_without_row.data_log_likelihood(params), 1e-10);
}

void prior_log_likelihood_with_spatial_errors_holds_gaussian_process_densities() {
    SpatialGEV model = create_model_with_spatial_errors();
    std::vector<double> params = current_values(model);

    int loc_block = 3;
    int scl_block = loc_block + model.location_errors()->number_of_parameters();
    CHECK_EQ(model.location_errors()->number_of_parameters(), 7);
    params[loc_block] = 0.30;
    params[loc_block + 1] = 30.0;
    const double loc_errs[5] = {0.05, -0.04, 0.02, 0.01, -0.03};
    const double scl_errs[5] = {-0.02, 0.03, 0.01, -0.01, 0.02};
    for (int j = 0; j < 5; ++j) {
        params[loc_block + 2 + j] = loc_errs[j];
        params[scl_block + 2 + j] = scl_errs[j];
    }
    params[scl_block] = 0.20;
    params[scl_block + 1] = 15.0;
    model.set_parameter_values(params);

    double parameter_priors = 0.0;
    for (std::size_t i = 0; i < params.size(); ++i)
        parameter_priors += model.parameters()[i].prior_distribution().log_pdf(params[i]);
    double process_density = model.location_errors()->log_pdf() + model.scale_errors()->log_pdf();
    CHECK_TRUE(std::isfinite(process_density) && process_density != 0.0);

    double marginals = 0.0;
    for (int j = 0; j < model.sites(); ++j) {
        GeneralizedExtremeValue gev;
        gev.set_parameters(model.get_gev_parameters(j));
        for (int i = 0; i < model.observations(); ++i)
            marginals += gev.log_pdf(model.at_site_data()[i][j]);
    }

    double data = model.data_log_likelihood(params);
    double prior = model.prior_log_likelihood(params);
    auto comps = model.pointwise_prior_log_likelihood(params);
    auto pw_data = model.pointwise_data_log_likelihood(params);

    double pw_data_sum = 0.0;
    for (double v : pw_data) pw_data_sum += v;
    double pw_prior_sum = 0.0;
    int spatial_error_comps = 0;
    for (const auto& c : comps) {
        pw_prior_sum += c.log_likelihood();
        if (c.type() == corehydro::models::PriorComponentType::SpatialError)
            ++spatial_error_comps;
    }

    CHECK_NEAR(data, marginals, 1e-8);
    CHECK_NEAR(pw_data_sum, data, 1e-8);
    CHECK_NEAR(prior, parameter_priors + process_density, 1e-10);
    CHECK_NEAR(pw_prior_sum, prior, 1e-10);
    CHECK_EQ(spatial_error_comps, 2);
    CHECK_NEAR(model.log_likelihood(params), data + prior, 1e-8);
}

void prior_log_likelihood_with_spatial_errors_does_not_mutate_model_state() {
    SpatialGEV model = create_model_with_spatial_errors();
    std::vector<double> current = current_values(model);
    std::vector<double> other = current;
    for (std::size_t i = 0; i < other.size(); ++i) other[i] += 0.01 * static_cast<double>(i + 1);

    double prior = model.prior_log_likelihood(other);
    CHECK_TRUE(!std::isnan(prior));
    std::vector<double> after = current_values(model);
    for (std::size_t i = 0; i < current.size(); ++i) CHECK_NEAR(after[i], current[i], 0.0);
}

void create_reduced_model_with_copula_removes_held_out_site() {
    SpatialGEV original = create_model_with_copula();
    original.set_site_weights({1.0, 0.9, 0.8, 0.7, 0.6});
    original.parameters()[0].set_value(22.0);
    original.parameters()[0].set_upper_bound(250.0);
    original.set_parameter_values(current_values(original));

    SpatialGEV reduced = original.create_reduced_model(2);

    CHECK_EQ(reduced.sites(), 4);
    CHECK_EQ(reduced.observations(), original.observations());
    CHECK_EQ(reduced.spatial_dependence()->sites(), 4);
    CHECK_EQ(reduced.number_of_parameters(), original.number_of_parameters());
    const double expected_w[4] = {1.0, 0.9, 0.7, 0.6};
    const int kept[4] = {0, 1, 3, 4};
    for (int r = 0; r < 4; ++r) {
        CHECK_NEAR(reduced.site_weights()[r], expected_w[r], 0.0);
        CHECK_NEAR(reduced.coordinates()[r][0], original.coordinates()[kept[r]][0], 0.0);
        CHECK_NEAR(reduced.coordinates()[r][1], original.coordinates()[kept[r]][1], 0.0);
        for (int i = 0; i < original.observations(); ++i)
            CHECK_NEAR(reduced.at_site_data()[i][r], original.at_site_data()[i][kept[r]], 0.0);
    }
    for (int i = 0; i < original.number_of_parameters(); ++i) {
        CHECK_NEAR(reduced.parameters()[i].value(), original.parameters()[i].value(), 0.0);
        CHECK_NEAR(reduced.parameters()[i].lower_bound(), original.parameters()[i].lower_bound(),
                   0.0);
        CHECK_NEAR(reduced.parameters()[i].upper_bound(), original.parameters()[i].upper_bound(),
                   0.0);
    }
    CHECK_TRUE(reduced.use_copula_dependence());
    CHECK_EQ(reduced.use_log_link_for_location(), original.use_log_link_for_location());
    CHECK_EQ(reduced.use_log_link_for_scale(), original.use_log_link_for_scale());
    CHECK_TRUE(reduced.validate().is_valid);
}

void create_reduced_model_with_copula_is_independent_of_held_out_site() {
    SpatialGEV original = create_model_with_copula();
    std::vector<double> values = current_values(original);
    values[0] = 20.0;
    original.set_parameter_values(values);

    SpatialGEV reduced = original.create_reduced_model(1);
    double reduced_ll = reduced.data_log_likelihood(values);

    Grid data(30, std::vector<double>(4, 0.0));
    Grid coords(4, std::vector<double>(2, 0.0));
    const int kept[4] = {0, 2, 3, 4};
    for (int r = 0; r < 4; ++r) {
        coords[r] = original.coordinates()[kept[r]];
        for (int i = 0; i < 30; ++i) data[i][r] = original.at_site_data()[i][kept[r]];
    }
    SpatialGEV direct(data, coords, GeneralLinearFunction("Location"),
                      GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    direct.set_spatial_dependence(GaussianCopula(coords, CorrelationFunctionType::Exponential));
    direct.set_use_copula_dependence(true);
    direct.set_default_parameters();

    CHECK_NEAR(reduced_ll, direct.data_log_likelihood(values), 1e-10);
}

void create_reduced_model_with_covariate_trend_removes_held_out_row() {
    Grid data = create_test_at_site_data();
    Grid coords = create_test_coordinates();
    Matrix covariates(5, 2);
    for (int j = 0; j < 5; ++j) {
        covariates(j, 0) = coords[j][0];
        covariates(j, 1) = coords[j][1];
    }
    SpatialGEV original(data, coords, GeneralLinearFunction("Location", covariates),
                        GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    original.parameters()[1].set_value(0.01);
    original.parameters()[2].set_value(-0.02);
    original.parameters()[1].set_prior_distribution(std::make_unique<Normal>(0.0, 0.1));
    original.set_parameter_values(current_values(original));

    SpatialGEV reduced = original.create_reduced_model(3);

    CHECK_EQ(reduced.location().number_of_covariates(), 2);
    CHECK_TRUE(reduced.location().covariates().has_value());
    CHECK_EQ(reduced.location().covariates()->number_of_rows(), 4);
    CHECK_EQ(reduced.number_of_parameters(), original.number_of_parameters());
    CHECK_TRUE(dynamic_cast<const Normal*>(&reduced.parameters()[1].prior_distribution()) !=
               nullptr);
    const int kept[4] = {0, 1, 2, 4};
    for (int r = 0; r < 4; ++r) {
        CHECK_NEAR(reduced.location().predict(r), original.location().predict(kept[r]), 1e-12);
        auto gp_orig = original.get_gev_parameters(kept[r]);
        auto gp_red = reduced.get_gev_parameters(r);
        for (int k = 0; k < 3; ++k) CHECK_NEAR(gp_red[k], gp_orig[k], 1e-12);
    }
}

void create_reduced_model_with_latent_errors_removes_held_out_latent_error() {
    SpatialGEV original = create_model_with_spatial_errors();
    std::vector<double> values = current_values(original);
    values[3] = 0.3;
    values[4] = 25.0;
    for (int j = 0; j < 5; ++j) {
        values[5 + j] = 0.01 * (j + 1);
        values[12 + j] = -0.02 * (j + 1);
    }
    values[10] = 0.2;
    values[11] = 15.0;
    original.set_parameter_values(values);

    SpatialGEV reduced = original.create_reduced_model(2);

    CHECK_EQ(reduced.number_of_parameters(), 15);
    CHECK_EQ(reduced.location_errors()->sites(), 4);
    CHECK_NEAR(reduced.parameters()[3].value(), 0.3, 0.0);
    CHECK_NEAR(reduced.parameters()[4].value(), 25.0, 0.0);
    const double exp_loc[4] = {0.01, 0.02, 0.04, 0.05};
    const double exp_scl[4] = {-0.02, -0.04, -0.08, -0.10};
    for (int r = 0; r < 4; ++r) {
        CHECK_NEAR(reduced.parameters()[5 + r].value(), exp_loc[r], 0.0);
        CHECK_NEAR(reduced.parameters()[11 + r].value(), exp_scl[r], 0.0);
    }
    CHECK_NEAR(reduced.parameters()[9].value(), 0.2, 0.0);
    CHECK_NEAR(reduced.parameters()[10].value(), 15.0, 0.0);
    const int kept[4] = {0, 1, 3, 4};
    for (int r = 0; r < 4; ++r) {
        auto gp_orig = original.get_gev_parameters(kept[r]);
        auto gp_red = reduced.get_gev_parameters(r);
        for (int k = 0; k < 3; ++k) CHECK_NEAR(gp_red[k], gp_orig[k], 1e-12);
    }
    std::vector<double> red_vals = current_values(reduced);
    CHECK_TRUE(std::isfinite(reduced.log_likelihood(red_vals)));
}

void create_reduced_model_invalid_site_throws() {
    SpatialGEV model = create_test_model();
    CHECK_THROWS(model.create_reduced_model(-1));
    CHECK_THROWS(model.create_reduced_model(5));

    // Single-site model cannot leave one out.
    Grid one_site_data(5, std::vector<double>{100.0});
    Grid one_site_coord{{0.0, 0.0}};
    SpatialGEV single(one_site_data, one_site_coord, GeneralLinearFunction("Location"),
                      GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    CHECK_THROWS(single.create_reduced_model(0));
}

double normal_score_correlation(const SpatialGEV& model, const std::vector<double>& samples,
                                int sample_size, int site_a, int site_b) {
    std::vector<double> a(static_cast<std::size_t>(sample_size));
    std::vector<double> b(static_cast<std::size_t>(sample_size));
    for (int i = 0; i < sample_size; ++i) {
        a[i] = Normal::standard_z(model.cdf(samples[site_a * sample_size + i], site_a));
        b[i] = Normal::standard_z(model.cdf(samples[site_b * sample_size + i], site_b));
    }
    return corehydro::numerics::data::pearson(a, b);
}

void generate_random_values_with_copula_reproduces_fitted_dependence() {
    SpatialGEV model = create_model_with_copula();
    std::vector<double> values = current_values(model);
    values[0] = 20.0;
    model.set_parameter_values(values);
    const int sample_size = 4000;
    const double dist = corehydro::numerics::distance(
        model.coordinates()[0][0], model.coordinates()[0][1], model.coordinates()[1][0],
        model.coordinates()[1][1]);
    const double expected = std::exp(-dist / 20.0);

    std::vector<double> samples = model.generate_random_values(sample_size, 12345);
    double actual = normal_score_correlation(model, samples, sample_size, 0, 1);

    CHECK_EQ(static_cast<int>(samples.size()), sample_size * model.sites());
    CHECK_NEAR(actual, expected, 0.05);
}

void generate_random_values_without_copula_simulates_independent_sites() {
    SpatialGEV model = create_test_model();
    const int sample_size = 4000;
    std::vector<double> samples = model.generate_random_values(sample_size, 12345);
    double actual = normal_score_correlation(model, samples, sample_size, 0, 1);
    CHECK_NEAR(actual, 0.0, 0.05);
}

void generate_random_values_without_copula_matches_historical_site_major_algorithm() {
    SpatialGEV model = create_test_model();
    const int sample_size = 25;
    const int seed = 2468;
    std::vector<double> samples = model.generate_random_values(sample_size, seed);

    MersenneTwister rng(static_cast<std::uint32_t>(seed));
    std::size_t idx = 0;
    for (int s = 0; s < model.sites(); ++s) {
        auto gp = model.get_gev_parameters(s);
        GeneralizedExtremeValue gev(gp[0], gp[1], gp[2]);
        for (int i = 0; i < sample_size; ++i) {
            CHECK_NEAR(samples[idx++], gev.inverse_cdf(rng.next_double()), 0.0);
        }
    }
}

void generate_random_values_with_copula_is_reproducible_and_keeps_marginals() {
    SpatialGEV model = create_model_with_copula();
    std::vector<double> values = current_values(model);
    values[0] = 20.0;
    model.set_parameter_values(values);

    std::vector<double> first = model.generate_random_values(300, 777);
    std::vector<double> second = model.generate_random_values(300, 777);
    std::vector<double> other = model.generate_random_values(300, 778);

    CHECK_EQ(first.size(), second.size());
    bool any_diff = false;
    for (std::size_t i = 0; i < first.size(); ++i) {
        CHECK_NEAR(first[i], second[i], 0.0);
        if (first[i] != other[i]) any_diff = true;
    }
    CHECK_TRUE(any_diff);

    for (int s = 0; s < model.sites(); ++s) {
        auto gp = model.get_gev_parameters(s);
        GeneralizedExtremeValue gev(gp[0], gp[1], gp[2]);
        for (int i = 0; i < 300; ++i) {
            double u = gev.cdf(first[s * 300 + i]);
            CHECK_TRUE(u > 0.0 && u < 1.0);
        }
    }
}

void generate_random_values_with_duplicate_copula_coordinates_reports_contextual_failure() {
    auto [data, coords] = create_minimal_test_data();
    coords[1] = coords[0];
    SpatialGEV model(data, coords, GeneralLinearFunction("Location"),
                     GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    model.set_spatial_dependence(GaussianCopula(coords, CorrelationFunctionType::Exponential));
    model.set_use_copula_dependence(true);
    model.set_default_parameters();

    bool caught_expected = false;
    try {
        (void)model.generate_random_values(1, 123);
    } catch (const std::runtime_error& e) {
        std::string msg(e.what());
        caught_expected = (msg.find("fitted copula correlation matrix") != std::string::npos);
    }
    CHECK_TRUE(caught_expected);
}

void set_default_parameters_latent_error_bounds_follow_link_space() {
    SpatialGEV model = create_test_model();
    model.set_location_errors(
        SpatialRegressionErrors(model.coordinates(), CorrelationFunctionType::Exponential));
    model.set_scale_errors(
        SpatialRegressionErrors(model.coordinates(), CorrelationFunctionType::Exponential));
    model.set_use_location_errors(true);
    model.set_use_scale_errors(true);
    model.set_default_parameters();

    std::vector<double> site_means;
    std::vector<double> site_stds;
    double weighted_loc = 0.0;
    double weighted_scl = 0.0;
    int count = 0;
    for (int j = 0; j < model.sites(); ++j) {
        double sum = 0.0;
        for (int i = 0; i < model.observations(); ++i) sum += model.at_site_data()[i][j];
        double mean = sum / model.observations();
        double ss = 0.0;
        for (int i = 0; i < model.observations(); ++i) {
            double d = model.at_site_data()[i][j] - mean;
            ss += d * d;
        }
        double sd = std::sqrt(ss / (model.observations() - 1));
        site_means.push_back(mean);
        site_stds.push_back(sd);
        weighted_loc += mean * model.observations();
        weighted_scl += sd * model.observations();
        count += model.observations();
    }

    auto log_spread_fn = [](const std::vector<double>& vals) {
        double sum_log = 0.0;
        double max_log = std::log(vals[0]);
        for (double v : vals) {
            double lv = std::log(v);
            sum_log += lv;
            if (lv > max_log) max_log = lv;
        }
        return std::max(max_log - sum_log / vals.size(), 0.0);
    };

    double expected_log_loc = std::max(std::ceil(log_spread_fn(site_means) * 3.0), 1.0);
    double expected_log_scl = std::max(std::ceil(log_spread_fn(site_stds) * 3.0), 1.0);

    CHECK_TRUE(model.use_log_link_for_location());
    CHECK_NEAR(model.location_errors()->parameters()[0].upper_bound(), expected_log_loc, 1e-12);
    CHECK_NEAR(model.location_errors()->error_parameters()[0]->lower_bound(), -expected_log_loc,
               1e-12);
    CHECK_NEAR(model.location_errors()->error_parameters()[0]->upper_bound(), expected_log_loc,
               1e-12);
    CHECK_TRUE(expected_log_loc < 10.0);
    CHECK_NEAR(model.scale_errors()->parameters()[0].upper_bound(), expected_log_scl, 1e-12);

    model.set_use_log_link_for_location(false);
    model.set_use_log_link_for_scale(false);
    model.set_default_parameters();
    double max_mean = *std::max_element(site_means.begin(), site_means.end());
    double max_sd = *std::max_element(site_stds.begin(), site_stds.end());
    double expected_raw_loc = std::max(std::ceil((max_mean - weighted_loc / count) * 3.0), 1.0);
    double expected_raw_scl = std::max(std::ceil((max_sd - weighted_scl / count) * 3.0), 1.0);
    CHECK_NEAR(model.location_errors()->parameters()[0].upper_bound(), expected_raw_loc, 1e-12);
    CHECK_NEAR(model.scale_errors()->parameters()[0].upper_bound(), expected_raw_scl, 1e-12);
}

void data_log_likelihood_non_finite_site_parameters_is_negative_infinity() {
    SpatialGEV model = create_model_with_spatial_errors();
    std::vector<double> values = current_values(model);
    values[3] = 0.3;
    values[4] = 30.0;
    values[5 + 2] = 1e4;  // exp(trend + 1e4) overflows to +inf

    double scalar = model.data_log_likelihood(values);
    std::vector<double> pointwise = model.pointwise_data_log_likelihood(values);
    double kernel = model.log_likelihood(values);

    CHECK_EQ(scalar, -std::numeric_limits<double>::infinity());
    for (double v : pointwise) CHECK_EQ(v, -std::numeric_limits<double>::infinity());
    CHECK_EQ(kernel, -std::numeric_limits<double>::infinity());
}

void create_resampled_model_replaces_rows_and_keeps_network() {
    SpatialGEV original = create_model_with_copula();
    std::vector<double> values = current_values(original);
    values[0] = 20.0;
    original.set_parameter_values(values);
    std::vector<int> rows{3, 3, 0, 29, 10, 10, 10};

    SpatialGEV replicate = original.create_resampled_model(rows);

    CHECK_EQ(replicate.observations(), 7);
    CHECK_EQ(replicate.sites(), original.sites());
    CHECK_EQ(replicate.number_of_parameters(), original.number_of_parameters());
    for (std::size_t i = 0; i < values.size(); ++i)
        CHECK_NEAR(replicate.parameters()[i].value(), values[i], 0.0);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (int j = 0; j < original.sites(); ++j)
            CHECK_NEAR(replicate.at_site_data()[i][j], original.at_site_data()[rows[i]][j], 0.0);
    }
    CHECK_TRUE(replicate.use_copula_dependence());
    CHECK_EQ(replicate.spatial_dependence()->sites(), original.sites());
    CHECK_TRUE(std::isfinite(replicate.data_log_likelihood(values)));
    CHECK_THROWS(original.create_resampled_model({0, 30}));
    CHECK_THROWS(original.create_resampled_model({-1}));
    CHECK_THROWS(original.create_resampled_model({}));
}

void distance_metric_defaults_to_cartesian_and_propagates_to_components() {
    SpatialGEV model = create_test_model();
    CHECK_TRUE(model.distance_metric() == SpatialDistanceMetric::Cartesian);

    auto [min_data, _coords] = create_minimal_test_data();
    (void)_coords;
    SpatialGEV projected(min_data, Grid{{120.0, 10.0}, {0.0, 0.0}},
                         GeneralLinearFunction("Location"), GeneralLinearFunction("Scale"),
                         GeneralLinearFunction("Shape"));
    CHECK_THROWS(projected.set_distance_metric(SpatialDistanceMetric::Geodesic));
    CHECK_TRUE(projected.distance_metric() == SpatialDistanceMetric::Cartesian);

    Grid lat_lon{{38.90, -77.04}, {39.29, -76.61}, {40.44, -79.99}, {37.54, -77.44}, {41.88, -87.63}};
    SpatialGEV geodesic(create_test_at_site_data(), lat_lon, GeneralLinearFunction("Location"),
                        GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    geodesic.set_distance_metric(SpatialDistanceMetric::Geodesic);
    geodesic.configure_for_proper_coverage(CorrelationFunctionType::Exponential, true, true);

    CHECK_TRUE(geodesic.spatial_dependence()->distance_metric() == SpatialDistanceMetric::Geodesic);
    CHECK_TRUE(geodesic.location_errors()->distance_metric() == SpatialDistanceMetric::Geodesic);
    CHECK_TRUE(geodesic.scale_errors()->distance_metric() == SpatialDistanceMetric::Geodesic);
    CHECK_TRUE(geodesic.shape_errors()->distance_metric() == SpatialDistanceMetric::Geodesic);
    CHECK_TRUE(geodesic.validate().is_valid);
    CHECK_NEAR(geodesic.location_errors()->distance_matrix()[0][1], 57.08, 0.05);

    // Mismatched copula metric rejected by validate().
    geodesic.set_spatial_dependence(GaussianCopula(lat_lon, CorrelationFunctionType::Exponential));
    auto res = geodesic.validate();
    CHECK_TRUE(!res.is_valid);
    bool mentions_metric = false;
    for (const auto& m : res.validation_messages) {
        if (m.find("distance metric") != std::string::npos) mentions_metric = true;
    }
    CHECK_TRUE(mentions_metric);

    // Mismatched error-model metrics rejected by validate().
    geodesic.set_spatial_dependence(GaussianCopula(lat_lon, CorrelationFunctionType::Exponential,
                                                   SpatialDistanceMetric::Geodesic));
    geodesic.set_location_errors(
        SpatialRegressionErrors(lat_lon, CorrelationFunctionType::Exponential));
    CHECK_TRUE(!geodesic.validate().is_valid);
}

void distance_metric_round_trips_through_factories() {
    Grid lat_lon{{38.90, -77.04}, {39.29, -76.61}, {40.44, -79.99}, {37.54, -77.44}, {41.88, -87.63}};
    SpatialGEV geodesic(create_test_at_site_data(), lat_lon, GeneralLinearFunction("Location"),
                        GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    geodesic.set_distance_metric(SpatialDistanceMetric::Geodesic);
    geodesic.configure_for_proper_coverage();

    SpatialGEV clone = geodesic.clone();
    SpatialGEV reduced = geodesic.create_reduced_model(2);
    SpatialGEV resampled = geodesic.create_resampled_model({0, 1, 2});

    CHECK_TRUE(clone.distance_metric() == SpatialDistanceMetric::Geodesic);
    CHECK_TRUE(clone.spatial_dependence()->distance_metric() == SpatialDistanceMetric::Geodesic);
    CHECK_TRUE(clone.location_errors()->distance_metric() == SpatialDistanceMetric::Geodesic);
    CHECK_TRUE(reduced.distance_metric() == SpatialDistanceMetric::Geodesic);
    CHECK_TRUE(reduced.spatial_dependence()->distance_metric() == SpatialDistanceMetric::Geodesic);
    CHECK_TRUE(reduced.location_errors()->distance_metric() == SpatialDistanceMetric::Geodesic);
    CHECK_TRUE(resampled.distance_metric() == SpatialDistanceMetric::Geodesic);
    CHECK_TRUE(resampled.spatial_dependence()->distance_metric() == SpatialDistanceMetric::Geodesic);
    CHECK_TRUE(resampled.location_errors()->distance_metric() == SpatialDistanceMetric::Geodesic);
}

// Transcribed from upstream v2.0.1 verification/data/spatial-extremes/spatial-copula-likelihood-oracle.json
// (independent R mvtnorm oracle): verifies observed-site copula marginalization (TR-048) and
// canonical data/prior separation of latent GP location errors (TR-049) to 1e-8 / 1e-10.
void spatial_copula_likelihood_matches_r_mvtnorm_oracle() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Grid coords{{0.0, 0.0}, {12.0, 3.0}, {25.0, 0.0}, {8.0, 18.0}, {30.0, 22.0}};

    // 1. Missing-site copula model (12 rows, incl. 4-site, 3-site, 2-site, and all-NaN rows).
    Grid missing_data{
        {94.9535190790573, 86.5364504783398, 74.5262190989277, 69.4522903567964, 223.932618347535},
        {83.1567390502383, 96.6477002707553, 77.4539719043154, 106.4214724505, 137.619224340872},
        {127.267253051428, 118.503478891314, 159.288736934386, 76.5186468571839, 99.1682954441886},
        {89.8388640695411, 144.146913593167, 107.866184722026, 98.4235954433339, 141.824983328971},
        {87.2766988748483, nan, 110.127405565459, 279.492561851712, 174.735132047491},
        {nan, 86.1014638050587, 62.4363325780746, 131.0091543907, nan},
        {108.22845212507, 75.3770149601257, nan, 210.097974871389, 83.8667838980712},
        {127.760591747703, nan, nan, nan, 145.315842781558},
        {nan, nan, nan, nan, nan},
        {94.7463051672612, 117.173042160121, 107.228746974903, 127.010936463827, 129.128556488096},
        {122.278142501348, 164.006138812161, 150.766608741143, 156.460212683535, 113.762252512016},
        {98.7829039930029, 133.033239857599, 119.618248341607, 145.224329297263, 99.2918069269377}};
    const double expected_rows[12] = {
        -26.4432553234369, -22.8118652676888, -24.1463461452338, -23.8615910757421,
        -23.7536861453931, -14.8947012003513, -21.9700887469038, -9.95273405331508,
        0.0,               -22.8034842348827, -24.8459207886523, -23.4090563881302};

    SpatialGEV missing_model(missing_data, coords, GeneralLinearFunction("Location"),
                             GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    missing_model.set_spatial_dependence(
        GaussianCopula(coords, CorrelationFunctionType::Exponential));
    missing_model.set_use_copula_dependence(true);
    missing_model.set_default_parameters();
    std::vector<double> theta_miss{15.0, 4.60517018598809, 3.40119738166216, -0.1};

    CHECK_NEAR(missing_model.data_log_likelihood(theta_miss), -238.89272936973, 1e-8);
    auto pw_miss = missing_model.pointwise_data_log_likelihood(theta_miss);
    for (int i = 0; i < 12; ++i) CHECK_NEAR(pw_miss[i], expected_rows[i], 1e-10);

    // 2. Copula + location-errors canonical decomposition oracle.
    Grid complete_data{
        {94.9535190790573, 86.5364504783398, 74.5262190989277, 69.4522903567964, 223.932618347535},
        {83.1567390502383, 96.6477002707553, 77.4539719043154, 106.4214724505, 137.619224340872},
        {127.267253051428, 118.503478891314, 159.288736934386, 76.5186468571839, 99.1682954441886},
        {89.8388640695411, 144.146913593167, 107.866184722026, 98.4235954433339, 141.824983328971},
        {94.7463051672612, 117.173042160121, 107.228746974903, 127.010936463827, 129.128556488096},
        {122.278142501348, 164.006138812161, 150.766608741143, 156.460212683535, 113.762252512016},
        {98.7829039930029, 133.033239857599, 119.618248341607, 145.224329297263, 99.2918069269377}};
    SpatialGEV err_model(complete_data, coords, GeneralLinearFunction("Location"),
                         GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    err_model.set_spatial_dependence(GaussianCopula(coords, CorrelationFunctionType::Exponential));
    err_model.set_use_copula_dependence(true);
    err_model.set_location_errors(
        SpatialRegressionErrors(coords, CorrelationFunctionType::Exponential));
    err_model.set_use_location_errors(true);
    err_model.set_default_parameters();
    std::vector<double> theta_err{
        15.0, 4.60517018598809, 3.40119738166216, -0.1, 0.06, 20.0, 0.05, -0.03, 0.02, -0.04, 0.01};

    double data_ll = err_model.data_log_likelihood(theta_err);
    double prior_ll = err_model.prior_log_likelihood(theta_err);
    double param_priors = 0.0;
    for (std::size_t i = 0; i < theta_err.size(); ++i)
        param_priors += err_model.parameters()[i].prior_distribution().log_pdf(theta_err[i]);

    CHECK_NEAR(data_ll, -169.071665098156, 1e-8);
    CHECK_NEAR(prior_ll - param_priors, 8.46428373793472, 1e-8);
    CHECK_NEAR(err_model.log_likelihood(theta_err), -160.607381360221 + param_priors, 1e-8);
}

// =====================================================================================
// P4 oracle (route b): exact fixed-parameter DataLogLikelihood dumped from the REAL RMC.BestFit
// SpatialGEV via tools/oracle_emitter on the shared 15-obs x 3-site fixture dataset
// (ctor-default log-link location/scale, no copula/errors).
// =====================================================================================
void test_spatial_gev_p4_fixed_param_oracle() {
    Grid at_site{{20, 22, 18}, {25, 26, 24}, {18, 19, 17}, {30, 31, 28}, {22, 23, 21},
                 {28, 29, 27}, {35, 34, 33}, {24, 25, 23}, {26, 27, 25}, {40, 38, 37},
                 {21, 22, 20}, {27, 28, 26}, {33, 32, 31}, {23, 24, 22}, {29, 30, 28}};
    Grid coords{{0.0, 0.0}, {1.0, 0.5}, {0.5, 1.0}};
    SpatialGEV model(at_site, coords, GeneralLinearFunction("Location"),
                     GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    std::vector<double> p{3.0, 1.5, 0.1};  // [location, scale, shape] intercepts (log-link mu/alpha).
    CHECK_NEAR(model.data_log_likelihood(p), -152.91714721573086, 1e-9);
}

}  // namespace

int main() {
    // Constructors
    constructor_with_valid_inputs_initializes_correctly();
    constructor_mismatched_dimensions_throws();
    constructor_default_options_are_correct();
    constructor_site_weights_initialized_to_one();
    constructor_minimal_sites_initializes_correctly();
    // Parameters
    parameters_basic_model_has_correct_count();
    parameters_with_copula_has_additional_parameters();
    parameters_with_spatial_errors_has_additional_parameters();
    set_parameter_values_valid_parameters_updates_values();
    set_parameter_values_wrong_count_throws();
    set_default_parameters_creates_valid_initial_values();
    // GetGEVParameters
    get_gev_parameters_valid_site_returns_valid_parameters();
    get_gev_parameters_negative_site_throws();
    get_gev_parameters_site_beyond_range_throws();
    get_gev_parameters_identity_link_location_returns_valid_parameters();
    get_gev_parameters_identity_link_scale_returns_valid_parameters();
    get_gev_parameters_with_location_errors_includes_error_contribution();
    // LogLikelihood
    log_likelihood_valid_parameters_returns_finite_value();
    log_likelihood_invalid_parameter_count_returns_negative_infinity();
    log_likelihood_better_fit_has_higher_likelihood();
    log_likelihood_with_copula_returns_finite_value();
    log_likelihood_with_spatial_errors_returns_finite_value();
    log_likelihood_with_missing_data_handles_nan_correctly();
    log_likelihood_site_weights_affect_result();
    // DataLogLikelihood / Pointwise
    data_log_likelihood_verify_composition();
    data_log_likelihood_valid_parameters_returns_finite_value();
    pointwise_data_log_likelihood_returns_correct_count();
    pointwise_data_log_likelihood_values_are_finite();
    pointwise_data_log_likelihood_sums_to_data_log_likelihood();
    pointwise_data_log_likelihood_components_returns_correct_count();
    pointwise_data_log_likelihood_components_has_correct_properties();
    pointwise_prior_log_likelihood_returns_prior_components();
    pointwise_prior_log_likelihood_components_have_valid_log_likelihoods();
    pointwise_prior_log_likelihood_emits_spatial_error_components();
    // PDF / CDF / InverseCDF
    pdf_valid_input_returns_positive_value();
    cdf_valid_input_returns_value_between_zero_and_one();
    inverse_cdf_consistent_with_cdf();
    inverse_cdf_increasing_probabilities_returns_increasing_quantiles();
    // GenerateRandomValues
    generate_random_values_returns_correct_count();
    generate_random_values_zero_sample_size_throws();
    generate_random_values_negative_sample_size_throws();
    generate_random_values_different_seeds_produce_different_values();
    generate_random_values_same_seed_produces_reproducible_values();
    generate_random_values_produces_positive_values();
    // Clone
    clone_creates_independent_copy();
    clone_preserves_configuration();
    clone_preserves_dimensions();
    clone_with_copula_preserves_copula();
    clone_with_spatial_errors_preserves_errors();
    // Validation
    validate_valid_model_returns_valid();
    validate_copula_enabled_but_null_returns_invalid();
    validate_location_errors_enabled_but_null_returns_invalid();
    validate_scale_errors_enabled_but_null_returns_invalid();
    validate_shape_errors_enabled_but_null_returns_invalid();
    validate_with_copula_returns_valid();
    validate_with_spatial_errors_returns_valid();
    // Edge cases
    model_with_two_sites_works_correctly();
    model_zero_weight_excludes_site();
    model_all_nan_at_one_site_handles_correctly();
    // Link functions
    log_link_location_produces_positive_values();
    log_link_scale_produces_positive_values();
    identity_link_scale_enforces_positive_constraint();
    // Uncertainty helpers
    compute_intersite_correlation_returns_valid_matrix();
    compute_effective_sample_size_returns_positive_value();
    compute_effective_sample_size_with_custom_matrix_works_correctly();
    compute_variance_inflation_factor_returns_valid_value();
    compute_variance_inflation_factor_with_known_correlation_returns_correct_value();
    compute_effective_sample_size_weights_updates_site_weights();
    compute_effective_sample_size_weights_with_custom_matrix_works_correctly();
    compute_effective_sample_size_weights_mismatched_matrix_throws();
    configure_for_proper_coverage_enables_required_components();
    configure_for_proper_coverage_with_optional_errors_enables_all_components();
    configure_for_proper_coverage_rebuilds_parameter_list();
    // Ungauged prediction
    predict_at_ungauged_returns_valid_gev_parameters();
    predict_at_ungauged_returns_error_variances();
    predict_at_ungauged_with_spatial_errors_returns_non_negative_variances();
    predict_at_ungauged_invalid_coordinates_throws();
    get_gev_at_ungauged_returns_valid_distribution();
    get_gev_at_ungauged_at_existing_site_matches_site_gev();
    // P4 fixed-parameter DataLogLikelihood oracle
    test_spatial_gev_p4_fixed_param_oracle();
    // BestFit v2.0.1 additions
    clone_with_copula_preserves_parameter_structure();
    clone_with_spatial_errors_preserves_parameter_structure();
    clone_preserves_parameter_values_bounds_and_priors();
    compute_correlation_heuristic_site_weights_pins_formula_and_alias();
    model_large_data_matrix_returns_finite_likelihood();
    data_log_likelihood_with_copula_and_missing_sites_uses_observed_site_copula_submatrix();
    data_log_likelihood_with_copula_single_observed_site_row_has_no_dependence_term();
    data_log_likelihood_with_copula_fully_missing_row_contributes_nothing();
    prior_log_likelihood_with_spatial_errors_holds_gaussian_process_densities();
    prior_log_likelihood_with_spatial_errors_does_not_mutate_model_state();
    create_reduced_model_with_copula_removes_held_out_site();
    create_reduced_model_with_copula_is_independent_of_held_out_site();
    create_reduced_model_with_covariate_trend_removes_held_out_row();
    create_reduced_model_with_latent_errors_removes_held_out_latent_error();
    create_reduced_model_invalid_site_throws();
    generate_random_values_with_copula_reproduces_fitted_dependence();
    generate_random_values_without_copula_simulates_independent_sites();
    generate_random_values_without_copula_matches_historical_site_major_algorithm();
    generate_random_values_with_copula_is_reproducible_and_keeps_marginals();
    generate_random_values_with_duplicate_copula_coordinates_reports_contextual_failure();
    set_default_parameters_latent_error_bounds_follow_link_space();
    data_log_likelihood_non_finite_site_parameters_is_negative_infinity();
    create_resampled_model_replaces_rows_and_keeps_network();
    distance_metric_defaults_to_cartesian_and_propagates_to_components();
    distance_metric_round_trips_through_factories();
    spatial_copula_likelihood_matches_r_mvtnorm_oracle();
    return chtest::summary("test_spatial_gev");
}
