// Transcribed from: upstream/RMC-BestFit/src/RMC.BestFit.Tests/Univariate/
// Bulletin17CDistributionTests.cs (@ c2e6192, v2.0.0's new "#region CloneWithDataFrame")
// for the upstream-sync Task 18 port of `Bulletin17CDistribution.CloneWithDataFrame`
// (0dc8594 "Preserve B17C model state on bootstrap clones") and the companion
// `SetDefaultParameters` ROS-trigger narrowing (c420d48 "Improving default parameter
// settings for the B17 distribution"). Split into its own file rather than appended to the
// already-973-line test_bulletin17c.cpp (the repo's file-size cap), mirroring the split
// already applied to the production header/companion pair.
//
// This is a C++-only ctest, not a JSON oracle fixture, following the T9
// (test_multivariate_normal_api.cpp) / T13 (test_gmm.cpp PART 3) precedent for stateful
// multi-object sequences that don't fit the model_estimation fixture shape (build ONE
// model, dispatch scalar assertions against it): these tests build a PARENT model, mutate
// its penalty state, clone it against a SECOND independent frame, and compare parent vs.
// clone state -- there is no single cached (model, estimator) pair for the JSON dispatcher
// to hang assertions off. The values under test are also not upstream-C#-computed
// quantities (no optimizer, no numerical integration): CloneWithDataFrame is a pure
// state-preservation contract, so a hand-verified structural transcription of the C# test
// literals is the correct oracle here, exactly like the precedent cases.
//
// Transcribed structural methods (values/tolerances unaltered):
//   CloneWithDataFrame_BindsSuppliedFrame_AndPreservesParameters (adapted -- see below),
//   CloneWithDataFrame_PreservesPenaltyConfiguration,
//   CloneWithDataFrame_ThenSetRandomPenaltyFunction_InstallsPenalty,
//   CloneWithDataFrame_ProcessesSuppliedFrameThresholds,
//   SetDefaultParameters_DuplicateLowOutlierSample_ComputesFiniteInitials (adapted).
//
// SKIPPED upstream methods (each with reason):
//   - CloneWithDataFrame_NullFrame_Throws: the C++ signature takes `const DataFrame&` (a
//     move-only VALUE type, the project-wide M4 DataFrame-port decision), so a null frame
//     is structurally unrepresentable -- same precedent as the ctors' skipped
//     Constructor_NullDataFrame_Throws (see test_bulletin17c.cpp's header).
//   - XElementConstructor_WithUnprocessedThresholdFrame_PreservesSerializedState: XML
//     (de)serialization is a project-wide deliberate skip; clone_with_data_frame's C++
//     equivalent is exercised directly by the tests above instead of via a round trip.
//
// Adaptations:
//   - Assert.AreSame(bootFrame, clone.DataFrame) / Assert.AreSame(parentFrame,
//     parent.DataFrame): reference identity has no analog for the value-typed DataFrame
//     (the clone deep-copies the supplied frame, per the header's documented deviation);
//     the tests instead assert the clone's observable frame state (record count / threshold
//     processing) and the parent's frame is untouched by checking its record count is
//     unaffected by the clone call.
//
// SUPPLEMENT (no upstream analog; discriminates the v2.0.0 ROS-trigger narrowing directly --
// a full GMM fit is not guaranteed to diverge from a different starting point, so the fixture
// surface cannot reliably prove the narrowing landed; see the header note above
// compute_default_initials() in bulletin17c_distribution.hpp):
//   - test_set_default_parameters_uncertain_only_skips_ros_override.
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/models/data_frame/data_frame.hpp"
#include "corehydro/models/data_frame/data_types/interval_data.hpp"
#include "corehydro/models/data_frame/data_types/threshold_data.hpp"
#include "corehydro/models/data_frame/data_types/uncertain_data.hpp"
#include "corehydro/models/link_functions/asinh_link.hpp"
#include "corehydro/models/univariate_distribution/bulletin17c_distribution.hpp"
#include "corehydro/numerics/distributions/exponential.hpp"
#include "corehydro/numerics/distributions/log_normal.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/functions/i_link_function.hpp"
#include "corehydro/numerics/functions/link_controller.hpp"
#include "corehydro/numerics/functions/log_link.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "check.hpp"

using corehydro::models::Bulletin17CDistribution;
using corehydro::models::DataFrame;
using corehydro::models::ExactData;
using corehydro::models::IntervalData;
using corehydro::models::ThresholdData;
using corehydro::models::UncertainData;
using corehydro::models::link_functions::ASinHLink;
using corehydro::numerics::distributions::Exponential;
using corehydro::numerics::distributions::Normal;
using corehydro::numerics::distributions::UnivariateDistributionType;
using corehydro::numerics::functions::ILinkFunction;
using corehydro::numerics::functions::LinkController;
using corehydro::numerics::functions::LogLink;
using corehydro::numerics::sampling::MersenneTwister;

namespace {

constexpr int kFixtureSize = 50;

// C# CreateFloodDataFrame: a deterministic LP3-like flood sample (fixed RNG seed so the
// file does not depend on external TestData), indexed as simulated water years 1970-2019.
std::vector<double> inline_flood_data() {
    return corehydro::numerics::distributions::LogNormal(8.0, 0.4)
        .generate_random_values(kFixtureSize, 12345);
}

DataFrame create_flood_data_frame() {
    DataFrame df;
    std::vector<double> data = inline_flood_data();
    for (std::size_t i = 0; i < data.size(); ++i)
        df.exact_series().add(ExactData(1970 + static_cast<int>(i), data[i]));
    return df;
}

// C# CreateParentWithSkewPenalty: a fitted-like LP3 parent with an enabled regional-skew
// parameter penalty (index 2 = kappa/skew), mimicking the state before a bootstrap run.
// Returns by unique_ptr: Bulletin17CDistribution's move ctor/assignment are deleted (the
// penalty-function closures capture `this`; see the class header), so it cannot be
// returned by value.
std::unique_ptr<Bulletin17CDistribution> create_parent_with_skew_penalty(DataFrame df) {
    auto model = std::make_unique<Bulletin17CDistribution>(
        std::move(df), UnivariateDistributionType::LogPearsonTypeIII);
    model->set_parameter_values({3.3, 0.14, 0.4});
    model->parameter_penalties()[2].set_enabled(true);
    model->parameter_penalties()[2].set_mean(0.421);
    model->parameter_penalties()[2].set_mse(0.302);
    return model;
}

// C# CreateBootDataFrameWithThreshold: a second, independent frame standing in for a
// bootstrap resample, including an unprocessed historical threshold (years 1930-1940,
// non-overlapping with the flood frame's 1970-2019 exact range).
DataFrame create_boot_data_frame_with_threshold() {
    DataFrame df = create_flood_data_frame();
    ThresholdData threshold(1930, 1940, 25000.0);
    threshold.set_number_above(2);
    df.threshold_series().add(std::move(threshold));
    return df;
}

// ---------------------------------------------------------------------------------------
// CloneWithDataFrame
// ---------------------------------------------------------------------------------------

// C# CloneWithDataFrame_BindsSuppliedFrame_AndPreservesParameters (adapted: reference
// identity -> observable frame state; see the file header).
void test_clone_with_data_frame_binds_supplied_frame_and_preserves_parameters() {
    DataFrame parent_frame_copy_for_check = create_flood_data_frame();  // same content, own object
    std::unique_ptr<Bulletin17CDistribution> parent =
        create_parent_with_skew_penalty(create_flood_data_frame());
    int parent_record_length_before = parent->data_frame().total_record_length();
    DataFrame boot_frame = create_boot_data_frame_with_threshold();
    // total_record_length() needs process_threshold_series() first (see its own doc
    // comment); the clone gets this via clone_with_data_frame()'s internal reprocessing, so
    // reproduce it here too for an apples-to-apples comparison.
    boot_frame.process_threshold_series();
    int boot_frame_record_length = boot_frame.total_record_length();

    std::unique_ptr<Bulletin17CDistribution> clone = parent->clone_with_data_frame(boot_frame);

    // The clone is bound to (a deep copy of) the supplied frame -- its threshold series
    // carries over, the parent's frame never had one.
    CHECK_EQ(static_cast<int>(clone->data_frame().threshold_series().count()), 1);
    CHECK_EQ(static_cast<int>(parent->data_frame().threshold_series().count()), 0);
    CHECK_EQ(clone->data_frame().total_record_length(), boot_frame_record_length);
    // The parent must keep its original frame, untouched by the clone call.
    CHECK_EQ(parent->data_frame().total_record_length(), parent_record_length_before);
    CHECK_EQ(parent->data_frame().total_record_length(),
             parent_frame_copy_for_check.total_record_length());

    CHECK_EQ(clone->number_of_parameters(), parent->number_of_parameters());
    for (int i = 0; i < parent->number_of_parameters(); ++i) {
        std::size_t si = static_cast<std::size_t>(i);
        // Parameter i must survive the clone (no SetDefaultParameters rebuild).
        CHECK_NEAR(clone->parameters()[si].value(), parent->parameters()[si].value(), 1e-12);
        CHECK_NEAR(clone->parameters()[si].lower_bound(), parent->parameters()[si].lower_bound(),
                   1e-12);
        CHECK_NEAR(clone->parameters()[si].upper_bound(), parent->parameters()[si].upper_bound(),
                   1e-12);
    }
}

// C# CloneWithDataFrame_PreservesPenaltyConfiguration: the regression guarded here is the
// bootstrap penalty wipe, where assigning the boot frame through the public DataFrame
// setter rebuilt every parameter penalty with Enabled = false.
void test_clone_with_data_frame_preserves_penalty_configuration() {
    std::unique_ptr<Bulletin17CDistribution> parent =
        create_parent_with_skew_penalty(create_flood_data_frame());

    std::unique_ptr<Bulletin17CDistribution> clone =
        parent->clone_with_data_frame(create_boot_data_frame_with_threshold());

    CHECK_EQ(static_cast<int>(clone->parameter_penalties().size()),
             static_cast<int>(parent->parameter_penalties().size()));
    CHECK_TRUE(clone->parameter_penalties()[2].enabled());  // the enabled skew penalty survives
    CHECK_NEAR(clone->parameter_penalties()[2].mean(), 0.421, 1e-12);
    CHECK_NEAR(clone->parameter_penalties()[2].mse(), 0.302, 1e-12);
    CHECK_EQ(static_cast<int>(clone->quantile_penalties().size()),
             static_cast<int>(parent->quantile_penalties().size()));
}

// C# CloneWithDataFrame_ThenSetRandomPenaltyFunction_InstallsPenalty: after
// clone_with_data_frame, set_random_penalty_function sees the preserved enabled penalty and
// installs a non-null randomized penalty function, so bootstrap replicates propagate
// regional-skew prior uncertainty as designed.
void test_clone_with_data_frame_then_set_random_penalty_function_installs_penalty() {
    std::unique_ptr<Bulletin17CDistribution> parent =
        create_parent_with_skew_penalty(create_flood_data_frame());
    std::vector<double> theta_hat;
    for (const auto& p : parent->parameters()) theta_hat.push_back(p.value());

    std::unique_ptr<Bulletin17CDistribution> clone =
        parent->clone_with_data_frame(create_boot_data_frame_with_threshold());
    clone->set_parameter_values(theta_hat);
    MersenneTwister prng(1);
    clone->set_random_penalty_function(theta_hat, &prng);

    // The bootstrap penalty must be installed from the preserved penalty configuration.
    CHECK_TRUE(static_cast<bool>(clone->penalty_function()));
}

// C# CloneWithDataFrame_ProcessesSuppliedFrameThresholds: clone_with_data_frame processes
// the supplied frame's threshold series during the DataFrame assignment, so the clone's
// moment conditions see effective counts.
void test_clone_with_data_frame_processes_supplied_frame_thresholds() {
    std::unique_ptr<Bulletin17CDistribution> parent =
        create_parent_with_skew_penalty(create_flood_data_frame());
    DataFrame boot_frame = create_boot_data_frame_with_threshold();

    std::unique_ptr<Bulletin17CDistribution> clone = parent->clone_with_data_frame(boot_frame);

    CHECK_EQ(static_cast<int>(clone->data_frame().threshold_series().count()), 1);
    const ThresholdData& threshold = clone->data_frame().threshold_series()[0];
    CHECK_EQ(threshold.number_above(), 2);  // the user-supplied exceedance count is retained
    // ProcessThresholdSeries must derive NumberBelow = Duration (11) - NumberAbove (2) for a
    // non-overlapping threshold (1930-1940 vs. the flood frame's 1970-2019 exact range).
    CHECK_EQ(threshold.number_below(), 9);
}

// ---------------------------------------------------------------------------------------
// SUPPLEMENT: SetDefaultParameters_DuplicateLowOutlierSample_ComputesFiniteInitials
// ---------------------------------------------------------------------------------------

// Duplicate bootstrap-like values must not poison the ROS moment path used by B17C default
// parameter setup when low outliers are present (still true post-narrowing: low-outlier
// data keeps the ROS override).
void test_set_default_parameters_duplicate_low_outlier_sample_computes_finite_initials() {
    DataFrame df;
    df.set_exact_series(corehydro::models::ExactSeries(
        std::vector<double>{10.0, 100.0, 100.0, 125.0, 125.0, 150.0, 150.0, 200.0, 200.0, 250.0}));
    df.set_low_outlier_threshold(50.0);
    df.set_low_outliers_from_threshold();
    df.calculate_plotting_positions();

    std::optional<std::vector<double>> moments = df.get_nonparametric_moments_ros(true);

    CHECK_EQ(df.number_of_low_outliers(), 1);
    CHECK_TRUE(moments.has_value());
    for (double m : *moments) CHECK_TRUE(std::isfinite(m));

    Bulletin17CDistribution model(std::move(df), UnivariateDistributionType::LogPearsonTypeIII);
    model.set_default_parameters();

    CHECK_EQ(model.number_of_parameters(), 3);
    for (const auto& p : model.parameters()) CHECK_TRUE(std::isfinite(p.value()));
}

// ---------------------------------------------------------------------------------------
// SUPPLEMENT: v2.0.0 ROS-trigger narrowing discrimination (uncertain-only data)
// ---------------------------------------------------------------------------------------

// Pre-v2.0.0, ANY of {low outliers, uncertain data, interval data, threshold series} fired
// the nonparametric ROS override. v2.0.0 narrows this to {low outliers, threshold series}
// only, so a frame with ONLY uncertain data (no low outliers, no threshold) must now seed
// from the plain IMaximumLikelihoodEstimation constraint initials -- NOT the ROS moments.
// Independently recomputes both CANDIDATE initials and confirms (a) they genuinely differ
// (so the test discriminates old vs. new behavior) and (b) SetDefaultParameters picked the
// post-narrowing candidate.
void test_set_default_parameters_uncertain_only_skips_ros_override() {
    DataFrame df;
    std::vector<double> exact_values = {88.0, 95.0, 101.0, 104.0, 110.0, 118.0, 121.0, 130.0};
    for (std::size_t i = 0; i < exact_values.size(); ++i)
        df.exact_series().add(ExactData(static_cast<int>(i), exact_values[i]));
    df.uncertain_series().add(
        UncertainData(static_cast<int>(exact_values.size()), std::make_unique<Normal>(112.0, 6.0)));
    df.uncertain_series().add(UncertainData(static_cast<int>(exact_values.size()) + 1,
                                            std::make_unique<Normal>(97.0, 5.0)));

    CHECK_EQ(df.number_of_low_outliers(), 0);
    CHECK_EQ(static_cast<int>(df.threshold_series().count()), 0);
    CHECK_TRUE(df.uncertain_series().count() > 0);  // would have fired the pre-v2.0.0 trigger

    // get_nonparametric_moments_ros() (Candidate B below) reads each item's CACHED plotting
    // position; the model construction path below does NOT need this call for this frame
    // shape post-narrowing (see the file header), but the independent Candidate B
    // computation does -- same explicit-invalidation contract test_bulletin17c.cpp's header
    // documents.
    df.calculate_plotting_positions();

    // Candidate A: the plain MLE constraint initials (exact + uncertain point values).
    std::vector<double> data = exact_values;
    data.push_back(112.0);
    data.push_back(97.0);
    Normal probe;
    std::vector<double> mle_initials, mle_lowers, mle_uppers;
    probe.get_parameter_constraints(data, mle_initials, mle_lowers, mle_uppers);

    // Candidate B: the ROS nonparametric-moment override (the pre-v2.0.0 behavior).
    std::optional<std::vector<double>> np_moments = df.get_nonparametric_moments_ros(false);
    CHECK_TRUE(np_moments.has_value());
    std::vector<double> ros_initials = probe.parameters_from_moments(*np_moments);

    // Sanity: the two candidates actually differ, so this test discriminates.
    CHECK_TRUE(std::abs(mle_initials[0] - ros_initials[0]) > 1e-6 ||
               std::abs(mle_initials[1] - ros_initials[1]) > 1e-6);

    Bulletin17CDistribution model(std::move(df), UnivariateDistributionType::Normal);
    CHECK_EQ(model.number_of_parameters(), 2);
    // v2.0.0: uncertain-only data no longer overrides -- the plain MLE constraint initials
    // win.
    CHECK_NEAR(model.parameters()[0].value(), mle_initials[0], 1e-9);
    CHECK_NEAR(model.parameters()[1].value(), mle_initials[1], 1e-9);
}

// ---------------------------------------------------------------------------------------
// BestFit v2.0.1 additions: SystematicMomentJacobian, Exponential GMM bounds, resilient
// ROS init & error shells, log-scale random penalty perturbation, ranked bootstrap starts.
// ---------------------------------------------------------------------------------------

std::unique_ptr<Bulletin17CDistribution> make_jacobian_model(UnivariateDistributionType type) {
    DataFrame df;
    bool is_log = (type == UnivariateDistributionType::LogPearsonTypeIII ||
                   type == UnivariateDistributionType::LogNormal);
    for (int i = 1; i <= 5; ++i) {
        double v = is_log ? std::pow(10.0, static_cast<double>(i)) : static_cast<double>(i);
        df.exact_series().add(ExactData(2000 + i, v));
    }
    return std::make_unique<Bulletin17CDistribution>(std::move(df), type);
}

void test_v201_systematic_jacobian_analytical_and_linked_fd() {
    // 1. Hand-calculated analytical derivatives on data {1,2,3,4,5} (or 10^{1..5} for LP3).
    const double expected[3][3] = {
        {-1.0, 0.0, 0.0}, {-2.5, -1.0, 0.0}, {-18.75, -0.15, -0.125}};
    for (UnivariateDistributionType type :
         {UnivariateDistributionType::PearsonTypeIII,
          UnivariateDistributionType::LogPearsonTypeIII}) {
        auto model = make_jacobian_model(type);
        auto jac_fn = model->jacobian_function();
        CHECK_TRUE(static_cast<bool>(jac_fn));
        auto actual = jac_fn({2.0, 0.5, 0.2});
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                CHECK_NEAR(actual[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)],
                           expected[i][j], 1e-12);
            }
        }

        // 2. Linked coordinates vs independent 5-point finite-difference stencil of G(eta).
        std::vector<std::unique_ptr<ILinkFunction>> links;
        links.push_back(std::make_unique<ASinHLink>(1.0, 2.0, 0.25));
        links.push_back(std::make_unique<LogLink>());
        links.push_back(std::make_unique<ASinHLink>(0.0, 0.5, -0.25));
        model->set_link_controller(LinkController(std::move(links)));

        std::vector<double> eta = model->link_controller().link({2.0, 0.5, 0.2});
        auto linked_actual = model->jacobian_function()(eta);
        const double h = 1e-4;
        const int offsets[4] = {-2, -1, 1, 2};
        for (int j = 0; j < 3; ++j) {
            double vals[4][3];
            for (int k = 0; k < 4; ++k) {
                std::vector<double> trial = eta;
                trial[static_cast<std::size_t>(j)] += offsets[k] * h;
                auto g = model->moment_conditions(trial).G;
                for (int i = 0; i < 3; ++i) vals[k][i] = g[i];
            }
            for (int i = 0; i < 3; ++i) {
                double fd = (vals[0][i] - 8.0 * vals[1][i] + 8.0 * vals[2][i] - vals[3][i]) /
                            (12.0 * h);
                CHECK_NEAR(linked_actual[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)],
                           fd, 2e-8);
            }
        }
    }

    // 3. Small-sample Bessel corrections (n=1: c2=1, c3=1; n=2: c2=2, c3=1).
    {
        auto m1 = make_jacobian_model(UnivariateDistributionType::PearsonTypeIII);
        while (m1->data_frame().exact_series().count() > 1)
            m1->data_frame().exact_series().remove_at(m1->data_frame().exact_series().count() - 1);
        auto j1 = m1->jacobian_function()({2.0, 0.5, 0.2});
        CHECK_NEAR(j1[1][0], 2.0, 1e-12);
        CHECK_NEAR(j1[2][0], -3.0, 1e-12);

        auto m2 = make_jacobian_model(UnivariateDistributionType::PearsonTypeIII);
        while (m2->data_frame().exact_series().count() > 2)
            m2->data_frame().exact_series().remove_at(m2->data_frame().exact_series().count() - 1);
        auto j2 = m2->jacobian_function()({2.0, 0.5, 0.2});
        CHECK_NEAR(j2[1][0], 2.0, 1e-12);
        CHECK_NEAR(j2[2][0], -1.5, 1e-12);
    }

    // 4. Other families and censored/mixed data fall back to numerical Jacobian (empty fn).
    for (UnivariateDistributionType type :
         {UnivariateDistributionType::Normal, UnivariateDistributionType::LogNormal,
          UnivariateDistributionType::GammaDistribution,
          UnivariateDistributionType::Exponential}) {
        CHECK_TRUE(!make_jacobian_model(type)->jacobian_function());
    }
    {
        auto m = make_jacobian_model(UnivariateDistributionType::PearsonTypeIII);
        CHECK_TRUE(static_cast<bool>(m->jacobian_function()));
        for (int i = 6; i <= 10; ++i)
            m->data_frame().exact_series().add(ExactData(2000 + i, static_cast<double>(i)));
        m->data_frame().set_low_outlier_threshold(1.5);
        m->data_frame().set_low_outliers_from_threshold();
        CHECK_TRUE(!m->jacobian_function());
    }
}

void test_v201_exponential_gmm_location_upper_bound_override() {
    DataFrame df;
    std::vector<double> sample{120.0, 145.0, 190.0, 230.0, 310.0, 420.0, 580.0, 800.0};
    for (std::size_t i = 0; i < sample.size(); ++i)
        df.exact_series().add(ExactData(2000 + static_cast<int>(i), sample[i]));

    Exponential probe;
    std::vector<double> mle_init, mle_lo, mle_hi;
    probe.get_parameter_constraints(sample, mle_init, mle_lo, mle_hi);
    double expected_gmm_upper =
        std::pow(10.0, std::ceil(std::log10(std::fabs(mle_init[0])) + 1.0));

    Bulletin17CDistribution model(std::move(df), UnivariateDistributionType::Exponential);
    CHECK_NEAR(model.parameters()[0].upper_bound(), expected_gmm_upper, 1e-12);
    // Numerics MLE caps location upper bound at data_minimum (120); B17C GMM retains the wider
    // decade upper bound.
    CHECK_TRUE(model.parameters()[0].upper_bound() > mle_hi[0]);
}

void test_v201_resilient_ros_init_warning_and_error_shells() {
    const std::vector<double> flows{1250, 980,  2100, 760,  1430, 890,  3050, 1120, 640,  1780,
                                    2460, 1010, 830,  1560, 2900, 710,  1340, 1950, 1190, 2700};

    // 1. Pre-flagged low outliers WITHOUT plotting positions -> keeps constraint initials,
    //    stays valid, and emits a Warning mentioning ROS.
    {
        DataFrame df;
        for (std::size_t i = 0; i < flows.size(); ++i)
            df.exact_series().add(ExactData(static_cast<int>(i + 1), flows[i]));
        df.set_low_outlier_threshold(800.0);
        df.set_low_outliers_from_threshold();
        // Reset plotting positions to default 0.0 (complement 1.0) to mimic uncomputed frame.
        for (std::size_t i = 0; i < df.exact_series().count(); ++i)
            df.exact_series()[i].set_plotting_position(0.0);

        Bulletin17CDistribution model(std::move(df),
                                      UnivariateDistributionType::LogPearsonTypeIII);
        CHECK_EQ(model.number_of_parameters(), 3);
        for (const auto& p : model.parameters()) {
            CHECK_TRUE(std::isfinite(p.value()));
            CHECK_TRUE(p.value() >= p.lower_bound() && p.value() <= p.upper_bound());
        }
        auto val = model.validate();
        CHECK_TRUE(val.is_valid);
        bool has_ros_warning = false;
        for (const auto& m : val.validation_messages) {
            if (m.rfind("Warning:", 0) == 0 && m.find("ROS") != std::string::npos)
                has_ros_warning = true;
        }
        CHECK_TRUE(has_ros_warning);

        // Once plotting positions are computed and defaults re-run, no warning remains.
        model.data_frame().calculate_plotting_positions();
        model.set_default_parameters();
        auto clean_val = model.validate();
        CHECK_TRUE(clean_val.is_valid);
        bool still_warn = false;
        for (const auto& m : clean_val.validation_messages) {
            if (m.find("ROS") != std::string::npos) still_warn = true;
        }
        CHECK_TRUE(!still_warn);
    }

    // 2. Outright initialization failure (constant sample) -> populates parameter/penalty
    //    shells (never zero parameters) and records an Error surfaced by validate().
    {
        DataFrame constant_df;
        for (int i = 0; i < 6; ++i) constant_df.exact_series().add(ExactData(2000 + i, 500.0));
        Bulletin17CDistribution model(std::move(constant_df),
                                      UnivariateDistributionType::LogPearsonTypeIII);
        CHECK_EQ(model.number_of_parameters(), 3);
        CHECK_EQ(static_cast<int>(model.parameter_penalties().size()), 3);
        auto val = model.validate();
        CHECK_TRUE(!val.is_valid);
        bool has_init_error = false;
        for (const auto& m : val.validation_messages) {
            if (m.find("default parameter values could not be computed") != std::string::npos)
                has_init_error = true;
        }
        CHECK_TRUE(has_init_error);
    }
}

void test_v201_set_random_penalty_function_log_scale_perturbation() {
    Bulletin17CDistribution model(create_flood_data_frame(),
                                  UnivariateDistributionType::LogPearsonTypeIII);
    std::vector<double> parent{3.3, 0.25, 0.1};
    model.set_parameter_values(parent);
    model.parameter_penalties()[1].set_enabled(true);
    model.parameter_penalties()[1].set_use_log(true);
    model.parameter_penalties()[1].set_mean(0.20);
    model.parameter_penalties()[1].set_mse(0.04);  // sd = 0.20 -> log_scale_sd = 1.0

    MersenneTwister prng(19);
    MersenneTwister twin(19);
    double z = Normal::standard_z(twin.next_double());
    double log_sd = std::sqrt(0.04) / 0.20;
    double perturbed_mean = parent[1] * std::exp(log_sd * z);
    CHECK_TRUE(perturbed_mean > 0.0);

    model.set_random_penalty_function(parent, &prng);
    CHECK_TRUE(static_cast<bool>(model.penalty_function()));

    std::vector<double> eval_pt{3.3, 0.28, 0.1};
    double actual = model.penalty_function()(eval_pt);
    corehydro::models::ParameterPenalty expected_pen = model.parameter_penalties()[1].clone();
    expected_pen.set_mean(perturbed_mean);
    double expected = expected_pen.function(eval_pt[1], kFixtureSize);
    CHECK_NEAR(actual, expected, 1e-12);
}

void test_v201_bootstrap_initial_objective_and_ranked_candidates() {
    // 1. Mixed/censored LP3 frame with low outliers -> midpoint + ROS + defaults + parent.
    DataFrame df;
    const std::vector<double> vals{15.0,  20.0,  110.0, 130.0, 145.0, 160.0, 185.0,
                                   210.0, 240.0, 290.0, 340.0, 410.0, 520.0, 680.0};
    for (std::size_t i = 0; i < vals.size(); ++i)
        df.exact_series().add(ExactData(1980 + static_cast<int>(i), vals[i]));
    df.set_low_outlier_threshold(50.0);
    df.set_low_outliers_from_threshold();
    df.calculate_plotting_positions();

    Bulletin17CDistribution model(std::move(df), UnivariateDistributionType::LogPearsonTypeIII);
    std::vector<double> parent;
    for (const auto& p : model.parameters()) parent.push_back(p.value());

    // Wrong-length guards throw std::invalid_argument.
    CHECK_THROWS(model.get_ranked_bootstrap_initial_values({1.0}));
    CHECK_THROWS(model.evaluate_bootstrap_initial_objective({1.0}));

    // Unpenalized objective equals g'g; invalid parameters yield double::max().
    auto g = model.moment_conditions(parent).G;
    double expected_gg = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    CHECK_NEAR(model.evaluate_bootstrap_initial_objective(parent), expected_gg, 1e-12);
    CHECK_EQ(model.evaluate_bootstrap_initial_objective({2.0, -1.0, 0.0}),
             std::numeric_limits<double>::max());

    // With active penalty, objective equals 0.5 * g'g + P.
    model.parameter_penalties()[2].set_enabled(true);
    model.parameter_penalties()[2].set_mean(0.2);
    model.parameter_penalties()[2].set_mse(0.3);
    model.set_penalty_function();
    double expected_penalized = 0.5 * expected_gg + model.penalty_function()(parent);
    CHECK_NEAR(model.evaluate_bootstrap_initial_objective(parent), expected_penalized, 1e-12);

    // Ranked candidates: non-empty, distinct, strictly in-bounds, sorted by objective.
    std::vector<double> perturbed_parent = {parent[0] + 0.15, parent[1] + 0.05, parent[2] - 0.1};
    auto ranked = model.get_ranked_bootstrap_initial_values(perturbed_parent);
    CHECK_TRUE(ranked.size() >= 2);
    double prev_obj = -1.0;
    for (const auto& cand : ranked) {
        CHECK_EQ(static_cast<int>(cand.size()), 3);
        for (int i = 0; i < 3; ++i) {
            std::size_t si = static_cast<std::size_t>(i);
            CHECK_TRUE(std::isfinite(cand[si]));
            CHECK_TRUE(cand[si] > model.parameters()[si].lower_bound());
            CHECK_TRUE(cand[si] < model.parameters()[si].upper_bound());
        }
        double obj = model.evaluate_bootstrap_initial_objective(cand);
        CHECK_TRUE(obj >= prev_obj);
        prev_obj = obj;
    }

    // Exact-only frame where parent == defaults -> deduplicated to 1 candidate.
    Bulletin17CDistribution exact_model(create_flood_data_frame(),
                                        UnivariateDistributionType::Normal);
    std::vector<double> exact_defaults;
    for (const auto& p : exact_model.parameters()) exact_defaults.push_back(p.value());
    auto deduped = exact_model.get_ranked_bootstrap_initial_values(exact_defaults);
    CHECK_EQ(static_cast<int>(deduped.size()), 1);

    // Out-of-bounds parent gets clamped to midpoint of bounds rather than rejected.
    std::vector<double> oob_parent{exact_model.parameters()[0].upper_bound() + 500.0,
                                   exact_model.parameters()[1].lower_bound() - 10.0};
    auto with_oob = exact_model.get_ranked_bootstrap_initial_values(oob_parent);
    CHECK_TRUE(with_oob.size() >= 1);
    double mid0 =
        0.5 * (exact_model.parameters()[0].lower_bound() + exact_model.parameters()[0].upper_bound());
    double mid1 =
        0.5 * (exact_model.parameters()[1].lower_bound() + exact_model.parameters()[1].upper_bound());
    bool found_midpoint = false;
    for (const auto& c : with_oob) {
        if (std::fabs(c[0] - mid0) < 1e-9 && std::fabs(c[1] - mid1) < 1e-9) found_midpoint = true;
    }
    CHECK_TRUE(found_midpoint);
}

}  // namespace

int main() {
    test_clone_with_data_frame_binds_supplied_frame_and_preserves_parameters();
    test_clone_with_data_frame_preserves_penalty_configuration();
    test_clone_with_data_frame_then_set_random_penalty_function_installs_penalty();
    test_clone_with_data_frame_processes_supplied_frame_thresholds();

    test_set_default_parameters_duplicate_low_outlier_sample_computes_finite_initials();
    test_set_default_parameters_uncertain_only_skips_ros_override();

    test_v201_systematic_jacobian_analytical_and_linked_fd();
    test_v201_exponential_gmm_location_upper_bound_override();
    test_v201_resilient_ros_init_warning_and_error_shells();
    test_v201_set_random_penalty_function_log_scale_perturbation();
    test_v201_bootstrap_initial_objective_and_ranked_candidates();

    return chtest::summary("bulletin17c_clone_with_data_frame");
}
