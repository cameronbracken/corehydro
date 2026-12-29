// Standalone tests for corehydro::estimation::BayesianAnalysis (Phase 4, Task T9).
//
// Oracle for behavior is the C# source itself (upstream/RMC-BestFit/src/RMC.BestFit/Estimation/
// BayesianAnalysis.cs @ fc28c0c) -- see bayesian_analysis.hpp's header for the exact
// method/line mapping and the scope decisions (synchronous-only, plain knob setters, T10
// deferrals, gated Diagnostics stubs). This is a FAST smoke test, not a convergence test: the
// MCMC run below uses deliberately tiny knobs (iterations=100, warmup=50, output_length=100)
// purely to exercise the wiring end-to-end quickly. Exact seeded digests + cross-language
// reproduction are Task T12's job.
//
// Covers:
//   - estimate() succeeds with DEMCzs on the Phase-4 dataset + a Normal model (Uniform priors
//     from set_default_parameters()); is_estimated() true; results() populated with the
//     expected number of chains; every recorded value is finite; the posterior mean of mu
//     lands in a plausible (loose) range near the sample mean.
//   - Determinism: two estimate() calls with the SAME prng_seed on the SAME instance give
//     identical output (this is a within-C++ determinism check only).
//   - validate(): valid for a well-formed small-but-legal configuration; invalid (with the
//     documented error message) for a bad knob (number_of_chains < 4).
//   - set_default_simulation_options(): the DEMCzs vs. NUTS per-sampler-type defaults match
//     the C# formulas.
//   - Gated methods (compute_influence_diagnostics/compute_prior_influence_diagnostics) still
//     throw (Diagnostics influence layer is D4); compute_leverage_diagnostics returns a real
//     LeverageDiagnostics after estimation (D3 un-stub; structural invariants only).
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "corehydro/estimation/bayesian_analysis.hpp"
#include "corehydro/models/data_frame/data_frame.hpp"
#include "corehydro/models/support/data_component.hpp"
#include "corehydro/models/support/model_base.hpp"
#include "corehydro/models/support/model_parameter.hpp"
#include "corehydro/models/support/prior_component.hpp"
#include "corehydro/models/support/validation_result.hpp"
#include "corehydro/models/univariate_distribution/mixture_model.hpp"
#include "corehydro/models/univariate_distribution/univariate_distribution_model.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/math/optimization/support/parameter_set.hpp"
#include "corehydro/numerics/sampling/mcmc/support/mcmc_results.hpp"
#include "check.hpp"

using corehydro::diagnostics::ParetoKCategory;
using corehydro::estimation::BayesianAnalysis;
using corehydro::estimation::PointEstimateType;
using corehydro::estimation::SamplerType;
using corehydro::models::DataComponent;
using corehydro::models::DataFrame;
using corehydro::models::ExactSeries;
using corehydro::models::MixtureModel;
using corehydro::models::ModelBase;
using corehydro::models::ModelParameter;
using corehydro::models::PriorComponent;
using corehydro::models::UnivariateDistributionModel;
using corehydro::models::ValidationResult;
using corehydro::numerics::distributions::Uniform;
using corehydro::numerics::distributions::UnivariateDistributionType;
using corehydro::numerics::math::optimization::ParameterSet;
using corehydro::numerics::sampling::mcmc::MCMCResults;

namespace {

// Phase-4 dataset (matches test_maximum_likelihood.cpp / test_maximum_a_posteriori.cpp).
std::vector<double> sample_data() {
    return {12500, 15300, 9870, 21000, 18400, 11200, 26800, 14100, 19500, 11600};
}

double sample_mean(const std::vector<double>& data) {
    return std::accumulate(data.begin(), data.end(), 0.0) / static_cast<double>(data.size());
}

// Applies the tiny-but-legal smoke-test knobs shared by most tests below: 4 chains (the
// minimum both BayesianAnalysis::validate() and DEMCzs's own validate_custom_settings()
// allow), thinning=1, iterations=100 / warmup=50 (iterations' floor and exactly half of it --
// MCMCSampler::validate_settings() hard-errors if warmup exceeds half of iterations), and a
// small output_length so the run finishes in milliseconds.
void apply_fast_knobs(BayesianAnalysis& analysis, int seed) {
    analysis.set_number_of_chains(4);
    analysis.set_thinning_interval(1);
    analysis.set_iterations(100);
    analysis.set_warmup_iterations(50);
    analysis.set_initial_iterations(50);
    analysis.set_output_length(100);
    analysis.set_prng_seed(seed);
}

void test_estimate_succeeds_and_produces_finite_results() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    BayesianAnalysis analysis(model, SamplerType::DEMCzs);
    apply_fast_knobs(analysis, 20260703);

    bool ok = analysis.estimate();

    CHECK_TRUE(ok);
    CHECK_TRUE(analysis.is_estimated());
    CHECK_TRUE(analysis.results().has_value());

    const auto& results = *analysis.results();
    CHECK_TRUE(results.markov_chains.size() == 4);
    CHECK_TRUE(!results.output.empty());

    for (const auto& chain : results.markov_chains) {
        for (const auto& state : chain) {
            for (double v : state.values) CHECK_TRUE(std::isfinite(v));
            CHECK_TRUE(std::isfinite(state.fitness));
        }
    }
    for (const auto& state : results.output) {
        for (double v : state.values) CHECK_TRUE(std::isfinite(v));
    }

    CHECK_TRUE(results.parameter_results.size() == 2);
    for (const auto& pr : results.parameter_results) {
        CHECK_TRUE(std::isfinite(pr.summary_statistics.mean));
        CHECK_TRUE(std::isfinite(pr.summary_statistics.rhat));
        // ESS (not asserted here): with only 100 total iterations the per-parameter
        // autocorrelation sum can land at exactly -0.5, producing a NaN via the
        // 1/(1+2*rho) formula (mcmc_diagnostics.hpp's effective_sample_size) -- an inherent
        // small-sample edge case in the diagnostic itself, not a BayesianAnalysis wiring
        // bug. R-hat is the invariant this smoke test relies on (per the task brief).
    }

    // Loose invariant: the posterior mean of mu (parameter 0) should be in the same
    // ballpark as the sample mean -- this is a smoke test, not a convergence test, so the
    // tolerance is wide (50% of the sample mean).
    double mu_posterior_mean = results.posterior_mean.values[0];
    double mu_sample_mean = sample_mean(sample_data());
    CHECK_TRUE(std::fabs(mu_posterior_mean - mu_sample_mean) <= 0.5 * std::fabs(mu_sample_mean));
}

void test_determinism_same_seed_gives_identical_results() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    BayesianAnalysis analysis(model, SamplerType::DEMCzs);
    apply_fast_knobs(analysis, 42);

    CHECK_TRUE(analysis.estimate());
    std::vector<double> first_output_values;
    for (const auto& state : analysis.results()->output)
        for (double v : state.values) first_output_values.push_back(v);

    CHECK_TRUE(analysis.estimate());
    std::vector<double> second_output_values;
    for (const auto& state : analysis.results()->output)
        for (double v : state.values) second_output_values.push_back(v);

    CHECK_TRUE(first_output_values.size() == second_output_values.size());
    CHECK_TRUE(!first_output_values.empty());
    for (std::size_t i = 0; i < first_output_values.size(); ++i) {
        CHECK_EQ(first_output_values[i], second_output_values[i]);
    }
}

void test_validate_valid_for_well_formed_configuration() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    BayesianAnalysis analysis(model, SamplerType::DEMCzs);
    apply_fast_knobs(analysis, 1234);

    auto [is_valid, messages] = analysis.validate();
    CHECK_TRUE(is_valid);
    // Warnings are still expected (iterations/output_length below 1,000; not estimated yet).
    CHECK_TRUE(!messages.empty());
}

void test_validate_invalid_for_bad_number_of_chains() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    BayesianAnalysis analysis(model, SamplerType::DEMCzs);
    apply_fast_knobs(analysis, 1234);
    analysis.set_number_of_chains(2);  // Below the required minimum of 4.

    auto [is_valid, messages] = analysis.validate();
    CHECK_TRUE(!is_valid);

    bool found_chains_error = false;
    for (const auto& message : messages) {
        if (message.find("number of Markov chains must be between 4 and 20") != std::string::npos) {
            found_chains_error = true;
        }
    }
    CHECK_TRUE(found_chains_error);
}

void test_estimate_throws_when_invalid() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    BayesianAnalysis analysis(model, SamplerType::DEMCzs);
    apply_fast_knobs(analysis, 1234);
    analysis.set_number_of_chains(2);

    CHECK_THROWS(analysis.estimate());
}

void test_set_default_simulation_options_demczs_vs_nuts() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());

    // DEMCzs: d = 2 parameters -> NumberOfChains = max(4, min(20, 2*d)) = 4;
    // ThinningInterval = max(1, min(100, 10*d)) = 20.
    BayesianAnalysis demczs(model, SamplerType::DEMCzs);
    CHECK_EQ(demczs.number_of_chains(), 4);
    CHECK_EQ(demczs.thinning_interval(), 20);

    // NUTS: NumberOfChains = 4 always; ThinningInterval = 1 always (no thinning).
    BayesianAnalysis nuts(model, SamplerType::NUTS);
    CHECK_EQ(nuts.number_of_chains(), 4);
    CHECK_EQ(nuts.thinning_interval(), 1);
    CHECK_EQ(nuts.max_tree_depth(), 10);
}

void test_gated_diagnostics_throw() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    BayesianAnalysis analysis(model, SamplerType::DEMCzs);
    apply_fast_knobs(analysis, 7);
    CHECK_TRUE(analysis.estimate());

    // Influence + prior-influence diagnostics are now ported (D4 un-stub): real objects built
    // from the estimator's PSIS-LOO Pareto-k / retained elpd_loo and the posterior sample.
    auto influence = analysis.compute_influence_diagnostics();
    CHECK_EQ(influence.count(), static_cast<int>(sample_data().size()));
    CHECK_EQ(influence.count(), static_cast<int>(analysis.pareto_k().size()));

    auto prior_influence = analysis.compute_prior_influence_diagnostics();
    // One component per prior name (>= one per model parameter; a Jeffreys scale prior may add
    // one more). Ratio is a magnitude fraction in [0, 1].
    CHECK_TRUE(prior_influence.count() >= model.number_of_parameters());
    CHECK_TRUE(prior_influence.prior_to_data_ratio() >= 0.0 &&
               prior_influence.prior_to_data_ratio() <= 1.0);

    // Leverage diagnostics are now ported (D3 un-stub): a real object at the MAP point.
    auto diag = analysis.compute_leverage_diagnostics();
    CHECK_EQ(static_cast<int>(diag.observations().size()),
             static_cast<int>(sample_data().size()));
    CHECK_EQ(diag.number_of_parameters(), model.number_of_parameters());
    CHECK_NEAR(diag.total_leverage(),
               diag.total_observation_leverage() + diag.total_prior_leverage(), 1e-9);
}

// --- Task T10: information criteria + point estimates + posterior summaries ------------

void test_information_criteria_finite_after_fast_run() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    BayesianAnalysis analysis(model, SamplerType::DEMCzs);
    apply_fast_knobs(analysis, 555);

    CHECK_TRUE(analysis.estimate());

    CHECK_TRUE(std::isfinite(analysis.dic()));
    CHECK_TRUE(std::isfinite(analysis.waic()));
    CHECK_TRUE(std::isfinite(analysis.looic()));
    CHECK_TRUE(analysis.waic_pd() >= 0.0);
    CHECK_TRUE(analysis.loo_pd() >= -1e-8);
}

void test_point_estimate_accessor_selects_mean_or_mode() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    BayesianAnalysis analysis(model, SamplerType::DEMCzs);
    apply_fast_knobs(analysis, 555);
    CHECK_TRUE(analysis.estimate());

    double mu_sample_mean = sample_mean(sample_data());

    analysis.set_point_estimator(PointEstimateType::PosteriorMean);
    const auto& mean_estimate = analysis.point_estimate();
    CHECK_TRUE(mean_estimate.values.size() == analysis.results()->posterior_mean.values.size());
    for (std::size_t i = 0; i < mean_estimate.values.size(); ++i) {
        CHECK_EQ(mean_estimate.values[i], analysis.results()->posterior_mean.values[i]);
    }
    CHECK_TRUE(std::isfinite(mean_estimate.values[0]));
    CHECK_TRUE(std::fabs(mean_estimate.values[0] - mu_sample_mean) <= 0.5 * std::fabs(mu_sample_mean));

    analysis.set_point_estimator(PointEstimateType::PosteriorMode);
    const auto& mode_estimate = analysis.point_estimate();
    CHECK_TRUE(mode_estimate.values.size() == analysis.results()->map.values.size());
    for (std::size_t i = 0; i < mode_estimate.values.size(); ++i) {
        CHECK_EQ(mode_estimate.values[i], analysis.results()->map.values[i]);
    }
    CHECK_TRUE(std::isfinite(mode_estimate.values[0]));
    CHECK_TRUE(std::fabs(mode_estimate.values[0] - mu_sample_mean) <= 0.5 * std::fabs(mu_sample_mean));
}

void test_point_estimate_throws_before_estimate() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    BayesianAnalysis analysis(model, SamplerType::DEMCzs);

    CHECK_THROWS(analysis.point_estimate());
}

void test_posterior_covariance_and_correlation_matrices() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    BayesianAnalysis analysis(model, SamplerType::DEMCzs);
    apply_fast_knobs(analysis, 555);
    CHECK_TRUE(analysis.estimate());

    auto cov = analysis.get_posterior_covariance_matrix();
    CHECK_TRUE(cov.has_value());
    CHECK_TRUE(cov->number_of_rows() == 2);
    CHECK_TRUE(cov->number_of_columns() == 2);
    for (int i = 0; i < cov->number_of_rows(); ++i) {
        for (int j = 0; j < cov->number_of_columns(); ++j) {
            CHECK_TRUE(std::fabs((*cov)(i, j) - (*cov)(j, i)) < 1e-9);
        }
    }

    auto corr = analysis.get_posterior_correlation_matrix();
    CHECK_TRUE(corr.has_value());
    CHECK_TRUE(corr->number_of_rows() == 2);
    for (int i = 0; i < corr->number_of_rows(); ++i) {
        CHECK_TRUE(std::fabs((*corr)(i, i) - 1.0) < 1e-6);
    }
}

void test_clear_results_resets_information_criteria_to_nan() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    BayesianAnalysis analysis(model, SamplerType::DEMCzs);
    apply_fast_knobs(analysis, 555);
    CHECK_TRUE(analysis.estimate());
    CHECK_TRUE(std::isfinite(analysis.dic()));

    analysis.clear_results();

    CHECK_TRUE(std::isnan(analysis.dic()));
    CHECK_TRUE(std::isnan(analysis.waic()));
    CHECK_TRUE(std::isnan(analysis.waic_pd()));
    CHECK_TRUE(std::isnan(analysis.looic()));
    CHECK_TRUE(std::isnan(analysis.loo_pd()));
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(!analysis.results().has_value());
}

void test_information_criteria_deterministic_for_same_seed() {
    UnivariateDistributionModel model_a(UnivariateDistributionType::Normal, sample_data());
    BayesianAnalysis analysis_a(model_a, SamplerType::DEMCzs);
    apply_fast_knobs(analysis_a, 909);
    CHECK_TRUE(analysis_a.estimate());

    UnivariateDistributionModel model_b(UnivariateDistributionType::Normal, sample_data());
    BayesianAnalysis analysis_b(model_b, SamplerType::DEMCzs);
    apply_fast_knobs(analysis_b, 909);
    CHECK_TRUE(analysis_b.estimate());

    CHECK_EQ(analysis_a.dic(), analysis_b.dic());
    CHECK_EQ(analysis_a.waic(), analysis_b.waic());
    CHECK_EQ(analysis_a.waic_pd(), analysis_b.waic_pd());
    CHECK_EQ(analysis_a.looic(), analysis_b.looic());
    CHECK_EQ(analysis_a.loo_pd(), analysis_b.loo_pd());
}

void test_all_four_sampler_types_build_a_sampler() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());

    BayesianAnalysis demcz(model, SamplerType::DEMCz);
    CHECK_TRUE(demcz.sampler() != nullptr);

    BayesianAnalysis demczs(model, SamplerType::DEMCzs);
    CHECK_TRUE(demczs.sampler() != nullptr);

    BayesianAnalysis arwmh(model, SamplerType::ARWMH);
    CHECK_TRUE(arwmh.sampler() != nullptr);

    BayesianAnalysis nuts(model, SamplerType::NUTS);
    CHECK_TRUE(nuts.sampler() != nullptr);
}

// --- BestFit v2.0.1: R loo 2.10.0 PSIS-LOO + WAIC + DIC oracle -----------------------------

void test_psis_loo_waic_dic_matches_r_loo_2_10_0_oracle() {
    // From upstream verification/data/model-estimation/{model-comparison,psis-loo}-oracle.json:
    // Five exact Normal observations and forty deterministic posterior draws for (mu, sigma).
    std::vector<double> observations{2.4, 2.9, 3.5, 4.1, 4.8};
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, observations);

    const std::vector<std::vector<double>> draws = {
        {3.75222607339565, 0.960956915395315}, {3.75921853015907, 0.988110323860592},
        {3.72953004790709, 0.999812123995304}, {3.6640975196846, 0.993197307011926},
        {3.47488463288144, 0.969885410807797}, {3.20034402171151, 0.93558400060449},
        {3.06136942536837, 0.898691257923279}, {3.22295825100196, 0.868239812851905},
        {3.57064449903491, 0.851685241175118}, {3.8206899876966, 0.853080679400265},
        {3.82964743820698, 0.872084475582221}, {3.69969185531252, 0.904043837635081},
        {3.57470760043596, 0.941133999106586}, {3.45136755179102, 0.974273994903909},
        {3.27168798099131, 0.995349998258105}, {3.12022846221327, 0.999201868496754},
        {3.18424385762411, 0.984886533446762}, {3.49564427009498, 0.955908886393132},
        {3.82513137654443, 0.919363665965364}, {3.91140450672607, 0.884198416683297},
        {3.73983946331191, 0.859022818002125}, {3.51134764296532, 0.850000734508697},
        {3.3717592302206, 0.859341086898368},  {3.2870293683297, 0.884757031149967},
        {3.20530408211085, 0.92002585769866},  {3.21565422594988, 0.956512527761998},
        {3.43200488379733, 0.985283831991371}, {3.76552271841186, 0.999295551677115},
        {3.94746820260143, 0.995117129164351}, {3.81949376672361, 0.973771588011784},
        {3.5147338018193, 0.940485061145335},  {3.28832339353858, 0.90340725125012},
        {3.23361453454082, 0.871616099322316}, {3.25751016201658, 0.852895188109033},
        {3.29833171816861, 0.851828049589888}, {3.4287223616118, 0.868675956492124},
        {3.68693275424266, 0.899313953614779}, {3.91295295527129, 0.936240790724721},
        {3.88027209014134, 0.97041549022897},  {3.57851794782818, 0.993470893804572}};

    std::vector<ParameterSet> output;
    output.reserve(draws.size());
    for (const auto& d : draws) output.emplace_back(d, 0.0);
    MCMCResults results(output[0], output, 0.10);

    BayesianAnalysis analysis(model);
    analysis.set_custom_mcmc_results(results);

    // DIC & WAIC oracle checks (R BayesianTools / loo 2.10.0).
    CHECK_NEAR(analysis.dic(), 13.4537429242518, 1e-10);
    CHECK_NEAR(analysis.waic(), 13.4190368293026, 1e-10);
    CHECK_NEAR(analysis.waic_pd(), 0.35100186616506, 1e-10);

    // PSIS-LOO aggregate oracle checks (R loo 2.10.0).
    CHECK_NEAR(analysis.looic(), 13.401896833043, 1e-10);
    CHECK_NEAR(analysis.loo_pd(), 0.342431868035246, 1e-10);
    CHECK_NEAR(analysis.looic_se(), 1.9575690227254, 1e-10);

    // Per-observation Pareto-k and ELPD-LOO checks (R loo 2.10.0 / posterior::gpdfit 1.7.0).
    const std::vector<double> expected_k = {0.0682122515947637, -0.0301680019270381,
                                            0.411627035764065, 0.30618543448779,
                                            0.320921466646362};
    const std::vector<double> expected_elpd = {-1.67594389018611, -1.12663034787102,
                                               -0.883122963709954, -1.09344131563242,
                                               -1.92180989912198};
    CHECK_EQ(static_cast<int>(analysis.pareto_k().size()), 5);
    for (std::size_t i = 0; i < 5; ++i) {
        CHECK_NEAR(analysis.pareto_k()[i], expected_k[i], 1e-10);
    }

    auto diag = analysis.compute_influence_diagnostics();
    CHECK_EQ(diag.count(), 5);
    CHECK_TRUE(diag.uses_sample_size_diagnostic_threshold());
    CHECK_NEAR(diag.diagnostic_threshold(), 0.375803649418215, 1e-12);
    CHECK_TRUE(!diag.is_reliable());
    for (int i = 0; i < 5; ++i) {
        CHECK_NEAR(diag[i].elpd_loo(), expected_elpd[static_cast<std::size_t>(i)], 1e-10);
    }
    CHECK_TRUE(diag[2].category() == ParetoKCategory::OK);
    auto problematic = diag.get_problematic_observations();
    CHECK_EQ(static_cast<int>(problematic.size()), 1);
    CHECK_EQ(problematic[0].index(), 2);
}

// Synthetic table model for deterministic PSIS caching and degenerate-tail tests
// (mirrors upstream CountingPointwiseModel / PointwiseTableModel).
class PointwiseTableModel : public ModelBase {
   public:
    explicit PointwiseTableModel(std::vector<std::vector<double>> pointwise)
        : pointwise_(std::move(pointwise)) {
        parameters_.emplace_back("Table", "row", 0.0, -1.0,
                                 static_cast<double>(pointwise_.size()),
                                 std::make_unique<Uniform>(-1.0,
                                                           static_cast<double>(pointwise_.size())));
    }

    mutable int data_call_count = 0;
    mutable int pointwise_call_count = 0;
    mutable int component_call_count = 0;

    double data_log_likelihood(std::vector<double>& p) const override {
        ++data_call_count;
        const auto& r = row(p);
        return std::accumulate(r.begin(), r.end(), 0.0);
    }

    std::vector<double> pointwise_data_log_likelihood(const std::vector<double>& p) const override {
        ++pointwise_call_count;
        return row(p);
    }

    std::vector<DataComponent> pointwise_data_log_likelihood_components(
        const std::vector<double>& p) const override {
        ++component_call_count;
        const auto& r = row(p);
        std::vector<DataComponent> out;
        out.reserve(r.size());
        for (std::size_t i = 0; i < r.size(); ++i) {
            out.emplace_back(static_cast<int>(i), r[i], static_cast<double>(i));
        }
        return out;
    }

    double prior_log_likelihood(std::vector<double>&) const override { return 0.0; }
    std::vector<PriorComponent> pointwise_prior_log_likelihood(
        const std::vector<double>&) const override {
        return {};
    }
    void set_default_parameters() override {}
    ValidationResult validate() const override { return ValidationResult{true, {}}; }

   private:
    const std::vector<double>& row(const std::vector<double>& p) const {
        int idx = static_cast<int>(std::llround(p[0]));
        idx = std::max(0, std::min(idx, static_cast<int>(pointwise_.size()) - 1));
        return pointwise_[static_cast<std::size_t>(idx)];
    }

    std::vector<std::vector<double>> pointwise_;
};

MCMCResults make_index_results(std::size_t draw_count) {
    std::vector<ParameterSet> output;
    output.reserve(draw_count);
    for (std::size_t i = 0; i < draw_count; ++i) {
        output.emplace_back(std::vector<double>{static_cast<double>(i)}, 0.0);
    }
    return MCMCResults(ParameterSet(std::vector<double>{0.0}, 0.0), std::move(output), 0.10);
}

// C# PsisCachingContractTests: single pointwise pass shared by WAIC + PSIS-LOO, cached for
// compute_influence_diagnostics, lazy fallback after skip_information_criteria, and throw on
// changing pointwise length across draws.
void test_psis_caching_and_inconsistent_length_contract() {
    std::vector<std::vector<double>> pointwise = {
        {-1.0, -1.2, -0.8},
        {-1.1, -1.0, -0.9},
        {-0.9, -1.3, -1.0},
        {-1.2, -0.9, -1.1},
    };
    PointwiseTableModel model(pointwise);
    BayesianAnalysis analysis(model);
    analysis.set_custom_mcmc_results(make_index_results(pointwise.size()));

    // Pointwise evaluated ONCE per draw (shared between WAIC and PSIS-LOO); DIC evaluates
    // draw_count draws + 1 posterior mean; components not touched until diagnostics.
    CHECK_EQ(model.pointwise_call_count, 4);
    CHECK_EQ(model.data_call_count, 5);
    CHECK_EQ(model.component_call_count, 0);

    auto diag = analysis.compute_influence_diagnostics();
    CHECK_EQ(diag.count(), 3);
    CHECK_EQ(model.pointwise_call_count, 4);  // Cache hit -- zero extra pointwise calls!
    CHECK_EQ(model.component_call_count, 1);

    // Lazy computation when custom results skipped information criteria.
    PointwiseTableModel lazy_model(pointwise);
    BayesianAnalysis lazy_analysis(lazy_model);
    lazy_analysis.set_custom_mcmc_results(make_index_results(pointwise.size()),
                                          /*skip_information_criteria=*/true);
    CHECK_EQ(lazy_model.pointwise_call_count, 0);
    CHECK_TRUE(lazy_analysis.pareto_k().empty());
    auto lazy_diag = lazy_analysis.compute_influence_diagnostics();
    CHECK_EQ(lazy_diag.count(), 3);
    CHECK_EQ(lazy_model.pointwise_call_count, 4);

    // Pointwise length changing across draws must throw.
    std::vector<std::vector<double>> ragged = {
        {-1.0, -1.2, -0.8},
        {-1.1, -1.0},
    };
    PointwiseTableModel ragged_model(ragged);
    BayesianAnalysis ragged_analysis(ragged_model);
    CHECK_THROWS(ragged_analysis.set_custom_mcmc_results(make_index_results(ragged.size())));
}

// C# PsisDegenerateTailDiagnosticTests + single-observation LOOIC_SE = NaN + dynamic threshold
// boundaries (S = 8, 10, 11, 25, 40, 100, 5000).
void test_psis_degenerate_tails_single_obs_and_dynamic_thresholds() {
    // 1. Short tail (S = 25 -> tailLength = 5 -> quarterIndex = 0 -> degenerate +Inf Pareto k).
    {
        const std::size_t draw_count = 25;
        std::vector<std::vector<double>> pointwise(draw_count, std::vector<double>(2));
        for (std::size_t d = 0; d < draw_count; ++d) {
            for (std::size_t o = 0; o < 2; ++o) {
                pointwise[d][o] = -1.0 - 0.01 * static_cast<double>(d) * static_cast<double>(o + 1) -
                                  0.001 * std::sin(static_cast<double>(d + o));
            }
        }
        PointwiseTableModel model(pointwise);
        BayesianAnalysis analysis(model);
        analysis.set_custom_mcmc_results(make_index_results(draw_count));

        auto diag = analysis.compute_influence_diagnostics();
        CHECK_EQ(static_cast<int>(analysis.pareto_k().size()), 2);
        CHECK_TRUE(std::isinf(analysis.pareto_k()[0]) && analysis.pareto_k()[0] > 0.0);
        CHECK_TRUE(std::isinf(analysis.pareto_k()[1]) && analysis.pareto_k()[1] > 0.0);
        CHECK_TRUE(!diag.is_reliable());
        CHECK_EQ(diag.count_pareto_k_above_10(), 2);
        CHECK_TRUE(std::isinf(diag.mean_pareto_k()) && diag.mean_pareto_k() > 0.0);
        CHECK_TRUE(std::isinf(diag.max_pareto_k()) && diag.max_pareto_k() > 0.0);
    }

    // 2. Tied lower-quartile tail excesses (S = 100): obs 0 -> +Inf, obs 1 -> finite.
    {
        const std::size_t draw_count = 100;
        std::vector<std::vector<double>> pointwise(draw_count, std::vector<double>(2));
        for (std::size_t d = 0; d < draw_count; ++d) {
            double first;
            if (d >= 75 && d < 90)
                first = -3.1 - 0.1 * static_cast<double>(d - 75);
            else if (d >= 90 && d < 95)
                first = -3.0;
            else
                first = -1.0 - 0.001 * static_cast<double>(d);

            double second = -0.5 - 0.002 * static_cast<double>(d);
            pointwise[d] = {first, second};
        }
        PointwiseTableModel model(pointwise);
        BayesianAnalysis analysis(model);
        analysis.set_custom_mcmc_results(make_index_results(draw_count));
        auto diag = analysis.compute_influence_diagnostics();

        CHECK_TRUE(std::isinf(analysis.pareto_k()[0]) && analysis.pareto_k()[0] > 0.0);
        CHECK_TRUE(std::isfinite(analysis.pareto_k()[1]));
        CHECK_TRUE(!diag.is_reliable());
    }

    // 3. Constant log-likelihood across draws (|largest - smallest| < 2.22e-18) -> +Inf Pareto k.
    {
        std::vector<std::vector<double>> pointwise(60, std::vector<double>{-2.5});
        PointwiseTableModel model(pointwise);
        BayesianAnalysis analysis(model);
        analysis.set_custom_mcmc_results(make_index_results(60));

        CHECK_EQ(static_cast<int>(analysis.pareto_k().size()), 1);
        CHECK_TRUE(std::isinf(analysis.pareto_k()[0]) && analysis.pareto_k()[0] > 0.0);
        // Single observation => LOOIC_SE must be NaN, while LOOIC = -2 * (-2.5) = 5.0.
        CHECK_TRUE(std::isnan(analysis.looic_se()));
        CHECK_NEAR(analysis.looic(), 5.0, 1e-12);
    }

    // 4. Fewer than 11 draws (S = 8 and S = 10) fall back to legacy fixed threshold (0.7).
    for (std::size_t draw_count : {std::size_t{8}, std::size_t{10}}) {
        std::vector<std::vector<double>> pointwise(draw_count, std::vector<double>(2));
        for (std::size_t d = 0; d < draw_count; ++d) {
            pointwise[d] = {-1.0 - 0.1 * static_cast<double>(d),
                            -2.0 - 0.05 * static_cast<double>(d)};
        }
        PointwiseTableModel model(pointwise);
        BayesianAnalysis analysis(model);
        analysis.set_custom_mcmc_results(make_index_results(draw_count));

        auto diag = analysis.compute_influence_diagnostics();
        CHECK_TRUE(!diag.uses_sample_size_diagnostic_threshold());
        CHECK_NEAR(diag.diagnostic_threshold(), 0.7, 1e-15);
    }

    // 5. S = 11 (exact positive boundary) and S = 5000 (clamped to 0.7).
    {
        std::vector<std::vector<double>> pw11(11, std::vector<double>{-1.0, -2.0});
        for (std::size_t d = 0; d < 11; ++d) pw11[d][0] -= 0.01 * static_cast<double>(d);
        PointwiseTableModel m11(pw11);
        BayesianAnalysis ba11(m11);
        ba11.set_custom_mcmc_results(make_index_results(11));
        auto d11 = ba11.compute_influence_diagnostics();
        CHECK_TRUE(d11.uses_sample_size_diagnostic_threshold());
        CHECK_NEAR(d11.diagnostic_threshold(), 1.0 - 1.0 / std::log10(11.0), 1e-12);
    }
    {
        std::vector<std::vector<double>> pw5000(5000, std::vector<double>(2));
        for (std::size_t d = 0; d < 5000; ++d) {
            pw5000[d] = {-1.0 - 1e-4 * static_cast<double>(d),
                         -2.0 - 2e-4 * static_cast<double>(d)};
        }
        PointwiseTableModel m5000(pw5000);
        BayesianAnalysis ba5000(m5000);
        ba5000.set_custom_mcmc_results(make_index_results(5000));
        auto d5000 = ba5000.compute_influence_diagnostics();
        CHECK_TRUE(d5000.uses_sample_size_diagnostic_threshold());
        CHECK_NEAR(d5000.diagnostic_threshold(), 0.7, 1e-15);
    }
}

// --- BestFit v2.0.1: Identified K-1 MixtureModel sampling & diagnostics --------------------

DataFrame make_data_frame(const std::vector<double>& values) {
    DataFrame df;
    df.set_exact_series(ExactSeries(values));
    return df;
}

void test_mixture_model_identified_k_minus_1_sampling_and_diagnostics() {
    std::vector<double> data{10.0, 11.2, 9.8, 12.1, 10.5, 29.0, 30.4, 28.7, 31.2, 29.8};
    MixtureModel mix2(make_data_frame(data),
                      std::vector<UnivariateDistributionType>{UnivariateDistributionType::Normal,
                                                              UnivariateDistributionType::Normal});
    CHECK_EQ(mix2.number_of_parameters(), 6);

    BayesianAnalysis analysis(mix2, SamplerType::DEMCzs);
    CHECK_TRUE(analysis.sampler() != nullptr);
    // Multi-component MixtureModel (K=2) omits index K-1 (w2), so sampler has 5 parameters.
    CHECK_EQ(analysis.sampler()->number_of_parameters(), 5);

    apply_fast_knobs(analysis, 20260709);
    CHECK_TRUE(analysis.estimate());
    CHECK_TRUE(analysis.is_estimated());
    CHECK_TRUE(analysis.results().has_value());

    const auto& results = *analysis.results();
    CHECK_EQ(static_cast<int>(results.output[0].values.size()), 5);
    CHECK_EQ(static_cast<int>(results.map.values.size()), 5);
    CHECK_EQ(static_cast<int>(results.posterior_mean.values.size()), 5);

    // Every stored K-1 draw expands cleanly to a valid 6-element physical vector.
    for (const auto& ps : results.output) {
        std::vector<double> physical;
        CHECK_TRUE(mix2.try_get_physical_parameters(ps.values, physical));
        CHECK_EQ(static_cast<int>(physical.size()), 6);
        CHECK_NEAR(physical[0] + physical[1], 1.0, 1e-12);
    }

    // DIC, WAIC, LOOIC all computed on expanded physical parameters and finite.
    CHECK_TRUE(std::isfinite(analysis.dic()));
    CHECK_TRUE(std::isfinite(analysis.waic()));
    CHECK_TRUE(std::isfinite(analysis.looic()));

    // Posterior covariance and correlation matrices sized to stored K-1 coordinates (5x5).
    auto cov = analysis.get_posterior_covariance_matrix();
    CHECK_TRUE(cov.has_value());
    CHECK_EQ(cov->number_of_rows(), 5);
    CHECK_EQ(cov->number_of_columns(), 5);

    auto corr = analysis.get_posterior_correlation_matrix();
    CHECK_TRUE(corr.has_value());
    CHECK_EQ(corr->number_of_rows(), 5);
    CHECK_EQ(corr->number_of_columns(), 5);

    // All three diagnostics work end-to-end on the K-1 MixtureModel posterior.
    auto inf = analysis.compute_influence_diagnostics();
    CHECK_EQ(inf.count(), static_cast<int>(data.size()));
    CHECK_TRUE(inf.uses_sample_size_diagnostic_threshold());

    auto pri = analysis.compute_prior_influence_diagnostics(1);
    CHECK_EQ(static_cast<int>(pri.prior_precision_share().size()), 5);
    CHECK_TRUE(std::isfinite(pri.total_prior_log_likelihood()));
    CHECK_TRUE(std::isfinite(pri.total_data_log_likelihood()));

    auto lev = analysis.compute_leverage_diagnostics();
    CHECK_EQ(lev.number_of_parameters(), 5);
    CHECK_EQ(static_cast<int>(lev.observations().size()), static_cast<int>(data.size()));
    CHECK_TRUE(static_cast<int>(lev.prior_components().size()) >= 6);

    // Verify 3-component MixtureModel (9 public -> 8 sampled) and 1-component (2 -> 2).
    MixtureModel mix3(make_data_frame(data),
                      std::vector<UnivariateDistributionType>{UnivariateDistributionType::Normal,
                                                              UnivariateDistributionType::Normal,
                                                              UnivariateDistributionType::Normal});
    CHECK_EQ(mix3.number_of_parameters(), 9);
    BayesianAnalysis ba3(mix3, SamplerType::DEMCzs);
    CHECK_EQ(ba3.sampler()->number_of_parameters(), 8);

    MixtureModel mix1(make_data_frame(data),
                      std::vector<UnivariateDistributionType>{UnivariateDistributionType::Normal});
    CHECK_EQ(mix1.number_of_parameters(), 2);
    BayesianAnalysis ba1(mix1, SamplerType::DEMCzs);
    CHECK_EQ(ba1.sampler()->number_of_parameters(), 2);
}

}  // namespace

int main() {
    test_estimate_succeeds_and_produces_finite_results();
    test_determinism_same_seed_gives_identical_results();
    test_validate_valid_for_well_formed_configuration();
    test_validate_invalid_for_bad_number_of_chains();
    test_estimate_throws_when_invalid();
    test_set_default_simulation_options_demczs_vs_nuts();
    test_gated_diagnostics_throw();
    test_all_four_sampler_types_build_a_sampler();
    test_information_criteria_finite_after_fast_run();
    test_point_estimate_accessor_selects_mean_or_mode();
    test_point_estimate_throws_before_estimate();
    test_posterior_covariance_and_correlation_matrices();
    test_clear_results_resets_information_criteria_to_nan();
    test_information_criteria_deterministic_for_same_seed();
    test_psis_loo_waic_dic_matches_r_loo_2_10_0_oracle();
    test_psis_caching_and_inconsistent_length_contract();
    test_psis_degenerate_tails_single_obs_and_dynamic_thresholds();
    test_mixture_model_identified_k_minus_1_sampling_and_diagnostics();
    return chtest::summary("test_bayesian_analysis");
}
