// ported from: RMC-BestFit/src/RMC.BestFit/Analyses/SpatialExtremes/SpatialGEVAnalysis.cs @ 0d478ef
//
// A Bayesian MCMC estimation over the hierarchical SpatialGEV model: drives a BayesianAnalysis
// over the model, then turns the posterior draws into per-site GEV-parameter / quantile credible
// bands (SiteResults), a regional (per-draw site-averaged) UncertaintyAnalysisResults, ungauged-
// location predictions (conditional GP kriging with optional seeded conditional residual),
// leave-one-site-out cross-validation via CreateReducedModel, and the four uncertainty methods
// (BayesianPosterior, BayesianInflated, GodambeSandwich, SpatialBootstrap).
//
// LOAD-BEARING compute sequence ported; WPF/event/gate/XML plumbing DROPPED per the A5/X3 precedent.
// Specifically SKIPPED (each is GUI/threading/serialization with no numerical content):
//   * the XML ctor + `ToXElement` -- XElement (de)serialization.
//   * every `*_PropertyChanged` / `*_CollectionChanged` handler and the INotifyPropertyChanged/
//     INotifyCollectionChanged cascades they drive. Their reprocess-vs-clear decisions are surfaced
//     HERE by explicit-invalidation mutators (`set_probability_ordinates` calls
//     `handle_ordinates_changed()`).
//   * the reprocess gate (`_reprocessGate`), `CancellationTokenSource` + `CancelAnalysis`,
//     `SafeProgressReporter`, `AnalysisStarting`/`AnalysisCompleted` events, and
//     `ReprocessIfEstimated` -- run-lifecycle plumbing.
//   * `RaisePropertyChange` and `Debug.WriteLine` calls throughout.
//
// The C# `async Task RunAsync` / `...Async` helpers port to synchronous methods; every `Parallel.For`
// becomes a serial loop (the loop bodies are independent writes / order-independent reductions, so
// the result is numerically identical).
//
// DEVIATIONS (documented):
//   1. OWNERSHIP. The C# `SpatialGEV` model is a GC reference type; here the analysis OWNS it via
//      `std::unique_ptr` (the ctor's null-guard maps to the C# ArgumentNullException).
//      `BayesianAnalysis` holds a `ModelBase&` into that owned model, so the analysis is
//      non-copyable / non-movable.
//   2. RESULT NULLABILITY. C# `UncertaintyAnalysisResults?` / `SpatialGEVSiteResults[]?` /
//      `SpatialGEVCrossValidationResults?` / `SpatialGEVBootstrapResults?` / `double[,]?` ->
//      `std::optional`; the accessors return a `const ...*` (null <=> empty optional).
//      `analysis_results()` is the IBayesianAnalysis override.
//   3. CONFIDENCE-INTERVAL SHAPE. The C# regional `ConfidenceIntervals` is `double[n, 3]` and packs
//      the probability into column 0 (`[p,0] = probs[p]`), lower/upper into columns 1/2. The ported
//      UncertaintyAnalysisResults DTO (oracle-locked) stores `std::array<double, 2>` per row, so
//      the port drops the redundant probability column and stores `{lower, upper}`. The probability
//      grid is `probability_ordinates()`; any consumer recomputes it identically.
//   4. ParallelMean -> serial mean. C# `Statistics.ParallelMean` is a threaded reduction; the
//      ported `numerics::data::mean` is its serial equivalent (identical result).
//   5. RUN ERROR REPORTING. With events dropped, `run()` sets `is_estimated(false)` and lets
//      exceptions propagate to the caller instead of routing failures through `AnalysisCompleted`.
//   6. `SpatialGEVUncertaintyMethod` is defined in `spatial_gev_site_results.hpp` (same namespace
//      `corehydro::analyses`) so the site-results DTO header compiles standalone without circular
//      includes.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/analyses/spatial_extremes/spatial_gev_bootstrap_results.hpp"
#include "corehydro/analyses/spatial_extremes/spatial_gev_cross_validation_fold_status.hpp"
#include "corehydro/analyses/spatial_extremes/spatial_gev_cross_validation_results.hpp"
#include "corehydro/analyses/spatial_extremes/spatial_gev_site_results.hpp"
#include "corehydro/analyses/support/analysis_base.hpp"
#include "corehydro/analyses/support/i_bayesian_analysis.hpp"
#include "corehydro/estimation/bayesian_analysis.hpp"
#include "corehydro/estimation/covariance_computation_status.hpp"
#include "corehydro/estimation/maximum_a_posteriori.hpp"
#include "corehydro/estimation/optimization_method.hpp"
#include "corehydro/models/spatial_extremes/copula_models/spatial_regression_errors.hpp"
#include "corehydro/models/spatial_extremes/spatial_gev.hpp"
#include "corehydro/models/support/model_base.hpp"
#include "corehydro/models/support/validation_result.hpp"
#include "corehydro/models/trend_functions/general_linear_function.hpp"
#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/data/probability_ordinates.hpp"
#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/generalized_extreme_value.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/uncertainty_analysis/uncertainty_analysis_results.hpp"
#include "corehydro/numerics/math/linalg/cholesky_decomposition.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::analyses {

class SpatialGEVAnalysis : public AnalysisBase, public IBayesianAnalysis {
   public:
    using SpatialGEV = corehydro::models::spatial_extremes::SpatialGEV;
    using SpatialRegressionErrors = corehydro::models::spatial_extremes::SpatialRegressionErrors;
    using GeneralLinearFunction = corehydro::models::trend_functions::GeneralLinearFunction;
    using UncertaintyAnalysisResults =
        corehydro::numerics::distributions::UncertaintyAnalysisResults;
    using ProbabilityOrdinates = corehydro::numerics::data::ProbabilityOrdinates;
    using GoodnessOfFit = corehydro::numerics::data::GoodnessOfFit;
    using PointEstimateType = corehydro::estimation::PointEstimateType;
    using CovarianceComputationStatus = corehydro::estimation::CovarianceComputationStatus;
    using MaximumAPosteriori = corehydro::estimation::MaximumAPosteriori;
    using OptimizationMethod = corehydro::estimation::OptimizationMethod;
    using Matrix = corehydro::numerics::math::linalg::Matrix;
    using CholeskyDecomposition = corehydro::numerics::math::linalg::CholeskyDecomposition;
    using Grid = std::vector<std::vector<double>>;
    using GeneralizedExtremeValue = corehydro::numerics::distributions::GeneralizedExtremeValue;
    using Normal = corehydro::numerics::distributions::Normal;

    // (mean, lower, upper) triple returned by `get_site_quantiles` (C# named tuple).
    struct SiteQuantiles {
        std::vector<double> mean;
        std::vector<double> lower;
        std::vector<double> upper;
    };

    // (probabilities, growth_factors, lower, upper) returned by `get_regional_growth_curve`.
    struct RegionalGrowthCurve {
        std::vector<double> probabilities;
        std::vector<double> growth_factors;
        std::vector<double> lower;
        std::vector<double> upper;
    };

    // (aic, bic, observation_blocks) returned by `compute_information_criteria`.
    struct InformationCriteria {
        double aic = std::numeric_limits<double>::quiet_NaN();
        double bic = std::numeric_limits<double>::quiet_NaN();
        int observation_blocks = 0;
    };

    // C# ctor `SpatialGEVAnalysis(SpatialGEV)`: builds the BayesianAnalysis over the model,
    // then SetDefaultProbabilityOrdinates(). Null-guard maps to C# ArgumentNullException.
    explicit SpatialGEVAnalysis(std::unique_ptr<SpatialGEV> spatial_gev)
        : spatial_gev_(require_non_null(std::move(spatial_gev))),
          bayesian_analysis_(*spatial_gev_) {
        set_default_probability_ordinates();
    }

    ~SpatialGEVAnalysis() override = default;

    // Non-copyable / non-movable (deviation 1).
    SpatialGEVAnalysis(const SpatialGEVAnalysis&) = delete;
    SpatialGEVAnalysis& operator=(const SpatialGEVAnalysis&) = delete;
    SpatialGEVAnalysis(SpatialGEVAnalysis&&) = delete;
    SpatialGEVAnalysis& operator=(SpatialGEVAnalysis&&) = delete;

    // --- Members (C# properties) -----------------------------------------------------------

    // C# `SpatialGEV`: the model being estimated.
    SpatialGEV& spatial_gev() { return *spatial_gev_; }
    const SpatialGEV& spatial_gev() const { return *spatial_gev_; }

    // C# `BayesianAnalysis`. IBayesianAnalysis override.
    corehydro::estimation::BayesianAnalysis& bayesian_analysis() override {
        return bayesian_analysis_;
    }
    const corehydro::estimation::BayesianAnalysis& bayesian_analysis() const {
        return bayesian_analysis_;
    }

    // C# `ProbabilityOrdinates`: the exceedance-probability grid. Explicit invalidation/reprocess
    // via `handle_ordinates_changed()`.
    ProbabilityOrdinates& probability_ordinates() { return probability_ordinates_; }
    const ProbabilityOrdinates& probability_ordinates() const { return probability_ordinates_; }
    void set_probability_ordinates(ProbabilityOrdinates value) {
        probability_ordinates_ = std::move(value);
        handle_ordinates_changed();
    }

    // C# `AnalysisResults`: the regional uncertainty results (null until estimated).
    // IBayesianAnalysis override.
    const UncertaintyAnalysisResults* analysis_results() const override {
        return analysis_results_ ? &*analysis_results_ : nullptr;
    }

    // C# `SiteResults`: per-site GEV/quantile results (null until estimated).
    const std::vector<SpatialGEVSiteResults>* site_results() const {
        return site_results_ ? &*site_results_ : nullptr;
    }

    // C# `CrossValidationResults`: LOOCV report (null until run_cross_validation()).
    const SpatialGEVCrossValidationResults* cross_validation_results() const {
        return cross_validation_results_ ? &*cross_validation_results_ : nullptr;
    }

    // C# `UncertaintyMethod`: configured method; default BayesianPosterior.
    SpatialGEVUncertaintyMethod uncertainty_method() const { return uncertainty_method_; }
    void set_uncertainty_method(SpatialGEVUncertaintyMethod value) { uncertainty_method_ = value; }

    // C# `AppliedUncertaintyMethod`: the method actually applied by the most recent run, or
    // std::nullopt before a run or after clear_results().
    const std::optional<SpatialGEVUncertaintyMethod>& applied_uncertainty_method() const {
        return applied_uncertainty_method_;
    }

    // C# `SampleConditionalResidual`: default true.
    bool sample_conditional_residual() const { return sample_conditional_residual_; }
    void set_sample_conditional_residual(bool value) { sample_conditional_residual_ = value; }

    // C# `BootstrapReplicates`: default 200; must be positive.
    int bootstrap_replicates() const { return bootstrap_replicates_; }
    void set_bootstrap_replicates(int value) {
        if (value <= 0) {
            throw std::out_of_range("At least one bootstrap replicate is required.");
        }
        bootstrap_replicates_ = value;
    }

    // C# `BootstrapBlockSize`: default 0 (cube root of observations, rounded up); must be >= 0.
    int bootstrap_block_size() const { return bootstrap_block_size_; }
    void set_bootstrap_block_size(int value) {
        if (value < 0) {
            throw std::out_of_range("The block size cannot be negative.");
        }
        bootstrap_block_size_ = value;
    }

    // C# `BootstrapResults`: replicate accounting of the most recent bootstrap run, or nullptr.
    const SpatialGEVBootstrapResults* bootstrap_results() const {
        return bootstrap_results_ ? &*bootstrap_results_ : nullptr;
    }

    // C# `GodambeCovariance`: the sandwich covariance after compute_godambe_covariance() (nullptr
    // until computed, after clear_results(), or on failure).
    const Grid* godambe_covariance() const {
        return godambe_covariance_ ? &*godambe_covariance_ : nullptr;
    }

    // C# `GodambeCovarianceStatus`: NotComputed / Available / Failed.
    CovarianceComputationStatus godambe_covariance_status() const {
        return godambe_covariance_status_;
    }

    // C# `GodambeCovarianceDiagnostic`: diagnostic detail on Failed, else std::nullopt.
    const std::optional<std::string>& godambe_covariance_diagnostic() const {
        return godambe_covariance_diagnostic_;
    }

    // C# `VarianceInflationFactor`: default 1.0.
    double variance_inflation_factor() const { return variance_inflation_factor_; }

    // --- Lifecycle -------------------------------------------------------------------------

    // C# `SetDefaultProbabilityOrdinates`: a fresh default grid (25 ordinates).
    void set_default_probability_ordinates() { probability_ordinates_ = ProbabilityOrdinates(); }

    // C# `ClearResults`: clears the Bayesian fit, all result objects, Godambe state, applied
    // uncertainty method, bootstrap results, cached regional draws, and IsEstimated.
    void clear_results() {
        bayesian_analysis_.clear_results();
        analysis_results_.reset();
        site_results_.reset();
        cross_validation_results_.reset();
        godambe_covariance_.reset();
        godambe_covariance_status_ = CovarianceComputationStatus::NotComputed;
        godambe_covariance_diagnostic_.reset();
        applied_uncertainty_method_.reset();
        bootstrap_results_.reset();
        regional_quantile_draws_.reset();
        set_is_estimated(false);
    }

    // C# `ClearUncertaintyAnalysisResults`: clears ONLY the ordinate-keyed outputs
    // (AnalysisResults + SiteResults); the Bayesian fit and IsEstimated survive.
    void clear_uncertainty_analysis_results() {
        analysis_results_.reset();
        site_results_.reset();
    }

    // C# `RunAsync`, synchronous. Validate guard -> clear -> BayesianAnalysis.estimate() ->
    // IF estimated: build site + regional posterior results -> apply selected uncertainty method.
    // Any exception resets IsEstimated to false and propagates (no silent fallback; deviation 5).
    void run() override {
        if (!validate().is_valid) {
            throw std::runtime_error(
                "Analysis is not valid. Please check the configuration before running the "
                "analysis.");
        }

        clear_results();

        try {
            bayesian_analysis_.estimate();

            if (bayesian_analysis_.is_estimated()) {
                create_site_results();
                create_uncertainty_analysis_results();
            }

            set_is_estimated(bayesian_analysis_.is_estimated());
            if (is_estimated()) {
                apply_uncertainty_method();
            }
        } catch (...) {
            set_is_estimated(false);
            throw;
        }
    }

    // --- Result builders (public, mirroring C# public/internal seams) ----------------------

    // C# `internal RebuildPosteriorResultsAsync`, synchronous.
    void rebuild_posterior_results() {
        create_site_results();
        create_uncertainty_analysis_results();
    }

    // C# `CreateSiteResultsAsync`, synchronous.
    void create_site_results() {
        if (!bayesian_analysis_.is_estimated() || !bayesian_analysis_.results()) return;

        const auto& results = *bayesian_analysis_.results();
        int draw_count =
            std::min(bayesian_analysis_.output_length(), static_cast<int>(results.output.size()));
        create_site_results_from_draws(
            [&results](int idx) -> const std::vector<double>& {
                return results.output[static_cast<std::size_t>(idx)].values;
            },
            draw_count, results.map.values, SpatialGEVUncertaintyMethod::BayesianPosterior);
    }

    // C# `CreateUncertaintyAnalysisResultsAsync`, synchronous. Summarizes the per-draw regional
    // mean quantiles (preserving cross-site posterior dependence) rather than averaging per-site
    // interval endpoints, then computes observation-only AIC/BIC via compute_information_criteria.
    void create_uncertainty_analysis_results() {
        analysis_results_.reset();
        if (!bayesian_analysis_.is_estimated() || !bayesian_analysis_.results() || !site_results_) {
            return;
        }

        const std::vector<SpatialGEVSiteResults>& site_results = *site_results_;
        const std::vector<double>& probs = probability_ordinates_.values();
        int n = static_cast<int>(probs.size());
        int sites = spatial_gev_->sites();
        double alpha = 1.0 - bayesian_analysis_.credible_interval_width();

        UncertaintyAnalysisResults r;
        r.mode_curve.assign(static_cast<std::size_t>(n), 0.0);
        r.mean_curve.assign(static_cast<std::size_t>(n), 0.0);
        r.confidence_intervals.assign(static_cast<std::size_t>(n), {0.0, 0.0});

        bool draws_available =
            regional_quantile_draws_.has_value() &&
            static_cast<int>(regional_quantile_draws_->size()) == n &&
            (n == 0 || !(*regional_quantile_draws_)[0].empty());

        for (int p = 0; p < n; ++p) {
            std::size_t up = static_cast<std::size_t>(p);
            double sum_mode = 0.0;
            for (int j = 0; j < sites; ++j) {
                sum_mode += site_results[static_cast<std::size_t>(j)].quantile_mode[up];
            }
            r.mode_curve[up] = sum_mode / static_cast<double>(sites);

            if (draws_available) {
                std::vector<double> values = (*regional_quantile_draws_)[up];
                r.mean_curve[up] = corehydro::numerics::data::mean(values);
                std::sort(values.begin(), values.end(), corehydro::numerics::nan_safe_less);
                // Deviation 3: C# packs probs[p] into column 0; the 2-col DTO stores {lower, upper}.
                r.confidence_intervals[up][0] =
                    corehydro::numerics::data::percentile(values, alpha / 2.0, true);
                r.confidence_intervals[up][1] =
                    corehydro::numerics::data::percentile(values, 1.0 - alpha / 2.0, true);
            } else {
                double sum_mean = 0.0;
                for (int j = 0; j < sites; ++j) {
                    sum_mean += site_results[static_cast<std::size_t>(j)].quantile_mean[up];
                }
                r.mean_curve[up] = sum_mean / static_cast<double>(sites);
                r.confidence_intervals[up][0] = std::numeric_limits<double>::quiet_NaN();
                r.confidence_intervals[up][1] = std::numeric_limits<double>::quiet_NaN();
            }
        }

        InformationCriteria ic =
            compute_information_criteria(*spatial_gev_, bayesian_analysis_.results()->map.values);
        r.aic = ic.aic;
        r.bic = ic.bic;
        r.dic = bayesian_analysis_.dic();

        analysis_results_ = std::move(r);
    }

    // C# `internal ApplyUncertaintyMethodAsync`, synchronous. Applies the selected uncertainty
    // method to the freshly built posterior results and records it on the analysis and every site.
    // Throws on failure (no silent fallback to BayesianPosterior).
    void apply_uncertainty_method() {
        switch (uncertainty_method_) {
            case SpatialGEVUncertaintyMethod::BayesianPosterior:
                break;
            case SpatialGEVUncertaintyMethod::BayesianInflated:
                inflate_posterior_covariance();
                inflate_regional_intervals();
                break;
            case SpatialGEVUncertaintyMethod::GodambeSandwich:
                create_godambe_site_results();
                create_uncertainty_analysis_results();
                break;
            case SpatialGEVUncertaintyMethod::SpatialBootstrap:
                run_spatial_bootstrap(bootstrap_replicates_, bootstrap_block_size_);
                break;
            default:
                throw std::runtime_error("Unsupported uncertainty method.");
        }

        applied_uncertainty_method_ = uncertainty_method_;
        if (site_results_) {
            for (SpatialGEVSiteResults& site : *site_results_) {
                site.uncertainty_method = uncertainty_method_;
            }
        }
    }

    // C# `internal static FactorGodambeCovariance`: lower-triangular Cholesky factor L of the
    // Godambe sandwich covariance. Throws std::runtime_error when not positive definite.
    static Matrix factor_godambe_covariance(const Grid& covariance) {
        try {
            return CholeskyDecomposition(Matrix(covariance)).l();
        } catch (const std::exception& ex) {
            throw std::runtime_error(
                std::string("The Godambe sandwich covariance is not positive definite; Gaussian "
                            "parameter draws are unavailable. Cause: ") +
                ex.what());
        }
    }

    // C# `internal static ComputeInformationCriteria`: AIC/BIC from observation data_log_likelihood
    // at `parameters`, counting one nonempty row/year block per BIC observation (BIC is NaN if no
    // row has any finite observation).
    static InformationCriteria compute_information_criteria(
        const SpatialGEV& model, const std::vector<double>& parameters) {
        std::vector<double> params_copy = parameters;
        double log_likelihood = model.data_log_likelihood(params_copy);
        int observation_blocks = 0;
        for (int obs = 0; obs < model.observations(); ++obs) {
            for (int site = 0; site < model.sites(); ++site) {
                if (!std::isnan(model.at_site_data()[static_cast<std::size_t>(obs)]
                                                    [static_cast<std::size_t>(site)])) {
                    ++observation_blocks;
                    break;
                }
            }
        }

        double aic = GoodnessOfFit::aic(model.number_of_parameters(), log_likelihood);
        double bic = observation_blocks > 0
                         ? GoodnessOfFit::bic(observation_blocks, model.number_of_parameters(),
                                              log_likelihood)
                         : std::numeric_limits<double>::quiet_NaN();
        return {aic, bic, observation_blocks};
    }

    // C# `UpdatePointEstimateResultsAsync`, synchronous. Republishes the selected point estimator
    // to the model, rebuilds the per-site QuantileMode curves + the regional mode curve.
    void update_point_estimate_results() {
        if (!bayesian_analysis_.is_estimated() || !bayesian_analysis_.results() || !site_results_) {
            return;
        }

        const auto& results = *bayesian_analysis_.results();
        std::vector<double> parameters =
            bayesian_analysis_.point_estimator() == PointEstimateType::PosteriorMean
                ? results.posterior_mean.values
                : results.map.values;
        spatial_gev_->set_parameter_values(parameters);

        const std::vector<double>& probs = probability_ordinates_.values();
        int n = static_cast<int>(probs.size());
        int sites = spatial_gev_->sites();
        std::vector<SpatialGEVSiteResults>& site_results = *site_results_;

        for (int j = 0; j < sites; ++j) {
            SpatialGEVSiteResults& sr = site_results[static_cast<std::size_t>(j)];
            for (int p = 0; p < n; ++p) {
                sr.quantile_mode[static_cast<std::size_t>(p)] =
                    spatial_gev_->inverse_cdf(1.0 - probs[static_cast<std::size_t>(p)], j);
            }
        }

        if (analysis_results_ && !analysis_results_->mode_curve.empty()) {
            for (int p = 0; p < n; ++p) {
                double sum = 0.0;
                for (int j = 0; j < sites; ++j) {
                    sum += site_results[static_cast<std::size_t>(j)]
                               .quantile_mode[static_cast<std::size_t>(p)];
                }
                analysis_results_->mode_curve[static_cast<std::size_t>(p)] =
                    sum / static_cast<double>(sites);
            }
        }
    }

    // C# `GetSiteQuantiles`: the mean/lower/upper credible band over one site at the given
    // exceedance probabilities.
    SiteQuantiles get_site_quantiles(int site_index,
                                     const std::vector<double>& exceedance_probabilities) const {
        if (!is_estimated() || !bayesian_analysis_.results()) {
            throw std::runtime_error("Analysis must be run before computing quantiles.");
        }
        if (site_index < 0 || site_index >= spatial_gev_->sites()) {
            throw std::out_of_range("siteIndex");
        }

        const auto& output = bayesian_analysis_.results()->output;
        int realz = std::min(bayesian_analysis_.output_length(), static_cast<int>(output.size()));
        double alpha = 1.0 - bayesian_analysis_.credible_interval_width();
        int n_probs = static_cast<int>(exceedance_probabilities.size());

        std::vector<std::vector<double>> quantiles(
            static_cast<std::size_t>(n_probs),
            std::vector<double>(static_cast<std::size_t>(realz)));
        for (int idx = 0; idx < realz; ++idx) {
            SpatialGEV temp = spatial_gev_->clone();
            temp.set_parameter_values(output[static_cast<std::size_t>(idx)].values);
            for (int p = 0; p < n_probs; ++p) {
                quantiles[static_cast<std::size_t>(p)][static_cast<std::size_t>(idx)] =
                    temp.inverse_cdf(1.0 - exceedance_probabilities[static_cast<std::size_t>(p)],
                                     site_index);
            }
        }

        SiteQuantiles out;
        out.mean.assign(static_cast<std::size_t>(n_probs), 0.0);
        out.lower.assign(static_cast<std::size_t>(n_probs), 0.0);
        out.upper.assign(static_cast<std::size_t>(n_probs), 0.0);
        for (int p = 0; p < n_probs; ++p) {
            Band q = band(quantiles[static_cast<std::size_t>(p)], alpha);
            out.mean[static_cast<std::size_t>(p)] = q.mean;
            out.lower[static_cast<std::size_t>(p)] = q.lower;
            out.upper[static_cast<std::size_t>(p)] = q.upper;
        }
        return out;
    }

    // C# `PredictAtUngaugedLocation`: posterior prediction of GEV params + quantile bands at an
    // ungauged coordinate using conditional GP kriging (`get_kriging_prediction`) plus an optional
    // seeded conditional GP residual (`sample_conditional_residual_`). Validates covariate vector
    // dimensions for every covariate trend.
    SpatialGEVSiteResults predict_at_ungauged_location(
        const std::vector<double>& coordinates, const std::vector<double>& covariates,
        const std::vector<double>& exceedance_probabilities) const {
        if (!is_estimated() || !bayesian_analysis_.results()) {
            throw std::runtime_error(
                "Analysis must be run before predicting at ungauged locations.");
        }
        if (coordinates.size() != 2) {
            throw std::invalid_argument("Coordinates must be a 2-element array [X, Y].");
        }

        return predict_from_posterior(*spatial_gev_, *bayesian_analysis_.results(),
                                      bayesian_analysis_.output_length(),
                                      1.0 - bayesian_analysis_.credible_interval_width(),
                                      coordinates, covariates, covariates, covariates,
                                      exceedance_probabilities, sample_conditional_residual_,
                                      bayesian_analysis_.prng_seed());
    }

    // C# `RunCrossValidationAsync`, synchronous. Leave-one-site-out cross-validation via
    // `SpatialGEV::create_reduced_model(j)` and an isolated fold `BayesianAnalysis` per site;
    // parent model and posterior are never mutated. Failed folds store NaN and are excluded from
    // aggregate metrics; throws if no fold succeeds.
    void run_cross_validation() {
        if (!validate().is_valid) {
            throw std::runtime_error("Model validation failed.");
        }

        const int sites = spatial_gev_->sites();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        SpatialGEVCrossValidationResults results;
        results.site_prediction_errors.assign(static_cast<std::size_t>(sites), nan);
        results.site_rmse.assign(static_cast<std::size_t>(sites), nan);
        results.site_bias.assign(static_cast<std::size_t>(sites), nan);
        results.site_crps.assign(static_cast<std::size_t>(sites), 0.0);
        results.fold_status.assign(static_cast<std::size_t>(sites),
                                   SpatialGEVCrossValidationFoldStatus::Succeeded);
        results.fold_messages.assign(static_cast<std::size_t>(sites), std::string{});
        results.total_folds = sites;
        cross_validation_results_.reset();

        const std::vector<double> probs = {0.5, 0.2, 0.1, 0.04, 0.02, 0.01};  // T=2,5,10,25,50,100
        std::vector<double> successful_errors;
        std::vector<double> successful_bias;

        for (int j = 0; j < sites; ++j) {
            std::size_t uj = static_cast<std::size_t>(j);
            std::vector<double> site_data;
            for (int i = 0; i < spatial_gev_->observations(); ++i) {
                double v = spatial_gev_->at_site_data()[static_cast<std::size_t>(i)][uj];
                if (!std::isnan(v)) site_data.push_back(v);
            }
            if (site_data.empty()) {
                results.fold_status[uj] = SpatialGEVCrossValidationFoldStatus::NoObservations;
                results.fold_messages[uj] = "The held-out site has no finite observation.";
                continue;
            }

            std::optional<SpatialGEV> fold;
            std::unique_ptr<corehydro::estimation::BayesianAnalysis> fold_bayes;
            try {
                fold.emplace(spatial_gev_->create_reduced_model(j));
                corehydro::models::ValidationResult fold_valid = fold->validate();
                if (!fold_valid.is_valid) {
                    std::string joined;
                    for (std::size_t m = 0; m < fold_valid.validation_messages.size(); ++m) {
                        if (m != 0) joined += " ";
                        joined += fold_valid.validation_messages[m];
                    }
                    results.fold_status[uj] = SpatialGEVCrossValidationFoldStatus::FitFailed;
                    results.fold_messages[uj] =
                        "The reduced training model is not valid: " + joined;
                    continue;
                }
                fold_bayes = create_fold_analysis(*fold);
                fold_bayes->estimate();
            } catch (const std::exception& ex) {
                results.fold_status[uj] = SpatialGEVCrossValidationFoldStatus::FitFailed;
                results.fold_messages[uj] =
                    std::string("The reduced training model could not be fitted: ") + ex.what();
                continue;
            }

            if (!fold_bayes->is_estimated() || !fold_bayes->results().has_value()) {
                results.fold_status[uj] = SpatialGEVCrossValidationFoldStatus::FitFailed;
                results.fold_messages[uj] = "The fold sampler did not produce an estimate.";
                continue;
            }

            try {
                std::vector<double> coords = {spatial_gev_->coordinates()[uj][0],
                                              spatial_gev_->coordinates()[uj][1]};
                SpatialGEVSiteResults prediction = predict_from_posterior(
                    *fold, *fold_bayes->results(), fold_bayes->output_length(),
                    1.0 - fold_bayes->credible_interval_width(), coords,
                    covariate_row(spatial_gev_->location(), j),
                    covariate_row(spatial_gev_->scale(), j),
                    covariate_row(spatial_gev_->shape(), j), probs, sample_conditional_residual_,
                    fold_bayes->prng_seed());

                GeneralizedExtremeValue gev;
                gev.estimate(
                    site_data,
                    corehydro::numerics::distributions::EstimationMethod::MaximumLikelihood);
                double obs_q100 = gev.inverse_cdf(0.99);
                double pred_q100 = prediction.quantile_mean[5];  // T=100

                double sum_sq_err = 0.0;
                for (std::size_t p = 0; p < probs.size(); ++p) {
                    double obs_q = gev.inverse_cdf(1.0 - probs[p]);
                    double pred_q = prediction.quantile_mean[p];
                    sum_sq_err += (pred_q - obs_q) * (pred_q - obs_q);
                }

                double error = pred_q100 - obs_q100;
                double bias = (pred_q100 - obs_q100) / obs_q100;
                double rmse = std::sqrt(sum_sq_err / static_cast<double>(probs.size()));
                if (!std::isfinite(error) || !std::isfinite(bias) || !std::isfinite(rmse)) {
                    results.fold_status[uj] = SpatialGEVCrossValidationFoldStatus::PredictionFailed;
                    results.fold_messages[uj] =
                        "The held-out prediction or its at-site comparison is not finite.";
                    continue;
                }

                results.site_prediction_errors[uj] = error;
                results.site_bias[uj] = bias;
                results.site_rmse[uj] = rmse;
                results.fold_status[uj] = SpatialGEVCrossValidationFoldStatus::Succeeded;
                successful_errors.push_back(error);
                successful_bias.push_back(bias);
            } catch (const std::exception& ex) {
                results.fold_status[uj] = SpatialGEVCrossValidationFoldStatus::PredictionFailed;
                results.fold_messages[uj] =
                    std::string("The held-out prediction failed: ") + ex.what();
            }
        }

        complete_cross_validation(std::move(results), successful_errors, successful_bias, sites);
    }

    // C# `internal CompleteCrossValidation`: finalizes fold accounting, computes aggregate metrics
    // over successful folds only, and publishes CrossValidationResults. Throws if no fold succeeded.
    void complete_cross_validation(SpatialGEVCrossValidationResults results,
                                   const std::vector<double>& successful_errors,
                                   const std::vector<double>& successful_bias, int sites) {
        results.successful_folds = static_cast<int>(successful_errors.size());
        if (results.successful_folds == 0) {
            std::string reasons;
            for (int j = 0; j < sites; ++j) {
                if (j != 0) reasons += " ";
                std::size_t uj = static_cast<std::size_t>(j);
                reasons += "site " + std::to_string(j + 1) + ": " +
                           fold_status_name(results.fold_status[uj]) + " - " +
                           results.fold_messages[uj];
            }
            throw std::runtime_error(
                "Leave-one-site-out cross-validation produced no successful fold. " + reasons);
        }

        std::vector<double> abs_err(successful_errors.size());
        std::vector<double> sq_err(successful_errors.size());
        for (std::size_t i = 0; i < successful_errors.size(); ++i) {
            abs_err[i] = std::fabs(successful_errors[i]);
            sq_err[i] = successful_errors[i] * successful_errors[i];
        }
        results.mean_absolute_error = corehydro::numerics::data::mean(abs_err);
        results.root_mean_square_error = std::sqrt(corehydro::numerics::data::mean(sq_err));
        results.mean_bias = corehydro::numerics::data::mean(successful_bias);

        cross_validation_results_ = std::move(results);
    }

    // C# `GetRegionalGrowthCurve`: index-flood growth factors (quantile / median), averaged across
    // sites.
    RegionalGrowthCurve get_regional_growth_curve(
        const std::vector<double>& exceedance_probabilities) const {
        if (!is_estimated() || !site_results_) {
            throw std::runtime_error("Analysis must be run before computing growth curves.");
        }

        int n_probs = static_cast<int>(exceedance_probabilities.size());
        int sites = spatial_gev_->sites();
        std::vector<double> growth_mean(static_cast<std::size_t>(n_probs), 0.0);
        std::vector<double> growth_lower(static_cast<std::size_t>(n_probs), 0.0);
        std::vector<double> growth_upper(static_cast<std::size_t>(n_probs), 0.0);
        const std::vector<SpatialGEVSiteResults>& site_results = *site_results_;

        for (int j = 0; j < sites; ++j) {
            const SpatialGEVSiteResults& sr = site_results[static_cast<std::size_t>(j)];
            int median_idx = -1;
            for (std::size_t k = 0; k < sr.probabilities.size(); ++k) {
                if (sr.probabilities[k] == 0.5) {
                    median_idx = static_cast<int>(k);
                    break;
                }
            }
            double index_flood;
            if (median_idx >= 0 && median_idx < static_cast<int>(sr.quantile_mean.size())) {
                index_flood = sr.quantile_mean[static_cast<std::size_t>(median_idx)];
            } else {
                index_flood = !sr.quantile_mean.empty() ? sr.quantile_mean[0] : 1.0;
            }
            if (index_flood <= 0.0) {
                index_flood = !sr.quantile_mean.empty() ? sr.quantile_mean[0] : 1.0;
            }

            for (int p = 0; p < n_probs; ++p) {
                SiteQuantiles q = get_site_quantiles(
                    j, {exceedance_probabilities[static_cast<std::size_t>(p)]});
                growth_mean[static_cast<std::size_t>(p)] += q.mean[0] / index_flood;
                growth_lower[static_cast<std::size_t>(p)] += q.lower[0] / index_flood;
                growth_upper[static_cast<std::size_t>(p)] += q.upper[0] / index_flood;
            }
        }

        for (int p = 0; p < n_probs; ++p) {
            growth_mean[static_cast<std::size_t>(p)] /= static_cast<double>(sites);
            growth_lower[static_cast<std::size_t>(p)] /= static_cast<double>(sites);
            growth_upper[static_cast<std::size_t>(p)] /= static_cast<double>(sites);
        }

        return {exceedance_probabilities, growth_mean, growth_lower, growth_upper};
    }

    // C# `ComputeGodambeCovariance(double[]? parameters = null)`: overload using the current MAP.
    // Throws std::runtime_error when no MAP estimate is available.
    std::optional<Grid> compute_godambe_covariance() {
        if (!bayesian_analysis_.results()) {
            throw std::runtime_error(
                "Analysis must be run before computing Godambe covariance.");
        }
        return compute_godambe_covariance(bayesian_analysis_.results()->map.values);
    }

    // C# `ComputeGodambeCovariance(double[] parameters)`: computes H^-1 J H^-1 from
    // `data_log_likelihood` and `pointwise_data_log_likelihood`. Strict failure contract: returns
    // std::nullopt, clears godambe_covariance_, and records CovarianceComputationStatus::Failed +
    // diagnostic on any non-finite evaluation, singular H, or non-positive diagonal variance.
    std::optional<Grid> compute_godambe_covariance(const std::vector<double>& parameters) {
        if (static_cast<int>(parameters.size()) != spatial_gev_->number_of_parameters()) {
            throw std::invalid_argument(
                "Expected " + std::to_string(spatial_gev_->number_of_parameters()) +
                " parameter values but got " + std::to_string(parameters.size()) + ".");
        }

        const int n_params = static_cast<int>(parameters.size());
        const double eps = 1e-5;

        // Sensitivity matrix H: central-difference Hessian of observation data_log_likelihood.
        Grid h(static_cast<std::size_t>(n_params),
               std::vector<double>(static_cast<std::size_t>(n_params), 0.0));
        std::vector<double> p0 = parameters;
        double f0 = spatial_gev_->data_log_likelihood(p0);
        if (!std::isfinite(f0)) {
            return fail_godambe_covariance(
                "The observation log likelihood is not finite at the evaluation point.");
        }

        for (int i = 0; i < n_params; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            for (int j = i; j < n_params; ++j) {
                std::size_t uj = static_cast<std::size_t>(j);
                double hi = std::fabs(parameters[ui]) * eps + eps;
                double hj = std::fabs(parameters[uj]) * eps + eps;
                if (i == j) {
                    std::vector<double> p_plus = parameters;
                    std::vector<double> p_minus = parameters;
                    p_plus[ui] += hi;
                    p_minus[ui] -= hi;
                    double f_plus = spatial_gev_->data_log_likelihood(p_plus);
                    double f_minus = spatial_gev_->data_log_likelihood(p_minus);
                    h[ui][ui] = (f_plus - 2.0 * f0 + f_minus) / (hi * hi);
                } else {
                    std::vector<double> p_pp = parameters;
                    std::vector<double> p_mm = parameters;
                    std::vector<double> p_pm = parameters;
                    std::vector<double> p_mp = parameters;
                    p_pp[ui] += hi;
                    p_pp[uj] += hj;
                    p_mm[ui] -= hi;
                    p_mm[uj] -= hj;
                    p_pm[ui] += hi;
                    p_pm[uj] -= hj;
                    p_mp[ui] -= hi;
                    p_mp[uj] += hj;
                    double f_pp = spatial_gev_->data_log_likelihood(p_pp);
                    double f_mm = spatial_gev_->data_log_likelihood(p_mm);
                    double f_pm = spatial_gev_->data_log_likelihood(p_pm);
                    double f_mp = spatial_gev_->data_log_likelihood(p_mp);
                    double val = (f_pp - f_pm - f_mp + f_mm) / (4.0 * hi * hj);
                    h[ui][uj] = val;
                    h[uj][ui] = val;
                }

                if (!std::isfinite(h[ui][uj])) {
                    return fail_godambe_covariance("The Hessian entry (" + std::to_string(i + 1) +
                                                   ", " + std::to_string(j + 1) +
                                                   ") of the observation log likelihood is not "
                                                   "finite.");
                }
            }
        }

        // Variability matrix J: sum of outer products of row/year score vectors (2 * n_params
        // pointwise_data_log_likelihood evaluations).
        const int observation_count = spatial_gev_->observations();
        Grid scores(static_cast<std::size_t>(observation_count),
                    std::vector<double>(static_cast<std::size_t>(n_params), 0.0));
        for (int k = 0; k < n_params; ++k) {
            std::size_t uk = static_cast<std::size_t>(k);
            std::vector<double> p_plus = parameters;
            std::vector<double> p_minus = parameters;
            double hh = std::fabs(parameters[uk]) * eps + eps;
            p_plus[uk] += hh;
            p_minus[uk] -= hh;

            std::vector<double> ll_plus = spatial_gev_->pointwise_data_log_likelihood(p_plus);
            std::vector<double> ll_minus = spatial_gev_->pointwise_data_log_likelihood(p_minus);

            for (int obs = 0; obs < observation_count; ++obs) {
                std::size_t uo = static_cast<std::size_t>(obs);
                double s = (ll_plus[uo] - ll_minus[uo]) / (2.0 * hh);
                scores[uo][uk] = s;
                if (!std::isfinite(s)) {
                    return fail_godambe_covariance("The score of row " + std::to_string(obs + 1) +
                                                   " with respect to parameter " +
                                                   std::to_string(k + 1) + " is not finite.");
                }
            }
        }

        Grid jmat(static_cast<std::size_t>(n_params),
                  std::vector<double>(static_cast<std::size_t>(n_params), 0.0));
        for (int obs = 0; obs < observation_count; ++obs) {
            std::size_t uo = static_cast<std::size_t>(obs);
            for (int i = 0; i < n_params; ++i) {
                std::size_t ui = static_cast<std::size_t>(i);
                for (int j = 0; j < n_params; ++j) {
                    std::size_t uj = static_cast<std::size_t>(j);
                    jmat[ui][uj] += scores[uo][ui] * scores[uo][uj];
                }
            }
        }

        // Invert H; a singular sensitivity matrix leaves the sandwich undefined.
        std::optional<Grid> h_inv = invert_matrix(h);
        if (!h_inv) {
            return fail_godambe_covariance(
                "The sensitivity matrix (Hessian of the observation log likelihood) is singular; "
                "the sandwich covariance is undefined.");
        }

        Grid covariance = multiply_matrices(multiply_matrices(*h_inv, jmat), *h_inv);
        for (int i = 0; i < n_params; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            for (int j = 0; j < n_params; ++j) {
                if (!std::isfinite(covariance[ui][static_cast<std::size_t>(j)])) {
                    return fail_godambe_covariance(
                        "The sandwich covariance entry (" + std::to_string(i + 1) + ", " +
                        std::to_string(j + 1) + ") is not finite.");
                }
            }
            if (covariance[ui][ui] <= 0.0) {
                return fail_godambe_covariance(
                    "The sandwich covariance has a non-positive variance for parameter " +
                    std::to_string(i + 1) + ".");
            }
        }

        godambe_covariance_ = std::move(covariance);
        godambe_covariance_status_ = CovarianceComputationStatus::Available;
        godambe_covariance_diagnostic_.reset();
        return godambe_covariance_;
    }

    // C# `InflatePosteriorCovariance`: compute the variance inflation factor and widen each site's
    // credible intervals by sqrt(VIF). Returns the factor.
    double inflate_posterior_covariance() {
        variance_inflation_factor_ = spatial_gev_->compute_variance_inflation_factor();
        if (!site_results_ || !is_estimated()) return variance_inflation_factor_;

        double sqrt_vif = std::sqrt(variance_inflation_factor_);
        for (SpatialGEVSiteResults& site : *site_results_) {
            double loc_mid = site.location_mean;
            double loc_half = (site.location_upper - site.location_lower) / 2.0;
            site.location_lower = loc_mid - loc_half * sqrt_vif;
            site.location_upper = loc_mid + loc_half * sqrt_vif;

            double scl_mid = site.scale_mean;
            double scl_half = (site.scale_upper - site.scale_lower) / 2.0;
            site.scale_lower = std::max(scl_mid - scl_half * sqrt_vif, 0.0);
            site.scale_upper = scl_mid + scl_half * sqrt_vif;

            double shp_mid = site.shape_mean;
            double shp_half = (site.shape_upper - site.shape_lower) / 2.0;
            site.shape_lower = shp_mid - shp_half * sqrt_vif;
            site.shape_upper = shp_mid + shp_half * sqrt_vif;

            for (std::size_t p = 0; p < site.quantile_mean.size(); ++p) {
                double q_mid = site.quantile_mean[p];
                double q_half = (site.quantile_upper[p] - site.quantile_lower[p]) / 2.0;
                site.quantile_lower[p] = q_mid - q_half * sqrt_vif;
                site.quantile_upper[p] = q_mid + q_half * sqrt_vif;
            }
        }
        return variance_inflation_factor_;
    }

    // C# `RunSpatialBootstrapAsync`, synchronous. Temporal block bootstrap: resamples contiguous
    // wrapping row blocks across all sites via `SpatialGEV::create_resampled_model(rows)`, refits
    // each replicate by warm-started `MaximumAPosteriori(..., DifferentialEvolution, full_map)`
    // with `compute_hessian = false`, records `bootstrap_results_`, enforces >= 50% success, and
    // replaces both site and regional interval bounds.
    void run_spatial_bootstrap(int n_bootstrap = 200, int block_size = 0) {
        if (!is_estimated() || !bayesian_analysis_.results() || !site_results_) {
            throw std::runtime_error("Analysis must be run before bootstrap.");
        }
        if (n_bootstrap <= 0) {
            throw std::out_of_range("At least one bootstrap replicate is required.");
        }

        const int observations = spatial_gev_->observations();
        if (block_size <= 0) {
            block_size = std::max(
                1, static_cast<int>(
                       std::ceil(std::pow(static_cast<double>(observations), 1.0 / 3.0))));
        }
        block_size = std::min(block_size, observations);

        const int seed = bayesian_analysis_.prng_seed();
        corehydro::numerics::sampling::MersenneTwister prng(static_cast<std::uint32_t>(seed));
        const std::vector<double>& probs = probability_ordinates_.values();
        const int n_probs = static_cast<int>(probs.size());
        const int n_sites = spatial_gev_->sites();
        const std::vector<double>& full_map = bayesian_analysis_.results()->map.values;
        std::vector<SpatialGEVSiteResults>& site_results = *site_results_;

        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::vector<std::vector<std::vector<double>>> boot_quantiles(
            static_cast<std::size_t>(n_sites),
            std::vector<std::vector<double>>(
                static_cast<std::size_t>(n_probs),
                std::vector<double>(static_cast<std::size_t>(n_bootstrap), nan)));
        Grid boot_location(static_cast<std::size_t>(n_sites),
                           std::vector<double>(static_cast<std::size_t>(n_bootstrap), nan));
        Grid boot_scale(static_cast<std::size_t>(n_sites),
                        std::vector<double>(static_cast<std::size_t>(n_bootstrap), nan));
        Grid boot_shape(static_cast<std::size_t>(n_sites),
                        std::vector<double>(static_cast<std::size_t>(n_bootstrap), nan));
        Grid boot_regional(static_cast<std::size_t>(n_probs),
                           std::vector<double>(static_cast<std::size_t>(n_bootstrap), nan));
        int successful = 0;

        for (int b = 0; b < n_bootstrap; ++b) {
            std::size_t ub = static_cast<std::size_t>(b);
            std::vector<int> rows = build_block_bootstrap_rows(observations, block_size, prng);
            bool usable = false;
            try {
                SpatialGEV replicate = spatial_gev_->create_resampled_model(rows);
                replicate.set_parameter_values(full_map);
                MaximumAPosteriori map(replicate, OptimizationMethod::DifferentialEvolution,
                                       full_map);
                map.set_compute_hessian(false);
                if (map.estimate() && map.is_estimated()) {
                    replicate.set_parameter_values(map.best_parameter_set().values);
                    usable = true;
                    for (int j = 0; j < n_sites && usable; ++j) {
                        std::size_t uj = static_cast<std::size_t>(j);
                        std::vector<double> gev_params = replicate.get_gev_parameters(j);
                        boot_location[uj][ub] = gev_params[0];
                        boot_scale[uj][ub] = gev_params[1];
                        boot_shape[uj][ub] = gev_params[2];
                        if (!std::isfinite(gev_params[0]) || !std::isfinite(gev_params[1]) ||
                            !std::isfinite(gev_params[2])) {
                            usable = false;
                        }
                        for (int p = 0; p < n_probs && usable; ++p) {
                            std::size_t up = static_cast<std::size_t>(p);
                            boot_quantiles[uj][up][ub] =
                                replicate.inverse_cdf(1.0 - probs[up], j);
                            if (!std::isfinite(boot_quantiles[uj][up][ub])) {
                                usable = false;
                            }
                        }
                    }
                }
            } catch (const std::exception&) {
                usable = false;
            }

            if (usable) {
                ++successful;
                for (int p = 0; p < n_probs; ++p) {
                    std::size_t up = static_cast<std::size_t>(p);
                    double sum = 0.0;
                    for (int j = 0; j < n_sites; ++j) {
                        sum += boot_quantiles[static_cast<std::size_t>(j)][up][ub];
                    }
                    boot_regional[up][ub] = sum / static_cast<double>(n_sites);
                }
            } else {
                for (int j = 0; j < n_sites; ++j) {
                    std::size_t uj = static_cast<std::size_t>(j);
                    boot_location[uj][ub] = nan;
                    boot_scale[uj][ub] = nan;
                    boot_shape[uj][ub] = nan;
                    for (int p = 0; p < n_probs; ++p) {
                        boot_quantiles[uj][static_cast<std::size_t>(p)][ub] = nan;
                    }
                }
                for (int p = 0; p < n_probs; ++p) {
                    boot_regional[static_cast<std::size_t>(p)][ub] = nan;
                }
            }
        }

        SpatialGEVBootstrapResults boot_res;
        boot_res.requested_replicates = n_bootstrap;
        boot_res.successful_replicates = successful;
        boot_res.block_size = block_size;
        boot_res.seed = seed;
        boot_res.minimum_success_fraction = kMinimumBootstrapSuccessFraction;
        boot_res.scheme =
            "Temporal block bootstrap: rows (years) resampled with replacement in contiguous "
            "blocks with wrap-around, all sites retained; maximum a posteriori refit per "
            "replicate warm-started at the full-model MAP";
        bootstrap_results_ = std::move(boot_res);

        int required = static_cast<int>(
            std::ceil(kMinimumBootstrapSuccessFraction * static_cast<double>(n_bootstrap)));
        if (successful < required) {
            throw std::runtime_error(
                "The spatial bootstrap produced " + std::to_string(successful) +
                " successful replicate(s) of " + std::to_string(n_bootstrap) + "; at least " +
                std::to_string(required) + " are required for percentile intervals.");
        }

        const double alpha = 1.0 - bayesian_analysis_.credible_interval_width();
        for (int j = 0; j < n_sites; ++j) {
            std::size_t uj = static_cast<std::size_t>(j);
            std::vector<double> valid_loc = finite_sorted(boot_location[uj]);
            std::vector<double> valid_scl = finite_sorted(boot_scale[uj]);
            std::vector<double> valid_shp = finite_sorted(boot_shape[uj]);
            SpatialGEVSiteResults& sr = site_results[uj];
            sr.location_lower = corehydro::numerics::data::percentile(valid_loc, alpha / 2.0, true);
            sr.location_upper =
                corehydro::numerics::data::percentile(valid_loc, 1.0 - alpha / 2.0, true);
            sr.scale_lower = corehydro::numerics::data::percentile(valid_scl, alpha / 2.0, true);
            sr.scale_upper =
                corehydro::numerics::data::percentile(valid_scl, 1.0 - alpha / 2.0, true);
            sr.shape_lower = corehydro::numerics::data::percentile(valid_shp, alpha / 2.0, true);
            sr.shape_upper =
                corehydro::numerics::data::percentile(valid_shp, 1.0 - alpha / 2.0, true);

            for (int p = 0; p < n_probs; ++p) {
                std::size_t up = static_cast<std::size_t>(p);
                std::vector<double> valid_q = finite_sorted(boot_quantiles[uj][up]);
                sr.quantile_lower[up] =
                    corehydro::numerics::data::percentile(valid_q, alpha / 2.0, true);
                sr.quantile_upper[up] =
                    corehydro::numerics::data::percentile(valid_q, 1.0 - alpha / 2.0, true);
            }
            sr.uncertainty_method = SpatialGEVUncertaintyMethod::SpatialBootstrap;
        }

        if (analysis_results_) {
            std::size_t limit = std::min(static_cast<std::size_t>(n_probs),
                                         analysis_results_->confidence_intervals.size());
            for (std::size_t p = 0; p < limit; ++p) {
                std::vector<double> valid_r = finite_sorted(boot_regional[p]);
                analysis_results_->confidence_intervals[p][0] =
                    corehydro::numerics::data::percentile(valid_r, alpha / 2.0, true);
                analysis_results_->confidence_intervals[p][1] =
                    corehydro::numerics::data::percentile(valid_r, 1.0 - alpha / 2.0, true);
            }
        }
    }

    // C# `internal static BuildBlockBootstrapRows`: draws contiguous wrapping row blocks of size
    // `block_size` until `observations` rows are collected.
    static std::vector<int> build_block_bootstrap_rows(
        int observations, int block_size, corehydro::numerics::sampling::MersenneTwister& prng) {
        std::vector<int> rows;
        rows.reserve(static_cast<std::size_t>(observations));
        while (static_cast<int>(rows.size()) < observations) {
            int start = prng.next(observations);
            for (int k = 0; k < block_size && static_cast<int>(rows.size()) < observations; ++k) {
                rows.push_back((start + k) % observations);
            }
        }
        return rows;
    }

    // C# `Validate`: model + Bayesian-analysis validations, plus the v2.0.1 rejection of
    // GodambeSandwich combined with any enabled spatial regression error family.
    corehydro::models::ValidationResult validate() const override {
        corehydro::models::ValidationResult result;

        corehydro::models::ValidationResult model_valid = spatial_gev_->validate();
        if (!model_valid.is_valid) {
            result.is_valid = false;
            result.validation_messages.insert(result.validation_messages.end(),
                                              model_valid.validation_messages.begin(),
                                              model_valid.validation_messages.end());
        }

        auto bayes_valid = bayesian_analysis_.validate();
        if (!bayes_valid.first) {
            result.is_valid = false;
            result.validation_messages.insert(result.validation_messages.end(),
                                              bayes_valid.second.begin(), bayes_valid.second.end());
        }

        bool has_spatial_regression_errors =
            (spatial_gev_->use_location_errors() && spatial_gev_->location_errors() != nullptr) ||
            (spatial_gev_->use_scale_errors() && spatial_gev_->scale_errors() != nullptr) ||
            (spatial_gev_->use_shape_errors() && spatial_gev_->shape_errors() != nullptr);
        if (uncertainty_method_ == SpatialGEVUncertaintyMethod::GodambeSandwich &&
            has_spatial_regression_errors) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: The Godambe sandwich uncertainty method cannot be used with spatial "
                "regression errors. Choose Bayesian posterior, Bayesian inflated, or spatial "
                "bootstrap uncertainty, or remove the spatial regression errors.");
        }

        return result;
    }

   private:
    static constexpr double kMinimumBootstrapSuccessFraction = 0.5;

    // A mean/lower/upper credible band computed from a sample (takes sample by value, sorted in
    // place).
    struct Band {
        double mean;
        double lower;
        double upper;
    };
    static Band band(std::vector<double> vals, double alpha) {
        if (vals.empty()) {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            return {nan, nan, nan};
        }
        std::sort(vals.begin(), vals.end(), corehydro::numerics::nan_safe_less);
        return {corehydro::numerics::data::mean(vals),
                corehydro::numerics::data::percentile(vals, alpha / 2.0, true),
                corehydro::numerics::data::percentile(vals, 1.0 - alpha / 2.0, true)};
    }

    static std::vector<double> finite_sorted(const std::vector<double>& values) {
        std::vector<double> result;
        result.reserve(values.size());
        for (double v : values) {
            if (!std::isnan(v)) result.push_back(v);
        }
        std::sort(result.begin(), result.end(), corehydro::numerics::nan_safe_less);
        return result;
    }

    static std::string fold_status_name(SpatialGEVCrossValidationFoldStatus status) {
        switch (status) {
            case SpatialGEVCrossValidationFoldStatus::Succeeded:
                return "Succeeded";
            case SpatialGEVCrossValidationFoldStatus::NoObservations:
                return "NoObservations";
            case SpatialGEVCrossValidationFoldStatus::FitFailed:
                return "FitFailed";
            case SpatialGEVCrossValidationFoldStatus::PredictionFailed:
                return "PredictionFailed";
        }
        return "Unknown";
    }

    static std::unique_ptr<SpatialGEV> require_non_null(std::unique_ptr<SpatialGEV> model) {
        if (model == nullptr) throw std::invalid_argument("spatialGEV");
        return model;
    }

    // C# `HandleOrdinatesChanged`, explicit-invalidation form (INPC dropped).
    void handle_ordinates_changed() {
        if (probability_ordinates_.validate().is_valid) {
            if (is_estimated()) {
                rebuild_posterior_results();
            }
        } else if (is_estimated()) {
            clear_uncertainty_analysis_results();
        }
    }

    // C# `CreateSiteResultsFromDrawsAsync`: builds per-site results and per-draw regional mean
    // quantiles from an arbitrary draw accessor.
    template <typename DrawFn>
    void create_site_results_from_draws(DrawFn&& draw_fn, int draw_count,
                                        const std::vector<double>& point_estimate,
                                        SpatialGEVUncertaintyMethod method) {
        const int n_sites = spatial_gev_->sites();
        const double alpha = 1.0 - bayesian_analysis_.credible_interval_width();
        const std::vector<double>& probs = probability_ordinates_.values();
        const int n_probs = static_cast<int>(probs.size());

        std::vector<SpatialGEVSiteResults> site_results(static_cast<std::size_t>(n_sites));
        Grid regional_draws(static_cast<std::size_t>(n_probs),
                            std::vector<double>(static_cast<std::size_t>(draw_count), 0.0));

        for (int j = 0; j < n_sites; ++j) {
            std::size_t uj = static_cast<std::size_t>(j);
            SpatialGEVSiteResults& sr = site_results[uj];
            sr.site_index = j;
            sr.coordinate = {spatial_gev_->coordinates()[uj][0],
                             spatial_gev_->coordinates()[uj][1]};
            sr.uncertainty_method = method;

            std::vector<double> xi_vals(static_cast<std::size_t>(draw_count));
            std::vector<double> alpha_vals(static_cast<std::size_t>(draw_count));
            std::vector<double> kappa_vals(static_cast<std::size_t>(draw_count));
            Grid quantiles(static_cast<std::size_t>(n_probs),
                           std::vector<double>(static_cast<std::size_t>(draw_count), 0.0));

            for (int idx = 0; idx < draw_count; ++idx) {
                std::size_t uidx = static_cast<std::size_t>(idx);
                SpatialGEV temp = spatial_gev_->clone();
                temp.set_parameter_values(draw_fn(idx));
                std::vector<double> gev_params = temp.get_gev_parameters(j);
                xi_vals[uidx] = gev_params[0];
                alpha_vals[uidx] = gev_params[1];
                kappa_vals[uidx] = gev_params[2];
                for (int p = 0; p < n_probs; ++p) {
                    std::size_t up = static_cast<std::size_t>(p);
                    quantiles[up][uidx] = temp.inverse_cdf(1.0 - probs[up], j);
                }
            }

            for (int p = 0; p < n_probs; ++p) {
                std::size_t up = static_cast<std::size_t>(p);
                for (int idx = 0; idx < draw_count; ++idx) {
                    std::size_t uidx = static_cast<std::size_t>(idx);
                    regional_draws[up][uidx] +=
                        quantiles[up][uidx] / static_cast<double>(n_sites);
                }
            }

            Band loc = band(xi_vals, alpha);
            sr.location_mean = loc.mean;
            sr.location_lower = loc.lower;
            sr.location_upper = loc.upper;
            Band scl = band(alpha_vals, alpha);
            sr.scale_mean = scl.mean;
            sr.scale_lower = scl.lower;
            sr.scale_upper = scl.upper;
            Band shp = band(kappa_vals, alpha);
            sr.shape_mean = shp.mean;
            sr.shape_lower = shp.lower;
            sr.shape_upper = shp.upper;

            sr.probabilities = probs;
            sr.quantile_mean.assign(static_cast<std::size_t>(n_probs), 0.0);
            sr.quantile_lower.assign(static_cast<std::size_t>(n_probs), 0.0);
            sr.quantile_upper.assign(static_cast<std::size_t>(n_probs), 0.0);
            sr.quantile_mode.assign(static_cast<std::size_t>(n_probs), 0.0);

            spatial_gev_->set_parameter_values(point_estimate);
            for (int p = 0; p < n_probs; ++p) {
                std::size_t up = static_cast<std::size_t>(p);
                Band q = band(quantiles[up], alpha);
                sr.quantile_mean[up] = q.mean;
                sr.quantile_lower[up] = q.lower;
                sr.quantile_upper[up] = q.upper;
                sr.quantile_mode[up] = spatial_gev_->inverse_cdf(1.0 - probs[up], j);
            }
        }

        regional_quantile_draws_ = std::move(regional_draws);
        site_results_ = std::move(site_results);
    }

    // C# `InflateRegionalIntervals`: widens regional credible bounds around the regional mean
    // curve by sqrt(VIF).
    void inflate_regional_intervals() {
        if (!analysis_results_) return;
        double sqrt_vif = std::sqrt(variance_inflation_factor_);
        std::size_t n = std::min(analysis_results_->mean_curve.size(),
                                 analysis_results_->confidence_intervals.size());
        for (std::size_t p = 0; p < n; ++p) {
            double mid = analysis_results_->mean_curve[p];
            double half_width = (analysis_results_->confidence_intervals[p][1] -
                                 analysis_results_->confidence_intervals[p][0]) /
                                2.0;
            analysis_results_->confidence_intervals[p][0] = mid - half_width * sqrt_vif;
            analysis_results_->confidence_intervals[p][1] = mid + half_width * sqrt_vif;
        }
    }

    // C# `CreateGodambeSiteResultsAsync`: Gaussian draws N(MAP, Sigma) clamped to model bounds,
    // propagated through create_site_results_from_draws.
    void create_godambe_site_results() {
        if (!bayesian_analysis_.results()) {
            throw std::runtime_error("Analysis must be run before computing Godambe intervals.");
        }
        const std::vector<double>& map = bayesian_analysis_.results()->map.values;
        std::optional<Grid> covariance = compute_godambe_covariance(map);
        if (!covariance) {
            throw std::runtime_error(
                "The Godambe sandwich covariance is unavailable: " +
                godambe_covariance_diagnostic_.value_or("unknown failure"));
        }
        Matrix lower = factor_godambe_covariance(*covariance);

        const int k = static_cast<int>(map.size());
        const int draw_count = bayesian_analysis_.output_length();
        corehydro::numerics::sampling::MersenneTwister prng(
            static_cast<std::uint32_t>(bayesian_analysis_.prng_seed()));
        Grid draws(static_cast<std::size_t>(draw_count),
                   std::vector<double>(static_cast<std::size_t>(k), 0.0));
        std::vector<double> z(static_cast<std::size_t>(k), 0.0);

        for (int d = 0; d < draw_count; ++d) {
            std::size_t ud = static_cast<std::size_t>(d);
            for (int i = 0; i < k; ++i) {
                z[static_cast<std::size_t>(i)] = Normal::standard_z(prng.next_double());
            }
            for (int i = 0; i < k; ++i) {
                std::size_t ui = static_cast<std::size_t>(i);
                double value = map[ui];
                for (int c = 0; c <= i; ++c) {
                    value += lower(i, c) * z[static_cast<std::size_t>(c)];
                }
                const auto& parameter = spatial_gev_->parameters()[ui];
                draws[ud][ui] = std::min(std::max(value, parameter.lower_bound()),
                                         parameter.upper_bound());
            }
        }

        create_site_results_from_draws(
            [&draws](int idx) -> const std::vector<double>& {
                return draws[static_cast<std::size_t>(idx)];
            },
            draw_count, map, SpatialGEVUncertaintyMethod::GodambeSandwich);
    }

    // C# `PredictFromPosterior`: posterior prediction at an arbitrary location using conditional
    // GP kriging for every enabled latent error family plus optional seeded conditional residual.
    static SpatialGEVSiteResults predict_from_posterior(
        const SpatialGEV& model, const corehydro::numerics::sampling::mcmc::MCMCResults& results,
        int output_length, double alpha, const std::vector<double>& coordinates,
        const std::vector<double>& location_covariates, const std::vector<double>& scale_covariates,
        const std::vector<double>& shape_covariates,
        const std::vector<double>& exceedance_probabilities, bool sample_conditional_residual,
        int seed) {
        validate_covariate_vector(model.location(), location_covariates, "location");
        validate_covariate_vector(model.scale(), scale_covariates, "scale");
        validate_covariate_vector(model.shape(), shape_covariates, "shape");

        const int realz = std::min(output_length, static_cast<int>(results.output.size()));
        const int n_probs = static_cast<int>(exceedance_probabilities.size());

        SpatialGEVSiteResults result;
        result.site_index = -1;
        result.coordinate = coordinates;

        std::vector<double> xi_vals(static_cast<std::size_t>(realz));
        std::vector<double> alpha_vals(static_cast<std::size_t>(realz));
        std::vector<double> kappa_vals(static_cast<std::size_t>(realz));
        Grid quantiles(static_cast<std::size_t>(n_probs),
                       std::vector<double>(static_cast<std::size_t>(realz), 0.0));

        std::vector<std::array<double, 3>> residual_scores(static_cast<std::size_t>(realz),
                                                           {0.0, 0.0, 0.0});
        if (sample_conditional_residual) {
            corehydro::numerics::sampling::MersenneTwister prng(static_cast<std::uint32_t>(seed));
            for (int idx = 0; idx < realz; ++idx) {
                for (int field = 0; field < 3; ++field) {
                    residual_scores[static_cast<std::size_t>(idx)]
                                   [static_cast<std::size_t>(field)] =
                                       Normal::standard_z(prng.next_double());
                }
            }
        }

        for (int idx = 0; idx < realz; ++idx) {
            std::size_t uidx = static_cast<std::size_t>(idx);
            SpatialGEV temp = model.clone();
            temp.set_parameter_values(results.output[uidx].values);

            double xi = temp.location().predict_with_covariates(location_covariates);
            double scl = temp.scale().predict_with_covariates(scale_covariates);
            double kappa = temp.shape().predict_with_covariates(shape_covariates);

            if (temp.use_log_link_for_location()) xi = std::exp(xi);
            if (temp.use_log_link_for_scale()) scl = std::exp(scl);

            if (temp.use_location_errors() && temp.location_errors() != nullptr) {
                double error = conditional_error(*temp.location_errors(), coordinates,
                                                 sample_conditional_residual,
                                                 residual_scores[uidx][0]);
                if (temp.use_log_link_for_location()) {
                    xi *= std::exp(error);
                } else {
                    xi += error;
                }
            }
            if (temp.use_scale_errors() && temp.scale_errors() != nullptr) {
                double error = conditional_error(*temp.scale_errors(), coordinates,
                                                 sample_conditional_residual,
                                                 residual_scores[uidx][1]);
                if (temp.use_log_link_for_scale()) {
                    scl *= std::exp(error);
                } else {
                    scl = std::max(scl + error, corehydro::numerics::kDoubleMachineEpsilon);
                }
            }
            if (temp.use_shape_errors() && temp.shape_errors() != nullptr) {
                kappa += conditional_error(*temp.shape_errors(), coordinates,
                                           sample_conditional_residual, residual_scores[uidx][2]);
            }

            xi_vals[uidx] = xi;
            alpha_vals[uidx] = scl;
            kappa_vals[uidx] = kappa;

            GeneralizedExtremeValue gev(xi, scl, kappa);
            for (int p = 0; p < n_probs; ++p) {
                std::size_t up = static_cast<std::size_t>(p);
                quantiles[up][uidx] = gev.inverse_cdf(1.0 - exceedance_probabilities[up]);
            }
        }

        Band loc = band(xi_vals, alpha);
        result.location_mean = loc.mean;
        result.location_lower = loc.lower;
        result.location_upper = loc.upper;
        Band scl_b = band(alpha_vals, alpha);
        result.scale_mean = scl_b.mean;
        result.scale_lower = scl_b.lower;
        result.scale_upper = scl_b.upper;
        Band shp = band(kappa_vals, alpha);
        result.shape_mean = shp.mean;
        result.shape_lower = shp.lower;
        result.shape_upper = shp.upper;

        result.probabilities = exceedance_probabilities;
        result.quantile_mean.assign(static_cast<std::size_t>(n_probs), 0.0);
        result.quantile_lower.assign(static_cast<std::size_t>(n_probs), 0.0);
        result.quantile_upper.assign(static_cast<std::size_t>(n_probs), 0.0);
        result.quantile_mode.assign(static_cast<std::size_t>(n_probs), 0.0);
        for (int p = 0; p < n_probs; ++p) {
            std::size_t up = static_cast<std::size_t>(p);
            std::vector<double>& q_vals = quantiles[up];
            Band q = band(q_vals, alpha);
            result.quantile_mean[up] = q.mean;
            result.quantile_lower[up] = q.lower;
            result.quantile_upper[up] = q.upper;
            result.quantile_mode[up] = corehydro::numerics::data::percentile(q_vals, 0.5);
        }

        return result;
    }

    // C# `ConditionalError`: simple-kriging conditional mean plus optional residual draw.
    static double conditional_error(SpatialRegressionErrors& errors,
                                    const std::vector<double>& coordinates,
                                    bool sample_conditional_residual, double standard_score) {
        auto [mean, variance] = errors.get_kriging_prediction(coordinates);
        return sample_conditional_residual ? mean + std::sqrt(std::max(variance, 0.0)) * standard_score
                                           : mean;
    }

    // C# `ValidateCovariateVector`.
    static void validate_covariate_vector(const GeneralLinearFunction& trend,
                                          const std::vector<double>& covariates,
                                          const std::string& name) {
        if (trend.number_of_covariates() == 0) return;
        if (covariates.empty()) {
            throw std::invalid_argument("The " + name + " trend has " +
                                        std::to_string(trend.number_of_covariates()) +
                                        " covariate(s); covariate values at the prediction "
                                        "location are required.");
        }
        if (static_cast<int>(covariates.size()) != trend.number_of_covariates()) {
            throw std::invalid_argument(
                "The " + name + " trend expects " + std::to_string(trend.number_of_covariates()) +
                " covariate(s) but received " + std::to_string(covariates.size()) + ".");
        }
    }

    // C# `CovariateRow`.
    static std::vector<double> covariate_row(const GeneralLinearFunction& trend, int site) {
        const auto& cov = trend.covariates();
        if (!cov.has_value() || cov->number_of_columns() == 0) return {};
        std::vector<double> row(static_cast<std::size_t>(cov->number_of_columns()), 0.0);
        for (int k = 0; k < cov->number_of_columns(); ++k) {
            row[static_cast<std::size_t>(k)] = (*cov)(site, k);
        }
        return row;
    }

    // C# `CreateFoldAnalysis`: builds an isolated BayesianAnalysis for a CV fold copying this
    // analysis's sampler policy and explicit knobs.
    std::unique_ptr<corehydro::estimation::BayesianAnalysis> create_fold_analysis(
        SpatialGEV& fold) const {
        auto fold_bayes = std::make_unique<corehydro::estimation::BayesianAnalysis>(fold);
        fold_bayes->set_use_simulation_defaults(bayesian_analysis_.use_simulation_defaults());
        fold_bayes->set_use_advanced_simulation_defaults(
            bayesian_analysis_.use_advanced_simulation_defaults());
        fold_bayes->set_type(bayesian_analysis_.type());
        fold_bayes->set_prng_seed(bayesian_analysis_.prng_seed());
        fold_bayes->set_credible_interval_width(bayesian_analysis_.credible_interval_width());
        fold_bayes->set_output_length(bayesian_analysis_.output_length());
        fold_bayes->set_point_estimator(bayesian_analysis_.point_estimator());

        if (!bayesian_analysis_.use_simulation_defaults()) {
            fold_bayes->set_number_of_chains(bayesian_analysis_.number_of_chains());
            fold_bayes->set_thinning_interval(bayesian_analysis_.thinning_interval());
            fold_bayes->set_warmup_iterations(bayesian_analysis_.warmup_iterations());
            fold_bayes->set_iterations(bayesian_analysis_.iterations());
            fold_bayes->set_initial_iterations(bayesian_analysis_.initial_iterations());
        }

        if (!bayesian_analysis_.use_advanced_simulation_defaults()) {
            fold_bayes->set_jump(bayesian_analysis_.jump());
            fold_bayes->set_jump_threshold(bayesian_analysis_.jump_threshold());
            fold_bayes->set_snooker_threshold(bayesian_analysis_.snooker_threshold());
            fold_bayes->set_noise(bayesian_analysis_.noise());
            fold_bayes->set_scale(bayesian_analysis_.scale());
            fold_bayes->set_beta(bayesian_analysis_.beta());
            fold_bayes->set_max_tree_depth(bayesian_analysis_.max_tree_depth());
        }

        return fold_bayes;
    }

    // C# `FailGodambeCovariance`: records failure state and returns std::nullopt.
    std::optional<Grid> fail_godambe_covariance(std::string diagnostic) {
        godambe_covariance_.reset();
        godambe_covariance_status_ = CovarianceComputationStatus::Failed;
        godambe_covariance_diagnostic_ = std::move(diagnostic);
        return std::nullopt;
    }

    // C# `InvertMatrix`: Gauss-Jordan with partial pivoting; std::nullopt if singular.
    static std::optional<Grid> invert_matrix(const Grid& a) {
        int n = static_cast<int>(a.size());
        Grid aug(static_cast<std::size_t>(n),
                 std::vector<double>(static_cast<std::size_t>(2 * n), 0.0));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                aug[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                    a[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
            }
            aug[static_cast<std::size_t>(i)][static_cast<std::size_t>(i + n)] = 1.0;
        }

        for (int col = 0; col < n; ++col) {
            int max_row = col;
            for (int row = col + 1; row < n; ++row) {
                if (std::fabs(aug[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)]) >
                    std::fabs(
                        aug[static_cast<std::size_t>(max_row)][static_cast<std::size_t>(col)])) {
                    max_row = row;
                }
            }
            std::swap(aug[static_cast<std::size_t>(col)], aug[static_cast<std::size_t>(max_row)]);
            if (std::fabs(aug[static_cast<std::size_t>(col)][static_cast<std::size_t>(col)]) <
                1e-12) {
                return std::nullopt;
            }
            double scale = aug[static_cast<std::size_t>(col)][static_cast<std::size_t>(col)];
            for (int j = 0; j < 2 * n; ++j) {
                aug[static_cast<std::size_t>(col)][static_cast<std::size_t>(j)] /= scale;
            }
            for (int row = 0; row < n; ++row) {
                if (row != col) {
                    double factor =
                        aug[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)];
                    for (int j = 0; j < 2 * n; ++j) {
                        aug[static_cast<std::size_t>(row)][static_cast<std::size_t>(j)] -=
                            factor * aug[static_cast<std::size_t>(col)][static_cast<std::size_t>(j)];
                    }
                }
            }
        }

        Grid inv(static_cast<std::size_t>(n),
                 std::vector<double>(static_cast<std::size_t>(n), 0.0));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                inv[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                    aug[static_cast<std::size_t>(i)][static_cast<std::size_t>(j + n)];
            }
        }
        return inv;
    }

    // C# `MultiplyMatrices`.
    static Grid multiply_matrices(const Grid& a, const Grid& b) {
        int m = static_cast<int>(a.size());
        int n = b.empty() ? 0 : static_cast<int>(b[0].size());
        int k = a.empty() ? 0 : static_cast<int>(a[0].size());
        Grid c(static_cast<std::size_t>(m), std::vector<double>(static_cast<std::size_t>(n), 0.0));
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                double sum = 0.0;
                for (int l = 0; l < k; ++l) {
                    sum += a[static_cast<std::size_t>(i)][static_cast<std::size_t>(l)] *
                           b[static_cast<std::size_t>(l)][static_cast<std::size_t>(j)];
                }
                c[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = sum;
            }
        }
        return c;
    }

    // Owned model (deviation 1). Declared BEFORE bayesian_analysis_ so it is constructed first
    // (BayesianAnalysis stores a reference into it).
    std::unique_ptr<SpatialGEV> spatial_gev_;
    corehydro::estimation::BayesianAnalysis bayesian_analysis_;

    ProbabilityOrdinates probability_ordinates_;
    SpatialGEVUncertaintyMethod uncertainty_method_ = SpatialGEVUncertaintyMethod::BayesianPosterior;
    std::optional<SpatialGEVUncertaintyMethod> applied_uncertainty_method_;
    bool sample_conditional_residual_ = true;
    int bootstrap_replicates_ = 200;
    int bootstrap_block_size_ = 0;

    // Result objects (C# nullable -> optional; deviation 2).
    std::optional<UncertaintyAnalysisResults> analysis_results_;
    std::optional<std::vector<SpatialGEVSiteResults>> site_results_;
    std::optional<SpatialGEVCrossValidationResults> cross_validation_results_;
    std::optional<SpatialGEVBootstrapResults> bootstrap_results_;
    std::optional<Grid> regional_quantile_draws_;
    std::optional<Grid> godambe_covariance_;
    CovarianceComputationStatus godambe_covariance_status_ =
        CovarianceComputationStatus::NotComputed;
    std::optional<std::string> godambe_covariance_diagnostic_;
    double variance_inflation_factor_ = 1.0;
};

}  // namespace corehydro::analyses
