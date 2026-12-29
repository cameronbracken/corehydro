// ported from: RMC-BestFit/src/RMC.BestFit/Estimation/MaximumLikelihood.cs @ 0d478ef
//
// Estimates model parameters via Maximum Likelihood Estimation (MLE): maximizes the data
// log-likelihood surface exposed by `corehydro::models::ModelBase` using one of the ported
// optimizers, then computes an adaptive bounded Hessian for uncertainty quantification
// (covariance, standard errors, sandwich/robust standard errors, observation influence,
// Cook's distance, AIC/BIC) and true profiled likelihoods / confidence intervals.
//
// BestFit v2.0.1 updates (@ 0d478ef):
//   - True profile likelihood in `profile_likelihood()` and `parameter_confidence_intervals()`
//     via `maximize_profile_data_log_likelihood()` (re-optimizing all non-fixed nuisance
//     parameters with bounded BFGS + bounded Nelder-Mead with `enable_start_point_probe = true`
//     fallback; `profile_likelihood()` sweeps outward from the estimate's nearest grid bin and
//     writes NaN for grid points with no finite nuisance optimum;
//     `parameter_confidence_intervals()` uses `ProfileLikelihoodWarmStartCache` +
//     `ProfileLikelihoodIntervalBracketer::find_threshold_crossing` with strict convergence).
//   - Bounded numerical Hessian in `estimate()` (passes `lower_bounds_`, `upper_bounds_` to
//     `NumericalDiff::compute_hessian`).
//   - 1-parameter covariance and sandwich covariance allowed (removed the `< 2` throw).
//   - Conditional positive-definite regularization with explicit `covariance_status()` /
//     `covariance_diagnostic()` tracking and `try_get_covariance_matrix()` /
//     `try_get_sandwich_covariance_matrix()`; `get_covariance_matrix()` and
//     `get_sandwich_covariance_matrix()` throw `std::runtime_error` on failure instead of
//     returning a zero matrix.
//   - `get_observation_influence()` and `get_cooks_distance()` route through
//     `get_covariance_matrix()`.
//
// ADAPTER NOTE (real API vs. brief's assumption): the brief describes holding a single
// `std::unique_ptr<Optimizer>` and dispatching `optimize->maximize()/status()/
// best_parameter_set()/function_evaluations()` polymorphically for every method. That is
// exactly how C#'s `Optimizer` base class works (BrentSearch/NelderMead/DifferentialEvolution/
// etc. all derive from it there). In THIS C++ port, only `DifferentialEvolution` actually
// derives from `Optimizer` -- `BrentSearch` and `NelderMead` are deliberately-standalone
// classes with their own `maximize()/minimize()` and `best_parameter()/best_parameters()`
// (see nelder_mead.hpp's header: folding the Optimizer-base machinery in was a documented
// Phase 0 shortcut, left untouched because every existing caller -- normal.hpp, gumbel.hpp,
// competing_risks.hpp, etc. -- calls them directly and never needed polymorphism). Rather than
// refactor those two shared, oracle-locked files (out of scope for this task and risky per
// their own header), this file uses two small internal adapters
// (`detail::BrentOptimizerAdapter`, `detail::NelderMeadOptimizerAdapter`, now shared with
// `MaximumAPosteriori` via `corehydro/estimation/support/optimizer_adapters.hpp` as of Phase 4
// Task T8) that derive from `Optimizer` and delegate to the wrapped standalone optimizer, so
// `MaximumLikelihood` can hold one uniform `std::unique_ptr<Optimizer>` exactly as the brief
// (and the C# design) intends. Both adapters assume "ran to completion == Success", mirroring
// every existing caller of BrentSearch/NelderMead in this codebase: neither wrapped optimizer
// reports a distinct "hit max iterations without converging" signal to distinguish from
// convergence. See optimizer_adapters.hpp's own header for the full ADAPTER/STATUS-FIDELITY/
// total_function_evaluations()/SIGN-CONVENTION notes (kept there now, not duplicated here).
//
// SIGN CONVENTION (verified): `Optimizer::maximize()` sets `function_scale_ = -1`, and
// `Optimizer::evaluate()` stores `fitness = function_scale_ * objective_function_(x)` in
// `best_parameter_set_`. So after a successful `maximize()`, `best_parameter_set().fitness ==
// -data_log_likelihood(best values)`, and this class's `maximum_log_likelihood()` (`=
// is_estimated ? -best_parameter_set.fitness : NaN`) recovers the actual (unscaled) data
// log-likelihood at the optimum -- exactly mirroring the C# invariant
// (`MaximumLogLikelihood => IsEstimated ? -BestParameterSet.Fitness : double.NaN`) with no
// sign adjustment needed. The two adapters replicate this same convention manually (see their
// bodies) since the wrapped BrentSearch/NelderMead each apply their OWN internal function-scale
// flip identically to Optimizer's, so re-evaluating the raw objective at the optimizer's
// reported best point and scaling by `function_scale_` reproduces the same fitness convention.
// The C++-only ctest (test_maximum_likelihood.cpp) asserts this equality directly to 1e-9.
//
// UN-GATED (Phase 6, Task B7): `OptimizationMethod::BFGS`, `::Powell`, and
// `::MultilevelSingleLinkage` are now constructed for real, mirroring the C# `SetUpOptimizer`
// switch. The deliberate Phase-4 sever (which threw `std::invalid_argument` for the three
// then-unported methods) is lifted now that B5/B6 ported BFGS, Powell, MLSL, and `LocalMethod`.
// MLSL is constructed with `LocalMethod::NelderMead` explicitly, per the C# call site (the C++
// MLSL ctor default is `LocalMethod::BFGS`, so the default must not be relied on).
//
// EXCEPTION-TYPE MAPPING for THIS file: C# `ArgumentException`/`InvalidOperationException`
// (state guards: not-yet-estimated, wrong parameter count) -> `std::invalid_argument`; C#
// `InvalidOperationException` on numerical/covariance/profile failure -> `std::runtime_error`;
// C# `ArgumentOutOfRangeException` (numeric range guards: bins < 2, alpha outside (0,1),
// sample size < 1) -> `std::out_of_range`.
//
// Debug.WriteLine NOTE: C# logs a message via `Debug.WriteLine` in three places -- Estimate()'s
// caught Hessian-computation failure, GetCovarianceMatrix()'s "matrix was regularized" notice,
// and the Fisher-inversion failure paths in GetObservationInfluence()/GetCooksDistance(). None
// of those is a compute-path side effect (they are desktop-app trace/diagnostic logging with no
// C++ logger wired into this core), so each becomes a plain comment at the corresponding
// catch/branch site rather than a call to anything -- the catch bodies themselves (falling back
// to a null Hessian / a zero matrix / a zero vector) ARE ported, only the logging text is not.
//
// Matrix-shaped return types: C# `ProfileLikelihood` returns `List<double[,]>` (one Nx2 array
// per parameter) and `ParameterConfidenceIntervals`/`GetObservationInfluence` return `double[,]`.
// This port represents all three as `corehydro::numerics::math::linalg::Matrix` (already used for
// the covariance/correlation matrices below), rather than inventing a separate 2D-array type,
// for one consistent matrix representation across the whole class.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/estimation/covariance_computation_status.hpp"
#include "corehydro/estimation/numerical_diff.hpp"
#include "corehydro/estimation/optimization_method.hpp"
#include "corehydro/estimation/profile_likelihood_interval_bracketer.hpp"
#include "corehydro/estimation/profile_likelihood_warm_start_cache.hpp"
#include "corehydro/estimation/support/optimizer_adapters.hpp"
#include "corehydro/models/support/model_base.hpp"
#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/distributions/chi_squared.hpp"
#include "corehydro/numerics/math/linalg/cholesky_decomposition.hpp"
#include "corehydro/numerics/math/linalg/lu_decomposition.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/matrix_regularization.hpp"
#include "corehydro/numerics/math/optimization/bfgs.hpp"
#include "corehydro/numerics/math/optimization/differential_evolution.hpp"
#include "corehydro/numerics/math/optimization/mlsl.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/math/optimization/powell.hpp"
#include "corehydro/numerics/math/optimization/support/local_method.hpp"
#include "corehydro/numerics/math/optimization/support/optimizer.hpp"
#include "corehydro/numerics/math/optimization/support/parameter_set.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"
#include "corehydro/numerics/sampling/stratification_bin.hpp"
#include "corehydro/numerics/sampling/stratification_options.hpp"
#include "corehydro/numerics/sampling/stratify.hpp"

namespace corehydro::estimation {

class MaximumLikelihood {
   public:
    using Optimizer = corehydro::numerics::math::optimization::Optimizer;
    using OptimizationStatus = corehydro::numerics::math::optimization::OptimizationStatus;
    using ParameterSet = corehydro::numerics::math::optimization::ParameterSet;
    using Matrix = corehydro::numerics::math::linalg::Matrix;

    // Constructs a new MLE estimator for `model` (held by reference; NOT owned -- mirrors the
    // C# ctor's `Model` property, which merely stores the passed-in reference). C# also
    // null-checks `model`; a C++ reference cannot be null, so that guard has no analogue here.
    explicit MaximumLikelihood(corehydro::models::ModelBase& model,
                                OptimizationMethod method = OptimizationMethod::DifferentialEvolution)
        : model_(model), method_(method) {
        set_up_optimizer();
        is_estimated_ = false;
    }

    MaximumLikelihood(const MaximumLikelihood&) = delete;
    MaximumLikelihood& operator=(const MaximumLikelihood&) = delete;
    MaximumLikelihood(MaximumLikelihood&&) = delete;
    MaximumLikelihood& operator=(MaximumLikelihood&&) = delete;

    // --- Properties ----------------------------------------------------------------------

    OptimizationMethod optimizer_method() const { return method_; }

    // Changing the method clears existing results and rebuilds the optimizer (C# setter, 59-71).
    void set_optimizer_method(OptimizationMethod method) {
        if (method_ != method) {
            method_ = method;
            clear_results();
            set_up_optimizer();
        }
    }

    Optimizer& optimizer() { return *optimizer_; }
    const Optimizer& optimizer() const { return *optimizer_; }

    bool report_failure() const { return report_failure_; }
    void set_report_failure(bool value) {
        report_failure_ = value;
        if (optimizer_) optimizer_->report_failure = value;
    }

    bool compute_hessian() const { return compute_hessian_; }
    void set_compute_hessian(bool value) {
        compute_hessian_ = value;
        if (!value) hessian_.reset();
        reset_covariance_status();
    }

    OptimizationStatus status() const { return status_; }

    // Gets the outcome of the most recent covariance computation.
    CovarianceComputationStatus covariance_status() const { return covariance_status_; }

    // Gets a diagnostic message for the most recent covariance computation (nullopt when
    // NotComputed or Available; concise detail for Regularized or Failed).
    const std::optional<std::string>& covariance_diagnostic() const {
        return covariance_diagnostic_;
    }

    int number_of_parameters() const { return model_.number_of_parameters(); }

    const std::vector<double>& initial_values() const { return initial_values_; }
    const std::vector<double>& lower_bounds() const { return lower_bounds_; }
    const std::vector<double>& upper_bounds() const { return upper_bounds_; }

    bool is_estimated() const { return is_estimated_; }

    const ParameterSet& best_parameter_set() const { return best_parameter_set_; }

    int total_function_evaluations() const { return total_function_evaluations_; }

    // C# `MaximumLogLikelihood => IsEstimated ? -BestParameterSet.Fitness : double.NaN` --
    // see this file's header SIGN CONVENTION note.
    double maximum_log_likelihood() const {
        return is_estimated_ ? -best_parameter_set_.fitness : std::numeric_limits<double>::quiet_NaN();
    }

    // --- Methods -------------------------------------------------------------------------

    // Estimates the model parameters that maximize the likelihood function.
    bool estimate() {
        is_estimated_ = false;
        status_ = OptimizationStatus::None;
        total_function_evaluations_ = 0;
        reset_covariance_status();
        // Reset cached Hessian from any prior successful run so a subsequent failed estimate()
        // doesn't leave get_covariance_matrix() returning stale covariance.
        hessian_.reset();

        try {
            optimizer_->maximize();
            status_ = optimizer_->status();
            if (status_ == OptimizationStatus::Success) {
                is_estimated_ = true;
                best_parameter_set_ = optimizer_->best_parameter_set().clone();
                total_function_evaluations_ = optimizer_->function_evaluations();

                if (compute_hessian_) {
                    // Bounded steps keep finite differences inside the parameter support,
                    // matching the posterior Hessian used by MaximumAPosteriori.
                    try {
                        hessian_ = NumericalDiff::compute_hessian(
                            [this](std::vector<double>& p) { return model_.data_log_likelihood(p); },
                            best_parameter_set_.values, number_of_parameters(), lower_bounds_,
                            upper_bounds_);
                    } catch (const std::exception& ex) {
                        hessian_.reset();
                        set_covariance_failure(std::string("Hessian computation failed: ") +
                                               ex.what());
                    }
                }

                return true;
            }
        } catch (const std::exception&) {
            status_ = OptimizationStatus::Failure;
            // C# logs "MLE estimation failed: ..." via Debug.WriteLine; silent no-op here.
        }

        return false;
    }

    // Clears all estimation results.
    void clear_results() {
        is_estimated_ = false;
        status_ = OptimizationStatus::None;
        total_function_evaluations_ = 0;
        best_parameter_set_ = ParameterSet();
        hessian_.reset();
        reset_covariance_status();
    }

    // Returns the true profile likelihood for each model parameter: one Matrix(bins, 2) per
    // parameter, columns [parameter value, log-likelihood]. Sweeps outward from the nearest
    // grid point to the estimate, re-optimizing all free nuisance parameters and writing NaN
    // for any grid point with no finite nuisance optimum.
    std::vector<Matrix> profile_likelihood(int bins = 100) const {
        if (!is_estimated_) throw std::invalid_argument("The model has not been estimated.");
        if (bins < 2) throw std::out_of_range("Number of bins must be at least 2.");

        std::vector<Matrix> profiles;
        profiles.reserve(static_cast<std::size_t>(number_of_parameters()));

        for (int parameter_index = 0; parameter_index < number_of_parameters(); ++parameter_index) {
            const std::size_t sp = static_cast<std::size_t>(parameter_index);
            const auto& parameter = model_.parameters()[sp];
            auto sequence = corehydro::numerics::sampling::Stratify::XValues(
                corehydro::numerics::sampling::StratificationOptions(parameter.lower_bound(),
                                                                     parameter.upper_bound(), bins));
            Matrix profile(bins, 2);

            int center_index = 0;
            double best_distance =
                std::fabs(sequence[0].midpoint() - best_parameter_set_.values[sp]);
            for (int index = 1; index < bins; ++index) {
                double distance = std::fabs(sequence[static_cast<std::size_t>(index)].midpoint() -
                                            best_parameter_set_.values[sp]);
                if (distance < best_distance) {
                    best_distance = distance;
                    center_index = index;
                }
            }

            const double center_midpoint =
                sequence[static_cast<std::size_t>(center_index)].midpoint();
            auto center_result = try_maximize_profile_grid_point(parameter_index, center_midpoint,
                                                                 best_parameter_set_.values);
            profile(center_index, 0) = center_midpoint;
            profile(center_index, 1) = center_result.has_value()
                                           ? center_result->log_likelihood
                                           : std::numeric_limits<double>::quiet_NaN();
            std::vector<double> center_start =
                center_result.has_value() ? center_result->parameters : best_parameter_set_.values;

            std::vector<double> lower_start = center_start;
            for (int grid_index = center_index - 1; grid_index >= 0; --grid_index) {
                const double midpoint = sequence[static_cast<std::size_t>(grid_index)].midpoint();
                auto result =
                    try_maximize_profile_grid_point(parameter_index, midpoint, lower_start);
                profile(grid_index, 0) = midpoint;
                profile(grid_index, 1) = result.has_value()
                                             ? result->log_likelihood
                                             : std::numeric_limits<double>::quiet_NaN();
                if (result.has_value()) lower_start = std::move(result->parameters);
            }

            std::vector<double> upper_start = center_start;
            for (int grid_index = center_index + 1; grid_index < bins; ++grid_index) {
                const double midpoint = sequence[static_cast<std::size_t>(grid_index)].midpoint();
                auto result =
                    try_maximize_profile_grid_point(parameter_index, midpoint, upper_start);
                profile(grid_index, 0) = midpoint;
                profile(grid_index, 1) = result.has_value()
                                             ? result->log_likelihood
                                             : std::numeric_limits<double>::quiet_NaN();
                if (result.has_value()) upper_start = std::move(result->parameters);
            }

            profiles.push_back(std::move(profile));
        }

        return profiles;
    }

    // Returns parameter confidence intervals based on true profile likelihood using the
    // chi-squared threshold: an Nx2 Matrix, columns [lower bound, upper bound].
    Matrix parameter_confidence_intervals(double alpha = 0.1) const {
        if (!is_estimated_) throw std::invalid_argument("The model has not been estimated.");
        if (alpha <= 0.0 || alpha >= 1.0)
            throw std::out_of_range("Alpha must be between 0 and 1.");

        corehydro::numerics::distributions::ChiSquared chi_squared(1);
        const double threshold =
            maximum_log_likelihood() - 0.5 * chi_squared.inverse_cdf(1.0 - alpha);
        Matrix confidence_intervals(number_of_parameters(), 2);

        for (int parameter_index = 0; parameter_index < number_of_parameters(); ++parameter_index) {
            const std::size_t sp = static_cast<std::size_t>(parameter_index);
            const double lower_bound = model_.parameters()[sp].lower_bound();
            const double upper_bound = model_.parameters()[sp].upper_bound();

            ProfileLikelihoodWarmStartCache lower_starts(best_parameter_set_.values[sp],
                                                         best_parameter_set_.values);
            confidence_intervals(parameter_index, 0) =
                ProfileLikelihoodIntervalBracketer::find_threshold_crossing(
                    [&](double value) {
                        return lower_starts.evaluate(
                            value, [&](const std::vector<double>& starting_parameters) {
                                ProfileResult result = maximize_profile_data_log_likelihood(
                                    parameter_index, value, starting_parameters,
                                    /*require_convergence=*/true);
                                return ProfileLikelihoodWarmStartCache::EvaluationResult{
                                    result.log_likelihood - threshold, std::move(result.parameters)};
                            });
                    },
                    best_parameter_set_.values[sp], lower_bound, /*is_lower=*/true);

            ProfileLikelihoodWarmStartCache upper_starts(best_parameter_set_.values[sp],
                                                         best_parameter_set_.values);
            confidence_intervals(parameter_index, 1) =
                ProfileLikelihoodIntervalBracketer::find_threshold_crossing(
                    [&](double value) {
                        return upper_starts.evaluate(
                            value, [&](const std::vector<double>& starting_parameters) {
                                ProfileResult result = maximize_profile_data_log_likelihood(
                                    parameter_index, value, starting_parameters,
                                    /*require_convergence=*/true);
                                return ProfileLikelihoodWarmStartCache::EvaluationResult{
                                    result.log_likelihood - threshold, std::move(result.parameters)};
                            });
                    },
                    best_parameter_set_.values[sp], upper_bound, /*is_lower=*/false);
        }

        return confidence_intervals;
    }

    // Returns the parameter covariance matrix computed from the inverse of the Fisher
    // Information Matrix (negative Hessian). Throws std::runtime_error on failure.
    Matrix get_covariance_matrix() const {
        Matrix covariance(number_of_parameters(), number_of_parameters());
        if (!try_get_covariance_matrix(covariance)) {
            throw std::runtime_error(
                covariance_diagnostic_.value_or("The covariance matrix is unavailable."));
        }
        return covariance;
    }

    // Attempts to compute a finite parameter covariance matrix. Sets covariance_status() and
    // covariance_diagnostic(); leaves `covariance` as a zero matrix on failure.
    bool try_get_covariance_matrix(Matrix& covariance) const {
        covariance = Matrix(number_of_parameters(), number_of_parameters());
        if (!is_estimated_) return set_covariance_failure("The model has not been estimated.");
        if (!hessian_.has_value()) {
            return set_covariance_failure(
                "The Hessian is unavailable. Estimation or Hessian computation may have failed.");
        }

        try {
            Matrix fisher = (*hessian_) * -1.0;
            Matrix candidate = fisher.inverse();
            return try_regularize_and_validate_covariance(
                candidate, "Maximum-likelihood covariance", covariance);
        } catch (const std::exception& ex) {
            return set_covariance_failure(
                std::string("Maximum-likelihood covariance computation failed: ") + ex.what());
        }
    }

    // Returns standard errors from the diagonal of the covariance matrix.
    std::vector<double> get_standard_errors() const {
        Matrix covariance = get_covariance_matrix();
        std::vector<double> standard_errors(static_cast<std::size_t>(number_of_parameters()));
        for (int i = 0; i < number_of_parameters(); ++i)
            standard_errors[static_cast<std::size_t>(i)] = std::sqrt(std::max(0.0, covariance(i, i)));
        return standard_errors;
    }

    // Returns the correlation matrix from the covariance matrix.
    Matrix get_correlation_matrix() const {
        Matrix covariance = get_covariance_matrix();
        Matrix correlation(number_of_parameters(), number_of_parameters());
        for (int i = 0; i < number_of_parameters(); ++i) {
            for (int j = 0; j < number_of_parameters(); ++j) {
                double denom = std::sqrt(covariance(i, i) * covariance(j, j));
                correlation(i, j) = denom > 0 ? covariance(i, j) / denom : 0.0;
            }
        }
        return correlation;
    }

    // Returns the sandwich (robust) covariance matrix Var = H^-1 J H^-1. Throws
    // std::runtime_error on failure.
    Matrix get_sandwich_covariance_matrix() const {
        Matrix covariance(number_of_parameters(), number_of_parameters());
        if (!try_get_sandwich_covariance_matrix(covariance)) {
            throw std::runtime_error(
                covariance_diagnostic_.value_or("The sandwich covariance matrix is unavailable."));
        }
        return covariance;
    }

    // Attempts to compute the robust sandwich covariance matrix. Updates covariance_status()
    // and covariance_diagnostic(); leaves `covariance` as a zero matrix on failure.
    bool try_get_sandwich_covariance_matrix(Matrix& covariance) const {
        covariance = Matrix(number_of_parameters(), number_of_parameters());
        if (!is_estimated_) return set_covariance_failure("The model has not been estimated.");
        if (!hessian_.has_value()) {
            return set_covariance_failure(
                "The Hessian is unavailable. Estimation or Hessian computation may have failed.");
        }

        try {
            Matrix fisher = (*hessian_) * -1.0;
            Matrix fisher_inverse = fisher.inverse();
            Matrix meat = compute_meat_matrix(best_parameter_set_.values);
            Matrix candidate = fisher_inverse * meat * fisher_inverse;
            return try_regularize_and_validate_covariance(
                candidate, "Maximum-likelihood sandwich covariance", covariance);
        } catch (const std::exception& ex) {
            return set_covariance_failure(
                std::string("Maximum-likelihood sandwich covariance computation failed: ") +
                ex.what());
        }
    }

    // Returns robust (sandwich) standard errors.
    std::vector<double> get_robust_standard_errors() const {
        Matrix sandwich = get_sandwich_covariance_matrix();
        std::vector<double> robust_se(static_cast<std::size_t>(number_of_parameters()));
        for (int i = 0; i < number_of_parameters(); ++i)
            robust_se[static_cast<std::size_t>(i)] = std::sqrt(std::max(0.0, sandwich(i, i)));
        return robust_se;
    }

    // Returns pointwise observation influence (DFBETAS-like): Nx(NumberOfParameters) Matrix,
    // influence[i,j] = (H^-1 g_i)_j / SE_j, routed through get_covariance_matrix().
    Matrix get_observation_influence() const {
        if (!is_estimated_) throw std::invalid_argument("The model has not been estimated.");

        std::vector<double> pointwise_ll = model_.pointwise_data_log_likelihood(best_parameter_set_.values);
        int n = static_cast<int>(pointwise_ll.size());
        auto gradients = compute_pointwise_gradients(best_parameter_set_.values, n);

        // Use the validated covariance path so numerical failure is explicit.
        Matrix fisher_inverse = get_covariance_matrix();

        Matrix influence(n, number_of_parameters());
        std::vector<double> se(static_cast<std::size_t>(number_of_parameters()));
        for (int index = 0; index < number_of_parameters(); ++index) {
            se[static_cast<std::size_t>(index)] = std::sqrt(fisher_inverse(index, index));
        }

        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < number_of_parameters(); ++j) {
                double infl_j = 0.0;
                for (int k = 0; k < number_of_parameters(); ++k)
                    infl_j += fisher_inverse(j, k) *
                              gradients[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
                influence(i, j) = se[static_cast<std::size_t>(j)] > 0 ? infl_j / se[static_cast<std::size_t>(j)] : 0.0;
            }
        }

        return influence;
    }

    // Returns Cook's distance-like measure D_i = g_i^T H^-1 g_i / p per observation, routed
    // through get_covariance_matrix().
    std::vector<double> get_cooks_distance() const {
        if (!is_estimated_) throw std::invalid_argument("The model has not been estimated.");

        std::vector<double> pointwise_ll = model_.pointwise_data_log_likelihood(best_parameter_set_.values);
        int n = static_cast<int>(pointwise_ll.size());
        auto gradients = compute_pointwise_gradients(best_parameter_set_.values, n);

        // Use the validated covariance path so numerical failure is explicit.
        Matrix fisher_inverse = get_covariance_matrix();

        std::vector<double> cooks_d(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            double quad_form = 0.0;
            for (int j = 0; j < number_of_parameters(); ++j) {
                double tmp = 0.0;
                for (int k = 0; k < number_of_parameters(); ++k)
                    tmp += fisher_inverse(j, k) *
                           gradients[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
                quad_form += gradients[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] * tmp;
            }
            cooks_d[static_cast<std::size_t>(i)] = quad_form / number_of_parameters();
        }

        return cooks_d;
    }

    // Computes the Akaike Information Criterion (C# 736-742).
    double get_aic() const {
        if (!is_estimated_) throw std::invalid_argument("The model has not been estimated.");
        return corehydro::numerics::data::GoodnessOfFit::aic(number_of_parameters(), maximum_log_likelihood());
    }

    // Computes the Bayesian Information Criterion (C# 744-759).
    double get_bic(int sample_size) const {
        if (!is_estimated_) throw std::invalid_argument("The model has not been estimated.");
        if (sample_size < 1) throw std::out_of_range("Sample size must be at least 1.");
        return corehydro::numerics::data::GoodnessOfFit::bic(sample_size, number_of_parameters(),
                                                              maximum_log_likelihood());
    }

   private:
    struct ProfileResult {
        double log_likelihood;
        std::vector<double> parameters;
    };

    corehydro::models::ModelBase& model_;
    OptimizationMethod method_;
    std::unique_ptr<Optimizer> optimizer_;
    bool report_failure_ = false;
    bool compute_hessian_ = true;
    std::optional<Matrix> hessian_;
    OptimizationStatus status_ = OptimizationStatus::None;
    mutable CovarianceComputationStatus covariance_status_ =
        CovarianceComputationStatus::NotComputed;
    mutable std::optional<std::string> covariance_diagnostic_;
    std::vector<double> initial_values_;
    std::vector<double> lower_bounds_;
    std::vector<double> upper_bounds_;
    bool is_estimated_ = false;
    ParameterSet best_parameter_set_;
    int total_function_evaluations_ = 0;

    // Maximizes the profiled data log-likelihood at one grid point, accepting any finite
    // nuisance optimum.
    std::optional<ProfileResult> try_maximize_profile_grid_point(
        int parameter_index, double fixed_value,
        const std::vector<double>& starting_parameters) const {
        try {
            return maximize_profile_data_log_likelihood(parameter_index, fixed_value,
                                                        starting_parameters,
                                                        /*require_convergence=*/false);
        } catch (const std::runtime_error&) {
            return std::nullopt;
        }
    }

    // Maximizes the data log-likelihood over all free nuisance parameters while fixing one
    // parameter. Uses bounded BFGS with a deterministic bounded Nelder-Mead fallback
    // (`enable_start_point_probe = true`). Fixed model parameters remain fixed.
    ProfileResult maximize_profile_data_log_likelihood(
        int parameter_index, double fixed_value, const std::vector<double>& starting_parameters,
        bool require_convergence = true) const {
        std::vector<double> full_start = starting_parameters;
        full_start[static_cast<std::size_t>(parameter_index)] = fixed_value;

        std::vector<int> nuisance_indices;
        for (int index = 0; index < number_of_parameters(); ++index) {
            if (index != parameter_index &&
                !model_.parameters()[static_cast<std::size_t>(index)].is_fixed()) {
                nuisance_indices.push_back(index);
            }
        }

        if (nuisance_indices.empty()) {
            double log_likelihood = model_.data_log_likelihood(full_start);
            return ProfileResult{log_likelihood, std::move(full_start)};
        }

        std::vector<double> reduced_start;
        std::vector<double> reduced_lower;
        std::vector<double> reduced_upper;
        reduced_start.reserve(nuisance_indices.size());
        reduced_lower.reserve(nuisance_indices.size());
        reduced_upper.reserve(nuisance_indices.size());
        for (int idx : nuisance_indices) {
            const std::size_t si = static_cast<std::size_t>(idx);
            reduced_start.push_back(full_start[si]);
            reduced_lower.push_back(model_.parameters()[si].lower_bound());
            reduced_upper.push_back(model_.parameters()[si].upper_bound());
        }

        auto objective = [this, &full_start, &nuisance_indices](
                             std::vector<double>& nuisance_values) -> double {
            std::vector<double> full_parameters = full_start;
            for (std::size_t idx = 0; idx < nuisance_indices.size(); ++idx) {
                full_parameters[static_cast<std::size_t>(nuisance_indices[idx])] =
                    nuisance_values[idx];
            }
            return model_.data_log_likelihood(full_parameters);
        };

        std::optional<ProfileResult> fallback;

        try {
            corehydro::numerics::math::optimization::BFGS bfgs(
                objective, static_cast<int>(nuisance_indices.size()), reduced_start, reduced_lower,
                reduced_upper);
            bfgs.report_failure = false;
            bfgs.record_traces = false;
            bfgs.compute_hessian = false;
            bfgs.maximize();

            ProfileResult bfgs_result{};
            if (try_create_profile_result(bfgs.best_parameter_set().values, nuisance_indices,
                                          full_start, objective, bfgs_result)) {
                if (bfgs.status() == OptimizationStatus::Success) return bfgs_result;
                if (!require_convergence) fallback = std::move(bfgs_result);
            }
        } catch (const std::exception&) {
            // BFGS failed; proceed to Nelder-Mead fallback.
        }

        try {
            corehydro::numerics::math::optimization::NelderMead nelder_mead(
                objective, static_cast<int>(nuisance_indices.size()), reduced_start, reduced_lower,
                reduced_upper);
            nelder_mead.enable_start_point_probe = true;
            nelder_mead.maximize();

            ProfileResult nm_result{};
            if (try_create_profile_result(nelder_mead.best_parameters(), nuisance_indices,
                                          full_start, objective, nm_result)) {
                if (nelder_mead.status() == OptimizationStatus::Success) return nm_result;
                if (!require_convergence &&
                    (!fallback.has_value() ||
                     nm_result.log_likelihood > fallback->log_likelihood)) {
                    fallback = std::move(nm_result);
                }
            }
        } catch (const std::exception&) {
            // Nelder-Mead failed.
        }

        if (fallback.has_value()) return *fallback;

        throw std::runtime_error("Unable to profile parameter " + std::to_string(parameter_index) +
                                 ": nuisance-parameter optimization failed.");
    }

    // Converts finite nuisance optimizer values into a full profiled parameter vector.
    static bool try_create_profile_result(
        const std::vector<double>& nuisance_values, const std::vector<int>& nuisance_indices,
        const std::vector<double>& full_start,
        const std::function<double(std::vector<double>&)>& objective, ProfileResult& result) {
        if (nuisance_values.size() != nuisance_indices.size()) return false;
        for (double value : nuisance_values) {
            if (!std::isfinite(value)) return false;
        }

        std::vector<double> eval_values = nuisance_values;
        double log_likelihood = objective(eval_values);
        if (!std::isfinite(log_likelihood)) return false;

        std::vector<double> full_parameters = full_start;
        for (std::size_t idx = 0; idx < nuisance_indices.size(); ++idx) {
            full_parameters[static_cast<std::size_t>(nuisance_indices[idx])] = nuisance_values[idx];
        }

        result = ProfileResult{log_likelihood, std::move(full_parameters)};
        return true;
    }

    // Regularizes and validates a covariance candidate while recording its status.
    bool try_regularize_and_validate_covariance(const Matrix& candidate, const std::string& context,
                                                Matrix& covariance) const {
        covariance = Matrix(number_of_parameters(), number_of_parameters());
        if (matrix_is_usable_covariance(candidate) &&
            matrix_is_symmetric_positive_definite(candidate)) {
            covariance = candidate;
            covariance_status_ = CovarianceComputationStatus::Available;
            covariance_diagnostic_.reset();
            return true;
        }

        Matrix regularized =
            corehydro::numerics::math::linalg::MatrixRegularization::make_symmetric_positive_definite(
                candidate);
        if (!matrix_is_usable_covariance(regularized)) {
            return set_covariance_failure(
                context + " is non-finite or has a non-positive diagonal variance.");
        }

        const double max_abs_delta = maximum_absolute_difference(candidate, regularized);
        covariance = std::move(regularized);
        covariance_status_ = CovarianceComputationStatus::Regularized;
        char delta_buf[32];
        std::snprintf(delta_buf, sizeof(delta_buf), "%.6G", max_abs_delta);
        covariance_diagnostic_ = context +
                                 " was regularized to positive definiteness (maximum absolute "
                                 "adjustment " +
                                 std::string(delta_buf) + ").";
        return true;
    }

    bool set_covariance_failure(const std::string& diagnostic) const {
        covariance_status_ = CovarianceComputationStatus::Failed;
        covariance_diagnostic_ = diagnostic;
        return false;
    }

    void reset_covariance_status() const {
        covariance_status_ = CovarianceComputationStatus::NotComputed;
        covariance_diagnostic_.reset();
    }

    static bool matrix_is_usable_covariance(const Matrix& matrix) {
        if (matrix.number_of_rows() == 0 || matrix.number_of_rows() != matrix.number_of_columns()) {
            return false;
        }
        for (int row = 0; row < matrix.number_of_rows(); ++row) {
            for (int column = 0; column < matrix.number_of_columns(); ++column) {
                if (!std::isfinite(matrix(row, column))) return false;
            }
            if (matrix(row, row) <= 0.0) return false;
        }
        return true;
    }

    static bool matrix_is_symmetric_positive_definite(const Matrix& matrix) {
        double scale = 0.0;
        for (int row = 0; row < matrix.number_of_rows(); ++row) {
            for (int column = 0; column < matrix.number_of_columns(); ++column) {
                scale = std::max(scale, std::fabs(matrix(row, column)));
            }
        }

        const double symmetry_tolerance = 1e-10 * std::max(scale, 1e-12);
        for (int row = 0; row < matrix.number_of_rows(); ++row) {
            for (int column = row + 1; column < matrix.number_of_columns(); ++column) {
                if (std::fabs(matrix(row, column) - matrix(column, row)) > symmetry_tolerance) {
                    return false;
                }
            }
        }

        try {
            corehydro::numerics::math::linalg::CholeskyDecomposition chol(matrix);
            (void)chol;
            return true;
        } catch (const std::exception&) {
            return false;
        }
    }

    static double maximum_absolute_difference(const Matrix& left, const Matrix& right) {
        double maximum = 0.0;
        for (int row = 0; row < left.number_of_rows(); ++row) {
            for (int column = 0; column < left.number_of_columns(); ++column) {
                maximum = std::max(maximum, std::fabs(left(row, column) - right(row, column)));
            }
        }
        return maximum;
    }

    // Builds the optimizer for the selected method (C# 176-218). See this file's header
    // ADAPTER NOTE and UN-GATED note.
    void set_up_optimizer() {
        initial_values_.clear();
        lower_bounds_.clear();
        upper_bounds_.clear();
        for (const auto& parameter : model_.parameters()) {
            initial_values_.push_back(parameter.value());
            lower_bounds_.push_back(parameter.lower_bound());
            upper_bounds_.push_back(parameter.upper_bound());
        }

        // Mutable pass-through (M14): mirrors C# handing `Model.DataLogLikelihood` (a
        // `Func<double[], double>`) straight to the optimizer -- a mutating model (MixtureModel)
        // writes back into the optimizer's own working vectors.
        Optimizer::Objective objective = [this](std::vector<double>& p) {
            return model_.data_log_likelihood(p);
        };

        switch (method_) {
            case OptimizationMethod::Brent:
                if (number_of_parameters() != 1)
                    throw std::invalid_argument("Brent method requires exactly one parameter.");
                optimizer_ = std::make_unique<detail::BrentOptimizerAdapter>(
                    objective, number_of_parameters(), lower_bounds_[0], upper_bounds_[0]);
                break;
            case OptimizationMethod::NelderMead:
                optimizer_ = std::make_unique<detail::NelderMeadOptimizerAdapter>(
                    objective, number_of_parameters(), initial_values_, lower_bounds_, upper_bounds_);
                break;
            case OptimizationMethod::DifferentialEvolution:
                optimizer_ = std::make_unique<corehydro::numerics::math::optimization::DifferentialEvolution>(
                    objective, number_of_parameters(), lower_bounds_, upper_bounds_);
                break;
            case OptimizationMethod::BFGS:
                // The trailing GradientFunction defaults to nullptr = finite differences,
                // matching the C# call that omits the optional gradient (C# 190-193).
                optimizer_ = std::make_unique<corehydro::numerics::math::optimization::BFGS>(
                    objective, number_of_parameters(), initial_values_, lower_bounds_,
                    upper_bounds_);
                break;
            case OptimizationMethod::Powell:
                optimizer_ = std::make_unique<corehydro::numerics::math::optimization::Powell>(
                    objective, number_of_parameters(), initial_values_, lower_bounds_,
                    upper_bounds_);
                break;
            case OptimizationMethod::MultilevelSingleLinkage:
                // C# passes LocalMethod.NelderMead explicitly (C# 206-209); the C++ MLSL ctor
                // default is LocalMethod::BFGS, so the default must not be relied on.
                optimizer_ = std::make_unique<corehydro::numerics::math::optimization::MLSL>(
                    objective, number_of_parameters(), initial_values_, lower_bounds_,
                    upper_bounds_,
                    corehydro::numerics::math::optimization::LocalMethod::NelderMead);
                break;
        }

        optimizer_->report_failure = report_failure_;
        optimizer_->record_traces = false;
        optimizer_->compute_hessian = false;  // This class computes its own adaptive Hessian.
    }

    // Computes numerical gradients of pointwise data log-likelihoods via central differences
    // (C# 565-584, delegates to NumericalDiff).
    std::vector<std::vector<double>> compute_pointwise_gradients(const std::vector<double>& parameters,
                                                                    int n) const {
        return NumericalDiff::compute_pointwise_gradients(
            [this](const std::vector<double>& p) { return model_.pointwise_data_log_likelihood(p); },
            parameters, n, number_of_parameters());
    }

    // Computes the "meat" matrix J = sum_i g_i g_i^T for the sandwich estimator (C# 533-563).
    Matrix compute_meat_matrix(const std::vector<double>& parameters) const {
        std::vector<double> pointwise_ll = model_.pointwise_data_log_likelihood(parameters);
        int n = static_cast<int>(pointwise_ll.size());
        auto gradients = compute_pointwise_gradients(parameters, n);

        Matrix meat(number_of_parameters(), number_of_parameters());
        for (int i = 0; i < n; ++i) {
            const std::vector<double>& g = gradients[static_cast<std::size_t>(i)];
            for (int j = 0; j < number_of_parameters(); ++j)
                for (int k = 0; k < number_of_parameters(); ++k)
                    meat(j, k) += g[static_cast<std::size_t>(j)] * g[static_cast<std::size_t>(k)];
        }
        return meat;
    }
};

}  // namespace corehydro::estimation
