// ported from: upstream/RMC-BestFit/src/RMC.BestFit/Analyses/Support/BootstrapDiagnostics.cs @ 0d478ef
//
// Diagnostic counters collected during the parametric-bootstrap (A8) and pivot-bootstrap (Phase 9)
// uncertainty paths of Bulletin17CAnalysis. The C# updates the integer counters with Interlocked
// operations for its Parallel.For loops; the port runs the bootstrap loop SERIALLY (the estimator-
// port precedent), so plain `++` / `+=` reproduce the same final counts -- no atomics needed.
//
// v2.0.1 UPDATE (@ 0d478ef):
//   * Internal attempted counter renamed to `attempted_realizations_` (records data realizations
//     drawn across all retries, -1 = "not recorded" sentinel).
//   * `attempted_replicates()` returns `total_replicates_ > 0 ? total_replicates_ :
//     std::max(0, attempted_realizations_)` so rates (valid_replicates, failure_rate,
//     average_retries, average_function_evaluations) are per requested replicate.
//   * Added `attempted_realizations()` (`attempted_realizations_ >= 0 ? attempted_realizations_ :
//     attempted_replicates()`).
//   * Added `bound_repairs()`, `bound_repair_rate()` (over `total_replicates_`), and
//     `increment_bound_repair()`.
//   * `record_gmm_status()` routes `OptimizationStatus::LineSearchFailed` into
//     `status_failure_count_` alongside `OptimizationStatus::Failure`.
//
// NAMING: the analyses layer uses snake_case members/accessors (mirroring Bulletin17CAnalysis),
// so the C# PascalCase properties become snake_case here (`TotalReplicates` -> total_replicates()
// / set_total_replicates(), `IncrementFailed()` -> increment_failed(), etc.). Derived rate
// accessors guard division by zero identically to the C#.
//
// SKIPPED C# surface:
//   * ToXElement / FromXElement -- XML (de)serialization, dropped project-wide.
//   * Phase1Time / Phase2Time / Phase3Time (TimeSpan) + Stopwatch plumbing -- run-lifecycle timing.
//   * Interlocked atomics -- collapse to plain increments under the serial port.
#pragma once

#include <algorithm>

#include "corehydro/numerics/math/optimization/support/optimization_status.hpp"

namespace corehydro::analyses {

class BootstrapDiagnostics {
   public:
    using OptimizationStatus = corehydro::numerics::math::optimization::OptimizationStatus;

    // --- Counters (C# properties) ----------------------------------------------------------

    // C# `TotalReplicates` (settable): total bootstrap replicates requested.
    int total_replicates() const { return total_replicates_; }
    void set_total_replicates(int value) { total_replicates_ = value; }

    // C# `AttemptedReplicates`: number of requested replicates whose refit was attempted.
    // Every requested replicate is attempted, so this equals total_replicates() whenever
    // recorded; falls back to max(0, attempted_realizations_) when total_replicates_ is 0.
    int attempted_replicates() const {
        return total_replicates_ > 0 ? total_replicates_ : std::max(0, attempted_realizations_);
    }

    // C# `AttemptedRealizations`: total bootstrap data realizations drawn across all replicates,
    // including retries. Falls back to attempted_replicates() when not explicitly recorded (-1).
    int attempted_realizations() const {
        return attempted_realizations_ >= 0 ? attempted_realizations_ : attempted_replicates();
    }

    // C# `FailedReplicates`: requested replicates whose phase-one refit exhausted every retry
    // and was substituted with the fitted parent parameters.
    int failed_replicates() const { return failed_replicates_; }

    // C# `ValidReplicates`: max(0, attempted_replicates() - failed_replicates_).
    int valid_replicates() const {
        return std::max(0, attempted_replicates() - failed_replicates_);
    }

    // C# `RetainedReplicates` (get/set): the number of refit parameter sets actually delivered
    // to the results. Falls back to valid_replicates() when never explicitly set (-1 sentinel).
    int retained_replicates() const {
        return retained_replicates_ >= 0 ? retained_replicates_ : valid_replicates();
    }
    void set_retained_replicates(int value) { retained_replicates_ = value; }

    // C# `BoundRepairs`: pivot draws whose inverse-linked parameters were repaired to the model
    // bounds (pivot bootstrap only).
    int bound_repairs() const { return bound_repairs_; }

    // C# `BoundRepairRate`: bound repairs / total_replicates (0 when no replicates).
    double bound_repair_rate() const {
        return total_replicates_ > 0
                   ? static_cast<double>(bound_repairs_) / total_replicates_
                   : 0.0;
    }

    // C# `FailureRate`: failed / attempted_replicates (0 when no attempts).
    double failure_rate() const {
        int attempted = attempted_replicates();
        return attempted > 0 ? static_cast<double>(failed_replicates_) / attempted : 0.0;
    }

    // C# `TotalRetries`: cumulative retry attempts across all replicates.
    int total_retries() const { return total_retries_; }

    // C# `AverageRetries`: retries / attempted_replicates (0 when no attempts).
    double average_retries() const {
        int attempted = attempted_replicates();
        return attempted > 0 ? static_cast<double>(total_retries_) / attempted : 0.0;
    }

    // C# `TotalFunctionEvaluations`: cumulative GMM function evaluations across all replicates.
    int total_function_evaluations() const { return total_function_evaluations_; }

    // C# `AverageFunctionEvaluations`: function evaluations / attempted_replicates (0 when no
    // attempts).
    double average_function_evaluations() const {
        int attempted = attempted_replicates();
        return attempted > 0 ? static_cast<double>(total_function_evaluations_) / attempted
                             : 0.0;
    }

    // C# `TransformFailures`: pivot draws discarded because the link-space transform failed
    // (or repaired parameters failed domain validation), distinct from a z-limit clip.
    int transform_failures() const { return transform_failures_; }

    // C# `PivotRejections`: pivot draws whose standardized pivot was clipped at the z-limit
    // (pivot bootstrap only).
    int pivot_rejections() const { return pivot_rejections_; }

    // C# `PivotRejectionRate`: pivot z-limit clips / total_replicates (0 when no replicates).
    double pivot_rejection_rate() const {
        return total_replicates_ > 0
                   ? static_cast<double>(pivot_rejections_) / total_replicates_
                   : 0.0;
    }

    // C# `MahalanobisRejections`: retained for diagnostics compatibility (unused by v2.0.1).
    int mahalanobis_rejections() const { return mahalanobis_rejections_; }

    // C# `MahalanobisRejectionRate`: Mahalanobis rejections / total_replicates (0 when none).
    double mahalanobis_rejection_rate() const {
        return total_replicates_ > 0
                   ? static_cast<double>(mahalanobis_rejections_) / total_replicates_
                   : 0.0;
    }

    // C# `StatusSuccessCount` / `StatusMaximumIterationsCount` /
    // `StatusMaximumFunctionEvaluationsCount` / `StatusFailureCount` / `StatusNoneCount`:
    // distribution of terminal OptimizationStatus values across every replicate GMM start
    // candidate, recorded by record_gmm_status().
    int status_success_count() const { return status_success_count_; }
    int status_maximum_iterations_count() const { return status_maximum_iterations_count_; }
    int status_maximum_function_evaluations_count() const {
        return status_maximum_function_evaluations_count_;
    }
    int status_failure_count() const { return status_failure_count_; }
    int status_none_count() const { return status_none_count_; }

    // C# `OptimizerFallbacks`: cumulative count of GMM optimization passes that fell back from
    // BFGS to Nelder-Mead.
    int optimizer_fallbacks() const { return optimizer_fallbacks_; }

    // --- Mutators (plain increments under the serial port) ---------------------------------

    // C# `IncrementFailed()`.
    void increment_failed() { ++failed_replicates_; }

    // C# `IncrementAttempted()`: records one bootstrap data realization (initial or retry).
    void increment_attempted() {
        if (attempted_realizations_ < 0) attempted_realizations_ = 0;
        ++attempted_realizations_;
    }

    // C# `IncrementBoundRepair()`: records one pivot draw repaired to the model bounds.
    void increment_bound_repair() { ++bound_repairs_; }

    // C# `AddOptimizerFallbacks(int)`.
    void add_optimizer_fallbacks(int count) {
        if (count > 0) optimizer_fallbacks_ += count;
    }

    // C# `IncrementTransformFailure()`.
    void increment_transform_failure() { ++transform_failures_; }

    // C# `RecordGMMStatus(OptimizationStatus)`: routes each terminal optimizer status to its
    // counter; Failure and LineSearchFailed both increment status_failure_count_.
    void record_gmm_status(OptimizationStatus status) {
        switch (status) {
            case OptimizationStatus::Success:
                ++status_success_count_;
                break;
            case OptimizationStatus::MaximumIterationsReached:
                ++status_maximum_iterations_count_;
                break;
            case OptimizationStatus::MaximumFunctionEvaluationsReached:
                ++status_maximum_function_evaluations_count_;
                break;
            case OptimizationStatus::Failure:
            case OptimizationStatus::LineSearchFailed:
                ++status_failure_count_;
                break;
            default:
                ++status_none_count_;
                break;
        }
    }

    // C# `AddRetries(int)`.
    void add_retries(int count) { total_retries_ += count; }

    // C# `AddFunctionEvaluations(int)`.
    void add_function_evaluations(int count) { total_function_evaluations_ += count; }

    // C# `IncrementPivotRejection()`.
    void increment_pivot_rejection() { ++pivot_rejections_; }

    // C# `IncrementMahalanobisRejection()`.
    void increment_mahalanobis_rejection() { ++mahalanobis_rejections_; }

   private:
    int total_replicates_ = 0;
    int attempted_realizations_ = -1;  // -1 = "not recorded" sentinel (C# default).
    int failed_replicates_ = 0;
    int bound_repairs_ = 0;
    int retained_replicates_ = -1;     // -1 = "not recorded" sentinel (C# default).
    int transform_failures_ = 0;
    int status_success_count_ = 0;
    int status_maximum_iterations_count_ = 0;
    int status_maximum_function_evaluations_count_ = 0;
    int status_failure_count_ = 0;
    int status_none_count_ = 0;
    int optimizer_fallbacks_ = 0;
    int total_retries_ = 0;
    int total_function_evaluations_ = 0;
    int pivot_rejections_ = 0;
    int mahalanobis_rejections_ = 0;
};

}  // namespace corehydro::analyses
