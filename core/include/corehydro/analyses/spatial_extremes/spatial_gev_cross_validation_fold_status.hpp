// ported from: RMC-BestFit/src/RMC.BestFit/Analyses/SpatialExtremes/SpatialGEVCrossValidationFoldStatus.cs @ 0d478ef
//
// Outcome of one leave-one-site-out cross-validation fold of SpatialGEVAnalysis.
// Enumerators and underlying integer values match C# one-for-one.
#pragma once

namespace corehydro::analyses {

enum class SpatialGEVCrossValidationFoldStatus {
    // The reduced training model was fitted and the held-out site was predicted and scored.
    Succeeded = 0,

    // The held-out site has no finite observation, so there is nothing to score.
    NoObservations = 1,

    // The reduced training model could not be built, was invalid, or its sampler did not
    // produce an estimate.
    FitFailed = 2,

    // The fold was fitted but the held-out prediction or its at-site comparison failed.
    PredictionFailed = 3,
};

}  // namespace corehydro::analyses
