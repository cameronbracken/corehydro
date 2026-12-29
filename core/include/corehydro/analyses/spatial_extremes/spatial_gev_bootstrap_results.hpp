// ported from: RMC-BestFit/src/RMC.BestFit/Analyses/SpatialExtremes/SpatialGEVBootstrapResults.cs @ 0d478ef
//
// Plain result DTO: replicate accounting for a temporal block-bootstrap run of SpatialGEVAnalysis.
// Each field mirrors the C# property one-for-one (snake_case), value-initialized; failed_replicates()
// mirrors the computed C# property `RequestedReplicates - SuccessfulReplicates`.
#pragma once
#include <string>

namespace corehydro::analyses {

struct SpatialGEVBootstrapResults {
    // Number of bootstrap replicates requested.
    int requested_replicates = 0;

    // Number of replicates whose MAP refit succeeded with finite results.
    int successful_replicates = 0;

    // Derived number of replicates that did not produce a usable refit.
    int failed_replicates() const { return requested_replicates - successful_replicates; }

    // Number of consecutive rows (years) per resampled block.
    int block_size = 0;

    // Pseudo-random seed of the resampling.
    int seed = 0;

    // Minimum fraction of successful replicates required to report intervals.
    double minimum_success_fraction = 0.0;

    // Description of the resampling scheme and the per-replicate estimator.
    std::string scheme;
};

}  // namespace corehydro::analyses
