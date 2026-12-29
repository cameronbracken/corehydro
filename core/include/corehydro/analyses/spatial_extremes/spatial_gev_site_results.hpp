// ported from: RMC-BestFit/src/RMC.BestFit/Analyses/SpatialExtremes/SpatialGEVSiteResults.cs @ 0d478ef
//
// Plain result DTO: the GEV (location/scale/shape) parameters and quantile curves for a single site
// (or, when site_index == -1, an ungauged prediction location) produced by SpatialGEVAnalysis. Each
// field mirrors the C# property one-for-one (snake_case), value-initialized. The C# XML docs carry
// no numeric content and are dropped. The never-mutate rule is relaxed for this DTO (the analysis
// fills and, in InflatePosteriorCovariance / RunSpatialBootstrap, edits it in place, mirroring the
// mutable C# class).
//
// `SpatialGEVUncertaintyMethod` (defined in SpatialGEVAnalysis.cs in C#) lives here so this DTO
// header stays self-contained with no circular include against spatial_gev_analysis.hpp; both are
// in `namespace corehydro::analyses`.
#pragma once
#include <vector>

namespace corehydro::analyses {

// C# `SpatialGEVUncertaintyMethod` (SpatialGEVAnalysis.cs:24-56). Order + members governed by C#;
// the leading `BayesianPosterior` is the default.
enum class SpatialGEVUncertaintyMethod {
    BayesianPosterior,
    BayesianInflated,
    GodambeSandwich,
    SpatialBootstrap,
};

struct SpatialGEVSiteResults {
    // Site index (0-based). -1 indicates an ungauged (predicted) location (C# 34).
    int site_index = 0;

    // Uncertainty method that produced the interval bounds of this result (C# 40).
    SpatialGEVUncertaintyMethod uncertainty_method = SpatialGEVUncertaintyMethod::BayesianPosterior;

    // Site coordinates [X, Y] (C# 45).
    std::vector<double> coordinate;

    // GEV location parameter (xi): posterior mean + credible bounds (C# 48/53/58).
    double location_mean = 0.0;
    double location_lower = 0.0;
    double location_upper = 0.0;

    // GEV scale parameter (alpha): posterior mean + credible bounds (C# 67/72/77).
    double scale_mean = 0.0;
    double scale_lower = 0.0;
    double scale_upper = 0.0;

    // GEV shape parameter (kappa): posterior mean + credible bounds (C# 90/95/100).
    double shape_mean = 0.0;
    double shape_lower = 0.0;
    double shape_upper = 0.0;

    // Exceedance probabilities for the quantile curves (C# 108).
    std::vector<double> probabilities;

    // Quantiles at each probability: posterior mean, credible bounds, and point-estimate/mode
    // (C# 113/118/123/128).
    std::vector<double> quantile_mean;
    std::vector<double> quantile_lower;
    std::vector<double> quantile_upper;
    std::vector<double> quantile_mode;
};

}  // namespace corehydro::analyses
