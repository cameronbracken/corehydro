// ported from: RMC-BestFit/src/RMC.BestFit/Models/SpatialExtremes/SpatialDistanceMetric.cs @ 0d478ef
//
// The distance metric of a spatial GEV network: how site coordinates are converted into the
// separations that the correlation functions, latent-error covariances, and kriging use.
//   - Cartesian (0): planar Euclidean distance between projected (X, Y) coordinates in a common
//     linear unit (historical default; default correlation-range prior Uniform(eps, 500) is in
//     that unit).
//   - Geodesic (1): great-circle (haversine) distance in kilometres between (latitude, longitude)
//     coordinates in decimal degrees on a sphere of mean radius 6371.0088 km (range prior is in
//     kilometres; |latitude| > 90 or |longitude| > 180 is rejected).
#pragma once

namespace corehydro::models::spatial_extremes {

enum class SpatialDistanceMetric {
    Cartesian = 0,
    Geodesic = 1,
};

}  // namespace corehydro::models::spatial_extremes
