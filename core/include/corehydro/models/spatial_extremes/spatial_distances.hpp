// ported from: RMC-BestFit/src/RMC.BestFit/Models/SpatialExtremes/SpatialDistances.cs @ 0d478ef
//
// Distance computations and coordinate validation for the SpatialGEV network under the supported
// SpatialDistanceMetric values. Cartesian delegates to corehydro::numerics::distance (planar
// Euclidean, matching C# Tools.Distance); Geodesic uses the haversine great-circle formula on a
// sphere of mean radius 6371.0088 km.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/models/spatial_extremes/spatial_distance_metric.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::models::spatial_extremes {

class SpatialDistances {
   public:
    SpatialDistances() = delete;

    // The mean Earth radius in kilometres used by the geodesic metric.
    static constexpr double kEarthRadiusKilometres = 6371.0088;

    // Computes the separation between two points under a distance metric:
    // planar Euclidean in the coordinate unit (Cartesian) or haversine kilometres (Geodesic).
    static double distance(SpatialDistanceMetric metric, double first1, double first2,
                           double second1, double second2) {
        if (metric == SpatialDistanceMetric::Geodesic) {
            return haversine(first1, first2, second1, second2);
        }
        return numerics::distance(first1, first2, second1, second2);
    }

    // Computes the great-circle distance in kilometres between two (latitude, longitude) points
    // in decimal degrees.
    static double haversine(double latitude1, double longitude1, double latitude2,
                            double longitude2) {
        const double phi1 = latitude1 * numerics::kPi / 180.0;
        const double phi2 = latitude2 * numerics::kPi / 180.0;
        const double delta_phi = (latitude2 - latitude1) * numerics::kPi / 180.0;
        const double delta_lambda = (longitude2 - longitude1) * numerics::kPi / 180.0;
        const double sin_phi = std::sin(delta_phi / 2.0);
        const double sin_lambda = std::sin(delta_lambda / 2.0);
        const double a =
            sin_phi * sin_phi + std::cos(phi1) * std::cos(phi2) * sin_lambda * sin_lambda;
        return 2.0 * kEarthRadiusKilometres * std::asin(std::min(1.0, std::sqrt(a)));
    }

    // Validates a coordinate matrix [points x 2] for a distance metric. Throws
    // std::invalid_argument when any row does not have 2 entries, any coordinate is non-finite,
    // or the geodesic metric receives |latitude| > 90 or |longitude| > 180.
    static void validate_coordinates(const std::vector<std::vector<double>>& coordinates,
                                     SpatialDistanceMetric metric,
                                     const std::string& param_name = "coordinates") {
        for (std::size_t i = 0; i < coordinates.size(); ++i) {
            if (coordinates[i].size() != 2) {
                throw std::invalid_argument(
                    "Coordinates must be an n×2 array: (X, Y) for the Cartesian metric or "
                    "(latitude, longitude) for the geodesic metric (" +
                    param_name + ").");
            }
            const double first = coordinates[i][0];
            const double second = coordinates[i][1];
            if (!numerics::is_finite(first) || !numerics::is_finite(second)) {
                throw std::invalid_argument("Coordinate " + std::to_string(i + 1) +
                                            " is not finite (" + param_name + ").");
            }
            if (metric == SpatialDistanceMetric::Geodesic &&
                (std::fabs(first) > 90.0 || std::fabs(second) > 180.0)) {
                throw std::invalid_argument(
                    "Coordinate " + std::to_string(i + 1) + " (" + std::to_string(first) + ", " +
                    std::to_string(second) +
                    ") is not a (latitude, longitude) pair in decimal degrees; the geodesic "
                    "metric requires |latitude| <= 90 and |longitude| <= 180 (" +
                    param_name + ").");
            }
        }
    }
};

}  // namespace corehydro::models::spatial_extremes
