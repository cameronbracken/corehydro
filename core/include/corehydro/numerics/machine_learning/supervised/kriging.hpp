// ported from: Numerics/Machine Learning/Supervised/Kriging.cs @ f97fb00
//
// Simple, ordinary, and universal kriging with an isotropic variogram model (Spherical,
// Exponential, or Gaussian). Wraps GaussianProcessRegression with exact_nugget = true,
// signal_variance = partial_sill, noise_variance = nugget, and length_scale =
// (Gaussian ? range / sqrt(2) : range).
//
// References:
//   Isaaks, E. H., and Srivastava, R. M. (1989). An Introduction to Applied Geostatistics.
//   Oxford University Press.
//   Cressie, N. (1993). Statistics for Spatial Data, revised edition. Wiley.
//   Pebesma, E. J. (2004). Multivariable geostatistics in S: the gstat package. Computers
//   and Geosciences, 30(7), 683-691.
#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "corehydro/numerics/machine_learning/supervised/gaussian_process_regression.hpp"
#include "corehydro/numerics/machine_learning/support/gaussian_process_kernel.hpp"
#include "corehydro/numerics/machine_learning/support/variogram_model.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::machine_learning {

class Kriging {
   public:
    using DistanceFunction = GaussianProcessRegression::DistanceFunction;
    using PredictionResult = GaussianProcessRegression::PredictionResult;

    struct PointPrediction {
        double mean = 0.0;
        double variance = 0.0;
    };

    // Creates a kriging predictor using Euclidean distance between coordinates.
    Kriging(const math::linalg::Matrix& coordinates, const std::vector<double>& values,
            VariogramModel model, double nugget, double partial_sill, double range,
            KrigingType type = KrigingType::Ordinary, double mean = 0.0)
        : Kriging(coordinates, values, model, nugget, partial_sill, range, nullptr, type, mean) {}

    // Creates a kriging predictor using Euclidean distance between coordinates (Vector values).
    Kriging(const math::linalg::Matrix& coordinates, const math::linalg::Vector& values,
            VariogramModel model, double nugget, double partial_sill, double range,
            KrigingType type = KrigingType::Ordinary, double mean = 0.0)
        : Kriging(coordinates, values.to_array(), model, nugget, partial_sill, range, nullptr, type,
                  mean) {}

    // Creates a kriging predictor using an optional custom distance callback (null -> Euclidean).
    Kriging(const math::linalg::Matrix& coordinates, const math::linalg::Vector& values,
            VariogramModel model, double nugget, double partial_sill, double range,
            DistanceFunction distance, KrigingType type = KrigingType::Ordinary, double mean = 0.0)
        : Kriging(coordinates, values.to_array(), model, nugget, partial_sill, range,
                  std::move(distance), type, mean) {}

    // Creates a kriging predictor using an optional custom distance callback (null -> Euclidean).
    Kriging(const math::linalg::Matrix& coordinates, const std::vector<double>& values,
            VariogramModel model, double nugget, double partial_sill, double range,
            DistanceFunction distance, KrigingType type = KrigingType::Ordinary, double mean = 0.0)
        : process_(build_process(coordinates, values, model, nugget, partial_sill, range,
                                 std::move(distance), type, mean)),
          model_(model),
          type_(type),
          nugget_(nugget),
          partial_sill_(partial_sill),
          range_(range),
          known_mean_(type == KrigingType::Simple ? mean
                                                  : std::numeric_limits<double>::quiet_NaN()) {}

    // Gets the variogram model.
    VariogramModel model() const { return model_; }

    // Gets the kriging variant.
    KrigingType type() const { return type_; }

    // Gets the nugget c0.
    double nugget() const { return nugget_; }

    // Gets the partial sill c.
    double partial_sill() const { return partial_sill_; }

    // Gets the total sill c0 + c.
    double sill() const { return nugget_ + partial_sill_; }

    // Gets the range parameter a.
    double range() const { return range_; }

    // Gets the known mean of simple kriging, or NaN for the other variants.
    double known_mean() const { return known_mean_; }

    // Gets the number of observations.
    int sample_size() const { return process_.sample_size(); }

    // Gets the number of coordinate dimensions.
    int number_of_dimensions() const { return process_.number_of_features(); }

    // Gets the GLS trend coefficients: empty for Simple, [beta_0] for Ordinary,
    // [beta_0, beta_1, ..., beta_d] for Universal.
    std::vector<double> trend_coefficients() const { return process_.mean_coefficients(); }

    // Returns the semivariance gamma(h) of the variogram model (0 at h = 0).
    double semivariance(double h) const {
        if (!(h >= 0.0)) throw std::out_of_range("The distance must be non-negative.");
        return h == 0.0 ? 0.0 : sill() - covariance(h);
    }

    // Returns the covariance C(h) of the variogram model (total sill at h = 0).
    double covariance(double h) const {
        if (!(h >= 0.0)) throw std::out_of_range("The distance must be non-negative.");
        if (h == 0.0) return sill();
        const double r = h / range_;
        switch (model_) {
            case VariogramModel::Spherical:
                return r >= 1.0 ? 0.0 : partial_sill_ * (1.0 - r * (1.5 - 0.5 * r * r));
            case VariogramModel::Exponential:
                return partial_sill_ * std::exp(-r);
            case VariogramModel::Gaussian:
            default:
                return partial_sill_ * std::exp(-r * r);
        }
    }

    // Returns the kriging predictions for a Matrix of locations (one row per location).
    std::vector<double> predict(const math::linalg::Matrix& x) const {
        std::vector<double> mean = process_.predict(x);
        if (type_ == KrigingType::Simple) {
            for (double& v : mean) v += known_mean_;
        }
        return mean;
    }

    // Returns the kriging predictions and kriging variances for a Matrix of locations.
    PredictionResult predict_with_variance(const math::linalg::Matrix& x) const {
        PredictionResult res = process_.predict_with_variance(x, true);
        if (type_ == KrigingType::Simple) {
            for (double& v : res.mean) v += known_mean_;
        }
        return res;
    }

    // Returns the kriging prediction and kriging variance at a single location.
    PointPrediction predict_with_variance(const std::vector<double>& location) const {
        math::linalg::Matrix x(1, static_cast<int>(location.size()), location);
        PredictionResult res = predict_with_variance(x);
        return {res.mean[0], res.variance[0]};
    }

    // Returns the closed-form Dubrule (1983) leave-one-out cross-validation predictions and
    // kriging variances.
    PredictionResult cross_validate() const {
        PredictionResult res = process_.leave_one_out();
        if (type_ == KrigingType::Simple) {
            for (double& v : res.mean) v += known_mean_;
        }
        return res;
    }

   private:
    static bool is_valid_model(VariogramModel model) {
        return model == VariogramModel::Spherical || model == VariogramModel::Exponential ||
               model == VariogramModel::Gaussian;
    }

    static bool is_valid_type(KrigingType type) {
        return type == KrigingType::Simple || type == KrigingType::Ordinary ||
               type == KrigingType::Universal;
    }

    static GaussianProcessRegression build_process(const math::linalg::Matrix& coordinates,
                                                   const std::vector<double>& values,
                                                   VariogramModel model, double nugget,
                                                   double partial_sill, double range,
                                                   DistanceFunction distance, KrigingType type,
                                                   double mean) {
        if (!is_valid_model(model))
            throw std::out_of_range("The variogram model is not a defined value.");
        if (!is_valid_type(type))
            throw std::out_of_range("The kriging type is not a defined value.");
        if (!is_finite(nugget) || nugget < 0.0)
            throw std::out_of_range("The nugget must be non-negative and finite.");
        if (!is_finite(partial_sill) || partial_sill <= 0.0)
            throw std::out_of_range("The partial sill must be positive and finite.");
        if (!is_finite(range) || range <= 0.0)
            throw std::out_of_range("The range must be positive and finite.");
        if (type == KrigingType::Simple && !is_finite(mean))
            throw std::out_of_range("The known mean must be finite.");
        if (type == KrigingType::Universal && static_cast<bool>(distance))
            throw std::invalid_argument(
                "Universal kriging uses a trend in the coordinates and requires the Euclidean "
                "distance.");

        const int n = coordinates.number_of_rows();
        const int d = coordinates.number_of_columns();
        std::vector<double> x(static_cast<std::size_t>(n) * static_cast<std::size_t>(d));
        for (int i = 0; i < n; ++i) {
            const std::size_t off = static_cast<std::size_t>(i) * static_cast<std::size_t>(d);
            for (int j = 0; j < d; ++j) x[off + static_cast<std::size_t>(j)] = coordinates(i, j);
        }
        std::vector<double> y = values;
        if (type == KrigingType::Simple) {
            for (double& v : y) v -= mean;
        }

        const detail::CovarianceForm form =
            (model == VariogramModel::Spherical)
                ? detail::CovarianceForm::Spherical
                : (model == VariogramModel::Exponential
                       ? detail::CovarianceForm::Exponential
                       : detail::CovarianceForm::SquaredExponential);
        const GaussianProcessMean trend =
            (type == KrigingType::Simple)
                ? GaussianProcessMean::Zero
                : (type == KrigingType::Ordinary ? GaussianProcessMean::Constant
                                                 : GaussianProcessMean::Linear);
        // gstat's Gaussian model exp(-(h/a)^2) is squared exponential exp(-r^2/2) with ell = a/sqrt(2).
        const double length_scale =
            (model == VariogramModel::Gaussian) ? (range / std::sqrt(2.0)) : range;
        GaussianProcessRegression gp(std::move(x), n, d, std::move(y), form, trend,
                                     std::move(distance), true);
        gp.set_hyperparameters(partial_sill, {length_scale}, nugget);
        return gp;
    }

    GaussianProcessRegression process_;
    VariogramModel model_ = VariogramModel::Spherical;
    KrigingType type_ = KrigingType::Ordinary;
    double nugget_ = 0.0;
    double partial_sill_ = 0.0;
    double range_ = 0.0;
    double known_mean_ = std::numeric_limits<double>::quiet_NaN();
};

}  // namespace corehydro::numerics::machine_learning
