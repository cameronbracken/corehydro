// ported from: RMC-BestFit/src/RMC.BestFit/Models/TimeSeries/DefaultTrainingWindow.cs @ 0d478ef
//
// The default training window of the AR, MA, ARIMA, and ARIMAX models.
//
// A model with differencing order d and conditioning order K scores n = T - d - K steps of a
// T-step training window in its conditional likelihood: the first d raw steps are consumed by
// differencing and the next K steps only condition the recursion. With k estimated parameters
// (the scale included; a fitted transform exponent is preprocessing and not counted) the
// residual degrees of freedom are n - k. The default window leaves at least ten of them, which
// also guarantees at least ten fitted steps:
//
//   T_min = d + K + k + 10,  and  T = max(T_min, floor(0.8 * N))
//
// The window is not capped at N: a series shorter than T_min is too short for the model under
// the default settings, and validation reports it through exceeds_series_message(). Manual
// windows keep the models' own validation checks.
#pragma once
#include <algorithm>
#include <cmath>
#include <string>

namespace corehydro::models::default_training_window {

// The residual degrees of freedom the default window leaves after every estimated parameter.
inline constexpr int kMinimumResidualDegreesOfFreedom = 10;

// The share of the series the default window trains on when the series is long enough.
inline constexpr double kTrainingFraction = 0.8;

// Gets the smallest default training window for a model structure: d + K + k + 10.
inline int minimum_steps(int differencing_order, int conditioning_order, int parameter_count) {
    return differencing_order + conditioning_order + parameter_count +
           kMinimumResidualDegreesOfFreedom;
}

// Gets the default training window for a series and model structure:
// max(d + K + k + 10, floor(0.8 * N)), which exceeds N when the series is too short for the
// model (not capped at N).
inline int steps(int series_length, int differencing_order, int conditioning_order,
                 int parameter_count) {
    return std::max(minimum_steps(differencing_order, conditioning_order, parameter_count),
                    static_cast<int>(std::floor(kTrainingFraction * series_length)));
}

// Builds the validation error for a training window longer than the series.
inline std::string exceeds_series_message(bool use_default_window, int series_length,
                                          int differencing_order, int conditioning_order,
                                          int parameter_count) {
    const std::string length_error =
        "Error: Training time steps cannot exceed time series length.";
    if (!use_default_window) return length_error;

    int minimum = minimum_steps(differencing_order, conditioning_order, parameter_count);
    if (minimum <= series_length) {
        return length_error +
               " Turn Use Default Training Steps off and on to recompute the default window.";
    }

    return "Error: The time series has " + std::to_string(series_length) +
           " observations, but the default training window for this model "
           "needs at least " +
           std::to_string(minimum) + " training steps: " +
           std::to_string(kMinimumResidualDegreesOfFreedom) +
           " more fitted steps than its " + std::to_string(parameter_count) +
           " parameters, plus the conditioning order (" + std::to_string(conditioning_order) +
           ") and the differencing order (" + std::to_string(differencing_order) +
           "). Use a model with fewer parameters or a longer series.";
}

}  // namespace corehydro::models::default_training_window
