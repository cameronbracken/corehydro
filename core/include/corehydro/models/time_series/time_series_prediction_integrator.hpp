// ported from: RMC-BestFit/src/RMC.BestFit/Models/TimeSeries/TimeSeriesPredictionIntegrator.cs @ 0d478ef
//
// Reconstructs conditional fitted and forecast levels from model-scale differences.
//
// Fitted values inside the training window condition on the observed lower-order state at the
// preceding raw time step. The first forecast uses the final observed training state; only
// subsequent forecasts use states reconstructed by earlier forecast steps.
#pragma once
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/numerics/data/time_series/time_series.hpp"

namespace corehydro::models::time_series_prediction_integrator {

namespace detail {

// Builds observed level and lower-order difference states for the training window.
// Position `i` at level `j` corresponds to raw index `i + j`.
inline std::vector<std::vector<double>> build_observed_states(
    const numerics::data::TimeSeries& transformed_levels, int training_steps, int order) {
    std::vector<std::vector<double>> states(static_cast<std::size_t>(order));
    states[0].resize(static_cast<std::size_t>(training_steps));
    for (int index = 0; index < training_steps; ++index)
        states[0][static_cast<std::size_t>(index)] = transformed_levels[index].value();

    for (int level = 1; level < order; ++level) {
        const std::vector<double>& previous = states[static_cast<std::size_t>(level - 1)];
        std::vector<double> current(previous.size() - 1);
        for (std::size_t index = 0; index < current.size(); ++index)
            current[index] = previous[index + 1] - previous[index];
        states[static_cast<std::size_t>(level)] = std::move(current);
    }

    return states;
}

}  // namespace detail

// Reconstructs transformed levels from highest-order fitted and forecast differences.
// Throws std::out_of_range if `order <= 0` or `training_steps` is outside [order, total_steps],
// and std::runtime_error if `transformed_levels` has fewer than `training_steps` observations.
inline std::vector<double> reconstruct_conditional_levels(
    const std::vector<double>& differences,
    const numerics::data::TimeSeries& transformed_levels, int training_steps, int order) {
    if (order <= 0)
        throw std::out_of_range("The differencing order must be positive.");

    int total_steps = static_cast<int>(differences.size()) + order;
    if (training_steps < order || training_steps > total_steps) {
        throw std::out_of_range("Training steps must be between the differencing order " +
                                std::to_string(order) + " and reconstructed length " +
                                std::to_string(total_steps) + ".");
    }
    if (transformed_levels.count() < training_steps) {
        throw std::runtime_error("At least " + std::to_string(training_steps) +
                                 " transformed observations are required to condition prediction "
                                 "reconstruction.");
    }

    std::vector<std::vector<double>> observed_states =
        detail::build_observed_states(transformed_levels, training_steps, order);
    std::vector<std::vector<double>> generated_states(
        static_cast<std::size_t>(order),
        std::vector<double>(static_cast<std::size_t>(total_steps), 0.0));

    std::vector<double> levels(static_cast<std::size_t>(total_steps), 0.0);
    for (int raw_index = 0; raw_index < order; ++raw_index)
        levels[static_cast<std::size_t>(raw_index)] =
            observed_states[0][static_cast<std::size_t>(raw_index)];

    for (int raw_index = order; raw_index < total_steps; ++raw_index) {
        double current_state = differences[static_cast<std::size_t>(raw_index - order)];
        int previous_raw_index = raw_index - 1;

        for (int level = order - 1; level >= 0; --level) {
            double previous_state =
                previous_raw_index < training_steps
                    ? observed_states[static_cast<std::size_t>(level)]
                                     [static_cast<std::size_t>(previous_raw_index - level)]
                    : generated_states[static_cast<std::size_t>(level)]
                                      [static_cast<std::size_t>(previous_raw_index)];
            current_state += previous_state;
            generated_states[static_cast<std::size_t>(level)]
                            [static_cast<std::size_t>(raw_index)] = current_state;
        }

        levels[static_cast<std::size_t>(raw_index)] = current_state;
    }

    return levels;
}

}  // namespace corehydro::models::time_series_prediction_integrator
