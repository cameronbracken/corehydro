// ported from: RMC-BestFit/src/RMC.BestFit/Analyses/Support/PosteriorIndexResampler.cs @ 0d478ef
//
// Creates reproducible, independently randomized without-replacement posterior-index selections
// for analyses that combine separately fitted posterior sources (CoincidentFrequencyAnalysis and
// CompositeAnalysis). Each source row has length equal to the minimum source output count and
// draws without replacement from [0, source_output_counts[s]) sequentially from one
// MersenneTwister(seed).
#pragma once

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/utilities/extension_methods.hpp"

namespace corehydro::analyses {

struct PosteriorIndexResampler {
    static std::vector<std::vector<int>> create_random_indexes(
        const std::vector<int>& source_output_counts, int seed) {
        if (source_output_counts.empty()) {
            throw std::invalid_argument("At least one posterior source is required.");
        }
        if (seed < 0) {
            throw std::out_of_range("The posterior-resampling seed must be nonnegative.");
        }

        int output_count = std::numeric_limits<int>::max();
        for (std::size_t source_index = 0; source_index < source_output_counts.size();
             ++source_index) {
            int source_count = source_output_counts[source_index];
            if (source_count <= 0) {
                throw std::invalid_argument("Posterior source " +
                                            std::to_string(source_index + 1) +
                                            " must contain at least one retained output.");
            }
            output_count = std::min(output_count, source_count);
        }

        corehydro::numerics::sampling::MersenneTwister prng(seed);
        std::vector<std::vector<int>> random_indexes(source_output_counts.size());
        for (std::size_t source_index = 0; source_index < source_output_counts.size();
             ++source_index) {
            random_indexes[source_index] = corehydro::numerics::utilities::next_integers(
                prng, 0, source_output_counts[source_index], output_count, false);
        }

        return random_indexes;
    }
};

}  // namespace corehydro::analyses
