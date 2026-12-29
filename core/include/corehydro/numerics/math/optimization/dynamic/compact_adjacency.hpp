// ported from: Numerics/Mathematics/Optimization/Dynamic/CompactAdjacency.cs @ f97fb00
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/math/optimization/dynamic/edge.hpp"

namespace corehydro::numerics::math::optimization {

// Stable compressed sparse row view over the network edges. Parallel arrays preserve original
// edge order within each node bucket, so relaxation and exact tie behavior match the list form.
// Weights are widened exactly from each edge's single-precision weight to double precision.
struct CompactAdjacency {
    int node_count = 0;
    std::vector<int> row_start;
    std::vector<int> from_node;
    std::vector<int> to_node;
    std::vector<double> weight;
    std::vector<int> edge_index;
    // Empty when built from caller-supplied incoming lists.
    std::vector<int> source_position;

    static CompactAdjacency from_edges(const std::vector<Edge>& edges, int node_count,
                                       bool group_by_end_node,
                                       const std::string& parameter_name);

    static CompactAdjacency from_incoming_lists(
        const std::vector<std::vector<Edge>>& edges_to_nodes, int node_count,
        const std::string& parameter_name);

    void overlay_weights(const std::vector<float>& positional_weights,
                         std::vector<double>& slot_weights) const {
        slot_weights.resize(source_position.size());
        for (std::size_t k = 0; k < source_position.size(); ++k) {
            slot_weights[k] = static_cast<double>(
                positional_weights[static_cast<std::size_t>(source_position[k])]);
        }
    }
};

}  // namespace corehydro::numerics::math::optimization
