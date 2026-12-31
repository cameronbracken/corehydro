// ported from: Numerics/Distributions/Univariate/Base/DistributionSnapshot.cs @ f97fb00
//
// Captures the full bitwise mutable configuration state of a distribution and any nested
// child distributions (parameters plus non-parameter settings such as LogNormal/LP3 base,
// LnNormal physical-moment surface, CompetingRisks minimum_of_random_variables/dependency/
// prng_seed/correlation_matrix/transforms, Mixture zero-inflation/weights/transforms, and
// TruncatedDistribution bounds) via UnivariateDistributionBase::capture_snapshot_state().
#pragma once

#include <cstdint>
#include <optional>
#include <typeindex>
#include <typeinfo>
#include <vector>

#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"

namespace corehydro::numerics::distributions {

// Immutable bitwise state used to invalidate distribution caches. This is deliberately an
// internal comparison object, not a serialization format.
class DistributionSnapshot {
   public:
    static std::optional<DistributionSnapshot> try_capture(
        const UnivariateDistributionBase* distribution) {
        if (distribution == nullptr) return std::nullopt;
        DistributionSnapshot snapshot(std::type_index(typeid(*distribution)), distribution->type());
        std::vector<const UnivariateDistributionBase*> children;
        distribution->capture_snapshot_state(snapshot.scalar_bits_, children);
        snapshot.children_.reserve(children.size());
        for (const UnivariateDistributionBase* child : children) {
            auto child_snapshot = try_capture(child);
            if (!child_snapshot.has_value()) return std::nullopt;
            snapshot.children_.push_back(std::move(*child_snapshot));
        }
        return snapshot;
    }

    bool matches(const UnivariateDistributionBase* distribution) const {
        if (distribution == nullptr ||
            std::type_index(typeid(*distribution)) != runtime_type_ ||
            distribution->type() != type_) {
            return false;
        }
        std::vector<std::uint64_t> live_bits;
        std::vector<const UnivariateDistributionBase*> live_children;
        live_bits.reserve(scalar_bits_.size());
        live_children.reserve(children_.size());
        distribution->capture_snapshot_state(live_bits, live_children);
        if (live_bits != scalar_bits_ || live_children.size() != children_.size()) return false;
        for (std::size_t i = 0; i < children_.size(); ++i)
            if (!children_[i].matches(live_children[i])) return false;
        return true;
    }

   private:
    DistributionSnapshot(std::type_index runtime_type, UnivariateDistributionType type)
        : runtime_type_(runtime_type), type_(type) {}

    std::type_index runtime_type_;
    UnivariateDistributionType type_;
    std::vector<std::uint64_t> scalar_bits_;
    std::vector<DistributionSnapshot> children_;
};

}  // namespace corehydro::numerics::distributions
