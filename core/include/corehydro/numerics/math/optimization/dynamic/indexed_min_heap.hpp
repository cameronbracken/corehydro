// ported from: Numerics/Mathematics/Optimization/Dynamic/IndexedMinHeap.cs @ f97fb00
#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace corehydro::numerics::math::optimization {

// Fixed-capacity indexed min-heap for dense node identifiers in [0, capacity), using double
// weights and per-node last-weight storage so solvers can use the heap as their distance store.
// Bottom-up Floyd sift_down preserves exact pop order among equal weights.
class IndexedMinHeap {
   public:
    explicit IndexedMinHeap(int capacity)
        : heap_(static_cast<std::size_t>(capacity)),
          records_(static_cast<std::size_t>(capacity)) {
        reset_records();
    }

    int count() const { return count_; }

    int min_node() const { return heap_[0].node; }

    void clear() {
        count_ = 0;
        reset_records();
    }

    double weight_of(int node) const { return records_[static_cast<std::size_t>(node)].weight; }

    void add(int node, double weight) {
        if (count_ >= static_cast<int>(heap_.size()))
            throw std::runtime_error("Heap is full.");
        int slot = count_++;
        records_[static_cast<std::size_t>(node)].weight = weight;
        sift_up(slot, node, weight);
    }

    void remove_min(int& node, double& weight) {
        if (count_ == 0) throw std::runtime_error("Heap is empty.");
        Entry top = heap_[0];
        node = top.node;
        weight = top.weight;
        records_[static_cast<std::size_t>(node)].slot = -1;
        --count_;
        if (count_ > 0) {
            Entry last = heap_[static_cast<std::size_t>(count_)];
            sift_down(0, last.node, last.weight);
        }
    }

    // Backwards-compatible overload for callers passing float& (pre-v2.3.0 signature).
    void remove_min(int& node, float& weight) {
        double w = 0.0;
        remove_min(node, w);
        weight = static_cast<float>(w);
    }

    void decrease_key(int node, double weight) {
        NodeRecord& record = records_[static_cast<std::size_t>(node)];
        int slot = record.slot;
        if (slot < 0) {
            add(node, weight);
            return;
        }
        if (weight >= record.weight) return;
        record.weight = weight;
        sift_up(slot, node, weight);
    }

   private:
    struct Entry {
        double weight = 0.0;
        int node = 0;
    };

    struct NodeRecord {
        double weight = std::numeric_limits<double>::infinity();
        int slot = -1;
    };

    void reset_records() {
        for (NodeRecord& rec : records_) {
            rec.weight = std::numeric_limits<double>::infinity();
            rec.slot = -1;
        }
    }

    void sift_up(int slot, int node, double weight) {
        while (slot > 0) {
            int parent = (slot - 1) >> 1;
            Entry above = heap_[static_cast<std::size_t>(parent)];
            if (weight >= above.weight) break;
            heap_[static_cast<std::size_t>(slot)] = above;
            records_[static_cast<std::size_t>(above.node)].slot = slot;
            slot = parent;
        }
        heap_[static_cast<std::size_t>(slot)].weight = weight;
        heap_[static_cast<std::size_t>(slot)].node = node;
        records_[static_cast<std::size_t>(node)].slot = slot;
    }

    void sift_down(int slot, int node, double weight) {
        int hole = slot;
        while (true) {
            int left = 2 * hole + 1;
            if (left >= count_) break;
            int child = left;
            int right = left + 1;
            if (right < count_ &&
                heap_[static_cast<std::size_t>(right)].weight <
                    heap_[static_cast<std::size_t>(left)].weight)
                child = right;
            Entry below = heap_[static_cast<std::size_t>(child)];
            heap_[static_cast<std::size_t>(hole)] = below;
            records_[static_cast<std::size_t>(below.node)].slot = hole;
            hole = child;
        }
        while (hole > slot) {
            int parent = (hole - 1) >> 1;
            Entry above = heap_[static_cast<std::size_t>(parent)];
            if (above.weight < weight) break;
            heap_[static_cast<std::size_t>(hole)] = above;
            records_[static_cast<std::size_t>(above.node)].slot = hole;
            hole = parent;
        }
        heap_[static_cast<std::size_t>(hole)].weight = weight;
        heap_[static_cast<std::size_t>(hole)].node = node;
        records_[static_cast<std::size_t>(node)].slot = hole;
    }

    std::vector<Entry> heap_;
    std::vector<NodeRecord> records_;
    int count_ = 0;
};

}  // namespace corehydro::numerics::math::optimization
