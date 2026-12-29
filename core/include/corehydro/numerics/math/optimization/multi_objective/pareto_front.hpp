// ported from: Numerics/Mathematics/Optimization/MultiObjective/ParetoFront.cs @ f97fb00
//
// Pareto-front utilities for multi-objective optimization (all objectives minimized):
//   - dominates
//   - non_dominated_sort / non_dominated_indices
//   - crowding_distance (full front or indexed into a population)
//   - hypervolume (1D, 2D sweep, 3D Beume staircase sweep, d >= 4 WFG recursion)
//   - generational_distance (GD) and inverted_generational_distance (IGD)
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::math::optimization {

class ParetoFront {
   public:
    // Determines whether point `a` Pareto dominates point `b` (minimization).
    static bool dominates(const std::vector<double>& a, const std::vector<double>& b) {
        if (a.empty()) throw std::invalid_argument("A point must have at least one objective.");
        if (a.size() != b.size())
            throw std::invalid_argument("The points must have the same number of objectives.");
        for (std::size_t k = 0; k < a.size(); ++k) {
            if (std::isnan(a[k])) throw std::invalid_argument("Objective values cannot be NaN.");
            if (std::isnan(b[k])) throw std::invalid_argument("Objective values cannot be NaN.");
        }
        bool strict = false;
        for (std::size_t k = 0; k < a.size(); ++k) {
            if (a[k] > b[k]) return false;
            if (a[k] < b[k]) strict = true;
        }
        return strict;
    }

    // Sorts points into non-dominated fronts (minimization), front 0 first, indices ascending.
    static std::vector<std::vector<int>> non_dominated_sort(
        const std::vector<std::vector<double>>& points) {
        int n = 0, m = 0;
        std::vector<double> data = flatten(points, false, n, m);
        return sort_flat(data, n, m);
    }

    // Returns the ascending indices of the non-dominated points (front 0).
    static std::vector<int> non_dominated_indices(const std::vector<std::vector<double>>& points) {
        int n = 0, m = 0;
        std::vector<double> data = flatten(points, false, n, m);
        return first_front_flat(data, n, m);
    }

    // Computes the crowding distance of every point of one front (Deb et al. 2002).
    static std::vector<double> crowding_distance(const std::vector<std::vector<double>>& front) {
        int n = 0, m = 0;
        std::vector<double> data = flatten(front, true, n, m);
        return crowding_flat(data, n, m);
    }

    // Computes the crowding distance of one front given by indices into a population.
    // Only the referenced rows are read and validated.
    static std::vector<double> crowding_distance(const std::vector<std::vector<double>>& points,
                                                 const std::vector<int>& front_indices) {
        std::vector<std::vector<double>> rows;
        rows.reserve(front_indices.size());
        for (int idx : front_indices) {
            if (idx < 0 || idx >= static_cast<int>(points.size()))
                throw std::out_of_range("A front index is outside the population.");
            rows.push_back(points[static_cast<std::size_t>(idx)]);
        }
        int n = 0, m = 0;
        std::vector<double> data = flatten(rows, true, n, m);
        return crowding_flat(data, n, m);
    }

    // Computes the exact hypervolume dominated by `points` and bounded by `reference_point`.
    static double hypervolume(const std::vector<std::vector<double>>& points,
                              const std::vector<double>& reference_point) {
        int n = 0, m = 0;
        std::vector<double> data = flatten(points, true, n, m);
        return hypervolume_flat(data, n, m, reference_point);
    }

    // Computes the generational distance (GD): mean over approximation points of Euclidean
    // distance to the nearest reference-front point.
    static double generational_distance(const std::vector<std::vector<double>>& approximation,
                                        const std::vector<std::vector<double>>& reference_front) {
        int na = 0, ma = 0, nz = 0, mz = 0;
        std::vector<double> a = flatten(approximation, true, na, ma);
        std::vector<double> z = flatten(reference_front, true, nz, mz);
        check_indicator_sets(na, ma, nz, mz);
        return mean_nearest_distance(a, na, z, nz, ma);
    }

    // Computes the inverted generational distance (IGD): mean over reference-front points of
    // Euclidean distance to the nearest approximation point.
    static double inverted_generational_distance(
        const std::vector<std::vector<double>>& approximation,
        const std::vector<std::vector<double>>& reference_front) {
        int na = 0, ma = 0, nz = 0, mz = 0;
        std::vector<double> a = flatten(approximation, true, na, ma);
        std::vector<double> z = flatten(reference_front, true, nz, mz);
        check_indicator_sets(na, ma, nz, mz);
        return mean_nearest_distance(z, nz, a, na, ma);
    }

   private:
    class Staircase {
       public:
        Staircase() : x_(4, 0.0), y_(4, 0.0), z_(4, 0.0) {}

        bool dominates(double x, double y, double z) const {
            int lo = 0, hi = count_;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (y_[static_cast<std::size_t>(mid)] <= y)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            int e = lo - 1;
            if (e < 0 || z_[static_cast<std::size_t>(e)] > z) return false;
            if (z_[static_cast<std::size_t>(e)] < z || y_[static_cast<std::size_t>(e)] < y)
                return true;
            return x_[static_cast<std::size_t>(e)] < x;
        }

        void insert(double x, double y, double z) {
            int lo = 0, hi = count_;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (y_[static_cast<std::size_t>(mid)] < y)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            int pos = lo;
            if (pos > 0 && z_[static_cast<std::size_t>(pos - 1)] <= z) return;
            if (pos < count_ && y_[static_cast<std::size_t>(pos)] == y &&
                z_[static_cast<std::size_t>(pos)] <= z)
                return;
            int end = pos;
            while (end < count_ && z_[static_cast<std::size_t>(end)] >= z) ++end;
            int shift = end - pos - 1;
            if (shift < 0 && count_ == static_cast<int>(y_.size())) {
                std::size_t cap = static_cast<std::size_t>(2 * count_);
                x_.resize(cap);
                y_.resize(cap);
                z_.resize(cap);
            }
            if (shift < 0) {
                // Inserting one element at pos (end == pos): shift [end, count_) right by 1.
                std::copy_backward(x_.begin() + end, x_.begin() + count_,
                                   x_.begin() + count_ + 1);
                std::copy_backward(y_.begin() + end, y_.begin() + count_,
                                   y_.begin() + count_ + 1);
                std::copy_backward(z_.begin() + end, z_.begin() + count_,
                                   z_.begin() + count_ + 1);
                count_ += 1;
            } else if (shift > 0) {
                // Removing `shift` entries: shift [end, count_) left to pos + 1.
                std::copy(x_.begin() + end, x_.begin() + count_, x_.begin() + pos + 1);
                std::copy(y_.begin() + end, y_.begin() + count_, y_.begin() + pos + 1);
                std::copy(z_.begin() + end, z_.begin() + count_, z_.begin() + pos + 1);
                count_ -= shift;
            }
            x_[static_cast<std::size_t>(pos)] = x;
            y_[static_cast<std::size_t>(pos)] = y;
            z_[static_cast<std::size_t>(pos)] = z;
        }

       private:
        std::vector<double> x_;
        std::vector<double> y_;
        std::vector<double> z_;
        int count_ = 0;
    };

    static void check_value(double v, bool require_finite) {
        if (std::isnan(v)) throw std::invalid_argument("Objective values cannot be NaN.");
        if (require_finite && std::isinf(v))
            throw std::invalid_argument("Objective values must be finite.");
    }

    static std::vector<double> flatten(const std::vector<std::vector<double>>& points,
                                       bool require_finite, int& n, int& m) {
        n = static_cast<int>(points.size());
        m = 0;
        if (n == 0) return {};
        m = static_cast<int>(points[0].size());
        if (m == 0) throw std::invalid_argument("Each point must have at least one objective.");
        std::vector<double> data(static_cast<std::size_t>(n) * static_cast<std::size_t>(m));
        for (int i = 0; i < n; ++i) {
            const auto& row = points[static_cast<std::size_t>(i)];
            if (static_cast<int>(row.size()) != m)
                throw std::invalid_argument(
                    "Every point must have the same number of objectives.");
            for (int k = 0; k < m; ++k) {
                double v = row[static_cast<std::size_t>(k)];
                check_value(v, require_finite);
                data[static_cast<std::size_t>(i) * static_cast<std::size_t>(m) +
                     static_cast<std::size_t>(k)] = v;
            }
        }
        return data;
    }

    static void stable_sort_by_key(std::vector<double>& keys, std::vector<int>& items) {
        const std::size_t n = keys.size();
        std::vector<std::pair<double, int>> pairs(n);
        for (std::size_t i = 0; i < n; ++i) pairs[i] = {keys[i], items[i]};
        std::sort(pairs.begin(), pairs.end(), [](const auto& p, const auto& q) {
            if (p.first != q.first) return p.first < q.first;
            return p.second < q.second;
        });
        for (std::size_t i = 0; i < n; ++i) {
            keys[i] = pairs[i].first;
            items[i] = pairs[i].second;
        }
    }

    static std::vector<int> lexicographic_order(const std::vector<double>& data, int n, int m) {
        std::vector<int> order(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) order[static_cast<std::size_t>(i)] = i;
        if (m == 1) {
            std::vector<double> keys(data.begin(), data.begin() + n);
            stable_sort_by_key(keys, order);
            return order;
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            std::size_t ba = static_cast<std::size_t>(a) * static_cast<std::size_t>(m);
            std::size_t bb = static_cast<std::size_t>(b) * static_cast<std::size_t>(m);
            for (int k = 0; k < m; ++k) {
                double x = data[ba + static_cast<std::size_t>(k)];
                double y = data[bb + static_cast<std::size_t>(k)];
                if (x < y) return true;
                if (x > y) return false;
            }
            return a < b;
        });
        return order;
    }

    static int ranks_three(const std::vector<double>& data, int n, const std::vector<int>& order,
                           std::vector<int>& rank) {
        std::vector<Staircase> stairs;
        for (int i = 0; i < n; ++i) {
            int p = order[static_cast<std::size_t>(i)];
            std::size_t bp = static_cast<std::size_t>(3 * p);
            double x = data[bp], y = data[bp + 1], z = data[bp + 2];
            int lo = 0, hi = static_cast<int>(stairs.size());
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (stairs[static_cast<std::size_t>(mid)].dominates(x, y, z))
                    lo = mid + 1;
                else
                    hi = mid;
            }
            if (lo == static_cast<int>(stairs.size())) stairs.emplace_back();
            stairs[static_cast<std::size_t>(lo)].insert(x, y, z);
            rank[static_cast<std::size_t>(p)] = lo;
        }
        return static_cast<int>(stairs.size());
    }

    static std::vector<int> ranks_flat(const std::vector<double>& data, int n, int m,
                                       int& front_count) {
        std::vector<int> rank(static_cast<std::size_t>(n), 0);
        front_count = 0;
        if (n == 0) return rank;
        std::vector<int> order = lexicographic_order(data, n, m);
        if (m == 1) {
            int r = 0;
            rank[static_cast<std::size_t>(order[0])] = 0;
            for (int i = 1; i < n; ++i) {
                if (data[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])] >
                    data[static_cast<std::size_t>(order[static_cast<std::size_t>(i - 1)])])
                    ++r;
                rank[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])] = r;
            }
            front_count = r + 1;
        } else if (m == 2) {
            std::vector<double> last_x(static_cast<std::size_t>(n), 0.0);
            std::vector<double> last_y(static_cast<std::size_t>(n), 0.0);
            for (int i = 0; i < n; ++i) {
                int p = order[static_cast<std::size_t>(i)];
                double x = data[static_cast<std::size_t>(2 * p)];
                double y = data[static_cast<std::size_t>(2 * p + 1)];
                int lo = 0, hi = front_count;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    std::size_t um = static_cast<std::size_t>(mid);
                    bool dominated = last_y[um] < y || (last_y[um] == y && last_x[um] < x);
                    if (dominated)
                        lo = mid + 1;
                    else
                        hi = mid;
                }
                rank[static_cast<std::size_t>(p)] = lo;
                last_x[static_cast<std::size_t>(lo)] = x;
                last_y[static_cast<std::size_t>(lo)] = y;
                if (lo == front_count) ++front_count;
            }
        } else if (m == 3) {
            front_count = ranks_three(data, n, order, rank);
        } else {
            const std::size_t um = static_cast<std::size_t>(m);
            std::vector<double> sorted(static_cast<std::size_t>(n) * um);
            for (int i = 0; i < n; ++i) {
                std::copy_n(data.begin() + static_cast<std::ptrdiff_t>(
                                               static_cast<std::size_t>(
                                                   order[static_cast<std::size_t>(i)]) *
                                               um),
                            um,
                            sorted.begin() +
                                static_cast<std::ptrdiff_t>(static_cast<std::size_t>(i) * um));
            }
            std::vector<int> sorted_rank(static_cast<std::size_t>(n), 0);
            for (int i = 0; i < n; ++i) {
                int r = 0;
                std::size_t bi = static_cast<std::size_t>(i) * um;
                for (int j = 0; j < i; ++j) {
                    if (sorted_rank[static_cast<std::size_t>(j)] < r) continue;
                    std::size_t bj = static_cast<std::size_t>(j) * um;
                    bool weak = true, strict = false;
                    for (int k = 0; k < m; ++k) {
                        double aj = sorted[bj + static_cast<std::size_t>(k)];
                        double ai = sorted[bi + static_cast<std::size_t>(k)];
                        if (aj > ai) {
                            weak = false;
                            break;
                        }
                        if (aj < ai) strict = true;
                    }
                    if (weak && strict) r = sorted_rank[static_cast<std::size_t>(j)] + 1;
                }
                sorted_rank[static_cast<std::size_t>(i)] = r;
                rank[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])] = r;
                if (r + 1 > front_count) front_count = r + 1;
            }
        }
        return rank;
    }

    static std::vector<std::vector<int>> sort_flat(const std::vector<double>& data, int n, int m) {
        int front_count = 0;
        std::vector<int> rank = ranks_flat(data, n, m, front_count);
        std::vector<std::vector<int>> fronts(static_cast<std::size_t>(front_count));
        for (int i = 0; i < n; ++i)
            fronts[static_cast<std::size_t>(rank[static_cast<std::size_t>(i)])].push_back(i);
        return fronts;
    }

    static std::vector<int> first_front_flat(const std::vector<double>& data, int n, int m) {
        if (n == 0) return {};
        std::vector<int> order = lexicographic_order(data, n, m);
        std::vector<int> kept;
        std::vector<std::uint8_t> is_first(static_cast<std::size_t>(n), 0);
        const std::size_t um = static_cast<std::size_t>(m);
        for (int i = 0; i < n; ++i) {
            int p = order[static_cast<std::size_t>(i)];
            std::size_t bp = static_cast<std::size_t>(p) * um;
            bool dominated = false;
            for (std::size_t t = 0; t < kept.size() && !dominated; ++t) {
                std::size_t bq = static_cast<std::size_t>(kept[t]) * um;
                bool weak = true, strict = false;
                for (int k = 0; k < m; ++k) {
                    double aq = data[bq + static_cast<std::size_t>(k)];
                    double ap = data[bp + static_cast<std::size_t>(k)];
                    if (aq > ap) {
                        weak = false;
                        break;
                    }
                    if (aq < ap) strict = true;
                }
                dominated = weak && strict;
            }
            if (!dominated) {
                kept.push_back(p);
                is_first[static_cast<std::size_t>(p)] = 1;
            }
        }
        std::vector<int> result;
        result.reserve(kept.size());
        for (int i = 0; i < n; ++i)
            if (is_first[static_cast<std::size_t>(i)] != 0) result.push_back(i);
        return result;
    }

    static std::vector<double> crowding_flat(const std::vector<double>& data, int n, int m) {
        std::vector<double> cd(static_cast<std::size_t>(n), 0.0);
        if (n <= 2) {
            std::fill(cd.begin(), cd.end(), std::numeric_limits<double>::infinity());
            return cd;
        }
        std::vector<int> idx(static_cast<std::size_t>(n));
        std::vector<double> keys(static_cast<std::size_t>(n));
        const std::size_t um = static_cast<std::size_t>(m);
        for (int k = 0; k < m; ++k) {
            for (int i = 0; i < n; ++i) {
                idx[static_cast<std::size_t>(i)] = i;
                keys[static_cast<std::size_t>(i)] =
                    data[static_cast<std::size_t>(i) * um + static_cast<std::size_t>(k)];
            }
            stable_sort_by_key(keys, idx);
            double range = keys[static_cast<std::size_t>(n - 1)] - keys[0];
            if (range == 0.0) continue;
            cd[static_cast<std::size_t>(idx[0])] = std::numeric_limits<double>::infinity();
            cd[static_cast<std::size_t>(idx[static_cast<std::size_t>(n - 1)])] =
                std::numeric_limits<double>::infinity();
            for (int i = 1; i < n - 1; ++i) {
                std::size_t ui = static_cast<std::size_t>(i);
                cd[static_cast<std::size_t>(idx[ui])] += (keys[ui + 1] - keys[ui - 1]) / range;
            }
        }
        return cd;
    }

    static double hypervolume_flat(const std::vector<double>& data, int n, int m,
                                   const std::vector<double>& reference_point) {
        if (n > 0 && static_cast<int>(reference_point.size()) != m)
            throw std::invalid_argument(
                "The reference point must have one value per objective.");
        for (double rk : reference_point) {
            if (!is_finite(rk))
                throw std::invalid_argument("The reference point must be finite.");
        }
        if (n == 0) return 0.0;
        const std::size_t um = static_cast<std::size_t>(m);
        std::vector<double> kept(static_cast<std::size_t>(n) * um);
        int c = 0;
        for (int i = 0; i < n; ++i) {
            bool inside = true;
            std::size_t bi = static_cast<std::size_t>(i) * um;
            for (int k = 0; k < m; ++k) {
                if (!(data[bi + static_cast<std::size_t>(k)] <
                      reference_point[static_cast<std::size_t>(k)])) {
                    inside = false;
                    break;
                }
            }
            if (inside) {
                std::copy_n(data.begin() + static_cast<std::ptrdiff_t>(bi), um,
                            kept.begin() +
                                static_cast<std::ptrdiff_t>(static_cast<std::size_t>(c) * um));
                ++c;
            }
        }
        if (c == 0) return 0.0;
        return hv_recursive(kept, c, m, reference_point);
    }

    static int non_dominated_compact(std::vector<double>& pts, int n, int d,
                                     std::vector<std::uint8_t>& removed) {
        std::fill_n(removed.begin(), n, static_cast<std::uint8_t>(0));
        const std::size_t ud = static_cast<std::size_t>(d);
        for (int i = 0; i < n; ++i) {
            if (removed[static_cast<std::size_t>(i)] != 0) continue;
            std::size_t bi = static_cast<std::size_t>(i) * ud;
            for (int j = i + 1; j < n; ++j) {
                if (removed[static_cast<std::size_t>(j)] != 0) continue;
                std::size_t bj = static_cast<std::size_t>(j) * ud;
                bool i_leq = true, j_leq = true;
                for (int k = 0; k < d; ++k) {
                    double a = pts[bi + static_cast<std::size_t>(k)];
                    double b = pts[bj + static_cast<std::size_t>(k)];
                    if (a > b)
                        i_leq = false;
                    else if (a < b)
                        j_leq = false;
                    if (!i_leq && !j_leq) break;
                }
                if (i_leq)
                    removed[static_cast<std::size_t>(j)] = 1;
                else if (j_leq) {
                    removed[static_cast<std::size_t>(i)] = 1;
                    break;
                }
            }
        }
        int c = 0;
        for (int i = 0; i < n; ++i) {
            if (removed[static_cast<std::size_t>(i)] != 0) continue;
            if (c != i) {
                std::copy_n(pts.begin() + static_cast<std::ptrdiff_t>(
                                              static_cast<std::size_t>(i) * ud),
                            ud,
                            pts.begin() +
                                static_cast<std::ptrdiff_t>(static_cast<std::size_t>(c) * ud));
            }
            ++c;
        }
        return c;
    }

    static double hv2(const std::vector<double>& pts, int n, const std::vector<double>& r) {
        std::vector<std::pair<double, double>> xy(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            xy[static_cast<std::size_t>(i)] = {pts[static_cast<std::size_t>(2 * i)],
                                               pts[static_cast<std::size_t>(2 * i + 1)]};
        }
        std::sort(xy.begin(), xy.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        double area = 0.0, prev_y = r[1];
        int s = 0;
        while (s < n) {
            double xs = xy[static_cast<std::size_t>(s)].first;
            double ys = xy[static_cast<std::size_t>(s)].second;
            int e = s + 1;
            while (e < n && xy[static_cast<std::size_t>(e)].first == xs) {
                if (xy[static_cast<std::size_t>(e)].second < ys)
                    ys = xy[static_cast<std::size_t>(e)].second;
                ++e;
            }
            if (ys < prev_y) {
                area += (r[0] - xs) * (prev_y - ys);
                prev_y = ys;
            }
            s = e;
        }
        return area;
    }

    static double hv3(const std::vector<double>& pts, int n, const std::vector<double>& r) {
        std::vector<std::pair<double, int>> z_ord(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i)
            z_ord[static_cast<std::size_t>(i)] = {pts[static_cast<std::size_t>(3 * i + 2)], i};
        std::sort(z_ord.begin(), z_ord.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        std::vector<double> sx(static_cast<std::size_t>(n), 0.0);
        std::vector<double> sy(static_cast<std::size_t>(n), 0.0);
        int c = 0;
        double area = 0.0, volume = 0.0;
        for (int t = 0; t < n; ++t) {
            int p = z_ord[static_cast<std::size_t>(t)].second;
            double x = pts[static_cast<std::size_t>(3 * p)];
            double y = pts[static_cast<std::size_t>(3 * p + 1)];

            int lo = 0, hi = c;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (sx[static_cast<std::size_t>(mid)] < x)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            int pos = lo;
            bool dominated =
                (pos > 0 && sy[static_cast<std::size_t>(pos - 1)] <= y) ||
                (pos < c && sx[static_cast<std::size_t>(pos)] == x &&
                 sy[static_cast<std::size_t>(pos)] <= y);
            if (!dominated) {
                int end = pos;
                while (end < c && sy[static_cast<std::size_t>(end)] >= y) ++end;
                double cur_x = x;
                double cur_h = pos > 0 ? sy[static_cast<std::size_t>(pos - 1)] : r[1];
                double delta = 0.0;
                for (int k = pos; k < end; ++k) {
                    std::size_t uk = static_cast<std::size_t>(k);
                    delta += (sx[uk] - cur_x) * (cur_h - y);
                    cur_x = sx[uk];
                    cur_h = sy[uk];
                }
                double end_x = end < c ? sx[static_cast<std::size_t>(end)] : r[0];
                delta += (end_x - cur_x) * (cur_h - y);
                area += delta;

                int shift = end - pos - 1;
                if (shift < 0) {
                    std::copy_backward(sx.begin() + end, sx.begin() + c, sx.begin() + c + 1);
                    std::copy_backward(sy.begin() + end, sy.begin() + c, sy.begin() + c + 1);
                    c += 1;
                } else if (shift > 0) {
                    std::copy(sx.begin() + end, sx.begin() + c, sx.begin() + pos + 1);
                    std::copy(sy.begin() + end, sy.begin() + c, sy.begin() + pos + 1);
                    c -= shift;
                }
                sx[static_cast<std::size_t>(pos)] = x;
                sy[static_cast<std::size_t>(pos)] = y;
            }
            double z_next = t + 1 < n ? z_ord[static_cast<std::size_t>(t + 1)].first : r[2];
            volume += area * (z_next - z_ord[static_cast<std::size_t>(t)].first);
        }
        return volume;
    }

    static double hv_recursive(const std::vector<double>& pts, int n, int d,
                               const std::vector<double>& r) {
        if (n == 0) return 0.0;
        if (n == 1) {
            double v = 1.0;
            for (int k = 0; k < d; ++k)
                v *= r[static_cast<std::size_t>(k)] - pts[static_cast<std::size_t>(k)];
            return v;
        }
        if (d == 1) {
            double mn = pts[0];
            for (int i = 1; i < n; ++i)
                if (pts[static_cast<std::size_t>(i)] < mn) mn = pts[static_cast<std::size_t>(i)];
            return r[0] - mn;
        }
        if (d == 2) return hv2(pts, n, r);
        if (d == 3) return hv3(pts, n, r);

        const int last = d - 1;
        const std::size_t ud = static_cast<std::size_t>(d);
        std::vector<std::pair<double, int>> key_ord(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            key_ord[static_cast<std::size_t>(i)] = {
                pts[static_cast<std::size_t>(i) * ud + static_cast<std::size_t>(last)], i};
        }
        std::sort(key_ord.begin(), key_ord.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<double> sorted(static_cast<std::size_t>(n) * ud);
        for (int i = 0; i < n; ++i) {
            int src = key_ord[static_cast<std::size_t>(i)].second;
            std::copy_n(pts.begin() +
                            static_cast<std::ptrdiff_t>(static_cast<std::size_t>(src) * ud),
                        ud,
                        sorted.begin() +
                            static_cast<std::ptrdiff_t>(static_cast<std::size_t>(i) * ud));
        }

        const int dm = d - 1;
        const std::size_t udm = static_cast<std::size_t>(dm);
        std::vector<double> limit(static_cast<std::size_t>(n) * udm);
        std::vector<std::uint8_t> removed(static_cast<std::size_t>(n), 0);
        double volume = 0.0;
        for (int i = 0; i < n; ++i) {
            std::size_t bi = static_cast<std::size_t>(i) * ud;
            double height =
                r[static_cast<std::size_t>(last)] - sorted[bi + static_cast<std::size_t>(last)];
            double incl = 1.0;
            for (int k = 0; k < dm; ++k)
                incl *= r[static_cast<std::size_t>(k)] - sorted[bi + static_cast<std::size_t>(k)];
            for (int j = 0; j < i; ++j) {
                std::size_t bj = static_cast<std::size_t>(j) * ud;
                std::size_t lj = static_cast<std::size_t>(j) * udm;
                for (int k = 0; k < dm; ++k) {
                    std::size_t uk = static_cast<std::size_t>(k);
                    double q = sorted[bj + uk], p = sorted[bi + uk];
                    limit[lj + uk] = q > p ? q : p;
                }
            }
            int count = non_dominated_compact(limit, i, dm, removed);
            double excl = incl - hv_recursive(limit, count, dm, r);
            volume += height * excl;
        }
        return volume;
    }

    static void check_indicator_sets(int na, int ma, int nz, int mz) {
        if (na == 0)
            throw std::invalid_argument("The approximation set must contain at least one point.");
        if (nz == 0)
            throw std::invalid_argument("The reference front must contain at least one point.");
        if (ma != mz)
            throw std::invalid_argument(
                "The approximation set and reference front must have the same number of "
                "objectives.");
    }

    static double mean_nearest_distance(const std::vector<double>& from, int n_from,
                                        const std::vector<double>& to, int n_to, int m) {
        double sum = 0.0;
        const std::size_t um = static_cast<std::size_t>(m);
        for (int i = 0; i < n_from; ++i) {
            std::size_t bi = static_cast<std::size_t>(i) * um;
            double best = std::numeric_limits<double>::infinity();
            for (int j = 0; j < n_to; ++j) {
                std::size_t bj = static_cast<std::size_t>(j) * um;
                double s = 0.0;
                for (int k = 0; k < m && s < best; ++k) {
                    double diff = from[bi + static_cast<std::size_t>(k)] -
                                  to[bj + static_cast<std::size_t>(k)];
                    s += diff * diff;
                }
                if (s < best) best = s;
            }
            sum += std::sqrt(best);
        }
        return sum / static_cast<double>(n_from);
    }
};

}  // namespace corehydro::numerics::math::optimization
