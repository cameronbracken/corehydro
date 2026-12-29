// ported from: Numerics/Mathematics/Linear Algebra/Support/TridiagonalKernel.cs @ f97fb00
//
// Element-wise kernels for Householder tridiagonalization (tred2) and implicit QL iterations
// (tql2) in EigenValueDecomposition, on flat row-major arrays. Serial C++17 port keeping
// each output element's exact IEEE operation sequence and order without .NET SIMD intrinsics
// or Parallel.For.
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

namespace corehydro::numerics::math::linalg {

class TridiagonalKernel {
   public:
    // Constants kept for parity with C# TridiagonalKernel.
    static constexpr int kColumnsPerTask = 64;
    static constexpr int kMaxTasks = 16;

    // Forms y[c] = sum_{m=0}^{len-1} coef[m] * M[m * ld + c] for c in [0, len), each sum
    // accumulated from zero over m in increasing order.
    static void column_sums(const std::vector<double>& m, int ld,
                            const std::vector<double>& coef,
                            std::vector<double>& y, int len) {
        if (len <= 0) return;
        std::fill_n(y.begin(), static_cast<std::size_t>(len), 0.0);
        for (int row = 0; row < len; ++row) {
            const double u = coef[static_cast<std::size_t>(row)];
            const int o = row * ld;
            for (int c = 0; c < len; ++c) {
                volatile double prod = m[static_cast<std::size_t>(o + c)] * u;
                y[static_cast<std::size_t>(c)] += prod;
            }
        }
    }

    // Applies the symmetric rank-two update of tred2 to one row segment:
    //   V[ov + k] -= a * x[k] + b * y[oy + k]  for k in [0, len).
    static void subtract_rank_two(std::vector<double>& v, int ov,
                                  double a, const std::vector<double>& x,
                                  double b, const std::vector<double>& y, int oy,
                                  int len) {
        for (int k = 0; k < len; ++k) {
            volatile double t1 = a * x[static_cast<std::size_t>(k)];
            volatile double t2 = b * y[static_cast<std::size_t>(oy + k)];
            v[static_cast<std::size_t>(ov + k)] -= (t1 + t2);
        }
    }

    // Adds a multiple of a vector to one row segment:
    //   T[o + k] = T[o + k] + g[k] * s  for k in [0, len).
    static void add_scaled(std::vector<double>& t, int o,
                           const std::vector<double>& g, double s, int len) {
        for (int k = 0; k < len; ++k) {
            volatile double prod = g[static_cast<std::size_t>(k)] * s;
            t[static_cast<std::size_t>(o + k)] += prod;
        }
    }

    // Writes the transpose of the n x n row-major matrix `source` to `target` (must not alias).
    static void transpose(const std::vector<double>& source,
                          std::vector<double>& target, int n) {
        constexpr int kBlock = 16;
        for (int i0 = 0; i0 < n; i0 += kBlock) {
            const int i1 = std::min(n, i0 + kBlock);
            for (int j0 = 0; j0 < n; j0 += kBlock) {
                const int j1 = std::min(n, j0 + kBlock);
                for (int i = i0; i < i1; ++i) {
                    for (int j = j0; j < j1; ++j) {
                        target[static_cast<std::size_t>(j * n + i)] =
                            source[static_cast<std::size_t>(i * n + j)];
                    }
                }
            }
        }
    }

    // Applies a log of QL sweeps to columns [c0, c1) of the rows of W, sweep by sweep in log
    // order. Sweep q holds rotations for i = last[q] - 1 down to first[q]. Each rotation
    // replaces rows i and i + 1 by:
    //   row(i + 1) <- s * row(i) + c * row(i + 1)
    //   row(i)     <- c * row(i) - s * row(i + 1)
    static void apply_sweeps(std::vector<double>& w, int n,
                             const std::vector<double>& cosines,
                             const std::vector<double>& sines,
                             const std::vector<int>& first,
                             const std::vector<int>& last,
                             int sweeps, int c0, int c1) {
        if (sweeps <= 0 || c0 >= c1) return;
        constexpr int kColBlock = 16;
        int k = c0;
        for (; k + kColBlock <= c1; k += kColBlock) {
            int pos = 0;
            double y[kColBlock];
            for (int q = 0; q < sweeps; ++q) {
                const int l = first[static_cast<std::size_t>(q)];
                const int m = last[static_cast<std::size_t>(q)];
                int o = m * n + k;
                for (int j = 0; j < kColBlock; ++j) {
                    y[j] = w[static_cast<std::size_t>(o + j)];
                }
                for (int i = m - 1; i >= l; --i, ++pos) {
                    const double c = cosines[static_cast<std::size_t>(pos)];
                    const double s = sines[static_cast<std::size_t>(pos)];
                    const int a = o - n;
                    for (int j = 0; j < kColBlock; ++j) {
                        const double x = w[static_cast<std::size_t>(a + j)];
                        volatile double sx = s * x;
                        volatile double cy = c * y[j];
                        w[static_cast<std::size_t>(o + j)] = sx + cy;
                        volatile double cx = c * x;
                        volatile double sy = s * y[j];
                        y[j] = cx - sy;
                    }
                    o = a;
                }
                for (int j = 0; j < kColBlock; ++j) {
                    w[static_cast<std::size_t>(o + j)] = y[j];
                }
            }
        }
        for (; k < c1; ++k) {
            int pos = 0;
            for (int q = 0; q < sweeps; ++q) {
                const int l = first[static_cast<std::size_t>(q)];
                const int m = last[static_cast<std::size_t>(q)];
                int o = m * n + k;
                double y = w[static_cast<std::size_t>(o)];
                for (int i = m - 1; i >= l; --i, ++pos) {
                    const double c = cosines[static_cast<std::size_t>(pos)];
                    const double s = sines[static_cast<std::size_t>(pos)];
                    const double x = w[static_cast<std::size_t>(o - n)];
                    volatile double sx = s * x;
                    volatile double cy = c * y;
                    w[static_cast<std::size_t>(o)] = sx + cy;
                    volatile double cx = c * x;
                    volatile double sy = s * y;
                    y = cx - sy;
                    o -= n;
                }
                w[static_cast<std::size_t>(o)] = y;
            }
        }
    }
};

}  // namespace corehydro::numerics::math::linalg
