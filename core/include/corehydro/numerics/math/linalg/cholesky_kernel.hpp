// ported from: Numerics/Mathematics/Linear Algebra/Support/CholeskyKernel.cs @ f97fb00
//
// Blocked dense kernels for the Cholesky factorization of symmetric positive-definite matrices
// stored as flat row-major arrays, with triangular solves and inverse routines. Serial C++17
// port matching the C# tile geometry (kBlockSize = 128, kKChunk = 256, kRowsPerTask = 8) and
// inner-product accumulation order without Parallel.For.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "corehydro/numerics/math/linalg/cross_product_kernel.hpp"

namespace corehydro::numerics::math::linalg {

class CholeskyKernel {
   public:
    // Block width of the panel operations, matching C# BlockSize.
    static constexpr int kBlockSize = 128;

    // Dimension threshold kept for parity with C# ParallelThreshold (used by GPR).
    static constexpr int kParallelThreshold = 384;

    // Length of the inner-product chunks of the triangular solve, matching C# KChunk.
    static constexpr int kKChunk = 256;

    // Number of rows in one work band, matching C# RowsPerTask.
    static constexpr int kRowsPerTask = 8;

    // Overwrites the lower triangle of a symmetric matrix with its Cholesky factor L.
    // The strictly upper triangle is neither read nor written. Returns true when every pivot
    // passes; otherwise returns false with failed_row and failed_pivot populated.
    static bool try_factor(std::vector<double>& a, int offset, int ld, int n,
                           double relative_tolerance,
                           std::vector<double>* original_diagonal,
                           int& failed_row, double& failed_pivot) {
        failed_row = -1;
        failed_pivot = std::numeric_limits<double>::quiet_NaN();

        std::vector<double> local_diagonal;
        double* orig_diag = nullptr;
        if (original_diagonal != nullptr) {
            if (static_cast<int>(original_diagonal->size()) < n) {
                original_diagonal->resize(static_cast<std::size_t>(n));
            }
            for (int i = 0; i < n; ++i) {
                (*original_diagonal)[static_cast<std::size_t>(i)] =
                    a[static_cast<std::size_t>(offset + i * ld + i)];
            }
            orig_diag = original_diagonal->data();
        } else if (relative_tolerance > 0.0) {
            local_diagonal.resize(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                local_diagonal[static_cast<std::size_t>(i)] =
                    a[static_cast<std::size_t>(offset + i * ld + i)];
            }
            orig_diag = local_diagonal.data();
        }

        for (int k0 = 0; k0 < n; k0 += kBlockSize) {
            const int k1 = std::min(n, k0 + kBlockSize);
            // Diagonal block.
            for (int i = k0; i < k1; ++i) {
                const int ri = offset + i * ld;
                for (int j = k0; j <= i; ++j) {
                    const int rj = offset + j * ld;
                    const double sum =
                        a[static_cast<std::size_t>(ri + j)] -
                        CrossProductKernel::dot(a, ri + k0, a, rj + k0, j - k0);
                    if (i == j) {
                        double threshold = 0.0;
                        if (relative_tolerance > 0.0) {
                            const double d = orig_diag[i];
                            threshold =
                                (d > 0.0 && !std::isinf(d)) ? relative_tolerance * d : 0.0;
                        }
                        if (std::isnan(sum) || sum <= 0.0 || sum <= threshold) {
                            failed_row = i;
                            failed_pivot = sum;
                            return false;
                        }
                        a[static_cast<std::size_t>(ri + i)] = std::sqrt(sum);
                    } else {
                        a[static_cast<std::size_t>(ri + j)] =
                            sum / a[static_cast<std::size_t>(rj + j)];
                    }
                }
            }
            if (k1 == n) break;

            // Panel below the diagonal block.
            panel_rows(a, offset, ld, k0, k1, k1, n);

            // Trailing update of the lower triangle.
            rank_update(a, offset, a, offset, ld, k1, n, k1, k0, k1, -1.0, false, nullptr);
        }
        return true;
    }

    // Solves L * x = b in place for each of `m` row right-hand sides stored consecutively in
    // `x` starting at `x_offset` with row stride `n`. If `start` is non-null, `start[p]` gives
    // the first possibly nonzero entry of right-hand side `p`.
    static void solve_lower_rows(const std::vector<double>& l, int offset, int ld, int n,
                                 std::vector<double>& x, int x_offset, int m,
                                 const std::vector<int>* start = nullptr) {
        if (m <= 0 || n <= 0) return;
        if (m == 1 && n <= kBlockSize) {
            substitute_within_block(l, offset, ld, n, x, x_offset, 0, start, 0, n);
            return;
        }
        const int tasks = (m + kRowsPerTask - 1) / kRowsPerTask;
        double s[8];
        for (int i0 = 0; i0 < n; i0 += kBlockSize) {
            const int i1 = std::min(n, i0 + kBlockSize);
            for (int t = 0; t < tasks; ++t) {
                const int p0 = t * kRowsPerTask;
                const int p1 = std::min(m, p0 + kRowsPerTask);
                solve_lower_block(l, offset, ld, n, x, x_offset, p0, p1, start, i0, i1, s);
            }
        }
    }

    // Solves L^T * x = b in place for one right-hand side starting at `x_offset`.
    static void solve_upper(const std::vector<double>& l, int offset, int ld, int n,
                            std::vector<double>& x, int x_offset) {
        for (int i = n - 1; i >= 0; --i) {
            const int ri = offset + i * ld;
            const double xi = x[static_cast<std::size_t>(x_offset + i)] /
                              l[static_cast<std::size_t>(ri + i)];
            x[static_cast<std::size_t>(x_offset + i)] = xi;
            CrossProductKernel::axpy(-xi, l, ri, x, x_offset, i);
        }
    }

    // Computes A^-1 = L^-T * L^-1. The strictly upper triangle of `l` receives the off-diagonal
    // entries of A^-1 (A^-1[i, j] for i < j at l[i*n + j]); `t` receives L^-T (row-major);
    // `inverse_diagonal` receives the diagonal of A^-1.
    static void invert(std::vector<double>& l, int n,
                       std::vector<double>& t, std::vector<double>& inverse_diagonal) {
        invert_factor(l, n, t);
        if (static_cast<int>(inverse_diagonal.size()) < n) {
            inverse_diagonal.resize(static_cast<std::size_t>(n), 0.0);
        }
        std::fill_n(inverse_diagonal.begin(), static_cast<std::size_t>(n), 0.0);
        for (int i = 0; i < n; ++i) {
            std::fill_n(l.begin() + static_cast<std::ptrdiff_t>(i * n + i + 1),
                        static_cast<std::size_t>(n - i - 1), 0.0);
        }
        for (int k0 = 0; k0 < n; k0 += kBlockSize) {
            const int k1 = std::min(n, k0 + kBlockSize);
            rank_update(t, 0, l, 0, n, 0, k1, 0, k0, k1, 1.0, true, &inverse_diagonal);
        }
    }

    // Computes L^-T in row-major order into `t`, whose row j is the solution of L * x = e_j.
    static void invert_factor(const std::vector<double>& l, int n,
                              std::vector<double>& t) {
        const std::size_t nn = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
        if (t.size() < nn) t.resize(nn, 0.0);
        std::fill_n(t.begin(), nn, 0.0);
        std::vector<int> start(static_cast<std::size_t>(n));
        for (int j = 0; j < n; ++j) {
            t[static_cast<std::size_t>(j * n + j)] = 1.0;
            start[static_cast<std::size_t>(j)] = j;
        }
        solve_lower_rows(l, 0, n, n, t, 0, n, &start);
    }

   private:
    static void add_entry(std::vector<double>& dest, int offset, int ld, int i, int j,
                          double value, bool transposed, std::vector<double>* diagonal) {
        if (!transposed) {
            dest[static_cast<std::size_t>(offset + i * ld + j)] += value;
        } else if (i == j) {
            (*diagonal)[static_cast<std::size_t>(i)] += value;
        } else {
            dest[static_cast<std::size_t>(offset + j * ld + i)] += value;
        }
    }

    static void rank_update(const std::vector<double>& src, int src_offset,
                            std::vector<double>& dest, int dest_offset, int ld,
                            int row_start, int row_end, int col_start, int k0, int k1,
                            double sign, bool transposed, std::vector<double>* diagonal) {
        if (row_end <= row_start || k1 <= k0) return;
        double s[8];
        const int len = k1 - k0;
        int i = row_start;
        for (; i + 3 < row_end; i += 4) {
            const int ia = src_offset + i * ld + k0;
            int j = col_start;
            for (; j + 1 < i; j += 2) {
                const int ja = src_offset + j * ld + k0;
                CrossProductKernel::dot4x2(src.data(), ia, ia + ld, ia + 2 * ld, ia + 3 * ld,
                                           src.data(), ja, ja + ld, len, s);
                for (int r = 0; r < 4; ++r) {
                    add_entry(dest, dest_offset, ld, i + r, j, sign * s[2 * r],
                              transposed, diagonal);
                    add_entry(dest, dest_offset, ld, i + r, j + 1, sign * s[2 * r + 1],
                              transposed, diagonal);
                }
            }
            for (int r = 0; r < 4; ++r) {
                const int row = i + r;
                for (int jj = j; jj <= row; ++jj) {
                    add_entry(dest, dest_offset, ld, row, jj,
                              sign * CrossProductKernel::dot(
                                         src, src_offset + row * ld + k0,
                                         src, src_offset + jj * ld + k0, len),
                              transposed, diagonal);
                }
            }
        }
        for (; i < row_end; ++i) {
            for (int j = col_start; j <= i; ++j) {
                add_entry(dest, dest_offset, ld, i, j,
                          sign * CrossProductKernel::dot(
                                     src, src_offset + i * ld + k0,
                                     src, src_offset + j * ld + k0, len),
                          transposed, diagonal);
            }
        }
    }

    static void panel_rows(std::vector<double>& a, int offset, int ld,
                           int k0, int k1, int r0, int r1) {
        for (int i = r0; i < r1; ++i) {
            const int ri = offset + i * ld;
            for (int j = k0; j < k1; ++j) {
                const int rj = offset + j * ld;
                a[static_cast<std::size_t>(ri + j)] =
                    (a[static_cast<std::size_t>(ri + j)] -
                     CrossProductKernel::dot(a, ri + k0, a, rj + k0, j - k0)) /
                    a[static_cast<std::size_t>(rj + j)];
            }
        }
    }

    static void solve_lower_block(const std::vector<double>& l, int offset, int ld, int n,
                                  std::vector<double>& x, int x_offset,
                                  int p0, int p1, const std::vector<int>* start,
                                  int i0, int i1, double* s) {
        const int pairs = (p1 - p0) / 2;
        for (int kc = 0; kc < i0; kc += kKChunk) {
            const int ke = std::min(i0, kc + kKChunk);
            int i = i0;
            for (; i + 3 < i1; i += 4) {
                const int li = offset + i * ld;
                for (int t = 0; t < pairs; ++t) {
                    const int p = p0 + 2 * t;
                    const int from = std::max(
                        kc, start == nullptr
                                ? 0
                                : std::min((*start)[static_cast<std::size_t>(p)],
                                           (*start)[static_cast<std::size_t>(p + 1)]));
                    if (from >= ke) continue;
                    const int xp = x_offset + p * n;
                    const int xq = xp + n;
                    CrossProductKernel::dot4x2(l.data(), li + from, li + ld + from,
                                               li + 2 * ld + from, li + 3 * ld + from,
                                               x.data(), xp + from, xq + from, ke - from, s);
                    for (int r = 0; r < 4; ++r) {
                        x[static_cast<std::size_t>(xp + i + r)] -= s[2 * r];
                        x[static_cast<std::size_t>(xq + i + r)] -= s[2 * r + 1];
                    }
                }
            }
            for (int p = p0; p < p1; ++p) {
                const int from = std::max(
                    kc, start == nullptr ? 0 : (*start)[static_cast<std::size_t>(p)]);
                if (from >= ke) continue;
                const int xp = x_offset + p * n;
                const int first = p < p0 + 2 * pairs ? i : i0;
                for (int r = first; r < i1; ++r) {
                    x[static_cast<std::size_t>(xp + r)] -=
                        CrossProductKernel::dot(l, offset + r * ld + from, x, xp + from,
                                                ke - from);
                }
            }
        }
        for (int p = p0; p < p1; ++p) {
            substitute_within_block(l, offset, ld, n, x, x_offset, p, start, i0, i1);
        }
    }

    static void substitute_within_block(const std::vector<double>& l, int offset, int ld, int n,
                                        std::vector<double>& x, int x_offset, int p,
                                        const std::vector<int>* start, int i0, int i1) {
        const int xp = x_offset + p * n;
        const int first =
            start == nullptr ? i0 : std::max(i0, (*start)[static_cast<std::size_t>(p)]);
        for (int i = first; i < i1; ++i) {
            const int li = offset + i * ld;
            x[static_cast<std::size_t>(xp + i)] =
                (x[static_cast<std::size_t>(xp + i)] -
                 CrossProductKernel::dot(l, li + first, x, xp + first, i - first)) /
                l[static_cast<std::size_t>(li + i)];
        }
    }
};

}  // namespace corehydro::numerics::math::linalg
