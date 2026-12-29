// ported from: Numerics/Mathematics/Linear Algebra/Support/CrossProductKernel.cs @ f97fb00
//
// Deterministic, cache-blocked column cross products, row-major Gram updates, and flat-array
// dot/axpy primitives. Serial C++17 port matching the C# block partitioning and accumulation
// order without .NET SIMD intrinsics or Parallel.For.
//
// Note on floating-point contraction: `axpy` prevents FMA contraction via a volatile product
// temporary so `Matrix::transpose_multiply` (non-Gram) and `LUDecomposition` match the
// scalar loop (and `Matrix::multiply`) bit-for-bit on targets where clang contracts `a*b+c`
// by default. `dot` and `dot4x2` match the C# scalar reference loops directly (the upstream
// C# implementation itself notes that `Dot`/`Dot4x2` vary in the last bits across SIMD
// widths and FMA hardware).
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

namespace corehydro::numerics::math::linalg {

class CrossProductKernel {
   public:
    // Rows per inner tile, matching C# TileRows.
    static constexpr int kTileRows = 256;

    // Minimum rows per row block, matching C# MinBlockRows.
    static constexpr int kMinBlockRows = 2048;

    // Maximum number of row blocks per segment, matching C# MaxBlocks.
    static constexpr int kMaxBlocks = 16;

    // Computes C[l, r] = sum_i data[left[l]*n + i] * data[right[r]*n + i] over each row
    // segment [segments[s], segments[s + 1]). Each results[s] receives L*R entries stored as
    // results[s][r * L + l]. When symmetric is true, left and right must be the same list;
    // only l <= r + 1 is computed and the remainder is mirrored.
    static void compute(const std::vector<double>& data, int n,
                        const std::vector<int>& left, const std::vector<int>& right,
                        const std::vector<int>& segments,
                        std::vector<std::vector<double>>& results,
                        bool symmetric = false) {
        const int L = static_cast<int>(left.size());
        const int R = static_cast<int>(right.size());
        if (segments.size() < 2) return;
        const int S = static_cast<int>(segments.size()) - 1;

        std::vector<int> block_count(static_cast<std::size_t>(S), 0);
        std::vector<int> task_start(static_cast<std::size_t>(S + 1), 0);
        const std::size_t out_len = static_cast<std::size_t>(L) * static_cast<std::size_t>(R);
        for (int s = 0; s < S; ++s) {
            const int rows = segments[static_cast<std::size_t>(s + 1)] -
                             segments[static_cast<std::size_t>(s)];
            block_count[static_cast<std::size_t>(s)] =
                rows <= 0 ? 0 : std::max(1, std::min(kMaxBlocks, rows / kMinBlockRows));
            task_start[static_cast<std::size_t>(s + 1)] =
                task_start[static_cast<std::size_t>(s)] +
                block_count[static_cast<std::size_t>(s)];
            auto& res = results[static_cast<std::size_t>(s)];
            if (res.size() < out_len) res.resize(out_len, 0.0);
            std::fill_n(res.begin(), out_len, 0.0);
        }
        const int tasks = task_start[static_cast<std::size_t>(S)];
        if (tasks == 0 || L == 0 || R == 0) return;

        std::vector<double> buffer;
        for (int s = 0; s < S; ++s) {
            const int blocks = block_count[static_cast<std::size_t>(s)];
            if (blocks == 0) continue;
            auto& res = results[static_cast<std::size_t>(s)];
            const int seg_start = segments[static_cast<std::size_t>(s)];
            const int seg_end = segments[static_cast<std::size_t>(s + 1)];
            const int rows = seg_end - seg_start;
            const int size = rows / blocks;
            if (blocks == 1) {
                accumulate(data, n, left, right, seg_start, seg_end, res, symmetric);
            } else {
                buffer.resize(out_len);
                for (int b = 0; b < blocks; ++b) {
                    const int r0 = seg_start + b * size;
                    const int r1 = (b == blocks - 1) ? seg_end : r0 + size;
                    std::fill(buffer.begin(), buffer.end(), 0.0);
                    accumulate(data, n, left, right, r0, r1, buffer, symmetric);
                    for (std::size_t i = 0; i < out_len; ++i) res[i] += buffer[i];
                }
            }
            if (symmetric) {
                for (int r = 0; r < R; ++r) {
                    for (int l = r + 1; l < L; ++l) {
                        res[static_cast<std::size_t>(r * L + l)] =
                            res[static_cast<std::size_t>(l * L + r)];
                    }
                }
            }
        }
    }

    // Computes the cross-product matrix of row-major 2D data shifted by `shift`:
    //   result[a*p + b] = sum_{i=row_start}^{n-1} (x[i][a] - shift[a]) * (x[i][b] - shift[b])
    // and the column sums of the shifted data into `sums`, matching C# RowMajorGram's
    // fixed block partitioning and rank-8 upper-triangle updates.
    static void row_major_gram(const std::vector<std::vector<double>>& x,
                               const std::vector<double>& shift,
                               std::vector<double>& sums,
                               std::vector<double>& result,
                               int row_start = 0) {
        const int n = static_cast<int>(x.size());
        const int p = n == 0 ? static_cast<int>(shift.size()) : static_cast<int>(x[0].size());
        row_major_gram_impl(
            n, p,
            [&](int row, int col) {
                return x[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)];
            },
            shift, sums, result, row_start);
    }

    // Unshifted 2D row-major Gram matrix X^T * X (used by Matrix::transpose_multiply).
    static void row_major_gram(const std::vector<std::vector<double>>& x,
                               std::vector<double>& result,
                               int row_start = 0) {
        const int p = x.empty() ? 0 : static_cast<int>(x[0].size());
        const std::vector<double> zero_shift(static_cast<std::size_t>(p), 0.0);
        std::vector<double> sums(static_cast<std::size_t>(p), 0.0);
        row_major_gram(x, zero_shift, sums, result, row_start);
    }

    // Shifted flat row-major (n x p) Gram matrix and column sums (for callers storing X flat,
    // such as PrincipalComponentAnalysis).
    static void row_major_gram(const std::vector<double>& x, int n, int p,
                               const std::vector<double>& shift,
                               std::vector<double>& sums,
                               std::vector<double>& result,
                               int row_start = 0) {
        row_major_gram_impl(
            n, p,
            [&](int row, int col) {
                return x[static_cast<std::size_t>(row * p + col)];
            },
            shift, sums, result, row_start);
    }

    // Unshifted flat row-major (n x p) Gram matrix X^T * X.
    static void row_major_gram(const std::vector<double>& x, int n, int p,
                               std::vector<double>& result,
                               int row_start = 0) {
        const std::vector<double> zero_shift(static_cast<std::size_t>(p), 0.0);
        std::vector<double> sums(static_cast<std::size_t>(p), 0.0);
        row_major_gram(x, n, p, zero_shift, sums, result, row_start);
    }

    // Computes the eight inner products between four segments of `a` and two segments of `b`,
    // all of length `length`, writing results to `s[0..7]` in order:
    // (a0,b0), (a0,b1), (a1,b0), (a1,b1), (a2,b0), (a2,b1), (a3,b0), (a3,b1).
    static void dot4x2(const double* a, int a0, int a1, int a2, int a3,
                       const double* b, int b0, int b1, int length, double* s) {
        double s00 = 0.0, s01 = 0.0, s10 = 0.0, s11 = 0.0;
        double s20 = 0.0, s21 = 0.0, s30 = 0.0, s31 = 0.0;
        for (int k = 0; k < length; ++k) {
            const double y0 = b[b0 + k];
            const double y1 = b[b1 + k];
            const double x0 = a[a0 + k];
            const double x1 = a[a1 + k];
            const double x2 = a[a2 + k];
            const double x3 = a[a3 + k];
            s00 += x0 * y0;
            s01 += x0 * y1;
            s10 += x1 * y0;
            s11 += x1 * y1;
            s20 += x2 * y0;
            s21 += x2 * y1;
            s30 += x3 * y0;
            s31 += x3 * y1;
        }
        s[0] = s00;
        s[1] = s01;
        s[2] = s10;
        s[3] = s11;
        s[4] = s20;
        s[5] = s21;
        s[6] = s30;
        s[7] = s31;
    }

    static void dot4x2(const std::vector<double>& a, int a0, int a1, int a2, int a3,
                       const std::vector<double>& b, int b0, int b1, int length,
                       std::vector<double>& s) {
        if (s.size() < 8) s.resize(8);
        if (length <= 0) {
            std::fill_n(s.begin(), 8, 0.0);
            return;
        }
        dot4x2(a.data(), a0, a1, a2, a3, b.data(), b0, b1, length, s.data());
    }

    // Dot product of two contiguous ranges x[ox..ox+len) and y[oy..oy+len).
    static double dot(const double* x, int ox, const double* y, int oy, int len) {
        double s = 0.0;
        for (int i = 0; i < len; ++i) s += x[ox + i] * y[oy + i];
        return s;
    }

    static double dot(const std::vector<double>& x, int ox,
                      const std::vector<double>& y, int oy, int len) {
        if (len <= 0) return 0.0;
        return dot(x.data(), ox, y.data(), oy, len);
    }

    // Computes y[oy + i] += a * x[ox + i] for i in [0, len).
    static void axpy(double a, const double* x, int ox, double* y, int oy, int len) {
        for (int i = 0; i < len; ++i) {
            volatile double product = a * x[ox + i];
            y[oy + i] += product;
        }
    }

    static void axpy(double a, const std::vector<double>& x, int ox,
                     std::vector<double>& y, int oy, int len) {
        if (len <= 0) return;
        axpy(a, x.data(), ox, y.data(), oy, len);
    }

   private:
    static void accumulate(const std::vector<double>& data, int n,
                           const std::vector<int>& left, const std::vector<int>& right,
                           int row_start, int row_end,
                           std::vector<double>& result, bool symmetric) {
        const int L = static_cast<int>(left.size());
        const int R = static_cast<int>(right.size());
        double s[8];
        for (int t0 = row_start; t0 < row_end; t0 += kTileRows) {
            const int len = std::min(kTileRows, row_end - t0);
            int r = 0;
            for (; r + 1 < R; r += 2) {
                const int ob0 = right[static_cast<std::size_t>(r)] * n + t0;
                const int ob1 = right[static_cast<std::size_t>(r + 1)] * n + t0;
                const int l_end = symmetric ? r + 2 : L;
                int l = 0;
                for (; l + 3 < l_end; l += 4) {
                    dot4x2(data.data(),
                           left[static_cast<std::size_t>(l)] * n + t0,
                           left[static_cast<std::size_t>(l + 1)] * n + t0,
                           left[static_cast<std::size_t>(l + 2)] * n + t0,
                           left[static_cast<std::size_t>(l + 3)] * n + t0,
                           data.data(), ob0, ob1, len, s);
                    const int r0 = r * L + l;
                    const int r1 = (r + 1) * L + l;
                    result[static_cast<std::size_t>(r0)] += s[0];
                    result[static_cast<std::size_t>(r0 + 1)] += s[2];
                    result[static_cast<std::size_t>(r0 + 2)] += s[4];
                    result[static_cast<std::size_t>(r0 + 3)] += s[6];
                    result[static_cast<std::size_t>(r1)] += s[1];
                    result[static_cast<std::size_t>(r1 + 1)] += s[3];
                    result[static_cast<std::size_t>(r1 + 2)] += s[5];
                    result[static_cast<std::size_t>(r1 + 3)] += s[7];
                }
                for (; l < l_end; ++l) {
                    const int oa = left[static_cast<std::size_t>(l)] * n + t0;
                    double s0 = 0.0;
                    double s1 = 0.0;
                    for (int i = 0; i < len; ++i) {
                        const double v = data[static_cast<std::size_t>(oa + i)];
                        s0 += v * data[static_cast<std::size_t>(ob0 + i)];
                        s1 += v * data[static_cast<std::size_t>(ob1 + i)];
                    }
                    result[static_cast<std::size_t>(r * L + l)] += s0;
                    result[static_cast<std::size_t>((r + 1) * L + l)] += s1;
                }
            }
            if (r < R) {
                const int ob0 = right[static_cast<std::size_t>(r)] * n + t0;
                const int l_end = symmetric ? r + 1 : L;
                for (int l = 0; l < l_end; ++l) {
                    const int oa = left[static_cast<std::size_t>(l)] * n + t0;
                    double s0 = 0.0;
                    for (int i = 0; i < len; ++i) {
                        s0 += data[static_cast<std::size_t>(oa + i)] *
                              data[static_cast<std::size_t>(ob0 + i)];
                    }
                    result[static_cast<std::size_t>(r * L + l)] += s0;
                }
            }
        }
    }

    template <typename Accessor>
    static void row_major_gram_impl(int n, int p, Accessor get_entry,
                                    const std::vector<double>& shift,
                                    std::vector<double>& sums,
                                    std::vector<double>& result,
                                    int row_start) {
        const std::size_t up = static_cast<std::size_t>(p);
        const std::size_t upp = up * up;
        if (sums.size() < up) sums.resize(up, 0.0);
        if (result.size() < upp) result.resize(upp, 0.0);
        std::fill_n(sums.begin(), up, 0.0);
        std::fill_n(result.begin(), upp, 0.0);
        if (p == 0 || row_start >= n) return;

        const int rows = n - row_start;
        const int blocks = std::max(1, std::min(kMaxBlocks, rows / kMinBlockRows));
        const int size = rows / blocks;

        std::vector<double> g(upp, 0.0);
        std::vector<double> sum(up, 0.0);
        std::vector<double> t(8 * up, 0.0);

        for (int b = 0; b < blocks; ++b) {
            const int r0 = row_start + b * size;
            const int r1 = (b == blocks - 1) ? n : r0 + size;
            std::fill(g.begin(), g.end(), 0.0);
            std::fill(sum.begin(), sum.end(), 0.0);

            for (int i0 = r0; i0 < r1; i0 += 8) {
                const int m = std::min(8, r1 - i0);
                for (int k = 0; k < 8; ++k) {
                    const std::size_t o = static_cast<std::size_t>(k) * up;
                    if (k < m) {
                        for (int c = 0; c < p; ++c) {
                            const std::size_t uc = static_cast<std::size_t>(c);
                            const double v = get_entry(i0 + k, c) - shift[uc];
                            t[o + uc] = v;
                            sum[uc] += v;
                        }
                    } else {
                        std::fill_n(t.begin() + static_cast<std::ptrdiff_t>(o), up, 0.0);
                    }
                }
                for (int a = 0; a < p; ++a) {
                    const std::size_t ua = static_cast<std::size_t>(a);
                    const double v0 = t[ua];
                    const double v1 = t[up + ua];
                    const double v2 = t[2 * up + ua];
                    const double v3 = t[3 * up + ua];
                    const double v4 = t[4 * up + ua];
                    const double v5 = t[5 * up + ua];
                    const double v6 = t[6 * up + ua];
                    const double v7 = t[7 * up + ua];
                    const std::size_t ga = ua * up;
                    for (int j = a; j < p; ++j) {
                        const std::size_t uj = static_cast<std::size_t>(j);
                        const double acc =
                            ((((((v0 * t[uj] + v1 * t[up + uj]) + v2 * t[2 * up + uj]) +
                                v3 * t[3 * up + uj]) +
                               v4 * t[4 * up + uj]) +
                              v5 * t[5 * up + uj]) +
                             v6 * t[6 * up + uj]) +
                            v7 * t[7 * up + uj];
                        g[ga + uj] += acc;
                    }
                }
            }

            for (int a = 0; a < p; ++a) {
                const std::size_t ua = static_cast<std::size_t>(a);
                for (int j = a; j < p; ++j) {
                    const std::size_t uj = static_cast<std::size_t>(j);
                    result[ua * up + uj] += g[ua * up + uj];
                }
            }
            for (int c = 0; c < p; ++c) {
                const std::size_t uc = static_cast<std::size_t>(c);
                sums[uc] += sum[uc];
            }
        }

        for (int a = 0; a < p; ++a) {
            const std::size_t ua = static_cast<std::size_t>(a);
            for (int j = a + 1; j < p; ++j) {
                const std::size_t uj = static_cast<std::size_t>(j);
                result[uj * up + ua] = result[ua * up + uj];
            }
        }
    }
};

}  // namespace corehydro::numerics::math::linalg
