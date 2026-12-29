// Unit tests for the Numerics v2.3.0 (f97fb00) Linear Algebra sync (Slice 1B).
// Curated from upstream/Numerics/Test_Numerics/Mathematics/Linear Algebra/:
//   Test_CrossProductKernel.cs, Test_CholeskyKernel.cs, Test_CholeskyDecomposition.cs,
//   Test_EigenValueDecomposition.cs, Test_LUDecomposition.cs, Test_QRDecomposition.cs,
//   Test_SingularValueDecomp.cs, Test_Matrix.cs, Test_GaussJordanElimination.cs,
//   Test_VectorizedLinearAlgebra.cs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "corehydro/numerics/math/linalg/cholesky_decomposition.hpp"
#include "corehydro/numerics/math/linalg/cholesky_kernel.hpp"
#include "corehydro/numerics/math/linalg/cross_product_kernel.hpp"
#include "corehydro/numerics/math/linalg/decomposition_method.hpp"
#include "corehydro/numerics/math/linalg/eigen_solver_method.hpp"
#include "corehydro/numerics/math/linalg/eigenvalue_decomposition.hpp"
#include "corehydro/numerics/math/linalg/gauss_jordan_elimination.hpp"
#include "corehydro/numerics/math/linalg/lu_decomposition.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/matrix_regularization.hpp"
#include "corehydro/numerics/math/linalg/qr_decomposition.hpp"
#include "corehydro/numerics/math/linalg/singular_value_decomposition.hpp"
#include "corehydro/numerics/math/linalg/tridiagonal_kernel.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/tools.hpp"

using corehydro::numerics::kDoubleMachineEpsilon;
using corehydro::numerics::kPi;
using corehydro::numerics::math::linalg::CholeskyDecomposition;
using corehydro::numerics::math::linalg::CholeskyKernel;
using corehydro::numerics::math::linalg::CrossProductKernel;
using corehydro::numerics::math::linalg::DecompositionMethod;
using corehydro::numerics::math::linalg::EigenSolverMethod;
using corehydro::numerics::math::linalg::EigenValueDecomposition;
using corehydro::numerics::math::linalg::gauss_jordan_solve;
using corehydro::numerics::math::linalg::LUDecomposition;
using corehydro::numerics::math::linalg::Matrix;
using corehydro::numerics::math::linalg::MatrixRegularization;
using corehydro::numerics::math::linalg::QRDecomposition;
using corehydro::numerics::math::linalg::SingularValueDecomposition;
using corehydro::numerics::math::linalg::TridiagonalKernel;
using corehydro::numerics::math::linalg::Vector;

namespace {

std::uint64_t double_bits(double v) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

double bits_to_double(std::uint64_t bits) {
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

void check_same_bits(double expected, double actual, const char* label = "") {
    if (std::isnan(expected) && std::isnan(actual)) {
        CHECK_TRUE(true);
        return;
    }
    if (double_bits(expected) == double_bits(actual)) {
        ::chtest::report_pass();
    } else {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s: %.17g (0x%llx) != %.17g (0x%llx)", label, expected,
                      static_cast<unsigned long long>(double_bits(expected)), actual,
                      static_cast<unsigned long long>(double_bits(actual)));
        ::chtest::report_fail(__FILE__, __LINE__, buf);
    }
}

std::vector<double> make_spd_flat(int n, std::uint32_t seed, double shift) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    const int m = n + 4;
    std::vector<double> x(static_cast<std::size_t>(m * n));
    for (double& v : x) v = dist(rng);
    std::vector<double> a(static_cast<std::size_t>(n * n), 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = 0.0;
            for (int k = 0; k < m; ++k)
                s += x[static_cast<std::size_t>(k * n + i)] *
                     x[static_cast<std::size_t>(k * n + j)];
            const double val = s / static_cast<double>(m) + (i == j ? shift : 0.0);
            a[static_cast<std::size_t>(i * n + j)] = val;
            a[static_cast<std::size_t>(j * n + i)] = val;
        }
    }
    return a;
}

Matrix make_spd_matrix(int n, std::uint32_t seed, double shift) {
    return Matrix(n, n, make_spd_flat(n, seed, shift));
}

// Reference v2.2.0 scalar Cholesky factorization.
bool reference_cholesky(const Matrix& matrix, double relative_tolerance, Matrix& lower,
                        int& failed_row, double& failed_pivot) {
    const int dim = matrix.number_of_rows();
    lower = Matrix(matrix.to_array());
    failed_row = -1;
    failed_pivot = std::numeric_limits<double>::quiet_NaN();
    for (int i = 0; i < dim; ++i) {
        for (int j = i; j < dim; ++j) {
            double sum = lower(i, j);
            for (int k = i - 1; k >= 0; --k) {
                volatile double product = lower(i, k) * lower(j, k);
                sum -= product;
            }
            if (i == j) {
                const double diag = matrix(i, i);
                const double threshold =
                    (diag > 0.0 && !std::isinf(diag)) ? relative_tolerance * diag : 0.0;
                if (std::isnan(sum) || sum <= 0.0 || sum <= threshold) {
                    failed_row = i;
                    failed_pivot = sum;
                    return false;
                }
                lower(i, i) = std::sqrt(sum);
            } else {
                lower(j, i) = sum / lower(i, i);
            }
        }
    }
    for (int i = 0; i < dim; ++i)
        for (int j = 0; j < i; ++j) lower(j, i) = 0.0;
    return true;
}

// Reference column-indexed tred2 (from Test_EigenValueDecomposition.cs).
void reference_tridiagonalize(std::vector<double>& v, std::vector<double>& d,
                              std::vector<double>& e, int n) {
    for (int j = 0; j < n; ++j) d[static_cast<std::size_t>(j)] = v[static_cast<std::size_t>((n - 1) * n + j)];
    for (int i = n - 1; i > 0; --i) {
        double scale = 0.0, h = 0.0;
        for (int k = 0; k < i; ++k) scale += std::fabs(d[static_cast<std::size_t>(k)]);
        if (scale == 0.0) {
            e[static_cast<std::size_t>(i)] = d[static_cast<std::size_t>(i - 1)];
            for (int j = 0; j < i; ++j) {
                d[static_cast<std::size_t>(j)] = v[static_cast<std::size_t>((i - 1) * n + j)];
                v[static_cast<std::size_t>(i * n + j)] = 0.0;
                v[static_cast<std::size_t>(j * n + i)] = 0.0;
            }
        } else {
            for (int k = 0; k < i; ++k) {
                d[static_cast<std::size_t>(k)] /= scale;
                h += d[static_cast<std::size_t>(k)] * d[static_cast<std::size_t>(k)];
            }
            double f = d[static_cast<std::size_t>(i - 1)];
            double g = std::sqrt(h);
            if (f > 0.0) g = -g;
            e[static_cast<std::size_t>(i)] = scale * g;
            h -= f * g;
            d[static_cast<std::size_t>(i - 1)] = f - g;
            for (int j = 0; j < i; ++j) e[static_cast<std::size_t>(j)] = 0.0;
            for (int j = 0; j < i; ++j) {
                f = d[static_cast<std::size_t>(j)];
                v[static_cast<std::size_t>(j * n + i)] = f;
                volatile double p0 = v[static_cast<std::size_t>(j * n + j)] * f;
                g = e[static_cast<std::size_t>(j)] + p0;
                for (int k = j + 1; k <= i - 1; ++k) {
                    volatile double p1 = v[static_cast<std::size_t>(k * n + j)] * d[static_cast<std::size_t>(k)];
                    g += p1;
                    volatile double p2 = v[static_cast<std::size_t>(k * n + j)] * f;
                    e[static_cast<std::size_t>(k)] += p2;
                }
                e[static_cast<std::size_t>(j)] = g;
            }
            f = 0.0;
            for (int j = 0; j < i; ++j) {
                e[static_cast<std::size_t>(j)] /= h;
                f += e[static_cast<std::size_t>(j)] * d[static_cast<std::size_t>(j)];
            }
            const double hh = f / (h + h);
            for (int j = 0; j < i; ++j) e[static_cast<std::size_t>(j)] -= hh * d[static_cast<std::size_t>(j)];
            for (int j = 0; j < i; ++j) {
                f = d[static_cast<std::size_t>(j)];
                g = e[static_cast<std::size_t>(j)];
                for (int k = j; k <= i - 1; ++k) {
                    volatile double t1 = f * e[static_cast<std::size_t>(k)];
                    volatile double t2 = g * d[static_cast<std::size_t>(k)];
                    v[static_cast<std::size_t>(k * n + j)] -= (t1 + t2);
                }
                d[static_cast<std::size_t>(j)] = v[static_cast<std::size_t>((i - 1) * n + j)];
                v[static_cast<std::size_t>(i * n + j)] = 0.0;
            }
        }
        d[static_cast<std::size_t>(i)] = h;
    }

    for (int i = 0; i < n - 1; ++i) {
        v[static_cast<std::size_t>((n - 1) * n + i)] = v[static_cast<std::size_t>(i * n + i)];
        v[static_cast<std::size_t>(i * n + i)] = 1.0;
        const double h = d[static_cast<std::size_t>(i + 1)];
        if (h != 0.0) {
            for (int k = 0; k <= i; ++k)
                d[static_cast<std::size_t>(k)] = v[static_cast<std::size_t>(k * n + i + 1)] / h;
            for (int j = 0; j <= i; ++j) {
                double g = 0.0;
                for (int k = 0; k <= i; ++k) {
                    volatile double p = v[static_cast<std::size_t>(k * n + i + 1)] *
                                        v[static_cast<std::size_t>(k * n + j)];
                    g += p;
                }
                for (int k = 0; k <= i; ++k) {
                    volatile double p = (-g) * d[static_cast<std::size_t>(k)];
                    v[static_cast<std::size_t>(k * n + j)] += p;
                }
            }
        }
        for (int k = 0; k <= i; ++k) v[static_cast<std::size_t>(k * n + i + 1)] = 0.0;
    }
    for (int j = 0; j < n; ++j) {
        d[static_cast<std::size_t>(j)] = v[static_cast<std::size_t>((n - 1) * n + j)];
        v[static_cast<std::size_t>((n - 1) * n + j)] = 0.0;
    }
    v[static_cast<std::size_t>((n - 1) * n + n - 1)] = 1.0;
    e[0] = 0.0;
}

// Reference tql2 on rows of W (from Test_EigenValueDecomposition.cs).
void reference_diagonalize(std::vector<double>& w, std::vector<double>& d,
                           std::vector<double>& e, int n) {
    for (int i = 1; i < n; ++i) e[static_cast<std::size_t>(i - 1)] = e[static_cast<std::size_t>(i)];
    e[static_cast<std::size_t>(n - 1)] = 0.0;
    double f = 0.0, tst1 = 0.0;
    const double eps = std::pow(2.0, -52.0);
    for (int l = 0; l < n; ++l) {
        tst1 = std::max(tst1, std::fabs(d[static_cast<std::size_t>(l)]) +
                                  std::fabs(e[static_cast<std::size_t>(l)]));
        int m = l;
        while (m < n) {
            if (std::fabs(e[static_cast<std::size_t>(m)]) <= eps * tst1) break;
            ++m;
        }
        if (m > l) {
            int iter = 0;
            do {
                if (++iter > 60) throw std::runtime_error("no convergence");
                double g = d[static_cast<std::size_t>(l)];
                double p = (d[static_cast<std::size_t>(l + 1)] - g) /
                           (2.0 * e[static_cast<std::size_t>(l)]);
                double r = std::hypot(p, 1.0);
                if (p < 0.0) r = -r;
                d[static_cast<std::size_t>(l)] = e[static_cast<std::size_t>(l)] / (p + r);
                d[static_cast<std::size_t>(l + 1)] = e[static_cast<std::size_t>(l)] * (p + r);
                const double dl1 = d[static_cast<std::size_t>(l + 1)];
                double h = g - d[static_cast<std::size_t>(l)];
                for (int i = l + 2; i < n; ++i) d[static_cast<std::size_t>(i)] -= h;
                f += h;

                p = d[static_cast<std::size_t>(m)];
                double c = 1.0, c2 = c, c3 = c;
                const double el1 = e[static_cast<std::size_t>(l + 1)];
                double s = 0.0, s2 = 0.0;
                for (int i = m - 1; i >= l; --i) {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[static_cast<std::size_t>(i)];
                    h = c * p;
                    r = std::hypot(p, e[static_cast<std::size_t>(i)]);
                    e[static_cast<std::size_t>(i + 1)] = s * r;
                    s = e[static_cast<std::size_t>(i)] / r;
                    c = p / r;
                    p = c * d[static_cast<std::size_t>(i)] - s * g;
                    d[static_cast<std::size_t>(i + 1)] =
                        h + s * (c * g + s * d[static_cast<std::size_t>(i)]);
                    for (int k = 0; k < n; ++k) {
                        const double x = w[static_cast<std::size_t>(i * n + k)];
                        const double y = w[static_cast<std::size_t>((i + 1) * n + k)];
                        volatile double sx = s * x;
                        volatile double cy = c * y;
                        volatile double cx = c * x;
                        volatile double sy = s * y;
                        w[static_cast<std::size_t>((i + 1) * n + k)] = sx + cy;
                        w[static_cast<std::size_t>(i * n + k)] = cx - sy;
                    }
                }
                p = -s * s2 * c3 * el1 * e[static_cast<std::size_t>(l)] / dl1;
                e[static_cast<std::size_t>(l)] = s * p;
                d[static_cast<std::size_t>(l)] = c * p;
            } while (std::fabs(e[static_cast<std::size_t>(l)]) > eps * tst1);
        }
        d[static_cast<std::size_t>(l)] += f;
        e[static_cast<std::size_t>(l)] = 0.0;
    }
}

// ---------- 1. CrossProductKernel ----------

void test_cross_product_kernel() {
    // Compute over multiple segments including multi-block (> 2048 rows).
    {
        const int n = 5003, p = 11;
        std::mt19937 rng(1);
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        std::vector<double> z(static_cast<std::size_t>(n * p));
        for (int i = 0; i < n * p; ++i)
            z[static_cast<std::size_t>(i)] = dist(rng) * 2.0 - 1.0 + 0.1 * (i % p);
        const std::vector<int> left = {0, 3, 4, 5, 7, 9, 10};
        const std::vector<int> right = {2, 3, 8};
        const std::vector<int> segments = {0, 13, 2500, 5003};
        std::vector<std::vector<double>> results(3, std::vector<double>(21, 0.0));
        CrossProductKernel::compute(z, n, left, right, segments, results, false);

        for (int s = 0; s < 3; ++s) {
            const int r0 = segments[static_cast<std::size_t>(s)];
            const int r1 = segments[static_cast<std::size_t>(s + 1)];
            for (std::size_t r = 0; r < right.size(); ++r) {
                for (std::size_t l = 0; l < left.size(); ++l) {
                    double expected = 0.0;
                    for (int i = r0; i < r1; ++i)
                        expected += z[static_cast<std::size_t>(left[l] * n + i)] *
                                    z[static_cast<std::size_t>(right[r] * n + i)];
                    CHECK_NEAR(results[static_cast<std::size_t>(s)][r * left.size() + l],
                               expected,
                               1e-13 * std::max(1.0, std::fabs(expected)) * (r1 - r0));
                }
            }
        }
        // Reproducibility bit-for-bit.
        std::vector<std::vector<double>> again(3, std::vector<double>(21, 0.0));
        CrossProductKernel::compute(z, n, left, right, segments, again, false);
        for (int s = 0; s < 3; ++s)
            for (std::size_t i = 0; i < 21; ++i)
                check_same_bits(results[static_cast<std::size_t>(s)][i],
                                again[static_cast<std::size_t>(s)][i]);
    }

    // Symmetric compute mirrors exactly.
    {
        const int n = 3001, p = 9;
        std::mt19937 rng(2);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        std::vector<double> z(static_cast<std::size_t>(n * p));
        for (double& v : z) v = dist(rng);
        std::vector<int> all(static_cast<std::size_t>(p));
        std::iota(all.begin(), all.end(), 0);
        std::vector<std::vector<double>> res(1, std::vector<double>(static_cast<std::size_t>(p * p), 0.0));
        CrossProductKernel::compute(z, n, all, all, {0, n}, res, true);
        for (int a = 0; a < p; ++a) {
            for (int b = 0; b < p; ++b) {
                CHECK_EQ(res[0][static_cast<std::size_t>(a * p + b)],
                         res[0][static_cast<std::size_t>(b * p + a)]);
                double expected = 0.0;
                for (int i = 0; i < n; ++i)
                    expected += z[static_cast<std::size_t>(a * n + i)] *
                                z[static_cast<std::size_t>(b * n + i)];
                CHECK_NEAR(res[0][static_cast<std::size_t>(b * p + a)], expected,
                           1e-13 * n * std::max(1.0, std::fabs(expected)));
            }
        }
    }

    // RowMajorGram: 2D shifted, flat shifted, and unshifted overloads.
    {
        const int n = 2507, p = 7;
        std::mt19937 rng(3);
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        std::vector<std::vector<double>> x2d(static_cast<std::size_t>(n),
                                             std::vector<double>(static_cast<std::size_t>(p)));
        std::vector<double> xflat(static_cast<std::size_t>(n * p));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < p; ++j) {
                const double v = 100.0 + j + dist(rng);
                x2d[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = v;
                xflat[static_cast<std::size_t>(i * p + j)] = v;
            }
        }
        std::vector<double> shift(static_cast<std::size_t>(p));
        for (int j = 0; j < p; ++j) shift[static_cast<std::size_t>(j)] = x2d[0][static_cast<std::size_t>(j)];
        std::vector<double> sums2d, g2d, sums_flat, g_flat;
        CrossProductKernel::row_major_gram(x2d, shift, sums2d, g2d);
        CrossProductKernel::row_major_gram(xflat, n, p, shift, sums_flat, g_flat);

        for (int a = 0; a < p; ++a) {
            double s = 0.0;
            for (int i = 0; i < n; ++i)
                s += x2d[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)] -
                     shift[static_cast<std::size_t>(a)];
            CHECK_NEAR(sums2d[static_cast<std::size_t>(a)], s, 1e-12 * std::max(1.0, std::fabs(s)));
            check_same_bits(sums2d[static_cast<std::size_t>(a)],
                            sums_flat[static_cast<std::size_t>(a)]);
            for (int b = 0; b < p; ++b) {
                double e = 0.0;
                for (int i = 0; i < n; ++i)
                    e += (x2d[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)] -
                          shift[static_cast<std::size_t>(a)]) *
                         (x2d[static_cast<std::size_t>(i)][static_cast<std::size_t>(b)] -
                          shift[static_cast<std::size_t>(b)]);
                CHECK_NEAR(g2d[static_cast<std::size_t>(a * p + b)], e,
                           1e-12 * std::max(1.0, std::fabs(e)));
                CHECK_EQ(g2d[static_cast<std::size_t>(a * p + b)],
                         g2d[static_cast<std::size_t>(b * p + a)]);
                check_same_bits(g2d[static_cast<std::size_t>(a * p + b)],
                                g_flat[static_cast<std::size_t>(a * p + b)]);
            }
        }
    }

    // Dot, Axpy, Dot4x2, and NaN propagation.
    {
        std::mt19937 rng(4);
        std::uniform_real_distribution<double> dist(-0.5, 0.5);
        for (int len = 0; len <= 19; ++len) {
            std::vector<double> x(static_cast<std::size_t>(len + 3));
            std::vector<double> y(static_cast<std::size_t>(len + 5));
            for (double& v : x) v = dist(rng);
            for (double& v : y) v = dist(rng);
            double expected = 0.0;
            for (int i = 0; i < len; ++i)
                expected += x[static_cast<std::size_t>(3 + i)] * y[static_cast<std::size_t>(2 + i)];
            CHECK_NEAR(CrossProductKernel::dot(x, 3, y, 2, len), expected, 1e-14);

            std::vector<double> copy = y;
            CrossProductKernel::axpy(-1.5, x, 1, y, 4, len);
            for (int i = 0; i < static_cast<int>(y.size()); ++i) {
                const double e = (i >= 4 && i < 4 + len)
                                     ? copy[static_cast<std::size_t>(i)] +
                                           (-1.5) * x[static_cast<std::size_t>(i - 3)]
                                     : copy[static_cast<std::size_t>(i)];
                CHECK_NEAR(y[static_cast<std::size_t>(i)], e, 1e-15);
            }
        }
        const std::vector<double> nan_v = {1, 2, std::numeric_limits<double>::quiet_NaN(), 4, 5, 6};
        CHECK_TRUE(std::isnan(CrossProductKernel::dot(nan_v, 0, nan_v, 0, 6)));

        std::vector<double> s(8, 0.0);
        std::vector<double> ints(32);
        for (int i = 0; i < 32; ++i) ints[static_cast<std::size_t>(i)] = static_cast<double>(i % 7 - 3);
        CrossProductKernel::dot4x2(ints, 0, 4, 8, 12, ints, 16, 20, 11, s);
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 2; ++c) {
                double expected = 0.0;
                for (int i = 0; i < 11; ++i)
                    expected += ints[static_cast<std::size_t>(4 * r + i)] *
                                ints[static_cast<std::size_t>(16 + 4 * c + i)];
                CHECK_EQ(s[static_cast<std::size_t>(2 * r + c)], expected);
            }
        }
        ints[5] = std::numeric_limits<double>::quiet_NaN();
        CrossProductKernel::dot4x2(ints, 0, 4, 8, 12, ints, 16, 20, 8, s);
        CHECK_TRUE(std::isnan(s[0]) && std::isnan(s[2]));
    }
}

// ---------- 2. CholeskyKernel ----------

void test_cholesky_kernel() {
    // Known integer factor; strict upper triangle untouched.
    {
        std::vector<double> a = {16, 4, 8, 4, 5, -4, 8, -4, 22};
        int row = 0;
        double pivot = 0.0;
        CHECK_TRUE(CholeskyKernel::try_factor(a, 0, 3, 3, 0.0, nullptr, row, pivot));
        CHECK_EQ(row, -1);
        CHECK_TRUE(std::isnan(pivot));
        const double expected[9] = {4, 4, 8, 1, 2, -4, 2, -3, 3};
        for (int i = 0; i < 9; ++i) CHECK_EQ(a[static_cast<std::size_t>(i)], expected[i]);
    }

    // Factor, solve, inverse residuals across block boundary (128).
    for (int n : {1, 2, 5, 31, 128, 129, 200}) {
        const std::vector<double> a = make_spd_flat(n, static_cast<std::uint32_t>(n + 10), 0.01);
        std::vector<double> l = a;
        std::vector<double> orig_diag(static_cast<std::size_t>(n));
        int row = 0;
        double pivot = 0.0;
        CHECK_TRUE(CholeskyKernel::try_factor(
            l, 0, n, n, CholeskyDecomposition::default_relative_tolerance(n), &orig_diag, row, pivot));

        double scale = 0.0;
        for (double v : a) scale = std::max(scale, std::fabs(v));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = 0.0;
                for (int k = 0; k <= j; ++k)
                    s += l[static_cast<std::size_t>(i * n + k)] *
                         l[static_cast<std::size_t>(j * n + k)];
                CHECK_NEAR(s, a[static_cast<std::size_t>(i * n + j)],
                           2.0 * n * 2.22e-16 * scale);
            }
        }

        // Two RHS solved via solve_lower_rows + solve_upper.
        std::mt19937 rng(static_cast<std::uint32_t>(n + 100));
        std::uniform_real_distribution<double> dist(-0.5, 0.5);
        std::vector<double> b(static_cast<std::size_t>(2 * n));
        for (double& v : b) v = dist(rng);
        std::vector<double> x = b;
        CholeskyKernel::solve_lower_rows(l, 0, n, n, x, 0, 2, nullptr);
        CholeskyKernel::solve_upper(l, 0, n, n, x, 0);
        CholeskyKernel::solve_upper(l, 0, n, n, x, n);
        for (int p = 0; p < 2; ++p) {
            for (int i = 0; i < n; ++i) {
                double s = 0.0;
                for (int k = 0; k < n; ++k)
                    s += a[static_cast<std::size_t>(i * n + k)] *
                         x[static_cast<std::size_t>(p * n + k)];
                CHECK_NEAR(s, b[static_cast<std::size_t>(p * n + i)], 1e-10);
            }
        }

        if (n <= 130) {
            std::vector<double> w = l;
            std::vector<double> t(static_cast<std::size_t>(n * n), 0.0);
            std::vector<double> diag(static_cast<std::size_t>(n), 0.0);
            CholeskyKernel::invert(w, n, t, diag);
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    double s = 0.0;
                    for (int k = 0; k < n; ++k) {
                        const double inv = (k == j)
                                               ? diag[static_cast<std::size_t>(k)]
                                               : (k < j ? w[static_cast<std::size_t>(k * n + j)]
                                                        : w[static_cast<std::size_t>(j * n + k)]);
                        s += a[static_cast<std::size_t>(i * n + k)] * inv;
                    }
                    CHECK_NEAR(s, i == j ? 1.0 : 0.0, 1e-9);
                }
            }
        }
    }

    // Offset and leading dimension match compact storage bit-for-bit, leaving sentinels intact.
    for (int n : {3, 17, 130}) {
        const std::vector<double> a = make_spd_flat(n, static_cast<std::uint32_t>(7 * n), 0.1);
        const int ld = n + 5, row_offset = 2, col_offset = 3;
        std::vector<double> big(static_cast<std::size_t>((n + row_offset + 1) * ld), -999.0);
        const int offset = row_offset * ld + col_offset;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                big[static_cast<std::size_t>(offset + i * ld + j)] =
                    a[static_cast<std::size_t>(i * n + j)];
        const std::vector<double> sentinel = big;

        std::vector<double> compact = a;
        int row = 0;
        double pivot = 0.0;
        CHECK_TRUE(CholeskyKernel::try_factor(compact, 0, n, n, 0.0, nullptr, row, pivot));
        CHECK_TRUE(CholeskyKernel::try_factor(big, offset, ld, n, 0.0, nullptr, row, pivot));
        for (int idx = 0; idx < static_cast<int>(big.size()); ++idx) {
            const int r = idx / ld - row_offset;
            const int c = idx % ld - col_offset;
            const bool in_lower = r >= 0 && r < n && c >= 0 && c <= r;
            if (in_lower) {
                check_same_bits(compact[static_cast<std::size_t>(r * n + c)],
                                big[static_cast<std::size_t>(idx)]);
            } else {
                CHECK_EQ(sentinel[static_cast<std::size_t>(idx)],
                         big[static_cast<std::size_t>(idx)]);
            }
        }
    }

    // Rejected pivots: indefinite, near-singular (relative vs absolute), NaN.
    {
        std::vector<double> indefinite = {1, 2, 2, 1};
        int row = 0;
        double pivot = 0.0;
        CHECK_TRUE(!CholeskyKernel::try_factor(indefinite, 0, 2, 2, 0.0, nullptr, row, pivot));
        CHECK_EQ(row, 1);
        CHECK_EQ(pivot, -3.0);

        const double rho = 0.99999999999999978;
        std::vector<double> near_sing = {1, rho, rho, 1};
        std::vector<double> near_sing_abs = near_sing;
        CHECK_TRUE(!CholeskyKernel::try_factor(
            near_sing, 0, 2, 2, CholeskyDecomposition::default_relative_tolerance(2), nullptr, row,
            pivot));
        CHECK_EQ(row, 1);
        CHECK_EQ(pivot, 4.440892098500626e-16);
        CHECK_TRUE(CholeskyKernel::try_factor(near_sing_abs, 0, 2, 2, 0.0, nullptr, row, pivot));

        std::vector<double> nan_m = {4, std::numeric_limits<double>::quiet_NaN(),
                                     std::numeric_limits<double>::quiet_NaN(), 4};
        CHECK_TRUE(!CholeskyKernel::try_factor(nan_m, 0, 2, 2, 0.0, nullptr, row, pivot));
        CHECK_EQ(row, 1);
        CHECK_TRUE(std::isnan(pivot));
    }

    // solve_lower_rows with start indices matches dense solve.
    {
        const int n = 150, m = 20;
        std::vector<double> l = make_spd_flat(n, 3, 0.05);
        int row = 0;
        double pivot = 0.0;
        CHECK_TRUE(CholeskyKernel::try_factor(l, 0, n, n, 0.0, nullptr, row, pivot));
        std::mt19937 rng(5);
        std::uniform_real_distribution<double> dist(-0.5, 0.5);
        std::vector<double> x(static_cast<std::size_t>(m * n), 0.0);
        std::vector<int> start(static_cast<std::size_t>(m), 0);
        for (int p = 0; p < m; ++p) {
            start[static_cast<std::size_t>(p)] = (p * 11) % n;
            for (int i = start[static_cast<std::size_t>(p)]; i < n; ++i)
                x[static_cast<std::size_t>(p * n + i)] = dist(rng);
        }
        std::vector<double> dense = x;
        CholeskyKernel::solve_lower_rows(l, 0, n, n, x, 0, m, &start);
        CholeskyKernel::solve_lower_rows(l, 0, n, n, dense, 0, m, nullptr);
        for (int p = 0; p < m; ++p) {
            for (int i = 0; i < n; ++i) {
                if (i < start[static_cast<std::size_t>(p)])
                    CHECK_EQ(x[static_cast<std::size_t>(p * n + i)], 0.0);
                CHECK_NEAR(x[static_cast<std::size_t>(p * n + i)],
                           dense[static_cast<std::size_t>(p * n + i)],
                           1e-12 * std::max(1.0, std::fabs(dense[static_cast<std::size_t>(p * n + i)])));
            }
        }
    }
}

// ---------- 3. CholeskyDecomposition (TryCholesky + Blocked >= 16) ----------

void test_cholesky_decomposition_v230() {
    // TryCholesky on SPD matches constructor bit-for-bit with jitter = 0.
    {
        Matrix m(3, 3, {16, 4, 8, 4, 5, -4, 8, -4, 22});
        std::optional<CholeskyDecomposition> chol;
        double jitter = -1.0;
        CHECK_TRUE(CholeskyDecomposition::try_cholesky(m, chol, jitter));
        CHECK_TRUE(chol.has_value());
        CHECK_EQ(jitter, 0.0);
        CholeskyDecomposition ref(m);
        CHECK_EQ(chol->relative_tolerance(), ref.relative_tolerance());
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) check_same_bits(ref.l()(i, j), chol->l()(i, j));
        check_same_bits(ref.log_determinant(), chol->log_determinant());

        // 0x0 matrix.
        CHECK_TRUE(CholeskyDecomposition::try_cholesky(Matrix(0), chol, jitter));
        CHECK_TRUE(chol.has_value());
        CHECK_EQ(jitter, 0.0);
        CHECK_EQ(chol->l().number_of_rows(), 0);
    }

    // TryCholesky on rank-deficient matrix uses first jitter (5/3 * 1e-10).
    {
        Matrix m(3, 3, {2.0, 0.5, 2.0, 0.5, 1.0, 0.5, 2.0, 0.5, 2.0});
        std::optional<CholeskyDecomposition> chol;
        double jitter = 0.0;
        CHECK_TRUE(CholeskyDecomposition::try_cholesky(m, chol, jitter));
        CHECK_TRUE(chol.has_value());
        CHECK_EQ(jitter, (5.0 / 3.0) * 1e-10);
        Matrix prod = chol->l() * chol->l().transpose();
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double expected = m(i, j) + (i == j ? jitter : 0.0);
                CHECK_EQ(chol->a()(i, j), expected);
                CHECK_NEAR(prod(i, j), expected, 1e-15);
            }
        }
        // Input unmodified.
        CHECK_EQ(m(0, 0), 2.0);

        // Rescaling rescales jitter.
        Matrix scaled = m * 1e6;
        double scaled_jitter = 0.0;
        CHECK_TRUE(CholeskyDecomposition::try_cholesky(scaled, chol, scaled_jitter));
        CHECK_NEAR(scaled_jitter, jitter * 1e6, 1e-12 * scaled_jitter);

        // Zero 1x1 matrix uses unit scale.
        CHECK_TRUE(CholeskyDecomposition::try_cholesky(Matrix(1), chol, jitter));
        CHECK_EQ(jitter, 1e-10);
        CHECK_EQ(chol->l()(0, 0), std::sqrt(1e-10));
    }

    // TryCholesky on indefinite matrix.
    {
        Matrix m(2, 2, {1.0, 2.0, 2.0, 1.0});
        std::optional<CholeskyDecomposition> chol;
        double jitter = 0.0;
        CHECK_TRUE(!CholeskyDecomposition::try_cholesky(m, chol, jitter));
        CHECK_TRUE(!chol.has_value());
        CHECK_TRUE(std::isnan(jitter));

        // Max jitter raised to 10 -> succeeds at 10.
        CHECK_TRUE(CholeskyDecomposition::try_cholesky(m, 1e-10, 10.0, chol, jitter));
        CHECK_TRUE(chol.has_value());
        CHECK_EQ(jitter, 1.0 * 1e-10 * std::pow(10.0, 11.0));
        const double a = 1.0 + jitter;
        CHECK_NEAR(chol->l()(0, 0), std::sqrt(a), 1e-14);
        CHECK_NEAR(chol->l()(1, 0), 2.0 / std::sqrt(a), 1e-14);
        CHECK_NEAR(chol->l()(1, 1), std::sqrt(a - 4.0 / a), 1e-14);
        CHECK_EQ(chol->l()(0, 1), 0.0);

        // Negative 1x1 fails default ladder.
        CHECK_TRUE(!CholeskyDecomposition::try_cholesky(Matrix(1, 1, {-1.0}), chol, jitter));
        CHECK_TRUE(!chol.has_value());
        CHECK_TRUE(std::isnan(jitter));
    }

    // TryCholesky invalid inputs.
    {
        std::optional<CholeskyDecomposition> chol;
        double jitter = 0.0;
        Matrix nan_m(2, 2, {1.0, std::numeric_limits<double>::quiet_NaN(),
                            std::numeric_limits<double>::quiet_NaN(), 1.0});
        CHECK_TRUE(!CholeskyDecomposition::try_cholesky(nan_m, chol, jitter));
        CHECK_TRUE(!chol.has_value());
        CHECK_TRUE(std::isnan(jitter));

        Matrix inf_m(2, 2, {std::numeric_limits<double>::infinity(), 0.0, 0.0, 1.0});
        CHECK_TRUE(!CholeskyDecomposition::try_cholesky(inf_m, chol, jitter));

        CHECK_THROWS(CholeskyDecomposition::try_cholesky(Matrix(2, 3), chol, jitter));
        Matrix id = Matrix::identity(2);
        CHECK_THROWS(CholeskyDecomposition::try_cholesky(id, 0.0, 1.0, chol, jitter));
        CHECK_THROWS(CholeskyDecomposition::try_cholesky(
            id, std::numeric_limits<double>::quiet_NaN(), 1.0, chol, jitter));
        CHECK_THROWS(CholeskyDecomposition::try_cholesky(id, 1e-2, 1e-3, chol, jitter));
        CHECK_THROWS(CholeskyDecomposition::try_cholesky(
            id, 1e-2, std::numeric_limits<double>::infinity(), chol, jitter));
    }

    // Blocked Cholesky (n >= 16) matches v2.2.0 scalar loop and solves/inverts accurately.
    for (int n : {1, 5, 15, 16, 40, 140}) {
        Matrix A = make_spd_matrix(n, static_cast<std::uint32_t>(n + 77), 0.5);
        const double tol = CholeskyDecomposition::default_relative_tolerance(n);
        Matrix lower(0), ref_lower(0);
        int row = 0, ref_row = 0;
        double pivot = 0.0, ref_pivot = 0.0;
        CHECK_TRUE(CholeskyDecomposition::try_factorize(A, tol, lower, row, pivot));
        CHECK_TRUE(reference_cholesky(A, tol, ref_lower, ref_row, ref_pivot));
        CHECK_EQ(row, ref_row);

        double scale_l = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) scale_l = std::max(scale_l, std::fabs(ref_lower(i, j)));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (n < CholeskyDecomposition::kBlockedDimension) {
                    check_same_bits(ref_lower(i, j), lower(i, j), "chol_scalar");
                } else {
                    CHECK_NEAR(lower(i, j), ref_lower(i, j), 1e-13 * std::max(1.0, scale_l));
                }
            }
        }

        CholeskyDecomposition chol(A);
        std::mt19937 rng(static_cast<std::uint32_t>(n + 500));
        std::uniform_real_distribution<double> dist(-0.5, 0.5);
        std::vector<double> bv(static_cast<std::size_t>(n));
        for (double& v : bv) v = dist(rng);
        Vector b(bv);
        Vector x = chol.solve(b);
        Vector y = chol.forward(b);
        Vector z = chol.backward(b);
        const Matrix& L = chol.l();
        for (int i = 0; i < n; ++i) {
            double ax = 0.0, ly = 0.0, ltz = 0.0;
            for (int k = 0; k < n; ++k) {
                ax += A(i, k) * x[k];
                ly += L(i, k) * y[k];
                ltz += L(k, i) * z[k];
            }
            CHECK_NEAR(ax, bv[static_cast<std::size_t>(i)], 1e-11);
            CHECK_NEAR(ly, bv[static_cast<std::size_t>(i)], 1e-12);
            CHECK_NEAR(ltz, bv[static_cast<std::size_t>(i)], 1e-11);
        }
        Matrix inv = chol.inverse_a();
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double s = 0.0;
                for (int k = 0; k < n; ++k) s += A(i, k) * inv(k, j);
                CHECK_NEAR(s, i == j ? 1.0 : 0.0, 1e-10);
                CHECK_EQ(inv(i, j), inv(j, i));
            }
        }
    }
}

// ---------- 4. EigenValueDecomposition & TridiagonalKernel ----------

void test_eigenvalue_decomposition_v230() {
    // QL known 4x4 oracle values (Test_QL_KnownValues).
    {
        Matrix A(4, 4,
                 {4.0, 1.0, -2.0, 0.5, 1.0, 3.0, 0.0, 1.5, -2.0, 0.0, 5.0, -1.0, 0.5, 1.5, -1.0,
                  2.0});
        const double exact[4] = {0.641278407914022, 2.4510237937334756, 3.858181525316084,
                                 7.049516273036418};
        EigenValueDecomposition evd(A, EigenSolverMethod::QL);
        CHECK_TRUE(evd.is_converged());
        for (int i = 0; i < 4; ++i) {
            CHECK_NEAR(evd.eigen_values()[i], exact[i], 4e-15 * 7.05);
            double norm = 0.0;
            for (int k = 0; k < 4; ++k) {
                double av = 0.0;
                for (int m = 0; m < 4; ++m) av += A(k, m) * evd.eigen_vectors()(m, i);
                CHECK_NEAR(av, evd.eigen_values()[i] * evd.eigen_vectors()(k, i), 1e-14);
                norm += evd.eigen_vectors()(k, i) * evd.eigen_vectors()(k, i);
            }
            CHECK_NEAR(norm, 1.0, 1e-15);
        }
        CHECK_EQ(evd.a()(0, 0), 4.0);
    }

    // QL vs Cyclic Jacobi vs 1-arg default ctor, plus 0x0 and invalid enum.
    for (int n : {1, 2, 5, 17, 60}) {
        Matrix A = make_spd_matrix(n, static_cast<std::uint32_t>(n + 42), 0.0);
        EigenValueDecomposition ql(A, EigenSolverMethod::QL);
        EigenValueDecomposition jacobi(A, EigenSolverMethod::Jacobi);
        EigenValueDecomposition by_default(A);
        CHECK_TRUE(ql.is_converged());
        CHECK_TRUE(jacobi.is_converged());
        CHECK_TRUE(by_default.is_converged());

        double scale = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) scale = std::max(scale, std::fabs(A(i, j)));
        std::vector<double> sorted_jacobi = jacobi.eigen_values().to_array();
        std::sort(sorted_jacobi.begin(), sorted_jacobi.end());

        for (int i = 0; i < n; ++i) {
            if (i > 0) CHECK_TRUE(ql.eigen_values()[i - 1] <= ql.eigen_values()[i]);
            CHECK_NEAR(ql.eigen_values()[i], sorted_jacobi[static_cast<std::size_t>(i)],
                       1e-12 * std::max(1.0, scale));
            check_same_bits(by_default.eigen_values()[i], jacobi.eigen_values()[i]);
            for (int k = 0; k < n; ++k) {
                check_same_bits(by_default.eigen_vectors()(k, i), jacobi.eigen_vectors()(k, i));
                double av = 0.0;
                for (int m = 0; m < n; ++m) av += A(k, m) * ql.eigen_vectors()(m, i);
                CHECK_NEAR(av, ql.eigen_values()[i] * ql.eigen_vectors()(k, i),
                           50.0 * n * 2.2e-16 * std::max(1.0, scale));
            }
            for (int j = 0; j <= i; ++j) {
                double dot = 0.0;
                for (int k = 0; k < n; ++k)
                    dot += ql.eigen_vectors()(k, i) * ql.eigen_vectors()(k, j);
                CHECK_NEAR(dot, i == j ? 1.0 : 0.0, 1e-13);
            }
        }
    }

    // 0x0, invalid enum, non-finite rejection.
    {
        EigenValueDecomposition empty_ql(Matrix(0), EigenSolverMethod::QL);
        CHECK_EQ(empty_ql.eigen_values().length(), 0);
        CHECK_TRUE(empty_ql.is_converged());

        EigenValueDecomposition empty_j(Matrix(0));
        CHECK_EQ(empty_j.eigen_values().length(), 0);
        CHECK_TRUE(empty_j.is_converged());

        CHECK_THROWS(EigenValueDecomposition(Matrix::identity(2),
                                             static_cast<EigenSolverMethod>(7)));
        CHECK_THROWS(EigenValueDecomposition(
            Matrix(2, 2, {1.0, std::numeric_limits<double>::quiet_NaN(),
                          std::numeric_limits<double>::quiet_NaN(), 2.0})));
        CHECK_THROWS(EigenValueDecomposition(
            Matrix(2, 2, {std::numeric_limits<double>::infinity(), 0.0, 0.0, 2.0})));
    }

    // 50x50 tridiagonal Toeplitz (needs > 2000 rotations; pins scaled cyclic Jacobi limit).
    {
        const int n = 50;
        Matrix A(n);
        for (int i = 0; i < n; ++i) {
            A(i, i) = 2.0;
            if (i > 0) A(i, i - 1) = A(i - 1, i) = -1.0;
        }
        EigenValueDecomposition eig(A);
        CHECK_TRUE(eig.is_converged());
        std::vector<double> computed = eig.eigen_values().to_array();
        std::sort(computed.begin(), computed.end());
        for (int k = 1; k <= n; ++k) {
            const double exact = 2.0 - 2.0 * std::cos(k * kPi / (n + 1));
            CHECK_NEAR(computed[static_cast<std::size_t>(k - 1)], exact, 1e-10);
        }
    }

    // DecomposeTridiagonal matches column-indexed reference bitwise (including zero columns,
    // repeated diagonal, and 1-ULP perturbed lower triangle).
    {
        auto assert_matches_ref = [](const std::vector<double>& input,
                                     const std::vector<double>& symmetric, int n) {
            std::vector<double> v = symmetric;
            std::vector<double> d(static_cast<std::size_t>(n), 0.0);
            std::vector<double> e(static_cast<std::size_t>(n), 0.0);
            reference_tridiagonalize(v, d, e, n);
            for (int i = 0; i < n; ++i)
                for (int j = i + 1; j < n; ++j)
                    std::swap(v[static_cast<std::size_t>(i * n + j)],
                              v[static_cast<std::size_t>(j * n + i)]);
            reference_diagonalize(v, d, e, n);
            std::vector<int> order(static_cast<std::size_t>(n));
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int x, int y) {
                const double dx = d[static_cast<std::size_t>(x)];
                const double dy = d[static_cast<std::size_t>(y)];
                return dy != dx ? (dx > dy) : (x < y);
            });

            std::vector<double> work = input;
            std::vector<double> values, vectors;
            EigenValueDecomposition::decompose_tridiagonal(work, n, values, vectors);
            for (int i = 0; i < n; ++i) {
                const int idx = order[static_cast<std::size_t>(i)];
                check_same_bits(d[static_cast<std::size_t>(idx)],
                                values[static_cast<std::size_t>(i)], "tridiag_val");
                for (int k = 0; k < n; ++k) {
                    check_same_bits(v[static_cast<std::size_t>(idx * n + k)],
                                    vectors[static_cast<std::size_t>(i * n + k)], "tridiag_vec");
                }
            }
        };

        for (int n : {1, 2, 7, 16, 33, 64, 130}) {
            std::vector<double> A = make_spd_flat(n, static_cast<std::uint32_t>(1000 + n), 0.0);
            assert_matches_ref(A, A, n);

            // Perturb lower triangle by 1 ULP; upper triangle is canonical.
            std::vector<double> perturbed = A;
            for (int i = 1; i < n; ++i) {
                for (int j = 0; j < i; j += 3) {
                    const std::size_t pos = static_cast<std::size_t>(i * n + j);
                    perturbed[pos] = bits_to_double(double_bits(perturbed[pos]) + 1ULL);
                }
            }
            assert_matches_ref(perturbed, A, n);

            if (n >= 16) {
                // Zero columns exercise the scale == 0 branch of tred2.
                std::vector<double> Z = A;
                for (int z : {0, n / 3, n - 2})
                    for (int k = 0; k < n; ++k)
                        Z[static_cast<std::size_t>(z * n + k)] =
                            Z[static_cast<std::size_t>(k * n + z)] = 0.0;
                assert_matches_ref(Z, Z, n);
            }
        }

        // Diagonal matrix with repeated eigenvalues.
        {
            const int n = 37;
            std::vector<double> D(static_cast<std::size_t>(n * n), 0.0);
            for (int i = 0; i < n; ++i) D[static_cast<std::size_t>(i * n + i)] = 1.0 + (i % 3);
            assert_matches_ref(D, D, n);
        }
    }
}

// ---------- 5. LUDecomposition ----------

void test_lu_decomposition_v230() {
    // Rectangular RHS Solve(Matrix) and non-square rejection.
    {
        Matrix A(3, 3, {4, 1, 0, 1, 3, 1, 0, 1, 2});
        Matrix X(3, 2, {1, -2, 0.5, 3, -1, 0.25});
        Matrix B = A * X;
        Matrix solved = LUDecomposition(A).solve(B);
        CHECK_EQ(solved.number_of_rows(), 3);
        CHECK_EQ(solved.number_of_columns(), 2);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 2; ++j) CHECK_NEAR(solved(i, j), X(i, j), 1e-14);
        Matrix wide = LUDecomposition(A).solve(Matrix(3, 5));
        CHECK_EQ(wide.number_of_rows(), 3);
        CHECK_EQ(wide.number_of_columns(), 5);

        CHECK_THROWS(LUDecomposition(Matrix(2, 3, {1, 2, 3, 4, 5, 6})));
        CHECK_THROWS(LUDecomposition(Matrix(3, 2)));
    }

    // Large n >= 32 (eliminate_by_rows) matches scalar LU bit-for-bit, including -0.0 & singular.
    for (int n : {8, 31, 32, 48}) {
        std::mt19937 rng(static_cast<std::uint32_t>(100 + n));
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        Matrix A(n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) A(i, j) = dist(rng);
        A(1, 2) = -0.0;
        A(n - 1, 0) = -0.0;

        // Reference scalar LU.
        Matrix ref = A.clone();
        std::vector<double> vv(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            double big = 0.0;
            for (int j = 0; j < n; ++j) big = std::max(big, std::fabs(ref(i, j)));
            vv[static_cast<std::size_t>(i)] = 1.0 / big;
        }
        for (int k = 0; k < n; ++k) {
            double big = 0.0;
            int imax = k;
            for (int i = k; i < n; ++i) {
                const double temp = vv[static_cast<std::size_t>(i)] * std::fabs(ref(i, k));
                if (temp > big) {
                    big = temp;
                    imax = i;
                }
            }
            if (k != imax) {
                for (int j = 0; j < n; ++j) std::swap(ref(imax, j), ref(k, j));
                vv[static_cast<std::size_t>(imax)] = vv[static_cast<std::size_t>(k)];
            }
            if (ref(k, k) == 0.0) ref(k, k) = 1.0e-40;
            for (int i = k + 1; i < n; ++i) {
                ref(i, k) /= ref(k, k);
                for (int j = k + 1; j < n; ++j) {
                    volatile double prod = (-ref(i, k)) * ref(k, j);
                    ref(i, j) += prod;
                }
            }
        }

        LUDecomposition lu(A);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) check_same_bits(ref(i, j), lu.lu()(i, j), "lu");
    }
}

// ---------- 6. QRDecomposition ----------

void test_qr_decomposition_v230() {
    // Rank-deficient rejection in both solve(Vector) and solve(Matrix).
    {
        QRDecomposition deficient(Matrix(3, 2, {1, 2, 2, 4, 3, 6}));
        CHECK_THROWS(deficient.solve(Vector(std::vector<double>{1, 2, 3})));
        CHECK_THROWS(deficient.solve(Matrix(3, 1)));

        Matrix A(4, 2, {1, 0, 1, 1, 1, 2, 1, 3});
        Vector x = QRDecomposition(A).solve(Vector(std::vector<double>{1, 3, 5, 7}));
        CHECK_NEAR(x[0], 1.0, 1e-13);
        CHECK_NEAR(x[1], 2.0, 1e-13);
    }

    // Textbook R and extreme scaled norms (1e200 and 1e-200).
    {
        Matrix A(3, 3, {12, -51, 4, 6, 167, -68, -4, 24, -41});
        Matrix R = QRDecomposition(A).r();
        const double expected[3][3] = {{-14, -21, 14}, {0, -175, 70}, {0, 0, -35}};
        for (int i = 0; i < 3; ++i) {
            const double sign = (R(i, i) >= 0.0 ? 1.0 : -1.0) * (expected[i][i] >= 0.0 ? 1.0 : -1.0);
            for (int j = 0; j < 3; ++j) CHECK_NEAR(sign * R(i, j), expected[i][j], 1e-12);
        }

        Matrix big = QRDecomposition(Matrix(2, 1, {1e200, 1e200})).r();
        CHECK_NEAR(big(0, 0), -std::sqrt(2.0) * 1e200, 1e-15 * 1e200);
        CHECK_NEAR(big(1, 0), 0.0, 1e-15 * 1e200);

        Matrix small = QRDecomposition(Matrix(2, 1, {1e-200, 1e-200})).r();
        CHECK_NEAR(small(0, 0), -std::sqrt(2.0) * 1e-200, 1e-15 * 1e-200);
        CHECK_NEAR(small(1, 0), 0.0, 1e-15 * 1e-200);
    }
}

// ---------- 7. SingularValueDecomposition ----------

void test_svd_v230() {
    // Rectangular Solve(Matrix) + wrong row count rejection.
    {
        Matrix A(4, 2, {1, 0, 1, 1, 1, 2, 1, 3});
        Matrix B(4, 2, {1, 2, 3, 1, 5, 0, 7, -1});
        SingularValueDecomposition svd(A);
        Matrix X = svd.solve(B);
        CHECK_EQ(X.number_of_rows(), 2);
        CHECK_EQ(X.number_of_columns(), 2);
        for (int j = 0; j < 2; ++j) {
            Vector col = svd.solve(Vector(std::vector<double>{B(0, j), B(1, j), B(2, j), B(3, j)}));
            for (int i = 0; i < 2; ++i) check_same_bits(col[i], X(i, j));
        }
        CHECK_NEAR(X(0, 0), 1.0, 1e-14);
        CHECK_NEAR(X(1, 0), 2.0, 1e-14);
        CHECK_NEAR(X(0, 1), 2.0, 1e-14);
        CHECK_NEAR(X(1, 1), -1.0, 1e-14);

        Matrix off = svd.solve(Matrix(4, 1, {0, 2, 1, 4}));
        CHECK_NEAR(off(0, 0), 0.1, 1e-14);
        CHECK_NEAR(off(1, 0), 1.1, 1e-14);

        CHECK_THROWS(svd.solve(Matrix(2, 1)));
    }

    // 0x0 empty matrix.
    {
        SingularValueDecomposition empty(Matrix(0));
        CHECK_EQ(empty.w().length(), 0);
        CHECK_EQ(empty.threshold(), 0.0);
        CHECK_EQ(empty.inverse_condition(), 0.0);
    }

    // Thresholded log pseudo-determinant.
    {
        Matrix A(3, 3, {2.0, 0.5, 2.0, 0.5, 1.0, 0.5, 2.0, 0.5, 2.0});
        SingularValueDecomposition svd(A);
        CHECK_EQ(svd.rank(), 2);
        CHECK_NEAR(svd.log_pseudo_determinant(-1.0), 1.2527629684953678, 1e-12);
    }
}

// ---------- 8. Matrix (IsSymmetric + TransposeMultiply) ----------

void test_matrix_v230() {
    // Scale-invariant and NaN-safe is_symmetric.
    CHECK_TRUE(!Matrix(2, 2, {1e-13, 0.5e-13, 0.6e-13, 1e-13}).is_symmetric());
    CHECK_TRUE(Matrix(2, 2, {1e6, 1e6 + 1e-7, 1e6, 2e6}).is_symmetric());
    CHECK_TRUE(!Matrix(2, 2, {1.0, 0.5, 0.5 + 1e-9, 1.0}).is_symmetric());
    CHECK_TRUE(Matrix(2, 2, {1.0, 0.5, 0.5 + 1e-13, 1.0}).is_symmetric());
    CHECK_TRUE(Matrix(2).is_symmetric());
    CHECK_TRUE(!Matrix(2, 2, {1.0, std::numeric_limits<double>::quiet_NaN(),
                              std::numeric_limits<double>::quiet_NaN(), 1.0})
                    .is_symmetric());
    CHECK_TRUE(!Matrix(2, 2, {std::numeric_limits<double>::quiet_NaN(), 1.0, 1.0, 2.0})
                    .is_symmetric());
    CHECK_TRUE(!Matrix(2, 3).is_symmetric());

    // TransposeMultiply: non-Gram bit-identical to A^T * B, Gram exact symmetry & accuracy.
    const int shapes[4][3] = {{9, 4, 5}, {50, 12, 20}, {100, 19, 19}, {7, 1, 9}};
    for (const auto& sh : shapes) {
        const int inner = sh[0], rows = sh[1], cols = sh[2];
        std::mt19937 rng(static_cast<std::uint32_t>(inner * 31 + rows * 7 + cols));
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        Matrix A(inner, rows);
        Matrix B(inner, cols);
        for (int i = 0; i < inner; ++i)
            for (int j = 0; j < rows; ++j) A(i, j) = dist(rng);
        for (int i = 0; i < inner; ++i)
            for (int j = 0; j < cols; ++j) B(i, j) = dist(rng);

        Matrix expected = A.transpose() * B;
        Matrix actual = A.transpose_multiply(B);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j) check_same_bits(expected(i, j), actual(i, j), "tmult");

        Matrix gram = A.transpose_multiply(A);
        Matrix exact_gram = A.transpose() * A;
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < rows; ++j) {
                check_same_bits(gram(i, j), gram(j, i));
                double scale = 0.0;
                for (int k = 0; k < inner; ++k) scale += std::fabs(A(k, i) * A(k, j));
                CHECK_NEAR(gram(i, j), exact_gram(i, j), 1e-14 * inner * std::max(1.0, scale));
            }
        }
    }
    CHECK_THROWS(Matrix(3, 2).transpose_multiply(Matrix(4, 2)));
}

// ---------- 9. GaussJordanElimination & MatrixRegularization & DecompositionMethod ----------

void test_gauss_jordan_and_regularization_v230() {
    // Invalid inputs rejected up front.
    {
        Matrix nan_a(2, 2, {std::numeric_limits<double>::quiet_NaN(), 1.0, 1.0, 2.0});
        Matrix empty_b(2, 0);
        CHECK_THROWS(gauss_jordan_solve(nan_a, empty_b));

        Matrix inf_a(2, 2, {std::numeric_limits<double>::infinity(), 1.0, 1.0, 2.0});
        CHECK_THROWS(gauss_jordan_solve(inf_a, empty_b));

        Matrix square(2, 2, {2, 1, 1, 2});
        Matrix short_b(1, 1);
        CHECK_THROWS(gauss_jordan_solve(square, short_b));

        Matrix wide(2, 3);
        Matrix wide_b(2, 0);
        CHECK_THROWS(gauss_jordan_solve(wide, wide_b));
    }

    // Solve A * X = B and invert A simultaneously.
    {
        Matrix A(2, 2, {4, 1, 1, 3});
        Matrix A_orig = A.clone();
        Matrix X_true(2, 2, {1.0, -2.0, 3.0, 0.5});
        Matrix B = A * X_true;
        gauss_jordan_solve(A, B);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) CHECK_NEAR(B(i, j), X_true(i, j), 1e-14);
        Matrix prod = A_orig * A;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) CHECK_NEAR(prod(i, j), i == j ? 1.0 : 0.0, 1e-14);
    }

    // MatrixRegularization preserves exact C# median <= 0 behavior.
    {
        Matrix neg(2, 2, {-2.0, 0.0, 0.0, -1.0});
        Matrix r = MatrixRegularization::regularize(neg);
        // median = -1.5, cap = 50 * -1.5 = -75, floor = 1e-6 -> li floored to 1e-6 then capped to -75.
        CHECK_NEAR(r(0, 0), -75.0, 1e-10);
        CHECK_NEAR(r(1, 1), -75.0, 1e-10);
    }

    // DecompositionMethod enum accessible.
    CHECK_TRUE(DecompositionMethod::Cholesky != DecompositionMethod::SingularValue);
}

}  // namespace

int main() {
    test_cross_product_kernel();
    test_cholesky_kernel();
    test_cholesky_decomposition_v230();
    test_eigenvalue_decomposition_v230();
    test_lu_decomposition_v230();
    test_qr_decomposition_v230();
    test_svd_v230();
    test_matrix_v230();
    test_gauss_jordan_and_regularization_v230();
    return chtest::summary("numerics_v230_linalg");
}
