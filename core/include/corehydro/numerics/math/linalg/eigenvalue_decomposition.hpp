// ported from: Numerics/Mathematics/Linear Algebra/EigenValueDecomposition.cs @ f97fb00
//
// Computes all eigenvalues and eigenvectors of a real SYMMETRIC matrix A = V * D * V^T using
// either the cyclic Jacobi rotation method (default, diagonal order) or Householder
// tridiagonalization (tred2) + implicit QL iterations (tql2) (ascending order).
//
// v2.3.0 sync (f97fb00):
// - Up-front validation of finite matrix entries (std::invalid_argument).
// - Cyclic Jacobi with rotation cap max(2000, 50*n*n) and is_converged() getter.
// - Two-argument constructor taking EigenSolverMethod (default Jacobi).
// - Householder tred2 + implicit QL tql2 via TridiagonalKernel, plus static
//   decompose_tridiagonal() (descending order, row-major eigenvectors, consumed by PCA).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/math/linalg/eigen_solver_method.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/tridiagonal_kernel.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::math::linalg {

class EigenValueDecomposition {
   public:
    // Constructs a new symmetric eigen-decomposition by the cyclic Jacobi method.
    explicit EigenValueDecomposition(const Matrix& A)
        : EigenValueDecomposition(A, EigenSolverMethod::Jacobi) {}

    // Constructs a new symmetric eigen-decomposition by the specified method.
    EigenValueDecomposition(const Matrix& A, EigenSolverMethod method)
        : n_(0), a_(0), eigen_vectors_(0), eigen_values_(0), is_converged_(false) {
        if (method != EigenSolverMethod::Jacobi && method != EigenSolverMethod::QL)
            throw std::out_of_range("Unknown eigen solver method.");
        if (A.number_of_rows() != A.number_of_columns())
            throw std::out_of_range("The matrix A must be square.");
        for (int i = 0; i < A.number_of_rows(); ++i) {
            for (int j = 0; j < A.number_of_columns(); ++j) {
                if (!corehydro::numerics::is_finite(A(i, j)))
                    throw std::invalid_argument(
                        "The matrix A must contain only finite entries.");
            }
        }
        if (!A.is_symmetric())
            throw std::invalid_argument(
                "The matrix A must be symmetric for this decomposition.");

        n_ = A.number_of_rows();
        a_ = A.clone();
        eigen_vectors_ = Matrix::identity(n_);
        eigen_values_ = Vector(n_);

        if (method == EigenSolverMethod::QL) {
            decompose_ascending(A);
            return;
        }

        const int n = n_;
        Matrix work = A.clone();
        double element_max = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                element_max = std::max(element_max, std::fabs(work(i, j)));
        const double tol = 1e-12 * element_max;
        const long long max_iter =
            std::max(2000LL, 50LL * static_cast<long long>(n) * static_cast<long long>(n));
        long long rotations = 0;

        while (rotations < max_iter) {
            bool rotated = false;
            for (int p = 0; p < n - 1 && rotations < max_iter; ++p) {
                for (int q = p + 1; q < n && rotations < max_iter; ++q) {
                    const double apq = work(p, q);
                    if (std::fabs(apq) <= tol) continue;
                    rotated = true;
                    ++rotations;

                    const double app = work(p, p);
                    const double aqq = work(q, q);

                    // Robust angle computation: theta = 0.5 * atan2(2*apq, aqq - app).
                    const double theta = 0.5 * std::atan2(2.0 * apq, aqq - app);
                    const double c = std::cos(theta);
                    const double s = std::sin(theta);

                    // Rotate the 2x2 pivot block exactly.
                    const double app_new = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                    const double aqq_new = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                    work(p, p) = app_new;
                    work(q, q) = aqq_new;
                    work(p, q) = work(q, p) = 0.0;

                    // Update the rest of the rows/cols (preserve symmetry).
                    for (int k = 0; k < n; ++k) {
                        if (k == p || k == q) continue;
                        const double aik = work(k, p);
                        const double akq = work(k, q);
                        const double akp_new = c * aik - s * akq;
                        const double akq_new = s * aik + c * akq;
                        work(k, p) = work(p, k) = akp_new;
                        work(k, q) = work(q, k) = akq_new;
                    }

                    // Accumulate eigenvectors: V = V * J(p, q).
                    for (int k = 0; k < n; ++k) {
                        const double vip = eigen_vectors_(k, p);
                        const double viq = eigen_vectors_(k, q);
                        eigen_vectors_(k, p) = c * vip - s * viq;
                        eigen_vectors_(k, q) = s * vip + c * viq;
                    }
                }
            }
            if (!rotated) {
                is_converged_ = true;
                break;
            }
        }

        // Extract eigenvalues from the diagonal of the rotated working copy.
        for (int i = 0; i < n; ++i) eigen_values_[i] = work(i, i);
    }

    // The retained input matrix A.
    const Matrix& a() const { return a_; }

    // The vector of eigenvalues (length n).
    const Vector& eigen_values() const { return eigen_values_; }

    // Gets whether the Jacobi iteration converged within the rotation limit.
    // Always true for EigenSolverMethod::QL (which throws on non-convergence).
    bool is_converged() const { return is_converged_; }

    // The matrix of eigenvectors (n x n). Each column corresponds to an eigenvalue.
    const Matrix& eigen_vectors() const { return eigen_vectors_; }

    // Returns the effective sample size based on Dutilleul's method (1993).
    double effective_sample_size() const {
        double spectral_scale = 0.0;
        for (int i = 0; i < eigen_values_.length(); ++i)
            spectral_scale = std::max(spectral_scale, std::fabs(eigen_values_[i]));
        if (spectral_scale == 0.0) return 0.0;
        double sum = 0.0;
        double sumsq = 0.0;
        for (int i = 0; i < eigen_values_.length(); ++i) {
            // Clip tiny negative eigenvalues that can appear from numerical error.
            double lambda = eigen_values_[i] / spectral_scale;
            if (lambda < 0.0 && std::fabs(lambda) <= 1e-10) lambda = 0.0;
            sum += lambda;
            sumsq += lambda * lambda;
        }
        if (sumsq == 0.0) return 0.0;
        return (sum * sum) / sumsq;
    }

    // Decomposes the p x p symmetric matrix A (flat row-major, overwritten in place) by
    // Householder tridiagonalization (tred2) and implicit QL (tql2). On return:
    //   `values` holds the p eigenvalues in DECREASING order (preserving original tie order);
    //   `vectors` holds p x p row-major where row i is the unit eigenvector of values[i].
    static void decompose_tridiagonal(std::vector<double>& a, int p,
                                      std::vector<double>& values,
                                      std::vector<double>& vectors) {
        if (p <= 0) {
            values.clear();
            vectors.clear();
            return;
        }
        std::vector<double> d(static_cast<std::size_t>(p), 0.0);
        std::vector<double> e(static_cast<std::size_t>(p), 0.0);
        tridiagonalize(a, d, e, p);
        diagonalize(a, d, e, p);

        // Sort into decreasing order, keeping the original order of ties.
        std::vector<int> order(static_cast<std::size_t>(p));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int x, int y) {
            const double dx = d[static_cast<std::size_t>(x)];
            const double dy = d[static_cast<std::size_t>(y)];
            const int cmp = corehydro::numerics::compare_double_total(dy, dx);
            return cmp != 0 ? (cmp < 0) : (x < y);
        });

        values.resize(static_cast<std::size_t>(p));
        vectors.resize(static_cast<std::size_t>(p) * static_cast<std::size_t>(p));
        for (int i = 0; i < p; ++i) {
            const int src = order[static_cast<std::size_t>(i)];
            values[static_cast<std::size_t>(i)] = d[static_cast<std::size_t>(src)];
            std::copy_n(a.begin() + static_cast<std::ptrdiff_t>(src * p), p,
                        vectors.begin() + static_cast<std::ptrdiff_t>(i * p));
        }
    }

   private:
    void decompose_ascending(const Matrix& A) {
        if (n_ > 0) {
            std::vector<double> flat(
                static_cast<std::size_t>(n_) * static_cast<std::size_t>(n_));
            for (int i = 0; i < n_; ++i)
                for (int j = 0; j < n_; ++j)
                    flat[static_cast<std::size_t>(i * n_ + j)] = A(i, j);
            std::vector<double> values;
            std::vector<double> vectors;
            decompose_tridiagonal(flat, n_, values, vectors);
            for (int i = 0; i < n_; ++i) {
                const int source = n_ - 1 - i;
                eigen_values_[i] = values[static_cast<std::size_t>(source)];
                for (int k = 0; k < n_; ++k)
                    eigen_vectors_(k, i) = vectors[static_cast<std::size_t>(source * n_ + k)];
            }
        }
        is_converged_ = true;
    }

    // Householder reduction to tridiagonal form with accumulated transformations (tred2) on
    // the transposed layout (EigenValueDecomposition.cs:350-435).
    static void tridiagonalize(std::vector<double>& v, std::vector<double>& d,
                               std::vector<double>& e, int n) {
        for (int r = 1; r < n; ++r)
            for (int c = 0; c < r; ++c)
                v[static_cast<std::size_t>(r * n + c)] =
                    v[static_cast<std::size_t>(c * n + r)];
        for (int j = 0; j < n; ++j)
            d[static_cast<std::size_t>(j)] = v[static_cast<std::size_t>(j * n + n - 1)];

        for (int i = n - 1; i > 0; --i) {
            double scale = 0.0;
            double h = 0.0;
            for (int k = 0; k < i; ++k) scale += std::fabs(d[static_cast<std::size_t>(k)]);
            if (scale == 0.0) {
                e[static_cast<std::size_t>(i)] = d[static_cast<std::size_t>(i - 1)];
                for (int j = 0; j < i; ++j) {
                    d[static_cast<std::size_t>(j)] =
                        v[static_cast<std::size_t>(j * n + i - 1)];
                    v[static_cast<std::size_t>(j * n + i)] = 0.0;
                    v[static_cast<std::size_t>(i * n + j)] = 0.0;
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

                const int u = i * n;
                std::copy_n(d.begin(), i, v.begin() + static_cast<std::ptrdiff_t>(u));
                TridiagonalKernel::column_sums(v, n, d, e, i);
                f = 0.0;
                for (int j = 0; j < i; ++j) {
                    e[static_cast<std::size_t>(j)] /= h;
                    f += e[static_cast<std::size_t>(j)] * d[static_cast<std::size_t>(j)];
                }
                const double hh = f / (h + h);
                for (int j = 0; j < i; ++j)
                    e[static_cast<std::size_t>(j)] -= hh * d[static_cast<std::size_t>(j)];
                for (int j = 0; j < i; ++j) {
                    TridiagonalKernel::subtract_rank_two(
                        v, j * n, d[static_cast<std::size_t>(j)], e,
                        e[static_cast<std::size_t>(j)], v, u, i);
                    d[static_cast<std::size_t>(j)] =
                        v[static_cast<std::size_t>(j * n + i - 1)];
                    v[static_cast<std::size_t>(j * n + i)] = 0.0;
                }
            }
            d[static_cast<std::size_t>(i)] = h;
        }

        // Accumulate the transformation on the transpose T.
        std::vector<double> t(
            static_cast<std::size_t>(n) * static_cast<std::size_t>(n), 0.0);
        TridiagonalKernel::transpose(v, t, n);
        std::vector<double> x(static_cast<std::size_t>(n), 0.0);
        std::vector<double> g2(static_cast<std::size_t>(n), 0.0);
        for (int i = 0; i < n - 1; ++i) {
            t[static_cast<std::size_t>((n - 1) * n + i)] =
                t[static_cast<std::size_t>(i * n + i)];
            t[static_cast<std::size_t>(i * n + i)] = 1.0;
            const double h = d[static_cast<std::size_t>(i + 1)];
            if (h != 0.0) {
                for (int k = 0; k <= i; ++k) {
                    x[static_cast<std::size_t>(k)] =
                        t[static_cast<std::size_t>(k * n + i + 1)];
                    d[static_cast<std::size_t>(k)] = x[static_cast<std::size_t>(k)] / h;
                }
                TridiagonalKernel::column_sums(t, n, x, g2, i + 1);
                for (int j = 0; j <= i; ++j)
                    g2[static_cast<std::size_t>(j)] = -g2[static_cast<std::size_t>(j)];
                for (int k = 0; k <= i; ++k)
                    TridiagonalKernel::add_scaled(t, k * n, g2, d[static_cast<std::size_t>(k)],
                                                  i + 1);
            }
            for (int k = 0; k <= i; ++k) t[static_cast<std::size_t>(k * n + i + 1)] = 0.0;
        }
        for (int j = 0; j < n; ++j) {
            d[static_cast<std::size_t>(j)] = t[static_cast<std::size_t>((n - 1) * n + j)];
            t[static_cast<std::size_t>((n - 1) * n + j)] = 0.0;
        }
        t[static_cast<std::size_t>((n - 1) * n + n - 1)] = 1.0;
        e[0] = 0.0;
        TridiagonalKernel::transpose(t, v, n);
    }

    // Implicit QL iterations on the tridiagonal matrix (tql2), with batched sweep application
    // via TridiagonalKernel::apply_sweeps (EigenValueDecomposition.cs:454-546).
    static void diagonalize(std::vector<double>& w, std::vector<double>& d,
                            std::vector<double>& e, int n) {
        const int capacity = std::max(n, std::min(1024, 2 * n * n));
        std::vector<double> cosines(static_cast<std::size_t>(capacity));
        std::vector<double> sines(static_cast<std::size_t>(capacity));
        std::vector<int> first(static_cast<std::size_t>(capacity));
        std::vector<int> last(static_cast<std::size_t>(capacity));
        int logged_rotations = 0;
        int logged_sweeps = 0;

        for (int i = 1; i < n; ++i)
            e[static_cast<std::size_t>(i - 1)] = e[static_cast<std::size_t>(i)];
        e[static_cast<std::size_t>(n - 1)] = 0.0;

        double f = 0.0;
        double tst1 = 0.0;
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
                int iteration = 0;
                do {
                    if (++iteration > 60)
                        throw std::runtime_error("The QL iteration did not converge.");
                    double g = d[static_cast<std::size_t>(l)];
                    double p = (d[static_cast<std::size_t>(l + 1)] - g) /
                               (2.0 * e[static_cast<std::size_t>(l)]);
                    double r = std::hypot(p, 1.0);
                    if (p < 0.0) r = -r;
                    d[static_cast<std::size_t>(l)] =
                        e[static_cast<std::size_t>(l)] / (p + r);
                    d[static_cast<std::size_t>(l + 1)] =
                        e[static_cast<std::size_t>(l)] * (p + r);
                    const double dl1 = d[static_cast<std::size_t>(l + 1)];
                    double h = g - d[static_cast<std::size_t>(l)];
                    for (int i = l + 2; i < n; ++i) d[static_cast<std::size_t>(i)] -= h;
                    f += h;

                    p = d[static_cast<std::size_t>(m)];
                    double c = 1.0;
                    double c2 = c;
                    double c3 = c;
                    const double el1 = e[static_cast<std::size_t>(l + 1)];
                    double s = 0.0;
                    double s2 = 0.0;
                    if (logged_rotations + (m - l) > capacity) {
                        TridiagonalKernel::apply_sweeps(w, n, cosines, sines, first, last,
                                                        logged_sweeps, 0, n);
                        logged_rotations = 0;
                        logged_sweeps = 0;
                    }
                    int logged = logged_rotations;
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
                        cosines[static_cast<std::size_t>(logged)] = c;
                        sines[static_cast<std::size_t>(logged)] = s;
                        ++logged;
                    }
                    logged_rotations = logged;
                    first[static_cast<std::size_t>(logged_sweeps)] = l;
                    last[static_cast<std::size_t>(logged_sweeps)] = m;
                    ++logged_sweeps;
                    p = -s * s2 * c3 * el1 * e[static_cast<std::size_t>(l)] / dl1;
                    e[static_cast<std::size_t>(l)] = s * p;
                    d[static_cast<std::size_t>(l)] = c * p;
                } while (std::fabs(e[static_cast<std::size_t>(l)]) > eps * tst1);
            }
            d[static_cast<std::size_t>(l)] += f;
            e[static_cast<std::size_t>(l)] = 0.0;
        }
        if (logged_sweeps > 0) {
            TridiagonalKernel::apply_sweeps(w, n, cosines, sines, first, last, logged_sweeps,
                                            0, n);
        }
    }

    int n_;  // Size of A
    Matrix a_;
    Matrix eigen_vectors_;
    Vector eigen_values_;
    bool is_converged_;
};

}  // namespace corehydro::numerics::math::linalg
