// ported from: Numerics/Mathematics/Linear Algebra/QRDecomposition.cs @ f97fb00
//
// QR decomposition of a general real m-by-n matrix A = QR using Householder reflections
// (Numerical Recipes-style: accumulate Q^T in place while zeroing R below the diagonal one
// Householder reflector at a time). Member order mirrors the C# source: ctor, `q()`/`r()`
// accessors, `solve(Vector)`, `solve(Matrix)`.
//
// v2.3.0 sync (f97fb00):
// - Scaled column norm (scaled_norm) and normalized unit Householder vector (beta = 2.0) to
//   avoid overflow/underflow on extreme column magnitudes.
// - Full-rank guard (check_full_rank) in both solve() overloads rejecting numerically
//   rank-deficient matrices with std::invalid_argument.
//
// Naming note: the C# property is `RMatrix` (not `R`) because `R` collides with a type
// parameter elsewhere in the C# codebase; that collision does not exist in this namespace,
// so the accessor here is simply `r()`, matching the `q()`/`r()` pair the port's Interfaces
// call for. `RMatrix` -> `r()`, `Q` -> `q()`.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::math::linalg {

class QRDecomposition {
   public:
    // Constructs a new QR decomposition of the real m-by-n matrix A.
    explicit QRDecomposition(const Matrix& A)
        : m_(A.number_of_rows()),
          n_(A.number_of_columns()),
          qt_(Matrix::identity(m_)),
          r_(A.clone()) {
        for (int k = 0; k < std::min(m_, n_); ++k) {
            // Column norm scaled by its largest entry, so squares cannot overflow or underflow.
            double norm_x = scaled_norm(r_, k, m_, k);
            if (norm_x == 0.0) continue;

            if (r_(k, k) >= 0.0) norm_x = -norm_x;

            std::vector<double> v(static_cast<std::size_t>(m_), 0.0);
            v[static_cast<std::size_t>(k)] = r_(k, k) - norm_x;
            for (int i = k + 1; i < m_; ++i) v[static_cast<std::size_t>(i)] = r_(i, k);

            // Normalize the Householder vector with a scaled norm, so H = I - 2 v v^T without
            // forming v^T v.
            double v_max = 0.0;
            for (int i = k; i < m_; ++i) {
                const double av = std::fabs(v[static_cast<std::size_t>(i)]);
                if (std::isnan(av) || av > v_max) v_max = av;
            }
            double v_sum = 0.0;
            for (int i = k; i < m_; ++i) {
                const double t = v[static_cast<std::size_t>(i)] / v_max;
                v_sum += t * t;
            }
            const double v_norm = v_max * std::sqrt(v_sum);
            for (int i = k; i < m_; ++i) v[static_cast<std::size_t>(i)] /= v_norm;
            constexpr double beta = 2.0;

            // Apply to R.
            for (int j = k; j < n_; ++j) {
                double s = 0.0;
                for (int i = k; i < m_; ++i) s += v[static_cast<std::size_t>(i)] * r_(i, j);
                s *= beta;
                for (int i = k; i < m_; ++i) r_(i, j) -= s * v[static_cast<std::size_t>(i)];
            }

            // Apply to Q (accumulated as Q^T).
            for (int j = 0; j < m_; ++j) {
                double s = 0.0;
                for (int i = k; i < m_; ++i) s += v[static_cast<std::size_t>(i)] * qt_(i, j);
                s *= beta;
                for (int i = k; i < m_; ++i) qt_(i, j) -= s * v[static_cast<std::size_t>(i)];
            }
        }
    }

    // Gets the orthogonal matrix Q (C# `Q => Matrix.Transpose(_Qt)`).
    Matrix q() const { return qt_.transpose(); }

    // Gets the upper triangular matrix R (C# `RMatrix`; see the file header naming note).
    const Matrix& r() const { return r_; }

    // Solves A*x = b using the QR decomposition.
    Vector solve(const Vector& b) const {
        if (b.length() != m_)
            throw std::invalid_argument("Vector b must match the number of rows in A.");
        check_full_rank();

        const int min_dim = std::min(m_, n_);
        Vector qtb = qt_ * b;
        std::vector<double> x(static_cast<std::size_t>(n_), 0.0);
        for (int i = min_dim - 1; i >= 0; --i) {
            x[static_cast<std::size_t>(i)] = qtb[i];
            for (int j = i + 1; j < min_dim; ++j)
                x[static_cast<std::size_t>(i)] -= r_(i, j) * x[static_cast<std::size_t>(j)];
            x[static_cast<std::size_t>(i)] /= r_(i, i);
        }
        return Vector(std::move(x));
    }

    // Solves A*X = B (B a matrix) using the QR decomposition.
    Matrix solve(const Matrix& B) const {
        if (B.number_of_rows() != m_)
            throw std::invalid_argument("Matrix B must have the same number of rows as A.");
        check_full_rank();

        const int min_dim = std::min(m_, n_);
        Matrix X(n_, B.number_of_columns());
        for (int j = 0; j < B.number_of_columns(); ++j) {
            std::vector<double> col(static_cast<std::size_t>(m_));
            for (int i = 0; i < m_; ++i) col[static_cast<std::size_t>(i)] = B(i, j);
            Vector qtb = qt_ * Vector(std::move(col));
            std::vector<double> x_col(static_cast<std::size_t>(n_), 0.0);
            for (int i = min_dim - 1; i >= 0; --i) {
                x_col[static_cast<std::size_t>(i)] = qtb[i];
                for (int k = i + 1; k < min_dim; ++k)
                    x_col[static_cast<std::size_t>(i)] -=
                        r_(i, k) * x_col[static_cast<std::size_t>(k)];
                x_col[static_cast<std::size_t>(i)] /= r_(i, i);
            }
            for (int i = 0; i < min_dim; ++i) X(i, j) = x_col[static_cast<std::size_t>(i)];
        }
        return X;
    }

   private:
    static double scaled_norm(const Matrix& A, int start, int end, int column) {
        double largest = 0.0;
        for (int i = start; i < end; ++i) {
            const double av = std::fabs(A(i, column));
            if (std::isnan(av) || av > largest) largest = av;
        }
        if (largest == 0.0) return 0.0;
        double sum = 0.0;
        for (int i = start; i < end; ++i) {
            const double t = A(i, column) / largest;
            sum += t * t;
        }
        return largest * std::sqrt(sum);
    }

    void check_full_rank() const {
        const int min_dim = std::min(m_, n_);
        double largest = 0.0;
        for (int i = 0; i < min_dim; ++i) {
            const double av = std::fabs(r_(i, i));
            if (std::isnan(av) || av > largest) largest = av;
        }
        const double tolerance = static_cast<double>(std::max(m_, n_)) * 2.0 *
                                 corehydro::numerics::kDoubleMachineEpsilon * largest;
        for (int i = 0; i < min_dim; ++i) {
            if (!(std::fabs(r_(i, i)) > tolerance)) {
                throw std::invalid_argument(
                    "The matrix A is numerically rank-deficient, so the least-squares solution "
                    "is not unique.");
            }
        }
    }

    int m_;
    int n_;
    Matrix qt_;  // C# _Qt: accumulated Q^T
    Matrix r_;   // C# _R: upper triangular R
};

}  // namespace corehydro::numerics::math::linalg
