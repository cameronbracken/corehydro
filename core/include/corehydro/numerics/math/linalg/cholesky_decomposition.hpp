// ported from: Numerics/Mathematics/Linear Algebra/CholeskyDecomposition.cs @ f97fb00
//
// Cholesky decomposition A = L*L^T of a symmetric positive-definite matrix.
//
// v2.3.0 sync (f97fb00):
// - Dispatches factorization, solves, and inverse through CholeskyKernel for dimension >= 16
//   (kBlockedDimension = 16), preserving the exact scalar loop below 16.
// - Stores the flat row-major factor alongside L so solves use the internal factor directly.
// - Adds try_factorize_flat and try_cholesky static overloads with escalating diagonal jitter
//   (default 1e-10 to 1e-2 of mean diagonal).
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/numerics/math/linalg/cholesky_kernel.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::math::linalg {

class CholeskyDecomposition {
   public:
    // Order from which factorization, solves, and inverse dispatch to CholeskyKernel.
    static constexpr int kBlockedDimension = 16;

    // Default relative jitter ladder bounds for try_cholesky (CholeskyDecomposition.cs:351).
    static constexpr double kDefaultMinRelativeJitter = 1e-10;
    static constexpr double kDefaultMaxRelativeJitter = 1e-2;

    // Constructs new Cholesky Decomposition. Throws std::invalid_argument if A is not
    // square, and std::runtime_error if A is not positive-definite.
    explicit CholeskyDecomposition(const Matrix& A)
        : CholeskyDecomposition(A, default_relative_tolerance(A.number_of_rows())) {}

    CholeskyDecomposition(const Matrix& A, double relative_tolerance)
        : n_(A.number_of_rows()),
          a_(A.to_array()),
          l_(0),
          relative_tolerance_(relative_tolerance) {
        validate_relative_tolerance(relative_tolerance);
        int failed_row = -1;
        double failed_pivot = std::numeric_limits<double>::quiet_NaN();
        if (!try_factorize_flat(a_, relative_tolerance, factor_, failed_row, failed_pivot)) {
            if (std::isnan(failed_pivot) || failed_pivot <= 0.0) {
                throw std::runtime_error(
                    "Cholesky Decomposition failed. The input matrix is not positive-definite.");
            }
            char buf[320];
            std::snprintf(
                buf, sizeof(buf),
                "Cholesky Decomposition failed. The input matrix is not positive-definite. "
                "The pivot at row %d is %.6E times its diagonal entry, at or below the relative "
                "tolerance %.6E, so the matrix is numerically rank-deficient.",
                failed_row, failed_pivot / a_(failed_row, failed_row), relative_tolerance);
            throw std::runtime_error(buf);
        }
        l_ = to_matrix(factor_, n_);
        is_positive_definite_ = true;
    }

    static double default_relative_tolerance(int dimension) {
        return dimension > 0
                   ? 2.0 * static_cast<double>(dimension) *
                         corehydro::numerics::kDoubleMachineEpsilon
                   : 0.0;
    }

    // Factors a symmetric matrix into a Matrix lower triangle without throwing for a rejected
    // pivot. Invalid tolerance or non-square shape still throws.
    static bool try_factorize(const Matrix& matrix, double relative_tolerance,
                              Matrix& lower, int& failed_row, double& failed_pivot) {
        std::vector<double> factor;
        const bool success = try_factorize_flat(matrix, relative_tolerance, factor, failed_row,
                                                failed_pivot);
        lower = to_matrix(factor, matrix.number_of_rows());
        return success;
    }

    // Factors a symmetric matrix into a flat row-major lower triangle (strict upper triangle
    // zero) without throwing for a rejected pivot. Uses CholeskyKernel::try_factor for
    // dimension >= kBlockedDimension and the scalar loop below it.
    static bool try_factorize_flat(const Matrix& matrix, double relative_tolerance,
                                   std::vector<double>& factor,
                                   int& failed_row, double& failed_pivot) {
        validate_relative_tolerance(relative_tolerance);
        if (matrix.number_of_columns() != matrix.number_of_rows()) {
            throw std::invalid_argument("The matrix A must be square.");
        }
        const int dimension = matrix.number_of_rows();
        factor.assign(static_cast<std::size_t>(dimension) * static_cast<std::size_t>(dimension),
                      0.0);
        for (int i = 0; i < dimension; ++i) {
            const int row = i * dimension;
            for (int j = 0; j <= i; ++j)
                factor[static_cast<std::size_t>(row + j)] = matrix(j, i);
        }
        if (dimension >= kBlockedDimension) {
            return CholeskyKernel::try_factor(factor, 0, dimension, dimension,
                                              relative_tolerance, nullptr,
                                              failed_row, failed_pivot);
        }

        failed_row = -1;
        failed_pivot = std::numeric_limits<double>::quiet_NaN();
        for (int i = 0; i < dimension; ++i) {
            const int row_i = i * dimension;
            for (int j = i; j < dimension; ++j) {
                const int row_j = j * dimension;
                double sum = factor[static_cast<std::size_t>(row_j + i)];
                for (int k = i - 1; k >= 0; --k) {
                    volatile double product =
                        factor[static_cast<std::size_t>(row_i + k)] *
                        factor[static_cast<std::size_t>(row_j + k)];
                    sum -= product;
                }
                if (i == j) {
                    const double diagonal = matrix(i, i);
                    const double threshold =
                        (diagonal > 0.0 && !std::isinf(diagonal))
                            ? relative_tolerance * diagonal
                            : 0.0;
                    if (std::isnan(sum) || sum <= 0.0 || sum <= threshold) {
                        failed_row = i;
                        failed_pivot = sum;
                        return false;
                    }
                    factor[static_cast<std::size_t>(row_i + i)] = std::sqrt(sum);
                } else {
                    factor[static_cast<std::size_t>(row_j + i)] =
                        sum / factor[static_cast<std::size_t>(row_i + i)];
                }
            }
        }
        return true;
    }

    // Attempts Cholesky decomposition with escalating relative diagonal jitter from 1e-10 to
    // 1e-2 of the mean diagonal (CholeskyDecomposition.cs:351).
    static bool try_cholesky(const Matrix& A,
                             std::optional<CholeskyDecomposition>& decomposition,
                             double& jitter) {
        return try_cholesky(A, kDefaultMinRelativeJitter, kDefaultMaxRelativeJitter,
                            decomposition, jitter);
    }

    // Attempts Cholesky decomposition with escalating relative diagonal jitter between
    // minimum_relative_jitter and maximum_relative_jitter of the mean diagonal
    // (CholeskyDecomposition.cs:393).
    static bool try_cholesky(const Matrix& A,
                             double minimum_relative_jitter,
                             double maximum_relative_jitter,
                             std::optional<CholeskyDecomposition>& decomposition,
                             double& jitter) {
        if (A.number_of_columns() != A.number_of_rows())
            throw std::invalid_argument("The matrix A must be square.");
        if (!corehydro::numerics::is_finite(minimum_relative_jitter) ||
            minimum_relative_jitter <= 0.0) {
            throw std::out_of_range(
                "The minimum relative jitter must be a positive finite value.");
        }
        if (!corehydro::numerics::is_finite(maximum_relative_jitter) ||
            maximum_relative_jitter < minimum_relative_jitter) {
            throw std::out_of_range(
                "The maximum relative jitter must be finite and no smaller than the minimum "
                "relative jitter.");
        }

        decomposition.reset();
        jitter = std::numeric_limits<double>::quiet_NaN();
        const int dimension = A.number_of_rows();
        double trace = 0.0;
        for (int i = 0; i < dimension; ++i) {
            for (int j = i; j < dimension; ++j) {
                if (!corehydro::numerics::is_finite(A(i, j))) return false;
            }
            trace += A(i, i);
        }

        const double tolerance = default_relative_tolerance(dimension);
        Matrix candidate(A.to_array());
        std::vector<double> factor;
        int failed_row = -1;
        double failed_pivot = std::numeric_limits<double>::quiet_NaN();
        if (try_factorize_flat(candidate, tolerance, factor, failed_row, failed_pivot)) {
            decomposition = CholeskyDecomposition(std::move(candidate), std::move(factor),
                                                  tolerance);
            jitter = 0.0;
            return true;
        }

        const double mean_diagonal =
            dimension > 0 ? trace / static_cast<double>(dimension) : 0.0;
        const double scale =
            (mean_diagonal > 0.0 && corehydro::numerics::is_finite(mean_diagonal))
                ? mean_diagonal
                : 1.0;
        const int steps = static_cast<int>(std::floor(
            std::log10(maximum_relative_jitter) - std::log10(minimum_relative_jitter) + 1e-9));
        for (int k = 0; k <= steps; ++k) {
            const double delta =
                scale * minimum_relative_jitter * std::pow(10.0, static_cast<double>(k));
            if (!corehydro::numerics::is_finite(delta)) return false;
            candidate = Matrix(A.to_array());
            for (int i = 0; i < dimension; ++i) candidate(i, i) += delta;
            if (try_factorize_flat(candidate, tolerance, factor, failed_row, failed_pivot)) {
                decomposition = CholeskyDecomposition(std::move(candidate), std::move(factor),
                                                      tolerance);
                jitter = delta;
                return true;
            }
        }
        return false;
    }

    // Stores the decomposition (lower triangular L, with A = L*L^T).
    const Matrix& l() const { return l_; }

    // Stores the input matrix A that was decomposed.
    const Matrix& a() const { return a_; }

    // Determines whether the input matrix A is positive definite.
    bool is_positive_definite() const { return is_positive_definite_; }
    double relative_tolerance() const { return relative_tolerance_; }

    // Solves the set of n linear equations A*x=b using the stored decomposition A=L*L^T.
    Vector solve(const Vector& b) const {
        if (b.length() != n_)
            throw std::invalid_argument(
                "The vector b must have the same number of rows as the matrix A.");
        std::vector<double> x = b.to_array();
        if (n_ >= kBlockedDimension) {
            CholeskyKernel::solve_lower_rows(factor_, 0, n_, n_, x, 0, 1, nullptr);
            CholeskyKernel::solve_upper(factor_, 0, n_, n_, x, 0);
            return Vector(std::move(x));
        }
        for (int i = 0; i < n_; ++i) {
            double sum = x[static_cast<std::size_t>(i)];
            for (int k = i - 1; k >= 0; --k)
                sum -= factor_[static_cast<std::size_t>(i * n_ + k)] *
                       x[static_cast<std::size_t>(k)];
            x[static_cast<std::size_t>(i)] = sum / factor_[static_cast<std::size_t>(i * n_ + i)];
        }
        for (int i = n_ - 1; i >= 0; --i) {
            double sum = x[static_cast<std::size_t>(i)];
            for (int k = i + 1; k < n_; ++k)
                sum -= factor_[static_cast<std::size_t>(k * n_ + i)] *
                       x[static_cast<std::size_t>(k)];
            x[static_cast<std::size_t>(i)] = sum / factor_[static_cast<std::size_t>(i * n_ + i)];
        }
        return Vector(std::move(x));
    }

    // Solves the L^T * x = y equation with backward substitution.
    Vector backward(const Vector& y) const {
        if (y.length() != n_)
            throw std::invalid_argument(
                "The vector y must have the same number of rows as the matrix A.");
        std::vector<double> x = y.to_array();
        if (n_ >= kBlockedDimension) {
            CholeskyKernel::solve_upper(factor_, 0, n_, n_, x, 0);
            return Vector(std::move(x));
        }
        for (int i = n_ - 1; i >= 0; --i) {
            double sum = x[static_cast<std::size_t>(i)];
            for (int j = n_ - 1; j > i; --j)
                sum -= x[static_cast<std::size_t>(j)] *
                       factor_[static_cast<std::size_t>(j * n_ + i)];
            x[static_cast<std::size_t>(i)] = sum / factor_[static_cast<std::size_t>(i * n_ + i)];
        }
        return Vector(std::move(x));
    }

    // Solves the L * y = b equation using forward substitution.
    Vector forward(const Vector& b) const {
        if (b.length() != n_)
            throw std::invalid_argument(
                "The vector b must have the same number of rows as the matrix A.");
        std::vector<double> y = b.to_array();
        if (n_ >= kBlockedDimension) {
            CholeskyKernel::solve_lower_rows(factor_, 0, n_, n_, y, 0, 1, nullptr);
            return Vector(std::move(y));
        }
        for (int i = 0; i < n_; ++i) {
            double sum = y[static_cast<std::size_t>(i)];
            for (int j = 0; j < i; ++j)
                sum -= factor_[static_cast<std::size_t>(i * n_ + j)] *
                       y[static_cast<std::size_t>(j)];
            y[static_cast<std::size_t>(i)] = sum / factor_[static_cast<std::size_t>(i * n_ + i)];
        }
        return Vector(std::move(y));
    }

    // Matrix inverse A^-1 using the stored Cholesky decomposition.
    Matrix inverse_a() const {
        Matrix Ainv(n_);
        if (n_ >= kBlockedDimension) {
            std::vector<double> work = factor_;
            std::vector<double> inverse_factor(
                static_cast<std::size_t>(n_) * static_cast<std::size_t>(n_), 0.0);
            std::vector<double> diagonal(static_cast<std::size_t>(n_), 0.0);
            CholeskyKernel::invert(work, n_, inverse_factor, diagonal);
            for (int r = 0; r < n_; ++r) {
                Ainv(r, r) = diagonal[static_cast<std::size_t>(r)];
                const int row = r * n_;
                for (int c = r + 1; c < n_; ++c) {
                    const double v = work[static_cast<std::size_t>(row + c)];
                    Ainv(r, c) = v;
                    Ainv(c, r) = v;
                }
            }
            return Ainv;
        }

        for (int i = 0; i < n_; ++i) {
            for (int j = 0; j <= i; ++j) {
                double sum = i == j ? 1.0 : 0.0;
                for (int k = i - 1; k >= j; --k)
                    sum -= factor_[static_cast<std::size_t>(i * n_ + k)] * Ainv(j, k);
                Ainv(j, i) = sum / factor_[static_cast<std::size_t>(i * n_ + i)];
            }
        }
        for (int i = n_ - 1; i >= 0; --i) {
            for (int j = 0; j <= i; ++j) {
                double sum = i < j ? 0.0 : Ainv(j, i);
                for (int k = i + 1; k < n_; ++k)
                    sum -= factor_[static_cast<std::size_t>(k * n_ + i)] * Ainv(j, k);
                Ainv(j, i) = sum / factor_[static_cast<std::size_t>(i * n_ + i)];
                Ainv(i, j) = Ainv(j, i);
            }
        }
        return Ainv;
    }

    // Using the stored Cholesky decomposition, returns the determinant of the matrix A.
    double determinant() const {
        double d = 1.0;
        for (int i = 0; i < n_; ++i) d *= l_(i, i);
        return std::pow(d, 2.0);
    }

    // Using the stored Cholesky decomposition, returns the logarithm of the determinant.
    double log_determinant() const {
        double sum = 0.0;
        for (int i = 0; i < n_; ++i) sum += std::log(l_(i, i));
        return 2.0 * sum;
    }

   private:
    CholeskyDecomposition(Matrix A, std::vector<double> factor, double relative_tolerance)
        : n_(A.number_of_rows()),
          a_(std::move(A)),
          l_(to_matrix(factor, n_)),
          factor_(std::move(factor)),
          is_positive_definite_(true),
          relative_tolerance_(relative_tolerance) {}

    static void validate_relative_tolerance(double relative_tolerance) {
        if (!corehydro::numerics::is_finite(relative_tolerance) || relative_tolerance < 0.0 ||
            relative_tolerance >= 1.0) {
            throw std::out_of_range(
                "The relative tolerance must be a finite value in the interval [0, 1).");
        }
    }

    static Matrix to_matrix(const std::vector<double>& work, int dimension) {
        Matrix result(dimension);
        for (int i = 0; i < dimension; ++i) {
            const int row = i * dimension;
            for (int j = 0; j < dimension; ++j)
                result(i, j) = work[static_cast<std::size_t>(row + j)];
        }
        return result;
    }

    int n_;  // Number of rows in A
    Matrix a_;
    Matrix l_;
    std::vector<double> factor_;
    bool is_positive_definite_ = false;
    double relative_tolerance_ = 0.0;
};

}  // namespace corehydro::numerics::math::linalg
