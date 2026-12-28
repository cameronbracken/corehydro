// ported from: RMC-BestFit/src/RMC.BestFit/Models/Support/CorrelationMatrixUtilities.cs @ 0d478ef
//
// Shared validation, ownership, and equality helpers for correlation matrices used by
// CompetingRisksModel, PointProcessModel, and CompositeAnalysis.
//
// Deliberately NOT ported (project-wide XML serialization deferral):
//   - ToXElement / FromXElement
#pragma once
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/math/linalg/cholesky_decomposition.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::models {

namespace correlation_matrix_utilities {

inline constexpr double kMatrixTolerance = 1E-12;

using Matrix2D = std::vector<std::vector<double>>;

inline std::optional<Matrix2D> clone(const std::optional<Matrix2D>& matrix) {
    return matrix;
}

inline bool are_equal(const std::optional<Matrix2D>& left,
                      const std::optional<Matrix2D>& right) {
    if (!left.has_value() && !right.has_value()) return true;
    if (!left.has_value() || !right.has_value()) return false;
    if (left->size() != right->size()) return false;
    for (std::size_t row = 0; row < left->size(); ++row) {
        if ((*left)[row].size() != (*right)[row].size()) return false;
        for (std::size_t col = 0; col < (*left)[row].size(); ++col) {
            if ((*left)[row][col] != (*right)[row][col]) return false;
        }
    }
    return true;
}

inline bool try_validate(const std::optional<Matrix2D>& matrix,
                         std::optional<int> expected_dimension, bool required,
                         std::string& error) {
    error.clear();
    if (!matrix.has_value()) {
        if (required) {
            error = "A correlation-matrix dependency requires a correlation matrix.";
            return false;
        }
        return true;
    }

    const std::size_t rows = matrix->size();
    if (rows == 0) {
        error = "The correlation matrix must be non-empty and square.";
        return false;
    }
    for (const auto& r : *matrix) {
        if (r.size() != rows) {
            error = "The correlation matrix must be non-empty and square.";
            return false;
        }
    }
    if (expected_dimension.has_value() &&
        static_cast<int>(rows) != expected_dimension.value()) {
        error = "The correlation matrix dimensions must match the number of components.";
        return false;
    }

    for (std::size_t row = 0; row < rows; ++row) {
        if (std::fabs((*matrix)[row][row] - 1.0) > kMatrixTolerance) {
            error = "The correlation matrix must have unit diagonal entries.";
            return false;
        }
        for (std::size_t col = 0; col < rows; ++col) {
            double value = (*matrix)[row][col];
            if (!numerics::is_finite(value) || value < -1.0 || value > 1.0) {
                error = "The correlation matrix must contain finite values between -1 and 1.";
                return false;
            }
            if (col > row && std::fabs(value - (*matrix)[col][row]) > kMatrixTolerance) {
                error = "The correlation matrix must be symmetric.";
                return false;
            }
        }
    }

    try {
        numerics::math::linalg::Matrix m(*matrix);
        numerics::math::linalg::CholeskyDecomposition chol(m);
        (void)chol;
        return true;
    } catch (const std::exception& ex) {
        error = std::string("The correlation matrix must be positive definite. ") + ex.what();
        return false;
    }
}

}  // namespace correlation_matrix_utilities

}  // namespace corehydro::models
