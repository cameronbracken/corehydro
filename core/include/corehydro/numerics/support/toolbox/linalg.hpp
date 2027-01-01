// corehydro ADDITION -- toolbox group header, no upstream C# counterpart.
//
// Holds the `linalg` group's dispatch arms over QRDecomposition, gauss_jordan_solve,
// EigenValueDecomposition (Jacobi / QL), CholeskyDecomposition::try_cholesky, and
// Matrix::transpose_multiply. Matrices travel as ONE flattened row-major data vector with
// `rows`/`cols` in `options` -- the same convention `interpolation.hpp`'s `bilinear` arm uses
// for its flattened `y` -- rather than as a nested array, keeping the toolbox grammar (flat
// double vectors + a small options object) uniform across every group. `to_matrix` is this
// group's local reassembly helper.
#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/math/linalg/cholesky_decomposition.hpp"
#include "corehydro/numerics/math/linalg/eigen_solver_method.hpp"
#include "corehydro/numerics/math/linalg/eigenvalue_decomposition.hpp"
#include "corehydro/numerics/math/linalg/gauss_jordan_elimination.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/matrix_regularization.hpp"
#include "corehydro/numerics/math/linalg/qr_decomposition.hpp"
#include "corehydro/numerics/math/linalg/singular_value_decomposition.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/support/toolbox/common.hpp"

namespace corehydro::numerics::support::detail {

inline math::linalg::EigenSolverMethod parse_eigen_solver_method(const std::string& s) {
    if (s == "jacobi" || s == "Jacobi") return math::linalg::EigenSolverMethod::Jacobi;
    if (s == "ql" || s == "QL") return math::linalg::EigenSolverMethod::QL;
    throw std::runtime_error("unknown linalg eigen method '" + s + "'; expected jacobi or ql");
}

// Reassembles a row-major flattened matrix from a data vector plus its declared shape.
inline math::linalg::Matrix to_matrix(const std::string& method, const std::vector<double>& flat,
                                      int rows, int cols) {
    if (rows < 0 || cols < 0)
        throw std::invalid_argument("toolbox method 'linalg." + method +
                                    "' matrix dimensions must be non-negative");
    const std::size_t ur = static_cast<std::size_t>(rows);
    const std::size_t uc = static_cast<std::size_t>(cols);
    if ((uc != 0 && ur > flat.size() / uc) || ur * uc != flat.size())
        throw std::runtime_error("toolbox method 'linalg." + method + "' matrix data holds " +
                                 std::to_string(flat.size()) + " values, expected " +
                                 std::to_string(rows) + " x " + std::to_string(cols));
    return math::linalg::Matrix(rows, cols, flat);
}

// Serializes a matrix back to a ToolboxResult, row-major, with `dims = {rows, cols}`.
inline ToolboxResult matrix_result(const math::linalg::Matrix& m) {
    ToolboxResult r;
    r.dims = {m.number_of_rows(), m.number_of_columns()};
    r.values.reserve(static_cast<std::size_t>(m.number_of_rows() * m.number_of_columns()));
    for (int i = 0; i < m.number_of_rows(); ++i)
        for (int j = 0; j < m.number_of_columns(); ++j) r.values.push_back(m(i, j));
    return r;
}

// QRDecomposition (qr_q/qr_r/qr_solve/qr_solve_matrix) and gauss_jordan_solve
// (gauss_jordan_inverse/gauss_jordan_solution).
inline ToolboxResult run_linalg(const std::string& method,
                                const std::vector<std::vector<double>>& data,
                                const JsonValue& options) {
    if (!options.contains("rows") || !options.contains("cols"))
        throw std::runtime_error("toolbox method 'linalg." + method +
                                 "' needs 'rows' and 'cols' options for matrix A");
    int rows = options.at("rows").as_int();
    int cols = options.at("cols").as_int();
    const std::vector<double>& a_flat = data_at(data, 0, "linalg", method);
    math::linalg::Matrix A = to_matrix(method, a_flat, rows, cols);

    if (method == "qr_q") {
        math::linalg::QRDecomposition qr(A);
        return matrix_result(qr.q());
    }

    if (method == "qr_r") {
        math::linalg::QRDecomposition qr(A);
        return matrix_result(qr.r());
    }

    if (method == "qr_solve") {
        const std::vector<double>& b = data_at(data, 1, "linalg", method);
        math::linalg::QRDecomposition qr(A);
        math::linalg::Vector x = qr.solve(math::linalg::Vector(b));
        ToolboxResult r;
        r.values = x.to_array();
        return r;
    }

    if (method == "qr_solve_matrix") {
        if (!options.contains("b_cols"))
            throw std::runtime_error("toolbox method 'linalg.qr_solve_matrix' needs a 'b_cols' option");
        int b_cols = options.at("b_cols").as_int();
        const std::vector<double>& b_flat = data_at(data, 1, "linalg", method);
        math::linalg::Matrix B = to_matrix(method, b_flat, rows, b_cols);
        math::linalg::QRDecomposition qr(A);
        return matrix_result(qr.solve(B));
    }

    if (method == "gauss_jordan_inverse" || method == "gauss_jordan_solution") {
        if (!options.contains("b_cols"))
            throw std::runtime_error("toolbox method 'linalg." + method + "' needs a 'b_cols' option");
        int b_cols = options.at("b_cols").as_int();
        const std::vector<double>& b_flat = data_at(data, 1, "linalg", method);
        math::linalg::Matrix B = to_matrix(method, b_flat, rows, b_cols);
        math::linalg::gauss_jordan_solve(A, B);  // in-place: A -> inverse, B -> solution set
        return matrix_result(method == "gauss_jordan_inverse" ? A : B);
    }

    if (method == "eigen_values" || method == "eigen_vectors" || method == "eigen_summary") {
        math::linalg::EigenSolverMethod solver =
            parse_eigen_solver_method(options.value_or("method", "jacobi"));
        math::linalg::EigenValueDecomposition eig(A, solver);
        if (method == "eigen_values") {
            ToolboxResult r;
            r.values = eig.eigen_values().to_array();
            return r;
        }
        if (method == "eigen_vectors") return matrix_result(eig.eigen_vectors());
        ToolboxResult r;
        r.values = {eig.is_converged() ? 1.0 : 0.0, eig.effective_sample_size()};
        r.names = {"converged", "effective_sample_size"};
        return r;
    }

    if (method == "try_cholesky" || method == "try_cholesky_status") {
        std::optional<math::linalg::CholeskyDecomposition> decomp;
        double jitter = 0.0;
        bool ok = false;
        const bool has_min =
            options.contains("min_relative_jitter") && !options.at("min_relative_jitter").is_null();
        const bool has_max =
            options.contains("max_relative_jitter") && !options.at("max_relative_jitter").is_null();
        if (has_min || has_max) {
            double min_jitter = options.value_or(
                "min_relative_jitter",
                math::linalg::CholeskyDecomposition::kDefaultMinRelativeJitter);
            double max_jitter = options.value_or(
                "max_relative_jitter",
                math::linalg::CholeskyDecomposition::kDefaultMaxRelativeJitter);
            ok = math::linalg::CholeskyDecomposition::try_cholesky(A, min_jitter, max_jitter,
                                                                   decomp, jitter);
        } else {
            ok = math::linalg::CholeskyDecomposition::try_cholesky(A, decomp, jitter);
        }
        if (method == "try_cholesky_status") {
            ToolboxResult r;
            r.values = {ok ? 1.0 : 0.0, jitter};
            r.names = {"succeeded", "jitter"};
            return r;
        }
        if (!ok) {
            ToolboxResult r;
            r.dims = {0, 0};
            return r;
        }
        return matrix_result(decomp->l());
    }

    if (method == "transpose_multiply") {
        if (data.size() == 1) return matrix_result(A.transpose_multiply(A));
        if (!options.contains("b_cols"))
            throw std::runtime_error(
                "toolbox method 'linalg.transpose_multiply' needs a 'b_cols' option when matrix B "
                "is supplied");
        int b_rows = options.value_or("b_rows", rows);
        int b_cols = options.at("b_cols").as_int();
        const std::vector<double>& b_flat = data_at(data, 1, "linalg", method);
        math::linalg::Matrix B = to_matrix(method, b_flat, b_rows, b_cols);
        return matrix_result(A.transpose_multiply(B));
    }

    if (method == "multiply") {
        if (!options.contains("b_cols"))
            throw std::runtime_error("toolbox method 'linalg.multiply' needs a 'b_cols' option");
        int b_rows = options.value_or("b_rows", cols);
        int b_cols = options.at("b_cols").as_int();
        const std::vector<double>& b_flat = data_at(data, 1, "linalg", method);
        math::linalg::Matrix B = to_matrix(method, b_flat, b_rows, b_cols);
        return matrix_result(A * B);
    }

    if (method == "make_symmetric_positive_definite") {
        return matrix_result(math::linalg::MatrixRegularization::make_symmetric_positive_definite(A));
    }

    if (method == "regularize") {
        double eps = options.value_or("eps", 1e-6);
        double cap_mult = options.value_or("cap_mult", 50.0);
        return matrix_result(math::linalg::MatrixRegularization::regularize(A, eps, cap_mult));
    }

    if (method == "svd_u" || method == "svd_v" || method == "svd_w" || method == "svd_summary" ||
        method == "svd_solve" || method == "svd_solve_matrix") {
        math::linalg::SingularValueDecomposition svd(A);
        double thresh = options.value_or("threshold", -1.0);
        if (method == "svd_u") return matrix_result(svd.u());
        if (method == "svd_v") return matrix_result(svd.v());
        if (method == "svd_w") {
            ToolboxResult r;
            r.values = svd.w().to_array();
            return r;
        }
        if (method == "svd_summary") {
            ToolboxResult r;
            int rk = svd.rank(thresh);
            int nl = svd.nullity(thresh);
            r.values = {static_cast<double>(rk), static_cast<double>(nl), svd.inverse_condition(),
                        svd.threshold()};
            r.names = {"rank", "nullity", "inverse_condition", "threshold"};
            return r;
        }
        if (method == "svd_solve") {
            const std::vector<double>& b = data_at(data, 1, "linalg", method);
            ToolboxResult r;
            r.values = svd.solve(math::linalg::Vector(b), thresh).to_array();
            return r;
        }
        if (!options.contains("b_cols"))
            throw std::runtime_error("toolbox method 'linalg.svd_solve_matrix' needs a 'b_cols' option");
        int b_cols = options.at("b_cols").as_int();
        const std::vector<double>& b_flat = data_at(data, 1, "linalg", method);
        math::linalg::Matrix B = to_matrix(method, b_flat, rows, b_cols);
        return matrix_result(svd.solve(B, thresh));
    }

    throw std::runtime_error("unknown linalg method: " + method);
}

}  // namespace corehydro::numerics::support::detail
