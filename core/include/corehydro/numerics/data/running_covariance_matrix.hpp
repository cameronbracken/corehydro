// ported from: Numerics/Data/Statistics/RunningCovarianceMatrix.cs @ f97fb00
//
// v2.3.0 sync (@ f97fb00): Push writes the Welford update element-by-element with an explicit
// length check after `n_ += 1`, matching RunningCovarianceMatrix.cs:112-141 bit-for-bit.
//
// Welford's online algorithm generalized to a running mean vector and covariance matrix.
// push() updates `mean_` using the OLD mean (captured before the update) in the
// covariance term, exactly matching the C# `oldMean`/`Mean` two-step order. ARWMH adapts
// its proposal covariance through this class's push().
//
// push()'s N==1 branch is NOT a verbatim transcription of the C# line (`Mean += N == 1 ?
// x : (x - Mean) * (1d / N);`, i.e. always an addition onto the current `Mean`); it is
// restructured to a direct assignment (`mean_ = n_ == 1 ? x : ...`) -- see the equivalence
// argument at the call site below.
//
// `x = new Matrix(values.ToArray())` (C#'s single-column-array ctor, not ported -- see
// matrix.hpp's omission note) is replaced here by the already-ported `(rows, cols, flat)`
// ctor called as `Matrix(size, 1, values)`: passing a length-N vector as a flattened Nx1
// matrix is bit-identical to the single-column ctor's construction, so this is a like-for-
// like substitution, not a behavioral change.
//
// `sample_correlation()`/`population_correlation()` call `sample_covariance()`/
// `population_covariance()` only ONCE each (into a local `sc`/`pc`), where the C# getters
// call the equivalent `SampleCovariance`/`PopulationCovariance` PROPERTY twice (once for
// `Matrix.Diagonal(...)`, once for the final product) -- both calls recompute the exact
// same value with no side effects, so this is a value-preserving redundant-computation
// elimination, not a fidelity deviation.
//
// Member order mirrors the C# source: ctor, `n()`, `mean()`, `covariance()`,
// `sample_covariance()`, `population_covariance()`, `sample_correlation()`,
// `population_correlation()`, `push()`.
#pragma once
#include <stdexcept>
#include <utility>
#include <vector>

#include "corehydro/numerics/math/linalg/lu_decomposition.hpp"  // Matrix::inverse() definition (C# `!D`)
#include "corehydro/numerics/math/linalg/matrix.hpp"

namespace corehydro::numerics::data {

class RunningCovarianceMatrix {
   public:
    // Construct a covariance matrix. The mean vector starts zero-initialized (the
    // `(rows, cols)` Matrix ctor); the covariance starts as the identity matrix.
    explicit RunningCovarianceMatrix(int size)
        : mean_(size, 1), covariance_(math::linalg::Matrix::identity(size)) {}

    // The sample size N.
    int n() const { return n_; }

    // The mean vector.
    const math::linalg::Matrix& mean() const { return mean_; }

    // The covariance matrix. This is unadjusted by the sample size.
    const math::linalg::Matrix& covariance() const { return covariance_; }

    // corehydro ADDITION: the stateless R/Python surface serializes the accumulator (n, mean,
    // covariance) between calls, so a round-trip is needed to resume push()ing across calls. No
    // C# counterpart.
    static RunningCovarianceMatrix from_state(int n, math::linalg::Matrix mean, math::linalg::Matrix covariance) {
        RunningCovarianceMatrix rcm(mean.number_of_rows());
        rcm.n_ = n;
        rcm.mean_ = std::move(mean);
        rcm.covariance_ = std::move(covariance);
        return rcm;
    }

    // Mutable access to the covariance matrix. corehydro ADDITION -- no direct upstream C#
    // counterpart, but needed to reproduce one: C#'s `Covariance` property returns a
    // reference-type `Matrix`, so ARWMH's MAP hot-start (`InitializeCustomSettings`) can
    // assign individual elements in place (`sigma[i].Covariance[j, k] =
    // _MVN.Covariance[j, k]`) without going through `push()`. `std::vector`-backed `Matrix`
    // has value semantics, so this port exposes the same capability via a non-const
    // accessor rather than plumbing a dedicated element-setter method.
    math::linalg::Matrix& covariance_mutable() { return covariance_; }

    // The sample covariance matrix corrected by the sample size with the degrees of
    // freedom adjustment.
    math::linalg::Matrix sample_covariance() const {
        return covariance_ * (1.0 / static_cast<double>(n_ - 1));
    }

    // The population covariance matrix corrected by the total sample size.
    math::linalg::Matrix population_covariance() const {
        return covariance_ * (1.0 / static_cast<double>(n_));
    }

    // The sample correlation matrix.
    math::linalg::Matrix sample_correlation() const {
        math::linalg::Matrix sc = sample_covariance();
        math::linalg::Matrix d = math::linalg::Matrix::diagonal(sc);
        d.sqrt();
        math::linalg::Matrix inv_sqrt_d = d.inverse();
        return (inv_sqrt_d * sc) * inv_sqrt_d;
    }

    // The population correlation matrix.
    math::linalg::Matrix population_correlation() const {
        math::linalg::Matrix pc = population_covariance();
        math::linalg::Matrix d = math::linalg::Matrix::diagonal(pc);
        d.sqrt();
        math::linalg::Matrix inv_sqrt_d = d.inverse();
        return (inv_sqrt_d * pc) * inv_sqrt_d;
    }

    // Add a new vector to the running statistics. Increments n_ then validates length,
    // matching RunningCovarianceMatrix.cs:112-141 element-by-element.
    void push(const std::vector<double>& values) {
        n_ += 1;
        const int size = mean_.number_of_rows();
        if (static_cast<int>(values.size()) != size)
            throw std::invalid_argument("The matrix must have the same number of rows.");

        math::linalg::Matrix new_mean(size, 1);
        const double scale = 1.0 / static_cast<double>(n_);
        for (int i = 0; i < size; ++i) {
            const double xi = values[static_cast<std::size_t>(i)];
            const double m = mean_(i, 0);
            new_mean(i, 0) = m + (n_ == 1 ? xi : (xi - m) * scale);
        }

        math::linalg::Matrix new_covariance(size, size);
        std::vector<double> after(static_cast<std::size_t>(size));
        for (int j = 0; j < size; ++j)
            after[static_cast<std::size_t>(j)] =
                values[static_cast<std::size_t>(j)] - new_mean(j, 0);
        for (int i = 0; i < size; ++i) {
            const double before = values[static_cast<std::size_t>(i)] - mean_(i, 0);
            for (int j = 0; j < size; ++j)
                new_covariance(i, j) =
                    covariance_(i, j) + (0.0 + before * after[static_cast<std::size_t>(j)]);
        }
        mean_ = std::move(new_mean);
        covariance_ = std::move(new_covariance);
    }

   private:
    int n_ = 0;
    math::linalg::Matrix mean_;
    math::linalg::Matrix covariance_;
};

}  // namespace corehydro::numerics::data
