// ported from: Numerics/Mathematics/Linear Algebra/EigenSolverMethod.cs @ f97fb00
//
// Algorithm selector for EigenValueDecomposition: cyclic Jacobi (diagonal order) or
// Householder tridiagonalization + implicit QL (ascending order).
#pragma once

namespace corehydro::numerics::math::linalg {

enum class EigenSolverMethod { Jacobi, QL };

}  // namespace corehydro::numerics::math::linalg
