// ported from: Numerics/Mathematics/Special Functions/Evaluate.cs @ f97fb00
//
// Polynomial evaluation via Horner's method in three coefficient orderings
// (Polynomial, PolynomialRev, PolynomialRev_1) and Chebyshev series summation via
// the Clenshaw recurrence (Chebyshev).
#pragma once
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace corehydro::numerics::math::special {

// Evaluates a polynomial with coefficients in ASCENDING order (coefficients[0] is the constant
// term): coefficients[n-1]*x^(n-1) + ... + coefficients[1]*x + coefficients[0].
// Ported from Evaluate.Polynomial.
inline double evaluate_polynomial(const std::vector<double>& coefficients, double x) {
    if (coefficients.empty())
        throw std::invalid_argument("evaluate_polynomial: coefficients must not be empty");
    int n = static_cast<int>(coefficients.size());
    double value = coefficients[static_cast<std::size_t>(n - 1)];
    for (int i = n - 2; i >= 0; --i) {
        value *= x;
        value += coefficients[static_cast<std::size_t>(i)];
    }
    return value;
}

// Raw-pointer overload of evaluate_polynomial_rev (coefficients in DESCENDING order).
inline double evaluate_polynomial_rev(const double* coefficients, std::size_t len, double x,
                                      int n = -1) {
    if (coefficients == nullptr || len == 0)
        throw std::invalid_argument("evaluate_polynomial_rev: coefficients must not be empty");
    int size = static_cast<int>(len);
    if (n < -1 || n > size)
        throw std::out_of_range(
            "evaluate_polynomial_rev: n cannot be greater than the number of coefficients");
    if (n == -1 || n == size) n = size - 1;

    double value = coefficients[0];
    for (int i = 1; i <= n; ++i) {
        value *= x;
        value += coefficients[i];
    }
    return value;
}

// Evaluates a polynomial with coefficients in DESCENDING order (coefficients[0] is the
// highest-order coefficient): coefficients[0]*x^n + ... + coefficients[n]. `n` optionally
// redefines the polynomial's order to n+1; -1 (the default) uses the full coefficient list.
// Ported from Evaluate.PolynomialRev.
inline double evaluate_polynomial_rev(const std::vector<double>& coefficients, double x,
                                      int n = -1) {
    return evaluate_polynomial_rev(coefficients.data(), coefficients.size(), x, n);
}

// Raw-pointer overload of evaluate_polynomial_rev_1 (DESCENDING with implicit leading 1).
inline double evaluate_polynomial_rev_1(const double* coefficients, std::size_t len, double x) {
    if (coefficients == nullptr || len == 0)
        throw std::invalid_argument("evaluate_polynomial_rev_1: coefficients must not be empty");
    double value = x + coefficients[0];
    for (std::size_t i = 1; i < len; ++i) {
        value *= x;
        value += coefficients[i];
    }
    return value;
}

// Evaluates a polynomial with coefficients in DESCENDING order and an implicit leading
// coefficient of 1: x^n + coefficients[0]*x^(n-1) + ... + coefficients[n-1].
// Ported from Evaluate.PolynomialRev_1.
inline double evaluate_polynomial_rev_1(const std::vector<double>& coefficients, double x) {
    return evaluate_polynomial_rev_1(coefficients.data(), coefficients.size(), x);
}

// Sums the leading `terms` coefficients of a Chebyshev series c_0/2 + sum_{k>=1} c_k T_k(x/2)
// by the Clenshaw recurrence, where x is in [-2, 2] (Cephes chbevl convention).
// Ported from Evaluate.Chebyshev(double[], double, int).
inline double chebyshev(const double* coefficients, std::size_t len, double x, int terms) {
    if (coefficients == nullptr || len == 0) {
        throw std::invalid_argument("chebyshev: coefficients must not be empty");
    }
    if (terms < 1 || static_cast<std::size_t>(terms) > len) {
        throw std::out_of_range(
            "chebyshev: terms must be between one and the number of coefficients");
    }

    double b0 = coefficients[terms - 1];
    double b1 = 0.0;
    double b2 = 0.0;
    for (int i = terms - 2; i >= 0; --i) {
        b2 = b1;
        b1 = b0;
        b0 = x * b1 - b2 + coefficients[i];
    }
    return 0.5 * (b0 - b2);
}

// Sums all `len` coefficients of a Chebyshev series c_0/2 + sum_{k>=1} c_k T_k(x/2).
// Ported from Evaluate.Chebyshev(double[], double).
inline double chebyshev(const double* coefficients, std::size_t len, double x) {
    if (coefficients == nullptr || len == 0) {
        throw std::invalid_argument("chebyshev: coefficients must not be empty");
    }
    return chebyshev(coefficients, len, x, static_cast<int>(len));
}

// Vector overload summing all coefficients of a Chebyshev series.
inline double chebyshev(const std::vector<double>& coefficients, double x) {
    return chebyshev(coefficients.data(), coefficients.size(), x);
}

// Vector overload summing the leading `terms` coefficients of a Chebyshev series.
inline double chebyshev(const std::vector<double>& coefficients, double x, int terms) {
    return chebyshev(coefficients.data(), coefficients.size(), x, terms);
}

// Aliases matching the evaluate_* naming convention of this header.
inline double evaluate_chebyshev(const double* coefficients, std::size_t len, double x, int terms) {
    return chebyshev(coefficients, len, x, terms);
}
inline double evaluate_chebyshev(const double* coefficients, std::size_t len, double x) {
    return chebyshev(coefficients, len, x);
}
inline double evaluate_chebyshev(const std::vector<double>& coefficients, double x) {
    return chebyshev(coefficients, x);
}
inline double evaluate_chebyshev(const std::vector<double>& coefficients, double x, int terms) {
    return chebyshev(coefficients, x, terms);
}

}  // namespace corehydro::numerics::math::special
