"""Linear algebra wrappers backed 100% by corehydropy C++ core."""

from __future__ import annotations

from typing import Any
import numpy as np
import corehydropy as ch

from pynumerics._tracker import record_corehydro
from pynumerics.enums import NetEnum


class EigenSolverMethod(NetEnum):
    JACOBI = "Jacobi"
    QL = "QL"


class Matrix:
    def __init__(self, values: Any, columns: int | None = None, *, by_column: bool | None = None) -> None:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim == 1 and columns is not None:
            rows = arr.size // columns
            arr = arr.reshape((rows, columns), order="F" if by_column else "C")
        self._arr = np.array(arr, dtype=np.float64, copy=True)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return np.asarray(self._arr, dtype=dtype)

    @property
    def array(self) -> np.ndarray:
        return self._arr.copy()

    def to_array(self) -> np.ndarray:
        return self._arr.copy()

    @property
    def shape(self) -> tuple[int, int]:
        return self._arr.shape

    @property
    def number_of_rows(self) -> int:
        return int(self._arr.shape[0])

    @property
    def number_of_columns(self) -> int:
        return int(self._arr.shape[1])

    def transpose(self) -> Matrix:
        return Matrix(self._arr.T)

    def multiply(self, other: Any) -> Matrix:
        record_corehydro("linalg.Matrix.multiply")
        b = other._arr if isinstance(other, Matrix) else np.asarray(other, dtype=np.float64)
        return Matrix(ch.matrix_multiply(self._arr, b))


class EigenValueDecomposition:
    def __init__(self, matrix: Any, method: EigenSolverMethod | str = EigenSolverMethod.JACOBI) -> None:
        record_corehydro("linalg.EigenValueDecomposition")
        arr = matrix._arr if isinstance(matrix, Matrix) else np.asarray(matrix, dtype=np.float64)
        m = EigenSolverMethod(method).value.lower()
        res = ch.eigen_symmetric(arr, method=m)
        self._a = arr.copy()
        self._values = np.asarray(res["values"], dtype=np.float64)
        self._vectors = np.asarray(res["vectors"], dtype=np.float64)
        self._converged = bool(res.get("converged", True))
        self._ess = float(res.get("effective_sample_size", float("nan")))

    @property
    def a(self) -> np.ndarray:
        return self._a

    @property
    def eigenvalues(self) -> np.ndarray:
        return self._values

    @property
    def eigenvectors(self) -> np.ndarray:
        return self._vectors

    @property
    def is_converged(self) -> bool:
        return self._converged

    def effective_sample_size(self) -> float:
        return self._ess


class SingularValueDecomposition:
    def __init__(self, matrix: Any) -> None:
        record_corehydro("linalg.SingularValueDecomposition")
        arr = matrix._arr if isinstance(matrix, Matrix) else np.asarray(matrix, dtype=np.float64)
        self._a = arr.copy()
        res = ch.svd_decomposition(arr)
        self._u = np.asarray(res["u"], dtype=np.float64)
        self._v = np.asarray(res["v"], dtype=np.float64)
        self._w = np.asarray(res["w"], dtype=np.float64)
        self._threshold = float(res["threshold"])

    @property
    def a(self) -> np.ndarray:
        return self._a

    @property
    def u(self) -> np.ndarray:
        return self._u

    @property
    def v(self) -> np.ndarray:
        return self._v

    @property
    def w(self) -> np.ndarray:
        return self._w

    @property
    def threshold(self) -> float:
        return self._threshold

    def solve(self, b: Any, threshold: float = -1.0) -> np.ndarray:
        record_corehydro("linalg.SingularValueDecomposition.solve")
        return np.asarray(ch.svd_solve(self._a, np.asarray(b, dtype=np.float64), threshold=float(threshold)), dtype=np.float64)


def make_symmetric_positive_definite(matrix: Any) -> np.ndarray:
    record_corehydro("linalg.make_symmetric_positive_definite")
    m = matrix._arr if isinstance(matrix, Matrix) else np.asarray(matrix, dtype=np.float64)
    return np.asarray(ch.make_symmetric_positive_definite(m), dtype=np.float64)
