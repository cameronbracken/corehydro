"""Link functions backed by corehydropy."""

from __future__ import annotations

from typing import Any, Sequence
import numpy as np
import corehydropy as ch

from pynumerics._tracker import record_corehydro


class LinkController:
    def __init__(self, links: Sequence[Any]) -> None:
        self._links = [
            ch.link_function("identity" if lk is None else str(lk).lower())
            for lk in links
        ]

    def __len__(self) -> int:
        return len(self._links)

    def link(self, theta: Any) -> np.ndarray:
        record_corehydro("functions.LinkController.link")
        arr = np.asarray(theta, dtype=np.float64).ravel()
        return np.array([float(np.ravel(ch.link(lk, [float(v)]))[0]) for lk, v in zip(self._links, arr)], dtype=np.float64)

    def inverse_link(self, eta: Any) -> np.ndarray:
        record_corehydro("functions.LinkController.inverse_link")
        arr = np.asarray(eta, dtype=np.float64).ravel()
        return np.array([float(np.ravel(ch.link_inverse(lk, [float(v)]))[0]) for lk, v in zip(self._links, arr)], dtype=np.float64)

    def link_jacobian(self, theta: Any) -> np.ndarray:
        record_corehydro("functions.LinkController.link_jacobian")
        arr = np.asarray(theta, dtype=np.float64).ravel()
        diag = [float(np.ravel(ch.link_derivative(lk, [float(v)]))[0]) for lk, v in zip(self._links, arr)]
        return np.diag(np.asarray(diag, dtype=np.float64))
