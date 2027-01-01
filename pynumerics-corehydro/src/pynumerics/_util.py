"""Shared helpers for the pynumerics PoC shim."""

from __future__ import annotations

from typing import Any
import numpy as np


def fold_name(value: str) -> str:
    return "".join(ch for ch in str(value).lower() if ch not in ("_", "-", " "))


def is_scalar_input(x: Any) -> bool:
    return np.ndim(x) == 0


def as_float_array(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)
