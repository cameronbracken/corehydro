"""No-op runtime module for corehydro-backed pynumerics (never loads .NET)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pynumerics._version import _CORE_PATH

_INITIALIZED = False


class RuntimeLoadError(RuntimeError):
    pass


def initialize(*args: Any, **kwargs: Any) -> None:
    global _INITIALIZED
    _INITIALIZED = True


def is_initialized() -> bool:
    return _INITIALIZED


def runtime_dir() -> Path:
    return _CORE_PATH.parent


def get_runtime_info() -> dict[str, Any]:
    return {"backend": "corehydropy", "core_path": str(_CORE_PATH)}


def add_assembly(*args: Any, **kwargs: Any) -> None:
    return None


def loaded_assemblies() -> tuple[str, ...]:
    return ("corehydropy._core",)
