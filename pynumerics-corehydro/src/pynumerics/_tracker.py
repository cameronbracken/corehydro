"""Lightweight call counter for the corehydropy-backed pynumerics PoC shim."""

from __future__ import annotations

import collections

COREHYDRO_CALLS: collections.Counter[str] = collections.Counter()
FALLBACK_CALLS: collections.Counter[str] = collections.Counter()


def record_corehydro(name: str) -> None:
    COREHYDRO_CALLS[name] += 1


def record_fallback(name: str) -> None:
    FALLBACK_CALLS[name] += 1
