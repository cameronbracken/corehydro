"""Version and provenance constants for the corehydropy-backed pynumerics package."""

from __future__ import annotations

import hashlib
from pathlib import Path

from corehydropy import _core

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


__version__ = "2.3.0"
NUMERICS_VERSION = "2.3.0"
NUMERICS_ASSEMBLY_VERSION = "2.3.0.0"
NUMERICS_SOURCE_COMMIT = "corehydro"
NUMERICS_BUILD_COMMAND = "corehydropy"
_CORE_PATH = Path(_core.__file__).resolve()
NUMERICS_SHA256 = _sha256_file(_CORE_PATH)
