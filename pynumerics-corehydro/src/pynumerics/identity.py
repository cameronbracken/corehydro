"""Identity reporting for corehydro-backed pynumerics."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from pynumerics._version import NUMERICS_ASSEMBLY_VERSION, NUMERICS_SHA256, NUMERICS_VERSION, _CORE_PATH
from pynumerics.runtime import RuntimeLoadError, initialize


@dataclass(frozen=True)
class NumericsIdentity:
    version: str
    informational_version: str
    location: Path
    sha256: str

    @property
    def is_packaged(self) -> bool:
        return self.sha256 == NUMERICS_SHA256 and self.version == NUMERICS_ASSEMBLY_VERSION


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def numerics_identity() -> NumericsIdentity:
    initialize()
    return NumericsIdentity(
        version=NUMERICS_ASSEMBLY_VERSION,
        informational_version=NUMERICS_VERSION,
        location=_CORE_PATH,
        sha256=NUMERICS_SHA256,
    )


def assert_numerics_identity(version: str | None = None, sha256: str | None = None) -> NumericsIdentity:
    identity = numerics_identity()
    expected_version = NUMERICS_ASSEMBLY_VERSION if version is None else version
    expected_sha = NUMERICS_SHA256 if sha256 is None else sha256.lower()
    if identity.version != expected_version:
        raise RuntimeLoadError(f"Expected version {expected_version}, got {identity.version}")
    if identity.sha256 != expected_sha:
        raise RuntimeLoadError(f"Expected sha256 {expected_sha}, got {identity.sha256}")
    return identity
