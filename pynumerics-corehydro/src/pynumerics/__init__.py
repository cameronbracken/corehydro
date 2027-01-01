"""corehydropy-backed drop-in compatibility package for pynumerics (zero .NET)."""

from pynumerics._version import (
    NUMERICS_ASSEMBLY_VERSION,
    NUMERICS_BUILD_COMMAND,
    NUMERICS_SHA256,
    NUMERICS_SOURCE_COMMIT,
    NUMERICS_VERSION,
    __version__,
)
from pynumerics.identity import (
    NumericsIdentity,
    assert_numerics_identity,
    numerics_identity,
)
from pynumerics.runtime import (
    RuntimeLoadError,
    add_assembly,
    get_runtime_info,
    initialize,
    is_initialized,
    loaded_assemblies,
    runtime_dir,
)

__all__ = [
    "NUMERICS_ASSEMBLY_VERSION", "NUMERICS_BUILD_COMMAND", "NUMERICS_SHA256", "NUMERICS_SOURCE_COMMIT",
    "NUMERICS_VERSION", "NumericsIdentity", "RuntimeLoadError",
    "__version__", "add_assembly", "assert_numerics_identity", "get_runtime_info", "initialize", "is_initialized",
    "loaded_assemblies", "numerics_identity", "runtime_dir",
]
