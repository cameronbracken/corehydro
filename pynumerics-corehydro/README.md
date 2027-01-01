# pynumerics-corehydro

A drop-in pure-Python `pynumerics==2.3.0` compatibility package backed by
[`corehydropy`](../corehydropy/) — enabling downstream Python packages that depend on
USACE-RMC's `pynumerics` (such as
[`USACE-RMC/Stochastics`](https://github.com/USACE-RMC/Stochastics)) to run on the
native C++17 `corehydro` core with **zero `.NET` runtime and zero `pythonnet`**.

## Why

The official `pynumerics` package wraps `Numerics.dll` through `pythonnet` and requires
a matching `.NET` runtime installed beside Python. `pynumerics-corehydro` exposes the
same `pynumerics` Python module hierarchy and satisfies the `pynumerics==2.3.0` package
metadata pin, routing every numerical call directly to `corehydropy`'s compiled C++17
port of `USACE-RMC/Numerics` (with zero SciPy fallbacks).

Because `corehydropy` and `corehydror` execute the same compiled C++17 code and bit-exact
Mersenne Twister stream, seeded calculations in `Stochastics` (or any caller of
`pynumerics`) reproduce identically from Python and from R (`corehydror` + `reticulate`).

## Installation

Install `corehydropy` and `pynumerics-corehydro` **before** installing `hydrostochastics`
so `pip` sees `pynumerics==2.3.0` already satisfied and does not download the `.NET`
wheel from PyPI:

```bash
# From a local checkout of corehydro:
pip install ./corehydropy ./pynumerics-corehydro

# Or directly from GitHub:
pip install "git+https://github.com/cameronbracken/corehydro.git#subdirectory=corehydropy"
pip install "git+https://github.com/cameronbracken/corehydro.git#subdirectory=pynumerics-corehydro"

# Then install USACE-RMC/Stochastics (hydrostochastics) — uses corehydropy, zero .NET:
pip install "git+https://github.com/USACE-RMC/Stochastics.git"
```

## Quick verification (zero .NET)

```python
import sys
import pynumerics
from pynumerics.distributions import GeneralizedExtremeValue
from pynumerics.sampling import MersenneTwister

print(pynumerics.get_runtime_info())
# {'backend': 'corehydropy', 'core_path': '.../_core....so'}

gev = GeneralizedExtremeValue(100.0, 10.0, -0.05)
print(gev.inverse_cdf(0.99))
print(MersenneTwister(12345).next_doubles(3))

# Confirm no .NET / pythonnet modules are loaded:
dotnet_mods = [m for m in sys.modules if any(k in m.lower() for k in ("clr", "pythonnet", "dotnet"))]
assert dotnet_mods == []
```

## Using with R (`corehydror` + `reticulate`)

You can also call `Stochastics` (or `pynumerics`) from R with zero `.NET` by pointing
`reticulate` at a Python environment with `corehydropy`, `pynumerics-corehydro`, and
`hydrostochastics` installed. See the `corehydror` vignette
`vignette("stochastics-without-dotnet", package = "corehydror")` for a worked example
verifying bit-identical seeded parity between `corehydror` and `Stochastics` in the
same R session.

## Scope & known differences vs `.NET` `pynumerics`

- **100% native `corehydropy` C++17 core**: distributions (including `IStandardError`,
  `IBootstrappable`, `BootstrapAnalysis`, `UncertaintyAnalysisResults`, `Empirical`,
  `CompetingRisks`, `Mixture`, `KernelDensity`), bivariate copulas, multivariate
  distributions (`MultivariateNormal`, `MultivariateStudentT`, `Dirichlet`,
  `Multinomial`), regional frequency analysis (`RegionalData`, `RegionalGrowthCurve`,
  `RegionalHomogeneityTest`), statistics & column statistics, sampling (`MersenneTwister`,
  `Stratify`, Latin hypercube), linear algebra (SVD, SPD regularization), special
  functions, quadrature, Brent root finding, hypothesis tests, and goodness-of-fit.
- **No `.NET` / `System.*` interop**: callers that explicitly `import pythonnet` or
  `import System` to test CoreCLR internals are out of scope by design.
- **Runtime identity**: `pynumerics.get_runtime_info()["backend"]` reports
  `"corehydropy"` and `NUMERICS_SHA256` hashes the compiled `corehydropy._core` shared
  library rather than `Numerics.dll`.
- **Platform `libm` rounding**: transcendental functions (`exp`, `log`, `pow`) follow the
  host C++ `libm`, which can differ by 1–2 ULPs from Windows x64 `.NET` hex-float pins.

## Running tests

```bash
pytest pynumerics-corehydro/tests -q
```

## License

0BSD (same as `corehydro` and `USACE-RMC/Numerics`).
