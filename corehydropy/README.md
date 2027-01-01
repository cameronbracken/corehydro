# corehydropy

Python bindings to the [corehydro](https://github.com/cameronbracken/corehydro) C++17 core
(an independent open-source port of the USACE-RMC
[Numerics](https://github.com/USACE-RMC/Numerics) and
[RMC-BestFit](https://github.com/USACE-RMC/RMC-BestFit) libraries) for stochastic
hydrology, flood-frequency, and extreme-value analysis.

Both `corehydropy` (Python) and `corehydror` (R) compile and execute the same C++17
source with a bit-exact Mersenne Twister generator, so seeded runs agree identically across
both languages.

## Install

Requires Python 3.10+ and a C++17 compiler:

```bash
pip install "git+https://github.com/cameronbracken/corehydro.git#subdirectory=corehydropy"
```

## Quick start

```python
import corehydropy as ch

# Distribution evaluation and MLE fitting
d = ch.Distribution("GeneralizedExtremeValue", [10849, 5745.6, 0.005])
d.quantile(0.99)
d.parameter_covariance(50, method="mle")

peaks = [12500, 15300, 8900, 22100, 18700, 14200, 9800, 28500, 17400, 11600,
         19200, 13800, 25600, 10500, 16900]
ch.gev_fit(peaks, method="mle")

# Bayesian frequency analysis and Bulletin 17C
fit = ch.univariate_analysis(peaks, "GeneralizedExtremeValue", seed=12345)
b17c = ch.bulletin17c_analysis(peaks, confidence_level=0.90, seed=12345)
```

## Running `USACE-RMC/Stochastics` without `.NET` (`pynumerics-corehydro`)

The companion pure-Python package [`pynumerics-corehydro`](../pynumerics-corehydro/) in
this repository provides a drop-in `pynumerics==2.3.0` compatibility layer backed 100% by
`corehydropy`'s compiled C++17 core (including stateful pybind11 handles in
`corehydropy._core` for distributions, `BootstrapAnalysis`, `UncertaintyAnalysisResults`,
`MersenneTwister`, `MultivariateNormal`, and `MultivariateStudentT`).

Install `corehydropy` and `pynumerics-corehydro` before `hydrostochastics` so `pip`
satisfies `pynumerics==2.3.0` without installing `pythonnet` or `.NET`:

```bash
pip install "git+https://github.com/cameronbracken/corehydro.git#subdirectory=corehydropy"
pip install "git+https://github.com/cameronbracken/corehydro.git#subdirectory=pynumerics-corehydro"
pip install "git+https://github.com/USACE-RMC/Stochastics.git"
```

Verify that `pynumerics` is using `corehydropy` with zero `.NET` modules loaded:

```python
import sys
import pynumerics

assert pynumerics.get_runtime_info()["backend"] == "corehydropy"
assert not [m for m in sys.modules if any(k in m.lower() for k in ("clr", "pythonnet", "dotnet"))]
```

See [`pynumerics-corehydro/README.md`](../pynumerics-corehydro/README.md) for full details
and the `corehydror` vignette `stochastics-without-dotnet` for calling `Stochastics` from
R via `reticulate`.

## Documentation

- [Documentation site & worked examples](https://cameronbracken.github.io/corehydro/)
- [Python API reference](https://cameronbracken.github.io/corehydro/reference/)
- [R API reference](https://cameronbracken.github.io/corehydro/r/)

## License

0BSD (same as `corehydro` and `USACE-RMC/Numerics`).
