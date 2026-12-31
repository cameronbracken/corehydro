# Upstream C# issues: resolved log

Archive of the entries from `docs/upstream-csharp-issues.md` whose resolution is **confirmed** --
either fixed upstream (in `Numerics` v2.1.4 / `2a0357a`, v2.2.0 / `7e8e8d1`, or v2.3.0 /
`f97fb00`; or `RMC.BestFit` v2.0.0 / `c2e6192` or v2.0.1 / `0d478ef`) and ported, or fixed on the
port side with the fix validated by the fixture suite and the dotnet oracle gate. Entries are
preserved verbatim as they stood in the open log, in their original order; each carries a
**Status:** bullet recording what resolved it and where the regression coverage lives. The July
2026 reconciliation-pass summary is kept near the end of this file.

Open findings live in `docs/upstream-csharp-issues.md`. Code comments that reference that file for
one of the findings below predate this split; the entry they mean is here.

---

## BUG — StudentT PDF omits the 1/σ Jacobian (density does not integrate to 1 for σ≠1) (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Distributions/Univariate/StudentT.cs`, `PDF(x)`.
- **What:** For the location-scale Student-t with parameters `[μ, σ, ν]`, `PDF` computes the
  standard t density at `Z=(x−μ)/σ` and returns it **without** the `1/σ` scaling factor. The result
  is not a proper probability density when `σ≠1` (it does not integrate to 1).
- **Evidence (oracle):** `StudentT(2.5, 0.5, 4).PDF(1.4)` returns `0.0516476521260042`; a correctly
  scaled density is `0.1032953...` (exactly 2× = 1/σ with σ=0.5).
- **Status:** RESOLVED. Numerics v2.1.4 `PDF` now computes `inverseSigma = 1.0 / Sigma` and
  multiplies both return paths (the ν ≥ 1e8 normal-approximation branch and the general branch)
  by it. Ported in the upstream-sync Task 4; every σ≠1 PDF oracle was re-pinned by bit-scaling
  the old literal by `1/σ`, and a location-scale PDF identity case was added.
- **Port handling (historical):** mirrored faithfully (oracle-verified); the C++ header noted it.
- **Originally suggested C# fix (this is exactly what v2.1.4 did):** multiply the returned density
  by `1.0 / Sigma`. NOTE this changes oracle values for every σ≠1 case — coordinate with the test
  literals.

## BUG — Beta / GeneralizedBeta Mode can fall outside the support (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Distributions/Univariate/BetaDistribution.cs` and `GeneralizedBeta.cs`, `Mode`.
- **What:** The mode uses `(α−1)/(α+β−2)` (rescaled to `[min,max]` for GeneralizedBeta). The
  guard only special-cases `α≤1 && β≤1` (→ midpoint). When exactly one shape is `<1` and
  `α+β<2`, the denominator `α+β−2` is a small negative number and the formula returns a value far
  outside the support.
- **Evidence (oracle):** `GeneralizedBeta(α=0.42, β=1.57, min=0, max=1).Mode` returns `≈ 58.0`
  (support is `[0,1]`). Same math applies to `BetaDistribution` on `[0,1]`.
- **Status:** RESOLVED. Numerics v2.1.4 widened the guard to the full boundary ladder:
  `α==1 && β==1` and `α<1 && β<1` return the midpoint, `α<=1 && β>=1` returns the lower boundary,
  `α>=1 && β<=1` returns the upper boundary, and only the interior case reaches
  `(α−1)/(α+β−2)`. GeneralizedBeta applies the same ladder rescaled to `[min,max]`; the PERT
  degenerate midpoint is preserved. Ported in the upstream-sync Task 6.
- **Port handling (historical):** mirrored faithfully (oracle-verified).
- **Originally suggested C# fix (this is what v2.1.4 did):** for a U- or J-shaped Beta (`α<1` xor
  `β<1`) the density has no interior mode; return the maximising boundary (`min` or `max`) or
  `NaN`, not the extrapolated formula.

## BUG — GeneralizedLogistic L-moment methods divide by zero at κ=0 (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Distributions/Univariate/GeneralizedLogistic.cs`,
  `LinearMomentsFromParameters` (`1/κ − π/sin(κπ)`) and `ParametersFromLinearMoments`
  (`sin(κπ)/(κπ)`).
- **What:** Neither guards `κ→0`; both evaluate `0/0` at `κ=0`, yielding `NaN`/`Inf`. κ=0 is the
  ordinary Logistic (a valid, common case).
- **Status:** RESOLVED, and the divergence is retired. Numerics v2.1.4 added an exact `κ == 0`
  branch returning the L'Hôpital limits AND a `|κ| <= NearZero` truncated-series branch that the
  C++ did not have. The upstream-sync Task 5 converged the C++ onto upstream's exact formulation
  (series and all) rather than keeping our own limit-only version, so the values are now
  oracle-verifiable in both branches.
- **Port handling (historical):** intentional divergence — the C++ returned the L'Hôpital limits
  (`L1=ξ, L2=α, T3=0, T4=1/6`), documented in-header; not oracle-verifiable (C# returned NaN).
- **Originally suggested C# fix (v2.1.4 did this and more):** add a `|κ| < NearZero` branch
  returning those limits.

## BUG — LogPearsonTypeIII.LinearMomentsFromParameters overflows for small skew (large α) (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Distributions/Univariate/LogPearsonTypeIII.cs`, `LinearMomentsFromParameters`
  (the `L2 = ... * Gamma.Function(α+0.5)/Gamma.Function(α) ...` line).
- **What:** For small skew, `α = 4/γ²` becomes large; `Gamma.Function(α)` overflows to `+Inf`
  around `α≳171`, so the ratio is `Inf/Inf = NaN`. The **inverse** method
  `ParametersFromLinearMoments` already has an `α≥100` Stirling-approximation branch for exactly this
  ratio; the forward method does not, so the two directions are inconsistent.
- **Status:** RESOLVED, and the divergence is retired. Numerics v2.1.4's
  `LinearMomentsFromParameters` now branches on `alpha < 100` and otherwise uses
  `L2 = sigma / sqrt(pi) * (1 − 1/(8α) + 1/(128α²))`; it also added an exact `gamma == 0` early
  return. The upstream-sync Task 5 converged the C++ onto upstream's exact correction terms, so
  the previously unverifiable branch now has oracles.
- **Port handling (historical):** intentional divergence — the C++ added its own `α≥100` Stirling
  branch to the forward method, documented in-header; not oracle-verifiable (C# NaN).
- **Originally suggested C# fix (this is exactly what v2.1.4 did):** apply the same Stirling ratio
  (`Γ(α+0.5)/Γ(α) ≈ √α·(1 − 1/(8α) + …)`) in `LinearMomentsFromParameters` as already done in
  `ParametersFromLinearMoments`.

## BUG — UnivariateDistributionFactory has no case for VonMises (falls through to Deterministic) (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Distributions/Univariate/Base/UnivariateDistributionFactory.cs`,
  `CreateDistribution(UnivariateDistributionType)`.
- **What:** `UnivariateDistributionType.VonMises` has no `case`, so the factory returns a
  `Deterministic` distribution instead — silently wrong for any code that constructs VonMises by type
  (e.g. serialization round-trips, generic UIs).
- **Evidence:** the dotnet oracle emitter had to bypass the factory and `new VonMises()` directly.
- **Status:** RESOLVED. Numerics v2.1.4 rewrote the factory as a complete `switch` with a
  `case UnivariateDistributionType.VonMises: return new VonMises();` arm and a `default` that
  throws on an unknown type instead of silently returning `Deterministic`. It also added
  `TryCreateDistribution(type, out dist)`. Ported in the upstream-sync Task 7 (the C++ factory
  already had VonMises; it gained the throwing default and `try_create_distribution`).
- **Port handling (historical):** the C++ factory included VonMises; the emitter used a
  direct-construction bypass.
- **Originally suggested C# fix (this is exactly what v2.1.4 did):** add the `VonMises` case and
  audit the factory against the full `UnivariateDistributionType` enum.

## BUG (pattern) — SetParameters validates before assigning fields (invalid scale reported valid) (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Distributions/Univariate/Gumbel.cs`, `SetParameters` / `ValidateParameters`
  ordering (and potentially other distributions using the same field-assignment order).
- **What:** `SetParameters` assigns the location, then validates using the scale field that has **not
  yet been updated** (reads the stale/previous `_alpha`). An invalid incoming scale (`0`, `NaN`,
  negative) can therefore leave `ParametersValid == true`. Location-invalidity is detected correctly;
  scale-invalidity is not, in the affected ordering.
- **Evidence:** scale-invalid `parameters_valid` cases could not be reproduced through the C# oracle
  for Gumbel — the C# reports them valid.
- **Status:** RESOLVED. Numerics v2.1.4 reordered the affected setters to assign every field
  first and then validate the passed arguments: `Gumbel.SetParameters` is now
  `_xi = location; _alpha = scale; _parametersValid = ValidateParameters(location, scale, false)
  is null;`, and the same pattern was applied across the validation wave
  (Logistic, InverseChiSquared, Binomial, Deterministic, NoncentralT) together with NaN/Inf
  rejection in ChiSquared, KernelDensity and others. Ported in the upstream-sync Task 3; the
  scale-invalid `parameters_valid` cases now have C# oracles.
- **Port handling (historical):** the C++ validated the incoming arguments directly (correct), so
  scale-invalid cases were caught but were not oracle-checked.
- **Originally suggested C# fix (this is exactly what v2.1.4 did):** assign all fields before
  calling `ValidateParameters`, or validate the passed arguments rather than the fields.

## VERIFY (arguable BUG) — PearsonTypeIII / LogPearsonTypeIII L-skewness sign for negative skew (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Distributions/Univariate/PearsonTypeIII.cs` (and `LogPearsonTypeIII.cs`),
  `LinearMomentsFromParameters`.
- **What:** `T3` (L-skewness) is computed from `α = 4/γ²`, which is always positive, and the
  rational approximation yields a **positive** T3 regardless of the sign of the skew `γ`. For a
  negative-skew distribution the L-skewness should be negative. The sign of `γ` appears to be dropped.
- **Status:** RESOLVED, and the answer was yes. Numerics v2.1.4 ends
  `LinearMomentsFromParameters` with `T3 *= Math.Sign(gamma);` in both PearsonTypeIII and
  LogPearsonTypeIII, and both classes gained exact `gamma == 0` / `T3 == 0` branches in both
  directions so the round trip stays consistent. Ported in the upstream-sync Task 5; the
  negative-skew L-moment fixture re-pinned from the old positive value to the signed one.
- **Port handling (historical):** we initially added a sign flip, then reverted it to match C#
  exactly (an early implementer "correction" that broke round-trip consistency with the
  faithfully-ported `ParametersFromLinearMoments`). Kept bug-for-bug; a negative-skew L-moment
  fixture reproduced the C# (positive) value.

## CONSISTENCY — StudentT.InverseCDF extreme-tail overflow ignores location/scale (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Distributions/Univariate/StudentT.cs`, `InverseCDF` overflow guard.
- **What:** on the extreme-tail overflow path it returns a bare `rflg * double.MaxValue`, without the
  `μ + σ·t` transform applied on the normal return path. For non-default `μ`/`σ` the extreme quantile
  is not on the same scale as the rest of the function.
- **Status:** RESOLVED. Numerics v2.1.4 refactored the tail branch: the `double.MaxValue`
  saturation guard is gone and both branches now return through the location-scale transform
  (`return Mu + Sigma * (rflg * t);`). Ported in the upstream-sync Task 4, with extreme-tail cases
  at p = 1e-155 and 1e-150 pinned to show μ/σ retention.
- **Port handling (historical):** mirrored faithfully.
- **Originally suggested C# fix (v2.1.4 did the equivalent):** return `μ + σ · rflg ·
  double.MaxValue` (or `±Infinity`) for consistency.

## CONSISTENCY — BivariateEmpirical.SetParameters does not invalidate the cached Bilinear (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Distributions/Multivariate/BivariateEmpirical.cs`, `SetParameters` /
  `CDF(double, double)`.
- **What:** `CDF` lazily builds the `bilinear` field only `if (bilinear == null)`. Calling
  `SetParameters` a second time (new grid) after a `CDF` call has already run does not reset
  `bilinear` to null, so subsequent `CDF` calls keep interpolating against the OLD grid.
- **Status:** RESOLVED. Numerics 2a0357a (v2.1.4) added `bilinear = null;` at the end of
  `SetParameters`, plus new finite-value (NaN/Inf) checks on X1/X2/the probability grid. Ported in
  the upstream-sync Task 9: `set_parameters()` in `bivariate_empirical.hpp` now resets `bilinear_`,
  and `validate_parameters()` gained the matching finiteness checks (checked immediately before
  each ascending-order/range check, same relative position as the new C# guards -- a NaN
  previously slipped through the ascending-order comparisons undetected, since NaN compares false
  in both directions, and reported `parameters_valid() == true`). See
  `fixtures/distributions/multivariate/bivariate_empirical.json`'s
  `set_parameters_invalidates_bilinear_interpolator` (adapted from the new
  `Test_BivariateEmpirical.SetParametersInvalidatesBilinearInterpolator`) and the three
  `*_non_finite_invalid` cases, all reproduced against the real C# library.
- **Evidence:** read from source; not exercised by any fixture pre-v2.1.4 (constructed once, `CDF`
  called several times against the same grid, per `Test_BivariateEmpirical.Test_BivariateEmp`).
  Confirmed reproducible post-fix via `tools/verify_oracles.py`.
- **Port handling (historical, pre-v2.1.4):** mirrored faithfully (`bilinear_` was likewise never
  reset in `set_parameters()`).
- **Originally suggested C# fix (this is exactly what v2.1.4 did):** set `bilinear = null;` at the
  end of `SetParameters`.

## CONSISTENCY — Linear vs. Bilinear use different (clamped vs. unclamped) log10 for the Logarithmic transform (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Data/Interpolation/Linear.cs` (`Tools.Log10`, clamps values `< 1E-16` to
  `1E-16`) vs. `Numerics/Data/Interpolation/Bilinear.cs` (`Math.Log10` directly, no clamp).
- **What:** the two interpolation classes apply the Logarithmic transform inconsistently: Linear
  is guarded against `log(0)`/`log(negative)` producing `-Inf`/`NaN`; Bilinear is not, despite
  Bilinear internally reusing Linear instances for its search machinery.
- **Status:** RESOLVED. Numerics 33dc1af (v2.1.4) switched every `Math.Log10` call in
  `Bilinear.cs`'s Logarithmic-transform branches to the guarded `Tools.Log10`, matching Linear.
  Ported in the upstream-sync T1 task: `bilinear.hpp` now calls
  `corehydro::numerics::clamped_log10` at every log10 site, exactly like `linear.hpp`. See
  `fixtures/special_functions/bilinear.json`'s `log_floor_*` cases (adapted from the new
  `Test_LogarithmicFloorMatchesLinearInterpolation`), confirmed reproducible against the real C#
  Bilinear class.
- **Port handling (historical, pre-v2.1.4):** mirrored faithfully (`Linear::base_interpolate`/
  `extrapolate` used `corehydro::numerics::clamped_log10`; `Bilinear::interpolate` used plain
  `std::log10`), documented at both call sites.

## BUG (risk) — MultivariateNormal.COVSRT "permute limits" loop condition is inverted (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Distributions/Multivariate/MultivariateNormal.cs`, `COVSRT`, the
  `for (int j = i - 1; j < 0; j--)` loop inside the `CVDIAG <= 0` branch (permute limits/rows when
  a covariance diagonal entry is degenerate).
- **What:** counting DOWN from `j = i - 1` with a `j < 0` continuation condition means the loop body
  only ever runs when `i == 0` (so `j` starts at `-1`, which already satisfies `j < 0`); for every
  `i >= 1` the condition fails immediately and the loop never executes. When it does run (`i == 0`,
  `j == -1`), it immediately indexes `COV[II + j]` with `II == 0`, i.e. `COV[-1]` — in C# this throws
  `IndexOutOfRangeException`. The condition looks like a Fortran `DO j = i-1, 0, -1` mistranslated
  (should be `j >= 0`). For `i >= 1`, the buggy loop was worse than "throws" — it silently did
  NOTHING (falling through to the trailing `Y[i] = 0;` with `A[i]`/`B[i]` unscaled and unpermuted),
  producing a wrong (not crashing) collapsed-CDF result whenever a rank-deficient covariance's
  redundant dimension sorted to any position OTHER than the very first pivot.
- **Status:** RESOLVED. Numerics 651035e (v2.1.4) fixed the whole degenerate-diagonal region:
  loop bounds `j >= 0` / `l <= j` / `l <= i - 1` / `k >= l` / `m <= k`, the packed index
  `l * (l + 1) / 2 + j + 1` (was `(l - 1) * l / 2 + j + 1`), the swap offset `IJ - k + m - 1` (was
  `IJ - k + m`), and the `IJ` decrement `IJ - k - 1` (was `IJ - k`). Ported in the upstream-sync
  Task 9: `covsrt` in `multivariate_normal.hpp` replaces the whole region wholesale, transcribed
  verbatim from the fixed C# rather than patched incrementally, retiring the bounds-guard divergence
  below. New coverage: `fixtures/distributions/multivariate/multivariate_normal.json`'s
  `cdf_perfect_correlation_collapse`, `cdf_perfect_anticorrelation_collapse`, and
  `cdf_permuted_rank_deficient_collapse_{a,b}` (the last pair drives the SAME rank-1 redundancy
  through two different sorted positions, exercising the fix at more than one `i`), all reproduced
  against the real C# library.
- **Evidence:** static analysis of the loop bounds; not hit by any existing unit test pre-v2.1.4
  (requires a degenerate/near-zero effective covariance diagonal at a non-first COVSRT-sorted
  pivot). Confirmed reproducible post-fix via `tools/verify_oracles.py`.
- **Port handling (historical, pre-v2.1.4):** the C++ (`core/include/.../multivariate_normal.hpp`,
  `covsrt`) transcribed the loop verbatim but added a minimal bounds guard immediately before the
  first `COV[II + j]` access: if `II + j < 0` it threw `std::out_of_range` instead of indexing.
  `std::vector::operator[]` performs no bounds check, so the verbatim `i==0` access would otherwise
  be undefined behavior (a heap-corrupting out-of-bounds write) rather than the catchable
  `IndexOutOfRangeException` C# raises there. Retired in Task 9 -- the fixed loop no longer produces
  an out-of-range access on this port's fixture-exercised inputs.
- **Originally suggested C# fix (this is exactly what v2.1.4 did):** change the loop condition to
  `j >= 0` (or reverse the iteration order to match the apparent Fortran intent); add a regression
  test with a rank-deficient covariance matrix that forces a non-first sorted pivot to be
  numerically zero.

## COSMETIC — MultivariateNormal.MVNDNT return value is always 0 (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Distributions/Multivariate/MultivariateNormal.cs`, `MVNDNT`.
- **What:** the local `result` is initialized to `0` and never reassigned anywhere in the method
  body, so `MVNDNT` always returns `0.0`. Its only caller, `MVNDST`, casts this return straight into
  `INFORM` (`INFORM = (int)MVNDNT(...)`), so `INFORM` is always (re)initialized to `0` regardless of
  what `COVSRT`/`MVNLMS`/`BVNMVN` computed; only the `N-INFIS >= 2` branch (via `DKBVRC`) can set it
  to anything else afterward.
- **Status:** RESOLVED. Numerics 2a0357a (v2.1.4) changed `MVNDNT` from `private double` to
  `private void`, with `MVNDST` now setting `INFORM = 0` explicitly before calling it instead of
  casting the old always-0 return value -- a pure shape mirror, no behavior change. Ported in the
  upstream-sync Task 9: `mvndnt`/`mvndst` in `multivariate_normal.hpp` mirror the new void shape.
- **Port handling (historical, pre-v2.1.4):** mirrored faithfully (`mvndnt` always returned `0.0`),
  documented in-header. Harmless in practice — `INFORM` ended up correct for the only case that
  mattered (multi-dimensional integration) — but the return value itself was dead code.
- **Originally suggested C# fix (this is exactly what v2.1.4 did):** either remove the unused
  return value (change `MVNDNT` to `void`) or wire it
  up if some future INFORM semantics were intended for the `N-INFIS` 0/1 branches.

## COSMETIC — NoncentralT dead `TT` variable (RESOLVED in Numerics v2.1.4 / 2a0357a)

(Split out of the "dead variables / heritage artifacts" entry; the still-open items from that
entry remain in the open log.)

- `NoncentralT.cs`: a `TT` variable is assigned then never used after the sign flip (a FORTRAN
  translation artifact). Harmless. **RESOLVED**: v2.1.4's AS 243 de-goto refactor removed it
  (three `TT` occurrences at `a2c4dbf`, zero at `2a0357a`); the math is unchanged. Ported in the
  upstream-sync Task 3.

## BUG — ArchimedeanCopula.ValidateParameter never returns null, so ParametersValid is always false (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Distributions/Bivariate Copulas/Base/ArchimedeanCopula.cs`,
  `ValidateParameter(double parameter, bool throwException)`.
- **What:** The base `BivariateCopula.Theta` setter is `_parametersValid = ValidateParameter(value,
  false) is null;` (see `BivariateCopula.cs`) -- the C# convention used correctly by
  `NormalCopula`/`StudentTCopula`, whose `ValidateParameter` `return null;` when the parameter is in
  range. `ArchimedeanCopula.ValidateParameter`'s final branch instead did
  `return new ArgumentOutOfRangeException(nameof(Theta), "Parameter is valid");` -- a non-null
  exception object, even though the message says the parameter IS valid. Because `is null` was
  therefore always false, `ParametersValid` was unconditionally `false` for any Archimedean copula
  that does NOT override `ValidateParameter` itself: Clayton, Gumbel, and Joe, but NOT AliMikhailHaq
  (AMH) or Frank -- `AMHCopula.cs` and `FrankCopula.cs` each have their own `ValidateParameter`
  override that is textually identical to `ArchimedeanCopula`'s except the final branch correctly
  `return null;`, so `AMHCopula`/`FrankCopula` instances got a correctly-working `ParametersValid`
  even before the fix. (An earlier version of this entry said the bug affected "every
  Archimedean-derived copula (Clayton, AliMikhailHaq, Frank, Gumbel, Joe)" -- that blanket claim was
  wrong for AMH/Frank; corrected here after reading all five concrete `.cs` files directly.) This
  never affected `PDF`/`CDF`/`InverseCDF` or any fit for any copula -- the "valid" branch never
  threw -- only the `ParametersValid` getter was wrong, and only for Clayton/Gumbel/Joe.
- **Status:** RESOLVED. Numerics 2a0357a (v2.1.4) changed the final branch to `return null;`,
  flipping `ParametersValid` from `false` to `true` for every in-range Clayton/Gumbel/Joe instance,
  and additionally added a NaN/Inf-first check ahead of the range check in
  `ArchimedeanCopula.ValidateParameter` (and in `AMHCopula`/`FrankCopula`/`NormalCopula`/
  `StudentTCopula.ValidateParameters`, none of which had ever had the sentinel bug but also lacked
  a finite-parameter guard before v2.1.4). The same commit added `BivariateCopula.CloneMarginal`
  (a new protected static helper) and routed every concrete `Clone()` through it so cloned copulas
  deep-copy their marginals instead of aliasing them. Ported in the upstream-sync Task 8: the
  sentinel fix and NaN/Inf guard in `archimedean_copula.hpp` (plus per-family NaN/Inf guards in
  `amh_copula.hpp`/`frank_copula.hpp`/`normal_copula.hpp`/`student_t_copula.hpp`), and
  `clone_marginal` in `bivariate_copula.hpp` called from all seven concrete `Clone()` overrides. See
  `fixtures/distributions/copulas/*.json`'s new `parameters_valid_*` cases (re-pinned from an
  implicit `false` to `true` for Clayton/Gumbel/Joe's valid-theta case, confirmed reproducible
  against the real C# library by `verify_oracles.py`) and `core/tests/test_copula_clone.cpp` (the
  Clone()-identity/deep-copy half, which does not fit the declarative fixture shape -- see that
  file's header).
- **Evidence (reproduced against the real C# library):** pre-fix, `new
  ClaytonCopula(2.0).ParametersValid` returned `false` even though `theta_minimum = -1`,
  `theta_maximum = +inf`, and `2.0` is well within range; `ValidateParameter(2.0,
  false).Message` was `"Parameter is valid (Parameter 'Theta')"` -- a non-null object. `new
  NormalCopula(0.5).ParametersValid` correctly returned `true` for the equivalent in-range case,
  confirming the divergence was specific to `ArchimedeanCopula.ValidateParameter`, not a design
  choice shared by all copulas. Post-fix (v2.1.4 / Task 8), `new ClaytonCopula(2.0).ParametersValid`
  returns `true`, confirmed reproducible via `tools/verify_oracles.py`.
- **Port handling (historical, pre-v2.1.4):** mirrored faithfully. `archimedean_copula.hpp`'s
  `validate_parameter` returned a non-nullopt "Parameter is valid" message in the final branch
  (affecting `clayton_copula.hpp`/`gumbel_copula.hpp`/`joe_copula.hpp`, which do not override it),
  while `amh_copula.hpp`/`frank_copula.hpp` each carried their own correct override (`return
  std::nullopt;` in range), matching their C# counterparts. No fixture asserted `parameters_valid`
  on any Archimedean copula, since the value was not independently informative once the bug (and
  which copulas it did/didn't affect) was known.
- **Originally suggested C# fix (this is exactly what v2.1.4 did):** change
  `ArchimedeanCopula.ValidateParameter`'s final branch to `return null;`, matching
  `NormalCopula`/`StudentTCopula`/`AMHCopula`/`FrankCopula`. Upstream did not delete the
  now-redundant `AMHCopula`/`FrankCopula` overrides (they remain, textually equivalent to the fixed
  base), which is harmless.

## ROBUSTNESS — JointProbabilityHPCM's `cdf < 1e-300` underflow guard is commented out in cycle 1 (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Data/Statistics/Probability.cs`, `JointProbabilityHPCM`.
- **What:** the "First cycle" block computes `cdf = Normal.StandardCDF(z1);` and then has a
  commented-out line `//if (cdf < 1e-300) cdf = 1e-300;` immediately before `A = pdf / cdf;` (a
  potential division by a near-zero `cdf`). The "Remaining cycles" loop (only reached when the
  number of correlated events `n >= 3`) recomputes the analogous `cdf` and keeps the identical
  guard ACTIVE (not commented out) right before the same `A = pdf / cdf;` division. This asymmetry
  — a guard present in one loop and disabled (via comment) in a structurally identical one three
  lines apart — looks like an accidental omission (e.g. a guard added later to fix a NaN/Infinity
  seen only in the multi-cycle case, never back-ported to cycle 1) rather than an intentional
  design choice.
- **Status:** RESOLVED. Numerics 33dc1af (v2.1.4) named the guard `minimumCdf` and activated it
  in the "First cycle" block too, matching "Remaining cycles". Ported in the upstream-sync T1
  task: `joint_probability_hpcm` in `probability.hpp` now applies the shared `kMinimumCdf`
  constant in both places. See `fixtures/special_functions/probability.json`'s
  `extreme_probabilities_*` cases (adapted from the new
  `Test_JointProbabilityHPCM_ExtremeProbabilitiesRemainFinite`), confirmed reproducible against
  the real C# Probability class — though note the companion finding directly below, which this
  new coverage surfaced as a genuine prerequisite.
- **Evidence:** direct inspection of `Probability.cs`; not hit by any CompetingRisks fixture
  (`R[0,0] = Normal.StandardZ(probabilities[0])` is never so extreme that
  `Normal.StandardCDF(R[0,0])` underflows below `1e-300` for any component/x combination the
  fixtures exercise — the two closest CompetingRisks fixture cases keep `z1` well within a few
  standard deviations of the median).
- **Port handling (historical, pre-v2.1.4):** mirrored faithfully (`joint_probability_hpcm` in
  `probability.hpp` left the guard commented out in the analogous "First cycle" block, applied it
  in "Remaining cycles"),
  documented in-header at both the file comment and the function itself.
- **Suggested C# fix:** either add the matching `if (cdf < 1e-300) cdf = 1e-300;` guard to the
  first cycle (for consistency and to avoid a potential `A = pdf / 0` -> `Infinity`/`NaN` if `z1`
  is extreme enough), or confirm the omission is deliberate (e.g. cycle 1's `cdf` is provably
  bounded away from zero by some invariant not obvious from the code) and document why.

## BUG (C++ port only, unrelated to any C# diff) — `Normal::standard_cdf` used an unguarded erf formula, diverging from C#'s `Normal.StandardCDF` at extreme |z| (FIXED in the upstream-sync T1 task)

- **Where:** `core/include/corehydro/numerics/distributions/normal.hpp`, `standard_cdf(double z)`
  (the static helper mirroring `Normal.StandardCDF(Z)`; NOT the instance `cdf(x)` method, which
  correctly mirrors C#'s own separate, equally-unguarded `Normal.CDF(x)` — see below).
- **What:** discovered while curating the `Probability.hpcm_joint`/`hpcm_conditional_at` fixture
  cases for the JointProbabilityHPCM `minimumCdf` guard fix above. `standard_cdf` computed
  `Phi(z) = 0.5 * (1.0 + std::erf(z / sqrt(2)))` directly. For `z <~ -6`, `erf(z/sqrt2)` is so
  close to `-1` that `1.0 + erf(...)` suffers catastrophic cancellation and rounds to EXACTLY
  `0.0` in double precision — e.g. `standard_cdf(-9)` returned `0.0` instead of the true
  `~1.13E-19` — silently wrong, not merely imprecise. The real C# `Normal.StandardCDF(Z)` does
  NOT hit this: per `Numerics/Distributions/Univariate/Normal.cs`, it delegates to
  `MultivariateNormal.MVNPHI(Z)`, a Chebyshev-series algorithm (Schonfelder 1978) accurate to
  1E-15 across the whole range — the SAME algorithm this port's own
  `MultivariateNormal::mvnphi` already mirrors faithfully for the bivariate-CDF machinery, but
  calling it from `normal.hpp` isn't practical (`multivariate_normal.hpp` already depends on
  `normal.hpp`, so the reverse include would be circular). Note this affects ONLY the static
  `Normal.StandardCDF`/`standard_cdf` helper: the instance `Normal.CDF(x)`/`Normal::cdf(x)` (used
  by an actual `Normal(mu, sigma)` distribution instance) has its OWN separate erf-based formula
  in C# too (`0.5d * (1.0d + Erf.Function((x - Mu) / (Sigma * Tools.Sqrt2)))`), so that method's
  matching imprecision at extreme tails is a faithful mirror, not a divergence — left unchanged.
- **Evidence:** discovered because `JointProbabilityHPCM`'s z-values are clamped to `[-9, 9]`
  before every `Normal.StandardCDF`/`standard_cdf` call, so the new `Test_JointProbabilityHPCM_
  ExtremeProbabilitiesRemainFinite` inputs (probabilities `0` and `1E-320`) drive `z` to exactly
  that boundary. Comparing this port's (buggy) output against `tools/oracle_emitter --dump`
  showed a stark mismatch (this port: `joint = 0`, `cond = [0, 1, 0]`; real C#: `joint =
  1.71146...E-26`, `cond = [1.1286...E-19, 1.5176...E-7, 0.99927...]`) that couldn't be explained
  by the `minimumCdf` guard itself (both old and new C++ agreed with each other, since the
  guard's effect saturates against the same downstream `[0,1]` clamp either way).
- **Port handling:** fixed via the standard numerically-stable identity `Phi(z) =
  0.5 * erfc(-z/sqrt2)` (mathematically identical to the erf form since `erfc(x) = 1 - erf(x)`,
  but `erfc` doesn't lose precision as its argument grows, so it never cancels down to exactly
  0/1). Verified to reproduce the real C# MVNPHI-based value at `z=-9` to ~1E-15 RELATIVE
  precision (`1.1285884059538425E-19` here vs. `1.128588405953841E-19` from `oracle_emitter
  --dump`) — the two differ by ~6 ULP, NOT bit-for-bit, since C#'s MVNPHI is itself only a
  ~1E-15-accurate Chebyshev-series approximation (per its own doc comment) while this `erfc`
  form is the more accurate of the two — comfortably within the fixture's 1E-8 relative
  tolerance. Agrees with the old erf formula to ~1E-16 for every ordinary `z` any other
  existing fixture exercises — confirmed by the full `verify_oracles.py` gate (same 10
  pre-existing failures, zero new ones) and the full C++/R/Python suites (all green) after the
  change.
- **Suggested C# fix:** none — this is a C++-port-only bug with no C# analog to fix.

## CONSISTENCY — CompetingRisks.CreateMultivariateNormal() zeroes the public CorrelationMatrix as a side effect (PerfectlyNegative only) (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Distributions/Univariate/CompetingRisks.cs`, `CreateMultivariateNormal()`.
- **What:** in the `PerfectlyNegative` branch, the method does `CorrelationMatrix = new double[D,
  D];` (assigning a FRESH all-zero `D x D` matrix through the public property setter) and then
  fills a SEPARATE local `sigma` array with the actual synthetic rho matrix
  (`rho = -1/(D-1) + sqrt(ε)`) that gets passed to `new MultivariateNormal(mu, sigma)`. The public
  `CorrelationMatrix` getter therefore reads back all zeros after any CDF/PDF call in
  `PerfectlyNegative` mode — not the rho matrix the MVN's `.Covariance` actually holds. This looks
  like a leftover from refactoring (the zero matrix was probably meant to be a scratch buffer, not
  assigned to the public property) rather than intentional API design.
- **Status:** RESOLVED. Numerics 2a0357a (v2.1.4) deleted the `CorrelationMatrix = new double[D,
  D];` line entirely -- the `PerfectlyNegative` branch now builds its synthetic rho matrix purely
  into the local `sigma` array, leaving the public `CorrelationMatrix` untouched. The same commit
  also gave `Dependency` a side-effecting setter (invalidates the cached MVN when the mode
  actually changes) and made `SetParameters`/`ValidateParameters` throw/honor `throwException` for
  an empty `Distributions` list. Ported in the upstream-sync Task 9: `create_multivariate_normal()`
  in `competing_risks.hpp` no longer assigns to `correlation_matrix_` in the `PerfectlyNegative`
  branch; `dependency` became a private field with `dependency()`/`set_dependency()` accessors
  (invalidating `mvn_created_` on an actual change) in place of the plain public field the prior
  no-side-effect property justified; `set_parameters()` throws `std::invalid_argument` on a
  flattened-length mismatch; and a new `validate_parameters(parameters, throw_exception)` mirrors
  the throwException contract for the empty-Distributions case. See
  `fixtures/distributions/univariate/competing_risks.json`'s `dependency_change_cdf_before` /
  `dependency_change_correlation_preserved` / `dependency_change_cdf_after` (adapted from the new
  `Test_DependencyChangeInvalidatesMvnWithoutMutatingCorrelation`), all reproduced against the real
  C# library.
- **Evidence:** direct inspection; not exercised by any fixture assertion pre-v2.1.4 (no fixture
  read `CorrelationMatrix` back after a `PerfectlyNegative` CDF/PDF call). Confirmed reproducible
  post-fix via `tools/verify_oracles.py`.
- **Port handling (historical, pre-v2.1.4):** mirrored faithfully (`create_multivariate_normal()`
  in `competing_risks.hpp` likewise overwrote the mutable `correlation_matrix_` field with zeros in
  the `PerfectlyNegative` branch), documented in-header.
- **Originally suggested C# fix (this is exactly what v2.1.4 did):** use a local scratch array
  (e.g. `var scratchCorr = new double[D, D];`) instead of assigning through the public
  `CorrelationMatrix` property, so `CorrelationMatrix` retains whatever the caller last set (or
  `null`) rather than being silently zeroed by a `PerfectlyNegative`-mode CDF/PDF evaluation.

## BUG — Histogram.AddData's out-of-range "auto-adapt" branches are unreachable dead code (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Data/Statistics/Histogram.cs`, `AddData(double data)`.
- **What:** the XML doc comment promises "If the data value falls outside the range of the
  histogram, the start or end bin will automatically adapt," and the method body has branches
  (`data <= LowerBound` / `data >= UpperBound`) that look like they implement this by widening
  the first/last bin. But the method calls `GetBinIndexOf(data)` **unconditionally**, before
  either branch is checked — and `GetBinIndexOf` itself throws `ArgumentException` for any value
  strictly outside `[_bins.First().LowerBound, _bins.Last().UpperBound]` (which track the same
  bounds as the histogram's own `LowerBound`/`UpperBound`). So a point that would need the
  histogram to "auto-adapt" throws instead, before the adapting branch is ever reached. The two
  branches are only reachable at an **exact boundary match** (`data == LowerBound` or
  `data == UpperBound`), where the "expansion" is a no-op (each sets a bound to the value it
  already equals).
- **Status:** RESOLVED. Numerics 33dc1af (v2.1.4) moved the `GetBinIndexOf` call into an `else`
  branch reached only for genuinely interior values, and split each boundary branch into "exact
  match" (no-op) vs. "beyond the boundary" (now actually widens `LowerBound`/`UpperBound` and the
  endpoint bin). Ported in the upstream-sync T1 task, including one upstream asymmetry
  transcribed verbatim (the lower-extend branch marks the bins stale for re-sort, the
  upper-extend branch does not — harmless, since widening an endpoint never changes bin order).
  See `fixtures/special_functions/histogram.json`'s `adapt_*` cases (adapted from the new
  `Test_AddData_AdaptsEndpointBins`), confirmed reproducible against the real C# Histogram class.
- **Evidence:** direct inspection of the method body's statement order (`SortBins(); int index =
  GetBinIndexOf(data); if (data <= LowerBound) {...}`); confirmed by tracing `GetBinIndexOf`'s own
  guard (`if (value < _bins.First().LowerBound || value > _bins.Last().UpperBound) throw ...`).
  Not exercised by any Test_Histogram.cs test (none call `AddData` a second time with an
  out-of-range point after construction).
- **Port handling (historical, pre-v2.1.4):** mirrored faithfully — `histogram.hpp`'s
  `add_data(double)` called `get_bin_index_of()` first and let it throw, exactly like the C#;
  documented in the file header and at the call site.

## BUG — Search.Bisection always returns `start` in descending order (dead-branch comparator) (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Data/Interpolation/Support/Search.cs`, `Bisection(double x, IList<double>
  values, int start, SortOrder order)` (all three overloads share the same loop body).
- **What:** the bisection loop's branch condition is `x >= values[xm] && order ==
  SortOrder.Ascending` — a logical AND against the order flag, not the `(x >= values[xm]) ==
  ascending` equality test the algorithm needs to work in both directions (compare
  `Interpolater.cs`'s own `BisectionSearch`, which correctly uses the `==`-style test, or
  `Search.Hunt`'s analogous loop in the same file, which also gets it right via a boolean `ASCND`
  compared with `==`). For `order == SortOrder.Descending`, `order == SortOrder.Ascending` is
  always `false`, so the whole condition is always `false` regardless of `x` — the loop only ever
  shrinks `xhi`, `xlo` never advances past `start`, and `Bisection` returns `start` unconditionally
  instead of the correct bracketing index.
- **Status:** RESOLVED. Numerics 33dc1af (v2.1.4) split the loop into separate ascending
  (`x >= values[xm]`) / descending (`x < values[xm]`) branches rather than adopting the
  equality-test phrasing Interpolater/Hunt already used, but the effect is the same: descending
  bisection now correctly narrows `xlo` toward the bracketing index. Ported in the upstream-sync
  T1 task's `search.hpp`. See `fixtures/special_functions/search.json`'s `*_descending_*` cases
  (adapted from the new `Test_Search.cs`), confirmed reproducible against the real C# Search
  class, including two cases that genuinely distinguish old (`start`) from new (correct index)
  behavior.
- **Evidence:** direct inspection of the loop body; reproduced independently in a standalone
  Python re-implementation of the exact algorithm during the P3.3 port (a 5-element descending
  array bisected for a midrange value returns `start` regardless of where the value actually
  falls, while `Search.Sequential` on the same inputs returns the correct index).
- **Port handling (historical, pre-v2.1.4):** mirrored faithfully (verbatim, not "fixed") —
  `search.hpp`'s `bisection()` kept the same `&&`-against-`SortOrder::Ascending` condition;
  documented at length in the file header, including a warning that it was dead code for every
  current caller (Histogram and SNIS both only ever call with the default `Ascending` order) but
  a live bug if a future caller passed `Descending`.
- **Originally suggested C# fix (superseded by the actual v2.1.4 fix above):** change the
  condition to `(x >= values[xm]) == (order == SortOrder.Ascending)`, matching
  `Interpolater.BisectionSearch`'s already-correct phrasing of the same test. Upstream instead
  split the loop into two branches (see Status above) — a different but equally correct fix.

## CONSISTENCY — MCMCSampler.MAP.Fitness is on a different scale than every other chain-state fitness after a successful MAP initialization (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Sampling/MCMC/Base/MCMCSampler.cs`, `InitializeChains()`'s `MAP` branch
  (`MAP = DE.BestParameterSet.Clone();`) versus `Sample()`'s output-phase MAP tracking
  (`if (_chainStates[j].Fitness > MAP.Fitness) MAP = _chainStates[j].Clone();`).
- **What:** `DifferentialEvolution.Maximize()` sets `_functionScale = -1` and every fitness it
  records (including `BestParameterSet.Fitness`) is `-1 * LogLikelihoodFunction(x)` -- the
  *scaled* (negated) objective, not the sampler's own unscaled log-likelihood convention. When
  `Initialize == MAP` succeeds, `MAP = DE.BestParameterSet.Clone();` copies that *scaled*
  fitness directly into `MCMCSampler.MAP.Fitness`. For any typical negative log-likelihood
  (the overwhelmingly common case) this makes `MAP.Fitness` a large *positive* number, while
  every `_chainStates[j].Fitness` the output phase compares it against is the sampler's normal
  *unscaled* (negative) log-likelihood. The comparison `_chainStates[j].Fitness > MAP.Fitness`
  is thereby nearly always false, so `MAP` is effectively frozen at the DE estimate for the
  rest of `Sample()` -- the output-phase MAP-tracking loop is live code but practically
  never fires after a successful MAP initialization.
- **Status:** RESOLVED. Numerics 2a0357a (v2.1.4) changed the `MAP` branch to `MAP = new
  ParameterSet((double[])DE.BestParameterSet.Values.Clone(), -DE.BestParameterSet.Fitness);` --
  negating `DE`'s scaled fitness back onto the sampler's own unscaled log-likelihood convention
  before storing it. Ported in the upstream-sync Task 10:
  `initialize_chains()`/`InitializeChains` in `mcmc_sampler.hpp` now constructs `map_` the same
  way (`ParameterSet(de.best_parameter_set().values, -de.best_parameter_set().fitness)`), so the
  output-phase `chain_states_[j].fitness > map_.fitness` comparison is now meaningful again (a
  later-sampled chain state CAN re-trigger and overtake the initial MAP estimate). The
  `normal_rstan` MCMC fixture case (`fixtures/sampling/mcmc/rwmh.json`) re-pins `map_fitness` from
  its old (buggy) `473.558...` (positive) to `-473.558...` (negative, matching every per-draw
  chain fitness in the same run), reproduced against the real C# library.
- **Evidence:** `tools/verify_oracles.py` confirms the re-pinned `map_fitness` value reproduces
  against the real C# library post-fix.
- **Port handling (historical, pre-v2.1.4):** mirrored faithfully -- `mcmc_sampler.hpp`'s
  `sample()` had the identical `chain_states_[j].fitness > map_.fitness` comparison, and
  `initialize_chains()`'s MAP branch copied `de.best_parameter_set()` (also on DE's
  scaled-fitness convention) into `map_` unmodified; the `normal_rstan` fixture case asserted
  `map_fitness` at its (buggy, positive) value specifically to lock this behavior in, not to
  celebrate it.
- **Originally suggested C# fix (this is exactly what v2.1.4 did):** re-scale
  `DE.BestParameterSet.Fitness` back to the unscaled log-likelihood convention when copying it
  into `MAP`.

## COSMETIC — MCMCSampler.InitializeChains computes an unused midpoint vector in its MAP branch (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Sampling/MCMC/Base/MCMCSampler.cs`, `InitializeChains()`'s `MAP` branch:
  `var inititals = lowerBounds.Add(upperBounds).Divide(2d);` (note the typo: `inititals`, not
  `initials`).
- **What:** this local variable is computed (an elementwise midpoint of the prior bounds) but
  never referenced again anywhere in the method -- confirmed by inspection of the full method
  body. `DifferentialEvolution`'s own population initialization (inside `DE.Maximize()`) draws
  from its own `LatinHypercube`-seeded population, not from this vector. Dead code with no
  observable effect (the `Vector.Add`/`Divide` extension calls have no side effects and cannot
  throw for the fixed-length arrays involved here).
- **Port handling:** omitted -- `mcmc_sampler.hpp`'s `initialize_chains()` has a NOTE comment at
  the equivalent location explaining the omission (this port has no `Vector::divide`, since no
  other ported call site needs one; adding it solely to reproduce dead code was judged not
  worthwhile).
- **Status:** RESOLVED. The `inititals` line is gone at `2a0357a` (present at `a2c4dbf` line 387,
  absent from the whole file at the new pin); the only `initials` identifier left is the
  `ParameterSet[]` the method actually returns. No port change was needed, since the C++ never
  reproduced the dead line.
- **Originally suggested C# fix (this is exactly what v2.1.4 did):** delete the unused
  `inititals` line.

## CONSISTENCY — Gibbs's conjugate Normal-posterior-mean formula has a `mu0 / 2` term instead of the textbook `mu0 / sigma0^2` (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Sampling/MCMC/Test_Gibbs.cs`, `Test_Gibbs_NormalDist_RStan`'s local
  `proposal` closure: `double mun = (n * mu + mu0 / 2) / (n + 1 / (sigma0 * sigma0));` (the test's
  own inline proposal function -- there is no shared library implementation of this conjugate
  update; `Gibbs.cs` itself only calls whatever `Proposal` delegate the caller supplies).
- **What:** the standard closed-form posterior mean for a Normal likelihood with known variance
  `sigma^2` and a Normal(`mu0`, `sigma0^2`) conjugate prior on the mean is `mu_n = (n * xbar /
  sigma^2 + mu0 / sigma0^2) / (n / sigma^2 + 1 / sigma0^2)`. The test's formula instead computes
  `mun = (n * mu + mu0 / 2) / (n + 1 / sigma0^2)` -- it (a) omits the `/ sigma^2` scaling on the
  `n * xbar` numerator term and the `n` denominator term entirely (the companion `sigma2` line
  just above it DOES correctly compute the analogous posterior-variance formula, `sigma2 =
  x[1]^2 / (n + x[1]^2 / sigma0^2)`, so the omission is specific to the mean formula, not a
  wholesale simplification), and (b) uses `mu0 / 2` where the textbook formula has `mu0 /
  sigma0^2`. Because the test's own data uses `mu0 = 0`, term (b) vanishes identically regardless
  of which coefficient multiplies it, and because `sigma0 = 5e5` is enormous, `1 / sigma0^2 ~
  4e-12` is negligible next to `n = 48` in the denominator either way -- so the test's rstan
  comparison (which only checks the RESULTING posterior summary statistics to 5% tolerance, not
  the formula's algebraic form) cannot distinguish this transcription from the textbook one; both
  degenerate to `mun ~ mu` (the sample mean) in this near-noninformative-prior limit. This is
  therefore unverified/unverifiable from the test alone whether it's a genuine library bug or an
  intentional simplification for this specific (`mu0 = 0`) worked example -- flagged as
  CONSISTENCY rather than BUG for that reason.
- **Status:** RESOLVED. Numerics 2a0357a (v2.1.4) reworked `Test_Gibbs_NormalDist_RStan`'s
  conjugate math into two extracted, independently-tested helpers -- `ConditionalMeanParameters`
  (the textbook `posteriorVariance = 1 / (n / likelihoodVariance + 1 / priorVariance);
  posteriorMean = posteriorVariance * (n * sampleMean / likelihoodVariance + priorMean /
  priorVariance);`, i.e. the correct `mu0 / sigma0^2` term) and `ConditionalVarianceParameters`
  (algebraically unchanged from the old inline formula) -- plus a new
  `Test_ConditionalParameters_InformativePrior` unit test that exercises both helpers directly
  against a nonzero-`mu0` case, closing the "unverified/unverifiable" gap above. The rework also
  splits the single `muPrior`/`sigmaPrior` pair into a `muInitializationPrior`/
  `sigmaInitializationPrior` pair (seeds sampler feasibility bounds only) and a separate
  `conditionalMean`/`conditionalVariance` pair (default-constructed, mutated by the proposal
  closure only, no longer aliased with the initialization priors). Ported in the upstream-sync
  Task 10: `model_registry.hpp`'s `"normal_conjugate_gibbs"` proposal closure now
  computes `posterior_variance`/`posterior_mean` with the corrected formula (and the matching
  `mu_initialization_prior`/`sigma_initialization_prior` vs. `conditional_mean`/
  `conditional_variance` split), and the `gibbs.json` fixture's curated `chain_value` digests
  (draws 0-4, 99, plus `map_value`/`map_fitness`) are re-pinned and reproduced against the real
  C# library at `rel: 1e-12`.
- **Evidence:** `tools/verify_oracles.py` confirms the re-pinned `gibbs.json` digests reproduce
  against the real C# library post-fix.
- **Port handling (historical, pre-v2.1.4):** transcribed verbatim into `model_registry.hpp`'s
  `"normal_conjugate_gibbs"` proposal closure (`double mun = (n * mu + mu0 / 2.0) / (n + 1.0 /
  (sigma0 * sigma0));`) -- this was the oracle-governing rule at the time (C# source, including
  this specific test's inline formula, governs over what a textbook derivation "should" say), and
  the pre-fix `gibbs.json` fixture's curated `chain_value` digests reproduced this exact formula
  bit-for-bit against the real C# library.
- **Originally suggested action (this is exactly what v2.1.4 did):** re-derive/re-verify the
  formula against the textbook conjugate-Normal update and add regression coverage for a
  nonzero-`mu0` case.

## CONSISTENCY — NUTS's step-size heuristic bypasses a caller-supplied custom `GradientFunction` (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Sampling/MCMC/NUTS.cs`, `LeapfrogInPlace` (called only by
  `FindReasonableEpsilon`/`TrySingleStepLogAcceptance`, i.e. the Hoffman & Gelman 2014 Algorithm 4
  step-size-search heuristic run once at chain initialization and again after every mass-matrix
  adaptation-window update).
- **What:** every ACTUAL trajectory step in `BuildTree` goes through `Leapfrog`, which correctly
  calls `GradientFunction(...)` -- the (possibly caller-supplied) gradient delegate stored on the
  instance. `LeapfrogInPlace`, used only by the step-size-search heuristic, instead calls
  `NumericalDerivative.Gradient(...)` DIRECTLY, hardcoding a finite-difference gradient regardless
  of what `gradientFunction` the constructor was given. A caller who supplies an exact analytic
  `gradientFunction` (to avoid finite-difference cost/noise entirely) still gets a
  finite-difference-based initial step size and every post-adaptation-window re-tuned step size --
  only the trajectory itself uses their analytic gradient. This does not affect correctness of the
  sampled trajectory (the step size is just a tuning heuristic, not part of the target
  distribution), but it is a surprising, easy-to-miss asymmetry between two call sites that both
  claim to leapfrog-integrate "the" gradient.
- **Status:** RESOLVED. Numerics 2a0357a (v2.1.4) changed both `LeapfrogInPlace` half-step
  momentum updates from `NumericalDerivative.Gradient((y) => SafeLogLikelihood(y), theta,
  _lowerBounds, _upperBounds)` to `GradientFunction(theta).Array`, so the step-size heuristic now
  honors whatever `GradientFunction` the caller supplied, matching `Leapfrog`/`BuildTree`. Because
  the DEFAULT `GradientFunction` (no custom gradient supplied at construction) performs EXACTLY
  the same bound-aware finite-difference computation the old hardcoded call did, every seeded NUTS
  fixture (all of which use the default gradient) reproduces bit-for-bit unchanged by this fix.
  Ported in the upstream-sync Task 10: both `leapfrog_in_place()` half-step momentum updates in
  `nuts.hpp` now call `gradient_function_(theta).to_array()` instead of `diff::gradient(...)`
  directly; the existing seeded `nuts.json`/`hmc.json` fixtures pass unchanged post-port,
  confirming stream stability.
- **Evidence:** direct code reading; `ctest`/`verify_oracles.py` confirm every seeded NUTS/HMC
  fixture reproduces bit-for-bit unchanged post-fix.
- **Port handling (historical, pre-v2.1.4):** mirrored faithfully -- both C++ call sites
  reproduced the C# asymmetry exactly (`leapfrog_in_place()` called `diff::gradient(...)`
  directly, `leapfrog()` called `gradient_function_(...)`).
- **Originally suggested C# fix (this is exactly what v2.1.4 did):** route `LeapfrogInPlace`
  through `GradientFunction` too, so a custom gradient is honored everywhere the class claims to
  use "the" gradient function.

## BUG — CS0104 ambiguous `YeoJohnsonLink` blocks the entire `RMC.BestFit` assembly from compiling (RESOLVED in RMC.BestFit v2.0.0 / c2e6192)

- **Where:** `Analyses/Univariate/Bulletin17CAnalysis.cs` (~lines 2132, 2144).
- **What:** both `RMC.BestFit.Models.LinkFunctions.YeoJohnsonLink` and `Numerics.Functions.
  YeoJohnsonLink` are `using`-imported in this file; two unqualified `new YeoJohnsonLink(...)`
  constructor calls are therefore ambiguous (CS0104), which fails compilation of the entire
  `RMC.BestFit` assembly, not just this file.
- **Evidence:** `tools/oracle_emitter` (Task T12) had to work around this to compile any real C#
  estimator code at all.
- **Port handling:** the oracle emitter subset-compiles only `Estimation/**` + `Models/**`
  (excluding `Analyses/**` -- the two GMM/Bulletin17C files -- and GMM) against the clean
  Numerics build, so the ambiguous file is never compiled. This is a build workaround, not a port
  of the file; `Bulletin17CAnalysis`/GMM remain unported (severed, tracked separately).
- **Suggested C# fix:** fully-qualify one of the two `new YeoJohnsonLink(...)` calls (e.g. `new
  Numerics.Functions.YeoJohnsonLink(...)` or `new RMC.BestFit.Models.LinkFunctions.
  YeoJohnsonLink(...)`), or remove one of the two conflicting `using` directives from the file.
- **A11 update (Analyses unlock):** the emitter now DOES compile the minimal Analyses closure
  (`Analyses/{Univariate,Support,DistributionFitting}/**`) so the real C# UnivariateAnalysis /
  FittingAnalysis / Bulletin17CAnalysis drive the tightened `fixtures/analyses/*.json` oracles. To
  clear this CS0104 without touching `upstream/`, the emitter compiles a LOCAL patched copy,
  `tools/oracle_emitter/patched/Bulletin17CAnalysis.cs` -- byte-for-byte identical to the upstream
  file except the two ACTIVE `new YeoJohnsonLink(` sites (upstream lines 2132, 2144) are qualified
  to `new RMC.BestFit.Models.LinkFunctions.YeoJohnsonLink(`; the commented-out scale-link site at
  ~2137 is left as-is. The surrounding B17C link-builder context (`LogLink` scale, an
  `ILinkFunction[]` over the model's `LinkFunctions` namespace) confirms the C# author intended the
  `RMC.BestFit` type. The csproj `<Compile Remove>`s the upstream original for that one file so it
  is not compiled twice, and also `<Compile Remove>`s `Analyses/Support/BatchAnalysisRunner.cs`
  (references `CoincidentFrequencyAnalysis`, a Bivariate orchestrator outside the minimal closure --
  CS0246; not on any dumped-oracle path). In the C++ port there is no ambiguity because the
  LinkedMVN / pivot-bootstrap path that constructs `YeoJohnsonLink` is not ported (deferred to a
  later phase), so the port never sees the two conflicting namespaces at one call site.
- **Status:** RESOLVED. BestFit v2.0.0 deleted its duplicate
  `src/RMC.BestFit/Models/LinkFunctions/YeoJohnsonLink.cs` outright (no file of that name exists
  anywhere in the repo at `c2e6192`) and routes `BestFitLinkFunctionFactory`'s YeoJohnson case to
  the Numerics link, which removes the ambiguity at the source. The upstream-sync Task 0 deleted
  the emitter's local patched copy and the two `<Compile Remove>` / `<Compile Include>` lines, so
  the emitter now compiles the real upstream `Bulletin17CAnalysis.cs`; Task 17 deleted the C++
  `models/link_functions/yeo_johnson_link.hpp` and re-pointed the factory, after confirming the
  two `DLink` implementations agree.

## BUG (latent, untested) — UnivariateDistribution's Jeffreys-scale prior indexes `GetParameters[1]`, which throws for single-parameter families (RESOLVED in RMC.BestFit v2.0.0 / c2e6192)

- **Where:** `Numerics/Distributions/Univariate/Base/UnivariateDistribution.cs`,
  `Prior_LogLikelihood` (~1822-1843), under `UseJeffreysRuleForScale`.
- **What:** the scale-parameter lookup is `GetParameters[1]` for every family except Gamma/Weibull
  (which use index 0). For a genuine one-parameter family -- Poisson, Bernoulli, Geometric,
  Deterministic -- there is no `GetParameters[1]`; indexing it would throw
  `IndexOutOfRangeException`. This path is only reached if a MAP or Bayesian estimation is
  actually run against a one-parameter model with the (default-true) `UseJeffreysRuleForScale`
  flag set -- untested upstream (no `Test_UnivariateDistribution.cs` case constructs MAP/Bayesian
  against a 1-parameter family) and flood-frequency-irrelevant in practice (GEV/LP3/etc. all have
  two or more parameters).
- **Evidence:** static inspection during Tasks T12/T13 while porting the Jeffreys 1/scale prior
  (`UnivariateDistributionModel::prior_log_likelihood`, `core/include/corehydro/models/
  univariate_distribution_model.hpp`); not independently reproduced against the real C# library
  (no fixture exercises a 1-parameter family under MAP/Bayesian).
- **Status:** RESOLVED, and the divergence is retired. BestFit v2.0.0 replaced the raw index with
  bounds-checked `TryGetJeffreysScaleParameter` overloads on `UnivariateDistributionModelBase`
  (scale index 0 for Gamma/Weibull, 1 otherwise), so both the prior-likelihood and the
  validation call sites now read `if (UseJeffreysRuleForScale && TryGetJeffreysScaleParameter(
  model, out ...))` and single-parameter components are skipped instead of throwing. The same
  pattern was applied to MixtureModel and CompetingRisksModel, plus a `-Inf` short-circuit.
  Ported in the upstream-sync Task 14; the C++ now carries upstream's helper rather than its own
  inline guard.
- **Port handling (historical):** intentional divergence -- the C++ port's
  `scale_parameter_index()` returned 1 for these families same as C#, but the caller guarded
  `scale_index < p.size()` and silently skipped the Jeffreys term.
- **Originally suggested C# fix (this is what v2.0.0 did):** guard the index and skip the Jeffreys
  scale term for one-parameter families.

## BUG — MixtureModel.Clone() strips the cloned Mixture's zero-inflation while the cloned model still reports IsZeroInflated (RESOLVED in RMC.BestFit v2.0.0 / c2e6192)

- **Where:** `RMC.BestFit/Models/UnivariateDistribution/MixtureModel.cs`, `Clone()` (~line 1276),
  interacting with the `Mixture` property setter (~line 242), the `IsZeroInflated` property
  setter (~line 285), and the `(DataFrame, Mixture)` constructor (~line 53).
- **What:** `Clone()` builds `new MixtureModel(DataFrame, Mixture!) { _isZeroInflated =
  IsZeroInflated, ... }`. The constructor runs `Mixture = (Mixture)distribution.Clone();` through
  the `Mixture` property setter. Numerics' `Mixture.Clone()` itself correctly copies
  `IsZeroInflated`/`ZeroWeight` (Mixture.cs ~line 1019), but at that moment the fresh model's
  `_isZeroInflated` field still holds its default `false`, so the setter immediately overwrites
  the cloned distribution with `IsZeroInflated = false; ZeroWeight = 0.0;`. The object
  initializer then writes `_isZeroInflated = IsZeroInflated` DIRECTLY to the private field --
  bypassing the `IsZeroInflated` property setter, the only code that would re-sync the
  distribution. End state when cloning a zero-inflated model: the cloned MODEL reports
  `IsZeroInflated == true` while its underlying `Mixture` has `IsZeroInflated == false,
  ZeroWeight == 0` -- the clone's likelihood/PDF/CDF surface silently loses the zero-inflated
  mass while claiming to have it.
- **Evidence:** static inspection of the three members during Task M10 (the setter/field-write
  ordering is unambiguous from the source); no upstream `MixtureModelTests` method clones a
  zero-inflated model and asserts the distribution's state, so no C# test observes it.
- **Status:** RESOLVED, and the divergence is retired. BestFit v2.0.0's `MixtureModel.Clone()`
  now writes the zero-inflation back onto the cloned distribution after the object initializer
  (`result.Mixture!.IsZeroInflated = result._isZeroInflated;` followed by the matching
  `ZeroWeight` assignment), which is behaviorally what the C++ divergence already did. Ported in
  the upstream-sync Task 14, so the C++ re-sync is now a faithful mirror rather than a divergence.
- **Port handling (historical):** intentional divergence -- `mixture_model.hpp`'s `clone()`
  re-synced the cloned mixture's zero-inflation state from the original after the field writes.
- **Originally suggested C# fix (this is what v2.0.0 did):** re-apply the zero-inflation to the
  cloned `Mixture` after the initializer.

## ROBUSTNESS — DataFrame.ProcessThresholdSeries is destructive and not idempotent when explicit points exactly cover a threshold window (RESOLVED in BestFit v2.0.0 / c2e6192)

- **Where:** `RMC.BestFit/Models/DataFrame/DataFrame.cs`, `ProcessThresholdSeries()` (~line 618).
- **What:** the method reads the STORED `thresholdData.NumberAbove`, computes `nBelow = Duration
  - nAbove - (explicit interval/uncertain/exact points inside the window)`, then writes both
  counts back: `NumberAbove = nBelow == 0 ? 0 : nAbove; NumberBelow = Math.Max(0, nBelow);`.
  Because the recomputation consumes its own previous output, the zeroing branch is destructive:
  when the explicit points exactly account for `Duration - NumberAbove` (first run: `nBelow ==
  0`, so `NumberAbove` is zeroed and `NumberBelow` set to 0), a SECOND run starts from `nAbove =
  0` and computes `nBelow = Duration - overlaps` -- flipping `NumberBelow` from 0 to the original
  `NumberAbove`, i.e. years the first pass classified as above-threshold are re-counted as
  censored-below years. Upstream this method re-runs constantly: every series
  `CollectionChanged`/item `PropertyChanged` event triggers it, and `CalculatePlottingPositions()`
  calls it unconditionally as its first step (~lines 1142-1144) -- so in the exact-coverage edge
  case any later mutation or a repeated plotting-positions call silently corrupts the threshold
  likelihood counts.
- **Status:** RESOLVED. BestFit c2e6192 (v2.0.0) split `ThresholdData.NumberAbove` into a
  user-supplied `_sourceNumberAbove` (updated only by the public `NumberAbove` setter) and the
  effective `_numberAbove`/`_numberBelow` (updated only by the new `internal SetProcessedCounts`).
  `ProcessThresholdSeries` now reads `SourceNumberAbove` -- the STABLE original input -- on every
  pass instead of the possibly-already-reduced effective value, so repeated calls (or a call after
  further series mutation) always reproduce the correct effective state; the destructive
  one-way-ratchet described above cannot happen anymore. `Validate()` and `Clone()` were updated to
  key off `SourceNumberAbove` too (Clone: `NumberAbove = SourceNumberAbove` then a
  `SetProcessedCounts` replay of the effective state). Ported in the upstream-sync Task 12:
  `threshold_data.hpp` gained the matching `source_number_above()`/`set_processed_counts()` split;
  `data_frame.hpp`'s `process_threshold_series()` now reads `source_number_above()` and writes
  through `set_processed_counts()`. See `core/tests/test_data_types.cpp`'s
  `test_threshold_processed_counts_clone_preserves_source_and_effective`/
  `test_threshold_validate_uses_source_number_above` and `core/tests/test_data_frame.cpp`'s
  `test_data_frame_process_threshold_series_is_idempotent` (calls `process_threshold_series()`
  twice, then a third time after removing the overlapping data, and asserts the effective counts
  are exactly reproduced/restored each time) -- new C++-only regression coverage, since
  `ProcessThresholdSeries` has no existing C# unit test for this sequence and no ported fixture
  exercises it either (the same "not tested by the current corpus" gap this finding originally
  noted).
- **Evidence:** static inspection of the read-modify-write during Task M4 (report concern #1);
  no upstream test hits the exact-coverage-then-rerun sequence, and no ported fixture exercises
  the edge either. Confirmed the fix's idempotency directly via the new C++-only ctests above and
  indirectly via the full oracle gate reaching 0 failures for the first time this sync (Task 12).
- **Port handling (historical, pre-v2.0.0):** mirrored faithfully -- `data_frame.hpp`'s
  `process_threshold_series()` was the same read-modify-write, and `calculate_plotting_positions()`
  called it first exactly like the C#. The C++ replaced the INPC auto-trigger with the documented
  explicit "call once after mutations" cadence (see the file-header invalidation strategy), which
  matched the C# once-per-mutation event cadence.
- **Originally suggested C# fix (this is essentially what v2.0.0 did):** make the pass idempotent
  by recomputing from immutable inputs -- retain the originally supplied `NumberAbove` and derive
  both published counts from it on every pass; add a regression test that processes a fully
  covered threshold window twice and asserts stable counts.

## BUG — GammaDistribution.PartialKp's near-zero-skew branch returns the frequency factor, not its derivative (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Distributions/Univariate/GammaDistribution.cs`, `PartialKp(skewness,
  probability)` @ a2c4dbf (~line 698).
- **What:** `PartialKp` is documented as "the partial derivative of the frequency factor Kp with
  respect to skew," and every other branch returns exactly that (the `|skew| <= 2` branch returns
  the term-by-term derivative of the Cornish-Fisher polynomial; the `|skew| > 2` branch takes a
  finite-difference `NumericalDerivative.Derivative` of `FrequencyFactorKp`). The near-zero guard
  `if (absC < 0.0001d) return Normal.StandardZ(probability);` instead returns the frequency factor
  Kp's OWN value at zero skew (the standard normal quantile), not its derivative. This looks copied
  verbatim from `FrequencyFactorKp`'s legitimate near-zero branch (where returning `StandardZ` IS
  correct, because Kp at zero skew is the normal quantile) without adjusting for the fact that
  `PartialKp` must return a derivative. The correct small-skew limit is the first non-vanishing
  derivative term, `(U^2 - 1) / 6` with `U = StandardZ(probability)` -- so there is a discontinuity
  as `|skew|` crosses `1e-4` (jumping from `~(U^2-1)/6` to `StandardZ(p)`).
- **Evidence:** static inspection of the method during the B4 moment-machinery port; the two closest
  fixture/ctest cases keep `|skew|` well above `1e-4`, so no oracle exercises the branch (the B4
  `partial_kp` vs finite-difference-of-`FrequencyFactorKp` check runs at skew 0.2, on the CF branch).
- **Status:** RESOLVED. Numerics v2.1.4's `PartialKp` near-zero branch now reads
  `double z = Normal.StandardZ(probability); return (z * z - 1.0d) / 6.0d;` under the comment
  "Use the Cornish-Fisher derivative limit at zero skew", which removes the discontinuity.
  Ported in the upstream-sync Task 5, with a `partial_kp` dispatch added across all four runners
  so the branch is oracle-covered.
- **Port handling (historical):** mirrored faithfully -- `partial_kp` returned
  `Normal::standard_z(probability)` in the `abs_c < 1e-4` branch, identical to the old C#.
- **Originally suggested C# fix (this is exactly what v2.1.4 did):** return `(U*U - 1d) / 6d` in
  the near-zero branch.

## COSMETIC — BrentSearch.Bracket declares an expansion factor `k` it never applies (RESOLVED in Numerics v2.1.4 / 2a0357a)

- **Where:** `Numerics/Mathematics/Optimization/Local/BrentSearch.cs`, `Bracket(double s = 1E-2,
  double k = 2d)` @ a2c4dbf (~line 162).
- **What:** the second parameter `k` (default `2.0`) is never referenced in the method body. The
  bracketing loop advances by a CONSTANT step (`c = b + s;` with `s` fixed), so the interval grows
  linearly, not geometrically. A reader (or caller) supplying `k` expecting a golden-section-style
  geometric expansion (the usual `s *= k` growth in a downhill bracketing search) gets no effect --
  the parameter is dead.
- **Evidence:** direct source reading during the B6 Powell/MLSL optimizer port (Powell's line
  minimization is the only caller, and it always uses the defaults).
- **Status:** RESOLVED. Numerics v2.1.4's `Bracket` applies `s *= k;` at the end of each expansion
  iteration, and the method also gained input validation (finite nonzero `s`, finite `k > 1`),
  non-finite objective and coordinate guards that set `OptimizationStatus.Failure`, and a bounded
  iteration count. Ported in the upstream-sync Task 11; the `(void)k` cast is gone.
- **Port handling (historical):** mirrored faithfully -- `bracket(double s = 1e-2, double k = 2.0)`
  cast `(void)k;` with a comment noting the parameter was declared-but-unused upstream.
- **Originally suggested C# fix (this is exactly what v2.1.4 did):** apply `k` inside the loop for
  geometric expansion.

## CONSISTENCY — GMM's iterative loop overshoots GMMIterations by one on exhaustion, and ConvergedWithinTolerance is off-by-one at the boundary (RESOLVED in BestFit v2.0.0 / 5e1877f)

- **Where:** `RMC.BestFit/Estimation/GeneralizedMethodOfMoments.cs`, `EstimateIterative` @ fc28c0c
  (~line 2253, `for (GMMIterations = 2; GMMIterations <= MaxGMMIterations; GMMIterations++)`) and the
  `ConvergedWithinTolerance` property (~line 502).
- **What:** two related off-by-ones at the loop boundary.
  1. On natural exhaustion (never converging), the `for` loop's final post-increment leaves
     `GMMIterations == MaxGMMIterations + 1` (e.g. `101` for the default 100-iteration cap), so the
     publicly reported iteration count overshoots the actual number of iterations run by one.
  2. `ConvergedWithinTolerance => IsEstimated && GMMIterations < MaxGMMIterations` uses a strict `<`.
     A fit that converges on exactly the last permitted iteration (`GMMIterations ==
     MaxGMMIterations`) therefore reports `ConvergedWithinTolerance == false` even though it did
     converge within the budget.
- **Status:** RESOLVED. BestFit v2.0.0 (5e1877f..b43943c, Task T13) fixed both: `EstimateIterative`
  now clamps `GMMIterations` back to `MaxGMMIterations` on exhaustion (`if (GMMIterations >
  MaxGMMIterations) GMMIterations = MaxGMMIterations;`) instead of leaving the for-loop's final
  overshoot, and `ConvergedWithinTolerance` now reads a tracked `_convergedWithinTolerance` flag
  set ONLY on the loop's own tolerance-convergence branch (true even on the LAST permitted
  iteration, fixing the strict-`<` boundary) rather than deriving from the iteration count at all;
  the flag stays false for `OneStep`/`TwoStep` (no comparison pass) and for exhaustion. Ported in
  the upstream-sync Task 13: `generalized_method_of_moments.hpp`'s `estimate_iterative` mirrors the
  clamp verbatim and `converged_within_tolerance_` mirrors the tracked flag, retiring the
  preserve-the-bug note below. New coverage: `fixtures/estimation/gmm_bulletin17c_smoke.json` gained
  `gmm_iterations`/`converged_within_tolerance`/`optimizer_fallback_count` assertions on the
  existing case plus two new cases (`lp3_exact_one_step_bfgs`, OneStep's no-comparison-pass path;
  `lp3_exact_iterative_max_gmm_iterations_1`, an Iterative run capped before the loop's first
  comparison pass), all reproduced against the real C# library. The exhaustion-clamp path itself
  (an Iterative run that runs the loop repeatedly and never converges) stays untested by any
  fixture -- no B17C data drives that many passes without converging -- but is covered by
  `core/tests/test_gmm.cpp` PART 3's `test_iteration_exhaustion_clamps_count_and_reports_not_converged`
  via a `max_gmm_iterations = 1` toy problem (the loop body never runs at all, so this exercises the
  "no comparison pass" side of the fix rather than a many-iteration exhaustion; both sides clamp to
  the same `GMMIterations == MaxGMMIterations` outcome by construction).
- **Evidence:** static inspection during the B8 GMM port; not reachable through the ported B17C
  fixtures pre-T13 (a just-identified B17C GMM converges in one or two iterations, far below the
  cap), so no oracle exercised the exhaustion boundary before this fix landed.
- **Port handling (historical, pre-T13):** mirrored faithfully -- `generalized_method_of_moments.hpp`'s
  `estimate_iterative` preserved the `gmm_iterations_ == max_gmm_iterations_ + 1` exhaustion value
  and the same strict-`<` `converged_within_tolerance()` boundary, documented at the call site.
  Retired in Task 13 -- the fixed loop no longer overshoots or under-reports on this port's
  fixture-exercised inputs.
- **Originally suggested C# fix (this is exactly what v2.0.0 did):** report the true count on
  exhaustion (e.g. clamp `GMMIterations` to `MaxGMMIterations`, or count iterations actually
  executed) and relax `ConvergedWithinTolerance` to `GMMIterations <= MaxGMMIterations` so a
  last-iteration convergence is reported honestly; add a regression test that exhausts the
  iteration budget and asserts both the reported count and the flag.

## CONSISTENCY — BivariateDistribution model-level PseudoLikelihood MLE returns `Estimate()==false` because plotting positions are never calculated on the shared build path (RESOLVED in RMC.BestFit v2.0.0 / c2e6192)

- **Where:** `RMC.BestFit/Models/BivariateDistribution.cs`, `SetSampleData` /
  `DataLogLikelihood` (the PseudoLikelihood branch) @ fc28c0c, reached via
  `RMC.BestFit/Estimation/MaximumLikelihood.cs`, `Estimate()`.
- **What:** under `CopulaEstimationMethod.PseudoLikelihood`, the copula log-density is evaluated at
  the marginal **plotting positions** the copula's own bounds require to sit strictly inside
  `(0, 1)`. Those positions come from each marginal `ExactData.PlottingPosition` /
  `PlottingPositionComplement`, which stay at their construction default (position `0` -> complement
  `1.0`, i.e. NOT strictly interior to `(0, 1)`) until `DataFrame.CalculatePlottingPositions()` is
  run. The model-level MLE path built by the shared spec-builder (and by the oracle emitter) never
  triggers `CalculatePlottingPositions()`, so the copula parameter bounds are degenerate and
  `MaximumLikelihood.Estimate()` returns `false` (the fit is rejected) rather than a valid theta.
  The Normal/IFM and StudentT/IFM cases do NOT depend on plotting positions and fit cleanly.
- **Evidence:** reproduced against the real C# via the P4 oracle emitter -- a PseudoLikelihood
  bivariate construction returns `Estimate()==false`, so no valid oracle can be dumped for it (the
  PseudoLikelihood case was scoped out of P4 for exactly this reason). The Normal/IFM and
  StudentT/IFM cases dump valid fits and ARE oracle-verified (`fixtures/estimation/
  bivariate_smoke.json`).
- **Port handling:** the C++ `bivariate_distribution.hpp` PseudoLikelihood estimate path returns a
  degenerate ~0.5 theta WITHOUT gating on the same strict-interior validation (its `validate()`
  guard exists but the estimate path does not reject on it the way the C# lifecycle does), so the
  two languages diverge on this one method+config. No fixture exercises it; the divergence is
  documented at the call site and in the P4 report.
- **Status:** RESOLVED, and the divergence is retired. BestFit v2.0.0's PseudoLikelihood path
  validates the pseudo observations on the open interval (0,1) and auto-runs
  `dataFrameX.CalculatePlottingPositions()` / `dataFrameY.CalculatePlottingPositions()` when they
  are missing, caching the result against each marginal's `PlottingPositionVersion`. Ported in the
  upstream-sync Task 15 (`GetEligibleExactData` / `AddPairedSampleData(AndValidate)` plus a
  per-marginal validated cache keyed on `plotting_position_version()`), and a real
  PseudoLikelihood oracle case was added to `fixtures/estimation/bivariate_smoke.json`. Task 15
  also fixed a genuine undefined-behavior risk it surfaced (`SetSampleData` dereferencing a
  possibly-empty `DataFrame` optional) and recorded one remaining gap: a bare
  `ExactData.PlottingPosition` mutation bumps the C# cache version but not this port's, because
  the port has no XML/INPC layer to raise it.
- **Originally suggested C# fix (this is what v2.0.0 did):** have the shared build path call
  `CalculatePlottingPositions()` before a PseudoLikelihood fit.

## CONSISTENCY — TimeSeries DateTime index vs. the port's integer index is fit-invariant (models never do calendar arithmetic) (RESOLVED port-side in P6 / v0.13.0)

- **Where:** `Numerics/Data/TimeSeries/TimeSeries.cs` (the `DateTime`-keyed index) vs. the thin
  C++ adapter `core/include/corehydro/numerics/data/time_series/time_series.hpp` (a `long` day-count
  index) @ a2c4dbf.
- **What:** the C# `TimeSeries` is keyed by `DateTime`; the ported adapter uses an integer index.
  Every TimeSeries/RatingCurve model consumer touches the index only as a sequence position or an
  inner-join key -- never as calendar arithmetic -- so the two representations are fit-invariant.
- **Evidence:** the P4 oracle emitter builds every series in a case from one fixed epoch
  (`2000-01-01`) with the same interval, and every AR/MA/ARIMA/ARIMAX/RatingCurve fixture
  reproduces 0-failed; relative alignment (rating-curve stage<->discharge, ARIMAX covariate lags)
  is preserved exactly by the integer adapter.
- **Port handling:** the adapter deliberately drops calendar semantics; documented in
  `time_series.hpp` and the P4 report.
- **Suggested action:** none -- a one-line note that absolute `start_index` is not modeled and no
  reachable model path depends on it.
- **Status:** RESOLVED port-side. P6 (v0.13.0) replaced the thin integer-indexed adapter in place
  with the full `TimeSeries` port, whose ordinate index is a real `DateTime`
  (`numerics/data/time_series/support/date_time.hpp`, a corehydro addition reproducing the
  `System.DateTime` subset the container uses). The index swap was verified value-neutral on its
  own before any container method landed: the whole ctest suite, the fixture runner, testthat,
  pytest, and the dotnet oracle gate all reproduced unchanged (see `time_series.hpp`'s header).
  The fit-invariance claim this entry made was correct for as long as the adapter stood; the
  representational divergence it described no longer exists.

## CONSISTENCY (C++ port divergence, D6) — PriorInfluenceDiagnostics collapses the two Normal parameter priors because the ported C++ ModelParameter names are empty (RESOLVED port-side in Phase 10)

- **Where:** `RMC.BestFit/Diagnostics/PriorInfluenceDiagnostics.cs`,
  `ComputeFromPosterior` (the `Dictionary<string, List<double>>` keyed by `PriorComponent.Name`)
  @ fc28c0c; the divergence originates in the ported
  `core/include/corehydro/models/univariate_distribution/univariate_distribution_model.hpp` (~130,
  the standing Phase-4 decision to NOT port `Distribution.ParameterNames`, so `ModelParameter`
  `owner_name()`/`name()` stay empty) and surfaces through the faithful C++ port
  `core/include/corehydro/diagnostics/prior_influence_diagnostics.hpp`.
- **What:** `PriorInfluenceDiagnostics` collects prior-component log-likelihoods into a dictionary
  keyed by each component's NAME. For a Normal `UnivariateDistributionModel` the two parameter
  priors are labelled `"Parameter Prior: " + paramName`. In C# `paramName` resolves to the
  distinct `OwnerName`s `Mean` / `Std Dev` (set from `Distribution.ParameterNames`), so the two are
  kept as separate components; the C++ port leaves both names empty, so both become the single key
  `"Parameter Prior: "` and COLLAPSE into one component. Consequence on the D6 diagnostics oracle
  (`fixtures/analyses/diagnostics_smoke.json`, case `normal_bayesian_diagnostics_short`):
  `prior_influence_count` = 2 (C++) vs 3 (C#); `total_prior_log_likelihood` = -21.7357 (C++) vs
  -34.7465 (C#, which sums three component means instead of two); `prior_to_data_ratio` = 0.0967
  (C++) vs 0.1461 (C#). Every other diagnostics quantity (all LeverageDiagnostics + all
  InfluenceDiagnostics/PSIS + `total_data_log_likelihood` + `mean_prior_precision_share`)
  reproduces C#-vs-C++ exactly, confirming the seeded DEMCzs posterior itself is bit-identical
  (~1e-12) and the divergence is purely the name-keyed dedup, not a stream divergence.
- **Evidence:** the D6 oracle emitter compiles the REAL `PriorInfluenceDiagnostics` in place and
  dumps 3 / -34.74652951884822 / 0.14606421711186202 for the same seeded fit where the ported C++
  core (ctest/R/Python) produces 2 / -21.7357379171011 / 0.096657190986542.
- **Port handling:** the three affected assertions keep the C++ contract value (so the shipped
  ctest/R/Python harnesses stay green against the ported core) and carry `"oracle_skip": true`, so
  `tools/verify_oracles.py` SKIPS them (same bucket as the GEV std-err skips) rather than failing
  on a divergence it cannot reproduce. The divergence is documented, NOT absorbed into a widened
  tolerance. Fixing it in C++ would require populating `ModelParameter` names from
  `Distribution.ParameterNames` -- an oracle-locked Phase-4 core change, out of D6's emitter+fixture
  scope.
- **Suggested action (D7 / follow-up):** decide whether the C++ core should port
  `Distribution.ParameterNames` onto the distribution base so `ModelParameter` names are populated
  (removing the collapse and matching C# on all three quantities), or whether the divergence stays a
  documented intentional deviation. Either way the three `oracle_skip` assertions can be un-skipped
  and tightened once the C++ names match C#.
- **Status:** RESOLVED port-side. Phase 10 (X1) took the first branch of the suggested action:
  `Distribution.ParameterNames` was ported onto the univariate distribution base and every
  concrete distribution, and wired through the trend/`ModelParameter` owner-name path, so the two
  Normal parameter-prior components no longer collapse under the name-keyed dedup. The three
  affected assertions in `fixtures/analyses/diagnostics_smoke.json` were un-skipped and re-pinned
  to the C# oracle (`prior_influence_count` 3, `total_prior_log_likelihood` -34.74652951884832,
  `prior_to_data_ratio` 0.14606421711186263 at rel 1e-9), reproduced against the real
  `RMC.BestFit.PriorInfluenceDiagnostics` by the dotnet gate; the corpus skip count dropped from
  14 to 11 (the documented GEV standard-error set only). Verified 2026-08-28: no
  `"oracle_skip": true` assertion remains anywhere in `fixtures/`.

## SCOPE NOTE (D6, RESOLVED at D6 completion) — the seven per-family analysis oracles are now emitter-wired

- **Status:** RESOLVED. An earlier draft of this note recorded seven D5-authored LOOSE analysis
  smoke fixtures (`fixtures/analyses/{point_process,mixture,competing_risk,ar,ma,arima,arimax}_
  analysis_smoke.json`) hitting the emitter's `throw "unknown analysis target"` fall-through, so
  `tools/verify_oracles.py` reported `3972 reproduced, 7 failed, 14 skipped`. D6 completion wired all
  seven `BuildAndRunAnalysis` targets (mirroring the `UnivariateAnalysis` serial-drive shape) and
  added `Analyses/TimeSeries/**` to `OracleEmitter.csproj` for the four TimeSeries families (the
  three Univariate-family classes already compiled via the Phase-8 `Analyses/Univariate` glob). The
  corpus is now `4003 reproduced, 0 failed, 14 skipped`. The "7 failed" claim no longer stands; the
  residual C#-vs-C++ divergence on three of the seven is the FIDELITY (D6) chaotic-sensitivity
  finding in the open log (`docs/upstream-csharp-issues.md`) -- a chaotic short-chain artifact,
  not an unwired handler.

## BUG (C++ port only, no C# counterpart) — three classes computed their central moments with adaptive Gauss-Kronrod where C# uses the 1000-step trapezoidal overload (FIXED, ported)

- **Where:** `CentralMoments(1000)` is called at `Numerics/Distributions/Univariate/Mixture.cs` @
  2a0357a line 312, `CompetingRisks.cs` line 217, and `TruncatedDistribution.cs` lines 140, 171,
  185 and 199 (its four moment getters each fill `u` from the same call). The counterparts are
  `compute_moments()` in `core/include/corehydro/numerics/distributions/mixture.hpp`,
  `competing_risks.hpp` and `truncated_distribution.hpp`. Surfaced writing
  `fixtures/distributions/univariate/mixture.json`'s
  `moments_log_pdf_log_likelihood_and_seeded_draws` case, the first fixture to pin Mixture skewness
  or kurtosis at a tight tolerance; the review that followed found the other two call sites.
- **What:** C# passes the integer literal `1000`, which binds to the `int steps` overload on
  `UnivariateDistributionBase` — a 1000-bin `Stratify` midpoint/trapezoid sum over
  `[InverseCDF(1e-8), InverseCDF(1-1e-8)]`. All three C++ sites instead called adaptive
  Gauss-Kronrod at relative tolerance 1e-8, mirroring the *other* base overload,
  `CentralMoments(double tolerance)`. Mixture's own comment said so ("Mirrors C#
  CentralMoments(double tolerance = 1e-8) from the base class"), and TruncatedDistribution
  compounded it by integrating over `[min, max]` rather than the two 1e-8 quantiles. Both are
  legitimate quadratures of the same integrals and they agree to about six digits, so nothing
  downstream looked wrong — but they are not the same number.
- **Measured**, on the three-component Normal mixture `three_normal_pdf_cdf` uses
  (`0.3*N(10,2) + 0.2*N(20,1) + 0.5*N(30,5)`), C# first and the old Gauss-Kronrod port second:
  - mean `21.999999995011922` vs `21.999999428497716` (2.6e-8 relative)
  - sd `9.481575923790889` vs `9.4815600742053032` (1.7e-6 relative)
  - skewness `-0.00985460360386465` vs `-0.0098548559431184124` (2.5e-5 relative)
  - kurtosis `1.8641595464622873` vs `1.8641508578822412` (4.7e-6 relative)
- **Why no earlier fixture caught it:** the only Mixture moment oracles were `mean` (`22`, abs
  1e-4) and `sd` (`9.481561`, abs 1e-3) — both far too loose to separate the two quadratures. The
  skewness/kurtosis verbs had no oracle at all. CompetingRisks pinned all four moments at the exact
  C# 1000-step values but at `abs 1e-2`, and TruncatedDistribution pinned hand-rounded five-digit
  literals at `abs 1e-4`.
- **Status: FIXED and ported.** All three `compute_moments()` bodies now call
  `central_moments(1000)` — the already-ported trapezoidal overload on the C++ base class — and
  return the C# values to 1e-16 to 1e-11 relative. The four `agk::integrate` calls are gone from
  each file (with the now-unused `adaptive_gauss_kronrod.hpp` include). The fixtures were tightened
  in the same change: Mixture's new case pins all four moments at `rel 1e-10` (measured 9.7e-16 to
  6.1e-13), the thirteen CompetingRisks moment pins went from `abs 1e-2` to `rel 1e-9` (measured
  1.3e-16 to 4.1e-11, the loosest being the Weibull/Gamma skewness), and
  TruncatedDistribution's moments case was re-pinned from the rounded literals to the full-precision
  C# values at `abs`/`rel 1e-12` (measured 3.3e-16 to 2.0e-14). No `oracle_skip` was added and no
  tolerance was loosened anywhere.
- **Note for the pre-existing CentralMoments overload entry in the open log** (the CONSISTENCY
  entry in `docs/upstream-csharp-issues.md` naming
  `TruncatedDistribution.cs` and `Mixture.cs`): its "Port handling" line said the C++ used adaptive
  Gauss-Kronrod and "reproduces the C# values to fixture tolerance." That was true only at the old
  loose tolerances. It no longer applies — the port now calls the same overload C# does. The
  upstream-facing half of that entry (the argument that two overloads distinguished only by
  `int` vs `double` are a foot-gun) still stands.

## FIDELITY (C++ port only) — five `Mode` implementations approximated the BrentSearch maximization C# performs (FIXED, ported)

- **Where:** C# builds `new BrentSearch(PDF, InverseCDF(0.001), InverseCDF(0.999))`, calls
  `Maximize()` and returns `BestParameterSet.Values[0]` in five classes @ 2a0357a:
  `EmpiricalDistribution.cs` line 280, `KernelDensity.cs` line 320, `Mixture.cs` line 337,
  `CompetingRisks.cs` line 241 and `TruncatedDistribution.cs` line 154. The counterparts are
  `mode()` in `empirical_distribution.hpp`, `kernel_density.hpp`, `mixture.hpp`,
  `competing_risks.hpp` and `truncated_distribution.hpp`. Surfaced writing the
  `palisades_moments_density_and_seeded_draws` and `gaussian_moments_density_and_seeded_draws`
  cases.
- **What:** Empirical and KernelDensity scanned a fixed 1000-point uniform grid over the same
  interval and returned the best node; Mixture and CompetingRisks ran a 200-iteration ternary
  search, which is only valid on a unimodal surface; TruncatedDistribution did not search at all,
  clamping the *base* distribution's mode into `[min, max]`. Each was a documented shortcut —
  `empirical_distribution.hpp` said so outright ("Use golden-section search on a fine grid for
  simplicity; this is not in the fixture").
- **Measured**, C# first, the old approximation second, and the same object driven through the
  port's own `BrentSearch::maximize()` third:

  | | C# | old port | port via BrentSearch |
  |---|---|---|---|
  | Empirical, 99-point Palisades at-risk record | `15198.510496728823` | `8669.7200000000012` | `15198.510496728823` (bit-exact) |
  | Mixture, three-Normal | `29.99999990517664` | `29.99999990850224` | `29.99999990517664` (bit-exact) |
  | KernelDensity, Gaussian over 48-point Tippecanoe | `13470.180323329207` | `13478.103364870844` | `13470.18032360422` (2.0e-11 relative) |
  | CompetingRisks, two Normals, min rule | `97.38075467325922` | `97.380754651639961` | `97.380754673299492` (4.4e-13 relative) |

  The Empirical gap is the large one because the surface is jagged: `Empirical.PDF` is a
  finite-difference derivative of a piecewise-linear CDF, so Brent stops at whichever local optimum
  its bracket encloses while a grid scan finds a different one. An earlier reading of this called
  the C# value "optimizer-defined" and argued neither answer was more correct. That argument is
  disproved by the third column: running the *port's own* Brent over the *same* objective and the
  *same* interval reproduces C# bit-for-bit on exactly the case used to make it. The value is
  defined by the algorithm, and the algorithm was already ported.
- **Status: FIXED and ported.** All five `mode()` bodies now construct
  `math::optimization::BrentSearch(pdf, inverse_cdf(0.001), inverse_cdf(0.999))`, call `maximize()`
  and return `best_parameter()`. `brent_search.hpp` includes only `tools.hpp`, so no include cycle
  is created. Empirical and KernelDensity keep their pre-existing `lo >= hi` guard: those classes
  validate lazily, so an invalid parameter set can leave the two quantiles crossed, and both the C#
  and the C++ `BrentSearch` constructor throw on `upper < lower`. No `*_invalid` fixture case
  reaches `mode()`. The fixtures gained the two assertions this entry used to justify dropping:
  Empirical `mode` at `rel 1e-15` (the agreement is bit-exact; the tolerance is nominal insurance
  against floating-point contraction on another platform) and KernelDensity `mode` at `rel 1e-9`.
  TruncatedDistribution's existing `mode` pin was re-pinned to the full-precision C# value and
  agrees to 1 ulp. No `oracle_skip`, no loosened tolerance.

## FIDELITY (C++ port only) — `GeneralizedPareto.GetParameterConstraints` was truncated to 2 of its 3 parameters, so every non-MLE caller read past the end (FIXED, port defect)

- **Where:** `Numerics/Distributions/Univariate/GeneralizedPareto.cs` lines 515-549
  (`GetParameterConstraints`) and line 570 (`MLE`); ported at
  `core/include/corehydro/numerics/distributions/generalized_pareto.hpp`.
- **What:** the C# fills `initialVals` / `lowerVals` / `upperVals` to `NumberOfParameters` = 3
  and returns all three. Only `MLE` wants the 2-parameter view, and it takes it at the call
  site: `new NelderMead(logLH, 2, Initials.Subset(1), Lowers.Subset(1), Uppers.Subset(1))`,
  because ξ is fixed at `min(sample)` and never optimized. The port folded that `.Subset(1)`
  INTO the constraint method, returning `{alpha, kappa}` triples of length 2. `MLE` was the
  only caller that wanted it that way.
- **Consequence:** eight other call sites index the arrays by
  `distribution->number_of_parameters()`, which is 3 for a GPD —
  `UnivariateDistributionModel::set_default_parameters` and `::set_trend_model`, the MCMC
  model registry, the copula IFM/MPL marginal pre-fit, the Mixture / CompetingRisks /
  PointProcess component seeds, and Bulletin17C. Every one of them read `initials[2]`,
  `lowers[2]` and `uppers[2]` off the end of a 16-byte allocation. The values landed in the
  model's default parameter values, its bounds, its `IsPositive` flag and its `Uniform` prior,
  so a GPD candidate inside `fit_distributions()` was seeded from adjacent heap memory.
- **Evidence:** an ASan build of the ctest suite reports
  `heap-buffer-overflow ... READ of size 8 ... univariate_distribution_model_trends.hpp:92`,
  `0 bytes after 16-byte region`, allocated at `generalized_pareto.hpp:298`, from three
  binaries: `test_univariate_distribution_model` (direct construction),
  `test_fitting_analysis` and `test_fixtures` (both through `FittingAnalysis::run`, which
  builds a model for each of the 14 candidates). No test FAILED, which is why it survived; the
  read is invisible to every assertion the suite makes.
- **Status: FIXED, and it was a port defect, not upstream behaviour.** In C# the same index is
  in range. `get_parameter_constraints` now emits the full `{xi, alpha, kappa}` triple
  (`{loc_lower, scl_lower, -10.0}` / `{loc_upper, scl_upper, 10.0}`), and `mle()` takes the
  `begin() + 1` slice at its own call site, mirroring C# line 570. No numeric behaviour changed
  on the MLE path (the slice is the same two values in the same order); the other eight callers
  now see the values C# gives them instead of heap garbage. Guarded by
  `core/tests/test_parameter_constraint_sizes.cpp`, which asserts the
  length-equals-`NumberOfParameters` contract for every `IMaximumLikelihoodEstimation`
  implementer. No fixture value moved: ctest, testthat, pytest and the oracle gate are all
  unchanged.
- **Suggested C# fix:** none — the C# is correct.

## Reconciliation pass, July 2026 upstream sync (a2c4dbf/fc28c0c to 2a0357a/c2e6192)

Every entry in the issues log (this file and the open log, which were one file at the time) was
re-checked against the shipped source at the new pins. This is the summary; the per-entry detail
is in each entry's **Status:** bullet.

**Fixed upstream and now ported: 29 entries, plus 1 partly fixed.** In Numerics v2.1.4 (23 full, 1
partial): StudentT PDF Jacobian,
StudentT InverseCDF tail transform, Beta / GeneralizedBeta Mode, GeneralizedLogistic κ=0
L-moments, LogPearsonTypeIII forward Stirling branch, PT3 / LP3 signed T3, the VonMises factory
case, the SetParameters assign-then-validate ordering, GammaDistribution.PartialKp, the
BrentSearch.Bracket expansion factor, the unused MCMC `inititals` midpoint, the NoncentralT `TT`
dead variable, BivariateEmpirical's stale Bilinear cache, the Linear / Bilinear log10 split, the
Histogram AddData dead branches, the Search descending comparators, the HPCM underflow guard, the
MultivariateNormal COVSRT permutation region, MVNDNT's dead return, the ArchimedeanCopula
ValidateParameter sentinel, CompetingRisks' CorrelationMatrix side effect, the MAP fitness scale,
NUTS's ignored custom gradient, and the Gibbs conjugate-mean formula. The dead-variable entry is
the partial one: `NoncentralT.TT` is gone, the Interpolater `deltaStart` line is not. In
RMC.BestFit v2.0.0 (6): the
CS0104 YeoJohnsonLink ambiguity, the Jeffreys single-parameter crash, MixtureModel.Clone's lost
zero-inflation, BivariateDistribution PseudoLikelihood, ProcessThresholdSeries idempotency, and
the GMM ConvergedWithinTolerance off-by-one.

**Intentional C++ divergences retired**, because upstream adopted the behavior: the
GeneralizedLogistic κ→0 limits, the LogPearsonTypeIII large-α Stirling branch,
MixtureModel.Clone's zero-inflation re-sync, the MultivariateNormal COVSRT bounds guard, the
UnivariateDistribution Jeffreys single-parameter guard, and the BivariateDistribution
PseudoLikelihood estimate path. In the first two cases upstream's formulation is richer than ours
was (a truncated series and explicit correction terms), so the C++ converged onto upstream's exact
expressions rather than keeping its own.

**Still open on the port side**, unrelated to any upstream change: the thinned DEMCzs
population-sampler stream divergence (`thinning_interval > 1` is not oracle-guaranteed; every
shipped Bayesian fixture uses thin=1), the empty-ModelParameter-name collapse in
PriorInfluenceDiagnostics (since resolved by Phase 10's ParameterNames port -- see the entry
above), and the documented chaotic-sensitivity fidelity notes on the seeded short-chain analysis
curves.

**Re-checked and unchanged upstream:** the CentralMoments(int) / CentralMoments(double) overload
pair, the Interpolater `deltaStart` heuristic, JoeCopula's missing SetThetaFromTau, the SNIS
Fitness-vs-Weight sort key, `NextDoubles(length, dimension)` drawing from per-column sub-PRNGs, the
StudentT copula's ν upper bound of 30, and the parallel-reduction ordering in
`Bootstrap.ComputeAccelerationConstants` and `BayesianAnalysis.ComputeDIC` / `ComputeWAIC` /
`ComputePSISLOO` (the PSIS-LOO attribution was later found overstated -- its `Parallel.For` writes
per-index slots and is order-independent; see the narrowed entry in the open log). On the last of these, v2.1.4 did harden `Tools.ParallelAdd` itself (signed-zero
and NaN handling in the compare-and-swap, plus a separate retry helper), but the reduction ORDER is
still unfixed, so the run-to-run non-reproducibility the entries describe stands. The entries that
ask for no upstream action at all (the CompetingRisks / MVN.CDF overload chain, the all-zero RWMH
proposal covariance, NoncentralT's numerically integrated moments, and the just-identified B17C
J-statistic) are unchanged and still correct as written.

## BUG — `Network` cannot be constructed at all: the constructor sizes both edge caches one element short, and never sets `_nodeCount`

- **Status (Numerics v2.2.0, corehydro Task 5): FIXED UPSTREAM AND PORTED.** `Network` now derives `NodeCount` as one past the largest referenced node, builds compact incoming and outgoing adjacency, and validates destinations. The old intentional C++ construction divergence is retired.

- **Where:** `Numerics/Mathematics/Optimization/Dynamic/Network.cs` @ 2a0357a, the constructor
  (lines 41-69), against `core/include/corehydro/numerics/math/optimization/dynamic/network.hpp`.
  Surfaced porting the dynamic-programming trio (BinaryHeap / Dijkstra / Network) in the optimizer
  phase.
- **What:** the constructor computes `max = Math.Max(edges.Max(x => x.FromIndex), edges.Max(x =>
  x.ToIndex))` and then allocates `_incomingEdges = new List<Edge>[max]` and `_outgoingEdges = new
  List<Edge>[max]`. `max` is by construction an index that some edge actually uses, so the build
  loop immediately below indexes at `max` and runs off the end of one array or the other. There is
  no graph that escapes it, including an empty one (LINQ `Max` throws on an empty sequence
  instead). Separately, `_nodeCount` is assigned `0` on the constructor's fourth line and never
  raised — the two lines that would have raised it, and the `//_nodeCount += 1;` that would have
  turned it into a count, are inside the commented-out `RoadSegment` block just above — so every
  `Solve` overload forwards a node count of `0` to `Dijkstra.Solve`, which is not the `-1` sentinel
  and would rebuild a zero-length cache and throw in its turn.
- **Evidence (measured against the real library, not reasoned):** a throwaway console app
  referencing `upstream/Numerics/Numerics/Numerics.csproj` at 2a0357a (`/tmp/getpath_probe`,
  `dotnet run -c Release`):

  ```
  === ctor(one edge 0->0)
    THREW System.IndexOutOfRangeException: Index was outside the bounds of the array.
    STACK at Numerics.Mathematics.Optimization.Network..ctor(Edge[] edges, Int32[]
           destinationIndices) in .../Mathematics/Optimization/Dynamic/Network.cs:line 41
  === ctor(one edge 0->1)
    THREW System.IndexOutOfRangeException: Index was outside the bounds of the array.
  === ctor(no edges)
    THREW System.InvalidOperationException: Sequence contains no elements
  === Dijkstra.Solve(edges, 1, nodeCount: 0)
    THREW System.IndexOutOfRangeException ... in .../Dynamic/Dijkstra.cs:line 123
  ```

  Padding the graph with an isolated highest node does not help, because the padding node becomes
  the new `max`. Consistent with the class being unreachable, `Test_Numerics` has no `Network` test
  class at all: `DijkstraTesting.cs` declares `ShortestPathTesting` and all eight of its methods
  call `Dijkstra.Solve` directly.
- **Port handling (INTENTIONAL C++ DIVERGENCE, the only one in this file):** the port allocates
  `max + 1` and sets `node_count_ = max + 1`. A class whose every construction throws has no
  behavior to be faithful to, and the commented-out block upstream states the intended sizing
  outright (`if (_edges[i].ToIndex > _nodeCount) { _nodeCount = _edges[i].ToIndex; }` … `//// Add
  one to the count for the index offset. //_nodeCount += 1;`). Nothing else in the class is
  changed. The divergence is independently checkable rather than assumed: with it,
  `network.solve(d)` returns exactly what `dijkstra::solve(edges, d)` returns, and that free
  function DOES run in C#. The ctest oracles in `core/tests/test_network_optimization.cpp` were
  measured off a copy of `Network.cs` carrying this one patch and nothing else, compiled against
  the real Numerics assembly (`/tmp/getpath_probe/PatchedNetwork.cs`); the patched
  `Solve(9)` on the `SimpleNetworkRouting` grid printed `identical to free Dijkstra.Solve: True`
  element for element. The divergence is recorded in `network.hpp`'s transcription note 1.
- **Suggested C# fix:** `_nodeCount = max + 1;` and `new List<Edge>[_nodeCount]` for both caches.
  No oracle value moves, because no C# caller can be relying on the current behavior.

## BUG — `Network.Solve(float[] edgeWeights)` silently ignores the custom weights it was given

- **Status (Numerics v2.2.0, corehydro Task 5): FIXED UPSTREAM AND PORTED.** Custom weights are now a positional overlay on the compiled adjacency and change the route and cost as intended. The quirk-preserving fixture was replaced with a real-library v2.2.0 oracle.

- **Where:** `Numerics/Mathematics/Optimization/Dynamic/Network.cs` @ 2a0357a,
  `Solve(float[] edgeWeights)`.
- **What:** the overload builds a re-weighted copy of the edge array and then calls
  `Dijkstra.Solve(edges, _destinationIndices, _nodeCount, _incomingEdges)` — passing the STALE
  cached incoming-edge lists, which still hold the ORIGINAL weights. `Dijkstra.Solve` uses a
  supplied cache whenever `edgesFromNodes.Length == nNodes`, and it reads the weights only out of
  that cache, so the re-weighted array is never looked at. The method is a no-op with respect to
  its own argument.
- **Evidence (measured on the patched Network above, so the first defect does not mask this one):**
  feeding all-ones weights to the `SimpleNetworkRouting` grid (whose real weights run 1 to 30)
  returns the ORIGINAL cost column `8, 5, 6, 4, 5, 7, 4, 3, 2, 0`, identical to `Solve(new[]{9})`,
  where an honest unit-weight solve of the same graph gives `4, 3, 3, 2, 1, 4, 3, 2, 1, 0`.
- **Port handling:** mirrored faithfully. The port's `dijkstra::solve` applies the same
  cache-length test, so the behavior falls out of a straight transcription; the header (note 5)
  says so in capitals and `test_network_optimization.cpp` pins both tables side by side so a
  future "cleanup" fails loudly. The overload is NOT exposed as a working custom-weight solve in
  the R/Python toolbox surface: it is reachable only as the `network` group's
  `network_solve_weights` method, documented there as quirk-preserving, and the user-facing
  `shortest_path()` verb calls the free solver instead. The fixture case
  `triangle_path_network_solve_weights_are_ignored` in `fixtures/toolbox/network.json` pins the
  no-op through all four runners on a graph where honoring the weights would route node 1 through
  node 0 rather than node 2.
- **Suggested C# fix:** pass `null` for the cache (letting the solver rebuild it from the
  re-weighted edges), or rebuild the cache from `edges` inside the overload.

## BUG — `Network.GetPath` cannot return a path: it binary-searches an `int[]` for an `Edge`

- **Status (Numerics v2.2.0, corehydro Task 5): FIXED UPSTREAM AND PORTED.** `Dijkstra.GetPath` now reconstructs a route from a result table, while `Network.GetPath` performs a forward detour solve against removed edge indices. Both paths are exercised through the shared toolbox runner.

- **Where:** `Numerics/Mathematics/Optimization/Dynamic/Network.cs` @ 2a0357a, both `GetPath`
  overloads. This is the defect the optimizer phase's plan flagged for investigation; the
  investigation confirmed it and found it is not the only problem with the method.
- **What:** both overloads filter candidate edges with `Array.BinarySearch(edgesToRemove, edge)`,
  where `edgesToRemove` is `int[]` and `edge` is an `Edge` struct. There is no
  `BinarySearch<T>(T[], T)` match, so it binds `Array.BinarySearch(Array array, object value)`,
  which boxes the `Edge` and asks an `Int32` to compare itself against it.
- **Evidence (measured):**

  ```
  === Array.BinarySearch(int[]{0,1,2}, (object)Edge)
    THREW System.InvalidOperationException: Failed to compare two elements in the array.
    INNER System.ArgumentException: Object must be of type Int32.
  === GetPath(new[]{0}, 0)         THREW System.InvalidOperationException: Failed to compare ...
  === GetPath(new[]{0}, 0, table)  THREW System.InvalidOperationException: Failed to compare ...
  === GetPath(empty, 0)            returned null
  === GetPath(empty, 9)            returned null
  === GetPath(empty, 0, table)     returned []
  === Array.BinarySearch(int[0], (object)Edge)  returned -1
  ```

  So any call carrying a non-empty removal list — which is every call the method exists to serve —
  dies on the first edge it examines. A zero-length binary search never invokes the comparer, so an
  empty removal list is the one input that gets through, and then the outer `do { … } while
  (heap.Count == 0)` (which loops only while the heap is EMPTY, i.e. runs one pass and exits, or
  re-enters and throws `"Heap is empty."`) leaves `foundPath` false. The complete set of observable
  outcomes for both overloads is therefore: **throw, null, or an empty list. Never a path.** Two
  further defects sit behind that one and are unreachable because of it: the `while (heap.Count ==
  0)` loop condition itself, and the second overload's path-reconstruction walk, which steps
  `tempNode = (int)existingResultsTable[tempNode, 2]` — the COST column — where its sibling
  overload correctly steps `[…, 0]`, the NEXT_NODE column.
- **Port handling:** transcribed structurally so upstream diffs still map, with the offending
  expression ported as `detail::binary_search_edge`, which reproduces the measured behavior (`-1`
  for an empty list, the .NET exception message otherwise) rather than pretending the line does
  something it does not. All three observable outcomes are pinned in
  `core/tests/test_network_optimization.cpp` against the patched-C# measurements. The method is
  **SEVERED from the R/Python surface** (see `upstream/CLAUDE.md`) — the toolbox `network` group
  exposes the `Solve` overloads only.
- **Suggested C# fix:** compare the edge INDEX, `Array.BinarySearch(edgesToRemove, edge.Index)`,
  which is what the sibling call sites in the same method already do. Then fix the two follow-on
  defects above, and give the method a test — it has none.

## ROBUSTNESS — `Dijkstra.Solve` bounds-checks its node indices only by accident, so a too-small `nodeCount` is an IndexOutOfRangeException (and was undefined behavior in the port)

- **Status (Numerics v2.2.0, corehydro Task 5): FIXED UPSTREAM AND PORTED.** The solver now validates node counts, node indices, destination indices, and nonnegative edge indices before building compact adjacency. The former lazy bounds behavior and its stricter wrapper divergence are retired.

- **Where:** `Numerics/Mathematics/Optimization/Dynamic/Dijkstra.cs` @ 2a0357a, both `Solve`
  overloads. Port side: `core/include/corehydro/numerics/math/optimization/dynamic/dijkstra.hpp`.
- **What:** every array the solver allocates is sized `nNodes`, and every one of them is then
  indexed by a node index read straight off an `Edge` — `edgesToNodes[edge.ToIndex]`,
  `resultTable[destinationIndex, …]`, `nodeWeightToDestination[from]` — with nothing checking that
  the index fits. In C# the CLR checks it, so a `nodeCount` smaller than the graph is an
  `IndexOutOfRangeException`. That is a defensible outcome and the port must reproduce it, but the
  C# check is LAZY, not a validation pass: an out-of-range index on an edge the search never
  relaxes never throws at all.
- **Evidence (measured against the real Numerics library at 2a0357a; probe `/tmp/getpath_probe`):**

  ```
  Solve({(0,1),(1,5)}, 0, nodeCount: 2)   THREW System.IndexOutOfRangeException: Index was outside the bounds of the array.
  Solve({(0,1),(1,5)}, new[]{0}, 2)       THREW System.IndexOutOfRangeException
  Solve({(5,1),(0,1)}, 1, nodeCount: 2)   THREW System.IndexOutOfRangeException
  Solve({(0,1)},       5, nodeCount: 2)   THREW System.IndexOutOfRangeException
  Solve({(0,1),(7,0)}, 1, nodeCount: 2)   THREW System.IndexOutOfRangeException
  Solve({(0,1),(7,1)}, 0, nodeCount: 2)   RETURNED [(0,-1,0), (-1,-1,Inf)]
  ```

- **Port defect this exposed (FIXED here):** the port transcribed those indexing expressions as
  `std::vector::operator[]`, which is undefined behavior rather than a checked throw, so the same
  calls wrote past the end of the cache. Reproduced three ways before the fix: AddressSanitizer
  reported `heap-buffer-overflow … in dijkstra::detail::build_edges_to_nodes` at
  `dijkstra.hpp:122`; `shortest_path(from = c(0,1), to = c(5,2), weight = c(1,1), destinations = 0,
  node_count = 2)` returned a quietly corrupt routing table in R; and the same call fatally
  terminated the Python interpreter. No fixture, ctest or package test supplied a `node_count`
  below `max(from, to) + 1`, which is why every suite was green.
- **Port handling:** `dijkstra::detail::checked_node_index` now guards each of the sites C# indexes
  by a node index and throws `std::out_of_range` carrying the C# message. The guard is deliberately
  in place at each site rather than hoisted into one up-front sweep, so the lazy case above still
  returns its table (measured both ways; an up-front variant aborts that assertion). See
  `dijkstra.hpp` note 9 and `a_node_count_below_the_graph_throws_like_csharp` in
  `core/tests/test_network_optimization.cpp`, which pins all six measurements. The R and Python
  `shortest_path()` wrappers are STRICTER than the solver on purpose: they reject any `node_count`
  below `max(from, to) + 1` up front, so the user gets a message naming the argument instead of a
  bounds message from inside the solver, at the cost of also rejecting the lazy case — a graph a
  caller cannot have meant.
- **Suggested C# fix:** validate `nodeCount` against `edges.Max(o => Math.Max(o.FromIndex,
  o.ToIndex)) + 1` at the top of both overloads and throw `ArgumentOutOfRangeException(nameof(
  nodeCount), …)`, so the caller learns which argument is wrong.

## Reconciliation pass, Numerics v2.2.0

The entries below moved from the open log after direct comparison with the shipped v2.2.0 source.
Each added status line names the corehydro task that adopted the upstream behavior. The remainder
of each entry is retained verbatim as the pre-resolution record.

## CONSISTENCY/API — JoeCopula has no SetThetaFromTau, unlike its Archimedean siblings
- **Status (Numerics v2.2.0, corehydro Task 8): RESOLVED UPSTREAM AND PORTED.** Joe now implements the method-of-moments tau fit, and corehydro ports and fixtures it.

- **Where:** `Numerics/Distributions/Bivariate Copulas/JoeCopula.cs`.
- **What:** `ClaytonCopula`, `AMHCopula`, and `GumbelCopula` each implement a `SetThetaFromTau`
  method-of-moments fit (Kendall's tau -> theta, closed-form for Clayton/Gumbel, Brent-solved for
  AMH). `JoeCopula` has no such method -- confirmed by `grep -n SetThetaFromTau` across the entire
  `Numerics/Distributions/Bivariate Copulas/` directory (three hits: Clayton, AMH, Gumbel; zero for
  Joe) and by `Test_JoeCopula.cs` having every other concrete copula's `Test_MOM_Fit` test method
  but not its own. This is not a wrong-output bug (nothing crashes or returns a bad value) --
  it is a missing feature relative to sibling classes that otherwise share an (almost) identical
  API surface, and there is no algorithmic reason Joe's tau could not be Brent-solved the same way
  AMH's is (Joe's generator, like AMH's, has no closed-form tau inversion, but that has not stopped
  the other three).
- **Evidence:** direct inspection of all five `Bivariate Copulas/*.cs` files (Task 8); this is also
  why the Phase 2 plan text and an earlier draft of `fixtures/README.md` incorrectly listed Joe as
  tau-capable (both were apparently written from the class's general shape/expected symmetry with
  Clayton/AMH/Gumbel rather than the actual source) -- corrected in both places during Task 8.
- **Port handling:** `joe_copula.hpp` (Task 8) does NOT add a `set_theta_from_tau` method, matching
  the C# source exactly; `joe_copula.json` has no `"tau"` fixture case, and the three
  `set_theta_from_tau_dispatch` glue functions (`core/tests/test_fixtures.cpp`,
  `corehydror/src/copula.cpp`, `corehydropy/src/bindings/copula.cpp`) plus the oracle emitter's
  `SetThetaFromTauDispatch` have no `"Joe"` branch (each has a NOTE comment explaining the
  omission).
- **Suggested C# fix:** add `JoeCopula.SetThetaFromTau`, e.g. `Theta = Brent.Solve(t => { ... } -
  tau, 1d, 100d)` mirroring `GumbelCopula`'s pattern but for Joe's tau relationship, for API parity
  with Clayton/AMH/Gumbel. Not urgent -- MPL/IFM/MLE fits already work for Joe via the shared
  `BivariateCopulaEstimation` path.

## ROBUSTNESS — `Bootstrap.ComputeAccelerationConstants`'s `Tools.ParallelAdd` reduction is not bit-reproducible run-to-run
- **Status (Numerics v2.2.0, corehydro Task 12): RESOLVED UPSTREAM AND PORTED.** The reduction is deterministic in v2.2.0, and corehydro adopted the same ordered arithmetic.

- **Where:** `Numerics/Sampling/Bootstrap/Bootstrap.cs`, `ComputeAccelerationConstants` (its
  `Parallel.For(0, N, idx => { ... Tools.ParallelAdd(ref I2[i], diff * diff); Tools.ParallelAdd
  (ref I3[i], diff * diff * diff); ... })` loop), backed by `Numerics/Utilities/Tools.cs`'s
  `ParallelAdd` (a CAS retry loop over `Interlocked.CompareExchange`).
- **What:** `ParallelAdd` is a correct lock-free accumulator (no lost updates), but it does NOT
  fix the ORDER in which concurrent jackknife-sample contributions land in `I2[i]`/`I3[i]` --
  that order depends on the .NET thread pool's scheduling of the `Parallel.For` partitions, which
  is not guaranteed deterministic across runs, machines, or core counts. Floating-point addition
  is not associative, so a different accumulation order can (in general) produce a different
  last-few-bits sum, even though every run adds the exact same set of addends. The resulting BCa
  acceleration constant, and therefore the BCa confidence interval bounds, inherit this
  run-to-run variability.
- **Evidence (reproduced against the real C# library):** the oracle emitter's `--dump` output for
  the `bca` bootstrap fixture case was captured across four independent runs of the SAME process
  invocation, sequentially, on the development machine, and diffed byte-for-byte -- all four
  runs were BIT-IDENTICAL (a low-core-count environment apparently schedules this small,
  100-jackknife-sample `Parallel.For` deterministically in practice), i.e. the measured wobble
  was exactly `0` on this machine, though the reduction remains order-dependent BY CONSTRUCTION
  and a different core count/thread-pool configuration/.NET version could legitimately produce a
  different summation order and a different last-few-bits result.
- **Port handling:** this port replaces the `Parallel.For` + `Tools.ParallelAdd` pair with a
  plain serial accumulation in jackknife-index order (see `bootstrap.hpp`'s file header BCa
  HAZARD note and `compute_acceleration_constants`'s own comment) -- deterministic within the
  C++ port, but not a bit-for-bit reproduction of C#'s reduction order. The `bca` fixture case's
  CI-bound assertions therefore use a LOOSE `mode: "rel", tol: 1e-6` (three orders of magnitude
  looser than every other CI method's `1e-9`), sized to the reduction's inherent
  order-dependence rather than to any measured instability (which was zero on this machine) --
  see `fixtures/README.md`'s `bootstrap` schema section for the full tolerance rationale.
- **Suggested C# fix:** none required upstream for correctness (the CAS loop is race-free); if
  bit-reproducible BCa intervals across runs/machines becomes a design goal, replace the
  `Parallel.For`/`ParallelAdd` pair with a deterministic-order reduction (e.g. `Parallel.For`
  into per-partition local accumulators, combined in a fixed final pass) or a plain serial loop.

## ROBUSTNESS — `Statistics.Percentile`'s `k` range check cannot see a NaN, and the C++ port's float-to-int conversion is undefined where C#'s is not
- **Status (Numerics v2.2.0, corehydro Task 1): RESOLVED UPSTREAM AND PORTED.** Percentiles now reject non-finite probabilities, and corehydro applies the same validation.

- **Where:** `Numerics/Data/Statistics/Statistics.cs`, `Percentile(IList<double>, double k, bool)`
  (~line 544); ported at `core/include/corehydro/numerics/data/statistics.hpp`.
- **What:** the guard is `if (k < 0.0 || k > 1.0) throw ...`. Every comparison against NaN is
  false, so a NaN `k` passes it and reaches `int lower = (int)Math.Floor(h)` with `h = NaN`.
- **Why it is harmless in C# and not in C++:** .NET Core 3.0 onward DEFINES the float-to-integer
  conversion to saturate, so `(int)double.NaN` is 0 and C# returns
  `sortedData[0] + NaN * (sortedData[0] - sortedData[0])`, i.e. NaN — an odd answer for an
  out-of-range request, but a safe one. C++ leaves that conversion UNDEFINED. AArch64's `fcvtzs`
  saturates the same way C# does, so the port returned NaN and looked correct; x86-64's
  `cvttsd2si` yields `INT_MIN`, and indexing the sample with it is a wild read.
- **Evidence:** an x86_64 build of the pre-fix body prints `h=nan lower=-2147483648
  upper=-2147483648` and dies with SIGSEGV; the same source built for arm64 prints
  `lower=0 upper=0` and returns `nan`. UBSan on macOS reports
  `statistics.hpp:204:34: runtime error: nan is outside the range of representable values of
  type 'int'` regardless of ISA.
- **Reachable, not hypothetical:** `Bootstrap<TData>.ComputeAccelerationConstants` divides
  `i3 / (i2^1.5 * 6)`, which is `0 / 0` whenever every jackknife sample fails. That NaN becomes
  the acceleration constant, passes through `Normal.StandardCDF` unchanged, and arrives at
  `Percentile` as `k`. It is what a BCa run does after a jackknife delegate throws, and it
  segfaulted the R session, the Python interpreter and the C++ ctest binary on every gcc
  platform. Fixed in the port; see the comment at the call site.
- **Port handling:** the port now returns NaN explicitly for a NaN `k`. This REPRODUCES the C#
  result exactly (it is what .NET's defined saturation computes) while removing the undefined
  behaviour, so it is a fidelity fix rather than a behaviour change.
- **Suggested C# fix:** reject a non-finite `k` in the range check —
  `if (double.IsNaN(k) || k < 0.0 || k > 1.0) throw new ArgumentOutOfRangeException(...)`. The
  deeper fix belongs in `ComputeAccelerationConstants`, which should report that it had no usable
  jackknife samples rather than hand a NaN acceleration constant downstream.

## BUG — `Statistics.LinearMoments` overflows `int` in its weight numerators at 1293 points and silently returns a wrong L-kurtosis
- **Status (Numerics v2.2.0, corehydro Task 1): RESOLVED UPSTREAM AND PORTED.** The probability-weighted-moment numerators now accumulate in double, and corehydro adopted the fix.

- **Where:** `Numerics/Data/Statistics/Statistics.cs` lines 509-520 (`LinearMoments`); ported at
  `core/include/corehydro/numerics/data/statistics.hpp`.
- **What:** the probability-weighted-moment accumulators form their numerators in `int`:
  `B2 += (i - 2) * (i - 1) / ((N - 2) * (N - 1)) * sortedData[i - 1]` and
  `B3 += (i - 3) * (i - 2) * (i - 1) / (...)`. `N` is a `double`, but `i` is an `int`, so the
  products are integer arithmetic. The triple product first exceeds `int.MaxValue` at
  `i = 1293` (`1290 * 1291 * 1292 = 2,151,683,880` against a ceiling of `2,147,483,647`), and
  C#'s default unchecked context wraps it to a negative number rather than throwing. The pair
  product `(i-2)*(i-1)` wraps too, at `i = 46,343` (`46,341 * 46,342 = 2,147,534,622`; the last
  safe index is `i = 46,342`, where `46,340 * 46,341 = 2,147,441,940`). Any sample of 1293 or more values returns a
  corrupt τ4.
- **Evidence (real C#, driven at the pinned `2a0357a`):** for the evenly spaced sample
  `x[i] = 1 + 0.5i`, whose L-skewness and L-kurtosis are both 0 at every length,
  `Statistics.LinearMoments` returns

  | n | τ3 | τ4 |
  |---|---|---|
  | 1292 | `-3.1086244689504383E-15` | `-1.7763568394002505E-15` |
  | 1293 | `-1.7763568394002505E-15` | `-0.18525251648817065` |
  | 1300 | `-1.3766765505351941E-14` | `-1.446418581370934` |

  λ1 and λ2 are unaffected (they use no product), and τ3 is unaffected (the pair product does
  not wrap until 46,343), so the error is confined to τ4 and grows with n. There is no warning
  and no exception; a Kappa-4 or a GEV fit off L-moments would take the corrupt value as a real
  shape statistic.
- **Why it is defined in C# and not in C++:** C# specifies unchecked integer arithmetic as
  two's-complement wrapping. C++ leaves signed overflow UNDEFINED, so the ported expression is
  a UBSan finding: `statistics.hpp:127:37: runtime error: signed integer overflow: 1665390 *
  1292 cannot be represented in type 'int'`. That is the class of finding CRAN's sanitizer run
  rejects a package for, and it cannot be left in place on the grounds that the compiler
  happens to wrap the same way today.
- **Status: DELIBERATE DIVERGENCE.** The port now forms the numerators in `double`
  (`(di - 3) * (di - 2) * (di - 1)`, `di = (double)i`). Below the overflow the products are
  exact integers far under 2^53, so the result is bit-identical to the C# for every sample the
  library has ever been pinned against — no shipped fixture carries a sample longer than a few
  hundred points, and no oracle value moved. Above the overflow the port returns the
  mathematically correct weight where C# returns a wrapped one. Guarded by
  `core/tests/test_linear_moments_overflow.cpp`. Filed with RMC as
  https://github.com/USACE-RMC/Numerics/issues/146 (still open with no maintainer response as of
  2026-08-28), so the divergence retires if upstream adopts the fix below.
- **Suggested C# fix:** make the numerators `double` — `((double)i - 3) * ((double)i - 2) *
  ((double)i - 1)` — or hoist `double di = i` at the top of the loop, matching what `N` already
  is. `long` would push the failure out to about 2.1 million points rather than removing it.

## BUG — `AugmentedLagrange` cannot maximize: `Optimize()` always drives the inner optimizer through `Minimize()`
- **Status (Numerics v2.2.0, corehydro Task 4): RESOLVED UPSTREAM AND PORTED.** Maximization now applies the required objective scaling, and corehydro ports the corrected path.

- **Where:** `Numerics/Mathematics/Optimization/Constrained/AugmentedLagrange.cs` @ 2a0357a,
  `Optimize()` (both `this.Optimizer.Minimize()` call sites) and `augmentedLagrangianFunction`.
- **What:** the constructor replaces the inner optimizer's objective with
  `augmentedLagrangianFunction`, which opens `double phi = _primaryObjectiveFunction(x);` — the RAW
  objective, called directly, never through the base's `Evaluate` and so never through
  `FunctionScale`. `Optimize()` then calls `this.Optimizer.Minimize()` unconditionally. Under
  `Maximize()` the outer object's own bookkeeping flips sign, but the search does not: the inner
  optimizer still MINIMIZES the objective plus penalty. The run reports `Success` and returns the
  constrained MINIMUM.
- **Evidence (measured through the shipped packages before the guard):** maximizing
  `f(x) = -(x - 3)^2` subject to `x <= 1` over `[-10, 10]` — true optimum `x = 1`, value `-4` —
  returned `x = -10.00011`, value `-169.0029`, status `Success`, byte for byte the same answer as
  the matching `optim_minimize` call. Two-parameter constructs behave the same way: maximizing
  `-((x-1)^2 + (y-3)^2)` on `[0,10]^2` under the inactive constraint `x + y <= 20` (true maximum 0
  at `(1,3)`) returns `(10.000110, 9.999878)`, value `-130.0003`, status `Success`, and maximizing
  `-((x-5)^2 + (y-7)^2)` under `x + y == 4` (true maximum `-8` at `(2,2)`) returns
  `(4.00001, -0.00001)`, value `-50.0001`, status `Success`.
- **Port handling:** the ported class mirrors it exactly (see
  `core/include/corehydro/numerics/math/optimization/augmented_lagrange.hpp` note 2 and the
  `optimizer_runner.hpp` grammar block), because a fixture case must be able to pin upstream
  behavior. The guard lives on the two PUBLIC verbs instead:
  `optim_maximize(method = "augmented_lagrange")` is rejected by name in both packages
  (`kOptimMinimizeOnlyMethods` in `corehydror/R/optim.R`, `_MINIMIZE_ONLY_METHODS` in
  `corehydropy/src/corehydropy/optim.py`), and the error names the upstream reason and the
  workaround. The workaround is exact rather than approximate: minimizing `-f` under the same
  constraints IS maximizing `f`, and both packages' tests run it and check the answer.
- **Suggested C# fix:** have `augmentedLagrangianFunction` obtain `phi` through the base's
  `Evaluate` (so `FunctionScale` applies), or call `this.Optimizer.Maximize()` when the outer run
  is a maximization. Either way the class needs a maximizing test; all six existing ones minimize.

## BUG — `MultiStart`'s polish step clamps the recorded best point after its fitness was recorded, so the reported value need not be attained at the reported parameters
- **Status (Numerics v2.2.0, corehydro Task 4): RESOLVED UPSTREAM AND PORTED.** The polish step repairs a copied starting point before evaluation, and corehydro ports the corrected ownership and fitness pairing.

- **Where:** `Numerics/Mathematics/Optimization/Global/MultiStart.cs` @ 2a0357a, the polish block at
  the end of `Optimize()`, which passes `BestParameterSet.Values` into `GetLocalOptimizer`.
- **What:** `GetLocalOptimizer` calls `RepairParameter` on the array it is handed, in place. On the
  polish call that array IS `BestParameterSet.Values`, so a best point that a local search left
  outside the box is clamped back onto the bound while `BestParameterSet.Fitness` keeps the
  out-of-box value that was recorded for the unclamped point. The run then reports a value the
  reported parameters do not produce. The same aliasing shape as note 2 of the ported header (the
  re-seated `InitialValues` array), but with a numeric rather than a bookkeeping consequence.
- **Evidence (measured through the shipped Python package, and identical in R):** minimizing the
  Eggholder function over `[-512, 512]^2` from `(0, 0)` with `method = "multi_start"` reports
  `value = -959.829329467467` at `(512, 404.32280392733844)`. The objective AT that point is
  `-959.6312431930309`. A 2001 x 2001 grid scan puts the whole-box minimum at about `-959.57`
  (the true box optimum is `-959.6407`), so the reported value is not attainable anywhere in the
  box; just outside it, at `x = 512.5`, the same objective reads `-961.148161258961`. Task 3 of the
  P3 phase measured the real C# `MultiStart` returning `iters=100 evals=8414286
  fitness=-959.82932946746701 values=512, 404.32280392733844` — bit-for-bit what the port returns,
  so this is upstream behavior faithfully reproduced, not a port defect.
- **Port handling:** mirrored exactly (see
  `core/include/corehydro/numerics/math/optimization/multi_start.hpp` note 3), because the search
  path and the C# oracles depend on it. Invisible on the fixture-pinned FXYZ construct, whose value
  and parameters are consistent, which is why no fixture case catches it. It is noted in the
  0.10.0 release notes so a user who sees an inconsistent pair knows it is upstream, and worked
  example 19 deliberately does not showcase this method.
- **Suggested C# fix:** polish a COPY of `BestParameterSet.Values` and adopt the result only if its
  re-evaluated fitness is an improvement, or re-evaluate the objective after the repair so the
  reported fitness always belongs to the reported point.

## BUG — `OrderedPairedData.LangSimplify` never force-keeps the last point of a curve, silently dropping it
- **Status (Numerics v2.2.0, corehydro Task 6): RESOLVED UPSTREAM AND PORTED.** Lang simplification now preserves the terminal point, and corehydro ports the corrected tail.

- **Where:** `Numerics/Data/Paired Data/OrderedPairedData.cs` @ 2a0357a, `LangSimplify` (line 1445)
  and its private recursive helper `RecursiveTolerance` (~lines 1482-1518).
- **What:** `DouglasPeuckerSimplify` and `VisvaligamWhyattSimplify`, the other two curve-
  simplification algorithms in this class, both explicitly force-keep the first AND last ordinate of
  the input curve (Douglas-Peucker seeds its kept-index set with `{firstPoint, lastPoint}`;
  Visvaligam-Whyatt runs its removal loop only over the interior, `j` from 2 to `Count-2`, leaving
  both ends untouched). `LangSimplify` has no equivalent guarantee. CORRECTED MECHANISM (P4
  whole-branch-review finding M7b -- the loss itself is real and confirmed below; this paragraph
  used to misdescribe where it happens, claiming the loop's own guard fires and hands
  `RecursiveTolerance` a `lookAhead` of 0, which is backwards): the loop's own look-ahead clamp
  (line ~1460, `if (i + lookAhead > count) lookAhead = count - i - 1;`) uses a STRICT `>`, so at the
  exact-equality tail boundary (`i + lookAhead == count`) it does NOT fire and `lookAhead` stays at
  its full, un-clamped value; on the curve below that happens at `i = 3` with `lookAhead` still 2.
  `RecursiveTolerance`'s own inner guard (`if (i + n < count)`, also strict `<`) then ALSO fails at
  that SAME exact equality (`i + n == count`) and is skipped entirely, so the call falls through to
  `return n;` UNCHANGED rather than ever testing whether the angle condition should reduce it. Back
  in the caller, this unreduced offset (2) points one past the last valid ordinate
  (`i + offset == count`), so the caller's own `(i + offset) < count` check -- correctly, given that
  oversized offset -- rejects the append, and the loop walks `i` to `count` and exits without ever
  revisiting the final point.
- **Evidence (reproduced against the real C# library, not merely inferred):** on the five-point sin
  curve at `tolerance=0.01, lookAhead=2` -- the exact case upstream's own `Test_LangSimplify`
  exercises -- `LangSimplify` returns 3 points, `{(0,0), (1.57,1), (4.71,-1)}`, dropping `(6.28,0)`
  entirely. Confirmed with `dotnet run` against `upstream/Numerics @ 2a0357a`. Also confirmed: changing
  line ~1460's clamp test from `>` to `>=` -- so `lookAhead` clamps down to 1 at `i = 3`,
  `RecursiveTolerance`'s guard then fires (`4 < 5`), and the resulting smaller offset of 1 correctly
  targets the real last ordinate -- reproduces the expected 4-point result against the real library;
  see "Suggested C# fix" below.
- **Why upstream's own test never catches this:** `Test_LangSimplify`'s assertion loop is bounded by
  `test.Count` (the actual, possibly-short RESULT length), not the expected point count: with
  `test.Count == 3` the loop only ever compares indices 0-2, and the missing fourth point is silently
  never checked. This is a specific instance of a broader pattern worth naming on its own: several
  tests across the simplification suite bound their comparison loop by the returned collection's own
  length rather than by the caller's independently-known expected length, so an implementation that
  returns too few elements still passes. This port's own test suite uses length-first assertions
  throughout (asserting the retained-point COUNT before comparing contents) specifically as a
  documented corehydro supplement to close that gap.
- **Port handling:** mirrored faithfully -- `lang_simplify()` in
  `core/include/corehydro/numerics/data/paired_data/ordered_paired_data.hpp` drops the final ordinate
  on the same inputs. Pinned two ways: `core/tests/test_ordered_paired_data.cpp`'s
  `test_lang_simplify` asserts the verified 3-point result (not a naively-expected 4-point one), and
  `fixtures/toolbox/paired_data.json`'s `sin_curve_simplify_lang` case is reproduced against the real
  C# library by the dotnet oracle gate at exact tolerance.
- **Suggested C# fix:** two independent options, either sufficient on its own. (1) A targeted fix at
  the actual mechanism identified above: change the loop's look-ahead clamp at line ~1460 from
  `if (i + lookAhead > count)` to `>=`, which forces a smaller, in-range offset at the tail instead
  of an unreduced one that overshoots `Count` -- measured to reproduce the expected 4-point result
  against the real library. (2) A defensive, mechanism-agnostic fix: after the main loop, if the
  last appended ordinate's index is not `Count - 1`, append the final ordinate explicitly -- the
  same force-keep both sibling algorithms already perform. Also fix `Test_LangSimplify` to bound its
  comparison loop by the expected point count, not the actual result's `Count`, so a future
  regression here would be caught.

## BUG — `OrderedPairedData.RemoveRange`'s off-by-one guard makes a trailing removal a silent no-op
- **Status (Numerics v2.2.0, corehydro Task 6): RESOLVED UPSTREAM AND PORTED.** Trailing ranges and copied removed items use the corrected bounds, and corehydro ports both changes.

- **Where:** `Numerics/Data/Paired Data/OrderedPairedData.cs` @ 2a0357a,
  `RemoveRange(int index, int count)` (line 453).
- **What:** the bounds guard is `if (index < 0 || (index + count) >= Count) return;` -- using `>=`
  where the off-by-one-free test `>` is correct. Removing a trailing run of elements that reaches the
  very last element (`index + count == Count`) therefore hits the guard and returns without removing
  anything, silently. A second, harmless defect sits in the same method: the loop that builds the
  `items` list handed to the `CollectionChanged` event runs `for (i = index; i < count; i++)` rather
  than `i < index + count` -- wrong, but inert, since that `items` list has no consumer once the
  event itself fires.
- **Evidence:** direct inspection of the guard; `Test_Indexing`'s own `RemoveRange(0, 3)` call on a
  13-element collection is well clear of the boundary (`0 + 3 = 3 < 13`), so upstream's own test
  never exercises the off-by-one.
- **Port handling:** mirrored faithfully -- `remove_range(index, cnt)` in `ordered_paired_data.hpp`
  keeps the `>=` guard (a trailing-run removal silently does nothing), documented at the call site.
  The `CollectionChanged`-only loop-bound defect has no C++ counterpart to reproduce (the event
  itself is severed project-wide; see the file's own header). Contrast the Uncertain twin
  (`UncertainOrderedPairedData::remove_range`), whose C# source has NEITHER bug -- it relies on
  `List<T>.RemoveRange`'s own correct `ArgumentOutOfRangeException` behavior -- so it is ported with
  the CORRECT `index + count > Count` bound, throwing rather than silently no-opping.
- **Suggested C# fix:** change the guard to `index + count > Count`, matching `List<T>.RemoveRange`'s
  own contract (and the sibling `UncertainOrderedPairedData.RemoveRange`, which never had this bug).

## BUG — `OrderedPairedData.SequentialSearchY` reads the X search-start field instead of Y's
- **Status (Numerics v2.2.0, corehydro Task 6): RESOLVED UPSTREAM AND PORTED.** The Y search now reads YSearchStart, and corehydro ports and tests the correction.

- **Where:** `Numerics/Data/Paired Data/OrderedPairedData.cs` @ 2a0357a,
  `SequentialSearchY(double y)` (~line 1114), its third branch.
- **What:** the method's third branch, which resets the search start to `0` when `y` has moved
  outside the cached search window, reads `_ordinates[XSearchStart].Y` where
  `_ordinates[YSearchStart].Y` is the field the X/Y-mirrored logic (and `SequentialSearchX`'s own
  analogous branch) calls for.
- **Evidence:** direct inspection; because both `XSearchStart` and `YSearchStart` start at `0` and
  this port's transcribed ctest never diverges them before calling `sequential_search_y`, the results
  agree with what the correct code would produce -- exactly why upstream's own `Test_Sequential`
  passes despite the bug.
- **Port handling:** mirrored faithfully -- `sequential_search_y()` in `ordered_paired_data.hpp`
  reads `x_search_start_` at the equivalent branch, with an inline comment marking it "Bug
  transcribed verbatim."
- **Suggested C# fix:** change `_ordinates[XSearchStart].Y` to `_ordinates[YSearchStart].Y` in
  `SequentialSearchY`'s third branch.

## BUG — `OrderedPairedData`'s `XdeltaStart`/`YdeltaStart` are never assigned, so `UseSmartSearch`'s Hunt branch almost never fires
- **Status (Numerics v2.2.0, corehydro Task 6): RESOLVED UPSTREAM AND PORTED.** The correlation windows now scale with table size, making the hunt path reachable in v2.2.0 and corehydro.

- **Where:** `Numerics/Data/Paired Data/OrderedPairedData.cs` @ 2a0357a, `XdeltaStart` (line 50) /
  `YdeltaStart` (line 55), read in `SearchX` (line 934) / `SearchY` (line 955).
- **What:** `XdeltaStart`/`YdeltaStart` are declared, initialized to `0`, and never assigned anywhere
  else in the class. `SearchX`/`SearchY` set `Xcorrelated`/`Ycorrelated` to
  `Math.Abs(start - XSearchStart) > XdeltaStart` (i.e. `> 0`), which is true almost every call -- so
  `Xcorrelated`/`Ycorrelated` are true only when a search lands EXACTLY on the previous search-start
  index. With `UseSmartSearch` true (the default), `SearchX`/`SearchY` therefore fall through to
  `BisectionSearchX`/`Y` on nearly every call instead of ever taking the `HuntSearchX`/`Y` branch the
  "smart search" is named for. Contrast the sibling `Interpolater.cs`, whose own
  `deltaStart = Math.Min(1, (int)Math.Pow(Count, 0.25))` at least gives its correlated-search
  machinery a (if degenerate -- see that file's own already-documented issue above) chance of firing.
- **Evidence:** direct inspection of the field declarations and every assignment site in the class
  (grep confirms zero writes to either field outside their `= 0` initializers).
- **Port handling:** mirrored faithfully -- `x_delta_start_`/`y_delta_start_` in
  `ordered_paired_data.hpp` are likewise never assigned past `0`, documented in the file header. Not
  a correctness bug (Bisection always returns the right bracketing index; only the search's
  asymptotic cost is affected), so no fixture specifically isolates it.
- **Suggested C# fix:** assign `XdeltaStart`/`YdeltaStart` a real value (e.g. mirroring
  `Interpolater.cs`'s `Math.Pow(Count, 0.25)` heuristic) so the Hunt branch is reachable as the
  class's own naming and doc comments imply it should be.

## CONSISTENCY — `OrderedPairedData.Add` can widen `IsValid` back to true; `UncertainOrderedPairedData.Add` cannot
- **Status (Numerics v2.2.0, corehydro Task 6): RESOLVED UPSTREAM AND PORTED.** OrderedPairedData.Add now only narrows validity, matching its siblings and the corehydro port.

- **Where:** `Numerics/Data/Paired Data/OrderedPairedData.cs` @ 2a0357a, `Add` (line 468) vs.
  `Insert` (line 481); `Numerics/Data/Paired Data/UncertainOrderedPairedData.cs`, `Add`
  (~lines 664-671).
- **What:** `OrderedPairedData.Add` assigns `IsValid = OrdinateValid(Count - 1)` UNCONDITIONALLY --
  `OrdinateValid` only inspects the newly-added point's immediate neighbor, not the whole series, so
  appending one well-ordered point after an already-invalid collection can flip `IsValid` back to
  `true` even though an earlier pair still violates the monotonicity contract. `Insert` on the same
  class does not have this bug -- `if (IsValid) IsValid = OrdinateValid(index);` only ever NARROWS
  validity (true -> possibly false), never widens it. `UncertainOrderedPairedData.Add` matches
  `Insert`'s (correct) shape, not `Add`'s: `if (!OrdinateValid(Count - 1)) IsValid = false;` also
  only narrows. The private `OrdinateValid(int)` helper mirrors the same asymmetry at its own
  boundary: `OrderedPairedData`'s version returns `true` for an out-of-range index;
  `UncertainOrderedPairedData`'s returns `false`.
- **Evidence:** direct inspection of all four methods across both classes (not assumed parity between
  the "twin" classes -- see the port's own header note on this).
- **Port handling:** mirrored faithfully on both classes -- `add()` in `ordered_paired_data.hpp`
  keeps the unconditional widening bug; `add()` in `uncertain_ordered_paired_data.hpp` only narrows,
  matching its own C# source. Documented in both file headers as a DELIBERATE cross-class asymmetry,
  not an inconsistency introduced by the port.
- **Suggested C# fix:** change `OrderedPairedData.Add` to only narrow
  (`if (IsValid) IsValid = OrdinateValid(Count - 1);`), matching `Insert` on the same class and
  `Add`/`Insert` on the Uncertain twin.

## CONSISTENCY — `OrderedPairedData.LangSimplify` returns an alias of the receiver on its guard path, unlike its two siblings
- **Status (Numerics v2.2.0, corehydro Task 6): RESOLVED UPSTREAM AND PORTED.** The guarded Lang simplification now returns a clone, matching the value-returning corehydro API.

- **Where:** `Numerics/Data/Paired Data/OrderedPairedData.cs` @ 2a0357a,
  `LangSimplify(double tolerance, int lookAhead)` (line 1445), the
  `if (lookAhead <= 1 || tolerance <= 0) return this;` guard.
- **What:** `DouglasPeuckerSimplify` and `VisvaligamWhyattSimplify` both always return a freshly
  constructed `OrderedPairedData`. `LangSimplify`'s guard instead returns `this` -- the SAME object
  the caller already holds a reference to, not a copy -- so a caller that mutates the "simplified"
  result under a trivial `lookAhead`/`tolerance` is silently mutating the original curve too.
- **Port handling (a genuine port DECISION, no C# analogue is possible):** `lang_simplify()` in
  `ordered_paired_data.hpp` has a value-returning signature (`OrderedPairedData`, not a reference), so
  there is no C++ construct that aliases `*this` the way a C# reference-type return can --
  `return *this;` by value already copies. This port returns `clone()` instead, matching the OTHER
  two simplifiers' not-the-same-object contract, rather than fabricating aliasing behavior no other
  value-returning method here has. `core/tests/test_ordered_paired_data.cpp`'s
  `test_lang_simplify_guard` asserts the guarded return is content-equal to the original AND
  independently mutable (proving it is a distinct object) -- the only choice a value-returning API
  leaves open.
- **Suggested C# fix:** return a clone (e.g. `this.Clone()`) from the guard, matching
  `DouglasPeuckerSimplify`/`VisvaligamWhyattSimplify`'s contract.

## BUG — `LineSimplification.RamerDouglasPeucker`'s output parameter is cleared in one branch but appended-to in the other
- **Status (Numerics v2.2.0, corehydro Task 6): RESOLVED UPSTREAM AND PORTED.** The output is cleared before either branch, and corehydro ports the uniform contract.

- **Where:** `Numerics/Data/Paired Data/LineSimplification.cs` @ 2a0357a,
  `RamerDouglasPeucker(List<Ordinate>, double, ref List<Ordinate> output)` (line 33).
- **What:** the "keep both endpoints" branch (`dmax <= epsilon`) does
  `output.Clear(); output.Add(...); output.Add(...);` -- replacing whatever the caller passed in. The
  "recurse" branch (`dmax > epsilon`) does `output.AddRange(recResults1...); output.AddRange(
  recResults2);` (lines 59-64) -- APPENDING to whatever the caller passed in, with no `Clear()`
  first. For every call site actually reachable in this codebase the `ref` parameter is always a
  fresh, empty list at each call (including each recursive call), so the two behaviors happen to
  coincide; a caller handing a pre-populated list to the top-level call would see it replaced or
  appended-to depending purely on which branch the top-level recursion takes, which the caller cannot
  predict from the method's own signature.
- **Evidence:** direct inspection of both branches; not exercised by any upstream test with a
  non-empty pre-populated output list.
- **Port handling:** mirrored faithfully -- `ramer_douglas_peucker()` in
  `core/include/corehydro/numerics/data/paired_data/line_simplification.hpp` reproduces both shapes
  (`output.clear()` + two `push_back`s in the "keep both endpoints" branch;
  `output.insert(output.end(), ...)` with no clear in the "recurse" branch), documented in the file
  header as intentional (every reachable call site hands a fresh empty vector, so the asymmetry is
  currently invisible, but is preserved rather than normalized to "always clear first").
- **Suggested C# fix:** call `output.Clear()` unconditionally at the top of the method, before either
  branch, so the `ref` parameter's contract does not depend on which branch is taken.

## CONSISTENCY — two independent, incompatible `PerpendicularDistance` implementations in the Paired Data subsystem
- **Status (Numerics v2.2.0, corehydro Task 6): RESOLVED UPSTREAM AND PORTED.** The OrderedPairedData implementation now guards a zero-length base consistently, and corehydro adopts the guard.

- **Where:** `Numerics/Data/Paired Data/OrderedPairedData.cs` @ 2a0357a, private
  `PerpendicularDistance` (~lines 1376-1386, feeding `DouglasPeuckerReduction`) vs.
  `Numerics/Data/Paired Data/LineSimplification.cs`, `PerpendicularDistance` (line 84, feeding the
  free-function `RamerDouglasPeucker`).
- **What:** these are two entirely independent formulas for the same named quantity, both shipped in
  the same subsystem for two different Douglas-Peucker-family implementations. `OrderedPairedData`'s
  version is triangle-area-over-base (`|cross product| / |base|`) and has NO guard against a
  degenerate (zero-length) base segment -- a first/last pair that coincide divides `0.0/0.0`,
  yielding `NaN`. `LineSimplification`'s version normalizes the segment direction to a unit vector
  and explicitly guards the degenerate case with `if (mag > 0.0)`, falling back to the
  point-to-line-start distance when the segment has zero length -- this is exactly the case
  upstream's own `Test_EqualPoints` exercises for the free-function algorithm, but NOT for the
  class-method one.
- **Evidence:** direct inspection of both implementations; no test in either language constructs a
  first/last pair that coincide for `OrderedPairedData`'s own `DouglasPeuckerSimplify`, so the
  unguarded `NaN` path is unexercised on that side.
- **Port handling:** both formulas are transcribed independently and exactly as written --
  `OrderedPairedData::perpendicular_distance` (private, in `ordered_paired_data.hpp`) has no
  degenerate guard; `line_simplification::perpendicular_distance` (in `line_simplification.hpp`) has
  the `mag > 0.0` guard. Neither is "unified" into the other, since they are separate upstream
  algorithms for two different classes, documented cross-referentially in both file headers.
- **Suggested C# fix:** either add the same `mag > 0.0`-style degenerate guard to
  `OrderedPairedData.PerpendicularDistance`, or document why a degenerate first/last pair cannot occur
  at that call site (its only caller, `DouglasPeuckerReduction`, guards `firstPoint != lastPoint - 1`
  but not `Ordinates[firstPoint] != Ordinates[lastPoint]` when they are not the same index).

## CONSISTENCY — `UncertainOrdinate.operator==` compares X exactly, unlike `Ordinate`'s epsilon tolerance
- **Status (Numerics v2.2.0, corehydro Task 6): RESOLVED UPSTREAM AND PORTED.** Uncertain ordinate X equality now follows Ordinate's tolerance and rejects non-finite coordinates; corehydro matches it.

- **Where:** `Numerics/Data/Paired Data/UncertainOrdinate.cs` @ 2a0357a, `operator==` (line 266), vs.
  `Numerics/Data/Paired Data/Ordinate.cs`, `operator==` (line 317).
- **What:** `Ordinate.operator==` compares each coordinate with `Tools.DoubleMachineEpsilon` slack
  (see the NaN-compares-equal entry above for the consequence of that choice).
  `UncertainOrdinate.operator==` compares `X` with EXACT inequality (`left.X != right.X`) -- no
  epsilon at all -- before delegating `Y`-equality to the distribution's own comparison. Two X values
  that would compare equal under `Ordinate`'s rule (differing by less than machine epsilon) compare
  UNEQUAL here.
- **Evidence:** direct inspection of both operators; the inconsistency is between two classes in the
  same subsystem with the same conceptual "X coordinate," not an internal contradiction within either
  class alone.
- **Port handling:** transcribed exactly as written -- `operator==` for `UncertainOrdinate` in
  `uncertain_ordinate.hpp` uses `l.x != r.x` (no tolerance); `operator==` for `Ordinate` in
  `ordinate.hpp` uses the epsilon-tolerant comparison. Documented in `uncertain_ordinate.hpp`'s header
  as transcription note 3.
- **Suggested C# fix:** decide whether X-equality should be exact or tolerant across both classes, and
  make `UncertainOrdinate.operator==` consistent with `Ordinate.operator==`'s choice (or document why
  uncertain-Y ordinates need a stricter X test than certain ones).

## BUG — `UncertainOrderedPairedData.InsertRange` narrows `IsValid` using the constant insertion index instead of each newly-inserted position
- **Status (Numerics v2.2.0, corehydro Task 6): RESOLVED UPSTREAM AND PORTED.** InsertRange now validates each inserted index, and corehydro ports the corrected loop.

- **Where:** `Numerics/Data/Paired Data/UncertainOrderedPairedData.cs` @ 2a0357a,
  `InsertRange(int index, IList<UncertainOrdinate> items)` (~lines 716-731).
- **What:** after inserting `items.Count` new ordinates starting at `index`, the `IsValid`-narrowing
  loop calls `OrdinateValid(index)` -- the constant, FIRST inserted position -- on every one of its
  `items.Count` iterations, instead of `OrdinateValid(i)` for each newly-inserted position in turn.
  Only the first inserted ordinate's monotonicity is ever actually checked; the rest are inserted
  unchecked. This directly computes `_isValid`, a real externally-observable value (unlike
  `AddRange`'s analogous but inert `startIndex` off-by-one in the same class, which only ever
  feeds the severed `CollectionChanged` event).
- **Evidence:** direct inspection of the loop body (`for (int i = index; i <= index + items.Count -
  1; i++) { if (IsValid) { if (!OrdinateValid(index)) IsValid = false; } }` -- note
  `OrdinateValid(index)`, not `OrdinateValid(i)`).
- **Port handling:** mirrored faithfully -- `insert_range()` in
  `core/include/corehydro/numerics/data/paired_data/uncertain_ordered_paired_data.hpp` calls
  `ordinate_valid(index)` on every pass of its loop over `i`, not `ordinate_valid(i)`, with an inline
  comment marking it as an upstream defect with a real (not inert) consequence, ported exactly as C#
  wrote it rather than "fixed."
- **Suggested C# fix:** change `OrdinateValid(index)` to `OrdinateValid(i)` inside the loop, so every
  newly-inserted ordinate is actually validated against its own neighbors.

## BUG — `Statistics.RanksInPlace(double[], out double[] ties)` never records the trailing tie run's length
- **Status (Numerics v2.2.0, corehydro Task 1): RESOLVED UPSTREAM AND PORTED.** Trailing tie runs are now recorded and the dependent rank tests use full group sizes; corehydro ports both corrections.

- **Where:** `Numerics/Data/Statistics/Statistics.cs` @ 2a0357a,
  `RanksInPlace(double[] data, out double[] ties)` (line 674).
- **What:** the method sorts a working copy, walks it once tallying consecutive near-equal runs (tie
  test: `AlmostEquals(work[i], work[previousIndex], Tools.DoubleMachineEpsilon)`, i.e.
  `|work[i]-work[previousIndex]| <= DoubleMachineEpsilon` -- NOT exact equality, unlike the sibling
  no-`ties` overload of the same method), and writes each closed run's length into `ties[i - 1]`
  inside the loop's own `else` branch. After the loop ends, a final
  `RanksTies(ranks, index, previousIndex, work.Length)` call closes whatever run was still open --
  correctly averaging that run's ranks -- but this closing call is OUTSIDE the loop and never writes
  to `ties`. A tie run that ends at the very last element of `data` therefore has its rank-averaging
  applied correctly but its run length silently never recorded in `ties`, leaving that slot at its
  default `0`.
- **Evidence:** direct inspection of the loop structure -- `ties[i - 1] = t;` appears only inside the
  `for` loop's `else` branch, and the trailing `RanksTies(...)` call after the loop has no
  `ties`-writing counterpart.
- **Consequence downstream:** `ties` (a sparse "tie run length" array) feeds two hypothesis tests this
  port ships: `MannWhitneyTest`'s tie correction term `T` (`sum((ties[i]^3 - ties[i]) /
  (n*(n-1)))`) and `MannKendallTest`'s variance term `varS`
  (`sum(ties[i]*(ties[i]-1)*(2*ties[i]+5))`). Both under-correct whenever the input's LARGEST-valued
  elements are themselves tied, since that specific run is the one whose length silently drops out.
- **Port handling:** mirrored faithfully -- the tolerance-based `ranks_in_place(data, ties)` overload
  in `core/include/corehydro/numerics/data/statistics.hpp` reproduces all three fidelity points versus
  its own exact-equality sibling overload: the `kDoubleMachineEpsilon`-tolerant tie test, the sparse
  `ties` array indexed by run-closing position, and the never-written trailing run. Documented in the
  file header as "a genuine upstream defect... It MUST be reproduced (not 'fixed') because it is the
  input HypothesisTests' oracle-pinned callers were fit against."
  `numerics::data::hypothesis_tests::mann_whitney_test`/`mann_kendall_test` (in
  `numerics/data/hypothesis_tests.hpp`) consume it unchanged.
- **Suggested C# fix:** move the tie-length write out of the loop's `else` branch (or duplicate it
  after the final `RanksTies` call) so a trailing run's length is recorded like every other run's.

## RESOLVED IN v2.2.0 - `Statistics.ParallelMean` was not reproducible across machines
- **Status (Numerics v2.2.0, corehydro Task 14): RESOLVED UPSTREAM AND PORTED.** v2.2.0 uses deterministic mean reductions on the affected machine-learning paths, and corehydro pins their exact outputs.

- **Resolution:** v2.2.0 uses the sequential mean. CoreHydro now follows that implementation, so
  the RandomForest and k-NN mean columns are deterministic and can be pinned with the other
  prediction columns.

- **Where:** `Numerics/Data/Statistics/Statistics.cs` @ 2a0357a, `ParallelMean(IList<double>)`
  (line 143): `double sum = data.AsParallel().Sum(); return sum / data.Count;`.
- **What:** PLINQ splits the source across partitions, sums each independently, and adds the
  partial sums. Floating-point addition is not associative, so the result depends on how many
  partitions the runtime chooses -- which is a function of `Environment.ProcessorCount`. Two
  machines running the same build on the same data get different last bits. There is no
  `WithDegreeOfParallelism` or ordered-accumulation constraint to pin it.
- **Evidence (measured against the real library, this machine, `Environment.ProcessorCount = 10`,
  `new Random(42)` uniforms scaled to [0, 1000), ULP difference of `ParallelMean` against a serial
  left-to-right sum):**

  | n | 16 | 32 | 50 | 64 | 100 | 128 | 200 | 256 | 300 | 400 | 500 | 600 | 800 | 1000 | 100000 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | ULP | -1 | -1 | 0 | -1 | 1 | 2 | -1 | -1 | -3 | -4 | -5 | -7 | 0 | 5 | -29 |

  Note there is no safe small-`n` threshold: PLINQ already partitions at n = 16. `Statistics.Mean`
  (the serial overload) agrees with the serial sum exactly at every size, as expected.
- **Why it matters for this port:** two ported call sites read it, both the "mean" column of a
  prediction-interval table -- `RandomForest.Predict` (over `NumberOfTrees` tree predictions,
  default 1000) and `KNearestNeighbors.PredictionIntervals` (over `realizations` bootstrap
  predictions, default 1000). Every other column of both tables (`lower`/`median`/`upper`) comes
  from `Statistics.Percentile` on a sorted array and is exactly reproducible.
- **Current port handling:** `parallel_mean` follows v2.2.0 and sums sequentially. The affected
  prediction columns now use exact cross-language fixtures.
- **Suggested C# fix:** either sum serially (the arrays reaching this method are small enough that
  the parallel overhead is unlikely to pay for itself) or, if the parallelism is wanted, make the
  reduction deterministic -- fix the partition count and accumulate the partial sums in partition
  order, or use a compensated (Kahan/Neumaier) sum so the partition split stops mattering.

## RESOLVED IN v2.2.0 - `KNearestNeighbors.kNN` did not validate its query shape
- **Status (Numerics v2.2.0, corehydro Task 14): RESOLVED UPSTREAM AND PORTED.** v2.2.0 validates the query shape, and corehydro applies the same guard.

- **Resolution:** v2.2.0 compares the query column count with the training column count and returns
  null on either a narrow or wide mismatch. CoreHydro now applies the same guard.

- **Where:** `Numerics/Machine Learning/Supervised/KNearestNeighbors.cs` @ 2a0357a, the private
  `kNN(Matrix xTrain, Vector yTrain, Matrix xTest)` (line 243): `if (NumberOfFeatures !=
  xTrain.NumberOfColumns) return null!;`.
- **What:** `NumberOfFeatures` is defined as `X.NumberOfColumns` and `xTrain` is always
  `this.X`, so the condition is always false. The guard was clearly meant to check the TEST
  matrix -- which is what the sibling `kNNPredict` does correctly (`xTest.NumberOfColumns !=
  xTrain.NumberOfColumns`). So all three public `GetNeighbors` overloads accept any query shape.
- **What happens then:** `Tools.Distance(IList<double> x, IList<double> y)` loops over `x.Count`,
  the QUERY row. A query with FEWER columns than the training matrix therefore silently computes
  a partial-dimension distance and returns plausible-looking neighbors computed from a subset of
  the features; a query with MORE columns indexes past the end of each training row and throws
  `IndexOutOfRangeException` from inside the distance helper.
- **Current port handling:** both query-shape mismatches return an empty optional, matching
  v2.2.0. Tied distances use the training index as the secondary key.
- **Suggested C# fix:** `if (xTest.NumberOfColumns != xTrain.NumberOfColumns) return null!;`,
  matching `kNNPredict`.

## RESOLVED IN v2.2.0 - regression trees split pure nodes to singleton leaves
- **Status (Numerics v2.2.0, corehydro Task 14): RESOLVED UPSTREAM AND PORTED.** v2.2.0 stops regression growth at pure nodes, and corehydro ports the corrected tree construction.

- **Resolution:** v2.2.0 counts distinct responses in both modes. Pure regression nodes now become
  leaves. The port also carries the new index-range growth and exact sorted sweep.

- **Where:** `Numerics/Machine Learning/Supervised/DecisionTree.cs` @ 2a0357a, `GrowTree`.
- **What:** the stopping criteria are `bestIndex == -1 || depth >= MaxDepth || numberOfLabels <= 1
  || numberOfSamples < MinimumSplitSize`, and for regression `numberOfLabels` is set to
  `yTrain.Length` (the SAMPLE COUNT) rather than the distinct-value count. So the
  `numberOfLabels <= 1` test only fires on a one-row node, making it redundant with the
  `numberOfSamples < MinimumSplitSize` test at the default `MinimumSplitSize = 2`. Nor does the
  purity of a node stop it: `VarianceReduction` on a node whose responses are all equal returns
  `0 - 0 = 0`, which still beats `BestSplit`'s `double.MinValue` seed, so `bestIndex` is always
  set. The result is that a default regression tree keeps splitting until every leaf holds a
  single training observation -- it memorizes the training set.
- **Evidence (measured against the real library):** `new DecisionTree(x, y, 7).Train()` on twelve
  points whose responses are only two distinct values (six 10s at x = 1..6, six 100s at
  x = 100..105) builds a 23-node tree: the root splits at 6, and each side is then a
  right-leaning chain splitting off one point at a time (thresholds 1, 2, 3, 4, 5 and 100, 101,
  102, 103, 104), ending in twelve singleton leaves. A tree that stopped on purity would have two
  leaves. The full probe transcript is pinned in `core/tests/test_decision_tree.cpp`.
- **Consequence:** it is why upstream's own `Test_DecisionTree_Regression` asserts that the tree
  LOSES to a linear model, and why its remark says to "use a Random Forest to get better
  performance" -- bagging is what recovers the variance the unregularized tree throws away. A user
  reaching for a regression tree directly gets a memorizer unless they set `MinimumSplitSize` or
  `MaxDepth` themselves. Classification is unaffected: there `numberOfLabels` IS the distinct
  count, so a pure node stops.
- **Current port handling:** pure nodes stop, matching v2.2.0. The new golden tree structures,
  exact split oracle, and equal-key order are pinned in `test_decision_tree.cpp`.
- **Suggested C# fix:** for regression, stop on variance rather than on count -- either set
  `numberOfLabels` to the distinct count for both modes, or have `VarianceReduction` return
  `double.MinValue` when the parent variance is 0. Either changes fitted trees, so it needs
  re-pinned oracles.

## RESOLVED IN v2.2.0 - `GaussianMixtureModel.MStep` discarded covariance repair
- **Status (Numerics v2.2.0, corehydro Task 14): RESOLVED UPSTREAM AND PORTED.** v2.2.0 stores the repaired covariance, and corehydro verifies positive definiteness.

- **Resolution:** v2.2.0 assigns the repaired matrix back to the component covariance. CoreHydro
  does the same and checks the resulting component matrices with Cholesky factorization.

- **Where:** `Numerics/Machine Learning/Unsupervised/GaussianMixtureModel.cs` @ 2a0357a, the last
  line of `MStep()`: `MatrixRegularization.MakeSymmetricPositiveDefinite(Sigmas[k]);`.
- **What:** `MakeSymmetricPositiveDefinite` is `public static Matrix
  MakeSymmetricPositiveDefinite(Matrix M)` (`Mathematics/Linear Algebra/MatrixRegularization.cs`
  line 111) and is PURE -- it builds `S = 0.5 * (M + M.Transpose())`, clones it, adds a
  trace-scaled ridge, and RETURNS the clone. It never writes through its argument. The GMM
  discards the return value, so neither the symmetrization nor the ridge ever reaches
  `Sigmas[k]`, despite the four-line comment above the call explaining why they are needed.
- **What actually keeps the fit alive:** the diagonal floor a few lines earlier
  (`Sigmas[k][d, d] = Math.Max(Sigmas[k][d, d], 1E-6 * colVar)`), which is applied by assignment
  and does work. The M-step's covariance is also symmetric by construction, so the symmetrization
  has nothing to repair in practice; the missing piece is the off-diagonal ridge that would
  protect a near-singular component from failing Cholesky in the next E-step.
- **Current port handling:** the repaired matrix is assigned back, matching v2.2.0. Degenerate
  component tests require the stored covariances to remain positive definite.
- **Suggested C# fix:** `Sigmas[k] = MatrixRegularization.MakeSymmetricPositiveDefinite(Sigmas[k]);`
  — but note this CHANGES the fitted covariances (and therefore every downstream oracle,
  including `HypothesisTests.UnimodalityTest`'s p-values), so it needs re-pinned test literals.

## RESOLVED IN v2.2.0 - `GaussianMixtureModel.LogLikelihood` omitted the normalizing constant
- **Status (Numerics v2.2.0, corehydro Task 14): RESOLVED UPSTREAM AND PORTED.** v2.2.0 reports the normalized log likelihood at every iteration, and corehydro fixtures were re-pinned.

- **Resolution:** v2.2.0 reports the full normalized log likelihood and retains the value from
  every E-step, including an iteration-capped run. CoreHydro fixtures were re-pinned accordingly.

- **Where:** `Numerics/Machine Learning/Unsupervised/GaussianMixtureModel.cs` @ 2a0357a,
  `EStep()`: `LikelihoodMatrix[i, k] = -0.5 * (sum + logDet[k]) + Math.Log(Weights[k]);`.
- **What:** the multivariate normal log density is `-0.5 * (D*log(2*pi) + logDet(Sigma) +
  quadform)`. The `D*log(2*pi)` term is missing, so the accumulated `LogLikelihood` is short of
  the true mixture log-likelihood by exactly `n * D/2 * log(2*pi)`.
- **Evidence (measured):** a one-component fit on the 150 iris sepal-length values reports
  `LogLikelihood = -46.198986426940849`; the properly normalized Gaussian log-likelihood at the
  same fitted mean and variance is `-184.03976640764171`. The difference is
  `150 * 0.5 * log(2*pi) = 137.8407...` to the last bit.
- **Impact:** none on the fit (a constant offset cannot change which parameters maximize EM) and
  none on the one upstream consumer: `HypothesisTests.UnimodalityTest` forms
  `2 * (logLH2 - logLH1)` over two fits of the SAME sample, so the constant cancels exactly. It
  does matter to a user treating `LogLikelihood` as a comparable model-selection score across
  datasets of different size or dimension, or feeding it to AIC/BIC.
- **Current port handling:** the full normalized value is reported, matching v2.2.0. The iris and
  one-component values are pinned in C++ and cross-language fixtures.
- **Suggested C# fix:** subtract `0.5 * Dimension * Math.Log(2 * Math.PI)` in the E-step. Every
  `LogLikelihood` oracle would move by a known constant; the unimodality p-values would not.

## RESOLVED IN v2.2.0 - `KMeans` with `k = 1` reported an initializer as the mean
- **Status (Numerics v2.2.0, corehydro Task 14): RESOLVED UPSTREAM AND PORTED.** v2.2.0 computes centroids before the first convergence exit, and corehydro ports the corrected ordering.

- **Resolution:** v2.2.0 computes centroids before the first-iteration convergence exit. It also
  validates the cluster count and relocates empty clusters. CoreHydro ports all three changes.

- **Where:** `Numerics/Machine Learning/Unsupervised/KMeans.cs` @ 2a0357a, `Train(int seed, bool
  kMeansPlusPlus)`.
- **What:** `Labels` is zero-initialized by the constructor, and `Train` runs the E-step, compares
  the new labels against the old ones, and `break`s BEFORE the M-step when nothing changed. With
  `k = 1` every point is assigned label 0 on the first E-step, which already matches the
  zero-initialized array, so the loop exits on iteration 1 having never computed a centroid. The
  reported `Means[0, *]` is whatever the initializer picked -- with k-means++ that is one randomly
  chosen DATA POINT, not the mean of the data.
- **Evidence (measured against the real library):** `new KMeans(new double[] {1, 2, 3, 10, 11,
  12}, 1)` then `Train(7)` reports `Means[0, 0] = 10` and `Iterations = 1`. The sample mean is
  6.5. The same input at `k = 2` converges correctly (`Means = {11, 2}`, `Iterations = 2`), so the
  defect is specific to the single-cluster case.
- **Related, and NOT a defect:** for `k > 1` the same break-before-M-step ordering means a
  converged fit's `Means` are one M-step behind its `Labels`. That is harmless -- convergence is
  defined as "the E-step changed nothing", so recomputing the centroids from the final labels
  reproduces the reported means exactly (pinned in `test_k_means.cpp`). Only `k = 1` degenerates,
  because there the E-step can never change anything.
- **Current port handling:** the centroid is computed before the first convergence exit, matching
  v2.2.0. The one-cluster sample mean is pinned in C++, R, and Python tests.
- **Suggested C# fix:** initialize `Labels` to `-1` rather than 0, so the first E-step always
  counts as a change; or run one M-step unconditionally before the convergence test.

## RESOLVED IN v2.2.0 - Jenks failed internally when all values were identical
- **Status (Numerics v2.2.0, corehydro Task 14): RESOLVED UPSTREAM AND PORTED.** v2.2.0 rejects multi-class samples without two distinct values, and corehydro matches the validation.

- **Resolution:** v2.2.0 rejects a multi-class request when the sample has fewer than two distinct
  values, while retaining the valid one-class fit. CoreHydro now reports the same input error.

- **Where:** `Numerics/Machine Learning/Unsupervised/JenksNaturalBreaks.cs` @ 2a0357a,
  `Estimate()` (the cluster-construction block at the end) into
  `Support/JenksCluster.cs`'s constructor.
- **What:** With all values equal, every candidate split has variance 0, so the dynamic program's
  `>=` update leaves `lowerClassLimits[l, j]` at its smallest recorded start index. Walking the
  limits back then produces `kclass[0] = lowerClassLimits[k, 2] - 2 = -1`, and
  `new JenksCluster(SortedData, 0, -1)` immediately evaluates `data[endIndex]` = `data[-1]`.
- **Evidence (measured against the real library):** `new JenksNaturalBreaks(new double[20] filled
  with 3.5, 3)` throws `IndexOutOfRangeException: Index was outside the bounds of the array.` The
  constructor's four documented guards (null, empty, `k <= 0`, `k > n`) all pass, so the failure
  surfaces from inside the fitted algorithm rather than from validation.
- **Note on scope:** this is the degenerate case only. Heavily tied data is fine -- upstream's own
  7,889-value test dataset contains long runs of exact zeros and all three of its 5/7/9-class
  oracles reproduce.
- **Current port handling:** a multi-class all-identical sample is rejected before fitting,
  matching v2.2.0. The one-class form remains valid.
- **Suggested C# fix:** detect `SortedData[0] == SortedData[^1]` (or a variance of 0) up front and
  either return a single-class fit or throw a described `ArgumentException`, rather than letting a
  negative index reach `JenksCluster`.

## CONSISTENCY — `TimeSeries.CumulativeSum` silently drops the series' time interval
- **Status (Numerics v2.2.0, corehydro Task 6): RESOLVED UPSTREAM AND PORTED.** CumulativeSum now preserves the source interval, and corehydro ports and tests that behavior.

- **Where:** `Numerics/Data/Time Series/TimeSeries.cs` @ 2a0357a, `CumulativeSum()` (line 476).
- **What:** Every other method that returns a new series builds it with `new TimeSeries(TimeInterval)`.
  This one builds `new TimeSeries()`, whose field initializer is `TimeInterval.OneDay`, so the
  result claims a daily interval no matter what the source had. The ordinate DATES are copied
  intact, so the returned object is internally inconsistent: monthly dates labelled as daily.
- **Evidence (measured against the real library):** a `OneMonth` series of `{1, 2, 3}` returns a
  cumulative sum whose `TimeInterval` is `OneDay`. The values and dates are otherwise correct.
- **Consequence:** anything downstream that branches on the interval sees the wrong one. Within
  Numerics itself the only such consumer is `ConvertTimeInterval`, so a caller who cumulates and
  then converts gets a conversion computed from a 24-hour step.
- **Port handling:** mirrored, with the oddity named in the method's own comment and pinned by
  `test_time_series_container.cpp` (`test_cumulative` asserts the result reports `OneDay` while the
  source still reports `OneMonth`).
- **Suggested C# fix:** `new TimeSeries(TimeInterval)`, matching every sibling.

## ROBUSTNESS — three `TimeSeries` indexed math overloads reach through an index their own guard rejected
- **Status (Numerics v2.2.0, corehydro Task 6): RESOLVED UPSTREAM AND PORTED.** The indexed overloads now skip rejected indexes safely, and corehydro ports the guards.

- **Where:** `Numerics/Data/Time Series/TimeSeries.cs` @ 2a0357a: `LogTransform(IList<int>, double)`
  (line 410), `Inverse(IList<int>)` (line 461), and `InterpolateMissingData(int, IList<int>)`
  (line 617).
- **What:** The indexed math overloads share one shape -- `if (indexes[i] >= 0 && indexes[i] <
  Count && <condition>) { ... }` -- and the seven that stop there SKIP an out-of-range index
  silently. These three do not. `LogTransform` and `Inverse` add an `else` (or `else if`) that
  writes or reads `this[indexes[i]]` with NO bounds check, so an out-of-range entry raises
  `ArgumentOutOfRangeException` from the indexer. `InterpolateMissingData`'s extrapolation branch
  reads `this[idx - 2]` with no `idx >= 2` guard, which its own non-indexed twin (line 596) DOES
  have, so passing index 1 reads position -1.
- **Evidence (measured against the real library), on a 3-ordinate series:**
  `Add(5, new[]{7})` returns normally having done nothing; `LogTransform(new[]{7})` and
  `Inverse(new[]{7})` both throw `ArgumentOutOfRangeException`; and
  `InterpolateMissingData(1, new[]{1})` on `{1, NaN, NaN}` throws the same.
- **Consequence:** whether an out-of-range index is ignored or fatal depends on which of the ten
  sibling methods you call, which is not a contract a caller can guess.
- **Port handling:** mirrored. Reading position -1 is undefined behaviour in C++, not an exception,
  so the three sites carry an explicit bounds check that throws `std::out_of_range` at exactly the
  point the C# indexer would; the other seven keep skipping. `test_time_series_container.cpp` pins
  both behaviours side by side.
- **Suggested C# fix:** give the three methods the same guard their siblings have (and give the
  indexed `InterpolateMissingData` the `idx >= 2` check its twin already has).

## COSMETIC — `TimeSeries.MovingAverage` / `MovingSum` swap their `ArgumentException` arguments
- **Status (Numerics v2.2.0, corehydro Task 6): RESOLVED UPSTREAM AND PORTED.** v2.2.0 corrects the ArgumentException argument order, and corehydro carries the corrected metadata.

- **Where:** `Numerics/Data/Time Series/TimeSeries.cs` @ 2a0357a, `MovingAverage` (line 955) and
  `MovingSum` (line 998).
- **What:** Both write `throw new ArgumentException(nameof(period), "The period must be less than
  the length of the time-series.")`. `ArgumentException(string message, string paramName)` takes
  the MESSAGE first, so the parameter name becomes the message and the message becomes the
  parameter name.
- **Evidence (measured against the real library):** calling `MovingAverage(3)` on a 3-ordinate
  series raises `ArgumentException: period (Parameter 'The period must be less than the length of
  the time-series.')`.
- **Note:** the guard itself is `period >= Count`, not `period > Count`, so a window exactly as
  long as the series is rejected rather than producing the single full-series value. That is
  deliberate enough (a one-point output is rarely wanted) that it is recorded here rather than
  filed as a bug, but it IS the boundary a caller has to know.
- **Port handling:** the port throws `std::invalid_argument` carrying the descriptive message and
  keeps the `>=` boundary; `test_time_series_container.cpp` pins the boundary.
- **Suggested C# fix:** swap the two arguments.


## CONSISTENCY (not a port defect) — MultivariateStudentT's CDF at dimension >= 3 is clock-seeded and not reproducible
- **Status (Numerics v2.2.0, corehydro Task 2): RESOLVED UPSTREAM AND PORTED.** The internal MVN lattice generator now defaults to the documented seed 12345 and is publicly replaceable; corehydro exposes the matching seed in the shared multivariate specification.

- **Where:** `Numerics/Distributions/Multivariate/MultivariateStudentT.cs`, `CDF()`;
  `core/include/corehydro/numerics/distributions/multivariate/multivariate_student_t.hpp:23-38`.
- **What:** for dimension 1-2, `CDF()` is closed-form (dim 1 delegates to the univariate StudentT
  CDF; dim 2 runs the stratified mixture below over `MultivariateNormal::cdf()` calls that are
  themselves closed-form Drezner/Genz bivariate evaluations) and is fully bit-reproducible. For
  dimension >= 2, `CDF()` runs a deterministic K=200 stratified-quantile chi-square(v) mixture,
  but at dimension >= 3 each of the 200 inner `MultivariateNormal.CDF()` calls invokes the
  seeded Genz-Bretz quasi-Monte-Carlo integrator, and the `MultivariateNormal` instance
  `MultivariateStudentT` builds internally is never given an explicit seed (`_MVNUNI = new
  MersenneTwister()` in C#, mirrored by `make_clock_seeded()` in the port). So the MVT CDF at
  dimension >= 3 is not reproducible run to run in either language, independent of any seed the
  caller supplies to the outer `MultivariateStudentT`/`MultivariateDistribution` object.
- **Port handling:** mirrored faithfully; `mvdist_student_t()` in R and Python (`corehydror/R/
  mvdist.R`, `corehydropy/src/corehydropy/mvdist.py`) has no `seed` parameter, unlike
  `mvdist_normal()`, which does expose one because `MultivariateNormal`'s own Genz integrator is
  genuinely seedable. `mvdist_random()` draws from each family's own seeded Mersenne Twister stream
  and is unaffected by this limitation.
- **Suggested action:** none — this is an upstream design property (a class-internal
  `MultivariateNormal` with no seed setter exposed), not something the port introduced or could fix
  without diverging from C#.


## COSMETIC — `Test_GeneralizedLinearModel.cs`'s commented-out `Summary()` transcripts are stale
- **Status (Numerics v2.2.0, corehydro Task 14): RESOLVED UPSTREAM AND PORTED.** The transcripts were refreshed and the information criteria are now asserted; corehydro's GLM goldens reproduce them.

- **Where:** `Numerics/Test_Numerics/Machine Learning/Supervised/Test_GeneralizedLinearModel.cs`
  @ 2a0357a, the `/* ... */` blocks after each test's `Debug.WriteLine(summary[i])` loop.
- **What:** each test ends with a commented-out copy of the summary table the model used to
  print. For `Test_SimpleLinearRegression` that block reads `AIC: 71.1801  AICc: 71.2453
  BIC: 77.6423`. The shipped library returns `343.25605266374168`, `343.32127005504606` and
  `349.71826989745085` for that exact fit -- 272.08 higher. Nothing fails, because the block is a
  comment and the test never asserts AIC for the identity link (only `Test_Log`, `Test_Logistic`,
  `Test_Probit` and `Test_LogLog` do, and those four are current).
- **How it was found:** the port reproduced the shipped library's values to all 17 digits, and the
  transcript was mistakenly used as an oracle while writing `test_generalized_linear_model.cpp`;
  probing the real library settled it. The parameters and standard errors in the same blocks ARE
  current, which is what makes the stale AIC line easy to trust.
- **Port handling:** none needed -- the port matches the library exactly. The ctest pins the
  measured values and says in place why the transcript must not be used.
- **Lesson worth carrying:** in this corpus, only ASSERTED values in a `[TestMethod]` are oracles.
  A commented-out `Debug.WriteLine` transcript has nothing keeping it honest.
- **Suggested C# fix:** refresh or delete the stale block.


## ROBUSTNESS — DIC / WAIC parallel-reduction non-reproducibility (related to the resolved BCa reduction finding)
- **Status (RMC-BestFit v2.0.1, corehydro v0.15.0): RESOLVED UPSTREAM AND PORTED.** `BayesianAnalysis.ComputeDIC` and `ComputeWAIC` now store per-draw/per-observation terms in indexed arrays and reduce sequentially in index order, making DIC and WAIC deterministic run to run.

- **Where:** `RMC.BestFit`'s `BayesianAnalysis.ComputeDIC` and `ComputeWAIC`.
- **What:** like the BCa acceleration constant, DIC and WAIC parallel reductions over posterior
  draws used `Tools.ParallelAdd`, making the last bits nondeterministic C#-to-C# run to run.
- **Port handling:** C++ already used serial index-order reductions; both languages now agree
  deterministically.


## BUG — SetLowOutliersFromMGBT leaves plotting positions stale, so a headless Bulletin 17C fit over a censored record throws
- **Status (RMC-BestFit v2.0.1, corehydro v0.15.0): RESOLVED UPSTREAM AND PORTED.** `DataFrame.SetLowOutliersFromMGBT()`, `SetLowOutliersFromThreshold()`, and `ClearLowOutliers()` now refresh plotting positions via `RecalculatePlottingPositionsAfterEdit()` directly instead of relying on GUI `INotifyPropertyChanged` cascades, and `DataFrame.BootstrapDataFrame()` calls `CalculatePlottingPositions()` unconditionally after `ProcessThresholdSeries()`.

- **Where:** `RMC.BestFit/Models/DataFrame/DataFrame.cs`, `SetLowOutliersFromMGBT()` and
  `SetLowOutliersFromThreshold()`; consumed by `GetNonparametricMomentsROS()` and
  `Bulletin17CDistribution.ComputeDefaultInitials()`.
- **What:** both public low-outlier setters previously changed `IsLowOutlier` flags without
  recomputing Hirsch-Stedinger plotting positions, causing headless callers to hit `+Inf` normal
  quantiles in ROS imputation.


## ROBUSTNESS (not a port defect) — the over-identified GMM J-statistic inverts a matrix that is singular by construction, so it does not reproduce C#-vs-C++
- **Status (RMC-BestFit v2.0.1, corehydro v0.15.0): RESOLVED UPSTREAM AND PORTED.** `GeneralizedMethodOfMoments` now removes `GetMomentResidualCovariance` / `V.Inverse()`, stores the unpenalized completed-weighting objective `g' W g`, computes Hansen's `J = n * g' W g` and its chi-squared p-value for unpenalized over-identified `TwoStep`/`Iterative` fits, and reports `NaN` for just-identified, penalized, or `OneStep` fits (resolving RMC-BestFit #18). `fixtures/callback/gmm.json` (`over_identified_three_moments`) now pins both `j_stat` and `j_stat_pval` to `rel 1e-7` across all four runners.

- **Where:** `RMC.BestFit/Estimation/GeneralizedMethodOfMoments.cs`, `PostProcess`.
- **What:** previously computed `g' V^-1 g` by inverting the rank-(q-p) matrix `V = S - D(D'S^-1 D)^-1 D'`,
  amplifying optimizer stopping tolerances into arbitrary noise across runtimes and optimizers.


## COSMETIC — `DataFrame.LinearTrendTest` computes a dead local and duplicates the expression, and does not call the identical `HypothesisTests.LinearTrendTest`
- **Status (RMC-BestFit v2.0.1, corehydro v0.15.0): RESOLVED UPSTREAM AND PORTED.** `DataFrame.LinearTrendTest` now delegates directly to `HypothesisTests.LinearTrendTest(indexes, values)`, removing the duplicated regression/Student-t body and unused local `d`.

- **Where:** `RMC.BestFit/src/RMC.BestFit/Models/DataFrame/DataFrame.cs`, `LinearTrendTest`.


## BUG — `PointProcessModel`'s seasonal day-of-year list is date-sorted while the likelihood pairs it positionally with an unsorted series
- **Status (RMC-BestFit v2.0.1, corehydro v0.15.0): RESOLVED UPSTREAM AND PORTED.** `PointProcessModel.SetAMSData()` now computes each ordinate's block day directly in `ExactSeries` order via `GetBlockDay(...)` rather than extracting days from a date-sorted shifted `TimeSeries`, eliminating the positional mismatch on unsorted water-year records.

- **Where:** `RMC-BestFit/src/RMC.BestFit/Models/UnivariateDistribution/PointProcessModel.cs`,
  `SetAMSData()`.


## ROBUSTNESS — NoncentralT moments use AdaptiveGaussKronrod (heavy) with no analytic fallback
- **Status (Numerics v2.3.0 @ f97fb00, corehydro v0.16.0): RESOLVED UPSTREAM AND PORTED.** `NoncentralT.cs` (L135–236) now computes `Mean`, `StandardDeviation`, `Skewness` (for `nu > 3`), and `Kurtosis` (for `nu > 4`) in closed form via `Gamma.RatioHalf((v - 1) / 2)`, removing `CentralMoments` / `AdaptiveGaussKronrod` integration from all moment getters. Ported in `core/include/corehydro/numerics/distributions/noncentral_t.hpp`; regression coverage in `fixtures/distributions/univariate/noncentral_t_v230.json` and `core/tests/test_numerics_v230_univariate_b.cpp`.

- **Where:** `Numerics/Distributions/Univariate/NoncentralT.cs`, `Skewness`/`Kurtosis` via
  `CentralMoments`.
- **What:** not a bug, but the moments are pure numerical integration; for large `|λ|` with small
  `ν` the tails are heavy and integration is delicate.
- **Port handling:** the C++ uses a composite Gauss-Legendre quadrature (documented as accurate only
  near-symmetric until it is switched to the now-ported AGK). Only a limitation on the C++ side.
- **Suggested action:** none for C#; noted for context.


## COSMETIC — `Interpolater.cs` `deltaStart = Math.Min(1, ...)`
- **Status (Numerics v2.3.0 @ f97fb00, corehydro v0.16.0): RESOLVED UPSTREAM AND PORTED.** `Numerics/Data/Interpolation/Support/Interpolater.cs` (L49) changed `Math.Min(1, ...)` to `deltaStart = Math.Max(1, (int)Math.Pow((double)Count, 0.25));`. Ported in `core/include/corehydro/numerics/data/interpolation/interpolater.hpp:54`; regression coverage in `core/tests/test_numerics_v230_timeseries_paired.cpp`.

(Split out of `COSMETIC — dead variables / heritage artifacts (remaining open items)`; the harmless
member-field-initializer bullet remains in the open log.)

- `Numerics/Data/Interpolation/Support/Interpolater.cs`: `deltaStart = Math.Min(1,
  (int)Math.Pow(Count, 0.25))` always evaluates to `1` for any `Count >= 2` (`Math.Pow(2, 0.25)`
  already truncates to `>= 1`, and `Math.Min` caps at `1`), so the "correlated" hunt-vs-bisection
  search heuristic's tolerance is effectively a hardcoded `1`, not scaled with the table size as
  the formula suggests. Ported verbatim (see `core/include/corehydro/numerics/data/interpolation/interpolater.hpp`).
  **Still open** at `7e8e8d1` (line unchanged across the v2.2.0 range).


## PARTIALLY RESOLVED — SNIS sorts resampling by `Fitness`, not `Weight`; v2.2.0 makes tied fitness stable
- **Status (Numerics v2.3.0 @ f97fb00, corehydro v0.16.0): RESOLVED UPSTREAM AND PORTED.** `Numerics/Sampling/MCMC/SNIS.cs` (L159–232) now sorts by normalized posterior weight (`OrderBy(x => x.Weight)`), adds the `-logPrior` importance correction for non-uniform priors without an importance distribution, tracks `MAP` on finite `Fitness`, validates finite weight normalization, and replaces unclamped `Search.Sequential` with a forward monotonic scan clamped to `Iterations - 1`. Ported in `core/include/corehydro/numerics/sampling/mcmc/snis.hpp`; regression coverage in `fixtures/callback/mcmc_v230.json`, `fixtures/sampling/mcmc/snis_v230.json`, and `core/tests/test_numerics_v230_sampling.cpp`.

- **Where:** `Numerics/Sampling/MCMC/SNIS.cs`, `Sample()`:
  `MarkovChains[0] = MarkovChains[0].OrderBy(x => x.Fitness).ToList();` and the CDF construction
  loop immediately below it. Before v2.2.0 this was the unstable `List<T>.Sort` equivalent.
- **What:** two related issues at the same call site.
  1. **Sort key mismatch.** The line directly above the sort reads `// Sort list in ascending
     order of posterior weights`, and the very next lines build a CDF by accumulating
     `Math.Max(0.0, MarkovChains[0][i].Weight)` -- i.e. the algorithm's intent, and its
     correctness, depend on the list being sorted by `Weight` (the just-computed normalized
     posterior weight). The comparator actually sorts by `Fitness` (the raw, un-normalized
     log-likelihood/importance weight computed earlier in `Sample()`). For **naive Monte Carlo**
     (no importance distribution supplied), `Weight` and `Fitness` are numerically identical at
     the point of the sort (`weight = logLH` with no `mvn.LogPDF` correction), so this is
     unobservable. **With** an importance distribution (`Weight = Fitness -
     mvn.LogPDF(parameters)`), the two orderings genuinely differ -- the CDF is still
     mathematically valid either way (both `Sort` and the CDF loop iterate the SAME sorted list,
     so `Search.Sequential`'s binary-search precondition -- an ascending CDF -- still holds
     regardless of which key produced the ordering), but the specific `Output[0][i]` a given
     `rndOut[i]` plotting position resolves to differs from what sorting by `Weight` would
     produce.
  2. **Sort-tie instability (resolved in v2.2.0).** Before v2.2.0, `List<T>.Sort` was an
     unstable introspective sort. Any model
     with a non-trivial fraction of `-Infinity`-fitness draws (common for a naive/wide-prior SNIS
     configuration, since `LogLikelihood` easily underflows for implausible parameter draws) has
     MANY tied elements at the bottom of the sort. An unstable sort is free to place those tied
     elements in ANY relative order -- which specific `-Infinity` draw lands at output index 0 vs.
     1 vs. ... is not determined by the algorithm's contract, only by the sort implementation's
     internal pivot/partition choices.
- **Historical evidence (reproduced against the pre-v2.2.0 C# library):** the `fixtures/sampling/mcmc/snis.json`
  fixture's first authoring attempt anchored `chain_value` digest assertions to
  `MarkovChains[0]` indices `[0, 1, 2, 3, 4]` (the natural "first few" choice, matching every
  other MCMC fixture's convention). Every one of those `chain_value` assertions FAILED to
  reproduce against this port's `std::stable_sort`-based C++ (`ctest`'s `test_fixtures`), while
  the corresponding `chain_fitness` assertions (`-Infinity == -Infinity`, order-insensitive by
  construction) PASSED. The `normal_short_exact` case (100 naive-Monte-Carlo draws, wide Uniform
  priors from `Normal().GetParameterConstraints`) has 12 of 100 draws at exactly `-Infinity`
  fitness; the `normal_rstan` case (100000 draws, `Initialize = MAP` concentrating the importance
  distribution near the posterior mode) has only 3 of 100000. Re-anchoring the digest to the
  UNTIED, strictly-monotonic-fitness tail (the top 5 indices of each sorted list) reproduces
  cleanly (`normal_rstan` chain companions to ~1e-8 relative via the MAP/DE/Hessian path, per the
  usual P3.5 tolerance policy; `normal_short_exact`'s naive-Monte-Carlo companions to ~1e-15
  relative).
- **Port handling:** the remaining sort-key mismatch is mirrored faithfully: `snis.hpp`'s
  `sample()` sorts
  by `.fitness` (not `.weight`), exactly matching the C# comparator's actual (not commented)
  behavior, using `std::stable_sort`. Numerics v2.2.0 replaced `List<T>.Sort` with stable
  `OrderBy(x => x.Fitness)`, so both languages now preserve original draw order within tied
  fitness runs. The prior cross-runtime draw-index hazard is closed.
- **Suggested C# fix:** for the remaining sort-key mismatch, either fix the comment to describe
  what the code does (sort by
  `Fitness`) or change the comparator to `x.Weight.CompareTo(y.Weight)` to match the comment and
  the CDF loop's own variable name -- these are NOT equivalent when an importance distribution is
  supplied, so this is a real behavioral choice, not just a comment fix, and should be resolved
  with the library's intent for how the resampled `Output` list should be ordered and weighted.


## CONSISTENCY — `UncertainOrdinate.OrdinateValid` probes the mean while `OrdinateErrors` probes the median, so a curve can be reported invalid with no matching error message
- **Status (Numerics v2.3.0 @ f97fb00, corehydro v0.16.0): RESOLVED UPSTREAM AND PORTED.** `Numerics/Data/Paired Data/UncertainOrdinate.cs` (L202–205, L239) switched `OrdinateErrors` to probe the mean (`GetOrdinate()`) instead of the median (`GetOrdinate(0.5d)`), matching `OrdinateValid` so every invalid pair reports a corresponding diagnostic message. Ported in `core/include/corehydro/numerics/data/paired_data/uncertain_ordinate.hpp`; regression coverage in `core/tests/test_numerics_v230_timeseries_paired.cpp`.

- **v2.2.0 status:** still open. The release aligns X equality and documents this probe asymmetry but retains mean in validation and median in diagnostics.
- **Where:** `Numerics/Data/Paired Data/UncertainOrdinate.cs` @ 2a0357a, `OrdinateValid` (line 153)
  vs. `OrdinateErrors` (line 193).
- **What:** both methods probe the same three points along each ordinate's Y distribution --
  `minPercentile`, a central-tendency point, and `1 - minPercentile` -- to decide whether one ordinate
  is a valid monotonic successor/predecessor of another. `OrdinateValid`'s central probe is the MEAN
  (`GetOrdinate()`, no argument, line 173); `OrdinateErrors`'s is the MEDIAN (`GetOrdinate(0.5d)`,
  line 226). For a skewed Y distribution the mean and median differ, so a pair of ordinates can fail
  `OrdinateValid`'s mean probe (making the collection's `IsValid` false) while `OrdinateErrors`'s
  median probe passes cleanly -- the diagnostic method silently omits the very error that made the
  collection invalid.
- **Evidence:** direct inspection of both methods; `minPercentile` is `0.05` when the distribution
  type is `PertPercentile`/`PertPercentileZ`, `1e-5` otherwise, identically in both methods, so the
  mismatch is specifically the mean-vs-median choice, not the tail percentiles.
- **Port handling:** both probe sets are transcribed exactly as written --
  `UncertainOrdinate::ordinate_valid` (in
  `core/include/corehydro/numerics/data/paired_data/uncertain_ordinate.hpp`) calls `get_ordinate()`
  (mean) at the central probe; `ordinate_errors` calls `get_ordinate(0.5)` (median) at the same
  position. Documented in the file header as "a real, upstream mismatch, not a transcription slip."
- **Suggested C# fix:** use the same central-tendency probe (mean or median, whichever is intended) in
  both methods, so `GetErrors()` always explains every case where `IsValid` is false.


## Audit pass sync candidates — `Numerics v2.3.0` (`f97fb00`) batch resolution
- **Status (Numerics v2.3.0 @ f97fb00, corehydro v0.16.0): RESOLVED UPSTREAM AND PORTED.** All upstream bugs present at `Numerics v2.2.0` (`7e8e8d1`) and listed under `"Already fixed upstream in Numerics v2.3.0 (sync candidates)"` in `docs/upstream-csharp-issues.md` landed in corehydro `v0.16.0`, with regression coverage across `core/tests/test_numerics_v230_*.cpp` and the 20 new `v2.3.0` cross-language fixtures validated by `tools/verify_oracles.py`.

- **Retired batch summary:** `HypothesisTests.FtestModels` (wrong df & doubled 1-sided p-value) &
  `EqualVarianceTtest` (`N1 == 1` / `N2 == 1`); `SNIS` (unclamped `Search`, `MAP` maximizing
  `Weight` instead of `Fitness`, sort key); `SingularValueDecomposition.Solve(Matrix)` & 0x0 guard;
  `LUDecomposition.Solve(Matrix)` & square check; `Bisection` bracket reset; `GradientDescent` &
  `ADAM` analytic gradient scaling in `Maximize()`; `AugmentedLagrange` PHR penalty & feasible best
  tracking; `MLSL` (`rk` formula) & `MultiStart` budget/cancel handling; `Gamma.Incomplete` Hill
  series; `Fourier.Autocorrelation` zero-padding; `MCMCDiagnostics.EffectiveSampleSize` lag column;
  `MCMCSampler` `_mapSuccessful` reset; `AMHCopula` `theta = 0/1`; `Normal.ConditionalMoments`
  infinite bounds; `TimeSeries.CustomYearSeries(startMonth)` & `ConvertTimeInterval` trailing
  bucket; `GaussianMixtureModel.MStep` mean/covariance ordering; `NUTS` gradient-length guard;
  `BoxCox`/`YeoJohnson` `LogSqrt2PI`; `LinearRegression.PredictionIntervals` leverage;
  `Histogram.Median` odd-`n`; `RungeKutta` step-growth & tableaux; `TrapezoidalRule`/`SimpsonsRule`/
  `MonteCarloIntegration`/`Miser` status & budget; `Matrix.IsSymmetric` `NaN`; and boundary/overflow
  fixes across `StudentT`, `NoncentralT`, `Poisson`, `ChiSquared`, `Rayleigh`, `InverseChiSquared`,
  `InverseGamma`, `Binomial`, `Uniform`, `TruncatedNormal`, `VonMises.MLE`, `GEV` L-moments,
  `Geometric`, `UniformDiscrete`, `Clayton(0 / -0.5)`, and `Frank(0)`.


## BUG (port surface, resolved) — `fit_mle()` / `fit_map()` on a `model_bivariate()` Archimedean copula returns a wrong answer under the default optimizer
- **Status (corehydro post-v0.16.0, PR 3): RESOLVED ON THE PORT SURFACE.** Both `corehydror/R/fit.R` and `corehydropy/src/corehydropy/fit.py` changed the `fit_mle()` and `fit_map()` `optimizer` default to `NULL` / `None`, automatically resolving to `"DifferentialEvolution"` for `model_bivariate()` models with an Archimedean copula (`Clayton`, `Gumbel`, `Joe`, `Frank`, `AliMikhailHaq`) and `"NelderMead"` otherwise. Callers can still pass an explicit `optimizer` override, and C++ `initial_value_for` remains a faithful port of C# `InitialValueFor`. Regression coverage lives in `corehydropy/tests/test_v016_binding_bugs.py` and the companion R test suite in `corehydror/tests/testthat/`.

- **Where:** `corehydror/R/fit.R` and `corehydropy/src/corehydropy/fit.py` (the `optimizer`
  default, NelderMead), over
  `core/include/corehydro/models/bivariate_distribution/bivariate_distribution.hpp:581-585`
  (`initial_value_for`) and each Archimedean copula's `parameter_constraints`
  (`gumbel_copula.hpp:117` `{1, 100}`, `clayton_copula.hpp:116` `{-1, 100}`). Found writing
  `site/examples/26-copulas-and-joint-frequency/`.
- **What:** the fit reports `Success` and a parameter that is not the maximum. Measured on that
  page's 48-pair peak/volume record with both marginals fixed at their IFM values:

  ```
  Gumbel   NelderMead              theta=1.000000   logLik=0.000000   status Success
  Clayton  NelderMead              theta=54.450000  logLik=-Inf       status Success
  Gumbel   DifferentialEvolution   theta=2.712260   logLik=29.900498
  Gumbel   Powell                  theta=2.712294   logLik=29.900498
  Clayton  DifferentialEvolution   theta=1.344345   logLik=17.332637
  ```

  Python agrees with R: `fit_mle(..., optimizer="NelderMead")` returns `theta=1.0`,
  `log_likelihood=-2.2e-15`; DifferentialEvolution returns `theta=2.7122604712670535`,
  `log_likelihood=29.900498219016548`. `fit_map()` behaves the same way, returning `theta=1`.
- **Cause: optimizer initialization, not missing sample data.** An earlier report blamed a
  missing `set_sample_data()` call. That is wrong: the call does happen, through
  `set_copula_type()` to `set_copula()` to `set_default_parameters()` to `set_sample_data()`. The
  real cause is where the local search starts. `initial_value_for` sets `ModelParameter.value()`
  to the midpoint of the copula's constraint range, so `model_parameters()` reports `50.5` for
  Gumbel and `49.5` for Clayton. Measured data log-likelihoods at those starts: Gumbel `-1022.56`
  at 50.5 against `29.90` at the optimum; Clayton `-Inf` at 49.5, 50.5 and 54.45 alike. NelderMead
  is a local search, so from a start that far out on a steep ridge (Gumbel) or on a flat `-Inf`
  plateau (Clayton) it collapses onto a bound or stalls one simplex step from where it began, and
  still reports convergence.
- **Scope:** `bivariate_analysis()` is unaffected, because `BayesianAnalysis` initializes
  through a global DE/MAP search rather than from `ModelParameter.value()`. No pinned fixture
  value is affected either: the bivariate estimation fixtures use NelderMead only with the Normal
  and StudentT copulas, whose midpoint starts (correlation 0, degrees of freedom 5) are benign.


## BUG (port surface, resolved) — Python `Fit.parameters` silently drops values when parameter names repeat
- **Status (corehydro post-v0.16.0, PR 3): RESOLVED ON THE PYTHON SURFACE.** `corehydropy/src/corehydropy/fit.py` added `_unique_parameter_names(names)`, leaving unique names unchanged and disambiguating repeated names in order with a 1-based occurrence suffix (`"D1 [1]"`, `"D1 [2]"`, ...), applied across all `Fit` dict accessors (`parameters`, `standard_errors`, `profile`, `profile_intervals`, `map`, `posterior_mean`, `confint()`, and `_new_fit_gmm_moments()`). `Fit.parameter_names` retains the raw C++ names for backward compatibility, `Fit.parameter_values` exposes the ordered 1-D `float64` array aligned 1-to-1 with `Fit.parameter_names`, and `Fit.summary()` displays all parameters cleanly. Regression coverage lives in `corehydropy/tests/test_v016_binding_bugs.py`.

- **Where:** `corehydropy/src/corehydropy/fit.py:546`
  (`parameters = dict(zip(names, result["parameters"]))`), and the same pattern at `:577`
  (`standard_errors`), `:590-591` (`profile_lower` / `profile_upper`), `:645-646` (`map` /
  `posterior_mean`), and `:512-513` (the credible-interval dicts). (Line numbers re-anchored
  2026-08-28; originally reported at `:468` etc. in v0.5.0.)
- **What:** the fit's parameter vector is exposed as a dict keyed by parameter name, and names are
  not unique. A two-component mixture's names are
  `['Weight (w1)', 'Weight (w2)', 'D1', 'D1', 'D2', 'D2']`, so six fitted values collapse to four
  dict entries and the two component location parameters are lost with no warning. The `repr` and
  the summary text are built from the same dict, so they under-report as well.
- **Scope:** every Python consumer of `Fit.parameters`, `.standard_errors`, `.map`,
  `.posterior_mean`, the profile intervals and the credible intervals, for any model whose
  parameter names repeat. The ordered vector was previously reachable only from
  `fit.model.spec["parameter_values"]`. R's `coef()` is unaffected: a named numeric vector
  tolerates duplicate names.
