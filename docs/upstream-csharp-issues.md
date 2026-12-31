# Upstream C# issues: open log

Running log of **open** bugs, edge-case gaps, and consistency issues in the upstream USACE-RMC
C# libraries (`Numerics` @ `f97fb00` = v2.3.0, `RMC.BestFit` @ `0d478ef` = v2.0.1) found while
porting them to the C++ core, plus the port-side items still tracked as follow-ups. Entries whose
resolution is confirmed -- fixed upstream and ported, or fixed on the port side -- are moved to
`docs/upstream-csharp-issues-resolved.md`; a code comment that points here for a resolved finding
is one hop away. The July 2026 upstream sync re-checked every entry against the shipped source at
the pins above, an August 2026 pass re-verified each entry directly against the vendored source,
Numerics v2.2.0 was reconciled on 2026-09-22, RMC-BestFit v2.0.1 (`0d478ef`) was reconciled in
corehydro v0.15.0 (moving five newly resolved BestFit entries to the resolved log), and Numerics
v2.3.0 (`f97fb00`) was reconciled in corehydro v0.16.0 (moving four newly resolved Numerics entries
plus the retired v2.3.0 audit sync-candidate summary to the resolved log, and recording two newly
observed v2.3.0 edge cases).

The port's governing rule is bit-for-bit fidelity with the C# (so the oracle values hold), so in
almost every case below the C++ **faithfully mirrors the C# behaviour** -- including its bugs --
and the divergence, where we made one, is documented at the call site. This document is the
backlog for (a) confirming each finding against upstream intent and (b) potentially submitting
fixes to the C# repositories. Nothing here blocks the C++/R/Python packages.

Severity: **BUG** = produces a wrong/undefined result a user could hit; **ROBUSTNESS** = works for
tested inputs but fragile at an edge; **CONSISTENCY/API** = surprising but arguably intentional;
**COSMETIC** = dead code / comments; **FIDELITY** = a documented, measured limit of C#-vs-C++
reproducibility, not a defect in either.

Each entry: what, where, evidence, how the port handled it, suggested fix.

---

## CONSISTENCY — CentralMoments(1000) resolves to the int-steps (trapezoidal) overload
- **v2.3.0 status:** still open as an API overload hazard in `UnivariateDistributionBase.cs` (L513, L576), which now explicitly documents the `int`-vs-`double` trap in XML `<remarks>`. `TruncatedDistribution` now uses adaptive Gauss-Kronrod `TruncatedMoments()` (no longer `CentralMoments(1000)`), and `Mixture` and `CompetingRisks` use `DistributionMomentIntegration.Compute()`; `EmpiricalDistribution.cs:327` still calls `CentralMoments(300)`, and `RMC.BestFit` `DataFrame.cs` @ `0d478ef` still calls `CentralMoments(1000)`.

- **Where:** `TruncatedDistribution.cs` (four moment getters), `Mixture.cs` and `CompetingRisks.cs`
  calling `CentralMoments(1000)`; overloads in `UnivariateDistributionBase.cs`
  (`CentralMoments(int steps=300)` vs `CentralMoments(double tolerance=1e-8)`).
- **What:** passing the integer literal `1000` binds to the **fixed-step trapezoidal** overload, not
  the adaptive-tolerance one. This may be intentional, but the two overloads with very different
  argument meanings (step count vs tolerance) are an easy foot-gun.
- **Port handling:** the C++ used to call the adaptive AdaptiveGaussKronrod integrator here and
  reproduced the C# only to the loose fixture tolerances then in force. It now calls
  `central_moments(1000)`, the same overload C# binds to. See the FIXED entry in
  `docs/upstream-csharp-issues-resolved.md` ("three classes computed their central moments with
  adaptive Gauss-Kronrod") for the measured before/after and the tightened pins. The foot-gun
  argument below is unaffected.
- **Suggested action:** verify the intent; consider renaming one overload (e.g.
  `CentralMomentsBySteps` / `CentralMomentsByTolerance`) to remove the ambiguity.

## COSMETIC — dead variables / heritage artifacts (remaining open items)

(The `NoncentralT.TT` item originally logged here was resolved in Numerics v2.1.4 and the
`Interpolater.cs` `deltaStart = Math.Min(1, ...)` item was resolved in Numerics v2.3.0; both were
moved to `docs/upstream-csharp-issues-resolved.md`.)

- Several distributions declare a member-field initializer (e.g. `GeneralizedBeta.cs:108-109`
  initializing `_min = double.MinValue; _max = double.MaxValue;`) that the constructor immediately
  overwrites — harmless but misleading. **Still open** at `f97fb00`.


## CONSISTENCY/API — CompetingRisks' correlated CDF never touches MultivariateNormal.CDF()
- **v2.2.0 status:** still open as a design note. The release changes dependency simulation, cache ownership, and probability helpers, but the correlated CDF still dispatches through the HPCM covariance overload rather than `MultivariateNormal.CDF()`.
- **v2.3.0 status:** unchanged at `f97fb00`; `CompetingRisks.cs` (L889, L902) still dispatches correlated CDF through `Probability.UnionPCM` / `Probability.JointProbability(..., _mvn.Covariance)` rather than `MultivariateNormal.CDF()`.

- **Where:** `Numerics/Distributions/Univariate/CompetingRisks.cs`, `CDF(double)` /
  `CumulativeIncidenceFunctions`, calling `Numerics/Data/Statistics/Probability.cs`.
- **What:** for the `PerfectlyNegative`/`CorrelationMatrix` dependency modes, `CDF` builds a
  `MultivariateNormal` (`CreateMultivariateNormal()`) and calls `Probability.UnionPCM(cdf,
  _mvn.Covariance)` / `Probability.JointProbability(cdf, ind, _mvn.Covariance)`. The second call's
  3rd argument is a `double[,]` (`_mvn.Covariance`), which only matches the overload
  `JointProbability(IList<double>, int[], double[,]? correlationMatrix = null, DependencyType
  dependency = DependencyType.CorrelationMatrix)` — there is no `JointProbability(IList<double>,
  int[], MultivariateNormal)` overload. With a non-null `correlationMatrix` and the default
  (`CorrelationMatrix`) dependency, that overload unconditionally dispatches to
  `JointProbabilityHPCM` ("Haden Smith's modification of Pandey's Product of Conditional
  Marginals"), never to `JointProbabilityMVN`. `UnionPCM` reaches the same 3-arg overload
  internally for every inclusion-exclusion term. The upshot: the `MultivariateNormal` instance
  `CompetingRisks` constructs is used ONLY to hold/validate a mu/sigma covariance matrix — its
  `.CDF()` (the seeded Genz-Bretz MVNDST quasi-Monte-Carlo integrator for dimension >= 3) is never
  invoked anywhere in `CompetingRisks.cs`. This is surprising given the class name and the
  presence of a full `MultivariateNormal` instance, but is unambiguous from static C# overload
  resolution (confirmed by direct inspection, not runtime reflection, since C# overload binding is
  determined entirely by argument types at compile time).
- **Consequence for the port:** the correlated CDF/PDF paths this task un-defers are fully
  deterministic (no RNG) for any number of components — only `MultivariateNormal.BivariateCDF`
  (Drezner/Genz closed-form bivariate normal CDF) is used. This differs from the original task
  brief's assumption that CompetingRisks reaches "the MVN-backed joint path" (`JointProbabilityMVN`)
  and would need to worry about the C# `MultivariateNormal._MVNUNI` clock-seeded default (the
  concern Task 6's carry-forward note flagged for MultivariateStudentT/MultivariateNormal's own
  `dimension >= 3` `CDF()`, a different code path). Governed here by "the actual C#
  source over any brief or plan text" (this repo's standing rule): `core/include/corehydro/numerics/
  data/probability.hpp` ports `JointProbabilityHPCM`/`UnionPCM`, not `JointProbabilityMVN`/
  `UnionMVN`, which remain unported (no reachable caller).
- **Port handling:** mirrored faithfully; documented at length in `probability.hpp`'s header
  comment and `competing_risks.hpp`'s CDF comment.
- **Suggested action:** none required (not a bug — HPCM is a legitimate, if approximate,
  alternative to direct MVN-CDF integration) — flagged here purely so a future reader tracing
  "why does CompetingRisks build a MultivariateNormal but never call its CDF" doesn't need to
  re-derive the overload-resolution chain from scratch.

## CONSISTENCY/API — an all-zero RWMH proposal covariance is only safe under `Initialize = MAP`
- **v2.2.0 status:** still open as a configuration hazard. RWMH now factorizes its proposal once per configuration, but an all-zero proposal remains non-positive-definite outside successful MAP initialization.
- **v2.3.0 status:** still open as a configuration note, with improved failure reporting: `RWMH.InitializeCustomSettings()` (L80–81) now validates `ProposalSigma` upfront via `TrySetParameters` and throws `ArgumentException` naming `ProposalSigma` before the first iteration (rather than failing mid-chain inside `Parallel.For`), while still accepting an all-zero matrix when `Initialize = MAP` succeeds and overwrites it.

- **Where:** `Numerics/Sampling/MCMC/RWMH.cs`, `ChainIteration` (`mvn[index].SetParameters(
  state.Values, ProposalSigma.Array)`), via `Numerics/Distributions/Multivariate/
  MultivariateNormal.cs`'s `SetParameters` -> `CholeskyDecomposition` ctor.
- **What:** `RWMH.ChainIteration` calls `SetParameters` with the CURRENT `ProposalSigma` on
  every single iteration. `MultivariateNormal.SetParameters` constructs a
  `CholeskyDecomposition` of that covariance unconditionally, and `CholeskyDecomposition`
  throws for any non-positive-definite input (an all-zero matrix's first diagonal pivot is
  exactly `0`, which fails the decomposition's `sum <= 0` guard). `Test_RWMH_NormalDist_RStan`
  constructs `new RWMH(priors, logLH, new Matrix(2))` -- a literal all-zero 2x2 proposal
  covariance -- and this is harmless ONLY because the test also sets `Initialize = MAP`, and a
  successful MAP initialization's `InitializeCustomSettings()` unconditionally overwrites
  `ProposalSigma` with the Fisher-information-derived covariance BEFORE the first
  `ChainIteration` call. Nothing in the public API prevents constructing (or leaving)
  `ProposalSigma` as all-zero under `Initialize = Randomize` or `UserDefined`, where no such
  override ever happens -- that configuration throws on the very first `ChainIteration`.
- **Evidence (reproduced against the real C# library):** a standalone console app (built
  against `upstream/Numerics/Numerics/Numerics.csproj`) constructing `new RWMH(priors, logLH,
  new Matrix(2))` with `Initialize = Randomize` and calling `Sample()` throws `AggregateException
  ("... Cholesky Decomposition failed. The input matrix is not positive-definite. ...")` (wrapped
  by the `Parallel.For` in `Sample()`) on the very first iteration. The identical construction
  with `Initialize = MAP` (the actual `Test_RWMH_NormalDist_RStan` configuration) succeeds.
  Substituting `Matrix.Identity(2)` for the proposal covariance under `Initialize = Randomize`
  succeeds and reproduces bit-close (~1e-15 relative) between the C++ port and the real C#
  library across all sampled draws.
- **Port handling:** mirrored faithfully -- `MultivariateNormal::set_parameters` throws
  identically for a non-positive-definite covariance (`cholesky_decomposition.hpp`'s `sum <=
  0.0` guard, unchanged from the Phase 2 port). This is not treated as a bug to fix; an
  all-zero proposal covariance is not a meaningful sampler configuration under either language.
  It IS a fixture-authoring hazard worth flagging: the `normal_short_exact` MCMC fixture case
  (`Initialize = Randomize`) uses a `proposal_sigma: "identity"` sentinel instead of the
  upstream test's literal `"zeros"` for exactly this reason -- see the divergence note in
  `fixtures/README.md`'s `mcmc_sampler` section.
- **Suggested action:** none required upstream (working as designed) -- flagged purely so a
  future MCMC-sampler port (ARWMH/DEMCz/DEMCzs/HMC/NUTS/Gibbs/SNIS) doesn't rediscover this the
  hard way when authoring a `Randomize`-initialized fixture case with a degenerate proposal.

## CONSISTENCY — `NextDoubles(length, dimension)` draws each column from its own fresh sub-`MersenneTwister`, not the caller's stream
- **v2.2.0 status:** unchanged. The clock-seed hardening elsewhere in the RNG does not alter this explicit parent-to-child stream construction.
- **v2.3.0 status:** unchanged at `f97fb00`; `ExtensionMethods.cs` (L152–155) now explicitly documents the independent per-column child streams in XML `<remarks>`.

- **Where:** `Numerics/Utilities/ExtensionMethods.cs`, `NextDoubles(this Random random, int
  length, int dimension)`.
- **What:** the 1-D overload (`NextDoubles(this Random random, int length)`) draws `length`
  values straight off the caller's own stream, as expected. The 2-D overload does something
  different: for each of the `dimension` columns it draws exactly ONE value off the caller's
  stream (`random.Next()`) to seed a brand-new `MersenneTwister` (or plain `Random`, if the
  caller wasn't itself a `MersenneTwister`), then fills that entire column by advancing the
  FRESH sub-generator's own stream `length` times. The caller's stream is therefore consumed at
  a rate of exactly `dimension` draws total (one per column, to seed the sub-generators), not
  `length * dimension` -- every actual random double returned comes from one of the `dimension`
  independent sub-streams, never from the parent stream directly. This is a real behavioral
  choice (not obviously a mistake -- it decorrelates columns even when the parent stream has a
  short period or column-wise correlation), but it is easy to miss reading only the method
  signature: a caller expecting "draw `length * dimension` numbers off my stream in row-major
  order" (the naive reading `NextDouble()` in a nested loop would produce) gets a materially
  different, though still uniform, output.
- **Evidence:** direct code reading (`ExtensionMethods.cs` lines ~144-157); `Test_NextDoubles2D`
  (`Test_Numerics/Utilities/Test_ExtensionMethods.cs`) only range-checks the output (`[0, 1)`
  for every cell), so it does not itself distinguish this from the naive single-stream reading --
  the sub-stream-per-column behavior was confirmed by tracing a seeded `MersenneTwister(12345)`
  through both this method and a column-by-column reconstruction using `new
  MersenneTwister(random.Next())` per column, which reproduce identically.
- **Port handling:** transcribed exactly -- `extension_methods.hpp`'s `next_doubles(rng, n, dim)`
  overload constructs one `corehydro::numerics::sampling::MersenneTwister sub(random.next())` per
  column and fills that column from `sub`, in dimension order (see the header's file comment).
  This pattern is load-bearing for `SNIS::sample()`, which calls
  `_masterPRNG.NextDoubles(Iterations, NumberOfParameters)` once up front; `fixtures/special_
  functions/extension_methods.json`'s `next_doubles_grid` cases lock the exact per-cell values
  this produces from a known seed, independently of any MCMC sampler fixture.
- **Suggested C# fix:** none required (working as designed) -- flagged purely as a
  non-obvious-from-the-signature quirk for anyone reusing this overload outside the ported
  call sites (SNIS is the only current consumer within this port's scope).


## FIDELITY — thinned DEMCzs population-sampler stream diverges C#-vs-C++ (surfaced tightening the UnivariateAnalysis analysis oracle)
- **v2.2.0 status:** still open. The release adds transition diagnostics and sampler hardening, but no thinned population-stream parity fix or discriminating upstream test.
- **v2.3.0 status:** still open at `f97fb00`; `DEMCzs.cs` switches acceptance draws to `NextPositiveUniform`, while `MCMCSampler.SampleChain`'s thinning loop is unchanged.
- **Post-v0.16.0 verification:** line-by-line inspection of
  `core/include/corehydro/numerics/sampling/mcmc/base/mcmc_sampler.hpp` and `demczs.hpp` against
  upstream C# `MCMCSampler.cs` and `DEMCzs.cs` confirmed there is **no** thinning-cadence,
  archive-update, or RNG draw-order bug in the C++ port. The `thin = 20` divergence is chaotic
  branch amplification from sub-ULP density differences accumulated across the 20x extra inner
  iterations — the same mechanism documented for the D6/X12 chaotic-sensitivity entries rather than
  a thinning-loop or archive-ordering defect.

- **Where:** `Numerics/Sampling/MCMC/Base/MCMCSampler.cs` `Sample()` / `SampleChain()` interaction
  with `ThinningInterval > 1` for population samplers (DEMCz/DEMCzs), driven through
  `RMC.BestFit`'s `UnivariateAnalysis` at its `SetDefaultSimulationOptions` default
  (`ThinningInterval = max(1, min(100, 10*d)) = 20` for a 2-parameter Normal).
- **What:** at `thinning_interval = 1` the seeded DEMCzs chain reproduces bit-identically between
  the real C# `BayesianAnalysis` and the C++ port (proven by `fixtures/estimation/bayes_normal.json`
  `chain_value` at `rel 1e-11`, and re-proven here: at `thinning_interval = 1` all eight
  UnivariateAnalysis oracles reproduce C#-vs-C++ at `rel 1e-9`). At the default
  `thinning_interval = 20` (identical config on both sides -- `chains = 4`, `initial_iterations =
  200`, `iterations = 100`, `warmup = 50`, `output_length = 400`, `seed = 12345`) the two streams
  DIVERGE materially: `parameter[0]` is `16775.69` (C#, thin=1) vs the divergent `16528.6` (C++,
  thin=20) vs `16509.1` (C#, thin=20). Direct inspection confirmed the `SampleChain` thinning loop,
  shared population archive (`PopulationMatrix`) update cadence, and RNG draw order are faithful to
  C#; the extra inner `ChainIteration` steps simply amplify sub-ULP density differences into an
  accept/reject branch flip. Single-step and every already-shipped Bayesian fixture (all
  thinning=1) are unaffected.
- **Evidence:** Task A11 oracle work (`dotnet` emitter dump of the real C# UnivariateAnalysis vs
  the C++ `test_fixtures` runner over the same construct; the two agree to `rel 1e-9` at thin=1 and
  disagree at `rel ~1e-3` at thin=20), followed by the post-v0.16.0 line-by-line audit of
  `mcmc_sampler.hpp` and `demczs.hpp` against C#.
- **Port handling (A11):** the `UnivariateAnalysis` smoke fixture is PINNED to
  `thinning_interval = 1` (the proven bit-identical path) so its tightened oracle is exact and
  reproduces across C++/R/Python AND the C# dotnet gate. All four analysis runners (C++ test,
  R/Python glue, emitter) honor an explicit `thinning_interval` override. The default-thinning
  (thin=20) UnivariateAnalysis path is left unasserted, NOT loosened.
- **Suggested action:** none required for correctness — the thinning loop, archive update cadence,
  and RNG stream match C#; seeded DEMCz/DEMCzs runs with `thinning_interval > 1` are inherently
  sensitive to last-ULP density differences across runtimes (same class as the D6/X12 entries).

## DESIGN NOTE (not a bug) — Bulletin17CDistribution GMM is always just-identified, so the J-stat specification test is unreachable

- **Where:** `Models/UnivariateDistribution/Bulletin17CDistribution.cs` @ 0d478ef.
- **What:** `NumberOfParameters => Parameters.Count` and `NumberOfMomentConditions => Parameters.Count`
  are defined identically, so a `Bulletin17CDistribution` GMM fit is ALWAYS just-identified
  (q = p). `GeneralizedMethodOfMoments.DegreeOfFreedom = max(0, q - p)` is therefore always 0,
  and as of RMC-BestFit v2.0.1 (`0d478ef`), both `JStat` and `JStatPval` are structurally `NaN`
  for just-identified fits (the over-identified J-statistic path is now well-posed and pinned on
  `fixtures/callback/gmm.json` `over_identified_three_moments`).
- **Consequence for oracles:** `fixtures/estimation/gmm_bulletin17c_smoke.json` asserts both
  `j_stat` and `j_stat_pval` as `"nan"` via `mode:equal`. Every other GMM/B17C quantity (params,
  standard errors, covariance, correlation, quantile variance, the seeded ISimulatable stream)
  IS deterministic and reproduces against the real library.
- **Port handling:** the C++ `Bulletin17CDistribution` mirrors both accessors, so the property holds
  identically in the port; no divergence.

## CONSISTENCY — StudentT bivariate copula degrees-of-freedom clamps to the upper bound 30 (the Gaussian limit) under a strong dependence
- **v2.2.0 / v2.3.0 status:** unchanged and deliberate at `f97fb00` (`StudentTCopula.cs` L237–249 retains upper bound 30 with the same rationale).

- **Where:** `Numerics/Distributions/Bivariate Copulas/StudentTCopula.cs` (the `df` parameter
  bounds, upper = 30) reached via a `BivariateDistribution` StudentT-copula IFM fit @ fc28c0c.
- **What:** for a strongly dependent bivariate sample, the StudentT copula's degrees-of-freedom
  estimate saturates at its upper bound `30` (where the StudentT copula is numerically
  indistinguishable from the Gaussian/Normal copula). This is not a wrong result -- it is a valid
  deterministic boundary optimum: both C# and C++ converge to exactly `30.0`.
- **Evidence:** the `bivariate_smoke.json` StudentT/IFM case asserts `df == 30.0` at rel `1e-8`;
  both the real C# (via the emitter) and the C++ port land on exactly the boundary, so it is a
  stable oracle rather than an optimizer artifact.
- **Port handling:** mirrored faithfully; the boundary value is asserted directly as the oracle.
- **Suggested action:** none (design note, not a bug) -- flagged so a future reader does not treat
  the pinned `df == 30` boundary oracle as a fit that failed to converge into the interior.
- **Update (2026-08-28 re-check):** the bound is now documented upstream as a deliberate
  statistical choice: at the current pin, `StudentTCopula.ParameterConstraints` carries a
  `<remarks>` block explaining that for nu >~ 30 the Student-t copula is empirically
  indistinguishable from the Gaussian copula at typical hydrologic sample sizes, so a Uniform
  prior over the flat [30, inf) region would drag the posterior mean; users needing very high nu
  should use the Normal copula directly. This entry stays as a design note, no longer an
  unexplained magic number.

## COSMETIC (port bookkeeping) — the emitter public-path corroboration for three internal-support ctests is a documented deferral
- **v2.2.0 status:** still deferred after Task 15. The complete oracle gate covers every fixture, but these three leaf checks remain intentionally C++-only.

- **Where:** the P4 fix pass, spanning `core/tests/test_box_cox.cpp`,
  `core/tests/test_spatial_correlation.cpp`, and
  `core/tests/test_cached_mvn_gaussian_copula.cpp`.
- **What:** the P4 brief's section-1 named an optional "public-path corroboration" deliverable --
  dump BoxCox transform / correlation-model `Evaluate` / CachedMVN `LogPDF` spot values through the
  real C# via the oracle emitter to back the transcribed `1e-10`/`1e-12` leaf oracles in those
  three internal-support ctests. It was deferred, not implemented.
- **Evidence:** the three ctest headers each carry a "Deferred to P5" note alongside their existing
  "Skipped C# test methods" list; the whole corpus still reproduces 0-failed without it. Re-checked
  2026-08-28: P5 and P6 both shipped without wiring it and the headers still carry the note, so the
  deferral stands at v0.13.0.
- **Port handling:** deferred with justification (redundant defense-in-depth -- the leaf oracles are
  transcribed values-unaltered from the upstream C# test literals and recomputed inline from the
  identical closed-form expressions, so they already ARE the C# public-path values; and driving them
  through the emitter conflicts with the standing constraint that public-API oracles live only in
  `fixtures/` while internal-support values stay C++-only ctests).
- **Suggested action:** wire the optional emitter public-path corroboration for these three
  internal-support families IF the fixture/harness model is later extended to non-distribution
  support classes.

## FIDELITY (D6) — AR/MA/Mixture/CompetingRisk seeded DEMCzs analysis oracles diverge C#-vs-C++ by chaotic short-chain sensitivity, not a model bug
- **v2.0.1 update:** `CompetingRiskAnalysis.RunAsync` now seeds DEMCzs from a DifferentialEvolution MAP fit + 1.5x-inflated numerical-Hessian covariance (`ConfigureMapInitializationAsync`). Direct verification confirms the MAP optimum itself matches C# to 16 digits under `-ffp-contract=off` (9 digits under shipped FMA), while the `O(1e4)`-scale finite-difference Hessian carries ~`3e-4` libm cancellation noise that flips boundary rejections near Weibull `shape = 100` during population seeding. Accordingly, `fixtures/analyses/competing_risk_analysis_smoke.json` now follows the same structural-oracle convention (`curve_length == 5`) as `mixture_analysis_smoke.json`.

- **Where:** `RMC.BestFit/Analyses/TimeSeries/{ARAnalysis,MAAnalysis}.cs` and
  `RMC.BestFit/Analyses/Univariate/MixtureAnalysis.cs` @ fc28c0c, each driving a seeded DEMCzs
  `BayesianAnalysis` over `AutoRegressive`/`MovingAverage`/`MixtureModel`; surfaced tightening the
  D5 smoke fixtures `fixtures/analyses/{ar,ma,mixture}_analysis_smoke.json` against the D6 emitter.
- **What:** the seeded DEMCzs MCMC chain for these three families settles on a materially different
  point C++ vs the real C# (e.g. the AR MAP objective lands near `~58` in one and `~16` in the
  other), so the mode/mean frequency-curve scalars do not reproduce to a point tolerance. ROOT CAUSE
  is **(B) inherent chaotic sensitivity of a short chain on a near-flat surface, NOT a port defect**:
  an independent read-only diagnostic compared the deterministic `DataLogLikelihood` (and the full
  posterior log-density) across 238 parameter vectors and found C++ matches C# to `<= 3 ulp`, with
  the Mixture likelihood **bit-identical** on the whole grid. A short 100-iteration chain on the flat
  AR/MA intercept ridge (`mu` is only weakly identified as `phi -> 1`) or on the symmetric bimodal
  Mixture surface amplifies a sub-ulp floating-point reassociation into a single accept/reject flip
  or a differential-evolution basin flip, which then propagates to a visibly different chain
  endpoint. This is the same mechanism as the Phase-3 HMC/NUTS cross-platform precedent (a
  deterministic-density-identical sampler whose discrete accept/reject path is chaotically sensitive
  to last-ulp reassociation): the densities agree, the trajectory endpoint need not.
- **Evidence:** the D6 read-only 238-vector `logLik` comparison (C++ vs the real C# library) plus the
  emitter dump: deterministic densities agree to `<= 3 ulp` (Mixture bit-identical) while the seeded
  DEMCzs endpoint diverges (AR MAP `~58` vs `~16`). By contrast the CompetingRisk and PointProcess
  analyses reproduce their full curves to `~1e-10` and their fixtures were TIGHTENED to exact; ARIMA
  and ARIMAX remain structural (their four-parameter differenced posteriors are chaotic even
  same-family, per the D5 report).
- **Port handling:** the three affected fixtures (`ar`/`ma`/`mixture`) assert only build-stable
  STRUCTURAL invariants -- the frequency-curve length (`curve_length`) and, for AR, the
  deterministic first mode-curve ordinate (`mode_curve[0]`) -- with honest source notes on each
  case. There is **NO `oracle_skip` and NO tolerance loosening** for these three: the trajectory
  scalars are simply not asserted, because a chaotic accept/reject flip is not something any
  reasonable tolerance can absorb. `verify_oracles.py` reproduces the structural assertions cleanly
  (part of the `4003 reproduced, 0 failed` corpus). This is distinct from the
  PriorInfluenceDiagnostics divergence, which was a deterministic name-keyed dedup rather than a
  chaotic stream; its three `oracle_skip` assertions were retired when Phase 10 ported
  `Distribution.ParameterNames` (see the resolved log).
- **Suggested action:** none required for correctness -- the densities are proven identical, so the
  fit is faithful; the short-chain endpoint is inherently non-reproducible across float
  reassociation. If exact analysis-curve oracles are wanted for these families, pin a longer/seed-
  robust chain (or a thin=1 single-chain config) whose endpoint is no longer basin-sensitive, the
  same mitigation used for the thinned-DEMCzs finding above.

## FIDELITY (X12) — Bivariate / Coincident / Composite / RatingCurve / SpatialGEV seeded DEMCzs analysis curves diverge C#-vs-C++ by chaotic short-chain sensitivity, not a model bug

- **Where:** the Phase-10 analysis orchestrators (`Analyses/Bivariate/BivariateAnalysis.cs`,
  `CoincidentFrequencyAnalysis.cs`, `Analyses/Univariate/CompositeAnalysis.cs`,
  `Analyses/RatingCurve/RatingCurveAnalysis.cs`, `Analyses/SpatialExtremes/SpatialGEVAnalysis.cs`)
  and their `fixtures/analyses/*_smoke.json` oracles.
- **Symptom:** the seeded DEMCzs posterior MAP (and every posterior-derived curve/band: joint-
  exceedance mode/mean/CI, composite frequency curve, rating-curve ribbon, per-site GEV/quantile
  bands + regional curve) reproduces between the C# emitter and the C++ core only to **~1e-6
  relative**, not the 1e-8 the deterministic quantities hold. Same phenomenon documented for the
  D5/D6 AR/MA/Mixture analyses above, now confirmed for the copula- and spatial-model families.
- **Root-cause diagnosis (chaotic-sensitivity rule):** the deterministic model math matches C#/C++
  to floating-point precision — the bivariate copula MLE `parameter` + `max_log_likelihood`
  reproduce to rel 1e-8 (`fixtures/estimation/bivariate_smoke.json`), the Normal-copula CDF (Drezner/
  Genz bivariate-normal integration) has a curated rel 1e-8 companion (`normal_copula.json`), and the
  Normal MLE + inverse-CDF path reproduces to 1e-9 (the BootstrapAnalysis fixture). The divergence is
  therefore the seeded 300-iteration DEMCzs chain **amplifying sub-1e-8 model-density ULP differences**
  (copula bivariate-normal integration, GEV link/CDF evaluation) into a ~1e-6 MAP drift — inherent
  chaotic sensitivity of a short chain on a flat/near-symmetric surface, NOT a port bug.
- **What the fixtures assert:** per the rule, the posterior-dependent curves are **not pinned** — no
  `oracle_skip`, no loosened tolerance. Each fixture keeps the deterministic invariants that DO
  reproduce bit-identically across C#/C++/R/Python: `curve_length` (all five), `site_count` (spatial),
  the CoincidentFrequency `z_output` bins **and its z=0 exact-symmetry point (AEP == 0.5)**. Three
  sibling fixtures are pinned in FULL to exact oracles because they carry **no MCMC chain** (or a
  discrete statistic that survives the drift): `bootstrap_analysis_smoke.json` (deterministic MLE +
  bit-exact parametric-bootstrap MT, rel 1e-8/1e-9), `prior_predictive_check_smoke.json` (prior-
  sampled MT, rel 1e-9), and `posterior_predictive_check_smoke.json` (the p-values are discrete
  multiples of 1/200, exact to abs 1e-9). `verify_oracles.py` reproduces every one of these against
  the real RMC.BestFit / Numerics library.
- **Suggested action:** none required for correctness — the model densities are proven identical, so
  the fits are faithful; the short-chain endpoint is inherently non-reproducible across float
  reassociation. If exact posterior-curve oracles are wanted for these families later, pin a longer /
  seed-robust chain whose MAP is no longer basin-sensitive (the same mitigation noted for the
  thinned-DEMCzs and D5/D6 findings).

## FIDELITY (X12) — the two un-gated Bulletin17C uncertainty arms (LinkedMVN X8 / pivot-BiasCorrected bootstrap X9) gain no numeric cross-language oracle beyond the method-independent Cohn CI

- **Where:** `RMC.BestFit/Analyses/Bulletin17CAnalysis.cs` @ fc28c0c, `ParseUncertaintyMethod`'s
  `LinkedMultivariateNormal` and `BiasCorrectedBootstrap` arms (ported at
  `core/include/corehydro/analyses/univariate/bulletin17c_analysis.hpp`, the two formerly-throwing
  dispatch cases replaced by X8/X9), and the two fixture cases
  `fixtures/analyses/bulletin17c_analysis_smoke.json`: `lp3_linked_multivariate_normal` and
  `lp3_bias_corrected_bootstrap`.
- **What:** the X8/X9 work un-gated the two heavy uncertainty-quantification paths (LinkedMVN
  link-fitting + the pivot / BiasCorrected parametric bootstrap) that populate
  `Bulletin17CAnalysis.Results` (the method-dependent parameter-set ensemble band). The two smoke
  fixture cases drive those dispatch arms end-to-end -- proving the LinkedMVN link-builders and the
  pivot bootstrap run to completion without throwing in BOTH the C# emitter (`RunAsync`) and the
  C++/R/Python runners -- but the value they ASSERT is the deterministic Cohn-style delta-method CI
  (`point_estimate` / `lower_ci` / `upper_ci` / `parameter`), which is computed off the RNG-free GMM
  point estimate ALONE and is therefore INDEPENDENT of the UncertaintyMethod
  (`ComputeCohnStyleConfidenceIntervals`, C# ~666-673, is unchanged whichever arm runs -- confirmed
  empirically by the real-library emitter dump reproducing all three cases identically). So the
  method-dependent UQ ensemble output itself (`analysis_results_`, the band the two arms actually
  populate) gains NO numeric cross-language oracle: the fixture surfaces only the Cohn CI, never the
  ensemble band.
- **Why not pinned:** the LinkedMVN/pivot ensemble is a seeded parameter-set draw over a
  link-function fit that is itself plausibly basin-sensitive (the same short-chain chaotic-sensitivity
  family documented above for the five DEMCzs analysis curves), so a full-curve oracle would need a
  chaotic-sensitivity root-cause check before it could be pinned to a point tolerance. Per the binding
  rule this is left as an HONEST documented residual, NOT an `oracle_skip` mask and NOT a loosened
  tolerance -- the deterministic Cohn CI that IS asserted reproduces cleanly against the real library
  (part of the 4069-reproduced corpus), and the dispatch arms are proven non-throwing end-to-end.
- **Suggested action:** none required for correctness -- both arms are faithful ports and run to
  completion. A follow-up that wants numeric validation of the X8/X9 draws would add dispatch
  accessors on the ensemble CI (`analysis_results_`) plus a chaotic-sensitivity check on that band
  before pinning it, the same treatment applied to the seeded analysis curves.

## FIDELITY (T19b) — Interval-censored B17C bootstrap: GMM stopping-rule knife edge, not a BFGS port divergence
- **v2.2.0 / v2.3.0 / BestFit v2.0.1 status:** still open as a fidelity limit for `lp3_bootstrap_warm_start`. Numerics v2.2.0 added the BFGS parameter-change exit, BestFit v2.0.1 added scale-relative parameter convergence to `EstimateIterative` plus ranked bootstrap starts and relaxed acceptance, and Numerics v2.3.0 adds optional `BFGS.ScaleInitialInverseHessian` (default `false`) and preserves status on partial-gradient budget exhaustion; `lp3_bootstrap_warm_start` continues to pin only the deterministic parent parameter and bootstrap count invariants.

- **Where:** `RMC.BestFit/Estimation/GeneralizedMethodOfMoments.cs` `EstimateIterative` (@ c2e6192)
  driving `Numerics/Mathematics/Optimization/Local/BFGS.cs` (@ 2a0357a), reached through
  `Bulletin17CAnalysis.GetParameterSetsFromParametricBootstrap`'s warm-start arm
  (`cloneWithDataFrame == true`). Ported at
  `core/include/corehydro/estimation/generalized_method_of_moments.hpp` and
  `core/include/corehydro/numerics/math/optimization/bfgs.hpp`.
- **Symptom:** for the `lp3_bootstrap_warm_start` fixture configuration (20 exact peaks + 1
  interval-censored observation, B = 50, seed 12345) the C++ core reports
  `boot_total_retries = 2` where the real C# reports `0`. Two replicates (idx 17 and 32) exhaust
  the 2000-evaluation BFGS budget and are retried. The resulting ensemble `mean_curve` differs
  from C# by ~1.4e-4 relative, so it is not pinned.
- **What was ruled out.** The BFGS transcription is faithful: `BFGS.cs`, `Optimizer.cs`,
  `NumericalDerivative.Gradient`, and `Tools.SumProduct`/`Sqr`/`Distance` were compared
  line-for-line against the 2a0357a pin with no difference. Decisively, the **real C# BFGS
  reproduces the stall**: driven through the emitter at the same near-stationary warm start on the
  same replicate surface (idx 32, the pass-2 point, same analytic GMM gradient, same bounds, same
  2000-evaluation cap and 1e-8 tolerances) it terminates `MaximumFunctionEvaluationsReached` after
  95 outer iterations and 2000 evaluations, moving Q only from 5.386e-16 to 5.113e-16. The
  per-iteration cost matches the C++ core exactly (~21 evaluations: one trial step plus 20 failed
  Zoom bisections), i.e. both runtimes enter the same non-progressing outer loop. The bootstrap
  resamples themselves are identical across runtimes to ~1e-13, so the divergence is not in the
  seeded resampling path either.
- **Actual mechanism.** The divergence is upstream of BFGS, in whether a **third** iterative-GMM
  refinement pass runs at all. `EstimateIterative` compares consecutive passes with
  `Tools.Distance(newValues, oldValues) < AbsoluteTolerance` (1e-8) — and that is the only test
  that can stop the loop here, since the companion `relChange` test is pinned well above its
  tolerance by the `1e-15` floor in its denominator. The C++ and C# pass-1 fits land ~1.8e-6 apart
  and the two runs then straddle the distance threshold: **1.23e-8 in C++** (a third pass runs,
  starts at a stationary point, stalls, and the replicate is retried) versus **3.3e-11 in C#**
  (converged at pass 2, no third pass).
- **Why the residual is inherent, by direct measurement (T19b).** This is NOT a flat-objective
  story — at the converged idx=17 solution Q is 2.35e-17, and displacing the skew by 1.8e-6 raises
  it to 1.32e-12 (dQ/Q ~ 5.6e4), so the surface is well curved at that scale. It is extreme
  *conditioning* of the censored resample fit. Perturbing a SINGLE resampled exact value on
  replicate idx=32 by a relative **1e-13** displaces the converged fit by **2.4e-5**
  (amplification ~**2.4e8**) and flips the third pass from stalling to succeeding
  (`MaximumFunctionEvaluationsReached`/4292 evaluations -> `Success`/351); the same perturbation at
  relative **1e-15** leaves the fit **bit-identical** (same parameters, same status, same 4292
  evaluations). Meanwhile the UNRESAMPLED parent fit on the same censored frame reproduces
  C++-vs-C# to **3.0e-14 relative** on the location parameter (3.3e-12 relative worst-case across
  the three parameters, 7.6e-13 Euclidean) — so there is no upstream divergence in the GMM
  weighting, the moment conditions, or the T18 clone/ROS defaults. The ~1e-13 ULP differences that
  are unavoidable between two runtimes sit exactly in the band where this fit's conditioning turns
  them into an O(1e-5) parameter displacement and a different pass count.
- **Upstream weakness this exposes.** `EstimateIterative`'s convergence test is an ABSOLUTE
  parameter distance against a tolerance that is also handed to the optimizer as a RELATIVE
  function tolerance. Whenever the objective's resolution in some parameter direction is coarser
  than `AbsoluteTolerance`, the pass-to-pass distance is dominated by optimizer stopping noise and
  the number of GMM passes becomes runtime-dependent. Additionally, BFGS has no stagnation exit:
  when a line search returns the starting point, `xi` and `dg` both become zero, the inverse-Hessian
  update is skipped, the search direction is unchanged, and the outer loop repeats identically until
  the evaluation cap. The Numerical Recipes `dfpmin` this is derived from guards exactly that case
  with a `TOLX` parameter-change test — `TOLX` is declared in `BFGS.Optimize` but never used.
- **What the fixtures assert:** per the binding rule, the retry counters and the ensemble
  `mean_curve` for `lp3_bootstrap_warm_start` are **not pinned** — no `oracle_skip`, no loosened
  tolerance. The deterministic quantities that DO reproduce (the parent GMM `parameter`, the
  replicate/valid/failed counts, zero Mahalanobis rejections) stay pinned to real C#. Same-language
  completeness is covered by `core/tests/test_bulletin17c_analysis.cpp`
  `test_run_bootstrap_warm_start_structural`.
- **Suggested action:** none required for correctness — the port is faithful and both runtimes
  produce equally converged fits. If cross-language retry parity is wanted later, the fix belongs
  upstream: give `EstimateIterative` a scale-relative parameter-convergence test (or a separate
  parameter tolerance), and/or restore the `dfpmin` `TOLX` stagnation exit in `BFGS.Optimize` so a
  stationary warm start returns immediately instead of burning the evaluation budget. Either change
  would alter oracle values and must be paired with a re-pin.

## FIDELITY (Task 9) — `TotalFunctionEvaluations` reproduces C# for BFGS/DE/MLSL/Brent but not for NelderMead or Powell
- **v2.2.0 / v2.3.0 status:** re-pinned exact counts are DifferentialEvolution `1000`, BFGS `144`, and MLSL `721` (up from `277` under v2.2.0 due to v2.3.0 `MLSL` `rkfactor` and inner-budget updates).
- **Post-v0.16.0 update (PR 1):** `core/include/corehydro/estimation/support/optimizer_adapters.hpp` now wires real `status()` and `iterations()` on both `NelderMeadOptimizerAdapter` and `BrentOptimizerAdapter` (plus `max_function_evaluations`/`report_failure` on `BrentOptimizerAdapter` and `enable_start_point_probe` on `NelderMeadOptimizerAdapter`), and eliminates the extra `+1` re-evaluation on `BrentSearch` by reading `solver.best_parameter_set()` and `solver.function_evaluations()` directly from the `Optimizer`-derived `BrentSearch` class. Only `NelderMead` retains the adapter `+1` re-evaluation; `Powell` remains chaotic.

- **Where:** `RMC.BestFit/Estimation/MaximumLikelihood.cs` @ c2e6192 (`TotalFunctionEvaluations`,
  line 164, copied from `Optimizer.FunctionEvaluations` at the end of a successful `Estimate()`),
  against the port's `core/include/corehydro/estimation/maximum_likelihood.hpp` and the six
  optimizers `parse_optimizer` accepts. Surfaced writing `fixtures/estimation/fit_optimizers.json`,
  which pins one fit under each optimizer.
- **What:** fitting a Normal to the shared 10-value `annual_peaks` record, the real C# and the port
  report the same evaluation count for the optimizers that are genuine `Optimizer` subclasses in the
  port — DifferentialEvolution `1000`, BFGS `144`, MultilevelSingleLinkage `721` (and now Brent
  after PR 1 retired the adapter re-evaluation) — and different counts for the remaining two:
  NelderMead C# `43` vs port `44`, Powell C# `186` vs port `125`. The optimum itself agrees in every
  case.
- **Two separate causes, both already understood:**
  1. **NelderMead (+1, deterministic).** `BrentSearch` now derives from `Optimizer` (v2.3.0) and
     PR 1 retired the `+1` re-evaluation in `BrentOptimizerAdapter`, so Brent no longer adds an
     extra evaluation. `NelderMead` remains a standalone class reached through
     `NelderMeadOptimizerAdapter` in `estimation/support/optimizer_adapters.hpp`, which still
     performs one extra re-evaluation at `best_parameters()` to recover the fitness/sign convention
     (while now forwarding real `status()` and `iterations()`).
  2. **Powell (~61, chaotic).** Powell IS a real `Optimizer` subclass here and the port is
     line-for-line faithful (same `Evaluate` counter, same `LineMinimization` over a `BrentSearch`
     bracket+minimize, same convergence test). Its optimum agrees with C# to ~1e-11 —
     `mle_optimizers_smoke.json` already pins it at rel 1e-8, with C# `16026.999999749589` vs port
     `16027.000000279293` — and that sub-ULP drift is enough to flip the outer `CheckConvergence`
     test one iteration earlier in the port. One outer Powell iteration on a 2-parameter model is
     two line minimizations, each a Brent bracket plus minimize, which is the observed ~61-evaluation
     gap. Same class as the D6/X12 chaotic-sensitivity findings: the arithmetic agrees, the discrete
     iteration count need not.
- **Port handling:** `fit_optimizers.json` pins `function_evaluations` for DifferentialEvolution,
  BFGS and MultilevelSingleLinkage only, and simply **does not assert** it for NelderMead, Brent and
  Powell; `fit_profile.json` (a NelderMead fit) likewise omits it. Those three cases assert the
  deterministic quantities that do reproduce — `status_is`, `nobs`, `prior_log_likelihood`, and the
  parameter/log-likelihood values. There is **NO `oracle_skip` and NO loosened tolerance**: the
  assertion is not made at all, following the D6/X12 precedent.
- **Suggested action:** none required for correctness. If exact evaluation-count parity is ever
  wanted for NelderMead, fold the `Optimizer` base machinery into `NelderMead` so no adapter
  re-evaluation is needed; cause 2 (Powell) is not fixable by any port change, since it is the same
  last-ULP reassociation sensitivity the analysis-curve findings above describe.


## FIDELITY (not a port defect) — a seeded ParticleSwarm or ShuffledComplexEvolution run takes a different search path under a compiler that emits fused multiply-add
- **v2.3.0 status:** still open at `f97fb00`; both classes add optional `Polish` (default `false`) and `ShuffledComplexEvolution` fixes three bugs, while the FMA branch-sensitivity mechanism is unchanged.

- **Where:** `Numerics/Mathematics/Optimization/Global/ParticleSwarm.cs` and
  `ShuffledComplexEvolution.cs` @ 2a0357a, against
  `core/include/corehydro/numerics/math/optimization/particle_swarm.hpp` and
  `shuffled_complex_evolution.hpp`. Surfaced writing the seeded cross-language digest cases in
  `fixtures/toolbox/toolbox_cross_language.json` for the optimizer phase's user-facing surface
  (`optim_minimize(method = "particle_swarm" | "sce")`).
- **What (measured, same machine, same seed 12345, same objective):** with the ported core
  compiled `-ffp-contract=off`, the C++ runner is bit-identical to the real C# library on every
  construct tried — ParticleSwarm on Booth `3073` iterations / `92220` evaluations / fitness
  `3.1554436208840472E-30`, on Eggholder `2413` / `72420` / `-959.64066272085097` at
  `(512, 404.23180505405406)`; ShuffledComplexEvolution on Booth `54` / `4786` /
  `1.7264378682942888E-25`, on 5-D DeJong `57` / `9483` / `1.6274114682612478E-20`. With
  contraction left at the compiler default (which is what the shipped R and Python packages get,
  and what `test_fixtures` compiles the core with), the same runs give ParticleSwarm/Booth `3855`
  / `115680` / `0`, ParticleSwarm/Eggholder the same `2413` / `72420` / `-959.64066272085097` but
  `y = 404.23180501084073`, SCE/Booth `51` / `4232` / `9.2296725910858381e-29`, and SCE/DeJong the
  same `57` / `9483` but `1.6274155980703362e-20`. Every one of those still lands on the textbook
  optimum well inside the upstream MSTest deltas, so `fixtures/toolbox/optimizers.json` reproduces
  in all four runners.
- **Cause:** both algorithms branch on comparisons between accumulated sums (`if (fitness <
  particle.BestFitness)`, the SCE sub-complex sort and its reflection/contraction acceptance
  tests). clang and gcc contract `a*b + c` into a single fused multiply-add by default; .NET never
  does. One contracted expression is enough to flip an accept/reject, and from there every later
  PRNG draw is spent on a different point. This is the same arithmetic-contraction class already
  documented for `test_fixtures`'s callback catalog (see `core/CMakeLists.txt` and
  `fixtures/callback/callback_cross_language.json`), not an algorithmic divergence: the ported code
  reproduces C# exactly the moment contraction is off. `SimulatedAnnealing` and `MultiStart`, the
  other two global optimizers exposed in the same phase, are NOT affected — both reproduce C#
  bit-for-bit either way (measured on Booth and FXYZ respectively, down to the evaluation count).
- **Port handling:** `optimizers.json` pins the ACCURACY of all four methods at the upstream MSTest
  literals and tolerances, which reproduce in C++, R, Python and C# alike. The cross-language digest
  cases pin, at zero tolerance, only the quantities measured to survive both paths: everything for
  SimulatedAnnealing and MultiStart; the iteration count, evaluation count, converged value and the
  on-bound parameter for ParticleSwarm/Eggholder; the iteration and evaluation counts for
  SCE/DeJong. The unpinned quantities are simply **not asserted** — there is **NO `oracle_skip` and
  NO loosened tolerance** — following the D6/X12 precedent. The fixture's own `reference` string
  carries the same measurement.
- **Suggested action:** none for correctness; a seeded run is exactly reproducible within one build,
  and both packages remain bit-identical to each other. Making a seeded ParticleSwarm or SCE run
  reproduce the C# stream on every platform would mean compiling those two headers without
  contraction in the shipped packages, which neither an R `Makevars` nor a portable pragma can
  promise across the three CI compilers, so it is deliberately not attempted.




## Findings from the P4 "data and tests" phase (August 2026): HypothesisTests, Correlation matrix overloads, and the Paired Data subsystem

The P4 phase ported the twelve Numerics `HypothesisTests` statics, the `Correlation` matrix
overloads, the two `DataFrame` hypothesis-test/summary-statistics facades left deferred at Phase 5,
and the entire (previously unported) Paired Data subsystem -- `Ordinate`, `OrderedPairedData`,
`UncertainOrdinate`, `UncertainOrderedPairedData`, `LineSimplification`, and `TabularFunction`. All
of the findings below surfaced while transcribing that subsystem method-for-method against the real
C# source; each is reproduced on purpose in the corresponding C++ header rather than "fixed," with
a numbered transcription note at the call site citing the C# line numbers below.








## CONSISTENCY (documented upstream quirk, not a bug) — `Ordinate.operator==` treats a NaN coordinate as equal to anything
- **v2.3.0 status:** unchanged at `f97fb00` (`Ordinate.cs` had zero diff across `7e8e8d1..f97fb00`).

- **Where:** `Numerics/Data/Paired Data/Ordinate.cs` @ 2a0357a, `operator==` (line 317).
- **What:** equality tests `Math.Abs(diff) > Tools.DoubleMachineEpsilon` per coordinate and returns
  `false` only when that predicate is true. `Math.Abs(NaN - anything) > eps` is ALWAYS false (every
  comparison involving NaN is false), so an ordinate holding a NaN coordinate compares EQUAL to every
  other ordinate on that coordinate -- `Ordinate(NaN, 4) == Ordinate(2, 4)` is `true`.
- **Evidence:** the C# source's own comment states this directly, and upstream's `Test_Construction`
  asserts exactly `Ordinate(NaN, 4) == Ordinate(2, 4)` -- this is intentional (if surprising) upstream
  behavior, not an oversight.
- **Port handling:** pinned exactly the same way -- `operator==` in
  `core/include/corehydro/numerics/data/paired_data/ordinate.hpp` uses
  `std::fabs(l.x - r.x) > kDoubleMachineEpsilon`, which is likewise always false for a NaN operand;
  documented in the file header as a "documented upstream quirk, not a bug" with the same test case
  transcribed.
- **Suggested action:** none -- flagged here only so a future reader isn't surprised by
  `NaN == anything` and doesn't "fix" it without realizing it is asserted deliberately by an upstream
  test.


## ROBUSTNESS — `UncertainOrderedPairedData.Validate()` early-returns while `SuppressCollectionChanged` is set, leaving `IsValid` stale
- **v2.2.0 status:** unchanged. The release fixes `InsertRange`, while the suppression early return remains.
- **v2.3.0 status:** unchanged at `f97fb00`; `UncertainOrderedPairedData.cs` (L423–430) explicitly documents this early-return contract in XML `<remarks>`.

- **Where:** `Numerics/Data/Paired Data/UncertainOrderedPairedData.cs` @ 2a0357a, `Validate()`
  (~lines 390-402).
- **What:** every other use of `SuppressCollectionChanged` in this class guards a
  `CollectionChanged?.Invoke` call -- pure observable-collection plumbing with no effect beyond
  whether an event fires. `Validate()`'s own use is different: it early-returns before recomputing
  `_isValid` at all, so `IsValid` can go stale (reflect data from before the suppressed mutations)
  for as long as the flag is set -- a real, externally-observable difference in behavior, not merely
  a suppressed event.
- **Port handling:** preserved as a plain bool with the same early-return -- `validate()` in
  `uncertain_ordered_paired_data.hpp` checks `suppress_collection_changed_` first, unlike every OTHER
  `SuppressCollectionChanged` use in the class (all severed as pure event plumbing, per the
  project-wide precedent). Documented in the file header as the one flag-read that survives the
  plumbing cull.
- **Suggested action:** none required -- this is arguably the intended contract (suppress
  recomputation while a caller performs many mutations, then call `Validate()` once at the end with
  the flag cleared); flagged here so a future reader understands why this one
  `SuppressCollectionChanged` check has a C++ mirror when its siblings do not.


## CONSISTENCY — `DataFrame`'s two summary-statistics methods disagree on `Kurtosis` vs `Kurtosis + 3`
- **v2.0.1 update:** `SetStandardizedValues` now uses `CentralMoments(1000)` (matching `SummaryStatisticsAllData`), closing the 200-vs-1000 step-count discrepancy; the `Kurtosis` vs `Kurtosis + 3` convention split and three independently sorted parallel arrays remain open at `0d478ef`.

- **Where:** `RMC.BestFit/src/RMC.BestFit/Models/DataFrame/DataFrame.cs` @ c2e6192,
  `SummaryStatisticsExactDataOnly` (line 1786) vs. `SummaryStatisticsAllData` (line 1850).
- **What:** both methods report a `"Kurtosis"` (and `"Kurtosis (of log)"`) key computed from the same
  underlying `moments[3]` central-moment slot. `SummaryStatisticsExactDataOnly` reports
  `moments[3] + 3` -- raw excess kurtosis shifted back to Pearson's (non-excess) kurtosis convention,
  where a Normal distribution reads `3`. `SummaryStatisticsAllData` reports the SAME `moments[3]` slot
  with NO `+3` -- excess kurtosis, where a Normal distribution reads `0`. A caller comparing the
  "Kurtosis" key across the two summary methods on the same underlying data is comparing two
  different conventions without any indication in the key name. The same two methods also each build
  their percentile/moment inputs as three INDEPENDENTLY sorted parallel arrays (`values`,
  `log_values`, and the plotting-position `probs`, sorted separately rather than co-sorted as a single
  tuple), a quirk carried through unchanged from the `GetNonparametricMoments` methods this pair
  shares its private tail with; and `SummaryStatisticsAllData` computes central moments with
  `CentralMoments(1000)` (fixed-step trapezoidal, matching the "int steps" overload documented
  earlier in this file) where the unrelated `SetStandardizedValues` method uses `CentralMoments(200)`
  -- different step counts for the same computation, on purpose, unremarked upon in either method.
- **Evidence:** direct inspection of both methods' key-population code and the private tail they
  share.
- **Port handling:** mirrored exactly, as an upstream asymmetry rather than a port inconsistency --
  `summary_statistics_exact_data_only()` in `core/include/corehydro/models/data_frame/data_frame.hpp`
  emits `moments[3] + 3.0`; `summary_statistics_all_data()` emits the bare `moments[3]`; both use
  `central_moments(1000)`. Documented as transcription notes 2 (Kurtosis), 3 (the three independently
  sorted arrays), and 4 (the 1000-vs-200 step counts) in the file header.
- **Suggested C# fix:** pick one convention (excess or Pearson's) and apply it in both methods, or
  rename the keys to disambiguate (`"Excess Kurtosis"` vs `"Kurtosis"`); co-sort `values`/`log_values`
  with `probs` as one tuple rather than three independent sorts; and either document why
  `SetStandardizedValues` needs fewer quadrature steps than the summary methods, or use the same step
  count in both.

## VERIFIED, NOT A BUG — `DataFrame.SummaryHypothesisTest`'s Mann-Whitney argument-selection ternaries
- **Current port status:** the method and its unimodality dependency are now ported and exercised through the DataFrame runner. The ternary remains verified correct and needs no behavioral change.

- **Where:** `RMC.BestFit/src/RMC.BestFit/Models/DataFrame/DataFrame.cs` @ c2e6192,
  `SummaryHypothesisTest(int index = -1, bool useLog10 = false)` (line 1077), the call
  `HypothesisTests.MannWhitneyTest(v1.Count <= v2.Count ? v1 : v2, v1.Count > v2.Count ? v1 : v2)`
  (line 1114).
- **What was suspected:** unlike the standalone `DataFrame.MannWhitneyTest(int index, ...)`
  (line 1049), which wraps the WHOLE call in one ternary
  (`sample1.Count <= sample2.Count ? MannWhitneyTest(sample1, sample2) :
  MannWhitneyTest(sample2, sample1)`), `SummaryHypothesisTest` builds each of the two arguments with
  its OWN separate ternary. That shape looks, on a quick read, like it could pass the same sample
  object as both arguments when `v1.Count == v2.Count`.
- **Checked against the actual source, not the suspicion:** the two conditions (`<=` and `>`) are
  exact logical complements for integer counts, so the two separate ternaries are equivalent to the
  single-ternary form at every possible count relationship, including equality. Worked through
  explicitly: `v1.Count == v2.Count` gives `(v1.Count <= v2.Count) == true` so argument 1 is `v1`, and
  `(v1.Count > v2.Count) == false` so argument 2 is `v2` -- the pair is `(v1, v2)`, not `(v1, v1)`.
  `v1.Count < v2.Count` gives `(v1, v2)` (v1, the smaller, first). `v1.Count > v2.Count` gives
  `(v2, v1)` (v2, the smaller, first). Every case matches the single-ternary form's contract of
  "smaller-or-equal sample first."
- **Why this is worth recording anyway:** the ternary is easy to misread. The ported
  `SummaryHypothesisTest` now keeps the expression structurally aligned with C#, and the shared
  DataFrame fixture path exercises the resulting Mann-Whitney value.
- **Port handling:** ported unchanged; no correction was needed.
- **Suggested action:** none -- the C# is correct as written.












## Audit pass findings (reconciled against `Numerics v2.3.0` and `RMC-BestFit v2.0.1`)

A full codebase audit was reconciled line-by-line against `Numerics v2.3.0` (`f97fb00`) and
`RMC-BestFit v2.0.1` (`0d478ef`). All `RMC-BestFit v2.0.1` upstream fixes landed in corehydro
`v0.15.0`, and all `Numerics v2.3.0` upstream sync candidates previously listed here landed in
corehydro `v0.16.0` (retired to `docs/upstream-csharp-issues-resolved.md`).

### Still open upstream (verified present even at `Numerics v2.3.0` / `RMC-BestFit v2.0.1`)

Each item below remains present in the latest upstream tags (`f97fb00` / `0d478ef`). In C++,
memory-safety/UB crashes are guarded cleanly while mathematical/statistical behavior remains
aligned with the pinned upstream oracles until resolved upstream.

#### BUG (`Numerics v2.3.0`) — `Bootstrap.ComputeBCaCI` throws when all bootstrap draws are `<= populationEstimate`
- **Where:** `Numerics/Sampling/Bootstrap/Bootstrap.cs` (`v2.3.0` @ `f97fb00`, L1225–1248).
- **What:** `P0 = (double)(countLeq + 1) / (validN + 1)` equals `1.0` whenever every finite
  bootstrap replicate satisfies `validValues[i] <= populationEstimate` (`countLeq == validN`).
  Under `v2.3.0`'s `Normal.StandardZ(1.0) = +Infinity`, `numLower = Z0 + ZLower = +Infinity`, so
  when `acceleration == 0` (e.g., tied or degenerate jackknife) `acceleration * numLower = 0 * Inf
  = NaN` and `bcLower` / `bcUpper` evaluate to `NaN`, causing `Statistics.Percentile(validValues,
  NaN, true)` to throw `ArgumentOutOfRangeException("k must be in [0,1].")`.
- **Evidence & port handling:** reproduced directly against `.NET Numerics v2.3.0 @ f97fb00`;
  mirrored in `core/include/corehydro/numerics/sampling/bootstrap/bootstrap.hpp` and pinned in
  `core/tests/test_pivotal_bootstrap.cpp`.

#### BUG (`Numerics v2.3.0`) — `NoncentralT(1.0, 0.0).Mode` throws `"Brent's method failed because the root is not bracketed."`
- **Where:** `Numerics/Distributions/Univariate/NoncentralT.cs` (`v2.3.0` @ `f97fb00`, `Mode`
  L157–165 calling `InverseCdf` L840–871).
- **What:** `Mode` brackets `BrentSearch` with `InverseCDF(0.001)` and `InverseCDF(0.999)`. For
  the Cauchy special case (`nu = 1.0`, `lambda = 0.0`), `InverseCDF(0.001)` fails `Brent.Solve`
  root-bracketing and throws `"Brent's method failed because the root is not bracketed."`.
- **Evidence & port handling:** reproduced directly against `.NET Numerics v2.3.0 @ f97fb00`;
  mirrored in `core/include/corehydro/numerics/distributions/noncentral_t.hpp`.

#### BUG (`Numerics`) — `GeneralizedLinearModel` analytical gradient omits `/ V(mu)` (plus fallback init & `df <= 0` guard)
- **Where:** `Numerics/Machine Learning/Supervised/GeneralizedLinearModel.cs` (`v2.3.0` L71, L495,
  L535–588).
- **What:** While `v2.3.0` fixed Fisher-information covariance, robust SEs, and link-scale
  prediction intervals (and added IRLS `TryFisherScoring`), the analytical gradient fallback still
  computes `(y - mu) * dmu/deta` without dividing by `FamilyVariance(mu)` (wrong for all
  non-Identity links: Poisson Log, Binomial Logit/Probit/CLogLog), fallback intercept bounds can
  collapse to `[0, 0]` or sign-lock, and the constructor `df <= 0` guard checks
  `x.NumberOfColumns > y.Length` without accounting for the intercept.

#### BUG (`Numerics`) — `Vegas` bin clamp & `RefineGrid` negative index on `NaN`
- **Where:** `Numerics/Mathematics/Integration/Vegas.cs` (`v2.3.0` L512, L628–657).
- **What:** Bin index clamping uses `NumberOfBins` rather than `currentBinCount`, and an all-zero
  or single-bin iteration produces `NaN` inside `RefineGrid`, indexing `grid[dim][-1]`.

#### BUG (`Numerics`) — `MatrixRegularization` overwrites positive eigenvalue floor when `median <= 0`
- **Where:** `Numerics/Mathematics/Linear Algebra/MatrixRegularization.cs` (`v2.3.0` L45, L52–53).
- **What:** When the median eigenvalue is non-positive, `cap = capMult * median <= 0` overwrites
  the positive eigenvalue floor, returning a zero or negative-definite matrix.

#### BUG (`Numerics`) — `MultipleGrubbsBeckTest` Step 3 `J3 = 0` & constant-upper-half `NaN`
- **Where:** `Numerics/Data/Statistics/MultipleGrubbsBeckTest.cs` (`v2.3.0` L84–86, L132–139).
- **What:** Step 3 leaves `J3 = 0` instead of `n2` when all `n2` low observations satisfy
  `0.005 <= p < 0.1` (returning 0 outliers), and a constant upper half yields `0/0 = NaN` p-values.

#### BUG (`Numerics`) — `JenksNaturalBreaks` crashes when `2 <= distinct < k`
- **Where:** `Numerics/Machine Learning/Unsupervised/JenksNaturalBreaks.cs` (`v2.3.0`).
- **What:** The `v2.2.0` guard handles only 1 distinct value; when `2 <= distinct < k`, the
  backtracking index underflows (`kclass[0] = -1`).

#### BUG (`Numerics`) — `Bilinear.Interpolate` extrapolates in corner regions instead of clamping
- **Where:** `Numerics/Data/Interpolation/Bilinear.cs` (`v2.3.0` L232–243).
- **What:** Scalar `Interpolate` omits boundary clamping when both `x` and `y` lie outside the grid,
  producing discontinuous extrapolation in corner regions.

#### BUG (`Numerics`) — Remaining partial fixes & edge cases still open at `v2.3.0`
- `Gamma.Function(x < -33.0)` (`v2.3.0` L310–334) still drops the Cephes reflection sign flag.
- `Fourier.Autocorrelation` (`v2.3.0` L418, L440) lacks a `lagMax >= newLength` bound check;
  `Fourier.Correlation(data1, data2)` (L369–380) skips `data2.Length >= data1.Length`.
- `GaussianMixtureModel` initialization (`v2.3.0` L180–214) still skips `MakeSymmetricPositiveDefinite`
  before the first `EStep` (fails on constant features or collinear 2D clusters).
- `HMC` & `NUTS` constructors (`v2.3.0` `HMC.cs:82-83`, `NUTS.cs:91-92`) index `Mass[i]` before
  `ValidateCustomSettings()`; `MCMCSampler` (`v2.3.0` L551–559, L792–794) still has additive
  `MeanLogLikelihood` on resume and unguarded `UserDefined` `.Last()`.
- `Normal.ConditionalMoments` (`v2.3.0` L1016–1019) has unguarded `/ Z` for deep tails (`>= 38.6`);
  `MultivariateNormal.SetParameters` (L431–505) never resets `_densityValid = true` after a failed
  covariance update, and singular 2D/3D+ `CDF` returns wrong probabilities/`NaN`.
- `TimeSeries.PeaksOverThresholdSeries` (`v2.3.0` L2397–2398) still seeds `idx = i + 1; idxMax = idx;`.
- Additional edge cases still open at `v2.3.0`: `DEMCzs` (`M == 1` infinite loop; `xi == z` `0/0`),
  `Bootstrap` (`ComputeNormalCI` negative cube root; BCa denominator sign flip), `Integrator` `&&`
  zero-integral stall, `MonteCarloIntegration` unguarded `sqrt(< 0)`, `Miser` local `iran = 0`,
  `RungeKutta` `timeSteps == 0` OOB, `LinearRegression` ctor `df <= 0`, `PowerFunction` `is_inverse`
  clamp & `SegmentedPowerFunction` `confidence_level == 0`, `ProbabilityOrdinates.Validate(NaN)`,
  `Clayton(-1)` / `Normal(±1)` / `StudentT(±1)` copulas, `Triangular`/`Pert*` degenerate
  `CDF(-1000) == 1.0`, `Dirichlet`/`Multinomial` `LogPDF`/`LogPMF` `NaN` validation bypass,
  `BivariateEmpirical()` default valid, `EmpiricalDistribution.Convolve(..., false)` flat CDF ties,
  and empty-input OOB in `MersenneTwister([])` & `Evaluate.Polynomial([])`.

#### BUG (`RMC-BestFit`) — `NumericalDiff` infinite loop on fixed/degenerate bounds & wrong `2 * MaxStep` denominator
- **Where:** `RMC-BestFit/src/RMC.BestFit/Estimation/NumericalDiff.cs` (`v2.0.1`, unchanged from `v2.0.0`).
- **What:** `ComputeGradient` halves `h` with no iteration cap or positive floor (hangs forever when
  `lower == upper` or non-finite), and `ComputePointwiseGradients` divides by `2 * MaxStep` instead
  of `2 * hLast`.

#### BUG (`RMC-BestFit`) — Nonstationary `UnivariateDistribution` evaluates priors against stale stored trend parameters
- **Where:** `RMC-BestFit/src/RMC.BestFit/Models/UnivariateDistribution/UnivariateDistribution.cs`
  (`v2.0.1` L1338–1343, L2064–2069).
- **What:** `PriorLogLikelihood` and `PointwisePriorLogLikelihood` evaluate Jeffreys and quantile
  priors on the stored `TrendModels` rather than the proposed `parameters` vector.

#### BUG (`RMC-BestFit`) — `PriorInfluenceDiagnostics` collapses distinct parameters sharing an `OwnerName`
- **Where:** `RMC-BestFit/src/RMC.BestFit/Diagnostics/PriorInfluenceDiagnostics.cs` (`v2.0.1` L213–245).
- **What:** Bucketing by `OwnerName` averages colliding multi-parameter priors (`MixtureModel`,
  `CompetingRisksModel`, nonstationary `UnivariateDistribution`, `SpatialGEV`), under-counting
  `TotalPriorLogLikelihood`.

#### BUG (`RMC-BestFit`) — `ASinHLink` / `SESLink` / `LogSESLink` catastrophic cancellation for negative `x <= -1e8`
- **Where:** `RMC-BestFit/src/RMC.BestFit/Models/LinkFunctions/{ASinHLink,SESLink,LogSESLink}.cs`
  (`v2.0.1`, unchanged from `v2.0.0`).
- **What:** `Math.Log(x + Math.Sqrt(x * x + 1))` cancels to `Math.Log(0) == -Infinity` for large
  negative `x` (`x <= -1e8`).

#### BUG (`RMC-BestFit`) — Remaining partial fixes & edge cases still open at `v2.0.1`
- `ModelParameter.IsFixed` is honored in `v2.0.1` profile-likelihood nuisance optimization, but is
  still ignored in main `Estimate()` across all four estimators (`MLE`, `MAP`, `BayesianAnalysis`,
  `GMM`).
- `Bulletin17CAnalysis.RunAsync()` (`v2.0.1` L579–635) still never calls `Validate()`, and five
  sibling analysis classes (`UnivariateAnalysis`, `CompetingRiskAnalysis`, `PointProcessAnalysis`,
  `BivariateAnalysis`, `SpatialGEVAnalysis.GetSiteQuantiles`) still index `0..OutputLength` rather
  than `Output.Count`.
- `DataFrame.FullTimeSeries` (`v2.0.1` L225–241) can return a stale cached series after `Clear()`
  or same-count replacement.
- `AutoRegressive.GenerateRandomValues` (`v2.0.1` L1232–1237) still indexes past `sampleSize` when
  `0 < sampleSize < Order`; `ARIMAX.GenerateRandomValues` (L3001–3040) validates only
  `Covariates[0].Count`.
- `QuantilePenalty.Validate` (`v2.0.1` L324) still accepts `aep = NaN`.

### Newly discovered in the post-v0.16.0 audit (13 in `Numerics v2.3.0` @ `f97fb00`, 5 in `RMC-BestFit v2.0.1` @ `0d478ef`)

#### BUG (`Numerics v2.3.0`, UB/OOB guarded in C++) — `ElasticNetRegression` empty `path_length == 0` OOB & `NaN` `cvm[0]`
- **Where:** `Numerics/Machine Learning/Supervised/ElasticNetRegression.cs` (`v2.3.0` @ `f97fb00`,
  L274–280, L397–403); ported in
  `core/include/corehydro/numerics/machine_learning/supervised/elastic_net_regression.hpp`.
- **What:** if `FitPoint()` fails on `m = 0`, `pathLength == 0` yet `IsFitted = true` with an empty
  `Lambdas` vector; `CrossValidate()` then indexes `cvm[0]` out of bounds (`IndexOutOfRangeException`
  in C#, UB in C++). Separately, if fold 0 leaves `cvm[0] == NaN`, `imin` stays stuck at `0` (`NaN`).
- **Port handling:** PR 1 added explicit empty-path and index-bounds guards in
  `ElasticNetRegression::cross_validate()`, `lambda_min()`, and `lambda_one_standard_error()`
  (throwing `std::out_of_range` instead of reading out of bounds); the upstream bug remains open.

#### BUG (`Numerics v2.3.0`, UB/overflow guarded in C++) — `KernelDensity.BinnedGridDensity` (`Mode`) integer overflow on large bandwidth `h`
- **Where:** `Numerics/Distributions/Univariate/KernelDensity.cs` (`v2.3.0` @ `f97fb00`, L402–413);
  ported in `core/include/corehydro/numerics/distributions/kernel_density.hpp`.
- **What:** `BinnedGridDensity()` (called by `Mode`) casts `Math.Ceiling(reach * h / step)` to
  `int`; a large explicit bandwidth (e.g. `h = 1e9`) overflows `INT_MAX`, causing float-to-int UB
  and a negative-`size_t` allocation crash in C++ (`OverflowException` in C#).
- **Port handling:** PR 1 added an overflow check before the `static_cast<int>` in
  `KernelDensity::binned_grid_density()` throwing `std::overflow_error`; the upstream bug remains open.

#### BUG (`Numerics v2.3.0`, UB/OOB guarded in C++) — `AdaptiveGaussKronrod` QAGS `Extrapolate` `epstab[52]` overflow
- **Where:** `Numerics/Mathematics/Integration/AdaptiveGaussKronrod.cs` (`v2.3.0` @ `f97fb00`,
  L1084, L1599–1656); ported in
  `core/include/corehydro/numerics/math/integration/adaptive_gauss_kronrod.hpp`.
- **What:** QAGS `Extrapolate` early return skips the table shift and `n == 50` cap while leaving
  `epstab[n - 1] = double.MaxValue`; if `MinFunctionEvaluations` keeps QAGS running past
  `numrl2 == 50`, the next call writes `epstab[52]` out of bounds (`IndexOutOfRangeException` in C#,
  heap buffer overflow in C++).
- **Port handling:** PR 1 added epsilon-table bounds checks in `AdaptiveGaussKronrod` QAGS and
  `extrapolate()` throwing `std::out_of_range`; the upstream bug remains open.

#### BUG (`Numerics v2.3.0`) — `GaussianProcessRegression.LeaveOneOut` (and `Kriging.CrossValidate`) divides by zero when `n == p`
- **Where:** `Numerics/Machine Learning/Supervised/GaussianProcessRegression.cs` (`v2.3.0` @ `f97fb00`,
  L1303–1324); ported in
  `core/include/corehydro/numerics/machine_learning/supervised/gaussian_process_regression.hpp`.
- **What:** `LeaveOneOut()` (and `Kriging.CrossValidate()`) divides by `qii == 0` when `n == p`,
  yielding `mean = NaN` and `variance = +Inf` or `-1e16` (reproduced).

#### BUG (`Numerics v2.3.0`) — `ShuffledComplexEvolution` accepts `cceIterations == 1`, producing `0/0 = NaN`
- **Where:** `Numerics/Mathematics/Optimization/Global/ShuffledComplexEvolution.cs` (`v2.3.0` @
  `f97fb00`, L142, L353–377); ported in
  `core/include/corehydro/numerics/math/optimization/shuffled_complex_evolution.hpp`.
- **What:** accepts `cceIterations == 1`, producing sub-complex size `q = 1`, dividing
  `0.0 / (1 - 1) = NaN`, bypassing `IsFeasible()` (`false` on `NaN`), and evaluating the user
  objective at `{NaN, ...}`.

#### BUG (`Numerics v2.3.0`) — `RunningCovarianceMatrix.Push` increments `N` before validating vector length
- **Where:** `Numerics/Data/Statistics/RunningCovarianceMatrix.cs` (`v2.3.0` @ `f97fb00`, L112–115);
  ported in `core/include/corehydro/numerics/data/running_covariance_matrix.hpp`.
- **What:** `Push()` increments `N++` *before* checking `values.Count == Size`; catching the
  resulting throw leaves `N` inflated and corrupts subsequent `Mean()` (reproduced: `n = 2`,
  `mean = x / 2` after one failed and one valid push).

#### BUG (`Numerics v2.3.0`) — `LBFGSB` dead-code `nbreak == n` off-by-one in `Cauchy` & infinite equal bounds
- **Where:** `Numerics/Mathematics/Optimization/Local/LBFGSB.cs` (`v2.3.0` @ `f97fb00`, L111–114,
  L655); ported in `core/include/corehydro/numerics/math/optimization/lbfgsb.hpp`.
- **What:** dead-code 1-based off-by-one `nbreak == n` (should be `n - 1`) in `Cauchy`; constructor
  accepts `{+Inf, +Inf}` or `{-Inf, -Inf}` bounds and projects finite `x0` onto `±Inf`.

#### BUG (`Numerics v2.3.0`) — `CMAES` omits `NaN`/`±Inf` bound validation and `z2 == 0` guard in active CMA update
- **Where:** `Numerics/Mathematics/Optimization/Global/CMAES.cs` (`v2.3.0` @ `f97fb00`, L84–114,
  L464); ported in `core/include/corehydro/numerics/math/optimization/cmaes.hpp`.
- **What:** constructor does not reject `NaN` or `[-Inf, +Inf]` bounds or `NaN` `initialValues`;
  active CMA negative-weight update divides by `z2` without guarding `z2 == 0` (reachable for
  `n == 1`).

#### BUG (`Numerics v2.3.0`) — `AMHCopula(1.0).InverseConditionalCDF(0.0, 0.5)` returns `0/0 = NaN`
- **Where:** `Numerics/Distributions/Bivariate Copulas/AMHCopula.cs` (`v2.3.0` @ `f97fb00`,
  L209–223); ported in `core/include/corehydro/numerics/distributions/copulas/amh_copula.hpp`.
- **What:** `AMHCopula(1.0).InverseConditionalCDF(0.0, 0.5)` evaluates `0 / 0 = NaN` (reproduced;
  the exact mathematical limit is `0.0`).

#### BUG (`Numerics v2.3.0`) — `ElasticNetRegression` `PathSolver` unshifted `ss - mean^2` cancellation without intercept
- **Where:** `Numerics/Machine Learning/Supervised/ElasticNetRegression.cs` (`v2.3.0` @ `f97fb00`,
  L764–775); ported in
  `core/include/corehydro/numerics/machine_learning/supervised/elastic_net_regression.hpp`.
- **What:** `PathSolver` computes unshifted `ss - mean^2` when `hasIntercept = false` and
  `standardize = true`, cancelling to `<= 0` and producing `NaN` on high-offset predictors.

#### BUG (`Numerics v2.3.0`) — `BootstrapAnalysis.BCaQuantileCI` throws when `countLeq == 0`
- **Where:** `Numerics/Distributions/Uncertainty Analysis/BootstrapAnalysis.cs` (`v2.3.0` @
  `f97fb00`); ported in
  `core/include/corehydro/numerics/distributions/uncertainty_analysis/bootstrap_analysis.hpp`.
- **What:** `bca_quantile_ci()` throws when `count_leq == 0` (`P0 = 0`, `Z0 = -Inf`, `0 * (-Inf) =
  NaN` -> `Statistics.Percentile(..., NaN)` throws; sibling of the logged `Bootstrap.ComputeBCaCI`
  `countLeq == validN` bug).

#### BUG (`Numerics v2.3.0`) — `PrincipalComponentAnalysis.Train` checks finiteness of column sums only, not Gram matrix `S`
- **Where:** `Numerics/Machine Learning/Unsupervised/PrincipalComponentAnalysis.cs` (`v2.3.0` @
  `f97fb00`, L212–238); ported in
  `core/include/corehydro/numerics/machine_learning/unsupervised/principal_component_analysis.hpp`.
- **What:** `Train()` validates finiteness of column sums only, not the Gram matrix `S`; finite
  `1e200`-scale data overflows `S` to `+Inf` and yields `NaN` eigenvalues.

#### BUG (`Numerics v2.3.0`) — `GeneralizedLinearModel` `TryFisherScoring` throws outside `try` & `Train` discards converged IRLS on optimizer `NaN`
- **Where:** `Numerics/Machine Learning/Supervised/GeneralizedLinearModel.cs` (`v2.3.0` @ `f97fb00`,
  L397–403); ported in
  `core/include/corehydro/numerics/machine_learning/supervised/generalized_linear_model.hpp`.
- **What:** `TryFisherScoring()` calls `LinkFunction.Link(mu0)` outside its `try` block (throwing in
  the constructor on out-of-domain `y` instead of falling back), and `Train()` discards a converged
  IRLS estimate if the optimizer diverges to `NaN`.

#### BUG (`RMC-BestFit v2.0.1`) — `SpatialGEVAnalysis.RunSpatialBootstrapAsync` passes `fullMap` warm start that `DifferentialEvolution` silently discards
- **Where:** `RMC-BestFit/src/RMC.BestFit/Analyses/SpatialExtremes/SpatialGEVAnalysis.cs`
  (`v2.0.1` @ `0d478ef`, L2110–2116) and `Estimation/MaximumAPosteriori.cs` (L221–254); ported in
  `core/include/corehydro/analyses/spatial_extremes/spatial_gev_analysis.hpp` and
  `core/include/corehydro/estimation/maximum_a_posteriori.hpp`.
- **What:** `RunSpatialBootstrapAsync` passes `fullMap` to
  `MaximumAPosteriori(replicate, DifferentialEvolution, fullMap)`, but `SetUpOptimizer` never passes
  `InitialValues` into `DifferentialEvolution`, silently discarding the warm start on every replicate.

#### BUG (`RMC-BestFit v2.0.1`) — `Bulletin17CDistribution.GetGmmParameterConstraints` collapses `Exponential` upper bound when `N * min == mean`
- **Where:** `RMC-BestFit/src/RMC.BestFit/Models/UnivariateDistribution/Bulletin17CDistribution.cs`
  (`v2.0.1` @ `0d478ef`, L730–738); ported in
  `core/include/corehydro/models/univariate_distribution/bulletin17c_distribution.hpp`.
- **What:** `GetGmmParameterConstraints` for `Exponential` computes
  `10^ceil(log10(|initials[0]|) + 1)`, collapsing `uppers[0]` to `0.0` (robust) or `1e-14` (legacy)
  when `N * min == mean` (e.g. `[1, 1, 1, 13]`).

#### BUG (`RMC-BestFit v2.0.1`) — `MaximumLikelihood` / `MaximumAPosteriori` `ParameterConfidenceIntervals` profiles `IsFixed` parameters in the outer loop
- **Where:** `RMC-BestFit/src/RMC.BestFit/Estimation/MaximumLikelihood.cs` (`v2.0.1` @ `0d478ef`,
  L432–474) and `MaximumAPosteriori.cs` (L561); ported in
  `core/include/corehydro/estimation/maximum_likelihood.hpp` and `maximum_a_posteriori.hpp`.
- **What:** `ParameterConfidenceIntervals()` excludes `IsFixed` parameters inside the nuisance
  optimizer, but forgets to skip `IsFixed` parameters in the outer loop — moving fixed parameters
  away from their fixed values.

#### BUG (`RMC-BestFit v2.0.1`) — `Bulletin17CAnalysis.AccelerationConstants` unguarded `0/0` division and unchecked `FullTimeSeries.First()`/`Last()`
- **Where:** `RMC-BestFit/src/RMC.BestFit/Analyses/Univariate/Bulletin17CAnalysis.cs` (`v2.0.1` @
  `0d478ef`, L2850–2903); ported in
  `core/include/corehydro/analyses/univariate/bulletin17c_analysis.hpp`.
- **What:** `AccelerationConstants` divides by `secondMoment^1.5` with no zero guard (`0/0 = NaN` if
  all jackknife fits fail or tie) and calls `FullTimeSeries.First()`/`Last()` without an empty check.

#### BUG (`RMC-BestFit v2.0.1`) — `ProfileLikelihoodIntervalBracketer.FindThresholdCrossing` silently treats `NaN` bounds as unbounded
- **Where:** `RMC-BestFit/src/RMC.BestFit/Estimation/ProfileLikelihoodIntervalBracketer.cs`
  (`v2.0.1` @ `0d478ef`, L49–61); ported in
  `core/include/corehydro/estimation/profile_likelihood_interval_bracketer.hpp`.
- **What:** `FindThresholdCrossing()` gates bound checks on `double.IsFinite(modelBound)` without
  rejecting `NaN`, silently treating a `NaN` bound as unbounded (`±Inf`).

## How to work this list later

1. Reproduce each finding directly against the pinned upstream (`dotnet test` a targeted case, or a
   tiny console snippet), confirming the C# behaviour.
2. For each confirmed bug, decide: patch upstream (PR to USACE-RMC) vs. keep the intentional C++
   divergence documented. Any upstream fix that changes an oracle value must be paired with updated
   test literals and a re-run of `tools/verify_oracles.py`.
3. When a new upstream release lands, run the reconciliation pass described in
   `docs/upstream-sync.md`: check every open entry against the shipped source at the new tag,
   append a **Status:** bullet for anything fixed, and retire the matching C++ divergence note.
   Verify each claimed resolution by reading the source at the tag, not by trusting a release note
   or commit message.
4. Once an entry's resolution is confirmed (Status bullet written, fix ported, oracle re-pinned),
   move the whole entry verbatim to `docs/upstream-csharp-issues-resolved.md`, keeping its
   original order there. Only open findings stay in this file.
