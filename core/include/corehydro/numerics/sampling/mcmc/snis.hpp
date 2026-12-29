// ported from: Numerics/Sampling/MCMC/SNIS.cs @ f97fb00
//
// Self-Normalizing Importance Sampling (SNIS): not a Markov chain at all -- every draw is
// independent, either straight from the priors (naive Monte Carlo) or from an optional
// importance distribution `multivariate_normal` (if supplied at construction, or hot-started
// from a successful MAP fit's Fisher-information covariance, inflated 2.5x). `ChainIteration`
// is therefore a no-op stub (never called -- see below); `Sample()` is entirely overridden.
//
// `Sample()` draw order (verbatim @ f97fb00): (1) `ValidateSettings()` runs FIRST so invalid
// configurations fail fast before MAP optimization -- SNIS's own COMPLETE REPLACEMENT of the
// base validation (not calling the base implementation, since the base requires
// `WarmupIterations >= 1` while SNIS's ctor forces `WarmupIterations == 0`); (2)
// `InitializeChains()` is called for its SIDE EFFECTS ONLY (running MAP/DifferentialEvolution
// when `Initialize == MAP`, setting the base class's protected `map_successful_`/`mvn_` --
// its own returned initial ParameterSet vector is discarded, exactly as C# calls
// `InitializeChains();` as a bare statement); (3) `InitializeCustomSettings()` builds
// `snis_mvn_` from that MAP fit if importance sampling wasn't already configured via the
// ctor; (4) `_masterPRNG` (this port's `master_prng_`) is RE-CREATED from `PRNGSeed` here, a
// SECOND time (the first being the ordinary one inside `Reset()`/the ctor) -- this is why
// `MarkovChains`/`Output`/`AcceptCount`/`SampleCount`/`MeanLogLikelihood`/`MAP` are all
// rebuilt inline rather than relying on `reset()`'s versions; (5)
// `_masterPRNG.NextDoubles(Iterations, NumberOfParameters)` draws the ENTIRE
// parameter-uniform grid up front, using the sub-MersenneTwister-per-column pattern from
// `extension_methods.hpp` -- one sub-generator seeded per DIMENSION, each advanced
// `Iterations` times.
//
// `Parallel.For` / `ForEachDraw` (the per-draw evaluation loop and the posterior-weight
// normalization loop) are executed serially -- see mcmc_sampler.hpp's file header on why this
// port is single-threaded by design. Both loops write to DISTINCT, pre-sized array slots with
// no cross-iteration dependency, so serial execution is bit-identical to C#'s parallel and
// serial schedules.
//
// v2.3.0 fixes (all transcribed verbatim from SNIS.cs @ f97fb00):
//   - `validate_settings()` precedes `initialize_chains()`/`initialize_custom_settings()`.
//   - Naive Monte Carlo mode subtracts the joint prior log-density (`weight = log_lh - log_prior`)
//     because `LogLikelihoodFunction` returns the full unnormalized log-posterior.
//   - `map_` maximizes finite `fitness` (log-posterior), while the log-sum-exp normalization
//     shift `max_w` maximizes finite `weight` separately.
//   - `markov_chains_[0]` is stably sorted ascending by normalized `.weight` (matching the
//     quantity the resampling CDF accumulates).
//   - Output resampling uses a forward inverse-CDF scan (`while (idx < iterations_ - 1 &&
//     cdf[idx] < rnd_out[i]) ++idx;`) at the Weibull plotting positions.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/data/plotting_positions.hpp"
#include "corehydro/numerics/distributions/multivariate/multivariate_normal.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/sampling/mcmc/base/mcmc_sampler.hpp"
#include "corehydro/numerics/utilities/extension_methods.hpp"

namespace corehydro::numerics::sampling::mcmc {

namespace linalg = corehydro::numerics::math::linalg;
namespace ext = corehydro::numerics::utilities;

class SNIS : public MCMCSampler {
   public:
    // Constructs a self-normalizing importance sampler. `multivariate_normal`: optional
    // importance distribution; if omitted, naive Monte Carlo sampling from the priors is
    // performed (unless a MAP fit later hot-starts one -- see initialize_custom_settings()).
    SNIS(std::vector<std::shared_ptr<distributions::UnivariateDistributionBase>> priors,
         LogLikelihood log_likelihood_function,
         std::optional<distributions::MultivariateNormal> multivariate_normal = std::nullopt)
        : MCMCSampler(std::move(priors), std::move(log_likelihood_function)),
          snis_mvn_(std::move(multivariate_normal)),
          use_importance_sampling_(snis_mvn_.has_value()) {
        // Create default settings -- see gibbs.hpp's file header for why these bypass the
        // reset()-triggering setters.
        number_of_chains_ = 1;
        warmup_iterations_ = 0;
        thinning_interval_ = 1;
        initial_iterations_ = 1;
        iterations_ = 100000;
        output_length = 10000;
        reset();
    }

    // Perform importance sampling. Entirely replaces the base class's driver -- see file
    // header.
    void sample() override {
        // Validate before initializing, because MAP initialization runs a full optimization.
        validate_settings();
        initialize_chains();  // Side effects only (MAP fit); return value discarded.
        initialize_custom_settings();
        // ParallelizeChains / CancellationTokenSource are omitted -- desktop/threading
        // concerns, not math (see mcmc_sampler.hpp's file header).
        resume_simulation = false;

        // Create inputs.
        master_prng_.emplace(static_cast<std::uint32_t>(prng_seed_));
        markov_chains_.assign(1, std::vector<ParameterSet>(static_cast<std::size_t>(iterations_)));
        output_.assign(1, std::vector<ParameterSet>());

        // Create sample & accept counts.
        accept_count_.assign(1, 0);
        sample_count_.assign(1, 0);

        // Create mean log-likelihood list.
        mean_log_likelihood_.clear();

        // Keep track of the best parameter set.
        map_ = ParameterSet({}, -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity());

        // Create parameter random values: the sub-MersenneTwister-per-dimension grid (see
        // file header).
        auto rnds = ext::next_doubles(*master_prng_, iterations_, number_of_parameters());

        // Perform sampling.
        for (int idx = 0; idx < iterations_; ++idx) {
            std::vector<double> parameters(static_cast<std::size_t>(number_of_parameters()));
            double log_lh = 0.0;
            double weight = 0.0;
            if (use_importance_sampling_ && snis_mvn_.has_value()) {
                parameters = snis_mvn_->inverse_cdf(rnds[static_cast<std::size_t>(idx)]);
                log_lh = log_likelihood_function_(parameters);
                weight = log_lh - snis_mvn_->log_pdf(parameters);
            } else {
                // The draw comes from the joint prior, so its log-density is the importance
                // correction.
                double log_prior = 0.0;
                for (int i = 0; i < number_of_parameters(); ++i) {
                    parameters[static_cast<std::size_t>(i)] =
                        prior_distributions_[static_cast<std::size_t>(i)]->inverse_cdf(
                            rnds[static_cast<std::size_t>(idx)][static_cast<std::size_t>(i)]);
                    log_prior +=
                        prior_distributions_[static_cast<std::size_t>(i)]->log_pdf(
                            parameters[static_cast<std::size_t>(i)]);
                }
                log_lh = log_likelihood_function_(parameters);
                weight = log_lh - log_prior;
            }
            // Record sample.
            markov_chains_[0][static_cast<std::size_t>(idx)] = ParameterSet(parameters, log_lh, weight);
        }

        // Get the maximum a posteriori, the draw with the largest finite log-posterior.
        for (int i = 0; i < iterations_; ++i) {
            const auto& ps = markov_chains_[0][static_cast<std::size_t>(i)];
            if (is_finite(ps.fitness) && ps.fitness > map_.fitness) map_ = ps.clone();
        }

        // Get the normalization factor from the largest finite log-weight.
        double max_w = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < iterations_; ++i) {
            const auto& ps = markov_chains_[0][static_cast<std::size_t>(i)];
            if (is_finite(ps.weight) && ps.weight > max_w) max_w = ps.weight;
        }
        if (!is_finite(max_w))
            throw std::runtime_error("SNIS failed because all importance weights are non-finite.");

        double sum = 0.0;
        for (int i = 0; i < iterations_; ++i) {
            const auto& ps = markov_chains_[0][static_cast<std::size_t>(i)];
            if (is_finite(ps.weight)) sum += std::exp(ps.weight - max_w);
        }
        if (!is_finite(sum) || sum <= 0.0)
            throw std::runtime_error("SNIS failed because the finite importance weights could not be normalized.");

        double normalization = max_w + std::log(sum);
        if (!is_finite(normalization))
            throw std::runtime_error("SNIS failed because the importance-weight normalization is non-finite.");

        // Compute the posterior weights.
        for (int idx = 0; idx < iterations_; ++idx) {
            const auto& ps = markov_chains_[0][static_cast<std::size_t>(idx)];
            double w = is_finite(ps.weight) ? std::exp(ps.weight - normalization) : 0.0;
            markov_chains_[0][static_cast<std::size_t>(idx)] = ParameterSet(ps.values, ps.fitness, w);
        }

        // Sort ascending on the normalized weight the CDF below accumulates. Stable sort
        // preserves original draw order among tied weights (commonly zero weights from
        // -Infinity draws under wide priors).
        std::stable_sort(markov_chains_[0].begin(), markov_chains_[0].end(),
                          [](const ParameterSet& a, const ParameterSet& b) {
                              return nan_safe_less(a.weight, b.weight);
                          });

        std::vector<double> cdf(static_cast<std::size_t>(iterations_));
        cdf[0] = std::max(0.0, markov_chains_[0][0].weight);

        // Create CDF.
        for (int i = 1; i < iterations_; ++i)
            cdf[static_cast<std::size_t>(i)] =
                cdf[static_cast<std::size_t>(i - 1)] +
                std::max(0.0, markov_chains_[0][static_cast<std::size_t>(i)].weight);

        // Record output. Each Weibull plotting position p selects the first draw whose
        // cumulative weight reaches p, the inverse of the weight CDF, so every draw is output
        // in proportion to its own weight.
        auto rnd_out = data::plotting_positions::weibull(output_length);
        int idx = 0;
        for (int i = 0; i < output_length; ++i) {
            while (idx < iterations_ - 1 &&
                   cdf[static_cast<std::size_t>(idx)] < rnd_out[static_cast<std::size_t>(i)]) {
                ++idx;
            }
            output_[0].push_back(markov_chains_[0][static_cast<std::size_t>(idx)].clone());
        }
        // C# does not increment `Simulations` on this path (no `Simulations += 1` anywhere
        // in SNIS.Sample()) -- transcribed verbatim; harmless since `ResumeSimulation` is
        // forced false above, so every Sample() call fully reinitializes regardless.
    }

   protected:
    void initialize_custom_settings() override {
        if (!snis_mvn_.has_value() && !use_importance_sampling_ && initialize == InitializationType::MAP &&
            map_successful_ && mvn_.has_value()) {
            // Copy-construct from the MAP-fit MVN (equivalent to C#'s `(MultivariateNormal)
            // _MVN.Clone()` -- MultivariateNormal's own Clone() override just deep-copies its
            // member state, the same thing this port's implicit copy constructor does; see
            // multivariate_normal.hpp's file header on the MVNUNI value-copy).
            distributions::MultivariateNormal inflated = *mvn_;
            auto covar = inflated.covariance();
            for (auto& row : covar)
                for (auto& v : row) v *= 2.5;  // Inflate to cover the posterior.
            inflated.set_parameters(inflated.mean(), covar);
            snis_mvn_ = std::move(inflated);
            use_importance_sampling_ = true;
        }
    }

    // Complete replacement of the base validation (not calling it) -- see file header.
    void validate_settings() override {
        if (number_of_chains_ != 1) throw std::invalid_argument("There can only be 1 chain with this method.");
        if (output_length < 100) throw std::invalid_argument("The output length must be at least 100.");
        if (iterations_ < output_length)
            throw std::invalid_argument("The number of iterations cannot be less than the output length.");
        if (warmup_iterations_ != 0) throw std::invalid_argument("There are no warmup iterations with this method.");
        if (thinning_interval_ != 1) throw std::invalid_argument("The thinning interval must be 1 for this method.");
        if (initial_iterations_ != 1) throw std::invalid_argument("The initial population must be 1 for this method.");
        if (snis_mvn_.has_value() && !snis_mvn_->parameters_valid())
            throw std::invalid_argument("The multivariate Normal importance distribution is invalid.");
    }

    // Never called: SNIS's own sample() never invokes sample_chain()/chain_iteration(). Kept
    // as a no-op stub only to satisfy the base class's pure virtual (matches C#'s own no-op
    // override, `return new ParameterSet();`).
    ParameterSet chain_iteration(int /*index*/, ParameterSet /*state*/) override { return ParameterSet(); }

   private:
    static bool is_finite(double value) { return !std::isnan(value) && !std::isinf(value); }

    // Declaration order matters: the ctor's initializer list sets `use_importance_sampling_`
    // from `snis_mvn_.has_value()`, and member initialization follows DECLARATION order (not
    // initializer-list order) -- `snis_mvn_` must therefore be declared first.
    std::optional<distributions::MultivariateNormal> snis_mvn_;
    bool use_importance_sampling_ = false;
};

}  // namespace corehydro::numerics::sampling::mcmc
