// C++-only ctest for the X2 MCMC UserDefined seeding hook + the MixtureAnalysis EM-seed
// draw cadence.
//
// Two concerns, neither of which fits the declarative fixture shape (public-API oracle values
// live only in fixtures/; these are internal-support C++-only oracles transcribing the
// deterministic upstream draws -- see fixtures/README.md and the X2 brief):
//
//   1. The mutable UserDefined seeding hook on MCMCSampler MUST survive reset(). The C#
//      MixtureAnalysis.RunAsync seeds sampler.PopulationMatrix / sampler.MarkovChains[i]
//      directly AFTER SetUpSampler() and just before Sample(), with no intervening setter. The
//      port stores the seed in members reset() does not clear and re-materializes them at the
//      point sample()/initialize_chains() consumes them, so a reset-triggering setter flipped
//      after seeding cannot wipe the seed. This exercises that survive-reset contract.
//
//   2. The EM + Dirichlet(weights) + MultivariateNormal(components) proposal draw the
//      MixtureAnalysis EM-seed path uses is DETERMINISTIC: fixed data => byte-identical EM
//      output; fixed PRNG seed => byte-identical proposal draws run-to-run. This is the
//      deterministic-grid check the chaotic-sensitivity rule (Phase 9a) requires before any
//      claim that a downstream seeded-MCMC divergence is inherent rather than a port bug.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

#include "corehydro/analyses/univariate/mixture_analysis.hpp"
#include "corehydro/models/data_frame/data_frame.hpp"
#include "corehydro/models/univariate_distribution/mixture_model.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/distributions/multivariate/multivariate_normal.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/optimization/support/parameter_set.hpp"
#include "corehydro/numerics/sampling/mcmc/base/mcmc_sampler.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "check.hpp"

namespace mcmc = corehydro::numerics::sampling::mcmc;
using corehydro::analyses::MixtureAnalysis;
using corehydro::models::DataFrame;
using corehydro::models::ExactData;
using corehydro::models::ExactSeries;
using corehydro::models::MixtureModel;
using corehydro::numerics::distributions::MultivariateNormal;
using corehydro::numerics::distributions::Normal;
using corehydro::numerics::distributions::Uniform;
using corehydro::numerics::distributions::UnivariateDistributionBase;
using corehydro::numerics::distributions::UnivariateDistributionType;
using corehydro::numerics::math::linalg::Matrix;
using corehydro::numerics::math::optimization::ParameterSet;
using corehydro::numerics::sampling::MersenneTwister;

namespace {

// A trivial concrete sampler: chain_iteration returns the state unchanged, so every recorded
// chain state equals the initial (seeded) state and the population's leading entries are the
// seeded population. is_population_sampler_ = true so population seeding is exercised too.
class IdentitySampler : public mcmc::MCMCSampler {
   public:
    IdentitySampler(std::vector<std::shared_ptr<UnivariateDistributionBase>> priors,
                    mcmc::LogLikelihood ll)
        : MCMCSampler(std::move(priors), std::move(ll)) {
        is_population_sampler_ = true;
    }

    const std::vector<ParameterSet>& seeded_population_view() const { return seeded_population_; }
    const std::vector<std::vector<ParameterSet>>& seeded_chains_view() const {
        return seeded_chains_;
    }

   protected:
    ParameterSet chain_iteration(int, ParameterSet state) override { return state; }
};

// (1) The seeding hook must survive a reset() triggered AFTER seeding.
void test_seed_hook_survives_reset() {
    std::vector<std::shared_ptr<UnivariateDistributionBase>> priors{
        std::make_shared<Uniform>(0.0, 1.0)};
    IdentitySampler sampler(priors, [](const std::vector<double>& p) { return p[0]; });
    sampler.set_number_of_chains(2);
    sampler.set_iterations(100);
    sampler.set_warmup_iterations(1);
    sampler.set_thinning_interval(1);
    sampler.set_initial_iterations(3);
    sampler.output_length = 100;

    // Seed the population (3 sets) and the two chains with known values.
    std::vector<ParameterSet> pop{ParameterSet({0.11}, -1.0), ParameterSet({0.22}, -2.0),
                                  ParameterSet({0.33}, -3.0)};
    sampler.seed_population(pop);
    sampler.seed_chain(0, ParameterSet({0.11}, -1.0));
    sampler.seed_chain(1, ParameterSet({0.22}, -2.0));

    sampler.initialize = mcmc::MCMCSampler::InitializationType::UserDefined;

    // Flip a reset-triggering setter AFTER seeding: reset() clears population_matrix_ and
    // re-assigns markov_chains_ to empty. The hook must survive this.
    sampler.set_thinning_interval(1);

    sampler.sample();

    // The materialized population's leading entries are the seed (post-reset wipe honored).
    CHECK_TRUE(sampler.population_matrix().size() >= pop.size());
    CHECK_NEAR(sampler.population_matrix()[0].values[0], 0.11, 1e-15);
    CHECK_NEAR(sampler.population_matrix()[1].values[0], 0.22, 1e-15);
    CHECK_NEAR(sampler.population_matrix()[2].values[0], 0.33, 1e-15);

    // The first recorded state of each chain is the seed (identity iteration => frozen).
    CHECK_TRUE(!sampler.markov_chains()[0].empty());
    CHECK_TRUE(!sampler.markov_chains()[1].empty());
    CHECK_NEAR(sampler.markov_chains()[0].front().values[0], 0.11, 1e-15);
    CHECK_NEAR(sampler.markov_chains()[1].front().values[0], 0.22, 1e-15);
}

// A never-seeded UserDefined sampler must be unaffected by the hook (additive-only guard):
// with an empty seed and no prior Sample(), the pre-existing UserDefined branch behavior is
// unchanged. We only assert it does not spuriously honor a nonexistent seed here by checking
// the Randomize path is byte-identical below via the fixture harnesses; this case simply
// confirms seed_population/seed_chain default to empty and the accessors still read empty.
void test_unseeded_hook_is_empty() {
    std::vector<std::shared_ptr<UnivariateDistributionBase>> priors{
        std::make_shared<Uniform>(0.0, 1.0)};
    IdentitySampler sampler(priors, [](const std::vector<double>& p) { return p[0]; });
    // No seeding: population_matrix() / markov_chains() start empty / N-empty after construct.
    CHECK_TRUE(sampler.population_matrix().empty());
    CHECK_EQ(static_cast<int>(sampler.markov_chains().size()), sampler.number_of_chains());
    for (const auto& chain : sampler.markov_chains()) CHECK_TRUE(chain.empty());
}

// Fixed bimodal 2-component dataset (mirrors mixture_analysis_smoke.json's `bimodal`).
MixtureModel make_bimodal_model() {
    DataFrame df;
    std::vector<ExactData> data;
    const double vals[] = {520,  580,  610,  650,  700,  730,  760,  800,  850,  880,
                           910,  950,  990,  1030, 1080, 5000, 5400, 5800, 6300, 6800};
    int year = 1980;
    for (double v : vals) data.emplace_back(year++, v);
    df.set_exact_series(ExactSeries(data));
    std::vector<UnivariateDistributionType> types{UnivariateDistributionType::Normal,
                                                  UnivariateDistributionType::Normal};
    return MixtureModel(std::move(df), types);
}

// Replicate the v2.0.1 identified K-1 EM-seed proposal draw cadence (drops index K-1 when K > 1).
void extract_identified_em(const std::vector<double>& full_params, const Matrix& full_cov, int K,
                           std::vector<double>& sampled_params,
                           std::vector<std::vector<double>>& sampled_cov) {
    const int n = static_cast<int>(full_params.size());
    if (K <= 1) {
        sampled_params = full_params;
        sampled_cov = full_cov.to_array();
        return;
    }
    const int skip = K - 1;
    sampled_params.clear();
    sampled_cov.assign(static_cast<std::size_t>(n - 1),
                       std::vector<double>(static_cast<std::size_t>(n - 1), 0.0));
    int sr = 0;
    for (int r = 0; r < n; ++r) {
        if (r == skip) continue;
        sampled_params.push_back(full_params[static_cast<std::size_t>(r)]);
        int sc = 0;
        for (int c = 0; c < n; ++c) {
            if (c == skip) continue;
            sampled_cov[static_cast<std::size_t>(sr)][static_cast<std::size_t>(sc++)] =
                full_cov(r, c);
        }
        ++sr;
    }
}

IdentitySampler make_identified_identity_sampler(int dim, int chains, int init_iters, int seed) {
    std::vector<std::shared_ptr<UnivariateDistributionBase>> priors;
    for (int i = 0; i < dim; ++i) priors.push_back(std::make_shared<Uniform>(0.0, 1.0));
    IdentitySampler s(std::move(priors), [](const std::vector<double>&) { return 0.0; });
    s.set_number_of_chains(chains);
    s.set_iterations(100);
    s.set_warmup_iterations(1);
    s.set_thinning_interval(1);
    s.set_prng_seed(seed);
    s.set_initial_iterations(init_iters);
    s.output_length = 100;
    return s;
}

// (2) EM output + identified K-1 population seeding (PopulateSamplerFromEmApproximation) are
// deterministic, place draw 0 at center, evaluate full posterior (sampling_log_likelihood),
// and seed Markov chains with the highest-fitness draws.
void test_em_seed_determinism_and_identified_population() {
    MixtureModel m1 = make_bimodal_model();
    MixtureModel m2 = make_bimodal_model();
    // Informative prior on component-1 location so full posterior differs from data likelihood.
    m1.parameters()[2].set_prior_distribution(std::make_unique<Normal>(500.0, 200.0));
    m2.parameters()[2].set_prior_distribution(std::make_unique<Normal>(500.0, 200.0));

    std::vector<double> p1, p2;
    Matrix c1(0, 0), c2(0, 0);
    int it1 = 0, it2 = 0;
    m1.expectation_maximization(p1, c1, it1);
    m2.expectation_maximization(p2, c2, it2);

    // EM is deterministic: byte-identical parameters, covariance, and iteration count.
    CHECK_EQ(it1, it2);
    CHECK_EQ(p1.size(), p2.size());
    for (std::size_t i = 0; i < p1.size(); ++i) CHECK_EQ(p1[i], p2[i]);
    CHECK_EQ(c1.number_of_rows(), c2.number_of_rows());
    CHECK_EQ(c1.number_of_columns(), c2.number_of_columns());
    for (int i = 0; i < c1.number_of_rows(); ++i)
        for (int j = 0; j < c1.number_of_columns(); ++j) CHECK_EQ(c1(i, j), c2(i, j));

    // Identified K-1 approximation has dimension 5 (drops index K-1 = 1).
    int K = m1.mixture()->component_count();
    std::vector<double> center;
    std::vector<std::vector<double>> cov;
    extract_identified_em(p1, c1, K, center, cov);
    CHECK_EQ(center.size(), static_cast<std::size_t>(5));

    IdentitySampler s1 = make_identified_identity_sampler(5, 4, 20, 12345);
    IdentitySampler s2 = make_identified_identity_sampler(5, 4, 20, 12345);

    MixtureAnalysis::populate_sampler_from_em_approximation(m1, s1, center, cov);
    MixtureAnalysis::populate_sampler_from_em_approximation(m2, s2, center, cov);

    CHECK_TRUE(s1.initialize == mcmc::MCMCSampler::InitializationType::UserDefined);
    CHECK_EQ(static_cast<int>(s1.seeded_population_view().size()), 20);
    CHECK_EQ(s1.seeded_population_view().size(), s2.seeded_population_view().size());

    // First draw (populationIndex == 0 && attempt == 0) is placed deterministically at center.
    for (std::size_t j = 0; j < center.size(); ++j) {
        CHECK_EQ(s1.seeded_population_view()[0].values[j], center[j]);
    }

    // Every draw matches across identical seeds and evaluates full posterior (sampling_log_likelihood).
    for (std::size_t i = 0; i < s1.seeded_population_view().size(); ++i) {
        const ParameterSet& first = s1.seeded_population_view()[i];
        const ParameterSet& second = s2.seeded_population_view()[i];
        CHECK_TRUE(std::isfinite(first.fitness));
        std::vector<double> phys = m1.get_physical_parameters(first.values);
        CHECK_NEAR(m1.log_likelihood(phys), first.fitness, 1e-10);
        CHECK_TRUE(std::fabs(m1.data_log_likelihood(phys) - first.fitness) > 1e-6);
        for (std::size_t j = 0; j < first.values.size(); ++j) {
            CHECK_EQ(first.values[j], second.values[j]);
        }
    }

    // Chains receive the top NumberOfChains population draws sorted descending by fitness.
    std::vector<ParameterSet> sorted_pop = s1.seeded_population_view();
    std::stable_sort(sorted_pop.begin(), sorted_pop.end(),
                     [](const ParameterSet& a, const ParameterSet& b) {
                         return a.fitness > b.fitness;
                     });
    CHECK_EQ(static_cast<int>(s1.seeded_chains_view().size()), 4);
    for (int c = 0; c < 4; ++c) {
        CHECK_EQ(s1.seeded_chains_view()[static_cast<std::size_t>(c)].size(),
                 static_cast<std::size_t>(1));
        for (std::size_t j = 0; j < center.size(); ++j) {
            CHECK_EQ(s1.seeded_chains_view()[static_cast<std::size_t>(c)][0].values[j],
                     sorted_pop[static_cast<std::size_t>(c)].values[j]);
        }
    }
}

// (3) Mismatched covariance fails before mutating the sampler; ResetSamplerToRandomizedInitialization
// clears custom seed + population + chains and restores Randomize atomically.
void test_em_seeding_dimension_guard_and_reset_fallback() {
    MixtureModel m = make_bimodal_model();
    std::vector<double> p;
    Matrix c(0, 0);
    int iters = 0;
    m.expectation_maximization(p, c, iters);
    std::vector<double> center;
    std::vector<std::vector<double>> cov;
    extract_identified_em(p, c, m.mixture()->component_count(), center, cov);

    IdentitySampler s = make_identified_identity_sampler(5, 4, 20, 12345);
    std::vector<std::vector<double>> bad_cov(4, std::vector<double>(4, 0.0));
    CHECK_THROWS(MixtureAnalysis::populate_sampler_from_em_approximation(m, s, center, bad_cov));
    CHECK_TRUE(s.seeded_population_view().empty());
    CHECK_TRUE(s.seeded_chains_view().empty());

    // Populate then reset to randomized initialization.
    MixtureAnalysis::populate_sampler_from_em_approximation(m, s, center, cov);
    CHECK_EQ(static_cast<int>(s.seeded_population_view().size()), 20);
    MixtureAnalysis::reset_sampler_to_randomized_initialization(s);
    CHECK_TRUE(s.initialize == mcmc::MCMCSampler::InitializationType::Randomize);
    CHECK_TRUE(s.seeded_population_view().empty());
    CHECK_TRUE(s.seeded_chains_view().empty());
    CHECK_TRUE(s.population_matrix().empty());
    for (const auto& chain : s.markov_chains()) CHECK_TRUE(chain.empty());
}

}  // namespace

int main() {
    test_seed_hook_survives_reset();
    test_unseeded_hook_is_empty();
    test_em_seed_determinism_and_identified_population();
    test_em_seeding_dimension_guard_and_reset_fallback();
    return chtest::summary("test_mixture_em_seeding");
}
