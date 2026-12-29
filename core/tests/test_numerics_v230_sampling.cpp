// Unit tests for Numerics v2.3.0 (f97fb00) updates to Sampling (MCMC, Bootstrap,
// LatinHypercube, and StratificationBin):
//   - SNIS: pre-init validation, naive prior subtraction, MAP by fitness vs max log-weight,
//     stable sort by normalized weight, forward inverse-CDF output resampling
//   - NUTS: smoothed step size fixed before first sampling transition, combined
//     LogLikelihoodAndGradient single-eval leaf caching, narrow arithmetic catch,
//     wrong-length gradient rejection, gradient reuse counts and golden draws,
//     fixed-metric mass matrix oracle draws
//   - MCMCReferenceStreams: NUTS analytic + combined bitwise equality and batch-means moments,
//     ARWMH pre-factorized identity proposal reference stream
//   - MCMCSamplerHooks: thread-local current_chain_index() across RWMH, NUTS, nested
//     samplers, exception unwinding, and SNIS (-1)
//   - MCMCPositiveUniform: kSmallestPositiveUniform and next_positive_uniform()
//   - RWMH: try_set_parameters SPD rejection before sampling, golden mean-only draws
//   - MCMCDiagnostics: average_acf lag column 0..50 for full and short chains
//   - MCMCInitialization: generator-overload LHS, failed MAP preserves Initialize=MAP
//   - Bootstrap & PivotalBootstrap: per-replicate RNG stream continuity across retries,
//     failed_attempts() across regular/double/studentized/pivotal runs, run_type_ reset
//   - LatinHypercube: generator overloads (random/median) equivalence, advance, stratification
//   - StratificationBin: compare_to equality before overlap guard and duplicate-bin sorting.
//
// NOTE FOR CMakeLists.txt: compile this target with `-ffp-contract=off` on non-MSVC toolchains
// (matching test_global_optimizers, test_numerics_v230_optimizers, and
// test_numerics_v230_new_optimizers) so clang/GCC on FMA-capable targets (ARM64) match .NET's
// non-contracted IEEE-754 arithmetic in the NUTS golden-draw and ARWMH reference-stream checks.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.hpp"
#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/multivariate/multivariate_normal.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/math/fourier/fourier.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/math/optimization/support/parameter_set.hpp"
#include "corehydro/numerics/sampling/bootstrap/bootstrap.hpp"
#include "corehydro/numerics/sampling/latin_hypercube.hpp"
#include "corehydro/numerics/sampling/mcmc/arwmh.hpp"
#include "corehydro/numerics/sampling/mcmc/base/mcmc_sampler.hpp"
#include "corehydro/numerics/sampling/mcmc/demcz.hpp"
#include "corehydro/numerics/sampling/mcmc/demczs.hpp"
#include "corehydro/numerics/sampling/mcmc/hmc.hpp"
#include "corehydro/numerics/sampling/mcmc/nuts.hpp"
#include "corehydro/numerics/sampling/mcmc/rwmh.hpp"
#include "corehydro/numerics/sampling/mcmc/snis.hpp"
#include "corehydro/numerics/sampling/mcmc/support/mcmc_diagnostics.hpp"
#include "corehydro/numerics/sampling/mcmc/support/mcmc_results.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/sampling/stratification_bin.hpp"
#include "corehydro/numerics/utilities/extension_methods.hpp"

namespace smp = corehydro::numerics::sampling;
namespace mcmc = corehydro::numerics::sampling::mcmc;
namespace dist = corehydro::numerics::distributions;
namespace la = corehydro::numerics::math::linalg;
namespace opt = corehydro::numerics::math::optimization;
namespace num_data = corehydro::numerics::data;
namespace fourier = corehydro::numerics::math::fourier;
namespace ext = corehydro::numerics::utilities;

namespace {

using PriorList = std::vector<std::shared_ptr<dist::UnivariateDistributionBase>>;

std::int64_t double_to_int64_bits(double value) {
    std::int64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

std::uint64_t hash_streams(const mcmc::MCMCSampler& sampler, bool include_chains = true) {
    std::uint64_t hash = 14695981039346656037ULL;
    auto add = [&hash](double value) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int b = 0; b < 8; ++b) {
            hash ^= (bits >> (8 * b)) & 0xFFULL;
            hash *= 1099511628211ULL;
        }
    };
    auto add_lists = [&](const std::vector<std::vector<opt::ParameterSet>>& lists) {
        for (const auto& chain : lists) {
            for (const auto& state : chain) {
                for (double v : state.values) add(v);
                add(state.fitness);
            }
        }
    };
    if (include_chains) add_lists(sampler.markov_chains());
    add_lists(sampler.output());
    return hash;
}

void check_within_mc_error(const mcmc::MCMCSampler& sampler,
                           const std::function<double(const opt::ParameterSet&)>& f,
                           double exact) {
    constexpr int kBatchesPerChain = 10;
    std::vector<double> batch_means;
    for (const auto& chain : sampler.output()) {
        int size = static_cast<int>(chain.size()) / kBatchesPerChain;
        for (int b = 0; b < kBatchesPerChain; ++b) {
            double sum = 0.0;
            for (int i = b * size; i < (b + 1) * size; ++i)
                sum += f(chain[static_cast<std::size_t>(i)]);
            batch_means.push_back(sum / size);
        }
    }
    double mean = 0.0;
    for (double m : batch_means) mean += m;
    mean /= static_cast<double>(batch_means.size());
    double squares = 0.0;
    for (double m : batch_means) squares += (m - mean) * (m - mean);
    double se = std::sqrt(squares / static_cast<double>(batch_means.size() - 1) /
                          static_cast<double>(batch_means.size()));
    CHECK_TRUE(std::fabs(mean - exact) <= 4.0 * se);
}

// =========================================================================================
// 1. Test_SNIS
// =========================================================================================

void test_snis_invalid_settings_rejected_before_map_init() {
    int calls = 0;
    PriorList priors{std::make_shared<dist::Uniform>(0.0, 1.0)};
    mcmc::SNIS sampler(priors, [&calls](const std::vector<double>&) {
        ++calls;
        return 0.0;
    });
    sampler.initialize = mcmc::MCMCSampler::InitializationType::MAP;
    sampler.set_number_of_chains(2);

    bool threw_invalid_arg = false;
    try {
        sampler.sample();
    } catch (const std::invalid_argument&) {
        threw_invalid_arg = true;
    }
    CHECK_TRUE(threw_invalid_arg);
    CHECK_EQ(calls, 0);
}

void test_snis_naive_full_log_posterior_recovers_conjugate() {
    auto prior = std::make_shared<dist::Normal>(0.0, 1.0);
    PriorList priors{prior};
    auto log_posterior = [prior](const std::vector<double>& x) {
        return prior->log_pdf(x[0]) + dist::Normal(x[0], 1.0).log_pdf(2.0);
    };

    mcmc::SNIS sampler(priors, log_posterior);
    sampler.set_iterations(200000);
    sampler.output_length = 10000;
    sampler.set_prng_seed(12345);
    sampler.sample();

    double mean = 0.0;
    double second = 0.0;
    for (const auto& ps : sampler.markov_chains()[0]) {
        mean += ps.weight * ps.values[0];
        second += ps.weight * ps.values[0] * ps.values[0];
    }
    double variance = second - mean * mean;
    CHECK_NEAR(mean, 1.0, 0.01);
    CHECK_NEAR(variance, 0.5, 0.01);
    CHECK_NEAR(sampler.map().values[0], 1.0, 0.01);
}

void test_snis_importance_sampling_sorts_by_weight_and_map_by_fitness() {
    auto prior = std::make_shared<dist::Normal>(0.0, 1.0);
    PriorList priors{prior};
    auto log_posterior = [prior](const std::vector<double>& x) {
        return prior->log_pdf(x[0]) + dist::Normal(x[0], 1.0).log_pdf(2.0);
    };
    dist::MultivariateNormal proposal({0.5}, {{2.0}});

    mcmc::SNIS sampler(priors, log_posterior, proposal);
    sampler.set_iterations(20000);
    sampler.output_length = 1000;
    sampler.set_prng_seed(2024);
    sampler.sample();

    const auto& chain = sampler.markov_chains()[0];
    double sum = 0.0;
    bool fitness_ordered = true;
    double max_fitness = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < chain.size(); ++i) {
        sum += chain[i].weight;
        if (std::isfinite(chain[i].fitness) && chain[i].fitness > max_fitness)
            max_fitness = chain[i].fitness;
        if (i > 0) {
            CHECK_TRUE(chain[i - 1].weight <= chain[i].weight);
            fitness_ordered = fitness_ordered && (chain[i - 1].fitness <= chain[i].fitness);
        }
    }
    CHECK_NEAR(sum, 1.0, 1e-10);
    CHECK_TRUE(!fitness_ordered);
    CHECK_EQ(double_to_int64_bits(sampler.map().fitness), double_to_int64_bits(max_fitness));

    double mean = 0.0;
    for (const auto& p : chain) mean += p.weight * p.values[0];
    CHECK_NEAR(mean, 1.0, 0.02);
}

void test_snis_output_is_inverse_weight_cdf() {
    auto prior = std::make_shared<dist::Normal>(0.0, 1.0);
    PriorList priors{prior};
    auto log_posterior = [prior](const std::vector<double>& x) {
        return prior->log_pdf(x[0]) + dist::Normal(x[0], 0.05).log_pdf(0.3);
    };

    mcmc::SNIS sampler(priors, log_posterior);
    sampler.set_iterations(2000);
    sampler.output_length = 500;
    sampler.set_prng_seed(777);
    sampler.sample();

    const auto& chain = sampler.markov_chains()[0];
    const int L = sampler.output_length;
    double cumulative = chain[0].weight;
    std::size_t j = 0;
    for (int k = 1; k <= L; ++k) {
        double p = static_cast<double>(k) / (L + 1.0);
        while (j + 1 < chain.size() && cumulative < p) {
            ++j;
            cumulative += chain[j].weight;
        }
        CHECK_EQ(double_to_int64_bits(sampler.output()[0][static_cast<std::size_t>(k - 1)].values[0]),
                 double_to_int64_bits(chain[j].values[0]));
    }

    const auto& heaviest = chain.back();
    int heaviest_count = 0;
    for (const auto& o : sampler.output()[0]) {
        if (o.values[0] == heaviest.values[0]) ++heaviest_count;
    }
    CHECK_NEAR(static_cast<double>(heaviest_count), heaviest.weight * (L + 1.0), 1.0);
}

void test_snis_tied_weights_stable() {
    PriorList priors{std::make_shared<dist::Uniform>(0.0, 1.0)};
    auto log_lh = [](const std::vector<double>& x) {
        return x[0] < 0.5 ? 0.0 : -std::numeric_limits<double>::infinity();
    };
    mcmc::SNIS first(priors, log_lh);
    mcmc::SNIS second(priors, log_lh);
    for (auto* s : {&first, &second}) {
        s->set_iterations(100);
        s->output_length = 100;
        s->set_prng_seed(12345);
        s->sample();
    }

    smp::MersenneTwister master(12345);
    auto rnds = ext::next_doubles(master, 100, 1);
    std::vector<double> expected;
    expected.reserve(100);
    for (const auto& r : rnds)
        if (!(r[0] < 0.5)) expected.push_back(r[0]);
    for (const auto& r : rnds)
        if (r[0] < 0.5) expected.push_back(r[0]);

    CHECK_EQ(first.markov_chains()[0].size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        CHECK_EQ(double_to_int64_bits(first.markov_chains()[0][i].values[0]),
                 double_to_int64_bits(expected[i]));
        CHECK_EQ(double_to_int64_bits(first.output()[0][i].values[0]),
                 double_to_int64_bits(second.output()[0][i].values[0]));
    }
}

// =========================================================================================
// 2. Test_NUTS (first sampling transition uses smoothed step size)
// =========================================================================================

void test_nuts_first_sampling_transition_uses_smoothed_step_size() {
    constexpr int kWarmup = 60;
    double last_warmup_step = std::numeric_limits<double>::quiet_NaN();
    double first_sampling_step = std::numeric_limits<double>::quiet_NaN();

    PriorList priors{std::make_shared<dist::Uniform>(-50.0, 50.0),
                     std::make_shared<dist::Uniform>(-50.0, 50.0)};
    auto log_lh = [](const std::vector<double>& x) {
        return -0.5 * (x[0] * x[0] / 4.0 + x[1] * x[1]);
    };

    mcmc::NUTS* sampler_ptr = nullptr;
    auto grad = [&](const std::vector<double>& x) {
        int transition = sampler_ptr->sample_count()[0];
        if (transition == kWarmup) last_warmup_step = sampler_ptr->step_sizes()[0];
        if (transition == kWarmup + 1) first_sampling_step = sampler_ptr->step_sizes()[0];
        return la::Vector(std::vector<double>{-x[0] / 4.0, -x[1]});
    };

    mcmc::NUTS sampler(priors, log_lh, std::nullopt, 0.1, 10, grad);
    sampler_ptr = &sampler;
    sampler.set_number_of_chains(1);
    sampler.set_thinning_interval(1);
    sampler.set_warmup_iterations(kWarmup);
    sampler.set_iterations(150);
    sampler.output_length = 100;
    sampler.set_prng_seed(12345);
    sampler.sample();

    double smoothed = sampler.step_sizes()[0];
    CHECK_EQ(double_to_int64_bits(first_sampling_step), double_to_int64_bits(smoothed));
    CHECK_TRUE(last_warmup_step != smoothed);
}

// =========================================================================================
// 3. Test_NUTS_GradientReuse (v2.3.0 exact counts + golden draws)
// =========================================================================================

void test_nuts_gradient_reuse_v230() {
    constexpr std::array<double, 4> kSd{0.25, 1.0, 2.0, 8.0};
    PriorList priors;
    for (std::size_t j = 0; j < kSd.size(); ++j)
        priors.push_back(std::make_shared<dist::Uniform>(-50.0, 50.0));

    auto log_lh = [&kSd](const std::vector<double>& x) {
        double sum = 0.0;
        for (std::size_t j = 0; j < kSd.size(); ++j) {
            double z = x[j] / kSd[j];
            sum += -0.5 * z * z;
        }
        return sum;
    };

    auto run = [&](bool adapt, int& count) {
        count = 0;
        auto grad = [&count, &kSd](const std::vector<double>& x) {
            ++count;
            la::Vector g(static_cast<int>(kSd.size()));
            for (std::size_t j = 0; j < kSd.size(); ++j)
                g[static_cast<int>(j)] = -x[j] / (kSd[j] * kSd[j]);
            return g;
        };
        mcmc::NUTS sampler(priors, log_lh, std::nullopt, 0.1, 6, grad);
        sampler.adapt_mass_matrix = adapt;
        sampler.set_number_of_chains(2);
        sampler.set_initial_iterations(8);
        sampler.set_thinning_interval(1);
        sampler.set_warmup_iterations(60);
        sampler.set_iterations(150);
        sampler.output_length = 100;
        sampler.set_prng_seed(12345);
        sampler.sample();
        return sampler;
    };

    int adapted_calls = 0;
    auto adapted = run(true, adapted_calls);
    CHECK_EQ(adapted_calls, 4599);

    int fixed_calls = 0;
    auto fixed = run(false, fixed_calls);
    CHECK_EQ(fixed_calls, 12041);

    // Pin leading golden draws from Test_NUTS_GradientReuse.cs @ f97fb00.
    static constexpr std::array<std::int64_t, 16> kAdaptedFirst4{
        -4628803838224638915LL, -4614259607649821298LL, 4603662010922677129LL, 4622225994844806520LL,
        -4628803838224638915LL, -4614259607649821298LL, 4603662010922677129LL, 4622225994844806520LL,
         4595458641086650182LL,  4609367443672335074LL,-4619529541039500751LL, 4610870404054544500LL,
         4595458641086650182LL,  4609367443672335074LL,-4619529541039500751LL, 4610870404054544500LL,
    };
    static constexpr std::array<std::int64_t, 16> kFixedFirst4{
         4602855732565887118LL, -4626732739343075846LL, -4612640245923166201LL, 4618160763352123902LL,
         4602277981951387782LL, -4624170161668334083LL, -4611632774089779095LL, 4618057012897232669LL,
        -4623249125958758910LL, -4620820913024834320LL, -4614671634791966127LL, 4618057360074831607LL,
         4594694098991460071LL,  4602333501525376794LL, -4618848157220165321LL, 4614234000573107879LL,
    };
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            CHECK_EQ(double_to_int64_bits(adapted.output()[0][i].values[j]),
                     kAdaptedFirst4[i * 4 + j]);
            CHECK_EQ(double_to_int64_bits(fixed.output()[0][i].values[j]),
                     kFixedFirst4[i * 4 + j]);
        }
    }
}

// =========================================================================================
// 4. Test_NUTS_MassMatrix (fixed-metric captured draws @ f97fb00)
// =========================================================================================

void test_nuts_mass_matrix_adaptation_disabled_v230() {
    std::array<double, 6> sd{};
    double lo = std::log10(1e-2);
    double hi = std::log10(1e1);
    for (int j = 0; j < 6; ++j)
        sd[static_cast<std::size_t>(j)] = std::pow(10.0, lo + (hi - lo) * j / 5.0);

    PriorList priors;
    for (int j = 0; j < 6; ++j)
        priors.push_back(std::make_shared<dist::Uniform>(-1000.0, 1000.0));

    auto log_lh = [&sd](const std::vector<double>& x) {
        double sum = 0.0;
        for (std::size_t j = 0; j < sd.size(); ++j) {
            double z = x[j] / sd[j];
            sum += -0.5 * z * z;
        }
        return sum;
    };
    auto grad = [&sd](const std::vector<double>& x) {
        la::Vector g(6);
        for (std::size_t j = 0; j < sd.size(); ++j)
            g[static_cast<int>(j)] = -x[j] / (sd[j] * sd[j]);
        return g;
    };

    mcmc::NUTS sampler(priors, log_lh, std::nullopt, 0.1, 6, grad);
    sampler.set_number_of_chains(1);
    sampler.set_initial_iterations(1);
    sampler.set_thinning_interval(1);
    sampler.set_warmup_iterations(60);
    sampler.set_iterations(150);
    sampler.output_length = 100;
    sampler.set_prng_seed(12345);
    sampler.adapt_mass_matrix = false;
    sampler.sample();

    auto check_close = [](double expected, double actual) {
        double tol = 1e-12 * std::max(1.0, std::fabs(expected));
        CHECK_NEAR(actual, expected, tol);
    };

    check_close(0.010797384971651152, sampler.step_sizes()[0]);
    check_close(58.2, sampler.mean_leapfrog_steps()[0]);

    constexpr std::array<double, 6> kFirstDraw{
        0.0002907230175912684, 0.07090381987229387, -0.059334975966023884,
        -0.1254512842596425, 0.25517195065783094, 0.7036398700632396};
    constexpr std::array<double, 6> kLastDraw{
        0.0031420309652544004, 0.020417669938692033, -0.044381707666251304,
        -0.49162183682038674, -0.06586135399516972, -1.6187021162187583};
    const auto& last = sampler.output()[0].back();
    for (std::size_t j = 0; j < 6; ++j) {
        check_close(kFirstDraw[j], sampler.output()[0][0].values[j]);
        check_close(kLastDraw[j], last.values[j]);
    }
}

// =========================================================================================
// 5. Test_MCMCReferenceStreams
// =========================================================================================

void test_mcmc_reference_streams() {
    constexpr std::array<double, 5> kSd{0.5, 1.0, 2.0, 4.0, 8.0};
    auto make_priors = [&]() {
        PriorList priors;
        for (std::size_t i = 0; i < kSd.size(); ++i)
            priors.push_back(std::make_shared<dist::Uniform>(-50.0, 50.0));
        return priors;
    };
    auto log_lh = [&kSd](const std::vector<double>& x) {
        double sum = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i)
            sum += -0.5 * x[i] * x[i] / (kSd[i] * kSd[i]);
        return sum;
    };
    auto grad = [&kSd](const std::vector<double>& x) {
        la::Vector g(static_cast<int>(x.size()));
        for (std::size_t i = 0; i < x.size(); ++i)
            g[static_cast<int>(i)] = -x[i] / (kSd[i] * kSd[i]);
        return g;
    };
    auto configure = [](mcmc::MCMCSampler& s, int thinning) {
        s.set_prng_seed(2468);
        s.set_number_of_chains(4);
        s.set_iterations(600);
        s.set_warmup_iterations(150);
        s.set_thinning_interval(thinning);
        s.output_length = 400;
    };

    // (a) Separate analytic gradient vs combined LogLikelihoodAndGradient: bitwise equal!
    mcmc::NUTS separate(make_priors(), log_lh, std::nullopt, 0.1, 10, grad);
    configure(separate, 1);
    separate.sample();

    int lh_calls = 0;
    int grad_calls = 0;
    int combined_calls = 0;
    mcmc::NUTS combined(
        make_priors(),
        [&](const std::vector<double>& x) {
            ++lh_calls;
            return log_lh(x);
        },
        std::nullopt, 0.1, 10,
        [&](const std::vector<double>& x) {
            ++grad_calls;
            return grad(x);
        });
    combined.set_log_likelihood_and_gradient_function(
        [&](const std::vector<double>& x) -> std::pair<double, std::vector<double>> {
            ++combined_calls;
            return {log_lh(x), grad(x).to_array()};
        });
    configure(combined, 1);
    combined.sample();

    CHECK_EQ(hash_streams(combined), hash_streams(separate));
    CHECK_EQ(lh_calls, combined.initial_iterations());
    CHECK_EQ(grad_calls, 0);
    CHECK_TRUE(combined_calls > 0);

    for (std::size_t j = 0; j < kSd.size(); ++j) {
        check_within_mc_error(combined, [j](const opt::ParameterSet& s) { return s.values[j]; }, 0.0);
        check_within_mc_error(
            combined, [j](const opt::ParameterSet& s) { return s.values[j] * s.values[j]; },
            kSd[j] * kSd[j]);
    }

    // (b) Wrong-length gradient throws std::invalid_argument("Vectors must be the same length.").
    {
        mcmc::NUTS bad_grad(
            make_priors(), log_lh, std::nullopt, 0.1, 10,
            [](const std::vector<double>& x) { return la::Vector(static_cast<int>(x.size()) - 1); });
        configure(bad_grad, 1);
        bool threw = false;
        std::string msg;
        try {
            bad_grad.sample();
        } catch (const std::invalid_argument& e) {
            threw = true;
            msg = e.what();
        }
        CHECK_TRUE(threw);
        CHECK_EQ(msg, std::string("Vectors must be the same length."));
    }
    {
        mcmc::NUTS bad_combined(make_priors(), log_lh);
        bad_combined.log_likelihood_and_gradient_function =
            [&](const std::vector<double>& x) -> std::pair<double, std::vector<double>> {
                return {log_lh(x), std::vector<double>(x.size() - 1, 0.0)};
            };
        configure(bad_combined, 1);
        CHECK_THROWS_MSG(bad_combined.sample(), "Vectors must be the same length.");
    }

    // (c) User exception from gradient propagates unwrapped from initialization after 1 call.
    {
        int calls = 0;
        mcmc::NUTS throwing(
            make_priors(), log_lh, std::nullopt, 0.1, 10,
            [&calls](const std::vector<double>&) -> la::Vector {
                ++calls;
                throw std::runtime_error("gradient failed");
            });
        configure(throwing, 1);
        bool threw = false;
        std::string msg;
        try {
            throwing.sample();
        } catch (const std::runtime_error& e) {
            threw = true;
            msg = e.what();
        }
        CHECK_TRUE(threw);
        CHECK_EQ(msg, std::string("gradient failed"));
        CHECK_EQ(calls, 1);
    }

    // (d) Arithmetic failure (std::domain_error) in find_reasonable_epsilon still falls back
    // to initial_step_size_ cleanly.
    {
        int init_calls = 0;
        PriorList p1{std::make_shared<dist::Uniform>(-10.0, 10.0)};
        mcmc::NUTS domain_fallback(
            p1, [](const std::vector<double>& x) { return -0.5 * x[0] * x[0]; },
            std::nullopt, 0.25, 4,
            [&init_calls](const std::vector<double>& x) -> la::Vector {
                if (mcmc::MCMCSampler::current_chain_index() == -1) {
                    ++init_calls;
                    throw std::domain_error("non-finite derivative");
                }
                return la::Vector(std::vector<double>{-x[0]});
            });
        domain_fallback.set_number_of_chains(1);
        domain_fallback.set_initial_iterations(2);
        domain_fallback.set_thinning_interval(1);
        domain_fallback.set_warmup_iterations(20);
        domain_fallback.set_iterations(100);
        domain_fallback.output_length = 100;
        domain_fallback.set_prng_seed(12345);
        domain_fallback.sample();
        CHECK_TRUE(init_calls > 0);
        CHECK_EQ(domain_fallback.output()[0].size(), std::size_t{100});
    }

    // (e) ARWMH reference stream: exercises both pre-factorized identity and adaptive branches.
    {
        mcmc::ARWMH arwmh(make_priors(), log_lh);
        configure(arwmh, 10);
        arwmh.sample();
        // Cross-platform output-only reference hash from Test_MCMCReferenceStreams.cs @ f97fb00.
        CHECK_EQ(hash_streams(arwmh, false), 0x98C5098077CDD1DDULL);
        for (std::size_t j = 0; j < kSd.size(); ++j) {
            check_within_mc_error(arwmh, [j](const opt::ParameterSet& s) { return s.values[j]; }, 0.0);
            check_within_mc_error(
                arwmh, [j](const opt::ParameterSet& s) { return s.values[j] * s.values[j]; },
                kSd[j] * kSd[j]);
        }
        // Check deterministic reproducibility across repeated runs.
        mcmc::ARWMH arwmh2(make_priors(), log_lh);
        configure(arwmh2, 10);
        arwmh2.sample();
        CHECK_EQ(hash_streams(arwmh), hash_streams(arwmh2));
    }

    // (f) NUTS numerical gradient reproduces target moments within 4 MC SE.
    {
        mcmc::NUTS numerical(make_priors(), log_lh);
        configure(numerical, 1);
        numerical.sample();
        for (std::size_t j = 0; j < kSd.size(); ++j) {
            check_within_mc_error(
                numerical, [j](const opt::ParameterSet& s) { return s.values[j]; }, 0.0);
            check_within_mc_error(
                numerical, [j](const opt::ParameterSet& s) { return s.values[j] * s.values[j]; },
                kSd[j] * kSd[j]);
        }
    }

    // (g) DEMCz, DEMCzs (including snooker branch), and HMC exercise next_positive_uniform
    // deterministically and reproduce across seeded runs.
    {
        PriorList p2{std::make_shared<dist::Uniform>(-10.0, 10.0),
                     std::make_shared<dist::Uniform>(-10.0, 10.0)};
        auto ll2 = [](const std::vector<double>& x) {
            return -0.5 * (x[0] * x[0] + x[1] * x[1]);
        };

        auto run_demcz = [&]() {
            mcmc::DEMCz s(p2, ll2);
            s.set_prng_seed(12345);
            s.set_number_of_chains(4);
            s.set_initial_iterations(20);
            s.set_iterations(120);
            s.set_warmup_iterations(30);
            s.set_thinning_interval(1);
            s.output_length = 100;
            s.sample();
            return s;
        };
        auto d1 = run_demcz();
        auto d2 = run_demcz();
        CHECK_EQ(hash_streams(d1), hash_streams(d2));
        CHECK_TRUE(d1.accept_count()[0] > 0);

        auto run_demczs = [&]() {
            mcmc::DEMCzs s(p2, ll2);
            s.set_prng_seed(12345);
            s.set_number_of_chains(4);
            s.set_initial_iterations(20);
            s.set_iterations(120);
            s.set_warmup_iterations(30);
            s.set_thinning_interval(1);
            s.snooker_threshold = 0.25;  // ensure snooker branch runs
            s.output_length = 100;
            s.sample();
            return s;
        };
        auto ds1 = run_demczs();
        auto ds2 = run_demczs();
        CHECK_EQ(hash_streams(ds1), hash_streams(ds2));
        CHECK_TRUE(ds1.accept_count()[0] > 0);

        auto run_hmc = [&]() {
            auto grad2 = [](const std::vector<double>& x) {
                return la::Vector(std::vector<double>{-x[0], -x[1]});
            };
            mcmc::HMC s(p2, ll2, std::nullopt, 0.2, 5, grad2);
            s.set_prng_seed(12345);
            s.set_number_of_chains(2);
            s.set_initial_iterations(10);
            s.set_iterations(120);
            s.set_warmup_iterations(30);
            s.set_thinning_interval(1);
            s.output_length = 100;
            s.sample();
            return s;
        };
        auto h1 = run_hmc();
        auto h2 = run_hmc();
        CHECK_EQ(hash_streams(h1), hash_streams(h2));
        CHECK_TRUE(h1.accept_count()[0] > 0);
    }
}

// =========================================================================================
// 6. Test_MCMCSamplerHooks (current_chain_index)
// =========================================================================================

void test_current_chain_index_hooks() {
    // Outside sampling it is -1.
    CHECK_EQ(mcmc::MCMCSampler::current_chain_index(), -1);

    auto std_normal = [](const std::vector<double>& x) {
        return -0.5 * (x[0] * x[0] + x[1] * x[1]);
    };
    auto build_rwmh = [&](mcmc::LogLikelihood ll) {
        PriorList priors{std::make_shared<dist::Uniform>(-10.0, 10.0),
                         std::make_shared<dist::Uniform>(-10.0, 10.0)};
        mcmc::RWMH s(priors, std::move(ll), la::Matrix::identity(2) * 0.5);
        s.set_prng_seed(12345);
        s.set_number_of_chains(4);
        s.set_iterations(200);
        s.set_warmup_iterations(50);
        s.set_thinning_interval(2);
        s.output_length = 100;
        return s;
    };

    // RWMH: init sees -1, each chain sees 0..3, restored to -1 after sampling, draws identical.
    std::array<int, 5> calls{};
    int out_of_range = 0;
    auto tracking = build_rwmh([&](const std::vector<double>& x) {
        int slot = mcmc::MCMCSampler::current_chain_index() + 1;
        if (slot < 0 || slot >= 5) {
            ++out_of_range;
        } else {
            ++calls[static_cast<std::size_t>(slot)];
        }
        return std_normal(x);
    });
    tracking.sample();

    CHECK_EQ(out_of_range, 0);
    CHECK_TRUE(calls[0] > 0);
    for (std::size_t c = 1; c < calls.size(); ++c) CHECK_TRUE(calls[c] > 0);
    CHECK_EQ(mcmc::MCMCSampler::current_chain_index(), -1);

    auto plain = build_rwmh(std_normal);
    plain.sample();
    CHECK_EQ(hash_streams(tracking), hash_streams(plain));

    // NUTS gradient delegate sees chain indices 0 and 1 (and -1 during init).
    {
        std::array<int, 3> seen{};
        auto grad = [&seen](const std::vector<double>& x) {
            int idx = mcmc::MCMCSampler::current_chain_index();
            if (idx >= -1 && idx <= 1) ++seen[static_cast<std::size_t>(idx + 1)];
            return la::Vector(std::vector<double>{-x[0]});
        };
        PriorList priors{std::make_shared<dist::Uniform>(-10.0, 10.0)};
        mcmc::NUTS nuts(priors, [](const std::vector<double>& x) { return -0.5 * x[0] * x[0]; },
                        std::nullopt, 0.1, 10, grad);
        nuts.set_prng_seed(12345);
        nuts.set_number_of_chains(2);
        nuts.set_iterations(100);
        nuts.set_warmup_iterations(50);
        nuts.set_thinning_interval(1);
        nuts.output_length = 100;
        nuts.sample();
        CHECK_TRUE(seen[0] > 0);
        CHECK_TRUE(seen[1] > 0);
        CHECK_TRUE(seen[2] > 0);
        CHECK_EQ(mcmc::MCMCSampler::current_chain_index(), -1);
    }

    // Exception inside chain callback restores current_chain_index() to -1 via RAII guard.
    {
        auto throwing = build_rwmh([](const std::vector<double>& x) -> double {
            if (mcmc::MCMCSampler::current_chain_index() == 0)
                throw std::runtime_error("boom");
            return -0.5 * (x[0] * x[0] + x[1] * x[1]);
        });
        CHECK_THROWS(throwing.sample());
        CHECK_EQ(mcmc::MCMCSampler::current_chain_index(), -1);
    }

    // Nested sampler inside callback restores the outer chain index cleanly.
    {
        bool ran_nested = false;
        int outer_after_nested = -999;
        auto nested_outer = build_rwmh([&](const std::vector<double>& x) {
            int outer_idx = mcmc::MCMCSampler::current_chain_index();
            if (!ran_nested && outer_idx == 2) {
                ran_nested = true;
                PriorList p1{std::make_shared<dist::Uniform>(-5.0, 5.0)};
                mcmc::RWMH inner(p1, [](const std::vector<double>& v) { return -0.5 * v[0] * v[0]; },
                                 la::Matrix::identity(1));
                inner.set_number_of_chains(1);
                inner.set_initial_iterations(2);
                inner.set_iterations(100);
                inner.set_warmup_iterations(10);
                inner.set_thinning_interval(1);
                inner.output_length = 100;
                inner.sample();
                outer_after_nested = mcmc::MCMCSampler::current_chain_index();
            }
            return std_normal(x);
        });
        nested_outer.sample();
        CHECK_TRUE(ran_nested);
        CHECK_EQ(outer_after_nested, 2);
        CHECK_EQ(mcmc::MCMCSampler::current_chain_index(), -1);
    }

    // SNIS has no chains and never changes current_chain_index().
    {
        bool all_minus_one = true;
        PriorList priors{std::make_shared<dist::Uniform>(0.0, 1.0)};
        mcmc::SNIS snis(priors, [&all_minus_one](const std::vector<double>&) {
            if (mcmc::MCMCSampler::current_chain_index() != -1) all_minus_one = false;
            return 0.0;
        });
        snis.set_iterations(100);
        snis.output_length = 100;
        snis.sample();
        CHECK_TRUE(all_minus_one);
        CHECK_EQ(mcmc::MCMCSampler::current_chain_index(), -1);
    }
}

// =========================================================================================
// 7. Test_MCMCPositiveUniform
// =========================================================================================

void test_mcmc_positive_uniform() {
    const double smallest = mcmc::MCMCSampler::kSmallestPositiveUniform;
    CHECK_EQ(double_to_int64_bits(smallest), double_to_int64_bits(std::pow(2.0, -32.0)));

    double log_u = std::log(smallest);
    CHECK_NEAR(log_u, -32.0 * std::log(2.0), 1e-12);
    CHECK_TRUE(log_u > -std::numeric_limits<double>::infinity());

    double z = dist::Normal::standard_z(smallest);
    CHECK_NEAR(dist::Normal().cdf(z), smallest, 1e-6 * smallest);
    CHECK_TRUE(z > -6.3 && z < -6.2);

    // Non-zero MersenneTwister draws pass through unchanged and advance rng once per call.
    smp::MersenneTwister rng_ref(12345);
    smp::MersenneTwister rng_pos(12345);
    for (int i = 0; i < 64; ++i) {
        double expected = rng_ref.next_double();
        double actual = mcmc::MCMCSampler::next_positive_uniform(rng_pos);
        double mapped = expected > 0.0 ? expected : smallest;
        CHECK_EQ(double_to_int64_bits(actual), double_to_int64_bits(mapped));
    }
}

// =========================================================================================
// 8. Test_RWMH (singular proposal rejected before sampling + mean-only golden draws)
// =========================================================================================

void test_rwmh_v230() {
    // Singular and non-PD proposals rejected before sampling starts.
    {
        PriorList priors{std::make_shared<dist::Uniform>(-10.0, 10.0),
                         std::make_shared<dist::Uniform>(-10.0, 10.0)};
        la::Matrix zero_mat(2, 2);
        la::Matrix indef_mat(std::vector<std::vector<double>>{{1.0, 2.0}, {2.0, 1.0}});
        for (const auto& sigma : {zero_mat, indef_mat}) {
            mcmc::RWMH sampler(
                priors,
                [](const std::vector<double>& x) { return -0.5 * (x[0] * x[0] + x[1] * x[1]); },
                sigma);
            sampler.initialize = mcmc::MCMCSampler::InitializationType::Randomize;
            bool threw_invalid_arg = false;
            std::string msg;
            try {
                sampler.sample();
            } catch (const std::invalid_argument& e) {
                threw_invalid_arg = true;
                msg = e.what();
            }
            CHECK_TRUE(threw_invalid_arg);
            CHECK_TRUE(msg.find("symmetric positive-definite") != std::string::npos);
            CHECK_EQ(sampler.sample_count()[0], 0);
        }
    }

    // Golden reference draws from Test_RWMH_MeanOnlyProposalUpdate_ReproducesReferenceDrawsExactly.
    {
        const std::vector<double> sample{
            6290, 2700, 13100, 16900, 14600, 9600, 7740, 8490, 8130, 12000, 17200, 15000,
            12400, 6960, 6500, 5840, 10400, 18800, 21400, 22600, 14200, 11000, 12800, 15700,
            4740, 6950, 11800, 12100, 20600, 14600, 14600, 8900, 10600, 14200, 14100, 14100,
            12500, 7530, 13400, 17600, 13400, 19200, 16900, 15500, 14500, 21900, 10400, 7460};
        dist::Normal norm_dist;
        std::vector<double> initials, lowers, uppers;
        norm_dist.get_parameter_constraints(sample, initials, lowers, uppers);
        PriorList priors{
            std::make_shared<dist::Uniform>(lowers[0], uppers[0]),
            std::make_shared<dist::Uniform>(lowers[1], uppers[1])};
        auto log_lh = [&sample](const std::vector<double>& x) {
            return dist::Normal(x[0], x[1]).log_likelihood(sample);
        };
        la::Matrix proposal(2, 2);
        proposal(0, 0) = 500.0 * 500.0;
        proposal(1, 1) = 300.0 * 300.0;

        mcmc::RWMH sampler(priors, log_lh, proposal);
        sampler.initialize = mcmc::MCMCSampler::InitializationType::Randomize;
        sampler.set_prng_seed(12345);
        sampler.set_number_of_chains(2);
        sampler.set_iterations(200);
        sampler.set_warmup_iterations(100);
        sampler.set_thinning_interval(1);
        sampler.output_length = 100;
        sampler.sample();

        CHECK_NEAR(sampler.output()[0][0].values[0], 11934.435149791721, 1e-10);
        CHECK_NEAR(sampler.output()[0][0].values[1], 4526.5732644023383, 1e-10);
        CHECK_NEAR(sampler.output()[0][0].fitness, -474.22548961374116, 1e-10);
        CHECK_EQ(sampler.accept_count()[0], 178);
        CHECK_EQ(sampler.accept_count()[1], 209);
        CHECK_NEAR(sampler.map().values[0], 12729.094200262518, 1e-10);
        CHECK_NEAR(sampler.map().values[1], 4543.2396366299008, 1e-10);
        CHECK_NEAR(sampler.map().fitness, -473.59481939858011, 1e-10);
    }
}

// =========================================================================================
// 9. Test_MCMCDiagnostics (average_acf lag column 0..50)
// =========================================================================================

void test_mcmc_diagnostics_average_acf_lag_column() {
    std::vector<std::vector<opt::ParameterSet>> chains(4);
    for (int chain = 0; chain < 4; ++chain) {
        for (int iteration = 1; iteration <= 64; ++iteration) {
            volatile double base = ((iteration * 17 + chain * 11) % 31) / 10.0;
            volatile double offset = chain * 0.05;
            double value = base + offset;
            chains[static_cast<std::size_t>(chain)].emplace_back(std::vector<double>{value}, 0.0);
        }
    }

    auto res = mcmc::effective_sample_size(chains);
    std::array<double, 51> expected{};
    for (const auto& chain : chains) {
        std::vector<double> vals(chain.size());
        for (std::size_t i = 0; i < chain.size(); ++i) vals[i] = chain[i].values[0];
        auto acf = fourier::autocorrelation(vals, 50);
        CHECK_TRUE(acf.has_value());
        for (std::size_t lag = 0; lag < acf->size(); ++lag)
            expected[lag] += (*acf)[lag][1] / static_cast<double>(chains.size());
    }
    for (std::size_t lag = 0; lag <= 50; ++lag) {
        CHECK_EQ(res.average_acf[0][lag][0], static_cast<double>(lag));
        CHECK_EQ(double_to_int64_bits(res.average_acf[0][lag][1]),
                 double_to_int64_bits(expected[lag]));
    }

    // Short chains (< 51 draws): column 0 still holds 0..50, column 1 is 0 past chain length.
    std::vector<std::vector<opt::ParameterSet>> short_chains(2);
    for (int c = 0; c < 2; ++c) {
        for (int i = 0; i < 10; ++i) {
            short_chains[static_cast<std::size_t>(c)].emplace_back(
                std::vector<double>{static_cast<double>((i * 7 + c) % 5), i * 0.5}, 0.0);
        }
    }
    auto short_res = mcmc::effective_sample_size(short_chains);
    CHECK_EQ(short_res.average_acf.size(), std::size_t{2});
    for (const auto& mat : short_res.average_acf) {
        for (std::size_t lag = 0; lag <= 50; ++lag)
            CHECK_EQ(mat[lag][0], static_cast<double>(lag));
        for (std::size_t lag = 10; lag <= 50; ++lag)
            CHECK_EQ(mat[lag][1], 0.0);
    }
}

// =========================================================================================
// 10. Test_MCMCInitialization
// =========================================================================================

class InitializableRwmh : public mcmc::RWMH {
   public:
    InitializableRwmh(PriorList priors, mcmc::LogLikelihood ll)
        : mcmc::RWMH(std::move(priors), std::move(ll), la::Matrix::identity(1)) {}
    void initialize_only() { (void)initialize_chains(); }
};

void test_mcmc_initialization_v230() {
    // Random initialization matches LatinHypercube::random(N, D, sub_prng) where
    // sub_prng(MersenneTwister(seed).next()).
    {
        PriorList priors{std::make_shared<dist::Normal>(1.0, 2.0),
                         std::make_shared<dist::Uniform>(-3.0, 7.0)};
        std::vector<std::vector<double>> evaluated;
        InitializableRwmh sampler(priors, [&evaluated](const std::vector<double>& x) {
            evaluated.push_back(x);
            return -0.5 * (x[0] * x[0] + x[1] * x[1]);
        });
        sampler.set_prng_seed(98765);
        sampler.set_number_of_chains(2);
        sampler.set_initial_iterations(25);
        sampler.initialize_only();

        smp::MersenneTwister master(98765);
        smp::MersenneTwister sub_prng(static_cast<std::uint32_t>(master.next()));
        auto lhs = smp::LatinHypercube::random(25, 2, sub_prng);
        CHECK_EQ(evaluated.size(), std::size_t{25});
        CHECK_EQ(double_to_int64_bits(evaluated[0][0]), double_to_int64_bits(priors[0]->mean()));
        CHECK_EQ(double_to_int64_bits(evaluated[0][1]), double_to_int64_bits(priors[1]->mean()));
        for (std::size_t i = 1; i < 25; ++i) {
            CHECK_EQ(double_to_int64_bits(evaluated[i][0]),
                     double_to_int64_bits(priors[0]->inverse_cdf(lhs[i][0])));
            CHECK_EQ(double_to_int64_bits(evaluated[i][1]),
                     double_to_int64_bits(priors[1]->inverse_cdf(lhs[i][1])));
        }
    }

    // Failed MAP keeps initialize == MAP, matches Randomize bitwise, and retries MAP on re-run.
    {
        auto build = [](mcmc::MCMCSampler::InitializationType init_type) {
            PriorList priors{std::make_shared<dist::Uniform>(-5.0, 5.0),
                             std::make_shared<dist::Uniform>(-5.0, 5.0)};
            mcmc::RWMH s(priors, [](const std::vector<double>&) { return 0.0; },
                         la::Matrix::identity(2));
            s.set_prng_seed(4321);
            s.set_number_of_chains(2);
            s.set_iterations(200);
            s.set_warmup_iterations(50);
            s.set_thinning_interval(1);
            s.output_length = 100;
            s.initialize = init_type;
            return s;
        };

        auto map_sampler = build(mcmc::MCMCSampler::InitializationType::MAP);
        map_sampler.sample();
        CHECK_TRUE(map_sampler.map_initialization_failed());
        CHECK_TRUE(map_sampler.initialize == mcmc::MCMCSampler::InitializationType::MAP);

        auto rand_sampler = build(mcmc::MCMCSampler::InitializationType::Randomize);
        rand_sampler.sample();
        for (int c = 0; c < map_sampler.number_of_chains(); ++c) {
            const auto ci = static_cast<std::size_t>(c);
            CHECK_EQ(map_sampler.output()[ci].size(), rand_sampler.output()[ci].size());
            for (std::size_t i = 0; i < map_sampler.output()[ci].size(); ++i) {
                for (std::size_t j = 0; j < 2; ++j) {
                    CHECK_EQ(double_to_int64_bits(map_sampler.output()[ci][i].values[j]),
                             double_to_int64_bits(rand_sampler.output()[ci][i].values[j]));
                }
            }
        }

        // Second run on the same instance attempts MAP again.
        map_sampler.resume_simulation = false;
        map_sampler.reset();
        CHECK_TRUE(!map_sampler.map_initialization_failed());
        map_sampler.sample();
        CHECK_TRUE(map_sampler.map_initialization_failed());
        CHECK_TRUE(map_sampler.initialize == mcmc::MCMCSampler::InitializationType::MAP);
    }
}

// =========================================================================================
// 11. Test_Bootstrap & Test_PivotalBootstrap
// =========================================================================================

void test_bootstrap_v230() {
    // (a) FailedAttempts counts thrown attempts and resets to 0 on a clean run.
    {
        int call_count = 0;
        opt::ParameterSet orig({100.0, 15.0}, std::numeric_limits<double>::quiet_NaN());
        smp::Bootstrap<std::vector<double>> boot(std::vector<double>{}, orig);
        boot.replicates = 200;
        boot.max_retries = 3;
        boot.prng_seed = 12345;
        boot.resample_function = [](const std::vector<double>&, const opt::ParameterSet& ps,
                                    smp::MersenneTwister& rng) {
            dist::Normal d(ps.values[0], ps.values[1]);
            std::vector<double> out(30);
            for (double& v : out) v = d.inverse_cdf(rng.next_double());
            return out;
        };
        auto clean_fit = [](const std::vector<double>& s) {
            return opt::ParameterSet({num_data::mean(s), num_data::standard_deviation(s)},
                                     std::numeric_limits<double>::quiet_NaN());
        };
        boot.fit_function = [&](const std::vector<double>& s) {
            if (++call_count % 10 == 0) throw std::runtime_error("Simulated failure");
            return clean_fit(s);
        };
        boot.statistic_function = [](const opt::ParameterSet& ps) {
            return std::vector<double>{ps.values[0]};
        };

        boot.run();
        CHECK_EQ(boot.failed_attempts(), call_count / 10);
        CHECK_EQ(boot.replicates - boot.failed_replicates() + boot.failed_attempts(), call_count);

        boot.fit_function = clean_fit;
        boot.run();
        CHECK_EQ(boot.failed_attempts(), 0);
        CHECK_EQ(boot.failed_replicates(), 0);
    }

    // (b) All fail -> failed_attempts == replicates * max_retries.
    {
        opt::ParameterSet orig({0.0}, std::numeric_limits<double>::quiet_NaN());
        smp::Bootstrap<std::vector<double>> boot(std::vector<double>{}, orig);
        boot.replicates = 25;
        boot.max_retries = 4;
        boot.resample_function = [](const std::vector<double>&, const opt::ParameterSet&,
                                    smp::MersenneTwister& rng) {
            return std::vector<double>{rng.next_double()};
        };
        boot.fit_function = [](const std::vector<double>&) -> opt::ParameterSet {
            throw std::runtime_error("always fails");
        };
        boot.statistic_function = [](const opt::ParameterSet& ps) {
            return std::vector<double>{ps.values[0]};
        };
        boot.run();
        CHECK_EQ(boot.failed_replicates(), 25);
        CHECK_EQ(boot.failed_attempts(), 100);
    }

    // (c) Retries continue the replicate's own RNG stream (Test_Retries_ContinueTheReplicateStream).
    {
        std::vector<double> draws;
        int fits = 0;
        opt::ParameterSet orig({0.0}, std::numeric_limits<double>::quiet_NaN());
        smp::Bootstrap<std::vector<double>> boot(std::vector<double>{}, orig);
        boot.replicates = 1;
        boot.prng_seed = 2468;
        boot.max_retries = 5;
        boot.resample_function = [&draws](const std::vector<double>&, const opt::ParameterSet&,
                                          smp::MersenneTwister& rng) {
            std::vector<double> sample{rng.next_double(), rng.next_double(), rng.next_double()};
            draws.insert(draws.end(), sample.begin(), sample.end());
            return sample;
        };
        boot.fit_function = [&fits](const std::vector<double>& sample) {
            if (++fits <= 2) throw std::runtime_error("Simulated failure");
            return opt::ParameterSet({num_data::mean(sample)},
                                     std::numeric_limits<double>::quiet_NaN());
        };
        boot.statistic_function = [](const opt::ParameterSet& ps) {
            return std::vector<double>{ps.values[0]};
        };
        boot.run();

        smp::MersenneTwister master(2468);
        auto seeds = ext::next_integers(master, 1);
        smp::MersenneTwister ref(static_cast<std::uint32_t>(seeds[0]));
        CHECK_EQ(draws.size(), std::size_t{9});
        for (double d : draws) {
            CHECK_EQ(double_to_int64_bits(d), double_to_int64_bits(ref.next_double()));
        }
        CHECK_EQ(boot.failed_attempts(), 2);
        CHECK_EQ(boot.failed_replicates(), 0);
    }

    // (d) Double bootstrap counts both inner and outer thrown attempts and continues stream.
    {
        int outer_calls = 0;
        int inner_calls = 0;
        opt::ParameterSet orig({10.0}, std::numeric_limits<double>::quiet_NaN());
        smp::Bootstrap<std::vector<double>> boot(std::vector<double>{10.0}, orig);
        boot.replicates = 3;
        boot.max_retries = 3;
        boot.prng_seed = 77;
        boot.resample_function = [](const std::vector<double>&, const opt::ParameterSet& ps,
                                    smp::MersenneTwister& rng) {
            return std::vector<double>{ps.values[0] + rng.next_double(),
                                       ps.values[0] + rng.next_double()};
        };
        boot.fit_function = [&](const std::vector<double>& s) {
            if (s[0] < 11.0 && ++outer_calls == 1) {
                throw std::runtime_error("outer fail");
            }
            if (++inner_calls % 5 == 0) throw std::runtime_error("inner fail");
            return opt::ParameterSet({num_data::mean(s)},
                                     std::numeric_limits<double>::quiet_NaN());
        };
        boot.statistic_function = [](const opt::ParameterSet& ps) {
            return std::vector<double>{ps.values[0]};
        };
        boot.run_double_bootstrap(6);
        CHECK_TRUE(boot.failed_attempts() >= 2);
        CHECK_EQ(boot.failed_replicates(), 0);
    }

    // (e) Studentized bootstrap resets run_type_ to None on early failure AND counts inner fails.
    {
        opt::ParameterSet orig({5.0}, std::numeric_limits<double>::quiet_NaN());
        smp::Bootstrap<std::vector<double>> boot(std::vector<double>{5.0}, orig);
        boot.replicates = 10;
        boot.inner_replicates = 5;
        boot.max_retries = 3;
        boot.prng_seed = 99;
        boot.resample_function = [](const std::vector<double>&, const opt::ParameterSet& ps,
                                    smp::MersenneTwister& rng) {
            return std::vector<double>{ps.values[0] + rng.next_double() + 0.5};
        };
        int fit_n = 0;
        boot.fit_function = [&fit_n](const std::vector<double>& s) {
            if (++fit_n % 7 == 0) throw std::runtime_error("inner/outer fail");
            return opt::ParameterSet({s[0]}, std::numeric_limits<double>::quiet_NaN());
        };
        boot.statistic_function = [](const opt::ParameterSet& ps) {
            return std::vector<double>{ps.values[0]};
        };
        boot.run_with_studentized_bootstrap();
        CHECK_TRUE(boot.failed_attempts() > 0);
        auto ci = boot.get_confidence_intervals(smp::BootstrapCIMethod::BootstrapT);
        CHECK_EQ(ci.statistic_results.size(), std::size_t{1});

        // Now force an early throw in run_with_studentized_bootstrap() after a successful run:
        // run_type_ must be reset to None so prior results are not queryable.
        boot.statistic_function = [](const opt::ParameterSet&) -> std::vector<double> {
            throw std::runtime_error("stat boom");
        };
        CHECK_THROWS(boot.run_with_studentized_bootstrap());
        CHECK_THROWS(boot.get_confidence_intervals(smp::BootstrapCIMethod::Percentile));
    }

    // (f) Pivotal bootstrap: retries continue stream, failed_attempts counts throws, and
    // run_type_ resets to None on early failure.
    {
        std::vector<double> draws;
        int fit_calls = 0;
        la::Matrix orig_cov(std::vector<std::vector<double>>{{0.25}});
        smp::BootstrapFit orig_fit(opt::ParameterSet({1.0}, 0.0), orig_cov);
        smp::Bootstrap<std::vector<double>> boot(std::vector<double>{1.0}, orig_fit);
        boot.replicates = 1;
        boot.max_retries = 4;
        boot.prng_seed = 3141;
        boot.resample_function = [&draws](const std::vector<double>&, const opt::ParameterSet&,
                                          smp::MersenneTwister& rng) {
            std::vector<double> s{rng.next_double(), rng.next_double()};
            draws.insert(draws.end(), s.begin(), s.end());
            return s;
        };
        boot.fit_with_covariance_function = [&fit_calls, &orig_cov](const std::vector<double>& s) {
            if (++fit_calls == 1) throw std::runtime_error("pivotal fit fail");
            return smp::BootstrapFit(opt::ParameterSet({1.0 + s[0] * 0.1}, 0.0), orig_cov);
        };

        boot.run_pivotal_bootstrap();
        smp::MersenneTwister master(3141);
        auto seeds = ext::next_integers(master, 1);
        smp::MersenneTwister ref(static_cast<std::uint32_t>(seeds[0]));
        CHECK_EQ(draws.size(), std::size_t{4});
        for (double d : draws) {
            CHECK_EQ(double_to_int64_bits(d), double_to_int64_bits(ref.next_double()));
        }
        CHECK_EQ(boot.failed_attempts(), 1);
        CHECK_EQ(boot.failed_replicates(), 0);

        // Early throw in run_pivotal_bootstrap (non-finite covariance) resets run_type_ to None.
        la::Matrix bad_cov(std::vector<std::vector<double>>{{std::numeric_limits<double>::quiet_NaN()}});
        boot.original_covariance = bad_cov;
        CHECK_THROWS(boot.run_pivotal_bootstrap());
        CHECK_THROWS(boot.get_confidence_intervals(smp::BootstrapCIMethod::Percentile));
    }
}

// =========================================================================================
// 12. Test_LatinHypercube & Test_Stratification (already-landed v2.3.0 fixes)
// =========================================================================================

void test_latin_hypercube_generator_overloads() {
    // Generator overloads match seeded overloads bit-for-bit.
    auto expected_rand = smp::LatinHypercube::random(50, 3, 45678);
    smp::MersenneTwister rng_rand(45678);
    auto actual_rand = smp::LatinHypercube::random(50, 3, rng_rand);
    CHECK_EQ(actual_rand.size(), expected_rand.size());
    for (std::size_t r = 0; r < expected_rand.size(); ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            CHECK_EQ(double_to_int64_bits(actual_rand[r][c]),
                     double_to_int64_bits(expected_rand[r][c]));
        }
    }

    auto expected_med = smp::LatinHypercube::median(50, 3, 45678);
    smp::MersenneTwister rng_med(45678);
    auto actual_med = smp::LatinHypercube::median(50, 3, rng_med);
    for (std::size_t r = 0; r < expected_med.size(); ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            CHECK_EQ(double_to_int64_bits(actual_med[r][c]),
                     double_to_int64_bits(expected_med[r][c]));
        }
    }

    // Shared generator advances by `dimension` calls to next() per call.
    smp::MersenneTwister shared(1234);
    auto first = smp::LatinHypercube::random(20, 3, shared);
    auto second = smp::LatinHypercube::random(20, 3, shared);

    smp::MersenneTwister indep(1234);
    for (int d = 0; d < 3; ++d) (void)indep.next();
    auto expected_second = smp::LatinHypercube::random(20, 3, indep);
    bool any_diff = false;
    for (std::size_t r = 0; r < 20; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            CHECK_EQ(double_to_int64_bits(second[r][c]),
                     double_to_int64_bits(expected_second[r][c]));
            if (first[r][c] != second[r][c]) any_diff = true;
        }
    }
    CHECK_TRUE(any_diff);

    // Stratification: exactly one draw in each of the n strata of every column.
    constexpr int kN = 40;
    smp::MersenneTwister r1(7);
    smp::MersenneTwister r2(7);
    for (const auto& lhs : {smp::LatinHypercube::random(kN, 3, r1),
                            smp::LatinHypercube::median(kN, 3, r2)}) {
        for (std::size_t col = 0; col < 3; ++col) {
            std::vector<bool> used(static_cast<std::size_t>(kN), false);
            for (std::size_t row = 0; row < static_cast<std::size_t>(kN); ++row) {
                int bin = static_cast<int>(lhs[row][col] * kN);
                CHECK_TRUE(bin >= 0 && bin < kN);
                CHECK_TRUE(!used[static_cast<std::size_t>(bin)]);
                used[static_cast<std::size_t>(bin)] = true;
            }
        }
    }

    // Out-of-range arguments throw.
    smp::MersenneTwister r3(1);
    CHECK_THROWS(smp::LatinHypercube::random(-1, 2, r3));
    CHECK_THROWS(smp::LatinHypercube::random(10, 0, r3));
    CHECK_THROWS(smp::LatinHypercube::median(-1, 2, r3));
    CHECK_THROWS(smp::LatinHypercube::median(10, 0, r3));
}

void test_stratification_bin_compare_to() {
    smp::StratificationBin low(0.0, 0.25);
    smp::StratificationBin high(0.25, 0.5);
    CHECK_EQ(low.compare_to(low), 0);
    CHECK_EQ(low.compare_to(smp::StratificationBin(0.0, 0.25, 0.9)), 0);
    CHECK_EQ(low.compare_to(high), -1);
    CHECK_EQ(high.compare_to(low), 1);

    CHECK_THROWS(low.compare_to(smp::StratificationBin(0.1, 0.3)));
    CHECK_THROWS(low.compare_to(smp::StratificationBin(0.0, 0.2)));

    std::vector<smp::StratificationBin> bins{high, low, smp::StratificationBin(0.5, 1.0), low};
    std::sort(bins.begin(), bins.end(),
              [](const smp::StratificationBin& a, const smp::StratificationBin& b) {
                  return a.compare_to(b) < 0;
              });
    constexpr std::array<double, 4> kExpectedLower{0.0, 0.0, 0.25, 0.5};
    for (std::size_t i = 0; i < 4; ++i)
        CHECK_EQ(bins[i].lower_bound(), kExpectedLower[i]);
}

}  // namespace

int main() {
    test_snis_invalid_settings_rejected_before_map_init();
    test_snis_naive_full_log_posterior_recovers_conjugate();
    test_snis_importance_sampling_sorts_by_weight_and_map_by_fitness();
    test_snis_output_is_inverse_weight_cdf();
    test_snis_tied_weights_stable();
    test_nuts_first_sampling_transition_uses_smoothed_step_size();
    test_nuts_gradient_reuse_v230();
    test_nuts_mass_matrix_adaptation_disabled_v230();
    test_mcmc_reference_streams();
    test_current_chain_index_hooks();
    test_mcmc_positive_uniform();
    test_rwmh_v230();
    test_mcmc_diagnostics_average_acf_lag_column();
    test_mcmc_initialization_v230();
    test_bootstrap_v230();
    test_latin_hypercube_generator_overloads();
    test_stratification_bin_compare_to();
    return chtest::summary("test_numerics_v230_sampling");
}
