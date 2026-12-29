// ported from: Numerics/Distributions/Regional/RegionalHomogeneityTest.cs @ f97fb00
//
// Hosking-Wallis heterogeneity measures (H1, H2, H3) and goodness-of-fit measures (Z^DIST)
// via Monte Carlo simulation of a homogeneous region with a four-parameter kappa parent
// (falling back to GLO / kappa h = -1 when kappa fails to fit).
// Deterministic per-simulation seeds drawn from MersenneTwister(seed) using open-interval
// (0, 1) GenRandReal3 variates; serial execution matches C# Parallel.For bit-for-bit.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/i_linear_moment_estimation.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/distributions/generalized_logistic.hpp"
#include "corehydro/numerics/distributions/kappa_four.hpp"
#include "corehydro/numerics/distributions/regional/regional_data.hpp"
#include "corehydro/numerics/distributions/regional/regional_growth_curve.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions::regional {

class RegionalHomogeneityTest {
   public:
    /// Runs the Monte Carlo simulations and computes the Hosking-Wallis heterogeneity (H1, H2, H3)
    /// and goodness-of-fit (Z^DIST) statistics for `data`.
    /// `max_degree_of_parallelism` is validated to match the C# contract (positive or -1);
    /// execution is serial and matches C# bit-for-bit.
    explicit RegionalHomogeneityTest(const RegionalData& data, int simulations = 500,
                                     int seed = 12345, int max_degree_of_parallelism = -1)
        : data_(data), simulations_(simulations), seed_(seed) {
        if (data.site_count() < 2)
            throw std::invalid_argument("The heterogeneity measures need at least two sites.");
        if (simulations < 2)
            throw std::out_of_range("The number of simulations must be at least 2.");
        if (max_degree_of_parallelism == 0 || max_degree_of_parallelism < -1)
            throw std::out_of_range("The degree of parallelism must be positive or -1.");

        const int sites = data.site_count();
        const std::size_t site_sz = static_cast<std::size_t>(sites);
        std::vector<int> n(site_sz);
        double sum_length = 0.0;
        for (int i = 0; i < sites; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            n[idx] = data.record_lengths()[idx];
            if (n[idx] < 4)
                throw std::invalid_argument("Site " + std::to_string(i) +
                                            " has a record length below 4.");
            sum_length += static_cast<double>(n[idx]);
        }

        regional_linear_moments_ = data.regional_average();
        discordancy_ = data.discordancy();
        discordancy_critical_value_ = RegionalData::discordancy_critical_value(sites);
        const auto& rmom = regional_linear_moments_;
        const double t4_r = rmom[3];

        // The simulated parent.
        kappa_parameters_ = fit_parent(rmom, is_generalized_logistic_parent_);
        KappaFour parent(kappa_parameters_[0], kappa_parameters_[1], kappa_parameters_[2],
                         kappa_parameters_[3]);

        // Observed dispersion about the regional averages.
        observed_dispersion_ =
            dispersion(n, sum_length, data.l_cv(), data.tau3(), data.tau4(), rmom[1], rmom[2],
                       rmom[3]);

        // Deterministic per-simulation seeds matching C# `new MersenneTwister(seed).NextIntegers(1, int.MaxValue, simulations)`.
        sampling::MersenneTwister master_rng(static_cast<std::uint32_t>(seed));
        std::vector<int> seeds(static_cast<std::size_t>(simulations));
        for (int m = 0; m < simulations; ++m) {
            seeds[static_cast<std::size_t>(m)] =
                master_rng.next(1, std::numeric_limits<int>::max());
        }

        // Simulate homogeneous regions.
        std::vector<std::array<double, 4>> v(static_cast<std::size_t>(simulations));
        int affected = 0;
        std::vector<double> sim_cv(site_sz);
        std::vector<double> sim3(site_sz);
        std::vector<double> sim4(site_sz);
        std::vector<double> x;

        for (int m = 0; m < simulations; ++m) {
            sampling::MersenneTwister random(
                static_cast<std::uint32_t>(seeds[static_cast<std::size_t>(m)]));
            bool nonpositive = false;
            double sum2 = 0.0, sum3 = 0.0, sum4 = 0.0;
            for (int i = 0; i < sites; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                const int len = n[idx];
                x.resize(static_cast<std::size_t>(len));
                for (int j = 0; j < len; ++j) {
                    const double u =
                        (static_cast<double>(random.gen_rand_int32()) + 0.5) * (1.0 / 4294967296.0);
                    x[static_cast<std::size_t>(j)] = parent.inverse_cdf(u);
                }
                auto moments = data::linear_moments(x, 4);
                if (!(moments[0] > 0.0)) nonpositive = true;
                sim_cv[idx] = moments[1] / moments[0];
                sim3[idx] = moments[2];
                sim4[idx] = moments[3];
                sum2 += static_cast<double>(len) * sim_cv[idx];
                sum3 += static_cast<double>(len) * sim3[idx];
                sum4 += static_cast<double>(len) * sim4[idx];
            }
            if (nonpositive) ++affected;
            sum2 /= sum_length;
            sum3 /= sum_length;
            sum4 /= sum_length;
            auto disp = dispersion(n, sum_length, sim_cv, sim3, sim4, sum2, sum3, sum4);
            v[static_cast<std::size_t>(m)] = {disp[0], disp[1], disp[2], sum4};
        }

        nonpositive_mean_simulations_ = affected;

        // Means and sample standard deviations over the simulations, in simulation order.
        double mean_v[4] = {0.0, 0.0, 0.0, 0.0};
        double sd_v[4] = {0.0, 0.0, 0.0, 0.0};
        for (int c = 0; c < 4; ++c) {
            double s = 0.0;
            for (int m = 0; m < simulations; ++m)
                s += v[static_cast<std::size_t>(m)][static_cast<std::size_t>(c)];
            mean_v[c] = s / static_cast<double>(simulations);
            double ss = 0.0;
            for (int m = 0; m < simulations; ++m) {
                double dev =
                    v[static_cast<std::size_t>(m)][static_cast<std::size_t>(c)] - mean_v[c];
                ss += dev * dev;
            }
            sd_v[c] = std::sqrt(ss / static_cast<double>(simulations - 1));
        }

        simulated_dispersion_mean_ = {mean_v[0], mean_v[1], mean_v[2]};
        simulated_dispersion_standard_deviation_ = {sd_v[0], sd_v[1], sd_v[2]};
        heterogeneity_.resize(3);
        for (int j = 0; j < 3; ++j)
            heterogeneity_[static_cast<std::size_t>(j)] =
                (observed_dispersion_[static_cast<std::size_t>(j)] - mean_v[j]) / sd_v[j];

        // Goodness of fit.
        tau4_bias_ = mean_v[3] - t4_r;
        tau4_standard_deviation_ = sd_v[3];
        distributions_ = {
            UnivariateDistributionType::GeneralizedLogistic,
            UnivariateDistributionType::GeneralizedExtremeValue,
            UnivariateDistributionType::GeneralizedNormal,
            UnivariateDistributionType::PearsonTypeIII,
            UnivariateDistributionType::GeneralizedPareto,
        };
        distribution_tau4_.resize(distributions_.size());
        z_.resize(distributions_.size());
        for (std::size_t d = 0; d < distributions_.size(); ++d) {
            distribution_tau4_[d] = candidate_tau4(distributions_[d], rmom);
            z_[d] = (distribution_tau4_[d] - t4_r + tau4_bias_) / tau4_standard_deviation_;
        }
    }

    const RegionalData& data() const { return data_; }
    int simulations() const { return simulations_; }
    int seed() const { return seed_; }
    const std::vector<double>& regional_linear_moments() const { return regional_linear_moments_; }
    const std::vector<double>& discordancy() const { return discordancy_; }
    double discordancy_critical_value() const { return discordancy_critical_value_; }
    const std::vector<double>& kappa_parameters() const { return kappa_parameters_; }
    bool is_generalized_logistic_parent() const { return is_generalized_logistic_parent_; }
    const std::vector<double>& observed_dispersion() const { return observed_dispersion_; }
    const std::vector<double>& simulated_dispersion_mean() const {
        return simulated_dispersion_mean_;
    }
    const std::vector<double>& simulated_dispersion_standard_deviation() const {
        return simulated_dispersion_standard_deviation_;
    }
    const std::vector<double>& heterogeneity() const { return heterogeneity_; }
    int nonpositive_mean_simulations() const { return nonpositive_mean_simulations_; }
    double tau4_bias() const { return tau4_bias_; }
    double tau4_standard_deviation() const { return tau4_standard_deviation_; }
    const std::vector<UnivariateDistributionType>& distributions() const { return distributions_; }
    const std::vector<double>& distribution_tau4() const { return distribution_tau4_; }
    const std::vector<double>& z() const { return z_; }

    /// Returns the goodness-of-fit measure Z^DIST for one candidate distribution.
    double get_z(UnivariateDistributionType distribution_type) const {
        for (std::size_t i = 0; i < distributions_.size(); ++i) {
            if (distributions_[i] == distribution_type) return z_[i];
        }
        throw std::out_of_range(
            "The goodness-of-fit measure covers GLO, GEV, GNO, PE3 and GPA.");
    }

    /// Returns the candidates with |Z| <= critical_value, ordered by ascending |Z|.
    std::vector<UnivariateDistributionType> acceptable_distributions(
        double critical_value = 1.64) const {
        if (!is_finite(critical_value) || critical_value <= 0.0)
            throw std::out_of_range("The critical value must be positive and finite.");
        std::vector<std::size_t> accepted;
        for (std::size_t d = 0; d < z_.size(); ++d) {
            if (std::fabs(z_[d]) <= critical_value) accepted.push_back(d);
        }
        std::stable_sort(accepted.begin(), accepted.end(), [&](std::size_t a, std::size_t b) {
            return std::fabs(z_[a]) < std::fabs(z_[b]);
        });
        std::vector<UnivariateDistributionType> result(accepted.size());
        for (std::size_t k = 0; k < accepted.size(); ++k) result[k] = distributions_[accepted[k]];
        return result;
    }

   private:
    static std::vector<double> fit_parent(const std::vector<double>& rmom, bool& fallback) {
        std::vector<double> moments = {rmom[0], rmom[1], rmom[2], rmom[3]};
        try {
            auto kappa = KappaFour().parameters_from_linear_moments(moments);
            fallback = false;
            return kappa;
        } catch (const std::exception&) {
            fallback = true;
            try {
                auto glo = GeneralizedLogistic().parameters_from_linear_moments(moments);
                return {glo[0], glo[1], glo[2], -1.0};
            } catch (const std::exception&) {
                throw std::runtime_error(
                    "Neither the kappa nor the generalized logistic distribution fits the "
                    "regional L-moments.");
            }
        }
    }

    static double candidate_tau4(UnivariateDistributionType type, const std::vector<double>& rmom) {
        try {
            auto fitted = RegionalGrowthCurve::fit(type, {rmom[0], rmom[1], rmom[2], rmom[3]});
            auto* lmom = dynamic_cast<ILinearMomentEstimation*>(fitted.get());
            return lmom->linear_moments_from_parameters(fitted->get_parameters())[3];
        } catch (const std::exception&) {
            return std::numeric_limits<double>::quiet_NaN();
        }
    }

    static std::vector<double> dispersion(const std::vector<int>& n, double sum_length,
                                          const std::vector<double>& lcv,
                                          const std::vector<double>& t3,
                                          const std::vector<double>& t4, double rcv, double r3,
                                          double r4) {
        double v1 = 0.0, v2 = 0.0, v3 = 0.0;
        for (std::size_t i = 0; i < n.size(); ++i) {
            double d2 = (lcv[i] - rcv) * (lcv[i] - rcv);
            double d3 = (t3[i] - r3) * (t3[i] - r3);
            double d4 = (t4[i] - r4) * (t4[i] - r4);
            double w = static_cast<double>(n[i]);
            v1 += w * d2;
            v2 += w * std::sqrt(d2 + d3);
            v3 += w * std::sqrt(d3 + d4);
        }
        return {std::sqrt(v1 / sum_length), v2 / sum_length, v3 / sum_length};
    }

    RegionalData data_;
    int simulations_ = 500;
    int seed_ = 12345;
    std::vector<double> regional_linear_moments_;
    std::vector<double> discordancy_;
    double discordancy_critical_value_ = 0.0;
    std::vector<double> kappa_parameters_;
    bool is_generalized_logistic_parent_ = false;
    std::vector<double> observed_dispersion_;
    std::vector<double> simulated_dispersion_mean_;
    std::vector<double> simulated_dispersion_standard_deviation_;
    std::vector<double> heterogeneity_;
    int nonpositive_mean_simulations_ = 0;
    double tau4_bias_ = 0.0;
    double tau4_standard_deviation_ = 0.0;
    std::vector<UnivariateDistributionType> distributions_;
    std::vector<double> distribution_tau4_;
    std::vector<double> z_;
};

}  // namespace corehydro::numerics::distributions::regional
