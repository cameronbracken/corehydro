// ported from: Numerics/Data/Statistics/Autocorrelation.cs @ f97fb00
//
// Computes the autocovariance, autocorrelation, or partial autocorrelation function (about
// the sample mean or about zero), plus the asymptotic confidence band for ACF/PACF rho values.
//
// v2.3.0 sync (@ f97fb00): added `bool centered = true` parameter (preserving 1/2/3-arg
// calls) implementing uncentered ACVF/ACF/PACF about zero via 4-lag-blocked
// `lagged_product_sums`.
//
// Only the std::vector<double> overloads are ported; see prior header note regarding the
// TimeSeries overloads (which cannot be included here without an include cycle through
// time_series.hpp -> hypothesis_tests.hpp -> autocorrelation.hpp).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/normal.hpp"

namespace corehydro::numerics::data {

class Autocorrelation {
   public:
    // Enumeration of the type of autocorrelation.
    enum class Type {
        Correlation,  // Autocorrelation
        Covariance,   // Autocovariance
        Partial       // Partial autocorrelation
    };

    // Computes the autocovariance, autocorrelation, or partial autocorrelation function,
    // about the sample mean (`centered = true`) or about zero (`centered = false`).
    // `lag_max` defaults to `floor(min(10*log10(N), N-1))`. Lags >= N yield 0.
    // Returns {lag, value} pairs, or std::nullopt when lag_max < 1 or n < 2 (or zero variance).
    static std::optional<std::vector<std::array<double, 2>>> function(
        const std::vector<double>& data, int lag_max = -1, Type type = Type::Correlation,
        bool centered = true) {
        if (type == Type::Correlation) {
            return correlation(data, lag_max, centered);
        } else if (type == Type::Covariance) {
            return covariance(data, lag_max, centered);
        } else if (type == Type::Partial) {
            return partial(data, lag_max, centered);
        }
        return std::nullopt;
    }

    // Get confidence interval for ACF and PACF rho values.
    static std::vector<double> correlation_confidence_interval(int sample_size,
                                                               double interval = 0.95) {
        const double alpha = 0.5 * (1.0 - interval);
        const double lo =
            distributions::Normal::standard_z(alpha) / std::sqrt(static_cast<double>(sample_size));
        const double hi = distributions::Normal::standard_z(1.0 - alpha) /
                          std::sqrt(static_cast<double>(sample_size));
        return {lo, hi};
    }

   private:
    static int default_lag_max(int n) {
        if (n < 1) return -1;  // avoids UB from log10(0) == -inf
        return static_cast<int>(std::floor(
            std::min(10.0 * std::log10(static_cast<double>(n)), static_cast<double>(n - 1))));
    }

    // Returns lagged product sums S_k = sum_{t=k}^{n-1} x_t * x_{t-k} for k = 0..lag_max,
    // accumulating 4 lags per block in increasing-t order (Autocorrelation.cs:376-411).
    static std::vector<double> lagged_product_sums(const std::vector<double>& x, int lag_max) {
        const int n = static_cast<int>(x.size());
        std::vector<double> sums(static_cast<std::size_t>(lag_max + 1), 0.0);
        const int last = std::min(lag_max, n - 1);
        int lag = 0;
        for (; lag + 3 <= last; lag += 4) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            // Lead-in before every lag of the block has a term.
            {
                volatile double p0 = x[static_cast<std::size_t>(lag)] * x[0];
                s0 += p0;
                volatile double p1 = x[static_cast<std::size_t>(lag + 1)] * x[1];
                s0 += p1;
                volatile double p2 = x[static_cast<std::size_t>(lag + 1)] * x[0];
                s1 += p2;
                volatile double p3 = x[static_cast<std::size_t>(lag + 2)] * x[2];
                s0 += p3;
                volatile double p4 = x[static_cast<std::size_t>(lag + 2)] * x[1];
                s1 += p4;
                volatile double p5 = x[static_cast<std::size_t>(lag + 2)] * x[0];
                s2 += p5;
            }
            for (int t = lag + 3; t < n; ++t) {
                const double xt = x[static_cast<std::size_t>(t)];
                volatile double p0 = xt * x[static_cast<std::size_t>(t - lag)];
                volatile double p1 = xt * x[static_cast<std::size_t>(t - lag - 1)];
                volatile double p2 = xt * x[static_cast<std::size_t>(t - lag - 2)];
                volatile double p3 = xt * x[static_cast<std::size_t>(t - lag - 3)];
                s0 += p0;
                s1 += p1;
                s2 += p2;
                s3 += p3;
            }
            sums[static_cast<std::size_t>(lag)] = s0;
            sums[static_cast<std::size_t>(lag + 1)] = s1;
            sums[static_cast<std::size_t>(lag + 2)] = s2;
            sums[static_cast<std::size_t>(lag + 3)] = s3;
        }
        for (; lag <= last; ++lag) {
            double sum = 0.0;
            for (int t = lag; t < n; ++t) {
                volatile double p =
                    x[static_cast<std::size_t>(t)] * x[static_cast<std::size_t>(t - lag)];
                sum += p;
            }
            sums[static_cast<std::size_t>(lag)] = sum;
        }
        return sums;
    }

    static std::vector<std::array<double, 2>> uncentered_covariance(
        const std::vector<double>& sums, int n) {
        std::vector<std::array<double, 2>> acvf(sums.size());
        for (std::size_t lag = 0; lag < sums.size(); ++lag)
            acvf[lag] = {static_cast<double>(lag), sums[lag] / static_cast<double>(n)};
        return acvf;
    }

    static std::optional<std::vector<std::array<double, 2>>> uncentered_correlation(
        const std::vector<double>& sums) {
        const double den = sums[0];
        if (den == 0.0) return std::nullopt;
        std::vector<std::array<double, 2>> acf(sums.size());
        for (std::size_t lag = 0; lag < sums.size(); ++lag)
            acf[lag] = {static_cast<double>(lag), sums[lag] / den};
        return acf;
    }

    // Compute the autocovariance function.
    static std::optional<std::vector<std::array<double, 2>>> covariance(
        const std::vector<double>& data, int lag_max, bool centered) {
        const int n = static_cast<int>(data.size());
        if (lag_max < 0) lag_max = default_lag_max(n);
        if (lag_max < 1 || n < 2) return std::nullopt;
        if (!centered) return uncentered_covariance(lagged_product_sums(data, lag_max), n);
        std::vector<std::array<double, 2>> acvf(static_cast<std::size_t>(lag_max + 1));
        const double m = numerics::data::mean(data);
        for (int lag = 0; lag <= lag_max; ++lag) {
            double cov = 0.0;
            for (int t = lag; t < n; ++t) {
                volatile double p = (data[static_cast<std::size_t>(t)] - m) *
                                    (data[static_cast<std::size_t>(t - lag)] - m);
                cov += p;
            }
            acvf[static_cast<std::size_t>(lag)] = {static_cast<double>(lag),
                                                   cov / static_cast<double>(n)};
        }
        return acvf;
    }

    // Compute the autocorrelation function.
    static std::optional<std::vector<std::array<double, 2>>> correlation(
        const std::vector<double>& data, int lag_max, bool centered) {
        const int n = static_cast<int>(data.size());
        if (lag_max < 0) lag_max = default_lag_max(n);
        if (lag_max < 1 || n < 2) return std::nullopt;
        if (!centered) return uncentered_correlation(lagged_product_sums(data, lag_max));
        auto acf = covariance(data, lag_max, centered);
        if (!acf) return std::nullopt;
        const double den = (*acf)[0][1];
        if (den == 0.0) return std::nullopt;
        for (auto& row : *acf) row[1] /= den;
        return acf;
    }

    // Compute the partial autocorrelation function via the Durbin-Levinson algorithm.
    static std::optional<std::vector<std::array<double, 2>>> partial(
        const std::vector<double>& data, int lag_max, bool centered) {
        const int n = static_cast<int>(data.size());
        if (lag_max < 0) lag_max = default_lag_max(n);
        if (lag_max < 1 || n < 2) return std::nullopt;
        auto acvf = covariance(data, lag_max, centered);
        if (!acvf) return std::nullopt;
        std::vector<double> phis(static_cast<std::size_t>(lag_max + 1), 0.0);
        std::vector<double> phis2(static_cast<std::size_t>(lag_max + 1), 0.0);
        std::vector<std::array<double, 2>> pacf(static_cast<std::size_t>(lag_max));
        phis[0] = (*acvf)[1][1] / (*acvf)[0][1];
        pacf[0] = {1.0, phis[0]};
        double vi = (*acvf)[0][1];
        vi *= 1.0 - phis[0] * phis[0];
        for (int i = 2; i <= lag_max; ++i) {
            for (int j = 0; j < i - 1; ++j)
                phis2[static_cast<std::size_t>(j)] = phis[static_cast<std::size_t>(i - j - 2)];
            double phinn = (*acvf)[static_cast<std::size_t>(i)][1];
            for (int j = 1; j < i; ++j)
                phinn -= phis[static_cast<std::size_t>(j - 1)] *
                         (*acvf)[static_cast<std::size_t>(i - j)][1];
            phinn /= vi;
            for (int j = 0; j < i - 1; ++j)
                phis[static_cast<std::size_t>(j)] -= phinn * phis2[static_cast<std::size_t>(j)];
            vi *= 1.0 - phinn * phinn;
            phis[static_cast<std::size_t>(i - 1)] = phinn;
            pacf[static_cast<std::size_t>(i - 1)] = {static_cast<double>(i),
                                                     phis[static_cast<std::size_t>(i - 1)]};
        }
        return pacf;
    }
};

}  // namespace corehydro::numerics::data
