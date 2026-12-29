// ported from: Numerics/Data/Statistics/HypothesisTests.cs @ f97fb00
//
// Parametric and nonparametric statistical hypothesis tests.
//
// v2.3.0 sync (@ f97fb00):
//   - All t-tests (one_sample_t_test, equal_variance_t_test, unequal_variance_t_test,
//     paired_t_test) and linear_trend_test compute 2.0 * StudentT(df).ccdf(fabs(t)) for
//     far-tail accuracy.
//   - equal_variance_t_test handles n1 == 1 or n2 == 1 (ss = 0.0 instead of 0 * NaN).
//   - f_test_models: df_numerator = df_restricted - df_full, one-sided upper tail
//     beta::incomplete(0.5*df_full, 0.5*df_numerator, df_full / (df_full + df_numerator * f)),
//     throws on df_restricted < df_full, NaN -> NaN, f_stat <= 0 -> 1.0.
//   - jarque_bera_test: raw central moments m_k = (1/N) * sum(d^k) (S = m3 / m2^1.5,
//     K = m4 / m2^2 - 3), matching Jarque-Bera (1987) / R moments::jarque.test / SciPy.
//   - mann_whitney_test: double e_u = static_cast<double>(n1) * static_cast<double>(n2) / 2.0
//     (fixing integer division truncation for odd n1 * n2).
//   - Added two_sample_kolmogorov_smirnov() and two_sample_kolmogorov_smirnov_sorted()
//     with exact 64-bit integer counts.
//   - Added hartigan_dip() (AS 217) and hartigan_dip_test(sample, realizations, seed).
//   - Added parametric-bootstrap unimodality_test(sample, realizations, seed = 12345).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/data/autocorrelation.hpp"
#include "corehydro/numerics/data/regression/linear_regression.hpp"
#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/chi_squared.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/student_t.hpp"
#include "corehydro/numerics/machine_learning/unsupervised/gaussian_mixture_model.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/math/special/beta.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"
#include "corehydro/numerics/utilities/extension_methods.hpp"

namespace corehydro::numerics::data::hypothesis_tests {

namespace detail {

inline std::vector<double> tie_group_sizes(const std::vector<double>& sample) {
    std::vector<double> sorted(sample);
    std::sort(sorted.begin(), sorted.end(), nan_safe_less);
    std::vector<double> groups;
    int run = 1;
    for (std::size_t i = 1; i < sorted.size(); ++i) {
        if (sorted[i] == sorted[i - 1]) {
            ++run;
        } else {
            if (run > 1) groups.push_back(static_cast<double>(run));
            run = 1;
        }
    }
    if (run > 1) groups.push_back(static_cast<double>(run));
    return groups;
}

inline int sign_of(double x) { return (x > 0.0) - (x < 0.0); }

inline void validate_sorted_sample(const std::vector<double>& sample) {
    if (sample.empty()) throw std::invalid_argument("The sample must not be empty.");
    for (std::size_t i = 0; i < sample.size(); ++i) {
        if (!corehydro::numerics::is_finite(sample[i]))
            throw std::out_of_range("The sample values must be finite.");
        if (i > 0 && sample[i] < sample[i - 1])
            throw std::invalid_argument("The sample must be sorted in ascending order.");
    }
}

// Hartigan's AS 217 algorithm on sorted, finite data (1-based indexing matching AS 217).
inline double sorted_dip(const std::vector<double>& sorted) {
    const int n = static_cast<int>(sorted.size());
    if (n == 0) return 0.0;
    std::vector<double> x(static_cast<std::size_t>(n + 1), 0.0);
    for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(i + 1)] = sorted[static_cast<std::size_t>(i)];

    double dip = 1.0;
    if (n < 2 || x[static_cast<std::size_t>(n)] == x[1]) return dip / (2.0 * n);

    // Convex minorant pointers: mn[j] is the predecessor of j on the minorant of x[1..j].
    std::vector<int> mn(static_cast<std::size_t>(n + 1), 0);
    mn[1] = 1;
    for (int j = 2; j <= n; ++j) {
        mn[static_cast<std::size_t>(j)] = j - 1;
        while (true) {
            const int mnj = mn[static_cast<std::size_t>(j)];
            const int mnmnj = mn[static_cast<std::size_t>(mnj)];
            if (mnj == 1 ||
                (x[static_cast<std::size_t>(j)] - x[static_cast<std::size_t>(mnj)]) *
                        (mnj - mnmnj) <
                    (x[static_cast<std::size_t>(mnj)] - x[static_cast<std::size_t>(mnmnj)]) *
                        (j - mnj))
                break;
            mn[static_cast<std::size_t>(j)] = mnmnj;
        }
    }

    // Concave majorant pointers: mj[k] is the successor of k on the majorant of x[k..n].
    std::vector<int> mj(static_cast<std::size_t>(n + 1), 0);
    mj[static_cast<std::size_t>(n)] = n;
    for (int k = n - 1; k >= 1; --k) {
        mj[static_cast<std::size_t>(k)] = k + 1;
        while (true) {
            const int mjk = mj[static_cast<std::size_t>(k)];
            const int mjmjk = mj[static_cast<std::size_t>(mjk)];
            if (mjk == n ||
                (x[static_cast<std::size_t>(k)] - x[static_cast<std::size_t>(mjk)]) *
                        (mjk - mjmjk) <
                    (x[static_cast<std::size_t>(mjk)] - x[static_cast<std::size_t>(mjmjk)]) *
                        (k - mjk))
                break;
            mj[static_cast<std::size_t>(k)] = mjmjk;
        }
    }

    std::vector<int> gcm(static_cast<std::size_t>(n + 1), 0);
    std::vector<int> lcm(static_cast<std::size_t>(n + 1), 0);
    int low = 1, high = n;
    while (true) {
        // Change points of the convex minorant from high down to low.
        int ic = 1;
        gcm[1] = high;
        while (gcm[static_cast<std::size_t>(ic)] > low) {
            gcm[static_cast<std::size_t>(ic + 1)] =
                mn[static_cast<std::size_t>(gcm[static_cast<std::size_t>(ic)])];
            ++ic;
        }
        const int l_gcm = ic;
        int ig = l_gcm;
        int ix = l_gcm - 1;

        // Change points of the concave majorant from low up to high.
        ic = 1;
        lcm[1] = low;
        while (lcm[static_cast<std::size_t>(ic)] < high) {
            lcm[static_cast<std::size_t>(ic + 1)] =
                mj[static_cast<std::size_t>(lcm[static_cast<std::size_t>(ic)])];
            ++ic;
        }
        const int l_lcm = ic;
        int ih = l_lcm;
        int iv = 2;

        // Largest distance between minorant and majorant over [low, high].
        double d = 0.0;
        if (l_gcm != 2 || l_lcm != 2) {
            do {
                const int gcmix = gcm[static_cast<std::size_t>(ix)];
                const int lcmiv = lcm[static_cast<std::size_t>(iv)];
                if (gcmix > lcmiv) {
                    const int gcmi1 = gcm[static_cast<std::size_t>(ix + 1)];
                    const double dx =
                        static_cast<double>(lcmiv - gcmi1 + 1) -
                        (x[static_cast<std::size_t>(lcmiv)] - x[static_cast<std::size_t>(gcmi1)]) *
                            static_cast<double>(gcmix - gcmi1) /
                            (x[static_cast<std::size_t>(gcmix)] -
                             x[static_cast<std::size_t>(gcmi1)]);
                    ++iv;
                    if (dx >= d) {
                        d = dx;
                        ig = ix + 1;
                        ih = iv - 1;
                    }
                } else {
                    const int lcmiv1 = lcm[static_cast<std::size_t>(iv - 1)];
                    const double dx =
                        (x[static_cast<std::size_t>(gcmix)] - x[static_cast<std::size_t>(lcmiv1)]) *
                            static_cast<double>(lcmiv - lcmiv1) /
                            (x[static_cast<std::size_t>(lcmiv)] -
                             x[static_cast<std::size_t>(lcmiv1)]) -
                        static_cast<double>(gcmix - lcmiv1 - 1);
                    --ix;
                    if (dx >= d) {
                        d = dx;
                        ig = ix + 1;
                        ih = iv;
                    }
                }
                if (ix < 1) ix = 1;
                if (iv > l_lcm) iv = l_lcm;
            } while (gcm[static_cast<std::size_t>(ix)] != lcm[static_cast<std::size_t>(iv)]);
        } else {
            d = 1.0;
        }

        if (d < dip) break;

        // Dip of the convex minorant between change points ig..l_gcm.
        double dip_l = 0.0;
        for (int j = ig; j < l_gcm; ++j) {
            double max_t = 1.0;
            const int jb = gcm[static_cast<std::size_t>(j + 1)];
            const int je = gcm[static_cast<std::size_t>(j)];
            if (je - jb > 1 &&
                x[static_cast<std::size_t>(je)] != x[static_cast<std::size_t>(jb)]) {
                const double c = static_cast<double>(je - jb) /
                                 (x[static_cast<std::size_t>(je)] - x[static_cast<std::size_t>(jb)]);
                for (int jj = jb; jj <= je; ++jj) {
                    const double t = static_cast<double>(jj - jb + 1) -
                                     (x[static_cast<std::size_t>(jj)] -
                                      x[static_cast<std::size_t>(jb)]) *
                                         c;
                    if (max_t < t) max_t = t;
                }
            }
            if (dip_l < max_t) dip_l = max_t;
        }

        // Dip of the concave majorant between change points ih..l_lcm.
        double dip_u = 0.0;
        for (int j = ih; j < l_lcm; ++j) {
            double max_t = 1.0;
            const int jb = lcm[static_cast<std::size_t>(j)];
            const int je = lcm[static_cast<std::size_t>(j + 1)];
            if (je - jb > 1 &&
                x[static_cast<std::size_t>(je)] != x[static_cast<std::size_t>(jb)]) {
                const double c = static_cast<double>(je - jb) /
                                 (x[static_cast<std::size_t>(je)] - x[static_cast<std::size_t>(jb)]);
                for (int jj = jb; jj <= je; ++jj) {
                    const double t = (x[static_cast<std::size_t>(jj)] -
                                      x[static_cast<std::size_t>(jb)]) *
                                         c -
                                     static_cast<double>(jj - jb - 1);
                    if (max_t < t) max_t = t;
                }
            }
            if (dip_u < max_t) dip_u = max_t;
        }

        const double dip_new = std::max(dip_l, dip_u);
        if (dip < dip_new) dip = dip_new;

        if (low == gcm[static_cast<std::size_t>(ig)] && high == lcm[static_cast<std::size_t>(ih)])
            break;
        low = gcm[static_cast<std::size_t>(ig)];
        high = lcm[static_cast<std::size_t>(ih)];
    }

    return dip / (2.0 * n);
}

inline double mixture_likelihood_ratio(const std::vector<double>& data, double& mean_out,
                                       double& std_dev_out) {
    machine_learning::GaussianMixtureModel gmm1(data, 1);
    gmm1.train(12345, true);
    const double log_lh1 = gmm1.log_likelihood();
    mean_out = gmm1.means()[0][0];
    std_dev_out = std::sqrt(gmm1.sigmas()[0](0, 0));

    machine_learning::GaussianMixtureModel gmm2(data, 2);
    gmm2.train(12345, true);
    const double log_lh2 = gmm2.log_likelihood();

    return 2.0 * (log_lh2 - log_lh1);
}

}  // namespace detail

// The one sample t-Test compares the mean of the sample to a hypothesized population mean.
// Returns the 2-sided p-value of the test statistic.
inline double one_sample_t_test(const std::vector<double>& sample, double population_mean = 0.0) {
    if (sample.size() < 2)
        throw std::invalid_argument("Sample must have at least 2 observations.");
    auto [m, var] = data::mean_variance(sample);
    const int N = static_cast<int>(sample.size());
    const double se = std::sqrt(var) / std::sqrt(static_cast<double>(N));
    const double t = std::fabs((m - population_mean) / se);
    return 2.0 * distributions::StudentT(static_cast<double>(N - 1)).ccdf(t);
}

// The t-test determines if there is a significant difference between the means of two samples
// drawn from populations with equal variances. Returns the 2-sided p-value.
inline double equal_variance_t_test(const std::vector<double>& s1, const std::vector<double>& s2) {
    if (s1.size() + s2.size() < 3)
        throw std::invalid_argument("Combined sample size must be at least 3.");
    auto [m1, v1] = data::mean_variance(s1);
    auto [m2, v2] = data::mean_variance(s2);
    const int N1 = static_cast<int>(s1.size());
    const int N2 = static_cast<int>(s2.size());
    const double df = static_cast<double>(N1 + N2 - 2);
    // Single-value sample contributes 0 to pooled SS (avoiding 0 * NaN).
    const double ss1 = (N1 == 1) ? 0.0 : static_cast<double>(N1 - 1) * v1;
    const double ss2 = (N2 == 1) ? 0.0 : static_cast<double>(N2 - 1) * v2;
    const double svar = (ss1 + ss2) / df;
    const double t = std::fabs((m1 - m2) / std::sqrt(svar * (1.0 / N1 + 1.0 / N2)));
    return 2.0 * distributions::StudentT(df).ccdf(t);
}

// The t-test determines if there is a significant difference between the means of two samples
// drawn from populations with unequal variances. Returns the 2-sided p-value.
inline double unequal_variance_t_test(const std::vector<double>& s1,
                                      const std::vector<double>& s2) {
    auto [ave1, var1] = data::mean_variance(s1);
    auto [ave2, var2] = data::mean_variance(s2);
    const double n1 = static_cast<double>(s1.size());
    const double n2 = static_cast<double>(s2.size());
    const double t = std::fabs((ave1 - ave2) / std::sqrt(var1 / n1 + var2 / n2));
    const double df = numerics::sqr(var1 / n1 + var2 / n2) /
                      (numerics::sqr(var1 / n1) / (n1 - 1.0) +
                       numerics::sqr(var2 / n2) / (n2 - 1.0));
    return 2.0 * distributions::StudentT(df).ccdf(t);
}

// The paired t-test determines whether the mean difference between two sets of observations is
// zero. Returns the 2-sided p-value.
inline double paired_t_test(const std::vector<double>& s1, const std::vector<double>& s2) {
    if (s1.size() != s2.size())
        throw std::invalid_argument("The two data samples must be the sample length.");
    auto [ave1, var1] = data::mean_variance(s1);
    auto [ave2, var2] = data::mean_variance(s2);
    const int n = static_cast<int>(s1.size());
    double cov = 0.0;
    for (int j = 0; j < n; ++j)
        cov += (s1[static_cast<std::size_t>(j)] - ave1) *
               (s2[static_cast<std::size_t>(j)] - ave2);
    const double df = static_cast<double>(n - 1);
    cov /= df;
    const double sd = std::sqrt((var1 + var2 - 2.0 * cov) / static_cast<double>(n));
    const double t = std::fabs((ave1 - ave2) / sd);
    return 2.0 * distributions::StudentT(df).ccdf(t);
}

// The F-test for significantly different variances. Returns the p-value of the test statistic.
inline double f_test(const std::vector<double>& s1, const std::vector<double>& s2) {
    if (s1.size() < 2 || s2.size() < 2)
        throw std::invalid_argument("Each sample must have at least 2 observations.");
    auto [ave1, var1] = data::mean_variance(s1);
    auto [ave2, var2] = data::mean_variance(s2);
    const double n1 = static_cast<double>(s1.size());
    const double n2 = static_cast<double>(s2.size());
    double df1, df2, f, p_val;
    if (var1 == 0.0 && var2 == 0.0) return 1.0;
    if (var1 > var2) {
        f = var1 / var2;
        df1 = n1 - 1.0;
        df2 = n2 - 1.0;
    } else {
        f = var2 / var1;
        df1 = n2 - 1.0;
        df2 = n1 - 1.0;
    }
    p_val = 2.0 * math::special::beta::incomplete(0.5 * df2, 0.5 * df1, df2 / (df2 + df1 * f));
    if (p_val > 1.0) p_val = 2.0 - p_val;
    return p_val;
}

// The one-sided F-test comparing two nested models (v2.3.0):
// df_numerator = df_restricted - df_full, p = P(F(df_numerator, df_full) > F).
inline void f_test_models(double sse_restricted, double sse_full, int df_restricted, int df_full,
                          double& f_stat, double& p_value) {
    if (df_restricted == df_full)
        throw std::invalid_argument("Restricted and full model degrees of freedom cannot be equal.");
    if (df_full <= 0)
        throw std::invalid_argument("Full model degrees of freedom must be positive.");
    if (df_restricted < df_full)
        throw std::invalid_argument(
            "The restricted model must have more residual degrees of freedom than the full model.");
    const int df_numerator = df_restricted - df_full;
    f_stat = ((sse_restricted - sse_full) / static_cast<double>(df_numerator)) /
             (sse_full / static_cast<double>(df_full));
    if (std::isnan(f_stat))
        p_value = std::numeric_limits<double>::quiet_NaN();
    else if (f_stat <= 0.0)
        p_value = 1.0;
    else
        p_value = math::special::beta::incomplete(
            0.5 * static_cast<double>(df_full), 0.5 * static_cast<double>(df_numerator),
            static_cast<double>(df_full) /
                (static_cast<double>(df_full) + static_cast<double>(df_numerator) * f_stat));
}

// The Jarque-Bera test for normality using raw central moments m_k = (1/N) * sum(d^k)
// (v2.3.0; matches Jarque-Bera 1987, R moments::jarque.test, and scipy.stats.jarque_bera).
inline double jarque_bera_test(const std::vector<double>& sample) {
    const int N = static_cast<int>(sample.size());
    const double m = data::mean(sample);
    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    for (int i = 0; i < N; ++i) {
        const double d = sample[static_cast<std::size_t>(i)] - m;
        const double d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    m2 /= N;
    m3 /= N;
    m4 /= N;
    const double S = m3 / std::pow(m2, 1.5);
    const double K = m4 / (m2 * m2) - 3.0;
    const double JB = static_cast<double>(N) / 6.0 * (S * S + K * K / 4.0);
    distributions::ChiSquared chi(2);
    return 1.0 - chi.cdf(JB);
}

// The Wald and Wolfowitz test for independence and stationarity (trend). Returns 2-sided p-value.
inline double wald_wolfowitz_test(const std::vector<double>& sample) {
    if (sample.size() < 3)
        throw std::invalid_argument("Wald-Wolfowitz test requires at least 3 observations.");
    const double xn = sample.back(), x1 = sample.front();
    double R = 0.0, S1 = 0.0, S2 = 0.0, S3 = 0.0, S4 = 0.0;
    const int n = static_cast<int>(sample.size());
    for (int i = 0; i < n; ++i) {
        const double xi = sample[static_cast<std::size_t>(i)];
        S1 += xi;
        S2 += numerics::sqr(xi);
        S3 += numerics::pow(xi, 3);
        S4 += numerics::pow(xi, 4);
        if (i < n - 1) R += xi * sample[static_cast<std::size_t>(i + 1)];
    }
    R += xn * x1;
    const double s12 = numerics::sqr(S1);
    const double s22 = numerics::sqr(S2);
    const double s14 = numerics::pow(S1, 4);

    const double eR = (s12 - S2) / static_cast<double>(n - 1);
    double varR = (s22 - S4) / static_cast<double>(n - 1) - numerics::sqr(eR);
    varR += (s14 - 4.0 * s12 * S2 + 4.0 * S1 * S3 + s22 - 2.0 * S4) /
            (static_cast<double>(n - 1) * static_cast<double>(n - 2));
    const double U = std::fabs((R - eR) / std::sqrt(varR));
    return (1.0 - distributions::Normal::standard_cdf(U)) * 2.0;
}

// The Ljung-Box test whether autocorrelations are different from zero. Returns p-value.
inline double ljung_box_test(const std::vector<double>& sample, int lag_max = -1) {
    const int n = static_cast<int>(sample.size());
    if (n < 2) throw std::invalid_argument("Ljung-Box test requires at least 2 observations.");
    if (lag_max < 0)
        lag_max = static_cast<int>(std::floor(
            std::min(10.0 * std::log10(static_cast<double>(n)), static_cast<double>(n - 1))));
    auto acf = Autocorrelation::function(sample, lag_max, Autocorrelation::Type::Correlation);
    if (!acf) return std::numeric_limits<double>::quiet_NaN();
    double Q = 0.0;
    for (int k = 1; k <= lag_max; ++k)
        Q += numerics::sqr((*acf)[static_cast<std::size_t>(k)][1]) / static_cast<double>(n - k);
    Q *= static_cast<double>(n) * static_cast<double>(n + 2);
    distributions::ChiSquared chi2(lag_max);
    return 1.0 - chi2.cdf(Q);
}

// The Mann-Whitney test for homogeneity and stationarity (jump). `sample1.size() <= sample2.size()`.
inline double mann_whitney_test(const std::vector<double>& sample1,
                                const std::vector<double>& sample2) {
    const int n1 = static_cast<int>(sample1.size());
    const int n2 = static_cast<int>(sample2.size());
    const int n = n1 + n2;
    if (n1 > n2)
        throw std::invalid_argument(
            "The first sample must have a length less than or equal to sample 2.");
    if (n1 <= 3 || n2 <= 3)
        throw std::invalid_argument("Each sample must have a length greater than 3.");
    if (n <= 20)
        throw std::invalid_argument("The combined sample 1 & 2 must have a length greater than 20.");

    std::vector<double> sample;
    sample.reserve(sample1.size() + sample2.size());
    sample.insert(sample.end(), sample1.begin(), sample1.end());
    sample.insert(sample.end(), sample2.begin(), sample2.end());

    double R = 0.0, T = 0.0;
    std::vector<double> ignored_ties;
    const auto ranks = data::ranks_in_place(sample, ignored_ties);

    for (std::size_t i = 0; i < sample1.size(); ++i) R += ranks[i];
    for (double group_size : detail::tie_group_sizes(sample)) {
        T += (numerics::pow(group_size, 3) - group_size) /
             (static_cast<double>(n) * static_cast<double>(n - 1));
    }

    const double V = R - static_cast<double>(n1) * (static_cast<double>(n1) + 1.0) / 2.0;
    const double W = static_cast<double>(n1) * static_cast<double>(n2) - V;
    const double U = std::min(V, W);
    // v2.3.0: double division avoids truncating odd n1 * n2 / 2.
    const double e_u = static_cast<double>(n1) * static_cast<double>(n2) / 2.0;
    const double var_u =
        static_cast<double>(n1) * static_cast<double>(n2) / 12.0 * (static_cast<double>(n + 1) - T);
    const double z = std::fabs((U - e_u) / std::sqrt(var_u));
    return (1.0 - distributions::Normal::standard_cdf(z)) * 2.0;
}

// The Mann-Kendall test for homogeneity and stationarity (trend). Returns 2-sided p-value.
inline double mann_kendall_test(const std::vector<double>& sample) {
    const int n = static_cast<int>(sample.size());
    if (n < 10)
        throw std::invalid_argument("The sample size must be greater than or equal to 10.");

    double S = 0.0, T = 0.0;
    for (int i = 0; i < n - 1; ++i)
        for (int j = i + 1; j < n; ++j)
            S += static_cast<double>(detail::sign_of(sample[static_cast<std::size_t>(j)] -
                                                     sample[static_cast<std::size_t>(i)]));

    for (double group_size : detail::tie_group_sizes(sample)) {
        T += group_size * (group_size - 1.0) * (2.0 * group_size + 5.0);
    }
    const double var_s =
        (static_cast<double>(n) * static_cast<double>(n - 1) * static_cast<double>(2 * n + 5) - T) /
        18.0;
    const double z = std::fabs((S - static_cast<double>(detail::sign_of(S))) / std::sqrt(var_s));

    return (1.0 - distributions::Normal::standard_cdf(z)) * 2.0;
}

// The linear trend test for stationarity (trend). Returns the 2-sided p-value.
inline double linear_trend_test(const std::vector<double>& indices,
                                const std::vector<double>& sample) {
    if (indices.size() != sample.size())
        throw std::invalid_argument("The indices must be the same length as the sample data");
    math::linalg::Matrix x_vals(static_cast<int>(indices.size()), 1, indices);
    math::linalg::Vector y_vals(sample);
    data::regression::LinearRegression lm(x_vals, y_vals, true);
    return 2.0 * distributions::StudentT(static_cast<double>(lm.degrees_of_freedom()))
                     .ccdf(std::fabs(lm.parameters()[1] / lm.parameter_standard_errors()[1]));
}

// Exact two-sample Kolmogorov-Smirnov statistic between two already-sorted finite samples
// using 64-bit integer counts D = max |i*n2 - j*n1| / (n1 * n2). Precondition: both vectors
// are non-empty, finite, and sorted ascending.
inline double two_sample_kolmogorov_smirnov_sorted(const std::vector<double>& first,
                                                   const std::vector<double>& second) {
    const std::size_t n1 = first.size();
    const std::size_t n2 = second.size();
    std::size_t i = 0;
    std::size_t j = 0;
    std::int64_t supremum = 0;
    while (i < n1 && j < n2) {
        const double value = std::min(first[i], second[j]);
        while (i < n1 && first[i] == value) ++i;
        while (j < n2 && second[j] == value) ++j;
        const std::int64_t gap =
            std::llabs(static_cast<std::int64_t>(i) * static_cast<std::int64_t>(n2) -
                       static_cast<std::int64_t>(j) * static_cast<std::int64_t>(n1));
        if (gap > supremum) supremum = gap;
    }
    return static_cast<double>(supremum) /
           static_cast<double>(static_cast<std::int64_t>(n1) * static_cast<std::int64_t>(n2));
}

// Validates that both samples are non-empty, finite, and sorted ascending, then computes
// the exact two-sample Kolmogorov-Smirnov statistic sup |F1(t) - F2(t)|.
inline double two_sample_kolmogorov_smirnov(const std::vector<double>& first,
                                            const std::vector<double>& second) {
    detail::validate_sorted_sample(first);
    detail::validate_sorted_sample(second);
    return two_sample_kolmogorov_smirnov_sorted(first, second);
}

// Computes Hartigan's dip statistic (algorithm AS 217). Returns 0 for an empty sample,
// between 1/(2n) and 1/4 for n >= 1; throws std::invalid_argument on NaN/infinite entries.
inline double hartigan_dip(const std::vector<double>& sample) {
    std::vector<double> x(sample.size());
    for (std::size_t i = 0; i < sample.size(); ++i) {
        x[i] = sample[i];
        if (!corehydro::numerics::is_finite(x[i]))
            throw std::invalid_argument("The sample must not contain NaN or infinite values.");
    }
    std::sort(x.begin(), x.end());
    return detail::sorted_dip(x);
}

// Hartigan's dip test of unimodality by uniform Monte Carlo simulation.
// Samples of 3 or fewer values return 1.0; throws std::out_of_range if realizations < 1.
inline double hartigan_dip_test(const std::vector<double>& sample, int realizations = 2000,
                                int seed = 12345) {
    if (realizations < 1)
        throw std::out_of_range("The number of realizations must be at least one.");
    const double dip = hartigan_dip(sample);
    const int n = static_cast<int>(sample.size());
    if (n <= 3) return 1.0;

    sampling::MersenneTwister master_rng(static_cast<std::uint32_t>(seed));
    const std::vector<int> seeds =
        utilities::next_integers(master_rng, 1, std::numeric_limits<int>::max(), realizations);
    int count = 0;
    for (int b = 0; b < realizations; ++b) {
        sampling::MersenneTwister sub_rng(static_cast<std::uint32_t>(seeds[static_cast<std::size_t>(b)]));
        std::vector<double> u = utilities::next_doubles(sub_rng, n);
        std::sort(u.begin(), u.end());
        if (dip <= detail::sorted_dip(u)) ++count;
    }
    return static_cast<double>(count) / static_cast<double>(realizations);
}

// The Gaussian mixture model likelihood-ratio test for unimodality (approximate chi-squared
// df = 3 p-value). Returns NaN when a mixture fit fails.
inline double unimodality_test(const std::vector<double>& sample) {
    const int n = static_cast<int>(sample.size());
    if (n < 10)
        throw std::invalid_argument("The sample size must be greater than or equal to 10.");

    try {
        double mean_val = 0.0, sd_val = 0.0;
        const double test_stat = detail::mixture_likelihood_ratio(sample, mean_val, sd_val);
        distributions::ChiSquared chi_squared(3);
        return 1.0 - chi_squared.cdf(test_stat);
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

// Parametric-bootstrap Gaussian mixture likelihood-ratio test for unimodality (McLachlan 1987).
// Draws `realizations` samples from the fitted 1-component Gaussian and returns
// (1 + #{T_b >= T}) / (1 + B_valid), excluding failed mixture fits.
inline double unimodality_test(const std::vector<double>& sample, int realizations,
                               int seed = 12345) {
    const int n = static_cast<int>(sample.size());
    if (n < 10)
        throw std::invalid_argument("The sample size must be greater than or equal to 10.");
    if (realizations < 1)
        throw std::out_of_range("The number of realizations must be at least one.");

    double observed = 0.0, mean_val = 0.0, sd_val = 0.0;
    try {
        observed = detail::mixture_likelihood_ratio(sample, mean_val, sd_val);
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    sampling::MersenneTwister master_rng(static_cast<std::uint32_t>(seed));
    const std::vector<int> seeds =
        utilities::next_integers(master_rng, 1, std::numeric_limits<int>::max(), realizations);
    int valid = 0;
    int exceed = 0;
    for (int b = 0; b < realizations; ++b) {
        const auto replicate =
            distributions::Normal(mean_val, sd_val)
                .generate_random_values(n, seeds[static_cast<std::size_t>(b)]);
        try {
            double tmp_m = 0.0, tmp_sd = 0.0;
            const double stat_b = detail::mixture_likelihood_ratio(replicate, tmp_m, tmp_sd);
            if (!std::isnan(stat_b)) {
                ++valid;
                if (stat_b >= observed) ++exceed;
            }
        } catch (...) {
            // Failed replicate fit is excluded from the bootstrap count.
        }
    }
    return static_cast<double>(exceed + 1) / static_cast<double>(valid + 1);
}

}  // namespace corehydro::numerics::data::hypothesis_tests
