// ported from: Numerics/Distributions/Regional/RegionalData.cs @ f97fb00
//
// Site-level data container for Hosking-Wallis regional frequency analysis by L-moments
// (Hosking & Wallis 1993, 1997). Stores per-site names, record lengths, sample mean l1
// (index flood), L-CV t = l2/l1, and L-moment ratios t3, t4, t5; computes record-length
// or custom-weighted regional average L-moments, Hosking-Wallis discordancy D_i via
// 3-sweep symmetric matrix inversion, and 10%/5% discordancy critical values.
#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions::regional {

class RegionalData {
   public:
    /// Constructs regional data from each site's precomputed L-moments.
    /// `tau5` may be empty (all sites get NaN) or match `names.size()` (individual entries
    /// may be NaN, leaving that site out of the regional average t5).
    RegionalData(const std::vector<std::string>& names,
                 const std::vector<int>& record_lengths,
                 const std::vector<double>& mean,
                 const std::vector<double>& l_cv,
                 const std::vector<double>& tau3,
                 const std::vector<double>& tau4,
                 const std::vector<double>& tau5 = {}) {
        const std::size_t count = names.size();
        if (count == 0)
            throw std::invalid_argument("A region needs at least one site.");
        if (record_lengths.size() != count || mean.size() != count || l_cv.size() != count ||
            tau3.size() != count || tau4.size() != count ||
            (!tau5.empty() && tau5.size() != count))
            throw std::invalid_argument("Every site list must have one entry per site.");

        names_.resize(count);
        record_lengths_.resize(count);
        mean_.resize(count);
        lcv_.resize(count);
        t3_.resize(count);
        t4_.resize(count);
        t5_.resize(count);

        for (std::size_t i = 0; i < count; ++i) {
            if (record_lengths[i] < 1)
                throw std::out_of_range("Every record length must be at least 1.");
            if (!is_finite(mean[i]) || !is_finite(l_cv[i]) || !is_finite(tau3[i]) ||
                !is_finite(tau4[i]))
                throw std::out_of_range("The mean, L-CV, t3 and t4 of site " + std::to_string(i) +
                                        " must be finite.");
            if (l_cv[i] <= 0.0)
                throw std::out_of_range("The L-CV of site " + std::to_string(i) +
                                        " must be positive.");
            if (!tau5.empty() && std::isinf(tau5[i]))
                throw std::out_of_range("The t5 of site " + std::to_string(i) +
                                        " must be finite or NaN.");
            names_[i] = names[i];
            record_lengths_[i] = record_lengths[i];
            mean_[i] = mean[i];
            lcv_[i] = l_cv[i];
            t3_[i] = tau3[i];
            t4_[i] = tau4[i];
            t5_[i] = tau5.empty() ? std::numeric_limits<double>::quiet_NaN() : tau5[i];
        }
    }

    /// Constructs regional data from each site's raw sample. NaN values mark missing years
    /// and are omitted. If `names` is empty, sites are named "1", "2", ...
    static RegionalData from_samples(const std::vector<std::vector<double>>& samples,
                                     const std::vector<std::string>& names = {}) {
        const std::size_t count = samples.size();
        if (count == 0)
            throw std::invalid_argument("A region needs at least one site.");
        if (!names.empty() && names.size() != count)
            throw std::invalid_argument("There must be one name per sample.");

        std::vector<std::string> site_names(count);
        std::vector<int> n(count);
        std::vector<double> l1(count);
        std::vector<double> lcv(count);
        std::vector<double> t3(count);
        std::vector<double> t4(count);
        std::vector<double> t5(count);

        for (std::size_t i = 0; i < count; ++i) {
            const auto& sample = samples[i];
            std::vector<double> values;
            values.reserve(sample.size());
            for (double x : sample) {
                if (std::isnan(x)) continue;
                if (std::isinf(x))
                    throw std::invalid_argument("The sample of site " + std::to_string(i) +
                                                " holds an infinity.");
                values.push_back(x);
            }
            if (values.size() < 4)
                throw std::invalid_argument("The sample of site " + std::to_string(i) +
                                            " has fewer than four values.");
            auto moments = data::linear_moments(values, values.size() >= 5 ? 5 : 4);
            if (!(moments[0] > 0.0))
                throw std::invalid_argument("The sample of site " + std::to_string(i) +
                                            " has a nonpositive mean, so its L-CV is undefined.");
            site_names[i] = names.empty() ? std::to_string(i + 1) : names[i];
            n[i] = static_cast<int>(values.size());
            l1[i] = moments[0];
            lcv[i] = moments[1] / moments[0];
            t3[i] = moments[2];
            t4[i] = moments[3];
            t5[i] = moments.size() > 4 ? moments[4] : std::numeric_limits<double>::quiet_NaN();
        }
        return RegionalData(site_names, n, l1, lcv, t3, t4, t5);
    }

    int site_count() const { return static_cast<int>(names_.size()); }
    const std::vector<std::string>& names() const { return names_; }
    const std::vector<int>& record_lengths() const { return record_lengths_; }
    const std::vector<double>& mean() const { return mean_; }
    const std::vector<double>& l_cv() const { return lcv_; }
    const std::vector<double>& tau3() const { return t3_; }
    const std::vector<double>& tau4() const { return t4_; }
    const std::vector<double>& tau5() const { return t5_; }

    /// Returns {l1, l2, t3, t4, t5} for one site, with l2 = l1 * t.
    std::vector<double> site_linear_moments(int site) const {
        if (site < 0 || site >= site_count())
            throw std::out_of_range("Site index is out of range.");
        const std::size_t idx = static_cast<std::size_t>(site);
        return {mean_[idx], mean_[idx] * lcv_[idx], t3_[idx], t4_[idx], t5_[idx]};
    }

    /// Returns the record-length weighted regional average L-moments {1, t^R, t3^R, t4^R, t5^R}.
    std::vector<double> regional_average() const {
        std::vector<double> weights(static_cast<std::size_t>(site_count()));
        for (std::size_t i = 0; i < weights.size(); ++i)
            weights[i] = static_cast<double>(record_lengths_[i]);
        return weighted_average(weights);
    }

    /// Returns the regional average L-moments {1, t^R, t3^R, t4^R, t5^R} with custom weights.
    std::vector<double> regional_average(const std::vector<double>& weights) const {
        if (static_cast<int>(weights.size()) != site_count())
            throw std::invalid_argument("There must be one weight per site.");
        double total = 0.0;
        for (double w : weights) {
            if (!is_finite(w) || w < 0.0)
                throw std::invalid_argument("Every weight must be finite and nonnegative.");
            total += w;
        }
        if (!(total > 0.0))
            throw std::invalid_argument("At least one weight must be positive.");
        return weighted_average(weights);
    }

    /// Returns the Hosking-Wallis discordancy measure D_i of each site.
    /// Every D_i is 1 for three or fewer sites, and NaN when the SSCP matrix A is singular.
    std::vector<double> discordancy() const {
        const int sites = site_count();
        std::vector<double> d(static_cast<std::size_t>(sites));
        if (sites <= 3) {
            for (int i = 0; i < sites; ++i) d[static_cast<std::size_t>(i)] = 1.0;
            return d;
        }

        double m2 = 0.0, m3 = 0.0, m4 = 0.0;
        for (int i = 0; i < sites; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            m2 += lcv_[idx];
            m3 += t3_[idx];
            m4 += t4_[idx];
        }
        m2 /= sites;
        m3 /= sites;
        m4 /= sites;

        std::vector<double> work(static_cast<std::size_t>(sites) * 3U);
        for (int i = 0; i < sites; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            work[idx * 3U + 0U] = lcv_[idx] - m2;
            work[idx * 3U + 1U] = t3_[idx] - m3;
            work[idx * 3U + 2U] = t4_[idx] - m4;
        }

        double s[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
        for (int j = 0; j < 3; ++j)
            for (int k = j; k < 3; ++k)
                for (int i = 0; i < sites; ++i)
                    s[j][k] += work[static_cast<std::size_t>(i) * 3U + static_cast<std::size_t>(j)] *
                               work[static_cast<std::size_t>(i) * 3U + static_cast<std::size_t>(k)];

        // Invert the symmetric 3 x 3 matrix in place by three sweeps of its upper triangle.
        for (int k = 0; k < 3; ++k) {
            if (!(s[0][0] > 0.0)) {
                for (int i = 0; i < sites; ++i)
                    d[static_cast<std::size_t>(i)] = std::numeric_limits<double>::quiet_NaN();
                return d;
            }
            double temp0 = 1.0 / s[0][0];
            double temp1 = -s[0][1] * temp0;
            double temp2 = -s[0][2] * temp0;
            if (k > 1) temp1 = -temp1;
            if (k > 0) temp2 = -temp2;
            s[0][0] = s[1][1] + temp1 * s[0][1];
            s[0][1] = s[1][2] + temp1 * s[0][2];
            s[1][1] = s[2][2] + temp2 * s[0][2];
            s[0][2] = temp1;
            s[1][2] = temp2;
            s[2][2] = temp0;
        }
        s[1][0] = s[0][1];
        s[2][0] = s[0][2];
        s[2][1] = s[1][2];

        const double factor = static_cast<double>(sites) / 3.0;
        for (int i = 0; i < sites; ++i) {
            const std::size_t base = static_cast<std::size_t>(i) * 3U;
            double q = 0.0;
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k)
                    q += work[base + static_cast<std::size_t>(j)] *
                         work[base + static_cast<std::size_t>(k)] * s[j][k];
            d[static_cast<std::size_t>(i)] = q * factor;
        }
        return d;
    }

    /// Returns the critical value of the discordancy measure (significance = 0.10 or 0.05).
    static double discordancy_critical_value(int site_count, double significance = 0.10) {
        if (site_count < 1)
            throw std::out_of_range("The number of sites must be at least 1.");
        if (significance == 0.10) {
            return site_count > 18 ? 3.0 : kCritical10[site_count - 1];
        } else if (significance == 0.05) {
            return site_count > 18 ? 4.0 : kCritical5[site_count - 1];
        } else {
            throw std::out_of_range("The significance level must be 0.10 or 0.05.");
        }
    }

   private:
    static constexpr double kCritical10[18] = {
        3.0,    3.0,    3.0,    3.0,    1.3330, 1.6481, 1.9166, 2.1401, 2.3287,
        2.4906, 2.6321, 2.7573, 2.8694, 2.9709, 3.0,    3.0,    3.0,    3.0
    };

    static constexpr double kCritical5[18] = {
        4.0,    4.0,    4.0,    4.0,    1.3333, 1.6648, 1.9821, 2.2728, 2.5337,
        2.7666, 2.9748, 3.1620, 3.3310, 3.4844, 3.6246, 3.7532, 3.8718, 3.9816
    };

    std::vector<double> weighted_average(const std::vector<double>& w) const {
        double sum = 0.0, cv = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0, sum5 = 0.0;
        for (std::size_t i = 0; i < w.size(); ++i) {
            sum += w[i];
            cv += w[i] * lcv_[i];
            s3 += w[i] * t3_[i];
            s4 += w[i] * t4_[i];
            if (!std::isnan(t5_[i])) {
                s5 += w[i] * t5_[i];
                sum5 += w[i];
            }
        }
        return {1.0, cv / sum, s3 / sum, s4 / sum,
                sum5 > 0.0 ? s5 / sum5 : std::numeric_limits<double>::quiet_NaN()};
    }

    std::vector<std::string> names_;
    std::vector<int> record_lengths_;
    std::vector<double> mean_;
    std::vector<double> lcv_;
    std::vector<double> t3_;
    std::vector<double> t4_;
    std::vector<double> t5_;
};

}  // namespace corehydro::numerics::distributions::regional
