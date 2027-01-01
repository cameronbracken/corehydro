// ported from: Numerics/Sampling/Stratify.cs @ f97fb00
//
// Stratifies the x-axis or [0, 1] probability axis into StratificationBin objects on a linear,
// log10, or importance-distribution scale, per a StratificationOptions description.
//
// Ported: XValues (both overloads), XToExceedanceProbability, XToProbability, Probabilities
// (both overloads), ExceedanceProbabilities (both overloads), ProbabilityToX,
// ExceedanceProbabilityToX, and ImportanceDistribution.
//
// Omitted: MultivariateProbabilities (needs MultivariateNormal + LHS; kept out of this header
// because univariate_distribution_base.hpp includes stratify.hpp, so including multivariate_normal.hpp
// here would introduce a circular include).
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/sampling/stratification_bin.hpp"
#include "corehydro/numerics/sampling/stratification_options.hpp"

namespace corehydro::numerics::sampling {

class Stratify {
   public:
    enum class ImportanceDistribution {
        Gumbel,
        Normal,
        Uniform,
        Log10Uniform
    };

    // Returns a list of stratified x value bins.
    // Returns empty if options.is_valid() is false or options.is_probability() is true.
    static std::vector<StratificationBin> XValues(const StratificationOptions& options,
                                                   bool is_logarithmic = false) {
        std::vector<StratificationBin> bins;
        if (!options.is_valid() || options.is_probability()) return bins;

        double delta, offset, min, max, xl, xu;

        if (is_logarithmic) {
            // first determine the offset
            offset = options.lower_bound() <= 0.0 ? 1.0 - options.lower_bound() : 0.0;
            // get delta
            min = std::log10(options.lower_bound() + offset);
            max = std::log10(options.upper_bound() + offset);
            delta = (max - min) / options.number_of_bins();
            // stratify first bin
            xl = std::pow(10.0, min) - offset;
            xu = std::pow(10.0, std::log10(xl + offset) + delta) - offset;
            bins.emplace_back(xl, xu);
            // stratify remaining bins
            for (int i = 1; i < options.number_of_bins(); ++i) {
                xl = xu;
                xu = std::pow(10.0, std::log10(xl + offset) + delta) - offset;
                bins.emplace_back(xl, xu);
            }
        } else {
            // get delta
            delta = (options.upper_bound() - options.lower_bound()) / options.number_of_bins();
            // stratify first bin
            xl = options.lower_bound();
            xu = xl + delta;
            bins.emplace_back(xl, xu);
            // stratify remaining bins
            for (int i = 1; i < options.number_of_bins(); ++i) {
                xl = xu;
                xu = xl + delta;
                bins.emplace_back(xl, xu);
            }
        }

        return bins;
    }

    // Returns a list of stratified x value bins for a list of stratification options, sorted
    // ascending by upper_bound before concatenating each option's XValues().
    static std::vector<StratificationBin> XValues(std::vector<StratificationOptions> options,
                                                   bool is_logarithmic = false) {
        if (options.empty()) return {};

        std::stable_sort(options.begin(), options.end(),
                          [](const StratificationOptions& a, const StratificationOptions& b) {
                              return a.upper_bound() < b.upper_bound();
                          });

        std::vector<StratificationBin> bins;
        for (const auto& opt : options) {
            auto opt_bins = XValues(opt, is_logarithmic);
            bins.insert(bins.end(), opt_bins.begin(), opt_bins.end());
        }
        return bins;
    }

    static std::vector<StratificationBin> XToExceedanceProbability(
        const std::vector<StratificationBin>& x_values,
        const std::function<double(double)>& transform_function,
        bool is_exhaustive = true) {
        std::vector<StratificationBin> bins;
        if (x_values.empty()) return bins;

        double xu = transform_function(x_values.front().lower_bound());
        double xl = transform_function(x_values.front().upper_bound());
        bins.emplace_back(xl, xu);

        for (std::size_t i = 1; i < x_values.size(); ++i) {
            xu = xl;
            xl = transform_function(x_values[i].upper_bound());
            bins.emplace_back(xl, xu);
        }

        if (is_exhaustive) {
            bins.front().weight = 1.0 - bins.front().lower_bound();
            bins.back().weight = bins.back().upper_bound();
        }
        return bins;
    }

    static std::vector<StratificationBin> XToProbability(
        const std::vector<StratificationBin>& x_values,
        const std::function<double(double)>& transform_function,
        bool is_exhaustive = true) {
        std::vector<StratificationBin> bins;
        if (x_values.empty()) return bins;

        double xl = transform_function(x_values.front().lower_bound());
        double xu = transform_function(x_values.front().upper_bound());
        bins.emplace_back(xl, xu, is_exhaustive ? xu : xu - xl);

        for (std::size_t i = 1; i + 1 < x_values.size(); ++i) {
            xl = xu;
            xu = transform_function(x_values[i].upper_bound());
            bins.emplace_back(xl, xu);
        }

        if (x_values.size() > 1) {
            xl = xu;
            xu = transform_function(x_values.back().upper_bound());
            bins.emplace_back(xl, xu, is_exhaustive ? 1.0 - xl : xu - xl);
        } else if (is_exhaustive) {
            bins.back().weight = 1.0;
        }
        return bins;
    }

    // Returns a list of stratified non-exceedance probability bins (Stratify.cs:182).
    static std::vector<StratificationBin> Probabilities(
        const StratificationOptions& options,
        ImportanceDistribution distribution_type = ImportanceDistribution::Uniform,
        bool is_exhaustive = true) {
        std::vector<StratificationBin> bins;
        if (!options.is_valid() || !options.is_probability()) return bins;

        double delta, offset = 0.0, min, max, pl, pu, xl, xu, w;
        if (distribution_type == ImportanceDistribution::Log10Uniform) {
            if (options.lower_bound() == 0.0) offset = 1.0;
            min = std::log10(importance_inverse_cdf(distribution_type, options.lower_bound()) + offset);
            max = std::log10(importance_inverse_cdf(distribution_type, options.upper_bound()) + offset);
            delta = (max - min) / options.number_of_bins();

            xl = std::pow(10.0, min) - offset;
            xu = std::pow(10.0, std::log10(xl + offset) + delta) - offset;
            pl = importance_cdf(distribution_type, xl);
            pu = importance_cdf(distribution_type, xu);
            bins.emplace_back(pl, pu, is_exhaustive ? pu : pu - pl);

            for (int i = 1; i < options.number_of_bins() - 1; ++i) {
                xl = xu;
                xu = std::pow(10.0, std::log10(xl + offset) + delta) - offset;
                pl = importance_cdf(distribution_type, xl);
                pu = importance_cdf(distribution_type, xu);
                bins.emplace_back(pl, pu);
            }

            xl = xu;
            xu = std::pow(10.0, std::log10(xl + offset) + delta) - offset;
            pl = importance_cdf(distribution_type, xl);
            pu = importance_cdf(distribution_type, xu);
            w = is_exhaustive ? 1.0 - pl : pu - pl;
            bins.emplace_back(pl, pu, w);
        } else {
            min = importance_inverse_cdf(distribution_type, options.lower_bound());
            max = importance_inverse_cdf(distribution_type, options.upper_bound());
            delta = (max - min) / options.number_of_bins();

            xl = min;
            xu = xl + delta;
            pl = importance_cdf(distribution_type, xl);
            pu = importance_cdf(distribution_type, xu);
            bins.emplace_back(pl, pu, is_exhaustive ? pu : pu - pl);

            for (int i = 1; i < options.number_of_bins() - 1; ++i) {
                xl = xu;
                xu = xl + delta;
                pl = importance_cdf(distribution_type, xl);
                pu = importance_cdf(distribution_type, xu);
                bins.emplace_back(pl, pu);
            }

            xl = xu;
            xu = xl + delta;
            pl = importance_cdf(distribution_type, xl);
            pu = importance_cdf(distribution_type, xu);
            w = is_exhaustive ? 1.0 - pl : pu - pl;
            bins.emplace_back(pl, pu, w);
        }
        return bins;
    }

    static std::vector<StratificationBin> Probabilities(
        std::vector<StratificationOptions> options,
        ImportanceDistribution distribution_type = ImportanceDistribution::Uniform,
        bool is_exhaustive = true) {
        if (options.empty()) return {};

        std::stable_sort(options.begin(), options.end(),
                          [](const StratificationOptions& a, const StratificationOptions& b) {
                              return a.upper_bound() < b.upper_bound();
                          });

        std::vector<StratificationBin> bins;
        for (const auto& opt : options) {
            auto opt_bins = Probabilities(opt, distribution_type, false);
            bins.insert(bins.end(), opt_bins.begin(), opt_bins.end());
        }

        if (is_exhaustive && !bins.empty()) {
            bins.front().weight = bins.front().upper_bound();
            bins.back().weight = 1.0 - bins.back().lower_bound();
        }
        return bins;
    }

    // Returns a list of stratified exceedance probability bins (Stratify.cs:370).
    static std::vector<StratificationBin> ExceedanceProbabilities(
        const StratificationOptions& options,
        ImportanceDistribution distribution_type = ImportanceDistribution::Uniform,
        bool is_exhaustive = true) {
        std::vector<StratificationBin> bins;
        if (!options.is_valid() || !options.is_probability()) return bins;

        double delta, offset = 0.0, min, max, pl, pu, xl, xu;
        if (distribution_type == ImportanceDistribution::Log10Uniform) {
            if (options.lower_bound() == 0.0) offset = 1.0;
            min = std::log10(importance_inverse_cdf(distribution_type, options.lower_bound()) + offset);
            max = std::log10(importance_inverse_cdf(distribution_type, options.upper_bound()) + offset);
            delta = (max - min) / options.number_of_bins();

            xu = std::pow(10.0, max) - offset;
            xl = std::pow(10.0, std::log10(xu + offset) - delta) - offset;
            pl = importance_cdf(distribution_type, xl);
            pu = importance_cdf(distribution_type, xu);
            bins.emplace_back(pl, pu, is_exhaustive ? 1.0 - pl : pu - pl);

            for (int i = 1; i < options.number_of_bins() - 1; ++i) {
                xu = xl;
                xl = std::pow(10.0, std::log10(xu + offset) - delta) - offset;
                pl = importance_cdf(distribution_type, xl);
                pu = importance_cdf(distribution_type, xu);
                bins.emplace_back(pl, pu);
            }

            xu = xl;
            xl = std::pow(10.0, std::log10(xu + offset) - delta) - offset;
            pl = importance_cdf(distribution_type, xl);
            pu = importance_cdf(distribution_type, xu);
            bins.emplace_back(pl, pu, is_exhaustive ? pu : pu - pl);
        } else {
            min = importance_inverse_cdf(distribution_type, options.lower_bound());
            max = importance_inverse_cdf(distribution_type, options.upper_bound());
            delta = (max - min) / options.number_of_bins();

            xu = max;
            xl = xu - delta;
            pl = importance_cdf(distribution_type, xl);
            pu = importance_cdf(distribution_type, xu);
            bins.emplace_back(pl, pu, is_exhaustive ? 1.0 - pl : pu - pl);

            for (int i = 1; i < options.number_of_bins() - 1; ++i) {
                xu = xl;
                xl = xu - delta;
                pl = importance_cdf(distribution_type, xl);
                pu = importance_cdf(distribution_type, xu);
                bins.emplace_back(pl, pu);
            }

            xu = xl;
            xl = xu - delta;
            pl = importance_cdf(distribution_type, xl);
            pu = importance_cdf(distribution_type, xu);
            bins.emplace_back(pl, pu, is_exhaustive ? pu : pu - pl);
        }
        return bins;
    }

    static std::vector<StratificationBin> ExceedanceProbabilities(
        std::vector<StratificationOptions> options,
        ImportanceDistribution distribution_type = ImportanceDistribution::Uniform,
        bool is_exhaustive = true) {
        if (options.empty()) return {};

        std::stable_sort(options.begin(), options.end(),
                          [](const StratificationOptions& a, const StratificationOptions& b) {
                              return a.upper_bound() > b.upper_bound();
                          });

        std::vector<StratificationBin> bins;
        for (const auto& opt : options) {
            auto opt_bins = ExceedanceProbabilities(opt, distribution_type, false);
            bins.insert(bins.end(), opt_bins.begin(), opt_bins.end());
        }

        if (is_exhaustive && !bins.empty()) {
            bins.front().weight = 1.0 - bins.front().lower_bound();
            bins.back().weight = bins.back().upper_bound();
        }
        return bins;
    }

    static std::vector<StratificationBin> ProbabilityToX(
        const std::vector<StratificationBin>& probabilities,
        const std::function<double(double)>& transform_function) {
        std::vector<StratificationBin> bins;
        if (probabilities.empty()) return bins;

        double xl = transform_function(probabilities.front().lower_bound());
        double xu = transform_function(probabilities.front().upper_bound());
        bins.emplace_back(xl, xu);

        for (std::size_t i = 1; i < probabilities.size(); ++i) {
            xl = xu;
            xu = transform_function(probabilities[i].upper_bound());
            bins.emplace_back(xl, xu);
        }
        return bins;
    }

    static std::vector<StratificationBin> ExceedanceProbabilityToX(
        const std::vector<StratificationBin>& probabilities,
        const std::function<double(double)>& transform_function) {
        std::vector<StratificationBin> bins;
        if (probabilities.empty()) return bins;

        double xl = transform_function(probabilities.front().upper_bound());
        double xu = transform_function(probabilities.front().lower_bound());
        bins.emplace_back(xl, xu);

        for (std::size_t i = 1; i < probabilities.size(); ++i) {
            xl = xu;
            xu = transform_function(probabilities[i].lower_bound());
            bins.emplace_back(xl, xu);
        }
        return bins;
    }

   private:
    static double importance_cdf(ImportanceDistribution dist, double x) {
        switch (dist) {
            case ImportanceDistribution::Gumbel:
                return std::exp(-std::exp(-x));
            case ImportanceDistribution::Normal:
                return math::special::detail::normal_standard_cdf(x);
            case ImportanceDistribution::Uniform:
            case ImportanceDistribution::Log10Uniform:
                if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
                return x <= 0.0 ? 0.0 : (x >= 1.0 ? 1.0 : x);
        }
        throw std::out_of_range("Invalid importance distribution type.");
    }

    static double importance_inverse_cdf(ImportanceDistribution dist, double p) {
        if (!(p >= 0.0 && p <= 1.0))
            throw std::out_of_range("probability must be between 0 and 1");
        switch (dist) {
            case ImportanceDistribution::Gumbel:
                if (p == 0.0) return -std::numeric_limits<double>::infinity();
                if (p == 1.0) return std::numeric_limits<double>::infinity();
                return -std::log(-std::log(p));
            case ImportanceDistribution::Normal:
                return math::special::detail::normal_standard_z(p);
            case ImportanceDistribution::Uniform:
            case ImportanceDistribution::Log10Uniform:
                return p;
        }
        throw std::out_of_range("Invalid importance distribution type.");
    }
};

}  // namespace corehydro::numerics::sampling
