// ported from: Numerics/Distributions/Regional/RegionalGrowthCurve.cs @ f97fb00
//
// Regional growth curve of the Hosking-Wallis index-flood procedure (Hosking & Wallis 1997,
// section 6.2): fits GLO, GEV, GNO, PE3, GPA, or KappaFour to regional average L-moments
// {1, lCV, tau3, tau4} and scales growth factors q(F) by site index floods l1^(i).
#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/distributions/base/i_linear_moment_estimation.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/distributions/generalized_extreme_value.hpp"
#include "corehydro/numerics/distributions/generalized_logistic.hpp"
#include "corehydro/numerics/distributions/generalized_normal.hpp"
#include "corehydro/numerics/distributions/generalized_pareto.hpp"
#include "corehydro/numerics/distributions/kappa_four.hpp"
#include "corehydro/numerics/distributions/pearson_type_iii.hpp"
#include "corehydro/numerics/distributions/regional/regional_data.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions::regional {

class RegionalGrowthCurve {
   public:
    /// Constructs the growth curve of a supported family fitted to regional L-moment ratios.
    RegionalGrowthCurve(UnivariateDistributionType distribution_type, double l_cv, double tau3,
                        double tau4 = std::numeric_limits<double>::quiet_NaN())
        : distribution_type_(distribution_type) {
        if (!is_supported(distribution_type))
            throw std::out_of_range(
                "The growth curve supports GLO, GEV, GNO, PE3, GPA and the four-parameter kappa.");
        if (!is_finite(l_cv) || l_cv <= 0.0)
            throw std::out_of_range("The regional L-CV must be positive and finite.");
        if (!is_finite(tau3))
            throw std::out_of_range("The regional L-skewness must be finite.");
        if (distribution_type == UnivariateDistributionType::KappaFour && !is_finite(tau4))
            throw std::out_of_range(
                "The kappa distribution needs a finite regional L-kurtosis.");
        distribution_ = fit(distribution_type, {1.0, l_cv, tau3, is_finite(tau4) ? tau4 : 0.0});
    }

    /// Constructs the growth curve fitted to the record-length weighted regional average
    /// L-moments of `data`.
    RegionalGrowthCurve(UnivariateDistributionType distribution_type, const RegionalData& data)
        : RegionalGrowthCurve(distribution_type, data.regional_average()) {
        data_ = data;
    }

    RegionalGrowthCurve(const RegionalGrowthCurve& other)
        : distribution_type_(other.distribution_type_),
          data_(other.data_),
          distribution_(other.distribution_ ? other.distribution_->clone() : nullptr) {}

    RegionalGrowthCurve& operator=(const RegionalGrowthCurve& other) {
        if (this != &other) {
            distribution_type_ = other.distribution_type_;
            data_ = other.data_;
            distribution_ = other.distribution_ ? other.distribution_->clone() : nullptr;
        }
        return *this;
    }

    RegionalGrowthCurve(RegionalGrowthCurve&&) noexcept = default;
    RegionalGrowthCurve& operator=(RegionalGrowthCurve&&) noexcept = default;

    UnivariateDistributionType distribution_type() const { return distribution_type_; }
    const std::optional<RegionalData>& data() const { return data_; }
    std::vector<double> parameters() const { return distribution_->get_parameters(); }

    /// Returns a clone of the growth curve distribution (whose mean is 1).
    std::unique_ptr<UnivariateDistributionBase> get_distribution() const {
        return distribution_->clone();
    }

    /// Returns the growth factor q(F) at a non-exceedance probability F in [0, 1].
    double growth_factor(double probability) const {
        return distribution_->inverse_cdf(probability);
    }

    /// Returns the growth factors at each non-exceedance probability in `probabilities`.
    std::vector<double> growth_factors(const std::vector<double>& probabilities) const {
        return distribution_->inverse_cdf(probabilities);
    }

    /// Returns site quantiles Q(F) = index_flood * q(F) for one site.
    std::vector<double> site_quantiles(double index_flood,
                                       const std::vector<double>& probabilities) const {
        if (!is_finite(index_flood) || index_flood <= 0.0)
            throw std::out_of_range("The index flood must be positive and finite.");
        std::vector<double> q = growth_factors(probabilities);
        for (double& v : q) v *= index_flood;
        return q;
    }

    /// Returns site quantiles [site][probability] for every site in `data`.
    math::linalg::Matrix2D site_quantiles(const RegionalData& data,
                                          const std::vector<double>& probabilities) const {
        std::vector<double> q = growth_factors(probabilities);
        const std::size_t sites = static_cast<std::size_t>(data.site_count());
        math::linalg::Matrix2D result(sites, std::vector<double>(q.size()));
        for (std::size_t i = 0; i < sites; ++i) {
            double index = data.mean()[i];
            if (!(index > 0.0))
                throw std::out_of_range("The mean of site " + std::to_string(i) +
                                        " must be positive.");
            for (std::size_t j = 0; j < q.size(); ++j) result[i][j] = index * q[j];
        }
        return result;
    }

    /// Returns whether `type` is supported as a regional growth curve (GLO, GEV, GNO, PE3, GPA, KappaFour).
    static bool is_supported(UnivariateDistributionType type) {
        return type == UnivariateDistributionType::GeneralizedLogistic ||
               type == UnivariateDistributionType::GeneralizedExtremeValue ||
               type == UnivariateDistributionType::GeneralizedNormal ||
               type == UnivariateDistributionType::PearsonTypeIII ||
               type == UnivariateDistributionType::GeneralizedPareto ||
               type == UnivariateDistributionType::KappaFour;
    }

    /// Fits a supported family to L-moments {l1, l2, t3, t4} via ParametersFromLinearMoments.
    static std::unique_ptr<UnivariateDistributionBase> fit(
        UnivariateDistributionType type, const std::vector<double>& moments) {
        std::unique_ptr<UnivariateDistributionBase> distribution;
        switch (type) {
            case UnivariateDistributionType::GeneralizedLogistic:
                distribution = std::make_unique<GeneralizedLogistic>();
                break;
            case UnivariateDistributionType::GeneralizedExtremeValue:
                distribution = std::make_unique<GeneralizedExtremeValue>();
                break;
            case UnivariateDistributionType::GeneralizedNormal:
                distribution = std::make_unique<GeneralizedNormal>();
                break;
            case UnivariateDistributionType::PearsonTypeIII:
                distribution = std::make_unique<PearsonTypeIII>();
                break;
            case UnivariateDistributionType::GeneralizedPareto:
                distribution = std::make_unique<GeneralizedPareto>();
                break;
            case UnivariateDistributionType::KappaFour:
                distribution = std::make_unique<KappaFour>();
                break;
            default:
                throw std::out_of_range(
                    "The growth curve supports GLO, GEV, GNO, PE3, GPA and the four-parameter "
                    "kappa.");
        }
        auto* lmom = dynamic_cast<ILinearMomentEstimation*>(distribution.get());
        auto params = lmom->parameters_from_linear_moments(moments);
        if (!distribution->validate_parameter_set(params))
            throw std::out_of_range("Fitted growth curve parameters are invalid.");
        distribution->set_parameters(params);
        return distribution;
    }

   private:
    RegionalGrowthCurve(UnivariateDistributionType distribution_type,
                        const std::vector<double>& regional)
        : RegionalGrowthCurve(distribution_type, regional[1], regional[2], regional[3]) {}

    UnivariateDistributionType distribution_type_;
    std::optional<RegionalData> data_;
    std::unique_ptr<UnivariateDistributionBase> distribution_;
};

}  // namespace corehydro::numerics::distributions::regional
