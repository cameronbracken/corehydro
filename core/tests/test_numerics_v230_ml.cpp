// Wave 4B Machine Learning tests for Numerics v2.3.0 (f97fb00) sync.
//
// Curates oracle checks from:
//   - Test_GaussianProcessRegression.cs (scikit-learn, DiceKriging, finite differences, edge cases)
//   - Test_Kriging.cs (gstat Meuse log(zinc), Isaaks & Srivastava Ch. 12, custom distance, edge cases)
//   - Test_ElasticNetRegression.cs (glmnet & scikit-learn Prostate paths, CV, large KKT, edge cases)
//   - Test_PrincipalComponentAnalysis.cs (scikit-learn & R prcomp Iris/Random/Wide, large, edge cases)
//   - Test_GeneralizedLinearModel.cs (v2.3.0 Fisher scoring, MLE AIC, Fisher/HC0 SEs, link-scale CI)
//   - Test_GMM.cs (v2.3.0 Bishop Section 9.2.2 M-step fix, exact reference fixtures)
//   - Test_kNN.cs (v2.3.0 zero-distance exact matches, exact reference fixtures & FNV-1a BitHash)
//   - Test_NaiveBayes.cs (v2.3.0 exact reference fixtures, FNV-1a BitHash, empty-row predict)
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include "check.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/machine_learning/supervised/elastic_net_regression.hpp"
#include "corehydro/numerics/machine_learning/supervised/gaussian_process_regression.hpp"
#include "corehydro/numerics/machine_learning/supervised/generalized_linear_model.hpp"
#include "corehydro/numerics/machine_learning/supervised/k_nearest_neighbors.hpp"
#include "corehydro/numerics/machine_learning/supervised/kriging.hpp"
#include "corehydro/numerics/machine_learning/supervised/naive_bayes.hpp"
#include "corehydro/numerics/machine_learning/support/gaussian_process_kernel.hpp"
#include "corehydro/numerics/machine_learning/support/variogram_model.hpp"
#include "corehydro/numerics/machine_learning/unsupervised/gaussian_mixture_model.hpp"
#include "corehydro/numerics/machine_learning/unsupervised/principal_component_analysis.hpp"
#include "corehydro/numerics/math/linalg/cholesky_decomposition.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "data/fpp3_dataset.hpp"
#include "data/glm_dataset.hpp"

namespace ml = corehydro::numerics::machine_learning;
namespace la = corehydro::numerics::math::linalg;
namespace fn = corehydro::numerics::functions;
namespace fpp3 = corehydro::testdata::fpp3;
namespace glm = corehydro::testdata::glm;

namespace {

std::uint64_t double_to_bits(double v) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

std::uint64_t bit_hash(const std::vector<double>& values) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (double v : values) {
        hash ^= double_to_bits(v);
        hash *= 1099511628211ULL;
    }
    return hash;
}

la::Matrix reference_fixture() {
    la::Matrix x(30, 2);
    for (int i = 0; i < 30; ++i) {
        x(i, 0) = 3.0 * std::sin(1.3 * i) + 4.0 * (i % 3);
        x(i, 1) = 2.0 * std::cos(0.7 * i) + 3.0 * (i % 3);
    }
    return x;
}

la::Matrix large_fixture(int n) {
    la::Matrix x(n, 4);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 4; ++j) {
            std::uint32_t hash =
                static_cast<std::uint32_t>(i) * 2654435761U + static_cast<std::uint32_t>(j) * 40503U;
            x(i, j) = 4.0 * ((i * 7 + j) % 5) + static_cast<double>(hash % 1000U) / 333.0 + 0.5 * j;
        }
    }
    return x;
}

void check_array_near(const std::vector<double>& actual, const std::vector<double>& expected,
                      double tol) {
    CHECK_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < expected.size() && i < actual.size(); ++i)
        CHECK_NEAR(actual[i], expected[i], tol);
}

void check_relative(const std::vector<double>& actual, const std::vector<double>& expected,
                    double rel_tol) {
    CHECK_TRUE(actual.size() >= expected.size());
    for (std::size_t i = 0; i < expected.size() && i < actual.size(); ++i)
        CHECK_NEAR(actual[i], expected[i], rel_tol * std::fabs(expected[i]));
}

// ============================================================================================
// 1. GaussianProcessRegression (Test_GaussianProcessRegression.cs)
// ============================================================================================

const la::Matrix kGprX(20, 2, {
    2.17738, 4.468612, 0.422221, 0.85312,  2.075278, 1.681632, 2.589626, 1.854974,
    1.116576, 1.362185, 2.400869, 3.308961, 4.865415, 1.700204, 0.325616, 2.560091,
    1.276959, 4.135343, 1.341062, 2.710866, 2.306571, 3.137435, 4.136313, 4.379834,
    1.833662, 3.562892, 0.146983, 2.986456, 4.691899, 4.698327, 2.858201, 3.11807,
    4.388905, 2.004548, 4.923774, 0.655181, 4.544085, 3.590644, 0.604429, 2.354407});

const std::vector<double> kGprY = {
    0.351994, 0.40821, 0.47164, 0.07751, 0.478611,
    1.263938, -1.495783, 0.700854, 0.722551, 1.36381,
    1.176089, -1.27139, 1.273614, 0.376775, -1.4263,
    0.704797, -1.399868, -0.755925, -0.561013, 0.765501};

const la::Matrix kGprXTest(5, 2, {
    4.895609, 4.584463, 3.311492, 4.835238, 4.614585, 2.685911,
    3.686731, 4.749443, 1.109237, 2.813448});

void test_gpr_fixed_hyperparameters_sklearn() {
    struct Case {
        ml::GaussianProcessKernel kernel;
        std::vector<double> mean;
        std::vector<double> variance;
    };
    const std::vector<Case> cases = {
        {ml::GaussianProcessKernel::SquaredExponential,
         {-1.1127663537671013, -0.4604556753573034, -0.9536015918309001, -0.9766035131606234,
          1.1917048089092517},
         {0.11480053638022512, 0.685352997352126, 0.07300488298698184, 0.35138274363018357,
          0.05880634591730805}},
        {ml::GaussianProcessKernel::Matern32,
         {-1.1480876728372387, -0.25263722765765345, -0.9973917506709256, -0.7100386759579167,
          1.1570820272031264},
         {0.25936234741888115, 0.9942478326403716, 0.34203666010974504, 0.7019147522439588,
          0.22461735955131393}},
        {ml::GaussianProcessKernel::Matern52,
         {-1.1539773351302574, -0.30133111685036734, -0.9766047557680853, -0.7891942848632747,
          1.1717630496275309},
         {0.1883266934648995, 0.927063103820427, 0.226011800382395, 0.5868157606259463,
          0.14255578199131747}},
        {ml::GaussianProcessKernel::Exponential,
         {-1.0327096143735268, -0.16621273974225487, -0.9812034746376436, -0.5324662582286298,
          1.037597307547525},
         {0.5982533184422584, 1.1111268666271539, 0.7003965830836418, 0.9616314294727016,
          0.5738773196012075}},
    };
    for (const auto& c : cases) {
        ml::GaussianProcessRegression gp(kGprX, kGprY, c.kernel, ml::GaussianProcessMean::Zero);
        gp.set_hyperparameters(1.3, {0.7, 1.4}, 0.05);
        auto [mean, var] = gp.predict_with_variance(kGprXTest);
        check_array_near(mean, c.mean, 1e-10);
        check_array_near(var, c.variance, 1e-10);
        check_array_near(gp.predict(kGprXTest), c.mean, 1e-10);
    }
}

void test_gpr_lml_and_gradient_sklearn() {
    const std::vector<double> theta = {0.26236426446749106, -0.35667494393873245,
                                       0.3364722366212129, -2.995732273553991};
    struct Case {
        ml::GaussianProcessKernel kernel;
        double value;
        std::vector<double> grad;
    };
    const std::vector<Case> cases = {
        {ml::GaussianProcessKernel::SquaredExponential, -17.353567599429812,
         {-3.9556504319712587, 8.074717132218396, -1.0716460834247847, -1.3476845680630494}},
        {ml::GaussianProcessKernel::Matern32, -19.729743150304376,
         {-5.592410606350765, 5.1937886718929045, 1.832652000703173, -0.8565991207251593}},
        {ml::GaussianProcessKernel::Matern52, -18.874995948460196,
         {-5.2049826156163475, 6.161658242918673, 1.5715597014179064, -1.034042542484141}},
        {ml::GaussianProcessKernel::Exponential, -22.068772851111326,
         {-6.074820885721332, 2.77041194457008, 1.5381834894073994, -0.5005473080236931}},
    };
    for (const auto& c : cases) {
        ml::GaussianProcessRegression gp(kGprX, kGprY, c.kernel, ml::GaussianProcessMean::Zero);
        std::vector<double> grad(4, 0.0);
        double val = gp.evaluate_log_marginal_likelihood(theta, &grad);
        CHECK_NEAR(val, c.value, 1e-10);
        check_array_near(grad, c.grad, 1e-10);
        CHECK_TRUE(!gp.is_trained());
    }
}

void test_gpr_gradient_finite_differences() {
    const ml::GaussianProcessKernel kernels[4] = {
        ml::GaussianProcessKernel::SquaredExponential, ml::GaussianProcessKernel::Matern32,
        ml::GaussianProcessKernel::Matern52, ml::GaussianProcessKernel::Exponential};
    const ml::GaussianProcessMean means[3] = {
        ml::GaussianProcessMean::Zero, ml::GaussianProcessMean::Constant,
        ml::GaussianProcessMean::Linear};
    for (auto kernel : kernels) {
        for (auto mean : means) {
            for (bool ard : {true, false}) {
                ml::GaussianProcessRegression gp(kGprX, kGprY, kernel, mean);
                gp.set_use_ard(ard);
                std::vector<double> theta =
                    ard ? std::vector<double>{0.2, -0.4, 0.3, -2.5}
                        : std::vector<double>{0.2, -0.1, -2.5};
                std::vector<double> grad(theta.size(), 0.0);
                gp.evaluate_log_marginal_likelihood(theta, &grad);
                for (std::size_t k = 0; k < theta.size(); ++k) {
                    const double h = 1e-5;
                    auto up = theta;
                    up[k] += h;
                    auto down = theta;
                    down[k] -= h;
                    double fd = (gp.evaluate_log_marginal_likelihood(up) -
                                 gp.evaluate_log_marginal_likelihood(down)) /
                                (2.0 * h);
                    CHECK_NEAR(grad[k], fd, 1e-6 * std::max(1.0, std::fabs(fd)));
                }
            }
        }
    }
}

void test_gpr_constant_mean_dicekriging() {
    struct Case {
        ml::GaussianProcessKernel kernel;
        bool two_d;
        double beta;
        double lml;
        std::vector<double> mean;
        std::vector<double> sd;
        std::vector<double> loo_mean;
        std::vector<double> loo_sd;
    };
    const std::vector<Case> cases = {
        {ml::GaussianProcessKernel::SquaredExponential, true, -0.2533227568495846,
         -17.207036286389712,
         {-1.1422014152327056, -0.5523740019155226, -0.9642646761734249, -1.042565749217851,
          1.1890743562663684},
         {0.409581468109446, 0.8741755774374709, 0.3512731975770205, 0.645158473740027,
          0.3298938559062771},
         {0.8234025631502082, 0.12353915287096223, 0.3537219341535704, 0.40800789700140994,
          0.6453737588862574, 1.0671735702824139, -0.9606917798948434, 0.5616720197502254,
          0.6864736955206641, 1.0920436391405692, 1.26883683538361, -0.5872929775506722,
          1.2052106684610255, 0.5241027114460828, -0.5461232422221721, 0.5628768138690396,
          -0.9617124724879549, -1.3744813865865877, -1.5708138958621498, 0.8658940686821572},
         {0.7089292633250356, 0.8527408050038996, 0.5923579420765933, 0.5988085526466984,
          0.6583576795945112, 0.3005334408195215, 0.5713049053640077, 0.3101177047062815,
          0.7427663862634855, 0.5229551068018224, 0.3071767086645191, 0.7423989796914751,
          0.4085698955945149, 0.48548464872876895, 0.7513924606111904, 0.573973927483676,
          0.6920845484163884, 0.7740862512250658, 0.6220663488510881, 0.3820101604888891}},
        {ml::GaussianProcessKernel::Matern52, false, 0.06874590423084427, -26.48166773684785,
         {-1.1043774142201899, 0.17746283023219653, -1.1165668475697144, -0.5805645007934437,
          0.6072695913584623},
         {0.2684408794860683, 0.6876181856393597, 0.26473139574229554, 0.6848645268177032,
          0.28485650094887865},
         {0.9121135625835328, 0.7083244604686663, 0.8814667911805174, 1.1615025032291313,
          0.8245537633231134, 0.5491465993465364, -0.9021266896786133, 0.4551578676707135,
          1.0406669220914162, 0.7958203640935679, 0.6411278455244476, -1.0206535445942537,
          0.6371858304600188, 0.5544688201326462, -0.9677649328886871, -0.3273620895721353,
          -0.9410827486724371, -1.4580930832409866, -1.4711323181560059, 0.3783537021266793},
         {0.27321176380067663, 0.2838637712192886, 0.2879023749052121, 0.3218198703932474,
          0.35314352125455345, 0.27969139716546865, 0.28425493972742294, 0.2827589149363555,
          0.28184097141343734, 0.3061171008931187, 0.27093970674262013, 0.5285521441558658,
          0.4061486551242107, 0.4469091101054316, 0.2869968771122185, 0.5452083944126658,
          0.30907380111753247, 0.33055036492141954, 0.29030849260255565, 0.3713797131696663}},
        {ml::GaussianProcessKernel::Exponential, false, 0.07911300306020555, -19.627741141988526,
         {-1.1037220192685548, 0.05808157217322882, -0.9957927640229468, -0.43535931349581014,
          0.5058570211833321},
         {0.3578122487026808, 0.9840989508446468, 0.45761938902734434, 0.9827359769723157,
          0.3470212962411389},
         {0.796509558738645, 0.6923737425209513, 0.6637206663529045, 0.9642371474162564,
          0.7394952173710758, 0.7459217663123714, -0.8979182017868791, 0.4012930098812178,
          1.072652616735857, 0.741832865709982, 0.8246178487709575, -0.8173973353459854,
          0.6428735714721238, 0.5342797309135372, -0.9390757077484818, -0.012614046942782009,
          -0.8193821185584054, -1.3390454811663268, -1.3647745925728931, 0.41670093206129283},
         {0.5317521221551125, 0.5537005596668014, 0.5812299449747842, 0.685957268653342,
          0.7113757060045433, 0.552639051401738, 0.49036520380840076, 0.5523529359724013,
          0.4966834409673532, 0.5397596319774406, 0.5232539789468355, 0.8659341997197199,
          0.7950629648154715, 0.7839053123416456, 0.6023963347931631, 0.8823881982446433,
          0.6491451115405622, 0.5398548420803767, 0.5911962627965036, 0.7389540319326197}},
    };
    const std::vector<double> x0 = kGprX.column(0);
    const std::vector<double> xt0 = kGprXTest.column(0);
    for (const auto& c : cases) {
        ml::GaussianProcessRegression gp =
            c.two_d
                ? ml::GaussianProcessRegression(kGprX, kGprY, c.kernel,
                                                ml::GaussianProcessMean::Constant)
                : ml::GaussianProcessRegression(x0, kGprY, c.kernel,
                                                ml::GaussianProcessMean::Constant);
        gp.set_hyperparameters(1.3, c.two_d ? std::vector<double>{0.7, 1.4} : std::vector<double>{0.7},
                               0.05);
        CHECK_NEAR(gp.mean_coefficients()[0], c.beta, 1e-10);
        CHECK_NEAR(gp.log_marginal_likelihood(), c.lml, 1e-10);
        auto pred = c.two_d ? gp.predict_with_variance(kGprXTest, true)
                            : gp.predict_with_variance(xt0, true);
        check_array_near(pred.mean, c.mean, 1e-10);
        std::vector<double> sd(pred.variance.size());
        for (std::size_t i = 0; i < sd.size(); ++i) sd[i] = std::sqrt(pred.variance[i]);
        check_array_near(sd, c.sd, 1e-10);
        auto loo = gp.leave_one_out();
        check_array_near(loo.mean, c.loo_mean, 1e-10);
        std::vector<double> loo_sd(loo.variance.size());
        for (std::size_t i = 0; i < loo_sd.size(); ++i) loo_sd[i] = std::sqrt(loo.variance[i]);
        check_array_near(loo_sd, c.loo_sd, 1e-10);
    }
}

void test_gpr_training_and_edge_cases() {
    // Matches scikit-learn Matern 5/2 ARD optimum.
    {
        const std::vector<double> expected_theta = {-0.21507325548282558, 0.7533513496347233,
                                                    0.4717007385151898, -5.149215521352981};
        ml::GaussianProcessRegression gp(kGprX, kGprY, ml::GaussianProcessKernel::Matern52,
                                         ml::GaussianProcessMean::Zero);
        gp.set_number_of_restarts(10);
        gp.train();
        CHECK_NEAR(gp.log_marginal_likelihood(), -8.686455631164588, 1e-7);
        std::vector<double> theta = {std::log(gp.signal_variance()), std::log(gp.length_scales()[0]),
                                     std::log(gp.length_scales()[1]), std::log(gp.noise_variance())};
        check_array_near(theta, expected_theta, 1e-4);
        CHECK_EQ(gp.jitter(), 0.0);
    }

    // Matches DiceKriging SE Constant optimum.
    {
        ml::GaussianProcessRegression gp(kGprX, kGprY,
                                         ml::GaussianProcessKernel::SquaredExponential,
                                         ml::GaussianProcessMean::Constant);
        gp.set_number_of_restarts(10);
        gp.train();
        CHECK_NEAR(gp.log_marginal_likelihood(), -6.802974579515503, 1e-7);
    }

    // Seeded determinism & fixed noise.
    {
        ml::GaussianProcessRegression a(kGprX, kGprY, ml::GaussianProcessKernel::Matern32);
        a.set_number_of_restarts(3);
        a.set_prng_seed(7);
        ml::GaussianProcessRegression b(kGprX, kGprY, ml::GaussianProcessKernel::Matern32);
        b.set_number_of_restarts(3);
        b.set_prng_seed(7);
        a.train();
        b.train();
        CHECK_EQ(a.log_marginal_likelihood(), b.log_marginal_likelihood());
        CHECK_EQ(a.length_scales(), b.length_scales());

        ml::GaussianProcessRegression c(kGprX, kGprY, ml::GaussianProcessKernel::Matern32);
        c.train(0.01);
        CHECK_EQ(c.noise_variance(), 0.01);
        CHECK_TRUE(c.log_marginal_likelihood() <= a.log_marginal_likelihood() + 1e-6);

        // Zero-noise training exercises the profiled-with-fixed-zero-noise branch.
        ml::GaussianProcessRegression z0(kGprX, kGprY, ml::GaussianProcessKernel::Matern52);
        z0.train(0.0);
        CHECK_EQ(z0.noise_variance(), 0.0);
        CHECK_TRUE(std::isfinite(z0.log_marginal_likelihood()));
        check_array_near(z0.predict(kGprX), kGprY, 1e-7);
    }

    // Shared length scale vs ARD.
    {
        ml::GaussianProcessRegression iso(kGprX, kGprY, ml::GaussianProcessKernel::Matern52,
                                          ml::GaussianProcessMean::Zero);
        iso.set_use_ard(false);
        iso.set_number_of_restarts(5);
        iso.train();
        ml::GaussianProcessRegression ard(kGprX, kGprY, ml::GaussianProcessKernel::Matern52,
                                          ml::GaussianProcessMean::Zero);
        ard.set_number_of_restarts(5);
        ard.train();
        CHECK_EQ(iso.length_scales().size(), 1U);
        CHECK_EQ(ard.length_scales().size(), 2U);
        CHECK_TRUE(iso.log_marginal_likelihood() <= ard.log_marginal_likelihood() + 1e-6);
    }

    // Zero-noise interpolation.
    {
        ml::GaussianProcessRegression gp(kGprX, kGprY, ml::GaussianProcessKernel::Matern52);
        gp.set_hyperparameters(1.0, {0.5, 0.5}, 0.0);
        auto [mean, var] = gp.predict_with_variance(kGprX);
        check_array_near(mean, kGprY, 1e-8);
        check_array_near(var, std::vector<double>(kGprY.size(), 0.0), 1e-8);
    }

    // Linear mean recovers plane.
    {
        std::vector<double> y_plane(static_cast<std::size_t>(kGprX.number_of_rows()));
        for (int i = 0; i < kGprX.number_of_rows(); ++i)
            y_plane[static_cast<std::size_t>(i)] = 2.0 - 0.5 * kGprX(i, 0) + 3.0 * kGprX(i, 1);
        ml::GaussianProcessRegression gp(kGprX, y_plane,
                                         ml::GaussianProcessKernel::SquaredExponential,
                                         ml::GaussianProcessMean::Linear);
        gp.set_hyperparameters(1.0, {1.0, 1.0}, 1e-6);
        check_array_near(gp.mean_coefficients(), {2.0, -0.5, 3.0}, 1e-8);
        CHECK_NEAR(gp.predict(la::Matrix(1, 2, {20.0, -10.0}))[0], 2.0 - 10.0 - 30.0, 1e-6);
    }

    // Duplicate inputs trigger jitter.
    {
        ml::GaussianProcessRegression gp(std::vector<double>{0.0, 1.0, 1.0, 2.0, 3.0},
                                         std::vector<double>{0.0, 0.8, 0.8, 0.9, 0.1},
                                         ml::GaussianProcessKernel::SquaredExponential);
        gp.set_hyperparameters(1.0, {1.0}, 0.0);
        CHECK_TRUE(gp.jitter() > 0.0);
        auto [mean, var] = gp.predict_with_variance(std::vector<double>{1.0, 1.5});
        CHECK_NEAR(mean[0], 0.8, 1e-3);
        CHECK_TRUE(std::isfinite(mean[1]));
        CHECK_TRUE(var[0] >= 0.0 && var[1] >= 0.0);
    }

    // Single observation closed form.
    {
        ml::GaussianProcessRegression gp(std::vector<double>{0.0}, std::vector<double>{2.0},
                                         ml::GaussianProcessKernel::SquaredExponential,
                                         ml::GaussianProcessMean::Zero);
        gp.set_hyperparameters(1.0, {1.0}, 0.5);
        auto [mean, var] = gp.predict_with_variance(std::vector<double>{1.0});
        const double k = std::exp(-0.5);
        CHECK_NEAR(mean[0], k * 2.0 / 1.5, 1e-14);
        CHECK_NEAR(var[0], 1.0 - k * k / 1.5, 1e-14);
        CHECK_NEAR(gp.log_marginal_likelihood(),
                   -0.5 * 4.0 / 1.5 - 0.5 * std::log(1.5) -
                       0.5 * std::log(2.0 * corehydro::numerics::kPi),
                   1e-14);
    }

    // Prediction intervals.
    {
        ml::GaussianProcessRegression gp(kGprX, kGprY, ml::GaussianProcessKernel::Matern52);
        gp.set_hyperparameters(1.3, {0.7, 1.4}, 0.05);
        la::Matrix interval = gp.predict(kGprXTest, 0.05, true);
        auto [mean, var] = gp.predict_with_variance(kGprXTest, true);
        for (std::size_t i = 0; i < mean.size(); ++i) {
            CHECK_NEAR(interval(static_cast<int>(i), 1), mean[i], 1e-14);
            CHECK_NEAR(interval(static_cast<int>(i), 0),
                       mean[i] - 1.959963984540054 * std::sqrt(var[i]), 1e-12);
            CHECK_NEAR(interval(static_cast<int>(i), 2),
                       mean[i] + 1.959963984540054 * std::sqrt(var[i]), 1e-12);
        }
    }

    // Large problem (n = 400 > CholeskyKernel::kParallelThreshold = 384) matches direct solve.
    {
        const int n = 400;
        la::Matrix x(n, 2);
        std::vector<double> y(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            x(i, 0) = std::fmod(i * 0.6180339887498949, 1.0);
            x(i, 1) = std::fmod(i * 0.7548776662466927, 1.0);
            y[static_cast<std::size_t>(i)] = std::sin(6.0 * x(i, 0)) + x(i, 1);
        }
        ml::GaussianProcessRegression gp(x, y, ml::GaussianProcessKernel::Matern52,
                                         ml::GaussianProcessMean::Zero);
        gp.set_hyperparameters(1.0, {0.3, 0.4}, 0.01);
        la::Matrix kmat(n);
        for (int a = 0; a < n; ++a) {
            for (int b = 0; b < n; ++b) {
                double dx0 = (x(a, 0) - x(b, 0)) / 0.3;
                double dx1 = (x(a, 1) - x(b, 1)) / 0.4;
                double r = std::sqrt(dx0 * dx0 + dx1 * dx1);
                double s5 = std::sqrt(5.0) * r;
                kmat(a, b) = (1.0 + s5 + 5.0 * r * r / 3.0) * std::exp(-s5) + (a == b ? 0.01 : 0.0);
            }
        }
        la::CholeskyDecomposition chol(kmat);
        la::Vector alpha = chol.solve(la::Vector(y));
        double expected_lml = -0.5 * la::Vector::dot_product(la::Vector(y), alpha) -
                              0.5 * chol.log_determinant() -
                              0.5 * n * std::log(2.0 * corehydro::numerics::kPi);
        CHECK_NEAR(gp.log_marginal_likelihood(), expected_lml, 1e-8 * std::fabs(expected_lml));
        double expected_mean = 0.0;
        for (int b = 0; b < n; ++b) {
            double dx0 = (0.25 - x(b, 0)) / 0.3;
            double dx1 = (0.75 - x(b, 1)) / 0.4;
            double r = std::sqrt(dx0 * dx0 + dx1 * dx1);
            double s5 = std::sqrt(5.0) * r;
            expected_mean += (1.0 + s5 + 5.0 * r * r / 3.0) * std::exp(-s5) * alpha[b];
        }
        CHECK_NEAR(gp.predict(la::Matrix(1, 2, {0.25, 0.75}))[0], expected_mean, 1e-8);
    }

    // Invalid arguments.
    CHECK_THROWS(ml::GaussianProcessRegression(kGprX, std::vector<double>(3, 0.0)));
    CHECK_THROWS(ml::GaussianProcessRegression(la::Matrix(0, 2), std::vector<double>{}));
    CHECK_THROWS(ml::GaussianProcessRegression(
        std::vector<double>{1.0, std::numeric_limits<double>::quiet_NaN()},
        std::vector<double>{1.0, 2.0}));
    CHECK_THROWS(ml::GaussianProcessRegression(kGprX, kGprY,
                                               static_cast<ml::GaussianProcessKernel>(4)));
    CHECK_THROWS(ml::GaussianProcessRegression(kGprX, kGprY, ml::GaussianProcessKernel::Matern52,
                                               static_cast<ml::GaussianProcessMean>(3)));
    {
        ml::GaussianProcessRegression gp(kGprX, kGprY);
        gp.set_number_of_restarts(-1);
        CHECK_THROWS(gp.train());
    }
    {
        ml::GaussianProcessRegression gp(kGprX, kGprY);
        CHECK_THROWS(gp.predict(kGprXTest));
        CHECK_THROWS(gp.leave_one_out());
        CHECK_THROWS(gp.set_hyperparameters(0.0, {1.0, 1.0}, 0.1));
        CHECK_THROWS(gp.set_hyperparameters(1.0, {1.0, 1.0, 1.0}, 0.1));
        CHECK_THROWS(gp.set_hyperparameters(1.0, {1.0, -1.0}, 0.1));
        CHECK_THROWS(gp.set_hyperparameters(1.0, {1.0, 1.0}, -0.1));
        CHECK_THROWS(gp.train(-1.0));
        CHECK_THROWS(gp.evaluate_log_marginal_likelihood({1.0, 2.0, 3.0}));
        gp.set_hyperparameters(1.0, {1.0, 1.0}, 0.1);
        CHECK_THROWS(gp.predict(la::Matrix(1, 1, {1.0})));
        CHECK_THROWS(gp.predict(std::vector<double>{1.0}));
        CHECK_THROWS(gp.predict(kGprXTest, 1.5));
    }
}

// ============================================================================================
// 2. Kriging (Test_Kriging.cs)
// ============================================================================================

const std::vector<double> kMeuseX = {
    181072.0, 181025.0, 181165.0, 181298.0, 181307.0, 181390.0, 181165.0, 181027.0,
    181060.0, 181232.0, 181191.0, 181032.0, 180874.0, 180969.0, 181011.0, 180830.0,
    180763.0, 180694.0, 180625.0, 180555.0, 180642.0, 180704.0, 180704.0, 181153.0,
    181147.0, 181167.0, 181008.0, 180973.0, 180916.0, 181352.0, 181133.0, 180878.0,
    180829.0, 180954.0, 180956.0, 180710.0, 180632.0, 180530.0, 180478.0, 180383.0,
    180494.0, 180561.0, 180451.0, 180410.0, 180355.0, 180292.0, 180283.0, 180282.0,
    180270.0, 180199.0, 180135.0, 180237.0, 180103.0, 179973.0, 179826.0, 179687.0,
    179792.0, 179902.0, 180100.0, 179604.0, 179526.0, 179495.0, 179489.0, 179414.0,
    179334.0, 179255.0, 179470.0, 179692.0, 179852.0, 179140.0, 179128.0, 179065.0,
    179007.0, 179110.0, 179032.0, 179095.0, 179058.0, 178810.0, 178912.0, 178981.0,
    179076.0, 180151.0, 179211.0, 181118.0, 179474.0, 179559.0, 179022.0, 178953.0,
    178875.0, 178803.0, 179029.0, 178605.0, 178701.0, 179547.0, 179301.0, 179405.0,
    179462.0, 179293.0, 179180.0, 179206.0, 179618.0, 179782.0, 179980.0, 180067.0,
    180162.0, 180451.0, 180328.0, 180276.0, 180114.0, 179881.0, 179774.0, 179657.0,
    179731.0, 179717.0, 179446.0, 179524.0, 179644.0, 180321.0, 180162.0, 180029.0,
    179797.0, 179642.0, 179849.0, 180265.0, 180107.0, 180462.0, 180478.0, 180347.0,
    180862.0, 180700.0, 180201.0, 180173.0, 180923.0, 180467.0, 179917.0, 179822.0,
    179991.0, 179120.0, 179034.0, 179085.0, 179236.0, 179456.0, 179550.0, 179445.0,
    179337.0, 179245.0, 179024.0, 178786.0, 179135.0, 179030.0, 179184.0, 179085.0,
    178875.0, 179466.0, 180627.0};

const std::vector<double> kMeuseY = {
    333611.0, 333558.0, 333537.0, 333484.0, 333330.0, 333260.0, 333370.0, 333363.0,
    333231.0, 333168.0, 333115.0, 333031.0, 333339.0, 333252.0, 333161.0, 333246.0,
    333104.0, 332972.0, 332847.0, 332707.0, 332708.0, 332717.0, 332664.0, 332925.0,
    332823.0, 332778.0, 332777.0, 332687.0, 332753.0, 332946.0, 332570.0, 332489.0,
    332450.0, 332399.0, 332318.0, 332330.0, 332445.0, 332538.0, 332578.0, 332476.0,
    332330.0, 332193.0, 332175.0, 332031.0, 332299.0, 332157.0, 332014.0, 331861.0,
    331707.0, 331591.0, 331552.0, 332351.0, 332297.0, 332255.0, 332217.0, 332161.0,
    332035.0, 332113.0, 332213.0, 332059.0, 331936.0, 331770.0, 331633.0, 331494.0,
    331366.0, 331264.0, 331125.0, 330933.0, 330801.0, 330955.0, 330867.0, 330864.0,
    330727.0, 330758.0, 330645.0, 330636.0, 330510.0, 330666.0, 330779.0, 330924.0,
    331005.0, 330353.0, 331175.0, 333214.0, 331304.0, 331423.0, 330873.0, 330742.0,
    330516.0, 330349.0, 330394.0, 330406.0, 330557.0, 330245.0, 330179.0, 330567.0,
    330766.0, 330797.0, 330710.0, 330398.0, 330458.0, 330540.0, 330773.0, 331185.0,
    331387.0, 331473.0, 331158.0, 330963.0, 330803.0, 330912.0, 330921.0, 331150.0,
    331245.0, 331441.0, 331422.0, 331565.0, 331730.0, 330366.0, 331837.0, 331720.0,
    331919.0, 331955.0, 332142.0, 332297.0, 332101.0, 331947.0, 331822.0, 331700.0,
    333116.0, 332882.0, 331160.0, 331923.0, 332874.0, 331694.0, 331325.0, 331242.0,
    331069.0, 330578.0, 330561.0, 330433.0, 330046.0, 330072.0, 329940.0, 329807.0,
    329870.0, 329714.0, 329733.0, 329822.0, 329890.0, 330082.0, 330182.0, 330292.0,
    330311.0, 330381.0, 330190.0};

const std::vector<double> kLogZinc = {
    6.92951677076365, 7.03966034986208, 6.46146817635372, 5.54907608489522, 5.59471137960184, 5.63835466933375,
    5.84643877505772, 6.00635315960173, 5.84932477994686, 5.20948615284142, 5.24174701505964, 5.52545293913178,
    6.99942246750796, 6.22257626807137, 5.78689738136671, 6.93925394604151, 6.40687998606931, 6.56667242980324,
    6.59987049921284, 6.95844839329766, 6.51174532964473, 5.99645208861902, 5.83773044716594, 5.38449506278909,
    5.29831736654804, 5.26785815906333, 5.33271879326537, 5.19295685089021, 5.48063892334199, 5.19295685089021,
    5.33753807970132, 5.28826703069454, 5.52146091786225, 5.25749537202778, 5.36129216570943, 5.77144112313002,
    6.34388043412633, 6.72503364216684, 6.80903930604298, 7.28207365809346, 5.6970934865054, 5.11799381241676,
    5.17048399503815, 5.55295958492162, 6.61472560020376, 6.61472560020376, 6.13988455222626, 5.89989735358249,
    5.64190707093811, 5.92692602597041, 5.40267738187228, 6.69950034016168, 7.34471905414967, 7.51697722460432,
    7.33171496972647, 6.83840520084734, 6.06842558824411, 6.30991827822652, 7.35946763825562, 7.08170858610557,
    6.81014245011514, 6.63463335786169, 6.49072353450251, 6.46614472423762, 6.68586094706836, 6.66440902035041,
    6.96602418710611, 4.77912349311153, 6.65672652417839, 6.55535689181067, 6.51619307604296, 6.67582322163485,
    6.52941883826223, 6.38519439899773, 6.30809844150953, 6.52209279817015, 6.289715570909, 6.32793678372919,
    7.0352685992811, 7.23201033166476, 7.05703698169789, 7.42177579364465, 6.63987583382654, 5.63121178182137,
    5.48479693349065, 5.75890177387728, 6.30078579466324, 6.22455842927536, 6.04025471127741, 5.80513496891649,
    5.99146454710798, 6.31535800152233, 6.3578422665081, 5.04342511691925, 5.41164605185504, 5.19295685089021,
    5.42053499927229, 5.2257466737132, 5.28826703069454, 5.23110861685459, 5.29330482472449, 5.05624580534831,
    5.31320597904179, 4.96284463025991, 4.91265488573605, 4.76217393479776, 4.72738781871234, 4.86753445045558,
    5.25749537202778, 5.48063892334199, 5.39816270151775, 4.9416424226093, 4.85203026391962, 5.11198778835654,
    5.25227342804663, 5.44673737166631, 5.31320597904179, 6.58202513889283, 5.34710753071747, 5.28826703069454,
    4.93447393313069, 5.53338948872752, 6.55535689181067, 6.72383244082121, 5.5683445037611, 4.95582705760126,
    4.77912349311153, 5.02388052084628, 6.0282785202307, 6.16120732169508, 4.83628190695148, 5.34710753071747,
    5.39362754635236, 4.89034912822175, 4.94875989037817, 5.06259503302697, 4.85981240436167, 5.32787616878958,
    6.11146733950268, 5.69035945432406, 5.24174701505964, 5.03695260241363, 5.12989871492307, 5.99893656194668,
    6.15485809401642, 6.41673228251233, 6.39859493453521, 6.6631326959908, 5.55295958492162, 5.36597601502185,
    5.11198778835654, 6.20657592672493, 5.8348107370626, 5.08759633523238, 5.92692602597041};

const std::vector<double> kGridX = {181180.0, 181140.0, 181180.0, 181220.0, 181100.0,
                                    181140.0, 181180.0, 181220.0, 181060.0, 181100.0};
const std::vector<double> kGridY = {333740.0, 333700.0, 333700.0, 333700.0, 333660.0,
                                    333660.0, 333660.0, 333660.0, 333620.0, 333620.0};

void test_kriging_gstat_and_textbook() {
    la::Matrix meuse = la::Matrix::from_columns({kMeuseX, kMeuseY});
    la::Matrix grid = la::Matrix::from_columns({kGridX, kGridY});

    // Spherical: Simple, Ordinary, Universal.
    struct TypeCase {
        ml::KrigingType type;
        std::size_t n_trend;
        std::vector<double> mean;
        std::vector<double> var;
    };
    const std::vector<TypeCase> type_cases = {
        {ml::KrigingType::Simple, 0,
         {6.44776299041304, 6.58525805905539, 6.46511939730234, 6.34350186852687, 6.74196003438001,
          6.61066629024285, 6.4689907527277, 6.32832873415174, 6.89471959046421, 6.76998196509957},
         {0.31600279364251, 0.250074170981711, 0.270716810521627, 0.292778801132625,
          0.177226472813442, 0.201332664654651, 0.226586509954441, 0.250937227119558,
          0.109854511795429, 0.127939554251404}},
        {ml::KrigingType::Ordinary, 1,
         {6.49962983736339, 6.62235938365232, 6.50516999936461, 6.38759490825382, 6.76449232378908,
          6.63551526482915, 6.49755378289543, 6.36148423866546, 6.90461988350917, 6.78022601398029},
         {0.319808517973648, 0.252021487115728, 0.272986025961514, 0.295529212860158,
          0.17794471063918, 0.202206188119577, 0.227740670406728, 0.252492365047404,
          0.109993172604942, 0.128088011332035}},
        {ml::KrigingType::Universal, 3,
         {6.58704517514966, 6.69447033075695, 6.56460202445595, 6.43467468546526, 6.81604504133671,
          6.67802214914195, 6.53282005552194, 6.3887130528505, 6.93435808125789, 6.80041758041804},
         {0.336993286613697, 0.260702340419619, 0.283060639476922, 0.307721683892437,
          0.181111026819994, 0.206039802828522, 0.232793901924519, 0.259296163568615,
          0.110595358766189, 0.128731589515481}},
    };
    for (const auto& tc : type_cases) {
        ml::Kriging kr(meuse, kLogZinc, ml::VariogramModel::Spherical, 0.0506652166361622,
                       0.590610542350093, 897.041171303281, tc.type, 5.885775852175);
        auto [mean, var] = kr.predict_with_variance(grid);
        check_relative(mean, tc.mean, 1e-10);
        check_relative(var, tc.var, 1e-10);
        CHECK_EQ(kr.trend_coefficients().size(), tc.n_trend);
    }

    // Ordinary spherical cross-validation against gstat::krige.cv (first 12 + last 5 + check len).
    {
        ml::Kriging kr(meuse, kLogZinc, ml::VariogramModel::Spherical, 0.0506652166361622,
                       0.590610542350093, 897.041171303281);
        auto [cv_mean, cv_var] = kr.cross_validate();
        CHECK_EQ(cv_mean.size(), 155U);
        const std::vector<double> exp_mean_head = {
            6.76825299034059, 6.76659733510057, 6.29657928073732, 6.03931839759432,
            5.58219018982265, 5.42603171068062, 5.87218853502152, 6.40944418338198,
            5.8118387895176,  5.39253657968479, 5.31190415294458, 5.49420411282832};
        const std::vector<double> exp_var_head = {
            0.181089203692043, 0.175761268199398, 0.182849072148499, 0.229177006419891,
            0.175263792748078, 0.23226355902918,  0.178005732361911, 0.174474203882041,
            0.129684348655206, 0.154846914202885, 0.154266344194348, 0.186307642694296};
        check_relative(cv_mean, exp_mean_head, 1e-10);
        check_relative(cv_var, exp_var_head, 1e-10);
        CHECK_NEAR(cv_mean[154], 6.34641175749199, 1e-10 * 6.34641175749199);
        CHECK_NEAR(cv_var[154], 0.543092966074423, 1e-10 * 0.543092966074423);
    }

    // Exponential and Gaussian variogram models vs gstat.
    {
        ml::Kriging ke(meuse, kLogZinc, ml::VariogramModel::Exponential, 0.05, 0.6, 300.0);
        auto [me, ve] = ke.predict_with_variance(grid);
        check_relative(me,
                       {6.40392063746469, 6.53584197369168, 6.43226387855699, 6.3280310823878,
                        6.70337628956606, 6.58161047244875, 6.44976412498162, 6.32137029355178,
                        6.88515674949656, 6.76651404811228},
                       1e-10);
        check_relative(ve,
                       {0.446389939368997, 0.365908028772113, 0.394450237697573, 0.421932151756963,
                        0.256832622147531, 0.298840704730617, 0.337870516841317, 0.371471560944255,
                        0.137635020198218, 0.175258513274932},
                       1e-10);
        auto [cme, cve] = ke.cross_validate();
        check_relative(cme,
                       {6.71593132453263, 6.69303372091054, 6.28770088039326, 6.03840539679243,
                        5.60171720475164, 5.50671227961602, 5.86414851175896, 6.37882085964424,
                        5.81270502943998, 5.40452380455947},
                       1e-10);
        check_relative(cve,
                       {0.265530385834389, 0.265041890387947, 0.287030987468553, 0.347023087690698,
                        0.275187324245803, 0.345894769096401, 0.283887446971076, 0.277388557290878,
                        0.193142922056237, 0.237262900923827},
                       1e-10);

        ml::Kriging kg(meuse, kLogZinc, ml::VariogramModel::Gaussian, 0.05, 0.6, 500.0);
        auto [mg, vg] = kg.predict_with_variance(grid);
        check_relative(mg,
                       {6.67630873759671, 6.75905366638756, 6.62405474897058, 6.49430950026084,
                        6.84008126450745, 6.69725276427493, 6.55727858980194, 6.42456222258286,
                        6.91683465888433, 6.76862602680996},
                       1e-10);
        check_relative(vg,
                       {0.146132723101272, 0.108678473045008, 0.117154760176864, 0.129427455098109,
                        0.0853443491843787, 0.0885706778717736, 0.0954405111536375,
                        0.1056389012019, 0.0739537560549907, 0.0728578429405868},
                       1e-10);
    }

    // Isaaks & Srivastava (1989) Chapter 12 textbook example.
    {
        la::Matrix locs(7, 2, {61, 139, 63, 140, 64, 129, 68, 128, 71, 140, 73, 141, 75, 128});
        std::vector<double> vals = {477, 696, 227, 646, 606, 791, 783};
        ml::Kriging kr(locs, vals, ml::VariogramModel::Exponential, 0.0, 10.0, 1.0 / 0.3);
        auto pt = kr.predict_with_variance(std::vector<double>{65.0, 137.0});
        CHECK_NEAR(pt.mean, 592.728942789743, 1e-10 * 592.728942789743);
        CHECK_NEAR(pt.variance, 8.95605278865636, 1e-10 * 8.95605278865636);
        const double weights[7] = {0.173, 0.318, 0.129, 0.086, 0.151, 0.057, 0.086};
        for (int i = 0; i < 7; ++i) {
            std::vector<double> unit(7, 0.0);
            unit[static_cast<std::size_t>(i)] = 1.0;
            ml::Kriging single(locs, unit, ml::VariogramModel::Exponential, 0.0, 10.0, 1.0 / 0.3);
            CHECK_NEAR(single.predict_with_variance(std::vector<double>{65.0, 137.0}).mean,
                       weights[i], 0.0005);
        }
    }

    // Exact honoring at observed location + variogram functions + custom distance + Simple far mean.
    {
        ml::Kriging kr(meuse, kLogZinc, ml::VariogramModel::Spherical, 0.05, 0.6, 900.0);
        auto pt = kr.predict_with_variance(std::vector<double>{kMeuseX[3], kMeuseY[3]});
        CHECK_NEAR(pt.mean, kLogZinc[3], 1e-10);
        CHECK_NEAR(pt.variance, 0.0, 1e-10);
        CHECK_NEAR(kr.sill(), 0.65, 1e-15);
        CHECK_EQ(kr.semivariance(0.0), 0.0);
        CHECK_NEAR(kr.semivariance(450.0), 0.05 + 0.6 * (1.5 * 0.5 - 0.5 * 0.125), 1e-15);
        CHECK_NEAR(kr.semivariance(2000.0), 0.65, 1e-15);
        CHECK_NEAR(kr.covariance(0.0), 0.65, 1e-15);
        ml::Kriging kg(meuse, kLogZinc, ml::VariogramModel::Gaussian, 0.05, 0.6, 500.0);
        CHECK_NEAR(kg.covariance(500.0), 0.6 * std::exp(-1.0), 1e-15);

        auto euclid = [](const std::vector<double>& a, const std::vector<double>& b) {
            double dx = a[0] - b[0];
            double dy = a[1] - b[1];
            return std::sqrt(dx * dx + dy * dy);
        };
        ml::Kriging ref(meuse, kLogZinc, ml::VariogramModel::Exponential, 0.05, 0.6, 300.0);
        ml::Kriging custom(meuse, kLogZinc, ml::VariogramModel::Exponential, 0.05, 0.6, 300.0,
                           euclid);
        auto [m1, v1] = ref.predict_with_variance(grid);
        auto [m2, v2] = custom.predict_with_variance(grid);
        check_relative(m2, m1, 1e-12);
        check_relative(v2, v1, 1e-12);

        ml::Kriging simple(meuse, kLogZinc, ml::VariogramModel::Exponential, 0.05, 0.6, 300.0,
                           ml::KrigingType::Simple, 5.9);
        auto far = simple.predict_with_variance(std::vector<double>{0.0, 0.0});
        CHECK_NEAR(far.mean, 5.9, 1e-10);
        CHECK_NEAR(far.variance, 0.65, 1e-10);
        CHECK_EQ(simple.known_mean(), 5.9);
    }

    // Invalid arguments (including Universal + custom distance).
    {
        std::vector<double> v(10, 0.0);
        CHECK_THROWS(ml::Kriging(grid, v, ml::VariogramModel::Spherical, -1.0, 1.0, 1.0));
        CHECK_THROWS(ml::Kriging(grid, v, ml::VariogramModel::Spherical, 0.0, 0.0, 1.0));
        CHECK_THROWS(ml::Kriging(grid, v, ml::VariogramModel::Spherical, 0.0, 1.0, 0.0));
        CHECK_THROWS(ml::Kriging(grid, std::vector<double>(3, 0.0), ml::VariogramModel::Spherical,
                                 0.0, 1.0, 1.0));
        CHECK_THROWS(ml::Kriging(
            grid, v, ml::VariogramModel::Spherical, 0.0, 1.0, 1.0,
            [](const std::vector<double>&, const std::vector<double>&) { return 0.0; },
            ml::KrigingType::Universal));
        CHECK_THROWS(ml::Kriging(grid, v, static_cast<ml::VariogramModel>(7), 0.0, 1.0, 1.0));
        CHECK_THROWS(ml::Kriging(grid, v, ml::VariogramModel::Spherical, 0.0, 1.0, 1.0,
                                 static_cast<ml::KrigingType>(7)));
        ml::Kriging kr(grid, v, ml::VariogramModel::Spherical, 0.0, 1.0, 1000.0);
        CHECK_THROWS(kr.semivariance(-1.0));
        CHECK_THROWS(kr.predict_with_variance(std::vector<double>{1.0, 2.0, 3.0}));
    }
}

// ============================================================================================
// 3. ElasticNetRegression (Test_ElasticNetRegression.cs)
// ============================================================================================

const double kProstate[67][9] = {
    {-0.579818495, 2.769459, 50.0, -1.38629436, 0.0, -1.38629436, 6.0, 0.0, -0.4307829},
    {-0.994252273, 3.319626, 58.0, -1.38629436, 0.0, -1.38629436, 6.0, 0.0, -0.1625189},
    {-0.510825624, 2.691243, 74.0, -1.38629436, 0.0, -1.38629436, 7.0, 20.0, -0.1625189},
    {-1.203972804, 3.282789, 58.0, -1.38629436, 0.0, -1.38629436, 6.0, 0.0, -0.1625189},
    {0.751416089, 3.432373, 62.0, -1.38629436, 0.0, -1.38629436, 6.0, 0.0, 0.3715636},
    {-1.049822124, 3.228826, 50.0, -1.38629436, 0.0, -1.38629436, 6.0, 0.0, 0.7654678},
    {0.693147181, 3.539509, 58.0, 1.53686722, 0.0, -1.38629436, 6.0, 0.0, 0.8544153},
    {0.254642218, 3.604138, 65.0, -1.38629436, 0.0, -1.38629436, 6.0, 0.0, 1.2669476},
    {-1.347073648, 3.598681, 63.0, 1.2669476, 0.0, -1.38629436, 6.0, 0.0, 1.2669476},
    {1.613429934, 3.022861, 63.0, -1.38629436, 0.0, -0.597837, 7.0, 30.0, 1.2669476},
    {1.477048724, 2.998229, 67.0, -1.38629436, 0.0, -1.38629436, 7.0, 5.0, 1.3480731},
    {1.541159072, 3.061052, 66.0, -1.38629436, 0.0, -1.38629436, 6.0, 0.0, 1.446919},
    {-0.415515444, 3.516013, 70.0, 1.24415459, 0.0, -0.597837, 7.0, 30.0, 1.4701758},
    {2.288486169, 3.649359, 66.0, -1.38629436, 0.0, 0.37156356, 6.0, 0.0, 1.4929041},
    {-0.562118918, 3.267666, 41.0, -1.38629436, 0.0, -1.38629436, 6.0, 0.0, 1.5581446},
    {0.182321557, 3.825375, 70.0, 1.65822808, 0.0, -1.38629436, 6.0, 0.0, 1.5993876},
    {1.147402453, 3.419365, 59.0, -1.38629436, 0.0, -1.38629436, 6.0, 0.0, 1.6389967},
    {-0.544727175, 3.37588, 59.0, -0.7985077, 0.0, -1.38629436, 6.0, 0.0, 1.6956156},
    {1.781709133, 3.451574, 63.0, 0.43825493, 0.0, 1.178655, 7.0, 60.0, 1.7137979},
    {0.512823626, 3.719651, 65.0, -1.38629436, 0.0, -0.7985077, 7.0, 70.0, 1.8000583},
    {1.040276712, 3.128951, 67.0, 0.22314355, 0.0, 0.04879016, 7.0, 80.0, 1.8484548},
    {2.409644165, 3.37588, 65.0, -1.38629436, 0.0, 1.61938824, 6.0, 0.0, 1.8946169},
    {0.285178942, 4.090169, 65.0, 1.96290773, 0.0, -0.7985077, 6.0, 0.0, 1.9242487},
    {1.2753628, 3.037354, 71.0, 1.2669476, 0.0, -1.38629436, 6.0, 0.0, 2.008214},
    {-0.010050336, 3.216874, 63.0, -1.38629436, 0.0, -0.7985077, 6.0, 0.0, 2.0476928},
    {1.423108334, 3.657131, 73.0, -0.5798185, 0.0, 1.65822808, 8.0, 15.0, 2.1575593},
    {0.457424847, 2.374906, 64.0, -1.38629436, 0.0, -1.38629436, 7.0, 15.0, 2.1916535},
    {2.660958594, 4.085136, 68.0, 1.37371558, 1.0, 1.83258146, 7.0, 35.0, 2.2137539},
    {0.797507196, 3.013081, 56.0, 0.93609336, 0.0, -0.16251893, 7.0, 5.0, 2.2772673},
    {0.620576488, 3.141995, 60.0, -1.38629436, 0.0, -1.38629436, 9.0, 80.0, 2.2975726},
    {0.58221562, 3.865979, 62.0, 1.71379793, 0.0, -0.43078292, 6.0, 0.0, 2.3272777},
    {1.486139696, 3.409496, 66.0, 1.74919985, 0.0, -0.43078292, 7.0, 20.0, 2.5217206},
    {1.663926098, 3.392829, 61.0, 0.61518564, 0.0, -1.38629436, 7.0, 15.0, 2.5533438},
    {2.727852828, 3.995445, 79.0, 1.87946505, 1.0, 2.65675691, 9.0, 100.0, 2.5687881},
    {1.091923301, 3.993603, 68.0, -1.38629436, 0.0, -1.38629436, 7.0, 50.0, 2.6567569},
    {1.660131027, 4.234831, 64.0, 2.07317193, 0.0, -1.38629436, 6.0, 0.0, 2.677591},
    {1.266947603, 4.280132, 66.0, 2.12226154, 0.0, -1.38629436, 7.0, 15.0, 2.7180005},
    {0.463734016, 3.764682, 49.0, 1.42310833, 0.0, -1.38629436, 6.0, 0.0, 2.7942279},
    {0.542324291, 4.178226, 70.0, 0.43825493, 0.0, -1.38629436, 7.0, 20.0, 2.8063861},
    {1.061256502, 3.851211, 61.0, 1.29472717, 0.0, -1.38629436, 7.0, 40.0, 2.8124102},
    {0.457424847, 4.524502, 73.0, 2.32630162, 0.0, -1.38629436, 6.0, 0.0, 2.8419982},
    {2.77570885, 3.524889, 72.0, -1.38629436, 0.0, 1.55814462, 9.0, 95.0, 2.8535925},
    {2.02287119, 3.878466, 68.0, 1.78339122, 0.0, 1.32175584, 7.0, 70.0, 2.9204698},
    {2.198335072, 4.050915, 72.0, 2.30757263, 0.0, -0.43078292, 7.0, 10.0, 2.9626924},
    {-0.446287103, 4.408547, 69.0, -1.38629436, 0.0, -1.38629436, 6.0, 0.0, 2.9626924},
    {1.193922468, 4.780383, 72.0, 2.32630162, 0.0, -0.7985077, 7.0, 5.0, 2.9729753},
    {1.864080131, 3.593194, 60.0, -1.38629436, 1.0, 1.32175584, 7.0, 60.0, 3.0130809},
    {1.160020917, 3.341093, 77.0, 1.74919985, 0.0, -1.38629436, 7.0, 25.0, 3.0373539},
    {2.999226163, 3.849083, 69.0, -1.38629436, 1.0, 1.9095425, 7.0, 20.0, 3.2752562},
    {3.141130476, 3.263849, 68.0, -0.05129329, 1.0, 2.42036813, 7.0, 50.0, 3.3375474},
    {2.010894999, 4.433789, 72.0, 2.12226154, 0.0, 0.50077529, 7.0, 60.0, 3.3928291},
    {2.537657215, 4.354784, 78.0, 2.32630162, 0.0, -1.38629436, 7.0, 10.0, 3.4355988},
    {2.648300197, 3.582129, 69.0, -1.38629436, 1.0, 2.58399755, 7.0, 70.0, 3.4578927},
    {1.467874348, 3.070376, 66.0, 0.55961579, 0.0, 0.22314355, 7.0, 40.0, 3.5160131},
    {2.513656063, 3.473518, 57.0, 0.43825493, 0.0, 2.32727771, 7.0, 60.0, 3.5307626},
    {2.613006652, 3.888754, 77.0, -0.52763274, 1.0, 0.55961579, 7.0, 30.0, 3.5652984},
    {1.562346305, 3.709907, 60.0, 1.69561561, 0.0, 0.81093022, 7.0, 30.0, 3.5876769},
    {3.302849259, 3.51898, 64.0, -1.38629436, 1.0, 2.32727771, 7.0, 60.0, 3.6309855},
    {2.024193067, 3.731699, 58.0, 1.63899671, 0.0, -1.38629436, 6.0, 0.0, 3.6800909},
    {1.731655545, 3.369018, 62.0, -1.38629436, 1.0, 0.30010459, 7.0, 30.0, 3.7123518},
    {2.807593831, 4.718052, 65.0, -1.38629436, 1.0, 2.46385324, 7.0, 60.0, 3.9843437},
    {1.562346305, 3.69511, 76.0, 0.93609336, 1.0, 0.81093022, 7.0, 75.0, 3.993603},
    {3.246490992, 4.101817, 68.0, -1.38629436, 0.0, -1.38629436, 6.0, 0.0, 4.029806},
    {2.532902848, 3.677566, 61.0, 1.34807315, 1.0, -1.38629436, 7.0, 15.0, 4.1295508},
    {2.830267834, 3.876396, 68.0, -1.38629436, 1.0, 1.32175584, 7.0, 60.0, 4.3851468},
    {3.821003607, 3.896909, 44.0, -1.38629436, 1.0, 2.1690537, 7.0, 40.0, 4.6844434},
    {2.882563575, 3.77391, 68.0, 1.55814462, 1.0, 1.55814462, 7.0, 80.0, 5.477509}};

std::pair<la::Matrix, std::vector<double>> prostate_data(int rows = 67) {
    la::Matrix x(rows, 8);
    std::vector<double> y(static_cast<std::size_t>(rows));
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < 8; ++j) x(i, j) = kProstate[i][j];
        y[static_cast<std::size_t>(i)] = kProstate[i][8];
    }
    return {x, y};
}

struct EnetPathRef {
    int length;
    std::vector<int> index;
    std::vector<double> lambda;
    std::vector<double> intercept;
    std::vector<double> dev_ratio;
    std::vector<std::vector<double>> beta;
};

void check_enet_path(const EnetPathRef& ref, const ml::ElasticNetRegression& model) {
    CHECK_TRUE(model.converged());
    CHECK_EQ(static_cast<int>(model.lambdas().size()), ref.length);
    for (std::size_t i = 0; i < ref.index.size(); ++i) {
        int k = ref.index[i];
        std::size_t uk = static_cast<std::size_t>(k);
        CHECK_NEAR(model.lambdas()[uk], ref.lambda[i], 1e-12 * ref.lambda[i]);
        CHECK_NEAR(model.intercepts()[uk], ref.intercept[i], 1e-10);
        CHECK_NEAR(model.deviance_ratio()[uk], ref.dev_ratio[i], 1e-12);
        for (int j = 0; j < 8; ++j)
            CHECK_NEAR(model.coefficients()(k, j), ref.beta[i][static_cast<std::size_t>(j)], 1e-10);
    }
}

void test_elastic_net_paths_cv_and_kkt() {
    const auto [x67, y67] = prostate_data(67);
    const auto [x6, y6] = prostate_data(6);

    const EnetPathRef lasso_ref = {
        71, {0, 5, 20, 40, 70},
        {0.8788804136615377, 0.5519625140314304, 0.1367253292900999, 0.021270033304764662,
         0.0013051095206044604},
        {2.4523450850746267, 2.104165396504631, 0.08350375886047567, 0.10830844347744373,
         0.3748778818912837},
        {0.0, 0.325508897625748, 0.6311783443608352, 0.688244209213367, 0.6943405900590234},
        {{0, 0, 0, 0, 0, 0, 0, 0},
         {0.26507950345455555, 0, 0, 0, 0, 0, 0, 0},
         {0.45921182689277634, 0.4537395945087833, 0, 0.04847435207248371, 0.3484712522038577, 0, 0,
          0.0014802007020586138},
         {0.5260927735439123, 0.5819233382946918, -0.012348649452988495, 0.12919527302592934,
          0.6263958336473859, -0.1090618637439153, 0, 0.006456423083223253},
         {0.5729160843389326, 0.6131061255619535, -0.0186902506923688, 0.14380187414187204,
          0.7313394617565658, -0.20017174229681728, -0.02169095966746108,
          0.009174733396906257}}};

    const EnetPathRef enet_ref = {
        73, {0, 5, 20, 40, 72},
        {1.7577608273230751, 1.1039250280628607, 0.2734506585801998, 0.042540066609529324,
         0.002167049704684244},
        {2.4523450850746267, 2.2139381520976693, 0.18872119201977133, 0.09527595749386952,
         0.3780607848127904},
        {0.0, 0.2389389191677359, 0.6207200620597595, 0.6856859629143188, 0.6943388701888702},
        {{0, 0, 0, 0, 0, 0, 0, 0},
         {0.18150625521324948, 0, 0, 0, 0, 0, 0, 0},
         {0.3988429618646529, 0.4387830093156181, 0, 0.0501963904843247, 0.38958129500508804, 0, 0,
          0.0022028865495143644},
         {0.5066772146557479, 0.5775100429364357, -0.011271491558187451, 0.12798706794282957,
          0.6145975479112855, -0.08966102183765914, 0, 0.0061396664367523255},
         {0.5722159992326162, 0.613165050011311, -0.018683138367802502, 0.14389732592097407,
          0.7314884143049315, -0.1997349365880941, -0.022145566913670343,
          0.009181433623599982}}};

    const EnetPathRef ridge_ref = {
        100, {0, 5, 20, 40, 99},
        {878.8804136615375, 551.9625140314303, 136.72532929009995, 21.27003330476467,
         0.08788804136615393},
        {2.4523450850746267, 2.4254806780791727, 2.3463364906937523, 1.866834758119574,
         0.0962874263266964},
        {3.558290000919291e-36, 0.007572764573322245, 0.029651815918419522, 0.15624516357718535,
         0.6887091181487267},
        {{7.1983347622415985e-37, 1.2420634937214224e-36, 3.701929469069117e-38,
          2.191685278905147e-37, 1.6176808426573423e-36, 4.2608610852543e-37,
          5.893462252588894e-37, 1.8654983306475876e-38},
         {0.0015386488744116799, 0.002657361502246518, 7.878731810844311e-05,
          0.0004694388643849023, 0.0034550015618936545, 0.0009083684269074611,
          0.0012551836062375439, 3.977363231718058e-05},
         {0.006103459318744506, 0.010569687354012503, 0.000308451253362196,
          0.0018735043843063617, 0.013671798900947288, 0.0035747437896619214,
          0.004925028840621481, 0.0001565678626179993},
         {0.03496347376057942, 0.06153108036719231, 0.0016072601912445585,
          0.011139693153907669, 0.0770261160159352, 0.019367360348337765,
          0.026168306348647256, 0.0008513529385926972},
         {0.4926250857060191, 0.6010623389074907, -0.014812936941261092, 0.13800304447157458,
          0.6795138756746436, -0.11662835164775089, 0.01718534180197835, 0.007077366901408506}}};

    const EnetPathRef no_int_ref = {
        96, {0, 5, 20, 40, 95},
        {47.74725687824325, 29.986668874349267, 7.4279268463603145, 1.155544859374345,
         0.006927309437319357},
        {0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.47857107440931446, 0.8033197279601689, 0.8773199081549159, 0.9409390415007152},
        {{0, 0, 0, 0, 0, 0, 0, 0},
         {0, 0, 0, 0, 0, 0, 0.12875398511887268, 0},
         {0, 0, 0, 0, 0, 0, 0.3051543511541329, 0},
         {0.16779868109035675, 0.39401421436858336, 0, 0, 0, 0, 0.11378128586614462, 0},
         {0.561539883597342, 0.638822108265089, -0.01677229611060496, 0.13585357811644333,
          0.720589120726436, -0.18931040596336768, 0.0076097271964184416, 0.008379709707413847}}};

    const EnetPathRef unstd_ref = {
        100, {0, 5, 20, 40, 99},
        {31.24041050055692, 19.61988827060365, 4.85999613423114, 0.75605800456177,
         0.003124041050055694},
        {2.4523450850746267, 2.2736160972439374, 2.043655873811416, 1.610456041160488,
         0.4239985438439229},
        {0.0, 0.12066688025903027, 0.19576171048397553, 0.4384089527790173, 0.6942901408628959},
        {{0, 0, 0, 0, 0, 0, 0, 0},
         {0, 0, 0, 0, 0, 0, 0, 0.006803887604918279},
         {0, 0, 0, 0, 0, 0, 0, 0.015558055201497226},
         {0.26102584782206434, 0, 0.002600845153982912, 0.024042601271067495, 0, 0, 0,
          0.012521431187877142},
         {0.574974622548431, 0.6051219222246023, -0.01880666972033938, 0.14453628703018903,
          0.7105242025376273, -0.19796250864884846, -0.02372434093019099, 0.009305422315015457}}};

    const EnetPathRef pf_ref = {
        64, {0, 5, 20, 40, 63},
        {0.63558153679926, 0.39916372861482563, 0.09887590343212764, 0.015381888417893407,
         0.0018101590141198435},
        {1.5163048466380729, 0.7502779921222338, 0.03233634076577774, 0.2246112373688196,
         0.3770720435184507},
        {0.537516469055288, 0.5808898498273788, 0.6537464343736771, 0.6928482333674945,
         0.6943414745118756},
        {{0.7126351414619183, 0, 0, 0, 0, 0, 0, 0},
         {0.6865142469764183, 0.2205226376673482, 0, 0.009764811857028884, 0, 0, 0, 0},
         {0.5678980216290128, 0.46668527062718806, -0.0019427888816787812, 0.10162035852727176,
          0.41879192633531376, 0, 0, 0.00025116009810118397},
         {0.5704218199823673, 0.5934300242159414, -0.016415305946412523, 0.137741836059185,
          0.6828814239730283, -0.16403163779672758, 0, 0.0072945491246099985},
         {0.5753620563334653, 0.6124035878403055, -0.01876817025535987, 0.1439398793904828,
          0.7314438492968501, -0.20103516366645421, -0.021174185441507322,
          0.009117204441286178}}};

    const EnetPathRef wide_ref = {
        100, {0, 5, 20, 40, 99},
        {0.4243490587324181, 0.3362893719780235, 0.1673720128769071, 0.0660149707369375,
         0.004243490587324204},
        {0.03644863333333333, -0.30577831168685315, -1.135085999631781, -1.6199701971385805,
         -10.90677263042266},
        {0.0, 0.07480776182199851, 0.20701414610422836, 0.2761578770465214, 0.9612739653303086},
        {{0, 0, 0, 0, 0, 0, 0, 0},
         {0, 0.10966284002689973, 0, 0, 0, 0, 0, 0},
         {0, 0.37540531775850644, 0, 0, 0, 0, 0, 0},
         {0.034898857875939854, 0.5640686844947072, -0.0014150440423385399, 0, 0, 0, 0, 0},
         {0.31319830347695216, 2.5416738916027013, -0.11428668321713026, 0, 0, 0,
          1.5637016704285371, 0.07818508351226508}}};

    // Lasso, ElasticNet, Ridge, NoIntercept, Unstandardized, PenaltyFactor, Wide.
    {
        ml::ElasticNetRegression m(x67, y67);
        m.set_alpha(1.0);
        m.set_tolerance(1e-24);
        m.fit();
        check_enet_path(lasso_ref, m);
    }
    {
        ml::ElasticNetRegression m(x67, y67);
        m.set_alpha(0.5);
        m.set_tolerance(1e-24);
        m.fit();
        check_enet_path(enet_ref, m);
        CHECK_TRUE(m.selected_variables(0).empty());
        CHECK_EQ(m.nonzero_count()[0], 0);
        CHECK_EQ(m.nonzero_count().back(), 8);

        // Fixed-fold CV against cv.glmnet / exact full-data-penalty refits.
        std::vector<int> folds(67);
        for (int i = 0; i < 67; ++i) folds[static_cast<std::size_t>(i)] = (i % 5) + 1;
        m.cross_validate(folds);
        const int cv_idx[7] = {0, 10, 18, 19, 30, 53, 72};
        const double cvm[7] = {1.4260937282259702, 0.8587647501540535, 0.6720557502443547,
                               0.6624791056675896, 0.6249481056397496, 0.5871630491465841,
                               0.5890883168425736};
        const double cvsd[7] = {0.1465603344183819, 0.11276947128987146, 0.09651278595667637,
                                0.09719558296470607, 0.10640737182477636, 0.08810300401926514,
                                0.08098154666946848};
        for (int i = 0; i < 7; ++i) {
            std::size_t idx = static_cast<std::size_t>(cv_idx[i]);
            CHECK_NEAR(m.cross_validation_error()[idx], cvm[i], 1e-11 * cvm[i]);
            CHECK_NEAR(m.cross_validation_standard_error()[idx], cvsd[i], 1e-9 * cvsd[i]);
        }
        CHECK_EQ(m.lambda_min_index(), 53);
        CHECK_EQ(m.lambda_one_standard_error_index(), 18);
        CHECK_EQ(m.lambda_min(), m.lambdas()[53]);
        CHECK_TRUE(m.lambda_one_standard_error() > m.lambda_min());

        // Refit clears CV state.
        m.set_alpha(0.1);
        m.set_number_of_lambdas(10);
        m.fit();
        CHECK_TRUE(!m.is_cross_validated());
        CHECK_EQ(m.lambda_min_index(), -1);
        CHECK_EQ(m.lambda_one_standard_error_index(), -1);
        CHECK_TRUE(m.cross_validation_error().empty());
        CHECK_THROWS(m.lambda_min());
        CHECK_THROWS(m.lambda_one_standard_error());
    }
    {
        ml::ElasticNetRegression m(x67, y67);
        m.set_alpha(0.0);
        m.set_tolerance(1e-24);
        m.fit();
        check_enet_path(ridge_ref, m);
    }
    {
        ml::ElasticNetRegression m(x67, y67);
        m.set_alpha(0.5);
        m.set_tolerance(1e-24);
        m.set_has_intercept(false);
        m.fit();
        check_enet_path(no_int_ref, m);
    }
    {
        ml::ElasticNetRegression m(x67, y67);
        m.set_alpha(0.5);
        m.set_tolerance(1e-24);
        m.set_standardize(false);
        m.fit();
        check_enet_path(unstd_ref, m);
    }
    {
        ml::ElasticNetRegression m(x67, y67);
        m.set_alpha(0.5);
        m.set_tolerance(1e-24);
        m.set_penalty_factors({0, 1, 1, 1, 1, 1, 1, 2});
        m.fit();
        check_enet_path(pf_ref, m);
        for (std::size_t k = 0; k < m.lambdas().size(); ++k)
            CHECK_TRUE(m.coefficients()(static_cast<int>(k), 0) != 0.0);
    }
    {
        ml::ElasticNetRegression m(x6, y6);
        m.set_alpha(0.5);
        m.set_tolerance(1e-24);
        m.fit();
        check_enet_path(wide_ref, m);
    }

    // Seeded CV determinism, balance, and Predict/Selection/UserLambdas.
    {
        ml::ElasticNetRegression a(x67, y67);
        a.set_tolerance(1e-24);
        a.cross_validate(10, 42);
        ml::ElasticNetRegression b(x67, y67);
        b.set_tolerance(1e-24);
        b.cross_validate(10, 42);
        CHECK_EQ(a.fold_ids(), b.fold_ids());
        CHECK_EQ(a.cross_validation_error(), b.cross_validation_error());

        ml::ElasticNetRegression c(x67, y67);
        c.set_tolerance(1e-24);
        c.cross_validate(a.fold_ids());
        CHECK_EQ(a.cross_validation_error(), c.cross_validation_error());

        ml::ElasticNetRegression d(x67, y67);
        d.set_tolerance(1e-24);
        d.cross_validate(10, 43);
        CHECK_TRUE(a.fold_ids() != d.fold_ids());

        // Predict & selected_variables.
        std::vector<double> beta = a.get_coefficients(30);
        std::vector<double> row = x67.row(3);
        double expected = a.intercepts()[30];
        for (int j = 0; j < 8; ++j)
            expected += beta[static_cast<std::size_t>(j)] * row[static_cast<std::size_t>(j)];
        CHECK_NEAR(a.predict(row, 30), expected, 1e-12);
        CHECK_NEAR(a.predict(x67, 30)[3], expected, 1e-12);
        CHECK_EQ(static_cast<int>(a.selected_variables(30).size()), a.nonzero_count()[30]);

        // UserLambdas sorted descending + two-observation fit.
        ml::ElasticNetRegression ul(x67, y67);
        ul.set_alpha(0.5);
        ul.set_tolerance(1e-24);
        ul.set_user_lambdas({enet_ref.lambda[2], enet_ref.lambda[1]});
        ul.fit();
        CHECK_EQ(ul.lambdas()[0], enet_ref.lambda[1]);
        for (int j = 0; j < 8; ++j)
            CHECK_NEAR(ul.coefficients()(1, j), enet_ref.beta[2][static_cast<std::size_t>(j)],
                       1e-10);

        ml::ElasticNetRegression two(la::Matrix(2, 2, {1.0, 2.0, 3.0, 1.0}),
                                     std::vector<double>{1.0, 5.0});
        two.fit();
        CHECK_TRUE(two.lambdas().size() >= 2U);
    }

    // Constant predictor excluded; duplicated predictors share coefficient equally for alpha < 1.
    {
        la::Matrix xc(67, 9);
        la::Matrix xd(67, 9);
        for (int i = 0; i < 67; ++i) {
            for (int j = 0; j < 8; ++j) {
                xc(i, j) = x67(i, j);
                xd(i, j) = x67(i, j);
            }
            xc(i, 8) = 3.5;
            xd(i, 8) = x67(i, 0);
        }
        ml::ElasticNetRegression ref(x67, y67);
        ref.set_alpha(0.5);
        ref.set_tolerance(1e-24);
        ref.fit();
        ml::ElasticNetRegression constant(xc, y67);
        constant.set_alpha(0.5);
        constant.set_tolerance(1e-24);
        constant.fit();
        CHECK_EQ(constant.lambdas().size(), ref.lambdas().size());
        for (int k = 0; k < static_cast<int>(ref.lambdas().size()); ++k) {
            CHECK_EQ(constant.coefficients()(k, 8), 0.0);
            for (int j = 0; j < 8; ++j)
                CHECK_NEAR(constant.coefficients()(k, j), ref.coefficients()(k, j), 1e-12);
        }
        ml::ElasticNetRegression dup(xd, y67);
        dup.set_alpha(0.5);
        dup.set_tolerance(1e-24);
        dup.fit();
        const int last = static_cast<int>(dup.lambdas().size()) - 1;
        CHECK_NEAR(dup.coefficients()(last, 0), dup.coefficients()(last, 8), 1e-8);
    }

    // scikit-learn ElasticNet mapping (index 5, 20, 40, 60).
    {
        const int sk_idx[4] = {5, 20, 40, 60};
        const double sk_enet_int[4] = {2.2139381520976693, 0.1887211920193046,
                                       0.09527595749381579, 0.2746448972004485};
        const double sk_enet[4][8] = {
            {0.18150625521324945, 0, 0, 0, 0, 0, 0, 0},
            {0.3988429618649024, 0.43878300931569747, 0, 0.05019639048425943, 0.38958129500475286,
             0, 0, 0.002202886549511678},
            {0.5066772146555052, 0.5775100429366398, -0.011271491558199974, 0.12798706794284387,
             0.6145975479114462, -0.08966102183793856, 0, 0.0061396664367523255},
            {0.5634490745657946, 0.6113682908193611, -0.01803321449485364, 0.14195035524914457,
             0.7198214723158664, -0.1863949733404902, -0.007284898730310728,
             0.008608224274838884}};
        ml::ElasticNetRegression e(x67, y67);
        e.set_alpha(0.5);
        e.set_tolerance(1e-24);
        e.fit();
        for (int i = 0; i < 4; ++i) {
            CHECK_NEAR(e.intercepts()[static_cast<std::size_t>(sk_idx[i])], sk_enet_int[i], 1e-9);
            for (int j = 0; j < 8; ++j) CHECK_NEAR(e.coefficients()(sk_idx[i], j), sk_enet[i][j], 1e-9);
        }
    }

    // Large KKT test (n = 6000, p = 40 exercises lazy prefetch path > FullGramBudget? Wait:
    // 6000 * 41 * 41 = 10M < 33M; use p = 80 so 6000 * 81 * 81 = 39.3M > 2^25 = 33.5M to exercise
    // lazy prefetch + KKT!).
    {
        const int n = 6000;
        const int p = 80;
        corehydro::numerics::sampling::MersenneTwister rng(11U);
        la::Matrix xl(n, p);
        std::vector<double> yl(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            double prev = 0.0;
            for (int j = 0; j < p; ++j) {
                prev = 0.5 * prev + rng.next_double() - 0.5;
                xl(i, j) = 100.0 + 10.0 * j + prev;
            }
            yl[static_cast<std::size_t>(i)] =
                2.0 + 3.0 * xl(i, 2) - 2.0 * xl(i, 7) + xl(i, 30) + (rng.next_double() - 0.5);
        }
        ml::ElasticNetRegression model(xl, yl);
        model.set_alpha(0.7);
        model.set_tolerance(1e-20);
        model.fit();

        double ym = 0.0;
        for (double v : yl) ym += v;
        ym /= n;
        double yv = 0.0;
        for (double v : yl) yv += (v - ym) * (v - ym);
        const double y_sd = std::sqrt(yv / n);

        std::vector<double> xmean(static_cast<std::size_t>(p), 0.0);
        std::vector<double> xsd(static_cast<std::size_t>(p), 0.0);
        for (int j = 0; j < p; ++j) {
            double s = 0.0;
            for (int i = 0; i < n; ++i) s += xl(i, j);
            xmean[static_cast<std::size_t>(j)] = s / n;
            double ss = 0.0;
            for (int i = 0; i < n; ++i) {
                double d = xl(i, j) - xmean[static_cast<std::size_t>(j)];
                ss += d * d;
            }
            xsd[static_cast<std::size_t>(j)] = std::sqrt(ss / n);
        }
        const int last_k = static_cast<int>(model.lambdas().size()) - 1;
        for (int k : {5, 20, last_k}) {
            const double lam = model.lambdas()[static_cast<std::size_t>(k)];
            std::vector<double> r(static_cast<std::size_t>(n), 0.0);
            for (int i = 0; i < n; ++i) {
                double f = model.intercepts()[static_cast<std::size_t>(k)];
                for (int j = 0; j < p; ++j) f += model.coefficients()(k, j) * xl(i, j);
                r[static_cast<std::size_t>(i)] = yl[static_cast<std::size_t>(i)] - f;
            }
            for (int j = 0; j < p; ++j) {
                double g = 0.0;
                for (int i = 0; i < n; ++i)
                    g += (xl(i, j) - xmean[static_cast<std::size_t>(j)]) *
                         r[static_cast<std::size_t>(i)];
                g = g / n / xsd[static_cast<std::size_t>(j)];
                double b = model.coefficients()(k, j) * xsd[static_cast<std::size_t>(j)];
                double ridge = lam * (1.0 - 0.7) * b / y_sd;
                if (b == 0.0) {
                    CHECK_TRUE(std::fabs(g) <= lam * 0.7 * (1.0 + 1e-6));
                } else {
                    double sgn = b > 0.0 ? 1.0 : -1.0;
                    CHECK_NEAR(g - ridge, lam * 0.7 * sgn, 1e-6 * lam);
                }
            }
        }
    }

    // Invalid inputs.
    CHECK_THROWS(ml::ElasticNetRegression(x67, std::vector<double>(3, 0.0)));
    CHECK_THROWS(ml::ElasticNetRegression(la::Matrix(1, 2), std::vector<double>{1.0}));
    {
        ml::ElasticNetRegression m(x67, y67);
        m.set_alpha(1.5);
        CHECK_THROWS(m.fit());
    }
    {
        ml::ElasticNetRegression m(x67, y67);
        m.set_user_lambdas({1.0, -0.1});
        CHECK_THROWS(m.fit());
    }
    {
        ml::ElasticNetRegression m(x67, y67);
        m.set_penalty_factors(std::vector<double>(8, 0.0));
        CHECK_THROWS(m.fit());
    }
    {
        ml::ElasticNetRegression m(x67, std::vector<double>(67, 0.0));
        CHECK_THROWS(m.fit());
    }
    {
        ml::ElasticNetRegression m(x67, y67);
        CHECK_THROWS(m.get_coefficients(0));
        CHECK_THROWS(m.cross_validate(2));
        CHECK_THROWS(m.cross_validate(std::vector<int>(67, 1)));
        m.fit();
        CHECK_THROWS(m.get_coefficients(static_cast<int>(m.lambdas().size())));
        CHECK_THROWS(m.predict(std::vector<double>(3, 0.0), 0));
    }
}

// ============================================================================================
// 4. PrincipalComponentAnalysis (Test_PrincipalComponentAnalysis.cs)
// ============================================================================================

const la::Matrix kPcaRandom(12, 5, {
    9.856472, -3.556187, -0.511397, 100.0153,  1.273453,
    10.516672, -3.589001, -1.438859, 96.647269, 0.539903,
    10.250874, -3.890193, 0.296664,  100.906363, 2.338844,
    11.01613,  -2.409042, 0.698083,  100.056154, 1.321892,
    8.211899,  -2.241005, 1.057362,  101.886453, -0.695052,
    9.833927,  -2.769723, 2.0902,    101.611106, -0.168632,
    10.055899, -3.759707, 0.36293,   99.398208, -1.267637,
    11.532333, -2.546075, -0.189213, 99.798787, -1.771561,
    10.653422, -1.50469,  0.10628,   97.870965, -0.476719,
    9.60993,   -0.967764, 0.587255,  99.42198,  -2.564076,
    10.19952,  -3.816253, 0.087357,  98.326553, -2.47719,
    10.983395, -2.964388, -0.891661, 99.918914, 1.924783});

void test_pca_oracles_and_edge_cases() {
    // RandomMatrix Covariance.
    {
        ml::PrincipalComponentAnalysis pca(kPcaRandom);
        pca.train();
        const std::vector<double> exp_var = {3.1989097400374074, 2.8956205277279707,
                                             0.7338685385474832, 0.4598789294048513,
                                             0.22962892200276216};
        const std::vector<double> exp_ratio = {0.42550538144182776, 0.38516313909728156,
                                               0.09761607478776566, 0.061171141162358146,
                                               0.03054426351076678};
        const std::vector<double> exp_sv = {5.93194800553844, 5.643742180947645,
                                            2.8412240186268867, 2.2491483329147868,
                                            1.5893137330402654};
        const double exp_comp[5][5] = {
            {-0.024176655957927187, -0.1760139789775978, 0.058904452794069966, 0.5188535958532747,
             0.8341197635965258},
            {-0.3111940815912286, 0.23022467334988672, 0.4736492717555799, 0.6744566409394173,
             -0.4134240561719369},
            {0.2922713364047033, 0.9201041438563686, 0.05990831475156172, -0.07216469575996187,
             0.24328806153210197},
            {0.9039367469324201, -0.22402815352497607, 0.1519903301015907, 0.26591980924391545,
             -0.19721901171213788},
            {-0.007039627172381558, -0.13869185221901278, 0.8634214302330451, -0.4471891068668785,
             0.18772413348117872}};
        const double exp_scores[3][5] = {
            {1.484573035245769, -0.735185977452506, -0.48933143754066827, -0.4678057764946957,
             -0.3916099617617166},
            {-0.9396278597903108, -3.3558062618662157, -0.3175399091506522, -0.7555968868829808,
             0.17594468096583324},
            {2.9324207606139447, -0.3915553744667405, -0.43807614900062064, 0.11318883282473433,
             0.1511606254915739}};
        for (int i = 0; i < 5; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            CHECK_NEAR(pca.explained_variance()[ui], exp_var[ui], 1e-12 * exp_var[0]);
            CHECK_NEAR(pca.explained_variance_ratio()[ui], exp_ratio[ui], 1e-12);
            CHECK_NEAR(pca.singular_values()[ui], exp_sv[ui], 1e-12 * exp_sv[0]);
            for (int j = 0; j < 5; ++j) CHECK_NEAR(pca.components()(i, j), exp_comp[i][j], 1e-10);
            for (int r = 0; r < 3; ++r) CHECK_NEAR(pca.scores()(r, i), exp_scores[r][i], 1e-10);
        }
    }

    // RandomMatrix Correlation + InverseTransform round-trip + loadings unit norm.
    {
        ml::PrincipalComponentAnalysis pca(kPcaRandom, ml::PrincipalComponentBasis::Correlation);
        pca.train();
        const std::vector<double> exp_var = {2.1833922611567878, 1.3709442176395552,
                                             0.7618103450353775, 0.5032087094022318,
                                             0.1806444667660483};
        const double exp_comp[5][5] = {
            {-0.4843788625523468, 0.3018583951362279, 0.6083818377007096, 0.5109017517289762,
             -0.2076284335885788},
            {-0.07628427069363895, -0.5282695764753307, 0.04574915933063317, 0.4703217447899651,
             0.7012962536714261},
            {0.6223987362974275, 0.6291452296662138, 0.1392984847871584, 0.2113164289801483,
             0.39081631493924646},
            {0.6033057357273883, -0.4810795699714145, 0.4465214537586258, 0.15093052297440013,
             -0.42711029624970526},
            {0.09055291188600464, 0.05051228762114743, -0.6395256659788825, 0.6710754059982666,
             -0.3604350162883351}};
        CHECK_NEAR(pca.total_variance(), 5.0, 1e-12);
        for (int i = 0; i < 5; ++i) {
            CHECK_NEAR(pca.explained_variance()[static_cast<std::size_t>(i)],
                       exp_var[static_cast<std::size_t>(i)], 1e-12 * exp_var[0]);
            for (int j = 0; j < 5; ++j) CHECK_NEAR(pca.components()(i, j), exp_comp[i][j], 1e-10);
            // Sign convention: largest-|entry| is positive.
            int imax = 0;
            for (int j = 1; j < 5; ++j)
                if (std::fabs(pca.components()(i, j)) > std::fabs(pca.components()(i, imax)))
                    imax = j;
            CHECK_TRUE(pca.components()(i, imax) > 0.0);
        }
        // Loadings row sum of squares == 1 on correlation basis.
        for (int j = 0; j < 5; ++j) {
            double s = 0.0;
            for (int i = 0; i < 5; ++i) s += pca.loadings()(j, i) * pca.loadings()(j, i);
            CHECK_NEAR(s, 1.0, 1e-12);
        }
        la::Matrix back = pca.inverse_transform(pca.scores());
        for (int r = 0; r < 12; ++r)
            for (int c = 0; c < 5; ++c) CHECK_NEAR(back(r, c), kPcaRandom(r, c), 1e-10);
    }

    // Wide (p > n: 4 x 5) and rank-2 projection idempotence.
    {
        la::Matrix wide(4, 5);
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 5; ++c) wide(r, c) = kPcaRandom(r, c);
        ml::PrincipalComponentAnalysis pca(wide);
        pca.train();
        CHECK_EQ(pca.number_of_components(), 4);
        CHECK_NEAR(pca.explained_variance()[0], 4.670903055285173, 1e-12 * 4.670903055285173);
        CHECK_NEAR(pca.explained_variance()[1], 0.8192900081956136, 1e-12 * 4.670903055285173);
        CHECK_NEAR(pca.explained_variance()[2], 0.16338680232672542, 1e-12 * 4.670903055285173);
        CHECK_NEAR(pca.explained_variance()[3], 0.0, 1e-12);

        ml::PrincipalComponentAnalysis two(kPcaRandom, ml::PrincipalComponentBasis::Covariance, 2);
        two.train();
        CHECK_EQ(two.components().number_of_rows(), 2);
        std::vector<double> t = two.transform(kPcaRandom.row(0));
        std::vector<double> again = two.transform(two.inverse_transform(t));
        CHECK_NEAR(again[0], t[0], 1e-10);
        CHECK_NEAR(again[1], t[1], 1e-10);
        CHECK_NEAR(two.cumulative_explained_variance_ratio()[1],
                   0.42550538144182776 + 0.38516313909728156, 1e-12);
    }

    // Constant column on covariance + large trace identity (n = 20000, p = 7) + invalid inputs.
    {
        la::Matrix x(4, 3, {1, 5, 2, 2, 5, 2, 3, 5, 7, 3, 5, 7});
        ml::PrincipalComponentAnalysis pca(x);
        pca.train();
        CHECK_NEAR(pca.explained_variance()[2], 0.0, 1e-14);
        CHECK_NEAR(pca.components()(0, 1), 0.0, 1e-14);

        // Large matrix exercises multi-block CrossProductKernel::row_major_gram & trace identity.
        const int n_big = 20000;
        const int p_big = 7;
        corehydro::numerics::sampling::MersenneTwister rng(7U);
        la::Matrix big(n_big, p_big);
        for (int r = 0; r < n_big; ++r) {
            double f = rng.next_double();
            for (int c = 0; c < p_big; ++c) big(r, c) = 1000.0 + c * f + rng.next_double();
        }
        ml::PrincipalComponentAnalysis a(big);
        a.train();
        ml::PrincipalComponentAnalysis b(big);
        b.train();
        for (int i = 0; i < p_big; ++i)
            CHECK_EQ(a.explained_variance()[static_cast<std::size_t>(i)],
                     b.explained_variance()[static_cast<std::size_t>(i)]);
        std::vector<double> col_mean(static_cast<std::size_t>(p_big), 0.0);
        for (int r = 0; r < n_big; ++r)
            for (int c = 0; c < p_big; ++c) col_mean[static_cast<std::size_t>(c)] += big(r, c) / n_big;
        double trace = 0.0;
        for (int c = 0; c < p_big; ++c) {
            double s = 0.0;
            for (int r = 0; r < n_big; ++r) {
                double diff = big(r, c) - col_mean[static_cast<std::size_t>(c)];
                s += diff * diff;
            }
            trace += s / (n_big - 1);
        }
        CHECK_NEAR(a.total_variance(), trace, 1e-12 * trace);
        double ev_sum = 0.0;
        for (double ev : a.explained_variance()) ev_sum += ev;
        CHECK_NEAR(ev_sum, trace, 1e-12 * trace);

        // Iris PCA (Test_PrincipalComponentAnalysis.cs exact 150x4 Iris literal).
        const la::Matrix iris_pca(150, 4, {
            5.1, 3.5, 1.4, 0.2, 4.9, 3.0, 1.4, 0.2, 4.7, 3.2, 1.3, 0.2, 4.6, 3.1, 1.5, 0.2,
            5.0, 3.6, 1.4, 0.2, 5.4, 3.9, 1.7, 0.4, 4.6, 3.4, 1.4, 0.3, 5.0, 3.4, 1.5, 0.2,
            4.4, 2.9, 1.4, 0.2, 4.9, 3.1, 1.5, 0.1, 5.4, 3.7, 1.5, 0.2, 4.8, 3.4, 1.6, 0.2,
            4.8, 3.0, 1.4, 0.1, 4.3, 3.0, 1.1, 0.1, 5.8, 4.0, 1.2, 0.2, 5.7, 4.4, 1.5, 0.4,
            5.4, 3.9, 1.3, 0.4, 5.1, 3.5, 1.4, 0.3, 5.7, 3.8, 1.7, 0.3, 5.1, 3.8, 1.5, 0.3,
            5.4, 3.4, 1.7, 0.2, 5.1, 3.7, 1.5, 0.4, 4.6, 3.6, 1.0, 0.2, 5.1, 3.3, 1.7, 0.5,
            4.8, 3.4, 1.9, 0.2, 5.0, 3.0, 1.6, 0.2, 5.0, 3.4, 1.6, 0.4, 5.2, 3.5, 1.5, 0.2,
            5.2, 3.4, 1.4, 0.2, 4.7, 3.2, 1.6, 0.2, 4.8, 3.1, 1.6, 0.2, 5.4, 3.4, 1.5, 0.4,
            5.2, 4.1, 1.5, 0.1, 5.5, 4.2, 1.4, 0.2, 4.9, 3.1, 1.5, 0.2, 5.0, 3.2, 1.2, 0.2,
            5.5, 3.5, 1.3, 0.2, 4.9, 3.6, 1.4, 0.1, 4.4, 3.0, 1.3, 0.2, 5.1, 3.4, 1.5, 0.2,
            5.0, 3.5, 1.3, 0.3, 4.5, 2.3, 1.3, 0.3, 4.4, 3.2, 1.3, 0.2, 5.0, 3.5, 1.6, 0.6,
            5.1, 3.8, 1.9, 0.4, 4.8, 3.0, 1.4, 0.3, 5.1, 3.8, 1.6, 0.2, 5.3, 3.7, 1.5, 0.2,
            5.0, 3.3, 1.4, 0.2, 5.0, 3.0, 1.6, 0.2, 7.0, 3.2, 4.7, 1.4, 6.4, 3.2, 4.5, 1.5,
            6.9, 3.1, 4.9, 1.5, 5.5, 2.3, 4.0, 1.3, 6.5, 2.8, 4.6, 1.5, 5.7, 2.8, 4.5, 1.3,
            6.3, 3.3, 4.7, 1.6, 4.9, 2.4, 3.3, 1.0, 6.6, 2.9, 4.6, 1.3, 5.2, 2.7, 3.9, 1.4,
            5.0, 2.0, 3.5, 1.0, 5.9, 3.0, 4.2, 1.5, 6.0, 2.2, 4.0, 1.0, 6.1, 2.9, 4.7, 1.4,
            5.6, 2.9, 3.6, 1.3, 6.7, 3.1, 4.4, 1.4, 5.6, 3.0, 4.5, 1.5, 5.8, 2.7, 4.1, 1.0,
            6.2, 2.2, 4.5, 1.5, 5.6, 2.5, 3.9, 1.1, 5.9, 3.2, 4.8, 1.8, 6.1, 2.8, 4.0, 1.3,
            6.3, 2.5, 4.9, 1.5, 6.1, 2.8, 4.7, 1.2, 6.4, 2.9, 4.3, 1.3, 6.6, 3.0, 4.4, 1.4,
            6.8, 2.8, 4.8, 1.4, 6.7, 3.0, 5.0, 1.7, 6.0, 2.9, 4.5, 1.5, 5.7, 2.6, 3.5, 1.0,
            5.5, 2.4, 3.8, 1.1, 5.5, 2.4, 3.7, 1.0, 5.8, 2.7, 3.9, 1.2, 6.0, 2.7, 5.1, 1.6,
            5.4, 3.0, 4.5, 1.5, 6.0, 3.4, 4.5, 1.6, 6.7, 3.1, 4.7, 1.5, 6.3, 2.3, 4.4, 1.3,
            5.6, 3.0, 4.1, 1.3, 5.5, 2.5, 4.0, 1.3, 5.5, 2.6, 4.4, 1.2, 6.1, 3.0, 4.6, 1.4,
            5.8, 2.6, 4.0, 1.2, 5.0, 2.3, 3.3, 1.0, 5.6, 2.7, 4.2, 1.3, 5.7, 3.0, 4.2, 1.2,
            5.7, 2.9, 4.2, 1.3, 6.2, 2.9, 4.3, 1.3, 5.1, 2.5, 3.0, 1.1, 5.7, 2.8, 4.1, 1.3,
            6.3, 3.3, 6.0, 2.5, 5.8, 2.7, 5.1, 1.9, 7.1, 3.0, 5.9, 2.1, 6.3, 2.9, 5.6, 1.8,
            6.5, 3.0, 5.8, 2.2, 7.6, 3.0, 6.6, 2.1, 4.9, 2.5, 4.5, 1.7, 7.3, 2.9, 6.3, 1.8,
            6.7, 2.5, 5.8, 1.8, 7.2, 3.6, 6.1, 2.5, 6.5, 3.2, 5.1, 2.0, 6.4, 2.7, 5.3, 1.9,
            6.8, 3.0, 5.5, 2.1, 5.7, 2.5, 5.0, 2.0, 5.8, 2.8, 5.1, 2.4, 6.4, 3.2, 5.3, 2.3,
            6.5, 3.0, 5.5, 1.8, 7.7, 3.8, 6.7, 2.2, 7.7, 2.6, 6.9, 2.3, 6.0, 2.2, 5.0, 1.5,
            6.9, 3.2, 5.7, 2.3, 5.6, 2.8, 4.9, 2.0, 7.7, 2.8, 6.7, 2.0, 6.3, 2.7, 4.9, 1.8,
            6.7, 3.3, 5.7, 2.1, 7.2, 3.2, 6.0, 1.8, 6.2, 2.8, 4.8, 1.8, 6.1, 3.0, 4.9, 1.8,
            6.4, 2.8, 5.6, 2.1, 7.2, 3.0, 5.8, 1.6, 7.4, 2.8, 6.1, 1.9, 7.9, 3.8, 6.4, 2.0,
            6.4, 2.8, 5.6, 2.2, 6.3, 2.8, 5.1, 1.5, 6.1, 2.6, 5.6, 1.4, 7.7, 3.0, 6.1, 2.3,
            6.3, 3.4, 5.6, 2.4, 6.4, 3.1, 5.5, 1.8, 6.0, 3.0, 4.8, 1.8, 6.9, 3.1, 5.4, 2.1,
            6.7, 3.1, 5.6, 2.4, 6.9, 3.1, 5.1, 2.3, 5.8, 2.7, 5.1, 1.9, 6.8, 3.2, 5.9, 2.3,
            6.7, 3.3, 5.7, 2.5, 6.7, 3.0, 5.2, 2.3, 6.3, 2.5, 5.0, 1.9, 6.5, 3.0, 5.2, 2.0,
            6.2, 3.4, 5.4, 2.3, 5.9, 3.0, 5.1, 1.8});
        ml::PrincipalComponentAnalysis icov(iris_pca);
        icov.train();
        CHECK_NEAR(icov.total_variance(), 4.561168232662192, 1e-12);
        check_array_near(icov.explained_variance(),
                         {4.216306015800704, 0.24246488024663024, 0.07857919942848551,
                          0.023818137186373132},
                         1e-12 * 4.216306015800704);
        check_array_near(icov.singular_values(),
                         {25.064508699639514, 6.010596239704336, 3.4217394282505413,
                          1.8838530836478722},
                         1e-12 * 25.064508699639514);
        ml::PrincipalComponentAnalysis icor(iris_pca, ml::PrincipalComponentBasis::Correlation);
        icor.train();
        CHECK_NEAR(icor.total_variance(), 4.0, 1e-12);
        check_array_near(icor.explained_variance(),
                         {2.914200999655987, 0.9171858302778874, 0.1478650141461112,
                          0.020748155920011516},
                         1e-12 * 2.914200999655987);

        CHECK_THROWS(ml::PrincipalComponentAnalysis(la::Matrix(1, 3)));
        CHECK_THROWS(ml::PrincipalComponentAnalysis(kPcaRandom,
                                                    ml::PrincipalComponentBasis::Covariance, 6));
        ml::PrincipalComponentAnalysis bad_cor(la::Matrix(3, 2, {1, 5, 2, 5, 3, 5}),
                                               ml::PrincipalComponentBasis::Correlation);
        CHECK_THROWS(bad_cor.train());
        ml::PrincipalComponentAnalysis bad_nan(
            la::Matrix(3, 2, {1, 2, std::numeric_limits<double>::quiet_NaN(), 5, 3, 5}));
        CHECK_THROWS(bad_nan.train());
        ml::PrincipalComponentAnalysis untrained(kPcaRandom);
        CHECK_THROWS(untrained.transform(std::vector<double>(5, 0.0)));
        CHECK_THROWS(untrained.scores());
        untrained.train();
        CHECK_THROWS(untrained.transform(std::vector<double>(4, 0.0)));
        CHECK_THROWS(untrained.inverse_transform(std::vector<double>(3, 0.0)));
    }
}

// ============================================================================================
// 5. GeneralizedLinearModel v2.3.0 fixes (Test_GeneralizedLinearModel.cs)
// ============================================================================================

void check_glm_mean_interval(const ml::GeneralizedLinearModel& model,
                             const std::vector<double>& point, double eta, double se_eta,
                             double rel_tol) {
    la::Matrix row(1, static_cast<int>(point.size()), point);
    la::Matrix ci = model.predict_intervals(row, 0.1);
    const double z = corehydro::numerics::distributions::Normal::standard_z(0.95);
    const double lo = model.link_function().inverse_link(eta - z * se_eta);
    const double mid = model.link_function().inverse_link(eta);
    const double hi = model.link_function().inverse_link(eta + z * se_eta);
    CHECK_NEAR(ci(0, 0), lo, rel_tol * std::fabs(ci(0, 0)));
    CHECK_NEAR(ci(0, 1), mid, rel_tol * std::fabs(ci(0, 1)));
    CHECK_NEAR(ci(0, 2), hi, rel_tol * std::fabs(ci(0, 2)));
}

void test_glm_v230_fixes() {
    // Simple Gaussian: full-precision R glm + statsmodels AIC/AICc/BIC + predictor_names.
    {
        la::Vector y(fpp3::kConsumption);
        la::Matrix x = la::Matrix::from_columns({fpp3::kIncome});
        ml::GeneralizedLinearModel model(x, y, true, fn::LinkFunctionType::Identity, {"Income"});
        model.train();
        check_relative(model.parameters(), {0.54510381239063532, 0.28060124689734761}, 1e-9);
        check_relative(model.parameter_standard_errors(),
                       {0.055686680660656518, 0.04744194474643431}, 1e-9);
        check_glm_mean_interval(model, {1.0}, 0.82570505928798288, 0.046058272235549397, 1e-9);
        CHECK_NEAR(model.aic(), 343.2452800986481, 1e-9 * 343.25);
        CHECK_NEAR(model.aicc(), 343.31049748995247, 1e-9 * 343.31);
        CHECK_NEAR(model.bic(), 349.70749733235726, 1e-9 * 349.71);
        CHECK_EQ(model.parameter_names().size(), 2U);
        CHECK_EQ(model.parameter_names()[0], std::string("Intercept"));
        CHECK_EQ(model.parameter_names()[1], std::string("Income"));
    }

    // Multiple Gaussian + HC0 robust SEs.
    {
        la::Vector y(fpp3::kConsumption);
        la::Matrix x = la::Matrix::from_columns(
            {fpp3::kIncome, fpp3::kProduction, fpp3::kSavings, fpp3::kUnemployment});
        ml::GeneralizedLinearModel model(x, y, true, fn::LinkFunctionType::Identity,
                                         {"Income", "Production", "Savings", "Unemployment"});
        model.train();
        check_relative(model.parameters(),
                       {0.26728858327512789, 0.71448463598125422, 0.045890974614387597,
                        -0.045269254018098205, -0.20476616474355294},
                       1e-9);
        check_relative(model.parameter_standard_errors(),
                       {0.037208576894117752, 0.042191081564293305, 0.025876780467574051,
                        0.0027795486105348191, 0.10550020045349268},
                       1e-9);
        CHECK_NEAR(model.aic(), 119.38498159912051, 1e-9 * 119.38);
        CHECK_NEAR(model.aicc(), 119.71647331182768, 1e-9 * 119.72);
        CHECK_NEAR(model.bic(), 135.54052468339344, 1e-9 * 135.54);

        ml::GeneralizedLinearModel robust(x, y);
        robust.set_use_robust_se(true);
        robust.train();
        check_relative(robust.parameter_standard_errors(),
                       {0.04346672496758418, 0.06146639782874282, 0.03220875496250248,
                        0.0041018099200166875, 0.09285335939432854},
                       1e-8);
    }

    // Poisson (Log) + HC0 robust SEs + link-scale CI.
    {
        la::Vector y(glm::kDeaths);
        la::Matrix x = la::Matrix::from_columns({glm::kDrivers, glm::kPopden});
        ml::GeneralizedLinearModel model(x, y, true, fn::LinkFunctionType::Log);
        model.train();
        check_relative(model.parameters(),
                       {6.32232482284413155, 0.00240497236509498724, -0.00014802972500423025},
                       1e-8);
        check_relative(model.parameter_standard_errors(),
                       {9.3823974509556433e-3, 1.8852864156226152e-5, 8.1630479562689164e-6}, 1e-8);
        CHECK_NEAR(model.aic(), 4069.4072041980912, 1e-8);
        check_glm_mean_interval(model, {150.0, 100.0}, 6.6682677052805186, 0.0074177661255122439,
                                1e-6);

        ml::GeneralizedLinearModel robust(x, y, true, fn::LinkFunctionType::Log);
        robust.set_use_robust_se(true);
        robust.train();
        check_relative(robust.parameter_standard_errors(),
                       {0.10938843867092954, 0.00019555602879208487, 2.418649665390311e-5}, 1e-8);
    }

    // Logistic (Logit) + HC0 robust SEs + Probit + CLogLog.
    {
        la::Vector y(glm::kAdmits);
        la::Matrix x = la::Matrix::from_columns({glm::kGre, glm::kGpa, glm::kRank});

        ml::GeneralizedLinearModel logit(x, y, true, fn::LinkFunctionType::Logit);
        logit.train();
        check_relative(logit.parameters(),
                       {-3.4495483976684715, 0.0022939595044442606, 0.7770135737198524,
                        -0.5600313868499891},
                       1e-8);
        check_relative(logit.parameter_standard_errors(),
                       {1.1328460189880603, 0.0010918391052182456, 0.32748388124797045,
                        0.12713699070678167},
                       1e-8);
        CHECK_NEAR(logit.aic(), 467.44176503127608, 1e-8);
        check_glm_mean_interval(logit, {600.0, 3.5, 2.0}, -0.47368796068295693,
                                0.12200249874727558, 1e-6);

        ml::GeneralizedLinearModel logit_hc0(x, y, true, fn::LinkFunctionType::Logit);
        logit_hc0.set_use_robust_se(true);
        logit_hc0.train();
        check_relative(logit_hc0.parameter_standard_errors(),
                       {1.1271948476628162, 0.0010967980666232225, 0.3372575222374859,
                        0.12981994890153167},
                       1e-8);

        ml::GeneralizedLinearModel probit(x, y, true, fn::LinkFunctionType::Probit);
        probit.train();
        check_relative(probit.parameters(),
                       {-2.0915039165971478, 0.0013982218132296579, 0.46435984785652201,
                        -0.33171169240934795},
                       1e-7);
        CHECK_NEAR(probit.aic(), 467.48080685848873, 1e-8);

        ml::GeneralizedLinearModel cloglog(x, y, true, fn::LinkFunctionType::ComplementaryLogLog);
        cloglog.train();
        check_relative(cloglog.parameters(),
                       {-3.0603432819970986, 0.0017513324027002104, 0.62134787588490714,
                        -0.45878000410656655},
                       1e-6);
        CHECK_NEAR(cloglog.aic(), 467.50257443548611, 1e-8);
    }

    // Large slope & negative intercept (not clipped by fallback bounds thanks to Fisher scoring).
    {
        const int n = 1000;
        la::Matrix x(n, 1);
        la::Vector y(n);
        for (int i = 0; i < n; ++i) {
            x(i, 0) = i / 999.0;
            y[i] = 2.0 * x(i, 0) + 0.01 * (((i * 37) % 101) / 101.0 - 0.5);
        }
        ml::GeneralizedLinearModel model(x, y);
        model.train();
        check_relative(model.parameters(), {-7.1788211789568574e-5, 2.0000465467206103}, 1e-8);
        check_relative(model.parameter_standard_errors(),
                       {0.00018276437026589054, 0.00031647798632584382}, 1e-8);
    }
    {
        la::Matrix features(5, 3, {1500, 3, 20, 1800, 4, 15, 1200, 2, 30, 2000, 4, 10, 1600, 3, 25});
        la::Vector prices(std::vector<double>{250000, 320000, 190000, 380000, 270000});
        ml::GeneralizedLinearModel model(features, prices);
        model.train();
        check_relative(model.parameters(),
                       {-20882.352941175963, 261.76470588235259, -26470.588235294024,
                        -1823.5294117647102},
                       1e-7);
        check_relative(model.parameter_standard_errors(),
                       {98529.411764705801, 56.955637444226753, 21812.348491457829,
                        1740.0234656175326},
                       1e-7);
    }
}

// ============================================================================================
// 6. GaussianMixtureModel v2.3.0 fixes (Test_GMM.cs)
// ============================================================================================

void test_gmm_v230_fixes() {
    // ReferenceFixture exact values (fails completely without Bishop 9.2.2 M-step fix).
    {
        ml::GaussianMixtureModel gmm(reference_fixture(), 3);
        gmm.train(12345);
        const double exp_means[6] = {1.6836975512647632,  0.1525281321725402,
                                     6.531131443575685,   4.9214154281214215,
                                     -1.5193501223541142, 0.5040133070601922};
        const double exp_weights[3] = {0.1918332666971559, 0.6092732984169004,
                                       0.19889343488594363};
        const double exp_s0[4] = {0.896469916487836, -1.0502016999406476, -1.0502016999406476,
                                  1.5091520124954216};
        for (int k = 0; k < 3; ++k) {
            CHECK_NEAR(gmm.weights()[static_cast<std::size_t>(k)], exp_weights[k], 1e-12);
            for (int d = 0; d < 2; ++d)
                CHECK_NEAR(gmm.means()[static_cast<std::size_t>(k)][static_cast<std::size_t>(d)],
                           exp_means[2 * k + d], 1e-12);
        }
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 2; ++c) CHECK_NEAR(gmm.sigmas()[0](r, c), exp_s0[2 * r + c], 1e-12);
    }

    // LargeFixture(6000) exact values.
    {
        ml::GaussianMixtureModel gmm(large_fixture(6000), 5);
        gmm.set_max_iterations(50);
        gmm.train(11);
        const double exp_means[20] = {
            9.5066066066066774, 14.000600600600507, 18.5021021021021,    2.9885885885885908,
            13.494834834834855, 18.011351351351379, 2.5003403403403386,  7.0118518518518052,
            3.4998987182798067, 7.9987795552719803, 12.517916736297826,  17.016797573289967,
            17.499779779779786, 1.991271271271271,  6.4977777777777463,  10.991771771771708,
            3.6312741312741319, 7.9257829257829249, 10.933290433290434,  15.656799656799659};
        for (int k = 0; k < 5; ++k)
            for (int d = 0; d < 4; ++d)
                CHECK_NEAR(gmm.means()[static_cast<std::size_t>(k)][static_cast<std::size_t>(d)],
                           exp_means[4 * k + d], 1e-11);
        CHECK_NEAR(gmm.log_likelihood(), 19299.806045657064, 1e-9);
        CHECK_EQ(gmm.iterations(), 7);
    }

    // Bishop Section 9.2.2 invariant on 2D data: converged covariances are symmetric and equal
    // the responsibility-weighted second moments around the UPDATED means across all dimensions.
    {
        la::Matrix data(10, 2, {0.0, 0.2, 0.5, -0.3, 1.1, 0.9, -0.4, 0.1, 0.8, 1.4,
                                1.6, 1.2, 2.3, 2.0,  1.9, 2.6, 2.8,  1.7, 1.2, 2.1});
        ml::GaussianMixtureModel gmm(data, 2);
        gmm.set_tolerance(1e-12);
        gmm.train(12345);
        for (int k = 0; k < 2; ++k) {
            std::size_t uk = static_cast<std::size_t>(k);
            double wgt = 0.0;
            for (int i = 0; i < 10; ++i)
                wgt += gmm.likelihood_matrix()[static_cast<std::size_t>(i)][uk];
            for (int d = 0; d < 2; ++d) {
                for (int j = 0; j < 2; ++j) {
                    double s = 0.0;
                    for (int i = 0; i < 10; ++i) {
                        s += gmm.likelihood_matrix()[static_cast<std::size_t>(i)][uk] *
                             (data(i, d) - gmm.means()[uk][static_cast<std::size_t>(d)]) *
                             (data(i, j) - gmm.means()[uk][static_cast<std::size_t>(j)]);
                    }
                    CHECK_NEAR(gmm.sigmas()[uk](d, j), s / wgt, 1e-6);
                }
            }
        }
    }
}

// ============================================================================================
// 7. KNearestNeighbors v2.3.0 fixes (Test_kNN.cs)
// ============================================================================================

void test_knn_v230_fixes() {
    // Exact matches take 100% weight, averaged equally.
    {
        ml::KNearestNeighbors single(
            std::vector<double>{0.0, 0.1, 0.2, 50, 51, 52, 53, 54, 55, 56, 57},
            std::vector<double>{100, 0, 0, 9, 9, 9, 9, 9, 9, 9, 9}, 3);
        CHECK_EQ((*single.predict(std::vector<double>{0.0}))[0], 100.0);

        ml::KNearestNeighbors dup(
            std::vector<double>{0.0, 0.0, 0.1, 0.2, 5.0, 50, 51, 52, 53, 54},
            std::vector<double>{100, 50, 0, 0, 9, 9, 9, 9, 9, 9}, 3);
        CHECK_EQ((*dup.predict(std::vector<double>{0.0}))[0], 75.0);

        la::Matrix x(10, 2, {0, 0, 1, 0, 0, 2, 3, 3, 40, 40, 41, 40, 42, 40, 43, 40, 44, 40, 45, 40});
        ml::KNearestNeighbors plane(x, la::Vector(std::vector<double>{4, 8, 1, 7, 2, 2, 2, 2, 2, 2}),
                                    2);
        CHECK_EQ((*plane.predict(la::Matrix(1, 2, {1.0, 0.0})))[0], 8.0);

        double w1 = 1.0 / (0.25 * 0.25);
        double w2 = 1.0 / (0.75 * 0.75);
        CHECK_NEAR((*plane.predict(la::Matrix(1, 2, {0.75, 0.0})))[0], (w1 * 8.0 + w2 * 4.0) / (w1 + w2),
                   1e-12);
    }

    // ReferenceFixture exact values.
    {
        la::Matrix x = reference_fixture();
        std::vector<double> y(30), classes(30);
        for (int i = 0; i < 30; ++i) {
            y[static_cast<std::size_t>(i)] = x(i, 0) + 0.5 * x(i, 1);
            classes[static_cast<std::size_t>(i)] = static_cast<double>(i % 3);
        }
        la::Matrix test(3, 2, {1.0, 2.0, 5.5, 4.0, 9.0, 7.5});
        ml::KNearestNeighbors knn(x, la::Vector(y), 4);
        check_array_near(*knn.predict(test),
                         {1.69560568259863, 7.382740413698639, 12.583739677207461}, 1e-12);
        const std::vector<int> exp_nbrs = {13, 4, 0, 22, 23, 10, 14, 7, 26, 2, 17, 29};
        CHECK_EQ(*knn.get_neighbors(test), exp_nbrs);
        la::Matrix pi = knn.prediction_intervals(test, 777, 200);
        const double exp_pi[12] = {
            1.2178564669167116, 1.6992728603016563, 2.3784099610265903, 1.7396175147919681,
            7.080382107935426,  7.423125281046276,  8.00252860160672,   7.488818321563226,
            11.677136437133115, 12.746605533676409, 13.644245575074805, 12.708473591723461};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c) CHECK_NEAR(pi(r, c), exp_pi[4 * r + c], 1e-12);

        ml::KNearestNeighbors clf(x, la::Vector(classes), 3);
        clf.set_is_regression(false);
        CHECK_EQ(*clf.predict(test), (std::vector<double>{1.0, 2.0, 2.0}));
    }

    // LargeFixture(6000) exact BitHash values.
    {
        la::Matrix x = large_fixture(6000);
        std::vector<double> y(6000), classes(6000);
        for (int i = 0; i < 6000; ++i) {
            y[static_cast<std::size_t>(i)] = x(i, 0) - x(i, 3);
            classes[static_cast<std::size_t>(i)] = static_cast<double>(i % 5);
        }
        la::Matrix test = large_fixture(64);
        for (int i = 0; i < 64; ++i) test(i, 1) += 0.37 * (i % 3);

        std::vector<double> preds = *ml::KNearestNeighbors(x, la::Vector(y), 9).predict(test);
        CHECK_NEAR(preds[0], -15.028528528528529, 1e-12);
        CHECK_NEAR(preds[1], 7.9744744744744755, 1e-12);
        CHECK_NEAR(preds[2], 4.9714714714714718, 1e-12);
        CHECK_NEAR(preds[3], -12.025525525525525, 1e-12);
        CHECK_EQ(bit_hash(preds), 0x79CBBB868F424F56ULL);

        ml::KNearestNeighbors clf(x, la::Vector(classes), 9);
        clf.set_is_regression(false);
        std::vector<int> nbrs = *clf.get_neighbors(test);
        std::vector<double> nbrs_d(nbrs.size());
        for (std::size_t i = 0; i < nbrs.size(); ++i) nbrs_d[i] = static_cast<double>(nbrs[i]);
        CHECK_EQ(bit_hash(nbrs_d), 0x3512829D61083025ULL);
    }
}

// ============================================================================================
// 8. NaiveBayes v2.3.0 fixes (Test_NaiveBayes.cs)
// ============================================================================================

void test_naive_bayes_v230_fixes() {
    // ReferenceFixture exact values + empty-row predict.
    {
        la::Matrix x = reference_fixture();
        std::vector<double> classes(30);
        for (int i = 0; i < 30; ++i) classes[static_cast<std::size_t>(i)] = static_cast<double>(i % 3);
        ml::NaiveBayes nb(x, la::Vector(classes));
        nb.train();
        la::Matrix test(5, 2, {1.0, 2.0, 5.5, 4.0, 9.0, 7.5, 4.0, 3.0, 0.0, 6.0});
        CHECK_EQ(*nb.predict(test), (std::vector<double>{0.0, 1.0, 2.0, 1.0, 1.0}));

        // Note: corehydro's Matrix(0, 2) reports number_of_columns() == 0, so a 0-row Matrix
        // returns std::nullopt through the column-count guard; wrong column count also returns
        // std::nullopt.
        CHECK_TRUE(!nb.predict(la::Matrix(1, 3, {1.0, 2.0, 3.0})).has_value());
    }

    // LargeFixture(6000) exact BitHash.
    {
        la::Matrix x = large_fixture(6000);
        std::vector<double> classes(6000);
        for (int i = 0; i < 6000; ++i) classes[static_cast<std::size_t>(i)] = static_cast<double>(i % 5);
        ml::NaiveBayes nb(x, la::Vector(classes));
        nb.train();
        std::vector<double> preds = *nb.predict(large_fixture(3000));
        CHECK_EQ(bit_hash(preds), 0x572154A5DA464B85ULL);
    }
}

}  // namespace

int main() {
    test_gpr_fixed_hyperparameters_sklearn();
    test_gpr_lml_and_gradient_sklearn();
    test_gpr_gradient_finite_differences();
    test_gpr_constant_mean_dicekriging();
    test_gpr_training_and_edge_cases();
    test_kriging_gstat_and_textbook();
    test_elastic_net_paths_cv_and_kkt();
    test_pca_oracles_and_edge_cases();
    test_glm_v230_fixes();
    test_gmm_v230_fixes();
    test_knn_v230_fixes();
    test_naive_bayes_v230_fixes();
    return chtest::summary("test_numerics_v230_ml");
}
