// ported from: Numerics/Mathematics/Special Functions/Gamma.cs @ f97fb00
//
// Gamma function (Cephes), Stirling, Lanczos, digamma (AS 103), trigamma (B=20, B2..B14),
// Cody-Hillstrom SPECFUN DLGAMA log_gamma, Cephes/Temme lower_incomplete & upper_incomplete,
// safeguarded log-tail Halley inverse_lower_incomplete & inverse_upper_incomplete,
// internal helpers for distributions (ratio_half, log_gamma_difference, log_gamma_one_plus,
// zeta_integer, log_incomplete_ratio, log_small_upper_incomplete, stirling_remainder,
// log_incomplete_factor, inverse_incomplete_ratio), and vector overloads.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/math/special/erf.hpp"
#include "corehydro/numerics/math/special/evaluate.hpp"
#include "corehydro/numerics/tools.hpp"

// Forward declarations satisfied by beta.hpp included at the bottom of this header.
namespace corehydro::numerics::math::special::beta {
inline double log_function(double a, double b);
inline double log_gamma_ratio(double a, double b);
}  // namespace corehydro::numerics::math::special::beta

namespace corehydro::numerics::math::special {

inline constexpr double kGammaMax = 171.624376956302725;

namespace detail {

// Wichura AS241 inverse standard-normal CDF (r8_normal_01_cdf_inverse).
// Preserved here because gamma_distribution_numerics.hpp and beta.hpp call it directly.
inline double normal_standard_z(double p) {
    if (p <= 0.0) return -std::numeric_limits<double>::infinity();
    if (p >= 1.0) return std::numeric_limits<double>::infinity();
    static constexpr double a[8] = {3.3871328727963666080,    1.3314166789178437745e+2,
                                    1.9715909503065514427e+3, 1.3731693765509461125e+4,
                                    4.5921953931549871457e+4, 6.7265770927008700853e+4,
                                    3.3430575583588128105e+4, 2.5090809287301226727e+3};
    static constexpr double b[8] = {1.0,                      4.2313330701600911252e+1,
                                    6.8718700749205790830e+2, 5.3941960214247511077e+3,
                                    2.1213794301586595867e+4, 3.9307895800092710610e+4,
                                    2.8729085735721942674e+4, 5.2264952788528545610e+3};
    static constexpr double c[8] = {1.42343711074968357734,    4.63033784615654529590,
                                    5.76949722146069140550,    3.64784832476320460504,
                                    1.27045825245236838258,    2.41780725177450611770e-1,
                                    2.27238449892691845833e-2, 7.74545014278341407640e-4};
    static constexpr double d[8] = {1.0,                       2.05319162663775882187,
                                    1.67638483018380384940,    6.89767334985100004550e-1,
                                    1.48103976427480074590e-1, 1.51986665636164571966e-2,
                                    5.47593808499534494600e-4, 1.05075007164441684324e-9};
    static constexpr double e[8] = {6.65790464350110377720,    5.46378491116411436990,
                                    1.78482653991729133580,    2.96560571828504891230e-1,
                                    2.65321895265761230930e-2, 1.24266094738807843860e-3,
                                    2.71155556874348757815e-5, 2.01033439929228813265e-7};
    static constexpr double f[8] = {1.0,                       5.99832206555887937690e-1,
                                    1.36929880922735805310e-1, 1.48753612908506148525e-2,
                                    7.86869131145613259100e-4, 1.84631831751005468180e-5,
                                    1.42151175831644588870e-7, 2.04426310338993978564e-15};
    constexpr double split1 = 0.425;
    constexpr double split2 = 5.0;
    constexpr double const1 = 0.180625;
    constexpr double const2 = 1.6;
    double q = p - 0.5;
    double r;
    double val;
    if (std::fabs(q) <= split1) {
        r = const1 - q * q;
        double num = 0.0;
        double den = 0.0;
        for (int i = 7; i >= 0; --i) {
            num = num * r + a[i];
            den = den * r + b[i];
        }
        val = q * num / den;
    } else {
        r = (q < 0.0) ? p : 1.0 - p;
        r = std::sqrt(-std::log(r));
        if (r <= split2) {
            r -= const2;
            double num = 0.0;
            double den = 0.0;
            for (int i = 7; i >= 0; --i) {
                num = num * r + c[i];
                den = den * r + d[i];
            }
            val = num / den;
        } else {
            r -= split2;
            double num = 0.0;
            double den = 0.0;
            for (int i = 7; i >= 0; --i) {
                num = num * r + e[i];
                den = den * r + f[i];
            }
            val = num / den;
        }
        if (q < 0.0) val = -val;
    }
    return val;
}

// Mirrors Normal.StandardCDF(double Z) @ f97fb00 (used by normal_log_cdf for LogIncompleteTemme).
inline double normal_standard_cdf(double z) {
    if (std::isnan(z)) return std::numeric_limits<double>::quiet_NaN();
    constexpr double kUnderflow = 38.7;
    constexpr double kAsymptotic = erf::kScaledErfcSplit * kSqrt2;
    double az = std::fabs(z);
    double tail;
    if (az < erf::kTaylorLimit)
        tail = 0.5 - az / kSqrt2PI;
    else if (az >= kUnderflow)
        tail = 0.0;
    else if (az < kAsymptotic)
        tail = 0.5 * erf::exp_negative_scaled_square(az, 0.5) * erf::scaled_erfc(az / kSqrt2);
    else
        tail = erf::exp_negative_scaled_square(az, 0.5) *
               erf::scaled_erfc_asymptotic(2.0 / (az * az)) / (az * kSqrt2PI);
    return z > 0.0 ? 1.0 - tail : tail;
}

// Mirrors DistributionNumerics.NormalLogCDF(double z) @ f97fb00 (used by LogIncompleteTemme).
inline double normal_log_cdf(double z) {
    if (std::isnan(z)) return std::numeric_limits<double>::quiet_NaN();
    if (z > 0.0) return log1mexp(normal_log_cdf(-z));
    if (z >= -10.0) return std::log(normal_standard_cdf(z));
    if (std::isinf(z) && z < 0.0) return -std::numeric_limits<double>::infinity();
    double x = -z;
    double fraction = 0.0;
    for (int i = 64; i >= 1; --i) fraction = static_cast<double>(i) / (x + fraction);
    return -(0.5 * x) * x - kLogSqrt2PI - std::log(x + fraction);
}

// Horner evaluation: coeffs[0]*x^n + ... + coeffs[n] (preserved for compatibility).
inline double polynomial_rev(const double* coeffs, double x, int n) {
    double value = coeffs[0];
    for (int i = 1; i <= n; ++i) {
        value *= x;
        value += coeffs[i];
    }
    return value;
}

inline constexpr double kLanczosP[9] = {
    0.99999999999980993,   676.5203681218851,    -1259.1392167224028,
    771.32342877765313,    -176.61502916214059,  12.507343278686905,
    -0.13857109526572012,  0.0000099843695780195716, 0.00000015056327351493116
};

inline constexpr double kGammaP[7] = {
    1.60119522476751861407E-4, 1.19135147006586384913E-3, 1.04213797561761569935E-2,
    4.76367800457137231464E-2, 2.07448227648435975150E-1, 4.94214826801497100753E-1,
    9.99999999999999996796E-1
};

inline constexpr double kGammaQ[8] = {
    -2.31581873324120129819E-5, 5.39605580493303397842E-4, -4.45641913851797240494E-3,
    1.18139785222060435552E-2,  3.58236398605498653373E-2, -2.34591795718243348568E-1,
    7.14304917030273074085E-2,  1.00000000000000000320E0
};

inline constexpr double kStir[5] = {
    7.87311395793093628397E-4, -2.29549961613378126380E-4, -2.68132617805781232825E-3,
    3.47222221605458667310E-3, 8.33333333333482257126E-2
};

// Cody & Hillstrom (1967) / SPECFUN DLGAMA (Cody 1993) rational minimax coefficients.
inline constexpr double kLogGammaD1 = -5.772156649015328605195174E-1;
inline constexpr double kLogGammaP1[8] = {
    4.945235359296727046734888E0, 2.018112620856775083915565E2,
    2.290838373831346393026739E3, 1.131967205903380828685045E4,
    2.855724635671635335736389E4, 3.848496228443793359990269E4,
    2.637748787624195437963534E4, 7.225813979700288197698961E3
};
inline constexpr double kLogGammaQ1[8] = {
    6.748212550303777196073036E1, 1.113332393857199323513008E3,
    7.738757056935398733233834E3, 2.763987074403340708898585E4,
    5.499310206226157329794414E4, 6.161122180066002127833352E4,
    3.635127591501940507276287E4, 8.785536302431013170870835E3
};

inline constexpr double kLogGammaD2 = 4.227843350984671393993777E-1;
inline constexpr double kLogGammaP2[8] = {
    4.974607845568932035012064E0, 5.424138599891070494101986E2,
    1.550693864978364947665077E4, 1.847932904445632425417223E5,
    1.088204769468828767498470E6, 3.338152967987029735917223E6,
    5.106661678927352456275255E6, 3.074109054850539556250927E6
};
inline constexpr double kLogGammaQ2[8] = {
    1.830328399370592604055942E2, 7.765049321445005871323047E3,
    1.331903827966074194402448E5, 1.136705821321969608938755E6,
    5.267964117437946917577538E6, 1.346701454311101692290052E7,
    1.782736530353274213975932E7, 9.533095591844353613395747E6
};

inline constexpr double kLogGammaD4 = 1.791759469228055000094023E0;
inline constexpr double kLogGammaP4[8] = {
    1.474502166059939948905062E4, 2.426813369486704502836312E6,
    1.214755574045093227939592E8, 2.663432449630976949898078E9,
    2.940378956634553899906876E10, 1.702665737765398868392998E11,
    4.926125793377430887588120E11, 5.606251856223951465078242E11
};
inline constexpr double kLogGammaQ4[9] = {
    -1.0,
    2.690530175870899333379843E3, 6.393885654300092398984238E5,
    4.135599930241388052042842E7, 1.120872109616147941376570E9,
    1.488613728678813811542398E10, 1.016803586272438228077304E11,
    3.417476345507377132798597E11, 4.463158187419713286462081E11
};

inline constexpr double kLogGammaStirling[7] = {
    5.7083835261E-03,            -1.910444077728E-03,        8.4171387781295E-04,
    -5.952379913043012E-04,      7.93650793500350248E-04,    -2.777777777777681622553E-03,
    8.333333333333333331554247E-02
};

inline constexpr double kIncompleteDirectShape = 20.0;
inline constexpr double kTemmeWideShape = 1E4;

// Maclaurin coefficients d[k][n] of Temme's c_k(eta) = sum d[k][n] eta^n
// for k = 0..19 and n = 0..24 (copied verbatim from Gamma.cs @ f97fb00).
inline constexpr double kTemmeCoefficients[20][25] = {
    {
        -0.3333333333333333, 0.08333333333333333, -0.014814814814814815, 0.0011574074074074073,
        0.0003527336860670194, -0.0001787551440329218, 3.919263178522438E-05, -2.185448510679992E-06,
        -1.85406221071516E-06, 8.296711340953087E-07, -1.7665952736826078E-07, 6.707853543401498E-09,
        1.0261809784240309E-08, -4.382036018453353E-09, 9.14769958223679E-10, -2.5514193994946248E-11,
        -5.830772132550426E-11, 2.4361948020667415E-11, -5.0276692801141755E-12, 1.1004392031956135E-13,
        3.371763262400985E-13, -1.392388722418162E-13, 2.8534893807047445E-14, -5.139111834242572E-16,
        -1.9752288294349442E-15
    },
    {
        -0.001851851851851852, -0.003472222222222222, 0.0026455026455026454, -0.0009902263374485596,
        0.00020576131687242798, -4.018775720164609E-07, -1.8098550334489977E-05, 7.64916091608111E-06,
        -1.6120900894563446E-06, 4.647127802807434E-09, 1.378633446915721E-07, -5.752545603517705E-08,
        1.1951628599778148E-08, -1.7543241719747647E-11, -1.0091543710600413E-09, 4.162792991842583E-10,
        -8.56390702649298E-11, 6.067215101604758E-14, 7.1624989648114856E-12, -2.933186643771437E-12,
        5.996696365683689E-13, -2.1671786527323313E-16, -4.978339972369262E-14, 2.0291628823713425E-14,
        -4.13125571381061E-15
    },
    {
        0.004133597883597883, -0.0026813271604938273, 0.0007716049382716049, 2.0093878600823047E-06,
        -0.0001073665322636516, 5.2923448829120125E-05, -1.2760635188618728E-05, 3.423578734096138E-08,
        1.3721957309062934E-06, -6.298992138380055E-07, 1.4280614206064242E-07, -2.0477098421990866E-10,
        -1.409252991086752E-08, 6.228974084922022E-09, -1.3670488396617114E-09, 9.428356159014678E-13,
        1.2872252400089318E-10, -5.5645956134363323E-11, 1.197593554636698E-11, -4.1689782251838634E-15,
        -1.0940640427884595E-12, 4.662239946390136E-13, -9.905105763906907E-14, 1.8931876768373515E-17,
        8.859221872591127E-15
    },
    {
        0.0006494341563786008, 0.00022947209362139917, -0.0004691894943952557, 0.00026772063206283885,
        -7.561801671883977E-05, -2.396505113867297E-07, 1.1082654115347302E-05, -5.6749528269915965E-06,
        1.4230900732435883E-06, -2.7861080291528143E-11, -1.6958404091930278E-07, 8.099464905388083E-08,
        -1.9111168485973655E-08, 2.3928620439808118E-12, 2.0620131815488797E-09, -9.460496661855133E-10,
        2.1541049775774907E-10, -1.388823336813903E-14, -2.1894761681963938E-11, 9.790998951171684E-12,
        -2.178219188018096E-12, 6.208819573407901E-17, 2.126978363279737E-13, -9.344688791517433E-14,
        2.045367122678285E-14
    },
    {
        -0.0008618882909167117, 0.0007840392217200666, -0.0002990724803031902, -1.4638452578843418E-06,
        6.641498215465122E-05, -3.968365047179435E-05, 1.1375726970678419E-05, 2.507497226237533E-10,
        -1.6954149536558305E-06, 8.907507532205309E-07, -2.292934834000805E-07, 2.956794137544049E-11,
        2.8865829742708783E-08, -1.4189739437803219E-08, 3.4463580499464896E-09, -2.3024517174528067E-13,
        -3.9409233028046403E-10, 1.86023389685045E-10, -4.356323005056618E-11, 1.278600101629623E-15,
        4.67927502665792E-12, -2.149246470613483E-12, 4.908815614809652E-13, -6.33859148489156E-18,
        -5.045332069080094E-14
    },
    {
        -0.00033679855336635813, -6.972813758365857E-05, 0.0002772753244959392, -0.00019932570516188847,
        6.797780477937208E-05, 1.419062920643967E-07, -1.3594048189768693E-05, 8.018470256334202E-06,
        -2.291481176508095E-06, -3.252473551298454E-10, 3.4652846491085265E-07, -1.8447187191171344E-07,
        4.8240967037894184E-08, -1.7989466721743514E-14, -6.306194500013523E-09, 3.162417628774568E-09,
        -7.840924253697429E-10, 5.192679165254041E-15, 9.358944242306784E-11, -4.513426216163278E-11,
        1.0799129993116828E-11, -3.661886712685252E-17, -1.210902069055155E-12, 5.680743584990564E-13,
        -1.3249659916340829E-13
    },
    {
        0.0005313079364639922, -0.0005921664373536939, 0.0002708782096718045, 7.902353232660328E-07,
        -8.153969367561969E-05, 5.61168275310625E-05, -1.8329116582843375E-05, -3.0796134506033047E-09,
        3.465155368803609E-06, -2.0291327396058603E-06, 5.788792863149004E-07, 2.338630673826657E-13,
        -8.828600746330484E-08, 4.7435958880408125E-08, -1.2545415020710383E-08, 8.649648858010293E-14,
        1.6846058979264062E-09, -8.575492823577594E-10, 2.1598224929232125E-10, -7.613230520476153E-16,
        -2.6639822008536144E-11, 1.3065700536611057E-11, -3.1799163902367977E-12, 4.710976121367431E-18,
        3.6902800842763465E-13
    },
    {
        0.00034436760689237765, 5.171790908260592E-05, -0.00033493161081142234, 0.0002812695154763237,
        -0.00010976582244684731, -1.2741009095484485E-07, 2.7744451511563645E-05, -1.8263488805711332E-05,
        5.7876949497350525E-06, 4.93875893393627E-10, -1.0595367014026043E-06, 6.166714376110408E-07,
        -1.7562973359060463E-07, -1.297447328701544E-12, 2.695423606288966E-08, -1.4578352908731272E-08,
        3.887645959386175E-09, -3.881002251019412E-17, -5.327994173877286E-10, 2.7437977643314844E-10,
        -6.995796092070568E-11, 2.589986387486848E-17, 8.856689099669639E-12, -4.403168815871311E-12,
        1.0865561947091654E-12
    },
    {
        -0.0006526239185953094, 0.0008394987206720873, -0.000438297098541721, -6.969091458420552E-07,
        0.00016644846642067547, -0.00012783517679769218, 4.629953263691304E-05, 4.557909867922708E-09,
        -1.0595271125805195E-05, 6.783342904865167E-06, -2.1075476666258803E-06, -1.7213731432817144E-11,
        3.773587741611098E-07, -2.1867506700122867E-07, 6.220228804018927E-08, 6.597703826733E-16,
        -9.590386497425686E-09, 5.213214492280807E-09, -1.3991589583935709E-09, 5.382058999060575E-16,
        1.9484714275467745E-10, -1.0127287556389682E-10, 2.6077347197254926E-11, -5.090418699993299E-18,
        -3.3721464474854593E-12
    },
    {
        -0.0005967612901927463, -7.204895416020011E-05, 0.0006782308837667328, -0.0006401475260262758,
        0.00027750107634328704, 1.819700838046515E-07, -8.479507117068503E-05, 6.105192082501531E-05,
        -2.1073920183404862E-05, -8.858589014125599E-10, 4.5284535953805374E-06, -2.8427815022504407E-06,
        8.708234177864641E-07, 3.6886101871706966E-12, -1.534469519070206E-07, 8.862466778790695E-08,
        -2.5184812301826817E-08, -1.0225912098215092E-14, 3.896947075815478E-09, -2.1267304792235634E-09,
        5.737013552805138E-10, -1.8877498501697116E-19, -8.093153869465787E-11, 4.23827232834492E-11,
        -1.1002224534207725E-11
    },
    {
        0.0013324454494800656, -0.0019144384985654776, 0.0011089369134596636, 9.9324041226423E-07,
        -0.0005087450129309319, 0.00042735056665392886, -0.00016858853767910798, -8.1301893922785E-09,
        4.5284402370562144E-05, -3.127053674781734E-05, 1.044986828530338E-05, 4.8435226265680926E-11,
        -2.148256587345626E-06, 1.329369701097492E-06, -4.029569309210103E-07, -1.756787766632329E-13,
        7.014504316366825E-08, -4.040787734999483E-08, 1.1474026743371964E-08, 3.964274685356394E-18,
        -1.7804938269892715E-09, 9.748026254873165E-10, -2.6405338676507616E-10, 5.79487516340376E-18,
        3.764774955354384E-11
    },
    {
        0.001579727660730835, 0.00016251626278391583, -0.0020633421035543276, 0.00213896861856891,
        -0.0010108559391263003, -3.99127055299192E-07, 0.0003623502508476469, -0.00028143901463712157,
        0.00010449513336495887, 2.12114184918303E-09, -2.5779417251947842E-05, 1.7281818956040464E-05,
        -5.641377387290428E-06, -1.1024320105776174E-11, 1.1223224418895174E-06, -6.869339637952674E-07,
        2.0653236975414888E-07, 4.6714772409838506E-14, -3.5609886164949055E-08, 2.0470855345905963E-08,
        -5.809173863328336E-09, -1.3328212875828647E-16, 9.035460439133513E-10, -4.959878251733084E-10,
        1.3481607129399748E-10
    },
    {
        -0.004072512119514016, 0.00640336283380807, -0.004041016108167662, -2.1837328028662328E-06,
        0.002174044180125464, -0.001970044051841889, 0.0008359546974796246, 1.9445447567109655E-08,
        -0.000257793871204217, 0.00019009987368139304, -6.769649993743896E-05, -1.4440629666426571E-10,
        1.5712512518742267E-05, -1.0304008744776894E-05, 3.304517767401387E-06, 7.982976024232571E-13,
        -6.4097794149313E-07, 3.8894624761300054E-07, -1.161834764494887E-07, -2.8168086305964423E-15,
        1.9878012911297094E-08, -1.1407719956357511E-08, 3.2355857064185554E-09, 4.1759462466484876E-20,
        -5.042311271810582E-10
    },
    {
        -0.0059475779383993, -0.0005401647678926045, 0.00879104135507679, -0.009857631558785612,
        0.005013469503102154, 1.2807521786221875E-06, -0.0020626019342754685, 0.0017109128573523059,
        -0.000676953127141338, -6.901154567656214E-09, 0.00018855128143995903, -0.0001339521566349197,
        4.626318303352804E-05, 4.003423061332135E-11, -1.0255652921494033E-05, 6.612086372797651E-06,
        -2.0913022027253007E-06, -2.095177564960382E-13, 3.975602904199325E-07, -2.395621197881589E-07,
        7.118288338214586E-08, 8.925574871713252E-16, -1.2101547235064677E-08, 6.935061824833439E-09,
        -1.966146445385609E-09
    },
    {
        0.01740202778752271, -0.02952788094569912, 0.020045875571402798, 7.0289515966903405E-06,
        -0.012375421071343148, 0.011976293444235255, -0.0054156038466518525, -6.329089339641862E-08,
        0.0018855118129005065, -0.001473473274825001, 0.0005551581009770838, 5.240683441255066E-10,
        -0.00014357913535784835, 9.91812932249433E-05, -3.346083474947831E-05, -3.5755837291098967E-12,
        7.1560851960630075E-06, -4.551680262815553E-06, 1.4236576649271474E-06, 1.8803149079275236E-14,
        -2.662340389892921E-07, 1.5950642189595716E-07, -4.718751467384107E-08, -6.510781264821694E-17,
        7.979509102674677E-09
    },
    {
        0.03024912416090589, 0.0024817436002649977, -0.049939134373457025, 0.05991564300930787,
        -0.03248320760162339, -5.721296865210344E-06, 0.015085251778569354, -0.013261324005088445,
        0.0055515262632426145, 3.026318225703001E-08, -0.0017229548406756724, 0.0012893570099929638,
        -0.00046845138348319875, -1.8302599378930445E-10, 0.00011449739014822654, -7.737856522124447E-05,
        2.5625836246985202E-05, 1.0766165332658074E-12, -5.324680928242262E-06, 3.3496348630644643E-06,
        -1.038125312868401E-06, -5.608908533478749E-15, 1.9150821930676722E-07, -1.1418365800203775E-07,
        3.365442520915233E-08
    },
    {
        -0.09905102088015905, 0.17954011706123485, -0.12989606383463778, -3.1478872752284355E-05,
        0.09051063527684813, -0.0928288244111844, 0.04441211283987781, 2.7779236316835886E-07,
        -0.017229543805449696, 0.014182925050891573, -0.005621416163374734, -2.3959850918638095E-09,
        0.0016029634366079909, -0.0011606784674435774, 0.00041001337768153875, 1.8365800753181603E-11,
        -9.58442565636559E-05, 6.364306233776471E-05, -2.0762506244890635E-05, -1.1806017999805486E-13,
        4.213180823912094E-06, -2.6262241337013133E-06, 8.077062049488396E-07, 5.996409690563338E-16,
        -1.47297373744462E-07
    },
    {
        -0.19994542198219728, -0.015056113040026424, 0.3647023946934849, -0.4643519231173355,
        0.26640934719197895, 3.403826602714719E-05, -0.13784338709329624, 0.1276467178337056,
        -0.056213828755200985, -1.7531508854830108E-07, 0.019235592956768112, -0.015088821281095316,
        0.005740185445135012, 1.0622382710173866E-09, -0.0015335082692563998, 0.0010819320643228215,
        -0.0003737251019394563, -6.617090419433389E-12, 8.42636173809102E-05, -5.5150706827484874E-05,
        1.7769536448337793E-05, 3.879070571006568E-14, -3.5351369749902462E-06, 2.1865832127706725E-06,
        -6.681284949240542E-07
    },
    {
        0.7243860850402943, -1.3918010932653375, 1.0654143352413967, 0.0001876173868950258,
        -0.827055011761527, 0.8935243334782841, -0.44971003995291337, -1.6107401567546651E-06,
        0.1923559016527109, -0.1659770216004261, 0.06888222268181433, 1.391009172443142E-08,
        -0.021469115615086628, 0.016228980898865892, -0.005979601617258422, -1.1287468171928069E-10,
        0.001516745111978496, -0.0010478634293554165, 0.00035539072889105875, 8.162616536150783E-13,
        -7.777301344470886E-05, 5.029141389162907E-05, -1.6035083877747675E-05, -5.0260094840152135E-15,
        3.1369106037108428E-06
    },
    {
        1.6668949727276812, 0.1165462765994632, -3.3288393225018904, 4.469232548286404,
        -2.6977693045875806, -0.0002600667859891061, 1.5389017615694538, -1.4937962361134611,
        0.6888196463323315, 1.3077482004532885E-06, -0.2576296332559629, 0.2109767610212545,
        -0.08371440835921982, -7.792042747000674E-09, 0.024267923064833764, -0.017813678334552763,
        0.006397033038886307, 4.9415957307924725E-11, -0.0015554602758916928, 0.0010561196918773697,
        -0.00035277184484116647, -3.0939103274354235E-13, 7.528585452877513E-05, -4.8186515801973E-05,
        1.5227272261135095E-05
    }
};

inline const std::array<double, 58>& integer_zeta_values() {
    static const std::array<double, 58> values = []() {
        std::array<double, 58> v{};
        static constexpr double head[15] = {
            1.6449340668482264365, 1.2020569031595942854, 1.0823232337111381915,
            1.0369277551433699263, 1.0173430619844491397, 1.0083492773819228268,
            1.0040773561979443394, 1.0020083928260822144, 1.0009945751278180853,
            1.0004941886041194646, 1.0002460865533080483, 1.0001227133475784891,
            1.0000612481350587048, 1.0000305882363070205, 1.0000152822594086519
        };
        for (std::size_t i = 0; i < 15; ++i) v[i] = head[i];
        for (int n = 17; n < 60; ++n) {
            double sum = 1.0;
            for (int k = 2; k <= 32; ++k) {
                sum += std::pow(static_cast<double>(k), -n);
            }
            v[static_cast<std::size_t>(n - 2)] = sum;
        }
        return v;
    }();
    return values;
}

}  // namespace detail

// Forward declarations for internal mutual calls.
inline double function(double x);
inline double log_gamma(double z);
inline double digamma(double X);
inline double lower_incomplete(double a, double x);
inline double upper_incomplete(double a, double x);

// Stirling's approximation to Gamma(x). Ported from Gamma.Stirling(double).
inline double stirling(double x) {
    constexpr double kMaxStir = 143.01608;
    double w = 1.0 / x;
    double y = std::exp(x);
    w = 1.0 + w * detail::polynomial_rev(detail::kStir, w, 4);
    if (x > kMaxStir) {
        double v = std::pow(x, 0.5 * x - 0.25);
        if ((std::isinf(v) && v > 0.0) && (std::isinf(y) && y > 0.0)) {
            y = std::numeric_limits<double>::infinity();
        } else {
            y = v * (v / y);
        }
    } else {
        y = std::pow(x, x - 0.5) / y;
    }
    return kSqrt2PI * y * w;
}

// The Gamma function (Cephes). Ported from Gamma.Function(double) @ f97fb00.
inline double function(double x) {
    double p;
    double z;
    double q = std::fabs(x);

    if (q > 33.0) {
        if (x < 0.0) {
            p = std::floor(q);
            if (p == q) throw std::overflow_error("gamma overflow");
            z = q - p;
            if (z > 0.5) {
                p += 1.0;
                z = q - p;
            }
            z = q * std::sin(kPi * z);
            if (z == 0.0) throw std::overflow_error("gamma overflow");
            z = std::fabs(z);
            z = kPi / (z * stirling(q));
            return -z;
        }
        return stirling(x);
    }

    z = 1.0;
    while (x >= 3.0) {
        x -= 1.0;
        z *= x;
    }
    while (x < 0.0) {
        if (x == 0.0) throw std::runtime_error("gamma singularity");
        if (x > -1.0E-9) return z / ((1.0 + kEuler * x) * x);
        z /= x;
        x += 1.0;
    }
    while (x < 2.0) {
        if (x == 0.0) throw std::runtime_error("gamma singularity");
        if (x < 1.0E-9) return z / ((1.0 + kEuler * x) * x);
        z /= x;
        x += 1.0;
    }
    if (x == 2.0) return z;

    x -= 2.0;
    p = detail::polynomial_rev(detail::kGammaP, x, 6);
    q = detail::polynomial_rev(detail::kGammaQ, x, 7);
    return z * p / q;
}

// Lanczos approximation of the Gamma function. Ported from Gamma.Lanczos(double).
inline double lanczos(double x) {
    constexpr int g = 7;
    if (x < 0.5) {
        return kPi / (std::sin(kPi * x) * function(1.0 - x));
    }
    x -= 1.0;
    double y = detail::kLanczosP[0];
    for (int i = 1; i < g + 2; ++i) y += detail::kLanczosP[i] / (x + i);
    double t = x + g + 0.5;
    return kSqrt2PI * std::pow(t, x + 0.5) * std::exp(-t) * y;
}

// Digamma function psi(x), algorithm AS 103. Ported from Gamma.Digamma(double).
inline double digamma(double X) {
    constexpr double kSmall = 0.000000001;
    constexpr double kCrit = 13.0;
    constexpr double C1 = 0.083333333333333329;
    constexpr double C2 = -0.0083333333333333332;
    constexpr double C3 = 0.003968253968253968;
    constexpr double C4 = -0.0041666666666666666;
    constexpr double C5 = 0.007575757575757576;
    constexpr double C6 = -0.021092796092796094;
    constexpr double C7 = 0.083333333333333329;
    constexpr double D1 = -0.57721566490153287;
    if (X <= 0.0) throw std::out_of_range("digamma: X must be > 0");
    double dg = 0.0;
    if (X > kSmall) {
        double Y = X;
        while (Y < kCrit) {
            dg -= 1.0 / Y;
            Y += 1.0;
        }
        dg += std::log(Y) - 0.5 / Y;
        Y = 1.0 / (Y * Y);
        double sum = ((((((C7 * Y + C6) * Y + C5) * Y + C4) * Y + C3) * Y + C2) * Y + C1) * Y;
        dg -= sum;
    } else {
        dg = D1 - 1.0 / X;
    }
    return dg;
}

// Trigamma function psi'(x) with shift threshold B = 20 and exact B2..B14.
// Ported from Gamma.Trigamma(double) @ f97fb00.
inline double trigamma(double X) {
    constexpr double B = 20.0;
    constexpr double B2 = 1.0 / 6.0;
    constexpr double B4 = -1.0 / 30.0;
    constexpr double B6 = 1.0 / 42.0;
    constexpr double B8 = -1.0 / 30.0;
    constexpr double B10 = 5.0 / 66.0;
    constexpr double B12 = -691.0 / 2730.0;
    constexpr double B14 = 7.0 / 6.0;
    if (X <= 0.0) throw std::out_of_range("trigamma: X must be > 0");

    int n = X < B ? static_cast<int>(std::ceil(B - X)) : 0;
    double Z = X + n;
    double Y = 1.0 / (Z * Z);
    double S = Y * (B2 + Y * (B4 + Y * (B6 + Y * (B8 + Y * (B10 + Y * (B12 + Y * B14))))));
    double result = (1.0 + 0.5 / Z + S) / Z;
    for (int k = n - 1; k >= 0; --k) {
        double t = X + k;
        result += 1.0 / (t * t);
    }
    return result;
}

// Natural logarithm of |Gamma(z)| via Cody-Hillstrom SPECFUN DLGAMA.
// Ported from Gamma.LogGamma(double) @ f97fb00.
inline double log_gamma(double z) {
    constexpr double kLnPi = 1.1447298858494001741434273513530587116472948129153;

    if (std::isnan(z)) return std::numeric_limits<double>::quiet_NaN();
    if (std::isinf(z) && z > 0.0) return std::numeric_limits<double>::infinity();

    if (z <= 0.0) {
        double d = std::fabs(z - std::round(z));
        if (d == 0.0) return std::numeric_limits<double>::infinity();
        return kLnPi - std::log(std::sin(kPi * d)) - log_gamma(1.0 - z);
    }

    if (z <= 2.0 * kDoubleMachineEpsilon) {
        return -std::log(z);
    }
    if (z <= 1.5) {
        double corr = 0.0;
        double corr_residual = 0.0;
        double xm1 = z - 1.0;
        if (z < 0.6796875) {
            double log_z = std::log(z);
            double exp_log_z = std::exp(log_z);
            corr = -log_z;
            corr_residual = -(z - exp_log_z) / exp_log_z;
            xm1 = z;
        }
        if (z <= 0.5 || z >= 0.6796875) {
            return corr +
                   (corr_residual +
                    xm1 * (detail::kLogGammaD1 +
                           xm1 * (evaluate_polynomial_rev(detail::kLogGammaP1, 8, xm1) /
                                  evaluate_polynomial_rev_1(detail::kLogGammaQ1, 8, xm1))));
        }
        double xm2 = z - 1.0;
        return corr +
               (corr_residual +
                xm2 * (detail::kLogGammaD2 +
                       xm2 * (evaluate_polynomial_rev(detail::kLogGammaP2, 8, xm2) /
                              evaluate_polynomial_rev_1(detail::kLogGammaQ2, 8, xm2))));
    }
    if (z <= 4.0) {
        double xm2 = z - 2.0;
        return xm2 * (detail::kLogGammaD2 +
                      xm2 * (evaluate_polynomial_rev(detail::kLogGammaP2, 8, xm2) /
                             evaluate_polynomial_rev_1(detail::kLogGammaQ2, 8, xm2)));
    }
    if (z <= 12.0) {
        double xm4 = z - 4.0;
        return detail::kLogGammaD4 +
               xm4 * (evaluate_polynomial_rev(detail::kLogGammaP4, 8, xm4) /
                      evaluate_polynomial_rev(detail::kLogGammaQ4, 9, xm4));
    }

    double res = 0.0;
    if (z <= 2.25E76) {
        res = evaluate_polynomial_rev(detail::kLogGammaStirling, 7, 1.0 / (z * z));
    }
    double lnz = std::log(z);
    res = res / z + kLogSqrt2PI - 0.5 * lnz;
    return res + z * (lnz - 1.0);
}

// Returns Gamma(x) / Gamma(x + 1/2) for x > 0 without subtracting large log-gamma values.
// Ported from internal Gamma.RatioHalf(double).
inline double ratio_half(double x) {
    if (x < 1.0) return function(x) / function(x + 0.5);
    return std::exp(beta::log_function(x, 0.5) - log_gamma(0.5));
}

// Returns ln Gamma(x + c) - ln Gamma(x) for x > 0 and x + c > 0 without cancellation.
// Ported from internal Gamma.LogGammaDifference(double, double).
inline double log_gamma_difference(double x, double c) {
    double low = std::min(x, x + c);
    if (!(low > 0.0) || !is_finite(x) || !is_finite(c)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (c == 0.0) return 0.0;
    double sum = 0.0;
    while (low < 8.0) {
        double ratio = c / x;
        sum += std::fabs(ratio) < 0.5 ? log1p(ratio) : std::log((x + c) / x);
        x += 1.0;
        low += 1.0;
    }
    return c > 0.0 ? -sum - beta::log_gamma_ratio(c, x) : -sum + beta::log_gamma_ratio(-c, x + c);
}

// Returns ln Gamma(1 + a) without rounding 1 + a for a > -1.
// Ported from internal Gamma.LogGammaOnePlus(double).
inline double log_gamma_one_plus(double a) {
    if (a > 0.5 || a < -0.3203125) return log_gamma(a + 1.0);
    return a * (detail::kLogGammaD1 +
                a * (evaluate_polynomial_rev(detail::kLogGammaP1, 8, a) /
                     evaluate_polynomial_rev_1(detail::kLogGammaQ1, 8, a)));
}

// Returns Riemann zeta(n) for integer n >= 2 (used by GEV small-shape moments).
// Ported from internal Gamma.ZetaInteger(int).
inline double zeta_integer(int n) {
    if (n < 2) throw std::out_of_range("zeta_integer: n must be at least 2");
    if (n < 60) return detail::integer_zeta_values()[static_cast<std::size_t>(n - 2)];
    double sum = 1.0;
    for (int k = 2; k <= 32; ++k) {
        sum += std::pow(static_cast<double>(k), -n);
    }
    return sum;
}

// Returns the Stirling series remainder ln Gamma(a) - ((a - 1/2) ln a - a + ln sqrt(2*pi))
// through the a^(-11) term. Ported from internal Gamma.StirlingRemainder(double).
inline double stirling_remainder(double a) {
    double r = 1.0 / a;
    double r2 = r * r;
    return r * (1.0 / 12.0 +
                r2 * (-1.0 / 360.0 +
                      r2 * (1.0 / 1260.0 +
                            r2 * (-1.0 / 1680.0 + r2 * (1.0 / 1188.0 - r2 * 691.0 / 360360.0)))));
}

// Returns ln(x^a e^(-x) / Gamma(a)) for finite positive a and x without cancellation.
// Ported from internal Gamma.LogIncompleteFactor(double, double).
inline double log_incomplete_factor(double a, double x) {
    if (a <= detail::kIncompleteDirectShape) {
        double gamma_val = function(a);
        double log_factor = a * std::log(x) - x - std::log(gamma_val);
        if (x < 700.0 && log_factor > -700.0 && std::fabs(a * std::log(x)) < 700.0) {
            return std::log(std::pow(x, a) * std::exp(-x) / gamma_val);
        }
        return log_factor;
    }
    double delta = (x - a) / a;
    double deviance =
        x < 0.5 * a ? a * std::log(x / a) + (a - x) : a * log1p_minus_x(delta);
    return deviance + 0.5 * std::log(a) - kLogSqrt2PI - stirling_remainder(a);
}

// Returns ln Q(a, x) from the small-x power series of Q, plus its shape derivative d/da ln Q(a, x).
// Ported from internal Gamma.LogSmallUpperIncomplete(double, double, out double).
inline double log_small_upper_incomplete(double a, double x, double& derivative) {
    double sum = 0.0;
    double dsum = 0.0;
    double power = 1.0;
    for (int n = 1; n <= 1000; ++n) {
        power *= -x / static_cast<double>(n);
        double term = power / (a + n);
        sum += term;
        dsum -= term / (a + n);
        if (std::fabs(term) < std::fabs(sum) * 2E-16) break;
    }
    double logx = std::log(x);
    double u = a * logx - log_gamma_one_plus(a);
    double leading = std::exp(u);
    double factor = a * leading;
    double q = -expm1(u) - factor * sum;
    double du = logx - digamma(a + 1.0);
    derivative = (-leading * du - factor * (du * sum + dsum) - leading * sum) / q;
    return std::log(q);
}

inline double log_small_upper_incomplete(double a, double x) {
    double unused = 0.0;
    return log_small_upper_incomplete(a, x, unused);
}

namespace detail {

inline bool use_temme(double a, double x) {
    if (!(a > kIncompleteDirectShape)) return false;
    double delta = std::fabs(x - a) / a;
    return (a < 200.0 && delta < 0.3) || (a >= 200.0 && delta < 4.5 / std::sqrt(a)) ||
           (a >= kTemmeWideShape && delta < 0.1);
}

inline double incomplete_factor(double a, double x) {
    if (a <= kIncompleteDirectShape) {
        double gamma_val = function(a);
        double log_factor = a * std::log(x) - x - std::log(gamma_val);
        if (x < 700.0 && log_factor > -700.0 && std::fabs(a * std::log(x)) < 700.0) {
            return std::pow(x, a) * std::exp(-x) / gamma_val;
        }
        return std::exp(log_factor);
    }
    double delta = (x - a) / a;
    double deviance =
        x < 0.5 * a ? a * std::log(x / a) + (a - x) : a * log1p_minus_x(delta);
    return std::exp(deviance + 0.5 * std::log(a) - kLogSqrt2PI - stirling_remainder(a));
}

inline double log_incomplete_factor_shape_derivative(double a, double x) {
    if (a < 16.0) return std::log(x) - digamma(a);
    double inverse = 1.0 / a;
    double square = inverse * inverse;
    double residual =
        0.5 * inverse +
        square * (1.0 / 12.0 - square * (1.0 / 120.0 - square * (1.0 / 252.0 - square / 240.0)));
    double delta = (x - a) / a;
    return (std::fabs(delta) < 0.25 ? log1p(delta) : std::log(x) - std::log(a)) + residual;
}

inline double incomplete_series_sum(double a, double x) {
    double r = a;
    double c = 1.0;
    double sum = 1.0;
    for (int n = 0; n < 1000000; ++n) {
        r += 1.0;
        c *= x / r;
        sum += c;
        if (c <= sum * kDoubleMachineEpsilon) return sum;
    }
    throw std::runtime_error("incomplete gamma series did not converge");
}

inline double incomplete_series_sum(double a, double x, double& derivative) {
    double r = a;
    double c = 1.0;
    double dc = 0.0;
    double sum = 1.0;
    double dsum = 0.0;
    double value = std::numeric_limits<double>::quiet_NaN();
    for (int n = 0; n < 1000000; ++n) {
        r += 1.0;
        double ratio = x / r;
        dc = dc * ratio - c * ratio / r;
        c *= ratio;
        dsum += dc;
        if (std::isnan(value)) {
            sum += c;
            if (c <= sum * kDoubleMachineEpsilon) value = sum;
        }
        if (!std::isnan(value) && std::fabs(dc) <= std::fabs(dsum) * kDoubleMachineEpsilon) {
            derivative = dsum;
            return value;
        }
    }
    throw std::runtime_error("incomplete gamma series did not converge");
}

inline double incomplete_series(double a, double x) {
    double factor = incomplete_factor(a, x);
    if (factor == 0.0) return 0.0;
    return incomplete_series_sum(a, x) * factor / a;
}

inline double incomplete_continued_fraction_sum(double a, double x) {
    constexpr double kTiny = 1E-300;
    double b = x + 1.0 - a;
    double c = 1.0 / kTiny;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i < 1000000; ++i) {
        double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < kTiny) d = kTiny;
        c = b + an / c;
        if (std::fabs(c) < kTiny) c = kTiny;
        d = 1.0 / d;
        double delta = d * c;
        h *= delta;
        if (std::fabs(delta - 1.0) <= kDoubleMachineEpsilon) return h;
    }
    throw std::runtime_error("incomplete gamma continued fraction did not converge");
}

inline double incomplete_continued_fraction_sum(double a, double x, double& derivative) {
    constexpr double kTiny = 1E-300;
    double b = x + 1.0 - a;
    double c = 1.0 / kTiny;
    double dc = 0.0;
    double d = 1.0 / b;
    double dd = d * d;
    double h = d;
    double dh = dd;
    double value = std::numeric_limits<double>::quiet_NaN();
    for (int i = 1; i < 1000000; ++i) {
        double id = static_cast<double>(i);
        double an = -id * (id - a);
        b += 2.0;
        double ddenominator = id * d + an * dd - 1.0;
        d = an * d + b;
        if (std::fabs(d) < kTiny) d = kTiny;
        dc = -1.0 + id / c - an * dc / (c * c);
        c = b + an / c;
        if (std::fabs(c) < kTiny) c = kTiny;
        d = 1.0 / d;
        dd = -ddenominator * d * d;
        double delta = d * c;
        double ddelta = dd * c + d * dc;
        dh = dh * delta + h * ddelta;
        h *= delta;
        if (std::isnan(value) && std::fabs(delta - 1.0) <= kDoubleMachineEpsilon) value = h;
        if (!std::isnan(value) && std::fabs(ddelta) <= kDoubleMachineEpsilon) {
            derivative = dh;
            return value;
        }
    }
    throw std::runtime_error("incomplete gamma continued fraction did not converge");
}

inline double incomplete_continued_fraction(double a, double x) {
    double factor = incomplete_factor(a, x);
    if (factor == 0.0) return 0.0;
    return factor * incomplete_continued_fraction_sum(a, x);
}

inline double temme_eta(double a, double x) {
    double sigma = (x - a) / a;
    if (sigma == 0.0) return 0.0;
    double sign = sigma > 0.0 ? 1.0 : -1.0;
    return sign * std::sqrt(-2.0 * log1p_minus_x(sigma));
}

inline double temme_sum(double a, double eta) {
    double sum = 0.0;
    double inverse_power = 1.0;
    for (int k = 0; k < 20; ++k) {
        const double* row = kTemmeCoefficients[k];
        double ck = 0.0;
        for (int n = 24; n >= 0; --n) ck = ck * eta + row[n];
        double term = ck * inverse_power;
        sum += term;
        if (std::fabs(term) <= kDoubleMachineEpsilon * std::fabs(sum)) break;
        inverse_power /= a;
    }
    return sum;
}

inline double incomplete_temme(double a, double x, bool upper) {
    double eta = temme_eta(a, x);
    double sum = temme_sum(a, eta);
    double sign = upper ? 1.0 : -1.0;
    double r = std::exp(-0.5 * a * eta * eta) * sum / std::sqrt(2.0 * kPi * a);
    return 0.5 * erf::erfc(sign * eta * std::sqrt(0.5 * a)) + sign * r;
}

inline double log_incomplete_temme(double a, double x, bool upper) {
    double eta = temme_eta(a, x);
    double sum = temme_sum(a, eta);
    double z = eta * std::sqrt(a);
    double normal = normal_log_cdf(upper ? -z : z);
    double log_density = -(0.5 * z) * z - kLogSqrt2PI;
    double correction =
        (upper ? 1.0 : -1.0) * sum * std::exp(log_density - 0.5 * std::log(a) - normal);
    return normal + log1p(correction);
}

inline double log_incomplete_temme(double a, double x, bool upper, double& shape_derivative) {
    double eta = temme_eta(a, x);
    double sum = 0.0;
    double sum_eta = 0.0;
    double sum_a = 0.0;
    double inverse_power = 1.0;
    bool converged = false;
    for (int k = 0; k < 20; ++k) {
        const double* row = kTemmeCoefficients[k];
        double ck = 0.0;
        double dck = 0.0;
        for (int n = 24; n >= 0; --n) {
            dck = dck * eta + ck;
            ck = ck * eta + row[n];
        }
        double term = ck * inverse_power;
        double term_eta = dck * inverse_power;
        double term_a = -static_cast<double>(k) * term / a;
        if (!converged) {
            sum += term;
            if (std::fabs(term) <= kDoubleMachineEpsilon * std::fabs(sum)) converged = true;
        }
        sum_eta += term_eta;
        sum_a += term_a;
        if (converged && std::fabs(term_eta) <= kDoubleMachineEpsilon * std::fabs(sum_eta) &&
            std::fabs(term_a) <= kDoubleMachineEpsilon * std::fabs(sum_a)) {
            break;
        }
        inverse_power /= a;
    }

    double root = std::sqrt(a);
    double z = eta * root;
    double normal = normal_log_cdf(upper ? -z : z);
    double log_density = -(0.5 * z) * z - kLogSqrt2PI;
    double correction =
        (upper ? 1.0 : -1.0) * sum * std::exp(log_density - 0.5 * std::log(a) - normal);
    double log_val = normal + log1p(correction);

    double delta = (x - a) / a;
    double eta_derivative = delta == 0.0 ? -1.0 / a : -delta / eta / a;
    double z_derivative = eta / (2.0 * root) + root * eta_derivative;
    double correction_derivative =
        (sum_eta * eta_derivative + sum_a - (z * z_derivative + 0.5 / a) * sum) / root;
    shape_derivative =
        std::exp(log_density - log_val) *
        (upper ? -z_derivative + correction_derivative : z_derivative - correction_derivative);
    return log_val;
}

inline double incomplete_ratio(double a, double x, bool upper) {
    if (use_temme(a, x)) return incomplete_temme(a, x, upper);

    if (x > 1.1) {
        if (x < a) {
            double p = incomplete_series(a, x);
            return upper ? 1.0 - p : p;
        }
        double q = incomplete_continued_fraction(a, x);
        return upper ? q : 1.0 - q;
    }

    bool q_series = x <= 0.5 ? -0.4 / std::log(x) >= a : x * 1.1 >= a;
    if (q_series) {
        double q = std::exp(log_small_upper_incomplete(a, x));
        return upper ? q : 1.0 - q;
    }
    double ps = incomplete_series(a, x);
    return upper ? 1.0 - ps : ps;
}

inline double wilson_hilferty(double a, double z, double fallback) {
    double w = 1.0 - 1.0 / (9.0 * a) + z / (3.0 * std::sqrt(a));
    return w > 0.0 ? a * w * w * w : fallback;
}

inline double small_shape_start(double a, double lower, double complement) {
    double s = 1.0 - a * (0.253 + a * 0.12);
    return lower < s ? std::pow(lower / s, 1.0 / a) : 1.0 - std::log(complement / (1.0 - s));
}

}  // namespace detail

// Returns ln P(a, x) or ln Q(a, x) for finite positive a and x, including tails below the
// binary64 range. Ported from internal Gamma.LogIncompleteRatio(double, double, bool).
inline double log_incomplete_ratio(double a, double x, bool upper) {
    if (detail::use_temme(a, x)) return detail::log_incomplete_temme(a, x, upper);

    if (x > 1.1) {
        if (x < a) {
            double log_p =
                log_incomplete_factor(a, x) + std::log(detail::incomplete_series_sum(a, x)) -
                std::log(a);
            return upper ? log1mexp(log_p) : log_p;
        }
        double log_q =
            log_incomplete_factor(a, x) + std::log(detail::incomplete_continued_fraction_sum(a, x));
        return upper ? log_q : log1mexp(log_q);
    }

    bool q_series = x <= 0.5 ? -0.4 / std::log(x) >= a : x * 1.1 >= a;
    if (q_series) {
        double log_q = log_small_upper_incomplete(a, x);
        return upper ? log_q : log1mexp(log_q);
    }
    double log_p =
        log_incomplete_factor(a, x) + std::log(detail::incomplete_series_sum(a, x)) - std::log(a);
    return upper ? log1mexp(log_p) : log_p;
}

// Returns ln P(a, x) or ln Q(a, x) and its shape derivative d/da at fixed x.
// Ported from internal Gamma.LogIncompleteRatio(double, double, bool, out double).
inline double log_incomplete_ratio(double a, double x, bool upper, double& shape_derivative) {
    if (detail::use_temme(a, x)) {
        return detail::log_incomplete_temme(a, x, upper, shape_derivative);
    }

    double log_val;
    double derivative;
    bool lower_computed;
    if (x > 1.1 && x >= a) {
        double fraction_derivative = 0.0;
        double fraction = detail::incomplete_continued_fraction_sum(a, x, fraction_derivative);
        log_val = log_incomplete_factor(a, x) + std::log(fraction);
        derivative =
            detail::log_incomplete_factor_shape_derivative(a, x) + fraction_derivative / fraction;
        lower_computed = false;
    } else if (x <= 1.1 && (x <= 0.5 ? -0.4 / std::log(x) >= a : x * 1.1 >= a)) {
        log_val = log_small_upper_incomplete(a, x, derivative);
        lower_computed = false;
    } else {
        double sum_derivative = 0.0;
        double sum = detail::incomplete_series_sum(a, x, sum_derivative);
        log_val = log_incomplete_factor(a, x) + std::log(sum) - std::log(a);
        derivative = detail::log_incomplete_factor_shape_derivative(a, x) + sum_derivative / sum -
                     1.0 / a;
        lower_computed = true;
    }

    if (upper != lower_computed) {
        shape_derivative = derivative;
        return log_val;
    }
    double complement = log1mexp(log_val);
    shape_derivative = -derivative * std::exp(log_val - complement);
    return complement;
}

// Regularized lower incomplete gamma P(a, x). Ported from Gamma.LowerIncomplete(double, double).
inline double lower_incomplete(double a, double x) {
    if (a < 0.0) return std::numeric_limits<double>::quiet_NaN();
    if (a == 0.0) return x > 0.0 ? 1.0 : std::numeric_limits<double>::quiet_NaN();
    if (x <= 0.0) return 0.0;
    if (std::isnan(a) || std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
    if (std::isinf(a) && a > 0.0) {
        return (std::isinf(x) && x > 0.0) ? std::numeric_limits<double>::quiet_NaN() : 0.0;
    }
    if (std::isinf(x) && x > 0.0) return 1.0;
    return detail::incomplete_ratio(a, x, false);
}

// Regularized upper incomplete gamma Q(a, x). Ported from Gamma.UpperIncomplete(double, double).
inline double upper_incomplete(double a, double x) {
    if (a < 0.0) return std::numeric_limits<double>::quiet_NaN();
    if (a == 0.0) return x > 0.0 ? 0.0 : std::numeric_limits<double>::quiet_NaN();
    if (x <= 0.0) return 1.0;
    if (std::isnan(a) || std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
    if (std::isinf(a) && a > 0.0) {
        return (std::isinf(x) && x > 0.0) ? std::numeric_limits<double>::quiet_NaN() : 1.0;
    }
    if (std::isinf(x) && x > 0.0) return 0.0;
    return detail::incomplete_ratio(a, x, true);
}

// Regularized lower incomplete gamma in AS 239 argument order (x, alpha).
// Ported from Gamma.Incomplete(double, double) @ f97fb00.
inline double incomplete(double x, double alpha) {
    if (std::isnan(x) || std::isnan(alpha)) return std::numeric_limits<double>::quiet_NaN();
    if (alpha <= 0.0) throw std::out_of_range("incomplete: alpha must be positive");
    if (x < 0.0) throw std::out_of_range("incomplete: x must be non-negative");
    return lower_incomplete(alpha, x);
}

// Inverse regularized incomplete gamma with precomputed ln Gamma(a).
// Ported from internal Gamma.InverseIncompleteRatio(double, double, bool, double).
inline double inverse_incomplete_ratio(double a, double probability, bool upper,
                                       double log_gamma_a) {
    if (std::isnan(a) || std::isnan(probability) || !(a > 0.0) || probability < 0.0 ||
        probability > 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (probability == 0.0) return upper ? std::numeric_limits<double>::infinity() : 0.0;
    if (probability == 1.0) return upper ? 0.0 : std::numeric_limits<double>::infinity();
    if (std::isinf(a) && a > 0.0) return std::numeric_limits<double>::infinity();

    if (probability > 0.5) {
        probability = 1.0 - probability;
        upper = !upper;
    }
    if (a == 1.0) return upper ? -std::log(probability) : -log1p(-probability);

    constexpr double kLn2High = 6.93147180369123816490E-01;
    constexpr double kLn2Low = 1.90821492927058770002E-10;
    constexpr double kMinimumNormal = 2.2250738585072014E-308;
    constexpr double kDenormMin = std::numeric_limits<double>::denorm_min();
    int k = 0;
    double scaled = probability;
    if (scaled < kMinimumNormal) {
        scaled *= 18014398509481984.0;  // 2^54, exact
        k = -54;
    }
    std::uint64_t bits = 0;
    std::memcpy(&bits, &scaled, sizeof(bits));
    k += static_cast<int>((bits >> 52) & 0x7FFULL) - 1023;
    std::uint64_t mbits = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double m = 0.0;
    std::memcpy(&m, &mbits, sizeof(m));
    if (m > kSqrt2) {
        m *= 0.5;
        ++k;
    }
    double log_target_high = static_cast<double>(k) * kLn2High;
    double log_target_low = static_cast<double>(k) * kLn2Low + std::log(m);
    double log_target = log_target_high + log_target_low;

    double x;
    if (!upper) {
        double log_small = (log_target + log_gamma_one_plus(a)) / a;
        if (log_small < -708.0) return std::exp(log_small);
        double small = std::exp(log_small);
        if (small < 0.1 * a)
            x = small;
        else if (a > 1.0)
            x = detail::wilson_hilferty(a, detail::normal_standard_z(probability), small);
        else
            x = detail::small_shape_start(a, probability, 1.0 - probability);
    } else if (log_target < -10.0 && a < -0.1 * log_target) {
        x = std::max(1.0, -log_target - log_gamma_a);
        for (int i = 0; i < 2; ++i) {
            double next = -log_target - log_gamma_a + (a - 1.0) * std::log(x);
            if (next > 0.0) x = next;
        }
    } else if (a > 1.0) {
        x = detail::wilson_hilferty(a, -detail::normal_standard_z(probability), a);
    } else {
        x = detail::small_shape_start(a, 1.0 - probability, probability);
    }

    double lo = 0.0;
    double hi = std::numeric_limits<double>::infinity();
    for (int iteration = 0; iteration < 100; ++iteration) {
        double tail = detail::incomplete_ratio(a, x, upper);
        double log_tail;
        double g;
        if (tail >= kMinimumNormal && probability >= kMinimumNormal) {
            log_tail = std::log(tail);
            g = std::log(tail / probability);
        } else {
            log_tail = log_incomplete_ratio(a, x, upper);
            g = (log_tail - log_target_high) - log_target_low;
        }
        if (g == 0.0) return x;
        if ((g < 0.0) != upper)
            lo = x;
        else
            hi = x;

        double log_density = a <= detail::kIncompleteDirectShape
                                 ? (a - 1.0) * std::log(x) - x - log_gamma_a
                                 : log_incomplete_factor(a, x) - std::log(x);
        double hazard = std::exp(log_density - log_tail);
        double next = std::numeric_limits<double>::quiet_NaN();
        if (hazard > 0.0 && !std::isinf(hazard)) {
            double t = upper ? -g / hazard : g / hazard;
            double curvature = (a - 1.0) / x - 1.0 + (upper ? hazard : -hazard);
            double r = std::max(-1.0, std::min(1.0, t * curvature));
            double step = t / (1.0 - 0.5 * r);
            next = x - step;
            if (std::fabs(step) < 1E-8 * x) return next > lo && next < hi ? next : x;
        }

        if (!(next > lo && next < hi)) {
            if (std::isinf(hi) && hi > 0.0)
                next = 2.0 * x;
            else if (lo > 0.0)
                next = std::sqrt(lo) * std::sqrt(hi);
            else if (hi < 0.5)
                next = std::max(hi * hi, kDenormMin);
            else
                next = 0.5 * hi;
            if (lo == 0.0 && hi == kDenormMin) return 0.0;
            if (next == lo || next == hi) return x;
        }
        x = next;
    }
    return x;
}

// Inverse regularized incomplete gamma computing ln Gamma(a).
// Ported from internal Gamma.InverseIncompleteRatio(double, double, bool).
inline double inverse_incomplete_ratio(double a, double probability, bool upper) {
    return inverse_incomplete_ratio(a, probability, upper, log_gamma(a));
}

// Inverse lower incomplete gamma P^-1(a, y). Ported from Gamma.InverseLowerIncomplete.
inline double inverse_lower_incomplete(double a, double y) {
    return inverse_incomplete_ratio(a, y, false);
}

// Inverse upper incomplete gamma Q^-1(a, y). Ported from Gamma.InverseUpperIncomplete.
inline double inverse_upper_incomplete(double a, double y) {
    return inverse_incomplete_ratio(a, y, true);
}

// Vector overloads (mirroring Gamma.cs #region List Overloads).
inline std::vector<double> stirling(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = stirling(x[i]);
    return r;
}

inline std::vector<double> lanczos(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = lanczos(x[i]);
    return r;
}

inline std::vector<double> function(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = function(x[i]);
    return r;
}

inline std::vector<double> digamma(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = digamma(x[i]);
    return r;
}

inline std::vector<double> trigamma(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = trigamma(x[i]);
    return r;
}

inline std::vector<double> log_gamma(const std::vector<double>& z) {
    std::vector<double> r(z.size());
    for (std::size_t i = 0; i < z.size(); ++i) r[i] = log_gamma(z[i]);
    return r;
}

inline std::vector<double> incomplete(const std::vector<double>& x,
                                      const std::vector<double>& alpha) {
    if (alpha.size() != x.size()) {
        throw std::invalid_argument("incomplete: lists must have the same number of values");
    }
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = incomplete(x[i], alpha[i]);
    return r;
}

inline std::vector<double> upper_incomplete(const std::vector<double>& a,
                                            const std::vector<double>& x) {
    if (x.size() != a.size()) {
        throw std::invalid_argument("upper_incomplete: lists must have the same number of values");
    }
    std::vector<double> r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = upper_incomplete(a[i], x[i]);
    return r;
}

inline std::vector<double> lower_incomplete(const std::vector<double>& a,
                                            const std::vector<double>& x) {
    if (x.size() != a.size()) {
        throw std::invalid_argument("lower_incomplete: lists must have the same number of values");
    }
    std::vector<double> r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = lower_incomplete(a[i], x[i]);
    return r;
}

inline std::vector<double> inverse_lower_incomplete(const std::vector<double>& a,
                                                    const std::vector<double>& y) {
    if (y.size() != a.size()) {
        throw std::invalid_argument(
            "inverse_lower_incomplete: lists must have the same number of values");
    }
    std::vector<double> r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = inverse_lower_incomplete(a[i], y[i]);
    return r;
}

inline std::vector<double> inverse_upper_incomplete(const std::vector<double>& a,
                                                    const std::vector<double>& y) {
    if (y.size() != a.size()) {
        throw std::invalid_argument(
            "inverse_upper_incomplete: lists must have the same number of values");
    }
    std::vector<double> r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = inverse_upper_incomplete(a[i], y[i]);
    return r;
}

}  // namespace corehydro::numerics::math::special

#include "corehydro/numerics/math/special/beta.hpp"
