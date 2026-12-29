// ported from: Numerics/Mathematics/Special Functions/Bessel.cs @ f97fb00
//
// Full double-precision Bessel functions of the first kind (J0, J1, Jn), second kind
// (Y0, Y1, Yn), modified first kind (I0, I1, I0e, I1e, In), and modified second kind
// (K0, K1, Kn), with 50-digit Chebyshev expansions, zero factoring near zeros, Hankel
// asymptotic expansions, Miller/Lentz recurrences, and vector overloads.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/math/special/evaluate.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::math::special::bessel {

namespace detail {

inline constexpr int kIacc = 40;
inline constexpr double kBigno = 1.0e10;
inline constexpr double kBigni = 1.0e-10;
inline constexpr double kHankelThreshold = 25.0;
inline constexpr double kTwoOverPi = 0.63661977236758134;

// Split double-double zeros for J0, J1, Y0, Y1 on [0, 8].
inline constexpr double kJ0Zero1Hi = 2.404825557695773;
inline constexpr double kJ0Zero1Lo = -1.176691651530894E-16;
inline constexpr double kJ0Zero2Hi = 5.520078110286311;
inline constexpr double kJ0Zero2Lo = 8.088597146146722E-17;

inline constexpr double kJ1Zero1Hi = 3.8317059702075125;
inline constexpr double kJ1Zero1Lo = -1.5269184090088067E-16;
inline constexpr double kJ1Zero2Hi = 7.015586669815619;
inline constexpr double kJ1Zero2Lo = -9.414165653410389E-17;

inline constexpr double kY0Zero1Hi = 0.8935769662791675;
inline constexpr double kY0Zero1Lo = 2.6596231539720385E-17;
inline constexpr double kY0Zero2Hi = 3.957678419314858;
inline constexpr double kY0Zero2Lo = -1.0764340697562706E-16;
inline constexpr double kY0Zero3Hi = 7.086051060301773;
inline constexpr double kY0Zero3Lo = -8.835285723085408E-17;

inline constexpr double kY1Zero1Hi = 2.197141326031017;
inline constexpr double kY1Zero1Lo = -4.8259835876454966E-17;
inline constexpr double kY1Zero2Hi = 5.429681040794135;
inline constexpr double kY1Zero2Lo = 4.162514026670377E-16;

// Chebyshev coefficients for exp(-x) I0(x) on [0, 8] (Cephes i0.c, array A).
inline constexpr double kI0eSmall[30] = {
    6.76795274409476084995E-1,  -3.04682672343198398683E-1, 1.71620901522208775349E-1,
    -9.49010970480476444210E-2, 4.93052842396707084878E-2,  -2.37374148058994688156E-2,
    1.05464603945949983183E-2,  -4.32430999505057594430E-3, 1.63947561694133579842E-3,
    -5.76375574538582365885E-4, 1.88502885095841655729E-4,  -5.75419501008210370398E-5,
    1.64484480707288970893E-5,  -4.41673835845875056359E-6, 1.11738753912010371815E-6,
    -2.67079385394061173391E-7, 6.04699502254191894932E-8,  -1.30002500998624804212E-8,
    2.65982372468238665035E-9,  -5.18979560163526290666E-10, 9.67580903537323691224E-11,
    -1.72682629144155570723E-11, 2.95505266312963983461E-12, -4.85644678311192946090E-13,
    7.67618549860493561688E-14, -1.16853328779934516808E-14, 1.71539128555513303061E-15,
    -2.43127984654795469359E-16, 3.33079451882223809783E-17, -4.41534164647933937950E-18
};

// Chebyshev coefficients for exp(-x) sqrt(x) I0(x) on [8, inf) (Cephes i0.c, array B).
inline constexpr double kI0eLarge[25] = {
    8.04490411014108831608E-1,  3.36911647825569408990E-3,  6.88975834691682398426E-5,
    2.89137052083475648297E-6,  2.04891858946906374183E-7,  2.26666899049817806459E-8,
    3.39623202570838634515E-9,  4.94060238822496958910E-10, 1.18891471078464383424E-11,
    -3.14991652796324136454E-11, -1.32158118404477131188E-11, -1.79417853150680611778E-12,
    7.18012445138366623367E-13, 3.85277838274214270114E-13, 1.54008621752140982691E-14,
    -4.15056934728722208663E-14, -9.55484669882830764870E-15, 3.81168066935262242075E-15,
    1.77256013305652638360E-15, -3.42548561967721913462E-16, -2.82762398051658348494E-16,
    3.46122286769746109310E-17, 4.46562142029675999901E-17, -4.83050448594418207126E-18,
    -7.23318048787475395456E-18
};

// Chebyshev coefficients for exp(-x) I1(x) / x on [0, 8] (Cephes i1.c, array A).
inline constexpr double kI1eSmall[29] = {
    2.52587186443633654823E-1,  -1.76416518357834055153E-1, 1.02643658689847095384E-1,
    -5.29459812080949914269E-2, 2.47264490306265168283E-2,  -1.05640848946261981558E-2,
    4.15642294431288815669E-3,  -1.51357245063125314899E-3, 5.12285956168575772895E-4,
    -1.61760815825896745588E-4, 4.78156510755005422638E-5,  -1.32731636560394358279E-5,
    3.47025130813767847674E-6,  -8.56872026469545474066E-7, 2.00329475355213526229E-7,
    -4.44505912879632808065E-8, 9.38153738649577178388E-9,  -1.88724975172282928790E-9,
    3.62559028155211703701E-10, -6.66348972350202774223E-11, 1.17361862988909016308E-11,
    -1.98397439776494371520E-12, 3.22379336594557470981E-13, -5.04218550472791168711E-14,
    7.60068429473540693410E-15, -1.10559694773538630805E-15, 1.55363195773620046921E-16,
    -2.11142121435816608115E-17, 2.77791411276104639959E-18
};

// Chebyshev coefficients for exp(-x) sqrt(x) I1(x) on [8, inf) (Cephes i1.c, array B).
inline constexpr double kI1eLarge[25] = {
    7.78576235018280120474E-1,  -9.76109749136146840777E-3, -1.10588938762623716291E-4,
    -3.88256480887769039346E-6, -2.51223623787020892529E-7, -2.63146884688951950684E-8,
    -3.83538038596423702205E-9, -5.58974346219658380687E-10, -1.89749581235054123450E-11,
    3.25260358301548823856E-11, 1.41258074366137813316E-11, 2.03562854414708950722E-12,
    -7.19855177624590851209E-13, -4.08355111109219731823E-13, -2.10154184277266431302E-14,
    4.27244001671195135429E-14, 1.04202769841288027642E-14, -3.81440307243700780478E-15,
    -1.88035477551078244854E-15, 3.30820231092092828324E-16, 2.96262899764595013876E-16,
    -3.20952592199342395980E-17, -4.65030536848935832153E-17, 4.41434832307170791151E-18,
    7.51729631084210481353E-18
};

// J0(x) / ((x^2 - j0,1^2)(x^2 - j0,2^2)) in z = x^2 on [0, 64].
inline constexpr double kJ0Small[15] = {
    0.003980711000320297,    -0.002620939138497025,   0.0008687721472062577,
    -0.00017040584951557357, 2.204908639454817E-05,   -2.0248894980012834E-06,
    1.3898025173428905E-07,  -7.406701254344167E-09,  3.1559927583611334E-10,
    -1.1003860827939697E-11, 3.1989232970233477E-13,  -7.875041254709154E-15,
    1.6632588015211278E-16,  -3.0475993756698376E-18, 4.8912290055811176E-20
};

// J1(x) / (x (x^2 - j1,1^2)(x^2 - j1,2^2)) in z = x^2 on [0, 64].
inline constexpr double kJ1Small[15] = {
    0.0005579141977522621,   -0.0003115684036643562,  8.553646588540538E-05,
    -1.4149356425623485E-05, 1.576470099225889E-06,   -1.269075502369425E-07,
    7.747614077073057E-09,   -3.716577146675772E-10,  1.4395417669312554E-11,
    -4.60007822413452E-13,   1.2341465589619718E-14,  -2.8205466239524856E-16,
    5.558821065951572E-18,   -9.546930865755219E-20,  1.4418291781315051E-21
};

// Y0(x) - (2/pi) ln(x) J0(x) in z = x^2 on [0, 0.25].
inline constexpr double kY0Log[7] = {
    -0.1039553136934708,    0.02170236926617634,    -0.00012400802744650475,
    2.6068033752962025E-07, -2.877948821859841E-10, 1.9647455203887995E-13,
    -9.127739625832616E-17
};

// Y0(x) / (x - y0,1) on [0.5, 1.5].
inline constexpr double kY0Zero1[30] = {
    1.7064582474256436,      -0.24289162163307515,    0.02529773907170474,
    -0.0061511838930721095,  0.001442379524001996,    -0.0003231933673867555,
    7.450008557158439E-05,   -1.7531902451562595E-05, 4.185154006441054E-06,
    -1.010751529886327E-06,  2.46458968028983E-07,    -6.057902497774891E-08,
    1.499139309290079E-08,   -3.731479995658509E-09,  9.334707144988312E-10,
    -2.345444132620023E-10,  5.915988768647463E-11,   -1.497333187899378E-11,
    3.801363955830564E-12,   -9.67732674294546E-13,   2.4697376011228824E-13,
    -6.317221253288305E-14,  1.6191786126889323E-14,  -4.157969341537637E-15,
    1.0695947958980984E-15,  -2.755815382404065E-16,  7.11085386178469E-17,
    -1.8373325763192018E-17, 4.753424873541765E-18,   -1.2312350823963516E-18
};

// Y0(x) on [1.5, 3].
inline constexpr double kY0Mid[23] = {
    0.8991279610481316,      -0.0072251978939073735,  -0.07020068643706694,
    0.004410992111554405,    0.0002932436587864384,   1.3924633463273487E-05,
    -6.958599639988895E-06,  8.063758963881566E-07,   -1.0943386372417973E-07,
    1.744087303008207E-08,   -2.73757633923206E-09,   4.2860069489262145E-10,
    -6.766764218521532E-11,  1.0752413845846688E-11,  -1.7173941476264612E-12,
    2.7556392294753683E-13,  -4.4395740282392144E-14, 7.178473295041094E-15,
    -1.1644728006474257E-15, 1.8944870635738637E-16,  -3.0902751336250493E-17,
    5.0528956206889594E-18,  -8.279979584278538E-19
};

// Y0(x) / (x - y0,2) on [3, 5.5].
inline constexpr double kY0Zero2[21] = {
    -0.6886043790410038,     0.09089304683356025,     0.038022895048569844,
    -0.004245463228750419,   -0.0005323017083957325,  4.962228357728892E-05,
    4.691432667256341E-06,   -4.131964775294702E-07,  -1.1484541798716266E-08,
    3.0928640440108364E-10,  2.2118553460788837E-10,  -2.633701414837581E-11,
    2.98087307134756E-12,    -4.3097295090885396E-13, 6.231203852035348E-14,
    -8.812518466205934E-15,  1.2507999699440095E-15,  -1.7835333897144863E-16,
    2.5493866690739737E-17,  -3.652086093952828E-18,  5.242853413923317E-19
};

// Y0(x) / (x - y0,3) on [5.5, 8].
inline constexpr double kY0Zero3[17] = {
    0.5296440696721009,      0.01517732810674114,     -0.03618847560068274,
    9.288480506124671E-05,   0.0006762432410947991,   -7.631168798553423E-06,
    -5.773053117312353E-06,  7.47985919873368E-08,    2.900442850206552E-08,
    -3.9291184116249246E-10, -9.446769451172849E-11,  1.1680346125267796E-12,
    2.277031977771271E-13,   -3.2058214322535506E-15, -3.4690235689913347E-16,
    8.307611094390935E-19,   8.548377883989016E-19
};

// (Y1(x) - (2/pi)(ln(x) J1(x) - 1/x)) / x in z = x^2 on [0, 2.25].
inline constexpr double kY1Log[9] = {
    -0.28055418641072555,    0.05403326126873243,     -0.0017225901354540915,
    2.3956137315801513E-05,  -1.8893203495591734E-07, 9.638814729253337E-10,
    -3.448274919187277E-12,  9.138761360821853E-15,   -1.8673559354499098E-17
};

// Y1(x) / (x - y1,1) on [1.5, 3.5].
inline constexpr double kY1Zero1[27] = {
    0.9335979448957102,      -0.13825807742548832,    -0.014353805147792643,
    7.657866298969309E-05,   0.0006677202885425471,   -0.00010938293859302674,
    1.860782644365838E-05,   -4.113077401751908E-06,  8.83828033983229E-07,
    -1.8505988241531371E-07, 3.87643296680694E-08,    -8.121444873930584E-09,
    1.699970944961634E-09,   -3.556098188198514E-10,  7.43562864479522E-11,
    -1.5542381724315902E-11, 3.2479206876871926E-12,  -6.785866442626836E-13,
    1.4175397281607625E-13,  -2.9607984767732935E-14, 6.1835321903082136E-15,
    -1.2912987820633445E-15, 2.696408148566485E-16,   -5.630129935672028E-17,
    1.1755178288076227E-17,  -2.4542645695332483E-18, 5.123864317192076E-19
};

// Y1(x) / (x - y1,2) on [3.5, 8].
inline constexpr double kY1Zero2[25] = {
    -0.4520525274382522,     0.0903467035205593,      0.09395085473448606,
    -0.015493318422092322,   -0.005092916759693723,   0.0007001087578538037,
    0.0001390897220923952,   -1.6947654678076103E-05, -2.0323356852794283E-06,
    2.047987384297512E-07,   2.7304818500930765E-08,  -3.159090049366525E-09,
    4.29713547384621E-11,    -2.868404405873767E-11,  9.80574970899084E-12,
    -1.89522068070456E-12,   3.69220900540239E-13,    -7.615029127595644E-14,
    1.56596638527455E-14,    -3.2009908285096767E-15, 6.541475128490997E-16,
    -1.3367935946684902E-16, 2.7308293843618197E-17,  -5.576827410389544E-18,
    1.1386041563580327E-18
};

// Hankel's P0(x) in u = 8/x on [8, 25].
inline constexpr double kP0Mid[13] = {
    1.9989337250663841,      -0.00048106486454967687, -5.957179199746459E-05,
    5.999912872020045E-07,   2.783056959969125E-08,   -1.363509943981793E-09,
    -1.8653701506557085E-12, 3.3835667650797142E-12,  -1.7970762324282873E-13,
    -1.4235537018948742E-15, 9.392644877101111E-16,   -7.208382592343428E-17,
    1.0358205209104134E-18
};

// Hankel's Q0(x) / u in u = 8/x on [8, 25].
inline constexpr double kQ0Mid[15] = {
    -0.03111323728974103,    6.125509272453135E-05,   7.315586031435822E-06,
    -1.4062095683918164E-07, -5.40790575850404E-09,   4.2963779389537513E-10,
    -4.832309037010757E-12,  -1.1397631791404546E-12, 9.22602912859179E-14,
    -1.3741509207543389E-15, -3.990247056333184E-16,  4.616928146114218E-17,
    -1.922037696497648E-18,  -1.4756824662818317E-19, 3.4272832568568806E-20
};

// Hankel's P1(x) in u = 8/x on [8, 25].
inline constexpr double kP1Mid[13] = {
    2.001783820884021,       0.0008062650839909221,   0.00010074542735820923,
    -7.81826306394218E-07,   -3.738330500932916E-08,  1.6509849421820302E-09,
    5.2102839973974545E-12,  -4.005006474342676E-12,  2.0055166459337564E-13,
    2.1579104893942667E-15,  -1.0671418689437694E-15, 7.852630015395434E-17,
    -9.178278825017994E-19
};

// Hankel's Q1(x) / u in u = 8/x on [8, 25].
inline constexpr double kQ1Mid[14] = {
    0.09355777472904885,     -8.626193692862056E-05,  -1.0402551855536108E-05,
    1.7419468395008437E-07,  6.946605321526864E-09,   -5.079820942147065E-10,
    4.782588984313255E-12,   1.3358061697190562E-12,  -1.0292787750706666E-13,
    1.3023011334169809E-15,  4.543597568903915E-16,   -5.049392984781845E-17,
    1.9892163883922136E-18,  1.7051784936992025E-19
};

// K0(x) + ln(x/2) I0(x) in z = x^2 on [0, 4].
inline constexpr double kK0Small[10] = {
    -0.5353273932339028,     0.3442898999246285,      0.0359799365153615,
    0.001264615411446926,    2.286212103119452E-05,   2.5347910790261494E-07,
    1.904516377220209E-09,   1.0349695257633625E-11,  4.2598161427910826E-14,
    1.3744654358807508E-16
};

// exp(x) sqrt(x) K0(x) in t = 4/x - 1 on [2, inf).
inline constexpr double kK0Large[26] = {
    2.4403030820659555,      -0.0314481013119645,     0.0015698838857300533,
    -0.00012849549581627802, 1.39498137188765E-05,    -1.8317555227191195E-06,
    2.766813639445015E-07,   -4.660489897687948E-08,  8.574034017414225E-09,
    -1.6975345093890614E-09, 3.5773972814003283E-10,  -7.957489244477396E-11,
    1.8559491149549264E-11,  -4.514597883374519E-12,  1.1403405882073441E-12,
    -2.9800969231481784E-13, 8.032890775068375E-14,   -2.2275133267462965E-14,
    6.340076476276646E-15,   -1.848593377920907E-15,  5.5120559994043335E-16,
    -1.6782311257549006E-16, 5.2103917776435543E-17,  -1.6475805939842632E-17,
    5.3004337711773354E-18,  -1.7331712005821001E-18
};

// x (K1(x) - ln(x/2) I1(x)) in z = x^2 on [0, 4].
inline constexpr double kK1Small[11] = {
    1.5253002273389478,      -0.3531559607765449,     -0.12261118082265715,
    -0.006975723859639864,   -0.0001730288957513052,  -2.4334061415659684E-06,
    -2.213387630734726E-08,  -1.4114883926335278E-10, -6.666901694199329E-13,
    -2.427449850519366E-15,  -7.023863479386288E-18
};

// exp(x) sqrt(x) K1(x) in t = 4/x - 1 on [2, inf).
inline constexpr double kK1Large[26] = {
    2.7206261904844427,      0.10392373657681724,     -0.002857816859622779,
    0.00019521551847135162,  -1.936197974166083E-05,  2.406484947837217E-06,
    -3.5019606030878126E-07, 5.7410841254500495E-08,  -1.0345762465678097E-08,
    2.0150497551970347E-09,  -4.1903547593419254E-10, 9.218315187605315E-11,
    -2.129967838427791E-11,  5.139639673482343E-12,   -1.2891739609498229E-12,
    3.348419666052243E-13,   -8.976705182010146E-14,  2.4771544242195988E-14,
    -7.0198370892147685E-15, 2.038703166239861E-15,   -6.057047270643018E-16,
    1.8380935752430455E-16,  -5.689462849193648E-17,  1.7940510478863572E-17,
    -5.7567444820733025E-18, 1.8778651901623268E-18
};

inline double scaled_exp(double ax, double p) {
    if (std::isinf(ax) && ax > 0.0) return std::numeric_limits<double>::infinity();
    if (ax <= 709.0) return (std::exp(ax) / std::sqrt(ax)) * p;
    double h = std::exp(0.5 * ax);
    return h * (h / std::sqrt(ax) * p);
}

inline double decaying_exp(double x, double b) {
    if (x <= 700.0) return std::exp(-x) * b / std::sqrt(x);
    double h = std::exp(-0.5 * x);
    return h * (h * b / std::sqrt(x));
}

inline void hankel_pq(int order, double x, double& p, double& q) {
    if (x <= kHankelThreshold) {
        double u = 8.0 / x;
        double t = (2.0 * u - (1.0 + 8.0 / kHankelThreshold)) /
                   (0.5 * (1.0 - 8.0 / kHankelThreshold));
        if (order == 0) {
            p = special::chebyshev(kP0Mid, 13, t);
            q = u * special::chebyshev(kQ0Mid, 15, t);
        } else {
            p = special::chebyshev(kP1Mid, 13, t);
            q = u * special::chebyshev(kQ1Mid, 14, t);
        }
        return;
    }

    double mu = 4.0 * static_cast<double>(order) * static_cast<double>(order);
    double term = 1.0;
    p = 1.0;
    q = 0.0;
    for (int k = 1; k <= 60; ++k) {
        double odd = 2.0 * k - 1.0;
        term *= (mu - odd * odd) / (8.0 * k * x);
        double signed_term = ((k >> 1) & 1) == 0 ? term : -term;
        if ((k & 1) == 0)
            p += signed_term;
        else
            q += signed_term;
        if (std::fabs(term) < 1E-18) break;
    }
}

}  // namespace detail

// Modified Bessel function of the first kind, order 0: I0(x).
inline double i0(double x) {
    double ax = std::fabs(x);
    if (ax <= 8.0) {
        return std::exp(ax) * special::chebyshev(detail::kI0eSmall, 30, ax / 2.0 - 2.0);
    }
    return detail::scaled_exp(ax, special::chebyshev(detail::kI0eLarge, 25, 32.0 / ax - 2.0));
}

// Modified Bessel function of the first kind, order 1: I1(x).
inline double i1(double x) {
    double ax = std::fabs(x);
    double result =
        ax <= 8.0
            ? std::exp(ax) * (special::chebyshev(detail::kI1eSmall, 29, ax / 2.0 - 2.0) * ax)
            : detail::scaled_exp(ax, special::chebyshev(detail::kI1eLarge, 25, 32.0 / ax - 2.0));
    return x < 0.0 ? -result : result;
}

// Exponentially scaled modified Bessel function of the first kind, order 0: exp(-|x|) I0(x).
inline double i0e(double x) {
    double ax = std::fabs(x);
    if (ax <= 8.0) {
        return special::chebyshev(detail::kI0eSmall, 30, ax / 2.0 - 2.0);
    }
    return special::chebyshev(detail::kI0eLarge, 25, 32.0 / ax - 2.0) / std::sqrt(ax);
}

// Exponentially scaled modified Bessel function of the first kind, order 1: exp(-|x|) I1(x).
inline double i1e(double x) {
    double z = std::fabs(x);
    if (z <= 8.0) {
        z = special::chebyshev(detail::kI1eSmall, 29, z / 2.0 - 2.0) * z;
    } else {
        z = special::chebyshev(detail::kI1eLarge, 25, 32.0 / z - 2.0) / std::sqrt(z);
    }
    return x < 0.0 ? -z : z;
}

// Modified Bessel function of the first kind, integer order n: In(x).
inline double in(int n, double x) {
    if (n < 0 || n > 1000000) {
        throw std::out_of_range("bessel::in: order n must be between 0 and 1,000,000");
    }
    if (n == 0) return i0(x);
    if (n == 1) return i1(x);
    if (x == 0.0) return 0.0;

    double ax = std::fabs(x);
    double tox = 2.0 / ax;
    double bip = 0.0;
    double bi = 1.0;
    double ans = 0.0;

    int nb = n;
    if (ax > static_cast<double>(n)) {
        nb = static_cast<int>(
            std::ceil(std::min(ax, std::max(1000.0, static_cast<double>(n)))));
    }
    int m = 2 * (nb + static_cast<int>(std::sqrt(static_cast<double>(detail::kIacc * nb))));

    for (int j = m; j > 0; --j) {
        double bim = bip + j * tox * bi;
        bip = bi;
        bi = bim;

        if (std::fabs(bi) > detail::kBigno) {
            ans *= detail::kBigni;
            bi *= detail::kBigni;
            bip *= detail::kBigni;
        }

        if (j == n) ans = bip;
    }

    ans *= i0(ax) / bi;
    return (x < 0.0 && (n & 1) != 0) ? -ans : ans;
}

// Modified Bessel function of the second kind, order 0: K0(x).
inline double k0(double x) {
    if (x <= 0.0) {
        throw std::out_of_range("bessel::k0: x must be positive");
    }
    if (x <= 2.0) {
        return special::chebyshev(detail::kK0Small, 10, x * x - 2.0) -
               std::log(0.5 * x) * i0(x);
    }
    return detail::decaying_exp(x, special::chebyshev(detail::kK0Large, 26, 8.0 / x - 2.0));
}

// Modified Bessel function of the second kind, order 1: K1(x).
inline double k1(double x) {
    if (x <= 0.0) {
        throw std::out_of_range("bessel::k1: x must be positive");
    }
    if (x <= 2.0) {
        return std::log(0.5 * x) * i1(x) +
               special::chebyshev(detail::kK1Small, 11, x * x - 2.0) / x;
    }
    return detail::decaying_exp(x, special::chebyshev(detail::kK1Large, 26, 8.0 / x - 2.0));
}

// Modified Bessel function of the second kind, integer order n: Kn(x).
inline double kn(int n, double x) {
    if (n < 0) {
        throw std::out_of_range("bessel::kn: order n must be non-negative");
    }
    if (x <= 0.0) {
        throw std::out_of_range("bessel::kn: x must be positive");
    }
    if (n == 0) return k0(x);
    if (n == 1) return k1(x);

    double tox = 2.0 / x;
    double bkm = k0(x);
    double bk = k1(x);
    for (int j = 1; j < n; ++j) {
        double bkp = bkm + j * tox * bk;
        bkm = bk;
        bk = bkp;
    }
    return bk;
}

// Bessel function of the first kind, order 0: J0(x).
inline double j0(double x) {
    double ax = std::fabs(x);
    if (ax <= 8.0) {
        double factor = (ax - detail::kJ0Zero1Hi - detail::kJ0Zero1Lo) * (ax + detail::kJ0Zero1Hi) *
                        ((ax - detail::kJ0Zero2Hi - detail::kJ0Zero2Lo) * (ax + detail::kJ0Zero2Hi));
        return factor * special::chebyshev(detail::kJ0Small, 15, ax * ax / 16.0 - 2.0);
    }
    double p = 0.0;
    double q = 0.0;
    detail::hankel_pq(0, ax, p, q);
    double s = std::sin(ax);
    double c = std::cos(ax);
    return (p * (c + s) - q * (s - c)) / std::sqrt(corehydro::numerics::kPi * ax);
}

// Bessel function of the first kind, order 1: J1(x).
inline double j1(double x) {
    double ax = std::fabs(x);
    if (ax <= 8.0) {
        double factor = (ax - detail::kJ1Zero1Hi - detail::kJ1Zero1Lo) * (ax + detail::kJ1Zero1Hi) *
                        ((ax - detail::kJ1Zero2Hi - detail::kJ1Zero2Lo) * (ax + detail::kJ1Zero2Hi));
        return x * factor * special::chebyshev(detail::kJ1Small, 15, ax * ax / 16.0 - 2.0);
    }
    double p = 0.0;
    double q = 0.0;
    detail::hankel_pq(1, ax, p, q);
    double s = std::sin(ax);
    double c = std::cos(ax);
    double ans = (p * (s - c) + q * (s + c)) / std::sqrt(corehydro::numerics::kPi * ax);
    return x < 0.0 ? -ans : ans;
}

// Bessel function of the first kind, integer order n: Jn(x).
inline double jn(int n, double x) {
    if (n < 0 || n > 1000000) {
        throw std::out_of_range("bessel::jn: order n must be between 0 and 1,000,000");
    }
    if (n == 0) return j0(x);
    if (n == 1) return j1(x);

    double ax = std::fabs(x);
    if (ax == 0.0) return 0.0;

    double ans;
    double tox = 2.0 / ax;
    if (ax > static_cast<double>(n)) {
        double bjm = j0(ax);
        double bj = j1(ax);
        for (int j = 1; j < n; ++j) {
            double bjp = j * tox * bj - bjm;
            bjm = bj;
            bj = bjp;
        }
        ans = bj;
    } else {
        constexpr double kTiny = 1E-300;
        double h = n * tox;
        double c = h;
        double d = 0.0;
        for (int k = n + 1; k < n + 100000; ++k) {
            double b = k * tox;
            d = b - d;
            if (d == 0.0) d = kTiny;
            c = b - 1.0 / c;
            if (c == 0.0) c = kTiny;
            d = 1.0 / d;
            double delta = c * d;
            h *= delta;
            if (std::fabs(delta - 1.0) < 1E-16) break;
        }

        double scale = 1.0;
        double upper = 1.0;
        double lower = h;
        for (int k = n - 1; k >= 1; --k) {
            double next = k * tox * lower - upper;
            upper = lower;
            lower = next;
            if (std::fabs(lower) > detail::kBigno) {
                lower *= detail::kBigni;
                upper *= detail::kBigni;
                scale *= detail::kBigni;
            }
        }

        double j0_val = j0(ax);
        double j1_val = j1(ax);
        ans = std::fabs(j0_val) >= std::fabs(j1_val) ? scale * (j0_val / lower)
                                                     : scale * (j1_val / upper);
    }

    return (x < 0.0 && (n & 1) != 0) ? -ans : ans;
}

// Bessel function of the second kind, order 0: Y0(x).
inline double y0(double x) {
    if (x <= 0.0) {
        throw std::out_of_range("bessel::y0: x must be positive");
    }
    if (x <= 0.5) {
        return special::chebyshev(detail::kY0Log, 7, 16.0 * x * x - 2.0) +
               detail::kTwoOverPi * std::log(x) * j0(x);
    }
    if (x <= 1.5) {
        return (x - detail::kY0Zero1Hi - detail::kY0Zero1Lo) *
               special::chebyshev(detail::kY0Zero1, 30, 4.0 * x - 4.0);
    }
    if (x <= 3.0) {
        return special::chebyshev(detail::kY0Mid, 23, (4.0 * x - 9.0) / 1.5);
    }
    if (x <= 5.5) {
        return (x - detail::kY0Zero2Hi - detail::kY0Zero2Lo) *
               special::chebyshev(detail::kY0Zero2, 21, (4.0 * x - 17.0) / 2.5);
    }
    if (x <= 8.0) {
        return (x - detail::kY0Zero3Hi - detail::kY0Zero3Lo) *
               special::chebyshev(detail::kY0Zero3, 17, (4.0 * x - 27.0) / 2.5);
    }

    double p = 0.0;
    double q = 0.0;
    detail::hankel_pq(0, x, p, q);
    double s = std::sin(x);
    double c = std::cos(x);
    return (p * (s - c) + q * (s + c)) / std::sqrt(corehydro::numerics::kPi * x);
}

// Bessel function of the second kind, order 1: Y1(x).
inline double y1(double x) {
    if (x <= 0.0) {
        throw std::out_of_range("bessel::y1: x must be positive");
    }
    if (x <= 1.5) {
        return x * special::chebyshev(detail::kY1Log, 9, x * x / 0.5625 - 2.0) +
               detail::kTwoOverPi * (j1(x) * std::log(x) - 1.0 / x);
    }
    if (x <= 3.5) {
        return (x - detail::kY1Zero1Hi - detail::kY1Zero1Lo) *
               special::chebyshev(detail::kY1Zero1, 27, 2.0 * x - 5.0);
    }
    if (x <= 8.0) {
        return (x - detail::kY1Zero2Hi - detail::kY1Zero2Lo) *
               special::chebyshev(detail::kY1Zero2, 25, (4.0 * x - 23.0) / 4.5);
    }

    double p = 0.0;
    double q = 0.0;
    detail::hankel_pq(1, x, p, q);
    double s = std::sin(x);
    double c = std::cos(x);
    return (q * (s - c) - p * (s + c)) / std::sqrt(corehydro::numerics::kPi * x);
}

// Bessel function of the second kind, integer order n: Yn(x).
inline double yn(int n, double x) {
    if (n < 0) {
        throw std::out_of_range("bessel::yn: order n must be non-negative");
    }
    if (x <= 0.0) {
        throw std::out_of_range("bessel::yn: x must be positive");
    }
    if (n == 0) return y0(x);
    if (n == 1) return y1(x);

    double tox = 2.0 / x;
    double bym = y0(x);
    double by = y1(x);
    for (int j = 1; j < n; ++j) {
        double byp = j * tox * by - bym;
        bym = by;
        by = byp;
    }
    return by;
}

// Vector overloads (mirroring Bessel.cs #region List Overloads).
inline std::vector<double> i0(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = i0(x[i]);
    return r;
}

inline std::vector<double> i1(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = i1(x[i]);
    return r;
}

inline std::vector<double> i0e(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = i0e(x[i]);
    return r;
}

inline std::vector<double> i1e(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = i1e(x[i]);
    return r;
}

inline std::vector<double> in(int n, const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = in(n, x[i]);
    return r;
}

inline std::vector<double> k0(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = k0(x[i]);
    return r;
}

inline std::vector<double> k1(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = k1(x[i]);
    return r;
}

inline std::vector<double> kn(int n, const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = kn(n, x[i]);
    return r;
}

inline std::vector<double> j0(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = j0(x[i]);
    return r;
}

inline std::vector<double> j1(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = j1(x[i]);
    return r;
}

inline std::vector<double> jn(int n, const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = jn(n, x[i]);
    return r;
}

inline std::vector<double> y0(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = y0(x[i]);
    return r;
}

inline std::vector<double> y1(const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = y1(x[i]);
    return r;
}

inline std::vector<double> yn(int n, const std::vector<double>& x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) r[i] = yn(n, x[i]);
    return r;
}

}  // namespace corehydro::numerics::math::special::bessel
