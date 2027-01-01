"""Hosking-Wallis regional frequency analysis backed by corehydropy."""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import corehydropy as ch

from pynumerics._tracker import record_corehydro
from pynumerics._util import fold_name
from pynumerics.distributions import create_distribution


_FAMILY_MAP = {
    "glo": "glo",
    "generalizedlogistic": "glo",
    "gev": "gev",
    "generalizedextremevalue": "gev",
    "gno": "gno",
    "generalizednormal": "gno",
    "pe3": "pe3",
    "pearsontypeiii": "pe3",
    "gpa": "gpa",
    "generalizedpareto": "gpa",
    "kappafour": "kappa_four",
    "kap": "kappa_four",
}
_TO_CS_NAME = {
    "glo": "GeneralizedLogistic",
    "gev": "GeneralizedExtremeValue",
    "gno": "GeneralizedNormal",
    "pe3": "PearsonTypeIII",
    "gpa": "GeneralizedPareto",
    "kappa_four": "KappaFour",
}

_DISCORDANCY_TABLE_10 = {
    5: 1.3330, 6: 1.6481, 7: 1.9166, 8: 2.1401, 9: 2.3287,
    10: 2.4906, 11: 2.6321, 12: 2.7573, 13: 2.8694, 14: 2.9709,
}


class RegionalData:
    def __init__(
        self,
        names: Sequence[str],
        record_lengths: Any,
        mean: Any,
        l_cv: Any,
        tau3: Any,
        tau4: Any,
        tau5: Any = None,
    ) -> None:
        record_corehydro("regional.RegionalData")
        self._names = [str(n) for n in names]
        self._sites_dict: dict[str, Any] = {
            "n": np.asarray(record_lengths, dtype=np.float64).ravel(),
            "l1": np.asarray(mean, dtype=np.float64).ravel(),
            "l_cv": np.asarray(l_cv, dtype=np.float64).ravel(),
            "t3": np.asarray(tau3, dtype=np.float64).ravel(),
            "t4": np.asarray(tau4, dtype=np.float64).ravel(),
        }
        if tau5 is not None:
            self._sites_dict["t5"] = np.asarray(tau5, dtype=np.float64).ravel()
        self._from_moments = True
        self._raw_sites = None
        self._summary = ch.regional_data(self._sites_dict, names=self._names, from_moments=True)

    @classmethod
    def from_samples(cls, samples: Sequence[Any], names: Sequence[str] | None = None) -> RegionalData:
        record_corehydro("regional.RegionalData.from_samples")
        raw = [np.asarray(s, dtype=np.float64).ravel() for s in samples]
        nm = [str(i + 1) for i in range(len(raw))] if names is None else [str(n) for n in names]
        summary = ch.regional_data(raw, names=nm, from_moments=False)
        obj = cls.__new__(cls)
        obj._names = nm
        obj._from_moments = False
        obj._raw_sites = raw
        obj._sites_dict = None
        obj._summary = summary
        return obj

    @staticmethod
    def discordancy_critical_value(number_of_sites: int, significance: float = 0.10) -> float:
        n = int(number_of_sites)
        if n < 5:
            return 3.0
        if abs(float(significance) - 0.10) < 1e-12:
            return _DISCORDANCY_TABLE_10.get(n, 3.0)
        # Delegate through corehydropy with dummy sites of length n
        dummy = {
            "n": np.full(n, 20.0),
            "l1": np.full(n, 10.0),
            "l_cv": np.linspace(0.15, 0.25, n),
            "t3": np.linspace(0.05, 0.15, n),
            "t4": np.linspace(0.10, 0.20, n),
        }
        return float(ch.regional_data(dummy, significance=float(significance), from_moments=True)["discordancy_critical_value"])

    @property
    def number_of_sites(self) -> int:
        return int(self._summary["n_sites"])

    @property
    def site_names(self) -> list[str]:
        return list(self._summary["site_names"])

    @property
    def record_lengths(self) -> np.ndarray:
        return np.asarray(self._summary["sites"]["n"], dtype=np.int64)

    @property
    def means(self) -> np.ndarray:
        return np.asarray(self._summary["sites"]["l1"], dtype=np.float64)

    @property
    def mean(self) -> np.ndarray:
        return self.means

    @property
    def l_cv(self) -> np.ndarray:
        return np.asarray(self._summary["sites"]["t"], dtype=np.float64)

    @property
    def tau3(self) -> np.ndarray:
        return np.asarray(self._summary["sites"]["t3"], dtype=np.float64)

    @property
    def tau4(self) -> np.ndarray:
        return np.asarray(self._summary["sites"]["t4"], dtype=np.float64)

    def discordancy(self) -> np.ndarray:
        return np.asarray(self._summary["sites"]["discordancy"], dtype=np.float64)

    def site_linear_moments(self, site: int) -> np.ndarray:
        i = int(site)
        sites = self._summary["sites"]
        l1 = float(sites["l1"][i])
        l2 = float(sites["l2"][i])
        t3 = float(sites["t3"][i])
        t4 = float(sites["t4"][i])
        t5 = float("nan")
        if self._from_moments and self._sites_dict is not None and "t5" in self._sites_dict:
            t5 = float(self._sites_dict["t5"][i])
        elif not self._from_moments and self._raw_sites is not None:
            raw = self._raw_sites[i]
            fin = raw[np.isfinite(raw)]
            if fin.size >= 5:
                lm5 = ch.l_moments(fin, nmom=5)
                t5 = float(lm5["t5"] if isinstance(lm5, dict) else lm5[4])
        return np.array([l1, l2, t3, t4, t5], dtype=np.float64)

    def regional_average(self, weights: Any = None) -> np.ndarray:
        record_corehydro("regional.RegionalData.regional_average")
        if weights is None:
            s = self._summary
        else:
            sites = self._sites_dict if self._from_moments else self._raw_sites
            s = ch.regional_data(
                sites,
                names=self._names,
                weights=np.asarray(weights, dtype=np.float64).ravel(),
                from_moments=self._from_moments,
            )
        return np.array(
            [
                float(s["regional_l1"]),
                float(s["regional_t"]),
                float(s["regional_t3"]),
                float(s["regional_t4"]),
                float(s["regional_t5"]),
            ],
            dtype=np.float64,
        )

    @property
    def regional_l_cv(self) -> float:
        return float(self._summary["regional_t"])

    @property
    def regional_tau3(self) -> float:
        return float(self._summary["regional_t3"])

    @property
    def regional_tau4(self) -> float:
        return float(self._summary["regional_t4"])

    @property
    def regional_tau5(self) -> float:
        return float(self._summary["regional_t5"])


class RegionalGrowthCurve:
    def __init__(self, first: Any, second: Any) -> None:
        record_corehydro("regional.RegionalGrowthCurve")
        # Accept both RegionalGrowthCurve(data, distribution) and RegionalGrowthCurve(distribution, data)
        if isinstance(first, RegionalData):
            data, distribution = first, second
        else:
            distribution, data = first, second
        fam_raw = getattr(distribution, "type_name", None) or getattr(distribution, "value", str(distribution))
        fam = _FAMILY_MAP.get(fold_name(fam_raw), fold_name(fam_raw))
        self._family = fam
        self._data = data
        sites = data._sites_dict if data._from_moments else data._raw_sites
        res = ch.regional_growth_curve(
            sites=sites,
            family=fam,
            probabilities=[0.5],
            from_moments=data._from_moments,
        )
        self._params = list(res["parameters"].values())
        self._dist = create_distribution(_TO_CS_NAME[fam], self._params)

    @classmethod
    def from_ratios(
        cls,
        distribution: Any,
        l_cv: float,
        tau3: float,
        tau4: float | None = None,
    ) -> RegionalGrowthCurve:
        record_corehydro("regional.RegionalGrowthCurve.from_ratios")
        fam_raw = getattr(distribution, "type_name", None) or getattr(distribution, "value", str(distribution))
        fam = _FAMILY_MAP.get(fold_name(fam_raw), fold_name(fam_raw))
        res = ch.regional_growth_curve(
            family=fam,
            probabilities=[0.5],
            l_cv=float(l_cv),
            tau3=float(tau3),
            tau4=None if tau4 is None else float(tau4),
        )
        obj = cls.__new__(cls)
        obj._family = fam
        obj._data = None
        obj._params = list(res["parameters"].values())
        obj._dist = create_distribution(_TO_CS_NAME[fam], obj._params)
        return obj

    @property
    def distribution(self) -> Any:
        return self._dist

    @property
    def distribution_type(self) -> str:
        return _TO_CS_NAME[self._family]

    @property
    def parameters(self) -> np.ndarray:
        return np.asarray(self._params, dtype=np.float64)

    def growth_factor(self, p: Any) -> Any:
        return self._dist.inverse_cdf(p)

    def growth_factors(self, probabilities: Any) -> np.ndarray:
        return np.asarray(self._dist.inverse_cdf(probabilities), dtype=np.float64)

    def site_quantiles(self, probabilities: Any, site_mean: float) -> np.ndarray:
        return float(site_mean) * self.growth_factors(probabilities)


class RegionalHomogeneityTest:
    def __init__(self, data: RegionalData, number_of_simulations: int = 500, seed: int = 12345) -> None:
        record_corehydro("regional.RegionalHomogeneityTest")
        self._data = data
        sites = data._sites_dict if data._from_moments else data._raw_sites
        self._res = ch.regional_homogeneity_test(
            sites,
            simulations=int(number_of_simulations),
            seed=int(seed),
            from_moments=data._from_moments,
        )

    @property
    def h1(self) -> float:
        return float(self._res["h1"])

    @property
    def h2(self) -> float:
        return float(self._res["h2"])

    @property
    def h3(self) -> float:
        return float(self._res["h3"])

    @property
    def heterogeneity(self) -> np.ndarray:
        return np.array([self.h1, self.h2, self.h3], dtype=np.float64)

    @property
    def regional_linear_moments(self) -> np.ndarray:
        return self._data.regional_average()

    @property
    def observed_v(self) -> np.ndarray:
        return np.asarray(self._res["observed_v"], dtype=np.float64)

    @property
    def observed_dispersion(self) -> np.ndarray:
        return self.observed_v

    @property
    def simulated_dispersion_mean(self) -> np.ndarray:
        return self.simulated_mean_v

    @property
    def simulated_dispersion_standard_deviation(self) -> np.ndarray:
        return self.simulated_sd_v

    @property
    def simulated_mean_v(self) -> np.ndarray:
        return np.asarray(self._res["sim_mean_v"], dtype=np.float64)

    @property
    def simulated_sd_v(self) -> np.ndarray:
        return np.asarray(self._res["sim_sd_v"], dtype=np.float64)

    @property
    def z_statistics(self) -> dict[str, float]:
        return {_TO_CS_NAME[k]: float(v) for k, v in self._res["z"].items()}

    @property
    def z(self) -> dict[str, float]:
        short = {"glo": "GLO", "gev": "GEV", "gno": "GNO", "pe3": "PE3", "gpa": "GPA"}
        return {short[k]: float(v) for k, v in self._res["z"].items() if k in short}

    @property
    def tau4_statistics(self) -> dict[str, float]:
        return {_TO_CS_NAME[k]: float(v) for k, v in self._res["tau4"].items()}

    @property
    def distribution_tau4(self) -> np.ndarray:
        t = self._res["tau4"]
        return np.array([float(t[k]) for k in ("glo", "gev", "gno", "pe3", "gpa")], dtype=np.float64)

    @property
    def tau4_bias(self) -> float:
        return float(self._res["tau4_bias"])

    @property
    def tau4_sd(self) -> float:
        return float(self._res["tau4_sd"])

    @property
    def tau4_standard_deviation(self) -> float:
        return self.tau4_sd

    @property
    def discordancy(self) -> np.ndarray:
        return self._data.discordancy()

    @property
    def is_glo_parent(self) -> bool:
        return bool(self._res["is_glo_parent"])

    @property
    def is_generalized_logistic_parent(self) -> bool:
        return self.is_glo_parent

    @property
    def kappa_parameters(self) -> np.ndarray:
        if "kappa_parameters" in self._res:
            kp = self._res["kappa_parameters"]
            vals = list(kp.values()) if isinstance(kp, dict) else kp
            return np.asarray(vals, dtype=np.float64)
        avg = self._data.regional_average()
        if self.is_glo_parent:
            from pynumerics.distributions import GeneralizedLogistic
            return GeneralizedLogistic.parameters_from_linear_moments([1.0, avg[1], avg[2], avg[3]])
        from pynumerics.distributions import KappaFour
        return KappaFour.parameters_from_linear_moments([1.0, avg[1], avg[2], avg[3]])

    def acceptable_distributions(self, critical_value: float = 1.64) -> list[str]:
        cv = float(critical_value)
        if not math.isfinite(cv) or cv <= 0.0:
            raise ValueError("The critical value must be positive and finite.")
        z = self._res["z"]
        accepted = [
            (abs(float(z[k])), idx, _TO_CS_NAME[k])
            for idx, k in enumerate(("glo", "gev", "gno", "pe3", "gpa"))
            if k in z and abs(float(z[k])) <= cv
        ]
        accepted.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in accepted]
