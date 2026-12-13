"""M7: ensemble-mean regression (CCR form), predictive spread from the residuals (§5.2, §5.5).

Temperature: N(mo + rho * so * (em - me) / se, so * sqrt((1 - rho^2)(1 + 1/n))).
Precipitation: the same in normal-score space; back-transformed with the training-observation quantiles,
so a lead without skill (rho -> 0) returns the observed climatological distribution.

rho may be replaced by a pooled value (`params["rho"]` overwritten by the caller, §4.5 coefficient window).
Members are produced by ECC from the predictive distribution, so in experiment A this method is scored
on its continuous distribution, never with the fair ensemble CRPS (§6, Neon v4.6 review item 1).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .base import FLAG_NONE, FLAG_ZERO_SPREAD, Method, Target, Train, ecc_levels, empirical_quantile, normal_ppf

RHO_MAX = 0.99


def _corr(a, b):
    ac = a - a.mean(0)
    bc = b - b.mean(0)
    den = np.sqrt((ac ** 2).sum(0) * (bc ** 2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (ac * bc).sum(0) / den, 0.0)


def _normal_scores(v):
    """Normal scores of a (n, L, C) sample by rank (ties by order of appearance)."""
    n = v.shape[0]
    r = np.argsort(np.argsort(v, axis=0, kind="stable"), axis=0)
    return norm.ppf((r + 0.5) / n)


class M7Regression(Method):
    code = "M7"
    kind = "distribution"

    def fit(self, train: Train):
        em = train.hcst.mean(1)                                    # (Y, L, C)
        n = em.shape[0]
        if self.var == "t15m":
            rho = np.clip(_corr(em, train.obs), 0.0, RHO_MAX)
            return {"n": n, "rho": rho, "rho_local": rho.copy(), "mo": train.obs.mean(0),
                    "so": train.obs.std(0, ddof=1), "me": em.mean(0), "se": em.std(0, ddof=1)}
        rho = np.clip(_corr(_normal_scores(em), _normal_scores(train.obs)), 0.0, RHO_MAX)
        return {"n": n, "rho": rho, "rho_local": rho.copy(), "em_sorted": np.sort(em, axis=0),
                "obs_sorted": np.sort(train.obs, axis=0)}

    def param_coefs(self, p) -> dict:
        return {"rho": p["rho_local"]}

    def set_pooled(self, p, pooled):
        p["rho"] = np.clip(pooled["rho"], 0.0, RHO_MAX)

    # --- predictive distribution -------------------------------------------------------------
    def _z_em(self, p, target):
        """Standardised forecast ensemble mean (L, C)."""
        em = target.fcst.mean(0)
        if self.var == "t15m":
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(p["se"] > 0, (em - p["me"]) / p["se"], 0.0)
        s = p["em_sorted"]
        n = s.shape[0]
        below = (s < em[None]).sum(0)
        equal = (s == em[None]).sum(0)
        # position of em among the training ensemble means, plotting positions, linear between
        i_lo = np.clip(below - 1, 0, n - 1)[None]
        i_hi = np.clip(below, 0, n - 1)[None]
        a = np.take_along_axis(s, i_lo, 0)[0]
        b = np.take_along_axis(s, i_hi, 0)[0]
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(b > a, (em - a) / (b - a), 0.0)
        pos = np.where(equal > 0, (below + equal / 2) / n, (below - 0.5 + frac) / n)
        pos = np.clip(pos, 0.5 / n, 1 - 0.5 / n)
        return norm.ppf(pos)

    def gaussian(self, p, target):
        if self.var != "t15m":
            return None
        rho = p["rho"]
        z = self._z_em(p, target)
        mu = p["mo"] + rho * p["so"] * z
        sigma = p["so"] * np.sqrt((1 - rho ** 2) * (1 + 1 / p["n"]))
        return mu, sigma

    def ppf(self, p, target, prob):
        prob = np.asarray(prob, float)
        if self.var == "t15m":
            mu, sigma = self.gaussian(p, target)
            return mu + sigma * normal_ppf(prob)
        rho = p["rho"]
        z = rho * self._z_em(p, target) + np.sqrt(1 - rho ** 2) * normal_ppf(prob)
        lev = norm.cdf(z)
        if lev.ndim == 2:
            lev = lev[None]
        return np.maximum(empirical_quantile(p["obs_sorted"], lev), 0.0)

    def predict(self, p, target: Target):
        lev = ecc_levels(target.fcst, target.tie_rank)
        out = self.ppf(p, target, lev)
        flags = np.zeros(target.fcst.shape[1:], np.int8)
        if self.var == "t15m":
            flags[p["se"] <= 0] = FLAG_ZERO_SPREAD
        return out, flags
