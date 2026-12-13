"""Quantile-mapping members: M3 empirical QM, M4 parametric QM, M6 QDM (§5.2).

Training model sample = all hindcast members of the training years pooled (Y * Mh values per cell),
training observations = one value per year. Ties with the training sample (zero precipitation) are
spread in the shared tie order (§5.1).
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaincinv, gammainc

from .base import (FLAG_NONE, FLAG_PRCP_CLIM, PRCP_MIN_MEAN, Method, Target, Train, ecc_levels, ecdf_levels,
                   empirical_quantile)

WET = 0.1                 # mm per period; below = dry for the parametric model (§5.3)


def _pooled_sorted(hcst):
    Y, Mh = hcst.shape[:2]
    return np.sort(hcst.reshape(Y * Mh, *hcst.shape[2:]), axis=0)


def _clim_members(obs_sorted, target):
    return empirical_quantile(obs_sorted, ecc_levels(target.fcst, target.tie_rank))


class M3EmpiricalQM(Method):
    """Empirical QM with end delta-shift: beyond the training model range the distance to the nearest
    end is added (temperature) or the ratio to it applied (precipitation). Dry frequency is corrected by the
    mapping itself (model zeros spread over their level block, mapped onto the observed distribution)."""
    code = "M3"

    def fit(self, train: Train):
        return {"mod": _pooled_sorted(train.hcst), "obs": np.sort(train.obs, axis=0), "mm": train.hcst.mean((0, 1))}

    def predict(self, p, target: Target):
        x = target.fcst
        lev = ecdf_levels(p["mod"], x, target.tie_rank)
        out = empirical_quantile(p["obs"], lev)
        lo, hi = p["mod"][0][None], p["mod"][-1][None]
        flags = np.zeros(x.shape[1:], np.int8)
        if self.var == "t15m":
            out = out + np.maximum(x - hi, 0.0) + np.minimum(x - lo, 0.0)
            return out, flags
        with np.errstate(invalid="ignore", divide="ignore"):
            up = np.where((x > hi) & (hi > 0), x / np.where(hi > 0, hi, 1.0), 1.0)
        out = out * np.minimum(up, 3.0)
        small = p["mm"] < PRCP_MIN_MEAN
        if small.any():
            out = np.where(small[None], _clim_members(p["obs"], target), out)
            flags[small] = FLAG_PRCP_CLIM
        return np.maximum(out, 0.0), flags


def _gamma_fit(x, wet):
    """Thom's maximum-likelihood approximation of the gamma shape/scale on wet values, vectorised over
    the trailing axes. x (n, L, C), wet bool mask. Returns shape, scale, n_wet."""
    nw = wet.sum(0)
    xs = np.where(wet, x, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(wet, x, 0.0).sum(0) / np.maximum(nw, 1)
        mlog = np.where(wet, np.log(xs), 0.0).sum(0) / np.maximum(nw, 1)
        A = np.log(np.maximum(mean, 1e-12)) - mlog
        A = np.maximum(A, 1e-6)
        k = (1 + np.sqrt(1 + 4 * A / 3)) / (4 * A)
    k = np.clip(k, 0.05, 1e3)
    return k, mean / k, nw


class M4ParametricQM(Method):
    """Temperature: Gaussian QM (mathematically identical to M2 for temperature; kept for the registry).
    Precipitation: Bernoulli–gamma QM. Model dry members are spread over the dry probability block in the
    shared tie order; levels at or below the observed dry probability map to 0."""
    code = "M4"

    def fit(self, train: Train):
        Y, Mh = train.hcst.shape[:2]
        flat = train.hcst.reshape(Y * Mh, *train.hcst.shape[2:])
        if self.var == "t15m":
            return {"mo": train.obs.mean(0), "so": train.obs.std(0, ddof=1), "mm": flat.mean(0),
                    "sm": flat.std(0, ddof=1)}
        wm, wo = flat >= WET, train.obs >= WET
        km, sm, nm = _gamma_fit(flat, wm)
        ko, so, no = _gamma_fit(train.obs, wo)
        p0m = 1 - nm / flat.shape[0]
        p0o = 1 - no / train.obs.shape[0]
        bad = (nm < 3) | (no < 3) | (flat.mean(0) < PRCP_MIN_MEAN)
        return {"km": km, "sm": sm, "p0m": p0m, "ko": ko, "so": so, "p0o": p0o, "bad": bad,
                "obs": np.sort(train.obs, axis=0)}

    def predict(self, p, target: Target):
        x = target.fcst
        flags = np.zeros(x.shape[1:], np.int8)
        if self.var == "t15m":
            zero = p["sm"] <= 0
            scale = np.where(zero, 1.0, p["so"] / np.where(zero, 1.0, p["sm"]))
            return p["mo"][None] + (x - p["mm"][None]) * scale[None], flags
        dry = x < WET
        # level of each member: dry members spread over [0, p0m] by their rank among dry members
        lev_dry = ecc_levels(x, target.tie_rank)             # dry members hold the lowest ranks 1..ndry
        ndry = dry.sum(0, keepdims=True)
        M = x.shape[0]
        with np.errstate(invalid="ignore", divide="ignore"):
            lev_dry = np.where(ndry > 0, (lev_dry * M) / np.maximum(ndry, 1), 0.5) * p["p0m"][None]
        lev_wet = p["p0m"][None] + (1 - p["p0m"][None]) * gammainc(p["km"][None], np.maximum(x, 0) / p["sm"][None])
        lev = np.clip(np.where(dry, lev_dry, lev_wet), 1e-6, 1 - 1e-6)
        q = (lev - p["p0o"][None]) / np.maximum(1 - p["p0o"][None], 1e-9)
        out = np.where(lev <= p["p0o"][None], 0.0,
                       gammaincinv(p["ko"][None], np.clip(q, 0, 1 - 1e-9)) * p["so"][None])
        if p["bad"].any():
            out = np.where(p["bad"][None], _clim_members(p["obs"], target), out)
            flags[p["bad"]] = FLAG_PRCP_CLIM
        return np.maximum(np.nan_to_num(out, nan=0.0), 0.0), flags


class M6QDM(Method):
    """Quantile delta mapping (Cannon et al. 2015). The model distribution of the forecast period is the
    empirical distribution of the current issue's own members (causal window k = 0).

    Predictive quantile function: Q(p) = Q_obs(p) + Q_f(p) - Q_hcst(p) for temperature and
    Q_obs(p) * Q_f(p) / max(Q_hcst(p), 0.1 mm) for precipitation (ratio capped at 5), with Q_f the
    quantile function of the issue's members (plotting positions). Members are Q at the ECC levels
    (r - 0.5)/M, i.e. each member keeps its rank. Because members are placed by rank, the method is a
    distribution method for scoring (§6): experiment A uses the 99-level CRPS, never the fair CRPS."""
    code = "M6"
    kind = "distribution"

    def fit(self, train: Train):
        return {"mod": _pooled_sorted(train.hcst), "obs": np.sort(train.obs, axis=0), "mm": train.hcst.mean((0, 1))}

    def ppf(self, p, target: Target, prob):
        prob = np.broadcast_to(np.asarray(prob, float), (np.shape(prob)[0],) + target.fcst.shape[1:])
        qf = empirical_quantile(np.sort(target.fcst, 0), prob)
        qo = empirical_quantile(p["obs"], prob)
        qm = empirical_quantile(p["mod"], prob)
        if self.var == "t15m":
            return qo + (qf - qm)
        out = np.maximum(qo * np.minimum(qf / np.maximum(qm, WET), 5.0), 0.0)
        small = p["mm"] < PRCP_MIN_MEAN
        if small.any():
            out = np.where(small[None], empirical_quantile(p["obs"], prob), out)
        return out

    def predict(self, p, target: Target):
        lev = ecc_levels(target.fcst, target.tie_rank)
        out = self.ppf(p, target, lev)
        flags = np.zeros(target.fcst.shape[1:], np.int8)
        if self.var == "prcp":
            flags[p["mm"] < PRCP_MIN_MEAN] = FLAG_PRCP_CLIM
        return out, flags
