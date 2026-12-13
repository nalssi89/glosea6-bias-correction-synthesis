"""Member methods M0 (RAW), M1 (mean bias), M2 (mean-variance), M5 (Pre_Task-style DQM / QM)."""
from __future__ import annotations

import numpy as np

from .base import (FLAG_NONE, FLAG_PRCP_CLIM, FLAG_ZERO_SPREAD, PRCP_MIN_MEAN, Method, Target, Train,
                   ecc_levels, ecdf_levels, empirical_quantile)


def _clim_quantile_members(obs_sorted, target: Target):
    """Training-observation quantiles assigned to members by rank and tie order (fallback, §5.1)."""
    return empirical_quantile(obs_sorted, ecc_levels(target.fcst, target.tie_rank))


class M0Raw(Method):
    code = "M0"

    def fit(self, train):
        return {}

    def predict(self, params, target):
        x = target.fcst.copy()
        if self.var == "prcp":
            x = np.maximum(x, 0.0)
        return x, np.zeros(x.shape[1:], np.int8)


class M1MeanBias(Method):
    """Additive for temperature, multiplicative for precipitation."""
    code = "M1"

    def fit(self, train: Train):
        mo = train.obs.mean(0)
        mm = train.hcst.mean((0, 1))
        p = {"mo": mo, "mm": mm}
        if self.var == "prcp":
            p["obs_sorted"] = np.sort(train.obs, axis=0)
        return p

    def predict(self, p, target: Target):
        x = target.fcst
        flags = np.zeros(x.shape[1:], np.int8)
        if self.var == "t15m":
            return x + (p["mo"] - p["mm"])[None], flags
        small = p["mm"] < PRCP_MIN_MEAN
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(small, 1.0, p["mo"] / p["mm"])
        out = x * ratio[None]
        if small.any():
            clim = _clim_quantile_members(p["obs_sorted"], target)
            out = np.where(small[None], clim, out)
            flags[small] = FLAG_PRCP_CLIM
        return np.maximum(out, 0.0), flags


class M2MVA(Method):
    """Mean and variance adjustment; precipitation in sqrt space (non-negative by construction)."""
    code = "M2"

    def _tf(self, a):
        return np.sqrt(np.maximum(a, 0.0)) if self.var == "prcp" else a

    def fit(self, train: Train):
        h, o = self._tf(train.hcst), self._tf(train.obs)
        Y, Mh = h.shape[:2]
        flat = h.reshape(Y * Mh, *h.shape[2:])
        return {"mo": o.mean(0), "so": o.std(0, ddof=1), "mm": flat.mean(0), "sm": flat.std(0, ddof=1)}

    def predict(self, p, target: Target):
        x = self._tf(target.fcst)
        zero = p["sm"] <= 0
        with np.errstate(invalid="ignore", divide="ignore"):
            scale = np.where(zero, 1.0, p["so"] / p["sm"])
        out = (x - p["mm"][None]) * scale[None] + p["mo"][None]
        flags = np.where(zero, FLAG_ZERO_SPREAD, FLAG_NONE).astype(np.int8)
        if self.var == "prcp":
            out = np.maximum(out, 0.0) ** 2
        return out, flags


class M5DQM(Method):
    """Pre_Task-style method, redefined for a fair comparison (§5.2).

    Temperature: Gaussian DQM — remove linear trends (time axis = valid-start year, same for training
    and target), scale model anomalies by the residual standard-deviation ratio, restore the observed
    trend at the target year. Precipitation: empirical QM of pooled training members onto the training
    observations; zero ties are spread in the shared tie order.
    """
    code = "M5"

    def fit(self, train: Train):
        if self.var == "prcp":
            Y, Mh = train.hcst.shape[:2]
            return {"mod_sorted": np.sort(train.hcst.reshape(Y * Mh, *train.hcst.shape[2:]), axis=0),
                    "obs_sorted": np.sort(train.obs, axis=0), "mm": train.hcst.mean((0, 1))}
        t = train.t.astype(float)[..., None]                               # (Y, L, 1)
        tm = t.mean(0)
        dt = t - tm
        sxx = (dt ** 2).sum(0)
        bo = (dt * (train.obs - train.obs.mean(0))).sum(0) / sxx          # (L, C)
        ao = train.obs.mean(0)
        hm = train.hcst.mean(1)                                            # year means (Y, L, C)
        bm = (dt * (hm - hm.mean(0))).sum(0) / sxx                         # same slope as pooled members
        am = train.hcst.mean((0, 1))
        ro = train.obs - (ao + bo * dt)
        rm = train.hcst - (am + bm * dt)[:, None]
        Y, Mh = train.hcst.shape[:2]
        so = ro.std(0, ddof=1)
        sm = rm.reshape(Y * Mh, *rm.shape[2:]).std(0, ddof=1)
        return {"tm": tm[0], "ao": ao, "bo": bo, "am": am, "bm": bm, "so": so, "sm": sm}

    def predict(self, p, target: Target):
        x = target.fcst
        if self.var == "prcp":
            flags = np.zeros(x.shape[1:], np.int8)
            lev = ecdf_levels(p["mod_sorted"], x, target.tie_rank)
            out = empirical_quantile(p["obs_sorted"], lev)
            small = p["mm"] < PRCP_MIN_MEAN
            if small.any():
                clim = _clim_quantile_members(p["obs_sorted"], target)
                out = np.where(small[None], clim, out)
                flags[small] = FLAG_PRCP_CLIM
            return np.maximum(out, 0.0), flags
        d = (target.t.astype(float) - p["tm"])[:, None]                    # (L, 1)
        obs_tr = p["ao"] + p["bo"] * d
        mod_tr = p["am"] + p["bm"] * d
        zero = p["sm"] <= 0
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(zero, 1.0, p["so"] / p["sm"])
        out = obs_tr[None] + (x - mod_tr[None]) * ratio[None]
        return out, np.where(zero, FLAG_ZERO_SPREAD, FLAG_NONE).astype(np.int8)
