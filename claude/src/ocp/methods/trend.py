"""Trend option "linear trend restoration" (§4.6) as a wrapper around any temperature method.

Fit: linear trends against the valid-start year are estimated on the training sample only — for the
observations and for the hindcast ensemble mean (one slope shared by the members). Both are removed
around the training mean year, the inner method is fitted on the detrended pairs.
Predict: the model trend at the target year is removed from the forecast members, the inner method is
applied, and the observed trend at the target year is added back (Pre_Task style, time axis = valid-start
year for training and target, §3.2).

For a regression (M7, M8) this means: the observed linear trend is passed through and only the detrended
anomaly is regressed. Precipitation is not wrapped (a linear trend of a period total at a cell over 24
years is mostly noise and breaks non-negativity); the option is temperature-only and recorded as such.
"""
from __future__ import annotations

import numpy as np

from .base import Method, Target, Train


def linear_trend(t: np.ndarray, v: np.ndarray):
    """OLS slope of v (Y, L, C) against t (Y, L) -> (slope (L, C), t_mean (L,), v_mean (L, C))."""
    t = t.astype(float)
    tm = t.mean(0)
    dt = (t - tm)[..., None]
    sxx = (dt ** 2).sum(0)
    vm = v.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(sxx > 0, (dt * (v - vm)).sum(0) / np.where(sxx > 0, sxx, 1), 0.0)
    return b, tm, vm


class Trended(Method):
    def __init__(self, inner: Method, label: str | None = None):
        super().__init__(inner.var, label or f"{inner.label}+tr", **inner.options)
        if inner.var != "t15m":
            raise ValueError("trend restoration is temperature-only")
        self.inner = inner
        self.code = inner.code
        self.kind = inner.kind
        self.options = dict(inner.options, trend="linear")

    def fit(self, train: Train) -> dict:
        bo, tm, _ = linear_trend(train.t, train.obs)
        bm, _, _ = linear_trend(train.t, train.hcst.mean(1))
        d = (train.t.astype(float) - tm)[..., None]                     # (Y, L, 1)
        obs_d = train.obs - bo * d
        hcst_d = train.hcst - (bm * d)[:, None]
        inner = self.inner.fit(Train(hcst_d, obs_d, train.t))
        return {"inner": inner, "tm": tm, "bo": bo, "bm": bm}

    def _shift(self, p, target: Target):
        d = (target.t.astype(float) - p["tm"])[:, None]                 # (L, 1)
        return p["bm"] * d, p["bo"] * d

    def _inner_target(self, p, target: Target) -> Target:
        mod, _ = self._shift(p, target)
        return Target(target.fcst - mod[None], target.t, target.tie_rank, target.extra)

    def predict(self, p, target):
        _, ob = self._shift(p, target)
        mem, flags = self.inner.predict(p["inner"], self._inner_target(p, target))
        return mem + ob[None], flags

    def gaussian(self, p, target):
        g = self.inner.gaussian(p["inner"], self._inner_target(p, target))
        if g is None:
            return None
        _, ob = self._shift(p, target)
        return g[0] + ob, g[1]

    def ppf(self, p, target, prob):
        _, ob = self._shift(p, target)
        return self.inner.ppf(p["inner"], self._inner_target(p, target), prob) + ob

    # coefficient pooling passes through to the inner method (coefficients of the detrended fit)
    def param_coefs(self, p):
        return self.inner.param_coefs(p["inner"])

    def set_pooled(self, p, pooled):
        self.inner.set_pooled(p["inner"], pooled)

    def describe(self):
        return f"{self.inner.describe()}+trend"
