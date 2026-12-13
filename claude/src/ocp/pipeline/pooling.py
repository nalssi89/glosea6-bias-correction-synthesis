"""Coefficient window (§4.5), region pooling (§4.7) and member-matching factors (§4.8).

Coefficient window: regression coefficients (M7 rho; M8 slope and log-spread in standardised units)
averaged over the previous 52 weeks of issues of the same lead.
- Causal: only issues on or before the current init.
- Same regime: same hindcast member count (the 3-member regime of 2022 is never mixed with 7-member
  issues). The 2026-05-11 switch to 30 hindcast years is not a cut, because 2017–2022 have the same
  structure and the common experiments use 1993–2016 only (Neon v4.6 review item 2).
- Experiment A: for a test case (init i, source year y) every issue j in the window drops all hindcast
  years whose observation periods share a day with the test case (always y itself, plus y±1 when a
  period crosses the year end) before its coefficients enter the pool (§4.2, Neon item 3).

Region pooling: the coefficient of every cell is replaced by the mean over its region (South / North or
the whole domain). For M7 this equals the correlation of the stacked standardised pairs; for M8 it is the
region mean of the standardised coefficients.

Matching factor (temperature HCST spread restoration): ratio of the mean FCST member standard deviation
to the mean HCST member standard deviation over the same window of issues, per lead. Model data only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import dates as D
from ..grid.domain import Domain
from ..methods.base import Train
from .core import Case

WINDOW_DAYS = 52 * 7


@dataclass
class Lite:
    """What the pooled coefficients need from a case."""
    var: str
    init: str
    regime: int
    em: np.ndarray      # (Y, L, C)
    obs: np.ndarray     # (Y, L, C)
    t: np.ndarray       # (Y, L)
    ds: np.ndarray      # (Y, L) start day numbers
    de: np.ndarray
    years: np.ndarray
    fsd: np.ndarray     # (L,) mean FCST member SD over cells
    hsd: np.ndarray     # (L,) mean HCST member SD over years and cells

    @classmethod
    def of(cls, case: Case) -> "Lite":
        return cls(case.var, case.init, int(case.hcst.shape[1]), case.hcst.mean(1), case.hcst_obs, case.hcst_t,
                   D.days(case.hcst_valid[..., 0]), D.days(case.hcst_valid[..., 1]), case.hcst_years,
                   case.fcst.std(0, ddof=1).mean(-1), case.hcst.std(1, ddof=1).mean((0, -1)))

    def train(self, keep) -> Train:
        return Train(self.em[keep][:, None], self.obs[keep], self.t[keep])


class Pool:
    def __init__(self, lites: dict[str, Lite]):
        self.lites = lites
        self.days = {i: D.day(i) for i in lites}
        self._cache = {}

    def window(self, init: str) -> list[str]:
        d0 = self.days[init]
        reg = self.lites[init].regime
        return [j for j, dj in self.days.items()
                if d0 - WINDOW_DAYS < dj <= d0 and self.lites[j].regime == reg]

    def _coef(self, key: str, fn, j: str, drop: tuple) -> dict:
        ck = (key, j, drop)
        if ck not in self._cache:
            lt = self.lites[j]
            self._cache[ck] = fn(lt.train(~np.isin(lt.years, drop)))
        return self._cache[ck]

    @staticmethod
    def _mean(dicts):
        return {k: np.mean([d[k] for d in dicts], axis=0) for k in dicts[0]}

    def forecast(self, init: str, key: str, fn) -> tuple[dict, int]:
        """Experiments B, A-T, operations: all (common) hindcast years of each issue in the window."""
        w = self.window(init)
        return self._mean([self._coef(key, fn, j, ()) for j in w]), len(w)

    def cross_validation(self, init: str, s: int, e: int, key: str, fn) -> tuple[dict, int]:
        """Experiment A: test case spanning days [s, e]; overlapping years are dropped in every issue."""
        vals = []
        for j in self.window(init):
            o = self.lites[j]
            hit = ((o.ds <= e) & (o.de >= s)).any(1)
            vals.append(self._coef(key, fn, j, tuple(sorted(int(y) for y in o.years[hit]))))
        return self._mean(vals), len(vals)

    def match_factor(self, init: str) -> np.ndarray:
        w = self.window(init)
        f = np.mean([self.lites[j].fsd for j in w], 0)
        h = np.mean([self.lites[j].hsd for j in w], 0)
        return f / h


def space_pool(coefs: dict, domain: Domain, mode: str) -> dict:
    if mode == "cell":
        return coefs
    groups = [np.ones(domain.ncell, bool)] if mode == "all" else [domain.south, domain.north]
    out = {}
    for k, v in coefs.items():
        r = v.copy()
        for g in groups:
            r[..., g] = v[..., g].mean(-1, keepdims=True)
        out[k] = r
    return out
