"""M10: combination of two methods by quantile averaging (§5.2).

Q(p) = w * Q_a(p) + (1 - w) * Q_b(p) on 99 levels. Member methods contribute the empirical quantile
function of their corrected members. The weight w (grid 0, 0.25, ..., 1) is learned per lead by an inner
leave-one-year-out loop on the training sample only (nested CV): rows of the held-out valid year are
dropped from the inner fit, the inner losses are area-free means over cells (one weight for the domain).
"""
from __future__ import annotations

import numpy as np

from ..verify import scores as S
from .base import Method, Target, Train, ecc_levels, empirical_quantile

LEVELS = S.quantile_levels(99)
WEIGHTS = np.linspace(0, 1, 5)


def _quantiles(m: Method, p, target: Target, prob):
    if m.kind == "distribution":
        return m.ppf(p, target, prob)
    mem, _ = m.predict(p, target)
    return empirical_quantile(np.sort(mem, 0), np.broadcast_to(prob, (prob.shape[0],) + mem.shape[1:]))


class M10Combine(Method):
    code = "M10"
    kind = "distribution"

    def __init__(self, var, label=None, **options):
        super().__init__(var, label, **options)
        from . import REGISTRY
        codes = options.get("comp", "M1,M7").split(",")
        self.comps = [REGISTRY[c](var) for c in codes]

    def _q(self, ps, target, prob, w):
        qa = _quantiles(self.comps[0], ps[0], target, prob)
        qb = _quantiles(self.comps[1], ps[1], target, prob)
        return w * qa + (1 - w) * qb

    def fit(self, train: Train):
        ps = [c.fit(train) for c in self.comps]
        Y, Mh, L = train.hcst.shape[:3]
        yr = train.t[:, 0]
        tr = np.broadcast_to(np.arange(Mh)[:, None], (Mh, L))
        prob = LEVELS[:, None, None]
        loss = np.zeros((len(WEIGHTS), L))
        for j in np.unique(yr):
            keep = yr != j
            inner = Train(train.hcst[keep], train.obs[keep], train.t[keep])
            pin = [c.fit(inner) for c in self.comps]
            for r in np.where(~keep)[0]:
                tg = Target(train.hcst[r], train.t[r], tr)
                qa = _quantiles(self.comps[0], pin[0], tg, prob)
                qb = _quantiles(self.comps[1], pin[1], tg, prob)
                for k, w in enumerate(WEIGHTS):
                    loss[k] += S.crps_quantiles(w * qa + (1 - w) * qb, train.obs[r], LEVELS).mean(-1)
        w = WEIGHTS[np.argmin(loss, 0)]                                     # (L,)
        return {"ps": ps, "w": w[:, None]}

    def ppf(self, p, target, prob):
        prob = np.asarray(prob, float)
        if prob.ndim == 1:
            prob = prob[:, None, None]
        if prob.shape[1:] != target.fcst.shape[1:]:
            prob = np.broadcast_to(prob, (prob.shape[0],) + target.fcst.shape[1:])
        # quantile functions evaluated on a fixed grid, then interpolated at the requested levels
        qg = self._q(p["ps"], target, LEVELS[:, None, None], p["w"])
        qg = np.sort(qg, 0)
        return empirical_quantile(qg, prob)

    def predict(self, p, target: Target):
        lev = ecc_levels(target.fcst, target.tie_rank)
        out = self.ppf(p, target, lev)
        if self.var == "prcp":
            out = np.maximum(out, 0.0)
        return out, np.zeros(target.fcst.shape[1:], np.int8)
