"""M8: EMOS / NGR fitted by minimum CRPS (§5.2), vectorised over lead and cell.

Temperature (NGR): standardised by the training statistics, mu = a + b * z_em, sigma = exp(c) — the
predictive spread comes from the residuals, not from the members (option "residual spread", §4.8), because
hindcast members are weighted averages whose spread is not comparable with forecast members (§2.5).
Finite-ensemble correction (§5.1): the noise variance of the ensemble mean is computed separately for
the hindcast (own member count, own member variance) and the forecast, and b^2 times their difference is
removed from the predictive variance (floored at half of it).

Precipitation (censored transformed-normal EMOS): sqrt(obs) ~ N(mu, sigma) left-censored at 0,
mu = a + b * z_em where z_em is the standardised mean of sqrt(members), sigma = exp(c).

The CRPS is minimised with Adam on analytic gradients, all cells at once. Cells whose fit is not finite
fall back to M1 (flag 3). Members are produced by ECC from the predictive distribution.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from .base import FLAG_NO_CONVERGENCE, Method, Target, Train, ecc_levels, empirical_quantile, normal_ppf
from .classic import M1MeanBias

SQRT_PI = np.sqrt(np.pi)
INV_SQRT_2PI = 1 / np.sqrt(2 * np.pi)
ITERS = 30


def _pdf(z):
    return INV_SQRT_2PI * np.exp(-0.5 * z * z)


def _terms(y, mu, sig, censored):
    """CRPS, its first derivatives (mu, sigma) and second derivatives (mu-mu, mu-sigma, sigma-sigma)."""
    z = (y - mu) / sig
    Pz, pz = ndtr(z), _pdf(z)
    crps = sig * (z * (2 * Pz - 1) + 2 * pz - 1 / SQRT_PI)
    gm, gs = -(2 * Pz - 1), 2 * pz - 1 / SQRT_PI
    hmm, hms, hss = 2 * pz / sig, 2 * z * pz / sig, 2 * z * z * pz / sig
    if censored:                       # left-censored at 0: subtract sigma * T(l), l = -mu / sigma
        l = -mu / sig
        Pl, pl = ndtr(l), _pdf(l)
        P2 = ndtr(np.sqrt(2) * l)
        U = 2 * pl * Pl - P2 / SQRT_PI
        crps = crps - sig * (l * Pl ** 2 + U)
        gm, gs = gm + Pl ** 2, gs - U
        hmm, hms, hss = hmm - 2 * Pl * pl / sig, hms - 2 * l * Pl * pl / sig, hss - 2 * l * l * Pl * pl / sig
    return crps, gm, gs, hmm, hms, hss


def crps_cens_normal(y, mu, sig):
    return _terms(y, mu, sig, True)[0]


def fit_crps(zx, y, a0, b0, c0, censored=False, iters=ITERS):
    """Minimise mean CRPS of N(a + b zx, exp(c)) (optionally left-censored at 0) over axis 0, every
    trailing cell at once: damped Newton steps on the analytic gradient and Hessian; a step is kept
    only where it lowers the loss, otherwise the damping of that cell grows.

    zx, y: (n, ...); a0, b0, c0: (...) start values. Returns a, b, c (...), final mean CRPS."""
    th = np.stack(np.broadcast_arrays(np.asarray(a0, float), np.asarray(b0, float), np.asarray(c0, float)), -1)
    th = th.copy()
    lam = np.full(th.shape[:-1], 1e-3)

    def loss(t):
        return _terms(y, t[..., 0] + t[..., 1] * zx, np.exp(t[..., 2]), censored)[0].mean(0)

    cur = loss(th)
    eye = np.eye(3)
    for _ in range(iters):
        a, b, c = th[..., 0], th[..., 1], th[..., 2]
        sig = np.exp(c)
        _, gm, gs, hmm, hms, hss = _terms(y, a + b * zx, sig, censored)
        x = zx
        g = np.stack([gm.mean(0), (gm * x).mean(0), (gs * sig).mean(0)], -1)
        H = np.empty(th.shape + (3,))
        H[..., 0, 0] = hmm.mean(0)
        H[..., 0, 1] = H[..., 1, 0] = (hmm * x).mean(0)
        H[..., 1, 1] = (hmm * x * x).mean(0)
        H[..., 0, 2] = H[..., 2, 0] = (hms * sig).mean(0)
        H[..., 1, 2] = H[..., 2, 1] = (hms * sig * x).mean(0)
        H[..., 2, 2] = (hss * sig * sig + gs * sig).mean(0)
        Hd = H + (lam[..., None, None] * (np.abs(np.diagonal(H, axis1=-2, axis2=-1)).mean(-1)[..., None, None] + 1e-6)) * eye
        try:
            step = np.linalg.solve(Hd, g[..., None])[..., 0]
        except np.linalg.LinAlgError:
            step = g
        step = np.where(np.isfinite(step), step, 0.0)
        step = np.clip(step, -1.0, 1.0)
        new = th - step
        new[..., 2] = np.clip(new[..., 2], -6.0, 3.0)
        nl = loss(new)
        ok = nl <= cur
        th = np.where(ok[..., None], new, th)
        cur = np.where(ok, nl, cur)
        lam = np.where(ok, np.maximum(lam / 3, 1e-6), lam * 10)
        if np.abs(step).max() < 1e-7:
            break
    return th[..., 0], th[..., 1], th[..., 2], cur


def _std(v, axis=0):
    s = v.std(axis, ddof=1)
    return np.where(s > 0, s, 1.0)


class M8EMOS(Method):
    code = "M8"
    kind = "distribution"

    def __init__(self, var, label=None, **options):
        super().__init__(var, label, **options)
        self._m1 = M1MeanBias(var)

    def _tf(self, a):
        return np.sqrt(np.maximum(a, 0.0)) if self.var == "prcp" else a

    def fit(self, train: Train):
        h = self._tf(train.hcst)
        em = h.mean(1)                                                   # (Y, L, C)
        y = self._tf(train.obs)
        me, se = em.mean(0), _std(em)
        ze = (em - me) / se
        p = {"me": me, "se": se, "n": em.shape[0], "m1": self._m1.fit(train), "mh": h.shape[1],
             "vh": (h.var(1, ddof=1).mean(0) / h.shape[1]) / se ** 2 if h.shape[1] > 1 else np.zeros_like(me)}
        r = np.clip(np.nan_to_num(((ze - ze.mean(0)) * (y - y.mean(0))).sum(0)
                                  / np.sqrt(((ze - ze.mean(0)) ** 2).sum(0) * ((y - y.mean(0)) ** 2).sum(0) + 1e-30)),
                    0.0, 0.99)
        if self.var == "t15m":
            mo, so = y.mean(0), _std(y)
            zy = (y - mo) / so
            a, b, c, _ = fit_crps(ze, zy, 0.0 * mo, r, 0.5 * np.log(1 - r ** 2 + 1e-3))
            p.update(mo=mo, so=so)
        else:
            so = _std(y)
            zy = y / so
            a0 = y.mean(0) / so
            a, b, c, _ = fit_crps(ze, zy, a0, r, 0.5 * np.log(1 - r ** 2 + 1e-3), censored=True)
            p.update(so=so)
        bad = ~(np.isfinite(a) & np.isfinite(b) & np.isfinite(c))
        p.update(a=np.where(bad, 0, a), b=np.where(bad, 0, b), c=np.where(bad, 0, c), bad=bad)
        return p

    # pooling interface (§4.5, §4.7): slope and log-spread in standardised units
    def param_coefs(self, p) -> dict:
        return {"b": p["b"], "c": p["c"]}

    def set_pooled(self, p, pooled):
        p["b"], p["c"] = pooled["b"], pooled["c"]

    def _musig(self, p, target: Target):
        h = self._tf(target.fcst)
        z = (h.mean(0) - p["me"]) / p["se"]
        mu = p["a"] + p["b"] * z
        var = np.exp(2 * p["c"])
        if self.options.get("fe", True) and h.shape[0] > 1:
            vf = (h.var(0, ddof=1) / h.shape[0]) / p["se"] ** 2
            var = np.maximum(var - p["b"] ** 2 * (p["vh"] - vf), 0.5 * var)
        return mu, np.sqrt(var)

    def gaussian(self, p, target):
        if self.var != "t15m":
            return None
        mu, sig = self._musig(p, target)
        return p["mo"] + p["so"] * mu, p["so"] * sig

    def ppf(self, p, target, prob):
        prob = np.asarray(prob, float)
        if self.var == "t15m":
            mu, sig = self.gaussian(p, target)
            out = mu + sig * normal_ppf(prob)
        else:
            mu, sig = self._musig(p, target)
            out = (p["so"] * np.maximum(mu + sig * normal_ppf(prob), 0.0)) ** 2
        if p["bad"].any():
            m1, _ = self._m1.predict(p["m1"], target)
            q = empirical_quantile(np.sort(m1, 0), np.broadcast_to(prob, out.shape))
            out = np.where(p["bad"], q, out)
        return out

    def predict(self, p, target: Target):
        lev = ecc_levels(target.fcst, target.tie_rank)
        out = self.ppf(p, target, lev)
        flags = np.where(p["bad"], FLAG_NO_CONVERGENCE, 0).astype(np.int8)
        return out, flags
