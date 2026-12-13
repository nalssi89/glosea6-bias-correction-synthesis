"""Proper scores (§6). Ensembles carry members on axis `axis` (default 0); results drop that axis.

CRPS conventions (§6 table, Neon v4.6 review):
- member methods in experiment A: fair CRPS / fair RPS (members are exchangeable samples)
- members built from quantile levels (r-0.5)/M (ECC, distribution methods): never fair; score the
  continuous distribution instead (crps_gaussian / crps_quantiles)
- experiments B/C: the delivered members, empirical CRPS / RPS
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


def crps_ensemble(ens: np.ndarray, y: np.ndarray, fair: bool = False, axis: int = 0) -> np.ndarray:
    x = np.moveaxis(np.asarray(ens, float), axis, -1)
    y = np.asarray(y, float)
    m = x.shape[-1]
    if fair and m < 2:
        raise ValueError("fair CRPS needs at least two members")
    dist = np.abs(x - y[..., None]).mean(-1)
    xs = np.sort(x, axis=-1)
    coef = 2.0 * np.arange(1, m + 1) - m - 1                    # sum_{i<j} |xi-xj| = sum_i coef_i x_(i)
    pair_sum = (xs * coef).sum(-1)                              # = half of the double sum
    denom = m * (m - 1) if fair else m * m
    return dist - pair_sum / denom


def crps_gaussian(mu, sigma, y) -> np.ndarray:
    mu, sigma, y = (np.asarray(a, float) for a in (mu, sigma, y))
    z = (y - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))


def quantile_levels(k: int = 99) -> np.ndarray:
    return (np.arange(1, k + 1) - 0.5) / k


def crps_quantiles(q: np.ndarray, y: np.ndarray, levels: np.ndarray | None = None, axis: int = 0) -> np.ndarray:
    """CRPS of a distribution given by quantiles at `levels` (2 x mean pinball loss)."""
    q = np.moveaxis(np.asarray(q, float), axis, -1)
    levels = quantile_levels(q.shape[-1]) if levels is None else np.asarray(levels)
    d = np.asarray(y, float)[..., None] - q
    return 2.0 * np.mean(np.where(d >= 0, levels * d, (levels - 1) * d), axis=-1)


def rps_probs(p: np.ndarray, obs_cat: np.ndarray, fair_m: int | None = None) -> np.ndarray:
    """RPS for tercile probabilities p (..., 3) and observed category (0/1/2).

    fair_m: if the probabilities are member counts of an M-member ensemble, subtract the finite-ensemble
    term P_k (1 - P_k) / (M - 1) on each cumulative category (fair RPS).
    """
    p = np.asarray(p, float)
    cp = np.cumsum(p, axis=-1)[..., :2]
    co = np.stack([(obs_cat <= 0), (obs_cat <= 1)], axis=-1).astype(float)
    r = ((cp - co) ** 2).sum(-1)
    if fair_m is not None:
        if fair_m < 2:
            raise ValueError("fair RPS needs at least two members")
        r = r - (cp * (1 - cp)).sum(-1) / (fair_m - 1)
    return r
