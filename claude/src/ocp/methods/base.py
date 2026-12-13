"""Common interface (§5.1): fit(train) -> params, predict(params, target) -> corrected members.

Arrays are vectorised over lead (L) and cell (C):
  train.hcst (Y, Mh, L, C), train.obs (Y, L, C), train.t (Y, L) valid-start year
  target.fcst (M, L, C), target.t (L,), target.tie_rank (M, L)
Members are returned as (M, L, C); `flags` (L, C) records fallback rules (codes below).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

FLAG_NONE = 0
FLAG_ZERO_SPREAD = 1       # training model spread 0 -> mean correction only
FLAG_PRCP_CLIM = 2         # training model mean < 0.1 mm -> climatological quantiles by tie order
FLAG_NO_CONVERGENCE = 3    # iterative fit failed -> M1
FLAG_NAMES = {0: "none", 1: "zero_spread_mean_only", 2: "prcp_model_mean_below_0.1mm_clim_quantiles",
              3: "no_convergence_m1"}
PRCP_MIN_MEAN = 0.1        # mm


@dataclass
class Train:
    hcst: np.ndarray
    obs: np.ndarray
    t: np.ndarray


@dataclass
class Target:
    fcst: np.ndarray
    t: np.ndarray
    tie_rank: np.ndarray
    extra: dict = field(default_factory=dict)


def tie_order(init: str, product: str, lead: int, members, seed: int = 20261212) -> np.ndarray:
    """Shared tie-break rank (0..M-1) per member, fixed by (init, product, lead, seed, member number).

    Independent of the order in which members are supplied and identical for every cell (§5.1).
    """
    members = np.asarray(members)
    key = f"{seed}|{init}|{product}|{lead}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
    perm = rng.permutation(len(members))
    by_number = np.argsort(members, kind="stable")
    rank = np.empty(len(members), dtype=np.int64)
    rank[by_number] = perm
    return rank


def tie_ranks(init: str, product: str, members, n_leads: int, seed: int = 20261212) -> np.ndarray:
    return np.stack([tie_order(init, product, l, members, seed) for l in range(n_leads)], axis=1)


def member_ranks(x: np.ndarray, tie_rank: np.ndarray) -> np.ndarray:
    """Ranks 1..M along axis 0 of x (M, L, C); equal values are ordered by tie_rank (M, L)."""
    M = x.shape[0]
    perm = np.argsort(tie_rank, axis=0)                                  # (M, L)
    permb = np.broadcast_to(perm[:, :, None], x.shape)
    xp = np.take_along_axis(x, permb, axis=0)
    order = np.argsort(xp, axis=0, kind="stable")
    rp = np.empty_like(order)
    np.put_along_axis(rp, order, np.broadcast_to(np.arange(M)[:, None, None], x.shape), axis=0)
    ranks = np.empty_like(rp)
    np.put_along_axis(ranks, permb, rp, axis=0)
    return ranks + 1


def ecc_levels(x: np.ndarray, tie_rank: np.ndarray) -> np.ndarray:
    """Probability level (r - 0.5) / M for each raw member (ECC, §5.1)."""
    return (member_ranks(x, tie_rank) - 0.5) / x.shape[0]


def empirical_quantile(sorted_sample: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Quantile of a sorted sample (n, L, C) at levels p (K, L, C): plotting positions (i-0.5)/n,
    linear in between and constant beyond the outermost positions."""
    n = sorted_sample.shape[0]
    p = np.asarray(p, float)
    if p.ndim == sorted_sample.ndim - 1:
        p = p[None]
    f = np.clip(p * n - 0.5, 0.0, n - 1.0)
    i0 = np.floor(f).astype(np.int64)
    i1 = np.minimum(i0 + 1, n - 1)
    w = f - i0
    lo = np.take_along_axis(sorted_sample, i0, axis=0)
    hi = np.take_along_axis(sorted_sample, i1, axis=0)
    return lo * (1 - w) + hi * w


def _gather(s, idx):
    """s (n, L, C), idx (K, L, C) -> (K, L, C)."""
    return np.take_along_axis(s, idx, axis=0)


def ecdf_levels(sorted_train: np.ndarray, x: np.ndarray, tie_rank: np.ndarray) -> np.ndarray:
    """Non-exceedance level of each member x (M, L, C) in a sorted training sample (n, L, C).

    Plotting positions (i - 0.5)/n with linear interpolation; members tied with training values
    (e.g. zero precipitation) are spread uniformly over the tied block [lo/n, hi/n] in tie order.
    """
    n = sorted_train.shape[0]
    M = x.shape[0]
    lo = np.zeros(x.shape, dtype=np.int64)
    hi = np.zeros(x.shape, dtype=np.int64)
    for i in range(n):                                     # n <= 210; memory-light counting
        ti = sorted_train[i][None]
        lo += ti < x
        hi += ti <= x
    # interpolation for members not tied with the training sample
    i_lo = np.clip(lo - 1, 0, n - 1)
    i_hi = np.clip(lo, 0, n - 1)
    a = _gather(sorted_train, i_lo)
    b = _gather(sorted_train, i_hi)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(b > a, (x - a) / (b - a), 0.0)
    p_interp = (lo - 0.5 + frac) / n
    p_interp = np.where(lo == 0, 0.5 / n, np.where(lo >= n, (n - 0.5) / n, p_interp))
    # tied members: order j among forecast members sharing the value
    eq = x[:, None] == x[None, :]                         # (M, M, L, C)
    k = eq.sum(1)
    before = (eq & (tie_rank[None, :, :, None] < tie_rank[:, None, :, None])).sum(1)
    p_tie = (lo + (hi - lo) * (before + 0.5) / k) / n
    return np.where(hi > lo, p_tie, p_interp)


def normal_ppf(p):
    return norm.ppf(np.clip(p, 1e-12, 1 - 1e-12))


class Method:
    code = "M?"
    kind = "member"        # "member" | "distribution" (members from ECC, scored continuously in A)

    def __init__(self, var: str, label: str | None = None, **options):
        self.var = var
        self.options = options
        self.label = label or self.code

    def fit(self, train: Train) -> dict:
        raise NotImplementedError

    def predict(self, params: dict, target: Target) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    # distribution methods only
    def ppf(self, params: dict, target: Target, p: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def gaussian(self, params: dict, target: Target):
        """(mu, sigma) if the predictive distribution is Gaussian, else None."""
        return None

    # coefficient pooling (§4.5 window, §4.7 region) — regression methods only
    def param_coefs(self, params: dict) -> dict | None:
        """Poolable coefficients (each (L, C)) taken from fitted params, or None."""
        return None

    def set_pooled(self, params: dict, pooled: dict) -> None:
        raise NotImplementedError(f"{self.code} has no poolable coefficients")

    def describe(self) -> str:
        return f"{self.code}({', '.join(f'{k}={v}' for k, v in sorted(self.options.items()))})"
