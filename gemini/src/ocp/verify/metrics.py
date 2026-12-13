"""Deterministic and probabilistic verification metrics (§6 + Neon/GPT v4.6 ECC consensus)."""
from __future__ import annotations

import numpy as np
from scipy.special import erf
from scipy.stats import norm

from ocp.clim.calendar import tercile_categories, tercile_probabilities


def crps_ensemble(
    members: np.ndarray,
    obs: np.ndarray,
    *,
    fair: bool = False,
    is_deterministic_quantiles: bool = False,
    axis: int = 0,
) -> np.ndarray:
    """Exact O(M log M) ensemble CRPS (empirical or fair).

    Parameters
    ----------
    members : array with member dimension on `axis` (size M).
    obs     : array broadcastable to `members` without `axis`.
    fair    : if True, applies Ferro (2014) unbiased finite-ensemble correction (M -> M-1).
              FORBIDDEN for deterministic quantile/ECC outputs (Neon/GPT v4.6 consensus).
    """
    if fair and is_deterministic_quantiles:
        raise ValueError("fair CRPS must NOT be applied to deterministic quantile / ECC members (Neon/GPT v4.6).")

    x = np.moveaxis(np.asarray(members, dtype=np.float64), axis, -1)
    y = np.asarray(obs, dtype=np.float64)
    m = x.shape[-1]
    if fair and m < 2:
        raise ValueError("fair CRPS requires at least 2 members")

    term1 = np.mean(np.abs(x - y[..., None]), axis=-1)
    xs = np.sort(x, axis=-1)
    weights = 2.0 * np.arange(m, dtype=np.float64) + 1.0 - m
    denom = float(m * (m - 1)) if fair else float(m * m)
    spread_term = np.sum(xs * weights, axis=-1) / denom
    return term1 - spread_term


def crps_gaussian(mu: np.ndarray, sigma: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Exact closed-form CRPS for Normal(mu, sigma^2)."""
    mu_a = np.asarray(mu, dtype=np.float64)
    sig_a = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-12)
    y = np.asarray(obs, dtype=np.float64)
    z = (y - mu_a) / sig_a
    cdf = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    pdf = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    return sig_a * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / np.sqrt(np.pi))


def crps_censored_normal(mu: np.ndarray, sigma: np.ndarray, obs: np.ndarray, lower: float = 0.0) -> np.ndarray:
    """Exact closed-form CRPS for a normal distribution left-censored at `lower` (Gneiting et al. 2006)."""
    mu_a = np.asarray(mu, dtype=np.float64)
    sig_a = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-12)
    y = np.maximum(np.asarray(obs, dtype=np.float64), lower)
    z = (y - mu_a) / sig_a
    zl = (lower - mu_a) / sig_a
    Phi_z = norm.cdf(z)
    phi_z = norm.pdf(z)
    Phi_zl = norm.cdf(zl)
    phi_zl = norm.pdf(zl)
    Phi_zl_s2 = norm.cdf(zl * np.sqrt(2.0))
    return sig_a * (
        z * (2.0 * Phi_z - 1.0)
        + 2.0 * phi_z
        - zl * (Phi_zl ** 2)
        - 2.0 * phi_zl * Phi_zl
        - (1.0 / np.sqrt(np.pi)) * (1.0 - Phi_zl_s2)
    )


def crps_quantiles(quantiles: np.ndarray, obs: np.ndarray, axis: int = 0) -> np.ndarray:
    """Continuous CRPS approximation via K midpoint quantiles (p_k = (k - 0.5) / K), empirical formula."""
    return crps_ensemble(quantiles, obs, fair=False, is_deterministic_quantiles=True, axis=axis)


def rps_probs(probs: np.ndarray, obs_cat: np.ndarray) -> np.ndarray:
    """Exact 3-category Ranked Probability Score from probabilities (..., 3) [BN, NN, AN]."""
    p = np.asarray(probs, dtype=np.float64)
    c = np.asarray(obs_cat, dtype=np.int8)
    cdf_p1 = p[..., 0]
    cdf_p2 = p[..., 0] + p[..., 1]
    cdf_o1 = (c == 0).astype(np.float64)
    cdf_o2 = (c <= 1).astype(np.float64)
    return (cdf_p1 - cdf_o1) ** 2 + (cdf_p2 - cdf_o2) ** 2


def rps_ensemble(
    members: np.ndarray,
    obs: np.ndarray,
    p33: np.ndarray,
    p66: np.ndarray,
    *,
    fair: bool = False,
    is_deterministic_quantiles: bool = False,
    axis: int = 0,
) -> np.ndarray:
    """3-category RPS for ensemble members (empirical or Ferro 2014 fair RPS)."""
    if fair and is_deterministic_quantiles:
        raise ValueError("fair RPS must NOT be applied to deterministic quantile / ECC members (Neon/GPT v4.6).")

    x = np.moveaxis(np.asarray(members, dtype=np.float64), axis, 0)
    m = x.shape[0]
    probs = tercile_probabilities(x, p33, p66)
    obs_cat = tercile_categories(obs, p33, p66)
    rps = rps_probs(probs, obs_cat)
    if fair:
        if m < 2:
            raise ValueError("fair RPS requires at least 2 members")
        f1 = probs[..., 0]
        f2 = probs[..., 0] + probs[..., 1]
        # Unbiased adjustment for each cumulative Brier score component (Ferro 2014)
        rps = rps - (f1 * (1.0 - f1) + f2 * (1.0 - f2)) / (m - 1.0)
    return rps


def gaussian_tercile_probs(mu: np.ndarray, sigma: np.ndarray, p33: np.ndarray, p66: np.ndarray) -> np.ndarray:
    """Exact 3-category probabilities [BN, NN, AN] for Normal(mu, sigma^2)."""
    sig = np.maximum(sigma, 1e-12)
    p_bn = norm.cdf((p33 - mu) / sig)
    p_le_66 = norm.cdf((p66 - mu) / sig)
    p_an = np.clip(1.0 - p_le_66, 0.0, 1.0)
    p_nn = np.clip(p_le_66 - p_bn, 0.0, 1.0)
    probs = np.stack([p_bn, p_nn, p_an], axis=-1)
    probs /= probs.sum(axis=-1, keepdims=True)
    return probs


def brier_score_category(probs: np.ndarray, obs_cat: np.ndarray, cat_idx: int) -> np.ndarray:
    """Brier score for a single category (0=BN, 1=NN, 2=AN)."""
    p = np.asarray(probs, dtype=np.float64)[..., cat_idx]
    o = (np.asarray(obs_cat) == cat_idx).astype(np.float64)
    return (p - o) ** 2


def roc_auc_binary(prob: np.ndarray, obs_binary: np.ndarray) -> float:
    """Exact Mann-Whitney U / rank-based ROC AUC handling ties."""
    p = np.asarray(prob, dtype=np.float64).ravel()
    y = np.asarray(obs_binary, dtype=bool).ravel()
    valid = np.isfinite(p)
    p, y = p[valid], y[valid]
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p)
    p_sorted = p[order]
    y_sorted = y[order]
    # Average ranks for ties
    ranks = np.empty(len(p), dtype=np.float64)
    i = 0
    while i < len(p):
        j = i + 1
        while j < len(p) and p_sorted[j] == p_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    sum_pos_ranks = ranks[y_sorted].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def reliability_resolution_decomposition(
    prob: np.ndarray,
    obs_binary: np.ndarray,
    n_bins: int = 10,
) -> dict[str, object]:
    """Murphy (1973) Brier score decomposition: BS = Reliability - Resolution + Uncertainty."""
    p = np.clip(np.asarray(prob, dtype=np.float64).ravel(), 0.0, 1.0)
    o = np.asarray(obs_binary, dtype=np.float64).ravel()
    valid = np.isfinite(p) & np.isfinite(o)
    p, o = p[valid], o[valid]
    n = len(p)
    if n == 0:
        return {"bs": np.nan, "reliability": np.nan, "resolution": np.nan, "uncertainty": np.nan, "bins": []}

    o_bar = float(o.mean())
    unc = o_bar * (1.0 - o_bar)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)

    rel = 0.0
    res = 0.0
    bins_info = []
    for b in range(n_bins):
        m = bin_idx == b
        nb = int(m.sum())
        if nb == 0:
            continue
        p_k = float(p[m].mean())
        o_k = float(o[m].mean())
        rel += (nb / n) * (p_k - o_k) ** 2
        res += (nb / n) * (o_k - o_bar) ** 2
        bins_info.append({"bin": b, "count": nb, "mean_prob": p_k, "obs_freq": o_k})
    bs = float(np.mean((p - o) ** 2))
    return {
        "bs": bs,
        "reliability": float(rel),
        "resolution": float(res),
        "uncertainty": float(unc),
        "sharpness_std": float(p.std(ddof=0)),
        "bins": bins_info,
    }


def pinball_loss(pred_q: np.ndarray, obs: np.ndarray, q: float = 0.90) -> np.ndarray:
    """Quantile pinball loss at level q (e.g. P90 for precipitation)."""
    diff = np.asarray(obs, dtype=np.float64) - np.asarray(pred_q, dtype=np.float64)
    return np.where(diff >= 0.0, q * diff, (q - 1.0) * diff)


def deterministic_metrics(
    ens_mean: np.ndarray,
    obs: np.ndarray,
    clim_mean: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute Bias, MAE, RMSE, ACC, MSSS over a 1D/ND aligned sample array."""
    f = np.asarray(ens_mean, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    err = f - y
    if weights is None:
        bias = float(np.mean(err))
        mae = float(np.mean(np.abs(err)))
        mse = float(np.mean(err ** 2))
        rmse = float(np.sqrt(mse))
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        bias = float(np.sum(w * err))
        mae = float(np.sum(w * np.abs(err)))
        mse = float(np.sum(w * (err ** 2)))
        rmse = float(np.sqrt(mse))

    acc = float("nan")
    msss = float("nan")
    if clim_mean is not None:
        c = np.asarray(clim_mean, dtype=np.float64)
        fa = (f - c).ravel()
        oa = (y - c).ravel()
        if np.std(fa) > 1e-12 and np.std(oa) > 1e-12:
            acc = float(np.corrcoef(fa, oa)[0, 1])
        mse_c = float(np.mean((c - y) ** 2)) if weights is None else float(np.sum(w * ((c - y) ** 2)))
        if mse_c > 1e-12:
            msss = float(1.0 - mse / mse_c)
    return {"bias": bias, "mae": mae, "rmse": rmse, "acc": acc, "msss": msss}


def pit_randomized(members: np.ndarray, obs: np.ndarray, seed: int = 20261212, axis: int = 0) -> np.ndarray:
    """Randomized PIT for ensemble members (properly handles ties such as precipitation zeros)."""
    x = np.moveaxis(np.asarray(members, dtype=np.float64), axis, 0)
    y = np.asarray(obs, dtype=np.float64)
    m = x.shape[0]
    n_less = np.sum(x < y[None, ...], axis=0)
    n_eq = np.sum(x == y[None, ...], axis=0)
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, size=y.shape)
    return (n_less + u * (n_eq + 1.0)) / (m + 1.0)


def spread_error_ratio(members: np.ndarray, obs: np.ndarray, axis: int = 0) -> float:
    """Ratio of RMS ensemble spread (with M/(M+1) inflation adjustment) to RMSE of ensemble mean."""
    x = np.moveaxis(np.asarray(members, dtype=np.float64), axis, 0)
    y = np.asarray(obs, dtype=np.float64)
    m = x.shape[0]
    mu = np.mean(x, axis=0)
    var_ens = np.var(x, axis=0, ddof=1)
    # Standard finite-ensemble spread-error relation: E[(mu-y)^2] = ((M+1)/M) * E[var_ens]
    rms_spread = float(np.sqrt(np.mean(((m + 1.0) / m) * var_ens)))
    rmse = float(np.sqrt(np.mean((mu - y) ** 2)))
    return float(rms_spread / rmse) if rmse > 1e-12 else float("nan")
