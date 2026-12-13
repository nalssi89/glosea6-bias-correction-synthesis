"""Classic bias-correction methods M0–M6, vectorized across G grids (§5.1–5.2)."""
from __future__ import annotations

import numpy as np
from scipy.special import gammainc, gammaincinv
from scipy.stats import gamma as scipy_gamma

from ocp.methods.base import (
    FALLBACK_LOW_PRCP_CLIM,
    FALLBACK_NONE,
    FALLBACK_ZERO_SPREAD_M1,
    FitBundle,
    PredictOutput,
    ecc_assign_from_quantiles,
)


def _linear_trend(years: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit intercept_at_mean and slope along axis 0. `values`: (N, ...), `years`: (N,)."""
    t = np.asarray(years, dtype=np.float64)
    t_bar = float(t.mean())
    dt = t - t_bar
    denom = float(np.dot(dt, dt))
    y_bar = np.mean(values, axis=0)
    if denom < 1e-12:
        slope = np.zeros_like(y_bar)
    else:
        slope = np.tensordot(dt, values - y_bar, axes=([0], [0])) / denom
    return y_bar, slope  # prediction at year y is y_bar + slope * (y - t_bar)


def _apply_prcp_low_mean_fallback(
    pred: np.ndarray,          # (M, G) modified in place or returned
    fallback: np.ndarray,      # (G,) int8
    low_mask: np.ndarray,      # (G,) bool
    train_obs: np.ndarray,     # (N_cases, G) strictly training-fold obs (GPT v4.6 §5)
    raw_fcst: np.ndarray,      # (M, G)
    member_numbers: np.ndarray,
    *,
    init_date: str,
    scale: str,
    lead: str,
    base_seed: int = 20261212,
) -> tuple[np.ndarray, np.ndarray]:
    """Fallback when training model prcp mean < 0.1 mm: assign training-obs quantiles via shared tie order (§5.1)."""
    if not np.any(low_mask):
        return pred, fallback
    M = raw_fcst.shape[0]
    p_levels = (np.arange(1, M + 1, dtype=np.float64) - 0.5) / M
    low_idx = np.nonzero(low_mask)[0]
    q_low = np.quantile(train_obs[:, low_idx], p_levels, axis=0, method="linear")
    assigned = ecc_assign_from_quantiles(
        q_low,
        raw_fcst[:, low_idx],
        member_numbers,
        init_date=init_date,
        scale=scale,
        lead=lead,
        base_seed=base_seed,
    )
    out = pred.copy()
    fb = fallback.copy()
    out[:, low_idx] = np.maximum(assigned, 0.0)
    fb[low_idx] = FALLBACK_LOW_PRCP_CLIM
    return out, fb


def _weighted_mean(arr: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    if weights is None:
        return np.mean(arr, axis=0)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    return np.tensordot(w, arr, axes=([0], [0]))


# ---------------------------------------------------------------------------
# M0: RAW (no bias correction, pass-through)
# ---------------------------------------------------------------------------
def fit_predict_m0(
    bundle: FitBundle,
    fcst: np.ndarray,
    member_numbers: np.ndarray,
    target_year: float,
    **kwargs,
) -> PredictOutput:
    out = np.asarray(fcst, dtype=np.float64).copy()
    if bundle.var == "prcp":
        np.maximum(out, 0.0, out=out)
    return PredictOutput(
        members=out,
        fallback_flag=np.full(out.shape[1], FALLBACK_NONE, dtype=np.int8),
        construction="sample_member",
    )


# ---------------------------------------------------------------------------
# M1: Mean Bias Correction (additive for t15m, multiplicative for prcp)
# ---------------------------------------------------------------------------
def fit_predict_m1(
    bundle: FitBundle,
    fcst: np.ndarray,
    member_numbers: np.ndarray,
    target_year: float,
    *,
    trend: str = "none",
    init_date: str = "20240101",
    base_seed: int = 20261212,
    **kwargs,
) -> PredictOutput:
    G = fcst.shape[1]
    hcst_ens_mean = bundle.hcst.mean(axis=1)  # (N, G)
    obs = bundle.obs                          # (N, G)
    w = bundle.case_weights
    fb = np.full(G, FALLBACK_NONE, dtype=np.int8)

    if bundle.var == "t15m":
        if trend == "linear_detrend_restore":
            t_bar = float(bundle.years.mean())
            hm_bar, b_h = _linear_trend(bundle.years, hcst_ens_mean)
            o_bar, b_o = _linear_trend(bundle.years, obs)
            shift = (o_bar + b_o * (target_year - t_bar)) - (hm_bar + b_h * (target_year - t_bar))
        else:
            shift = _weighted_mean(obs, w) - _weighted_mean(hcst_ens_mean, w)
        pred = fcst + shift[None, :]
        return PredictOutput(members=pred, fallback_flag=fb, construction="sample_member")

    # Precipitation: multiplicative mean bias correction with < 0.1 mm fallback (§5.1)
    h_mean = _weighted_mean(hcst_ens_mean, w)
    o_mean = _weighted_mean(obs, w)
    low = h_mean < 0.1
    safe_h = np.where(low, 1.0, h_mean)
    ratio = np.where(low, 1.0, o_mean / safe_h)
    pred = np.maximum(fcst * ratio[None, :], 0.0)
    pred, fb = _apply_prcp_low_mean_fallback(
        pred, fb, low, obs, fcst, member_numbers, init_date=init_date, scale=bundle.scale, lead=bundle.lead, base_seed=base_seed
    )
    return PredictOutput(members=pred, fallback_flag=fb, construction="sample_member")


# ---------------------------------------------------------------------------
# M2: Mean-Variance Adjustment (MVA; sqrt/log1p transformed space for prcp)
# ---------------------------------------------------------------------------
def fit_predict_m2(
    bundle: FitBundle,
    fcst: np.ndarray,
    member_numbers: np.ndarray,
    target_year: float,
    *,
    trend: str = "none",
    prcp_transform: str = "sqrt",
    spatial_pooling: str = "gridwise",
    init_date: str = "20240101",
    base_seed: int = 20261212,
    **kwargs,
) -> PredictOutput:
    G = fcst.shape[1]
    fb = np.full(G, FALLBACK_NONE, dtype=np.int8)

    if bundle.var == "t15m":
        h = bundle.hcst  # (N, M_h, G)
        o = bundle.obs   # (N, G)
        f = fcst         # (M, G)
        if trend == "linear_detrend_restore":
            t_bar = float(bundle.years.mean())
            hm_bar, b_h = _linear_trend(bundle.years, h.mean(axis=1))
            o_bar, b_o = _linear_trend(bundle.years, o)
            h_res = h - (hm_bar[None, :] + b_h[None, :] * (bundle.years[:, None] - t_bar))[:, None, :]
            o_res = o - (o_bar[None, :] + b_o[None, :] * (bundle.years[:, None] - t_bar))
            mu_h = hm_bar + b_h * (target_year - t_bar)
            mu_o = o_bar + b_o * (target_year - t_bar)
            sd_h = np.std(h_res.reshape(-1, G), axis=0, ddof=1)
            sd_o = np.std(o_res, axis=0, ddof=1)
        else:
            mu_h = np.mean(h.reshape(-1, G), axis=0)
            mu_o = np.mean(o, axis=0)
            sd_h = np.std(h.reshape(-1, G), axis=0, ddof=1)
            sd_o = np.std(o, axis=0, ddof=1)

        zero_sd = sd_h < 1e-10
        ratio = np.where(zero_sd, 1.0, sd_o / np.where(zero_sd, 1.0, sd_h))
        if spatial_pooling != "gridwise" and bundle.region_groups is not None:
            for grp_id in np.unique(bundle.region_groups):
                gm = (bundle.region_groups == grp_id) & (~zero_sd)
                if gm.any():
                    ratio[gm] = float(np.median(ratio[gm]))
        fb[zero_sd] = FALLBACK_ZERO_SPREAD_M1
        pred = mu_o[None, :] + (f - mu_h[None, :]) * ratio[None, :]
        return PredictOutput(members=pred, fallback_flag=fb, construction="sample_member")

    # Precipitation in transformed space (sqrt or log1p), guaranteeing non-negativity (§5.2)
    def fwd(x: np.ndarray) -> np.ndarray:
        xc = np.maximum(x, 0.0)
        return np.sqrt(xc) if prcp_transform == "sqrt" else np.log1p(xc)

    def inv(z: np.ndarray) -> np.ndarray:
        zc = np.maximum(z, 0.0)
        return zc * zc if prcp_transform == "sqrt" else np.expm1(zc)

    hz = fwd(bundle.hcst)
    oz = fwd(bundle.obs)
    fz = fwd(fcst)

    mu_h = np.mean(hz.reshape(-1, G), axis=0)
    mu_o = np.mean(oz, axis=0)
    sd_h = np.std(hz.reshape(-1, G), axis=0, ddof=1)
    sd_o = np.std(oz, axis=0, ddof=1)
    zero_sd = sd_h < 1e-10
    ratio = np.where(zero_sd, 1.0, sd_o / np.where(zero_sd, 1.0, sd_h))
    if spatial_pooling != "gridwise" and bundle.region_groups is not None:
        for grp_id in np.unique(bundle.region_groups):
            gm = (bundle.region_groups == grp_id) & (~zero_sd)
            if gm.any():
                ratio[gm] = float(np.median(ratio[gm]))
    fb[zero_sd] = FALLBACK_ZERO_SPREAD_M1
    pred_z = mu_o[None, :] + (fz - mu_h[None, :]) * ratio[None, :]
    pred = inv(pred_z)
    return PredictOutput(members=pred, fallback_flag=fb, construction="sample_member")


# ---------------------------------------------------------------------------
# M3: Empirical Quantile Mapping (EQM) with dry-frequency adjustment & tail delta-shift
# ---------------------------------------------------------------------------
def _eqm_1d_vectorized(
    hcst_flat: np.ndarray,  # (S_h, G)
    obs_flat: np.ndarray,   # (S_o, G)
    fcst: np.ndarray,       # (M, G)
    *,
    var: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized EQM across G grids with tail delta-shift extrapolation and precipitation dry-freq adjustment."""
    S_h, G = hcst_flat.shape
    M = fcst.shape[0]
    fb = np.full(G, FALLBACK_NONE, dtype=np.int8)
    out = np.empty((M, G), dtype=np.float64)

    # Probability grid on sorted HCST samples (Weibull/Hazens or midpoint (i+0.5)/S_h)
    p_h = (np.arange(S_h, dtype=np.float64) + 0.5) / S_h
    S_o = obs_flat.shape[0]
    p_o = (np.arange(S_o, dtype=np.float64) + 0.5) / S_o

    hc_sorted = np.sort(hcst_flat, axis=0)
    ob_sorted = np.sort(obs_flat, axis=0)

    for g in range(G):
        hs = hc_sorted[:, g]
        os_ = ob_sorted[:, g]
        fg = fcst[:, g]
        if hs[-1] - hs[0] < 1e-12:
            # Zero spread fallback -> M1
            fb[g] = FALLBACK_ZERO_SPREAD_M1
            if var == "t15m":
                out[:, g] = fg + (os_.mean() - hs.mean())
            else:
                hm = hs.mean()
                out[:, g] = np.maximum(fg * (os_.mean() / hm), 0.0) if hm >= 0.1 else np.full(M, os_.mean())
            continue

        if var == "prcp":
            # Dry-frequency adjustment: map values <= model wet-threshold to 0;
            # map positive values via ECDF -> Obs inverse CDF with multiplicative tail delta-shift
            p_dry_h = float(np.mean(hs <= 0.0))
            p_dry_o = float(np.mean(os_ <= 0.0))
            # Empirical CDF of fcst in HCST distribution
            # Handle ties at 0: map 0 to p_dry_h / 2
            tau = np.interp(fg, hs, p_h)
            tau = np.where(fg <= 0.0, 0.5 * p_dry_h, tau)
            mapped = np.interp(tau, p_o, os_)
            # Enforce exact dry-frequency mapping when model wet fraction exceeds obs wet fraction
            if p_dry_o > p_dry_h:
                mapped = np.where(tau <= p_dry_o, 0.0, mapped)
            # Upper tail extrapolation (multiplicative delta-shift bounded to avoid explosion)
            above = fg > hs[-1]
            if np.any(above):
                tail_ratio = min(5.0, max(0.2, os_[-1] / max(hs[-1], 0.1)))
                mapped = np.where(above, os_[-1] + (fg - hs[-1]) * tail_ratio, mapped)
            out[:, g] = np.maximum(mapped, 0.0)
        else:
            # Temperature: linear ECDF interpolation + additive end-point delta-shift (§5.2)
            tau = np.interp(fg, hs, p_h)
            mapped = np.interp(tau, p_o, os_)
            below = fg < hs[0]
            above = fg > hs[-1]
            if np.any(below):
                mapped = np.where(below, os_[0] + (fg - hs[0]), mapped)
            if np.any(above):
                mapped = np.where(above, os_[-1] + (fg - hs[-1]), mapped)
            out[:, g] = mapped

    return out, fb


def fit_predict_m3(
    bundle: FitBundle,
    fcst: np.ndarray,
    member_numbers: np.ndarray,
    target_year: float,
    *,
    trend: str = "none",
    spatial_pooling: str = "gridwise",
    init_date: str = "20240101",
    base_seed: int = 20261212,
    **kwargs,
) -> PredictOutput:
    N, M_h, G = bundle.hcst.shape
    h = bundle.hcst.copy()
    o = bundle.obs.copy()
    f = fcst.copy()

    t_bar = float(bundle.years.mean())
    if bundle.var == "t15m" and trend == "linear_detrend_restore":
        hm_bar, b_h = _linear_trend(bundle.years, h.mean(axis=1))
        o_bar, b_o = _linear_trend(bundle.years, o)
        h = h - (b_h[None, :] * (bundle.years[:, None] - t_bar))[:, None, :]
        o = o - (b_o[None, :] * (bundle.years[:, None] - t_bar))
        f = f - (b_h * (target_year - t_bar))[None, :]
        restore_shift = b_o * (target_year - t_bar)
    else:
        restore_shift = np.zeros(G, dtype=np.float64)

    hcst_flat = h.reshape(N * M_h, G)

    if spatial_pooling != "gridwise" and bundle.region_groups is not None:
        # Normalized-space pooled EQM (§4.7: Z-norm for t15m, ratio-to-mean for prcp!)
        out = np.empty_like(f)
        fb = np.full(G, FALLBACK_NONE, dtype=np.int8)
        if bundle.var == "t15m":
            mu_h = hcst_flat.mean(axis=0)
            sd_h = np.maximum(hcst_flat.std(axis=0, ddof=1), 1e-8)
            mu_o = o.mean(axis=0)
            sd_o = np.maximum(o.std(axis=0, ddof=1), 1e-8)
            hz = (hcst_flat - mu_h[None, :]) / sd_h[None, :]
            oz = (o - mu_o[None, :]) / sd_o[None, :]
            fz = (f - mu_h[None, :]) / sd_h[None, :]
            for grp_id in np.unique(bundle.region_groups):
                gm = bundle.region_groups == grp_id
                h_pool = np.sort(hz[:, gm].ravel())
                o_pool = np.sort(oz[:, gm].ravel())
                p_h = (np.arange(len(h_pool)) + 0.5) / len(h_pool)
                p_o = (np.arange(len(o_pool)) + 0.5) / len(o_pool)
                fg = fz[:, gm]
                tau = np.interp(fg, h_pool, p_h)
                mz = np.interp(tau, p_o, o_pool)
                mz = np.where(fg < h_pool[0], o_pool[0] + (fg - h_pool[0]), mz)
                mz = np.where(fg > h_pool[-1], o_pool[-1] + (fg - h_pool[-1]), mz)
                out[:, gm] = mz * sd_o[None, gm] + mu_o[None, gm]
        else:
            # Precipitation: ratio-to-mean scaling (§4.7, never Z-standardize!)
            hm = hcst_flat.mean(axis=0)
            om = o.mean(axis=0)
            low = hm < 0.1
            safe_hm = np.where(low, 1.0, hm)
            safe_om = np.where(om < 0.1, 1.0, om)
            hr = hcst_flat / safe_hm[None, :]
            or_ = o / safe_om[None, :]
            fr = f / safe_hm[None, :]
            for grp_id in np.unique(bundle.region_groups):
                gm = (bundle.region_groups == grp_id) & (~low)
                if not gm.any():
                    continue
                h_pool = np.sort(hr[:, gm].ravel())
                o_pool = np.sort(or_[:, gm].ravel())
                p_h = (np.arange(len(h_pool)) + 0.5) / len(h_pool)
                p_o = (np.arange(len(o_pool)) + 0.5) / len(o_pool)
                p_dry_h = float(np.mean(h_pool <= 0.0))
                p_dry_o = float(np.mean(o_pool <= 0.0))
                fg = fr[:, gm]
                tau = np.interp(fg, h_pool, p_h)
                tau = np.where(fg <= 0.0, 0.5 * p_dry_h, tau)
                mr = np.interp(tau, p_o, o_pool)
                if p_dry_o > p_dry_h:
                    mr = np.where(tau <= p_dry_o, 0.0, mr)
                above = fg > h_pool[-1]
                if np.any(above):
                    tr = min(5.0, max(0.2, o_pool[-1] / max(h_pool[-1], 0.1)))
                    mr = np.where(above, o_pool[-1] + (fg - h_pool[-1]) * tr, mr)
                out[:, gm] = np.maximum(mr * om[None, gm], 0.0)
            out, fb = _apply_prcp_low_mean_fallback(
                out, fb, low, o, fcst, member_numbers, init_date=init_date, scale=bundle.scale, lead=bundle.lead, base_seed=base_seed
            )
    else:
        out, fb = _eqm_1d_vectorized(hcst_flat, o, f, var=bundle.var)

    out = out + restore_shift[None, :]
    if bundle.var == "prcp":
        np.maximum(out, 0.0, out=out)
    return PredictOutput(members=out, fallback_flag=fb, construction="sample_member")


# ---------------------------------------------------------------------------
# M4: Parametric QM (Gaussian for t15m, Hurdle-Gamma for prcp)
# ---------------------------------------------------------------------------
def _fit_gamma_mom(pos_vals: np.ndarray) -> tuple[float, float]:
    """Robust method-of-moments Gamma (shape k, scale theta) with MLE refinement fallback."""
    m = float(np.mean(pos_vals))
    v = float(np.var(pos_vals, ddof=1)) if len(pos_vals) > 1 else 0.0
    if m <= 1e-9 or v <= 1e-12:
        return 1.0, max(m, 1e-6)
    # Thom / Greenwood-Durand approximation to Gamma MLE (fast & rock-solid!)
    log_m = np.log(m) - float(np.mean(np.log(np.maximum(pos_vals, 1e-9))))
    if log_m > 1e-9:
        k = (3.0 - log_m + np.sqrt((log_m - 3.0) ** 2 + 24.0 * log_m)) / (12.0 * log_m)
    else:
        k = m * m / v
    k = float(np.clip(k, 0.05, 500.0))
    theta = m / k
    return k, theta


def fit_predict_m4(
    bundle: FitBundle,
    fcst: np.ndarray,
    member_numbers: np.ndarray,
    target_year: float,
    *,
    trend: str = "none",
    spatial_pooling: str = "gridwise",
    init_date: str = "20240101",
    base_seed: int = 20261212,
    **kwargs,
) -> PredictOutput:
    if bundle.var == "t15m":
        # Gaussian QM (identical to M2 with t15m Gaussian assumption)
        return fit_predict_m2(
            bundle,
            fcst,
            member_numbers,
            target_year,
            trend=trend,
            spatial_pooling=spatial_pooling,
            init_date=init_date,
            base_seed=base_seed,
        )

    # Precipitation: Hurdle-Gamma Parametric QM (§5.2)
    N, M_h, G = bundle.hcst.shape
    hcst_flat = bundle.hcst.reshape(N * M_h, G)
    obs = bundle.obs
    M = fcst.shape[0]
    out = np.empty((M, G), dtype=np.float64)
    fb = np.full(G, FALLBACK_NONE, dtype=np.int8)

    if spatial_pooling != "gridwise" and bundle.region_groups is not None:
        hm = hcst_flat.mean(axis=0)
        om = obs.mean(axis=0)
        low = hm < 0.1
        safe_hm = np.where(low, 1.0, hm)
        safe_om = np.where(om < 0.1, 1.0, om)
        hr = hcst_flat / safe_hm[None, :]
        or_ = obs / safe_om[None, :]
        fr = fcst / safe_hm[None, :]
        for grp_id in np.unique(bundle.region_groups):
            gm = (bundle.region_groups == grp_id) & (~low)
            if not gm.any():
                continue
            hv = hr[:, gm].ravel()
            ov = or_[:, gm].ravel()
            p0_h = float(np.mean(hv <= 0.0))
            p0_o = float(np.mean(ov <= 0.0))
            h_pos = hv[hv > 0.0]
            o_pos = ov[ov > 0.0]
            if len(h_pos) < 3 or len(o_pos) < 3:
                out[:, gm] = np.maximum(fcst[:, gm] * (om[None, gm] / safe_hm[None, gm]), 0.0)
                fb[gm] = FALLBACK_ZERO_SPREAD_M1
                continue
            kh, th = _fit_gamma_mom(h_pos)
            ko, to = _fit_gamma_mom(o_pos)
            fg = np.maximum(fr[:, gm], 0.0)
            cdf_h = np.where(fg <= 0.0, 0.5 * p0_h, p0_h + (1.0 - p0_h) * gammainc(kh, fg / th))
            cdf_h = np.clip(cdf_h, 0.0, 1.0 - 1e-6)
            wet = cdf_h > p0_o
            u_o = np.clip((cdf_h - p0_o) / max(1.0 - p0_o, 1e-9), 1e-9, 1.0 - 1e-6)
            mapped_r = np.where(wet, gammaincinv(ko, u_o) * to, 0.0)
            out[:, gm] = np.maximum(mapped_r * om[None, gm], 0.0)
        out, fb = _apply_prcp_low_mean_fallback(
            out, fb, low, obs, fcst, member_numbers, init_date=init_date, scale=bundle.scale, lead=bundle.lead, base_seed=base_seed
        )
        return PredictOutput(members=out, fallback_flag=fb, construction="sample_member")

    # Gridwise Hurdle-Gamma QM
    low = hcst_flat.mean(axis=0) < 0.1
    for g in range(G):
        if low[g]:
            out[:, g] = 0.0
            continue
        hv = hcst_flat[:, g]
        ov = obs[:, g]
        p0_h = float(np.mean(hv <= 0.0))
        p0_o = float(np.mean(ov <= 0.0))
        h_pos = hv[hv > 0.0]
        o_pos = ov[ov > 0.0]
        if len(h_pos) < 3 or len(o_pos) < 3 or np.std(h_pos) < 1e-10:
            fb[g] = FALLBACK_ZERO_SPREAD_M1
            out[:, g] = np.maximum(fcst[:, g] * (ov.mean() / hv.mean()), 0.0)
            continue
        kh, th = _fit_gamma_mom(h_pos)
        ko, to = _fit_gamma_mom(o_pos)
        fg = np.maximum(fcst[:, g], 0.0)
        cdf_h = np.where(fg <= 0.0, 0.5 * p0_h, p0_h + (1.0 - p0_h) * gammainc(kh, fg / th))
        cdf_h = np.clip(cdf_h, 0.0, 1.0 - 1e-6)
        wet = cdf_h > p0_o
        u_o = np.clip((cdf_h - p0_o) / max(1.0 - p0_o, 1e-9), 1e-9, 1.0 - 1e-6)
        out[:, g] = np.maximum(np.where(wet, gammaincinv(ko, u_o) * to, 0.0), 0.0)

    out, fb = _apply_prcp_low_mean_fallback(
        out, fb, low, obs, fcst, member_numbers, init_date=init_date, scale=bundle.scale, lead=bundle.lead, base_seed=base_seed
    )
    return PredictOutput(members=out, fallback_flag=fb, construction="sample_member")


# ---------------------------------------------------------------------------
# M5: DQM (Pre_Task fair re-definition: paired years, unified valid_start year axis, §3.2, §5.2)
# ---------------------------------------------------------------------------
def fit_predict_m5(
    bundle: FitBundle,
    fcst: np.ndarray,
    member_numbers: np.ndarray,
    target_year: float,
    *,
    trend: str = "linear_detrend_restore",
    spatial_pooling: str = "gridwise",
    init_date: str = "20240101",
    base_seed: int = 20261212,
    **kwargs,
) -> PredictOutput:
    """Fair Pre_Task DQM baseline:
    - t15m: Gaussian DQM with linear detrending on paired years and valid_start year axis (ddof=1).
    - prcp: Empirical QM matching Pre_Task QM_COMMON (paired years, dry-freq & tail delta-shift).
    """
    if bundle.var == "t15m":
        return fit_predict_m2(
            bundle,
            fcst,
            member_numbers,
            target_year,
            trend=trend,
            spatial_pooling=spatial_pooling,
            init_date=init_date,
            base_seed=base_seed,
        )
    # Pre_Task prcp uses QM_COMMON (empirical QM without linear trend)
    return fit_predict_m3(
        bundle,
        fcst,
        member_numbers,
        target_year,
        trend="none",
        spatial_pooling=spatial_pooling,
        init_date=init_date,
        base_seed=base_seed,
    )


# ---------------------------------------------------------------------------
# M6: QDM (Cannon et al. 2015) with strictly causal target-period CDF F_{m,p} (§5.2)
# ---------------------------------------------------------------------------
def fit_predict_m6(
    bundle: FitBundle,
    fcst: np.ndarray,
    member_numbers: np.ndarray,
    target_year: float,
    *,
    causal_fcst_pool: np.ndarray | None = None,  # optional [-k, 0] causal fcst members (M_pool, G)
    spatial_pooling: str = "gridwise",
    init_date: str = "20240101",
    base_seed: int = 20261212,
    **kwargs,
) -> PredictOutput:
    """Quantile Delta Mapping (Cannon et al. 2015).

    Projected model distribution F_{m,p} is strictly defined from the current issue's forecast ensemble
    (plus causal `[-k, 0]` past forecast issues if supplied — NEVER future issues, §5.2, §12).
    """
    N, M_h, G = bundle.hcst.shape
    hcst_flat = bundle.hcst.reshape(N * M_h, G)
    obs = bundle.obs
    f_ref = fcst if causal_fcst_pool is None else causal_fcst_pool
    M = fcst.shape[0]
    out = np.empty((M, G), dtype=np.float64)
    fb = np.full(G, FALLBACK_NONE, dtype=np.int8)

    p_h = (np.arange(hcst_flat.shape[0], dtype=np.float64) + 0.5) / hcst_flat.shape[0]
    p_o = (np.arange(obs.shape[0], dtype=np.float64) + 0.5) / obs.shape[0]
    p_p = (np.arange(f_ref.shape[0], dtype=np.float64) + 0.5) / f_ref.shape[0]

    hc_sorted = np.sort(hcst_flat, axis=0)
    ob_sorted = np.sort(obs, axis=0)
    fp_sorted = np.sort(f_ref, axis=0)

    for g in range(G):
        hs = hc_sorted[:, g]
        os_ = ob_sorted[:, g]
        ps = fp_sorted[:, g]
        fg = fcst[:, g]

        if hs[-1] - hs[0] < 1e-12:
            fb[g] = FALLBACK_ZERO_SPREAD_M1
            if bundle.var == "t15m":
                out[:, g] = fg + (os_.mean() - hs.mean())
            else:
                hm = hs.mean()
                out[:, g] = np.maximum(fg * (os_.mean() / hm), 0.0) if hm >= 0.1 else np.full(M, os_.mean())
            continue

        # Non-exceedance probability tau = F_{m,p}(x_p)
        tau = np.interp(fg, ps, p_p) if (ps[-1] - ps[0] > 1e-12) else np.full(M, 0.5)
        q_o = np.interp(tau, p_o, os_)
        q_h = np.interp(tau, p_h, hs)

        if bundle.var == "t15m":
            # Additive quantile delta: x_hat = F_{o,h}^{-1}(tau) + (x_p - F_{m,h}^{-1}(tau))
            out[:, g] = q_o + (fg - q_h)
        else:
            # Multiplicative quantile delta with zero/tiny-denom guard (Cannon et al. 2015)
            p_dry_h = float(np.mean(hs <= 0.0))
            p_dry_o = float(np.mean(os_ <= 0.0))
            is_zero = fg <= 0.0
            rel_delta = np.where(q_h > 0.1, np.clip(fg / np.maximum(q_h, 0.1), 0.0, 5.0), 1.0)
            pred_g = np.where(is_zero, 0.0, q_o * rel_delta)
            if p_dry_o > p_dry_h:
                pred_g = np.where(tau <= p_dry_o, 0.0, pred_g)
            out[:, g] = np.maximum(pred_g, 0.0)

    if bundle.var == "prcp":
        low = hcst_flat.mean(axis=0) < 0.1
        out, fb = _apply_prcp_low_mean_fallback(
            out, fb, low, obs, fcst, member_numbers, init_date=init_date, scale=bundle.scale, lead=bundle.lead, base_seed=base_seed
        )
    # QDM estimates F_{m,p}(x) from the test ensemble's own empirical ranks, introducing
    # cross-member dependence that breaks fair CRPS properness on small M=7 (see Neon/GPT v4.6).
    return PredictOutput(members=out, fallback_flag=fb, construction="ensemble_dependent")
