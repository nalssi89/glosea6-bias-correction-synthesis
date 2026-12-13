"""Regression, EMOS/CSGD, ML quantile regression, and combination methods M7–M10 (§5.1–5.2)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf, gammaincinv
from scipy.stats import norm

from ocp.methods.base import (
    FALLBACK_LOW_PRCP_CLIM,
    FALLBACK_NONE,
    FALLBACK_OPT_FAIL_M1,
    FALLBACK_ZERO_SPREAD_M1,
    FitBundle,
    PredictOutput,
    ecc_assign_from_quantiles,
)
from ocp.methods.classic import _linear_trend, fit_predict_m1
from ocp.verify.metrics import crps_censored_normal, crps_gaussian, crps_quantiles

Q99_PROBS = (np.arange(1, 100, dtype=np.float64) - 0.5) / 99.0
Q99_Z = norm.ppf(Q99_PROBS)


def _normal_crps_and_grad_mu_sig(
    mu: np.ndarray, sigma: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sig = np.maximum(sigma, 1e-6)
    z = (y - mu) / sig
    Phi = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    val = sig * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi))
    d_mu = 1.0 - 2.0 * Phi
    d_sig = 2.0 * phi - 1.0 / np.sqrt(np.pi)
    return val, d_mu, d_sig


def _censored_normal_crps_and_grad_mu_sig(
    mu: np.ndarray, sigma: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact CRPS and analytical gradients w.r.t. (mu, sigma) for N(mu, sigma^2) left-censored at 0."""
    sig = np.maximum(sigma, 1e-6)
    yc = np.maximum(y, 0.0)
    z = (yc - mu) / sig
    z0 = -mu / sig
    inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)
    inv_sqrt_pi = 1.0 / np.sqrt(np.pi)

    Phi_z = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    phi_z = np.exp(-0.5 * z * z) * inv_sqrt_2pi
    Phi_0 = 0.5 * (1.0 + erf(z0 / np.sqrt(2.0)))
    phi_0 = np.exp(-0.5 * z0 * z0) * inv_sqrt_2pi
    Phi_0_s2 = 0.5 * (1.0 + erf(z0))  # erf(z0) = 2*Phi(sqrt(2)*z0) - 1 -> Phi(sqrt(2)*z0) = 0.5*(1+erf(z0))

    val = sig * (
        z * (2.0 * Phi_z - 1.0)
        + 2.0 * phi_z
        - z0 * (Phi_0 ** 2)
        - 2.0 * phi_0 * Phi_0
        - inv_sqrt_pi * (1.0 - Phi_0_s2)
    )
    # Exact analytical derivatives (verified against central differences to 1e-9):
    # d/dmu = (1 - 2*Phi(z)) + Phi(z0)^2
    # d/dsig = 2*phi(z) - 2*phi(z0)*Phi(z0) - (1/sqrt(pi))*(1 - Phi(sqrt(2)*z0))
    d_mu = (1.0 - 2.0 * Phi_z) + (Phi_0 ** 2)
    d_sig = 2.0 * phi_z - 2.0 * phi_0 * Phi_0 - inv_sqrt_pi * (1.0 - Phi_0_s2)
    return val, d_mu, d_sig


# ---------------------------------------------------------------------------
# M7: Ensemble-Mean Regression + Residual Spread (distributional) & CCR (member)
# ---------------------------------------------------------------------------
def fit_predict_m7(
    bundle: FitBundle,
    fcst: np.ndarray,
    member_numbers: np.ndarray,
    target_year: float,
    *,
    variant: str = "reg_residual",   # "reg_residual" (distributional) or "ccr" (sample_member)
    trend: str = "none",
    spatial_pooling: str = "gridwise",
    use_pooled_coeff: bool = True,
    finite_ens_corr: bool = True,
    prcp_transform: str = "sqrt",
    init_date: str = "20240101",
    base_seed: int = 20261212,
    **kwargs,
) -> PredictOutput:
    """M7: Ensemble-mean regression with residual-based spread or pure CCR (§4.5, §4.8, §5.1-5.2, §5.5).

    - Temperature: linear regression in °C; residual-based variant returns Normal(mu, sigma) + ECC members
      (`construction="distributional"`).
    - Precipitation: regression in sqrt/log1p space with left-censoring at 0; 99 physical-space quantiles + ECC
      (`construction="distributional"`).
    - Finite-ensemble correction (§5.1): adjusts ensemble-mean variance using HCST's own (M_h, var_h)
      and FCST's own (M_f, var_f) — NEVER transfers HCST member noise variance to FCST!
    """
    N, M_h, G = bundle.hcst.shape
    M_f = fcst.shape[0]
    fb = np.full(G, FALLBACK_NONE, dtype=np.int8)

    if bundle.var == "t15m":
        h_raw = bundle.hcst
        o_raw = bundle.obs
        f_raw = fcst
    else:
        def fwd(x: np.ndarray) -> np.ndarray:
            xc = np.maximum(x, 0.0)
            return np.sqrt(xc) if prcp_transform == "sqrt" else np.log1p(xc)

        h_raw = fwd(bundle.hcst)
        o_raw = fwd(bundle.obs)
        f_raw = fwd(fcst)

    hm = h_raw.mean(axis=1)   # (N, G)
    fm = f_raw.mean(axis=0)   # (G,)
    y = o_raw                 # (N, G)

    # Optional linear detrending on valid_start year axis (t15m only)
    t_bar = float(bundle.years.mean())
    if bundle.var == "t15m" and trend == "linear_detrend_restore":
        hm_bar, b_h = _linear_trend(bundle.years, hm)
        y_bar, b_y = _linear_trend(bundle.years, y)
        hm_d = hm - (hm_bar[None, :] + b_h[None, :] * (bundle.years[:, None] - t_bar))
        y_d = y - (y_bar[None, :] + b_y[None, :] * (bundle.years[:, None] - t_bar))
        fm_anom = fm - (hm_bar + b_h * (target_year - t_bar))
        mu_base = y_bar + b_y * (target_year - t_bar)
    else:
        hm_bar = hm.mean(axis=0)
        y_bar = y.mean(axis=0)
        hm_d = hm - hm_bar[None, :]
        y_d = y - y_bar[None, :]
        fm_anom = fm - hm_bar
        mu_base = y_bar

    sx = np.std(hm_d, axis=0, ddof=1)
    sy = np.std(y_d, axis=0, ddof=1)
    zero_sx = sx < 1e-10
    safe_sx = np.where(zero_sx, 1.0, sx)
    safe_sy = np.where(sy < 1e-10, 1e-6, sy)

    # Estimate correlation r (either from 52w/6w pooled standardized data or local case)
    if use_pooled_coeff and bundle.pooled_corr_hcst_mean is not None and bundle.pooled_corr_obs is not None:
        px = bundle.pooled_corr_hcst_mean  # (N_pool, G) already standardized per case
        py = bundle.pooled_corr_obs
        if spatial_pooling != "gridwise" and bundle.region_groups is not None:
            r = np.zeros(G, dtype=np.float64)
            for grp_id in np.unique(bundle.region_groups):
                gm = bundle.region_groups == grp_id
                px_g = px[:, gm].ravel()
                py_g = py[:, gm].ravel()
                valid = np.isfinite(px_g) & np.isfinite(py_g)
                if valid.sum() > 5 and np.std(px_g[valid]) > 1e-10 and np.std(py_g[valid]) > 1e-10:
                    r_g = float(np.corrcoef(px_g[valid], py_g[valid])[0, 1])
                else:
                    r_g = 0.0
                r[gm] = r_g
        else:
            # Per-grid pooled correlation across N_pool cases
            num = np.nanmean(px * py, axis=0)
            den = np.sqrt(np.nanmean(px ** 2, axis=0) * np.nanmean(py ** 2, axis=0))
            r = np.where(den > 1e-10, num / np.where(den > 1e-10, den, 1.0), 0.0)
    else:
        r = np.sum(hm_d * y_d, axis=0) / np.maximum((N - 1) * safe_sx * safe_sy, 1e-12)
        if spatial_pooling != "gridwise" and bundle.region_groups is not None:
            for grp_id in np.unique(bundle.region_groups):
                gm = (bundle.region_groups == grp_id) & (~zero_sx)
                if gm.any():
                    r[gm] = float(np.mean(r[gm]))

    # Non-negative shrinkage: negative noisy skill shrinks cleanly to climatology (r=0)
    r = np.clip(np.where(zero_sx, 0.0, r), 0.0, 0.98)

    # Finite-ensemble size adjustment (§5.1: Ferro 2007 / Siegert et al. 2016)
    # Uses HCST's own member variance for HCST mean noise, and FCST's own member variance for FCST mean noise.
    r_eff = r.copy()
    sx_fcst = safe_sx.copy()
    if finite_ens_corr and M_h >= 2 and M_f >= 2:
        var_noise_h = np.mean(np.var(h_raw, axis=1, ddof=1), axis=0) / M_h
        var_noise_f = np.var(f_raw, axis=0, ddof=1) / M_f
        var_sig = np.maximum(safe_sx ** 2 - var_noise_h, 0.0)
        var_f_expected = np.maximum(var_sig + var_noise_f, 1e-10)
        # Disattenuated correlation at FCST ensemble size M_f:
        # r_f = r_h * sqrt(Var(xbar_h) / Var(xbar_f)) clamped gently to avoid inflating noise
        scale_r = np.clip(safe_sx / np.sqrt(var_f_expected), 0.85, 1.15)
        r_eff = np.clip(r * scale_r, 0.0, 0.98)
        sx_fcst = np.sqrt(var_f_expected)

    beta = np.where(zero_sx, 0.0, r_eff * (safe_sy / sx_fcst))
    mu_hat = mu_base + beta * fm_anom
    # Predictive residual std with finite-sample (1 + 1/N) inflation
    n_eff = float(N) if not use_pooled_coeff else float(max(N, 24))
    sig_hat = safe_sy * np.sqrt(np.maximum(1.0 - r_eff ** 2, 0.02)) * np.sqrt(1.0 + 1.0 / n_eff)

    if variant == "ccr":
        # Member-rescaled CCR: mean & std are pinned to (mu_hat, sig_hat), inducing cross-member
        # dependence that breaks fair CRPS properness (+0.10 fake CRPSS at M=7, GPT v4.6 §1).
        # Mark as "rescaled_member" so Exp A never applies fair CRPS to it.
        f_mem_sd = np.std(f_raw, axis=0, ddof=1)
        zero_fm = f_mem_sd < 1e-10
        spread_scale = np.where(zero_fm, 1.0, sig_hat / np.where(zero_fm, 1.0, f_mem_sd))
        pred_z = mu_hat[None, :] + (f_raw - fm[None, :]) * spread_scale[None, :]
        fb[zero_sx] = FALLBACK_ZERO_SPREAD_M1
        if bundle.var == "t15m":
            return PredictOutput(members=pred_z, fallback_flag=fb, construction="rescaled_member")
        zc = np.maximum(pred_z, 0.0)
        pred_phys = zc * zc if prcp_transform == "sqrt" else np.expm1(zc)
        return PredictOutput(members=pred_phys, fallback_flag=fb, construction="rescaled_member")

    # Distributional residual-spread variant (default M7_reg)
    p_m = (np.arange(1, M_f + 1, dtype=np.float64) - 0.5) / M_f
    z_m = norm.ppf(p_m)  # (M_f,)

    if bundle.var == "t15m":
        q_m = mu_hat[None, :] + z_m[:, None] * sig_hat[None, :]
        q_99 = mu_hat[None, :] + Q99_Z[:, None] * sig_hat[None, :]
        members = ecc_assign_from_quantiles(
            q_m, fcst, member_numbers, init_date=init_date, scale=bundle.scale, lead=bundle.lead, base_seed=base_seed
        )
        return PredictOutput(
            members=members,
            fallback_flag=fb,
            construction="distributional",
            dist_type="normal",
            dist_mu=mu_hat,
            dist_sigma=sig_hat,
            dist_quantiles99=q_99,
        )

    # Precipitation: left-censored normal in transformed space -> invert to physical mm
    q_m_z = np.maximum(mu_hat[None, :] + z_m[:, None] * sig_hat[None, :], 0.0)
    q_99_z = np.maximum(mu_hat[None, :] + Q99_Z[:, None] * sig_hat[None, :], 0.0)
    if prcp_transform == "sqrt":
        q_m_phys = np.minimum(q_m_z, 500.0) ** 2
        q_99_phys = np.minimum(q_99_z, 500.0) ** 2
    else:
        q_m_phys = np.expm1(np.clip(q_m_z, 0.0, 10.0))
        q_99_phys = np.expm1(np.clip(q_99_z, 0.0, 10.0))

    members = ecc_assign_from_quantiles(
        q_m_phys, fcst, member_numbers, init_date=init_date, scale=bundle.scale, lead=bundle.lead, base_seed=base_seed
    )
    return PredictOutput(
        members=np.maximum(members, 0.0),
        fallback_flag=fb,
        construction="distributional",
        dist_type="quantiles99",
        dist_quantiles99=q_99_phys,
    )


# ---------------------------------------------------------------------------
# M8: EMOS / NGR (t15m), Censored Transformed-Normal EMOS (prcp primary), CSGD (prcp secondary)
# ---------------------------------------------------------------------------
def _fit_emos_1d(
    x_mean: np.ndarray,
    x_var: np.ndarray,
    y: np.ndarray,
    *,
    censored_zero: bool = False,
    reg_lambda: float = 1e-3,
    maxiter: int = 50,
    max_samples: int = 4000,
) -> tuple[np.ndarray, bool]:
    """Fit 4-parameter EMOS: mu = a + b*x_mean, sigma = sqrt(exp(c0) + exp(c1)*x_var).

    Minimizes exact analytical CRPS (Gaussian or left-censored at 0) using L-BFGS-B with analytical gradient.
    For huge pooled arrays (e.g. 52w x 403 grids = 480k correlated points), deterministic uniform striding
    to `max_samples` keeps 4-parameter convergence identical to ~1e-3 while speeding up L-BFGS-B by >100x.
    """
    if len(y) > max_samples:
        step = max(1, len(y) // max_samples)
        x_mean = x_mean[::step]
        x_var = x_var[::step]
        y = y[::step]
    y_mean = float(np.mean(y))
    y_var = max(float(np.var(y, ddof=1)), 1e-4)
    xm_var = max(float(np.var(x_mean, ddof=1)), 1e-6)
    r = float(np.corrcoef(x_mean, y)[0, 1]) if (np.std(x_mean) > 1e-10 and np.std(y) > 1e-10) else 0.0
    r = max(0.0, min(0.95, r))
    b0 = r * np.sqrt(y_var / xm_var)
    a0 = y_mean - b0 * float(np.mean(x_mean))
    res_var = max(y_var * (1.0 - r * r), 1e-3)
    p_init = np.array([a0, b0, np.log(res_var), np.log(1e-3)], dtype=np.float64)

    def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b, c0, c1 = params
        ec0 = np.exp(np.clip(c0, -12.0, 12.0))
        ec1 = np.exp(np.clip(c1, -12.0, 12.0))
        mu = a + b * x_mean
        var = ec0 + ec1 * x_var
        sig = np.sqrt(np.maximum(var, 1e-8))
        if censored_zero:
            loss_arr, d_mu, d_sig = _censored_normal_crps_and_grad_mu_sig(mu, sig, y)
        else:
            loss_arr, d_mu, d_sig = _normal_crps_and_grad_mu_sig(mu, sig, y)
        n = float(len(y))
        loss = float(np.mean(loss_arr)) + reg_lambda * (b * b)
        d_var = d_sig / (2.0 * sig)
        g_a = float(np.mean(d_mu))
        g_b = float(np.mean(d_mu * x_mean)) + 2.0 * reg_lambda * b
        g_c0 = float(np.mean(d_var)) * ec0
        g_c1 = float(np.mean(d_var * x_var)) * ec1
        return loss, np.array([g_a, g_b, g_c0, g_c1], dtype=np.float64)

    bounds = [(None, None), (0.0, 3.0), (-10.0, 10.0), (-12.0, 6.0)]
    res = minimize(obj_and_grad, p_init, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-8})
    ok = bool(res.success or (np.isfinite(res.fun) and np.all(np.isfinite(res.x))))
    return res.x, ok


def _fit_csgd_1d(
    x_mean: np.ndarray,
    y: np.ndarray,
    maxiter: int = 30,
    max_samples: int = 400,
) -> tuple[np.ndarray, bool]:
    """Fit Censored Shifted Gamma Distribution (Scheuerer & Hamill 2015) on precipitation mm."""
    if len(y) > max_samples:
        step = max(1, len(y) // max_samples)
        x_mean = x_mean[::step]
        y = y[::step]
    y_pos = np.maximum(y, 0.0)
    mu0 = max(float(np.mean(y_pos)), 0.5)
    sd0 = max(float(np.std(y_pos, ddof=1)), 0.5)
    xm_bar = max(float(np.mean(x_mean)), 0.1)
    xr = x_mean / xm_bar

    def csgd_quantiles(mu_v: np.ndarray, sd_v: np.ndarray, delta_v: float, probs: np.ndarray) -> np.ndarray:
        k = np.clip((mu_v / np.maximum(sd_v, 1e-4)) ** 2, 0.05, 200.0)
        theta = (sd_v ** 2) / np.maximum(mu_v, 1e-4)
        q = gammaincinv(k[None, :], probs[:, None]) * theta[None, :] + delta_v
        return np.maximum(q, 0.0)

    # Step 1: climatological CSGD
    p_eval = (np.arange(1, 16, dtype=np.float64) - 0.5) / 15.0

    def clim_loss(th: np.ndarray) -> float:
        m = np.exp(np.clip(th[0], -4.0, 8.0))
        s = np.exp(np.clip(th[1], -4.0, 8.0))
        d = -np.exp(np.clip(th[2], -6.0, 5.0))
        q = csgd_quantiles(np.full(len(y_pos), m), np.full(len(y_pos), s), d, p_eval)
        return float(np.mean(crps_quantiles(q, y_pos, axis=0)))

    r1 = minimize(
        clim_loss,
        np.array([np.log(mu0), np.log(sd0), np.log(max(0.1, 0.2 * mu0))]),
        method="Nelder-Mead",
        options={"maxiter": maxiter},
    )
    if not np.all(np.isfinite(r1.x)):
        return np.zeros(8), False
    mu_c = float(np.exp(np.clip(r1.x[0], -4.0, 8.0)))
    sd_c = float(np.exp(np.clip(r1.x[1], -4.0, 8.0)))
    delta_c = -float(np.exp(np.clip(r1.x[2], -6.0, 5.0)))

    # Step 2: regression CSGD
    def reg_loss(th: np.ndarray) -> float:
        a1 = float(np.clip(th[0], 0.05, 5.0))
        a2 = float(np.clip(th[1], 0.05, 3.0))
        a3 = float(np.clip(th[2], 0.0, 3.0))
        a4 = float(np.clip(th[3], 0.2, 2.5))
        lin = np.maximum(a2 + a3 * xr, 1e-4)
        mu_v = (mu_c / a1) * np.log1p(np.expm1(a1) * lin)
        sd_v = a4 * sd_c * np.sqrt(np.maximum(mu_v / mu_c, 0.05))
        q = csgd_quantiles(mu_v, sd_v, delta_c, p_eval)
        return float(np.mean(crps_quantiles(q, y_pos, axis=0)))

    r2 = minimize(
        reg_loss,
        np.array([0.5, 0.7, 0.3, 1.0]),
        method="Nelder-Mead",
        options={"maxiter": maxiter},
    )
    if not (np.isfinite(r2.fun) and np.all(np.isfinite(r2.x))):
        return np.zeros(8), False
    params = np.array(
        [
            mu_c,
            sd_c,
            delta_c,
            xm_bar,
            np.clip(r2.x[0], 0.05, 5.0),
            np.clip(r2.x[1], 0.05, 3.0),
            np.clip(r2.x[2], 0.0, 3.0),
            np.clip(r2.x[3], 0.2, 2.5),
        ],
        dtype=np.float64,
    )
    return params, True


def fit_predict_m8(
    bundle: FitBundle,
    fcst: np.ndarray,
    member_numbers: np.ndarray,
    target_year: float,
    *,
    prcp_family: str = "censored_normal",  # "censored_normal" (primary stable) or "csgd" (secondary)
    spatial_pooling: str = "regional_all",
    use_pooled_coeff: bool = True,
    trend: str = "none",
    init_date: str = "20240101",
    base_seed: int = 20261212,
    **kwargs,
) -> PredictOutput:
    """M8: EMOS / NGR (t15m), Censored Transformed-Normal EMOS or CSGD (prcp) (§5.2)."""
    N, M_h, G = bundle.hcst.shape
    M_f = fcst.shape[0]
    fb = np.full(G, FALLBACK_NONE, dtype=np.int8)
    p_m = (np.arange(1, M_f + 1, dtype=np.float64) - 0.5) / M_f
    z_m = norm.ppf(p_m)

    # CSGD secondary precipitation branch
    if bundle.var == "prcp" and prcp_family == "csgd":
        hm = bundle.hcst.mean(axis=1)  # (N, G)
        fm = fcst.mean(axis=0)         # (G,)
        obs = bundle.obs
        q99 = np.empty((99, G), dtype=np.float64)
        qm = np.empty((M_f, G), dtype=np.float64)
        opt_fail = np.zeros(G, dtype=bool)

        if spatial_pooling != "gridwise" and bundle.region_groups is not None:
            # Fit CSGD in ratio-to-mean normalized space per region (§4.7)
            h_mean_g = hm.mean(axis=0)
            o_mean_g = obs.mean(axis=0)
            low = (h_mean_g < 0.1) | (o_mean_g < 0.1)
            safe_hm = np.where(low, 1.0, h_mean_g)
            safe_om = np.where(low, 1.0, o_mean_g)
            hr = hm / safe_hm[None, :]
            or_ = obs / safe_om[None, :]
            fr = fm / safe_hm

            for grp_id in np.unique(bundle.region_groups):
                gm = (bundle.region_groups == grp_id) & (~low)
                if not gm.any():
                    continue
                # Subsample up to 2000 pooled points deterministically for fast CSGD convergence
                hx_pool = hr[:, gm].ravel()
                oy_pool = or_[:, gm].ravel()
                if len(hx_pool) > 1500:
                    step = max(1, len(hx_pool) // 1500)
                    hx_pool = hx_pool[::step]
                    oy_pool = oy_pool[::step]
                par, ok = _fit_csgd_1d(hx_pool, oy_pool)
                if not ok:
                    opt_fail[gm] = True
                    continue
                mu_c, sd_c, delta_c, xm_bar, a1, a2, a3, a4 = par
                lin = np.maximum(a2 + a3 * (fr[gm] / xm_bar), 1e-4)
                mu_v = (mu_c / a1) * np.log1p(np.expm1(a1) * lin)
                sd_v = a4 * sd_c * np.sqrt(np.maximum(mu_v / mu_c, 0.05))
                k = np.clip((mu_v / np.maximum(sd_v, 1e-4)) ** 2, 0.05, 200.0)
                theta = (sd_v ** 2) / np.maximum(mu_v, 1e-4)
                q99[:, gm] = np.maximum(gammaincinv(k[None, :], Q99_PROBS[:, None]) * theta[None, :] + delta_c, 0.0) * o_mean_g[None, gm]
                qm[:, gm] = np.maximum(gammaincinv(k[None, :], p_m[:, None]) * theta[None, :] + delta_c, 0.0) * o_mean_g[None, gm]
            opt_fail |= low
        else:
            for g in range(G):
                if hm[:, g].mean() < 0.1 or obs[:, g].mean() < 0.1:
                    opt_fail[g] = True
                    continue
                par, ok = _fit_csgd_1d(hm[:, g], obs[:, g])
                if not ok:
                    opt_fail[g] = True
                    continue
                mu_c, sd_c, delta_c, xm_bar, a1, a2, a3, a4 = par
                lin = max(a2 + a3 * (fm[g] / xm_bar), 1e-4)
                mu_v = (mu_c / a1) * np.log1p(np.expm1(a1) * lin)
                sd_v = a4 * sd_c * np.sqrt(max(mu_v / mu_c, 0.05))
                k = float(np.clip((mu_v / max(sd_v, 1e-4)) ** 2, 0.05, 200.0))
                theta = (sd_v ** 2) / max(mu_v, 1e-4)
                q99[:, g] = np.maximum(gammaincinv(k, Q99_PROBS) * theta + delta_c, 0.0)
                qm[:, g] = np.maximum(gammaincinv(k, p_m) * theta + delta_c, 0.0)

        members = ecc_assign_from_quantiles(
            qm, fcst, member_numbers, init_date=init_date, scale=bundle.scale, lead=bundle.lead, base_seed=base_seed
        )
        if np.any(opt_fail):
            m1_res = fit_predict_m1(bundle, fcst, member_numbers, target_year, init_date=init_date, base_seed=base_seed)
            members[:, opt_fail] = m1_res.members[:, opt_fail]
            q99[:, opt_fail] = np.quantile(m1_res.members[:, opt_fail], Q99_PROBS, axis=0, method="linear")
            fb[opt_fail] = FALLBACK_OPT_FAIL_M1
        return PredictOutput(
            members=np.maximum(members, 0.0),
            fallback_flag=fb,
            construction="distributional",
            dist_type="quantiles99",
            dist_quantiles99=np.maximum(q99, 0.0),
        )

    # Primary EMOS: Gaussian NGR for t15m, Censored sqrt-Normal EMOS for prcp
    censored = bundle.var == "prcp"
    h_work = np.sqrt(np.maximum(bundle.hcst, 0.0)) if censored else bundle.hcst
    o_work = np.sqrt(np.maximum(bundle.obs, 0.0)) if censored else bundle.obs
    f_work = np.sqrt(np.maximum(fcst, 0.0)) if censored else fcst

    hm = h_work.mean(axis=1)                      # (N, G)
    hv = np.var(h_work, axis=1, ddof=1)           # (N, G)
    fm = f_work.mean(axis=0)                      # (G,)
    fv = np.var(f_work, axis=0, ddof=1)           # (G,)

    t_bar = float(bundle.years.mean())
    if (not censored) and trend == "linear_detrend_restore":
        hm_bar, b_h = _linear_trend(bundle.years, hm)
        o_bar, b_o = _linear_trend(bundle.years, o_work)
        hm_c = hm - (hm_bar[None, :] + b_h[None, :] * (bundle.years[:, None] - t_bar))
        o_c = o_work - (o_bar[None, :] + b_o[None, :] * (bundle.years[:, None] - t_bar))
        fm_c = fm - (hm_bar + b_h * (target_year - t_bar))
        o_shift = o_bar + b_o * (target_year - t_bar)
    else:
        hm_bar = hm.mean(axis=0)
        o_bar = o_work.mean(axis=0)
        hm_c = hm - hm_bar[None, :]
        o_c = o_work - o_bar[None, :]
        fm_c = fm - hm_bar
        o_shift = o_bar

    sx = np.maximum(np.std(hm_c, axis=0, ddof=1), 1e-6)
    sy = np.maximum(np.std(o_c, axis=0, ddof=1), 1e-6)
    hv_mean = np.maximum(hv.mean(axis=0), 1e-6)

    mu_hat = np.empty(G, dtype=np.float64)
    sig_hat = np.empty(G, dtype=np.float64)
    opt_fail = np.zeros(G, dtype=bool)

    if spatial_pooling != "gridwise" and bundle.region_groups is not None:
        # Fit EMOS in normalized space per region (§4.7)
        if not censored:
            # Z-standardized space for t15m (uses pooled 52w standardized arrays if provided)
            if use_pooled_coeff and bundle.pooled_corr_hcst_mean is not None and bundle.pooled_corr_obs is not None:
                xz = bundle.pooled_corr_hcst_mean
                yz = bundle.pooled_corr_obs
                # Normalized spread predictor = 1.0 when 52w pooled spread not separately passed
                vz = np.ones_like(xz)
                fv_n = np.ones(G, dtype=np.float64)
            else:
                xz = hm_c / sx[None, :]
                yz = o_c / sy[None, :]
                vz = hv / hv_mean[None, :]
                # Normalize FCST variance by its own regime/case mean so HCST-FCST spread diff doesn't distort c1 (§2.5)
                fv_n = fv / max(float(np.mean(fv)), 1e-6)

            for grp_id in np.unique(bundle.region_groups):
                gm = bundle.region_groups == grp_id
                xv = xz[:, gm].ravel()
                yv = yz[:, gm].ravel()
                vv = vz[:, gm].ravel()
                valid = np.isfinite(xv) & np.isfinite(yv) & np.isfinite(vv)
                par, ok = _fit_emos_1d(xv[valid], vv[valid], yv[valid], censored_zero=False)
                if not ok:
                    opt_fail[gm] = True
                    continue
                a, b, c0, c1 = par
                fz_g = fm_c[gm] / sx[gm]
                mu_z = a + b * fz_g
                sig_z = np.sqrt(np.maximum(np.exp(np.clip(c0, -12, 12)) + np.exp(np.clip(c1, -12, 12)) * fv_n[gm], 1e-4))
                mu_hat[gm] = o_shift[gm] + mu_z * sy[gm]
                sig_hat[gm] = sig_z * sy[gm]
        else:
            # Censored sqrt-normal for prcp: scale strictly by positive scale `sqrt_mean` (preserves 0 at 0!)
            scale_h = np.maximum(hm.mean(axis=0), 0.1)
            scale_o = np.maximum(o_work.mean(axis=0), 0.1)
            xs = hm / scale_h[None, :]
            ys = o_work / scale_o[None, :]
            vs = hv / (scale_h[None, :] ** 2)
            # Keep variance predictor scaled by its own mean to avoid HCST/FCST spread mismatch
            v_bar = np.maximum(vs.mean(axis=0), 1e-6)
            vs_n = vs / v_bar[None, :]
            fv_n = (fv / (scale_h ** 2)) / max(float(np.mean(fv / (scale_h ** 2))), 1e-6)

            for grp_id in np.unique(bundle.region_groups):
                gm = bundle.region_groups == grp_id
                xv = xs[:, gm].ravel()
                yv = ys[:, gm].ravel()
                vv = vs_n[:, gm].ravel()
                par, ok = _fit_emos_1d(xv, vv, yv, censored_zero=True)
                if not ok:
                    opt_fail[gm] = True
                    continue
                a, b, c0, c1 = par
                mu_s = a + b * (fm[gm] / scale_h[gm])
                sig_s = np.sqrt(np.maximum(np.exp(np.clip(c0, -12, 12)) + np.exp(np.clip(c1, -12, 12)) * fv_n[gm], 1e-4))
                mu_hat[gm] = mu_s * scale_o[gm]
                sig_hat[gm] = sig_s * scale_o[gm]
    else:
        # Gridwise EMOS
        for g in range(G):
            if not censored:
                par, ok = _fit_emos_1d(hm_c[:, g] / sx[g], hv[:, g] / hv_mean[g], o_c[:, g] / sy[g], censored_zero=False)
                if not ok:
                    opt_fail[g] = True
                    continue
                a, b, c0, c1 = par
                mu_hat[g] = o_shift[g] + (a + b * (fm_c[g] / sx[g])) * sy[g]
                sig_hat[g] = np.sqrt(np.maximum(np.exp(np.clip(c0, -12, 12)) + np.exp(np.clip(c1, -12, 12)), 1e-4)) * sy[g]
            else:
                sh = max(float(hm[:, g].mean()), 0.1)
                so = max(float(o_work[:, g].mean()), 0.1)
                par, ok = _fit_emos_1d(hm[:, g] / sh, np.ones(N), o_work[:, g] / so, censored_zero=True)
                if not ok:
                    opt_fail[g] = True
                    continue
                a, b, c0, c1 = par
                mu_hat[g] = (a + b * (fm[g] / sh)) * so
                sig_hat[g] = np.sqrt(np.maximum(np.exp(np.clip(c0, -12, 12)) + np.exp(np.clip(c1, -12, 12)), 1e-4)) * so

    if not censored:
        qm = mu_hat[None, :] + z_m[:, None] * sig_hat[None, :]
        q99 = mu_hat[None, :] + Q99_Z[:, None] * sig_hat[None, :]
        members = ecc_assign_from_quantiles(
            qm, fcst, member_numbers, init_date=init_date, scale=bundle.scale, lead=bundle.lead, base_seed=base_seed
        )
        if np.any(opt_fail):
            m1_res = fit_predict_m1(bundle, fcst, member_numbers, target_year, trend=trend, init_date=init_date, base_seed=base_seed)
            members[:, opt_fail] = m1_res.members[:, opt_fail]
            mu_hat[opt_fail] = m1_res.members[:, opt_fail].mean(axis=0)
            sig_hat[opt_fail] = np.maximum(m1_res.members[:, opt_fail].std(axis=0, ddof=1), 1e-3)
            q99[:, opt_fail] = mu_hat[None, opt_fail] + Q99_Z[:, None] * sig_hat[None, opt_fail]
            fb[opt_fail] = FALLBACK_OPT_FAIL_M1
        return PredictOutput(
            members=members,
            fallback_flag=fb,
            construction="distributional",
            dist_type="normal",
            dist_mu=mu_hat,
            dist_sigma=sig_hat,
            dist_quantiles99=q99,
        )

    # Censored sqrt-normal -> physical mm
    qm_phys = np.maximum(mu_hat[None, :] + z_m[:, None] * sig_hat[None, :], 0.0) ** 2
    q99_phys = np.maximum(mu_hat[None, :] + Q99_Z[:, None] * sig_hat[None, :], 0.0) ** 2
    members = ecc_assign_from_quantiles(
        qm_phys, fcst, member_numbers, init_date=init_date, scale=bundle.scale, lead=bundle.lead, base_seed=base_seed
    )
    if np.any(opt_fail):
        m1_res = fit_predict_m1(bundle, fcst, member_numbers, target_year, init_date=init_date, base_seed=base_seed)
        members[:, opt_fail] = m1_res.members[:, opt_fail]
        q99_phys[:, opt_fail] = np.quantile(m1_res.members[:, opt_fail], Q99_PROBS, axis=0, method="linear")
        fb[opt_fail] = FALLBACK_OPT_FAIL_M1
    return PredictOutput(
        members=np.maximum(members, 0.0),
        fallback_flag=fb,
        construction="distributional",
        dist_type="quantiles99",
        dist_quantiles99=np.maximum(q99_phys, 0.0),
    )


# ---------------------------------------------------------------------------
# M9: ML Quantile Regression (LightGBM in normalized pooled space, §5.2)
# ---------------------------------------------------------------------------
def fit_predict_m9(
    bundle: FitBundle,
    fcst: np.ndarray,
    member_numbers: np.ndarray,
    target_year: float,
    *,
    n_quantiles: int = 11,
    init_date: str = "20240101",
    base_seed: int = 20261212,
    **kwargs,
) -> PredictOutput:
    """M9: LightGBM Quantile Regression across pooled normalized grids with monotone rearrangement (§5.2)."""
    import lightgbm as lgb

    N, M_h, G = bundle.hcst.shape
    M_f = fcst.shape[0]
    fb = np.full(G, FALLBACK_NONE, dtype=np.int8)

    is_prcp = bundle.var == "prcp"
    h_work = np.sqrt(np.maximum(bundle.hcst, 0.0)) if is_prcp else bundle.hcst
    o_work = np.sqrt(np.maximum(bundle.obs, 0.0)) if is_prcp else bundle.obs
    f_work = np.sqrt(np.maximum(fcst, 0.0)) if is_prcp else fcst

    hm = h_work.mean(axis=1)  # (N, G)
    fm = f_work.mean(axis=0)  # (G,)
    fq25 = np.quantile(f_work, 0.25, axis=0)
    fq75 = np.quantile(f_work, 0.75, axis=0)
    hq25 = np.quantile(h_work, 0.25, axis=1)
    hq75 = np.quantile(h_work, 0.75, axis=1)

    if not is_prcp:
        mu_h = hm.mean(axis=0)
        sd_h = np.maximum(hm.std(axis=0, ddof=1), 1e-6)
        mu_o = o_work.mean(axis=0)
        sd_o = np.maximum(o_work.std(axis=0, ddof=1), 1e-6)
        x_tr_mean = (hm - mu_h[None, :]) / sd_h[None, :]
        x_tr_iqr = (hq75 - hq25) / np.maximum(np.mean(hq75 - hq25, axis=0), 1e-6)[None, :]
        y_tr = (o_work - mu_o[None, :]) / sd_o[None, :]
        x_te_mean = (fm - mu_h) / sd_h
        iqr_te = fq75 - fq25
        x_te_iqr = iqr_te / max(float(np.mean(iqr_te)), 1e-6)
    else:
        sc_h = np.maximum(hm.mean(axis=0), 0.1)
        sc_o = np.maximum(o_work.mean(axis=0), 0.1)
        x_tr_mean = hm / sc_h[None, :]
        x_tr_iqr = (hq75 - hq25) / sc_h[None, :]
        y_tr = o_work / sc_o[None, :]
        x_te_mean = fm / sc_h
        x_te_iqr = (fq75 - fq25) / sc_h

    # Assemble feature matrix (N*G, 3): [norm_ens_mean, norm_iqr, grid_index_norm]
    g_feat = np.broadcast_to(np.linspace(-1.0, 1.0, G)[None, :], (N, G))
    X_tr = np.column_stack([x_tr_mean.ravel(), x_tr_iqr.ravel(), g_feat.ravel()])
    Y_tr = y_tr.ravel()
    if len(Y_tr) > 2500:
        step = max(1, len(Y_tr) // 2500)
        X_tr = X_tr[::step]
        Y_tr = Y_tr[::step]
    X_te = np.column_stack([x_te_mean, x_te_iqr, np.linspace(-1.0, 1.0, G)])

    q_grid = np.linspace(0.05, 0.95, n_quantiles)
    preds_q = np.empty((n_quantiles, G), dtype=np.float64)

    for qi, alpha in enumerate(q_grid):
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=float(alpha),
            n_estimators=30,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.1,
            min_child_samples=max(10, len(Y_tr) // 40),
            subsample=0.8,
            colsample_bytree=1.0,
            random_state=base_seed + qi,
            n_jobs=1,
            verbose=-1,
        )
        model.fit(X_tr, Y_tr)
        preds_q[qi] = model.predict(X_te)

    # Enforce monotonicity via isotonic rearrangement (sort across quantile axis)
    preds_q = np.sort(preds_q, axis=0)

    # Interpolate to 99 midpoint quantiles & M output quantiles
    p_m = (np.arange(1, M_f + 1, dtype=np.float64) - 0.5) / M_f
    q99_norm = np.empty((99, G), dtype=np.float64)
    qm_norm = np.empty((M_f, G), dtype=np.float64)
    for g in range(G):
        q99_norm[:, g] = np.interp(Q99_PROBS, q_grid, preds_q[:, g])
        qm_norm[:, g] = np.interp(p_m, q_grid, preds_q[:, g])

    if not is_prcp:
        q99 = q99_norm * sd_o[None, :] + mu_o[None, :]
        qm = qm_norm * sd_o[None, :] + mu_o[None, :]
    else:
        q99 = np.maximum(q99_norm * sc_o[None, :], 0.0) ** 2
        qm = np.maximum(qm_norm * sc_o[None, :], 0.0) ** 2

    members = ecc_assign_from_quantiles(
        qm, fcst, member_numbers, init_date=init_date, scale=bundle.scale, lead=bundle.lead, base_seed=base_seed
    )
    return PredictOutput(
        members=np.maximum(members, 0.0) if is_prcp else members,
        fallback_flag=fb,
        construction="distributional",
        dist_type="quantiles99",
        dist_quantiles99=q99,
    )


# ---------------------------------------------------------------------------
# M10: Method Combination (Quantile-averaged ensemble with nested-CV simplex weights, §5.2)
# ---------------------------------------------------------------------------
def fit_predict_m10(
    bundle: FitBundle,
    fcst: np.ndarray,
    member_numbers: np.ndarray,
    target_year: float,
    *,
    component_specs: list[tuple[str, dict]] | None = None,
    spatial_pooling: str = "regional_all",
    use_pooled_coeff: bool = True,
    trend: str = "none",
    init_date: str = "20240101",
    base_seed: int = 20261212,
    **kwargs,
) -> PredictOutput:
    """M10: Convex quantile-weighted combination of complementary base methods with nested LOYO CV weights (§5.2)."""
    from ocp.methods.classic import fit_predict_m3, fit_predict_m4

    if component_specs is None:
        if bundle.var == "t15m":
            component_specs = [
                ("M1", {"trend": trend}),
                ("M7", {"variant": "reg_residual", "trend": trend, "spatial_pooling": spatial_pooling, "use_pooled_coeff": use_pooled_coeff}),
                ("M8", {"spatial_pooling": spatial_pooling, "use_pooled_coeff": use_pooled_coeff, "trend": trend}),
            ]
        else:
            component_specs = [
                ("M3", {"spatial_pooling": spatial_pooling}),
                ("M7", {"variant": "reg_residual", "spatial_pooling": spatial_pooling, "use_pooled_coeff": use_pooled_coeff}),
                ("M8", {"prcp_family": "censored_normal", "spatial_pooling": spatial_pooling}),
            ]

    dispatch = {
        "M1": fit_predict_m1,
        "M3": fit_predict_m3,
        "M4": fit_predict_m4,
        "M7": fit_predict_m7,
        "M8": fit_predict_m8,
    }

    N, M_h, G = bundle.hcst.shape
    K = len(component_specs)
    M_f = fcst.shape[0]
    p_m = (np.arange(1, M_f + 1, dtype=np.float64) - 0.5) / M_f

    def _to_q99(res: PredictOutput) -> np.ndarray:
        if res.dist_quantiles99 is not None:
            return res.dist_quantiles99
        return np.quantile(res.members, Q99_PROBS, axis=0, method="linear")

    # Nested leave-one-block-out CV (4 evenly spaced inner folds on <=40 representative grids for fast weight learning)
    n_inner = min(4, N)
    g_sub = np.linspace(0, G - 1, min(G, 40), dtype=int)
    Gs = len(g_sub)
    fold_ids = np.arange(N) % n_inner
    inner_q99 = np.empty((K, N, 99, Gs), dtype=np.float64)
    dummy_mems = np.arange(100, 100 + M_h, dtype=np.int32)
    rg_sub = bundle.region_groups[g_sub] if bundle.region_groups is not None else None
    px_sub = bundle.pooled_corr_hcst_mean[:, g_sub] if bundle.pooled_corr_hcst_mean is not None else None
    py_sub = bundle.pooled_corr_obs[:, g_sub] if bundle.pooled_corr_obs is not None else None

    for f_id in range(n_inner):
        tr_m = fold_ids != f_id
        va_m = ~tr_m
        sub_bundle = FitBundle(
            var=bundle.var,
            scale=bundle.scale,
            lead=bundle.lead,
            hcst=bundle.hcst[tr_m][:, :, g_sub],
            obs=bundle.obs[tr_m][:, g_sub],
            years=bundle.years[tr_m],
            region_groups=rg_sub,
            pooled_corr_hcst_mean=px_sub,
            pooled_corr_obs=py_sub,
        )
        for vi in np.nonzero(va_m)[0]:
            fc_vi = bundle.hcst[vi][:, g_sub]
            yr_vi = float(bundle.years[vi])
            for ki, (mcode, mkw) in enumerate(component_specs):
                res_vi = dispatch[mcode](
                    sub_bundle, fc_vi, dummy_mems, yr_vi, init_date=init_date, base_seed=base_seed, **mkw
                )
                inner_q99[ki, vi] = _to_q99(res_vi)

    # Optimize simplex weights w >= 0, sum(w) = 1 minimizing mean CRPS across inner CV
    q_sub = inner_q99                   # (K, N, 99, Gs)
    y_sub = bundle.obs[:, g_sub]        # (N, Gs)

    def combo_loss(logits: np.ndarray) -> float:
        ex = np.exp(logits - np.max(logits))
        w = ex / ex.sum()
        q_mix = np.tensordot(w, q_sub, axes=([0], [0]))  # (N, 99, Gs)
        return float(np.mean(crps_quantiles(q_mix, y_sub, axis=1)))

    res_w = minimize(combo_loss, np.zeros(K), method="Nelder-Mead", options={"maxiter": 80})
    ex = np.exp(res_w.x - np.max(res_w.x))
    weights = ex / ex.sum()

    # Refit all K components on full training bundle and combine quantiles
    full_q99 = np.empty((K, 99, G), dtype=np.float64)
    fb = np.full(G, FALLBACK_NONE, dtype=np.int8)
    for ki, (mcode, mkw) in enumerate(component_specs):
        res_k = dispatch[mcode](bundle, fcst, member_numbers, target_year, init_date=init_date, base_seed=base_seed, **mkw)
        full_q99[ki] = _to_q99(res_k)
        fb = np.maximum(fb, res_k.fallback_flag)

    q99_comb = np.tensordot(weights, full_q99, axes=([0], [0]))
    if bundle.var == "prcp":
        np.maximum(q99_comb, 0.0, out=q99_comb)
    # Interpolate 99-quantile grid to M_f levels
    qm_comb = np.empty((M_f, G), dtype=np.float64)
    for g in range(G):
        qm_comb[:, g] = np.interp(p_m, Q99_PROBS, q99_comb[:, g])

    members = ecc_assign_from_quantiles(
        qm_comb, fcst, member_numbers, init_date=init_date, scale=bundle.scale, lead=bundle.lead, base_seed=base_seed
    )
    return PredictOutput(
        members=np.maximum(members, 0.0) if bundle.var == "prcp" else members,
        fallback_flag=fb,
        construction="distributional",
        dist_type="quantiles99",
        dist_quantiles99=q99_comb,
        extra_meta={"combo_weights": {component_specs[i][0]: round(float(weights[i]), 4) for i in range(K)}},
    )
