"""Unified, leak-proof evaluation engine for Track R, Exp A, A-T, B, C, G2, Track S, and ASOS check."""
from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ocp.clim.calendar import (
    ClimStats,
    compute_clim_stats,
    compute_detrended_clim_stats,
    parse_ymd,
    tercile_categories,
    tercile_probabilities,
)
from ocp.methods.base import FitBundle, PredictOutput
from ocp.methods.matching import apply_fcst_group_average, apply_hcst_spread_restore, build_spaced_groups
from ocp.methods.registry import run_g2_bcsd_path, run_method
from ocp.pipeline.datastore import OCPDataStore
from ocp.split.splitters import (
    assert_disjoint_dates,
    filter_exp_a_training_rows,
    filter_exp_at_training_rows,
    filter_exp_c_causal_fcst_rows,
    select_causal_window_inits,
    select_coeff_window_inits,
)
from ocp.verify.aggregate import aggregate_losses_official
from ocp.verify.metrics import (
    brier_score_category,
    crps_ensemble,
    crps_gaussian,
    crps_quantiles,
    deterministic_metrics,
    gaussian_tercile_probs,
    pinball_loss,
    pit_randomized,
    reliability_resolution_decomposition,
    roc_auc_binary,
    rps_ensemble,
    rps_probs,
    spread_error_ratio,
)


@dataclass
class MethodSpec:
    name: str
    method_code: str
    trend: str = "none"                      # "none" | "linear_detrend_restore" | "recent_clim_update"
    window_k: int = 0                        # 0, 1, 2 (causal [-k, 0])
    symmetric_window: bool = False           # Exp A reference only
    spatial_pooling: str = "gridwise"        # "gridwise" | "regional_all" | "regional_sn"
    coeff_window: str = "none"               # "none" | "seasonal_6w" | "trailing_52w"
    dequantize: bool = False                 # prcp M3-M6 optional dequantization
    member_matching: str = "default"         # "default" | "none" | "hcst_spread_restore" | "fcst_group_average"
    path: str = "G1"                         # "G1" | "G2"
    extra_kwargs: dict[str, Any] | None = None


def _resolve_member_matching(spec: MethodSpec, var: str) -> str:
    if spec.method_code in ("M0", "M1"):
        return "none"
    if spec.member_matching != "default":
        return spec.member_matching
    # Default §4.8: t15m -> hcst_spread_restore (except distributional M7/M8/M9/M10 using residual spread),
    # prcp -> fcst_group_average (except distributional residual M7/M8/M9/M10 which only use ensemble mean)
    if spec.method_code in ("M7", "M8", "M9", "M10"):
        ext = spec.extra_kwargs or {}
        if spec.method_code == "M7" and ext.get("variant") == "ccr":
            return "hcst_spread_restore" if var == "t15m" else "fcst_group_average"
        return "none"
    return "hcst_spread_restore" if var == "t15m" else "fcst_group_average"


def _score_prediction_exp_a(
    pred: PredictOutput,
    obs_y: np.ndarray,           # (G,)
    clim: ClimStats,
    *,
    var: str,
    fair_ref: bool = True,
) -> dict[str, np.ndarray]:
    """Compute per-grid CRPS & RPS under Neon/GPT v4.6 consensus scoring rules for Exp A / A-T."""
    p33, p66 = clim.p33, clim.p66
    obs_cat = tercile_categories(obs_y, p33, p66)

    # Reference climatology loss (fair in A/A-T + empirical auxiliary)
    ref_crps_fair = crps_ensemble(clim.samples, obs_y, fair=True, axis=0)
    ref_crps_emp = crps_ensemble(clim.samples, obs_y, fair=False, axis=0)
    ref_rps_fair = rps_ensemble(clim.samples, obs_y, p33, p66, fair=True, axis=0)
    ref_rps_emp = rps_probs(clim.ref_probs, obs_cat)

    # Same-member-count sensitivity (ALWAYS empirical, NEVER fair on ECC!)
    pred_crps_emp = crps_ensemble(pred.members, obs_y, fair=False, axis=0)
    pred_rps_emp = rps_ensemble(pred.members, obs_y, p33, p66, fair=False, axis=0)

    if pred.construction == "distributional":
        if pred.dist_type == "normal" and pred.dist_mu is not None and pred.dist_sigma is not None:
            pred_crps = crps_gaussian(pred.dist_mu, pred.dist_sigma, obs_y)
            probs = gaussian_tercile_probs(pred.dist_mu, pred.dist_sigma, p33, p66)
            pred_rps = rps_probs(probs, obs_cat)
        elif pred.dist_quantiles99 is not None:
            pred_crps = crps_quantiles(pred.dist_quantiles99, obs_y, axis=0)
            probs = tercile_probabilities(pred.dist_quantiles99, p33, p66)
            pred_rps = rps_probs(probs, obs_cat)
        else:
            pred_crps = pred_crps_emp
            pred_rps = pred_rps_emp
    elif pred.construction == "sample_member":
        pred_crps = crps_ensemble(pred.members, obs_y, fair=True, axis=0)
        pred_rps = rps_ensemble(pred.members, obs_y, p33, p66, fair=True, axis=0)
    else:
        # Grouped-restored / fixed quantile fallback -> empirical only (Neon/GPT v4.6)
        pred_crps = pred_crps_emp
        pred_rps = pred_rps_emp

    ens_mean = pred.members.mean(axis=0)
    bias = ens_mean - obs_y
    mae = np.abs(bias)
    sq_err = bias ** 2

    out = {
        "crps": pred_crps,
        "crps_emp": pred_crps_emp,
        "rps": pred_rps,
        "rps_emp": pred_rps_emp,
        "ref_crps": ref_crps_fair if fair_ref else ref_crps_emp,
        "ref_crps_emp": ref_crps_emp,
        "ref_rps": ref_rps_fair if fair_ref else ref_rps_emp,
        "ref_rps_emp": ref_rps_emp,
        "bias": bias,
        "mae": mae,
        "sq_err": sq_err,
        "ref_sq_err": (clim.mean - obs_y) ** 2,
    }
    if var == "prcp":
        p90 = np.quantile(pred.members, 0.90, axis=0, method="linear")
        out["pinball_p90"] = pinball_loss(p90, obs_y, q=0.90)
        out["sqrt_mae"] = np.abs(np.sqrt(np.maximum(ens_mean, 0.0)) - np.sqrt(np.maximum(obs_y, 0.0)))
    return out


def _score_prediction_exp_b(
    pred: PredictOutput,
    obs_y: np.ndarray,
    clim: ClimStats,
    detrend_clim: ClimStats,
    *,
    var: str,
) -> dict[str, np.ndarray]:
    """Operational empirical scoring on actual output M members for Exp B / C (§6)."""
    p33, p66 = clim.p33, clim.p66
    obs_cat = tercile_categories(obs_y, p33, p66)

    pred_crps = crps_ensemble(pred.members, obs_y, fair=False, axis=0)
    pred_rps = rps_ensemble(pred.members, obs_y, p33, p66, fair=False, axis=0)
    ref_crps = crps_ensemble(clim.samples, obs_y, fair=False, axis=0)
    ref_rps = rps_probs(clim.ref_probs, obs_cat)

    # Detrended climatology dual interpretation (§6)
    dt_cat = tercile_categories(obs_y, detrend_clim.p33, detrend_clim.p66)
    pred_rps_dt = rps_ensemble(pred.members, obs_y, detrend_clim.p33, detrend_clim.p66, fair=False, axis=0)
    ref_crps_dt = crps_ensemble(detrend_clim.samples, obs_y, fair=False, axis=0)
    ref_rps_dt = rps_probs(detrend_clim.ref_probs, dt_cat)

    # Auxiliary fair CRPS ONLY when genuinely sample_member (N/A for deterministic ECC, GPT v4.6 §1)
    if pred.construction == "sample_member":
        pred_crps_fair = crps_ensemble(pred.members, obs_y, fair=True, axis=0)
    else:
        pred_crps_fair = np.full_like(pred_crps, np.nan)

    probs = tercile_probabilities(pred.members, p33, p66)
    bs_bn = brier_score_category(probs, obs_cat, 0)
    bs_an = brier_score_category(probs, obs_cat, 2)
    ref_bs_bn = brier_score_category(clim.ref_probs, obs_cat, 0)
    ref_bs_an = brier_score_category(clim.ref_probs, obs_cat, 2)

    ens_mean = pred.members.mean(axis=0)
    bias = ens_mean - obs_y
    out = {
        "crps": pred_crps,
        "crps_fair_aux": pred_crps_fair,
        "rps": pred_rps,
        "ref_crps": ref_crps,
        "ref_rps": ref_rps,
        "ref_crps_dt": ref_crps_dt,
        "pred_rps_dt": pred_rps_dt,
        "ref_rps_dt": ref_rps_dt,
        "bs_bn": bs_bn,
        "bs_an": bs_an,
        "ref_bs_bn": ref_bs_bn,
        "ref_bs_an": ref_bs_an,
        "bias": bias,
        "mae": np.abs(bias),
        "sq_err": bias ** 2,
        "ref_sq_err": (clim.mean - obs_y) ** 2,
    }
    if var == "prcp":
        p90 = np.quantile(pred.members, 0.90, axis=0, method="linear")
        out["pinball_p90"] = pinball_loss(p90, obs_y, q=0.90)
        out["sqrt_mae"] = np.abs(np.sqrt(np.maximum(ens_mean, 0.0)) - np.sqrt(np.maximum(obs_y, 0.0)))
        out["dry_bias_1mm"] = (pred.members < 1.0).mean(axis=0) - (obs_y < 1.0).astype(np.float64)
    return out


class StandardizedPoolCache:
    """Precomputes per-(init, lead, source_year) HCST ensemble means and obs for fast 52-week pooled correlation."""

    def __init__(self, ds: OCPDataStore, var: str, scale: str, path: str = "G1") -> None:
        self.ds = ds
        self.var = var
        self.scale = scale
        self.path = path
        self.hc_cube = ds.get_g1_cube(var, scale, "HCST") if path == "G1" else ds.get_native107_cube(var, scale, "HCST")
        self.n_leads = 8 if scale == "week" else 3
        self.G = 403 if path == "G1" else 107

        # Cache (init, li) -> (years (Ny,), valid_starts (Ny,), valid_ends (Ny,), hcst_mean (Ny, G), obs (Ny, G))
        self._data: dict[tuple[str, int], tuple[np.ndarray, list[str], list[str], np.ndarray, np.ndarray]] = {}

    def get_case(self, init: str, li: int, max_year: int = 2016) -> tuple[np.ndarray, list[str], list[str], np.ndarray, np.ndarray]:
        key = (init, li)
        if key not in self._data:
            yrs = [yr for yr in range(1993, 2023) if (init, yr) in self.hc_cube.slices]
            hm_list, ob_list, vs_list, ve_list = [], [], [], []
            for yr in yrs:
                arr, _ = self.ds.hcst_slice(self.hc_cube, init, yr, li)
                if self.var == "prcp":
                    hm_list.append(np.sqrt(np.maximum(arr, 0.0)).mean(axis=0))
                else:
                    hm_list.append(arr.mean(axis=0))
                vs, ve, _ = self.ds.get_valid_dates(self.scale, "HCST", init, yr, li)
                vs_list.append(f"{vs.year:04d}{vs.month:02d}{vs.day:02d}")
                ve_list.append(f"{ve.year:04d}{ve.month:02d}{ve.day:02d}")
                ob_v = (
                    self.ds.obs_store.period_era5_land(self.var, vs, ve)
                    if self.path == "G1"
                    else self.ds.obs_store.period_era5_g2(self.var, vs, ve)
                )
                ob_list.append(np.sqrt(np.maximum(ob_v, 0.0)) if self.var == "prcp" else ob_v)
            self._data[key] = (
                np.array(yrs, dtype=np.int32),
                vs_list,
                ve_list,
                np.stack(hm_list, axis=0),
                np.stack(ob_list, axis=0),
            )
        yrs, vss, ves, hm, ob = self._data[key]
        m = yrs <= max_year
        return yrs[m], [vss[i] for i in np.nonzero(m)[0]], [ves[i] for i in np.nonzero(m)[0]], hm[m], ob[m]

    def build_pooled_standardized(
        self,
        pool_inits: list[str],
        li: int,
        *,
        max_year: int = 2016,
        exclude_source_year: int | None = None,
        exclude_intervals: list[tuple[dt.date, dt.date]] | None = None,
        max_valid_end: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return strictly leak-free pooled standardized (x_z, y_z) across `pool_inits` for M7/M8 (§4.5)."""
        xs, ys = [], []
        excl = exclude_intervals or []
        for ini in pool_inits:
            yrs, vss, ves, hm, ob = self.get_case(ini, li, max_year=max_year)
            keep = np.ones(len(yrs), dtype=bool)
            if exclude_source_year is not None:
                keep &= yrs != exclude_source_year
            if max_valid_end is not None:
                keep &= np.array([ve <= max_valid_end for ve in ves], dtype=bool)
            if excl:
                for i in np.nonzero(keep)[0]:
                    s, e = parse_ymd(vss[i]), parse_ymd(ves[i])
                    if any(not (e < ts or te < s) for ts, te in excl):
                        keep[i] = False
            if keep.sum() < 5:
                continue
            hk = hm[keep]
            ok = ob[keep]
            hx = (hk - hk.mean(axis=0, keepdims=True)) / np.maximum(hk.std(axis=0, ddof=1, keepdims=True), 1e-6)
            oy = (ok - ok.mean(axis=0, keepdims=True)) / np.maximum(ok.std(axis=0, ddof=1, keepdims=True), 1e-6)
            xs.append(hx)
            ys.append(oy)
        if not xs:
            return np.zeros((0, self.G)), np.zeros((0, self.G))
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _assemble_hcst_training(
    ds: OCPDataStore,
    cube,
    var: str,
    scale: str,
    li: int,
    win_inits: list[str],
    *,
    path: str = "G1",
    max_year: int = 2016,
    exclude_source_year: int | None = None,
    exclude_intervals: list[tuple[dt.date, dt.date]] | None = None,
    max_valid_end: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[dt.date, dt.date]]]:
    """Assemble (hcst (N, M_h, G), obs (N, G), valid_start_years (N,), train_intervals) with strict exclusion."""
    h_list, o_list, y_list, iv_list = [], [], [], []
    excl = exclude_intervals or []
    for ini in win_inits:
        for yr in range(1993, max_year + 1):
            if exclude_source_year is not None and yr == exclude_source_year:
                continue
            if (ini, yr) not in cube.slices:
                continue
            vs, ve, _ = ds.get_valid_dates(scale, "HCST", ini, yr, li)
            if max_valid_end is not None and f"{ve.year:04d}{ve.month:02d}{ve.day:02d}" > max_valid_end:
                continue
            if excl and any(not (ve < ts or te < vs) for ts, te in excl):
                continue
            arr, _ = ds.hcst_slice(cube, ini, yr, li)
            ob = (
                ds.obs_store.period_era5_land(var, vs, ve)
                if path == "G1"
                else ds.obs_store.period_era5_g2(var, vs, ve)
            )
            h_list.append(arr)
            o_list.append(ob)
            y_list.append(float(vs.year))  # valid_start year axis (§3.2)
            iv_list.append((vs, ve))
    return (
        np.stack(h_list, axis=0),
        np.stack(o_list, axis=0),
        np.array(y_list, dtype=np.float64),
        iv_list,
    )


def evaluate_exp_a(
    ds: OCPDataStore,
    var: str,
    scale: str,
    specs: list[MethodSpec],
    *,
    inits: list[str],
    leads_idx: list[int] | None = None,
    test_years: list[int] | None = None,
    matching_params: dict[tuple[str, int], dict[str, Any]] | None = None,
    verify_disjoint: bool = True,
) -> dict[str, pd.DataFrame]:
    """Run leak-free Experiment A (HCST LOYO cross-validation) over 403 grids for a list of MethodSpecs."""
    n_leads_all = 8 if scale == "week" else 3
    lead_indices = list(range(n_leads_all)) if leads_idx is None else leads_idx
    t_years = list(range(1993, 2017)) if test_years is None else test_years

    need_g1 = any(s.path == "G1" for s in specs)
    need_g2 = any(s.path == "G2" for s in specs)
    hc_g1 = ds.get_g1_cube(var, scale, "HCST") if need_g1 else None
    hc_g2 = ds.get_native107_cube(var, scale, "HCST") if need_g2 else None

    pool_cache_g1 = StandardizedPoolCache(ds, var, scale, "G1") if any(s.path == "G1" and s.coeff_window != "none" for s in specs) else None
    pool_cache_g2 = StandardizedPoolCache(ds, var, scale, "G2") if any(s.path == "G2" and s.coeff_window != "none" for s in specs) else None

    w_all = ds.geom.area_weights_all
    w_s = ds.geom.area_weights_south
    w_n = ds.geom.area_weights_north
    w_jeju = np.where(ds.geom.is_jeju, np.cos(np.deg2rad(ds.geom.land_lat)), 0.0)
    w_jeju /= w_jeju.sum()
    w_edge = np.where(ds.geom.is_edge, np.cos(np.deg2rad(ds.geom.land_lat)), 0.0)
    w_edge /= w_edge.sum()

    valid_start_by_init_lead: dict[int, dict[str, dt.date]] = {}
    for li in lead_indices:
        valid_start_by_init_lead[li] = {
            ini: ds.get_valid_dates(scale, "FCST", ini, 0, li)[0] for ini in ds.all_inits
        }

    records: dict[str, list[dict[str, Any]]] = {s.name: [] for s in specs}
    step_mm = 6.048 if scale == "week" else 25.92

    for ini in inits:
        for li in lead_indices:
            lead_code = ("W" if scale == "week" else "M") + f"{li + 1:02d}"
            mm_info = (matching_params or {}).get((ini, li), {})
            spread_ratio = float(mm_info.get("spread_ratio", 1.0))

            for ty in t_years:
                vs_te, ve_te, _ = ds.get_valid_dates(scale, "HCST", ini, ty, li)
                obs_te_403 = ds.obs_store.period_era5_land(var, vs_te, ve_te)
                vs_str = f"{vs_te.year:04d}{vs_te.month:02d}{vs_te.day:02d}"
                ve_str = f"{ve_te.year:04d}{ve_te.month:02d}{ve_te.day:02d}"

                # LOYO climatology (1991-2020 excluding any overlap with [vs_te, ve_te])
                c_yrs, c_vals_403, c_ivs = ds.obs_store.clim_samples_era5_land(
                    var, vs_te, scale, (1991, 2020), exclude_intervals=[(vs_te, ve_te)]
                )
                if verify_disjoint:
                    assert_disjoint_dates(c_ivs, [(vs_te, ve_te)])
                clim_403 = compute_clim_stats(c_yrs, c_vals_403)
                clim_am_all = compute_clim_stats(c_yrs, c_vals_403 @ w_all)

                # Cache per-(path, k, symmetric) training data & pooled coeff for this (ini, li, ty)
                train_cache: dict[tuple[str, int, bool], tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}
                coeff_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

                if need_g2:
                    _, c_vals_107 = ds.obs_store.clim_samples_era5_g2(
                        var, vs_te, scale, (1991, 2020), exclude_intervals=[(vs_te, ve_te)]
                    )
                    clim_mean_107 = c_vals_107.mean(axis=0)
                    clim_max_403 = c_vals_403.max(axis=0)
                else:
                    clim_mean_107 = None
                    clim_max_403 = None

                for spec in specs:
                    tk = (spec.path, spec.window_k, spec.symmetric_window)
                    if tk not in train_cache:
                        win_inits, act_k = select_causal_window_inits(
                            ds.all_inits,
                            ini,
                            spec.window_k,
                            regime_map=ds.regime_map,
                            allow_cross_20260511=True,
                            symmetric=spec.symmetric_window,
                        )
                        cube_use = hc_g1 if spec.path == "G1" else hc_g2
                        h_tr, o_tr, y_tr, iv_tr = _assemble_hcst_training(
                            ds,
                            cube_use,
                            var,
                            scale,
                            li,
                            win_inits,
                            path=spec.path,
                            max_year=2016,
                            exclude_source_year=ty,
                            exclude_intervals=[(vs_te, ve_te)],
                        )
                        if verify_disjoint:
                            assert_disjoint_dates(iv_tr, [(vs_te, ve_te)])
                        train_cache[tk] = (h_tr, o_tr, y_tr, act_k)

                    h_tr, o_tr, y_tr, act_k = train_cache[tk]
                    px, py = None, None
                    if spec.coeff_window != "none":
                        ck = (spec.path, spec.coeff_window)
                        if ck not in coeff_cache:
                            p_inits = select_coeff_window_inits(
                                ds.all_inits,
                                ini,
                                regime_map=ds.regime_map,
                                mode=spec.coeff_window,
                                valid_start_by_init=valid_start_by_init_lead[li],
                                allow_cross_20260511=True,
                            )
                            pcache = pool_cache_g1 if spec.path == "G1" else pool_cache_g2
                            assert pcache is not None
                            coeff_cache[ck] = pcache.build_pooled_standardized(
                                p_inits,
                                li,
                                max_year=2016,
                                exclude_source_year=ty,
                                exclude_intervals=[(vs_te, ve_te)],
                            )
                        px, py = coeff_cache[ck]

                    # Region groups
                    if spec.path == "G1":
                        rg = ds.region_sn_403 if spec.spatial_pooling == "regional_sn" else ds.region_all_403
                    else:
                        rg = ds.region_all_107

                    bundle = FitBundle(
                        var=var,
                        scale=scale,
                        lead=lead_code,
                        hcst=h_tr,
                        obs=o_tr,
                        years=y_tr,
                        region_groups=rg,
                        pooled_corr_hcst_mean=px,
                        pooled_corr_obs=py,
                    )

                    # Test HCST slice
                    cube_use = hc_g1 if spec.path == "G1" else hc_g2
                    fc_te, mem_ids = ds.hcst_slice(cube_use, ini, ty, li)

                    # In Exp A (HCST -> HCST), both train and test are already on the same HCST member basis.
                    # Stretching within-year HCST anomalies around x_bar in Exp A violates fair CRPS properness
                    # (+0.04 to +0.08 fake CRPSS on M=7 because x_bar variance stays 1/(r^2*M)).
                    # §4.8 member matching bridges HCST -> FCST in Exp B, Exp C, and operational CLI.
                    fc_te_in = fc_te
                    run_mm = "none"
                    use_ratio = 1.0

                    mkw = {
                        "trend": spec.trend,
                        "spatial_pooling": spec.spatial_pooling,
                        "use_pooled_coeff": spec.coeff_window != "none",
                        **(spec.extra_kwargs or {}),
                    }
                    if spec.path == "G1":
                        pred = run_method(
                            spec.method_code,
                            bundle,
                            fc_te_in,
                            mem_ids,
                            float(vs_te.year),
                            member_matching=run_mm,
                            spread_ratio=use_ratio,
                            dequantize=spec.dequantize,
                            prcp_step_mm=step_mm,
                            init_date=f"{ini}_{ty}",
                            method_kwargs=mkw,
                        )
                    else:
                        pred = run_g2_bcsd_path(
                            spec.method_code,
                            bundle,
                            fc_te_in,
                            mem_ids,
                            float(vs_te.year),
                            clim_mean_107=clim_mean_107,
                            clim_mean_403=clim_403.mean,
                            clim_max_403=clim_max_403,
                            W_g1_active107=ds.W_g1_active107,
                            member_matching=run_mm,
                            spread_ratio=use_ratio,
                            dequantize=spec.dequantize,
                            prcp_step_mm=step_mm,
                            init_date=f"{ini}_{ty}",
                            method_kwargs=mkw,
                        )

                    sc = _score_prediction_exp_a(pred, obs_te_403, clim_403, var=var, fair_ref=True)

                    # Area-mean derived CRPS (spatial consistency diagnostic §5.4)
                    mem_am = pred.members @ w_all
                    obs_am = float(obs_te_403 @ w_all)
                    am_crps = float(
                        crps_ensemble(
                            mem_am,
                            np.array(obs_am),
                            fair=(pred.construction == "sample_member"),
                            axis=0,
                        )
                    )
                    am_ref_crps = float(crps_ensemble(clim_am_all.samples, np.array(obs_am), fair=True, axis=0))

                    rec = {
                        "init": ini,
                        "lead": lead_code,
                        "source_year": ty,
                        "valid_start": vs_str,
                        "valid_end": ve_str,
                        "actual_k": act_k,
                        "n_train_cases": int(h_tr.shape[0]),
                        "n_fallback": int((pred.fallback_flag > 0).sum()),
                        "construction": pred.construction,
                        "crps_all": float(sc["crps"] @ w_all),
                        "crps_south": float(sc["crps"] @ w_s),
                        "crps_north": float(sc["crps"] @ w_n),
                        "crps_jeju": float(sc["crps"] @ w_jeju),
                        "crps_edge": float(sc["crps"] @ w_edge),
                        "crps_emp_all": float(sc["crps_emp"] @ w_all),
                        "ref_crps_all": float(sc["ref_crps"] @ w_all),
                        "ref_crps_south": float(sc["ref_crps"] @ w_s),
                        "ref_crps_north": float(sc["ref_crps"] @ w_n),
                        "ref_crps_emp_all": float(sc["ref_crps_emp"] @ w_all),
                        "rps_all": float(sc["rps"] @ w_all),
                        "rps_south": float(sc["rps"] @ w_s),
                        "rps_north": float(sc["rps"] @ w_n),
                        "rps_emp_all": float(sc["rps_emp"] @ w_all),
                        "ref_rps_all": float(sc["ref_rps"] @ w_all),
                        "ref_rps_emp_all": float(sc["ref_rps_emp"] @ w_all),
                        "bias_all": float(sc["bias"] @ w_all),
                        "mae_all": float(sc["mae"] @ w_all),
                        "mse_all": float(sc["sq_err"] @ w_all),
                        "ref_mse_all": float(sc["ref_sq_err"] @ w_all),
                        "area_mean_crps": am_crps,
                        "area_mean_ref_crps": am_ref_crps,
                    }
                    if var == "prcp":
                        rec["pinball_p90_all"] = float(sc["pinball_p90"] @ w_all)
                        rec["sqrt_mae_all"] = float(sc["sqrt_mae"] @ w_all)
                    records[spec.name].append(rec)

    return {name: pd.DataFrame(rows) for name, rows in records.items()}


def evaluate_exp_at(
    ds: OCPDataStore,
    var: str,
    scale: str,
    specs: list[MethodSpec],
    *,
    matching_params: dict[tuple[str, int], dict[str, Any]] | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Run Time-Split Validation A-T (§4.2 + GPT v4.6 §2 item 4 & §3.5):

    - 12 extended30 inits (2026-05-11..2026-07-27)
    - Train: 1993-2016 with strict `valid_end <= 20161231`
    - Test: 2017-2021 (2022 excluded)
    - Climatology/thresholds/normalization: 1993-2016 obs ONLY (24 samples)
    - Also scores trend-climatology auxiliary benchmark (§4.6) & warming diagnostics (§4.2, §5.6)!
    """
    inits_30 = [ini for ini in ds.all_inits if ini >= "20260511"]
    assert len(inits_30) == 12
    n_leads = 8 if scale == "week" else 3
    test_years = list(range(2017, 2022))

    hc_g1 = ds.get_g1_cube(var, scale, "HCST")
    pool_cache = StandardizedPoolCache(ds, var, scale, "G1") if any(s.coeff_window != "none" for s in specs) else None
    w_all = ds.geom.area_weights_all
    w_s = ds.geom.area_weights_south
    w_n = ds.geom.area_weights_north

    valid_start_by_init_lead = {
        li: {ini: ds.get_valid_dates(scale, "FCST", ini, 0, li)[0] for ini in ds.all_inits} for li in range(n_leads)
    }

    records: dict[str, list[dict[str, Any]]] = {s.name: [] for s in specs}
    records["TREND_CLIM"] = []
    warming_rows: list[dict[str, Any]] = []
    step_mm = 6.048 if scale == "week" else 25.92

    for ini in inits_30:
        for li in range(n_leads):
            lead_code = ("W" if scale == "week" else "M") + f"{li + 1:02d}"
            vs_fc, _, _ = ds.get_valid_dates(scale, "FCST", ini, 0, li)

            # 1993-2016 climatology strictly from 1993-2016 (24 samples, §3.5)
            c_yrs, c_vals_403, c_ivs = ds.obs_store.clim_samples_era5_land(var, vs_fc, scale, (1993, 2016))
            # Filter any 2016-start sample that spills past 2016-12-31 (shouldn't happen in May-Jul inits, assert anyway)
            assert all(e <= dt.date(2016, 12, 31) for _, e in c_ivs), "A-T clim spilled into 2017!"
            clim_24 = compute_clim_stats(c_yrs, c_vals_403)

            # Baseline 1993-2016 model mean for warming diagnostic
            h24, o24, y24, iv24 = _assemble_hcst_training(
                ds, hc_g1, var, scale, li, [ini], path="G1", max_year=2016, max_valid_end="20161231"
            )
            m24_mean = h24.mean(axis=(0, 1))  # (403,)
            o24_mean = o24.mean(axis=0)       # (403,)

            mm_info = (matching_params or {}).get((ini, li), {})
            spread_ratio = float(mm_info.get("spread_ratio", 1.0))

            for ty in test_years:
                vs_te, ve_te, _ = ds.get_valid_dates(scale, "HCST", ini, ty, li)
                obs_te = ds.obs_store.period_era5_land(var, vs_te, ve_te)
                fc_te, mem_ids = ds.hcst_slice(hc_g1, ini, ty, li)
                vs_str = f"{vs_te.year:04d}{vs_te.month:02d}{vs_te.day:02d}"
                ve_str = f"{ve_te.year:04d}{ve_te.month:02d}{ve_te.day:02d}"

                # Warming diagnostic row
                mod_warm = float((fc_te.mean(axis=0) - m24_mean) @ w_all)
                obs_warm = float((obs_te - o24_mean) @ w_all)
                warming_rows.append(
                    {
                        "init": ini,
                        "lead": lead_code,
                        "source_year": ty,
                        "valid_start": vs_str,
                        "obs_warming": obs_warm,
                        "model_warming": mod_warm,
                        "excess_warming": mod_warm - obs_warm,
                        "excess_south": float(((fc_te.mean(axis=0) - m24_mean) - (obs_te - o24_mean)) @ w_s),
                        "excess_north": float(((fc_te.mean(axis=0) - m24_mean) - (obs_te - o24_mean)) @ w_n),
                    }
                )

                # Auxiliary Trend-Climatology benchmark (§4.6): extrapolate 1993-2016 obs trend to ty
                tclim = compute_detrended_clim_stats(c_yrs, c_vals_403, target_year=float(vs_te.year))
                tc_crps = crps_ensemble(tclim.samples, obs_te, fair=True, axis=0)
                ref_crps = crps_ensemble(clim_24.samples, obs_te, fair=True, axis=0)
                tc_rps = rps_ensemble(tclim.samples, obs_te, clim_24.p33, clim_24.p66, fair=True, axis=0)
                ref_rps = rps_ensemble(clim_24.samples, obs_te, clim_24.p33, clim_24.p66, fair=True, axis=0)
                records["TREND_CLIM"].append(
                    {
                        "init": ini,
                        "lead": lead_code,
                        "source_year": ty,
                        "valid_start": vs_str,
                        "valid_end": ve_str,
                        "crps_all": float(tc_crps @ w_all),
                        "ref_crps_all": float(ref_crps @ w_all),
                        "rps_all": float(tc_rps @ w_all),
                        "ref_rps_all": float(ref_rps @ w_all),
                        "bias_all": float((tclim.mean - obs_te) @ w_all),
                    }
                )

                for spec in specs:
                    win_inits, _ = select_causal_window_inits(
                        ds.all_inits, ini, spec.window_k, regime_map=ds.regime_map, allow_cross_20260511=True
                    )
                    h_tr, o_tr, y_tr, iv_tr = _assemble_hcst_training(
                        ds, hc_g1, var, scale, li, win_inits, path="G1", max_year=2016, max_valid_end="20161231"
                    )
                    assert_disjoint_dates(iv_tr, [(vs_te, ve_te)])

                    px, py = None, None
                    if spec.coeff_window != "none" and pool_cache is not None:
                        p_inits = select_coeff_window_inits(
                            ds.all_inits,
                            ini,
                            regime_map=ds.regime_map,
                            mode=spec.coeff_window,
                            valid_start_by_init=valid_start_by_init_lead[li],
                            allow_cross_20260511=True,
                        )
                        px, py = pool_cache.build_pooled_standardized(
                            p_inits, li, max_year=2016, max_valid_end="20161231"
                        )

                    rg = ds.region_sn_403 if spec.spatial_pooling == "regional_sn" else ds.region_all_403
                    bundle = FitBundle(
                        var=var, scale=scale, lead=lead_code, hcst=h_tr, obs=o_tr, years=y_tr,
                        region_groups=rg, pooled_corr_hcst_mean=px, pooled_corr_obs=py,
                    )
                    # In A-T (HCST -> HCST), keep native HCST member basis to avoid fair CRPS stretch bias
                    fc_in = fc_te
                    run_mm = "none"
                    use_ratio = 1.0

                    pred = run_method(
                        spec.method_code,
                        bundle,
                        fc_in,
                        mem_ids,
                        float(vs_te.year),
                        member_matching=run_mm,
                        spread_ratio=use_ratio,
                        dequantize=spec.dequantize,
                        prcp_step_mm=step_mm,
                        init_date=f"{ini}_{ty}",
                        method_kwargs={
                            "trend": spec.trend,
                            "spatial_pooling": spec.spatial_pooling,
                            "use_pooled_coeff": spec.coeff_window != "none",
                            **(spec.extra_kwargs or {}),
                        },
                    )
                    sc = _score_prediction_exp_a(pred, obs_te, clim_24, var=var, fair_ref=True)
                    records[spec.name].append(
                        {
                            "init": ini,
                            "lead": lead_code,
                            "source_year": ty,
                            "valid_start": vs_str,
                            "valid_end": ve_str,
                            "crps_all": float(sc["crps"] @ w_all),
                            "crps_south": float(sc["crps"] @ w_s),
                            "crps_north": float(sc["crps"] @ w_n),
                            "ref_crps_all": float(sc["ref_crps"] @ w_all),
                            "rps_all": float(sc["rps"] @ w_all),
                            "ref_rps_all": float(sc["ref_rps"] @ w_all),
                            "bias_all": float(sc["bias"] @ w_all),
                            "mae_all": float(sc["mae"] @ w_all),
                        }
                    )

    return {k: pd.DataFrame(v) for k, v in records.items()}, pd.DataFrame(warming_rows)


def evaluate_exp_b(
    ds: OCPDataStore,
    var: str,
    scale: str,
    specs: list[MethodSpec],
    *,
    inits: list[str] | None = None,
    max_hcst_year: int = 2016,
    allow_cross_20260511: bool = True,
    matching_params: dict[tuple[str, int], dict[str, Any]] | None = None,
    collect_grid_diagnostics: bool = False,
    collect_prob_comparison: bool = False,
    collect_spatial_control: bool = False,
    exp_c_mode: str | None = None,   # None | "cumulative_equal" | "ewma_bias" | "recent_clim_update"
    delay_days: int = 7,
) -> dict[str, Any]:
    """Run Independent Forecast Verification (Experiment B) or Operational Cumulative Learning (Experiment C).

    Returns dict with:
      - `scores`: {spec_name: DataFrame}
      - `trend_clim`: DataFrame (1993-2016 trend-extrapolated climatology auxiliary benchmark, §4.6)
      - `grid_stats`: optional per-grid Bias/MAE/CRPSS/RPSS for maps (§6)
      - `spatial_control`: optional shuffled-grid spatial consistency comparison (§5.4)
      - `prob_comparison`: optional member-count vs parametric vs logistic tercile probability comparison (§6)
      - `asos_check`: optional ASOS independent station check on G1 outputs (§3.3)
    """
    use_inits = ds.all_inits if inits is None else inits
    n_leads = 8 if scale == "week" else 3
    need_g1 = any(s.path == "G1" for s in specs)
    need_g2 = any(s.path == "G2" for s in specs)
    hc_g1 = ds.get_g1_cube(var, scale, "HCST") if need_g1 else None
    fc_g1 = ds.get_g1_cube(var, scale, "FCST") if need_g1 else None
    hc_g2 = ds.get_native107_cube(var, scale, "HCST") if need_g2 else None
    fc_g2 = ds.get_native107_cube(var, scale, "FCST") if need_g2 else None

    pool_cache_g1 = StandardizedPoolCache(ds, var, scale, "G1") if any(s.path == "G1" and s.coeff_window != "none" for s in specs) else None
    pool_cache_g2 = StandardizedPoolCache(ds, var, scale, "G2") if any(s.path == "G2" and s.coeff_window != "none" for s in specs) else None

    w_all = ds.geom.area_weights_all
    w_s = ds.geom.area_weights_south
    w_n = ds.geom.area_weights_north
    w_jeju = np.where(ds.geom.is_jeju, np.cos(np.deg2rad(ds.geom.land_lat)), 0.0)
    w_jeju /= w_jeju.sum()
    w_edge = np.where(ds.geom.is_edge, np.cos(np.deg2rad(ds.geom.land_lat)), 0.0)
    w_edge /= w_edge.sum()

    valid_start_by_init_lead = {
        li: {ini: ds.get_valid_dates(scale, "FCST", ini, 0, li)[0] for ini in ds.all_inits} for li in range(n_leads)
    }

    # For Exp C cumulative FCST lookup
    fcst_periods = ds.periods[(ds.periods["scale"] == scale) & (ds.periods["kind"] == "FCST")].copy()

    records: dict[str, list[dict[str, Any]]] = {s.name: [] for s in specs}
    trend_clim_rows: list[dict[str, Any]] = []
    spatial_ctrl_rows: list[dict[str, Any]] = []
    asos_check_rows: list[dict[str, Any]] = []

    # Per-grid accumulators for maps (core leads only, first/primary spec + M0 + M1)
    core_leads = set(ds.cfg["data"]["core_leads"][scale])
    grid_acc: dict[str, dict[str, list[np.ndarray]]] = {
        s.name: {"crps": [], "ref_crps": [], "rps": [], "ref_rps": [], "bias": [], "mae": []}
        for s in specs
    } if collect_grid_diagnostics else {}

    # Area-mean PIT / reliability / prob-comparison storage for primary spec
    prob_records: dict[str, list[dict[str, Any]]] = {s.name: [] for s in specs} if collect_prob_comparison else {}
    step_mm = 6.048 if scale == "week" else 25.92
    rng_shuf = np.random.default_rng(20261212)

    stn_land_idx = ds.asos66_map["land_grid_idx"].to_numpy(dtype=int)
    stn_is_kma62 = ds.obs_store.asos_is_kma62
    stn_in_mask = ds.asos66_map["raw_in_land_mask"].to_numpy(dtype=bool)

    for ini in use_inits:
        reg = ds.regime_map[ini]
        for li in range(n_leads):
            lead_code = ("W" if scale == "week" else "M") + f"{li + 1:02d}"
            vs_fc, ve_fc, _ = ds.get_valid_dates(scale, "FCST", ini, 0, li)
            vs_str = f"{vs_fc.year:04d}{vs_fc.month:02d}{vs_fc.day:02d}"
            ve_str = f"{ve_fc.year:04d}{ve_fc.month:02d}{ve_fc.day:02d}"

            obs_fc = ds.obs_store.period_era5_land(var, vs_fc, ve_fc)
            c_yrs, c_vals_403, _ = ds.obs_store.clim_samples_era5_land(var, vs_fc, scale, (1991, 2020))
            clim_403 = compute_clim_stats(c_yrs, c_vals_403)
            dt_clim_403 = compute_detrended_clim_stats(c_yrs, c_vals_403, target_year=float(vs_fc.year))
            clim_am = compute_clim_stats(c_yrs, c_vals_403 @ w_all)

            # Auxiliary trend-climatology fitted strictly on 1993-2016 obs (§4.6)
            c24_yrs, c24_vals, _ = ds.obs_store.clim_samples_era5_land(var, vs_fc, scale, (1993, 2016))
            tclim_24 = compute_detrended_clim_stats(c24_yrs, c24_vals, target_year=float(vs_fc.year))
            tc_crps = crps_ensemble(tclim_24.samples, obs_fc, fair=False, axis=0)
            ref_crps_b = crps_ensemble(clim_403.samples, obs_fc, fair=False, axis=0)
            trend_clim_rows.append(
                {
                    "init": ini,
                    "regime": reg,
                    "lead": lead_code,
                    "valid_start": vs_str,
                    "valid_end": ve_str,
                    "crps_all": float(tc_crps @ w_all),
                    "ref_crps_all": float(ref_crps_b @ w_all),
                    "bias_all": float((tclim_24.mean - obs_fc) @ w_all),
                }
            )

            if need_g2:
                _, c_vals_107 = ds.obs_store.clim_samples_era5_g2(var, vs_fc, scale, (1991, 2020))
                clim_mean_107 = c_vals_107.mean(axis=0)
                clim_max_403 = c_vals_403.max(axis=0)
            else:
                clim_mean_107 = None
                clim_max_403 = None

            mm_info = (matching_params or {}).get((ini, li), {})
            spread_ratio = float(mm_info.get("spread_ratio", 1.0))
            group_n = int(mm_info.get("group_n", 3 if scale == "week" else 5))

            # Optional Exp C past causal FCST rows (same lead)
            past_fc_rows = None
            if exp_c_mode is not None:
                sub_fcp = fcst_periods[fcst_periods["lead_idx"] == li].reset_index(drop=True)
                c_mask = filter_exp_c_causal_fcst_rows(
                    sub_fcp, ini, delay_days=delay_days, exclude_year_2022=(max_hcst_year >= 2022)
                )
                past_fc_rows = sub_fcp.loc[c_mask]

            # ASOS ground truth for independent station check (§3.3)
            if collect_grid_diagnostics:
                asos_obs_66 = ds.obs_store.period_asos_stations(var, scale, vs_fc, ve_fc)
                _, asos_clim_66 = ds.obs_store.clim_samples_asos_stations(var, vs_fc, scale, (1991, 2020))
            else:
                asos_obs_66 = None
                asos_clim_66 = None

            for spec in specs:
                win_inits, act_k = select_causal_window_inits(
                    ds.all_inits,
                    ini,
                    spec.window_k,
                    regime_map=ds.regime_map,
                    allow_cross_20260511=allow_cross_20260511,
                    symmetric=False,
                )
                cube_hc = hc_g1 if spec.path == "G1" else hc_g2
                cube_fc = fc_g1 if spec.path == "G1" else fc_g2
                h_tr, o_tr, y_tr, _ = _assemble_hcst_training(
                    ds, cube_hc, var, scale, li, win_inits, path=spec.path, max_year=max_hcst_year
                )

                case_weights = None
                ewma_shift = np.zeros(h_tr.shape[2], dtype=np.float64)
                clim_shift_update = np.zeros(h_tr.shape[2], dtype=np.float64)

                # Exp C operational cumulative learning (§4.4)
                if exp_c_mode == "cumulative_equal" and past_fc_rows is not None and len(past_fc_rows) > 0 and spec.path == "G1":
                    # Add past FCST cases targeting the same calendar month (or ±1 month) with year-equal weights!
                    same_m = past_fc_rows[
                        past_fc_rows["valid_start"].astype(str).str.slice(4, 6).astype(int) == vs_fc.month
                    ]
                    if len(same_m) > 0:
                        # Group past FCSTs by year, average ens mean -> replicate to M_h so HCST+FCST blend cleanly
                        add_h, add_o, add_y = [], [], []
                        M_h = h_tr.shape[1]
                        for _, grp in same_m.groupby(same_m["valid_start"].astype(str).str.slice(0, 4)):
                            g_hm, g_ob = [], []
                            for pr in grp.itertuples(index=False):
                                fa, _ = ds.fcst_slice(fc_g1, str(pr.init), li)
                                pvs, pve = parse_ymd(str(pr.valid_start)), parse_ymd(str(pr.valid_end))
                                g_hm.append(fa.mean(axis=0))
                                g_ob.append(ds.obs_store.period_era5_land(var, pvs, pve))
                            # Subsample/tile ensemble mean + residual std into M_h pseudo-members
                            add_h.append(np.broadcast_to(np.mean(g_hm, axis=0)[None, :], (M_h, 403)).copy())
                            add_o.append(np.mean(g_ob, axis=0))
                            add_y.append(float(grp["valid_start"].astype(str).str.slice(0, 4).iloc[0]))
                        if add_h:
                            h_tr = np.concatenate([h_tr, np.stack(add_h, axis=0)], axis=0)
                            o_tr = np.concatenate([o_tr, np.stack(add_o, axis=0)], axis=0)
                            y_tr = np.concatenate([y_tr, np.array(add_y, dtype=np.float64)], axis=0)
                            # Equal weight per unique year (1/M_y)
                            yr_counts = pd.Series(y_tr).value_counts().to_dict()
                            case_weights = np.array([1.0 / yr_counts[y] for y in y_tr], dtype=np.float64)
                elif exp_c_mode == "ewma_bias" and past_fc_rows is not None and len(past_fc_rows) > 0 and spec.path == "G1":
                    # Exponentially weighted moving bias updating on recent verified same-lead FCSTs (t15m additive)
                    alpha = float(ds.cfg["experiments"]["exp_c"]["ewma_alpha"])
                    recent = past_fc_rows.sort_values("valid_end").tail(12)
                    errs = []
                    for pr in recent.itertuples(index=False):
                        fa, _ = ds.fcst_slice(fc_g1, str(pr.init), li)
                        pvs, pve = parse_ymd(str(pr.valid_start)), parse_ymd(str(pr.valid_end))
                        ob_p = ds.obs_store.period_era5_land(var, pvs, pve)
                        # Compare raw error relative to HCST mean bias
                        errs.append(ob_p - fa.mean(axis=0))
                    if errs and var == "t15m":
                        e_arr = np.stack(errs, axis=0)
                        ws = np.array([(1.0 - alpha) ** (len(errs) - 1 - k) for k in range(len(errs))])
                        ws /= ws.sum()
                        # Residual bias beyond static HCST mean bias
                        static_shift = o_tr.mean(axis=0) - h_tr.mean(axis=(0, 1))
                        ewma_shift = np.tensordot(ws, e_arr, axes=([0], [0])) - static_shift
                        ewma_shift *= 0.5  # damped update for stability
                elif exp_c_mode == "recent_clim_update" and var == "t15m" and spec.path == "G1":
                    # §4.6 Option 3 (Exp C only): recent N-year causal obs clim shift relative to 1993-2016 obs
                    init_d = parse_ymd(ini)
                    cutoff_d = init_d - dt.timedelta(days=delay_days + 1)
                    max_yr_avail = cutoff_d.year
                    n_rec = int(ds.cfg["experiments"]["exp_c"]["recent_clim_years"])
                    rec_yrs, rec_vals, rec_ivs = ds.obs_store.clim_samples_era5_land(
                        var, vs_fc, scale, (max(1991, max_yr_avail - n_rec), max_yr_avail)
                    )
                    valid_rec = [i for i, (_, e) in enumerate(rec_ivs) if e <= cutoff_d]
                    if len(valid_rec) >= 5:
                        rec_mean = rec_vals[valid_rec].mean(axis=0)
                        clim_shift_update = rec_mean - o_tr.mean(axis=0)

                px, py = None, None
                if spec.coeff_window != "none":
                    p_inits = select_coeff_window_inits(
                        ds.all_inits,
                        ini,
                        regime_map=ds.regime_map,
                        mode=spec.coeff_window,
                        valid_start_by_init=valid_start_by_init_lead[li],
                        allow_cross_20260511=allow_cross_20260511,
                    )
                    pcache = pool_cache_g1 if spec.path == "G1" else pool_cache_g2
                    assert pcache is not None
                    # Match 24y prior history when comparing 24y vs 30y fixed (GPT v4.6 §2 item 2)
                    px, py = pcache.build_pooled_standardized(p_inits, li, max_year=2016 if allow_cross_20260511 else max_hcst_year)

                rg = (ds.region_sn_403 if spec.spatial_pooling == "regional_sn" else ds.region_all_403) if spec.path == "G1" else ds.region_all_107
                bundle = FitBundle(
                    var=var, scale=scale, lead=lead_code, hcst=h_tr, obs=o_tr, years=y_tr,
                    region_groups=rg, pooled_corr_hcst_mean=px, pooled_corr_obs=py, case_weights=case_weights,
                )

                fc_arr, mem_ids = ds.fcst_slice(cube_fc, ini, li)
                # Causal FCST pool for M6 QDM when k > 0
                causal_fc_pool = None
                if spec.method_code == "M6" and len(win_inits) > 1:
                    causal_fc_pool = np.concatenate([ds.fcst_slice(cube_fc, wi, li)[0] for wi in win_inits], axis=0)

                eff_mm = _resolve_member_matching(spec, var)
                mkw = {
                    "trend": spec.trend if spec.trend != "recent_clim_update" else "none",
                    "spatial_pooling": spec.spatial_pooling,
                    "use_pooled_coeff": spec.coeff_window != "none",
                    "causal_fcst_pool": causal_fc_pool,
                    **(spec.extra_kwargs or {}),
                }

                if spec.path == "G1":
                    pred = run_method(
                        spec.method_code,
                        bundle,
                        fc_arr,
                        mem_ids,
                        float(vs_fc.year),
                        member_matching=eff_mm,
                        spread_ratio=spread_ratio,
                        group_n=group_n,
                        dequantize=spec.dequantize,
                        prcp_step_mm=step_mm,
                        init_date=ini,
                        method_kwargs=mkw,
                    )
                else:
                    pred = run_g2_bcsd_path(
                        spec.method_code,
                        bundle,
                        fc_arr,
                        mem_ids,
                        float(vs_fc.year),
                        clim_mean_107=clim_mean_107,
                        clim_mean_403=clim_403.mean,
                        clim_max_403=clim_max_403,
                        W_g1_active107=ds.W_g1_active107,
                        member_matching=eff_mm,
                        spread_ratio=spread_ratio,
                        group_n=group_n,
                        dequantize=spec.dequantize,
                        prcp_step_mm=step_mm,
                        init_date=ini,
                        method_kwargs=mkw,
                    )

                if exp_c_mode == "ewma_bias":
                    pred.members = pred.members + ewma_shift[None, :]
                elif exp_c_mode == "recent_clim_update":
                    pred.members = pred.members + clim_shift_update[None, :]

                sc = _score_prediction_exp_b(pred, obs_fc, clim_403, dt_clim_403, var=var)

                # Area-mean derived score & spread warning (§5.4, §8.3)
                mem_am = pred.members @ w_all
                obs_am = float(obs_fc @ w_all)
                am_crps = float(crps_ensemble(mem_am, np.array(obs_am), fair=False, axis=0))
                am_ref_crps = float(crps_ensemble(clim_am.samples, np.array(obs_am), fair=False, axis=0))
                am_spread_ratio = float(np.std(mem_am, ddof=1) / max(float(clim_am.std), 1e-9))

                rec = {
                    "init": ini,
                    "regime": reg,
                    "lead": lead_code,
                    "valid_start": vs_str,
                    "valid_end": ve_str,
                    "n_members": int(fc_arr.shape[0]),
                    "actual_k": act_k,
                    "n_fallback": int((pred.fallback_flag > 0).sum()),
                    "crps_all": float(sc["crps"] @ w_all),
                    "crps_south": float(sc["crps"] @ w_s),
                    "crps_north": float(sc["crps"] @ w_n),
                    "crps_jeju": float(sc["crps"] @ w_jeju),
                    "crps_edge": float(sc["crps"] @ w_edge),
                    "ref_crps_all": float(sc["ref_crps"] @ w_all),
                    "ref_crps_south": float(sc["ref_crps"] @ w_s),
                    "ref_crps_north": float(sc["ref_crps"] @ w_n),
                    "ref_crps_dt_all": float(sc["ref_crps_dt"] @ w_all),
                    "rps_all": float(sc["rps"] @ w_all),
                    "rps_south": float(sc["rps"] @ w_s),
                    "rps_north": float(sc["rps"] @ w_n),
                    "ref_rps_all": float(sc["ref_rps"] @ w_all),
                    "pred_rps_dt_all": float(sc["pred_rps_dt"] @ w_all),
                    "ref_rps_dt_all": float(sc["ref_rps_dt"] @ w_all),
                    "bs_bn_all": float(sc["bs_bn"] @ w_all),
                    "bs_an_all": float(sc["bs_an"] @ w_all),
                    "ref_bs_bn_all": float(sc["ref_bs_bn"] @ w_all),
                    "ref_bs_an_all": float(sc["ref_bs_an"] @ w_all),
                    "bias_all": float(sc["bias"] @ w_all),
                    "mae_all": float(sc["mae"] @ w_all),
                    "mse_all": float(sc["sq_err"] @ w_all),
                    "ref_mse_all": float(sc["ref_sq_err"] @ w_all),
                    "area_mean_crps": am_crps,
                    "area_mean_ref_crps": am_ref_crps,
                    "area_mean_ens_mean": float(mem_am.mean()),
                    "area_mean_obs": obs_am,
                    "area_mean_clim_mean": float(clim_am.mean),
                    "area_mean_spread_clim_ratio": am_spread_ratio,
                    "spread_warning_gt_1_2": bool(am_spread_ratio > 1.2),
                }
                if var == "prcp":
                    rec["pinball_p90_all"] = float(sc["pinball_p90"] @ w_all)
                    rec["sqrt_mae_all"] = float(sc["sqrt_mae"] @ w_all)
                    rec["dry_bias_1mm_all"] = float(sc["dry_bias_1mm"] @ w_all)
                records[spec.name].append(rec)

                # Grid map accumulators on core leads
                if collect_grid_diagnostics and lead_code in core_leads:
                    ga = grid_acc[spec.name]
                    ga["crps"].append(sc["crps"])
                    ga["ref_crps"].append(sc["ref_crps"])
                    ga["rps"].append(sc["rps"])
                    ga["ref_rps"].append(sc["ref_rps"])
                    ga["bias"].append(sc["bias"])
                    ga["mae"].append(sc["mae"])

                    # Independent ASOS station check (66 stations: 62 inland + 4 Jeju, noting 4 coastal outside mask)
                    if asos_obs_66 is not None and asos_clim_66 is not None:
                        pred_at_stn = pred.members[:, stn_land_idx]  # (M, 66)
                        valid_s = np.isfinite(asos_obs_66) & np.all(np.isfinite(asos_clim_66), axis=0)
                        if valid_s.any():
                            c_stn = crps_ensemble(pred_at_stn[:, valid_s], asos_obs_66[valid_s], fair=False, axis=0)
                            rc_stn = crps_ensemble(asos_clim_66[:, valid_s], asos_obs_66[valid_s], fair=False, axis=0)
                            b_stn = pred_at_stn[:, valid_s].mean(axis=0) - asos_obs_66[valid_s]
                            inland_v = stn_is_kma62[valid_s]
                            jeju_v = ~inland_v
                            asos_check_rows.append(
                                {
                                    "method": spec.name,
                                    "init": ini,
                                    "lead": lead_code,
                                    "valid_start": vs_str,
                                    "valid_end": ve_str,
                                    "crps_asos66": float(c_stn.mean()),
                                    "ref_crps_asos66": float(rc_stn.mean()),
                                    "crps_inland62": float(c_stn[inland_v].mean()) if inland_v.any() else np.nan,
                                    "ref_crps_inland62": float(rc_stn[inland_v].mean()) if inland_v.any() else np.nan,
                                    "crps_jeju4": float(c_stn[jeju_v].mean()) if jeju_v.any() else np.nan,
                                    "ref_crps_jeju4": float(rc_stn[jeju_v].mean()) if jeju_v.any() else np.nan,
                                    "bias_asos66": float(b_stn.mean()),
                                    "mae_asos66": float(np.abs(b_stn).mean()),
                                }
                            )

                # Spatial consistency vs shuffled-grid control (§5.4)
                if collect_spatial_control and lead_code in core_leads:
                    shuf = pred.members.copy()
                    M_s = shuf.shape[0]
                    for g in range(403):
                        shuf[:, g] = shuf[rng_shuf.permutation(M_s), g]
                    shuf_am = shuf @ w_all
                    shuf_am_crps = float(crps_ensemble(shuf_am, np.array(obs_am), fair=False, axis=0))
                    # Spatial pattern correlation of ensemble mean anomaly with obs anomaly
                    f_anom = pred.members.mean(axis=0) - clim_403.mean
                    o_anom = obs_fc - clim_403.mean
                    pcorr = float(np.corrcoef(f_anom, o_anom)[0, 1]) if (np.std(f_anom) > 1e-10 and np.std(o_anom) > 1e-10) else np.nan
                    # Neighbor difference std (adjacent grid index proxy along rows)
                    intact_grad = float(np.std(np.diff(pred.members, axis=1)))
                    shuf_grad = float(np.std(np.diff(shuf, axis=1)))
                    spatial_ctrl_rows.append(
                        {
                            "method": spec.name,
                            "init": ini,
                            "lead": lead_code,
                            "intact_am_crps": am_crps,
                            "shuffled_am_crps": shuf_am_crps,
                            "intact_am_std": float(np.std(mem_am, ddof=1)),
                            "shuffled_am_std": float(np.std(shuf_am, ddof=1)),
                            "intact_am_err_sq": float((mem_am.mean() - obs_am) ** 2),
                            "intact_neighbor_diff_std": intact_grad,
                            "shuffled_neighbor_diff_std": shuf_grad,
                            "pattern_corr": pcorr,
                        }
                    )

                # Probability calibration / exploratory prob-head records (area-mean, core leads)
                if collect_prob_comparison and lead_code in core_leads:
                    am_probs = tercile_probabilities(mem_am, np.array(clim_am.p33), np.array(clim_am.p66))
                    am_cat = int(tercile_categories(np.array(obs_am), np.array(clim_am.p33), np.array(clim_am.p66)))
                    # Parametric Gaussian probability fit on corrected area-mean members
                    g_probs = gaussian_tercile_probs(
                        np.array(mem_am.mean()), np.array(max(float(mem_am.std(ddof=1)), 1e-6)),
                        np.array(clim_am.p33), np.array(clim_am.p66)
                    )
                    pit_v = float(pit_randomized(mem_am[:, None], np.array([obs_am]), seed=int(ini) + li)[0])
                    prob_records[spec.name].append(
                        {
                            "init": ini,
                            "lead": lead_code,
                            "ens_mean_anom": float(mem_am.mean() - clim_am.mean),
                            "ens_std": float(mem_am.std(ddof=1)),
                            "obs_cat": am_cat,
                            "prob_bn_emp": float(am_probs[0]),
                            "prob_nn_emp": float(am_probs[1]),
                            "prob_an_emp": float(am_probs[2]),
                            "prob_bn_gauss": float(g_probs[0]),
                            "prob_nn_gauss": float(g_probs[1]),
                            "prob_an_gauss": float(g_probs[2]),
                            "ref_bn": float(clim_am.ref_probs[0]),
                            "ref_nn": float(clim_am.ref_probs[1]),
                            "ref_an": float(clim_am.ref_probs[2]),
                            "pit": pit_v,
                        }
                    )

    result: dict[str, Any] = {
        "scores": {name: pd.DataFrame(rows) for name, rows in records.items()},
        "trend_clim": pd.DataFrame(trend_clim_rows),
    }

    if collect_grid_diagnostics:
        gstats = {}
        for name, ga in grid_acc.items():
            if not ga["crps"]:
                continue
            crps_m = np.mean(ga["crps"], axis=0)
            rcrps_m = np.mean(ga["ref_crps"], axis=0)
            rps_m = np.mean(ga["rps"], axis=0)
            rrps_m = np.mean(ga["ref_rps"], axis=0)
            gstats[name] = {
                "bias": np.mean(ga["bias"], axis=0),
                "mae": np.mean(ga["mae"], axis=0),
                "crps": crps_m,
                "crpss": 1.0 - crps_m / np.maximum(rcrps_m, 1e-12),
                "rps": rps_m,
                "rpss": 1.0 - rps_m / np.maximum(rrps_m, 1e-12),
            }
        result["grid_stats"] = gstats
        result["asos_check"] = pd.DataFrame(asos_check_rows)

    if collect_spatial_control:
        result["spatial_control"] = pd.DataFrame(spatial_ctrl_rows)

    if collect_prob_comparison:
        prob_summary = {}
        for name, rows in prob_records.items():
            if not rows:
                continue
            pdf = pd.DataFrame(rows)
            obs_cat = pdf["obs_cat"].to_numpy(dtype=np.int8)
            p_emp = pdf[["prob_bn_emp", "prob_nn_emp", "prob_an_emp"]].to_numpy()
            p_gau = pdf[["prob_bn_gauss", "prob_nn_gauss", "prob_an_gauss"]].to_numpy()
            p_ref = pdf[["ref_bn", "ref_nn", "ref_an"]].to_numpy()

            # Exploratory causal expanding/CV logistic regression on (ens_mean_anom, ens_std) (§6)
            X_log = pdf[["ens_mean_anom", "ens_std"]].to_numpy()
            n_r = len(pdf)
            p_log = np.full((n_r, 3), 1.0 / 3.0)
            # 5-fold blocked CV along time order
            folds = np.array_split(np.arange(n_r), 5)
            for fi in range(5):
                va = folds[fi]
                tr = np.concatenate([folds[j] for j in range(5) if j != fi])
                if len(np.unique(obs_cat[tr])) == 3:
                    clf = LogisticRegression(max_iter=200)
                    clf.fit(X_log[tr], obs_cat[tr])
                    p_log[va] = clf.predict_proba(X_log[va])

            ref_rps = float(rps_probs(p_ref, obs_cat).mean())
            prob_summary[name] = {
                "rpss_member_count": float(1.0 - rps_probs(p_emp, obs_cat).mean() / ref_rps),
                "rpss_parametric_gauss": float(1.0 - rps_probs(p_gau, obs_cat).mean() / ref_rps),
                "rpss_logistic_exploratory": float(1.0 - rps_probs(p_log, obs_cat).mean() / ref_rps),
                "roc_auc_bn": roc_auc_binary(p_emp[:, 0], obs_cat == 0),
                "roc_auc_an": roc_auc_binary(p_emp[:, 2], obs_cat == 2),
                "reliability_bn": reliability_resolution_decomposition(p_emp[:, 0], obs_cat == 0),
                "reliability_an": reliability_resolution_decomposition(p_emp[:, 2], obs_cat == 2),
                "pit_values": pdf["pit"].to_numpy().tolist(),
            }
        result["prob_comparison"] = prob_summary

    return result


def evaluate_track_r_pretask(ds: OCPDataStore) -> dict[str, Any]:
    """Track R: Score Pre_Task reference_output on common 230 inits & leads (W01-W08, M01-M03).

    Splits into 2022 (leaked) vs 2023-2026 (out-of-sample), and reports BOTH original Pre_Task
    tercile thresholds (corrected HCST P33/P66) and unified ASOS 1991-2020 thresholds (§3.2, §6).
    """
    pt_cache = ds.interim / "pretask_cache"
    cm = pd.read_parquet(pt_cache / "ref_corrected_members.parquet")
    pr_df = pd.read_parquet(pt_cache / "ref_probability.parquet")
    inits_230 = set(ds.all_inits)

    cm["INIT_DATE"] = cm["INIT_DATE"].astype(str)
    pr_df["INIT_DATE"] = pr_df["INIT_DATE"].astype(str)
    cm = cm[(cm["DATASET"] == "FCST") & (cm["INIT_DATE"].isin(inits_230))].copy()
    pr_df = pr_df[pr_df["INIT_DATE"].isin(inits_230)].copy()

    # Lookup (init, lead) -> (valid_start, valid_end) from periods.parquet
    fc_p = ds.periods[ds.periods["kind"] == "FCST"]
    p_lookup = {
        (str(r.init), str(r.lead)): (str(r.scale), str(r.valid_start), str(r.valid_end))
        for r in fc_p.itertuples(index=False)
    }
    prob_lookup = {
        (str(r.INIT_DATE), str(r.VARIABLE), str(r.LEAD)): (
            float(r.PROB_BN), float(r.PROB_NN), float(r.PROB_AN), float(r.P33), float(r.P66)
        )
        for r in pr_df.itertuples(index=False)
    }

    rows = []
    for (ini, var, lead), grp in cm.groupby(["INIT_DATE", "VARIABLE", "LEAD"]):
        if (ini, lead) not in p_lookup:
            continue
        scale, vs_str, ve_str = p_lookup[(ini, lead)]
        vs, ve = parse_ymd(vs_str), parse_ymd(ve_str)
        obs_val = ds.obs_store.period_asos_kma62(var, vs, ve)
        if not np.isfinite(obs_val):
            continue
        c_yrs, c_vals = ds.obs_store.clim_samples_asos_kma62(var, vs, scale, (1991, 2020))
        clim = compute_clim_stats(c_yrs, c_vals)
        mems = grp["VALUE"].to_numpy(dtype=np.float64)

        crps_v = float(crps_ensemble(mems, np.array(obs_val), fair=False, axis=0))
        ref_crps = float(crps_ensemble(clim.samples, np.array(obs_val), fair=False, axis=0))

        # Unified ASOS 1991-2020 terciles
        rps_uni = float(rps_ensemble(mems, np.array(obs_val), clim.p33, clim.p66, fair=False, axis=0))
        obs_cat_uni = tercile_categories(np.array(obs_val), clim.p33, clim.p66)
        ref_rps_uni = float(rps_probs(clim.ref_probs, obs_cat_uni))

        # Original Pre_Task terciles (from probability.csv)
        orig = prob_lookup.get((ini, var, lead))
        if orig is not None:
            p_bn, p_nn, p_an, o_p33, o_p66 = orig
            obs_cat_orig = tercile_categories(np.array(obs_val), np.array(o_p33), np.array(o_p66))
            rps_orig = float(rps_probs(np.array([p_bn, p_nn, p_an]), obs_cat_orig))
            # Reference clim scored against original thresholds for fair RPSS_orig
            ref_p_orig = tercile_probabilities(clim.samples, np.array(o_p33), np.array(o_p66))
            ref_rps_orig = float(rps_probs(ref_p_orig, obs_cat_orig))
        else:
            rps_orig = np.nan
            ref_rps_orig = np.nan

        rows.append(
            {
                "init": ini,
                "period_split": "2022_leaked" if ini < "20230101" else "2023_2026_oos",
                "var": var,
                "scale": scale,
                "lead": lead,
                "valid_start": vs_str,
                "valid_end": ve_str,
                "crps": crps_v,
                "ref_crps": ref_crps,
                "rps_unified": rps_uni,
                "ref_rps_unified": ref_rps_uni,
                "rps_orig_thresh": rps_orig,
                "ref_rps_orig_thresh": ref_rps_orig,
                "bias": float(mems.mean() - obs_val),
                "mae": float(abs(mems.mean() - obs_val)),
                "spread_clim_ratio": float(np.std(mems, ddof=1) / max(float(clim.std), 1e-9)),
            }
        )

    df = pd.DataFrame(rows)
    summary: dict[str, Any] = {}
    for var in ("t15m", "prcp"):
        for scale in ("week", "mon"):
            core = ds.cfg["data"]["core_leads"][scale]
            for split in ("2022_leaked", "2023_2026_oos", "all"):
                sub = df[(df["var"] == var) & (df["scale"] == scale)]
                if split != "all":
                    sub = sub[sub["period_split"] == split]
                a_crps = aggregate_losses_official(sub, "crps", "ref_crps", leads=core, has_source_year=False)
                a_rps_u = aggregate_losses_official(sub, "rps_unified", "ref_rps_unified", leads=core, has_source_year=False)
                a_rps_o = aggregate_losses_official(sub, "rps_orig_thresh", "ref_rps_orig_thresh", leads=core, has_source_year=False)
                summary[f"{var}_{scale}_{split}"] = {
                    "n_cases": a_crps.n_cases,
                    "crpss": round(a_crps.skill, 4),
                    "rpss_unified": round(a_rps_u.skill, 4),
                    "rpss_orig_thresh": round(a_rps_o.skill, 4),
                    "bias": round(float(sub[sub["lead"].isin(core)]["bias"].mean()), 4),
                    "mae": round(float(sub[sub["lead"].isin(core)]["mae"].mean()), 4),
                    "median_spread_clim_ratio": round(float(sub[sub["lead"].isin(core)]["spread_clim_ratio"].median()), 3),
                }
    return {"summary": summary, "details": df}


def evaluate_track_s_asos(
    ds: OCPDataStore,
    var: str,
    scale: str,
    specs: list[MethodSpec],
    *,
    matching_params: dict[tuple[str, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Track S: KMA 62-station area-mean (area-mean first, then bias-correct) & 66-station ASOS (§3.2-3.4)."""
    n_leads = 8 if scale == "week" else 3
    hc_kma = ds.get_kma62_area_cube(var, scale, "HCST")
    fc_kma = ds.get_kma62_area_cube(var, scale, "FCST")
    hc_stn = ds.get_asos66_station_cube(var, scale, "HCST")
    fc_stn = ds.get_asos66_station_cube(var, scale, "FCST")
    is_kma62 = ds.obs_store.asos_is_kma62

    valid_start_by_init_lead = {
        li: {ini: ds.get_valid_dates(scale, "FCST", ini, 0, li)[0] for ini in ds.all_inits} for li in range(n_leads)
    }

    # Precompute KMA62 area-mean standardized pool for 52w coeff if needed
    kma_case_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}

    def _get_kma_case(ini: str, li: int) -> tuple[np.ndarray, np.ndarray]:
        if (ini, li) not in kma_case_cache:
            hm_l, ob_l = [], []
            for yr in range(1993, 2017):
                arr, _ = ds.hcst_slice(hc_kma, ini, yr, li)
                vs, ve, _ = ds.get_valid_dates(scale, "HCST", ini, yr, li)
                ov = ds.obs_store.period_asos_kma62(var, vs, ve)
                if var == "prcp":
                    hm_l.append(np.sqrt(np.maximum(arr, 0.0)).mean(axis=0))
                    ob_l.append(np.array([np.sqrt(max(ov, 0.0))]))
                else:
                    hm_l.append(arr.mean(axis=0))
                    ob_l.append(np.array([ov]))
            kma_case_cache[(ini, li)] = (np.stack(hm_l, axis=0), np.stack(ob_l, axis=0))
        return kma_case_cache[(ini, li)]

    kma_rows: dict[str, list[dict[str, Any]]] = {s.name: [] for s in specs}
    stn_rows: dict[str, list[dict[str, Any]]] = {s.name: [] for s in specs}
    step_mm = 6.048 if scale == "week" else 25.92

    for ini in ds.all_inits:
        for li in range(n_leads):
            lead_code = ("W" if scale == "week" else "M") + f"{li + 1:02d}"
            vs_fc, ve_fc, _ = ds.get_valid_dates(scale, "FCST", ini, 0, li)
            vs_str = f"{vs_fc.year:04d}{vs_fc.month:02d}{vs_fc.day:02d}"
            ve_str = f"{ve_fc.year:04d}{ve_fc.month:02d}{ve_fc.day:02d}"

            obs_kma = ds.obs_store.period_asos_kma62(var, vs_fc, ve_fc)
            cy, cv_kma = ds.obs_store.clim_samples_asos_kma62(var, vs_fc, scale, (1991, 2020))
            clim_kma = compute_clim_stats(cy, cv_kma[:, None])

            obs_stn = ds.obs_store.period_asos_stations(var, scale, vs_fc, ve_fc)
            _, cv_stn = ds.obs_store.clim_samples_asos_stations(var, vs_fc, scale, (1991, 2020))

            mm_info = (matching_params or {}).get((ini, li), {})
            sr = float(mm_info.get("spread_ratio", 1.0))
            gn = int(mm_info.get("group_n", 3 if scale == "week" else 5))

            fc_k, mem_ids = ds.fcst_slice(fc_kma, ini, li)
            fc_s, _ = ds.fcst_slice(fc_stn, ini, li)

            for spec in specs:
                win_inits, _ = select_causal_window_inits(
                    ds.all_inits, ini, spec.window_k, regime_map=ds.regime_map, allow_cross_20260511=True
                )
                # 1. KMA62 area-mean (area-mean first, then correct)
                h_l, o_l, y_l = [], [], []
                for wi in win_inits:
                    for yr in range(1993, 2017):
                        arr, _ = ds.hcst_slice(hc_kma, wi, yr, li)
                        vs, ve, _ = ds.get_valid_dates(scale, "HCST", wi, yr, li)
                        ov = ds.obs_store.period_asos_kma62(var, vs, ve)
                        if np.isfinite(ov):
                            h_l.append(arr)
                            o_l.append(np.array([ov]))
                            y_l.append(float(vs.year))
                px, py = None, None
                if spec.coeff_window != "none":
                    p_inits = select_coeff_window_inits(
                        ds.all_inits, ini, regime_map=ds.regime_map, mode=spec.coeff_window,
                        valid_start_by_init=valid_start_by_init_lead[li], allow_cross_20260511=True,
                    )
                    xs, ys = [], []
                    for pi in p_inits:
                        hk, ok = _get_kma_case(pi, li)
                        xs.append((hk - hk.mean(0, keepdims=True)) / np.maximum(hk.std(0, ddof=1, keepdims=True), 1e-6))
                        ys.append((ok - ok.mean(0, keepdims=True)) / np.maximum(ok.std(0, ddof=1, keepdims=True), 1e-6))
                    px, py = np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

                b_k = FitBundle(
                    var=var, scale=scale, lead=lead_code,
                    hcst=np.stack(h_l, axis=0), obs=np.stack(o_l, axis=0), years=np.array(y_l),
                    region_groups=np.zeros(1, dtype=np.int32), pooled_corr_hcst_mean=px, pooled_corr_obs=py,
                )
                eff_mm = _resolve_member_matching(spec, var)
                pred_k = run_method(
                    spec.method_code, b_k, fc_k, mem_ids, float(vs_fc.year),
                    member_matching=eff_mm, spread_ratio=sr, group_n=gn, dequantize=spec.dequantize,
                    prcp_step_mm=step_mm, init_date=ini,
                    method_kwargs={"trend": spec.trend, "spatial_pooling": "gridwise", "use_pooled_coeff": spec.coeff_window != "none", **(spec.extra_kwargs or {})},
                )
                c_k = float(crps_ensemble(pred_k.members[:, 0], np.array(obs_kma), fair=False, axis=0))
                rc_k = float(crps_ensemble(clim_kma.samples[:, 0], np.array(obs_kma), fair=False, axis=0))
                r_k = float(rps_ensemble(pred_k.members[:, 0], np.array(obs_kma), clim_kma.p33[0], clim_kma.p66[0], fair=False, axis=0))
                rr_k = float(rps_probs(clim_kma.ref_probs[0], tercile_categories(np.array(obs_kma), clim_kma.p33[0], clim_kma.p66[0])))
                kma_rows[spec.name].append(
                    {
                        "init": ini, "lead": lead_code, "valid_start": vs_str, "valid_end": ve_str,
                        "crps": c_k, "ref_crps": rc_k, "rps": r_k, "ref_rps": rr_k,
                        "bias": float(pred_k.members[:, 0].mean() - obs_kma),
                        "mae": float(abs(pred_k.members[:, 0].mean() - obs_kma)),
                    }
                )

                # 2. 66 individual ASOS stations (inland 62 / Jeju 4) on core leads
                if lead_code in ds.cfg["data"]["core_leads"][scale]:
                    hs_l, os_l, ys_l = [], [], []
                    for wi in win_inits:
                        for yr in range(1993, 2017):
                            arr, _ = ds.hcst_slice(hc_stn, wi, yr, li)
                            vs, ve, _ = ds.get_valid_dates(scale, "HCST", wi, yr, li)
                            ov = ds.obs_store.period_asos_stations(var, scale, vs, ve)
                            hs_l.append(arr)
                            os_l.append(ov)
                            ys_l.append(float(vs.year))
                    hs_arr = np.stack(hs_l, axis=0)
                    os_arr = np.stack(os_l, axis=0)
                    # Valid stations with finite obs, clim, and training obs
                    valid_st = np.isfinite(obs_stn) & np.all(np.isfinite(cv_stn), axis=0) & np.all(np.isfinite(os_arr), axis=0)
                    if valid_st.any():
                        b_s = FitBundle(
                            var=var, scale=scale, lead=lead_code,
                            hcst=hs_arr[:, :, valid_st], obs=os_arr[:, valid_st], years=np.array(ys_l),
                            region_groups=np.zeros(int(valid_st.sum()), dtype=np.int32),
                        )
                        pred_s = run_method(
                            spec.method_code, b_s, fc_s[:, valid_st], mem_ids, float(vs_fc.year),
                            member_matching=eff_mm, spread_ratio=sr, group_n=gn, dequantize=spec.dequantize,
                            prcp_step_mm=step_mm, init_date=ini,
                            method_kwargs={"trend": spec.trend, "spatial_pooling": spec.spatial_pooling, "use_pooled_coeff": False, **(spec.extra_kwargs or {})},
                        )
                        cs = crps_ensemble(pred_s.members, obs_stn[valid_st], fair=False, axis=0)
                        rcs = crps_ensemble(cv_stn[:, valid_st], obs_stn[valid_st], fair=False, axis=0)
                        inl = is_kma62[valid_st]
                        jej = ~inl
                        stn_rows[spec.name].append(
                            {
                                "init": ini, "lead": lead_code, "valid_start": vs_str, "valid_end": ve_str,
                                "crps_inland62": float(cs[inl].mean()) if inl.any() else np.nan,
                                "ref_crps_inland62": float(rcs[inl].mean()) if inl.any() else np.nan,
                                "crps_jeju4": float(cs[jej].mean()) if jej.any() else np.nan,
                                "ref_crps_jeju4": float(rcs[jej].mean()) if jej.any() else np.nan,
                            }
                        )

    return {
        "kma62": {k: pd.DataFrame(v) for k, v in kma_rows.items()},
        "stations66": {k: pd.DataFrame(v) for k, v in stn_rows.items()},
    }
