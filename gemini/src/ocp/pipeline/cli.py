"""Operational CLI `ocp-correct` strictly implementing §8.3 and §12 contracts."""
from __future__ import annotations

import datetime as dt
import json
import warnings
from pathlib import Path
from typing import Any

import click
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy import sparse

from ocp.clim.calendar import (
    clim_calendar_intervals,
    compute_clim_stats,
    parse_ymd,
    tercile_probabilities,
)
from ocp.config import GEMINI_ROOT, load_yaml, sha256_dict, sha256_file
from ocp.grid.geometry import (
    GridGeometry,
    build_bilinear_weights,
    build_nearest_weights,
    load_era5_geometry,
)
from ocp.io.obs import DailyObsStore, load_daily_obs_store
from ocp.io.output import compute_area_mean_summary_csv, write_grid_forecast_netcdf, write_run_manifest
from ocp.methods.base import FitBundle
from ocp.methods.matching import estimate_causal_prcp_group_n, estimate_causal_t15m_spread_ratio
from ocp.methods.registry import run_method
from ocp.split.splitters import build_exp_b_allowed_date_lists


def _read_native_nc_and_json(
    nc_path: Path,
    var: str,
    scale: str,
    prcp_noise_thresh: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], np.ndarray, np.ndarray, str]:
    """Read and validate one native GloSea6 NC + paired JSON file (§8.3 error handling)."""
    json_path = nc_path.with_suffix(".json")
    if not json_path.exists():
        raise FileNotFoundError(f"Paired JSON missing for {nc_path}")

    with json_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    with nc.Dataset(nc_path, "r") as ds:
        ds.set_auto_mask(False)
        lat0 = np.asarray(ds["lat_0"][:], dtype=np.float64)
        lon0 = np.asarray(ds["lon_0"][:], dtype=np.float64)
        ids = np.array([int(s.tobytes().split()[-1]) for s in ds["ensemble0_info"][:]], dtype=np.int32)
        vname = next(iter(ds.variables))
        raw = np.asarray(ds[vname][:], dtype=np.float64)

    n_meta = int(meta["member_count"])
    if len(ids) != n_meta:
        raise ValueError(f"Metadata mismatch in {nc_path}: JSON member_count={n_meta} vs NC={len(ids)}")
    if len(set(ids.tolist())) != len(ids):
        raise ValueError(f"Duplicate member numbers detected in {nc_path}")
    if not np.isfinite(raw).all() or np.max(np.abs(raw)) >= 1e10:
        raise ValueError(f"Non-finite or fill values on valid grid in {nc_path}")

    lps = meta["logical_periods"]
    if raw.shape[1] != len(lps):
        raise ValueError(f"Lead count mismatch in {nc_path}: NC={raw.shape[1]} vs JSON={len(lps)}")

    # Unit conversion (§8.1)
    if var == "t15m":
        conv = raw - 273.15
    else:
        if raw.min() < 0.0:
            raise ValueError(f"Negative precipitation in {nc_path}")
        cleaned = np.where(raw < prcp_noise_thresh, 0.0, raw)
        days = np.array([(parse_ymd(lp["valid_end"]) - parse_ymd(lp["valid_start"])).days + 1 for lp in lps], dtype=np.float64)
        conv = cleaned * (86400.0 * days[None, :, None, None])

    order = np.argsort(ids)
    return conv[order], ids[order], lps, lat0, lon0, sha256_file(nc_path)


def _discover_init_files(archive_dir: Path, var: str, init: str, kind: str, scale: str) -> list[Path]:
    d = archive_dir / var / "NATIVE" / init / kind / scale
    if not d.exists():
        return []
    return sorted(d.glob("*.nc"))


def _available_inits_up_to(archive_dir: Path, var: str, current_init: str) -> list[str]:
    base = archive_dir / var / "NATIVE"
    if not base.exists():
        return []
    return sorted(p.name for p in base.iterdir() if p.is_dir() and len(p.name) == 8 and p.name.isdigit() and p.name <= current_init)


def _load_init_hcst_fcst(
    archive_dir: Path,
    var: str,
    init: str,
    scale: str,
    W_proj: sparse.csr_matrix | None,
    geom: GridGeometry,
    max_hcst_year: int | None = None,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]], tuple[np.ndarray, np.ndarray, list[dict[str, Any]]], sparse.csr_matrix, list[dict[str, str]]]:
    """Load all HCST years and FCST for one (var, init, scale), projecting native 26x14 -> 403 land grids."""
    fc_files = _discover_init_files(archive_dir, var, init, "FCST", scale)
    hc_files = _discover_init_files(archive_dir, var, init, "HCST", scale)
    if len(fc_files) != 1 or not hc_files:
        raise FileNotFoundError(f"Incomplete archive for {var}/{init}/{scale}: fc={len(fc_files)}, hc={len(hc_files)}")

    file_hashes: list[dict[str, str]] = []
    fc_raw, fc_ids, fc_lps, lat0, lon0, fc_sha = _read_native_nc_and_json(fc_files[0], var, scale)
    file_hashes.append({"path": str(fc_files[0]), "sha256": fc_sha})

    if W_proj is None:
        W_proj = build_bilinear_weights(lat0, lon0, geom.land_lat, geom.land_lon)
    W_T = W_proj.T.toarray()

    def _proj(arr: np.ndarray) -> np.ndarray:
        M, L, ny, nx = arr.shape
        out = (arr.reshape(M * L, ny * nx) @ W_T).reshape(M, L, W_proj.shape[0])
        if var == "prcp":
            np.maximum(out, 0.0, out=out)
        return out

    fc_proj = _proj(fc_raw)
    hc_dict: dict[int, tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]] = {}
    for hf in hc_files:
        yr = int(hf.name.split("_")[-2][:4])
        if max_hcst_year is not None and yr > max_hcst_year:
            continue
        hr, hids, hlps, hlat, hlon, hsha = _read_native_nc_and_json(hf, var, scale)
        assert np.allclose(hlat, lat0, atol=1e-5) and np.allclose(hlon, lon0, atol=1e-5)
        hc_dict[yr] = (_proj(hr), hids, hlps)
        file_hashes.append({"path": str(hf), "sha256": hsha})

    return hc_dict, (fc_proj, fc_ids, fc_lps), W_proj, file_hashes


def run_operational_correction(
    *,
    init_date: str,
    archive_dir: str | Path,
    obs_nc: str | Path,
    config_path: str | Path,
    out_dir: str | Path,
    state_path: str | Path | None = None,
    write_state_path: str | Path | None = None,
    target: str | None = None,
    tercile_ref: str = "obs_clim",
    kma62_coords_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Execute full operational correction for one issue date `init_date` (§8.3)."""
    arch = Path(archive_dir)
    obs_p = Path(obs_nc)
    cfg_p = Path(config_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    op_cfg = load_yaml(cfg_p)
    geom = load_era5_geometry(obs_p)
    obs_store = load_daily_obs_store(obs_p, geom)

    state_data: dict[str, Any] = {}
    if state_path is not None and Path(state_path).exists():
        with Path(state_path).open("r", encoding="utf-8") as f:
            state_data = json.load(f)

    manifest_files: list[dict[str, str]] = []
    manifest_warnings: list[str] = []
    output_records: dict[str, Any] = {}
    new_state: dict[str, Any] = {"init_date": init_date, "targets": {}}

    W_g1: sparse.csr_matrix | None = None
    region_all = np.zeros(403, dtype=np.int32)
    region_sn = np.where(geom.is_south, 0, 1).astype(np.int32)

    kma62_outputs: list[dict[str, Any]] = []

    for var in ("t15m", "prcp"):
        for scale in ("week", "mon"):
            tag = f"{var}_{scale}"
            tcfg = op_cfg["targets"][tag]
            spec = tcfg["spec"]
            lead_overrides = tcfg.get("lead_group_overrides", {})
            use_30y = bool(tcfg.get("use_30y_when_available", True))
            max_yr_cfg = 2022 if use_30y else 2016

            # Discover strictly causal archive inits <= init_date
            avail_inits = _available_inits_up_to(arch, var, init_date)
            if init_date not in avail_inits:
                raise FileNotFoundError(f"Requested init {init_date} not found in archive {arch}/{var}/NATIVE/")

            # Load current init
            hc_cur, (fc_cur, fc_ids, fc_lps), W_g1, f_hashes = _load_init_hcst_fcst(
                arch, var, init_date, scale, W_g1, geom, max_hcst_year=max_yr_cfg
            )
            manifest_files.extend(f_hashes)

            # Check unusual member counts (warn & proceed if JSON==NC, §8.3)
            usual_m = {56, 70} if scale == "week" else {84}
            if len(fc_ids) not in usual_m:
                msg = f"[{tag} {init_date}] Non-standard FCST member count={len(fc_ids)} (matches JSON; proceeding)."
                manifest_warnings.append(msg)

            cur_hc_years = sorted(hc_cur.keys())
            cur_hc_m = len(hc_cur[cur_hc_years[0]][1])
            hc_regime_tag = f"{len(cur_hc_years)}y_{cur_hc_m}m"

            # Gather causal prior inits matching HCST member count (up to 52 weeks for coeff/matching, k for window)
            req_k = int(spec.get("window_k", 0))
            coeff_mode = spec.get("coeff_window", "none")
            mm_mode = spec.get("member_matching", "default")
            if spec["method_code"] in ("M0", "M1"):
                mm_mode = "none"
            elif mm_mode == "default":
                if spec["method_code"] in ("M7", "M8", "M9", "M10"):
                    mm_mode = "none"
                else:
                    mm_mode = "hcst_spread_restore" if var == "t15m" else "fcst_group_average"

            need_history = (req_k > 0) or (coeff_mode != "none") or (mm_mode != "none")
            prior_inits_loaded: dict[str, tuple[dict, tuple]] = {}
            prior_candidates = [ini for ini in avail_inits if ini < init_date][-51:]
            if need_history and prior_candidates:
                for p_ini in reversed(prior_candidates):
                    try:
                        phc, pfc, W_g1, phash = _load_init_hcst_fcst(
                            arch, var, p_ini, scale, W_g1, geom, max_hcst_year=2016
                        )
                        p_yrs = sorted(phc.keys())
                        p_m = len(phc[p_yrs[0]][1])
                        # Must match HCST member count (same regime)
                        if p_m != cur_hc_m:
                            break
                        prior_inits_loaded[p_ini] = (phc, pfc)
                        manifest_files.extend(phash)
                    except Exception:
                        break

            prior_sorted = sorted(prior_inits_loaded.keys())
            actual_k = min(req_k, len(prior_sorted))
            if req_k > 0 and actual_k < req_k:
                manifest_warnings.append(f"[{tag} {init_date}] Requested window k={req_k}, reduced to actual_k={actual_k}.")
            if coeff_mode != "none" and len(prior_sorted) < 51 and tag not in state_data.get("targets", {}):
                manifest_warnings.append(
                    f"[{tag} {init_date}] Causal coeff history has {len(prior_sorted) + 1} issues (<52w); using available history."
                )

            n_leads = len(fc_lps)
            leads = [("W" if scale == "week" else "M") + f"{lp['original_lead']:02d}" for lp in fc_lps]
            orig_leads = np.array([int(lp["original_lead"]) for lp in fc_lps], dtype=np.int32)
            out_leads = np.array([-1 if lp.get("outlook_lead") is None else int(lp["outlook_lead"]) for lp in fc_lps], dtype=np.int32)
            v_starts = [str(lp["valid_start"]) for lp in fc_lps]
            v_ends = [str(lp["valid_end"]) for lp in fc_lps]

            cm_list, fb_list, cmean_l, cstd_l, cp33_l, cp66_l, csamp_l = [], [], [], [], [], [], []
            fit_allowed_all: set[dt.date] = set()
            clim_allowed_all: set[dt.date] = set()
            matching_attrs: dict[str, Any] = {}
            step_mm = 6.048 if scale == "week" else 25.92

            for li, ld in enumerate(leads):
                vs_fc = parse_ymd(v_starts[li])
                # Determine if this lead group has an M1 override from Stage 2 (§7)
                m_code = spec["method_code"]
                if scale == "week":
                    if ld in ("W01", "W02") and "W01-W02" in lead_overrides:
                        m_code = lead_overrides["W01-W02"]
                    elif ld in ("W07", "W08") and "W07-W08" in lead_overrides:
                        m_code = lead_overrides["W07-W08"]

                # Assemble training bundle (current + last actual_k prior inits)
                win_inits = prior_sorted[-actual_k:] + [init_date] if actual_k > 0 else [init_date]
                h_l, o_l, y_l, iv_l = [], [], [], []
                for wi in win_inits:
                    hc_src = hc_cur if wi == init_date else prior_inits_loaded[wi][0]
                    for yr in sorted(hc_src.keys()):
                        arr, _, hlps = hc_src[yr]
                        hvs = parse_ymd(hlps[li]["valid_start"])
                        hve = parse_ymd(hlps[li]["valid_end"])
                        h_l.append(arr[:, li, :])
                        o_l.append(obs_store.period_era5_land(var, hvs, hve))
                        y_l.append(float(hvs.year))
                        iv_l.append((hvs, hve))
                h_tr = np.stack(h_l, axis=0)
                o_tr = np.stack(o_l, axis=0)
                y_tr = np.array(y_l, dtype=np.float64)

                # Record allowed date lists (§4.3, §12)
                fd, cd = build_exp_b_allowed_date_lists(iv_l, vs_fc, scale, (1991, 2020))
                fit_allowed_all |= fd
                clim_allowed_all |= cd

                # Build causal pooled standardized arrays for M7/M8 (from state or prior archive inits)
                px, py = None, None
                if coeff_mode != "none" and m_code in ("M7", "M8", "M10"):
                    state_t = state_data.get("targets", {}).get(tag, {}).get(ld)
                    if state_t is not None and "pooled_corr_r" in state_t and len(prior_sorted) == 0:
                        # Construct synthetic standardized pair matching stored correlation when archive only has 1 init + state
                        r_st = np.asarray(state_t["pooled_corr_r"], dtype=np.float64)
                        px = np.array([[1.0], [-1.0]]) * np.ones((2, 403))
                        py = np.array([[1.0], [-1.0]]) * r_st[None, :]
                    else:
                        xs, ys = [], []
                        pool_inits = prior_sorted + [init_date]
                        for pi in pool_inits:
                            hc_src = hc_cur if pi == init_date else prior_inits_loaded[pi][0]
                            p_fc_lps = fc_lps if pi == init_date else prior_inits_loaded[pi][1][2]
                            if coeff_mode == "seasonal_6w":
                                ref_doy = vs_fc.timetuple().tm_yday
                                pi_doy = parse_ymd(p_fc_lps[li]["valid_start"]).timetuple().tm_yday
                                dd = abs(pi_doy - ref_doy)
                                if min(dd, 366 - dd) > 42:
                                    continue
                            hm_p, ob_p = [], []
                            for yr in sorted(hc_src.keys()):
                                if yr > 2016 and pi != init_date:
                                    continue
                                arr, _, hlps = hc_src[yr]
                                hvs, hve = parse_ymd(hlps[li]["valid_start"]), parse_ymd(hlps[li]["valid_end"])
                                ob_v = obs_store.period_era5_land(var, hvs, hve)
                                if var == "prcp":
                                    hm_p.append(np.sqrt(np.maximum(arr[:, li, :], 0.0)).mean(axis=0))
                                    ob_p.append(np.sqrt(np.maximum(ob_v, 0.0)))
                                else:
                                    hm_p.append(arr[:, li, :].mean(axis=0))
                                    ob_p.append(ob_v)
                            if len(hm_p) >= 5:
                                hk = np.stack(hm_p, axis=0)
                                ok = np.stack(ob_p, axis=0)
                                xs.append((hk - hk.mean(0, keepdims=True)) / np.maximum(hk.std(0, ddof=1, keepdims=True), 1e-6))
                                ys.append((ok - ok.mean(0, keepdims=True)) / np.maximum(ok.std(0, ddof=1, keepdims=True), 1e-6))
                        if xs:
                            px = np.concatenate(xs, axis=0)
                            py = np.concatenate(ys, axis=0)

                # Causal member matching (§4.8)
                spread_ratio = 1.0
                group_n = 3 if scale == "week" else 5
                eff_mm = "none" if m_code in ("M0", "M1") else mm_mode
                if eff_mm == "hcst_spread_restore":
                    w_all = geom.area_weights_all
                    cur_fc_sd = float(np.std(fc_cur[:, li, :] @ w_all, ddof=1))
                    cur_hc_sd = float(np.mean(np.std(np.tensordot(h_tr, w_all, axes=([2], [0])), axis=1, ddof=1)))
                    pr_f, pr_h, sm_f, sm_h = [], [], [], []
                    for pi in prior_sorted:
                        phc, (pfc, _, plps) = prior_inits_loaded[pi]
                        fsd = float(np.std(pfc[:, li, :] @ w_all, ddof=1))
                        hs = np.stack([phc[yr][0][:, li, :] for yr in sorted(phc.keys()) if yr <= 2016], axis=0)
                        hsd = float(np.mean(np.std(np.tensordot(hs, w_all, axes=([2], [0])), axis=1, ddof=1)))
                        pr_f.append(fsd)
                        pr_h.append(hsd)
                        if parse_ymd(plps[li]["valid_start"]).month == vs_fc.month:
                            sm_f.append(fsd)
                            sm_h.append(hsd)
                    spread_ratio, _ = estimate_causal_t15m_spread_ratio(
                        pr_f, pr_h, same_bin_fcst_stds=sm_f, same_bin_hcst_stds=sm_h,
                        current_fcst_std=cur_fc_sd, current_hcst_std=cur_hc_sd,
                    )
                elif eff_mm == "fcst_group_average":
                    g_sub = np.linspace(0, 402, 25, dtype=int)
                    cand_ns = [2, 3, 4] if scale == "week" else [3, 4, 5, 6]
                    fc_samps = [(prior_inits_loaded[pi][1][0][:, li, g_sub], prior_inits_loaded[pi][1][1]) for pi in prior_sorted[-11:]] + [(fc_cur[:, li, g_sub], fc_ids)]
                    hc_samps = [
                        np.stack([prior_inits_loaded[pi][0][yr][0][:, li, g_sub] for yr in sorted(prior_inits_loaded[pi][0].keys()) if yr <= 2016], axis=0)
                        for pi in prior_sorted[-11:]
                    ] + [h_tr[:, :, g_sub]]
                    group_n, _ = estimate_causal_prcp_group_n(fc_samps, hc_samps, cand_ns, group_n)

                rg = region_sn if spec.get("spatial_pooling") == "regional_sn" else region_all
                bundle = FitBundle(
                    var=var, scale=scale, lead=ld, hcst=h_tr, obs=o_tr, years=y_tr,
                    region_groups=rg, pooled_corr_hcst_mean=px, pooled_corr_obs=py,
                )
                pred = run_method(
                    m_code,
                    bundle,
                    fc_cur[:, li, :],
                    fc_ids,
                    float(vs_fc.year),
                    member_matching=eff_mm,
                    spread_ratio=spread_ratio,
                    group_n=group_n,
                    dequantize=bool(spec.get("dequantize", False)),
                    prcp_step_mm=step_mm,
                    init_date=init_date,
                    method_kwargs={
                        "trend": spec.get("trend", "none"),
                        "spatial_pooling": spec.get("spatial_pooling", "gridwise"),
                        "use_pooled_coeff": (px is not None),
                        **(spec.get("extra_kwargs") or {}),
                    },
                )
                cm_list.append(pred.members)
                fb_list.append(pred.fallback_flag)
                matching_attrs[ld] = pred.extra_meta.get("member_matching", {"mode": eff_mm})

                # Record state info for optional --write-state
                if px is not None and len(px) > 1:
                    num = np.nanmean(px * py, axis=0)
                    den = np.sqrt(np.nanmean(px ** 2, axis=0) * np.nanmean(py ** 2, axis=0))
                    r_vec = np.where(den > 1e-10, num / np.where(den > 1e-10, den, 1.0), 0.0)
                    new_state["targets"].setdefault(tag, {})[ld] = {
                        "pooled_corr_r": np.round(r_vec, 5).tolist(),
                        "n_prior_inits": len(prior_sorted),
                        "spread_ratio": round(float(spread_ratio), 4),
                        "group_n": int(group_n),
                    }

                # Climatology (1991-2020)
                cy, cv, _ = obs_store.clim_samples_era5_land(var, vs_fc, scale, (1991, 2020))
                cs = compute_clim_stats(cy, cv)
                cmean_l.append(cs.mean)
                cstd_l.append(cs.std)
                cp33_l.append(cs.p33)
                cp66_l.append(cs.p66)
                csamp_l.append(cv)

            cm_land = np.stack(cm_list, axis=1)  # (M, L, 403)
            v_tag = "t2m" if var == "t15m" else "prcp"
            nc_out = out / f"ocp_{v_tag}_{scale}_{init_date}.nc"
            qc_res = write_grid_forecast_netcdf(
                nc_out,
                var=var,
                scale=scale,
                init_date=init_date,
                geom=geom,
                member_numbers=fc_ids,
                leads=leads,
                original_leads=orig_leads,
                outlook_leads=out_leads,
                valid_starts=v_starts,
                valid_ends=v_ends,
                corrected_members_land=cm_land,
                clim_mean_land=np.stack(cmean_l, axis=0),
                clim_std_land=np.stack(cstd_l, axis=0),
                clim_p33_land=np.stack(cp33_l, axis=0),
                clim_p66_land=np.stack(cp66_l, axis=0),
                fallback_flag_land=np.stack(fb_list, axis=0),
                global_attrs={
                    "adopted_label": tcfg["adopted_label"],
                    "method_spec": spec,
                    "lead_group_overrides": lead_overrides,
                    "config_sha256": sha256_file(cfg_p),
                    "selection_rule_sha256": op_cfg.get("selection_rule_sha256", ""),
                    "hcst_regime": hc_regime_tag,
                    "n_members": int(len(fc_ids)),
                    "actual_k": int(actual_k),
                    "n_prior_history_inits": int(len(prior_sorted)),
                    "member_matching_by_lead": matching_attrs,
                },
            )
            csv_out = out / f"ocp_{v_tag}_{scale}_{init_date}_area_mean.csv"
            _, sp_warns = compute_area_mean_summary_csv(
                csv_out,
                var=var,
                scale=scale,
                init_date=init_date,
                leads=leads,
                valid_starts=v_starts,
                valid_ends=v_ends,
                corrected_members_land=cm_land,
                clim_samples_land=np.stack(csamp_l, axis=0),
                geom=geom,
            )

            output_records[tag] = {
                "netcdf": str(nc_out),
                "area_mean_csv": str(csv_out),
                "qc": qc_res,
                "hcst_regime": hc_regime_tag,
                "actual_k": actual_k,
                "n_prior_history_inits": len(prior_sorted),
                "n_fallback_cells": int(np.sum(np.stack(fb_list, axis=0) > 0)),
                "spread_warnings": sp_warns,
                "fit_allowed_date_range": [str(min(fit_allowed_all)), str(max(fit_allowed_all))],
                "clim_allowed_date_range": [str(min(clim_allowed_all)), str(max(clim_allowed_all))],
            }

            # Optional --target kma62 Pre_Task-compatible 4-file auxiliary output (§8.3)
            if target == "kma62":
                kma62_outputs.append(
                    _run_kma62_aux_for_target(
                        arch, obs_store, geom, var, scale, init_date, spec,
                        max_yr_cfg, tercile_ref, kma62_coords_csv,
                    )
                )

    if target == "kma62" and kma62_outputs:
        _write_kma62_compatible_bundle(out / "kma62", kma62_outputs, tercile_ref)

    if write_state_path is not None:
        sp = Path(write_state_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        with sp.open("w", encoding="utf-8") as f:
            json.dump(new_state, f, indent=2, ensure_ascii=False)

    manifest = {
        "init_date": init_date,
        "archive_dir": str(arch),
        "obs_ssot_path": str(obs_p),
        "obs_ssot_sha256": sha256_file(obs_p),
        "config_path": str(cfg_p),
        "config_sha256": sha256_file(cfg_p),
        "selection_rule_sha256": op_cfg.get("selection_rule_sha256", ""),
        "weights_sha256": sha256_dict({"nnz": int(W_g1.nnz), "sum": round(float(W_g1.sum()), 6)}) if W_g1 is not None else "",
        "mask_sha256": sha256_dict({"n_land": int(geom.land_mask.sum()), "n_south": int(geom.land_mask_south.sum()), "n_north": int(geom.land_mask_north.sum())}),
        "n_input_files": len(manifest_files),
        "input_files": manifest_files,
        "warnings": manifest_warnings,
        "outputs": output_records,
    }
    write_run_manifest(out / "run_manifest.json", manifest)
    return manifest


def _run_kma62_aux_for_target(
    arch: Path,
    obs_store: DailyObsStore,
    geom: GridGeometry,
    var: str,
    scale: str,
    init_date: str,
    spec: dict[str, Any],
    max_yr: int,
    tercile_ref: str,
    kma62_coords_csv: str | Path | None,
) -> dict[str, Any]:
    """Compute Track S KMA 62-station area-mean outputs compatible with Pre_Task reference_output (§8.3)."""
    coords_p = Path(kma62_coords_csv) if kma62_coords_csv else (GEMINI_ROOT.parent / "Pre_Task" / "asos_kma62_station_coordinates.csv")
    kma62 = pd.read_csv(coords_p)
    fc_f = _discover_init_files(arch, var, init_date, "FCST", scale)[0]
    hc_fs = _discover_init_files(arch, var, init_date, "HCST", scale)
    fc_raw, fc_ids, fc_lps, lat0, lon0, _ = _read_native_nc_and_json(fc_f, var, scale)
    W_near, _ = build_nearest_weights(lat0, lon0, kma62["latitude_deg_north"].to_numpy(), kma62["longitude_deg_east"].to_numpy())
    w_avg = np.asarray(W_near.mean(axis=0)).ravel()

    def _to_kma(arr: np.ndarray) -> np.ndarray:
        M, L, ny, nx = arr.shape
        return np.tensordot(arr.reshape(M, L, ny * nx), w_avg, axes=([2], [0]))[:, :, None]

    fc_k = _to_kma(fc_raw)
    hc_map = {}
    for hf in hc_fs:
        yr = int(hf.name.split("_")[-2][:4])
        if yr <= max_yr:
            hr, hids, hlps, _, _, _ = _read_native_nc_and_json(hf, var, scale)
            hc_map[yr] = (_to_kma(hr), hids, hlps)

    prod = "1mon" if scale == "week" else "3mon"
    method_label = spec["name"]
    det_rows, prob_rows, hc_sum_rows, cm_rows = [], [], [], []
    for li, lp in enumerate(fc_lps):
        ld = ("W" if scale == "week" else "M") + f"{lp['original_lead']:02d}"
        vs_fc = parse_ymd(lp["valid_start"])
        h_l, o_l, y_l = [], [], []
        for yr in sorted(hc_map.keys()):
            arr, _, hlps = hc_map[yr]
            hvs, hve = parse_ymd(hlps[li]["valid_start"]), parse_ymd(hlps[li]["valid_end"])
            ov = obs_store.period_asos_kma62(var, hvs, hve)
            h_l.append(arr[:, li, :])
            o_l.append(np.array([ov]))
            y_l.append(float(hvs.year))
        bundle = FitBundle(var=var, scale=scale, lead=ld, hcst=np.stack(h_l, axis=0), obs=np.stack(o_l, axis=0), years=np.array(y_l))
        pred_fc = run_method(spec["method_code"], bundle, fc_k[:, li, :], fc_ids, float(vs_fc.year), init_date=init_date, method_kwargs={"trend": spec.get("trend", "none"), "spatial_pooling": "gridwise", "use_pooled_coeff": False})
        vals = pred_fc.members[:, 0]

        # Also correct HCST years for hcst_reference_summary & optional hcst_corrected tercile ref
        hc_corr_all = []
        for yr in sorted(hc_map.keys()):
            arr, hids, hlps = hc_map[yr]
            hvs = parse_ymd(hlps[li]["valid_start"])
            ph = run_method(spec["method_code"], bundle, arr[:, li, :], hids, float(hvs.year), init_date=f"{init_date}_{yr}", method_kwargs={"trend": spec.get("trend", "none"), "spatial_pooling": "gridwise", "use_pooled_coeff": False})
            hc_corr_all.append(ph.members[:, 0])
        hc_flat = np.concatenate(hc_corr_all)

        cy, cv = obs_store.clim_samples_asos_kma62(var, vs_fc, scale, (1991, 2020))
        cs = compute_clim_stats(cy, cv)
        if tercile_ref == "hcst_corrected":
            p33 = float(np.quantile(hc_flat, 1.0 / 3.0, method="linear"))
            p66 = float(np.quantile(hc_flat, 2.0 / 3.0, method="linear"))
        else:
            p33, p66 = float(cs.p33), float(cs.p66)
        probs = tercile_probabilities(vals, np.array(p33), np.array(p66))
        qs = np.quantile(vals, [0.10, 1.0 / 3.0, 0.50, 2.0 / 3.0, 0.90], method="linear")
        hqs = np.quantile(hc_flat, [0.10, 1.0 / 3.0, 0.50, 2.0 / 3.0, 0.90], method="linear")

        det_rows.append({"INIT_DATE": init_date, "PRODUCT": prod, "VARIABLE": var, "METHOD": method_label, "DATASET": "FCST", "LEAD": ld, "AREA": "kma", "N_SAMPLE": len(vals), "MEAN": float(vals.mean()), "STD": float(vals.std(ddof=1)), "P10": float(qs[0]), "P33": float(qs[1]), "P50": float(qs[2]), "P66": float(qs[3]), "P90": float(qs[4])})
        hc_sum_rows.append({"INIT_DATE": init_date, "PRODUCT": prod, "VARIABLE": var, "METHOD": method_label, "DATASET": "HCST", "LEAD": ld, "AREA": "kma", "N_SAMPLE": len(hc_flat), "MEAN": float(hc_flat.mean()), "STD": float(hc_flat.std(ddof=1)), "P10": float(hqs[0]), "P33": float(hqs[1]), "P50": float(hqs[2]), "P66": float(hqs[3]), "P90": float(hqs[4])})
        prob_rows.append({"INIT_DATE": init_date, "PRODUCT": prod, "VARIABLE": var, "METHOD": method_label, "LEAD": ld, "AREA": "kma", "N_MEMBER": len(vals), "PROB_BN": float(probs[0]), "PROB_NN": float(probs[1]), "PROB_AN": float(probs[2]), "P33": p33, "P66": p66, "TERCILE_REF_SOURCE": tercile_ref})
        for mid, val in zip(fc_ids, vals):
            cm_rows.append({"INIT_DATE": init_date, "PRODUCT": prod, "VARIABLE": var, "METHOD": method_label, "DATASET": "FCST", "SOURCE_DATE": init_date, "MEMBER": f"{init_date}_m{int(mid)}", "MEMBER_NUMBER": int(mid), "LEAD": ld, "AREA": "kma", "VALUE": float(val), "ANOM": float(val - cs.mean)})

    return {"det": det_rows, "prob": prob_rows, "hc_sum": hc_sum_rows, "cm": cm_rows}


def _write_kma62_compatible_bundle(out_dir: Path, parts: list[dict[str, Any]], tercile_ref: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sum([p["det"] for p in parts], [])).to_csv(out_dir / "glosea6_asos_deterministic.csv", index=False)
    pd.DataFrame(sum([p["hc_sum"] for p in parts], [])).to_csv(out_dir / "hcst_reference_summary.csv", index=False)
    pd.DataFrame(sum([p["prob"] for p in parts], [])).to_csv(out_dir / "glosea6_asos_probability.csv.gz", index=False, compression="gzip")
    pd.DataFrame(sum([p["cm"] for p in parts], [])).to_csv(out_dir / "glosea6_asos_corrected_members.csv.gz", index=False, compression="gzip")


@click.command()
@click.option("--init", "init_date", required=True, help="Initialization date YYYYMMDD")
@click.option("--archive", "archive_dir", required=True, type=click.Path(exists=True), help="Archive directory (<var>/NATIVE/<init>/...)")
@click.option("--obs", "obs_nc", required=True, type=click.Path(exists=True), help="Observation SSOT NetCDF path")
@click.option("--config", "config_path", required=True, type=click.Path(exists=True), help="Operational config YAML")
@click.option("--out", "out_dir", required=True, type=click.Path(), help="Output directory")
@click.option("--state", "state_path", default=None, type=click.Path(), help="Optional causal state JSON from prior run")
@click.option("--write-state", "write_state_path", default=None, type=click.Path(), help="Optional path to save updated state JSON")
@click.option("--target", default=None, type=click.Choice(["kma62"]), help="Optional auxiliary KMA 62-station output")
@click.option("--tercile-ref", default="obs_clim", type=click.Choice(["obs_clim", "hcst_corrected"]), help="Tercile ref for --target kma62")
def main(
    init_date: str,
    archive_dir: str,
    obs_nc: str,
    config_path: str,
    out_dir: str,
    state_path: str | None,
    write_state_path: str | None,
    target: str | None,
    tercile_ref: str,
) -> None:
    """GloSea6 bias-correction operational CLI (ERA5 0.25° Korea land 403-grid NetCDF)."""
    manifest = run_operational_correction(
        init_date=init_date,
        archive_dir=archive_dir,
        obs_nc=obs_nc,
        config_path=config_path,
        out_dir=out_dir,
        state_path=state_path,
        write_state_path=write_state_path,
        target=target,
        tercile_ref=tercile_ref,
    )
    click.echo(f"[ocp-correct] Completed init={init_date} -> {out_dir} ({len(manifest['outputs'])} files, {len(manifest['warnings'])} warnings)")


if __name__ == "__main__":
    main()
