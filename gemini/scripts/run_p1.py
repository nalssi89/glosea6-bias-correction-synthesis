"""Run P1: minimal G1 path (M0/M1/M5 -> 4 NetCDFs + area-mean CSVs), member matching check, Track R, timing (§8.1 P1)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ocp.clim.calendar import compute_clim_stats
from ocp.io.output import compute_area_mean_summary_csv, write_grid_forecast_netcdf
from ocp.methods.base import FitBundle
from ocp.methods.matching import apply_fcst_group_average, apply_hcst_spread_restore, build_spaced_groups
from ocp.methods.registry import run_method
from ocp.pipeline.datastore import OCPDataStore
from ocp.pipeline.runner import MethodSpec, evaluate_exp_a, evaluate_track_r_pretask
from ocp.verify.aggregate import aggregate_losses_official


def run_member_matching_diagnostics_p1(ds: OCPDataStore) -> dict[str, object]:
    """§4.8 P1 model-only member matching verification (NO observations used!) + Pre_Task legacy check."""
    diag: dict[str, object] = {}
    pt_cache = ds.interim / "pretask_cache"

    for var in ("t15m", "prcp"):
        for scale in ("week", "mon"):
            params = ds.compute_causal_matching_params(var, scale, allow_cross_20260511=True)
            hc = ds.get_g1_cube(var, scale, "HCST")
            fc = ds.get_g1_cube(var, scale, "FCST")
            li_core = 2 if scale == "week" else 0  # W03 / M01 representative core lead
            w_all = ds.geom.area_weights_all

            before_std_r, after_std_r = [], []
            before_zr_f, after_zr_f, hc_zr = [], [], []
            chosen_ns = []
            for ini in ds.all_inits:
                if ds.regime_map[ini] != "main":
                    continue
                fc_a, fc_m = ds.fcst_slice(fc, ini, li_core)
                hc_s = np.stack([ds.hcst_slice(hc, ini, yr, li_core)[0] for yr in range(1993, 2017)], axis=0)
                fc_sd = float(np.std(fc_a @ w_all, ddof=1))
                hc_sd = float(np.mean(np.std(np.tensordot(hc_s, w_all, axes=([2], [0])), axis=1, ddof=1)))
                before_std_r.append(fc_sd / max(hc_sd, 1e-9))

                p = params[(ini, li_core)]
                if var == "t15m":
                    hc_rest = apply_hcst_spread_restore(hc_s, float(p["spread_ratio"]))
                    hc_sd_a = float(np.mean(np.std(np.tensordot(hc_rest, w_all, axes=([2], [0])), axis=1, ddof=1)))
                    after_std_r.append(fc_sd / max(hc_sd_a, 1e-9))
                else:
                    n = int(p["group_n"])
                    chosen_ns.append(n)
                    plan = build_spaced_groups(fc_m, n)
                    fc_grp = apply_fcst_group_average(fc_a, plan)
                    fc_sd_a = float(np.std(fc_grp @ w_all, ddof=1))
                    after_std_r.append(fc_sd_a / max(hc_sd, 1e-9))
                    before_zr_f.append(float(np.mean(fc_a <= 0.0)))
                    after_zr_f.append(float(np.mean(fc_grp <= 0.0)))
                    hc_zr.append(float(np.mean(hc_s <= 0.0)))

            entry: dict[str, object] = {
                "lead_checked": "W03" if scale == "week" else "M01",
                "median_std_ratio_before": round(float(np.median(before_std_r)), 3),
                "median_std_ratio_after": round(float(np.median(after_std_r)), 3),
            }
            if var == "prcp":
                entry["median_fcst_zero_rate_before"] = round(float(np.median(before_zr_f)), 4)
                entry["median_fcst_zero_rate_after_group"] = round(float(np.median(after_zr_f)), 4)
                entry["median_hcst_zero_rate"] = round(float(np.median(hc_zr)), 4)
                entry["modal_causal_n"] = int(pd.Series(chosen_ns).mode().iloc[0])
            diag[f"{var}_{scale}"] = entry

    # Compare spread-restored KMA62 HCST against Pre_Task hcst_legacy_probability (§4.8 line 352)
    leg_df = pd.read_parquet(pt_cache / "hcst_legacy_probability_3mon_t15m.parquet")
    map_df = pd.read_parquet(pt_cache / "hcst_mapping_3mon_t15m.parquet")
    leg_df["INIT_DATE"] = leg_df["INIT_DATE"].astype(str)
    map_df["INIT_DATE"] = map_df["INIT_DATE"].astype(str)
    sample_init = "20240819"
    l_sub = leg_df[(leg_df["INIT_DATE"] == sample_init) & (leg_df["LEAD"] == "M02")]["VALUE"].to_numpy(dtype=float) - 273.15
    m_sub = map_df[(map_df["INIT_DATE"] == sample_init) & (map_df["LEAD"] == "M02")]
    # Reshape 24 years x 49 samples in legacy
    if len(l_sub) == 24 * 49:
        leg_within_sd = float(np.mean(np.std(l_sub.reshape(24, 49), axis=1, ddof=1)))
        map_within_sd = float(m_sub.groupby("SOURCE_YEAR")["VALUE"].std(ddof=1).mean())
        diag["pretask_legacy_vs_mapping_M02_20240819"] = {
            "legacy_within_year_std_degC": round(leg_within_sd, 3),
            "mapping_within_year_std_degC": round(map_within_sd, 3),
            "ratio_legacy_to_mapping": round(leg_within_sd / max(map_within_sd, 1e-9), 3),
        }
    return diag


def main() -> None:
    t0 = time.perf_counter()
    ds = OCPDataStore()
    scores_dir = ds.paths["scores_dir"]
    grid_out = ds.paths["grid_out_dir"] / "p1_smoke_20240819"
    scores_dir.mkdir(parents=True, exist_ok=True)
    grid_out.mkdir(parents=True, exist_ok=True)

    print("[P1.1] Verifying §4.8 member matching (model-only, NO obs)...")
    mm_diag = run_member_matching_diagnostics_p1(ds)
    print("  Matching diagnostics:", json.dumps(mm_diag, indent=2, ensure_ascii=False))

    print("[P1.2] Running Track R (Pre_Task reference_output 2022 leaked vs 2023-2026 OOS)...")
    t_r = time.perf_counter()
    track_r = evaluate_track_r_pretask(ds)
    track_r["details"].to_parquet(scores_dir / "track_r_pretask_details.parquet", index=False)
    print(f"  Track R done in {time.perf_counter() - t_r:.1f}s")
    for k, v in track_r["summary"].items():
        if k.endswith(("2022_leaked", "2023_2026_oos")):
            print(f"    {k:28s}: CRPSS={v['crpss']:+.4f}, RPSS_uni={v['rpss_unified']:+.4f}, RPSS_orig={v['rpss_orig_thresh']:+.4f}, Bias={v['bias']:+.3f}")

    print("[P1.3] Minimal G1 end-to-end path: generating 4 NetCDF files + area-mean CSVs for 20240819 (M0/M1/M5)...")
    init_smoke = "20240819"
    p1_qc: dict[str, object] = {}
    for var in ("t15m", "prcp"):
        for scale in ("week", "mon"):
            n_leads = 8 if scale == "week" else 3
            leads = [("W" if scale == "week" else "M") + f"{i:02d}" for i in range(1, n_leads + 1)]
            hc = ds.get_g1_cube(var, scale, "HCST")
            fc = ds.get_g1_cube(var, scale, "FCST")
            fc_mems_list, cm_mean_l, cm_std_l, cm_p33_l, cm_p66_l, fb_l, clim_s_l = [], [], [], [], [], [], []
            v_starts, v_ends, o_leads, out_leads = [], [], [], []
            mem_ids_ref = None
            t_fit0 = time.perf_counter()
            for li, ld in enumerate(leads):
                vs, ve, out_l = ds.get_valid_dates(scale, "FCST", init_smoke, 0, li)
                v_starts.append(f"{vs.year:04d}{vs.month:02d}{vs.day:02d}")
                v_ends.append(f"{ve.year:04d}{ve.month:02d}{ve.day:02d}")
                o_leads.append(li + 1)
                out_leads.append(out_l)

                h_list, o_list, y_list = [], [], []
                for yr in range(1993, 2017):
                    arr, _ = ds.hcst_slice(hc, init_smoke, yr, li)
                    hvs, hve, _ = ds.get_valid_dates(scale, "HCST", init_smoke, yr, li)
                    h_list.append(arr)
                    o_list.append(ds.obs_store.period_era5_land(var, hvs, hve))
                    y_list.append(float(hvs.year))
                bundle = FitBundle(
                    var=var, scale=scale, lead=ld,
                    hcst=np.stack(h_list, axis=0), obs=np.stack(o_list, axis=0), years=np.array(y_list),
                )
                fc_arr, mem_ids = ds.fcst_slice(fc, init_smoke, li)
                mem_ids_ref = mem_ids
                # Smoke run with M5 (fair DQM/QM)
                pred = run_method("M5", bundle, fc_arr, mem_ids, float(vs.year), init_date=init_smoke)
                fc_mems_list.append(pred.members)
                fb_l.append(pred.fallback_flag)

                cy, cv, _ = ds.obs_store.clim_samples_era5_land(var, vs, scale, (1991, 2020))
                cs = compute_clim_stats(cy, cv)
                cm_mean_l.append(cs.mean)
                cm_std_l.append(cs.std)
                cm_p33_l.append(cs.p33)
                cm_p66_l.append(cs.p66)
                clim_s_l.append(cv)

            fit_sec = time.perf_counter() - t_fit0
            cm_land = np.stack(fc_mems_list, axis=1)  # (M, L, 403)
            v_tag = "t2m" if var == "t15m" else "prcp"
            nc_path = grid_out / f"ocp_{v_tag}_{scale}_{init_smoke}.nc"
            qc = write_grid_forecast_netcdf(
                nc_path,
                var=var, scale=scale, init_date=init_smoke, geom=ds.geom,
                member_numbers=mem_ids_ref, leads=leads,
                original_leads=np.array(o_leads), outlook_leads=np.array(out_leads),
                valid_starts=v_starts, valid_ends=v_ends,
                corrected_members_land=cm_land,
                clim_mean_land=np.stack(cm_mean_l, axis=0),
                clim_std_land=np.stack(cm_std_l, axis=0),
                clim_p33_land=np.stack(cm_p33_l, axis=0),
                clim_p66_land=np.stack(cm_p66_l, axis=0),
                fallback_flag_land=np.stack(fb_l, axis=0),
                global_attrs={"method": "M5_p1_smoke", "hcst_regime": "main_24y", "actual_k": 0},
            )
            csv_path = grid_out / f"ocp_{v_tag}_{scale}_{init_smoke}_area_mean.csv"
            _, warns = compute_area_mean_summary_csv(
                csv_path, var=var, scale=scale, init_date=init_smoke, leads=leads,
                valid_starts=v_starts, valid_ends=v_ends,
                corrected_members_land=cm_land, clim_samples_land=np.stack(clim_s_l, axis=0), geom=ds.geom,
            )
            p1_qc[f"{var}_{scale}"] = {"qc": qc, "fit_predict_sec": round(fit_sec, 3), "n_spread_warnings": len(warns)}
            print(f"  {nc_path.name}: QC passed ({qc['n_members']}m x {qc['n_leads']}L) in {fit_sec:.2f}s")

    print("[P1.4] Timing & baseline check on Stage 1a (14 inits x 24y, M0/M1/M5) for t15m_week...")
    t_s = time.perf_counter()
    s1a_inits = ds.cfg["experiments"]["exp_a"]["stage1a_case_list"]
    from ocp.config import load_yaml
    inits_14 = load_yaml(s1a_inits)["inits"]
    specs_p1 = [
        MethodSpec("M0_raw", "M0", member_matching="none"),
        MethodSpec("M1_mean", "M1", member_matching="none"),
        MethodSpec("M5_dqm", "M5", trend="linear_detrend_restore", member_matching="none"),
    ]
    res_p1 = evaluate_exp_a(ds, "t15m", "week", specs_p1, inits=inits_14, leads_idx=[2, 3, 4, 5], verify_disjoint=True)
    dt_p1 = time.perf_counter() - t_s
    p1_baseline = {}
    for nm, df in res_p1.items():
        agg = aggregate_losses_official(df, "crps_all", "ref_crps_all", leads=["W03", "W04", "W05", "W06"], has_source_year=True)
        p1_baseline[nm] = {"crpss": round(agg.skill, 4), "crps": round(agg.pred_loss, 4)}
    print(f"  Stage 1a M0/M1/M5 (14x24x4L x 403 grids) done in {dt_p1:.2f}s | {p1_baseline}")

    summary = {
        "member_matching_diagnostics": mm_diag,
        "track_r_summary": track_r["summary"],
        "p1_smoke_grid_qc": p1_qc,
        "p1_stage1a_timing_sec": round(dt_p1, 2),
        "p1_stage1a_t15m_week_core": p1_baseline,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with (scores_dir / "p1_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[P1 COMPLETE] Elapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
