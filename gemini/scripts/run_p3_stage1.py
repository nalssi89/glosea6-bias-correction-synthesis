"""Run P3 Stage 1: Stage 1a exploration + A-T time-split + Stage 1b (157 inits) + G1/G2 + lock selection_rule.yaml (§7)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ocp.config import load_experiment_config, load_selection_rule, load_yaml, save_yaml, sha256_file
from ocp.pipeline.datastore import OCPDataStore
from ocp.pipeline.runner import MethodSpec, evaluate_exp_a, evaluate_exp_at
from ocp.verify.aggregate import (
    aggregate_losses_official,
    bootstrap_paired_diff_exp_a,
    per_year_official_losses,
)


def _eval_exp_a_chunk(
    var: str,
    scale: str,
    specs: list[MethodSpec],
    inits_chunk: list[str],
    leads_idx: list[int],
    test_years: list[int],
    matching_params: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, pd.DataFrame]:
    ds = OCPDataStore()
    return evaluate_exp_a(
        ds,
        var,
        scale,
        specs,
        inits=inits_chunk,
        leads_idx=leads_idx,
        test_years=test_years,
        matching_params=matching_params,
        verify_disjoint=True,
    )


def parallel_evaluate_exp_a(
    var: str,
    scale: str,
    specs: list[MethodSpec],
    inits: list[str],
    leads_idx: list[int],
    test_years: list[int],
    matching_params: dict[tuple[str, int], dict[str, Any]],
    n_jobs: int = 8,
) -> dict[str, pd.DataFrame]:
    """Run Experiment A in parallel across init chunks using joblib (each worker loads memmapped cubes)."""
    n_workers = min(n_jobs, max(1, len(inits)))
    if n_workers <= 1 or len(inits) <= 2:
        ds = OCPDataStore()
        return evaluate_exp_a(
            ds, var, scale, specs, inits=inits, leads_idx=leads_idx,
            test_years=test_years, matching_params=matching_params, verify_disjoint=True,
        )
    chunks = [list(c) for c in np.array_split(inits, n_workers) if len(c) > 0]
    parts = Parallel(n_jobs=len(chunks), prefer="processes")(
        delayed(_eval_exp_a_chunk)(var, scale, specs, ch, leads_idx, test_years, matching_params)
        for ch in chunks
    )
    merged: dict[str, pd.DataFrame] = {}
    for s in specs:
        merged[s.name] = pd.concat([p[s.name] for p in parts], ignore_index=True)
    return merged


def build_stage1a_fast_specs(var: str) -> list[MethodSpec]:
    """Fast methods M0–M7 candidate grid for Stage 1a (403 grids, 14 inits x 24 years)."""
    if var == "t15m":
        return [
            MethodSpec("M0_raw", "M0", member_matching="none"),
            MethodSpec("M1_k0", "M1", trend="none", window_k=0, member_matching="none"),
            MethodSpec("M1_k2", "M1", trend="none", window_k=2, member_matching="none"),
            MethodSpec("M1_k0_trend", "M1", trend="linear_detrend_restore", window_k=0, member_matching="none"),
            MethodSpec("M2_k0_grid", "M2", trend="none", window_k=0, spatial_pooling="gridwise"),
            MethodSpec("M2_k2_reg", "M2", trend="none", window_k=2, spatial_pooling="regional_all"),
            MethodSpec("M3_k0_grid", "M3", trend="none", window_k=0, spatial_pooling="gridwise"),
            MethodSpec("M3_k2_reg", "M3", trend="none", window_k=2, spatial_pooling="regional_all"),
            MethodSpec("M4_k0_grid", "M4", trend="none", window_k=0, spatial_pooling="gridwise"),
            MethodSpec("M5_dqm_k0", "M5", trend="linear_detrend_restore", window_k=0, spatial_pooling="gridwise"),
            MethodSpec("M5_dqm_k2", "M5", trend="linear_detrend_restore", window_k=2, spatial_pooling="gridwise"),
            MethodSpec("M6_qdm_k0", "M6", window_k=0, spatial_pooling="gridwise"),
            MethodSpec("M7_reg_local_grid", "M7", trend="none", window_k=0, spatial_pooling="gridwise", coeff_window="none", extra_kwargs={"variant": "reg_residual"}),
            MethodSpec("M7_reg_52w_grid", "M7", trend="none", window_k=0, spatial_pooling="gridwise", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual"}),
            MethodSpec("M7_reg_52w_reg", "M7", trend="none", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual"}),
            MethodSpec("M7_reg_52w_sn", "M7", trend="none", window_k=0, spatial_pooling="regional_sn", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual"}),
            MethodSpec("M7_reg_6w_reg", "M7", trend="none", window_k=0, spatial_pooling="regional_all", coeff_window="seasonal_6w", extra_kwargs={"variant": "reg_residual"}),
            MethodSpec("M7_reg_52w_reg_k2", "M7", trend="none", window_k=2, spatial_pooling="regional_all", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual"}),
            MethodSpec("M7_reg_52w_reg_trend", "M7", trend="linear_detrend_restore", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual"}),
            MethodSpec("M7_ccr_52w_reg", "M7", trend="none", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w", extra_kwargs={"variant": "ccr"}),
            # Exp A symmetric window reference (§4.5)
            MethodSpec("M1_sym_k1_ref", "M1", trend="none", window_k=1, symmetric_window=True, member_matching="none"),
        ]
    # Precipitation
    return [
        MethodSpec("M0_raw", "M0", member_matching="none"),
        MethodSpec("M1_k0", "M1", window_k=0, member_matching="none"),
        MethodSpec("M1_k2", "M1", window_k=2, member_matching="none"),
        MethodSpec("M2_sqrt_k0_grid", "M2", window_k=0, spatial_pooling="gridwise", extra_kwargs={"prcp_transform": "sqrt"}),
        MethodSpec("M2_log_k0_grid", "M2", window_k=0, spatial_pooling="gridwise", extra_kwargs={"prcp_transform": "log1p"}),
        MethodSpec("M2_sqrt_k2_reg", "M2", window_k=2, spatial_pooling="regional_all", extra_kwargs={"prcp_transform": "sqrt"}),
        MethodSpec("M3_eqm_k0_grid", "M3", window_k=0, spatial_pooling="gridwise", dequantize=False),
        MethodSpec("M3_eqm_k0_grid_deq", "M3", window_k=0, spatial_pooling="gridwise", dequantize=True),
        MethodSpec("M3_eqm_k2_reg", "M3", window_k=2, spatial_pooling="regional_all", dequantize=False),
        MethodSpec("M4_gam_k0_grid", "M4", window_k=0, spatial_pooling="gridwise", dequantize=False),
        MethodSpec("M4_gam_k0_reg", "M4", window_k=0, spatial_pooling="regional_all", dequantize=False),
        MethodSpec("M4_gam_k2_reg_deq", "M4", window_k=2, spatial_pooling="regional_all", dequantize=True),
        MethodSpec("M5_qm_k0", "M5", window_k=0, spatial_pooling="gridwise"),
        MethodSpec("M6_qdm_k0", "M6", window_k=0, spatial_pooling="gridwise", dequantize=False),
        MethodSpec("M6_qdm_k0_deq", "M6", window_k=0, spatial_pooling="gridwise", dequantize=True),
        MethodSpec("M7_reg_local_grid", "M7", window_k=0, spatial_pooling="gridwise", coeff_window="none", extra_kwargs={"variant": "reg_residual", "prcp_transform": "sqrt"}),
        MethodSpec("M7_reg_52w_grid", "M7", window_k=0, spatial_pooling="gridwise", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual", "prcp_transform": "sqrt"}),
        MethodSpec("M7_reg_52w_reg", "M7", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual", "prcp_transform": "sqrt"}),
        MethodSpec("M7_reg_52w_sn", "M7", window_k=0, spatial_pooling="regional_sn", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual", "prcp_transform": "sqrt"}),
        MethodSpec("M7_reg_6w_reg", "M7", window_k=0, spatial_pooling="regional_all", coeff_window="seasonal_6w", extra_kwargs={"variant": "reg_residual", "prcp_transform": "sqrt"}),
        MethodSpec("M7_reg_log_52w_reg", "M7", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual", "prcp_transform": "log1p"}),
        MethodSpec("M7_ccr_52w_reg", "M7", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w", extra_kwargs={"variant": "ccr", "prcp_transform": "sqrt"}),
        MethodSpec("M1_sym_k1_ref", "M1", window_k=1, symmetric_window=True, member_matching="none"),
    ]


def build_stage1a_heavy_specs(var: str) -> list[MethodSpec]:
    """Heavy methods M8–M10 (evaluated on 12 alternate years in Stage 1a per §7 line 616)."""
    if var == "t15m":
        return [
            MethodSpec("M8_emos_52w_reg", "M8", trend="none", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w"),
            MethodSpec("M8_emos_52w_sn", "M8", trend="none", window_k=0, spatial_pooling="regional_sn", coeff_window="trailing_52w"),
            MethodSpec("M8_emos_local_reg", "M8", trend="none", window_k=0, spatial_pooling="regional_all", coeff_window="none"),
            MethodSpec("M8_emos_52w_reg_trend", "M8", trend="linear_detrend_restore", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w"),
            MethodSpec("M9_lgbm_reg", "M9", trend="none", window_k=0, spatial_pooling="regional_all"),
            MethodSpec("M10_combo_52w_reg", "M10", trend="none", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w"),
        ]
    return [
        MethodSpec("M8_cemos_reg", "M8", window_k=0, spatial_pooling="regional_all", coeff_window="none", extra_kwargs={"prcp_family": "censored_normal"}),
        MethodSpec("M8_cemos_sn", "M8", window_k=0, spatial_pooling="regional_sn", coeff_window="none", extra_kwargs={"prcp_family": "censored_normal"}),
        MethodSpec("M8_cemos_k2_reg", "M8", window_k=2, spatial_pooling="regional_all", coeff_window="none", extra_kwargs={"prcp_family": "censored_normal"}),
        MethodSpec("M8_csgd_reg", "M8", window_k=0, spatial_pooling="regional_all", coeff_window="none", extra_kwargs={"prcp_family": "csgd"}),
        MethodSpec("M9_lgbm_reg", "M9", window_k=0, spatial_pooling="regional_all"),
        MethodSpec("M10_combo_reg", "M10", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w"),
    ]


def _simplicity_key(spec: MethodSpec, rule: dict[str, Any]) -> tuple[int, ...]:
    """Deterministic simplicity rank per §7 + Neon/GPT v4.6 consensus."""
    s_order = rule["stage1b_selection"]["simplicity_order"]
    io = rule["stage1b_selection"]["intra_method_option_order"]
    m_rank = s_order.index(spec.method_code) if spec.method_code in s_order else 99
    tr_rank = io["trend"].index(spec.trend) if spec.trend in io["trend"] else 9
    k_rank = io["window_k"].index(spec.window_k) if spec.window_k in io["window_k"] else 9
    sp_rank = io["spatial_pooling"].index(spec.spatial_pooling) if spec.spatial_pooling in io["spatial_pooling"] else 9
    cw_rank = io["coeff_window"].index(spec.coeff_window) if spec.coeff_window in io["coeff_window"] else 9
    dq_rank = io["dequantize"].index(spec.dequantize) if spec.dequantize in io["dequantize"] else 9
    return (m_rank, tr_rank, k_rank, sp_rank, cw_rank, dq_rank)


def select_stage1b_candidate(
    dfs_by_name: dict[str, pd.DataFrame],
    specs_by_name: dict[str, MethodSpec],
    core_leads: list[str],
    rule: dict[str, Any],
) -> dict[str, Any]:
    """Apply pre-registered Stage 1b rule (§7 + Neon/GPT v4.6):

    1. Rank all G1 operational candidates (excluding M0 and symmetric ref) by official 403-grid CRPS.
    2. Compare every candidate against `best` (lowest CRPS) via paired N=24 year-block bootstrap (90% CI).
    3. Among candidates whose 90% CI of (loss_cand - loss_best) includes 0 (including `best`), pick the simplest.
    4. Also record backup candidate (next best distinct method family).
    """
    elig = [
        nm
        for nm, sp in specs_by_name.items()
        if sp.path == "G1" and sp.method_code != "M0" and not sp.symmetric_window
    ]

    # Build aligned per-year CRPS table across all eligible candidates
    per_yr_tables = {}
    summary_rows = []
    for nm, df in dfs_by_name.items():
        agg_c = aggregate_losses_official(df, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=True)
        agg_ce = aggregate_losses_official(df, "crps_emp_all", "ref_crps_emp_all", leads=core_leads, has_source_year=True)
        agg_r = aggregate_losses_official(df, "rps_all", "ref_rps_all", leads=core_leads, has_source_year=True)
        agg_s = aggregate_losses_official(df, "crps_south", "ref_crps_south", leads=core_leads, has_source_year=True)
        agg_n = aggregate_losses_official(df, "crps_north", "ref_crps_north", leads=core_leads, has_source_year=True)
        agg_am = aggregate_losses_official(df, "area_mean_crps", "area_mean_ref_crps", leads=core_leads, has_source_year=True)
        py = per_year_official_losses(df, ["crps_all", "ref_crps_all", "rps_all", "ref_rps_all"], core_leads)
        per_yr_tables[nm] = py
        summary_rows.append(
            {
                "name": nm,
                "method_code": specs_by_name[nm].method_code,
                "path": specs_by_name[nm].path,
                "crps_all": agg_c.pred_loss,
                "ref_crps_all": agg_c.ref_loss,
                "crpss_all": agg_c.skill,
                "crpss_emp_sens": agg_ce.skill,
                "crpss_south": agg_s.skill,
                "crpss_north": agg_n.skill,
                "rpss_all": agg_r.skill,
                "area_mean_crpss": agg_am.skill,
                "simple_crpss": agg_c.simple_skill,
                "bias_all": float(df[df["lead"].isin(core_leads)]["bias_all"].mean()),
                "mae_all": float(df[df["lead"].isin(core_leads)]["mae_all"].mean()),
                "n_fallback_total": int(df[df["lead"].isin(core_leads)]["n_fallback"].sum()),
                "n_cases": agg_c.n_cases,
                "n_unique_targets": agg_c.n_unique_targets,
                "eligible": nm in elig,
            }
        )

    sum_df = pd.DataFrame(summary_rows).sort_values("crps_all").reset_index(drop=True)
    elig_df = sum_df[sum_df["eligible"]].reset_index(drop=True)
    best_name = str(elig_df.iloc[0]["name"])
    py_best = per_yr_tables[best_name][["source_year", "crps_all"]].rename(columns={"crps_all": "best_crps"})

    n_boot = int(rule["bootstrap"]["n_resamples"])
    ci_lvl = float(rule["bootstrap"]["ci_level"])
    seed = int(rule["bootstrap"]["seed"])

    in_tie_set = []
    pairwise_vs_best = {}
    for nm in elig:
        py_c = per_yr_tables[nm][["source_year", "crps_all"]].rename(columns={"crps_all": "cand_crps"})
        m = py_best.merge(py_c, on="source_year")
        if nm == best_name:
            bt = {"mean_diff": 0.0, "se": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_value": 1.0, "n_blocks": len(m)}
            includes_zero = True
        else:
            bt = bootstrap_paired_diff_exp_a(m, "cand_crps", "best_crps", n_resamples=n_boot, ci_level=ci_lvl, seed=seed)
            includes_zero = bool(bt["ci_lo"] <= 0.0 <= bt["ci_hi"])
        pairwise_vs_best[nm] = {**bt, "includes_zero_vs_best": includes_zero}
        if includes_zero:
            in_tie_set.append(nm)

    # Sort tie set by pre-registered simplicity order
    in_tie_set_sorted = sorted(in_tie_set, key=lambda n: _simplicity_key(specs_by_name[n], rule))
    primary_name = in_tie_set_sorted[0]

    # Backup candidate: highest CRPSS candidate with a different method_code than primary
    prim_code = specs_by_name[primary_name].method_code
    backup_rows = elig_df[elig_df["method_code"] != prim_code]
    backup_name = str(backup_rows.iloc[0]["name"]) if not backup_rows.empty else best_name

    # Check if same-member empirical sensitivity changes rank vs best
    emp_best = str(elig_df.sort_values("crpss_emp_sens", ascending=False).iloc[0]["name"])

    # Also compute SE of (primary - M1_k0) for §7 delta check
    m1_key = next((n for n in elig if specs_by_name[n].method_code == "M1" and specs_by_name[n].window_k == 0 and specs_by_name[n].trend == "none"), None)
    se_vs_m1 = None
    if m1_key is not None and m1_key in per_yr_tables:
        mm = per_yr_tables[primary_name][["source_year", "crps_all"]].rename(columns={"crps_all": "p"}).merge(
            per_yr_tables[m1_key][["source_year", "crps_all"]].rename(columns={"crps_all": "m1"}), on="source_year"
        )
        bt_m1 = bootstrap_paired_diff_exp_a(mm, "p", "m1", n_resamples=n_boot, ci_level=ci_lvl, seed=seed)
        m1_mean = float(mm["m1"].mean())
        se_vs_m1 = {
            **bt_m1,
            "m1_mean_crps": m1_mean,
            "se_pct_of_m1": round(100.0 * bt_m1["se"] / max(m1_mean, 1e-12), 2),
        }

    return {
        "best_by_crps": best_name,
        "tie_set_vs_best": in_tie_set_sorted,
        "primary_candidate": primary_name,
        "backup_candidate": backup_name,
        "emp_sensitivity_best": emp_best,
        "primary_spec": specs_by_name[primary_name].__dict__,
        "backup_spec": specs_by_name[backup_name].__dict__,
        "pairwise_vs_best": pairwise_vs_best,
        "primary_vs_m1_exp_a": se_vs_m1,
        "summary_table": sum_df.to_dict(orient="records"),
    }


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_experiment_config()
    rule = load_selection_rule()
    ds = OCPDataStore()
    scores_dir = ds.paths["scores_dir"]
    scores_dir.mkdir(parents=True, exist_ok=True)

    s1a_cfg = load_yaml(cfg["experiments"]["exp_a"]["stage1a_case_list"])
    inits_14 = s1a_cfg["inits"]
    alt_years = s1a_cfg["alt_test_years_for_heavy_methods"]
    all_years_24 = list(range(1993, 2017))
    inits_157 = [
        ini for ini in ds.all_inits if cfg["experiments"]["exp_a"]["start_init"] <= ini <= cfg["experiments"]["exp_a"]["end_init"]
    ]
    assert len(inits_157) == 157

    stage1_report: dict[str, Any] = {}
    locked_candidates: dict[str, Any] = {}

    for var in ("t15m", "prcp"):
        for scale in ("week", "mon"):
            tag = f"{var}_{scale}"
            core_leads = cfg["data"]["core_leads"][scale]
            core_idx = [int(ld[1:]) - 1 for ld in core_leads]
            all_idx = list(range(8 if scale == "week" else 3))

            print(f"\n==================== [P3 Stage 1: {tag}] ====================")
            t_tag = time.perf_counter()
            mm_params = ds.compute_causal_matching_params(var, scale, allow_cross_20260511=True)

            # ---- 1. Stage 1a Fast Exploration (14 inits x 24 years, core leads) ----
            fast_specs = build_stage1a_fast_specs(var)
            print(f"  [1a-fast] Running {len(fast_specs)} specs on 14 inits x 24y x {len(core_idx)} core leads...")
            t_1a = time.perf_counter()
            res_1a_fast = parallel_evaluate_exp_a(var, scale, fast_specs, inits_14, core_idx, all_years_24, mm_params, n_jobs=8)
            print(f"    Done in {time.perf_counter() - t_1a:.1f}s")

            # ---- 2. Stage 1a Heavy Methods M8-M10 (14 inits x 12 alt years per §7 line 616) ----
            heavy_specs = build_stage1a_heavy_specs(var)
            print(f"  [1a-heavy] Running {len(heavy_specs)} M8-M10 specs on 14 inits x 12 alt years...")
            t_1ah = time.perf_counter()
            res_1a_heavy = parallel_evaluate_exp_a(var, scale, heavy_specs, inits_14, core_idx, alt_years, mm_params, n_jobs=8)
            print(f"    Done in {time.perf_counter() - t_1ah:.1f}s")

            # Summarize Stage 1a on both 24y (fast) and 12y alt-years (all fast + heavy apples-to-apples!)
            s1a_fast_tbl = []
            for sp in fast_specs:
                df = res_1a_fast[sp.name]
                a24 = aggregate_losses_official(df, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=True)
                a12 = aggregate_losses_official(
                    df[df["source_year"].isin(alt_years)], "crps_all", "ref_crps_all", leads=core_leads, has_source_year=True
                )
                r24 = aggregate_losses_official(df, "rps_all", "ref_rps_all", leads=core_leads, has_source_year=True)
                s1a_fast_tbl.append(
                    {"name": sp.name, "method": sp.method_code, "crpss_24y": round(a24.skill, 4), "crpss_12y": round(a12.skill, 4), "rpss_24y": round(r24.skill, 4)}
                )
            for sp in heavy_specs:
                df = res_1a_heavy[sp.name]
                a12 = aggregate_losses_official(df, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=True)
                r12 = aggregate_losses_official(df, "rps_all", "ref_rps_all", leads=core_leads, has_source_year=True)
                s1a_fast_tbl.append(
                    {"name": sp.name, "method": sp.method_code, "crpss_24y": None, "crpss_12y": round(a12.skill, 4), "rpss_24y": round(r12.skill, 4)}
                )
            s1a_df = pd.DataFrame(s1a_fast_tbl).sort_values("crpss_12y", ascending=False)
            s1a_df.to_csv(scores_dir / f"stage1a_{tag}.csv", index=False)
            print("  [1a top 8 by 12y CRPSS]:")
            print(s1a_df.head(8).to_string(index=False))

            # ---- 3. Time-Split Validation A-T (trend decision, §4.2, §7 line 618) ----
            at_specs = (
                [
                    MethodSpec("M1_none", "M1", trend="none", member_matching="none"),
                    MethodSpec("M1_trend", "M1", trend="linear_detrend_restore", member_matching="none"),
                    MethodSpec("M5_dqm_trend", "M5", trend="linear_detrend_restore"),
                    MethodSpec("M7_52w_none", "M7", trend="none", spatial_pooling="regional_all", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual"}),
                    MethodSpec("M7_52w_trend", "M7", trend="linear_detrend_restore", spatial_pooling="regional_all", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual"}),
                    MethodSpec("M8_52w_none", "M8", trend="none", spatial_pooling="regional_all", coeff_window="trailing_52w"),
                    MethodSpec("M8_52w_trend", "M8", trend="linear_detrend_restore", spatial_pooling="regional_all", coeff_window="trailing_52w"),
                ]
                if var == "t15m"
                else [
                    MethodSpec("M1_none", "M1", trend="none", member_matching="none"),
                    MethodSpec("M3_none", "M3", trend="none", spatial_pooling="regional_all"),
                    MethodSpec("M7_52w_none", "M7", trend="none", spatial_pooling="regional_all", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual"}),
                    MethodSpec("M8_cemos_none", "M8", trend="none", spatial_pooling="regional_all", extra_kwargs={"prcp_family": "censored_normal"}),
                ]
            )
            print(f"  [A-T] Running time-split validation (12 extended30 inits, test 2017-2021)...")
            res_at, warm_df = evaluate_exp_at(ds, var, scale, at_specs, matching_params=mm_params)
            warm_df.to_parquet(scores_dir / f"exp_at_warming_{tag}.parquet", index=False)

            at_summary = {}
            for nm, adf in res_at.items():
                agg = aggregate_losses_official(adf, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=True)
                py_at = per_year_official_losses(adf, ["crps_all", "ref_crps_all"], core_leads)
                yrs_imp = int((py_at["crps_all"] < py_at["ref_crps_all"]).sum())
                at_summary[nm] = {
                    "crpss_at": round(agg.skill, 4),
                    "bias_at": round(float(adf[adf["lead"].isin(core_leads)]["bias_all"].mean()), 4),
                    "years_better_than_clim_of_5": yrs_imp,
                    "per_year_crpss": {
                        int(r.source_year): round(float(1.0 - r.crps_all / r.ref_crps_all), 4)
                        for r in py_at.itertuples(index=False)
                    },
                    "included_months": agg.included_months,
                }
            # Determine warming excess on core leads
            w_core = warm_df[warm_df["lead"].isin(core_leads)]
            w_by_yr = w_core.groupby("source_year")[["obs_warming", "model_warming", "excess_warming"]].mean()
            warming_summary = {
                "mean_obs_warming": round(float(w_by_yr["obs_warming"].mean()), 3),
                "mean_model_warming": round(float(w_by_yr["model_warming"].mean()), 3),
                "mean_excess_warming": round(float(w_by_yr["excess_warming"].mean()), 3),
                "se_excess_warming_5yr": round(float(w_by_yr["excess_warming"].std(ddof=1) / np.sqrt(len(w_by_yr))), 3),
                "by_year_excess": {int(y): round(float(v), 3) for y, v in w_by_yr["excess_warming"].items()},
            }
            print("  [A-T summary]:", {k: v["crpss_at"] for k, v in at_summary.items()})
            if var == "t15m":
                print("  [A-T warming 403-grid]:", warming_summary)

            # Decide trend option per §7 line 618: A and A-T must agree; if conflicting -> "none"
            chosen_trend = "none"
            if var == "t15m":
                a_m7_none = float(s1a_df.loc[s1a_df["name"] == "M7_reg_52w_reg", "crpss_24y"].iloc[0])
                a_m7_tr = float(s1a_df.loc[s1a_df["name"] == "M7_reg_52w_reg_trend", "crpss_24y"].iloc[0])
                at_m7_none = at_summary["M7_52w_none"]["crpss_at"]
                at_m7_tr = at_summary["M7_52w_trend"]["crpss_at"]
                if (a_m7_tr > a_m7_none) and (at_m7_tr > at_m7_none):
                    chosen_trend = "linear_detrend_restore"
                else:
                    chosen_trend = "none"
                print(f"  [Trend decision (§7)] A(none={a_m7_none:+.4f}, trend={a_m7_tr:+.4f}) vs A-T(none={at_m7_none:+.4f}, trend={at_m7_tr:+.4f}) -> {chosen_trend}")

            # ---- 4. Stage 1b Main Evaluation (157 inits 2023-2025 x 24 years = 3,768 cases, core leads) ----
            # Narrow to top candidates from each family + mandatory baselines (M0, M1, M5) + G2 comparison (§5.4, §7)
            all_specs_map = {s.name: s for s in fast_specs + heavy_specs}
            # Always include M0, M1_k0, M5_dqm/qm_k0, plus top fast & heavy candidates
            keep_names = ["M0_raw", "M1_k0", "M5_dqm_k0" if var == "t15m" else "M5_qm_k0"]
            # Pick best combination per method family from Stage 1a (respecting trend decision for non-M5)
            for mcode in ("M1", "M2", "M3", "M4", "M6", "M7", "M8"):
                sub_m = s1a_df[s1a_df["method"] == mcode]
                if var == "t15m" and chosen_trend == "none":
                    sub_m_f = sub_m[~sub_m["name"].str.contains("trend")]
                    if not sub_m_f.empty:
                        sub_m = sub_m_f
                if not sub_m.empty:
                    top_n = str(sub_m.iloc[0]["name"])
                    if top_n not in keep_names and not all_specs_map[top_n].symmetric_window:
                        keep_names.append(top_n)
                    # For M7 keep top 2 (e.g. regional_all vs gridwise or sn)
                    if mcode == "M7" and len(sub_m) > 1:
                        second_n = str(sub_m.iloc[1]["name"])
                        if second_n not in keep_names:
                            keep_names.append(second_n)

            # Gate M9 & M10 into Stage 1b only if competitive in Stage 1a (§5.2: M9 only if improves over best linear/EMOS)
            best_non_ml_12y = float(s1a_df[~s1a_df["method"].isin(["M9", "M10"])]["crpss_12y"].max())
            m9_12y = float(s1a_df.loc[s1a_df["method"] == "M9", "crpss_12y"].iloc[0])
            m10_12y = float(s1a_df.loc[s1a_df["method"] == "M10", "crpss_12y"].iloc[0])
            m9_advanced = m9_12y > best_non_ml_12y
            m10_advanced = m10_12y > best_non_ml_12y - 0.001
            print(f"  [Gate M9/M10] best_non_ml={best_non_ml_12y:+.4f}, M9={m9_12y:+.4f} (advance={m9_advanced}), M10={m10_12y:+.4f} (advance={m10_advanced})")
            if m9_advanced:
                keep_names.append("M9_lgbm_reg")
            if m10_advanced:
                keep_names.append("M10_combo_52w_reg" if var == "t15m" else "M10_combo_reg")

            s1b_specs = [all_specs_map[n] for n in keep_names]
            # Add G2 BCSD comparison specs (M1, M5, and Stage 1a top G1 method, §5.4 line 436)
            top_g1_name = str(s1a_df[~s1a_df["name"].str.contains("sym")].iloc[0]["name"])
            top_g1_sp = all_specs_map[top_g1_name]
            g2_specs = [
                MethodSpec("G2_M1_k0", "M1", trend="none", window_k=0, member_matching="none", path="G2"),
                MethodSpec("G2_M5_k0", "M5", trend="linear_detrend_restore" if var == "t15m" else "none", window_k=0, path="G2"),
                MethodSpec(
                    f"G2_{top_g1_sp.name}",
                    top_g1_sp.method_code,
                    trend=top_g1_sp.trend,
                    window_k=top_g1_sp.window_k,
                    spatial_pooling="regional_all" if top_g1_sp.spatial_pooling != "gridwise" else "gridwise",
                    coeff_window=top_g1_sp.coeff_window,
                    dequantize=top_g1_sp.dequantize,
                    path="G2",
                    extra_kwargs=top_g1_sp.extra_kwargs,
                ),
            ]
            # Deduplicate G2 names if top_g1 happened to be M1 or M5
            seen_g2 = set()
            g2_clean = []
            for gs in g2_specs:
                if gs.name not in seen_g2:
                    seen_g2.add(gs.name)
                    g2_clean.append(gs)

            # Run Stage 1b on ALL 157 inits x 24 years for G1 candidates (and G2 comparison!)
            # Note: M9/M10 on 157x24 if advanced; otherwise fast vectorized M0-M8 run in ~30-90s across 8 cores!
            all_1b_specs = s1b_specs + g2_clean
            print(f"  [1b-main] Running {len(all_1b_specs)} specs ({len(s1b_specs)} G1 + {len(g2_clean)} G2) on 157 inits x 24y x {len(core_idx)} core leads...")
            t_1b = time.perf_counter()
            res_1b = parallel_evaluate_exp_a(var, scale, all_1b_specs, inits_157, core_idx, all_years_24, mm_params, n_jobs=8)
            print(f"    Stage 1b done in {time.perf_counter() - t_1b:.1f}s")

            # Save Stage 1b raw per-case tables for auditability
            for nm, df in res_1b.items():
                df.to_parquet(scores_dir / f"stage1b_{tag}_{nm}.parquet", index=False)

            specs_1b_map = {s.name: s for s in all_1b_specs}
            sel = select_stage1b_candidate(res_1b, specs_1b_map, core_leads, rule)
            sel_tbl = pd.DataFrame(sel["summary_table"])
            sel_tbl.to_csv(scores_dir / f"stage1b_summary_{tag}.csv", index=False)

            print(f"  [1b RESULT {tag}] best={sel['best_by_crps']}, tie_set={sel['tie_set_vs_best']}")
            print(f"    -> PRIMARY = {sel['primary_candidate']}, BACKUP = {sel['backup_candidate']} (emp_sens_best={sel['emp_sensitivity_best']})")
            print(sel_tbl[["name", "path", "crpss_all", "crpss_emp_sens", "crpss_south", "crpss_north", "rpss_all", "area_mean_crpss"]].to_string(index=False))

            stage1_report[tag] = {
                "trend_decision": chosen_trend,
                "m9_advanced_to_1b": m9_advanced,
                "m10_advanced_to_1b": m10_advanced,
                "exp_at_summary": at_summary,
                "exp_at_warming_403": warming_summary,
                "stage1b_selection": sel,
                "elapsed_sec": round(time.perf_counter() - t_tag, 2),
            }
            locked_candidates[tag] = {
                "primary_name": sel["primary_candidate"],
                "primary_spec": sel["primary_spec"],
                "backup_name": sel["backup_candidate"],
                "backup_spec": sel["backup_spec"],
                "best_by_crps": sel["best_by_crps"],
                "tie_set": sel["tie_set_vs_best"],
                "trend_decision": chosen_trend,
                "exp_a_primary_vs_m1": sel["primary_vs_m1_exp_a"],
            }

    # Lock selection_rule.yaml BEFORE Experiment B runs (§7 item 3)!
    rule["status"] = "locked_pre_exp_b"
    rule["locked_candidates"] = locked_candidates
    sel_rule_path = Path(__file__).resolve().parents[1] / "configs" / "selection_rule.yaml"
    save_yaml(rule, sel_rule_path)
    rule_hash = sha256_file(sel_rule_path)

    stage1_report["selection_rule_sha256"] = rule_hash
    stage1_report["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    with (scores_dir / "p3_stage1_report.json").open("w", encoding="utf-8") as f:
        json.dump(stage1_report, f, indent=2, ensure_ascii=False)
    print(f"\n[P3 STAGE 1 COMPLETE] Locked selection_rule.yaml SHA-256 = {rule_hash} | Total {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
