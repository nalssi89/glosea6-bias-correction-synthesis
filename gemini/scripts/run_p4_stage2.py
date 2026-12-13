"""Run P4 Stage 2: Exp B adoption verification, Exp C cumulative/30y learning, Track S, ASOS checks (§4.3-4.4, §7)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ocp.config import load_experiment_config, load_selection_rule, save_yaml, sha256_file
from ocp.pipeline.datastore import OCPDataStore
from ocp.pipeline.runner import MethodSpec, evaluate_exp_b, evaluate_track_s_asos
from ocp.verify.aggregate import (
    aggregate_losses_official,
    benjamini_hochberg_fdr,
    bootstrap_paired_diff_exp_b,
    holm_bonferroni,
)


def _spec_from_dict(d: dict[str, Any], name_override: str | None = None) -> MethodSpec:
    return MethodSpec(
        name=name_override or d["name"],
        method_code=d["method_code"],
        trend=d.get("trend", "none"),
        window_k=int(d.get("window_k", 0)),
        symmetric_window=bool(d.get("symmetric_window", False)),
        spatial_pooling=d.get("spatial_pooling", "gridwise"),
        coeff_window=d.get("coeff_window", "none"),
        dequantize=bool(d.get("dequantize", False)),
        member_matching=d.get("member_matching", "default"),
        path=d.get("path", "G1"),
        extra_kwargs=d.get("extra_kwargs"),
    )


def _merge_paired(df_cand: pd.DataFrame, df_m1: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    keys = ["init", "lead", "valid_start", "valid_end", "regime"]
    a = df_cand[keys + cols].rename(columns={c: f"cand_{c}" for c in cols})
    b = df_m1[keys + cols].rename(columns={c: f"m1_{c}" for c in cols})
    return a.merge(b, on=keys, how="inner")


def run_stage2_gates(
    df_prim: pd.DataFrame,
    df_m1: pd.DataFrame,
    *,
    scale: str,
    core_leads: list[str],
    rule: dict[str, Any],
    primary_is_m1: bool,
) -> dict[str, Any]:
    """Execute pre-registered §7 Stage 2 adoption gates (Primary vs M1)."""
    if primary_is_m1:
        return {
            "adopted": True,
            "adopted_method": "M1",
            "lead_group_overrides": {},
            "note": "Primary candidate from Stage 1b is M1 itself; no Stage 2 gate required (§7).",
            "gates": {},
        }

    df_pair = _merge_paired(df_prim, df_m1, ["crps_all", "crps_south", "crps_north", "rps_all"])
    n_boot = int(rule["bootstrap"]["n_resamples"])
    ci_lvl = float(rule["bootstrap"]["ci_level"])
    seed = int(rule["bootstrap"]["seed"])
    blk = int(rule["bootstrap"]["exp_b_week_block_length"] if scale == "week" else rule["bootstrap"]["exp_b_mon_block_length"])
    delta_frac = float(rule["stage2_adoption"]["delta_fraction"])

    def _eval_gate(col: str, leads_use: list[str], *, require_superior: bool) -> dict[str, Any]:
        agg_m1 = aggregate_losses_official(df_pair, f"cand_{col}", f"m1_{col}", leads=leads_use, has_source_year=False)
        delta = delta_frac * agg_m1.ref_loss
        bt = bootstrap_paired_diff_exp_b(
            df_pair, f"cand_{col}", f"m1_{col}",
            leads=leads_use, scale=scale, block_length=blk, n_resamples=n_boot, ci_level=ci_lvl, seed=seed,
        )
        passed = bool(bt["ci_hi"] < 0.0) if require_superior else bool(bt["ci_hi"] <= delta)
        return {
            "leads": leads_use,
            "m1_mean_loss": round(agg_m1.ref_loss, 5),
            "delta": round(delta, 5),
            "mean_diff": round(bt["mean_diff"], 5),
            "ci_lo": round(bt["ci_lo"], 5),
            "ci_hi": round(bt["ci_hi"], 5),
            "se": round(bt["se"], 5),
            "p_value": round(bt["p_value"], 4),
            "passed": passed,
        }

    gates = {
        "superiority_primary_crps": _eval_gate("crps_all", core_leads, require_superior=True),
        "non_inferiority_south_crps": _eval_gate("crps_south", core_leads, require_superior=False),
        "non_inferiority_north_crps": _eval_gate("crps_north", core_leads, require_superior=False),
        "non_inferiority_secondary_rps": _eval_gate("rps_all", core_leads, require_superior=False),
    }

    core_passed = all(gates[k]["passed"] for k in gates)
    lead_overrides: dict[str, str] = {}
    if scale == "week":
        gates["non_inferiority_w01_02_crps"] = _eval_gate("crps_all", ["W01", "W02"], require_superior=False)
        gates["non_inferiority_w07_08_crps"] = _eval_gate("crps_all", ["W07", "W08"], require_superior=False)
        if core_passed:
            if not gates["non_inferiority_w01_02_crps"]["passed"]:
                lead_overrides["W01-W02"] = "M1"
            if not gates["non_inferiority_w07_08_crps"]["passed"]:
                lead_overrides["W07-W08"] = "M1"

    # Block-length sensitivity on primary CRPS difference (§4.3)
    sens_blocks = [2, 4, 6] if scale == "week" else [1, 2, 3]
    blk_sens = {}
    for bl in sens_blocks:
        bt_s = bootstrap_paired_diff_exp_b(
            df_pair, "cand_crps_all", "m1_crps_all",
            leads=core_leads, scale=scale, block_length=bl, n_resamples=n_boot, ci_level=ci_lvl, seed=seed,
        )
        blk_sens[f"L={bl}"] = {
            "mean_diff": round(bt_s["mean_diff"], 5),
            "ci_lo": round(bt_s["ci_lo"], 5),
            "ci_hi": round(bt_s["ci_hi"], 5),
            "passed_sup": bool(bt_s["ci_hi"] < 0.0),
        }

    return {
        "adopted": core_passed,
        "lead_group_overrides": lead_overrides,
        "gates": gates,
        "block_length_sensitivity": blk_sens,
    }


def _summarize_exp_b_df(
    df: pd.DataFrame,
    trend_clim_df: pd.DataFrame,
    *,
    var: str,
    scale: str,
    core_leads: list[str],
) -> dict[str, Any]:
    a_c = aggregate_losses_official(df, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=False)
    a_s = aggregate_losses_official(df, "crps_south", "ref_crps_south", leads=core_leads, has_source_year=False)
    a_n = aggregate_losses_official(df, "crps_north", "ref_crps_north", leads=core_leads, has_source_year=False)
    a_r = aggregate_losses_official(df, "rps_all", "ref_rps_all", leads=core_leads, has_source_year=False)
    a_dt = aggregate_losses_official(df, "crps_all", "ref_crps_dt_all", leads=core_leads, has_source_year=False)
    a_rdt = aggregate_losses_official(df, "pred_rps_dt_all", "ref_rps_dt_all", leads=core_leads, has_source_year=False)
    a_am = aggregate_losses_official(df, "area_mean_crps", "area_mean_ref_crps", leads=core_leads, has_source_year=False)
    a_tc = aggregate_losses_official(trend_clim_df, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=False)
    a_bn = aggregate_losses_official(df, "bs_bn_all", "ref_bs_bn_all", leads=core_leads, has_source_year=False)
    a_an = aggregate_losses_official(df, "bs_an_all", "ref_bs_an_all", leads=core_leads, has_source_year=False)

    sub_c = df[df["lead"].isin(core_leads)]
    rmse = float(np.sqrt(sub_c["mse_all"].mean()))
    msss = float(1.0 - sub_c["mse_all"].mean() / max(sub_c["ref_mse_all"].mean(), 1e-12))

    # By regime stratification (§4.3)
    by_regime = {}
    for reg in ("early", "main", "extended30"):
        sr = df[df["regime"] == reg]
        if not sr.empty:
            ar = aggregate_losses_official(sr, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=False)
            by_regime[reg] = {
                "n_cases": ar.n_cases,
                "crpss": round(ar.skill, 4),
                "included_months": ar.included_months,
            }

    # By lead group
    by_lead_group = {}
    l_groups = {"W01-02": ["W01", "W02"], "W03-06": ["W03", "W04", "W05", "W06"], "W07-08": ["W07", "W08"]} if scale == "week" else {"M01-03": ["M01", "M02", "M03"]}
    for gname, glds in l_groups.items():
        ag = aggregate_losses_official(df, "crps_all", "ref_crps_all", leads=glds, has_source_year=False)
        ag_r = aggregate_losses_official(df, "rps_all", "ref_rps_all", leads=glds, has_source_year=False)
        ag_tc = aggregate_losses_official(trend_clim_df, "crps_all", "ref_crps_all", leads=glds, has_source_year=False)
        by_lead_group[gname] = {
            "crpss": round(ag.skill, 4),
            "rpss": round(ag_r.skill, 4),
            "trend_clim_crpss": round(ag_tc.skill, 4),
            "worse_than_trend_clim": bool(ag.skill < ag_tc.skill),
        }

    # Dry (Nov-Mar) vs Wet (Jun-Sep) stratification for precipitation (§5.3)
    season_strat = {}
    if var == "prcp":
        m_col = df["valid_start"].astype(str).str.slice(4, 6).astype(int)
        for sname, months in (("dry_NDJFM", [11, 12, 1, 2, 3]), ("wet_JJAS", [6, 7, 8, 9])):
            ss = df[m_col.isin(months)]
            as_ = aggregate_losses_official(ss, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=False)
            season_strat[sname] = {
                "crpss": round(as_.skill, 4),
                "pinball_p90": round(float(ss[ss["lead"].isin(core_leads)]["pinball_p90_all"].mean()), 4),
                "dry_bias_1mm": round(float(ss[ss["lead"].isin(core_leads)]["dry_bias_1mm_all"].mean()), 4),
            }

    # Jeju & edge diagnostics (§3.3)
    a_jeju = aggregate_losses_official(df, "crps_jeju", "ref_crps_all", leads=core_leads, has_source_year=False)
    a_edge = aggregate_losses_official(df, "crps_edge", "ref_crps_all", leads=core_leads, has_source_year=False)

    return {
        "crps_all": round(a_c.pred_loss, 5),
        "ref_crps_all": round(a_c.ref_loss, 5),
        "crpss_all": round(a_c.skill, 4),
        "simple_crpss_all": round(a_c.simple_skill, 4),
        "crpss_south": round(a_s.skill, 4),
        "crpss_north": round(a_n.skill, 4),
        "crpss_detrended_clim": round(a_dt.skill, 4),
        "trend_clim_aux_crpss": round(a_tc.skill, 4),
        "rpss_all": round(a_r.skill, 4),
        "rpss_detrended_clim": round(a_rdt.skill, 4),
        "bss_bn": round(a_bn.skill, 4),
        "bss_an": round(a_an.skill, 4),
        "area_mean_crpss": round(a_am.skill, 4),
        "bias_all": round(float(sub_c["bias_all"].mean()), 4),
        "mae_all": round(float(sub_c["mae_all"].mean()), 4),
        "rmse_all": round(rmse, 4),
        "msss_all": round(msss, 4),
        "median_spread_clim_ratio": round(float(sub_c["area_mean_spread_clim_ratio"].median()), 3),
        "spread_warn_pct": round(100.0 * float(sub_c["spread_warning_gt_1_2"].mean()), 1),
        "n_cases": a_c.n_cases,
        "n_unique_targets": a_c.n_unique_targets,
        "n_fallback_total": int(sub_c["n_fallback"].sum()),
        "crps_jeju_mean": round(a_jeju.pred_loss, 5),
        "crps_edge_mean": round(a_edge.pred_loss, 5),
        "by_regime": by_regime,
        "by_lead_group": by_lead_group,
        "prcp_season_strat": season_strat,
    }


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_experiment_config()
    rule_path = Path(__file__).resolve().parents[1] / "configs" / "selection_rule.yaml"
    rule = load_selection_rule(rule_path)
    assert rule.get("status") == "locked_pre_exp_b", "Run scripts/run_p3_stage1.py first to lock selection_rule.yaml!"
    rule_hash = sha256_file(rule_path)

    ds = OCPDataStore()
    scores_dir = ds.paths["scores_dir"]
    stage2_report: dict[str, Any] = {"selection_rule_sha256": rule_hash, "targets": {}}
    operational_cfg: dict[str, Any] = {
        "selection_rule_sha256": rule_hash,
        "operational_path": "G1",
        "delay_days": int(cfg["data"]["era5_ingest_delay_days"]),
        "targets": {},
    }

    inits_218 = [i for i in ds.all_inits if i < "20260511"]
    inits_12 = [i for i in ds.all_inits if i >= "20260511"]
    assert len(inits_218) == 218 and len(inits_12) == 12

    for var in ("t15m", "prcp"):
        for scale in ("week", "mon"):
            tag = f"{var}_{scale}"
            core_leads = cfg["data"]["core_leads"][scale]
            locked = rule["locked_candidates"][tag]
            prim_spec = _spec_from_dict(locked["primary_spec"], name_override="PRIMARY")
            back_spec = _spec_from_dict(locked["backup_spec"], name_override="BACKUP_expl")
            primary_is_m1 = prim_spec.method_code == "M1" and prim_spec.window_k == 0 and prim_spec.trend == "none"

            print(f"\n==================== [P4 Stage 2: {tag} | Primary={locked['primary_name']}] ====================")
            t_tag = time.perf_counter()
            mm_params = ds.compute_causal_matching_params(var, scale, allow_cross_20260511=True)

            # Build Experiment B specs: M0, M1, M5, PRIMARY + exploratory (BACKUP, PRIMARY_nomatch, G2_PRIMARY)
            specs_b = [
                MethodSpec("M0_raw", "M0", member_matching="none"),
                MethodSpec("M1_k0", "M1", trend="none", window_k=0, member_matching="none"),
                MethodSpec("M5_fair", "M5", trend="linear_detrend_restore" if var == "t15m" else "none", window_k=0),
                prim_spec,
                back_spec,
                _spec_from_dict({**locked["primary_spec"], "member_matching": "none"}, name_override="PRIMARY_nomatch_expl"),
                _spec_from_dict(
                    {
                        **locked["primary_spec"],
                        "path": "G2",
                        "spatial_pooling": "regional_all" if prim_spec.spatial_pooling != "gridwise" else "gridwise",
                    },
                    name_override="G2_PRIMARY_expl",
                ),
            ]

            print(f"  [Exp B] Evaluating {len(specs_b)} specs over all 230 FCSTs (common 24y fixed)...")
            t_b = time.perf_counter()
            res_b = evaluate_exp_b(
                ds, var, scale, specs_b,
                inits=ds.all_inits, max_hcst_year=2016, allow_cross_20260511=True,
                matching_params=mm_params,
                collect_grid_diagnostics=True,
                collect_prob_comparison=True,
                collect_spatial_control=True,
            )
            print(f"    Exp B done in {time.perf_counter() - t_b:.1f}s")

            # Save Exp B detailed tables & grid maps
            b_summaries = {}
            for nm, df in res_b["scores"].items():
                df.to_parquet(scores_dir / f"exp_b_{tag}_{nm}.parquet", index=False)
                b_summaries[nm] = _summarize_exp_b_df(df, res_b["trend_clim"], var=var, scale=scale, core_leads=core_leads)

            # Save per-grid arrays for maps (M0, M1, M5, PRIMARY)
            gstats = res_b["grid_stats"]
            np.savez_compressed(
                scores_dir / f"exp_b_grid_maps_{tag}.npz",
                **{f"{nm}_{k}": v for nm, d in gstats.items() for k, v in d.items()},
            )

            # ---- Stage 2 Adoption Gate (Primary vs M1) ----
            gate_res = run_stage2_gates(
                res_b["scores"]["PRIMARY"],
                res_b["scores"]["M1_k0"],
                scale=scale,
                core_leads=core_leads,
                rule=rule,
                primary_is_m1=primary_is_m1,
            )
            adopted_spec = prim_spec if gate_res["adopted"] else MethodSpec("M1_k0", "M1", member_matching="none")
            adopted_label = locked["primary_name"] if gate_res["adopted"] else "M1_k0 (fallback)"
            print(f"  [STAGE 2 GATE {tag}] adopted={gate_res['adopted']} -> {adopted_label} | overrides={gate_res['lead_group_overrides']}")
            for gn, gv in gate_res["gates"].items():
                print(f"    {gn:32s}: diff={gv['mean_diff']:+.5f} [{gv['ci_lo']:+.5f}, {gv['ci_hi']:+.5f}] (delta={gv['delta']:.5f}) -> {'PASS' if gv['passed'] else 'FAIL'}")

            # Exploratory Holm-Bonferroni multiple comparison vs M1 (§7 line 647)
            expl_names = ["M5_fair", "BACKUP_expl", "PRIMARY_nomatch_expl", "G2_PRIMARY_expl"]
            expl_pvals = []
            expl_tests = {}
            blk = int(rule["bootstrap"]["exp_b_week_block_length"] if scale == "week" else rule["bootstrap"]["exp_b_mon_block_length"])
            for en in expl_names:
                pm = _merge_paired(res_b["scores"][en], res_b["scores"]["M1_k0"], ["crps_all"])
                bt = bootstrap_paired_diff_exp_b(
                    pm, "cand_crps_all", "m1_crps_all", leads=core_leads, scale=scale, block_length=blk,
                    n_resamples=int(rule["bootstrap"]["n_resamples"]), ci_level=float(rule["bootstrap"]["ci_level"]),
                    seed=int(rule["bootstrap"]["seed"]),
                )
                expl_tests[en] = bt
                expl_pvals.append(bt["p_value"])
            holm_adj = holm_bonferroni(expl_pvals)
            for en, padj in zip(expl_names, holm_adj):
                expl_tests[en]["p_holm"] = round(float(padj), 4)

            # Spatial consistency summary (§5.4)
            sp_df = res_b["spatial_control"]
            sp_summary = {}
            for nm, grp in sp_df.groupby("method"):
                intact_rmse = float(np.sqrt(grp["intact_am_err_sq"].mean()))
                sp_summary[str(nm)] = {
                    "intact_am_crps": round(float(grp["intact_am_crps"].mean()), 4),
                    "shuffled_am_crps": round(float(grp["shuffled_am_crps"].mean()), 4),
                    "intact_am_std": round(float(grp["intact_am_std"].mean()), 4),
                    "shuffled_am_std": round(float(grp["shuffled_am_std"].mean()), 4),
                    "intact_spread_error_ratio": round(float(grp["intact_am_std"].mean() / max(intact_rmse, 1e-9)), 3),
                    "intact_neighbor_diff_std": round(float(grp["intact_neighbor_diff_std"].mean()), 4),
                    "shuffled_neighbor_diff_std": round(float(grp["shuffled_neighbor_diff_std"].mean()), 4),
                    "mean_pattern_corr": round(float(grp["pattern_corr"].mean()), 4),
                }

            # ASOS independent station check of G1 grid outputs (§3.3)
            asos_df = res_b["asos_check"]
            asos_ind_summary = {}
            for nm, grp in asos_df.groupby("method"):
                a66 = aggregate_losses_official(grp, "crps_asos66", "ref_crps_asos66", leads=core_leads, has_source_year=False)
                a62 = aggregate_losses_official(grp, "crps_inland62", "ref_crps_inland62", leads=core_leads, has_source_year=False)
                a4 = aggregate_losses_official(grp, "crps_jeju4", "ref_crps_jeju4", leads=core_leads, has_source_year=False)
                asos_ind_summary[str(nm)] = {
                    "crpss_asos66": round(a66.skill, 4),
                    "crpss_inland62": round(a62.skill, 4),
                    "crpss_jeju4": round(a4.skill, 4),
                    "bias_asos66": round(float(grp["bias_asos66"].mean()), 4),
                    "mae_asos66": round(float(grp["mae_asos66"].mean()), 4),
                }

            # ---- Experiment C: Operational Cumulative Learning & 30y Comparison (§4.4 + GPT v4.6 §2) ----
            print(f"  [Exp C] Running 30y vs 24y (12 inits) & cumulative learning (218 inits) on adopted method...")
            t_c = time.perf_counter()
            ad_spec_c = MethodSpec(**{**adopted_spec.__dict__, "name": "ADOPTED"})

            # 1. Last 12 issues: 24y fixed, 30y fixed (matched prior 52w/matching state), 30y fixed (2026-05-11 cut), 30y cumulative
            c12_24 = evaluate_exp_b(
                ds, var, scale, [ad_spec_c], inits=inits_12, max_hcst_year=2016,
                allow_cross_20260511=True, matching_params=mm_params,
            )["scores"]["ADOPTED"]
            c12_30_matched = evaluate_exp_b(
                ds, var, scale, [ad_spec_c], inits=inits_12, max_hcst_year=2022,
                allow_cross_20260511=True, matching_params=mm_params,
            )["scores"]["ADOPTED"]
            mm_params_cut = ds.compute_causal_matching_params(var, scale, allow_cross_20260511=False)
            c12_30_cut = evaluate_exp_b(
                ds, var, scale, [ad_spec_c], inits=inits_12, max_hcst_year=2022,
                allow_cross_20260511=False, matching_params=mm_params_cut,
            )["scores"]["ADOPTED"]
            c12_30_cum = evaluate_exp_b(
                ds, var, scale, [ad_spec_c], inits=inits_12, max_hcst_year=2022,
                allow_cross_20260511=True, matching_params=mm_params,
                exp_c_mode="cumulative_equal", delay_days=int(cfg["experiments"]["exp_c"]["delay_days"]),
            )["scores"]["ADOPTED"]

            l12_24 = aggregate_losses_official(c12_24, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=False)
            l12_30m = aggregate_losses_official(c12_30_matched, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=False)
            l12_30c = aggregate_losses_official(c12_30_cut, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=False)
            l12_30cum = aggregate_losses_official(c12_30_cum, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=False)

            # §7 line 632 guardrail: operational default for extended30 is 30y fixed unless > delta worse than 24y fixed
            delta_12 = float(rule["stage2_adoption"]["delta_fraction"]) * l12_24.pred_loss
            keep_30y = bool((l12_30m.pred_loss - l12_24.pred_loss) <= delta_12)

            # 2. Earlier 218 issues: 24y fixed vs 24y cumulative (+ EWMA & recent_clim_update for t15m)
            c218_fix = res_b["scores"]["PRIMARY" if gate_res["adopted"] else "M1_k0"]
            c218_fix = c218_fix[c218_fix["init"].isin(inits_218)].copy()
            c218_cum = evaluate_exp_b(
                ds, var, scale, [ad_spec_c], inits=inits_218, max_hcst_year=2016,
                allow_cross_20260511=True, matching_params=mm_params,
                exp_c_mode="cumulative_equal", delay_days=int(cfg["experiments"]["exp_c"]["delay_days"]),
            )["scores"]["ADOPTED"]

            pm_c218 = _merge_paired(c218_cum, c218_fix, ["crps_all"])
            bt_c218 = bootstrap_paired_diff_exp_b(
                pm_c218, "cand_crps_all", "m1_crps_all", leads=core_leads, scale=scale, block_length=blk,
                n_resamples=int(rule["bootstrap"]["n_resamples"]), ci_level=float(rule["bootstrap"]["ci_level"]),
                seed=int(rule["bootstrap"]["seed"]),
            )
            adopt_cumulative = bool(bt_c218["ci_hi"] < 0.0)

            exp_c_extra = {}
            if var == "t15m":
                for emode in ("ewma_bias", "recent_clim_update"):
                    ce_df = evaluate_exp_b(
                        ds, var, scale, [ad_spec_c], inits=inits_218, max_hcst_year=2016,
                        allow_cross_20260511=True, matching_params=mm_params,
                        exp_c_mode=emode, delay_days=int(cfg["experiments"]["exp_c"]["delay_days"]),
                    )["scores"]["ADOPTED"]
                    ae = aggregate_losses_official(ce_df, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=False)
                    pm_e = _merge_paired(ce_df, c218_fix, ["crps_all"])
                    bt_e = bootstrap_paired_diff_exp_b(
                        pm_e, "cand_crps_all", "m1_crps_all", leads=core_leads, scale=scale, block_length=blk,
                        n_resamples=int(rule["bootstrap"]["n_resamples"]), ci_level=float(rule["bootstrap"]["ci_level"]),
                        seed=int(rule["bootstrap"]["seed"]),
                    )
                    exp_c_extra[emode] = {
                        "crpss": round(ae.skill, 4),
                        "diff_vs_fixed": round(bt_e["mean_diff"], 5),
                        "ci_lo": round(bt_e["ci_lo"], 5),
                        "ci_hi": round(bt_e["ci_hi"], 5),
                        "better": bool(bt_e["ci_hi"] < 0.0),
                    }

            l218_fix = aggregate_losses_official(c218_fix, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=False)
            l218_cum = aggregate_losses_official(c218_cum, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=False)
            exp_c_summary = {
                "last12_24y_fixed_crpss": round(l12_24.skill, 4),
                "last12_30y_fixed_matched_crpss": round(l12_30m.skill, 4),
                "last12_30y_fixed_cut_crpss": round(l12_30c.skill, 4),
                "last12_30y_cumulative_crpss": round(l12_30cum.skill, 4),
                "last12_30y_minus_24y_loss": round(l12_30m.pred_loss - l12_24.pred_loss, 5),
                "last12_delta_5pct": round(delta_12, 5),
                "operational_use_30y_when_available": keep_30y,
                "first218_24y_fixed_crpss": round(l218_fix.skill, 4),
                "first218_24y_cumulative_crpss": round(l218_cum.skill, 4),
                "first218_cum_vs_fixed_ci": [round(bt_c218["ci_lo"], 5), round(bt_c218["ci_hi"], 5)],
                "operational_use_cumulative": adopt_cumulative,
                "t15m_extra_c_options": exp_c_extra,
            }
            print(f"    Exp C done in {time.perf_counter() - t_c:.1f}s | 30y_keep={keep_30y}, cum_adopt={adopt_cumulative}")

            # ---- Track S: KMA 62-station area-mean & 66 individual ASOS stations (§3.2-3.3) ----
            print(f"  [Track S] Running ASOS KMA62 & 66-station auxiliary comparison (M0, M1, M5, PRIMARY)...")
            t_s = time.perf_counter()
            track_s_specs = [
                MethodSpec("M0_raw", "M0", member_matching="none"),
                MethodSpec("M1_k0", "M1", trend="none", window_k=0, member_matching="none"),
                MethodSpec("M5_fair", "M5", trend="linear_detrend_restore" if var == "t15m" else "none", window_k=0),
                prim_spec,
            ]
            res_s = evaluate_track_s_asos(ds, var, scale, track_s_specs, matching_params=mm_params)
            track_s_summary = {}
            for nm in ("M0_raw", "M1_k0", "M5_fair", "PRIMARY"):
                ak = aggregate_losses_official(res_s["kma62"][nm], "crps", "ref_crps", leads=core_leads, has_source_year=False)
                akr = aggregate_losses_official(res_s["kma62"][nm], "rps", "ref_rps", leads=core_leads, has_source_year=False)
                a62 = aggregate_losses_official(res_s["stations66"][nm], "crps_inland62", "ref_crps_inland62", leads=core_leads, has_source_year=False)
                a4 = aggregate_losses_official(res_s["stations66"][nm], "crps_jeju4", "ref_crps_jeju4", leads=core_leads, has_source_year=False)
                track_s_summary[nm] = {
                    "kma62_crpss": round(ak.skill, 4),
                    "kma62_rpss": round(akr.skill, 4),
                    "kma62_bias": round(float(res_s["kma62"][nm][res_s["kma62"][nm]["lead"].isin(core_leads)]["bias"].mean()), 4),
                    "stations_inland62_crpss": round(a62.skill, 4),
                    "stations_jeju4_crpss": round(a4.skill, 4),
                }
                res_s["kma62"][nm].to_parquet(scores_dir / f"track_s_kma62_{tag}_{nm}.parquet", index=False)
            print(f"    Track S done in {time.perf_counter() - t_s:.1f}s | KMA62 CRPSS: " +
                  ", ".join(f"{k}={v['kma62_crpss']:+.4f}" for k, v in track_s_summary.items()))

            stage2_report["targets"][tag] = {
                "locked_primary_name": locked["primary_name"],
                "locked_backup_name": locked["backup_name"],
                "adopted_label": adopted_label,
                "stage2_gate": gate_res,
                "exp_b_summaries": b_summaries,
                "exploratory_holm_vs_m1": expl_tests,
                "spatial_consistency": sp_summary,
                "prob_comparison": res_b["prob_comparison"],
                "asos_independent_check_on_g1": asos_ind_summary,
                "exp_c_summary": exp_c_summary,
                "track_s_summary": track_s_summary,
                "elapsed_sec": round(time.perf_counter() - t_tag, 2),
            }

            operational_cfg["targets"][tag] = {
                "adopted_label": adopted_label,
                "spec": adopted_spec.__dict__,
                "lead_group_overrides": gate_res["lead_group_overrides"],
                "use_30y_when_available": keep_30y,
                "use_cumulative": adopt_cumulative,
            }

    stage2_report["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    with (scores_dir / "p4_stage2_report.json").open("w", encoding="utf-8") as f:
        json.dump(stage2_report, f, indent=2, ensure_ascii=False)
    save_yaml(operational_cfg, Path(__file__).resolve().parents[1] / "configs" / "operational.yaml")
    print(f"\n[P4 STAGE 2 COMPLETE] Saved configs/operational.yaml & results/scores/p4_stage2_report.json | Total {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
