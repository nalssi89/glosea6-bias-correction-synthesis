"""Exploratory all-method (M0–M10, incl. M6 QDM) Experiment B benchmark & side-by-side visualizations.

NOTE: Strictly exploratory post-hoc comparison for visualization and user inspection.
Does NOT alter pre-registered Stage 2 adoption decisions in configs/operational.yaml (§7).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_ocp")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ocp.config import load_experiment_config
from ocp.pipeline.datastore import OCPDataStore
from ocp.pipeline.runner import MethodSpec, evaluate_exp_b
from ocp.verify.aggregate import aggregate_losses_official

plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False

METHOD_META = {
    "M0": ("M0 RAW", "원시 예측장 (쌍선형 보간만 적용)"),
    "M1": ("M1 평균편차", "평균편차 보정 (기온 가산 / 강수 승산)"),
    "M2": ("M2 MVA", "평균·분산 보정 (강수 sqrt 변환)"),
    "M3": ("M3 EQM", "경험적 분위사상 (건조빈도·꼬리 외삽)"),
    "M4": ("M4 모수QM", "모수 분위사상 (기온 정규 / 강수 Hurdle-Gamma)"),
    "M5": ("M5 DQM/QM", "Pre_Task 공정 재정의 (기온 Gaussian DQM / 강수 QM)"),
    "M6": ("M6 QDM", "분위 델타 사상 (Cannon 2015, 인과 F_{m,p})"),
    "M7": ("M7 회귀", "앙상블평균 회귀 + 잔차 산포 (52주 계수 풀링)"),
    "M8": ("M8 EMOS/CSGD", "CRPS 최소화 분포회귀 (기온 NGR / 강수 검열정규·CSGD)"),
    "M9": ("M9 LightGBM", "기계학습 분위회귀 (LightGBM Quantile)"),
    "M10": ("M10 결합", "중첩 CV 가중 분위 결합 (M1+M3/M7+M8)"),
}


def build_all_method_specs(var: str) -> list[MethodSpec]:
    """Representative best-in-family spec for each of M0–M10 (using Stage 1a/1b best options)."""
    if var == "t15m":
        return [
            MethodSpec("M0", "M0", member_matching="none"),
            MethodSpec("M1", "M1", trend="none", window_k=0, member_matching="none"),
            MethodSpec("M2", "M2", trend="none", window_k=0, spatial_pooling="gridwise"),
            MethodSpec("M3", "M3", trend="none", window_k=2, spatial_pooling="regional_all"),
            MethodSpec("M4", "M4", trend="none", window_k=0, spatial_pooling="gridwise"),
            MethodSpec("M5", "M5", trend="linear_detrend_restore", window_k=0, spatial_pooling="gridwise"),
            MethodSpec("M6", "M6", trend="none", window_k=0, spatial_pooling="gridwise"),
            MethodSpec("M7", "M7", trend="none", window_k=0, spatial_pooling="regional_sn", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual"}),
            MethodSpec("M8", "M8", trend="none", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w"),
            MethodSpec("M9", "M9", trend="none", window_k=0, spatial_pooling="regional_all"),
            MethodSpec("M10", "M10", trend="none", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w"),
        ]
    return [
        MethodSpec("M0", "M0", member_matching="none"),
        MethodSpec("M1", "M1", window_k=0, member_matching="none"),
        MethodSpec("M2", "M2", window_k=0, spatial_pooling="gridwise", extra_kwargs={"prcp_transform": "sqrt"}),
        MethodSpec("M3", "M3", window_k=2, spatial_pooling="regional_all", dequantize=False),
        MethodSpec("M4", "M4", window_k=2, spatial_pooling="regional_all", dequantize=True),
        MethodSpec("M5", "M5", window_k=0, spatial_pooling="gridwise"),
        MethodSpec("M6", "M6", window_k=0, spatial_pooling="gridwise", dequantize=True),
        MethodSpec("M7", "M7", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w", extra_kwargs={"variant": "reg_residual", "prcp_transform": "sqrt"}),
        MethodSpec("M8_cemos", "M8", window_k=0, spatial_pooling="regional_all", extra_kwargs={"prcp_family": "censored_normal"}),
        MethodSpec("M8", "M8", window_k=0, spatial_pooling="regional_all", extra_kwargs={"prcp_family": "csgd"}),
        MethodSpec("M9", "M9", window_k=0, spatial_pooling="regional_all"),
        MethodSpec("M10", "M10", window_k=0, spatial_pooling="regional_all", coeff_window="trailing_52w"),
    ]


def _run_exp_b_chunk(var: str, scale: str, specs: list[MethodSpec], inits_chunk: list[str], mm_params: dict) -> dict[str, pd.DataFrame]:
    ds = OCPDataStore()
    res = evaluate_exp_b(
        ds, var, scale, specs,
        inits=inits_chunk, max_hcst_year=2016, allow_cross_20260511=True,
        matching_params=mm_params,
    )
    return res["scores"]


def run_all_methods_exp_b() -> pd.DataFrame:
    cfg = load_experiment_config()
    ds = OCPDataStore()
    scores_dir = ds.paths["scores_dir"]
    rows = []

    for var in ("t15m", "prcp"):
        for scale in ("week", "mon"):
            tag = f"{var}_{scale}"
            core_leads = cfg["data"]["core_leads"][scale]
            specs = build_all_method_specs(var)
            mm_params = ds.compute_causal_matching_params(var, scale, allow_cross_20260511=True)

            t0 = time.perf_counter()
            chunks = [list(c) for c in np.array_split(ds.all_inits, 8) if len(c) > 0]
            parts = Parallel(n_jobs=len(chunks), prefer="processes")(
                delayed(_run_exp_b_chunk)(var, scale, specs, ch, mm_params) for ch in chunks
            )
            print(f"  [Exp B all M0-M10: {tag}] done in {time.perf_counter() - t0:.1f}s")

            # Load Stage 1a & Stage 1b scores for comparison
            df1a = pd.read_csv(scores_dir / f"stage1a_{tag}.csv")
            df1b = pd.read_csv(scores_dir / f"stage1b_summary_{tag}.csv")
            g1b = df1b[df1b["path"] == "G1"]

            for sp in specs:
                df_b = pd.concat([p[sp.name] for p in parts], ignore_index=True)
                ac = aggregate_losses_official(df_b, "crps_all", "ref_crps_all", leads=core_leads, has_source_year=False)
                ar = aggregate_losses_official(df_b, "rps_all", "ref_rps_all", leads=core_leads, has_source_year=False)
                as_ = aggregate_losses_official(df_b, "crps_south", "ref_crps_south", leads=core_leads, has_source_year=False)
                an = aggregate_losses_official(df_b, "crps_north", "ref_crps_north", leads=core_leads, has_source_year=False)
                sub_c = df_b[df_b["lead"].isin(core_leads)]

                # Lookup best Exp A score for this method code (Stage 1b if present, else Stage 1a 12y)
                mcode = sp.method_code
                if sp.name == "M8_cemos":
                    s1a_m = df1a[df1a["name"].str.contains("cemos")]
                    exp_a_val = float(s1a_m["crpss_12y"].max()) if not s1a_m.empty else np.nan
                    exp_a_src = "Stage1a_12y"
                else:
                    s1b_m = g1b[g1b["method_code"] == mcode]
                    if not s1b_m.empty:
                        exp_a_val = float(s1b_m["crpss_all"].max())
                        exp_a_src = "Stage1b_157x24y"
                    else:
                        s1a_m = df1a[df1a["method"] == mcode]
                        exp_a_val = float(s1a_m["crpss_12y"].max()) if not s1a_m.empty else np.nan
                        exp_a_src = "Stage1a_12y"

                rows.append(
                    {
                        "target": tag,
                        "var": var,
                        "scale": scale,
                        "spec_id": sp.name,
                        "method_code": mcode,
                        "label": "M8 검열EMOS" if sp.name == "M8_cemos" else ("M8 CSGD" if (var == "prcp" and sp.name == "M8") else METHOD_META[mcode][0]),
                        "exp_a_crpss": round(exp_a_val, 4) if np.isfinite(exp_a_val) else np.nan,
                        "exp_a_source": exp_a_src,
                        "exp_b_crpss": round(ac.skill, 4),
                        "exp_b_rpss": round(ar.skill, 4),
                        "exp_b_crpss_south": round(as_.skill, 4),
                        "exp_b_crpss_north": round(an.skill, 4),
                        "exp_b_bias": round(float(sub_c["bias_all"].mean()), 4),
                        "exp_b_mae": round(float(sub_c["mae_all"].mean()), 4),
                        "exp_b_spread_ratio": round(float(sub_c["area_mean_spread_clim_ratio"].median()), 3),
                    }
                )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(scores_dir / "all_methods_m0_m10_comparison.csv", index=False)
    return out_df


def plot_all_methods_visualizations(df: pd.DataFrame, charts_dir: Path) -> None:
    """Create crisp 2x2 matplotlib ranked comparison (Exp A & Exp B) + ztd-charts Exp B summary."""
    t_titles = {
        "t15m_week": "기온 · 주별 (W03–W06)",
        "t15m_mon": "기온 · 월별 (M01–M03)",
        "prcp_week": "강수 · 주별 (W03–W06)",
        "prcp_mon": "강수 · 월별 (M01–M03)",
    }

    # --- Chart 09: 2x2 All-Method (M0-M10) Horizontal Paired Comparison (Exp B CRPSS + RPSS + Exp A) ---
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), constrained_layout=True)
    fig.suptitle("전체 편의보정 기법(M0–M10, QDM 포함) 403격자 성능 비교 — 실험 B(230회 독립검증) vs 실험 A(교차검증)", fontsize=14, fontweight="bold")

    for ax, (tag, title) in zip(axes.ravel(), t_titles.items()):
        sub = df[df["target"] == tag].copy()
        # Sort by Experiment B CRPSS descending (best at top)
        sub = sub.sort_values("exp_b_crpss", ascending=True).reset_index(drop=True)

        y = np.arange(len(sub))
        h = 0.36

        # Color-code bars: M1 adopted (deep blue), M6 QDM (crimson/highlight), M8/M7 (teal), others (slate), M0 RAW (gray)
        colors_b = []
        for sc in sub["spec_id"]:
            if sc == "M1":
                colors_b.append("#1b4f72")      # Adopted M1
            elif sc == "M6":
                colors_b.append("#c0392b")      # Highlight QDM (user specifically asked!)
            elif sc == "M0":
                colors_b.append("#95a5a6")      # RAW baseline
            elif sc in ("M7", "M8", "M8_cemos"):
                colors_b.append("#148f77")      # Regression / EMOS / CSGD
            elif sc in ("M9", "M10"):
                colors_b.append("#7d3c98")      # ML / Combo
            else:
                colors_b.append("#2e86c1")      # Classic M2-M5

        # Clip extreme negative bars ONLY visually for readability while printing exact true values!
        xmin = -0.40 if tag.startswith("t15m") else -0.32
        xmax = 0.56 if tag == "t15m_mon" else (0.34 if tag == "t15m_week" else 0.16)

        vals_b_plot = np.clip(sub["exp_b_crpss"].to_numpy(), xmin + 0.01, xmax - 0.01)
        vals_a_plot = np.clip(sub["exp_a_crpss"].to_numpy(), xmin + 0.01, xmax - 0.01)

        bars_b = ax.barh(y + h / 2, vals_b_plot, height=h, color=colors_b, alpha=0.92, label="실험 B (2022–2026, 230회 독립)")
        bars_a = ax.barh(y - h / 2, vals_a_plot, height=h, color="#d5dbdb", edgecolor="#7f8c8d", linewidth=0.7, hatch="///", alpha=0.85, label="실험 A (1993–2016 교차검증)")

        ax.axvline(0.0, color="#222222", linewidth=1.1)
        ax.set_yticks(y)
        # Bold M1 and M6 QDM labels
        ylabels = []
        for _, r in sub.iterrows():
            lbl = r["label"]
            if r["spec_id"] == "M1":
                lbl = f"★ {lbl} (채택)"
            elif r["spec_id"] == "M6":
                lbl = f"▶ {lbl}"
            ylabels.append(lbl)
        ax.set_yticklabels(ylabels, fontsize=9.5)
        for tick_lbl, sc in zip(ax.get_yticklabels(), sub["spec_id"]):
            if sc == "M6":
                tick_lbl.set_color("#c0392b")
                tick_lbl.set_fontweight("bold")
            elif sc == "M1":
                tick_lbl.set_color("#1b4f72")
                tick_lbl.set_fontweight("bold")

        # Annotate exact Exp B CRPSS (and RPSS) on every bar
        for i, (_, r) in enumerate(sub.iterrows()):
            vb = r["exp_b_crpss"]
            vr = r["exp_b_rpss"]
            va = r["exp_a_crpss"]
            xp = vals_b_plot[i]
            ha = "left" if xp >= 0 else "right"
            pad = 0.005 if tag.startswith("t15m") else 0.004
            x_txt = xp + pad if xp >= 0 else xp - pad
            # Keep text inside plot bounds if clipped at xmin
            if vb <= xmin + 0.01:
                x_txt = xmin + 0.015
                ha = "left"
            ax.text(
                x_txt,
                y[i] + h / 2,
                f"B:{vb:+.3f} (RPSS {vr:+.3f})",
                va="center",
                ha=ha,
                fontsize=7.8,
                fontweight="bold" if r["spec_id"] in ("M1", "M6", "M8") else "normal",
                color="#c0392b" if r["spec_id"] == "M6" else "#111111",
            )
            # Annotate clipped Exp A values if very negative
            if np.isfinite(va) and va < xmin + 0.01:
                ax.text(xmin + 0.015, y[i] - h / 2, f"A:{va:+.2f}", va="center", ha="left", fontsize=7.2, color="#555555")

        ax.set_xlim(xmin, xmax)
        ax.set_xlabel("403격자 면적가중 CRPSS (0 초과 = 평년 기후예보보다 우수)", fontsize=9)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.grid(axis="x", alpha=0.3, linestyle=":")
        if tag == "t15m_week":
            ax.legend(fontsize=8.5, loc="lower right", framealpha=0.92)

    out9 = charts_dir / "09_all_methods_m0_m10_comparison.png"
    fig.savefig(out9, dpi=180)
    plt.close(fig)
    print(f"Saved {out9}")

    # --- Chart 10: ztd-charts Heatmap (11 Methods x 4 Targets Exp B CRPSS) ---
    heat_rows = []
    order_codes = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10"]
    short_t = {"t15m_week": "기온·주별", "t15m_mon": "기온·월별", "prcp_week": "강수·주별", "prcp_mon": "강수·월별"}
    for mcode in order_codes:
        mlbl = METHOD_META[mcode][0]
        for tag, st in short_t.items():
            sub = df[(df["target"] == tag) & (df["spec_id"] == mcode)]
            if not sub.empty:
                heat_rows.append({"method": mlbl, "target": st, "crpss": round(float(sub["exp_b_crpss"].iloc[0]), 4)})

    spec_h = {
        "type": "heatmap",
        "data": heat_rows,
        "encoding": {"x": "target", "y": "method", "value": "crpss"},
        "card": {
            "number": "10",
            "title": "전 기법(M0–M10, QDM 포함) 실험 B 403격자 CRPSS 히트맵",
            "subtitle": "2022–2026 독립예측 230회 · ERA5 0.25° 한반도 육상 403격자 · 탐색 비교 포함",
            "takeaway": "기온은 M1·M6(QDM)·M7·M8이 강세, 강수 월별은 M8(CSGD)·M1이 최상위",
        },
    }
    specs_dir = charts_dir / "specs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    sp_p = specs_dir / "10_all_methods_exp_b_heatmap.json"
    out10 = charts_dir / "10_all_methods_exp_b_heatmap.png"
    with sp_p.open("w", encoding="utf-8") as f:
        json.dump(spec_h, f, indent=2, ensure_ascii=False)
    subprocess.run(
        ["ztd-charts", "render", str(sp_p), "--out", str(out10), "--locale", "ko", "--theme", "light", "--scale", "2", "--width", "780", "--height", "520"],
        check=True,
        capture_output=True,
        text=True,
    )
    print(f"Saved {out10}")


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_experiment_config()
    print("[Benchmark] Running exploratory Exp B across ALL 11 methods (M0–M10, incl. M6 QDM)...")
    df = run_all_methods_exp_b()
    print("\n=== ALL METHODS M0–M10 SUMMARY ===")
    print(df[["target", "spec_id", "label", "exp_a_crpss", "exp_b_crpss", "exp_b_rpss", "exp_b_bias", "exp_b_mae"]].to_string(index=False))
    plot_all_methods_visualizations(df, cfg["resolved_paths"]["charts_dir"])
    print(f"\n[DONE] Total elapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
