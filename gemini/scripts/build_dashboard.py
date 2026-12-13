"""Build comprehensive 6-tab offline interactive HTML5 performance dashboard + static multi-axis summary PNG.

Dimensions covered:
  1. All 11 methods (M0–M10, incl. M6 QDM & M8 EMOS/CEMOS/CSGD) + full definitions
  2. By Lead Time (W01–W08, M01–M03)
  3. By Season (봄 MAM / 여름 JJA / 가을 SON / 겨울 DJF) & Calendar Month (1–12월), Exp B & Exp A
  4. By Year (Exp B 2022–2026 independent years + Exp A 1993–2016 24-year hindcast time series)
  5. By Verification Method / Metric (12+ deterministic & probabilistic metrics, Exp A/A-T/B/C, Track M/S/R, ASOS66, Stage 2 gates)
  6. 0.25° Korea 403-grid Maps, Representative Forecast, Reliability & PIT gallery
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_ocp")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ocp.config import GEMINI_ROOT, load_experiment_config, load_yaml
from ocp.grid.geometry import load_era5_geometry
from ocp.verify.aggregate import aggregate_losses_official
from ocp.viz.korea_map import export_korea_svg_layers

plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False

METHOD_DEFINITIONS = [
    {"code": "M0", "name": "M0 · RAW (원시 예측)", "category": "기준선", "formula": "보정 없음 (원격자 → ERA5 0.25° 쌍선형 보간만 수행)", "role": "편의보정 전 원모델 성능 기준선"},
    {"code": "M1", "name": "M1 · 평균편차 보정 (Mean Bias Correction)", "category": "모수·단순", "formula": "기온: x̂ = x + (ȳ_obs − x̄_hcst) [가산] / 강수: x̂ = x · (ȳ_obs / x̄_hcst) [승산, 0.1 mm 미만 대체]", "role": "사전 등록 Stage 2 대체 기준선 · 2022–2026 독립검증에서 4개 대상 전체 최종 채택"},
    {"code": "M2", "name": "M2 · 평균·분산 보정 (MVA, Mean-Variance Adjustment)", "category": "모수·분산", "formula": "기온: ȳ + (x − x̄)·(s_y / s_x) / 강수: sqrt/log1p 변환공간 적용 후 역변환(비음수 보장)", "role": "평균·분산 동시 보정 · 강수 월별 Stage 1b 주 후보"},
    {"code": "M3", "name": "M3 · 경험적 분위사상 (EQM, Empirical Quantile Mapping)", "category": "비모수·분위사상", "formula": "x̂ = F_obs⁻¹(F_hcst(x)) + 건조빈도 보정 + 양끝단 delta-shift 꼬리 외삽", "role": "비모수 경험분포 매핑 · 강수 주별 Stage 1b 예비 후보"},
    {"code": "M4", "name": "M4 · 모수 분위사상 (Parametric QM: Gaussian / Hurdle-Gamma)", "category": "모수·분위사상", "formula": "기온: 정규분포 QM / 강수: 무강수 점질량 + 양수 Gamma 결합(Hurdle-Gamma QM)", "role": "소표본 꼬리 안정성 · 강수 주별 Stage 1b 주 후보"},
    {"code": "M5", "name": "M5 · DQM / QM (Pre_Task 공정 재정의)", "category": "기존 기준선", "formula": "기온: 선형추세 제거 → Gaussian QM → valid_start 연도 추세 복원 / 강수: 경험적 QM (1993–2016 짝지음)", "role": "선행과제(Pre_Task) 누설 제거·연도축 통일 공정 비교선"},
    {"code": "M6", "name": "M6 · QDM (Quantile Delta Mapping, Cannon et al. 2015)", "category": "분위 델타 사상", "formula": "τ = F_{m,p}(x) [당회 FCST 인과 경험CDF] → 기온: F_{o,h}⁻¹(τ) + (x − F_{m,h}⁻¹(τ)) / 강수: 승산 상대변화 보존", "role": "모델의 승온·기후변화 델타를 보존하는 분위사상 (실험 A·B 모두 적용·검증)"},
    {"code": "M7", "name": "M7 · 앙상블평균 회귀 + 잔차 산포 (CCR / Regression)", "category": "회귀·분포형", "formula": "μ̂ = ȳ + r̂·(s_y/s_x̄)·(x̄_f − x̄_h), σ̂ = s_y√(1−r̂²)·√(1+1/N) [52주 풀링 + 유한 앙상블 보정 + ECC]", "role": "예측력(r̂)만큼 기후값 수축 · 기온 월별 Stage 1b 주 후보"},
    {"code": "M8", "name": "M8 · EMOS / 검열변환정규 EMOS / CSGD", "category": "CRPS 분포회귀", "formula": "CRPS 직접 최소화: 기온 N(a+bx̄, e^{c0}+e^{c1}s²) / 강수 0-검열 √-정규 EMOS 및 검열이동감마(CSGD) + ECC", "role": "기온 주별 Stage 1b 주 후보 · 강수 월별 탐색 최우수(M8 CSGD)"},
    {"code": "M9", "name": "M9 · ML 분위회귀 (LightGBM Quantile Regression)", "category": "기계학습", "formula": "정규화 풀링 공간에서 11개 분위수(0.05–0.95) LightGBM 적합 → 단조 재배열 → 99분위점 + ECC", "role": "비선형 후처리 탐색 (실험 A 개선 미확인으로 Stage 1a 차단, 실험 B 탐색 포함)"},
    {"code": "M10", "name": "M10 · 기법 결합 (Nested-CV Quantile Combination)", "category": "앙상블 결합", "formula": "4-fold 중첩 교차검증으로 CRPS 최소 심플렉스 가중치 학습 후 M1+M3/M7+M8 분위점 가중평균", "role": "상보적 기법 결합 탐색 (실험 A Stage 1a 및 실험 B 탐색 포함)"},
]

SEASONS = [
    ("MAM", "봄 (3–5월)", [3, 4, 5]),
    ("JJA", "여름 (6–8월)", [6, 7, 8]),
    ("SON", "가을 (9–11월)", [9, 10, 11]),
    ("DJF", "겨울 (12–2월)", [12, 1, 2]),
]

M0_M8_LABELS = {
    "M0": "M0 RAW",
    "M1": "M1 평균편차",
    "M2": "M2 MVA",
    "M3": "M3 EQM",
    "M4": "M4 모수QM",
    "M5": "M5 DQM/QM",
    "M6": "M6 QDM",
    "M7": "M7 회귀",
    "M8": "M8 EMOS/CSGD",
    "M8_cemos": "M8 검열EMOS",
}


def _img_to_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _compute_metrics_on_slice(df: pd.DataFrame, *, var: str, leads: list[str], has_source_year: bool = False) -> dict[str, float | None]:
    """Compute full suite of probabilistic & deterministic verification metrics on a filtered DataFrame slice."""
    sub = df[df["lead"].isin(leads)] if leads else df
    if sub.empty:
        return {}

    ac = aggregate_losses_official(sub, "crps_all", "ref_crps_all", leads=leads, has_source_year=has_source_year)
    ar = aggregate_losses_official(sub, "rps_all", "ref_rps_all", leads=leads, has_source_year=has_source_year)
    as_ = aggregate_losses_official(sub, "crps_south", "ref_crps_south", leads=leads, has_source_year=has_source_year)
    an = aggregate_losses_official(sub, "crps_north", "ref_crps_north", leads=leads, has_source_year=has_source_year)
    aam = aggregate_losses_official(sub, "area_mean_crps", "area_mean_ref_crps", leads=leads, has_source_year=has_source_year)

    mse = float(sub["mse_all"].mean())
    rm = float(sub["ref_mse_all"].mean())
    out: dict[str, float | None] = {
        "n_cases": int(len(sub)),
        "crpss": round(ac.skill, 4) if np.isfinite(ac.skill) else None,
        "crps": round(ac.pred_loss, 4) if np.isfinite(ac.pred_loss) else None,
        "rpss": round(ar.skill, 4) if np.isfinite(ar.skill) else None,
        "crpss_south": round(as_.skill, 4) if np.isfinite(as_.skill) else None,
        "crpss_north": round(an.skill, 4) if np.isfinite(an.skill) else None,
        "area_mean_crpss": round(aam.skill, 4) if np.isfinite(aam.skill) else None,
        "bias": round(float(sub["bias_all"].mean()), 4),
        "mae": round(float(sub["mae_all"].mean()), 4),
        "rmse": round(float(np.sqrt(max(mse, 0.0))), 4),
        "msss": round(float(1.0 - mse / max(rm, 1e-12)), 4),
    }

    # Extra Exp B columns
    if "ref_crps_dt_all" in sub.columns:
        adt = aggregate_losses_official(sub, "crps_all", "ref_crps_dt_all", leads=leads, has_source_year=False)
        abn = aggregate_losses_official(sub, "bs_bn_all", "ref_bs_bn_all", leads=leads, has_source_year=False)
        aan = aggregate_losses_official(sub, "bs_an_all", "ref_bs_an_all", leads=leads, has_source_year=False)
        out["crpss_dt"] = round(adt.skill, 4) if np.isfinite(adt.skill) else None
        out["bss_bn"] = round(abn.skill, 4) if np.isfinite(abn.skill) else None
        out["bss_an"] = round(aan.skill, 4) if np.isfinite(aan.skill) else None
        out["spread_ratio"] = round(float(sub["area_mean_spread_clim_ratio"].median()), 3)
        # Area-mean anomaly correlation (ACC)
        fa = (sub["area_mean_ens_mean"] - sub["area_mean_clim_mean"]).to_numpy(dtype=float)
        oa = (sub["area_mean_obs"] - sub["area_mean_clim_mean"]).to_numpy(dtype=float)
        if len(fa) > 3 and np.std(fa) > 1e-10 and np.std(oa) > 1e-10:
            out["acc"] = round(float(np.corrcoef(fa, oa)[0, 1]), 4)
        else:
            out["acc"] = None
    if var == "prcp" and "pinball_p90_all" in sub.columns:
        out["pinball_p90"] = round(float(sub["pinball_p90_all"].mean()), 4)
        out["sqrt_mae"] = round(float(sub["sqrt_mae_all"].mean()), 4)
        if "dry_bias_1mm_all" in sub.columns:
            out["dry_bias_1mm"] = round(float(sub["dry_bias_1mm_all"].mean()), 4)
    return out


def _load_stage1b_by_method(scores_dir: Path, tag: str) -> dict[str, pd.DataFrame]:
    """Load representative Stage 1b (157x24y) Exp A DataFrames per method code M0–M8."""
    file_map = {
        "t15m_week": {
            "M0": "M0_raw", "M1": "M1_k0", "M2": "M2_k0_grid", "M3": "M3_k2_reg",
            "M4": "M4_k0_grid", "M5": "M5_dqm_k0", "M6": "M6_qdm_k0",
            "M7": "M7_reg_52w_grid", "M8": "M8_emos_52w_reg",
        },
        "t15m_mon": {
            "M0": "M0_raw", "M1": "M1_k0", "M2": "M2_k0_grid", "M3": "M3_k2_reg",
            "M4": "M4_k0_grid", "M5": "M5_dqm_k0", "M6": "M6_qdm_k0",
            "M7": "M7_reg_52w_sn", "M8": "M8_emos_52w_sn",
        },
        "prcp_week": {
            "M0": "M0_raw", "M1": "M1_k0", "M2": "M2_sqrt_k2_reg", "M3": "M3_eqm_k2_reg",
            "M4": "M4_gam_k2_reg_deq", "M5": "M5_qm_k0", "M6": "M6_qdm_k0_deq",
            "M7": "M7_reg_52w_reg", "M8": "M8_cemos_k2_reg",
        },
        "prcp_mon": {
            "M0": "M0_raw", "M1": "M1_k0", "M2": "M2_sqrt_k0_grid", "M3": "M3_eqm_k0_grid_deq",
            "M4": "M4_gam_k2_reg_deq", "M5": "M5_qm_k0", "M6": "M6_qdm_k0_deq",
            "M7": "M7_reg_log_52w_reg", "M8": "M8_csgd_reg",
        },
    }
    out = {}
    for mcode, fname in file_map[tag].items():
        fp = scores_dir / f"stage1b_{tag}_{fname}.parquet"
        if fp.exists():
            out[mcode] = pd.read_parquet(fp)
    return out


def compute_multidim_breakdowns(cfg: dict[str, Any], scores_dir: Path) -> dict[str, Any]:
    """Compute exact Lead-time, Season, Calendar-Month, Yearly (Exp B 2022–2026 & Exp A 1993–2016), and Metric breakdowns."""
    cache_dir = scores_dir / "exp_b_by_method"
    out: dict[str, Any] = {
        "by_lead": {},
        "by_season_exp_b": {},
        "by_month_exp_b": {},
        "by_season_exp_a": {},
        "by_month_exp_a": {},
        "by_year_exp_b": {},
        "by_year_exp_a": {},
        "by_metric_exp_b": {},
    }

    for var in ("t15m", "prcp"):
        for scale in ("week", "mon"):
            tag = f"{var}_{scale}"
            leads_all = cfg["data"]["leads"][scale]
            core_leads = cfg["data"]["core_leads"][scale]
            m_codes = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]
            if var == "prcp" and (cache_dir / f"{tag}_M8_cemos.parquet").exists():
                m_codes.append("M8_cemos")

            # Load Exp B per-case DataFrames
            dfs_b: dict[str, pd.DataFrame] = {}
            for mc in m_codes:
                fp = cache_dir / f"{tag}_{mc}.parquet"
                if fp.exists():
                    df = pd.read_parquet(fp)
                    df["target_month"] = df["valid_start"].astype(str).str.slice(4, 6).astype(int)
                    df["target_year"] = df["valid_start"].astype(str).str.slice(0, 4).astype(int)
                    dfs_b[mc] = df

            # 1. By Lead Time (all leads W01-W08 / M01-M03, Exp B)
            lead_tbl: dict[str, dict[str, Any]] = {}
            for mc, df in dfs_b.items():
                lead_tbl[mc] = {}
                for ld in leads_all:
                    lead_tbl[mc][ld] = _compute_metrics_on_slice(df, var=var, leads=[ld], has_source_year=False)
            out["by_lead"][tag] = {"leads": leads_all, "methods": lead_tbl}

            # 2. By Season (4 seasons + dry/wet for prcp) & Calendar Month (1..12) — Exp B (core leads)
            seas_b: dict[str, dict[str, Any]] = {}
            mon_b: dict[str, dict[str, Any]] = {}
            yr_b: dict[str, dict[str, Any]] = {}
            met_b: dict[str, Any] = {}
            years_b = sorted({int(y) for df in dfs_b.values() for y in df[df["lead"].isin(core_leads)]["target_year"].unique()})

            for mc, df in dfs_b.items():
                met_b[mc] = _compute_metrics_on_slice(df, var=var, leads=core_leads, has_source_year=False)
                seas_b[mc] = {}
                for sk, _, ms in SEASONS:
                    seas_b[mc][sk] = _compute_metrics_on_slice(df[df["target_month"].isin(ms)], var=var, leads=core_leads, has_source_year=False)
                if var == "prcp":
                    seas_b[mc]["DRY_NDJFM"] = _compute_metrics_on_slice(df[df["target_month"].isin([11, 12, 1, 2, 3])], var=var, leads=core_leads, has_source_year=False)
                    seas_b[mc]["WET_JJAS"] = _compute_metrics_on_slice(df[df["target_month"].isin([6, 7, 8, 9])], var=var, leads=core_leads, has_source_year=False)

                mon_b[mc] = {}
                for m in range(1, 13):
                    mon_b[mc][str(m)] = _compute_metrics_on_slice(df[df["target_month"] == m], var=var, leads=core_leads, has_source_year=False)

                yr_b[mc] = {}
                for yr in years_b:
                    yr_b[mc][str(yr)] = _compute_metrics_on_slice(df[df["target_year"] == yr], var=var, leads=core_leads, has_source_year=False)

            out["by_season_exp_b"][tag] = seas_b
            out["by_month_exp_b"][tag] = mon_b
            out["by_year_exp_b"][tag] = {"years": years_b, "methods": yr_b}
            out["by_metric_exp_b"][tag] = met_b

            # 3. Exp A (Stage 1b, 157x24y) Season, Month, and 24-Year (1993-2016) Breakdowns
            dfs_a = _load_stage1b_by_method(scores_dir, tag)
            seas_a: dict[str, dict[str, Any]] = {}
            mon_a: dict[str, dict[str, Any]] = {}
            yr_a: dict[str, dict[str, Any]] = {}
            years_a = list(range(1993, 2017))
            for mc, df in dfs_a.items():
                df["target_month"] = df["valid_start"].astype(str).str.slice(4, 6).astype(int)
                seas_a[mc] = {}
                for sk, _, ms in SEASONS:
                    seas_a[mc][sk] = _compute_metrics_on_slice(df[df["target_month"].isin(ms)], var=var, leads=core_leads, has_source_year=True)
                mon_a[mc] = {}
                for m in range(1, 13):
                    mon_a[mc][str(m)] = _compute_metrics_on_slice(df[df["target_month"] == m], var=var, leads=core_leads, has_source_year=True)
                yr_a[mc] = {}
                for yr in years_a:
                    yr_a[mc][str(yr)] = _compute_metrics_on_slice(df[df["source_year"] == yr], var=var, leads=core_leads, has_source_year=True)

            out["by_season_exp_a"][tag] = seas_a
            out["by_month_exp_a"][tag] = mon_a
            out["by_year_exp_a"][tag] = {"years": years_a, "methods": yr_a}

    return out


def plot_static_multidim_summary(md: dict[str, Any], charts_dir: Path) -> Path:
    """Create a crisp 2x2 static PNG summarizing Lead Time, Season, Year (2022–2026), and Multi-Metric comparison."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0), constrained_layout=True)
    fig.suptitle("다차원 성능 검증 종합 요약 — 리드별 · 계절별 · 연도별 · 검증지표별 (실험 B, 403격자)", fontsize=14, fontweight="bold")

    m_plot = [
        ("M0", "M0 RAW", "#95a5a6", "--"),
        ("M1", "M1 평균편차 (채택)", "#1b4f72", "-"),
        ("M5", "M5 DQM/QM", "#d68910", "-."),
        ("M6", "M6 QDM", "#c0392b", "-"),
        ("M7", "M7 회귀", "#148f77", ":"),
        ("M8", "M8 EMOS/CSGD", "#7d3c98", "-"),
    ]

    # Panel 1: Lead-by-lead CRPSS (t15m_week W01-W08)
    ax = axes[0, 0]
    ld_info = md["by_lead"]["t15m_week"]
    leads = ld_info["leads"]
    xs = np.arange(len(leads))
    for mc, lbl, col, ls in m_plot:
        ys = [ld_info["methods"][mc][ld]["crpss"] for ld in leads]
        ax.plot(xs, ys, marker="o", linewidth=2.6 if mc == "M1" else 1.8, linestyle=ls, color=col, label=lbl)
    ax.axhline(0.0, color="#222", lw=1.0)
    ax.axvspan(1.5, 5.5, color="#e8f4fd", alpha=0.45, label="현업 핵심 (W03–W06)")
    ax.set_xticks(xs); ax.set_xticklabels(leads, fontsize=9.5)
    ax.set_title("① 리드 타임별 성능 (기온 주별 W01–W08 CRPSS)", fontsize=11, fontweight="bold")
    ax.set_ylabel("CRPSS"); ax.grid(alpha=0.25, linestyle=":")
    ax.legend(fontsize=8, ncol=2, loc="upper right")

    # Panel 2: Seasonal CRPSS (4 seasons, t15m_week via M0/M1/M5/M6/M8)
    ax = axes[0, 1]
    s_keys = ["MAM", "JJA", "SON", "DJF"]
    s_lbls = ["봄(MAM)", "여름(JJA)", "가을(SON)", "겨울(DJF)"]
    sb = md["by_season_exp_b"]["t15m_week"]
    x = np.arange(4)
    w = 0.14
    s_vals = []
    for i, (mc, lbl, col, _) in enumerate([("M0","RAW","#95a5a6",""),("M1","M1","#1b4f72",""),("M5","M5 DQM","#d68910",""),("M6","M6 QDM","#c0392b",""),("M8","M8 EMOS","#7d3c98","")]):
        ys = [sb[mc][sk]["crpss"] for sk in s_keys]
        s_vals.extend(ys)
        ax.bar(x + (i - 2) * w, ys, width=w, color=col, alpha=0.9, label=lbl)
    ax.axhline(0.0, color="#222", lw=1.0)
    ax.set_ylim(min(s_vals) - 0.04, max(s_vals) + 0.085)
    ax.set_xticks(x); ax.set_xticklabels(s_lbls, fontsize=9.5)
    ax.set_title("② 계절별 성능 (기온 주별 W03–W06 CRPSS)", fontsize=11, fontweight="bold")
    ax.set_ylabel("CRPSS"); ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(fontsize=8, ncol=5, loc="upper center", framealpha=0.92)

    # Panel 3: Yearly CRPSS (2022–2026 Exp B, t15m_mon)
    ax = axes[1, 0]
    yb = md["by_year_exp_b"]["t15m_mon"]
    yrs = yb["years"]
    x = np.arange(len(yrs))
    w = 0.14
    y_vals = []
    for i, (mc, lbl, col, _) in enumerate([("M0","RAW","#95a5a6",""),("M1","M1","#1b4f72",""),("M5","M5 DQM","#d68910",""),("M6","M6 QDM","#c0392b",""),("M7","M7 회귀","#148f77","")]):
        ys = [yb["methods"][mc][str(yr)]["crpss"] for yr in yrs]
        y_vals.extend(ys)
        ax.bar(x + (i - 2) * w, ys, width=w, color=col, alpha=0.9, label=lbl)
    ax.axhline(0.0, color="#222", lw=1.0)
    ax.set_ylim(min(y_vals) - 0.06, max(y_vals) + 0.13)
    ax.set_xticks(x); ax.set_xticklabels([str(y) for y in yrs], fontsize=9.5)
    ax.set_title("③ 연도별 독립검증 성능 (기온 월별 M01–M03, 2022–2026)", fontsize=11, fontweight="bold")
    ax.set_ylabel("CRPSS"); ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(fontsize=8, ncol=5, loc="upper center", framealpha=0.92)

    # Panel 4: Multi-Metric comparison (CRPSS, CRPSS_dt, RPSS, BSS_BN, BSS_AN, MSSS, ACC) on t15m_mon
    ax = axes[1, 1]
    met_keys = [("crpss","CRPSS"),("crpss_dt","탈추세CRPSS"),("rpss","RPSS"),("bss_bn","BSS(BN)"),("bss_an","BSS(AN)"),("msss","MSSS"),("acc","ACC")]
    mb = md["by_metric_exp_b"]["t15m_mon"]
    x = np.arange(len(met_keys))
    w = 0.15
    m_vals = []
    for i, (mc, lbl, col, _) in enumerate([("M1","M1 평균편차","#1b4f72",""),("M6","M6 QDM","#c0392b",""),("M7","M7 회귀","#148f77",""),("M8","M8 EMOS","#7d3c98",""),("M5","M5 DQM","#d68910","")]):
        ys = [mb[mc].get(mk) or 0.0 for mk, _ in met_keys]
        m_vals.extend(ys)
        ax.bar(x + (i - 2) * w, ys, width=w, color=col, alpha=0.9, label=lbl)
    ax.axhline(0.0, color="#222", lw=1.0)
    ax.set_ylim(0.0, max(m_vals) + 0.11)
    ax.set_xticks(x); ax.set_xticklabels([ml for _, ml in met_keys], fontsize=8.8)
    ax.set_title("④ 검증 지표별 성능 비교 (기온 월별 M01–M03)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Skill / Correlation"); ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(fontsize=8, ncol=5, loc="upper center", framealpha=0.92)

    out_p = charts_dir / "11_lead_season_year_metric_summary.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    print(f"Saved {out_p}")
    return out_p


def build_dashboard_payload(use_cache: bool = False) -> dict[str, Any]:
    cfg = load_experiment_config()
    p = cfg["resolved_paths"]
    scores_dir = p["scores_dir"]
    charts_dir = p["charts_dir"]

    p0 = json.loads((p["interim_dir"] / "p0_full_summary.json").read_text(encoding="utf-8"))
    p1 = json.loads((scores_dir / "p1_summary.json").read_text(encoding="utf-8"))
    p3 = json.loads((scores_dir / "p3_stage1_report.json").read_text(encoding="utf-8"))
    p4 = json.loads((scores_dir / "p4_stage2_report.json").read_text(encoding="utf-8"))
    op_cfg = load_yaml(GEMINI_ROOT / "configs" / "operational.yaml")
    all_df = pd.read_csv(scores_dir / "all_methods_m0_m10_comparison.csv")

    md_cache = scores_dir / "multidim_summary.json"
    if use_cache and md_cache.exists():
        multidim = json.loads(md_cache.read_text(encoding="utf-8"))
    else:
        multidim = compute_multidim_breakdowns(cfg, scores_dir)
        md_cache.write_text(json.dumps(multidim, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_static_multidim_summary(multidim, charts_dir)

    gallery_specs = [
        ("12_onepage_master_summary.png", "전체 결과 한페이지 종합 요약표 (A4 가로 인쇄·보고서 삽입용)"),
        ("05_grid_maps_t15m_week.png", "기온 주별(W03–W06) 한반도 0.25° 403격자 성능 지도 (실제 해안선·17개 광역시도·북한 경계)"),
        ("05b_grid_maps_t15m_mon.png", "기온 월별(M01–M03) 한반도 0.25° 403격자 성능 지도 (실제 해안선·17개 광역시도·북한 경계)"),
        ("06_grid_maps_prcp_week.png", "강수 주별(W03–W06) 한반도 0.25° 403격자 성능 지도 (실제 해안선·17개 광역시도·북한 경계)"),
        ("06b_grid_maps_prcp_mon.png", "강수 월별(M01–M03) 한반도 0.25° 403격자 성능 지도 (실제 해안선·17개 광역시도·북한 경계)"),
        ("07_representative_forecast_20240819.png", "대표일(2024-08-19) 0.25° 운영 보정 예측장 (실제 해안선·17개 광역시도 경계)"),
        ("08_reliability_and_pit.png", "실험 B(230회) AN 신뢰도 다이어그램 및 PIT 히스토그램"),
        ("11_lead_season_year_metric_summary.png", "다차원 성능 검증 종합 요약 (리드별 · 계절별 · 연도별 · 검증지표별)"),
        ("09_all_methods_m0_m10_comparison.png", "전 기법(M0–M10, QDM 포함) 실험 A vs B 403격자 성능 비교"),
        ("10_all_methods_exp_b_heatmap.png", "전 기법(M0–M10) 실험 B 403격자 CRPSS 히트맵"),
    ]
    gallery = [
        {"file": fn, "title": title, "src": _img_to_data_uri(charts_dir / fn)}
        for fn, title in gallery_specs
        if (charts_dir / fn).exists()
    ]

    # Interactive 0.25° 403-grid map payload + real vector boundaries (KOSTAT 2018 + geoBoundaries + Natural Earth 10m)
    geom = load_era5_geometry(p["obs_ssot_nc"])
    grid_cells = [
        {
            "lon": round(float(geom.era5_lon[c]), 2),
            "lat": round(float(geom.era5_lat[r]), 2),
            "south": bool(geom.land_mask_south[r, c]),
        }
        for r, c in zip(geom.land_rows.tolist(), geom.land_cols.tolist())
    ]
    grid_maps: dict[str, Any] = {}
    for tag in ("t15m_week", "t15m_mon", "prcp_week", "prcp_mon"):
        npz = np.load(scores_dir / f"exp_b_grid_maps_{tag}.npz")
        grid_maps[tag] = {}
        for mkey in ("M0_raw", "M1_k0", "PRIMARY", "M5_fair", "BACKUP_expl"):
            if f"{mkey}_crpss" in npz.files:
                grid_maps[tag][mkey] = {
                    met: [round(float(v), 3) if np.isfinite(v) else None for v in npz[f"{mkey}_{met}"]]
                    for met in ("crpss", "rpss", "bias", "mae")
                }
    korea_geo = export_korea_svg_layers()

    p4_slim: dict[str, Any] = {"selection_rule_sha256": p4["selection_rule_sha256"], "targets": {}}
    for tag, t in p4["targets"].items():
        pc_slim = {k: {kk: vv for kk, vv in v.items() if kk != "pit_values"} for k, v in t["prob_comparison"].items()}
        p4_slim["targets"][tag] = {
            "locked_primary_name": t["locked_primary_name"],
            "locked_backup_name": t["locked_backup_name"],
            "adopted_label": t["adopted_label"],
            "stage2_gate": t["stage2_gate"],
            "exp_b_summaries": t["exp_b_summaries"],
            "spatial_consistency": t["spatial_consistency"],
            "prob_comparison": pc_slim,
            "asos_independent_check_on_g1": t["asos_independent_check_on_g1"],
            "exp_c_summary": t["exp_c_summary"],
            "track_s_summary": t["track_s_summary"],
        }

    p3_slim: dict[str, Any] = {}
    for tag in ("t15m_week", "t15m_mon", "prcp_week", "prcp_mon"):
        r3 = p3[tag]
        p3_slim[tag] = {
            "trend_decision": r3["trend_decision"],
            "exp_at_summary": r3["exp_at_summary"],
            "exp_at_warming_403": r3["exp_at_warming_403"],
            "best_by_crps": r3["stage1b_selection"]["best_by_crps"],
            "primary_candidate": r3["stage1b_selection"]["primary_candidate"],
            "backup_candidate": r3["stage1b_selection"]["backup_candidate"],
            "tie_set": r3["stage1b_selection"]["tie_set_vs_best"],
        }

    return {
        "meta": {
            "plan_version": "v4.6 + Neon/GPT v4.6 합의",
            "selection_rule_sha256": p4["selection_rule_sha256"],
            "n_inits": p0["ingest"]["n_inits"],
            "n_nc_files": p0["ingest"]["n_nc_files"],
            "n_pairs": p0["ingest"]["n_pairs_matched"],
        },
        "method_definitions": METHOD_DEFINITIONS,
        "method_labels": M0_M8_LABELS,
        "all_methods": all_df.replace({np.nan: None}).to_dict(orient="records"),
        "multidim": multidim,
        "p3": p3_slim,
        "p4": p4_slim,
        "track_r": p1["track_r_summary"],
        "op_cfg": op_cfg["targets"],
        "korea_geo": korea_geo,
        "grid_cells": grid_cells,
        "grid_maps": grid_maps,
        "gallery": gallery,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>GloSea6 편의보정 다차원 종합 성능 대시보드</title>
<style>
  :root {
    --bg: #f3f6fa; --card: #ffffff; --ink: #172334; --muted: #5a697c; --border: #dde4ee;
    --accent: #1b4f72; --accent2: #148f77; --qdm: #c0392b; --good: #1e8449; --bad: #b03a2e;
    --shadow: 0 2px 10px rgba(18, 34, 58, 0.06);
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "NanumGothic", "Malgun Gothic", sans-serif; background: var(--bg); color: var(--ink); line-height: 1.5; }
  header { background: linear-gradient(135deg, #0d253f 0%, #1b4f72 58%, #136f7a 100%); color: #fff; padding: 22px 28px 16px; box-shadow: 0 3px 14px rgba(0,0,0,0.14); }
  header h1 { margin: 0 0 6px; font-size: 21px; font-weight: 800; }
  header .sub { font-size: 12.5px; opacity: 0.92; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }
  .badge { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 11px; font-weight: 700; background: rgba(255,255,255,0.18); color: #fff; }
  .container { max-width: 1460px; margin: 0 auto; padding: 18px 22px 48px; }

  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 13px; margin-bottom: 14px; }
  @media (max-width: 1000px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  .kpi-card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; box-shadow: var(--shadow); border-top: 4px solid var(--accent); }
  .kpi-card.prcp { border-top-color: var(--accent2); }
  .kpi-title { font-size: 12px; color: var(--muted); font-weight: 700; margin-bottom: 3px; }
  .kpi-main { font-size: 21px; font-weight: 800; display: flex; align-items: baseline; gap: 8px; }
  .kpi-main .tag-adopted { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; background: #e8f4fd; color: #1b4f72; }
  .kpi-meta { font-size: 11.8px; color: var(--muted); margin-top: 5px; line-height: 1.45; }
  .kpi-meta strong { color: var(--ink); }

  .callout-qdm { background: #fef5f4; border-left: 5px solid var(--qdm); border-radius: 8px; padding: 11px 15px; margin-bottom: 14px; font-size: 12.5px; }
  .callout-qdm strong { color: var(--qdm); }

  .tabs { display: flex; gap: 7px; flex-wrap: wrap; margin-bottom: 15px; border-bottom: 2px solid var(--border); padding-bottom: 8px; }
  .tab-btn { padding: 8px 14px; border: 1px solid var(--border); border-radius: 8px; background: #fff; color: var(--muted); font-weight: 700; font-size: 12.8px; cursor: pointer; transition: all 0.15s; }
  .tab-btn:hover { border-color: var(--accent); color: var(--accent); }
  .tab-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }

  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 17px 19px; margin-bottom: 15px; box-shadow: var(--shadow); }
  .card h2 { margin: 0 0 10px; font-size: 15.5px; font-weight: 800; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
  .card h3 { margin: 14px 0 8px; font-size: 13.5px; font-weight: 700; color: var(--accent); }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 15px; }
  @media (max-width: 1080px) { .grid-2 { grid-template-columns: 1fr; } }

  .controls { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 10px; }
  .ctrl-label { font-size: 11.5px; font-weight: 700; color: var(--muted); margin-right: 4px; }
  .pill { padding: 4px 11px; border-radius: 999px; border: 1px solid var(--border); background: #f8fafc; color: var(--ink); font-size: 11.8px; font-weight: 700; cursor: pointer; }
  .pill.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .pill.sec.active { background: var(--accent2); border-color: var(--accent2); }
  .pill.ter.active { background: #6c3483; border-color: #6c3483; }
  .pill.m-toggle { border-width: 1.5px; }
  .pill.m-toggle.off { opacity: 0.35; background: #fff !important; color: var(--muted) !important; }

  .tbl-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 7px 9px; border-bottom: 1px solid #edf1f6; text-align: right; white-space: nowrap; }
  th { background: #f7f9fc; font-weight: 700; color: var(--muted); position: sticky; top: 0; }
  td:first-child, th:first-child, td.left, th.left { text-align: left; white-space: normal; }
  tr:hover td { background: #f5f9ff; }
  tr.row-m1 td { background: #eef6fc; font-weight: 700; }
  tr.row-m6 td { background: #fdf2f0; }
  tr.row-best td { background: #edfbf4; }
  .pos { color: var(--good); font-weight: 700; }
  .neg { color: var(--bad); }
  .chip { display: inline-block; padding: 2px 7px; border-radius: 5px; font-size: 10.5px; font-weight: 700; }
  .chip.pass { background: #d4efdf; color: #196f3d; }
  .chip.fail { background: #fadbd8; color: #922b21; }
  .chip.info { background: #d6eaf8; color: #1b4f72; }
  .chip.qdm { background: #fadbd8; color: #c0392b; }
  .hm-cell { text-align: center !important; font-weight: 700; border-radius: 3px; }

  .chart-box { position: relative; width: 100%; overflow-x: auto; }
  .tooltip { position: fixed; pointer-events: none; z-index: 9999; display: none; background: rgba(13, 37, 63, 0.96); color: #fff; padding: 9px 12px; border-radius: 8px; font-size: 11.8px; line-height: 1.5; max-width: 310px; box-shadow: 0 6px 18px rgba(0,0,0,0.28); }
  .legend-row { display: flex; flex-wrap: wrap; gap: 12px; font-size: 11.5px; color: var(--muted); margin-bottom: 8px; align-items: center; }
  .swatch { display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 4px; vertical-align: middle; }

  .gallery-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 15px; }
  @media (max-width: 1000px) { .gallery-grid { grid-template-columns: 1fr; } }
  .gal-item { border: 1px solid var(--border); border-radius: 10px; overflow: hidden; background: #fff; cursor: zoom-in; }
  .gal-item img { width: 100%; height: auto; display: block; }
  .gal-cap { padding: 9px 13px; font-size: 12px; font-weight: 700; border-top: 1px solid var(--border); background: #fafbfd; }
  #lightbox { display: none; position: fixed; inset: 0; background: rgba(10, 18, 30, 0.9); z-index: 10000; align-items: center; justify-content: center; padding: 24px; cursor: zoom-out; }
  #lightbox img { max-width: 96vw; max-height: 92vh; border-radius: 8px; background: #fff; }
</style>
</head>
<body>
<header>
  <h1>GloSea6 편의보정 다차원 종합 성능 대시보드 (리드별 · 계절별 · 연도별 · 검증방법별)</h1>
  <div class="sub">
    <span>대상: <strong>ERA5 0.25° 한반도 육상 403격자</strong> (남한 178 · 북한 225, 경로 G1 고정)</span>
    <span>기법: <strong>M0–M10 11종 (QDM·EMOS·CSGD·LightGBM 포함)</strong></span>
    <span>평가: 실험 A <strong>157회×24년(1993–2016)</strong> · 실험 B <strong>230회(2022–2026)</strong></span>
    <span class="badge" id="meta-sha"></span>
    <a href="summary_onepage.html" style="display:inline-block;padding:3px 10px;border-radius:999px;font-size:11px;font-weight:800;background:#148f77;color:#fff;text-decoration:none;">한페이지 종합표 열기 ↗</a>
  </div>
</header>

<div class="container">
  <div class="kpi-grid" id="kpi-grid"></div>
  <div class="callout-qdm" id="qdm-callout"></div>

  <div class="tabs">
    <button class="tab-btn active" data-tab="tab-all">1. 종합 비교 & 기법 정의 (M0–M10)</button>
    <button class="tab-btn" data-tab="tab-lead">2. 리드 타임별 성능 (W01–W08 / M01–M03)</button>
    <button class="tab-btn" data-tab="tab-season">3. 계절별 · 달력월별 성능 (4계절 · 1–12월)</button>
    <button class="tab-btn" data-tab="tab-year">4. 연도별 성능 (2022–2026 &amp; 1993–2016)</button>
    <button class="tab-btn" data-tab="tab-verif">5. 검증방법별 (12개 지표 · 트랙 M/S/R · A-T · C)</button>
    <button class="tab-btn" data-tab="tab-maps">6. 0.25° 한반도 지도 · 예측장 · 신뢰도/PIT</button>
  </div>

  <!-- TAB 1: All Methods Overview & Definitions -->
  <div class="tab-panel active" id="tab-all">
    <div class="grid-2">
      <div class="card">
        <h2><span>전 기법(M0–M10, QDM 포함) 성능 순위</span><span style="font-size:11px;color:var(--muted);font-weight:500;">호버 시 상세 지표 표시</span></h2>
        <div class="controls" id="t1-target-pills"></div>
        <div class="controls" id="t1-metric-pills"></div>
        <div class="chart-box" id="t1-bar-box"></div>
      </div>
      <div class="card">
        <h2><span>11개 기법 × 4개 대상 히트맵</span><div class="controls" style="margin:0;" id="t1-hm-pills"></div></h2>
        <div class="tbl-wrap" id="t1-hm-box"></div>
      </div>
    </div>
    <div class="card">
      <h2>적용된 편의보정 기법 11종(M0–M10) 정의 사전</h2>
      <div class="tbl-wrap" id="method-def-table"></div>
    </div>
  </div>

  <!-- TAB 2: By Lead Time -->
  <div class="tab-panel" id="tab-lead">
    <div class="card">
      <h2><span>각 리드 타임별 기법 성능 추이 (실험 B, 230회, 403격자)</span><span style="font-size:11px;color:var(--muted);font-weight:500;">기법 버튼 클릭으로 선 표시/숨김</span></h2>
      <div class="controls" id="t2-target-pills"></div>
      <div class="controls" id="t2-metric-pills"></div>
      <div class="controls" id="t2-method-toggles"></div>
      <div class="chart-box" id="t2-line-box"></div>
    </div>
    <div class="card">
      <h2>리드 타임 × 기법(M0–M8) 상세 히트맵 표 <span id="t2-tbl-tag" class="chip info"></span></h2>
      <div class="tbl-wrap" id="t2-heat-table"></div>
    </div>
  </div>

  <!-- TAB 3: By Season & Calendar Month -->
  <div class="tab-panel" id="tab-season">
    <div class="card">
      <h2><span>계절별(봄·여름·가을·겨울) 및 12달력월별 성능 검증 (핵심 리드, 403격자)</span></h2>
      <div class="controls" id="t3-exp-pills"></div>
      <div class="controls" id="t3-target-pills"></div>
      <div class="controls" id="t3-metric-pills"></div>
      <div class="grid-2" style="margin-top:8px;">
        <div>
          <h3>4계절(MAM · JJA · SON · DJF) 기법별 비교</h3>
          <div class="chart-box" id="t3-season-bar"></div>
        </div>
        <div>
          <h3>1–12월 월별 사이클 추이 (M0 / M1 / M5 / M6 QDM / M7 / M8)</h3>
          <div class="chart-box" id="t3-month-line"></div>
        </div>
      </div>
    </div>
    <div class="card">
      <h2>계절별 × 기법(M0–M8) 상세 히트맵 표 <span id="t3-tbl-tag" class="chip info"></span></h2>
      <div class="tbl-wrap" id="t3-season-table"></div>
    </div>
  </div>

  <!-- TAB 4: By Year (2022–2026 & 1993–2016) -->
  <div class="tab-panel" id="tab-year">
    <div class="card">
      <h2><span>연도별 성능 검증 — 실험 B (2022–2026 독립) &amp; 실험 A (1993–2016 24개년)</span></h2>
      <div class="controls" id="t4-target-pills"></div>
      <div class="controls" id="t4-metric-pills"></div>
      <div class="grid-2" style="margin-top:8px;">
        <div>
          <h3>실험 B 독립검증 연도별 (2022–2026)</h3>
          <div class="chart-box" id="t4-year-b-bar"></div>
        </div>
        <div>
          <h3>실험 B 연도별 × 기법(M0–M8) 히트맵 표</h3>
          <div class="tbl-wrap" id="t4-year-b-table"></div>
        </div>
      </div>
    </div>
    <div class="card">
      <h2>실험 A Hindcast 24개년(1993–2016) 연도별 시계열 변동 <span id="t4-a-tag" class="chip info"></span></h2>
      <div class="chart-box" id="t4-year-a-line"></div>
      <div class="tbl-wrap" id="t4-year-a-table" style="margin-top:12px;"></div>
    </div>
  </div>

  <!-- TAB 5: By Verification Method & Metrics -->
  <div class="tab-panel" id="tab-verif">
    <div class="card">
      <h2><span>검증 지표별 종합 비교 (12개 확률·결정론 지표, 실험 B 230회)</span></h2>
      <div class="controls" id="t5-target-pills"></div>
      <div class="chart-box" id="t5-metric-bar"></div>
      <div class="tbl-wrap" id="t5-metric-table" style="margin-top:12px;"></div>
    </div>

    <div class="card">
      <h2>검증 방법 / 실험 프레임워크별 교차 비교 (실험 A · A-T · B 403격자 · 남북 · G1→ASOS66 · 트랙 S · 트랙 R)</h2>
      <div class="tbl-wrap" id="t5-framework-table"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Stage 2 사전 등록 채택 게이트 (90% 블록 부트스트랩 CI)</h2>
        <div class="tbl-wrap" id="t5-gate-table"></div>
        <h3>실험 C: 30년 체제(1993–2022) 및 누적학습 비교</h3>
        <div class="tbl-wrap" id="t5-expc-table"></div>
      </div>
      <div class="card">
        <h2>시간 분리 검증(A-T, 2017–2021) 403격자 초과 승온 진단</h2>
        <div class="chart-box" id="t5-warming-chart"></div>
        <h3>트랙 R: Pre_Task 원출력 (2022 누설 vs 2023–2026 표본외)</h3>
        <div class="tbl-wrap" id="t5-trackr-table"></div>
      </div>
    </div>
  </div>

  <!-- TAB 6: Spatial Maps & Gallery -->
  <div class="tab-panel" id="tab-maps">
    <div class="card">
      <h2><span>인터랙티브 한반도 0.25° 403격자 성능 지도 (실제 해안선 · 대한민국 17개 광역시도 · 북한 행정경계)</span><span style="font-size:11px;color:var(--muted);font-weight:500;">격자 호버 시 위·경도 및 개선폭 표시</span></h2>
      <div class="controls" id="t6-target-pills"></div>
      <div class="controls" id="t6-method-pills"></div>
      <div class="controls" id="t6-metric-pills"></div>
      <div class="grid-2" style="margin-top:8px;">
        <div>
          <h3 id="t6-left-title">좌: M0 RAW (보정 전)</h3>
          <div class="chart-box" id="t6-map-left"></div>
        </div>
        <div>
          <h3 id="t6-right-title">우: M1 평균편차 (현업 채택)</h3>
          <div class="chart-box" id="t6-map-right"></div>
        </div>
      </div>
      <div id="t6-map-legend" style="margin-top:8px;"></div>
      <div id="t6-map-credit" style="font-size:11px;color:var(--muted);margin-top:6px;"></div>
    </div>
    <div class="card">
      <h2>고해상도 한반도 0.25° 성능 지도 · 대표일 예측장 · 신뢰도/PIT · 종합 요약 (클릭 시 확대)</h2>
      <div class="gallery-grid" id="gallery-grid"></div>
    </div>
  </div>
</div>

<div class="tooltip" id="tooltip"></div>
<div id="lightbox" onclick="this.style.display='none'"><img id="lightbox-img" src="" alt="zoom" /></div>

<script>
const DATA = __PAYLOAD_JSON__;
const TARGET_LABELS = { t15m_week:"기온 · 주별 (W03–W06)", t15m_mon:"기온 · 월별 (M01–M03)", prcp_week:"강수 · 주별 (W03–W06)", prcp_mon:"강수 · 월별 (M01–M03)" };
const TARGET_SHORT = { t15m_week:"기온·주별", t15m_mon:"기온·월별", prcp_week:"강수·주별", prcp_mon:"강수·월별" };
const METHOD_COLORS = {
  M0:"#95a5a6", M1:"#1b4f72", M2:"#2e86c1", M3:"#5dade2", M4:"#2471a3",
  M5:"#d68910", M6:"#c0392b", M7:"#148f77", M8:"#7d3c98", M8_cemos:"#1abc9c", M9:"#a569bd", M10:"#5b2c6f"
};
const METRIC_INFO = {
  crpss: { label:"CRPSS (고정 평년)", higher:true, dec:4 },
  crpss_dt: { label:"CRPSS (탈추세 평년)", higher:true, dec:4 },
  rpss: { label:"RPSS (3분위)", higher:true, dec:4 },
  bss_bn: { label:"BSS (BN 저온/소우)", higher:true, dec:4 },
  bss_an: { label:"BSS (AN 고온/다우)", higher:true, dec:4 },
  area_mean_crpss: { label:"영역평균 CRPSS", higher:true, dec:4 },
  msss: { label:"MSSS (평균제곱오차 기술)", higher:true, dec:4 },
  acc: { label:"ACC (아노말리 상관)", higher:true, dec:4 },
  mae: { label:"MAE (낮을수록 우수)", higher:false, dec:3 },
  rmse: { label:"RMSE (낮을수록 우수)", higher:false, dec:3 },
  bias: { label:"Bias (0에 가까울수록 우수)", higher:null, dec:3 },
  spread_ratio: { label:"산포비 (1.0 이상적)", higher:null, dec:2 }
};

const tip = document.getElementById("tooltip");
function showTip(ev, html) {
  tip.innerHTML = html; tip.style.display = "block";
  tip.style.left = Math.min(window.innerWidth - 325, ev.clientX + 14) + "px";
  tip.style.top = Math.min(window.innerHeight - 190, ev.clientY + 14) + "px";
}
function hideTip() { tip.style.display = "none"; }
function fmt(v, d=4, sign=true) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  const n = Number(v); const s = n.toFixed(d);
  return (sign && n > 0) ? "+" + s : s;
}
function buildPills(id, items, active, cls, onChange) {
  const el = document.getElementById(id); el.innerHTML = "";
  items.forEach(([k, lbl]) => {
    const b = document.createElement("button");
    b.className = `pill ${cls} ${k===active?'active':''}`;
    b.textContent = lbl; b.onclick = () => onChange(k);
    el.appendChild(b);
  });
}
function mLabel(mc, target) {
  if (mc === "M8") {
    if (target && target.startsWith("t15m")) return "M8 EMOS";
    if (target === "prcp_week") return "M8 검열EMOS";
    if (target === "prcp_mon") return "M8 CSGD";
  }
  if (mc === "M8_cemos") return "M8 검열EMOS";
  if (mc === "M5" && target) return target.startsWith("t15m") ? "M5 DQM" : "M5 QM";
  return DATA.method_labels[mc] || mc;
}
function heatColor(v, metric, isPrcp=false) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "#f3f5f8";
  const n = Number(v);
  if (metric === "bias" || metric === "dry_bias_1mm") {
    const denom = metric === "dry_bias_1mm" ? 0.15 : (isPrcp ? 12.0 : 1.5);
    const a = Math.min(1, Math.abs(n) / denom);
    return n > 0 ? `rgba(231,76,60,${0.08+0.42*a})` : `rgba(41,128,185,${0.08+0.42*a})`;
  }
  if (metric === "mae" || metric === "rmse" || metric === "pinball_p90" || metric === "sqrt_mae") return "#f4f7fb";
  if (metric === "spread_ratio") {
    const d = Math.abs(n - 1.0);
    return d < 0.12 ? "rgba(30,132,73,0.18)" : (d > 0.25 ? "rgba(192,57,43,0.18)" : "rgba(214,137,16,0.16)");
  }
  if (n >= 0) return `rgba(30,132,73,${0.10 + 0.50*Math.min(1, n/0.35)})`;
  return `rgba(192,57,43,${0.08 + 0.42*Math.min(1, Math.abs(n)/0.25)})`;
}

// Header & KPI & QDM Callout
document.getElementById("meta-sha").textContent = "SHA-256: " + DATA.meta.selection_rule_sha256.slice(0, 12) + "…";
const kpiGrid = document.getElementById("kpi-grid");
Object.entries(TARGET_LABELS).forEach(([tag, lbl]) => {
  const t4 = DATA.p4.targets[tag], m1 = t4.exp_b_summaries.M1_k0, m0 = t4.exp_b_summaries.M0_raw;
  const bestRow = DATA.all_methods.filter(r => r.target === tag).sort((a,b) => b.exp_b_crpss - a.exp_b_crpss)[0];
  const div = document.createElement("div");
  div.className = "kpi-card" + (tag.startsWith("prcp") ? " prcp" : "");
  div.innerHTML = `<div class="kpi-title">${lbl}</div>
    <div class="kpi-main"><span>${fmt(m1.crpss_all,4)}</span><span class="tag-adopted">채택: M1</span></div>
    <div class="kpi-meta">
      <div><strong>RAW→M1</strong>: ${fmt(m0.crpss_all,3)} → <strong>${fmt(m1.crpss_all,3)}</strong> (RPSS ${fmt(m1.rpss_all,3)})</div>
      <div><strong>Stage 1b 주후보</strong>: <code>${t4.locked_primary_name}</code> · <strong>탐색 B 1위</strong>: <strong>${bestRow.label}</strong> (${fmt(bestRow.exp_b_crpss,4)})</div>
    </div>`;
  kpiGrid.appendChild(div);
});
const qdm = {}; DATA.all_methods.filter(r => r.spec_id === "M6").forEach(r => qdm[r.target] = r);
document.getElementById("qdm-callout").innerHTML = `
  <strong>▶ M6 (QDM, Cannon et al. 2015) 적용 확인:</strong> 실험 A(Stage 1a·1b)와 실험 B(230회 탐색) 모두에 인과 경험분포 <code>F_{m,p}</code>로 적용되었습니다.
  기온 실험 B에서 <strong>주별 ${fmt(qdm.t15m_week.exp_b_crpss,4)} / 월별 ${fmt(qdm.t15m_mon.exp_b_crpss,4)}</strong>(MAE M1과 공동 1위)로 승온 델타를 잘 보존했고, 강수에서도 기존 QM(M5)보다 우수(주별 ${fmt(qdm.prcp_week.exp_b_crpss,4)}, 월별 ${fmt(qdm.prcp_mon.exp_b_crpss,4)})했습니다. 각 탭에서 리드별·계절별·연도별·지표별 성능을 직접 비교할 수 있습니다.
`;

// Tabs
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  };
});

// ================= TAB 1: Overview =================
let s1 = { target: "t15m_week", metric: "exp_b_crpss", hm: "exp_b_crpss" };
function renderTab1() {
  buildPills("t1-target-pills", Object.entries(TARGET_SHORT), s1.target, "", k => { s1.target = k; renderTab1(); });
  buildPills("t1-metric-pills", [["exp_b_crpss","실험 B CRPSS"],["exp_b_rpss","실험 B RPSS"],["exp_a_crpss","실험 A CRPSS"],["exp_b_mae","실험 B MAE"]], s1.metric, "sec", k => { s1.metric = k; renderTab1(); });
  buildPills("t1-hm-pills", [["exp_b_crpss","B CRPSS"],["exp_b_rpss","B RPSS"],["exp_a_crpss","A CRPSS"],["exp_b_bias","B Bias"]], s1.hm, "sec", k => { s1.hm = k; renderTab1(); });

  const sub = DATA.all_methods.filter(r => r.target === s1.target).slice();
  const asc = s1.metric === "exp_b_mae";
  sub.sort((a,b) => asc ? (a[s1.metric]-b[s1.metric]) : ((b[s1.metric]??-9)-(a[s1.metric]??-9)));

  const W = 620, rowH = 30, padL = 135, padR = 78, padT = 14, padB = 28;
  const H = padT + padB + sub.length * rowH;
  const vals = sub.map(r => r[s1.metric] ?? 0);
  const vmin = asc ? 0 : Math.max(-0.45, Math.min(-0.10, Math.min(...vals)*1.15));
  const vmax = asc ? Math.max(...vals)*1.15 : Math.max(0.10, Math.max(...vals)*1.24);
  const xS = v => padL + ((Math.max(vmin, Math.min(vmax, v)) - vmin)/(vmax-vmin))*(W-padL-padR);
  const x0 = xS(0);

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
  for (let i=0;i<=5;i++) {
    const tv = vmin + i/5*(vmax-vmin), tx = xS(tv);
    svg += `<line x1="${tx}" y1="${padT}" x2="${tx}" y2="${H-padB}" stroke="#e6ecf4" stroke-dasharray="3,3"/>`;
    svg += `<text x="${tx}" y="${H-8}" text-anchor="middle" font-size="10" fill="#5a697c">${tv.toFixed(2)}</text>`;
  }
  svg += `<line x1="${x0}" y1="${padT-3}" x2="${x0}" y2="${H-padB}" stroke="#222" stroke-width="1.4"/>`;
  sub.forEach((r, idx) => {
    const y = padT + idx*rowH, v = r[s1.metric] ?? 0, xv = xS(v);
    const col = METHOD_COLORS[r.spec_id] || "#2e86c1";
    const pref = r.spec_id==="M1"?"★ ":(r.spec_id==="M6"?"▶ ":"");
    const fw = (r.spec_id==="M1"||r.spec_id==="M6")?"800":"600";
    svg += `<g class="t1-row" data-idx="${idx}" style="cursor:pointer;">`;
    svg += `<rect x="0" y="${y}" width="${W}" height="${rowH}" fill="transparent"/>`;
    svg += `<text x="${padL-7}" y="${y+rowH/2+4}" text-anchor="end" font-size="11" font-weight="${fw}" fill="${r.spec_id==='M6'?'#c0392b':(r.spec_id==='M1'?'#1b4f72':'#172334')}">${pref}${r.label}</text>`;
    svg += `<rect x="${Math.min(x0,xv)}" y="${y+5}" width="${Math.max(2,Math.abs(xv-x0))}" height="${rowH-10}" rx="4" fill="${col}" opacity="0.9"/>`;
    svg += `<text x="${v>=0?xv+5:xv-5}" y="${y+rowH/2+4}" text-anchor="${v>=0?'start':'end'}" font-size="10.5" font-weight="${fw}" fill="#172334">${asc?v.toFixed(3):fmt(v,4)}</text></g>`;
  });
  svg += `</svg>`;
  const box = document.getElementById("t1-bar-box"); box.innerHTML = svg;
  box.querySelectorAll(".t1-row").forEach(g => {
    const r = sub[Number(g.dataset.idx)];
    g.onmousemove = ev => showTip(ev, `<strong>${r.label} (${TARGET_SHORT[r.target]})</strong><br/>실험 B CRPSS: <b>${fmt(r.exp_b_crpss,4)}</b> · RPSS: <b>${fmt(r.exp_b_rpss,4)}</b><br/>Bias: ${fmt(r.exp_b_bias,3)} · MAE: ${Number(r.exp_b_mae).toFixed(3)} · 산포비: ${Number(r.exp_b_spread_ratio).toFixed(2)}<br/>실험 A CRPSS: <b>${fmt(r.exp_a_crpss,4)}</b>`);
    g.onmouseleave = hideTip;
  });

  // Heatmap
  const codes = ["M0","M1","M2","M3","M4","M5","M6","M7","M8","M9","M10"];
  const tgs = ["t15m_week","t15m_mon","prcp_week","prcp_mon"];
  let h = `<table><thead><tr><th class="left">기법</th>${tgs.map(t=>`<th style="text-align:center;">${TARGET_SHORT[t]}</th>`).join("")}</tr></thead><tbody>`;
  codes.forEach(c => {
    const d = DATA.method_definitions.find(x => x.code === c);
    h += `<tr class="${c==='M1'?'row-m1':(c==='M6'?'row-m6':'')}"><td class="left"><strong>${c}</strong> · ${d.name.split("·")[1].split("(")[0].trim()}</td>`;
    tgs.forEach(t => {
      const row = DATA.all_methods.find(r => r.target === t && r.spec_id === c);
      const val = row ? row[s1.hm] : null;
      const mKey = s1.hm === "exp_b_bias" ? "bias" : "crpss";
      h += `<td class="hm-cell" style="background:${heatColor(val,mKey)};">${s1.hm==='exp_b_bias'?fmt(val,2):fmt(val,4)}</td>`;
    });
    h += `</tr>`;
  });
  h += `</tbody></table>`;
  document.getElementById("t1-hm-box").innerHTML = h;
}

// Method Definitions Table
(() => {
  let h = `<table><thead><tr><th class="left" style="width:60px;">코드</th><th class="left" style="width:230px;">기법명</th><th class="left" style="width:110px;">분류</th><th class="left">수식 및 핵심 원리</th><th class="left">본 연구 적용 역할</th></tr></thead><tbody>`;
  DATA.method_definitions.forEach(d => {
    h += `<tr class="${d.code==='M1'?'row-m1':(d.code==='M6'?'row-m6':'')}"><td class="left"><strong>${d.code}</strong></td><td class="left"><strong>${d.name}</strong></td><td class="left"><span class="chip info">${d.category}</span></td><td class="left"><code>${d.formula}</code></td><td class="left">${d.role}</td></tr>`;
  });
  document.getElementById("method-def-table").innerHTML = h + `</tbody></table>`;
})();

// ================= TAB 2: By Lead Time =================
let s2 = { target: "t15m_week", metric: "crpss", activeMethods: new Set(["M0","M1","M3","M5","M6","M7","M8"]) };
function renderTab2() {
  const info = DATA.multidim.by_lead[s2.target];
  const leads = info.leads;
  const allM = Object.keys(info.methods);
  buildPills("t2-target-pills", Object.entries(TARGET_SHORT), s2.target, "", k => { s2.target = k; renderTab2(); });
  buildPills("t2-metric-pills", [["crpss","CRPSS"],["rpss","RPSS"],["bss_bn","BSS(BN)"],["bss_an","BSS(AN)"],["msss","MSSS"],["acc","ACC"],["mae","MAE"],["bias","Bias"],["spread_ratio","산포비"]], s2.metric, "sec", k => { s2.metric = k; renderTab2(); });

  // Toggle buttons for methods
  const togEl = document.getElementById("t2-method-toggles");
  togEl.innerHTML = `<span class="ctrl-label">표시 기법:</span>`;
  allM.forEach(mc => {
    const b = document.createElement("button");
    const on = s2.activeMethods.has(mc);
    b.className = "pill m-toggle " + (on ? "" : "off");
    b.style.borderColor = METHOD_COLORS[mc] || "#333";
    if (on) { b.style.background = METHOD_COLORS[mc] || "#333"; b.style.color = "#fff"; }
    b.textContent = mLabel(mc, s2.target);
    b.onclick = () => { if (s2.activeMethods.has(mc)) s2.activeMethods.delete(mc); else s2.activeMethods.add(mc); renderTab2(); };
    togEl.appendChild(b);
  });

  // Multi-line SVG chart
  const shown = allM.filter(mc => s2.activeMethods.has(mc));
  const vals = shown.flatMap(mc => leads.map(ld => info.methods[mc][ld][s2.metric]).filter(v => v !== null && v !== undefined));
  let vmin = vals.length ? Math.min(...vals) : -0.2, vmax = vals.length ? Math.max(...vals) : 0.4;
  const padY = Math.max(0.04, (vmax - vmin) * 0.14);
  vmin -= padY; vmax += padY;
  const W = 940, H = 330, padL = 62, padR = 26, padT = 22, padB = 42;
  const xS = i => padL + (i / Math.max(1, leads.length - 1)) * (W - padL - padR);
  const yS = v => padT + ((vmax - v) / (vmax - vmin)) * (H - padT - padB);

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
  // Highlight core leads W03-W06
  if (s2.target.endsWith("week")) {
    svg += `<rect x="${xS(1.65)}" y="${padT}" width="${xS(5.35)-xS(1.65)}" height="${H-padT-padB}" fill="#e8f4fd" opacity="0.5"/>`;
    svg += `<text x="${xS(3.5)}" y="${padT+14}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1b4f72">현업 핵심 전망 (W03–W06)</text>`;
  }
  for (let i=0;i<=5;i++) {
    const tv = vmin + i/5*(vmax-vmin), ty = yS(tv);
    svg += `<line x1="${padL}" y1="${ty}" x2="${W-padR}" y2="${ty}" stroke="#e5ebf3" stroke-dasharray="3,3"/>`;
    svg += `<text x="${padL-8}" y="${ty+4}" text-anchor="end" font-size="10.5" fill="#5a697c">${tv.toFixed(2)}</text>`;
  }
  const refLine = s2.metric === "spread_ratio" ? 1.0 : 0.0;
  if (vmin < refLine && vmax > refLine) {
    svg += `<line x1="${padL}" y1="${yS(refLine)}" x2="${W-padR}" y2="${yS(refLine)}" stroke="#222" stroke-width="1.3"/>`;
  }
  leads.forEach((ld, i) => svg += `<text x="${xS(i)}" y="${H-16}" text-anchor="middle" font-size="11.5" font-weight="800" fill="#172334">${ld}</text>`);

  shown.forEach(mc => {
    const col = METHOD_COLORS[mc] || "#333";
    const pts = leads.map((ld, i) => {
      const v = info.methods[mc][ld][s2.metric];
      return v === null || v === undefined ? null : `${xS(i)},${yS(v)}`;
    }).filter(Boolean).join(" ");
    const lw = (mc === "M1" || mc === "M6") ? 3.0 : 1.9;
    const dash = mc === "M0" ? "5,4" : (mc === "M5" ? "6,3,2,3" : "");
    svg += `<polyline fill="none" stroke="${col}" stroke-width="${lw}" stroke-dasharray="${dash}" points="${pts}"/>`;
    leads.forEach((ld, i) => {
      const v = info.methods[mc][ld][s2.metric];
      if (v === null || v === undefined) return;
      svg += `<circle cx="${xS(i)}" cy="${yS(v)}" r="${mc==='M1'||mc==='M6'?5:4}" fill="${col}" stroke="#fff" stroke-width="1" class="t2-pt" data-mc="${mc}" data-ld="${ld}" style="cursor:pointer;"/>`;
    });
  });
  svg += `</svg>`;
  const box = document.getElementById("t2-line-box"); box.innerHTML = svg;
  box.querySelectorAll(".t2-pt").forEach(c => {
    const mc = c.dataset.mc, ld = c.dataset.ld, m = info.methods[mc][ld];
    c.onmousemove = ev => showTip(ev, `<strong>${mLabel(mc, s2.target)} · ${ld}</strong><br/>CRPSS: <b>${fmt(m.crpss,4)}</b> · RPSS: <b>${fmt(m.rpss,4)}</b><br/>BSS(BN/AN): ${fmt(m.bss_bn,3)} / ${fmt(m.bss_an,3)}<br/>Bias: ${fmt(m.bias,3)} · MAE: ${fmt(m.mae,3,false)} · ACC: ${fmt(m.acc,3)}`);
    c.onmouseleave = hideTip;
  });

  // Heatmap Table
  document.getElementById("t2-tbl-tag").textContent = `${TARGET_LABELS[s2.target]} · ${METRIC_INFO[s2.metric].label}`;
  const dec = METRIC_INFO[s2.metric].dec, sign = METRIC_INFO[s2.metric].higher !== false && s2.metric !== "spread_ratio";
  const isPrcp2 = s2.target.startsWith("prcp");
  let h = `<table><thead><tr><th class="left">기법</th>${leads.map(ld=>`<th style="text-align:center;">${ld}</th>`).join("")}<th style="text-align:center;">핵심 리드 종합</th></tr></thead><tbody>`;
  allM.forEach(mc => {
    const cls = mc==="M1"?"row-m1":(mc==="M6"?"row-m6":"");
    const ov = DATA.multidim.by_metric_exp_b[s2.target][mc][s2.metric];
    h += `<tr class="${cls}"><td class="left"><strong>${mLabel(mc, s2.target)}</strong></td>`;
    leads.forEach(ld => {
      const v = info.methods[mc][ld][s2.metric];
      h += `<td class="hm-cell" style="background:${heatColor(v,s2.metric,isPrcp2)};">${fmt(v,dec,sign)}</td>`;
    });
    h += `<td class="hm-cell" style="background:${heatColor(ov,s2.metric,isPrcp2)}; border-left:2px solid #cbd5e1;">${fmt(ov,dec,sign)}</td></tr>`;
  });
  document.getElementById("t2-heat-table").innerHTML = h + `</tbody></table>`;
}

// ================= TAB 3: By Season & Calendar Month =================
let s3 = { exp: "B", target: "t15m_week", metric: "crpss" };
function renderTab3() {
  buildPills("t3-exp-pills", [["B","실험 B (2022–2026 독립 230회)"],["A","실험 A (1993–2016 교차검증 157회×24년)"]], s3.exp, "ter", k => { s3.exp = k; renderTab3(); });
  buildPills("t3-target-pills", Object.entries(TARGET_SHORT), s3.target, "", k => { s3.target = k; renderTab3(); });
  const mOpts = s3.exp === "B" ? [["crpss","CRPSS"],["rpss","RPSS"],["msss","MSSS"],["acc","ACC"],["mae","MAE"],["bias","Bias"]] : [["crpss","CRPSS"],["rpss","RPSS"],["msss","MSSS"],["mae","MAE"],["bias","Bias"]];
  if (!mOpts.some(x => x[0] === s3.metric)) s3.metric = "crpss";
  buildPills("t3-metric-pills", mOpts, s3.metric, "sec", k => { s3.metric = k; renderTab3(); });

  const sData = s3.exp === "B" ? DATA.multidim.by_season_exp_b[s3.target] : DATA.multidim.by_season_exp_a[s3.target];
  const mData = s3.exp === "B" ? DATA.multidim.by_month_exp_b[s3.target] : DATA.multidim.by_month_exp_a[s3.target];
  const seasons = [["MAM","봄(3–5)"],["JJA","여름(6–8)"],["SON","가을(9–11)"],["DJF","겨울(12–2)"]];
  const barMethods = ["M0","M1","M5","M6","M7","M8"];

  // Grouped 4-season bar chart
  const vals = seasons.flatMap(([sk]) => barMethods.map(mc => sData[mc]?.[sk]?.[s3.metric]).filter(v => v !== null && v !== undefined));
  let vmin = Math.min(0, Math.min(...vals)*1.18), vmax = Math.max(0.08, Math.max(...vals)*1.22);
  if (s3.metric === "crpss" || s3.metric === "rpss") vmin = Math.max(-0.6, vmin);
  const W = 580, H = 280, padL = 54, padR = 18, padT = 22, padB = 48;
  const yS = v => padT + ((vmax - Math.max(vmin, Math.min(vmax, v))) / (vmax - vmin)) * (H - padT - padB);
  const y0 = yS(0);
  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
  for (let i=0;i<=4;i++) {
    const tv = vmin + i/4*(vmax-vmin), ty = yS(tv);
    svg += `<line x1="${padL}" y1="${ty}" x2="${W-padR}" y2="${ty}" stroke="#e5ebf3" stroke-dasharray="3,3"/>`;
    svg += `<text x="${padL-6}" y="${ty+4}" text-anchor="end" font-size="10" fill="#5a697c">${tv.toFixed(2)}</text>`;
  }
  svg += `<line x1="${padL}" y1="${y0}" x2="${W-padR}" y2="${y0}" stroke="#222" stroke-width="1.2"/>`;
  const grpW = (W - padL - padR) / 4, bw = 16;
  seasons.forEach(([sk, slbl], si) => {
    const cx = padL + (si + 0.5) * grpW;
    barMethods.forEach((mc, mi) => {
      const v = sData[mc]?.[sk]?.[s3.metric];
      if (v === null || v === undefined) return;
      const bx = cx + (mi - (barMethods.length-1)/2) * (bw + 2) - bw/2;
      const yv = yS(v);
      svg += `<rect x="${bx}" y="${Math.min(y0,yv)}" width="${bw}" height="${Math.max(2,Math.abs(yv-y0))}" rx="2.5" fill="${METHOD_COLORS[mc]}" opacity="0.9" class="t3-bar" data-mc="${mc}" data-sk="${sk}" style="cursor:pointer;"/>`;
    });
    svg += `<text x="${cx}" y="${H-26}" text-anchor="middle" font-size="11" font-weight="700">${slbl}</text>`;
  });
  let lx = padL;
  barMethods.forEach(mc => {
    svg += `<rect x="${lx}" y="${H-13}" width="10" height="8" rx="2" fill="${METHOD_COLORS[mc]}"/><text x="${lx+13}" y="${H-6}" font-size="10" fill="#333">${mc}</text>`;
    lx += 68;
  });
  svg += `</svg>`;
  const sBox = document.getElementById("t3-season-bar"); sBox.innerHTML = svg;
  sBox.querySelectorAll(".t3-bar").forEach(b => {
    const mc = b.dataset.mc, sk = b.dataset.sk, d = sData[mc][sk];
    b.onmousemove = ev => showTip(ev, `<strong>${mLabel(mc, s3.target)} · ${sk} (실험 ${s3.exp})</strong><br/>CRPSS: <b>${fmt(d.crpss,4)}</b> · RPSS: ${fmt(d.rpss,4)}<br/>Bias: ${fmt(d.bias,3)} · MAE: ${fmt(d.mae,3,false)} · 사례: ${d.n_cases}`);
    b.onmouseleave = hideTip;
  });

  // 12-month cycle line chart
  const mVals = Array.from({length:12},(_,i)=>String(i+1)).flatMap(m => barMethods.map(mc => mData[mc]?.[m]?.[s3.metric]).filter(v => v !== null && v !== undefined));
  let mvmin = Math.max(-0.7, Math.min(...mVals)*1.12), mvmax = Math.max(0.10, Math.max(...mVals)*1.15);
  const mxS = i => padL + (i / 11) * (W - padL - padR);
  const myS = v => padT + ((mvmax - Math.max(mvmin, Math.min(mvmax, v))) / (mvmax - mvmin)) * (H - padT - padB);
  let msvg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
  for (let i=0;i<=4;i++) {
    const tv = mvmin + i/4*(mvmax-mvmin), ty = myS(tv);
    msvg += `<line x1="${padL}" y1="${ty}" x2="${W-padR}" y2="${ty}" stroke="#e5ebf3" stroke-dasharray="3,3"/>`;
    msvg += `<text x="${padL-6}" y="${ty+4}" text-anchor="end" font-size="10" fill="#5a697c">${tv.toFixed(2)}</text>`;
  }
  if (mvmin < 0 && mvmax > 0) msvg += `<line x1="${padL}" y1="${myS(0)}" x2="${W-padR}" y2="${myS(0)}" stroke="#222" stroke-width="1.2"/>`;
  for (let m=1;m<=12;m++) msvg += `<text x="${mxS(m-1)}" y="${H-24}" text-anchor="middle" font-size="10.5" font-weight="700">${m}월</text>`;
  barMethods.forEach(mc => {
    const pts = Array.from({length:12},(_,i)=>{
      const v = mData[mc]?.[String(i+1)]?.[s3.metric];
      return v===null||v===undefined ? null : `${mxS(i)},${myS(v)}`;
    }).filter(Boolean).join(" ");
    msvg += `<polyline fill="none" stroke="${METHOD_COLORS[mc]}" stroke-width="${mc==='M1'||mc==='M6'?2.6:1.7}" stroke-dasharray="${mc==='M0'?'4,3':''}" points="${pts}"/>`;
    for (let m=1;m<=12;m++) {
      const v = mData[mc]?.[String(m)]?.[s3.metric];
      if (v===null||v===undefined) continue;
      msvg += `<circle cx="${mxS(m-1)}" cy="${myS(v)}" r="3.4" fill="${METHOD_COLORS[mc]}" class="t3-mpt" data-mc="${mc}" data-m="${m}" style="cursor:pointer;"/>`;
    }
  });
  msvg += `</svg>`;
  const mBox = document.getElementById("t3-month-line"); mBox.innerHTML = msvg;
  mBox.querySelectorAll(".t3-mpt").forEach(c => {
    const mc = c.dataset.mc, m = c.dataset.m, d = mData[mc][m];
    c.onmousemove = ev => showTip(ev, `<strong>${mLabel(mc, s3.target)} · ${m}월 (실험 ${s3.exp})</strong><br/>CRPSS: <b>${fmt(d.crpss,4)}</b> · RPSS: ${fmt(d.rpss,4)}<br/>Bias: ${fmt(d.bias,3)} · MAE: ${fmt(d.mae,3,false)}`);
    c.onmouseleave = hideTip;
  });

  // Season table (4 seasons + dry/wet for prcp Exp B)
  document.getElementById("t3-tbl-tag").textContent = `실험 ${s3.exp} · ${TARGET_LABELS[s3.target]} · ${METRIC_INFO[s3.metric].label}`;
  const extraCols = (s3.exp === "B" && s3.target.startsWith("prcp")) ? [["DRY_NDJFM","건조기(11–3월)"],["WET_JJAS","우기(6–9월)"]] : [];
  const allCols = seasons.concat(extraCols);
  const dec = METRIC_INFO[s3.metric].dec, sign = METRIC_INFO[s3.metric].higher !== false;
  const isPrcp3 = s3.target.startsWith("prcp");
  let th = `<table><thead><tr><th class="left">기법</th>${allCols.map(([,l])=>`<th style="text-align:center;">${l}</th>`).join("")}</tr></thead><tbody>`;
  Object.keys(sData).forEach(mc => {
    th += `<tr class="${mc==='M1'?'row-m1':(mc==='M6'?'row-m6':'')}"><td class="left"><strong>${mLabel(mc, s3.target)}</strong></td>`;
    allCols.forEach(([sk]) => {
      const v = sData[mc]?.[sk]?.[s3.metric];
      th += `<td class="hm-cell" style="background:${heatColor(v,s3.metric,isPrcp3)};">${fmt(v,dec,sign)}</td>`;
    });
    th += `</tr>`;
  });
  document.getElementById("t3-season-table").innerHTML = th + `</tbody></table>`;
}

// ================= TAB 4: By Year (Exp B 2022–2026 & Exp A 1993–2016) =================
let s4 = { target: "t15m_week", metric: "crpss" };
function renderTab4() {
  buildPills("t4-target-pills", Object.entries(TARGET_SHORT), s4.target, "", k => { s4.target = k; renderTab4(); });
  buildPills("t4-metric-pills", [["crpss","CRPSS"],["rpss","RPSS"],["bias","Bias"],["mae","MAE"]], s4.metric, "sec", k => { s4.metric = k; renderTab4(); });

  const yb = DATA.multidim.by_year_exp_b[s4.target];
  const yrsB = yb.years;
  const bm = ["M0","M1","M5","M6","M7","M8"];
  const valsB = yrsB.flatMap(yr => bm.map(mc => yb.methods[mc]?.[String(yr)]?.[s4.metric]).filter(v => v !== null && v !== undefined));
  let vmin = Math.min(0, Math.min(...valsB)*1.18), vmax = Math.max(0.08, Math.max(...valsB)*1.22);
  if (s4.metric === "crpss" || s4.metric === "rpss") vmin = Math.max(-0.6, vmin);
  const W = 580, H = 285, padL = 54, padR = 16, padT = 20, padB = 48;
  const yS = v => padT + ((vmax - Math.max(vmin, Math.min(vmax, v))) / (vmax - vmin)) * (H - padT - padB);
  const y0 = yS(0);
  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
  for (let i=0;i<=4;i++) {
    const tv = vmin + i/4*(vmax-vmin), ty = yS(tv);
    svg += `<line x1="${padL}" y1="${ty}" x2="${W-padR}" y2="${ty}" stroke="#e5ebf3" stroke-dasharray="3,3"/>`;
    svg += `<text x="${padL-6}" y="${ty+4}" text-anchor="end" font-size="10" fill="#5a697c">${tv.toFixed(2)}</text>`;
  }
  svg += `<line x1="${padL}" y1="${y0}" x2="${W-padR}" y2="${y0}" stroke="#222" stroke-width="1.2"/>`;
  const grpW = (W - padL - padR) / yrsB.length, bw = 13;
  yrsB.forEach((yr, yi) => {
    const cx = padL + (yi + 0.5) * grpW;
    bm.forEach((mc, mi) => {
      const v = yb.methods[mc]?.[String(yr)]?.[s4.metric];
      if (v === null || v === undefined) return;
      const bx = cx + (mi - (bm.length-1)/2) * (bw + 1.5) - bw/2;
      const yv = yS(v);
      svg += `<rect x="${bx}" y="${Math.min(y0,yv)}" width="${bw}" height="${Math.max(2,Math.abs(yv-y0))}" rx="2" fill="${METHOD_COLORS[mc]}" opacity="0.9" class="t4-bar" data-mc="${mc}" data-yr="${yr}" style="cursor:pointer;"/>`;
    });
    svg += `<text x="${cx}" y="${H-26}" text-anchor="middle" font-size="11" font-weight="700">${yr}</text>`;
  });
  let lx = padL;
  bm.forEach(mc => { svg += `<rect x="${lx}" y="${H-13}" width="10" height="8" rx="2" fill="${METHOD_COLORS[mc]}"/><text x="${lx+13}" y="${H-6}" font-size="10" fill="#333">${mc}</text>`; lx += 68; });
  svg += `</svg>`;
  const bBox = document.getElementById("t4-year-b-bar"); bBox.innerHTML = svg;
  bBox.querySelectorAll(".t4-bar").forEach(b => {
    const mc = b.dataset.mc, yr = b.dataset.yr, d = yb.methods[mc][yr];
    b.onmousemove = ev => showTip(ev, `<strong>${mLabel(mc, s4.target)} · ${yr}년 (실험 B)</strong><br/>CRPSS: <b>${fmt(d.crpss,4)}</b> · RPSS: ${fmt(d.rpss,4)}<br/>Bias: ${fmt(d.bias,3)} · MAE: ${fmt(d.mae,3,false)} · 사례: ${d.n_cases}`);
    b.onmouseleave = hideTip;
  });

  // Exp B yearly table
  const dec = METRIC_INFO[s4.metric].dec, sign = METRIC_INFO[s4.metric].higher !== false;
  const isPrcp4 = s4.target.startsWith("prcp");
  let th = `<table><thead><tr><th class="left">기법</th>${yrsB.map(y=>`<th style="text-align:center;">${y}</th>`).join("")}</tr></thead><tbody>`;
  Object.keys(yb.methods).forEach(mc => {
    th += `<tr class="${mc==='M1'?'row-m1':(mc==='M6'?'row-m6':'')}"><td class="left"><strong>${mLabel(mc, s4.target)}</strong></td>`;
    yrsB.forEach(yr => {
      const v = yb.methods[mc]?.[String(yr)]?.[s4.metric];
      th += `<td class="hm-cell" style="background:${heatColor(v,s4.metric,isPrcp4)};">${fmt(v,dec,sign)}</td>`;
    });
    th += `</tr>`;
  });
  document.getElementById("t4-year-b-table").innerHTML = th + `</tbody></table>`;

  // Exp A 24-year time series (1993-2016)
  document.getElementById("t4-a-tag").textContent = `${TARGET_LABELS[s4.target]} · ${METRIC_INFO[s4.metric].label} (1993–2016 24개년)`;
  const ya = DATA.multidim.by_year_exp_a[s4.target];
  const yrsA = ya.years;
  const am = ["M1","M5","M6","M7","M8"].filter(mc => ya.methods[mc]);
  const valsA = yrsA.flatMap(yr => am.map(mc => ya.methods[mc]?.[String(yr)]?.[s4.metric]).filter(v => v !== null && v !== undefined));
  let avmin = Math.max(-0.5, Math.min(...valsA)*1.12), avmax = Math.max(0.12, Math.max(...valsA)*1.15);
  if (s4.metric === "mae") avmin = 0;
  const AW = 1120, AH = 270, aL = 56, aR = 24, aT = 18, aB = 42;
  const axS = i => aL + (i / (yrsA.length - 1)) * (AW - aL - aR);
  const ayS = v => aT + ((avmax - Math.max(avmin, Math.min(avmax, v))) / (avmax - avmin)) * (AH - aT - aB);
  let asvg = `<svg viewBox="0 0 ${AW} ${AH}" style="width:100%;height:auto;display:block;">`;
  for (let i=0;i<=4;i++) {
    const tv = avmin + i/4*(avmax-avmin), ty = ayS(tv);
    asvg += `<line x1="${aL}" y1="${ty}" x2="${AW-aR}" y2="${ty}" stroke="#e5ebf3" stroke-dasharray="3,3"/>`;
    asvg += `<text x="${aL-8}" y="${ty+4}" text-anchor="end" font-size="10.5" fill="#5a697c">${tv.toFixed(2)}</text>`;
  }
  if (avmin < 0 && avmax > 0) asvg += `<line x1="${aL}" y1="${ayS(0)}" x2="${AW-aR}" y2="${ayS(0)}" stroke="#222" stroke-width="1.2"/>`;
  yrsA.forEach((yr, i) => { if (i % 2 === 0 || i === yrsA.length-1) asvg += `<text x="${axS(i)}" y="${AH-20}" text-anchor="middle" font-size="10.5" font-weight="700">${yr}</text>`; });
  am.forEach(mc => {
    const pts = yrsA.map((yr, i) => {
      const v = ya.methods[mc]?.[String(yr)]?.[s4.metric];
      return v===null||v===undefined ? null : `${axS(i)},${ayS(v)}`;
    }).filter(Boolean).join(" ");
    asvg += `<polyline fill="none" stroke="${METHOD_COLORS[mc]}" stroke-width="${mc==='M1'||mc==='M8'?2.5:1.7}" points="${pts}"/>`;
    yrsA.forEach((yr, i) => {
      const v = ya.methods[mc]?.[String(yr)]?.[s4.metric];
      if (v===null||v===undefined) return;
      asvg += `<circle cx="${axS(i)}" cy="${ayS(v)}" r="3.4" fill="${METHOD_COLORS[mc]}" class="t4-apt" data-mc="${mc}" data-yr="${yr}" style="cursor:pointer;"/>`;
    });
  });
  let alx = aL;
  am.forEach(mc => { asvg += `<rect x="${alx}" y="${AH-10}" width="12" height="5" fill="${METHOD_COLORS[mc]}"/><text x="${alx+16}" y="${AH-5}" font-size="10.5" fill="#333">${mLabel(mc, s4.target)}</text>`; alx += 120; });
  asvg += `</svg>`;
  const aBox = document.getElementById("t4-year-a-line"); aBox.innerHTML = asvg;
  aBox.querySelectorAll(".t4-apt").forEach(c => {
    const mc = c.dataset.mc, yr = c.dataset.yr, d = ya.methods[mc][yr];
    c.onmousemove = ev => showTip(ev, `<strong>${mLabel(mc, s4.target)} · ${yr}년 (실험 A)</strong><br/>CRPSS: <b>${fmt(d.crpss,4)}</b> · RPSS: ${fmt(d.rpss,4)}<br/>Bias: ${fmt(d.bias,3)} · MAE: ${fmt(d.mae,3,false)}`);
    c.onmouseleave = hideTip;
  });

  // Compact 24-year summary (mean, min, max, #years > 0)
  let ath = `<table><thead><tr><th class="left">기법 (실험 A 1993–2016)</th><th>24년 평균</th><th>최소(연도)</th><th>최대(연도)</th><th>기후예보 초과 연도 수 (CRPSS &gt; 0)</th></tr></thead><tbody>`;
  Object.keys(ya.methods).forEach(mc => {
    const arr = yrsA.map(yr => [yr, ya.methods[mc]?.[String(yr)]?.crpss]).filter(([,v]) => v !== null && v !== undefined);
    const meanV = arr.reduce((s,[,v])=>s+v,0)/arr.length;
    const minP = arr.reduce((a,b)=>b[1]<a[1]?b:a);
    const maxP = arr.reduce((a,b)=>b[1]>a[1]?b:a);
    const posCnt = arr.filter(([,v])=>v>0).length;
    ath += `<tr class="${mc==='M1'?'row-m1':(mc==='M6'?'row-m6':'')}"><td class="left"><strong>${mLabel(mc, s4.target)}</strong></td><td class="${meanV>=0?'pos':'neg'}">${fmt(meanV,4)}</td><td>${fmt(minP[1],3)} (${minP[0]})</td><td>${fmt(maxP[1],3)} (${maxP[0]})</td><td><strong>${posCnt} / 24년</strong></td></tr>`;
  });
  document.getElementById("t4-year-a-table").innerHTML = ath + `</tbody></table>`;
}

// ================= TAB 5: By Verification Method & Metrics =================
let s5 = { target: "t15m_week" };
function renderTab5() {
  buildPills("t5-target-pills", Object.entries(TARGET_SHORT), s5.target, "", k => { s5.target = k; renderTab5(); });
  const mb = DATA.multidim.by_metric_exp_b[s5.target];
  const skillKeys = [["crpss","CRPSS"],["crpss_dt","탈추세CRPSS"],["rpss","RPSS"],["bss_bn","BSS(BN)"],["bss_an","BSS(AN)"],["area_mean_crpss","영역평균CRPSS"],["msss","MSSS"],["acc","ACC"]];
  const mList = ["M1","M6","M7","M8","M5","M0"];

  // Grouped multi-metric skill bar chart
  const vals = skillKeys.flatMap(([mk]) => mList.map(mc => mb[mc]?.[mk]).filter(v => v !== null && v !== undefined));
  let vmin = Math.max(-0.5, Math.min(0, Math.min(...vals)*1.15)), vmax = Math.max(0.15, Math.max(...vals)*1.20);
  const W = 1100, H = 265, padL = 56, padR = 20, padT = 18, padB = 48;
  const yS = v => padT + ((vmax - Math.max(vmin, Math.min(vmax, v))) / (vmax - vmin)) * (H - padT - padB);
  const y0 = yS(0);
  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
  for (let i=0;i<=4;i++) {
    const tv = vmin + i/4*(vmax-vmin), ty = yS(tv);
    svg += `<line x1="${padL}" y1="${ty}" x2="${W-padR}" y2="${ty}" stroke="#e5ebf3" stroke-dasharray="3,3"/>`;
    svg += `<text x="${padL-6}" y="${ty+4}" text-anchor="end" font-size="10.5" fill="#5a697c">${tv.toFixed(2)}</text>`;
  }
  svg += `<line x1="${padL}" y1="${y0}" x2="${W-padR}" y2="${y0}" stroke="#222" stroke-width="1.2"/>`;
  const gw = (W - padL - padR) / skillKeys.length, bw = 15;
  skillKeys.forEach(([mk, ml], ki) => {
    const cx = padL + (ki + 0.5) * gw;
    mList.forEach((mc, mi) => {
      const v = mb[mc]?.[mk];
      if (v === null || v === undefined) return;
      const bx = cx + (mi - (mList.length-1)/2)*(bw+2) - bw/2;
      const yv = yS(v);
      svg += `<rect x="${bx}" y="${Math.min(y0,yv)}" width="${bw}" height="${Math.max(2,Math.abs(yv-y0))}" rx="2.5" fill="${METHOD_COLORS[mc]}" opacity="0.9" class="t5-bar" data-mc="${mc}" data-mk="${mk}" data-ml="${ml}" style="cursor:pointer;"/>`;
    });
    svg += `<text x="${cx}" y="${H-26}" text-anchor="middle" font-size="10.8" font-weight="700">${ml}</text>`;
  });
  let lx = padL;
  mList.forEach(mc => { svg += `<rect x="${lx}" y="${H-12}" width="11" height="8" rx="2" fill="${METHOD_COLORS[mc]}"/><text x="${lx+14}" y="${H-5}" font-size="10.5" fill="#333">${mLabel(mc, s5.target)}</text>`; lx += 125; });
  svg += `</svg>`;
  const mBox = document.getElementById("t5-metric-bar"); mBox.innerHTML = svg;
  mBox.querySelectorAll(".t5-bar").forEach(b => {
    const mc = b.dataset.mc, mk = b.dataset.mk, ml = b.dataset.ml;
    b.onmousemove = ev => showTip(ev, `<strong>${mLabel(mc, s5.target)} · ${ml}</strong><br/>값: <b>${fmt(mb[mc][mk],4)}</b>`);
    b.onmouseleave = hideTip;
  });

  // Full 12+ metrics table for all methods M0-M8
  const isPrcp = s5.target.startsWith("prcp");
  const cols = [
    ["crpss","CRPSS"],["crpss_dt","탈추세CRPSS"],["rpss","RPSS"],["bss_bn","BSS(BN)"],["bss_an","BSS(AN)"],
    ["area_mean_crpss","영역CRPSS"],["bias","Bias"],["mae","MAE"],["rmse","RMSE"],["msss","MSSS"],["acc","ACC"],["spread_ratio","산포비"]
  ].concat(isPrcp ? [["pinball_p90","P90핀볼"],["sqrt_mae","√MAE"],["dry_bias_1mm","건조편차"]] : []);
  let h = `<table><thead><tr><th class="left">기법</th>${cols.map(([,l])=>`<th style="text-align:center;">${l}</th>`).join("")}</tr></thead><tbody>`;
  Object.keys(mb).forEach(mc => {
    h += `<tr class="${mc==='M1'?'row-m1':(mc==='M6'?'row-m6':'')}"><td class="left"><strong>${mLabel(mc, s5.target)}</strong></td>`;
    cols.forEach(([ck]) => {
      const v = mb[mc][ck];
      const info = METRIC_INFO[ck] || { dec:3, higher:false };
      const sign = info.higher !== false && ck !== "spread_ratio" && ck !== "pinball_p90" && ck !== "sqrt_mae";
      h += `<td class="hm-cell" style="background:${heatColor(v,ck,isPrcp)};">${fmt(v, info.dec, sign)}</td>`;
    });
    h += `</tr>`;
  });
  document.getElementById("t5-metric-table").innerHTML = h + `</tbody></table>`;
}

// Static cross-framework tables in Tab 5
(() => {
  // Framework comparison table
  let fh = `<table><thead><tr>
    <th class="left">대상</th><th>실험 A 157×24y<br/>(M1 / 주후보)</th><th>실험 A-T 2017–21<br/>(M1 / M7 / 추세기후)</th>
    <th>실험 B 403격자<br/>(M1 / 주후보 / M6 QDM)</th><th>실험 B 남한 / 북한<br/>(M1)</th>
    <th>G1→ASOS66 독립<br/>(M1 / 주후보)</th><th>트랙 S KMA62<br/>(M1 / 주후보)</th><th>트랙 R Pre_Task<br/>(2022누설 / 23–26표본외)</th>
  </tr></thead><tbody>`;
  Object.entries(TARGET_SHORT).forEach(([tag, st]) => {
    const t4 = DATA.p4.targets[tag], t3 = DATA.p3[tag];
    const b1 = t4.exp_b_summaries.M1_k0, bp = t4.exp_b_summaries.PRIMARY;
    const q = DATA.all_methods.find(r => r.target===tag && r.spec_id==="M6");
    const m1a = DATA.all_methods.find(r => r.target===tag && r.spec_id==="M1");
    const pa_row = DATA.p3[tag];
    const a1 = t4.asos_independent_check_on_g1.M1_k0, ap = t4.asos_independent_check_on_g1.PRIMARY;
    const s1 = t4.track_s_summary.M1_k0, sp = t4.track_s_summary.PRIMARY;
    const r22 = DATA.track_r[tag+"_2022_leaked"], r23 = DATA.track_r[tag+"_2023_2026_oos"];
    const atM1 = t3.exp_at_summary.M1_none.crpss_at, atM7 = t3.exp_at_summary.M7_52w_none.crpss_at, atTC = t3.exp_at_summary.TREND_CLIM.crpss_at;
    fh += `<tr>
      <td class="left"><strong>${st}</strong></td>
      <td>${fmt(m1a.exp_a_crpss,3)} / <b>${t3.primary_candidate}</b></td>
      <td>${fmt(atM1,3)} / ${fmt(atM7,3)} / ${fmt(atTC,3)}</td>
      <td><b class="${b1.crpss_all>=0?'pos':'neg'}">${fmt(b1.crpss_all,3)}</b> / ${fmt(bp.crpss_all,3)} / <span style="color:#c0392b;font-weight:700;">${fmt(q.exp_b_crpss,3)}</span></td>
      <td>${fmt(b1.crpss_south,3)} / ${fmt(b1.crpss_north,3)}</td>
      <td><b>${fmt(a1.crpss_asos66,3)}</b> / ${fmt(ap.crpss_asos66,3)}</td>
      <td><b>${fmt(s1.kma62_crpss,3)}</b> / ${fmt(sp.kma62_crpss,3)}</td>
      <td>${fmt(r22.crpss,3)} / ${fmt(r23.crpss,3)}</td>
    </tr>`;
  });
  document.getElementById("t5-framework-table").innerHTML = fh + `</tbody></table>`;

  // Stage 2 Gate Table
  let gh = `<table><thead><tr><th class="left">대상</th><th class="left">주후보</th><th class="left">1차 CRPS 차이 [90% CI]</th><th>남/북</th><th>RPS</th><th class="left">채택</th></tr></thead><tbody>`;
  Object.entries(TARGET_SHORT).forEach(([tag, st]) => {
    const t = DATA.p4.targets[tag], g = t.stage2_gate.gates;
    const p1 = g.superiority_primary_crps, ps = g.non_inferiority_south_crps, pn = g.non_inferiority_north_crps, pr = g.non_inferiority_secondary_rps;
    gh += `<tr><td class="left"><strong>${st}</strong></td><td class="left"><code>${t.locked_primary_name}</code></td><td class="left">${fmt(p1.mean_diff,4)} [${fmt(p1.ci_lo,4)}, ${fmt(p1.ci_hi,4)}] <span class="chip ${p1.passed?'pass':'fail'}">${p1.passed?'PASS':'FAIL'}</span></td><td><span class="chip ${ps.passed?'pass':'fail'}">남:${ps.passed?'P':'F'}</span> <span class="chip ${pn.passed?'pass':'fail'}">북:${pn.passed?'P':'F'}</span></td><td><span class="chip ${pr.passed?'pass':'fail'}">${pr.passed?'P':'F'}</span></td><td class="left"><b>${t.adopted_label}</b></td></tr>`;
  });
  document.getElementById("t5-gate-table").innerHTML = gh + `</tbody></table>`;

  // Exp C Table
  let ch = `<table><thead><tr><th class="left">대상</th><th>12회 24y고정</th><th>12회 30y고정</th><th>30y유지</th><th>218회 24y고정</th><th>218회 누적</th><th>누적채택</th></tr></thead><tbody>`;
  Object.entries(TARGET_SHORT).forEach(([tag, st]) => {
    const c = DATA.p4.targets[tag].exp_c_summary;
    ch += `<tr><td class="left"><strong>${st}</strong></td><td>${fmt(c.last12_24y_fixed_crpss,4)}</td><td>${fmt(c.last12_30y_fixed_matched_crpss,4)}</td><td><span class="chip ${c.operational_use_30y_when_available?'pass':'fail'}">${c.operational_use_30y_when_available?'유지':'24y'}</span></td><td>${fmt(c.first218_24y_fixed_crpss,4)}</td><td>${fmt(c.first218_24y_cumulative_crpss,4)}</td><td><span class="chip ${c.operational_use_cumulative?'pass':'info'}">${c.operational_use_cumulative?'채택':'고정'}</span></td></tr>`;
  });
  document.getElementById("t5-expc-table").innerHTML = ch + `</tbody></table>`;

  // A-T Warming SVG
  const yrs = [2017,2018,2019,2020,2021];
  const wW = DATA.p3.t15m_week.exp_at_warming_403.by_year_excess, wM = DATA.p3.t15m_mon.exp_at_warming_403.by_year_excess;
  const W = 540, H = 195, pL = 48, pR = 16, pT = 22, pB = 30;
  const yS = v => pT + ((1.1 - v) / 1.7) * (H - pT - pB), y0 = yS(0);
  let wsvg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
  [-0.5,0,0.5,1.0].forEach(v => { wsvg += `<line x1="${pL}" y1="${yS(v)}" x2="${W-pR}" y2="${yS(v)}" stroke="${v===0?'#222':'#e5ebf3'}" stroke-dasharray="${v===0?'':'3,3'}"/><text x="${pL-5}" y="${yS(v)+3}" text-anchor="end" font-size="10" fill="#5a697c">${fmt(v,1)}°C</text>`; });
  yrs.forEach((yr, i) => {
    const cx = pL + (i+0.5)/5*(W-pL-pR);
    [[wW[yr],-26,"#1b4f72"],[wM[yr],2,"#148f77"]].forEach(([v,dx,col]) => {
      const yv = yS(v);
      wsvg += `<rect x="${cx+dx}" y="${Math.min(y0,yv)}" width="24" height="${Math.max(2,Math.abs(yv-y0))}" rx="3" fill="${col}" opacity="0.88"/>`;
      wsvg += `<text x="${cx+dx+12}" y="${v>=0?yv-3:yv+10}" text-anchor="middle" font-size="9" fill="${col}" font-weight="700">${fmt(v,2)}</text>`;
    });
    wsvg += `<text x="${cx}" y="${H-10}" text-anchor="middle" font-size="10.5" font-weight="700">${yr}</text>`;
  });
  wsvg += `<text x="${pL}" y="13" font-size="10.5" font-weight="700" fill="#1b4f72">■ 주별 초과승온 (+0.267±0.243°C)</text><text x="${pL+245}" y="13" font-size="10.5" font-weight="700" fill="#148f77">■ 월별 초과승온 (+0.304±0.211°C)</text></svg>`;
  document.getElementById("t5-warming-chart").innerHTML = wsvg;

  // Track R Table
  let trh = `<table><thead><tr><th class="left">대상</th><th class="left">구간</th><th>CRPSS</th><th>RPSS(통일)</th><th>RPSS(원경계)</th><th>Bias</th></tr></thead><tbody>`;
  Object.entries(TARGET_SHORT).forEach(([tag, st]) => {
    [["2022_leaked","2022(누설)"],["2023_2026_oos","2023–26(표본외)"]].forEach(([k,kl]) => {
      const r = DATA.track_r[tag+"_"+k];
      trh += `<tr><td class="left"><strong>${st}</strong></td><td class="left">${kl}</td><td class="${r.crpss>=0?'pos':'neg'}">${fmt(r.crpss,4)}</td><td>${fmt(r.rpss_unified,4)}</td><td>${fmt(r.rpss_orig_thresh,4)}</td><td>${fmt(r.bias,3)}</td></tr>`;
    });
  });
  document.getElementById("t5-trackr-table").innerHTML = trh + `</tbody></table>`;
})();

// ================= TAB 6: Interactive Real-Boundary Korea Map & Gallery =================
let s6 = { target: "t15m_week", method: "M1_k0", metric: "crpss", showLabels: true };
const T6_METHOD_LABELS = {
  M1_k0: "M1 평균편차 (현업 채택)",
  PRIMARY: "Stage 1b 주 후보",
  M5_fair: "M5 DQM/QM (기존)",
  BACKUP_expl: "Stage 1b 예비 후보 (M8 CSGD 등)"
};
function _interpRGB(stops, t) {
  const c = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i], [t1, c1] = stops[i + 1];
    if (c >= t0 && c <= t1) {
      const f = (c - t0) / Math.max(1e-9, t1 - t0);
      const r = Math.round(c0[0] + f * (c1[0] - c0[0]));
      const g = Math.round(c0[1] + f * (c1[1] - c0[1]));
      const b = Math.round(c0[2] + f * (c1[2] - c0[2]));
      return `rgb(${r},${g},${b})`;
    }
  }
  const last = stops[stops.length - 1][1];
  return `rgb(${last[0]},${last[1]},${last[2]})`;
}
const CMAPS = {
  BrBG: [[0,[84,48,5]],[0.25,[191,129,45]],[0.5,[245,245,245]],[0.75,[53,151,143]],[1,[0,60,48]]],
  RdBu_r: [[0,[33,102,172]],[0.25,[146,197,222]],[0.5,[247,247,247]],[0.75,[244,165,130]],[1,[178,24,43]]],
  YlOrRd: [[0,[255,255,204]],[0.33,[254,217,118]],[0.66,[253,141,60]],[1,[189,0,38]]]
};
function _mapRange(target, metric) {
  const isT = target.startsWith("t15m"), isW = target.endsWith("week");
  if (metric === "crpss" || metric === "rpss") {
    const lim = isT ? (isW ? 0.40 : 0.55) : (isW ? 0.25 : 0.30);
    return { vmin: -lim, vmax: lim, cmap: "BrBG", unit: "skill" };
  }
  if (metric === "bias") {
    const lim = isT ? (isW ? 3.0 : 2.5) : (isW ? 12.0 : 30.0);
    return { vmin: -lim, vmax: lim, cmap: "RdBu_r", unit: isT ? "°C" : "mm" };
  }
  const lim = isT ? (isW ? 3.5 : 2.5) : (isW ? 28.0 : 65.0);
  return { vmin: 0, vmax: lim, cmap: "YlOrRd", unit: isT ? "°C" : "mm" };
}
function _buildMapSVG(values, otherValues, side, rangeInfo, showLabels) {
  const geo = DATA.korea_geo;
  const [lon0, lon1] = geo.lon_lim, [lat0, lat1] = geo.lat_lim;
  const aspect = geo.aspect || 1.269;
  const padL = 38, padR = 14, padT = 14, padB = 30;
  const plotW = 430;
  const plotH = Math.round(plotW * ((lat1 - lat0) / (lon1 - lon0)) * aspect);
  const W = padL + plotW + padR, H = padT + plotH + padB;
  const xS = lon => padL + ((lon - lon0) / (lon1 - lon0)) * plotW;
  const yS = lat => padT + ((lat1 - lat) / (lat1 - lat0)) * plotH;
  const cellW = (0.25 / (lon1 - lon0)) * plotW + 0.35;
  const cellH = (0.25 / (lat1 - lat0)) * plotH + 0.35;
  const clipId = "clip-kr-" + side;
  const toPath = segs => segs.map(pts => "M" + pts.map(([lo, la]) => `${xS(lo).toFixed(1)},${yS(la).toFixed(1)}`).join("L")).join("");

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:520px;height:auto;display:block;margin:0 auto;border:1px solid #d5e0eb;border-radius:8px;">`;
  svg += `<defs><clipPath id="${clipId}"><rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}"/></clipPath></defs>`;
  svg += `<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#eef4f9"/>`;
  // Graticule
  [124,126,128,130,132].forEach(lo => {
    const x = xS(lo);
    svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT+plotH}" stroke="#cbd5e1" stroke-dasharray="2,3" stroke-width="0.7"/>`;
    svg += `<text x="${x}" y="${H-10}" text-anchor="middle" font-size="10" fill="#475569">${lo}°E</text>`;
  });
  [34,36,38,40,42].forEach(la => {
    const y = yS(la);
    svg += `<line x1="${padL}" y1="${y}" x2="${padL+plotW}" y2="${y}" stroke="#cbd5e1" stroke-dasharray="2,3" stroke-width="0.7"/>`;
    svg += `<text x="${padL-5}" y="${y+3.5}" text-anchor="end" font-size="10" fill="#475569">${la}°N</text>`;
  });

  // Clipped data + real boundaries
  svg += `<g clip-path="url(#${clipId})">`;
  const stops = CMAPS[rangeInfo.cmap];
  DATA.grid_cells.forEach((cell, idx) => {
    const v = values[idx];
    if (v === null || v === undefined) return;
    const t = (v - rangeInfo.vmin) / Math.max(1e-9, rangeInfo.vmax - rangeInfo.vmin);
    const col = _interpRGB(stops, t);
    const rx = xS(cell.lon - 0.125), ry = yS(cell.lat + 0.125);
    svg += `<rect x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${cellW.toFixed(1)}" height="${cellH.toFixed(1)}" fill="${col}" class="t6-cell" data-idx="${idx}" data-side="${side}" style="cursor:crosshair;"/>`;
  });
  // Real vector layers (non-interactive pointer-events:none so cell tooltips work seamlessly)
  svg += `<g pointer-events="none" fill="none" stroke-linejoin="round" stroke-linecap="round">`;
  svg += `<path d="${toPath(geo.ne_coastline)}" stroke="#7c8b99" stroke-width="0.8" opacity="0.72"/>`;
  svg += `<path d="${toPath(geo.intl_borders)}" stroke="#2c3e50" stroke-width="1.05" opacity="0.85"/>`;
  svg += `<path d="${toPath(geo.prk_provinces)}" stroke="#334155" stroke-width="0.7" opacity="0.8"/>`;
  svg += `<path d="${toPath(geo.prk_outer)}" stroke="#111827" stroke-width="1.05" opacity="0.9"/>`;
  svg += `<path d="${toPath(geo.skorea_provinces)}" stroke="#ffffff" stroke-width="1.75" opacity="0.38"/>`;
  svg += `<path d="${toPath(geo.skorea_provinces)}" stroke="#111827" stroke-width="0.95" opacity="0.95"/>`;
  svg += `<path d="${toPath(geo.mdl_dmz)}" stroke="#ffffff" stroke-width="2.1" opacity="0.55"/>`;
  svg += `<path d="${toPath(geo.mdl_dmz)}" stroke="#0f172a" stroke-width="1.35" stroke-dasharray="4,2.5"/>`;
  if (showLabels) {
    geo.skorea_labels.forEach(lb => {
      const lx = xS(lb.lon), ly = yS(lb.lat);
      svg += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#0f172a" stroke="#ffffff" stroke-width="2.2" paint-order="stroke">${lb.short}</text>`;
    });
  }
  svg += `</g></g>`;
  svg += `<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="none" stroke="#64748b" stroke-width="1"/>`;
  svg += `</svg>`;
  return svg;
}
function renderTab6() {
  buildPills("t6-target-pills", Object.entries(TARGET_SHORT), s6.target, "", k => { s6.target = k; renderTab6(); });
  buildPills("t6-method-pills", Object.entries(T6_METHOD_LABELS), s6.method, "ter", k => { s6.method = k; renderTab6(); });
  buildPills("t6-metric-pills", [["crpss","CRPSS"],["rpss","RPSS"],["bias","Bias"],["mae","MAE"],["__lbl__", s6.showLabels ? "광역시도 명칭: ON" : "광역시도 명칭: OFF"]], s6.metric, "sec", k => {
    if (k === "__lbl__") { s6.showLabels = !s6.showLabels; } else { s6.metric = k; }
    renderTab6();
  });

  const gm = DATA.grid_maps[s6.target];
  const rawVals = gm.M0_raw[s6.metric];
  const cmpVals = gm[s6.method][s6.metric];
  const rInfo = _mapRange(s6.target, s6.metric);
  document.getElementById("t6-left-title").textContent = `좌: M0 RAW · ${METRIC_INFO[s6.metric].label}`;
  document.getElementById("t6-right-title").textContent = `우: ${T6_METHOD_LABELS[s6.method]} · ${METRIC_INFO[s6.metric].label}`;

  const leftEl = document.getElementById("t6-map-left");
  const rightEl = document.getElementById("t6-map-right");
  leftEl.innerHTML = _buildMapSVG(rawVals, cmpVals, "L", rInfo, s6.showLabels);
  rightEl.innerHTML = _buildMapSVG(cmpVals, rawVals, "R", rInfo, s6.showLabels);

  const bindCells = box => box.querySelectorAll(".t6-cell").forEach(el => {
    const idx = Number(el.dataset.idx);
    const cell = DATA.grid_cells[idx];
    const rv = rawVals[idx], cv = cmpVals[idx];
    const diff = (rv !== null && cv !== null) ? (cv - rv) : null;
    el.onmousemove = ev => showTip(ev, `<strong>${cell.south ? "남한" : "북한"} 0.25° 격자 (${cell.lat.toFixed(2)}°N, ${cell.lon.toFixed(2)}°E)</strong><br/>M0 RAW ${s6.metric.toUpperCase()}: <b>${fmt(rv,3)}</b><br/>${T6_METHOD_LABELS[s6.method]}: <b>${fmt(cv,3)}</b><br/>차이 (보정−RAW): <b>${fmt(diff,3)}</b> ${rInfo.unit}`);
    el.onmouseleave = hideTip;
  });
  bindCells(leftEl); bindCells(rightEl);

  // Horizontal colorbar legend
  const stops = CMAPS[rInfo.cmap].map(([p, rgb]) => `rgb(${rgb[0]},${rgb[1]},${rgb[2]}) ${Math.round(p*100)}%`).join(", ");
  document.getElementById("t6-map-legend").innerHTML = `
    <div style="display:flex;align-items:center;justify-content:center;gap:10px;font-size:11.5px;color:var(--muted);">
      <span><b>${rInfo.vmin}</b> ${rInfo.unit}</span>
      <div style="width:280px;height:13px;border-radius:4px;border:1px solid #cbd5e1;background:linear-gradient(90deg, ${stops});"></div>
      <span><b>${rInfo.vmax > 0 && rInfo.vmin < 0 ? '+'+rInfo.vmax : rInfo.vmax}</b> ${rInfo.unit}</span>
    </div>`;
  document.getElementById("t6-map-credit").textContent = DATA.korea_geo.credit;
}

(() => {
  const g = document.getElementById("gallery-grid");
  DATA.gallery.forEach(item => {
    const d = document.createElement("div"); d.className = "gal-item";
    d.innerHTML = `<img src="${item.src}" alt="${item.title}" /><div class="gal-cap">${item.title}</div>`;
    d.onclick = () => { document.getElementById("lightbox-img").src = item.src; document.getElementById("lightbox").style.display = "flex"; };
    g.appendChild(d);
  });
})();

renderTab1(); renderTab2(); renderTab3(); renderTab4(); renderTab5(); renderTab6();
</script>
</body>
</html>
"""


def main() -> None:
    import sys
    use_cache = "--use-cache" in sys.argv
    payload = build_dashboard_payload(use_cache=use_cache)
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
    out_path = GEMINI_ROOT / "reports" / "dashboard.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"[DASHBOARD] Generated 6-tab interactive dashboard: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
