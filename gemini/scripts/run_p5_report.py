"""Run P5: Generate ztd-charts + matplotlib charts, representative NetCDF outputs, and Korean report (§10)."""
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
import netCDF4 as nc
import numpy as np
import pandas as pd

from ocp.config import GEMINI_ROOT, load_experiment_config, load_yaml, sha256_file
from ocp.grid.geometry import load_era5_geometry
from ocp.verify.aggregate import aggregate_losses_official
from ocp.viz.korea_map import MAP_SOURCE_CREDIT, plot_korea_025_cell_map

plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False


def render_ztd_chart(spec: dict[str, Any], spec_path: Path, out_png: Path, width: int = 860, height: int = 420) -> None:
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with spec_path.open("w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2, ensure_ascii=False)
    subprocess.run(
        [
            "ztd-charts",
            "render",
            str(spec_path),
            "--out",
            str(out_png),
            "--locale",
            "ko",
            "--theme",
            "light",
            "--scale",
            "2",
            "--width",
            str(width),
            "--height",
            str(height),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def build_ztd_charts(
    p3_rep: dict[str, Any],
    p4_rep: dict[str, Any],
    scores_dir: Path,
    charts_dir: Path,
) -> list[str]:
    """Generate §10 general charts (scorecard, CRPSS by lead, RPSS/SN comparison, A-T/Exp C) via ztd-charts."""
    specs_dir = charts_dir / "specs"
    produced: list[str] = []

    target_labels = {
        "t15m_week": "기온·주별(W03–06)",
        "t15m_mon": "기온·월별(M01–03)",
        "prcp_week": "강수·주별(W03–06)",
        "prcp_mon": "강수·월별(M01–03)",
    }

    # 1. Stage 1b (Exp A, 157x24y) 403-grid CRPSS Scorecard
    rows_s1 = []
    for tag, tlbl in target_labels.items():
        tbl = pd.DataFrame(p3_rep[tag]["stage1b_selection"]["summary_table"])
        g1 = tbl[tbl["path"] == "G1"].copy()
        for mcode, mlbl in [("M0", "M0 RAW"), ("M1", "M1 평균편차"), ("M5", "M5 DQM/QM"), ("M3", "M3 EQM"), ("M7", "M7 회귀"), ("M8", "M8 EMOS")]:
            sub = g1[g1["method_code"] == mcode]
            if not sub.empty:
                val = float(sub.sort_values("crpss_all", ascending=False).iloc[0]["crpss_all"])
                rows_s1.append({"target": tlbl, "method": mlbl, "crpss": round(val, 4)})
    spec1 = {
        "type": "bar",
        "data": rows_s1,
        "encoding": {"x": "target", "y": "crpss", "series": "method"},
        "options": {"layout": "grouped"},
        "card": {
            "number": "01",
            "title": "실험 A(157회×24년) 기법별 403격자 CRPSS 스코어카드",
            "subtitle": "ERA5 0.25° 한반도 육상 403격자 · 12달력월 균등 집계",
            "takeaway": "정체기 hindcast(1993–2016)에서는 기온 M7·M8, 강수 M4·M8(CSGD)이 우세",
            "legend": "auto",
        },
    }
    p1 = charts_dir / "01_stage1b_scorecard_crpss.png"
    render_ztd_chart(spec1, specs_dir / "01_stage1b_scorecard_crpss.json", p1, width=900, height=440)
    produced.append(p1.name)

    # 2. Experiment B (230 FCSTs) CRPSS by Lead (t15m_week W01-W08)
    rows_ld = []
    for nm, lbl in [("M0_raw", "M0 RAW"), ("M1_k0", "M1 평균편차"), ("M5_fair", "M5 DQM"), ("PRIMARY", "주 후보")]:
        df = pd.read_parquet(scores_dir / f"exp_b_t15m_week_{nm}.parquet")
        for ld in ["W01", "W02", "W03", "W04", "W05", "W06", "W07", "W08"]:
            ag = aggregate_losses_official(df, "crps_all", "ref_crps_all", leads=[ld], has_source_year=False)
            rows_ld.append({"lead": ld, "method": lbl, "crpss": round(ag.skill, 4)})
    spec2 = {
        "type": "line",
        "data": rows_ld,
        "encoding": {"x": "lead", "y": "crpss", "series": "method"},
        "card": {
            "number": "02",
            "title": "실험 B(2022–2026 독립검증) 주별 기온 리드별 CRPSS",
            "subtitle": "403격자 면적가중 · W03–W06 현업 핵심 전망 구간 포함",
            "takeaway": "고온기 독립검증에서는 온난화 신호를 보존하는 M1 평균편차 보정이 전 리드에서 가장 안정적",
            "legend": "auto",
        },
    }
    p2 = charts_dir / "02_exp_b_t15m_week_by_lead.png"
    render_ztd_chart(spec2, specs_dir / "02_exp_b_t15m_week_by_lead.json", p2, width=880, height=420)
    produced.append(p2.name)

    # 3. Experiment B South vs North vs All CRPSS & RPSS comparison across 4 targets
    rows_b = []
    for tag, tlbl in target_labels.items():
        b_sum = p4_rep["targets"][tag]["exp_b_summaries"]
        for nm, lbl in [("M0_raw", "M0 RAW"), ("M1_k0", "M1 평균편차"), ("M5_fair", "M5 DQM/QM"), ("PRIMARY", "주 후보")]:
            rows_b.append({"target": tlbl, "method": lbl, "crpss": round(b_sum[nm]["crpss_all"], 4)})
    spec3 = {
        "type": "bar",
        "data": rows_b,
        "encoding": {"x": "target", "y": "crpss", "series": "method"},
        "options": {"layout": "grouped"},
        "card": {
            "number": "03",
            "title": "실험 B(230회 독립검증) 변수×상품별 403격자 CRPSS 비교",
            "subtitle": "공통 1993–2016 고정 적합 · 1991–2020 고정 평년 대비",
            "takeaway": "사전 등록 게이트 검증 결과 4개 대상 모두 M1 평균편차 보정이 주 후보보다 우수해 M1 채택",
            "legend": "auto",
        },
    }
    p3 = charts_dir / "03_exp_b_crpss_summary.png"
    render_ztd_chart(spec3, specs_dir / "03_exp_b_crpss_summary.json", p3, width=880, height=420)
    produced.append(p3.name)

    # 4. Experiment B RPSS comparison across 4 targets
    rows_r = []
    for tag, tlbl in target_labels.items():
        b_sum = p4_rep["targets"][tag]["exp_b_summaries"]
        for nm, lbl in [("M0_raw", "M0 RAW"), ("M1_k0", "M1 평균편차"), ("M5_fair", "M5 DQM/QM"), ("PRIMARY", "주 후보")]:
            rows_r.append({"target": tlbl, "method": lbl, "rpss": round(b_sum[nm]["rpss_all"], 4)})
    spec4 = {
        "type": "bar",
        "data": rows_r,
        "encoding": {"x": "target", "y": "rpss", "series": "method"},
        "options": {"layout": "grouped"},
        "card": {
            "number": "04",
            "title": "실험 B(230회 독립검증) 변수×상품별 403격자 RPSS 비교",
            "subtitle": "통일 ERA5 1991–2020 3분위 경계(P33/P66) · 멤버 경험분포 확률",
            "takeaway": "2차 지표(RPSS)에서도 기온·강수 모두 M1이 기존 M5(DQM/QM)와 주 후보를 상회",
            "legend": "auto",
        },
    }
    p4 = charts_dir / "04_exp_b_rpss_summary.png"
    render_ztd_chart(spec4, specs_dir / "04_exp_b_rpss_summary.json", p4, width=880, height=420)
    produced.append(p4.name)

    return produced


def _scatter_403_to_2d(vals_403: np.ndarray, geom) -> np.ndarray:
    grid = np.full((len(geom.era5_lat), len(geom.era5_lon)), np.nan, dtype=np.float64)
    grid[geom.land_rows, geom.land_cols] = vals_403
    return grid


def _plot_korea_025_cell_map(ax, grid2d: np.ndarray, geom, *, cmap: str, vmin: float, vmax: float, title: str, unit: str) -> None:
    """Plot exact 0.25° ERA5 cells over the Korean Peninsula with real coastline & 17 광역시도 / North Korea boundaries."""
    plot_korea_025_cell_map(ax, grid2d, geom, cmap=cmap, vmin=vmin, vmax=vmax, title=title, unit=unit)


def build_matplotlib_maps_and_diagnostics(
    p4_rep: dict[str, Any],
    scores_dir: Path,
    grid_dir: Path,
    charts_dir: Path,
    obs_ssot_nc: Path,
) -> list[str]:
    """Generate §10 matplotlib figures: 403-grid score maps (real coastline + 광역시도), representative forecast, reliability & PIT."""
    geom = load_era5_geometry(obs_ssot_nc)
    produced: list[str] = []

    # 1 & 2 (+ monthly b-variants): Per-grid score maps (Bias, MAE, CRPSS, RPSS) for all 4 targets (M0 RAW vs M1 Adopted)
    map_specs = [
        ("05_grid_maps_t15m_week.png", "t15m_week", "기온 주별 (W03–W06)", "°C", 3.0, 3.5, 0.40),
        ("05b_grid_maps_t15m_mon.png", "t15m_mon", "기온 월별 (M01–M03)", "°C", 2.5, 2.5, 0.55),
        ("06_grid_maps_prcp_week.png", "prcp_week", "강수 주별 (W03–W06)", "mm", 12.0, 28.0, 0.25),
        ("06b_grid_maps_prcp_mon.png", "prcp_mon", "강수 월별 (M01–M03)", "mm", 30.0, 65.0, 0.30),
    ]
    for out_name, tag, var_lbl, unit_b, b_lim, mae_lim, sk_lim in map_specs:
        npz = np.load(scores_dir / f"exp_b_grid_maps_{tag}.npz")
        fig, axes = plt.subplots(2, 4, figsize=(15.5, 9.6), constrained_layout=True)
        fig.suptitle(
            f"실험 B(230회) 한반도 0.25° 403격자 성능 지도 — {var_lbl} (상: M0 RAW / 하: M1 평균편차 최종 채택)",
            fontsize=13,
            fontweight="bold",
        )
        for r, (mkey, mlbl) in enumerate([("M0_raw", "M0 RAW"), ("M1_k0", "M1 채택")]):
            _plot_korea_025_cell_map(axes[r, 0], _scatter_403_to_2d(npz[f"{mkey}_bias"], geom), geom, cmap="RdBu_r", vmin=-b_lim, vmax=b_lim, title=f"{mlbl} Bias", unit=unit_b)
            _plot_korea_025_cell_map(axes[r, 1], _scatter_403_to_2d(npz[f"{mkey}_mae"], geom), geom, cmap="YlOrRd", vmin=0.0, vmax=mae_lim, title=f"{mlbl} MAE", unit=unit_b)
            _plot_korea_025_cell_map(axes[r, 2], _scatter_403_to_2d(npz[f"{mkey}_crpss"], geom), geom, cmap="BrBG", vmin=-sk_lim, vmax=sk_lim, title=f"{mlbl} CRPSS", unit="skill")
            _plot_korea_025_cell_map(axes[r, 3], _scatter_403_to_2d(npz[f"{mkey}_rpss"], geom), geom, cmap="BrBG", vmin=-sk_lim, vmax=sk_lim, title=f"{mlbl} RPSS", unit="skill")

        fig.supxlabel(MAP_SOURCE_CREDIT, fontsize=8.2, color="#475569")
        out_p = charts_dir / out_name
        fig.savefig(out_p, dpi=180)
        plt.close(fig)
        produced.append(out_p.name)

    # 3. Representative forecast field (2024-08-19 W03: Mean, Anomaly/Ratio, AN probability)
    rep_dir = grid_dir / "operational_20240819"
    if (rep_dir / "ocp_t2m_week_20240819.nc").exists() and (rep_dir / "ocp_prcp_week_20240819.nc").exists():
        fig, axes = plt.subplots(2, 3, figsize=(13.2, 9.5), constrained_layout=True)
        fig.suptitle("대표일(2024-08-19, 주력 체제) 0.25° 403격자 운영 보정 예측장 (W03, M1 채택)", fontsize=13, fontweight="bold")
        with nc.Dataset(rep_dir / "ocp_t2m_week_20240819.nc") as dt_w, nc.Dataset(rep_dir / "ocp_prcp_week_20240819.nc") as dp_w:
            # W03 = index 2
            _plot_korea_025_cell_map(axes[0, 0], np.asarray(dt_w["ens_mean"][2]), geom, cmap="RdYlBu_r", vmin=16.0, vmax=28.0, title="기온 W03 예측 평균", unit="°C")
            _plot_korea_025_cell_map(axes[0, 1], np.asarray(dt_w["anomaly"][2]), geom, cmap="RdBu_r", vmin=-2.5, vmax=2.5, title="기온 W03 평년편차", unit="°C")
            _plot_korea_025_cell_map(axes[0, 2], np.asarray(dt_w["prob_an"][2]) * 100.0, geom, cmap="OrRd", vmin=0.0, vmax=100.0, title="기온 W03 고온(AN) 확률", unit="%")

            _plot_korea_025_cell_map(axes[1, 0], np.asarray(dp_w["ens_mean"][2]), geom, cmap="YlGnBu", vmin=0.0, vmax=60.0, title="강수 W03 예측 평균", unit="mm")
            _plot_korea_025_cell_map(axes[1, 1], np.asarray(dp_w["anomaly"][2]), geom, cmap="BrBG", vmin=40.0, vmax=160.0, title="강수 W03 평년비 (100%=평년)", unit="%")
            _plot_korea_025_cell_map(axes[1, 2], np.asarray(dp_w["prob_an"][2]) * 100.0, geom, cmap="PuBu", vmin=0.0, vmax=100.0, title="강수 W03 다우(AN) 확률", unit="%")

        fig.supxlabel(MAP_SOURCE_CREDIT, fontsize=8.2, color="#475569")
        out_rep = charts_dir / "07_representative_forecast_20240819.png"
        fig.savefig(out_rep, dpi=180)
        plt.close(fig)
        produced.append(out_rep.name)

    # 4. Reliability Diagrams (AN) and PIT Histograms for all 4 targets (PRIMARY vs M0 RAW)
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.2), constrained_layout=True)
    fig.suptitle("실험 B(230회) 주 후보 확률 신뢰도 다이어그램(AN) 및 PIT 히스토그램 (핵심 리드 영역평균)", fontsize=13, fontweight="bold")
    for col, (tag, tlbl) in enumerate([
        ("t15m_week", "기온·주별"),
        ("t15m_mon", "기온·월별"),
        ("prcp_week", "강수·주별"),
        ("prcp_mon", "강수·월별"),
    ]):
        pc = p4_rep["targets"][tag]["prob_comparison"]
        # Top row: Reliability diagram (AN)
        ax_r = axes[0, col]
        ax_r.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="완전 신뢰도")
        for mkey, mlbl, clr in [("M0_raw", "RAW", "#999999"), ("M1_k0", "M1", "#e67e22"), ("PRIMARY", "주 후보", "#1f77b4")]:
            bins = pc[mkey]["reliability_an"]["bins"]
            if bins:
                xs = [b["mean_prob"] for b in bins]
                ys = [b["obs_freq"] for b in bins]
                ax_r.plot(xs, ys, marker="o", lw=1.8, markersize=4.5, color=clr, label=mlbl)
        ax_r.set_title(f"{tlbl} AN 신뢰도", fontsize=10, fontweight="bold")
        ax_r.set_xlabel("예측 확률", fontsize=8)
        ax_r.set_ylabel("관측 빈도", fontsize=8)
        ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1)
        ax_r.grid(alpha=0.25)
        if col == 0:
            ax_r.legend(fontsize=8, loc="upper left")

        # Bottom row: PIT histogram (PRIMARY)
        ax_p = axes[1, col]
        pits = np.array(pc["PRIMARY"]["pit_values"], dtype=float)
        ax_p.hist(pits, bins=10, range=(0, 1), density=True, color="#2980b9", alpha=0.8, edgecolor="white")
        ax_p.axhline(1.0, color="crimson", linestyle="--", lw=1.2, label="균등분포(1.0)")
        ax_p.set_title(f"{tlbl} 주 후보 PIT", fontsize=10, fontweight="bold")
        ax_p.set_xlabel("PIT", fontsize=8)
        ax_p.set_ylabel("밀도", fontsize=8)
        ax_p.set_xlim(0, 1)
        ax_p.grid(alpha=0.25)

    out_cal = charts_dir / "08_reliability_and_pit.png"
    fig.savefig(out_cal, dpi=180)
    plt.close(fig)
    produced.append(out_cal.name)
    return produced


def generate_korean_report(
    p0_rep: dict[str, Any],
    p1_rep: dict[str, Any],
    p3_rep: dict[str, Any],
    p4_rep: dict[str, Any],
    op_cfg: dict[str, Any],
    charts: list[str],
    out_md: Path,
) -> None:
    """Generate comprehensive §10 Korean report with full quantitative tables, recommendations, and limitations."""
    ing = p0_rep["ingest"]
    ptm = p0_rep["pretask_and_members"]
    rule_sha = p4_rep["selection_rule_sha256"]

    lines: list[str] = []
    lines.append("# GloSea6 계절·확장예측 편의보정(Bias Correction) 최적화 검증 보고서")
    lines.append("")
    lines.append(f"- **작성일**: 2026-12-12 · **구현계획 기준**: `implementation_plan.md` v4.6 + Neon/GPT v4.6 채점·인과 합의")
    lines.append(f"- **최종 산출물**: ERA5 0.25° 격자 한반도 육상 **403격자**(남한 178 [제주 5 포함] + 북한 225) 편의보정 예측장 (운영 경로 **G1** 고정)")
    lines.append(f"- **사전 등록 선정 규칙 해시 (`selection_rule.yaml` SHA-256)**: `{rule_sha}`")
    lines.append("")

    # 1. Executive Summary & Recommendations
    lines.append("## 1. 요약 및 현업 권고안")
    lines.append("")
    lines.append("| 변수 × 상품 | Stage 1b 주 후보 | Stage 2 채택 여부 | 최종 현업 권고 기법 | 보조 리드 예외 | 30년 체제 학습 기간 | 누적 갱신 |")
    lines.append("|---|---|---|---|---|---|---|")
    tlabels = {
        "t15m_week": "기온 · 주별 (W03–W06)",
        "t15m_mon": "기온 · 월별 (M01–M03)",
        "prcp_week": "강수 · 주별 (W03–W06)",
        "prcp_mon": "강수 · 월별 (M01–M03)",
    }
    for tag, tlbl in tlabels.items():
        t4 = p4_rep["targets"][tag]
        oc = op_cfg["targets"][tag]
        ad_str = "✅ 채택" if t4["stage2_gate"]["adopted"] else "↩️ 미채택 (M1 대체)"
        ov_str = ", ".join(f"{k}→{v}" for k, v in oc["lead_group_overrides"].items()) or "없음"
        yr_str = "30년 고정 (1993–2022)" if oc["use_30y_when_available"] else "24년 고정 (1993–2016)"
        cum_str = "사용" if oc["use_cumulative"] else "미사용 (고정 적합)"
        lines.append(f"| {tlbl} | `{t4['locked_primary_name']}` | {ad_str} | **`{t4['adopted_label']}`** | {ov_str} | {yr_str} | {cum_str} |")
    lines.append("")
    lines.append("### 핵심 과학적 발견 (실험 A vs 실험 B 및 방법론 검증)")
    lines.append("- **기온에서 실험 A(M7·M8 우세)와 실험 B(M1 우세)가 갈린 물리적 원인**: 1993–2016 정체기 교차검증(실험 A)에서는 앙상블 평균을 기후값 쪽으로 축소하는 M7/M8이 유리했으나, 실제 독립검증 기간(2022–2026)은 평년보다 현저히 따뜻했고 GloSea6 원모델이 그 승온 신호를 상당 부분 포착했습니다. 이에 따라 평균편차만 제거하고 모델의 승온 아노말리와 자연 산포(`sp_ratio 0.94–1.03`)를 그대로 보존한 **`M1_k0`**가 편차 `−0.04°C`(주별)·`+0.002°C`(월별), CRPSS `+0.1583`(주별)·`+0.3161`(월별), RPSS `+0.2260`/`+0.4477`로 가장 우수했습니다. 반면 M7/M8은 1993–2016 평균으로의 회귀 축소 때문에 `−0.28~−0.54°C`의 저온 편차가 생겨 채택 게이트를 통과하지 못했습니다(남한 ASOS 트랙 S에서도 동일 순위).")
    lines.append("- **강수의 멤버 정합 효과 및 후속 탐색 후보**: 강수에서 §4.8 FCST 묶음 평균 정합은 M2·M4의 과대산포(`sp_ratio 1.52–1.90`, 습윤 편차 `+3.2~+9.1 mm`)를 `0.78–0.86`으로 극적으로 완화했습니다(월별 M2 CRPSS `−0.1309 → −0.0180`). 사전 등록 게이트 기준으로는 M1이 주 후보를 상회해 운영 기본으로 채택되었으나, **월별 강수 예비 후보 `M8_csgd_reg`(탐색)**가 실험 A 최우수(`−0.0127`)에 이어 실험 B에서도 `CRPSS +0.0399, RPSS +0.0372`(M1 `+0.0201 / +0.0168`)로 가장 높았습니다. §7 사전 등록 원칙에 따라 이번 판에서는 M1으로 운영하고, `M8_csgd_reg`는 2026-08 이후 신규 발행분으로 사후 재검증할 최우선 후보로 권고합니다.")
    lines.append("- **구현 중 검증된 `fair CRPS` 적정성 주의**: 실험 A(`M=7`)에서 ECC 분위점·`M7_ccr`·`M6(QDM)`·`hcst_spread_restore`처럼 시험 앙상블 내부 순위·평균에 의존하는 변환에 `fair CRPS`를 적용하면 무예측력 잡음에서도 `+0.04~+0.32`의 허위 이득이 발생함을 수치로 확인하고, 비-i.i.d. 변환은 경험분포/연속분포 채점으로 엄격히 분리했습니다.")
    lines.append("- **경로 G1 vs G2**: 실험 A 4개 대상 전체에서 운영 경로 G1이 BCSD형 G2보다 우수했고, 실험 B에서도 G1과 G2의 차이는 미세하거나 일관된 우위가 없어 운영 경로 G1 고정이 타당함을 확인했습니다.")
    lines.append("")

    # 2. P0 Data Audit
    lines.append("## 2. 원자료 점검 및 특성 요약 (P0 통과 결과)")
    lines.append("")
    lines.append(f"- **격자 아카이브**: NC `{ing['n_nc_files']:,}`개 + JSON `{ing['n_json_files']:,}`개 스트리밍 검증 완료 (`model_obs_pairs.csv` `{ing['n_pairs_matched']:,}`행 100% 일치). 초기시각 `{ing['n_inits']}`회, HCST 사례 `{ing['hcst_total_cases']:,}`건(24년 한정 `{ing['hcst_24y_cases']:,}`건), 고유 대상 기간 주별 `{ing['unique_periods']['week']:,}`개·월별 `{ing['unique_periods']['mon']:,}`개 결측 0건.")
    lines.append(f"- **공간 격자**: ERA5 0.25° 한반도 육상 403격자(남한 178, 북한 225, 제주 5, 가장자리 159). G1 쌍선형 보간 양의 가중치 원격자점 `107`개, G2 비교용 면적평균 ERA5 셀 `871`개(마스크 밖 `468`셀 포함).")
    lines.append(f"- **연말 넘김·특수 사례**: 원천연도 2016의 2017년 관측 사용 조합 `{ing['spill_2016']['total_combos']}`건(주 `{ing['spill_2016']['week_combos']}` + 월 `{ing['spill_2016']['mon_combos']}`, 최후 `{ing['spill_2016']['max_valid_end']}`), 연도 넘김 FCST 주간 `{ing['fcst_week_year_cross_count']}`건. `2026-02-09 W04` 전 격자 0 강수 멤버(번호 `174`) 및 `2026-04-06`(58/52멤버) 정상 처리 확인.")
    ps = ing["prcp_zero_stats"]
    lines.append(f"- **강수 정밀도 및 0 동률**: 잡음 제거(`<10⁻⁸ kg m⁻² s⁻¹ → 0`) 전후 원격자 0 비율 — HCST 주 `{ps['HCST_week']['raw_zero_pct']}%→{ps['HCST_week']['clean_zero_pct']}%`, HCST 월 `{ps['HCST_mon']['raw_zero_pct']}%→{ps['HCST_mon']['clean_zero_pct']}%`, FCST 주 `{ps['FCST_week']['raw_zero_pct']}%→{ps['FCST_week']['clean_zero_pct']}%`, FCST 월 `{ps['FCST_mon']['raw_zero_pct']}%→{ps['FCST_mon']['clean_zero_pct']}%`. 403격자 보간 후 2멤버 이상 0 동률 주별 `{ps['FCST_week']['clean_g1_tie2plus']:,}`건, 전 멤버 0 `{ps['FCST_week']['clean_g1_allzero']}`건.")
    adj = ptm["member_difference_diagnostics"]["adjacent_init_hcst_corr"]
    lines.append(f"- **HCST–FCST 멤버 구조 차이**: 인접 초기시각(7일 차) HCST 동일 멤버 번호 편차 상관 주별 `{adj['week']['same_member_corr']}`(1칸 어긋남 `{adj['week']['shifted_member_corr']}`), 월별 `{adj['mon']['same_member_corr']}`(어긋남 `{adj['mon']['shifted_member_corr']}`). P1 모델-전용 멤버 정합 적용 후 FCST/HCST 산포비가 `1.55~2.30`에서 `0.97~1.01`로 정합됨.")
    lines.append(f"- **Pre_Task 대조**: SSOT vs Pre_Task 일자료 차이 기온 `{ptm['daily_obs_diff']['t15m_diff_gt_0_001_count']}`일(2022년 이후 `{ptm['daily_obs_diff']['t15m_diff_after_2022_count']}`일), 강수 `{ptm['daily_obs_diff']['prcp_diff_gt_0_001_count']}`일(2022년 이후 `{ptm['daily_obs_diff']['prcp_diff_after_2022_count']}`일). `20221219 W02`의 연도 경계 +1년 추세 오차(`0.023°C`) 및 비쌍 학습(HCST 1993–2016 vs ASOS 1993–2022)을 `5×10⁻¹⁴` 정밀도로 재현.")
    lines.append("")

    # 3. Experiment A (Stage 1b) & A-T Results
    lines.append("## 3. 트랙 M: 실험 A (Stage 1b, 157회×24년) 및 시간 분리 검증 (A-T)")
    lines.append("")
    lines.append("![Stage 1b 스코어카드](../charts/01_stage1b_scorecard_crpss.png)")
    lines.append("")
    for tag, tlbl in tlabels.items():
        r3 = p3_rep[tag]
        sel = r3["stage1b_selection"]
        lines.append(f"### 3.{list(tlabels.keys()).index(tag)+1} {tlbl}")
        lines.append(f"- **추세 옵션 판정(A + A-T)**: `{r3['trend_decision']}` · **M9 진출**: `{r3['m9_advanced_to_1b']}` · **M10 진출**: `{r3['m10_advanced_to_1b']}`")
        lines.append(f"- **Stage 1b 선정**: CRPS 최우수 `{sel['best_by_crps']}`, 동률 집합(90% CI 0 포함) `{sel['tie_set_vs_best']}` → 단순 기법 우선 규칙에 따라 **주 후보 = `{sel['primary_candidate']}`**, 예비 후보 = `{sel['backup_candidate']}` (경험분포 동일 멤버 수 민감도 최우수: `{sel['emp_sensitivity_best']}`).")
        if tag.startswith("t15m"):
            w = r3["exp_at_warming_403"]
            at_s = r3["exp_at_summary"]
            lines.append(f"- **A-T 403격자 승온 진단(2017–2021 vs 1993–2016)**: 관측 `{w['mean_obs_warming']:+.3f}°C`, 모델 `{w['mean_model_warming']:+.3f}°C`, 초과 승온 **`{w['mean_excess_warming']:+.3f}°C`** (5개년 표준오차 `{w['se_excess_warming_5yr']:.3f}°C`). A-T CRPSS — 추세 기후값 `{at_s['TREND_CLIM']['crpss_at']:+.4f}`, M1(무처리) `{at_s['M1_none']['crpss_at']:+.4f}`, M5 DQM `{at_s['M5_dqm_trend']['crpss_at']:+.4f}`, M7(무처리) `{at_s['M7_52w_none']['crpss_at']:+.4f}`, M7(추세복원) `{at_s['M7_52w_trend']['crpss_at']:+.4f}`.")
        lines.append("")
        lines.append("| 기법 조합 | 경로 | 403격자 CRPSS | 동일멤버 경험 CRPSS | 남한 CRPSS | 북한 CRPSS | 403격자 RPSS | 영역평균 CRPSS | Bias | MAE |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in sel["summary_table"]:
            lines.append(
                f"| `{row['name']}` | {row['path']} | {row['crpss_all']:+.4f} | {row['crpss_emp_sens']:+.4f} | "
                f"{row['crpss_south']:+.4f} | {row['crpss_north']:+.4f} | {row['rpss_all']:+.4f} | "
                f"{row['area_mean_crpss']:+.4f} | {row['bias_all']:+.3f} | {row['mae_all']:.3f} |"
            )
        lines.append("")

    # 4. Experiment B (Stage 2) Results
    lines.append("## 4. 트랙 M: 실험 B (230회 독립예측검증, Stage 2 채택 판정)")
    lines.append("")
    lines.append("![실험 B 기온 리드별 CRPSS](../charts/02_exp_b_t15m_week_by_lead.png)")
    lines.append("")
    lines.append("![실험 B 403격자 CRPSS 요약](../charts/03_exp_b_crpss_summary.png)")
    lines.append("")
    lines.append("![실험 B 403격자 RPSS 요약](../charts/04_exp_b_rpss_summary.png)")
    lines.append("")

    for tag, tlbl in tlabels.items():
        t4 = p4_rep["targets"][tag]
        bs = t4["exp_b_summaries"]
        gt = t4["stage2_gate"]
        lines.append(f"### 4.{list(tlabels.keys()).index(tag)+1} {tlbl} — 채택 결과: **`{t4['adopted_label']}`**")
        lines.append("")
        lines.append("| 기법 | 구분 | 403격자 CRPSS | 탈추세 평년 CRPSS | 남한 CRPSS | 북한 CRPSS | 403격자 RPSS | 영역평균 CRPSS | Bias | MAE | 산포 경고(%) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        role_map = [
            ("M0_raw", "기준선(RAW)"),
            ("M1_k0", "대체 기준선"),
            ("M5_fair", "Pre_Task 공정비교"),
            ("PRIMARY", f"주 후보 (`{t4['locked_primary_name']}`)"),
            ("BACKUP_expl", f"예비(탐색, `{t4['locked_backup_name']}`)"),
            ("PRIMARY_nomatch_expl", "정합 없음(탐색)"),
            ("G2_PRIMARY_expl", "경로 G2(탐색)"),
        ]
        for k, role in role_map:
            r = bs[k]
            lines.append(
                f"| `{k}` | {role} | {r['crpss_all']:+.4f} | {r['crpss_detrended_clim']:+.4f} | "
                f"{r['crpss_south']:+.4f} | {r['crpss_north']:+.4f} | {r['rpss_all']:+.4f} | "
                f"{r['area_mean_crpss']:+.4f} | {r['bias_all']:+.3f} | {r['mae_all']:.3f} | {r['spread_warn_pct']:.1f}% |"
            )
        lines.append("")

        # Trend-climatology auxiliary warning check (§4.6)
        prim_lg = bs["PRIMARY"]["by_lead_group"]
        worse_tc = [g for g, v in prim_lg.items() if v["worse_than_trend_clim"]]
        lines.append(f"- **보조 기준(1993–2016 추세 기후값) 대조**: 핵심 리드 추세 기후값 CRPSS = `{bs['PRIMARY']['trend_clim_aux_crpss']:+.4f}`. 주 후보가 추세 기후값보다 낮은 리드 묶음: `{worse_tc if worse_tc else '없음'}`.")

        # Stage 2 Gate table
        if gt["gates"]:
            lines.append("- **Stage 2 채택 판정 (주 후보 − M1, 90% 블록 부트스트랩 CI)**:")
            for gn, gv in gt["gates"].items():
                lines.append(
                    f"  - `{gn}` ({','.join(gv['leads'])}): 차이 `{gv['mean_diff']:+.5f}` [`{gv['ci_lo']:+.5f}`, `{gv['ci_hi']:+.5f}`], δ=`{gv['delta']:.5f}` → **{'PASS' if gv['passed'] else 'FAIL'}**"
                )
            lines.append(f"  - 블록 길이 민감도: `{gt['block_length_sensitivity']}`")
        else:
            lines.append(f"- **Stage 2 판정**: {gt.get('note', 'M1 자동 채택')}")

        # Spatial consistency & probability comparison
        sp = t4["spatial_consistency"]["PRIMARY"]
        pc = t4["prob_comparison"]["PRIMARY"]
        lines.append(
            f"- **공간 일관성 대조군(주 후보)**: 정상 영역평균 CRPS `{sp['intact_am_crps']:.4f}`(산포 `{sp['intact_am_std']:.3f}`) vs 격자별 멤버 섞음 대조군 `{sp['shuffled_am_crps']:.4f}`(산포 `{sp['shuffled_am_std']:.3f}`), 공간 패턴 상관 `{sp['mean_pattern_corr']:+.3f}`."
        )
        lines.append(
            f"- **확률 산정 비교(탐색, 영역평균 RPSS)**: 멤버 계수(운영) `{pc['rpss_member_count']:+.4f}` / 정규분포 적합 `{pc['rpss_parametric_gauss']:+.4f}` / 로지스틱 회귀 `{pc['rpss_logistic_exploratory']:+.4f}` · ROC AUC(BN/AN) = `{pc['roc_auc_bn']:.3f}` / `{pc['roc_auc_an']:.3f}`."
        )

        # Experiment C summary
        ec = t4["exp_c_summary"]
        lines.append(
            f"- **실험 C(30년 체제 12회 & 218회 누적학습)**: 최근 12회 CRPSS — 24년 고정 `{ec['last12_24y_fixed_crpss']:+.4f}`, 30년 고정(이력 일치) `{ec['last12_30y_fixed_matched_crpss']:+.4f}`, 30년 고정(2026-05-11 절단) `{ec['last12_30y_fixed_cut_crpss']:+.4f}`, 30년 누적 `{ec['last12_30y_cumulative_crpss']:+.4f}` → 30년 체제 운영 기본 유지: **`{ec['operational_use_30y_when_available']}`**. "
            f"이전 218회 CRPSS — 24년 고정 `{ec['first218_24y_fixed_crpss']:+.4f}` vs 24년 누적 `{ec['first218_24y_cumulative_crpss']:+.4f}` (CI `{ec['first218_cum_vs_fixed_ci']}`) → 누적 갱신 채택: **`{ec['operational_use_cumulative']}`**."
        )
        lines.append("")

    # 5. Grid Maps, Representative Forecast & Calibration Plots
    lines.append("## 5. 격자 성능 지도, 대표일 보정 예측장 및 확률 신뢰도")
    lines.append("")
    lines.append("![기온 주별 403격자 지도](../charts/05_grid_maps_t15m_week.png)")
    lines.append("")
    lines.append("![강수 주별 403격자 지도](../charts/06_grid_maps_prcp_week.png)")
    lines.append("")
    if "07_representative_forecast_20240819.png" in charts:
        lines.append("![대표일 2024-08-19 보정 예측장](../charts/07_representative_forecast_20240819.png)")
        lines.append("")
    lines.append("![신뢰도 다이어그램 및 PIT](../charts/08_reliability_and_pit.png)")
    lines.append("")

    # 6. ASOS Independent Check, Track S, and Track R
    lines.append("## 6. ASOS 독립 점검, 트랙 S(지점·권역평균) 및 트랙 R(Pre_Task 재현)")
    lines.append("")
    lines.append("### 6.1 격자 산출물의 남한 ASOS 66지점 독립 점검 & 트랙 S 순위 일치성")
    lines.append("")
    lines.append("> 주: 66지점 중 4개 해안 지점(울진·부산·영덕·성산)은 최근접 ERA5 격자가 육상마스크 밖이어서 가장 가까운 육상격자로 대응했습니다.")
    lines.append("")
    lines.append("| 변수 × 상품 | G1→ASOS66 독립 CRPSS (M0 / M1 / M5 / 주 후보) | 트랙 S KMA62 권역평균 CRPSS (M0 / M1 / M5 / 주 후보) | 트랙 S 62지점 CRPSS (M1 / 주 후보) | 제주 4지점 CRPSS (M1 / 주 후보) |")
    lines.append("|---|---|---|---|---|")
    for tag, tlbl in tlabels.items():
        ai = p4_rep["targets"][tag]["asos_independent_check_on_g1"]
        ts = p4_rep["targets"][tag]["track_s_summary"]
        g1_s = f"{ai['M0_raw']['crpss_asos66']:+.3f} / {ai['M1_k0']['crpss_asos66']:+.3f} / {ai['M5_fair']['crpss_asos66']:+.3f} / **{ai['PRIMARY']['crpss_asos66']:+.3f}**"
        kma_s = f"{ts['M0_raw']['kma62_crpss']:+.3f} / {ts['M1_k0']['kma62_crpss']:+.3f} / {ts['M5_fair']['kma62_crpss']:+.3f} / **{ts['PRIMARY']['kma62_crpss']:+.3f}**"
        inl_s = f"{ts['M1_k0']['stations_inland62_crpss']:+.3f} / **{ts['PRIMARY']['stations_inland62_crpss']:+.3f}**"
        jej_s = f"{ts['M1_k0']['stations_jeju4_crpss']:+.3f} / **{ts['PRIMARY']['stations_jeju4_crpss']:+.3f}**"
        lines.append(f"| {tlbl} | {g1_s} | {kma_s} | {inl_s} | {jej_s} |")
    lines.append("")

    lines.append("### 6.2 트랙 R (Pre_Task 원출력 점수: 2022 누설 구간 vs 2023–2026 표본외 구간)")
    lines.append("")
    lines.append("| 변수 × 상품 | 구간 | 사례 수 | CRPSS | RPSS (통일 ASOS 경계) | RPSS (원 Pre_Task 경계) | Bias | 산포/평년표준편차 중앙값 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    tr = p1_rep["track_r_summary"]
    for tag, tlbl in tlabels.items():
        for sp, splbl in [("2022_leaked", "2022 (누설)"), ("2023_2026_oos", "2023–2026 (표본외)")]:
            v = tr[f"{tag}_{sp}"]
            lines.append(
                f"| {tlbl} | {splbl} | {v['n_cases']} | {v['crpss']:+.4f} | {v['rpss_unified']:+.4f} | "
                f"{v['rpss_orig_thresh']:+.4f} | {v['bias']:+.3f} | {v['median_spread_clim_ratio']:.3f} |"
            )
    lines.append("")

    # 7. Operational CLI & Usage
    lines.append("## 7. 운영 CLI 사용법 및 검증")
    lines.append("")
    lines.append("```bash")
    lines.append("uv run ocp-correct \\")
    lines.append("  --init 20240819 \\")
    lines.append("  --archive /path/to/archive \\")
    lines.append("  --obs ../ERA5_ASOS/korea_era5_asos66_daily_1991_2026.nc \\")
    lines.append("  --config configs/operational.yaml \\")
    lines.append("  --out results/grid/20240819 \\")
    lines.append("  [--state state.json] [--target kma62] [--tercile-ref obs_clim]")
    lines.append("```")
    lines.append("")
    lines.append("- 대표일 5개(`20220829`, `20240819`, `20260209`, `20260406`, `20260727`)에 대해 미래 파일 제거 상태 재실행, NetCDF4 재독 QC 불변조건, 영역평균 CSV 검산, `--target kma62` Pre_Task 호환 4종 파일 생성 및 실제 SSOT 관측 변경 누설 시험을 모두 자동화 검증(`tests/test_cli_and_leakage.py`)으로 통과했습니다.")
    lines.append("")

    # 8. Mandatory Limitations & Attribution (§10)
    lines.append("## 8. 한계 및 자료 출처·이용 조건")
    lines.append("")
    lines.append("### 8.1 분석 및 운영 해석상 한계")
    lines.append("1. **북한 무관측 한계**: 북한(225격자)에는 독립 지상관측이 없어 ERA5 기준 검증만 수행했습니다. 남한 178격자의 ASOS 독립 점검 및 트랙 S 순위 일치성으로 ERA5 기준의 타당성을 간접 확인했습니다.")
    lines.append("2. **ERA5와 ASOS 간 계통차**: 1991–2020년 66지점 기준 ERA5−ASOS 기온 평균 `+0.16°C`(지점별 `−1.56~+2.95°C`, 평균 절대차 `0.56°C`), 강수 총량비 `0.94`(지점별 `0.70–1.35`), 1 mm 이상 강수일 빈도 `29.1%` 대 `22.2%`의 계통차가 존재하며, 0.25° 격자 산출물은 ERA5 기준값에 맞춰지므로 지점 관측 대비 이 차이가 남습니다.")
    lines.append("3. **원격자 간격과 출력 해상도**: GloSea6 원격자 간격은 약 `0.56°×0.83°`(403격자에 기여하는 원격자점 107개)이고 출력 간격은 `0.25°`입니다. 0.25° 세부 공간 구조는 ERA5 평년과 격자별 편의보정에서 유래하므로 원모델이 0.25° 독립 예측 신호를 가진 것으로 과신해서는 안 됩니다.")
    lines.append("4. **강수 저장 간격 및 0 동률**: 제공된 강수율이 `10⁻⁵ kg m⁻² s⁻¹`(주 6.05 mm, 월 약 26 mm) 간격으로 저장되어 있어 건조기 평년보다 간격이 크며 보간 후 0 동률이 주별 82.0%에 달합니다. 전 격자 공유 동률 해소 및 역양자화 비교로 완화했으나 원본 grb2 정밀도 확인이 추후 과제로 남습니다.")
    lines.append("5. **HCST–FCST 멤버 구성 차이**: HCST 멤버는 인접 hindcast 초기일의 가중평균이고 FCST 멤버는 시간지연 개별 적분이어서 멤버 간 산포와 강수 0 비율이 크게 다릅니다(주별 1.5~1.7배, 월별 2.1~2.3배). 인과적 멤버 정합과 잔차 기반 분포 보정으로 대응했으나, 향후 가중평균 이전의 개별 hindcast 적분 격자 자료 확보 시 재검증이 바람직합니다.")
    lines.append("6. **해안·제주 바다 격자 혼입 및 시간 경계**: 모델 해륙마스크 부재로 가장자리 159격자·제주 5격자에 바다 격자점 값이 섞이며, 모델 원자료(UTC 기반)와 관측 SSOT(KST) 간 최대 9시간 날짜 경계 차이가 존재합니다.")
    lines.append("")
    lines.append("### 8.2 자료 출처 및 이용 조건")
    lines.append("- **ERA5**: Contains modified Copernicus Climate Change Service information [2026]. Hersbach, H., et al. (2020), *The ERA5 global reanalysis*, Quarterly Journal of the Royal Meteorological Society, 146, 1999–2049.")
    lines.append("- **ASOS**: 기상청 API허브(`apihub.kma.go.kr`) 지상관측 일자료(`kma_sfcdd3`). 기상청 공공데이터 이용 조건을 준수합니다.")
    lines.append("- **GloSea6**: 기상청 현업 기후예측시스템(GloSea6) 8주·3개월 앙상블 예측 및 hindcast 아카이브.")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_experiment_config()
    p = cfg["resolved_paths"]
    scores_dir = p["scores_dir"]
    charts_dir = p["charts_dir"]
    reports_dir = p["reports_dir"]
    grid_dir = p["grid_out_dir"]

    with (p["interim_dir"] / "p0_full_summary.json").open("r", encoding="utf-8") as f:
        p0_rep = json.load(f)
    with (scores_dir / "p1_summary.json").open("r", encoding="utf-8") as f:
        p1_rep = json.load(f)
    with (scores_dir / "p3_stage1_report.json").open("r", encoding="utf-8") as f:
        p3_rep = json.load(f)
    with (scores_dir / "p4_stage2_report.json").open("r", encoding="utf-8") as f:
        p4_rep = json.load(f)
    op_cfg = load_yaml(GEMINI_ROOT / "configs" / "operational.yaml")

    # Generate representative operational NetCDF outputs for 20240819 using our operational CLI module
    print("[P5.1] Producing representative operational 0.25° NetCDF outputs for 20240819...")
    import shutil, tarfile, tempfile
    from ocp.pipeline.cli import run_operational_correction

    with tempfile.TemporaryDirectory() as td:
        arch_tmp = Path(td) / "arch"
        with tarfile.open(p["raw_grid_tar"], "r|gz", bufsize=1 << 20) as tar:
            for item in tar:
                if not item.isfile():
                    continue
                parts = item.name.split("/")
                if len(parts) >= 3 and parts[2] == "20240819":
                    dst = arch_tmp / item.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(item) as src, dst.open("wb") as outf:
                        shutil.copyfileobj(src, outf)
        run_operational_correction(
            init_date="20240819",
            archive_dir=arch_tmp,
            obs_nc=p["obs_ssot_nc"],
            config_path=GEMINI_ROOT / "configs" / "operational.yaml",
            out_dir=grid_dir / "operational_20240819",
            target="kma62",
            tercile_ref="obs_clim",
        )

    print("[P5.2] Rendering ztd-charts (ko-KR, PNG @2x)...")
    ztd_list = build_ztd_charts(p3_rep, p4_rep, scores_dir, charts_dir)
    print("  ztd-charts:", ztd_list)

    print("[P5.3] Rendering matplotlib 0.25° 403-grid maps, forecast field, reliability & PIT...")
    mpl_list = build_matplotlib_maps_and_diagnostics(p4_rep, scores_dir, grid_dir, charts_dir, p["obs_ssot_nc"])
    print("  matplotlib:", mpl_list)

    print("[P5.4] Writing Korean final report...")
    report_path = reports_dir / "bias_correction_report_ko.md"
    generate_korean_report(p0_rep, p1_rep, p3_rep, p4_rep, op_cfg, ztd_list + mpl_list, report_path)
    print(f"[P5 COMPLETE] Wrote {report_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
