"""Build a synchronized One-Page Executive Master Summary in 3 formats:
  1. gemini/reports/summary_onepage.html  (A4 landscape print/PDF-ready single-page HTML)
  2. gemini/charts/12_onepage_master_summary.png  (High-DPI A4 landscape visual summary table PNG)
  3. gemini/reports/summary_onepage.md    (Markdown executive summary tables)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_ocp")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from ocp.config import GEMINI_ROOT, load_experiment_config, load_yaml

plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False

TARGETS = [
    ("t15m_week", "기온 · 주별", "W03–W06", "°C"),
    ("t15m_mon", "기온 · 월별", "M01–M03", "°C"),
    ("prcp_week", "강수 · 주별", "W03–W06", "mm"),
    ("prcp_mon", "강수 · 월별", "M01–M03", "mm"),
]

METHOD_ROWS = [
    ("M0", "M0 RAW (원시)"),
    ("M1", "M1 평균편차 ★채택"),
    ("M2", "M2 MVA"),
    ("M3", "M3 EQM"),
    ("M4", "M4 모수QM"),
    ("M5", "M5 DQM/QM"),
    ("M6", "M6 QDM ▶"),
    ("M7", "M7 회귀"),
    ("M8", "M8 EMOS / CSGD"),
    ("M8_cemos", "M8 검열EMOS"),
    ("M9", "M9 LightGBM"),
    ("M10", "M10 결합"),
]


def _fmt(v: float | None, d: int = 4, sign: bool = True) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    s = f"{float(v):.{d}f}"
    return f"+{s}" if (sign and float(v) > 0) else s


def load_summary_data() -> dict[str, Any]:
    cfg = load_experiment_config()
    p = cfg["resolved_paths"]
    scores = p["scores_dir"]
    return {
        "p0": json.loads((p["interim_dir"] / "p0_full_summary.json").read_text(encoding="utf-8")),
        "p1": json.loads((scores / "p1_summary.json").read_text(encoding="utf-8")),
        "p3": json.loads((scores / "p3_stage1_report.json").read_text(encoding="utf-8")),
        "p4": json.loads((scores / "p4_stage2_report.json").read_text(encoding="utf-8")),
        "md": json.loads((scores / "multidim_summary.json").read_text(encoding="utf-8")),
        "all_df": pd.read_csv(scores / "all_methods_m0_m10_comparison.csv"),
        "op_cfg": load_yaml(GEMINI_ROOT / "configs" / "operational.yaml"),
    }


def _collect_master_records(d: dict[str, Any]) -> dict[str, Any]:
    p3, p4, md, all_df, tr = d["p3"], d["p4"], d["md"], d["all_df"], d["p1"]["track_r_summary"]

    # 1. Core target master table
    core_rows = []
    for tag, tlbl, leads_str, unit in TARGETS:
        t3 = p3[tag]
        t4 = p4["targets"][tag]
        mb = md["by_metric_exp_b"][tag]
        m0 = mb["M0"]
        m1 = mb["M1"]
        m6 = mb["M6"]
        sub_all = all_df[all_df["target"] == tag]
        m1_a = float(sub_all[sub_all["spec_id"] == "M1"]["exp_a_crpss"].iloc[0])
        m0_a = float(sub_all[sub_all["spec_id"] == "M0"]["exp_a_crpss"].iloc[0])
        best_b_row = sub_all.sort_values("exp_b_crpss", ascending=False).iloc[0]
        # Primary Exp A score
        prim_name = t4["locked_primary_name"]
        st_map = {r["name"]: r for r in t3["stage1b_selection"]["summary_table"]}
        prim_a = float(st_map[prim_name]["crpss_all"])
        # Use tie/primary exact score if available
        g = t4["stage2_gate"]["gates"]["superiority_primary_crps"]
        ec = t4["exp_c_summary"]
        asos = t4["asos_independent_check_on_g1"]
        trs = t4["track_s_summary"]
        r_oos = tr[f"{tag}_2023_2026_oos"]
        core_rows.append({
            "tag": tag,
            "label": f"{tlbl} ({leads_str})",
            "short": tlbl,
            "unit": unit,
            "adopted": "M1 평균편차",
            "primary": prim_name,
            "backup": t4["locked_backup_name"],
            "trend": t3["trend_decision"]["decision"] if isinstance(t3["trend_decision"], dict) else str(t3["trend_decision"]),
            "exp_a_m0": m0_a,
            "exp_a_m1": m1_a,
            "exp_a_prim": prim_a,
            "b_m0_crpss": m0["crpss"],
            "b_m1_crpss": m1["crpss"],
            "b_delta_crpss": m1["crpss"] - m0["crpss"],
            "b_m1_crpss_dt": m1.get("crpss_dt"),
            "b_m1_rpss": m1["rpss"],
            "b_m1_bss_bn": m1.get("bss_bn"),
            "b_m1_bss_an": m1.get("bss_an"),
            "b_m1_area_crpss": m1.get("area_mean_crpss"),
            "b_m1_bias": m1["bias"],
            "b_m1_mae": m1["mae"],
            "b_m1_rmse": m1["rmse"],
            "b_m1_msss": m1["msss"],
            "b_m1_acc": m1.get("acc"),
            "b_m1_spread": m1.get("spread_ratio"),
            "b_m1_south": m1["crpss_south"],
            "b_m1_north": m1["crpss_north"],
            "asos_m1": asos["M1_k0"]["crpss_asos66"],
            "kma62_m1": trs["M1_k0"]["kma62_crpss"],
            "track_r_oos": r_oos["crpss"],
            "gate_diff": g["mean_diff"],
            "gate_lo": g["ci_lo"],
            "gate_hi": g["ci_hi"],
            "gate_pass": g["passed"],
            "use_30y": ec["operational_use_30y_when_available"],
            "use_cum": ec["operational_use_cumulative"],
            "best_b_label": str(best_b_row["label"]),
            "best_b_crpss": float(best_b_row["exp_b_crpss"]),
            "qdm_b_crpss": m6["crpss"],
            "qdm_b_rpss": m6["rpss"],
        })

    # 2. Method matrix (M0-M10 incl. M8_cemos) x 4 targets
    method_mat = []
    for spec_id, mlbl in METHOD_ROWS:
        row: dict[str, Any] = {"spec_id": spec_id, "label": mlbl, "vals": {}}
        for tag, _, _, _ in TARGETS:
            m = all_df[(all_df["target"] == tag) & (all_df["spec_id"] == spec_id)]
            if len(m):
                r = m.iloc[0]
                row["vals"][tag] = {
                    "a": float(r["exp_a_crpss"]) if pd.notna(r["exp_a_crpss"]) else None,
                    "b": float(r["exp_b_crpss"]) if pd.notna(r["exp_b_crpss"]) else None,
                    "rpss": float(r["exp_b_rpss"]) if pd.notna(r["exp_b_rpss"]) else None,
                    "bias": float(r["exp_b_bias"]) if pd.notna(r["exp_b_bias"]) else None,
                }
            else:
                row["vals"][tag] = None
        method_mat.append(row)

    # Best Exp B per target
    best_by_tag = {
        tag: float(all_df[all_df["target"] == tag]["exp_b_crpss"].max())
        for tag, _, _, _ in TARGETS
    }

    return {
        "sha": p4["selection_rule_sha256"],
        "n_inits": d["p0"]["ingest"]["n_inits"],
        "n_nc": d["p0"]["ingest"]["n_nc_files"],
        "core": core_rows,
        "methods": method_mat,
        "best_by_tag": best_by_tag,
        "md": md,
    }


def _heat_rgba(v: float | None, vmax: float = 0.35, vmin: float = -0.25) -> str:
    if v is None:
        return "#f4f6f9"
    if v >= 0:
        a = 0.08 + 0.42 * min(1.0, v / vmax)
        return f"rgba(30,132,73,{a:.2f})"
    a = 0.07 + 0.38 * min(1.0, abs(v) / abs(vmin))
    return f"rgba(192,57,43,{a:.2f})"


def _heat_mpl(v: float | None, vmax: float = 0.35, vmin: float = -0.25) -> tuple[float, float, float, float]:
    if v is None:
        return (0.96, 0.97, 0.98, 1.0)
    if v >= 0:
        t = min(1.0, v / vmax)
        return (1.0 - 0.30 * t, 1.0 - 0.08 * t, 1.0 - 0.25 * t, 1.0)
    t = min(1.0, abs(v) / abs(vmin))
    return (1.0 - 0.04 * t, 1.0 - 0.24 * t, 1.0 - 0.24 * t, 1.0)


def build_onepage_html(rec: dict[str, Any]) -> str:
    md = rec["md"]
    core = rec["core"]

    # Table 1: Master 4-target table
    t1_rows = ""
    for c in core:
        t1_rows += f"""<tr>
          <td class="left"><strong>{c['label']}</strong></td>
          <td class="left"><span class="badge-adopt">M1 평균편차</span><br/><span class="muted-sm">주후보: {c['primary']}</span></td>
          <td>{_fmt(c['exp_a_m0'],3)} → <b>{_fmt(c['exp_a_m1'],3)}</b><br/><span class="muted-sm">최고 {_fmt(c['exp_a_prim'],3)}</span></td>
          <td style="background:{_heat_rgba(c['b_m1_crpss'])};">{_fmt(c['b_m0_crpss'],3)} → <b>{_fmt(c['b_m1_crpss'],4)}</b><br/><span class="pos">({_fmt(c['b_delta_crpss'],3)})</span></td>
          <td><b>{_fmt(c['b_m1_crpss_dt'],3)}</b> / {_fmt(c['b_m1_rpss'],3)}<br/><span class="muted-sm">영역 {_fmt(c['b_m1_area_crpss'],3)}</span></td>
          <td>{_fmt(c['b_m1_bss_bn'],3)} / {_fmt(c['b_m1_bss_an'],3)}</td>
          <td>{_fmt(c['b_m1_bias'],2)}{c['unit']} · {c['b_m1_mae']:.2f}<br/><span class="muted-sm">RMSE {c['b_m1_rmse']:.2f} · 산포 {c['b_m1_spread']:.2f}</span></td>
          <td><b>{_fmt(c['b_m1_msss'],3)}</b> / {_fmt(c['b_m1_acc'],3)}</td>
          <td>남 {_fmt(c['b_m1_south'],3)} / 북 {_fmt(c['b_m1_north'],3)}<br/><span class="muted-sm">ASOS66 {_fmt(c['asos_m1'],3)} · KMA62 {_fmt(c['kma62_m1'],3)}</span></td>
          <td>{_fmt(c['track_r_oos'],3)}</td>
          <td><span class="chip fail">주후보 FAIL</span> → M1<br/><span class="muted-sm">30y:{'유지' if c['use_30y'] else '24y'} · 누적:{'채택' if c['use_cum'] else '고정'}</span></td>
          <td><b>{c['best_b_label']}</b> ({_fmt(c['best_b_crpss'],4)})<br/><span class="qdm-txt">QDM {_fmt(c['qdm_b_crpss'],4)}</span></td>
        </tr>"""

    # Table 2: M0-M10 x 4 targets
    t2_rows = ""
    for mr in rec["methods"]:
        sid = mr["spec_id"]
        rcls = "row-m1" if sid == "M1" else ("row-m6" if sid == "M6" else "")
        cells = ""
        for tag, _, _, _ in TARGETS:
            v = mr["vals"][tag]
            if v is None:
                cells += '<td class="muted-sm" style="text-align:center;">—</td>'
            else:
                is_best = abs(v["b"] - rec["best_by_tag"][tag]) < 1e-6
                b_str = f"<b>{_fmt(v['b'],4)}</b>" + ("★" if is_best else "")
                cells += f'<td style="background:{_heat_rgba(v["b"])};text-align:center;">{b_str}<span class="sub-a"> (A {_fmt(v["a"],3)})</span></td>'
        t2_rows += f'<tr class="{rcls}"><td class="left"><strong>{mr["label"]}</strong></td>{cells}</tr>'

    # Table 3A: By Lead (M1 adopted; plus M7/M8 note for prcp)
    t3a_rows = ""
    lead_specs = [
        ("t15m_week", "기온·주 (M1)", "M1", ["W01","W02","W03","W04","W05","W06","W07","W08"]),
        ("prcp_week", "강수·주 (M1)", "M1", ["W01","W02","W03","W04","W05","W06","W07","W08"]),
        ("prcp_week", "강수·주 (M7탐색)", "M7", ["W01","W02","W03","W04","W05","W06","W07","W08"]),
    ]
    for tag, lbl, mk, lds in lead_specs:
        tds = "".join(
            f'<td style="background:{_heat_rgba(md["by_lead"][tag]["methods"][mk][ld]["crpss"])};text-align:center;">{_fmt(md["by_lead"][tag]["methods"][mk][ld]["crpss"],3)}</td>'
            for ld in lds
        )
        t3a_rows += f'<tr><td class="left"><b>{lbl}</b></td>{tds}</tr>'
    # Monthly leads compact strip
    mon_lead_str = []
    for tag, lbl, mk in [("t15m_mon","기온·월(M1)","M1"), ("prcp_mon","강수·월(M1)","M1"), ("prcp_mon","강수·월(M8 CSGD)","M8")]:
        vs = " / ".join(f"{ld} <b>{_fmt(md['by_lead'][tag]['methods'][mk][ld]['crpss'],3)}</b>" for ld in ["M01","M02","M03"])
        mon_lead_str.append(f"<span><b>{lbl}</b>: {vs}</span>")

    # Table 3B: By Season (Exp B)
    t3b_rows = ""
    seas_specs = [
        ("t15m_week", "기온·주 (M1)", "M1"),
        ("t15m_mon", "기온·월 (M1)", "M1"),
        ("prcp_week", "강수·주 (M1 / M7)", "M1"),
        ("prcp_mon", "강수·월 (M1 / M8)", "M1"),
    ]
    for tag, lbl, mk in seas_specs:
        sb = md["by_season_exp_b"][tag]
        alt = "M7" if tag == "prcp_week" else ("M8" if tag == "prcp_mon" else None)
        tds = ""
        for sk in ["MAM", "JJA", "SON", "DJF"]:
            v = sb[mk][sk]["crpss"]
            if alt:
                va = sb[alt][sk]["crpss"]
                tds += f'<td style="background:{_heat_rgba(va)};text-align:center;">{_fmt(v,3)}<span class="sub-a">/{_fmt(va,3)}</span></td>'
            else:
                tds += f'<td style="background:{_heat_rgba(v)};text-align:center;"><b>{_fmt(v,3)}</b></td>'
        t3b_rows += f'<tr><td class="left"><b>{lbl}</b></td>{tds}</tr>'

    # Table 3C: By Year (2022-2026 Exp B)
    t3c_rows = ""
    yr_specs = [
        ("t15m_week", "기온·주 (M1)", "M1"),
        ("t15m_mon", "기온·월 (M1)", "M1"),
        ("prcp_week", "강수·주 (M1 / M7)", "M1"),
        ("prcp_mon", "강수·월 (M1 / M8)", "M1"),
    ]
    for tag, lbl, mk in yr_specs:
        yb = md["by_year_exp_b"][tag]["methods"]
        alt = "M7" if tag == "prcp_week" else ("M8" if tag == "prcp_mon" else None)
        tds = ""
        for yr in ["2022", "2023", "2024", "2025", "2026"]:
            v = yb[mk][yr]["crpss"]
            if alt:
                va = yb[alt][yr]["crpss"]
                tds += f'<td style="background:{_heat_rgba(va)};text-align:center;">{_fmt(v,3)}<span class="sub-a">/{_fmt(va,3)}</span></td>'
            else:
                tds += f'<td style="background:{_heat_rgba(v)};text-align:center;"><b>{_fmt(v,3)}</b></td>'
        t3c_rows += f'<tr><td class="left"><b>{lbl}</b></td>{tds}</tr>'

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>GloSea6 편의보정 한페이지 종합 결과표</title>
<style>
  @page {{ size: A4 landscape; margin: 6mm; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "NanumGothic", "Malgun Gothic", sans-serif; background: #eef2f7; color: #162231; font-size: 10.6px; line-height: 1.32; }}
  .page {{ max-width: 1420px; margin: 10px auto; background: #fff; border: 1px solid #d5dfe9; border-radius: 10px; padding: 13px 16px 12px; box-shadow: 0 3px 16px rgba(15,30,50,0.08); }}
  .hdr {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; background: linear-gradient(135deg, #0d253f 0%, #1b4f72 60%, #136f7a 100%); color: #fff; padding: 10px 15px; border-radius: 8px; margin-bottom: 10px; }}
  .hdr h1 {{ margin: 0 0 2px; font-size: 16px; font-weight: 800; letter-spacing: -0.2px; }}
  .hdr .sub {{ font-size: 10.2px; opacity: 0.92; }}
  .hdr-actions {{ display: flex; gap: 6px; align-items: center; flex-shrink: 0; }}
  .btn {{ padding: 5px 10px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.35); background: rgba(255,255,255,0.16); color: #fff; font-size: 10.5px; font-weight: 700; cursor: pointer; text-decoration: none; }}
  .btn:hover {{ background: rgba(255,255,255,0.28); }}
  .sec-title {{ font-size: 11.8px; font-weight: 800; color: #0f3554; margin: 7px 0 4px; display: flex; justify-content: space-between; align-items: baseline; border-left: 4px solid #1b4f72; padding-left: 7px; }}
  .sec-title span.note {{ font-size: 9.6px; color: #5b6b7d; font-weight: 500; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 10px; }}
  th, td {{ padding: 4px 5.5px; border: 1px solid #dde4ed; text-align: right; vertical-align: middle; }}
  th {{ background: #f1f5fa; color: #24364a; font-weight: 800; text-align: center; font-size: 9.7px; }}
  td.left, th.left {{ text-align: left; }}
  .row-m1 td {{ background: #e8f3fc !important; font-weight: 700; }}
  .row-m6 td {{ background: #fdf0ee !important; }}
  .badge-adopt {{ display: inline-block; background: #1b4f72; color: #fff; font-weight: 800; font-size: 9.5px; padding: 1.5px 6px; border-radius: 4px; }}
  .chip {{ display: inline-block; padding: 1px 5px; border-radius: 4px; font-size: 9px; font-weight: 700; }}
  .chip.fail {{ background: #fadbd8; color: #922b21; }}
  .pos {{ color: #196f3d; font-weight: 700; }}
  .qdm-txt {{ color: #b03a2e; font-weight: 700; font-size: 9.5px; }}
  .muted-sm {{ color: #5b6b7d; font-size: 9.1px; }}
  .sub-a {{ color: #526273; font-size: 8.8px; font-weight: 500; }}
  .grid-bottom {{ display: grid; grid-template-columns: 1.18fr 1fr; gap: 11px; margin-top: 8px; }}
  .sub-grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 6px; }}
  .mon-strip {{ background: #f6f9fc; border: 1px solid #dde4ed; border-radius: 5px; padding: 4px 7px; margin-top: 4px; font-size: 9.3px; display: flex; flex-wrap: wrap; gap: 8px; justify-content: space-between; }}
  .footer-box {{ margin-top: 8px; background: #f7f9fc; border: 1px solid #d7e1ec; border-left: 4px solid #148f77; border-radius: 6px; padding: 6px 10px; font-size: 9.8px; display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; }}
  .footer-box b {{ color: #0f3554; }}
  @media print {{
    body {{ background: #fff; }}
    .page {{ margin: 0; border: none; box-shadow: none; padding: 0; max-width: none; }}
    .no-print {{ display: none !important; }}
  }}
</style>
</head>
<body>
<div class="page">
  <div class="hdr">
    <div>
      <h1>GloSea6 기온·강수 편의보정 전체 결과 한페이지 종합 요약표 (ERA5 0.25° 한반도 403격자)</h1>
      <div class="sub">
        설계: v4.6+Neon/GPT 합의 · 경로 G1 고정(남한 178 · 북한 225) · 실험 A 157회×24년(1993–2016) · 실험 B 230회(2022–2026) · 잠금 SHA-256: <code>{rec['sha'][:12]}…</code>
      </div>
    </div>
    <div class="hdr-actions no-print">
      <a class="btn" href="dashboard.html">6탭 대시보드 열기</a>
      <button class="btn" onclick="window.print()">인쇄 / PDF 저장 (A4 가로)</button>
    </div>
  </div>

  <!-- TABLE 1: Master 4-Target Summary -->
  <div class="sec-title">
    <span>① 변수 × 상품별 최종 채택 · 다지표 · 교차프레임워크 종합 결과표 (실험 B 230회 핵심 리드 기준)</span>
    <span class="note">★ 사전 등록 Stage 2 게이트 최종 현업 채택: 4개 대상 전체 M1 평균편차 (30년 체제 기본 유지)</span>
  </div>
  <table>
    <thead>
      <tr>
        <th class="left" style="width:98px;">대상 (핵심리드)</th>
        <th class="left" style="width:128px;">최종 채택 /<br/>Stage 1b 주후보</th>
        <th>실험 A (1993–16)<br/>RAW→M1 / 최고</th>
        <th>실험 B CRPSS<br/>RAW→M1 (개선Δ)</th>
        <th>탈추세 CRPSS /<br/>RPSS / 영역CRPSS</th>
        <th>BSS<br/>BN / AN</th>
        <th>Bias · MAE<br/>RMSE · 산포비</th>
        <th>MSSS /<br/>ACC</th>
        <th>공간 · 독립 검증<br/>남/북 · ASOS66 · KMA62</th>
        <th>트랙 R<br/>Pre_Task<br/>(23–26)</th>
        <th>Stage 2 게이트<br/>&amp; 실험 C</th>
        <th>탐색 B 최고 /<br/>M6 QDM</th>
      </tr>
    </thead>
    <tbody>{t1_rows}</tbody>
  </table>

  <div class="grid-bottom">
    <!-- LEFT: Table 2 (All Methods M0-M10) -->
    <div>
      <div class="sec-title">
        <span>② 전 기법(M0–M10, 11종·12세부) 실험 B (괄호: 실험 A) CRPSS 성적표</span>
        <span class="note">★: 대상별 탐색 B 1위 · ▶: M6 QDM</span>
      </div>
      <table>
        <thead>
          <tr>
            <th class="left" style="width:122px;">기법 (정의 계열)</th>
            <th>기온·주별 (W03–06)</th>
            <th>기온·월별 (M01–03)</th>
            <th>강수·주별 (W03–06)</th>
            <th>강수·월별 (M01–03)</th>
          </tr>
        </thead>
        <tbody>{t2_rows}</tbody>
      </table>
    </div>

    <!-- RIGHT: Table 3A (Lead), 3B (Season), 3C (Year) -->
    <div>
      <div class="sec-title">
        <span>③-A 리드 타임별 CRPSS (실험 B, W01–W08 및 M01–M03)</span>
        <span class="note">핵심리드: W03–W06 / M01–M03</span>
      </div>
      <table>
        <thead>
          <tr><th class="left">대상 (기법)</th><th>W01</th><th>W02</th><th>W03</th><th>W04</th><th>W05</th><th>W06</th><th>W07</th><th>W08</th></tr>
        </thead>
        <tbody>{t3a_rows}</tbody>
      </table>
      <div class="mon-strip">{"".join(mon_lead_str)}</div>

      <div class="sub-grid-2">
        <div>
          <div class="sec-title"><span>③-B 계절별 CRPSS (실험 B)</span><span class="note">강수: M1/탐색</span></div>
          <table>
            <thead><tr><th class="left">대상</th><th>봄</th><th>여름</th><th>가을</th><th>겨울</th></tr></thead>
            <tbody>{t3b_rows}</tbody>
          </table>
        </div>
        <div>
          <div class="sec-title"><span>③-C 연도별 CRPSS (2022–26)</span><span class="note">강수: M1/탐색</span></div>
          <table>
            <thead><tr><th class="left">대상</th><th>22</th><th>23</th><th>24</th><th>25</th><th>26</th></tr></thead>
            <tbody>{t3c_rows}</tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <div class="footer-box">
    <div><b>1. 최종 현업 채택 (M1 평균편차):</b> 2022–2026 독립검증에서 기온은 승온 신호를 보존한 M1이 전 리드·남북한·ASOS66·KMA62에서 최고 성능(월별 CRPSS +0.316, Bias +0.002°C). Stage 1b 회귀/EMOS(M7/M8)는 1993–2016 평년 수축으로 음의 편향(-0.28~-0.54°C) 발생.</div>
    <div><b>2. M6 QDM 적용 결과:</b> 실험 A·B 모두 인과 경험분포로 적용·검증. 기온에서 M1과 대등한 Bias·MAE(월별 +0.310, 영역 CRPSS +0.367 1위)로 승온 델타를 우수하게 보존했고, 강수에서도 기존 QM(M5)을 일관되게 상회.</div>
    <div><b>3. 강수 차기 재검증 권고:</b> 강수 핵심 리드(W03–W06, M01–M03)에서는 분포 수축형인 <b>M8 CSGD</b>(월별 +0.040, 5개년 연속 양수)와 <b>M7 회귀</b>(주별 +0.014, 4계절 양수)가 탐색 1위 → 2026-08 이후 신규 표본에서 사전 등록 재검증 권장.</div>
  </div>
</div>
</body>
</html>
"""


def build_onepage_markdown(rec: dict[str, Any]) -> str:
    md = rec["md"]
    lines = [
        "# GloSea6 편의보정 전체 결과 한페이지 종합 요약표",
        "",
        f"- **대상**: ERA5 0.25° 한반도 육상 403격자 (남한 178 · 북한 225, 경로 G1 고정)",
        f"- **평가**: 실험 A `157회×24년(1993–2016)` · 실험 A-T `2017–2021` · 실험 B `230회(2022–2026)` · 잠금 SHA-256 `{rec['sha'][:16]}…`",
        f"- **최종 현업 채택**: **4개 대상 전체 `M1 평균편차`**, 30년 체제 기본 유지 (누적학습은 강수 주별만 채택)",
        "",
        "## ① 변수 × 상품별 최종 채택 · 다지표 · 교차프레임워크 종합 결과표 (실험 B 핵심 리드)",
        "",
        "| 대상 | 최종 채택 (Stage 1b 주후보) | 실험 A (RAW→M1 / 최고) | 실험 B CRPSS (RAW→M1, Δ) | 탈추세 CRPSS / RPSS / 영역CRPSS | BSS (BN/AN) | Bias / MAE / RMSE / 산포비 | MSSS / ACC | 남/북 · ASOS66 · KMA62 (M1) | 트랙 R (23–26) | 탐색 B 1위 (M6 QDM) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in rec["core"]:
        lines.append(
            f"| **{c['label']}** | **M1 평균편차** (`{c['primary']}`) | "
            f"{_fmt(c['exp_a_m0'],3)}→{_fmt(c['exp_a_m1'],3)} / {_fmt(c['exp_a_prim'],3)} | "
            f"{_fmt(c['b_m0_crpss'],3)}→**{_fmt(c['b_m1_crpss'],4)}** ({_fmt(c['b_delta_crpss'],3)}) | "
            f"{_fmt(c['b_m1_crpss_dt'],3)} / {_fmt(c['b_m1_rpss'],3)} / {_fmt(c['b_m1_area_crpss'],3)} | "
            f"{_fmt(c['b_m1_bss_bn'],3)} / {_fmt(c['b_m1_bss_an'],3)} | "
            f"{_fmt(c['b_m1_bias'],2)}{c['unit']} / {c['b_m1_mae']:.2f} / {c['b_m1_rmse']:.2f} / {c['b_m1_spread']:.2f} | "
            f"{_fmt(c['b_m1_msss'],3)} / {_fmt(c['b_m1_acc'],3)} | "
            f"{_fmt(c['b_m1_south'],3)}/{_fmt(c['b_m1_north'],3)} · {_fmt(c['asos_m1'],3)} · {_fmt(c['kma62_m1'],3)} | "
            f"{_fmt(c['track_r_oos'],3)} | **{c['best_b_label']}** `{_fmt(c['best_b_crpss'],4)}` (QDM `{_fmt(c['qdm_b_crpss'],4)}`) |"
        )

    lines += [
        "",
        "## ② 전 기법(M0–M10, 11종·12세부) × 4개 대상 CRPSS 성적표 — 실험 B (괄호: 실험 A)",
        "",
        "| 기법 | 기온·주별 (W03–W06) | 기온·월별 (M01–M03) | 강수·주별 (W03–W06) | 강수·월별 (M01–M03) |",
        "|---|---:|---:|---:|---:|",
    ]
    for mr in rec["methods"]:
        vals = []
        for tag, _, _, _ in TARGETS:
            v = mr["vals"][tag]
            if v is None:
                vals.append("—")
            else:
                is_best = abs(v["b"] - rec["best_by_tag"][tag]) < 1e-6
                s = f"**{_fmt(v['b'],4)}★**" if is_best else f"{_fmt(v['b'],4)}"
                vals.append(f"{s} (A {_fmt(v['a'],3)})")
        lines.append(f"| **{mr['label']}** | " + " | ".join(vals) + " |")

    lines += [
        "",
        "## ③ 리드 타임별 · 계절별 · 연도별(2022–2026) 핵심 CRPSS 요약 (실험 B)",
        "",
        "### ③-A 리드 타임별",
        "| 대상 (기법) | W01 / M01 | W02 / M02 | W03 / M03 | W04 | W05 | W06 | W07 | W08 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, lbl, mk, lds in [
        ("t15m_week", "기온·주 (M1 채택)", "M1", ["W01","W02","W03","W04","W05","W06","W07","W08"]),
        ("t15m_mon", "기온·월 (M1 채택)", "M1", ["M01","M02","M03"]),
        ("prcp_week", "강수·주 (M1 채택)", "M1", ["W01","W02","W03","W04","W05","W06","W07","W08"]),
        ("prcp_week", "강수·주 (M7 탐색)", "M7", ["W01","W02","W03","W04","W05","W06","W07","W08"]),
        ("prcp_mon", "강수·월 (M1 채택)", "M1", ["M01","M02","M03"]),
        ("prcp_mon", "강수·월 (M8 CSGD 탐색)", "M8", ["M01","M02","M03"]),
    ]:
        vs = [_fmt(md["by_lead"][tag]["methods"][mk][ld]["crpss"], 3) for ld in lds]
        vs += ["—"] * (8 - len(vs))
        lines.append(f"| **{lbl}** | " + " | ".join(vs) + " |")

    lines += [
        "",
        "### ③-B 계절별 & ③-C 연도별 (핵심 리드, 실험 B)",
        "| 대상 (기법) | 봄(MAM) | 여름(JJA) | 가을(SON) | 겨울(DJF) | 2022 | 2023 | 2024 | 2025 | 2026 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, lbl, mk in [
        ("t15m_week", "기온·주 (M1 채택)", "M1"),
        ("t15m_mon", "기온·월 (M1 채택)", "M1"),
        ("prcp_week", "강수·주 (M1 채택)", "M1"),
        ("prcp_week", "강수·주 (M7 탐색)", "M7"),
        ("prcp_mon", "강수·월 (M1 채택)", "M1"),
        ("prcp_mon", "강수·월 (M8 CSGD 탐색)", "M8"),
    ]:
        sb = md["by_season_exp_b"][tag][mk]
        yb = md["by_year_exp_b"][tag]["methods"][mk]
        sv = [_fmt(sb[sk]["crpss"], 3) for sk in ["MAM", "JJA", "SON", "DJF"]]
        yv = [_fmt(yb[y]["crpss"], 3) for y in ["2022", "2023", "2024", "2025", "2026"]]
        lines.append(f"| **{lbl}** | " + " | ".join(sv + yv) + " |")

    return "\n".join(lines) + "\n"


def _draw_table(
    ax: plt.Axes,
    headers: list[str],
    rows: list[list[str]],
    *,
    col_widths: list[float],
    cell_colors: list[list[tuple[float, float, float, float]]] | None = None,
    fontsize: float = 7.4,
    header_fontsize: float = 7.5,
    left_cols: set[int] = {0},
    bold_rows: set[int] = set(),
) -> None:
    ax.axis("off")
    tbl = ax.table(
        cellText=rows,
        colLabels=headers,
        colWidths=col_widths,
        loc="center",
        bbox=[0.0, 0.0, 1.0, 1.0],
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cfd9e4")
        cell.set_linewidth(0.55)
        txt = cell.get_text()
        if r == 0:
            cell.set_facecolor("#163d5c")
            txt.set_color("#ffffff")
            txt.set_fontsize(header_fontsize)
            txt.set_fontweight("bold")
        else:
            ri = r - 1
            if cell_colors is not None:
                cell.set_facecolor(cell_colors[ri][c])
            else:
                cell.set_facecolor("#f8fafc" if ri % 2 == 1 else "#ffffff")
            txt.set_color("#162231")
            txt.set_fontsize(fontsize)
            if c in left_cols:
                txt.set_ha("left")
                cell.PAD = 0.03
            if ri in bold_rows or c == 0:
                txt.set_fontweight("bold")


def build_onepage_png(rec: dict[str, Any], out_path: Path) -> None:
    """Render an executive A4-landscape 1-page visual master summary table at 200 DPI."""
    md = rec["md"]
    fig = plt.figure(figsize=(16.5, 11.7), facecolor="#ffffff")

    # Header banner
    hdr_ax = fig.add_axes([0.018, 0.922, 0.964, 0.062])
    hdr_ax.axis("off")
    hdr_ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#12344f", edgecolor="none"))
    hdr_ax.text(0.015, 0.64, "GloSea6 기온·강수 편의보정 전체 결과 한페이지 종합 요약표 (ERA5 0.25° 한반도 403격자)", color="#ffffff", fontsize=14.2, fontweight="bold", va="center")
    hdr_ax.text(
        0.015, 0.23,
        f"설계: v4.6+Neon/GPT 합의 · 경로 G1 고정(남한 178 · 북한 225) · 실험 A 157회×24년(1993–2016) · 실험 B 230회(2022–2026) · 잠금 SHA-256: {rec['sha'][:12]}…",
        color="#d6eaf8", fontsize=8.8, va="center",
    )
    hdr_ax.text(0.985, 0.50, "최종 현업 채택: 4개 대상 전체 M1 평균편차\n30년 체제 기본 유지 (누적: 강수·주별만 채택)", color="#ffffff", fontsize=8.8, fontweight="bold", ha="right", va="center", bbox=dict(boxstyle="round,pad=0.35", facecolor="#148f77", edgecolor="none"))

    # Section 1: Master 4-Target Table
    fig.text(0.020, 0.903, "① 변수 × 상품별 최종 채택 · 다지표 · 교차프레임워크 종합 결과표 (실험 B 230회 핵심 리드 기준)", fontsize=10.2, fontweight="bold", color="#0f3554")
    ax1 = fig.add_axes([0.018, 0.692, 0.964, 0.202])
    h1 = [
        "대상\n(핵심리드)", "최종 채택 /\nStage 1b 주후보", "실험 A (93–16)\nRAW->M1 / 최고",
        "실험 B CRPSS\nRAW->M1 (Δ)", "탈추세CRPSS /\nRPSS / 영역", "BSS\nBN / AN",
        "Bias · MAE\nRMSE · 산포비", "MSSS /\nACC", "남/북 · ASOS66\n· KMA62 (M1)",
        "트랙 R\n(23–26)", "게이트 / 실험 C\n(30y · 누적)", "탐색 B 1위 /\nM6 QDM",
    ]
    r1, c1 = [], []
    for c in rec["core"]:
        r1.append([
            c["label"],
            f"M1 평균편차\n({c['primary']})",
            f"{_fmt(c['exp_a_m0'],3)} -> {_fmt(c['exp_a_m1'],3)}\n(최고 {_fmt(c['exp_a_prim'],3)})",
            f"{_fmt(c['b_m0_crpss'],3)} -> {_fmt(c['b_m1_crpss'],4)}\n({_fmt(c['b_delta_crpss'],3)})",
            f"{_fmt(c['b_m1_crpss_dt'],3)} / {_fmt(c['b_m1_rpss'],3)}\n(영역 {_fmt(c['b_m1_area_crpss'],3)})",
            f"{_fmt(c['b_m1_bss_bn'],3)} /\n{_fmt(c['b_m1_bss_an'],3)}",
            f"{_fmt(c['b_m1_bias'],2)}{c['unit']} · {c['b_m1_mae']:.2f}\nR {c['b_m1_rmse']:.2f} · S {c['b_m1_spread']:.2f}",
            f"{_fmt(c['b_m1_msss'],3)} /\n{_fmt(c['b_m1_acc'],3)}",
            f"{_fmt(c['b_m1_south'],3)} / {_fmt(c['b_m1_north'],3)}\nA66 {_fmt(c['asos_m1'],3)}·K62 {_fmt(c['kma62_m1'],3)}",
            _fmt(c["track_r_oos"], 3),
            f"FAIL -> M1\n30y:{'유지' if c['use_30y'] else '24y'} · 누적:{'O' if c['use_cum'] else 'X'}",
            f"{c['best_b_label']} ({_fmt(c['best_b_crpss'],4)})\nQDM {_fmt(c['qdm_b_crpss'],4)}",
        ])
        bg = (0.98, 0.99, 1.0, 1.0)
        row_col = [bg] * len(h1)
        row_col[1] = (0.89, 0.95, 0.99, 1.0)
        row_col[3] = _heat_mpl(c["b_m1_crpss"])
        row_col[11] = (0.99, 0.95, 0.94, 1.0)
        c1.append(row_col)
    _draw_table(
        ax1, h1, r1,
        col_widths=[0.078, 0.105, 0.082, 0.088, 0.088, 0.056, 0.092, 0.056, 0.105, 0.048, 0.086, 0.116],
        cell_colors=c1, fontsize=7.0, header_fontsize=7.1, left_cols={0, 1},
    )

    # Section 2 (Bottom-Left): All Methods M0-M10 Matrix
    fig.text(0.020, 0.666, "② 전 기법(M0–M10, 11종·12세부) 실험 B (괄호: 실험 A) CRPSS 성적표", fontsize=10.0, fontweight="bold", color="#0f3554")
    ax2 = fig.add_axes([0.018, 0.102, 0.495, 0.556])
    h2 = ["기법 (11종·12세부)", "기온·주별\n(W03–W06)", "기온·월별\n(M01–M03)", "강수·주별\n(W03–W06)", "강수·월별\n(M01–M03)"]
    r2, c2 = [], []
    for ri, mr in enumerate(rec["methods"]):
        sid = mr["spec_id"]
        row_s = [mr["label"]]
        row_c = [(0.88, 0.94, 0.99, 1.0) if sid == "M1" else ((0.99, 0.93, 0.92, 1.0) if sid == "M6" else (0.97, 0.98, 0.99, 1.0))]
        for tag, _, _, _ in TARGETS:
            v = mr["vals"][tag]
            if v is None:
                row_s.append("—")
                row_c.append((0.96, 0.97, 0.98, 1.0))
            else:
                is_best = abs(v["b"] - rec["best_by_tag"][tag]) < 1e-6
                star = " ★" if is_best else ""
                row_s.append(f"{_fmt(v['b'],4)}{star} (A {_fmt(v['a'],3)})")
                row_c.append(_heat_mpl(v["b"]))
        r2.append(row_s)
        c2.append(row_c)
    _draw_table(
        ax2, h2, r2,
        col_widths=[0.24, 0.19, 0.19, 0.19, 0.19],
        cell_colors=c2, fontsize=7.3, header_fontsize=7.4, left_cols={0}, bold_rows={1, 6},
    )

    # Section 3A (Bottom-Right Top): Lead Time Table
    fig.text(0.528, 0.666, "③-A 리드 타임별 CRPSS (실험 B, W01–W08 및 M01–M03)", fontsize=10.0, fontweight="bold", color="#0f3554")
    ax3a = fig.add_axes([0.528, 0.440, 0.454, 0.218])
    h3a = ["대상 (기법)", "W01\n/M01", "W02\n/M02", "W03\n/M03", "W04", "W05", "W06", "W07", "W08"]
    r3a, c3a = [], []
    for tag, lbl, mk, lds in [
        ("t15m_week", "기온·주 (M1 채택)", "M1", ["W01","W02","W03","W04","W05","W06","W07","W08"]),
        ("t15m_mon", "기온·월 (M1 채택)", "M1", ["M01","M02","M03"]),
        ("prcp_week", "강수·주 (M1 채택)", "M1", ["W01","W02","W03","W04","W05","W06","W07","W08"]),
        ("prcp_week", "강수·주 (M7 탐색)", "M7", ["W01","W02","W03","W04","W05","W06","W07","W08"]),
        ("prcp_mon", "강수·월 (M1 채택)", "M1", ["M01","M02","M03"]),
        ("prcp_mon", "강수·월 (M8 CSGD)", "M8", ["M01","M02","M03"]),
    ]:
        vs = [md["by_lead"][tag]["methods"][mk][ld]["crpss"] for ld in lds]
        row_s = [lbl] + [_fmt(v, 3) for v in vs] + ["—"] * (8 - len(vs))
        row_c = [(0.95, 0.97, 0.99, 1.0)] + [_heat_mpl(v) for v in vs] + [(0.97, 0.97, 0.98, 1.0)] * (8 - len(vs))
        r3a.append(row_s)
        c3a.append(row_c)
    _draw_table(ax3a, h3a, r3a, col_widths=[0.24] + [0.095] * 8, cell_colors=c3a, fontsize=7.0, header_fontsize=7.1, left_cols={0})

    # Section 3B & 3C (Bottom-Right Bottom): Season + Year combined cleanly
    fig.text(0.528, 0.410, "③-B 계절별 (4계절) 및 ③-C 연도별 (2022–2026) 독립검증 CRPSS (실험 B 핵심 리드)", fontsize=10.0, fontweight="bold", color="#0f3554")
    ax3bc = fig.add_axes([0.528, 0.102, 0.454, 0.298])
    h3bc = ["대상 (기법)", "봄\nMAM", "여름\nJJA", "가을\nSON", "겨울\nDJF", "2022", "2023", "2024", "2025", "2026"]
    r3bc, c3bc = [], []
    for tag, lbl, mk in [
        ("t15m_week", "기온·주 (M1 채택)", "M1"),
        ("t15m_mon", "기온·월 (M1 채택)", "M1"),
        ("t15m_mon", "기온·월 (M6 QDM)", "M6"),
        ("prcp_week", "강수·주 (M1 채택)", "M1"),
        ("prcp_week", "강수·주 (M7 탐색)", "M7"),
        ("prcp_mon", "강수·월 (M1 채택)", "M1"),
        ("prcp_mon", "강수·월 (M8 CSGD)", "M8"),
    ]:
        sb = md["by_season_exp_b"][tag][mk]
        yb = md["by_year_exp_b"][tag]["methods"][mk]
        sv = [sb[sk]["crpss"] for sk in ["MAM", "JJA", "SON", "DJF"]]
        yv = [yb[y]["crpss"] for y in ["2022", "2023", "2024", "2025", "2026"]]
        r3bc.append([lbl] + [_fmt(v, 3) for v in sv + yv])
        c3bc.append([(0.95, 0.97, 0.99, 1.0)] + [_heat_mpl(v) for v in sv + yv])
    _draw_table(ax3bc, h3bc, r3bc, col_widths=[0.235] + [0.085] * 9, cell_colors=c3bc, fontsize=6.9, header_fontsize=7.0, left_cols={0})

    # Footer executive takeaways box
    ft_ax = fig.add_axes([0.018, 0.018, 0.964, 0.068])
    ft_ax.axis("off")
    ft_ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.008,rounding_size=0.015", facecolor="#f4f8fb", edgecolor="#cbd8e6", linewidth=0.9))
    ft_ax.text(
        0.012, 0.72,
        "■ 현업 채택 결론: 사전 등록 Stage 2 게이트(90% 블록 부트스트랩 CI) 기준 4개 대상 전체 M1 평균편차 최종 채택 · 30년 체제 기본 유지 (누적학습은 강수 주별만 채택).",
        fontsize=8.2, fontweight="bold", color="#0f3554", va="center",
    )
    ft_ax.text(
        0.012, 0.42,
        "■ 기온·QDM 해석: 2022–2026 승온 신호를 보존한 M1이 전 리드·남북한·ASOS66·KMA62에서 최우수(월별 +0.316, Bias +0.002°C). M6 QDM도 승온 델타를 잘 보존해 기온 월별 +0.310(영역 CRPSS +0.367 1위) 달성.",
        fontsize=7.9, color="#24364a", va="center",
    )
    ft_ax.text(
        0.012, 0.14,
        "■ 강수 차기 과제: 강수 핵심 리드에서는 분포 수축형 M8 CSGD(월별 +0.040, 5개년 연속 양수)와 M7 회귀(주별 +0.014, 4계절 양수)가 탐색 1위 -> 2026-08 이후 신규 독립표본에서 사전 등록 재검증 권장.",
        fontsize=7.9, color="#24364a", va="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    d = load_summary_data()
    rec = _collect_master_records(d)

    out_html = GEMINI_ROOT / "reports" / "summary_onepage.html"
    out_md = GEMINI_ROOT / "reports" / "summary_onepage.md"
    out_png = GEMINI_ROOT / "charts" / "12_onepage_master_summary.png"

    out_html.write_text(build_onepage_html(rec), encoding="utf-8")
    out_md.write_text(build_onepage_markdown(rec), encoding="utf-8")
    build_onepage_png(rec, out_png)

    print(f"Saved {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")
    print(f"Saved {out_md} ({out_md.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
