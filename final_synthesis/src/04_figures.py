"""통합 결과 그림. 사용 (프로젝트 루트에서):  python final_synthesis/src/04_figures.py

  charts/lead_skill.png    리드별 CRPSS와 90% 구간 (기준: 고정 기후값 R0, 추세 기후값 R1)
  charts/reliability.png   삼분위 신뢰도 기울기, 80% 구간 포함률 (M1 대 기후값 혼합)
구간 막대가 있는 여러 칸 그림이라 matplotlib으로 그렸다. 단순 막대 그림은 ztd-charts(charts/specs/*.json)로 그렸다.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth import CORE, FS, GROUPS, LEADS, PNAME, PRODUCTS, TOP  # noqa: E402

plt.rcParams.update({"font.family": ["Apple SD Gothic Neo", "NanumGothic", "sans-serif"], "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False})
R = FS / "results"; C = FS / "charts"; C.mkdir(exist_ok=True)
INK, GREY, BLUE, ORANGE = "#1f2933", "#9aa5b1", "#1f6fb2", "#d9822b"

S = pd.read_csv(R / "lead_skill.csv")
fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), constrained_layout=True)
for ax, (v, s) in zip(axes.ravel(), PRODUCTS):
    d = S[(S["product"] == f"{v}_{s}") & S["leads"].isin(LEADS[s])].set_index(["forecast", "leads"])
    x = np.arange(len(LEADS[s]))
    series = [("M1", "r0", GREY, "o", "M1, 기준 R0 (고정 기후값)", -0.2)]
    if v == "t15m":
        series += [("M1", "r1", BLUE, "o", "M1, 기준 R1 (추세 기후값)", 0.0), ("M1+기후값 혼합", "r1", ORANGE, "s", "M1+기후값 혼합, 기준 R1", 0.2)]
    else:
        series += [("M1+기후값 혼합", "r0", ORANGE, "s", "M1+기후값 혼합, 기준 R0", 0.2)]
    for fc, ref, col, mk, lab, off in series:
        g = d.loc[fc].reindex(LEADS[s]); y = g[f"crpss_{ref}"].values
        ax.errorbar(x + off, y, yerr=[y - g[f"crpss_{ref}_lo"].values, g[f"crpss_{ref}_hi"].values - y], fmt=mk, color=col, ms=5.5,
                    lw=1.3, capsize=2.5, label=lab)
    ax.axhline(0, color=INK, lw=0.8)
    core = [LEADS[s].index(l) for l in GROUPS[s][CORE[s]]]
    ax.axvspan(min(core) - 0.5, max(core) + 0.5, color="#f1f4f8", zorder=0)
    t = LEADS[s].index(TOP[s]); ax.axvspan(t - 0.5, t + 0.5, color="#dfe7f1", zorder=0)
    ax.set_xticks(x, LEADS[s]); ax.set_title(PNAME[(v, s)], fontsize=12.5, fontweight="bold", loc="left")
    ax.set_ylabel("CRPSS (공정 CRPS)"); ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.grid(axis="y", color="#e4e7eb", lw=0.6)
fig.suptitle("리드별 숙련도와 90% 구간 (실예측 230회, 달력 월 균형). 짙은 띠는 최우선 리드, 옅은 띠는 핵심 리드",
             fontsize=11.5, x=0.01, ha="left")
fig.savefig(C / "lead_skill.png", dpi=200); plt.close(fig)

D = pd.read_csv(R / "diagnostics.csv")
fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
keys = [(f"{v}_{s}", g) for v, s in PRODUCTS for g in (TOP[s], CORE[s])]
lab = [f"{PNAME[(v, s)]}\n{g}" for v, s in PRODUCTS for g in (TOP[s], CORE[s])]
x = np.arange(len(keys))
for ax, col, title, ideal, band in zip(axes, ("slope_bn", "slope_an", "cov80"), ("신뢰도 기울기: 평년보다 낮음", "신뢰도 기울기: 평년보다 높음",
                                       "80% 구간 포함률"), (1.0, 1.0, 0.8), ((0.8, 1.2), (0.8, 1.2), (0.75, 0.85))):
    for fc, c_, off in (("M1", BLUE, -0.18), ("M1+기후값 혼합", ORANGE, 0.18)):
        y = [D[(D["product"] == p) & (D["leads"] == g) & (D["forecast"] == fc)][col].values[0] for p, g in keys]
        ax.bar(x + off, y, 0.34, color=c_, label=fc)
    ax.axhspan(*band, color="#e8f3ea", zorder=0); ax.axhline(ideal, color=INK, lw=0.8, ls="--")
    ax.set_xticks(x, lab, fontsize=7.2); ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left")
    ax.set_ylim(0, 1.7 if col != "cov80" else 1.0); ax.grid(axis="y", color="#e4e7eb", lw=0.6)
axes[0].legend(fontsize=8.5, frameon=False)
fig.suptitle("확률 예보의 신뢰도 (점선은 이상값, 초록 띠는 허용 범위)", fontsize=11.5, x=0.01, ha="left")
fig.savefig(C / "reliability.png", dpi=200); plt.close(fig)
print("figures ok")

# ------------------------------------------------------------------ ztd-charts 막대 그림 (사양 파일을 쓰고 CLI로 그린다)
import json
import subprocess

(C / "specs").mkdir(exist_ok=True)
g = S.set_index(["product", "forecast", "leads"])
t = [{"lead": l, "ref": n, "crpss": round(float(g.loc[("t15m_week", "M1", l)][k]), 3)} for l in LEADS["week"]
     for n, k in (("고정 기후값 기준", "crpss_r0"), ("추세 기후값 기준", "crpss_r1"))]
p = [{"lead": l, "fc": n, "crpss": round(float(g.loc[("prcp_week", f, l)]["crpss_r0"]), 3)} for l in LEADS["week"]
     for n, f in (("M1", "M1"), ("M1+평년 혼합 (최종)", "M1+기후값 혼합"))]
w3 = g.loc[("t15m_week", "M1", "W03")]
specs = {
    "t15m_week_reference": {"type": "bar", "data": t, "encoding": {"x": "lead", "y": "crpss", "series": "ref"},
                            "options": {"layout": "grouped", "locale": "ko-KR", "highlight": "추세 기후값 기준", "showLabels": True, "format": {"minimumFractionDigits": 2, "maximumFractionDigits": 2}},
                            "card": {"title": "기온 주별 M1의 리드별 숙련도", "subtitle": "CRPSS, 실예측 230회 (공정 CRPS, 달력 월 균형)",
                                     "takeaway": f"추세를 빼면 W03 숙련도는 {w3['crpss_r0']:.2f}에서 {w3['crpss_r1']:.2f}로 준다", "level": "basic", "legend": "auto"}},
    "prcp_week_mix": {"type": "bar", "data": p, "encoding": {"x": "lead", "y": "crpss", "series": "fc"},
                      "options": {"layout": "grouped", "locale": "ko-KR", "highlight": "M1+평년 혼합 (최종)", "showLabels": True, "format": {"minimumFractionDigits": 2, "maximumFractionDigits": 2}},
                      "card": {"title": "강수 주별의 리드별 숙련도", "subtitle": "기후값 대비 CRPSS, 실예측 230회 (공정 CRPS, 달력 월 균형)",
                               "takeaway": "W03 이후 M1은 기후값보다 나쁘다. 평년과 섞으면 W03–W06은 기후값과 구별되지 않는다", "level": "basic", "legend": "auto"}}}
for name, spec in specs.items():
    f = C / "specs" / f"{name}.json"; f.write_text(json.dumps(spec, ensure_ascii=False, indent=1))
    r = subprocess.run(["npx", "--yes", "ztd-charts-cli", "render", str(f), "--out", str(C / f"{name}.png"), "--scale", "2"], capture_output=True, text=True)
    print(name, "ok" if r.returncode == 0 else (r.stderr or r.stdout)[-300:])
