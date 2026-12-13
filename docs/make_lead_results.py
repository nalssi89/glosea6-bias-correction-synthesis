#!/usr/bin/env python
"""세 모델(Claude·Gemini·GPT)의 리드 타임별 CRPSS 점수표(그림·표)와 W03·M01 쌍대 비교를 만든다.

실행: <venv>/bin/python docs/make_lead_results.py   (pandas, pyarrow, matplotlib 필요)
입력(발행·리드별 점수):
  Claude  claude/results/scores/expB_s1b_*.csv.gz, expA_main_*.csv.gz
  Gemini  gemini/results/scores/exp_b_by_method/*.parquet, stage1b_*.parquet
  GPT     gpt/results/scores/method_comparison.parquet, A.parquet
출력: docs/lead_results.md, docs/lead_results_all.csv, docs/lead_tests.csv, docs/charts/lead_*.png
집계: 같은 리드·대상 기간의 사례를 평균 → 대상 시작 달력월을 같은 가중으로 평균 → CRPSS = 1 − CRPS/평년 CRPS.
      이 식으로 세 모델의 실험 B 리드별 M1 값이 각 보고서 값과 일치한다.
"""
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_model_results import (CHARTS, FAMILIES, FKEYS, MODELS, OUT, PRODUCTS, ROOT, family, fmt,  # noqa: E402
                                load_claude, load_gemini, load_gpt, md_table, representative)

LEADS = {"week": [f"W{i:02d}" for i in range(1, 9)], "mon": [f"M{i:02d}" for i in range(1, 4)]}
CORE = {"week": ["W03", "W04", "W05", "W06"], "mon": ["M01", "M02", "M03"]}
TOP = {"week": "W03", "mon": "M01"}
FLABEL = dict(FAMILIES)
NBOOT = 2000
RNG = np.random.default_rng(20261213)


# ------------------------------------------------------------------ 사례 자료
def cases_claude(prod: str, exp: str) -> pd.DataFrame:
    f = ROOT / f"claude/results/scores/exp{'B_s1b' if exp == 'B' else 'A_main'}_{prod}.csv.gz"
    d = pd.read_csv(f, dtype={"init": str, "target_start": str})
    d = d[d["region"] == "all"]
    unit = d["init"] if exp == "B" else d["init"] + "_" + d["test_year"].astype(str)
    return pd.DataFrame({"setting": d["method"].values, "unit": unit.values, "init": d["init"].values,
                         "lead": d["lead"].values, "start": d["target_start"].values,
                         "month": d["target_start"].str[4:6].astype(int).values,
                         "crps": d["crps"].values, "ref": d["ref_crps"].values})


def _gemini_frame(p: pd.DataFrame, setting: str, exp: str) -> pd.DataFrame:
    start = p["valid_start"].astype(str)
    unit = p["init"].astype(str) if exp == "B" else p["init"].astype(str) + "_" + p["source_year"].astype(str)
    return pd.DataFrame({"setting": setting, "unit": unit.values, "init": p["init"].astype(str).values,
                         "lead": p["lead"].astype(str).values, "start": start.values,
                         "month": start.str[4:6].astype(int).values,
                         "crps": p["crps_all"].values, "ref": p["ref_crps_all"].values})


def cases_gemini(prod: str, exp: str) -> pd.DataFrame:
    out = []
    if exp == "B":
        for f in sorted(glob.glob(str(ROOT / f"gemini/results/scores/exp_b_by_method/{prod}_M*.parquet"))):
            out.append(_gemini_frame(pd.read_parquet(f), os.path.basename(f)[len(prod) + 1:-8], exp))
        return pd.concat(out, ignore_index=True)
    # 실험 A: 계열마다 핵심 리드 CRPSS가 가장 높은 설정 하나(M1은 k=0). G2 경로는 뺀다.
    best = {}
    for f in sorted(glob.glob(str(ROOT / f"gemini/results/scores/stage1b_{prod}_M*.parquet"))):
        name = os.path.basename(f)[len(f"stage1b_{prod}_"):-8]
        fam = family(name.split("_")[0])
        if fam == "M1" and name != "M1_k0":
            continue
        d = _gemini_frame(pd.read_parquet(f), fam, exp)
        s = lead_scores(d)
        score = 1 - s["crps"].mean() / s["ref"].mean()
        if fam not in best or score > best[fam][0]:
            best[fam] = (score, d, name)
    out = [v[1] for v in best.values()]
    cases_gemini.names[prod] = {k: v[2] for k, v in best.items()}
    return pd.concat(out, ignore_index=True)


cases_gemini.names = {}
_GPT = {}


def cases_gpt(prod: str, exp: str) -> pd.DataFrame:
    if exp not in _GPT:
        f = "method_comparison.parquet" if exp == "B" else "A.parquet"
        _GPT[exp] = pd.read_parquet(ROOT / "gpt/results/scores" / f)
    var, scale = prod.split("_")
    d = _GPT[exp]
    d = d[(d["var"] == var) & (d["scale"] == scale)]
    init = d["init"].astype(str)
    unit = init if exp == "B" else init + "_" + d["fold"].astype(str)
    lead = ("W" if scale == "week" else "M") + d["lead"].astype(int).astype(str).str.zfill(2)
    return pd.DataFrame({"setting": d["method"].astype(str).values, "unit": unit.values, "init": init.values,
                         "lead": lead.values, "start": d["start"].astype(str).values,
                         "month": d["month"].astype(int).values,
                         "crps": d["crps"].values, "ref": d["ref_crps"].values})


CASES = {"Claude": cases_claude, "Gemini": cases_gemini, "GPT": cases_gpt}


def lead_scores(d: pd.DataFrame) -> pd.DataFrame:
    """설정·리드별 평균 CRPS와 평년 CRPS(대상 기간 → 달력월 → 리드 순서로 평균)."""
    t = d.groupby(["setting", "lead", "start", "month"], as_index=False)[["crps", "ref"]].mean()
    m = t.groupby(["setting", "lead", "month"], as_index=False)[["crps", "ref"]].mean()
    return m.groupby(["setting", "lead"], as_index=False)[["crps", "ref"]].mean()


# ------------------------------------------------------------------ 쌍대 블록 부트스트랩
def paired_test(d: pd.DataFrame, cand: str, leads: list, scale: str):
    """(후보 − M1)/M1 평균 CRPS [%]와 90% 구간. 주별은 발행 8회, 월별은 대상 월 3개 길이의 원형 블록."""
    d = d[d["lead"].isin(leads) & d["setting"].isin([cand, "M1"])]
    key = "init" if scale == "week" else "start"
    t = d.groupby(["setting", "lead", key, "month"], as_index=False)["crps"].mean()
    w = t.pivot_table(index=[key, "lead", "month"], columns="setting", values="crps").dropna().reset_index()
    units = np.sort(w[key].unique())
    pos = {u: i for i, u in enumerate(units)}
    n, nl = len(units), len(leads)
    D = np.full((n, nl), np.nan)
    B = np.full((n, nl), np.nan)
    M = np.zeros((n, nl), dtype=int)
    for j, lead in enumerate(leads):
        x = w[w["lead"] == lead]
        i = x[key].map(pos).values
        D[i, j] = (x[cand] - x["M1"]).values
        B[i, j] = x["M1"].values
        M[i, j] = x["month"].values
    ok = ~np.isnan(D)

    def stat(idx):
        num = den = 0.0
        for j in range(nl):
            k = idx[ok[idx, j]]
            cnt = np.bincount(M[k, j], minlength=13)
            use = cnt > 0
            num += (np.bincount(M[k, j], weights=D[k, j], minlength=13)[use] / cnt[use]).mean()
            den += (np.bincount(M[k, j], weights=B[k, j], minlength=13)[use] / cnt[use]).mean()
        return 100 * num / den

    L = 8 if scale == "week" else 3
    nb = int(np.ceil(n / L))
    boot = np.empty(NBOOT)
    for b in range(NBOOT):
        s = RNG.integers(0, n, nb)
        boot[b] = stat(((s[:, None] + np.arange(L)[None, :]) % n).ravel()[:n])
    return stat(np.arange(n)), np.quantile(boot, 0.05), np.quantile(boot, 0.95)


# ------------------------------------------------------------------ 그림
def lead_scorecard(tab: pd.DataFrame, var: str, exp: str, value: str, lim: float, path, title: str, note: str,
                   cbar: str):
    plt.rcParams.update({"font.family": ["Apple SD Gothic Neo", "NanumGothic", "sans-serif"],
                         "axes.unicode_minus": False})
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#ececec")
    fig = plt.figure(figsize=(12.4, 13.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[8, 3], left=0.175, right=0.985, top=0.868, bottom=0.075,
                          wspace=0.045, hspace=0.115)
    im = None
    for i, model in enumerate(MODELS):
        for j, scale in enumerate(("week", "mon")):
            ax = fig.add_subplot(gs[i, j])
            leads = LEADS[scale]
            d = tab[(tab["model"] == model) & (tab["product"] == f"{var}_{scale}") & (tab["exp"] == exp)]
            mat = np.full((len(FKEYS), len(leads)), np.nan)
            for _, r in d.iterrows():
                mat[FKEYS.index(r["family"]), leads.index(r["lead"])] = r[value]
            im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, norm=Normalize(-lim, lim), aspect="auto")
            for x in range(mat.shape[1]):
                col = mat[:, x]
                best = np.nanargmax(col) if np.isfinite(col).any() else -1
                for y in range(mat.shape[0]):
                    v = col[y]
                    if np.isnan(v):
                        ax.text(x, y, "–", ha="center", va="center", color="#a5a5a5", fontsize=8)
                        continue
                    ax.text(x, y, "0.000" if round(v, 3) == 0 else f"{v:+.3f}", ha="center", va="center",
                            fontsize=8.3, color="white" if abs(v) / lim > 0.62 else "#1a1a1a",
                            fontweight="bold" if y == best else "normal")
            ax.set_xticks(range(len(leads)), leads, fontsize=9.5)
            ax.xaxis.tick_top()
            for lab, lead in zip(ax.get_xticklabels(), leads):
                core = lead in CORE[scale]
                lab.set_fontweight("bold" if core else "normal")
                lab.set_color("#111111" if core else "#8a8a8a")
            ax.set_yticks(range(len(FKEYS)), [f[1] for f in FAMILIES] if j == 0 else [], fontsize=9.3)
            if j == 0:
                ax.get_yticklabels()[FKEYS.index("M1")].set_fontweight("bold")
            ax.tick_params(length=0)
            ax.set_xticks(np.arange(-.5, len(leads)), minor=True)
            ax.set_yticks(np.arange(-.5, len(FKEYS)), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.3)
            ax.tick_params(which="minor", length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            y1 = FKEYS.index("M1")
            for yy in (y1 - .5, y1 + .5):
                ax.plot([-.5, len(leads) - .5], [yy, yy], color="#111111", linewidth=1.0, zorder=4)
            c0 = leads.index(CORE[scale][0])
            ax.add_patch(Rectangle((c0 - .5, -.5), len(CORE[scale]), len(FKEYS), fill=False, edgecolor="#444444",
                                   linewidth=1.1, clip_on=False, zorder=5))
            t0 = leads.index(TOP[scale])
            ax.add_patch(Rectangle((t0 - .5, -.5), 1, len(FKEYS), fill=False, edgecolor="#000000",
                                   linewidth=2.4, clip_on=False, zorder=6))
            if i == 0:
                ax.set_title("주별 W01–W08" if scale == "week" else "월별 M01–M03", fontsize=11.5,
                             fontweight="bold", pad=22)
            if j == 0:
                box = ax.get_position()
                fig.text(0.03, (box.y0 + box.y1) / 2, model, rotation=90, ha="center", va="center", fontsize=12.5,
                         fontweight="bold")
    cax = fig.add_axes([0.36, 0.036, 0.36, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.ax.tick_params(labelsize=8.5)
    cb.set_label(cbar, fontsize=9.5)
    fig.text(0.03, 0.982, title, fontsize=14.5, fontweight="bold", ha="left", va="top")
    fig.text(0.03, 0.957, note, fontsize=9.6, ha="left", va="top", color="#333333", linespacing=1.45)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ 본체
def build():
    rows = pd.concat([load_claude(), load_gemini(), load_gpt()], ignore_index=True)
    rows["family"] = rows["setting"].map(family)
    rep = representative(rows)
    rec, tests = [], []
    for model in MODELS:
        for prod, _, _ in PRODUCTS:
            scale = prod.split("_")[1]
            for exp in ("B", "A"):
                d = CASES[model](prod, exp)
                if model == "Gemini" and exp == "A":
                    keep = {f: f for f in d["setting"].unique()}           # 설정 이름이 이미 계열 이름
                else:
                    r = rep[(rep["model"] == model) & (rep["product"] == prod)]
                    keep = dict(zip(r["setting"], r["family"]))
                    have = set(d["setting"])
                    for st, fam in list(keep.items()):
                        if st not in have:
                            del keep[st]
                            alt = [x for x in sorted(have) if family(x) == fam and x != "M1_k2"]
                            if alt and fam != "M1w":
                                keep[alt[0]] = fam
                d = d[d["setting"].isin(keep)]
                s = lead_scores(d)
                s["crpss"] = 1 - s["crps"] / s["ref"]
                base = s[s["setting"].map(keep) == "M1"].set_index("lead")["crpss"]
                for _, x in s.iterrows():
                    rec.append({"model": model, "product": prod, "exp": exp, "family": keep[x["setting"]],
                                "setting": x["setting"], "lead": x["lead"], "crpss": x["crpss"],
                                "d": x["crpss"] - base.get(x["lead"], np.nan)})
                if exp == "B":
                    m1 = [k for k, v in keep.items() if v == "M1"][0]
                    dd = d.assign(setting=d["setting"].replace({m1: "M1"}))
                    for setting, fam in keep.items():
                        if fam in ("M1", "M0") or setting not in set(d["setting"]):
                            continue
                        sets = [("top", [TOP[scale]]), ("core", CORE[scale])]
                        if scale == "week":
                            sets += [("early", ["W01", "W02"]), ("w03_08", LEADS["week"][2:])]
                        for label, leads in sets:
                            est, lo, hi = paired_test(dd, setting, leads, scale)
                            tests.append({"model": model, "product": prod, "family": fam, "setting": setting,
                                          "leads": label, "rel": est, "lo": lo, "hi": hi})
                print(model, prod, exp, "ok", flush=True)
    tab, tests = pd.DataFrame(rec), pd.DataFrame(tests)
    tab.to_csv(OUT / "lead_results_all.csv", index=False, float_format="%.4f")
    tests.to_csv(OUT / "lead_tests.csv", index=False, float_format="%.3f")
    return tab, tests


def figures(tab):
    note_b = ("칸의 숫자는 실제 값이고 색은 색막대 범위 밖에서 포화한다. 리드 열마다 가장 높은 값을 굵게 썼다.\n"
              "얇은 테두리는 핵심 리드(W03–W06, M01–M03), 굵은 테두리는 최우선 리드(W03, M01), 가로선 사이가 M1이다.")
    spec = [("t15m", "기온", 0.65, 0.10), ("prcp", "강수", 0.30, 0.05)]
    for var, vname, lim_c, lim_d in spec:
        for exp, ename in (("B", "실험 B · 실제 예측 230회"), ("A", "실험 A · 과거예측 교차검증")):
            lead_scorecard(tab, var, exp, "crpss", lim_c, CHARTS / f"lead_{var}_{exp}_crpss.png",
                           f"{vname} 리드 타임별 CRPSS ({ename})",
                           "파랑은 1991–2020 평년분포보다 좋고 빨강은 나쁘다. " + note_b, "CRPSS (0 = 평년분포)")
            lead_scorecard(tab, var, exp, "d", lim_d, CHARTS / f"lead_{var}_{exp}_vs_m1.png",
                           f"{vname} 리드 타임별 M1 대비 CRPSS 차이 ({ename})",
                           "각 기법의 CRPSS에서 같은 모델·같은 리드의 M1 CRPSS를 뺀 값이다. 파랑은 M1보다 좋다. " + note_b,
                           "CRPSS 차이 (0 = M1)")


def cell(x):
    return fmt(x)


def write_md(tab, tests):
    b = tab[tab["exp"] == "B"]

    def val(prod, lead, fam, model, col="crpss"):
        x = b[(b["product"] == prod) & (b["lead"] == lead) & (b["family"] == fam) & (b["model"] == model)]
        return x[col].iloc[0] if len(x) else np.nan

    def span(prod, lead, fam, col="crpss"):
        v = [val(prod, lead, fam, m, col) for m in MODELS]
        v = [x for x in v if not pd.isna(x)]
        return f"{fmt(min(v))}~{fmt(max(v))}" if max(v) - min(v) >= 0.0005 else fmt(v[0])

    def tspan(prod, fam, leads):
        t = tests[(tests["product"] == prod) & (tests["family"] == fam) & (tests["leads"] == leads)]
        return f"{t['rel'].min():+.1f}~{t['rel'].max():+.1f}%".replace("-", "−")

    L = ["# 리드 타임별 점수표: 세 모델의 기법별 결과", "",
         "2026-12-13 · 자동 생성: `docs/make_lead_results.py` · 전체 수치: [lead_results_all.csv](lead_results_all.csv), "
         "[lead_tests.csv](lead_tests.csv) · 계열별 종합표: [model_results.md](model_results.md) · "
         "최종 권고: [final_recommendation.md](final_recommendation.md)", "",
         "403격자 CRPSS를 리드별로 따로 계산했다. 기준은 1991–2020 평년분포다. 핵심 리드는 W03–W06과 M01–M03이고, "
         "그중 W03과 M01을 최우선으로 본다. 세 모델의 발행·리드별 점수 파일을 같은 식으로 집계했으며, "
         "이 식으로 구한 M1의 리드별 값은 세 모델의 보고서 값과 일치한다.", "",
         "## 1. 최우선 리드 W03·M01 (실험 B, 실제 예측 230회)", "",
         f"- **기온은 W03과 M01에서도 M1보다 유의하게 높은 기법이 없다.** M1은 W03 {span('t15m_week', 'W03', 'M1')}, M01 {span('t15m_mon', 'M01', 'M1')}이다. "
         f"M1과의 차이는 W03의 M2가 {span('t15m_week', 'W03', 'M2', 'd')}, M01의 M7이 {span('t15m_mon', 'M01', 'M7', 'd')}이다.",
         f"- **강수 W03은 M1이 평년 수준이고 회귀형이 조금 높다.** M1 {span('prcp_week', 'W03', 'M1')}, "
         f"M7 {span('prcp_week', 'W03', 'M7')}, M8 {span('prcp_week', 'W03', 'M8')}이다.",
         f"- **강수 M01도 같은 방향이지만 차이가 구간 안이다.** M1 {span('prcp_mon', 'M01', 'M1')}, "
         f"M7 {span('prcp_mon', 'M01', 'M7')}, M8 {span('prcp_mon', 'M01', 'M8')}이다.",
         "- **강수는 W03·M01에서 가장 높은 값이 CRPSS +0.03이다.** 보정 기법을 바꿔 얻는 폭이 0.02 안팎이다.",
         "- **강수의 M7·M8·M10이 M1보다 높게 나오는 것은 채점 조건의 차이다.** 이 문서의 값은 전달하는 멤버를 그대로 채점한 것이다. "
         "M1은 무작위 표본인 실시간 멤버라서 표본 잡음만큼(주별 강수 2.2%) CRPS가 커지고, 분위수에 멤버를 놓는 M7·M8·M10은 그 몫이 없다. "
         "공정 CRPS로 맞추면 Claude 기준 W03의 M7 − M1은 +0.8% [−1.9, +3.3]로 차이가 없다([final_recommendation.md](final_recommendation.md) 4.2절).", ""]

    for scale, lead in (("week", "W03"), ("mon", "M01")):
        header = ["계열"] + [f"{v} {m}" for v in ("기온", "강수") for m in MODELS]
        body = []
        cols = {(v, m): [val(f"{v}_{scale}", lead, fk, m) for fk in FKEYS] for v in ("t15m", "prcp") for m in MODELS}
        for i, (fk, fl) in enumerate(FAMILIES):
            cells = []
            for v in ("t15m", "prcp"):
                for m in MODELS:
                    x = cols[(v, m)][i]
                    s_ = cell(x)
                    if not pd.isna(x) and x == np.nanmax(cols[(v, m)]):
                        s_ = f"**{s_}**"
                    cells.append(s_)
            if any(c != "–" for c in cells):
                body.append([f"**{fl}**" if fk == "M1" else fl] + cells)
        L += [f"### {lead} CRPSS", "", md_table(header, body), ""]

    L += ["## 2. M1 대비 쌍대 비교 (실험 B)", "",
          "값은 (기법 − M1)/M1의 평균 CRPS 변화율[%]과 90% 구간이다. 음수면 M1보다 좋다. "
          "**굵은 값**은 구간 전체가 0보다 작다(M1보다 유의하게 좋음). "
          "주별은 발행 8회, 월별은 대상 월 3개 길이의 블록을 2,000회 재표집했다.", "",
          f"- **기온에서 M1보다 유의하게 좋은 기법은 없다.** W03에서 M2는 {tspan('t15m_week', 'M2', 'top')} 나쁘다.",
          f"- **강수 주별은 M7이 핵심 리드 묶음에서 세 모델 모두 유의하게 좋다**({tspan('prcp_week', 'M7', 'core')}). "
          "W03 하나만 보면 GPT와 Gemini에서 유의하고 Claude는 구간에 0이 들어간다.",
          f"- **강수 월별은 M7·M8이 조금 좋지만 유의하지 않다**(M01에서 M7 {tspan('prcp_mon', 'M7', 'top')}).",
          "- **강수 월별 M10은 M01에서 구간이 0을 벗어나지만 구현 간 크기가 다르다.** Claude −2.1%, GPT −0.2%이고 Gemini는 값이 없다.",
          "- **강수에서 M7·M8·M10의 굵은 값은 기법의 우위로 읽으면 안 된다.** 멤버 표본 잡음의 차이이고, 공정 CRPS로는 사라진다.",
          "- **기법이 9개 계열이라 다중 비교다.** 개별 구간이 0을 벗어나도 사후 비교의 근거로만 읽어야 한다.", ""]
    for prod, pname, _ in PRODUCTS:
        scale = prod.split("_")[1]
        t = tests[tests["product"] == prod]
        header = ["계열"] + [f"{TOP[scale]} {m}" for m in MODELS] + [f"{CORE[scale][0]}–{CORE[scale][-1]} {m}" for m in MODELS]
        body = []
        for fk, fl in FAMILIES:
            cells = []
            for leads in ("top", "core"):
                for m in MODELS:
                    x = t[(t["family"] == fk) & (t["leads"] == leads) & (t["model"] == m)]
                    if not len(x):
                        cells.append("–")
                        continue
                    r = x.iloc[0]
                    s_ = f"{r['rel']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]".replace("-", "−")
                    cells.append(f"**{s_}**" if r["hi"] < 0 else s_)
            if any(c != "–" for c in cells):
                body.append([fl] + cells)
        L += [f"### {pname}", "", md_table(header, body), ""]
        if prod == "prcp_week":
            header = ["계열"] + [f"W01–W02 {m}" for m in MODELS] + [f"W03–W08 {m}" for m in MODELS]
            body = []
            for fk, fl in FAMILIES:
                if fk not in ("M1w", "M7", "M8", "M10"):
                    continue
                cells = []
                for leads in ("early", "w03_08"):
                    for m in MODELS:
                        x = t[(t["family"] == fk) & (t["leads"] == leads) & (t["model"] == m)]
                        if not len(x):
                            cells.append("–")
                            continue
                        r = x.iloc[0]
                        s_ = f"{r['rel']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]".replace("-", "−")
                        cells.append(f"**{s_}**" if r["hi"] < 0 else s_)
                body.append([fl] + cells)
            L += ["강수 주별의 리드 구간별 비교(W01–W02와 W03–W08):", "", md_table(header, body), "",
                  "- **M1 학습 창 k=1은 W01–W02에서만 유의하게 좋다.**",
                  "- **M7·M8은 W01–W02에서 M1보다 나쁘거나 같고, W03–W08에서는 세 모델 모두 유의하게 좋다.**", ""]

    L += ["## 3. 리드별 점수표 그림 (실험 B)", "",
          "얇은 테두리가 핵심 리드, 굵은 테두리가 최우선 리드(W03, M01)다. 행은 모델, 열은 리드다.", "",
          "![기온 리드별 CRPSS](charts/lead_t15m_B_crpss.png)", "",
          "![기온 리드별 M1 대비 차이](charts/lead_t15m_B_vs_m1.png)", "",
          "![강수 리드별 CRPSS](charts/lead_prcp_B_crpss.png)", "",
          "![강수 리드별 M1 대비 차이](charts/lead_prcp_B_vs_m1.png)", "",
          "- **기온**: M1과 0.01 이내로 같은 것은 M1 k=1(Claude)과 M10(GPT)뿐이다. 나머지 기법은 W03–W08과 M01–M03에서 거의 모두 M1보다 낮다.",
          "- **강수 주별**: W01–W02는 M1 계열이 높고, W03부터는 M7·M8·M10이 M1보다 높다. 리드에 따라 유리한 기법이 갈린다.",
          "- **강수 월별**: M2–M5는 세 리드 모두 M1보다 낮고 M01에서 차이가 가장 크다. M7·M8은 M01에서 0.01~0.02 높고 M02–M03에서는 M1과 비슷하다.", "",
          "## 4. 리드별 표 (실험 B CRPSS)", ""]
    for prod, pname, _ in PRODUCTS:
        scale = prod.split("_")[1]
        L += [f"### {pname}", ""]
        for m in MODELS:
            d = b[(b["product"] == prod) & (b["model"] == m)]
            piv = d.pivot_table(index="family", columns="lead", values="crpss")
            names = d.drop_duplicates("family").set_index("family")["setting"]
            body = []
            for fk, fl in FAMILIES:
                if fk not in piv.index:
                    continue
                label = fl if names[fk] in (fk, "M1") else f"{fl} (`{names[fk]}`)"
                cells = []
                for lead in LEADS[scale]:
                    x = piv.loc[fk, lead] if lead in piv.columns else np.nan
                    s_ = cell(x)
                    if not pd.isna(x) and lead in piv.columns and x == piv[lead].max():
                        s_ = f"**{s_}**"
                    cells.append(s_)
                body.append([f"**{label}**" if fk == "M1" else label] + cells)
            L += [m, "", md_table(["계열"] + LEADS[scale], body), ""]

    gem = "; ".join(f"{pn} " + ", ".join(f"{k}=`{v}`" for k, v in sorted(cases_gemini.names.get(pk, {}).items(),
                                                                         key=lambda kv: FKEYS.index(kv[0])) if k != v)
                    for pk, pn, _ in PRODUCTS)
    L += ["## 5. 부록: 실험 A(과거예측 교차검증)의 리드별 점수표", "",
          "실험 A는 채점 보정이 모델마다 달라 같은 모델 안에서만 비교한다. Gemini의 실험 A 사례 파일은 핵심 리드만 있다.", "",
          "![기온 실험 A CRPSS](charts/lead_t15m_A_crpss.png)", "",
          "![기온 실험 A M1 대비 차이](charts/lead_t15m_A_vs_m1.png)", "",
          "![강수 실험 A CRPSS](charts/lead_prcp_A_crpss.png)", "",
          "![강수 실험 A M1 대비 차이](charts/lead_prcp_A_vs_m1.png)", "",
          "- **강수 W03에서 M7은 실험 A에서도 Claude와 GPT의 M1보다 높다**(M1 −0.030, M7 −0.021~−0.022). "
          "Gemini의 M7은 실험 A에서 크게 낮다(W03 −0.067, M01 −1.116).",
          "- **실험 A의 순위는 실험 B에서 자주 뒤집힌다.** 강수 W03의 M2·M4는 실험 A에서 M1보다 높고 실험 B에서는 크게 낮다. "
          "기온의 M2도 Claude와 GPT의 실험 A 모든 리드에서 M1보다 높았다가 실험 B에서 낮아진다.", "",
          "## 6. 계산 방법", "",
          "- 집계: 같은 리드·대상 기간의 사례를 평균하고, 대상 시작 달력월을 같은 가중으로 평균한 뒤 CRPSS = 1 − CRPS/평년 CRPS로 구했다.",
          "- 대표 설정: 계열에 설정이 여럿이면 실험 A의 핵심 리드 CRPSS가 가장 높은 설정이다([model_results.md](model_results.md)와 같다). "
          "Gemini의 강수 주별 M8은 사례 파일이 있는 CSGD 설정을 썼다.",
          "- Gemini는 M9·M10의 발행별 점수 파일이 없어 리드별 값을 계산하지 못했다.",
          f"- Gemini 실험 A의 계열별 설정: {gem}.",
          "- 쌍대 비교: 같은 블록에서 기법과 M1의 CRPS 차이를 구해 재표집했다. 블록은 주별이 연속 발행 8회, 월별이 연속 대상 월 3개다(GPT의 판정 규칙과 같다).", ""]
    (OUT / "lead_results.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    tab, tests = build()
    figures(tab)
    write_md(tab, tests)
    print("done", len(tab), len(tests))
