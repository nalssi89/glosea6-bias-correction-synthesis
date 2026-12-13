#!/usr/bin/env python
"""세 모델(Claude·Gemini·GPT)의 기법별 점수를 모아 표(Markdown·CSV)와 점수표 그림을 만든다.

실행: <venv>/bin/python docs/make_model_results.py   (pandas, matplotlib 필요)
입력: claude/dashboard/summary_methods.csv
      gemini/results/scores/all_methods_m0_m10_comparison.csv, stage1b_summary_prcp_week.csv
      gpt/reports/A.csv, gpt/reports/method_comparison.csv
출력: docs/model_results.md, docs/model_results_all.csv, docs/charts/scorecard_*.png
"""
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs"
CHARTS = OUT / "charts"
CHARTS.mkdir(exist_ok=True)

PRODUCTS = [("t15m_week", "기온 주별", "W03–W06"), ("t15m_mon", "기온 월별", "M01–M03"),
            ("prcp_week", "강수 주별", "W03–W06"), ("prcp_mon", "강수 월별", "M01–M03")]
PKEYS = [p[0] for p in PRODUCTS]
MODELS = ["Claude", "Gemini", "GPT"]
FAMILIES = [("M0", "M0 원시"), ("M1", "M1 평균편차"), ("M1w", "M1 학습 창 k=1"), ("M2", "M2 평균·분산"),
            ("M3", "M3 경험 QM"), ("M4", "M4 모수 QM"), ("M5", "M5 DQM/QM"), ("M6", "M6 QDM"),
            ("M7", "M7 회귀"), ("M8", "M8 EMOS/CSGD"), ("M9", "M9 LightGBM"), ("M10", "M10 결합")]
FKEYS = [f[0] for f in FAMILIES]


def family(name: str) -> str:
    if re.fullmatch(r"M1_k\d", name):
        return "M1w"
    return re.match(r"M\d+", name).group(0)


def load_claude() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "claude/dashboard/summary_methods.csv")
    names = {"기온 주별 W03-06": "t15m_week", "기온 월별 M01-03": "t15m_mon",
             "강수 주별 W03-06": "prcp_week", "강수 월별 M01-03": "prcp_mon"}
    return pd.DataFrame({"model": "Claude", "product": d["상품"].map(names), "setting": d["기법"],
                         "A": d["CRPSS A"], "B": d["CRPSS B"], "rpssB": d["RPSS"]})


def load_gemini() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "gemini/results/scores/all_methods_m0_m10_comparison.csv")
    g = pd.DataFrame({"model": "Gemini", "product": d["target"], "setting": d["spec_id"],
                      "A": d["exp_a_crpss"], "B": d["exp_b_crpss"], "rpssB": d["exp_b_rpss"]})
    # 강수 주별 M1의 A는 종합표에 k=2 값이 들어 있다. B(k=0)와 맞추려고 Stage 1b 요약에서 k=0, k=2를 따로 읽는다.
    s = pd.read_csv(ROOT / "gemini/results/scores/stage1b_summary_prcp_week.csv").set_index("name")["crpss_all"]
    g.loc[(g["product"] == "prcp_week") & (g["setting"] == "M1"), "A"] = s["M1_k0"]
    extra = pd.DataFrame([{"model": "Gemini", "product": "prcp_week", "setting": "M1_k2",
                           "A": s["M1_k2"], "B": np.nan, "rpssB": np.nan}])
    return pd.concat([g, extra], ignore_index=True)


def load_gpt() -> pd.DataFrame:
    a = pd.read_csv(ROOT / "gpt/reports/A.csv")
    b = pd.read_csv(ROOT / "gpt/reports/method_comparison.csv")
    m = b.merge(a[["var", "scale", "method", "crpss"]], on=["var", "scale", "method"], how="outer",
                suffixes=("", "_A"))
    return pd.DataFrame({"model": "GPT", "product": m["var"] + "_" + m["scale"], "setting": m["method"],
                         "A": m["crpss_A"], "B": m["crpss"], "rpssB": m["rpss"]})


def representative(rows: pd.DataFrame) -> pd.DataFrame:
    """모델·상품·계열마다 설정 하나를 고른다: 실험 A의 CRPSS가 가장 높은 설정(동률이면 이름이 짧은 설정)."""
    rows = rows[rows["setting"] != "M1_k2"]   # 학습 창 행은 k=1만 쓴다(k=2는 모델별 전체 표에 남긴다)
    r = rows.assign(_a=rows["A"].fillna(-np.inf), _n=rows["setting"].str.len())
    r = r.sort_values(["_a", "_n"], ascending=[False, True])
    return r.groupby(["model", "product", "family"], as_index=False).first().drop(columns=["_a", "_n"])


def fmt(x) -> str:
    if pd.isna(x):
        return "–"
    return "0.000" if round(x, 3) == 0 else f"{x:+.3f}".replace("-", "−")


def md_table(header: list, rows: list) -> str:
    out = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def scorecard(rep: pd.DataFrame, value: str, limits: dict, path: Path, title: str, note: str, cbar: str):
    """2행(실험 A·B) × 4열(상품) 점수표. 칸 숫자는 실제 값, 색은 limits 범위에서 포화한다."""
    plt.rcParams.update({"font.family": ["Apple SD Gothic Neo", "NanumGothic", "sans-serif"],
                         "axes.unicode_minus": False})
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#ececec")
    fig = plt.figure(figsize=(13.2, 10.4))
    gs = fig.add_gridspec(2, 4, left=0.16, right=0.985, top=0.835, bottom=0.105, wspace=0.07, hspace=0.12)
    exps = [("A", "실험 A · 과거예측 교차검증\n(HCST 1993–2016)"), ("B", "실험 B · 실제 예측 230회\n(2022–2026 발행)")]
    images = {}
    for i, (exp, elabel) in enumerate(exps):
        for j, (pk, pname, lead) in enumerate(PRODUCTS):
            ax = fig.add_subplot(gs[i, j])
            mat = np.full((len(FKEYS), len(MODELS)), np.nan)
            for _, r in rep[rep["product"] == pk].iterrows():
                mat[FKEYS.index(r["family"]), MODELS.index(r["model"])] = r[f"{value}{exp}"]
            lim = limits[pk[:4]]
            images[pk[:4]] = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, norm=Normalize(-lim, lim),
                                       aspect="auto")
            best = np.nanargmax(mat, axis=0)
            for y in range(mat.shape[0]):
                for x in range(mat.shape[1]):
                    v = mat[y, x]
                    if np.isnan(v):
                        ax.text(x, y, "–", ha="center", va="center", color="#9a9a9a", fontsize=9)
                        continue
                    dark = abs(v) / lim > 0.62
                    ax.text(x, y, "0.000" if round(v, 3) == 0 else f"{v:+.3f}", ha="center", va="center", fontsize=8.6,
                            color="white" if dark else "#1a1a1a",
                            fontweight="bold" if best[x] == y else "normal")
            ax.set_xticks(range(len(MODELS)), MODELS, fontsize=9.5)
            ax.xaxis.tick_top()
            ax.tick_params(length=0)
            ax.set_yticks(range(len(FKEYS)), [f[1] for f in FAMILIES] if j == 0 else [], fontsize=9.5)
            ax.set_xticks(np.arange(-.5, len(MODELS)), minor=True)
            ax.set_yticks(np.arange(-.5, len(FKEYS)), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.4)
            ax.tick_params(which="minor", length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.add_patch(Rectangle((-.5, FKEYS.index("M1") - .5), len(MODELS), 1, fill=False, edgecolor="#111111",
                                   linewidth=1.6, clip_on=False, zorder=5))
            if i == 0:
                ax.set_title(f"{pname}  {lead}", fontsize=11.5, fontweight="bold", pad=24)
            if j == 0:
                box = ax.get_position()
                fig.text(0.028, (box.y0 + box.y1) / 2, elabel, rotation=90, ha="center", va="center",
                         fontsize=10.5, fontweight="bold", linespacing=1.4)
    for key, x0, label in [("t15m", 0.16, "기온"), ("prcp", 0.578, "강수")]:
        cax = fig.add_axes([x0 + 0.05, 0.055, 0.30, 0.015])
        cb = fig.colorbar(images[key], cax=cax, orientation="horizontal", extend="both")
        cb.ax.tick_params(labelsize=8.5)
        cb.set_label(f"{label} · {cbar}", fontsize=9.5)
    fig.text(0.028, 0.978, title, fontsize=14.5, fontweight="bold", ha="left", va="top")
    fig.text(0.028, 0.948, note, fontsize=9.6, ha="left", va="top", color="#333333")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    rows = pd.concat([load_claude(), load_gemini(), load_gpt()], ignore_index=True)
    rows["family"] = rows["setting"].map(family)
    rows = rows[rows["product"].isin(PKEYS)].reset_index(drop=True)
    rows.to_csv(OUT / "model_results_all.csv", index=False, float_format="%.4f")

    rep = representative(rows)
    m1 = rep[rep["family"] == "M1"].set_index(["model", "product"])
    rep["dA"] = [r["A"] - m1.loc[(r["model"], r["product"]), "A"] for _, r in rep.iterrows()]
    rep["dB"] = [r["B"] - m1.loc[(r["model"], r["product"]), "B"] for _, r in rep.iterrows()]
    rep = rep.rename(columns={"A": "cA", "B": "cB"})

    scorecard(rep, "c", {"t15m": 0.35, "prcp": 0.12}, CHARTS / "scorecard_crpss.png",
              "기법별 CRPSS 점수표: 세 모델 비교",
              "파랑은 1991–2020 평년분포보다 좋고 빨강은 나쁘다. 칸의 숫자는 실제 값이며 색은 색막대 범위 밖에서 포화한다.\n"
              "검은 테두리는 M1, 굵은 숫자는 그 모델에서 가장 높은 값, –는 평가하지 않은 기법이다.",
              "CRPSS (0 = 평년분포)")
    scorecard(rep, "d", {"t15m": 0.12, "prcp": 0.06}, CHARTS / "scorecard_vs_m1.png",
              "M1 대비 CRPSS 차이: 세 모델 비교",
              "각 기법의 CRPSS에서 같은 모델의 M1 CRPSS를 뺀 값이다. 파랑은 M1보다 좋고 빨강은 나쁘다.\n"
              "실험 A에서 파랗던 기법이 실험 B에서 빨갛게 바뀌면 교차검증의 이득이 실제 예측에서 사라진 것이다.",
              "CRPSS 차이 (0 = M1)")

    # ---------- Markdown ----------
    L = ["# 세 모델의 기법별 결과 종합표", "",
         "2026-12-12 · 자동 생성: `docs/make_model_results.py` · 전체 수치: [model_results_all.csv](model_results_all.csv) · "
         "최종 권고: [final_recommendation.md](final_recommendation.md)", "",
         "403격자, 핵심 리드(주별 W03–W06, 월별 M01–M03)의 CRPSS다. 기준은 1991–2020 평년분포이고 양수면 평년보다 좋다. "
         "실험 A는 과거예측 교차검증(HCST 1993–2016), 실험 B는 실제 예측 230회(2022-03-07~2026-07-27 발행)다.", "",
         "## 1. 점수표 그림", "",
         "![기법별 CRPSS 점수표](charts/scorecard_crpss.png)", "",
         "![M1 대비 CRPSS 차이](charts/scorecard_vs_m1.png)", "",
         "- **M1 점수는 세 모델이 같다.** 실험 B의 M1 행은 세 열의 값이 반올림 차이(0.001) 안에서 일치한다.",
         "- **기온은 실험 B에서 M1보다 뚜렷하게 높은 기법이 없다.** M1 학습 창 k=1(주별 +0.003, 월별 −0.002)과 "
         "GPT의 M10(주별 +0.001, 월별 0.000)만 M1과 같은 수준이고, 나머지는 모두 낮다.",
         "- **기온의 순위가 A와 B에서 뒤집힌다.** A에서 M1보다 높던 평균·분산 보정, 분위사상, 회귀형이 B에서는 세 모델 모두 M1보다 낮다.",
         "- **강수 주별은 회귀형(M7·M8·M10)이 B에서 M1보다 0.01~0.02 높다.** 세 모델에서 방향이 같다. 사후 비교다.",
         "- **강수 월별의 회귀형 이득은 더 작다.** M7은 +0.005~+0.011, M10은 +0.002~+0.015이고 M8은 −0.002~+0.010이다.",
         "- **강수 월별의 M2–M5는 A와 B가 반대다.** A에서는 세 모델 모두 M1보다 높았고 B에서는 모두 낮았다.", "",
         "## 2. 계열별 실험 B CRPSS", "",
         "한 계열에 설정이 여럿이면 실험 A의 CRPSS가 가장 높은 설정을 대표로 썼다. 굵은 값은 그 열의 최고값이다.", ""]

    for var, vname in [("t15m", "기온"), ("prcp", "강수")]:
        pks = [p for p in PRODUCTS if p[0].startswith(var)]
        header = ["계열"] + [f"{p[1][-2:]} {m}" for p in pks for m in MODELS]
        piv = rep[rep["product"].isin([p[0] for p in pks])].pivot_table(index="family", columns=["product", "model"],
                                                                         values="cB", dropna=False)
        body = []
        for fk, fl in FAMILIES:
            cells = []
            for p in pks:
                for m in MODELS:
                    v = piv.loc[fk, (p[0], m)] if fk in piv.index and (p[0], m) in piv.columns else np.nan
                    s = fmt(v)
                    if not pd.isna(v) and v == piv[(p[0], m)].max():
                        s = f"**{s}**"
                    cells.append(s)
            if any(c != "–" for c in cells):
                body.append([f"**{fl}**" if fk == "M1" else fl] + cells)
        L += [f"### {vname}", "", md_table(header, body), ""]

    L += ["대표 설정(기본 이름과 다른 경우):", ""]
    for m in MODELS:
        parts = []
        for pk, pname, _ in PRODUCTS:
            r = rep[(rep["model"] == m) & (rep["product"] == pk)]
            names = [s for s, f in zip(r["setting"], r["family"]) if s != f and f != "M1w"]
            names += [s for s, f in zip(r["setting"], r["family"]) if f == "M1w"]
            if names:
                parts.append(f"{pname} " + ", ".join(f"`{n}`" for n in sorted(names, key=lambda n: FKEYS.index(family(n)))))
        if parts:
            L.append(f"- {m}: " + " · ".join(parts))
    L += ["", "## 3. 모델별 전체 설정", "",
          "각 모델이 평가한 모든 설정이다. A·B는 CRPSS, RPSS는 실험 B의 값이다.", ""]

    for m in MODELS:
        L += [f"### {m}", ""]
        d = rows[rows["model"] == m].copy()
        d["_f"] = d["family"].map(FKEYS.index)
        order = d.sort_values(["_f", "setting"]).drop_duplicates("setting")["setting"].tolist()
        for var, vname in [("t15m", "기온"), ("prcp", "강수")]:
            header = ["설정", "주별 A", "주별 B", "주별 RPSS", "월별 A", "월별 B", "월별 RPSS"]
            body = []
            for s in order:
                cells = []
                for scale in ("week", "mon"):
                    r = d[(d["setting"] == s) & (d["product"] == f"{var}_{scale}")]
                    cells += [fmt(r[c].iloc[0]) if len(r) else "–" for c in ("A", "B", "rpssB")]
                if any(c != "–" for c in cells):
                    body.append([f"**{s}**" if s == "M1" else s] + cells)
            L += [f"{vname}", "", md_table(header, body), ""]

    L += ["## 4. 읽을 때 주의할 점", "",
          "- **실험 B의 값은 모델 사이에 바로 비교할 수 있다.** 세 모델 모두 내보낸 멤버의 경험분포로 채점했다.",
          "- **실험 A의 값은 같은 모델 안에서만 비교한다.** 유한 앙상블 보정(fair CRPS)을 적용한 대상이 모델마다 다르다.",
          "- **같은 이름이라도 설정이 다르다.** 멤버 정합, 계수 창, 공간 묶음의 기본값이 모델마다 달라 M2–M10의 값은 조금씩 다르다.",
          "- **Gemini의 실험 A 값은 계열 안에서 가장 좋은 설정의 값이다.** M9와 M10은 Stage 1a(12년) 표본이다. "
          "강수 주별 M1은 종합표에 k=2 값(−0.027)이 들어 있어 k=0 값(−0.042)으로 바꿔 넣었다.",
          "- **GPT는 실험 A에 M9가 없고, Claude는 M9를 구현하지 않았다.**",
          "- **실험 B의 M1 이외 비교는 사후 비교다.** 채택 판정은 각 모델이 실험 A만 보고 고정한 주 후보에만 적용했다.", "",
          "설정 이름의 접미사:", "",
          "- `_k1`, `_k2`: 학습 창 확장(당회와 직전 1·2회 발행분의 HCST)",
          "- `_infl`: 멤버 정합(산포 배율 조정)",
          "- `_dq`: 강수 역양자화",
          "- `w`(예: `M7w`), `_history`: 과거 52회 발행분의 회귀 계수 사용",
          "- `_sn`: 공간 묶음 옵션(`space=sn`)",
          "- `_area`: 영역 공통 회귀 계수",
          "- `_cemos`: 검열 EMOS", ""]
    (OUT / "model_results.md").write_text("\n".join(L), encoding="utf-8")
    print("rows", len(rows), "| rep", len(rep))
    print(rep.pivot_table(index="family", columns=["product", "model"], values="cB").reindex(FKEYS).round(3).to_string())


if __name__ == "__main__":
    main()
