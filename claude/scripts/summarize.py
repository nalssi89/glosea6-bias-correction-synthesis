"""Official skill scores (§6) and paired block-bootstrap comparisons with M1 (§7) -> reports/experiment_<exp>.md"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ocp import paths
from ocp.verify.aggregate import Aggregator, paired_bootstrap

GROUPS = {"week": {"W01-02": ["W01", "W02"], "W03-06": ["W03", "W04", "W05", "W06"], "W07-08": ["W07", "W08"]},
          "mon": {"M01-03": ["M01", "M02", "M03"]}}
PRIMARY = {"week": "W03-06", "mon": "M01-03"}
VAR_KO = {"t15m": "기온", "prcp": "강수"}


def skill_table(df, exp, loss, ref):
    out = {}
    for m, d in df.groupby("method"):
        out[m] = {}
        for g, leads in GROUPS[d.scale.iloc[0]].items():
            x = d[d.lead.isin(leads)]
            f, r = Aggregator(x, exp).total(x[[loss, ref]].to_numpy())
            out[m][g] = 1 - f / r
    return pd.DataFrame(out).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["A", "B"], required=True)
    ap.add_argument("--cases", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    cases = args.cases or ("all" if args.exp == "B" else "main")
    lines = [f"# 실험 {args.exp} 결과 ({cases})", "",
             "자동 생성: `scripts/summarize.py`. 403격자, 공식 집계식(§6). 기술점수는 기후분포(ERA5 1991–2020 평년 표본) 대비다.", ""]
    if args.exp == "A":
        lines += ["- 멤버형(M0–M5): fair CRPS·fair RPS, 기준 예보도 fair. 분포형(M7, M7w): 연속 CRPS. HCST 7멤버, 1993–2016 1년 제외 교차검증.", ""]
    else:
        lines += ["- 내보낸 멤버의 경험분포로 채점(CRPS·RPS). `CRPSS(배치 보정)` 열은 멤버형 fair CRPS, 분포형 연속 CRPS다(§6).",
                  "- 적합은 HCST 1993–2016(공통 24년), 평년은 1991–2020.", ""]
    boot_rows = []
    for var in paths.VARS:
        for scale in paths.SCALES:
            p = paths.RESULTS / "scores" / f"exp{args.exp}_{cases}_{var}_{scale}.csv.gz"
            if not p.exists():
                continue
            df = pd.read_csv(p, dtype={"init": str, "target_start": str, "target_end": str})
            d = df[df.region == "all"]
            lines.append(f"## {VAR_KO[var]} {'주별' if scale == 'week' else '월별'} (발행 {d.init.nunique()}회)")
            lines.append("")
            tabs = {"CRPSS": skill_table(d, args.exp, "crps", "ref_crps"), "RPSS": skill_table(d, args.exp, "rps", "ref_rps")}
            if args.exp == "B":
                tabs["CRPSS(배치 보정)"] = skill_table(d, args.exp, "crps_nb", "ref_crps")
            groups = list(GROUPS[scale])
            head = "| 기법 | " + " | ".join(f"{k} {g}" for k in tabs for g in groups) + " |"
            lines += [head, "|" + "---|" * (1 + len(tabs) * len(groups))]
            for m in tabs["CRPSS"].index:
                vals = [tabs[k].loc[m, g] for k in tabs for g in groups]
                lines.append(f"| {m} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
            lines.append("")
            # paired bootstrap vs M1 on the primary lead group, by region
            g = PRIMARY[scale]
            for region in ("all", "south", "north"):
                x = df[(df.region == region) & df.lead.isin(GROUPS[scale][g])]
                w = x.pivot_table(index=[c for c in x.columns if c not in ("method", "crps", "crps_nb", "rps", "n_members", "n_fallback", "ref_crps", "ref_crps_emp", "ref_rps", "n_train")],
                                  columns="method", values="crps").reset_index()
                ref = x[x.method == "M1"].set_index(["init", "lead"] + (["test_year"] if args.exp == "A" else []))["ref_crps"]
                w = w.join(ref, on=["init", "lead"] + (["test_year"] if args.exp == "A" else []))
                for m in sorted(x.method.unique()):
                    if m == "M1":
                        continue
                    r = paired_bootstrap(w, m, "M1", "ref_crps", args.exp, scale, n_boot=args.boot)
                    boot_rows.append({"var": var, "scale": scale, "group": g, "region": region, "method": m, **r})
    b = pd.DataFrame(boot_rows)
    if len(b):
        lines += ["## 주 리드 묶음에서 M1 대비 쌍대 비교 (CRPS, 블록 부트스트랩 2,000회, 90% 구간)", "",
                  "`ΔCRPSS` = 후보 CRPSS − M1 CRPSS (양수면 후보가 좋음). `손실비` = (후보 − M1)/M1 평균손실 (음수면 후보가 좋음, δ 판정 기준).", "",
                  "| 변수 | 상품 | 리드 | 영역 | 기법 | 후보 CRPSS | M1 CRPSS | ΔCRPSS [90%] | 손실비 [90%] |", "|---|---|---|---|---|---|---|---|---|"]
        for _, r in b.iterrows():
            lines.append(f"| {VAR_KO[r['var']]} | {r.scale} | {r.group} | {r.region} | {r.method} | {r.skill_cand:.3f} | {r.skill_base:.3f} | "
                         f"{r.skill_diff:+.3f} [{r.skill_diff_lo:+.3f}, {r.skill_diff_hi:+.3f}] | "
                         f"{100 * r.rel_loss_diff:+.1f}% [{100 * r.rel_loss_diff_lo:+.1f}, {100 * r.rel_loss_diff_hi:+.1f}] |")
        b.to_csv(paths.RESULTS / "scores" / f"exp{args.exp}_{cases}_bootstrap_vs_M1.csv", index=False, float_format="%.5g")
    out = paths.REPORTS / f"experiment_{args.exp}_{cases}.md"
    out.write_text("\n".join(lines) + "\n")
    print("->", out)


if __name__ == "__main__":
    main()
