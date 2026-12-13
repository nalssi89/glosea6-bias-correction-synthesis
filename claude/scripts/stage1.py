"""Stage 1 of the method selection (§7).

--stage 1a: experiment A on the 14 quick-look issues + A-T. Narrows every method to at most 2 combinations;
            the trend option is kept only when A and A-T agree that it helps (otherwise none).
            Writes reports/stage1a.md and configs/specs/stage1b.yaml.
--stage 1b: experiment A on the 157 main issues. Picks one primary candidate and one backup per
            variable x product: best primary score; among combinations whose paired interval against the best
            contains 0, the simplest method wins (M1, M2, M4, M3, M5, M6, M7, M8, M10, M9; fewer options first).
            Writes reports/stage1b.md and the candidate block of configs/selection_rule.yaml.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ocp import paths
from ocp.methods.spec import Spec
from ocp.verify import tables as T
from ocp.verify.aggregate import Aggregator

VAR_KO = {"t15m": "기온", "prcp": "강수"}
SCALE_KO = {"week": "주별", "mon": "월별"}
N_BOOT = 2000


def load(exp, tag, var, scale):
    p = paths.RESULTS / "scores" / f"exp{exp}_{tag}_{var}_{scale}.csv.gz"
    if not p.exists():
        return None
    return pd.read_csv(p, dtype={"init": str, "target_start": str, "target_end": str})


def spec_texts(path: Path, var: str, scale: str) -> dict:
    m = yaml.safe_load(path.read_text())
    return dict(m.get("common") or {}, **(m.get(var) or {}), **(m.get(f"{var}_{scale}") or {}))


def complexity(label: str, texts: dict) -> tuple:
    s = Spec.parse(label, texts[label])
    code_rank = T.SIMPLICITY.index(s.code) if s.code in T.SIMPLICITY else 99
    n_opt = len(s.text().split()) - 1
    return code_rank, n_opt, label


def fmt(v, d=3):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:+.{d}f}" if d else str(v)


def stage1a(args):
    texts_path = paths.CONFIGS / "specs" / "stage1a.yaml"
    lines = ["# Stage 1a: 빠른 탐색 (실험 A 14회 + A-T 12회)", "",
             "자동 생성: `scripts/stage1.py --stage 1a`. 403격자, 공식 집계식(§6). A는 2024년 4주 간격 14회 × 시험연도 24개, "
             "A-T는 30년 체제 12회 × 시험연도 2017–2021(학습 1993–2016, 평년도 1993–2016).", "",
             "- 기온의 추세 옵션은 A와 A-T가 모두 나아졌다고 할 때만 남긴다. 엇갈리면 무처리(§7).",
             "- 기법마다 A 1차 지표(주별 W03–06, 월별 M01–03 CRPSS)로 최대 2개 조합을 남긴다. M0와 M1은 항상 남긴다.", ""]
    out_specs = {}
    for var in paths.VARS:
        for scale in paths.SCALES:
            a, at = load("A", "stage1a", var, scale), load("AT", "stage1a", var, scale)
            if a is None:
                continue
            texts = spec_texts(texts_path, var, scale)
            g = T.PRIMARY[scale]
            a_all = a[a.region == "all"]
            tab = T.skill_table(a_all, "A", scale)
            rps = T.skill_table(a_all, "A", scale, "rps", "ref_rps")
            at_tab = T.skill_table(at[at.region == "all"], "AT", scale) if at is not None else None
            lines += [f"## {VAR_KO[var]} {SCALE_KO[scale]}", ""]
            groups = list(T.GROUPS[scale])
            head = ("| 조합 | 설정 | " + " | ".join(f"A CRPSS {x}" for x in groups) + f" | A RPSS {g} | A-T CRPSS {g} | "
                    f"A-T 평균오차 {g} | A-T: M1보다 나은 해 |")
            lines += [head, "|" + "---|" * (len(groups) + 6)]
            at_err, at_years = {}, {}
            if at is not None:
                x = at[(at.region == "all") & at.lead.isin(T.GROUPS[scale][g])]
                at_err = x.groupby("method")["err"].mean().to_dict()
                yr = T.by_year(at[at.region == "all"], scale, g)
                if "M1" in yr.index:
                    at_years = {m: int((yr.loc[m] > yr.loc["M1"]).sum()) for m in yr.index}
                ref_tr = T.skill(x[x.method == "M1"], "AT", "ref_trend", "ref_crps")
            order = tab[g].sort_values(ascending=False).index
            for m in order:
                lines.append(f"| {m} | `{texts.get(m, '')}` | " + " | ".join(f"{tab.loc[m, x]:.3f}" for x in groups)
                             + f" | {rps.loc[m, g]:.3f} | "
                             + (f"{at_tab.loc[m, g]:.3f}" if at_tab is not None and m in at_tab.index else "–")
                             + f" | {fmt(at_err.get(m), 2)} | {at_years.get(m, '–')}/5 |")
            if at is not None:
                lines += ["", f"A-T 추세 기후값(1993–2016 관측 추세를 시험연도로 연장)의 CRPSS {g}: **{ref_tr:.3f}** (1993–2016 기후분포 대비)"]
            # trend decisions (temperature)
            keep = dict(texts)
            notes = []
            for m in list(texts):
                s = Spec.parse(m, texts[m])
                if s.trend != "lin":
                    continue
                base = [b for b in texts if Spec.parse(b, texts[b]).text() == s.text().replace(" trend=lin", "")]
                if not base:
                    continue
                b = base[0]
                a_better = tab.loc[m, g] > tab.loc[b, g]
                t_better = at_tab is not None and at_tab.loc[m, g] > at_tab.loc[b, g]
                if a_better and t_better:
                    keep.pop(b, None)
                    notes.append(f"`{m}`: A·A-T 모두 추세 복원이 나음 → 추세 복원 유지, `{b}` 제외")
                else:
                    keep.pop(m, None)
                    notes.append(f"`{m}`: A {'나음' if a_better else '나쁨'}, A-T {'나음' if t_better else '나쁨'} → 무처리(`{b}`)")
            # at most 2 combinations per method (symmetric windows are reference only)
            chosen = {}
            for m in order:
                if m not in keep or Spec.parse(m, texts[m]).sym:
                    continue
                code = Spec.parse(m, texts[m]).code
                if code in ("M0", "M1") and m in ("M0", "M1"):
                    chosen[m] = texts[m]
                    continue
                if sum(1 for c in chosen if Spec.parse(c, chosen[c]).code == code) < 2:
                    chosen[m] = texts[m]
            chosen.setdefault("M0", texts["M0"])
            chosen.setdefault("M1", texts["M1"])
            out_specs[f"{var}_{scale}"] = chosen
            lines += ["", "**추세 판정**", ""] + [f"- {n}" for n in notes] if notes else [""]
            lines += ["", f"**Stage 1b로 넘기는 조합** ({len(chosen)}개): " + ", ".join(f"`{c}`" for c in chosen), ""]
    (paths.REPORTS / "stage1a.md").write_text("\n".join(lines) + "\n")
    out = paths.CONFIGS / "specs" / "stage1b.yaml"
    out.write_text("# Generated by scripts/stage1.py --stage 1a from the Stage 1a results (§7). Do not edit by hand.\n"
                   + yaml.safe_dump(out_specs, sort_keys=False, allow_unicode=True))
    print("->", paths.REPORTS / "stage1a.md", out)


def stage1b(args):
    texts_all = yaml.safe_load((paths.CONFIGS / "specs" / "stage1b.yaml").read_text())
    lines = ["# Stage 1b: 주 평가 (실험 A, 2023–2025 발행 157회)", "",
             "자동 생성: `scripts/stage1.py --stage 1b`. 403격자, 공식 집계식(§6), 블록 부트스트랩 2,000회(시험연도 블록), 양측 90%.", "",
             "선정 규칙(§7): 1차 지표가 가장 좋은 조합을 고른다. 최고 조합과의 쌍대 구간이 0을 포함하는 조합 사이에서는 더 단순한 기법을 고른다"
             "(M1, M2, M4, M3, M5, M6, M7, M8, M10; 같은 기법이면 옵션이 적은 쪽).", ""]
    rule = {"candidates": {}, "delta": {}}
    for var in paths.VARS:
        for scale in paths.SCALES:
            a = load("A", "main", var, scale)
            key = f"{var}_{scale}"
            if a is None or key not in texts_all:
                continue
            texts = texts_all[key]
            g = T.PRIMARY[scale]
            leads = T.GROUPS[scale][g]
            a_all = a[a.region == "all"]
            tab = T.skill_table(a_all, "A", scale)
            rps = T.skill_table(a_all, "A", scale, "rps", "ref_rps")
            best = tab[g].idxmax()
            rows = []
            for m in tab.index:
                r = T.compare(a_all, "A", scale, m, best, leads, n_boot=N_BOOT) if m != best else None
                r1 = T.compare(a_all, "A", scale, m, "M1", leads, n_boot=N_BOOT) if m != "M1" else None
                rows.append((m, r, r1))
            tied = [m for m, r, _ in rows if m == best or (r["skill_diff_lo"] <= 0 <= r["skill_diff_hi"])]
            tied = [m for m in tied if m != "M0"]
            main = sorted(tied, key=lambda m: complexity(m, texts))[0]
            rest = [m for m in tab[g].sort_values(ascending=False).index if m not in (main, "M0")]
            backup = rest[0] if rest else None
            lines += [f"## {VAR_KO[var]} {SCALE_KO[scale]}", "",
                      f"주 후보: **{main}** (`{texts[main]}`) · 예비 후보: **{backup}** (`{texts.get(backup, '')}`) · 1차 지표 최고: {best}", "",
                      "| 조합 | " + " | ".join(f"CRPSS {x}" for x in T.GROUPS[scale]) + f" | RPSS {g} | 최고 대비 ΔCRPSS [90%] | M1 대비 ΔCRPSS [90%] | M1 대비 손실비 [90%] |",
                      "|" + "---|" * (len(T.GROUPS[scale]) + 5)]
            for m, r, r1 in sorted(rows, key=lambda x: -tab.loc[x[0], g]):
                cb = "–" if r is None else f"{r['skill_diff']:+.3f} [{r['skill_diff_lo']:+.3f}, {r['skill_diff_hi']:+.3f}]"
                c1 = "–" if r1 is None else f"{r1['skill_diff']:+.3f} [{r1['skill_diff_lo']:+.3f}, {r1['skill_diff_hi']:+.3f}]"
                l1 = "–" if r1 is None else f"{100 * r1['rel_loss_diff']:+.1f}% [{100 * r1['rel_loss_diff_lo']:+.1f}, {100 * r1['rel_loss_diff_hi']:+.1f}]"
                lines.append(f"| {m} | " + " | ".join(f"{tab.loc[m, x]:.3f}" for x in T.GROUPS[scale])
                             + f" | {rps.loc[m, g]:.3f} | {cb} | {c1} | {l1} |")
            # delta: 5 % of the M1 mean loss per metric, region and lead group (§7); paired SE recorded
            dl = {}
            for region in ("all", "south", "north"):
                for metric, ref in (("crps", "ref_crps"), ("rps", "ref_rps")):
                    for gg, ll in T.GROUPS[scale].items():
                        x = a[(a.region == region) & a.lead.isin(ll)]
                        m1 = x[x.method == "M1"]
                        loss = float(Aggregator(m1, "A").total(m1[[metric]].to_numpy())[0])
                        dl[f"{region}|{metric}|{gg}"] = {"m1_loss": loss, "delta": 0.05 * loss}
            se = None
            if main != "M1":
                r1 = [x for x in rows if x[0] == main][0][2]
                se = (r1["rel_loss_diff_hi"] - r1["rel_loss_diff_lo"]) / (2 * 1.645)
            rule["candidates"][key] = {"primary": main, "primary_spec": texts[main], "backup": backup,
                                       "backup_spec": texts.get(backup), "stage1b_best": best,
                                       "paired_se_rel_vs_m1": None if se is None else float(se)}
            rule["delta"][key] = dl
            lines += ["", f"δ = M1 평균손실의 5% (영역·지표·리드 묶음별, `selection_rule.yaml`). 주 후보 − M1 손실비의 표준오차(부트스트랩 구간 폭/3.29): "
                      + (f"{100 * se:.1f}%" if se is not None else "해당 없음(주 후보가 M1)"), ""]
    (paths.REPORTS / "stage1b.md").write_text("\n".join(lines) + "\n")
    (paths.RESULTS / "selection_candidates.yaml").write_text(yaml.safe_dump(rule, sort_keys=False, allow_unicode=True))
    print("->", paths.REPORTS / "stage1b.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["1a", "1b"], required=True)
    args = ap.parse_args()
    stage1a(args) if args.stage == "1a" else stage1b(args)
