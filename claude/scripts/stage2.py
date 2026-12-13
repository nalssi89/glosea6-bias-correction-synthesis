"""Stage 2 (§7): adoption check of the Stage 1b primary candidate against M1 in experiment B.

1. configs/selection_rule.yaml is written from the Stage 1b output (candidates, delta per region/metric/lead group,
   bootstrap settings) if it does not exist yet, and its SHA-256 is recorded. The rule uses experiment A only.
2. For every variable x product, with paired block bootstrap (2,000, two-sided 90 %) of the aggregated loss
   difference "candidate - M1" (§6 aggregation, B blocks: issue for weekly, target month for monthly):
     superiority        CRPS, all cells, primary lead group: upper bound < 0          else M1 for the product
     south / north      CRPS upper bound < delta(region)                              else M1 for the product
     second metric      RPS (all) upper bound < delta                                 else M1 for the product
     lead groups        weekly W01-02 and W07-08 (CRPS, all) upper bound < delta      else M1 for that group
3. Exploratory (Holm-corrected): backup vs M1, "match none" variant, regime strata (24y x 3, 24y x 7, 30y x 7).
Outputs: results/selection.yaml, reports/stage2.md.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import run_experiment as R  # noqa: E402

from ocp import paths  # noqa: E402
from ocp.io import cube as CB  # noqa: E402
from ocp.verify import tables as T  # noqa: E402
from ocp.verify.aggregate import Aggregator, block_ids  # noqa: E402

VAR_KO = {"t15m": "기온", "prcp": "강수"}
SCALE_KO = {"week": "주별", "mon": "월별"}
N_BOOT, LEVEL, SEED = 2000, 0.90, 0


def load(tag, var, scale):
    p = paths.RESULTS / "scores" / f"expB_{tag}_{var}_{scale}.csv.gz"
    return pd.read_csv(p, dtype={"init": str, "target_start": str, "target_end": str}) if p.exists() else None


def diff_ci(df, cand, base, scale, loss, n_boot=N_BOOT, seed=SEED):
    """Aggregated loss difference cand - base with a paired block-bootstrap interval and two-sided p."""
    x = df[df.method.isin([cand, base])]
    w = x.pivot_table(index=["init", "lead", "target_start", "target_end"], columns="method", values=loss)
    w = w.dropna().reset_index()
    if w.empty:
        return None
    agg = Aggregator(w, "B")
    vals = w[[cand, base]].to_numpy()
    blocks = block_ids(w, "B", scale)
    nb = blocks.max() + 1
    F = agg.total(vals)
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for b in range(n_boot):
        mult = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
        f = agg.total(vals, mult[blocks])
        d[b] = f[0] - f[1]
    a = (1 - LEVEL) / 2
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return {"diff": float(F[0] - F[1]), "lo": float(np.quantile(d, a)), "hi": float(np.quantile(d, 1 - a)),
            "base_loss": float(F[1]), "p": p, "n_blocks": int(nb)}


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def write_rule(cand):
    p = paths.CONFIGS / "selection_rule.yaml"
    if not p.exists():
        rule = {"comment": "Fixed from experiment A (Stage 1b) before the Stage 2 judgement (§7). Do not edit.",
                "primary_metric": "CRPSS, 403 cells, §6 aggregation", "secondary_metric": "RPSS, same aggregation",
                "bootstrap": {"n": N_BOOT, "level": LEVEL, "seed": SEED, "difference": "candidate loss - M1 loss",
                              "blocks": {"week": "issue", "mon": "target month"}},
                "delta_rule": "5 % of the M1 mean loss of experiment A, per metric, region and lead group",
                "simplicity_order": T.SIMPLICITY, "candidates": cand["candidates"], "delta": cand["delta"]}
        p.write_text(yaml.safe_dump(rule, sort_keys=False, allow_unicode=True))
    return yaml.safe_load(p.read_text()), hashlib.sha256(p.read_bytes()).hexdigest()


def fmt(r, scale_delta=None):
    if r is None:
        return "–"
    s = f"{r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"
    return s + (f" (δ {scale_delta:.4f})" if scale_delta is not None else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b-tag", default="s1b")
    args = ap.parse_args()
    cand = yaml.safe_load((paths.RESULTS / "selection_candidates.yaml").read_text())
    rule, sha = write_rule(cand)
    inits = CB.list_inits(paths.MODEL_CUBES)
    lines = ["# Stage 2: 주 후보 채택 판정 (실험 B, 2022–2026 실예측 230회)", "",
             f"자동 생성: `scripts/stage2.py`. 선정 규칙 `configs/selection_rule.yaml` SHA-256 `{sha[:16]}…` "
             "(실험 A 결과만으로 고정). 쌍대 블록 부트스트랩 2,000회, 양측 90%, 차이 = 후보 손실 − M1 손실(음수가 후보 우세).", ""]
    selection, explore = {}, []
    for var in paths.VARS:
        for scale in paths.SCALES:
            key = f"{var}_{scale}"
            c = rule["candidates"].get(key)
            b = load(args.b_tag, var, scale)
            if c is None or b is None:
                continue
            prim, g = c["primary"], T.PRIMARY[scale]
            dl = rule["delta"][key]
            lines += [f"## {VAR_KO[var]} {SCALE_KO[scale]}", "", f"주 후보 **{prim}** (`{c['primary_spec']}`), "
                      f"예비 후보 {c['backup']} (`{c['backup_spec']}`)", ""]
            sel = {"method": "M1", "spec": "M1", "lead_groups_m1": [], "candidate": prim}
            if prim == "M1" or prim not in set(b.method):
                lines += ["주 후보가 M1이므로 판정하지 않는다(§7). M1을 쓴다." if prim == "M1"
                          else f"B 결과에 {prim}이 없다. M1을 쓴다.", ""]
                selection[key] = sel
                continue
            sub = lambda region, leads: b[(b.region == region) & b.lead.isin(leads)]
            lg = T.GROUPS[scale][g]
            checks = []
            r = diff_ci(sub("all", lg), prim, "M1", scale, "crps")
            checks.append(("우월 (CRPS, 전체, " + g + ")", r, None, r["hi"] < 0))
            for region, ko in (("south", "남한"), ("north", "북한")):
                d = dl[f"{region}|crps|{g}"]["delta"]
                r = diff_ci(sub(region, lg), prim, "M1", scale, "crps")
                checks.append((f"{ko} 비열등 (CRPS, {g})", r, d, r["hi"] < d))
            d = dl[f"all|rps|{g}"]["delta"]
            r = diff_ci(sub("all", lg), prim, "M1", scale, "rps")
            checks.append((f"2차 지표 비열등 (RPS, 전체, {g})", r, d, r["hi"] < d))
            ok = all(x[3] for x in checks)
            lead_m1 = []
            if scale == "week":
                for gg in ("W01-02", "W07-08"):
                    d = dl[f"all|crps|{gg}"]["delta"]
                    r = diff_ci(sub("all", T.GROUPS[scale][gg]), prim, "M1", scale, "crps")
                    passed = r["hi"] < d
                    checks.append((f"리드 묶음 비열등 (CRPS, {gg})", r, d, passed))
                    if not passed:
                        lead_m1.append(gg)
            lines += ["| 조건 | 차이 [90%] | 통과 |", "|---|---|---|"]
            lines += [f"| {n} | {fmt(r, d)} | {'통과' if p else '**불통과**'} |" for n, r, d, p in checks]
            if ok:
                sel.update(method=prim, spec=c["primary_spec"], lead_groups_m1=lead_m1)
                verdict = f"**채택: {prim}**" + (f" (단, {', '.join(lead_m1)}은 M1)" if lead_m1 else "")
            else:
                verdict = "**불채택: M1 유지**"
            lines += ["", f"판정: {verdict}", ""]
            # regime strata (exploratory, reported)
            reg = R.regimes(var, scale, inits)
            b2 = b.copy()
            b2["regime"] = [f"{'30' if i >= R.AT_START else '24'}y×{reg[i]}" for i in b2.init]
            lines += ["체제별 층화(탐색): CRPS 차이 [90%], 전체, " + g, "", "| 체제 | 발행 수 | 차이 |", "|---|---|---|"]
            for rg, x in b2.groupby("regime"):
                r = diff_ci(x[(x.region == "all") & x.lead.isin(lg)], prim, "M1", scale, "crps", n_boot=500)
                lines.append(f"| {rg} | {x.init.nunique()} | {fmt(r)} |")
            lines.append("")
            # exploratory comparisons
            for other, label in ((c["backup"], "예비 후보"), (prim.replace("_infl", "") if "_infl" in prim else None,
                                                          "정합 없음 변형")):
                if other and other in set(b.method) and other != "M1":
                    r = diff_ci(sub("all", lg), other, "M1", scale, "crps")
                    explore.append((key, f"{label} {other} − M1", r))
            selection[key] = sel
    if explore:
        adj = holm(np.array([r["p"] for _, _, r in explore]))
        lines += ["## 탐색 비교 (Holm 보정)", "", "| 상품 | 비교 | CRPS 차이 [90%] | p | Holm p |", "|---|---|---|---|---|"]
        for (k, n, r), pa in zip(explore, adj):
            lines.append(f"| {k} | {n} | {fmt(r)} | {r['p']:.3f} | {pa:.3f} |")
        lines.append("")
    (paths.RESULTS / "selection.yaml").write_text(yaml.safe_dump(selection, sort_keys=False, allow_unicode=True))
    (paths.REPORTS / "stage2.md").write_text("\n".join(lines) + "\n")
    print("->", paths.REPORTS / "stage2.md", selection)


if __name__ == "__main__":
    main()
