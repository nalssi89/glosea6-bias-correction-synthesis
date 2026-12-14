"""r6: why the three implementations disagree on M2 (mean-variance adjustment) while M1 agrees.

1. M2 vs M1 under one scoring basis. Claude stores both CRPS with members as-is and fair CRPS; GPT and
   Gemini store only CRPS with members as-is (their precipitation M2 members are group means restored by
   ECC, so the fair estimator does not apply to them). Claude is therefore also scored on the as-is basis.
2. Mean error (ensemble mean - observation) of M1 and M2 for precipitation, and Gemini's stored
   area-mean spread/climatology ratio, to show what member matching does to the distribution.

Run from the project root:
    gemini/.venv/bin/python final_synthesis/src/rethink/r6_m2_impl.py
Writes final_synthesis/results/rethink/r6_m2_scores.csv and r6_m2_diag.csv.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path.cwd() / "final_synthesis/src"))
from synth import *  # noqa: E402,F403

ROOT = Path.cwd()
OUT = ROOT / "final_synthesis/results/rethink"
SETNAMES = ["claude_m1", "gpt_m1", "gemini_m1"]


def claude(v, s):
    d = pd.read_csv(ROOT / f"claude/results/scores/expB_s1b_{v}_{s}.csv.gz")
    return d[d.region == "all"]


def gpt(v, s):
    d = pd.read_parquet(ROOT / "gpt/results/scores/method_comparison.parquet")
    d = d[(d["var"] == v) & (d["scale"] == s)]
    return d.assign(init=d["init"].astype(int), method=d["method"].astype(str),
                    lead=("W" if s == "week" else "M") + d["lead"].astype(int).astype(str).str.zfill(2))


def gemini(v, s, m):
    g = pd.read_parquet(ROOT / f"gemini/results/scores/exp_b_by_method/{v}_{s}_{m}.parquet")
    return g.assign(init=g["init"].astype(int), lead=g["lead"].astype(str))


scores, diag = [], []
for v, s in PRODUCTS:
    p = Product(v, s, SETNAMES)
    piv = lambda d, col: d.pivot(index="init", columns="lead", values=col).reindex(index=p.inits, columns=p.leads).values
    T = {}
    c, g = claude(v, s), gpt(v, s)
    for m in ("M1", "M2", "M2_infl"):
        cm = c[c.method == m]
        if len(cm):
            T[("Claude", m, "as-is")] = piv(cm, "crps")
            T[("Claude", m, "fair")] = piv(cm, "crps_nb")
    for m in ("M1", "M2"):
        T[("GPT", m, "as-is")] = piv(g[g.method == m], "crps")
        T[("Gemini", m, "as-is")] = piv(gemini(v, s, m), "crps_all")
    for who in ("GPT", "Gemini"):     # same M1 on the as-is basis (agreement check)
        dmax = float(np.nanmax(np.abs(T[(who, "M1", "as-is")] - T[("Claude", "M1", "as-is")])))
        assert dmax < 1e-3, (v, s, who, dmax)
    for gname in (TOP[s], CORE[s]):
        L = GROUPS[s][gname]
        for who, m, basis in [("Claude", "M2", "fair"), ("Claude", "M2", "as-is"), ("Claude", "M2_infl", "fair"),
                              ("Claude", "M2_infl", "as-is"), ("GPT", "M2", "as-is"), ("Gemini", "M2", "as-is")]:
            if (who, m, basis) not in T:
                continue
            e, lo, hi, pv = test(p, rel(T[(who, m, basis)], T[(who, "M1", basis)], L))
            scores.append(dict(product=f"{v}_{s}", leads=gname, model=who, method=m, basis=basis,
                               rel_pct=round(e, 2), lo=round(lo, 2), hi=round(hi, 2), p=round(pv, 4)))
    core = GROUPS[s][CORE[s]]
    for m in ("M1", "M2"):
        gm = gemini(v, s, m)
        diag.append(dict(product=f"{v}_{s}", leads=CORE[s], method=m,
                         bias_claude=round(c[(c.method == m) & c.lead.isin(core)].err.mean(), 3),
                         bias_gpt=round(g[(g.method == m) & g.lead.isin(core)].bias.mean(), 3),
                         bias_gemini=round(gm[gm.lead.isin(core)].bias_all.mean(), 3),
                         spread_clim_gemini=round(gm[gm.lead.isin(core)].area_mean_spread_clim_ratio.median(), 3)))

S_ = pd.DataFrame(scores); D_ = pd.DataFrame(diag)
S_.to_csv(OUT / "r6_m2_scores.csv", index=False); D_.to_csv(OUT / "r6_m2_diag.csv", index=False)
print(S_.to_string(index=False)); print(); print(D_.to_string(index=False))
