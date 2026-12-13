"""Check the impact of switching from Gemini CLI to its Experiment C path.
Run at checkout root with gemini/.venv/bin/python. Results go to the audit evidence directory.
Use Gemini's prepared 403-cell G1 inputs and existing split policy. No writes
to the underlying project. Rescore both modes as in the synthesis.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml
from ocp.pipeline.datastore import OCPDataStore
from ocp.pipeline import runner

sys.path.insert(0, str(Path("final_synthesis/src").resolve()))
import synth

target = Path(__file__).resolve().parents[1] / "evidence"
ds = OCPDataStore()
cfg = yaml.safe_load(Path("final_synthesis/config/models/gemini_op.yaml").read_text())
spec = runner.MethodSpec(**cfg["targets"]["prcp_week"]["spec"])
weights = ds.geom.area_weights_all
score_original = runner._score_prediction_exp_b


def summarize(x, y):
    m = len(x)
    # E|X-y| and E|X-X'|, with distinct draws for the second term.
    a = np.abs(x - y).mean(axis=0) @ weights
    b = (2 * np.arange(1, m + 1) - m - 1) @ np.sort(x, axis=0) @ weights * 2 / (m * (m - 1))
    return a, b


def observe(pred, obs, clim, *args, **kw):
    # Keep the runner interface and all return values unchanged.
    out = score_original(pred, obs, clim, *args, **kw)
    y = np.asarray(obs, dtype=float)
    x = np.asarray(pred.members, dtype=float)
    c = np.asarray(clim.samples, dtype=float)
    a, b = summarize(x, y)
    a0, b0 = summarize(c, y)
    e0 = np.abs(x[:, None, :] - c[None, :, :]).mean((0, 1)) @ weights
    stats.append((a, b, a0, b0, e0, a - b / 2))
    return out


frames = []
runner._score_prediction_exp_b = observe
try:
    for mode in [None, "cumulative_equal"]:
        for inits, maxyr in [(ds.all_inits[:218], 2016), (ds.all_inits[218:], 2022)]:
            stats = []
            r = runner.evaluate_exp_b(
                ds, "prcp", "week", [spec], inits=inits, max_hcst_year=maxyr,
                exp_c_mode=mode, delay_days=7
            )["scores"][spec.name]
            assert len(stats) == len(r) == 8 * len(inits)
            cols = ["init", "lead", "valid_start", "valid_end", "n_members", "crps_all"]
            f = r[cols].reset_index(drop=True).copy()
            assert list(zip(f.init, f.lead)) == [(i, l) for i in inits for l in synth.LEADS["week"]]
            f[["a", "b", "a0", "b0", "e0", "fair"]] = pd.DataFrame(stats)
            f["mode"] = mode or "fixed"
            frames.append(f)
            print(inits[0], inits[-1], mode, len(r), flush=True)
finally:
    runner._score_prediction_exp_b = score_original
d = pd.concat(frames, ignore_index=True)
d["init"] = d["init"].astype(int)
p = synth.Product("prcp", "week", ["gemini_op"])
piv = lambda f, col: f.pivot(index="init", columns="lead", values=col).reindex(index=p.inits, columns=p.leads).values
scores = {}
for mode, f in d.groupby("mode"):
    a, b, a0, b0, e0 = [piv(f, col) for col in ["a", "b", "a0", "b0", "e0"]]
    assert np.array_equal(piv(f, "valid_end").astype(int), p.end)
    assert np.allclose(a0, p.ref["all"]["a0"], rtol=1e-5)
    assert np.allclose(b0, p.ref["all"]["b0"], rtol=1e-5)
    q = np.arange(21) / 20
    costs = np.stack([(1-u)*a+u*a0-0.5*((1-u)**2*b+2*u*(1-u)*e0+u*u*b0) for u in q], -1)
    end = pd.to_datetime(p.end.astype(str).ravel(), format="%Y%m%d").values.reshape(p.end.shape)
    wt = np.full(p.end.shape, 10)
    for i in range(p.n):
        for j in range(len(p.leads)):
            available = end[:, j] + np.timedelta64(7, "D") <= p.date[i].to_datetime64()
            if available.sum() >= 26:
                wt[i, j] = costs[available, j].mean(0).argmin()
    scores[mode] = a - b / 2
    scores[mode + "_mix"] = np.take_along_axis(costs, wt[:, :, None], 2)[:, :, 0]
    d.loc[d["mode"] == mode, "w"] = q[wt].ravel()
    d.loc[d["mode"] == mode, "mixed"] = scores[mode + "_mix"].ravel()
    print(mode, "last weights", q[wt][-1])
d.to_csv(target / "cumulative_cases.csv", index=False)
stored = p.sets["gemini_op"]["all"]["crps"]
print("maximum difference between fixed runner and stored Gemini CLI", np.abs(scores["fixed"]-stored).max())
print("cumulative vs fixed, count above 0.0001 mm", (np.abs(scores["fixed"]-scores["cumulative_equal"])>0.0001).sum())
out = []
for x, y in [("cumulative_equal", "fixed"), ("fixed_mix", "fixed"), ("cumulative_equal_mix", "cumulative_equal"), ("cumulative_equal_mix","fixed_mix")]:
    for group, leads in synth.GROUPS["week"].items():
        est, lo, hi, pv = synth.test(p, synth.rel(scores[x], scores[y], leads))
        means = [p.agg.mean(scores[n], p.li(leads)) for n in [x, y]]
        out.append([x, y, group, *means, est, lo, hi, pv])
z = pd.DataFrame(out, columns=["candidate", "baseline", "leads", "crps_candidate", "crps_baseline", "rel_pct", "lo", "hi", "p"])
m = pd.read_csv("final_synthesis/results/decisions.csv").dropna(subset=["p_holm"]).copy()
for name, alt, base in [("cumulative_prcp_week", "cumulative_equal", "fixed"), ("clim_mix", "cumulative_equal_mix", "cumulative_equal")]:
    ix = (m.decision == name) & (m["product"] == "prcp_week")
    iz = (z.candidate == alt) & (z.baseline == base) & (z.leads == "W03-W06")
    m.loc[ix, "p"] = z.loc[iz, "p"].item()
m["p_holm"] = synth.holm(m.p)
for name, alt, base in [("cumulative_prcp_week", "cumulative_equal", "fixed"), ("clim_mix", "cumulative_equal_mix", "cumulative_equal")]:
    ix = (m.decision == name) & (m["product"] == "prcp_week")
    iz = (z.candidate == alt) & (z.baseline == base) & (z.leads == "W03-W06")
    z.loc[iz, "p_holm"] = m.loc[ix, "p_holm"].item()
print(z.to_string(index=False))
z.to_csv(target / "cumulative_review.csv", index=False)
