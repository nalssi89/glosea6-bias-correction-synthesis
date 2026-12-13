"""Full verification of selected combinations on the 2022–2026 forecasts (experiment B setting, §6).

For every issue, lead and cell: ensemble mean and variance, observation, normal mean, randomised PIT,
member-count tercile probabilities and normal-sample frequencies, CRPS of the delivered members and of the
normal sample. Saved as float32 arrays in results/verify/<var>_<scale>.npz, then summarised by
scripts/dashboard.py (deterministic: bias, MAE, RMSE, ACC, MSSS; probabilistic: CRPSS, RPSS, BSS, ROC AUC,
reliability, PIT, spread–error ratio; precipitation: sqrt-MAE, P90 pinball loss, dry-frequency bias; per-cell maps).

  uv run python scripts/verify_full.py --specs configs/specs/final.yaml
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import run_experiment as R  # noqa: E402

from ocp import dates as D, paths  # noqa: E402
from ocp.clim import climatology as CL  # noqa: E402
from ocp.io import cube as CB  # noqa: E402
from ocp.io.obs import ObsGrid  # noqa: E402
from ocp.methods.spec import load_specs  # noqa: E402
from ocp.pipeline import experiment as EX  # noqa: E402
from ocp.verify import metrics as MX  # noqa: E402
from ocp.verify import scores as S  # noqa: E402

KEEP = ("f", "s2", "m", "y", "c", "pit", "pbn", "pan", "cbn", "can", "ocat", "q90", "fdry", "crps", "rps")


def _job(task):
    var, scale, init = task
    specs = R.G["specs"][(var, scale)]
    cases = R._cases_for("B", var, scale, init, specs, R.G["inits"], R.G["reg"])
    ctx = R._ctx("B", init, cases[(0, 0, 0)][0], specs)
    obs = R.G["obs"]
    case0 = cases[(0, 0, 0)][0]
    y = obs.period(var, D.days(case0.fcst_valid[:, 0]), D.days(case0.fcst_valid[:, 1]))
    samples, _, lo, hi = EX.normal_block(obs, case0, case0.fcst_valid)
    rng = np.random.default_rng(int(init))
    out = {"_ref_crps": np.stack([S.crps_ensemble(s, y[l]) for l, s in enumerate(samples)]),
           "_ref_rps": np.stack([S.rps_probs(CL.category_probs(s, lo[l], hi[l]), CL.category(y[l], lo[l], hi[l]))
                                 for l, s in enumerate(samples)])}
    for spec in specs:
        case, st = cases[spec.case_key]
        m = spec.build(var)
        pooled, _ = ctx.pooled.get(spec.label, {}).get(init, (None, 0))
        p = EX.fit_spec(spec, m, st.train(hcst=EX._inflated(st, spec, ctx)), R.G["dom"], pooled)
        mem, _ = EX.predict_fcst(spec, m, p, case, case.fcst_target(ctx.seed), ctx.seed)
        d = MX.case_stats(mem, y, samples, lo, hi, rng)
        d["crps"] = S.crps_ensemble(mem, y)
        d["rps"] = S.rps_probs(CL.category_probs(mem, lo, hi), CL.category(y, lo, hi))
        for k in KEEP:
            out[f"{spec.label}|{k}"] = d[k]
        for k, v in spatial(mem, y, d["c"], R.G["dom"], R.G["pairs"], rng).items():
            out[f"{spec.label}|{k}"] = v
    y_pairs = np.abs(y[:, R.G["pairs"][:, 0]] - y[:, R.G["pairs"][:, 1]])
    out["_nd_obs"] = y_pairs.mean(-1)
    return init, case0.fcst_valid, out


def neighbour_pairs(dom) -> np.ndarray:
    """Index pairs of 0.25° neighbours (east-west and north-south) among the land cells."""
    key = {(round(a * 4), round(b * 4)): i for i, (a, b) in enumerate(zip(dom.cell_lat, dom.cell_lon))}
    pairs = [(i, key[(la + dy, lo + dx)]) for (la, lo), i in key.items() for dy, dx in ((0, 1), (1, 0))
             if (la + dy, lo + dx) in key]
    return np.array(pairs)


def spatial(mem, y, c, dom, pairs, rng) -> dict:
    """Spatial-consistency measures (§5.4) of the delivered members and of a control whose member order is
    shuffled independently in every cell (same cell-wise scores, spatial structure destroyed)."""
    M, L, C = mem.shape
    perm = rng.permuted(np.broadcast_to(np.arange(M)[:, None], (M, C)), axis=0)
    shuf = np.take_along_axis(mem, np.broadcast_to(perm[:, None, :], mem.shape), axis=0)
    w = dom.weights
    out = {}
    for tag, x in (("", mem), ("_shuf", shuf)):
        for r, msk in dom.regions().items():
            ww = w[msk] / w[msk].sum()
            am = x[..., msk] @ ww                       # (M, L) area-mean member series
            ya = y[:, msk] @ ww
            out[f"am_crps_{r}{tag}"] = S.crps_ensemble(am, ya)
            out[f"am_s2_{r}{tag}"] = am.var(0, ddof=1)
            out[f"am_e2_{r}{tag}"] = (am.mean(0) - ya) ** 2
        out[f"nd{tag}"] = np.abs(x[..., pairs[:, 0]] - x[..., pairs[:, 1]]).mean((0, -1))
        a = x - c[None]
        ya = (y - c)
        a = a - (a * w).sum(-1, keepdims=True) / w.sum()
        ya = ya - (ya * w).sum(-1, keepdims=True) / w.sum()
        num = (a * ya[None] * w).sum(-1)
        den = np.sqrt((a ** 2 * w).sum(-1) * (ya[None] ** 2 * w).sum(-1))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"pcorr{tag}"] = (num / den).mean(0)    # mean over members of the anomaly pattern correlation
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--vars", nargs="+", default=list(paths.VARS))
    ap.add_argument("--scales", nargs="+", default=list(paths.SCALES))
    args = ap.parse_args()
    smap = yaml.safe_load(Path(args.specs).read_text())
    specs = {}
    for var in paths.VARS:
        for scale in paths.SCALES:
            texts = dict(smap.get("common") or {}, **(smap.get(var) or {}), **(smap.get(f"{var}_{scale}") or {}))
            specs[(var, scale)] = [s for s in load_specs(texts) if s.applies(var)]
    inits = CB.list_inits(paths.MODEL_CUBES)
    obs = ObsGrid.load(paths.OBS_NC)
    R.G.update(obs=obs, dom=obs.domain, specs=specs, inits=inits, pairs=neighbour_pairs(obs.domain))
    out_dir = paths.RESULTS / "verify"
    out_dir.mkdir(parents=True, exist_ok=True)
    for var in args.vars:
        for scale in args.scales:
            t0 = time.time()
            R.G["reg"] = R.regimes(var, scale, inits)
            need = any(s.pool == "w52" or s.match == "infl" for s in specs[(var, scale)])
            R.G["pool"] = R.build_pool(var, scale, inits, max(inits), obs) if need else None
            with mp.get_context("fork").Pool(args.workers) as pool:
                res = list(pool.imap(_job, [(var, scale, i) for i in inits], chunksize=8))
            keys = res[0][2].keys()
            arr = {k: np.stack([r[2][k] for r in res]).astype(np.float32) for k in keys}
            arr["_inits"] = np.array([r[0] for r in res])
            arr["_valid"] = np.stack([r[1] for r in res])
            arr["_labels"] = np.array([s.label for s in specs[(var, scale)]])
            arr["_specs"] = np.array([s.text() for s in specs[(var, scale)]])
            np.savez_compressed(out_dir / f"{var}_{scale}.npz", **arr)
            print(f"verify {var} {scale}: {len(inits)} issues, {len(specs[(var, scale)])} specs, "
                  f"{time.time() - t0:.0f} s", flush=True)
            R.G["pool"] = None


if __name__ == "__main__":
    main()
