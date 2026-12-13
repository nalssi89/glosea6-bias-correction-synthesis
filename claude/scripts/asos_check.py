"""Independent ASOS check (§7, P4): the operational G1 forecasts, fitted to ERA5 on the 403 cells, verified against
ASOS station observations that took no part in the fit (experiment-B setting, 2022–2026).

  region "kma62"    members averaged over the cells nearest to the 62 inland stations vs the KMA62 mean
                    (>= 50 stations reporting), normals from the same ASOS mean 1991–2020
  region "stations" members of the cell nearest to each station vs that station (62), normals from the station;
                    station CRPS averaged with equal weight
Output: results/scores/expB_asos_{var}_{scale}.csv.gz (same columns as experiment B). Not used for selection.

  uv run python scripts/asos_check.py --specs configs/specs/final.yaml
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import run_experiment as R  # noqa: E402

from ocp import dates as D, paths  # noqa: E402
from ocp.clim import climatology as CL  # noqa: E402
from ocp.io import cube as CB  # noqa: E402
from ocp.io.obs import ObsGrid  # noqa: E402
from ocp.io.stations import INLAND, Stations  # noqa: E402
from ocp.methods.spec import load_specs  # noqa: E402
from ocp.pipeline import experiment as EX  # noqa: E402
from ocp.verify import scores as S  # noqa: E402


def nearest_cells(dom, lat, lon):
    d = (dom.cell_lat[None] - lat[:, None]) ** 2 + ((dom.cell_lon[None] - lon[:, None]) * np.cos(np.deg2rad(lat[:, None]))) ** 2
    return d.argmin(1)


def _scores(mem, y, samples, lo, hi):
    """mem (M, L, P), y (L, P) -> crps, rps, ref_crps, ref_rps each (L, P)."""
    ref_c = np.stack([S.crps_ensemble(s, y[l]) for l, s in enumerate(samples)])
    ref_r = np.stack([S.rps_probs(CL.category_probs(s, lo[l], hi[l]), CL.category(y[l], lo[l], hi[l]))
                      for l, s in enumerate(samples)])
    return {"crps": S.crps_ensemble(mem, y), "rps": S.rps_probs(CL.category_probs(mem, lo, hi), CL.category(y, lo, hi)),
            "ref_crps": ref_c, "ref_rps": ref_r}


def _job(task):
    var, scale, init = task
    G = R.G
    specs = G["specs"][(var, scale)]
    cases = R._cases_for("B", var, scale, init, specs, G["inits"], G["reg"])
    case0 = cases[(0, 0, 0)][0]
    ctx = R._ctx("B", init, case0, specs)
    valid = case0.fcst_valid
    s0, s1 = D.days(valid[:, 0]), D.days(valid[:, 1])
    obs_m, obs_p, idx = G["obs_m"], G["obs_p"], G["idx"]
    ym, yp = obs_m.period(var, s0, s1), obs_p.period(var, s0, s1)
    nm = EX.normal_block(obs_m, case0, valid)
    npnt = EX.normal_block(obs_p, case0, valid)
    rows = []
    for spec in specs:
        case, st = cases[spec.case_key]
        m = spec.build(var)
        pooled, _ = ctx.pooled.get(spec.label, {}).get(init, (None, 0))
        p = EX.fit_spec(spec, m, st.train(hcst=EX._inflated(st, spec, ctx)), G["dom"], pooled)
        mem, _ = EX.predict_fcst(spec, m, p, case, case.fcst_target(ctx.seed), ctx.seed)
        for region, x, y, (smp, _, lo, hi) in (("kma62", mem[..., idx].mean(-1, keepdims=True), ym, nm),
                                               ("stations", mem[..., idx], yp, npnt)):
            sc = _scores(x, y, smp, lo, hi)
            for l, ln in enumerate(case.lead_names):
                r = {"exp": "B", "var": var, "scale": scale, "init": init, "method": spec.label, "region": region,
                     "lead": ln, "target_start": valid[l, 0], "target_end": valid[l, 1], "n_members": mem.shape[0]}
                r.update({k: float(np.nanmean(v[l])) if np.isfinite(v[l]).any() else np.nan for k, v in sc.items()})
                rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--vars", nargs="+", default=list(paths.VARS))
    ap.add_argument("--scales", nargs="+", default=list(paths.SCALES))
    args = ap.parse_args()
    smap = yaml.safe_load(Path(args.specs).read_text())
    obs = ObsGrid.load(paths.OBS_NC)
    st = Stations(paths.OBS_NC)
    sel = st.sel(INLAND)
    idx = nearest_cells(obs.domain, st.lat[sel], st.lon[sel])
    inits = CB.list_inits(paths.MODEL_CUBES)
    for var in args.vars:
        for scale in args.scales:
            t0 = time.time()
            texts = dict(smap.get("common") or {}, **(smap.get(var) or {}), **(smap.get(f"{var}_{scale}") or {}))
            specs = [s for s in load_specs(texts) if s.applies(var)]
            R.G.clear()
            R.G.update(obs=obs, dom=obs.domain, obs_m=st.kma_mean(), obs_p=st.points(sel), idx=idx,
                       specs={(var, scale): specs}, inits=inits, reg=R.regimes(var, scale, inits))
            need = any(s.pool == "w52" or s.match == "infl" for s in specs)
            R.G["pool"] = R.build_pool(var, scale, inits, max(inits), obs) if need else None
            with mp.get_context("fork").Pool(args.workers) as pool:
                res = pool.map(_job, [(var, scale, i) for i in inits], chunksize=8)
            df = pd.DataFrame([r for rr in res for r in rr])
            out = paths.RESULTS / "scores" / f"expB_asos_{var}_{scale}.csv.gz"
            df.to_csv(out, index=False, float_format="%.6g")
            print(f"ASOS {var} {scale}: {len(inits)} issues, {len(specs)} specs, {len(set(idx))} distinct cells, "
                  f"{time.time() - t0:.0f} s -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
