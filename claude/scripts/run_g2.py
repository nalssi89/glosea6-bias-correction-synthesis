"""Path G2 (BCSD-type, comparison only, §5.4) in the experiment-B setting.

1. ERA5 0.25° (all 57x49 cells, sea included) is area-averaged onto the GloSea6 N216 cells of the 107 source
   points that the G1 bilinear weights use (latitude weight = difference of sines, longitude = overlap width).
2. The method is fitted and applied at those 107 points (same specs, windows, pooling and matching as G1, with the
   native-point observations; region pooling "space=sn" is not available there and is skipped).
3. Member anomalies against the native 1991–2020 normal mean (temperature: difference; precipitation: ratio with a
   0.1 mm floor) are interpolated bilinearly to the 403 cells and applied to the ERA5 0.25° normal mean.
   Precipitation above twice the largest normal-sample value of the cell and lead is capped (flagged).
4. Scored exactly as experiment B (delivered members, 1991–2020 normals, area weighting).
Output: results/scores/expB_g2_{var}_{scale}.csv.gz with method labels "<label>_G2"; the G1 rows of the same
labels are in the experiment-B file given by --g1-tag.

  uv run python scripts/run_g2.py --specs configs/specs/g2.yaml
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import run_experiment as R  # noqa: E402

from ocp import dates as D, paths  # noqa: E402
from ocp.clim import climatology as CL  # noqa: E402
from ocp.grid.interp import Bilinear  # noqa: E402
from ocp.io import cube as CB  # noqa: E402
from ocp.io.obs import SSOT_VAR, ObsGrid  # noqa: E402
from ocp.io.stations import PointDomain, PointMap  # noqa: E402
from ocp.methods.spec import load_specs  # noqa: E402
from ocp.pipeline import experiment as EX  # noqa: E402
from ocp.pipeline.core import COMMON_YEARS, build_case  # noqa: E402
from ocp.verify import scores as S  # noqa: E402

PR_FLOOR = 0.1


def _edges(c):
    c = np.asarray(c, float)
    o = np.argsort(c)
    s = c[o]
    mid = (s[1:] + s[:-1]) / 2
    lo = np.r_[s[0] - (s[1] - s[0]) / 2, mid]
    hi = np.r_[mid, s[-1] + (s[-1] - s[-2]) / 2]
    out_lo, out_hi = np.empty_like(c), np.empty_like(c)
    out_lo[o], out_hi[o] = lo, hi
    return out_lo, out_hi


def overlap_weights(src_lat, src_lon, era_lat, era_lon, half=0.125):
    """Separable area weights (n_src_lat, n_era_lat), (n_src_lon, n_era_lon)."""
    a_lo, a_hi = _edges(src_lat)
    b_lo, b_hi = _edges(src_lon)
    e_lo, e_hi = era_lat - half, era_lat + half
    lo = np.maximum(a_lo[:, None], e_lo[None]); hi = np.minimum(a_hi[:, None], e_hi[None])
    wl = np.where(hi > lo, np.sin(np.deg2rad(hi)) - np.sin(np.deg2rad(lo)), 0.0)
    lo = np.maximum(b_lo[:, None], (era_lon - half)[None]); hi = np.minimum(b_hi[:, None], (era_lon + half)[None])
    wo = np.where(hi > lo, hi - lo, 0.0)
    full_lat = np.sin(np.deg2rad(a_hi)) - np.sin(np.deg2rad(a_lo))
    full_lon = b_hi - b_lo
    return wl, wo, full_lat, full_lon


def native_obs(obs403: ObsGrid, c0):
    """ObsGrid on the 107 native source points and the G1 weights restricted to them."""
    bil = Bilinear(c0.lat, c0.lon, obs403.domain.cell_lat, obs403.domain.cell_lon)
    idx = np.where((bil.W > 0).any(0))[0]
    ny, nx = len(c0.lat), len(c0.lon)
    iy, ix = np.unravel_index(idx, (ny, nx))
    ds = xr.open_dataset(paths.OBS_NC)
    elat, elon = ds.latitude.values.astype(float), ds.longitude.values.astype(float)
    wl, wo, fl, fo = overlap_weights(np.asarray(c0.lat), np.asarray(c0.lon), elat, elon)
    cover = (wl.sum(1)[iy] * wo.sum(1)[ix]) / (fl[iy] * fo[ix])
    daily = {}
    for v, name in SSOT_VAR.items():
        x = ds[name].values.astype(np.float64)                       # (T, 57, 49)
        num = np.einsum("tij,pi,pj->tp", x, wl[iy], wo[ix], optimize=True)
        daily[v] = num / (wl[iy].sum(1) * wo[ix].sum(1))[None]
    ds.close()
    dom = PointDomain(np.asarray(c0.lat)[iy], np.asarray(c0.lon)[ix])
    Wsel = np.zeros((idx.size, ny * nx))
    Wsel[np.arange(idx.size), idx] = 1.0
    return ObsGrid(daily, obs403.first_day, dom, source="ERA5 area mean on N216 cells"), PointMap(Wsel), \
        bil.W[:, idx], bil, cover


def _job(task):
    var, scale, init = task
    G = R.G
    specs = G["specs"][(var, scale)]
    cases = R._cases_for("B", var, scale, init, specs, G["inits"], G["reg"])
    case_n = cases[(0, 0, 0)][0]
    ctx = R._ctx("B", init, case_n, specs)
    obs403, dom403, Bsub = G["obs403"], G["dom403"], G["Bsub"]
    c = CB.load(paths.MODEL_CUBES, var, scale, init)
    case = build_case(c, obs403, G["bil403"], COMMON_YEARS)
    valid = case.fcst_valid
    y = obs403.period(var, D.days(valid[:, 0]), D.days(valid[:, 1]))
    samples, _, lo, hi = EX.normal_block(obs403, case, valid)
    c403 = np.stack([s.mean(0) for s in samples])
    cap = 2 * np.stack([s.max(0) for s in samples])
    cnat = np.stack([s.mean(0) for s in EX.normal_block(G["obs"], case_n, valid)[0]])
    ref_crps = np.stack([S.crps_ensemble(s, y[l]) for l, s in enumerate(samples)])
    ref_rps = np.stack([S.rps_probs(CL.category_probs(s, lo[l], hi[l]), CL.category(y[l], lo[l], hi[l]))
                        for l, s in enumerate(samples)])
    rows = []
    for spec in specs:
        cn, st = cases[spec.case_key]
        m = spec.build(var)
        pooled, _ = ctx.pooled.get(spec.label, {}).get(init, (None, 0))
        p = EX.fit_spec(spec, m, st.train(hcst=EX._inflated(st, spec, ctx)), G["dom"], pooled)
        mem, _ = EX.predict_fcst(spec, m, p, cn, cn.fcst_target(ctx.seed), ctx.seed)     # (M, L, 107)
        flags = np.zeros(y.shape, int)
        if var == "t15m":
            out = (mem - cnat[None]) @ Bsub.T + c403[None]
        else:
            ratio = np.maximum(mem, 0) / np.maximum(cnat, PR_FLOOR)[None]
            out = (ratio @ Bsub.T) * c403[None]
            over = out > cap[None]
            flags = over.any(0).astype(int)
            out = np.minimum(out, cap[None])
        losses = {"crps": S.crps_ensemble(out, y),
                  "rps": S.rps_probs(CL.category_probs(out, lo, hi), CL.category(y, lo, hi)),
                  "ref_crps": ref_crps, "ref_rps": ref_rps}
        base = {"exp": "B", "var": var, "scale": scale, "init": init, "method": f"{spec.label}_G2"}
        rows += EX._rows(base, losses, dom403, case, valid, out.shape[0], flags)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--vars", nargs="+", default=list(paths.VARS))
    ap.add_argument("--scales", nargs="+", default=list(paths.SCALES))
    args = ap.parse_args()
    smap = yaml.safe_load(Path(args.specs).read_text())
    obs403 = ObsGrid.load(paths.OBS_NC)
    inits = CB.list_inits(paths.MODEL_CUBES)
    for var in args.vars:
        for scale in args.scales:
            t0 = time.time()
            texts = dict(smap.get("common") or {}, **(smap.get(var) or {}), **(smap.get(f"{var}_{scale}") or {}))
            specs = [s for s in load_specs(texts) if s.applies(var) and s.space == "cell"]
            c0 = CB.load(paths.MODEL_CUBES, var, scale, inits[0])
            obs_n, pm, Bsub, bil, cover = native_obs(obs403, c0)
            R.G.clear()
            R.G.update(track="G2", g2_map=pm, obs=obs_n, dom=obs_n.domain, obs403=obs403, dom403=obs403.domain,
                       Bsub=Bsub, bil403=bil, specs={(var, scale): specs}, inits=inits,
                       reg=R.regimes(var, scale, inits))
            need = any(s.pool == "w52" or s.match == "infl" for s in specs)
            R.G["pool"] = R.build_pool(var, scale, inits, max(inits), obs_n) if need else None
            with mp.get_context("fork").Pool(args.workers) as pool:
                res = pool.map(_job, [(var, scale, i) for i in inits], chunksize=8)
            df = pd.DataFrame([r for rr in res for r in rr])
            out = paths.RESULTS / "scores" / f"expB_g2_{var}_{scale}.csv.gz"
            df.to_csv(out, index=False, float_format="%.6g")
            print(f"G2 {var} {scale}: {len(inits)} issues, {len(specs)} specs, {obs_n.domain.ncell} native points "
                  f"(ERA5 cover min {cover.min():.2f}), {time.time() - t0:.0f} s -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
