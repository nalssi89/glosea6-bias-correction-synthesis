"""Run experiment A (hindcast cross-validation), AT (time split) or B (2022–2026 forecasts) on the 403 cells.

  --specs configs/<file>.yaml    mapping {label: "M7 pool=w52 trend=lin ..."} (see ocp.methods.spec)
  --cases all | main | stage1a | at
Writes results/scores/exp<EXP>_<tag>_<var>_<scale>.csv.gz, one row per (issue, lead, [test year], method, region).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ocp import dates as D
from ocp import paths
from ocp.grid.interp import Bilinear
from ocp.io import cube as CB
from ocp.io.obs import ObsGrid
from ocp.io.stations import INLAND, PointMap, Stations
from ocp.methods.spec import Spec, load_specs
from ocp.pipeline import experiment as EX
from ocp.pipeline.core import COMMON_YEARS, Stack, build_case
from ocp.pipeline.pooling import Lite, Pool

MAIN_REGIME_START = "20221017"
AT_START = "20260511"
G = {}

LEGACY = {"M0": "M0", "M1": "M1", "M2": "M2", "M5": "M5", "M7": "M7", "M7w": "M7 pool=w52"}


def case_list(name, inits):
    if name == "all":
        return inits
    if name == "main":                     # complete years 2023–2025 of the main regime (§4.2)
        return [i for i in inits if "20230101" <= i <= "20251231"]
    if name == "stage1a":                  # 2024-01-01 every 4 weeks, 14 issues (configs/case_lists/stage1a.yaml)
        return yaml.safe_load((paths.CONFIGS / "case_lists" / "stage1a.yaml").read_text())["inits"]
    if name == "at":                       # 30-year issues (§4.2 A-T)
        return [i for i in inits if i >= AT_START]
    raise ValueError(name)


def regimes(var, scale, inits):
    """Hindcast member count per issue (regime of §4.5)."""
    out = {}
    for i in inits:
        with np.load(paths.MODEL_CUBES / f"{var}_{scale}" / f"{i}.npz") as z:
            out[i] = int(z["hcst_members"].shape[1])
    return out


def neighbours(init, inits, reg, k, sym):
    """Previous k (and next k if sym) issues of the same regime, nearest first; shrinks at the edges."""
    j = inits.index(init)
    prev = [x for x in inits[max(0, j - k):j] if reg[x] == reg[init]][::-1]
    nxt = [x for x in inits[j + 1:j + 1 + k] if reg[x] == reg[init]] if sym else []
    return prev + nxt


def _cases_for(exp, var, scale, init, specs, inits, reg):
    obs, dom = G["obs"], G["dom"]
    out = {}
    cache = {}

    def load(i, dq, centre):
        key = (i, dq, centre)
        if key not in cache:
            c = CB.load(paths.MODEL_CUBES, var, scale, i)
            bil = G.setdefault("bil", mapper(c, dom))
            years = COMMON_YEARS
            if exp == "AT" and centre:
                years = [y for y in c.hcst_years.tolist() if y <= 2021]
            cache[key] = build_case(c, obs, bil, years, dq=bool(dq))
        return cache[key]

    for key in sorted({s.case_key for s in specs} | {(0, 0, 0)}):
        k, sym, dq = key
        centre = load(init, dq, True)
        nb = [load(i, dq, False) for i in neighbours(init, inits, reg, k, sym)]
        out[key] = (centre, Stack.of([centre] + nb))
    return out


def _ctx(exp, init, case0, specs):
    pool: Pool = G.get("pool")
    ctx = EX.Ctx()
    if pool is None:
        return ctx
    if any(s.match == "infl" for s in specs):
        ctx.match = pool.match_factor(init)
    for s in specs:
        if s.pool != "w52":
            continue
        m = s.build(case0.var)
        fn = lambda tr, m=m: m.param_coefs(m.fit(tr))
        if exp == "A":
            d = {}
            for i, y in enumerate(case0.hcst_years):
                st, en = D.days(case0.hcst_valid[i, :, 0]).min(), D.days(case0.hcst_valid[i, :, 1]).max()
                d[(init, int(y))] = pool.cross_validation(init, st, en, s.label, fn)
            ctx.pooled[s.label] = d
        else:
            ctx.pooled[s.label] = {init: pool.forecast(init, s.label, fn)}
    return ctx


def _job(task):
    exp, var, scale, init = task
    specs, inits, reg = G["specs"][(var, scale)], G["inits"], G["reg"]
    cases = _cases_for(exp, var, scale, init, specs, inits, reg)
    ctx = _ctx(exp, init, cases[(0, 0, 0)][0], specs)
    fn = {"A": EX.run_a, "AT": EX.run_at, "B": EX.run_b}[exp]
    return fn(cases, G["obs"], G["dom"], specs, ctx)


def mapper(c, dom):
    """Track M: bilinear to the 403 cells. Track S: mean of the nearest native points of the 62 KMA stations."""
    if G.get("track") == "G2":                      # native model points (scripts/run_g2.py)
        return G["g2_map"]
    if G.get("track") == "S":
        return PointMap.nearest(c.lat, c.lon, G["st_lat"], G["st_lon"], mean=True)
    return Bilinear(c.lat, c.lon, dom.cell_lat, dom.cell_lon)


def build_pool(var, scale, inits, last, obs):
    dom = obs.domain
    lites, bil = {}, None
    for i in inits:
        if i > last:
            continue
        c = CB.load(paths.MODEL_CUBES, var, scale, i)
        bil = bil or mapper(c, dom)
        lites[i] = Lite.of(build_case(c, obs, bil, COMMON_YEARS))
    return Pool(lites)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["A", "AT", "B"], required=True)
    ap.add_argument("--cases", default=None, help="all | main | stage1a | at")
    ap.add_argument("--specs", default=None, help="YAML {label: spec}; default: the legacy M0 M1 M2 M5 M7 M7w")
    ap.add_argument("--methods", nargs="+", default=None, help="subset of labels from --specs")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--vars", nargs="+", default=list(paths.VARS))
    ap.add_argument("--scales", nargs="+", default=list(paths.SCALES))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--track", choices=["M", "S"], default="M", help="M: 403 ERA5 cells; S: KMA62 regional mean, ASOS")
    args = ap.parse_args()
    cases_name = args.cases or {"B": "all", "A": "stage1a", "AT": "at"}[args.exp]
    spec_map = yaml.safe_load(Path(args.specs).read_text()) if args.specs else LEGACY
    specs = {}
    for var in paths.VARS:
        for scale in paths.SCALES:
            if any(k in spec_map for k in ("common", "t15m", "prcp", f"{var}_{scale}")):
                mp_ = dict(spec_map.get("common") or {}, **(spec_map.get(var) or {}),
                           **(spec_map.get(f"{var}_{scale}") or {}))
            else:
                mp_ = spec_map
            sv = [s for s in load_specs(mp_) if s.applies(var)]
            if args.methods:
                sv = [s for s in sv if s.label in args.methods]
            specs[(var, scale)] = sv
    tag = args.tag or cases_name
    inits = CB.list_inits(paths.MODEL_CUBES)
    if args.track == "S":
        st = Stations(paths.OBS_NC)
        obs = st.kma_mean()
        sel = st.sel(INLAND)
        G.update(track="S", st_lat=st.lat[sel], st_lon=st.lon[sel])
        tag = f"{tag}_S"
    else:
        obs = ObsGrid.load(paths.OBS_NC)
    G.update(obs=obs, dom=obs.domain, specs=specs, inits=inits)
    out_dir = paths.RESULTS / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    for var in args.vars:
        for scale in args.scales:
            t0 = time.time()
            cases = case_list(cases_name, inits)
            if args.exp == "A":
                cases = [i for i in cases if i >= MAIN_REGIME_START]
            G["reg"] = regimes(var, scale, inits)
            need_pool = any(s.pool == "w52" or s.match == "infl" for s in specs[(var, scale)])
            G["pool"] = build_pool(var, scale, inits, max(cases), obs) if need_pool else None
            tasks = [(args.exp, var, scale, i) for i in cases]
            chunk = max(1, len(tasks) // (args.workers * 2))
            with mp.get_context("fork").Pool(args.workers) as pool:
                rows = [r for part in pool.imap(_job, tasks, chunksize=chunk) for r in part]
            df = pd.DataFrame(rows)
            p = out_dir / f"exp{args.exp}_{tag}_{var}_{scale}.csv.gz"
            df.to_csv(p, index=False, float_format="%.6g")
            print(f"{args.exp} {tag} {var} {scale}: {len(cases)} issues, {len(df):,} rows, "
                  f"{time.time() - t0:.0f} s -> {p.name}", flush=True)
            G["pool"] = None


if __name__ == "__main__":
    main()
