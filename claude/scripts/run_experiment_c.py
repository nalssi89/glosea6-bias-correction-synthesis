"""Experiment C: operational cumulative learning (§4.4), on the issues of experiment B.

Conditions (each with the methods given in --specs; only ensemble-mean methods M1, M7, M8 are allowed,
because forecast years enter the fit as year-equal ensemble means, §4.4 "1/M_y"):
  fix24   HCST 1993–2016 (= experiment B)
  cum24   + forecast years of the same calendar issue (±3 days, earlier years) whose valid_end + lag < init
  fix30   30-year issues only: HCST 1993–2022
  cum30   30-year issues only: HCST 1993–2022 + forecast years 2023–2025 (2022 is not trained twice)
  decay   M1 only: HCST mean bias + exponentially decaying average of the residual errors of all earlier
          issues of the same lead whose valid_end + lag < init (alpha per issue, §4.4 alternative)
A forecast year is entered as Mh pseudo-members: the forecast ensemble mean plus the centred means of Mh
groups of spaced members, so that its weight equals one hindcast year and its mean is exact.
Scoring as in B (delivered members, empirical CRPS / RPS, 1991–2020 normals).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ocp import dates as D
from ocp import paths
from ocp.clim import climatology as CL
from ocp.grid.interp import Bilinear
from ocp.io import cube as CB
from ocp.io.obs import ObsGrid
from ocp.methods.base import Train
from ocp.methods.spec import load_specs
from ocp.pipeline import experiment as EX
from ocp.pipeline.core import COMMON_YEARS, build_case
from ocp.verify import scores as S

YEARS30 = tuple(range(1993, 2023))


def pseudo_members(fcst: np.ndarray, members: np.ndarray, mh: int) -> np.ndarray:
    order = np.argsort(members, kind="stable")
    gm = np.stack([fcst[order[g::mh]].mean(0) for g in range(mh)])
    return fcst.mean(0)[None] + (gm - gm.mean(0))


def doy_dist(a: str, b: str) -> int:
    da, db = D.parse(a).timetuple().tm_yday, D.parse(b).timetuple().tm_yday
    d = abs(da - db)
    return min(d, 365 - d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True)
    ap.add_argument("--lag", type=int, default=7, help="ERA5 KST availability delay in days (configs)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--vars", nargs="+", default=list(paths.VARS))
    ap.add_argument("--scales", nargs="+", default=list(paths.SCALES))
    ap.add_argument("--tag", default="all")
    args = ap.parse_args()
    smap = yaml.safe_load(Path(args.specs).read_text())
    obs = ObsGrid.load(paths.OBS_NC)
    dom = obs.domain
    inits = CB.list_inits(paths.MODEL_CUBES)
    for var in args.vars:
        for scale in args.scales:
            t0 = time.time()
            texts = dict(smap.get("common") or {}, **(smap.get(var) or {}), **(smap.get(f"{var}_{scale}") or {}))
            specs = [s for s in load_specs(texts) if s.applies(var)]
            assert all(s.code in ("M1", "M7", "M8") and s.k == 0 and s.match == "none" for s in specs), \
                "experiment C supports ensemble-mean methods without windows or matching"
            past = []          # (init, valid_end_days (L,), em (L, C), obs (L, C), bias_hcst (L, C), case for pseudo)
            resid = None
            rows = []
            bil = None
            for init in inits:
                c = CB.load(paths.MODEL_CUBES, var, scale, init)
                bil = bil or Bilinear(c.lat, c.lon, dom.cell_lat, dom.cell_lon)
                case = build_case(c, obs, bil, COMMON_YEARS)
                d0 = D.day(init)
                mh = case.hcst.shape[1]
                y = obs.period(var, D.days(case.fcst_valid[:, 0]), D.days(case.fcst_valid[:, 1]))
                samples, _, lo, hi = EX.normal_block(obs, case, case.fcst_valid)
                ref_crps = np.stack([S.crps_ensemble(s, y[l]) for l, s in enumerate(samples)])
                ref_rps = np.stack([S.rps_probs(CL.category_probs(s, lo[l], hi[l]), CL.category(y[l], lo[l], hi[l]))
                                    for l, s in enumerate(samples)])
                refs = {"ref_crps": ref_crps, "ref_rps": ref_rps}
                avail = [p for p in past if (p["vend"] + args.lag < d0).all()]
                same = [p for p in avail if doy_dist(p["init"], init) <= 3 and p["init"][:4] < init[:4]
                        and p["mh"] == mh]
                # one forecast year per earlier calendar year (closest issue)
                by_year = {}
                for p in same:
                    yv = p["init"][:4]
                    if yv not in by_year or doy_dist(p["init"], init) < doy_dist(by_year[yv]["init"], init):
                        by_year[yv] = p
                fy = [by_year[k] for k in sorted(by_year)]
                conds = {"fix24": (case, [])}
                conds["cum24"] = (case, fy)
                is30 = len(c.hcst_years) >= 30
                if is30:
                    c30 = build_case(c, obs, bil, YEARS30)
                    conds["fix30"] = (c30, [])
                    conds["cum30"] = (c30, [p for p in fy if int(p["t"][0]) not in c30.hcst_years])
                target = case.fcst_target()
                for cname, (cc, extra) in conds.items():
                    h = cc.hcst
                    o, t = cc.hcst_obs, cc.hcst_t
                    if extra:
                        h = np.concatenate([h, np.stack([p["pseudo"] for p in extra])])
                        o = np.concatenate([o, np.stack([p["obs"] for p in extra])])
                        t = np.concatenate([t, np.stack([p["t"] for p in extra])])
                    train = Train(h, o, t)
                    for spec in specs:
                        m = spec.build(var)
                        p = EX.fit_spec(spec, m, train, dom, None)
                        mem, flags = m.predict(p, target)
                        crps = S.crps_ensemble(mem, y)
                        rps = S.rps_probs(CL.category_probs(mem, lo, hi), CL.category(y, lo, hi))
                        base = dict(exp="C", var=var, scale=scale, init=init, method=f"{spec.label}|{cname}",
                                    n_train=len(t), n_fcst_years=len(extra))
                        rows += EX._rows(base, {"crps": crps, "rps": rps, "err": mem.mean(0) - y, **refs}, dom, cc,
                                         case.fcst_valid, mem.shape[0], flags)
                # decaying residual bias updating on top of the fixed M1 (§4.4 alternative): every lead of
                # every earlier issue enters once its valid_end + lag < init
                if var == "t15m":
                    for q in past:
                        new = ~q["used"] & (q["vend"] + args.lag < d0)
                        if new.any():
                            if resid is None:
                                resid = np.zeros_like(q["res"])
                            resid[new] = (1 - args.alpha) * resid[new] + args.alpha * q["res"][new]
                            q["used"] |= new
                m1 = load_specs({"M1": "M1"})[0].build(var)
                p1 = m1.fit(case.train())
                if var == "t15m":
                    corr = (p1["mo"] - p1["mm"])
                    r = resid if resid is not None else np.zeros_like(corr)
                    mem = target.fcst + (corr + r)[None]
                    crps = S.crps_ensemble(mem, y)
                    rps = S.rps_probs(CL.category_probs(mem, lo, hi), CL.category(y, lo, hi))
                    base = dict(exp="C", var=var, scale=scale, init=init, method="M1|decay", n_train=len(case.hcst_t),
                                n_fcst_years=0)
                    rows += EX._rows(base, {"crps": crps, "rps": rps, "err": mem.mean(0) - y, **refs}, dom, case,
                                     case.fcst_valid, mem.shape[0], np.zeros(y.shape, np.int8))
                # store this issue for later ones
                past.append({"init": init, "vend": D.days(case.fcst_valid[:, 1]), "mh": mh,
                             "pseudo": pseudo_members(case.fcst, case.fcst_members, mh), "obs": y,
                             "t": case.fcst_t.astype(float), "res": (y - (target.fcst.mean(0) + (p1["mo"] - p1["mm"])))
                             if var == "t15m" else None, "used": np.zeros(len(case.fcst_t), bool)})
            df = pd.DataFrame(rows)
            out = paths.RESULTS / "scores" / f"expC_{args.tag}_{var}_{scale}.csv.gz"
            df.to_csv(out, index=False, float_format="%.6g")
            print(f"C {var} {scale}: {df.init.nunique()} issues, {len(df):,} rows, {time.time() - t0:.0f} s -> {out.name}",
                  flush=True)


if __name__ == "__main__":
    main()
