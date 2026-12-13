"""Operational CLI (§8.3).

ocp-correct --init YYYYMMDD --archive <dir> --obs <ssot.nc> --config <yaml> --out <dir>
            [--state <file>] [--target kma62] [--tercile-ref {obs_clim,hcst_corrected}]
ocp-state   --init YYYYMMDD --archive <dir> --obs <ssot.nc> --config <yaml> --out <state.json>

--archive: an extracted archive directory (<var>/NATIVE/<init>/<HCST|FCST>/<week|mon>/*.nc+json) or a
P0 cube directory (<var>_<scale>/<init>.npz). Issues before --init found there are used for the training
window k (§4.5), the 52-week coefficient window and the matching factor (§4.5, §4.8).
--state: coefficients and matching factors computed beforehand by ocp-state (used instead of the history).
--target kma62: also writes the Pre_Task-compatible KMA62 regional files (track S: regional mean of the
nearest grid points of the 62 stations, corrected against the ASOS regional mean).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import __version__, dates as D, paths
from ..grid.interp import Bilinear
from ..io import archive, cube as CB, output
from ..io.obs import ObsGrid
from ..io.stations import INLAND, PointMap, Stations
from ..methods.base import FLAG_NAMES, Target
from ..methods.spec import Spec
from . import experiment as EX
from . import products
from .core import COMMON_YEARS, Stack, build_case, normal_days
from .pooling import WINDOW_DAYS, Lite, Pool


def sha256_file(p: Path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


# --- inputs ------------------------------------------------------------------------------------
def _is_raw(archive_dir: Path) -> bool:
    return (archive_dir / "t15m" / "NATIVE").exists()


def available_inits(archive_dir: Path) -> list[str]:
    archive_dir = Path(archive_dir)
    if _is_raw(archive_dir):
        return sorted(p.name for p in (archive_dir / "t15m" / "NATIVE").iterdir() if p.is_dir())
    return CB.list_inits(archive_dir)


def load_cubes(archive_dir: Path, init: str, with_inputs=True) -> tuple[dict, list]:
    """Return {(var, scale): Cube} and the list of input files with hashes."""
    archive_dir = Path(archive_dir)
    inputs = []
    if _is_raw(archive_dir):
        groups = defaultdict(list)
        for f in archive.iter_dir(archive_dir, init):
            groups[(f.var, f.scale)].append(f)
        if with_inputs:
            for p in sorted(archive_dir.glob(f"*/NATIVE/{init}/*/*/*")):
                inputs.append({"file": str(p.relative_to(archive_dir)), "sha256": sha256_file(p)})
        return {k: CB.assemble(v) for k, v in groups.items()}, inputs
    out = {}
    for var in paths.VARS:
        for scale in paths.SCALES:
            p = CB.cube_path(archive_dir, var, scale, init)
            if not p.exists():
                raise FileNotFoundError(f"no input for {var} {scale} {init}: {p}")
            out[(var, scale)] = CB.load(archive_dir, var, scale, init)
            if with_inputs:
                inputs.append({"file": str(p), "sha256": sha256_file(p)})
    return out, inputs


class History:
    """Earlier issues found in the archive (causal: only issues on or before --init)."""

    def __init__(self, archive_dir: Path, init: str):
        self.dir = Path(archive_dir)
        self.inits = [i for i in available_inits(self.dir) if i <= init]
        self._cache = {}

    def cube(self, i, var, scale):
        if i not in self._cache:
            self._cache[i] = load_cubes(self.dir, i, with_inputs=False)[0]
        return self._cache[i][(var, scale)]

    def window(self, init, days=WINDOW_DAYS):
        d0 = D.day(init)
        return [i for i in self.inits if d0 - days < D.day(i) <= d0]


def hcst_years_for(cube, setting: str):
    if setting == "common24":
        return COMMON_YEARS
    if setting == "all":
        return tuple(int(y) for y in cube.hcst_years)
    raise ValueError(f"hcst_years must be common24 or all, got {setting}")


def spec_for(cfg, var, scale) -> Spec:
    m = cfg["methods"][var][scale]
    text = m if isinstance(m, str) else m["spec"] if "spec" in m else m["method"]
    return Spec.parse(f"{var}_{scale}", text)


# --- state (pooled coefficients, matching factor) ------------------------------------------------
def compute_state(init, hist: History, obs: ObsGrid, cfg, mapper) -> tuple[dict, list]:
    state, warnings = {"init": init, "products": {}}, []
    for var in paths.VARS:
        for scale in paths.SCALES:
            spec = spec_for(cfg, var, scale)
            if spec.pool != "w52" and spec.match != "infl":
                continue
            c0 = hist.cube(init, var, scale)
            reg = c0.hcst.shape[1]
            lites = {}
            for i in hist.window(init):
                c = hist.cube(i, var, scale)
                if c.hcst.shape[1] != reg:
                    continue
                lites[i] = Lite.of(build_case(c, obs, mapper(c), COMMON_YEARS))
            if len(lites) < 52:
                warnings.append(f"{var} {scale}: coefficient window has {len(lites)} issues (< 52)")
            pool = Pool(lites)
            entry = {"issues": sorted(lites), "n_issues": len(lites),
                     "issues_sha256": hashlib.sha256(",".join(sorted(lites)).encode()).hexdigest()}
            if spec.pool == "w52":
                m = spec.build(var)
                coefs, n = pool.forecast(init, spec.label, lambda tr, m=m: m.param_coefs(m.fit(tr)))
                entry["coefs"] = {k: np.asarray(v).tolist() for k, v in coefs.items()}
            if spec.match == "infl":
                entry["match_factor"] = pool.match_factor(init).tolist()
            state["products"][f"{var}_{scale}"] = entry
    return state, warnings


# --- one product ----------------------------------------------------------------------------------
def correct(var, scale, init, spec: Spec, hist: History, cube0, obs, dom, mapper, years, state, seed, warnings):
    """Corrected FCST members (M, L, C), flags, centre case and the fitted method/params."""
    case = build_case(cube0, obs, mapper(cube0), years, dq=bool(spec.dq))
    cases = [case]
    if spec.k:
        prev = [i for i in hist.inits if i < init][::-1]
        for i in prev:
            if len(cases) > spec.k:
                break
            c = hist.cube(i, var, scale)
            if c.hcst.shape[1] != cube0.hcst.shape[1]:
                break
            cases.append(build_case(c, obs, mapper(c), COMMON_YEARS, dq=bool(spec.dq)))
        if len(cases) - 1 < spec.k:
            warnings.append(f"{var} {scale}: training window shrunk to k={len(cases) - 1} (requested {spec.k})")
    st = Stack.of(cases)
    ctx = EX.Ctx(seed=seed)
    entry = state.get("products", {}).get(f"{var}_{scale}", {})
    pooled = None
    if spec.pool == "w52":
        if "coefs" in entry:
            pooled = {k: np.asarray(v, float) for k, v in entry["coefs"].items()}
        else:
            warnings.append(f"{var} {scale}: no pooled coefficients; per-case estimate used")
    if spec.match == "infl":
        if "match_factor" in entry:
            ctx.match = np.asarray(entry["match_factor"], float)
        else:
            warnings.append(f"{var} {scale}: no matching factor; HCST spread not restored")
    m = spec.build(var)
    h = EX._inflated(st, spec, ctx)
    if spec.pool == "w52" and pooled is None:
        spec_fit = Spec(spec.label, spec.code, spec.trend, "none", spec.space, spec.k, spec.sym, spec.dq, spec.match,
                        spec.extra)
    else:
        spec_fit = spec
    p = EX.fit_spec(spec_fit, m, st.train(hcst=h), dom, pooled)
    target = case.fcst_target(seed)
    mem, flags = EX.predict_fcst(spec, m, p, case, target, seed)
    return mem, flags, case, st, m, p, h, len(cases) - 1


# --- KMA62 regional output (Pre_Task compatible, track S) ------------------------------------------
def write_kma62(out_dir, init, var, scale, spec, cube0, years, stations: Stations, seed, tercile_ref):
    km = stations.kma_mean()
    sel = stations.sel(INLAND)
    pm = PointMap.nearest(cube0.lat, cube0.lon, stations.lat[sel], stations.lon[sel], mean=True)
    case = build_case(cube0, km, pm, years)
    s1 = Spec(spec.label, spec.code, spec.trend, "none", "cell", 0, 0, 0, "none", spec.extra)
    m = s1.build(var)
    p = m.fit(case.train())
    target = case.fcst_target(seed)
    mem, _ = m.predict(p, target)                                     # (M, L, 1)
    hc = np.stack([m.predict(p, Target(case.hcst[i], case.hcst_t[i], case.hcst_target(i, seed).tie_rank))[0]
                   for i in range(len(case.hcst_years))])            # (Y, Mh, L, 1)
    prod = {"week": "1mon", "mon": "3mon"}[scale]
    meth = f"OCP_{spec.code}"
    rows_m, rows_d, rows_p, rows_h = [], [], [], []
    for l, lead in enumerate(case.lead_names):
        clim = EX.normal_block(km, case, case.fcst_valid[l:l + 1])[0][0][:, 0]
        hl = hc[:, :, l, 0].ravel()
        if tercile_ref == "hcst_corrected":
            ref_mean, (p33, p66) = hl.mean(), np.quantile(hl, [1 / 3, 2 / 3])
        else:
            ref_mean, (p33, p66) = clim.mean(), np.quantile(clim, [1 / 3, 2 / 3])
        x = mem[:, l, 0]
        for k, num in enumerate(case.fcst_members):
            rows_m.append(dict(INIT_DATE=init, PRODUCT=prod, VARIABLE=var, METHOD=meth, DATASET="FCST", SOURCE_DATE=init,
                               MEMBER=f"{init}_m{int(num)}", MEMBER_NUMBER=int(num), LEAD=lead, AREA="kma",
                               VALUE=float(x[k]), ANOM=float(x[k] - ref_mean), SOURCE_FILE="ocp-correct"))
        for yi, yr in enumerate(case.hcst_years):
            for k, num in enumerate(case.hcst_members[yi]):
                sd = f"{int(yr)}{init[4:]}"
                rows_m.append(dict(INIT_DATE=init, PRODUCT=prod, VARIABLE=var, METHOD=meth, DATASET="HCST", SOURCE_DATE=sd,
                                   MEMBER=f"{sd}_m{int(num)}", MEMBER_NUMBER=int(num), LEAD=lead, AREA="kma",
                                   VALUE=float(hc[yi, k, l, 0]), ANOM=float(hc[yi, k, l, 0] - ref_mean),
                                   SOURCE_FILE="ocp-correct"))
        q = np.quantile(x, [0.1, 1 / 3, 0.5, 2 / 3, 0.9])
        rows_d.append(dict(INIT_DATE=init, PRODUCT=prod, VARIABLE=var, METHOD=meth, DATASET="FCST", LEAD=lead, AREA="kma",
                           N_SAMPLE=len(x), MEAN=x.mean(), STD=x.std(ddof=1), P10=q[0], P33=q[1], P50=q[2], P66=q[3], P90=q[4]))
        qh = np.quantile(hl, [0.1, 1 / 3, 0.5, 2 / 3, 0.9])
        rows_h.append(dict(INIT_DATE=init, PRODUCT=prod, VARIABLE=var, METHOD=meth, DATASET="HCST", LEAD=lead, AREA="kma",
                           N_SAMPLE=len(hl), MEAN=hl.mean(), STD=hl.std(ddof=1), P10=qh[0], P33=qh[1], P50=qh[2], P66=qh[3],
                           P90=qh[4]))
        bn, an = float((x < p33).mean()), float((x > p66).mean())
        rows_p.append(dict(INIT_DATE=init, PRODUCT=prod, VARIABLE=var, METHOD=meth, LEAD=lead, AREA="kma", N_MEMBER=len(x),
                           PROB_BN=bn, PROB_NN=1 - bn - an, PROB_AN=an, P33=p33, P66=p66,
                           SOURCE_FILE=f"ocp-correct tercile_ref={tercile_ref}"))
    return rows_m, rows_d, rows_p, rows_h


# --- main run ---------------------------------------------------------------------------------------
def run(args) -> dict:
    t0 = time.time()
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg_hash = hashlib.sha256(Path(args.config).read_bytes()).hexdigest()
    sel_path = paths.CONFIGS / "selection_rule.yaml"
    sel_hash = hashlib.sha256(sel_path.read_bytes()).hexdigest() if sel_path.exists() else "none"
    obs = ObsGrid.load(Path(args.obs)) if not isinstance(args.obs, ObsGrid) else args.obs
    dom = obs.domain
    hist = History(Path(args.archive), args.init)
    cubes, inputs = load_cubes(Path(args.archive), args.init)
    hist._cache[args.init] = cubes
    first = next(iter(cubes.values()))
    bil = Bilinear(first.lat, first.lon, dom.cell_lat, dom.cell_lon)
    mapper = lambda c: bil
    warnings = []
    if args.state:
        state = json.loads(Path(args.state).read_text())
        if state.get("init") != args.init:
            warnings.append(f"--state was computed for {state.get('init')}, not {args.init}")
    else:
        state, w = compute_state(args.init, hist, obs, cfg, mapper)
        warnings += w
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 20261212))
    manifest = {"init": args.init, "code_version": __version__, "config": str(args.config), "config_sha256": cfg_hash,
                "selection_rule_sha256": sel_hash, "obs": str(getattr(obs, "source", args.obs)),
                "interp_weights": bil.digest(), "inputs": inputs, "products": {},
                "state": {k: {kk: vv for kk, vv in v.items() if kk in ("n_issues", "issues_sha256")}
                          for k, v in state.get("products", {}).items()},
                "state_source": args.state or "computed from the archive history"}
    if not isinstance(args.obs, ObsGrid):
        manifest["obs_sha256"] = sha256_file(Path(args.obs))
    summary_rows, failures = [], []
    kma = {"m": [], "d": [], "p": [], "h": []}
    stations = Stations(Path(args.obs)) if args.target == "kma62" else None
    for (var, scale), cube in sorted(cubes.items()):
        spec = spec_for(cfg, var, scale)
        years = hcst_years_for(cube, cfg.get("hcst_years", "common24"))
        mem, flags, case, st, m, p, h, k_used = correct(var, scale, args.init, spec, hist, cube, obs, dom, mapper, years,
                                                       state, seed, warnings)
        samples = EX.normal_block(obs, case, case.fcst_valid)[0]
        f = products.fields(mem, samples, var)
        f["fallback_flag"] = flags
        bad = products.qc(f, var)
        name = f"ocp_{paths.OUT_VAR_NAME[var]}_{scale}_{args.init}.nc"
        attrs = {"method": spec.text(), "method_kind": m.kind, "config_sha256": cfg_hash,
                 "selection_rule_sha256": sel_hash, "n_members": mem.shape[0],
                 "hcst_regime": f"{len(cube.hcst_years)} years x {cube.hcst.shape[1]} members",
                 "hcst_years_used": f"{years[0]}-{years[-1]}", "window_k": k_used, "member_matching": spec.match,
                 "trend": spec.trend, "coefficient_window": spec.pool, "space_pooling": spec.space,
                 "obs_source": "ERA5 KST daily (SSOT) 1991-2020 normals", "code_version": __version__,
                 "leads_supported": "W01-W08, M01-M03 (M04-M06 not supported)"}
        if spec.match.startswith("grp"):
            from ..methods.matching import fcst_groups
            attrs["group_members"] = json.dumps(fcst_groups(case.fcst, case.fcst_members, int(spec.match[3:]))[1])
        path = output.write(out_dir / name, f, dom, var=var, init=args.init, lead_names=case.lead_names,
                            original_lead=case.original_lead, outlook_lead=case.outlook_lead, valid=case.fcst_valid,
                            members=case.fcst_members, attrs=attrs)
        back = output.read_back(path, dom)
        bad += products.qc({**back, "quality_flag": f["quality_flag"]}, var)
        if not back["_outside_all_nan"]:
            bad.append("values outside the land mask")
        if not back["_coords_ok"]:
            bad.append("coordinates or mask differ from the SSOT")
        rows = products.area_summary(mem, samples, dom, var, case.lead_names, case.fcst_valid)
        for r in rows:
            r.update(variable=var, scale=scale, init=args.init, method=spec.text())
            if r["region"] == "all" and r["spread_ratio"] > products.SPREAD_WARN:
                warnings.append(f"{var} {scale} {r['lead']}: area-mean ensemble sd / normal sd = {r['spread_ratio']:.2f} > {products.SPREAD_WARN}")
        summary_rows += rows
        fb = {FLAG_NAMES[int(k)]: int(v) for k, v in zip(*np.unique(flags, return_counts=True)) if k}
        fit_days = st.fit_days()
        manifest["products"][name] = {
            "method": spec.text(), "qc_failures": bad, "fallback_counts": fb, "sha256": sha256_file(path), "window_k": k_used,
            "fit_obs_days": {"count": int(fit_days.size), "first": int(fit_days.min()), "last": int(fit_days.max())},
            "normal_obs_days": {"count": int(normal_days(case).size)}, "hcst_years": [int(years[0]), int(years[-1])]}
        failures += [f"{name}: {b}" for b in bad]
        if stations is not None:
            parts = write_kma62(out_dir, args.init, var, scale, spec, cube, years, stations, seed, args.tercile_ref)
            for k, v in zip("mdph", parts):
                kma[k] += v
    df = pd.DataFrame(summary_rows)
    df.to_csv(out_dir / f"ocp_area_summary_{args.init}.csv", index=False, float_format="%.5g")
    if stations is not None:
        names = {"m": "glosea6_asos_corrected_members.csv.gz", "d": "glosea6_asos_deterministic.csv",
                 "p": "glosea6_asos_probability.csv.gz", "h": "hcst_reference_summary.csv"}
        kdir = out_dir / f"kma62_{args.init}"
        kdir.mkdir(exist_ok=True)
        for k, n in names.items():
            pd.DataFrame(kma[k]).to_csv(kdir / n, index=False)
        manifest["kma62"] = {"dir": str(kdir), "tercile_ref": args.tercile_ref, "files": list(names.values())}
    manifest["warnings"] = warnings
    manifest["qc_pass"] = not failures
    manifest["seconds"] = round(time.time() - t0, 2)
    (out_dir / f"run_manifest_{args.init}.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    return manifest


def parser():
    ap = argparse.ArgumentParser(prog="ocp-correct", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--obs", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--state")
    ap.add_argument("--target", choices=["kma62"])
    ap.add_argument("--tercile-ref", choices=["obs_clim", "hcst_corrected"], default="obs_clim")
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    man = run(args)
    print(f"{args.init}: {len(man['products'])} files, QC {'pass' if man['qc_pass'] else 'FAIL'}, "
          f"{len(man['warnings'])} warnings, {man['seconds']} s -> {args.out}")
    for w in man["warnings"]:
        print("  warning:", w)
    if not man["qc_pass"]:
        for n, p in man["products"].items():
            for b in p["qc_failures"]:
                print("  QC:", n, b)
        sys.exit(2)


def state_main(argv=None):
    ap = argparse.ArgumentParser(prog="ocp-state", description="Pooled coefficients and matching factors for --state")
    for k in ("--init", "--archive", "--obs", "--config", "--out"):
        ap.add_argument(k, required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    obs = ObsGrid.load(Path(args.obs))
    hist = History(Path(args.archive), args.init)
    c = hist.cube(args.init, "t15m", "week")
    bil = Bilinear(c.lat, c.lon, obs.domain.cell_lat, obs.domain.cell_lon)
    state, warnings = compute_state(args.init, hist, obs, cfg, lambda _: bil)
    state["warnings"] = warnings
    state["config_sha256"] = hashlib.sha256(Path(args.config).read_bytes()).hexdigest()
    Path(args.out).write_text(json.dumps(state))
    print(f"{args.init}: state for {list(state['products'])} -> {args.out}; warnings: {warnings}")


if __name__ == "__main__":
    main()
