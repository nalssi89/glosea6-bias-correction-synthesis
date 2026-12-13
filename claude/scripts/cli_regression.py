"""CLI regression on the five representative issues (§12) with the experiment-B leakage checks.

For each issue, with the configuration given (default configs/operational.yaml):
 1. ocp-state from the cube archive (pooled 52-issue coefficients, matching factors) -> state.json;
 2. ocp-correct from the cubes with --state, and from a raw archive sample that holds only this issue and the
    K_MAX issues before it (enough for the k window): every output array must be identical, so the state file
    alone carries the history;
 3. leakage: rerun with every observation day outside the allowed list blanked (NaN):
    fit days of every stacked case + normal days -> every output array identical;
    fit days only                                -> corrected members identical (normals are then undefined);
 4. --target kma62: the four Pre_Task-compatible files are written and QC passes.
Report: reports/cli_regression.json.
"""
from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from ocp import paths
from ocp.grid.interp import Bilinear
from ocp.io import cube as CB
from ocp.io.obs import ObsGrid
from ocp.pipeline import cli
from ocp.pipeline.core import normal_days

DATES = ["20220829", "20240819", "20260209", "20260406", "20260727"]
K_MAX = 2
SAMPLE = paths.INTERIM / "archive_sample"


def sample_dir(d):
    return SAMPLE / d


def extract(dates, inits):
    """One raw archive per date with the issue and its K_MAX predecessors (no later issue present)."""
    want = {}
    for d in dates:
        prev = [i for i in inits if i < d][-K_MAX:]
        for i in prev + [d]:
            want.setdefault(i, set()).add(d)
    todo = {i: ds for i, ds in want.items() if any(not (sample_dir(d) / "t15m" / "NATIVE" / i).exists() for d in ds)}
    if not todo:
        return
    with tarfile.open(paths.GRID_TAR, "r|gz", bufsize=1 << 20) as tar:
        for item in tar:
            parts = item.name.split("/")
            if item.isfile() and len(parts) == 6 and parts[2] in todo:
                data = tar.extractfile(item).read()
                for d in todo[parts[2]]:
                    p = sample_dir(d) / item.name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(data)


def arrays(out_dir: Path, init: str) -> dict:
    res = {}
    for p in sorted(out_dir.glob(f"ocp_*_{init}.nc")):
        with xr.open_dataset(p) as ds:
            for k, v in ds.data_vars.items():
                res[f"{p.name}:{k}"] = v.values
    return res


def same(a: dict, b: dict) -> list[str]:
    diff = [k for k in a if k not in b]
    for k in a:
        if k in b:
            x, y = a[k], b[k]
            eq = np.array_equal(x, y, equal_nan=True) if x.dtype.kind == "f" else np.array_equal(x, y)
            if not eq:
                diff.append(k)
    return diff


def ns(init, archive, config, out, state=None, obs=None, target=None):
    argv = ["--init", init, "--archive", str(archive), "--obs", str(paths.OBS_NC), "--config", str(config),
            "--out", str(out)]
    if state:
        argv += ["--state", str(state)]
    if target:
        argv += ["--target", target]
    a = cli.parser().parse_args(argv)
    if obs is not None:
        a.obs = obs
    return a


def members(d, cfg, obs, state, dom):
    """Corrected members, fit days and normal days of every product (same path as the CLI)."""
    hist = cli.History(paths.MODEL_CUBES, d)
    seed = int(cfg.get("seed", 20261212))
    out = {}
    for var in paths.VARS:
        for scale in paths.SCALES:
            c = hist.cube(d, var, scale)
            bil = Bilinear(c.lat, c.lon, dom.cell_lat, dom.cell_lon)
            spec = cli.spec_for(cfg, var, scale)
            years = cli.hcst_years_for(c, cfg.get("hcst_years", "common24"))
            mem, _, case, st, *_ = cli.correct(var, scale, d, spec, hist, c, obs, dom, lambda _: bil, years, state,
                                               seed, [])
            out[(var, scale)] = (mem, st.fit_days(), normal_days(case))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(paths.CONFIGS / "operational.yaml"))
    ap.add_argument("--dates", nargs="+", default=DATES)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    extract(args.dates, CB.list_inits(paths.MODEL_CUBES))
    obs = ObsGrid.load(paths.OBS_NC)
    dom = obs.domain
    root = paths.RESULTS / "grid" / "cli_regression"
    report = {}
    for d in args.dates:
        r = {}
        st_path = root / "state" / f"{d}.json"
        st_path.parent.mkdir(parents=True, exist_ok=True)
        cli.state_main(["--init", d, "--archive", str(paths.MODEL_CUBES), "--obs", str(paths.OBS_NC),
                        "--config", args.config, "--out", str(st_path)])
        state = json.loads(st_path.read_text())
        r["state_products"] = sorted(state["products"])
        r["state_warnings"] = state.get("warnings", [])
        man = cli.run(ns(d, paths.MODEL_CUBES, args.config, root / "cubes" / d, st_path))
        r["qc_pass"], r["warnings"] = man["qc_pass"], man["warnings"]
        man_s = cli.run(ns(d, sample_dir(d), args.config, root / "archive" / d, st_path))
        r["archive_qc_pass"] = man_s["qc_pass"]
        r["archive_vs_cubes_diff"] = same(arrays(root / "cubes" / d, d), arrays(root / "archive" / d, d))
        # allowed observation days
        full = members(d, cfg, obs, state, dom)
        fit = np.unique(np.concatenate([v[1] for v in full.values()]))
        norm = np.unique(np.concatenate([v[2] for v in full.values()]))
        r["fit_days"], r["normal_days"] = int(fit.size), int(norm.size)
        r["fit_last_day"] = str(np.datetime64("1991-01-01") + np.timedelta64(int(fit.max()), "D"))
        man2 = cli.run(ns(d, paths.MODEL_CUBES, args.config, root / "restricted" / d, st_path,
                          obs=obs.restricted(np.union1d(fit, norm))))
        r["restricted_qc_pass"] = man2["qc_pass"]
        r["restricted_all_outputs_diff"] = same(arrays(root / "cubes" / d, d), arrays(root / "restricted" / d, d))
        fit_only = members(d, cfg, obs.restricted(fit), state, dom)
        r["fit_only_members_diff"] = [f"{v}_{s}" for (v, s), x in full.items()
                                      if not np.array_equal(x[0], fit_only[(v, s)][0], equal_nan=True)]
        man3 = cli.run(ns(d, paths.MODEL_CUBES, args.config, root / "kma62" / d, st_path, target="kma62"))
        kdir = Path(man3["kma62"]["dir"])
        r["kma62_files"] = all((kdir / f).exists() for f in man3["kma62"]["files"])
        r["kma62_qc_pass"] = man3["qc_pass"]
        r["pass"] = (r["qc_pass"] and r["archive_qc_pass"] and not r["archive_vs_cubes_diff"]
                     and r["restricted_qc_pass"] and not r["restricted_all_outputs_diff"]
                     and not r["fit_only_members_diff"] and r["kma62_files"] and r["kma62_qc_pass"])
        report[d] = r
        print(d, "PASS" if r["pass"] else "FAIL",
              {k: v for k, v in r.items() if k not in ("warnings", "state_warnings")}, flush=True)
    out = {"config": args.config, "methods": {f"{v}_{s}": cli.spec_for(cfg, v, s).text()
                                              for v in paths.VARS for s in paths.SCALES}, "dates": report}
    (paths.REPORTS / "cli_regression.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("all pass" if all(r["pass"] for r in report.values()) else "SOME FAIL")


if __name__ == "__main__":
    main()
