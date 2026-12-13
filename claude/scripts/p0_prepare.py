"""P0: stream the grid archive once and write per-init native-grid cubes (§8.1).

Outputs
  data/interim/model/<var>_<scale>/<init>.npz
  data/interim/p0_stream_stats.json     zero counts (raw / after noise removal), member counts, scopes
  data/interim/model_obs_pairs.csv      copied from the pairs archive for the §8.2 metadata check
"""
from __future__ import annotations

import argparse
import json
import tarfile
import time
from collections import Counter, defaultdict

from ocp import paths
from ocp.io import archive, cube


def copy_pairs():
    out = paths.INTERIM / "model_obs_pairs.csv"
    if out.exists():
        return out
    with tarfile.open(paths.PAIRS_TAR, "r|gz", bufsize=1 << 20) as tar:
        for item in tar:
            if item.name == "model_obs_pairs.csv":
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(tar.extractfile(item).read())
                return out
    raise FileNotFoundError("model_obs_pairs.csv not found in the pairs archive")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inits", nargs="*", help="only these inits (default: all)")
    args = ap.parse_args()
    t0 = time.time()
    groups = defaultdict(list)
    stats = {"zeros": defaultdict(Counter), "scope": Counter(), "files": 0}
    for f in archive.iter_tar(paths.GRID_TAR, inits=set(args.inits) if args.inits else None):
        groups[(f.var, f.scale, f.init)].append(f)
        stats["files"] += 1
        stats["scope"][f"{f.kind}|{f.scale}|{f.meta.get('sample_scope')}"] += 1
        if f.var == "prcp":
            z = stats["zeros"][f"{f.kind}_{f.scale}"]
            z.update(total=int(f.values.size), raw=f.raw_zero, clean=f.clean_zero)
        if stats["files"] % 2000 == 0:
            print(f"  {stats['files']} files, {time.time() - t0:.0f}s", flush=True)
    members = {}
    for (var, scale, init), files in sorted(groups.items()):
        c = cube.assemble(files)
        cube.save(c, paths.MODEL_CUBES)
        members[f"{var}|{scale}|{init}"] = {"fcst": int(c.fcst.shape[0]), "hcst_members": int(c.hcst.shape[1]),
                                            "hcst_years": [int(c.hcst_years[0]), int(c.hcst_years[-1]), len(c.hcst_years)]}
    stats["members"] = members
    stats["cubes"] = len(groups)
    stats["seconds"] = round(time.time() - t0, 1)
    out = paths.INTERIM / "p0_stream_stats.json"
    out.write_text(json.dumps(stats, indent=1, default=dict))
    print(f"{stats['files']} model files -> {len(groups)} cubes in {stats['seconds']} s; stats: {out}")
    print("pairs:", copy_pairs())


if __name__ == "__main__":
    main()
