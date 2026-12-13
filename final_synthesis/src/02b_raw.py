"""GloSea6 원시 예측(RAW, M0)을 공통 채점기로 채점한다. 보정 결과와 같은 관측, 같은 기준값, 같은 점수식이다.

사용 (프로젝트 루트에서):  gemini/.venv/bin/python final_synthesis/src/02b_raw.py
입력   gemini/data/interim/cubes/g1_<var>_<scale>_fcst.npy, meta_<var>_<scale>_fcst.parquet
         Gemini P0(scripts/run_p0.py)가 만든 FCST 원시 멤버. 원격자(N216)를 403 육상격자로 쌍선형 보간했고
         기온은 °C, 강수는 기간 누적 mm로 바꿨다. 10^-20 수준의 잡음 양수는 0으로 처리돼 있다. 보정은 하지 않았다.
       final_synthesis/results/cases/ref_<var>_<scale>.csv.gz   목표 기간 (02_score.py 산출)
출력   final_synthesis/results/cases/raw_<var>_<scale>.csv.gz    02_score.py와 같은 열
       final_synthesis/work/cells/raw_<var>_<scale>.npz           격자별 삼분위 확률, PIT
"""
import importlib.util
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd(); FS = ROOT / "final_synthesis"; CUBES = ROOT / "gemini/data/interim/cubes"; GRID = ROOT / "gemini/data/interim/grid/grid_meta.npz"
spec = importlib.util.spec_from_file_location("score", FS / "src/02_score.py"); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)


def score_raw(job):
    var, scale = job
    O = S.Obs(); W = O.w
    g = np.load(GRID)
    assert (g["land_mask"] > 0).tolist() == O.mask.tolist()
    r, c = np.nonzero(O.mask); assert (g["land_rows"] == r).all() and (g["land_cols"] == c).all()     # 같은 403격자 순서
    am = lambda v, k: float((v[O.regions[k]] * W[O.regions[k]]).sum() / W[O.regions[k]].sum())
    cube = np.load(CUBES / f"g1_{var}_{scale}_fcst.npy", mmap_mode="r")
    meta = pd.read_parquet(CUBES / f"meta_{var}_{scale}_fcst.parquet")
    ref = pd.read_csv(FS / f"results/cases/ref_{var}_{scale}.csv.gz"); ref = ref[ref.region == "all"].set_index(["init", "lead"])
    rows = []; cells = {k: [] for k in ("p_bn", "p_an", "pit")}
    inits = sorted(meta.init.unique())
    for init in inits:
        ix = np.flatnonzero(meta.init.values == init)
        X = np.asarray(cube[ix], np.float64)                      # [member, lead, 403]
        assert np.isfinite(X).all() and len(ix) == meta.n_members.values[ix[0]], init
        it = pd.Timestamp(str(init)); b = O.slope(it) if var == "t15m" else 0.0
        rng = np.random.default_rng(int(init))
        for l in range(X.shape[1]):
            x = X[:, l]; m = x.shape[0]; lead = f"{'W' if scale == 'week' else 'M'}{l + 1:02d}"
            rr = ref.loc[(int(init), lead)]
            vs = pd.Timestamp(str(int(rr.target_start))); ve = pd.Timestamp(str(int(rr.target_end)))
            y = O.agg(var, vs, ve); c0, tmid = O.clim(var, scale, vs, ve)
            tstar = O.dec([vs + (ve - vs) / 2])[0]; c1 = c0 + b * (tstar - tmid)[:, None]
            lo, hi = np.quantile(c0, [1 / 3, 2 / 3], axis=0); cat = np.where(y < lo, 0, np.where(y > hi, 2, 1))
            a = np.abs(x - y).mean(0); bb = S.pairmean(x); e0 = S.cross(x, c0); e1 = S.cross(x, c1) if var == "t15m" else e0
            pbn, pan = S.probs(x, lo, hi); u = S.pit(x, y, rng); mean = x.mean(0); v = x.var(0, ddof=1)
            for k, val in (("p_bn", pbn), ("p_an", pan), ("pit", u)): cells[k].append(val.astype(np.float32))
            for k in O.regions:
                rows.append(dict(init=int(init), lead=lead, region=k, target_start=int(vs.strftime("%Y%m%d")), n_members=m,
                                 a=am(a, k), b=am(bb, k), e0=am(e0, k), e1=am(e1, k), crps=am(a - bb / 2, k), crps_emp=am(a - bb / 2 * (m - 1) / m, k),
                                 rps=am(S.rps(pbn, pan, cat), k), rps_fair=am(S.rps(pbn, pan, cat, m), k),
                                 err=am(mean - y, k), sqerr=am((mean - y) ** 2, k), var=am(v, k)))
    L = X.shape[1]
    pd.DataFrame(rows).to_csv(FS / f"results/cases/raw_{var}_{scale}.csv.gz", index=False, float_format="%.6g")
    np.savez_compressed(FS / f"work/cells/raw_{var}_{scale}.npz", init=np.array(inits, int),
                        **{k: np.stack(v).reshape(len(inits), L, -1) for k, v in cells.items()})
    return var, scale, len(inits), len(rows)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(score_raw, S.PRODUCTS): print(*r, flush=True)
