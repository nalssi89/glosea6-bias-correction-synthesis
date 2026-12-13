"""ACC(편차 상관)와 10–90% 범위 적중률의 격자별 성분을 원시(RAW)와 최종 설정 예측에서 만든다.

사용 (프로젝트 루트에서):  gemini/.venv/bin/python final_synthesis/src/02c_acc.py
입력   원시: gemini/data/interim/cubes/g1_<var>_<scale>_fcst.npy (02b_raw.py와 같다)
       최종: config/final_method.yaml이 정한 멤버 묶음(synth.selection의 base). 강수 주별은 results/mix_weights.csv의 혼합 가중
       관측·평년: ERA5 (02_score.Obs), 목표 기간: results/cases/ref_<var>_<scale>.csv.gz
출력   final_synthesis/work/cells/acc_<raw|final>_<var>_<scale>.npz
         fa  앙상블 평균 편차 = 앙상블 평균 − 1991–2020 같은 달력 구간 관측 평균   [발행분, 리드, 403]
         oa  관측 편차 = 관측 − 같은 평년 평균
         hit 관측이 예측 분포의 10–90 백분위 범위(양끝 포함) 안에 들면 1
정의
  - 앙상블 평균은 보정 멤버(강수 주별은 혼합 전 M1 멤버)의 평균이다. 평년 혼합은 확률에만 쓰므로 ACC에는 넣지 않는다.
  - 10–90 범위: 원시·M1은 멤버의 경험 분위수(numpy 선형 보간). 강수 주별 최종은 혼합분포((1−w)·멤버 + w·평년 30년)의 가중 분위수다.
  - 강수가 0인 격자에서 분위수 두 개와 관측이 모두 0이면 적중으로 센다.
"""
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path.cwd(); FS = ROOT / "final_synthesis"; CUBES = ROOT / "gemini/data/interim/cubes"
sys.path.insert(0, str(FS / "src"))
import synth  # noqa: E402

spec = importlib.util.spec_from_file_location("score", FS / "src/02_score.py"); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
Q = (0.1, 0.9)


def wquant(x, wx, c, wc, q):
    """멤버 x[m, n](각 가중 wx)와 평년 c[k, n](각 가중 wc)를 합친 분포의 분위수 (계단 CDF의 역함수)."""
    v = np.concatenate([x, c]); w = np.concatenate([np.full(x.shape[0], wx), np.full(c.shape[0], wc)])
    o = np.argsort(v, 0); vs = np.take_along_axis(v, o, 0); cw = np.cumsum(w[o], 0)
    return np.stack([vs[(cw < qq - 1e-12).sum(0), np.arange(v.shape[1])] for qq in q])


def members(form, var, scale, sel):
    """발행분마다 [멤버, 리드, 403]을 내는 생성기."""
    if form == "raw":
        cube = np.load(CUBES / f"g1_{var}_{scale}_fcst.npy", mmap_mode="r")
        meta = pd.read_parquet(CUBES / f"meta_{var}_{scale}_fcst.parquet")
        for init in sorted(meta.init.unique()):
            yield int(init), np.asarray(cube[np.flatnonzero(meta.init.values == init)], np.float64)
    else:
        root = S.SETS[sel["base"]]; O = S.Obs()
        for init in sorted(p.name for p in root.iterdir() if p.name.isdigit()):
            d = xr.open_dataset(root / init / f"ocp_{S.FVAR[var]}_{scale}_{init}.nc")
            X = d.corrected_members.transpose("member", "lead", "latitude", "longitude").values[..., O.mask].astype(np.float64)
            yield int(init), X[~np.isnan(X).all((1, 2))]


def run(job):
    form, var, scale = job; p = f"{var}_{scale}"
    O = S.Obs(); sel = synth.selection()[p]
    ref = pd.read_csv(FS / f"results/cases/ref_{var}_{scale}.csv.gz"); ref = ref[ref.region == "all"].set_index(["init", "lead"])
    mix = form == "final" and sel["mix"]
    if mix:
        W = pd.read_csv(FS / "results/mix_weights.csv"); W = W[W["product"] == p].set_index(["init", "lead"])["w"]
    out = {k: [] for k in ("fa", "oa", "hit")}; inits = []
    for init, X in members(form, var, scale, sel):
        assert np.isfinite(X).all(), (form, p, init)
        inits.append(init)
        for l in range(X.shape[1]):
            lead = f"{'W' if scale == 'week' else 'M'}{l + 1:02d}"; rr = ref.loc[(init, lead)]
            vs, ve = pd.Timestamp(str(int(rr.target_start))), pd.Timestamp(str(int(rr.target_end)))
            y = O.agg(var, vs, ve); c0, _ = O.clim(var, scale, vs, ve); cm = c0.mean(0); x = X[:, l]
            if mix:
                w = float(W.loc[(init, lead)]); lo, hi = wquant(x, (1 - w) / x.shape[0], c0, w / c0.shape[0], Q)
            else:
                lo, hi = np.quantile(x, Q, axis=0)
            out["fa"].append(x.mean(0) - cm); out["oa"].append(y - cm); out["hit"].append((y >= lo) & (y <= hi))
    L = X.shape[1]; n = len(inits)
    assert inits == sorted(ref.index.get_level_values(0).unique().tolist())
    np.savez_compressed(FS / f"work/cells/acc_{form}_{var}_{scale}.npz", init=np.array(inits),
                        **{k: np.stack(v).reshape(n, L, -1).astype(np.float32) for k, v in out.items()})
    return form, p, n


if __name__ == "__main__":
    jobs = [(f, v, s) for f in ("raw", "final") for v, s in synth.PRODUCTS]
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(run, jobs): print(*r, flush=True)
