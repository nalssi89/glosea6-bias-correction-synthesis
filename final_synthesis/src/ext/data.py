"""확장 실험의 입력 자료. Gemini가 만든 G1 큐브(원격자를 403 육상 격자로 쌍선형 보간)와 ERA5 관측을 쓴다.

이 큐브로 다시 만든 M1 멤버는 최종 설정의 멤버(claude_m1, gpt_op)와 정렬값까지 같다 (10_ext_run.py --check).
학습 연수: 기온·강수 주별은 30년 과거재현이 있는 발행분(extended30)만 1993-2022, 나머지는 1993-2016. 월별은 항상 1993-2016.
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path: sys.path.insert(0, str(SRC))
S2 = importlib.import_module("02_score")
ROOT = SRC.parents[1]; CUBE = ROOT / "gemini/data/interim/cubes"; PERIODS = ROOT / "gemini/data/interim/periods.parquet"
YEAR0 = 1993


def train_years(var, scale, regime):
    return 30 if (scale == "week" and regime == "extended30") else 24


class ProductData:
    def __init__(self, var, scale, obs=None):
        self.var, self.scale = var, scale
        k = f"{var}_{scale}"
        self.mh = pd.read_parquet(CUBE / f"meta_{k}_hcst.parquet"); self.H = np.load(CUBE / f"g1_{k}_hcst.npy", mmap_mode="r")
        self.mf = pd.read_parquet(CUBE / f"meta_{k}_fcst.parquet"); self.F = np.load(CUBE / f"g1_{k}_fcst.npy", mmap_mode="r")
        self.L = self.H.shape[1]
        p = pd.read_parquet(PERIODS); p = p[p.scale == scale]
        self.ph = {(r.init, int(r.source_year), int(r.lead_idx)): (r.valid_start, r.valid_end) for r in p[p.kind == "HCST"].itertuples()}
        self.pf = {(r.init, int(r.lead_idx)): (r.valid_start, r.valid_end) for r in p[p.kind == "FCST"].itertuples()}
        self.inits = sorted(self.mf.init.unique()); self.regime = self.mf.groupby("init").regime.first().to_dict()
        self.hrows = self.mh.groupby("init").indices; self.frows = self.mf.groupby("init").indices
        self.O = obs or S2.Obs()
        self.w = self.O.w

    def hindcast(self, init):
        """학습 과거재현 H[Y, n_h, L, G], 관측 o[Y, L, G], 연도 목록."""
        Y = train_years(self.var, self.scale, self.regime[init])
        ih = self.hrows[init]; sy = self.mh.source_year.values[ih]
        years = np.arange(YEAR0, YEAR0 + Y)
        assert set(years) <= set(sy), (init, Y)
        H = np.stack([np.asarray(self.H[np.sort(ih[sy == y])], np.float64) for y in years])      # [Y, n_h, L, G]
        o = np.empty((Y, self.L, H.shape[-1]))
        for a, y in enumerate(years):
            for l in range(self.L):
                vs, ve = self.ph[(init, int(y), l)]
                o[a, l] = self.O.agg(self.var, pd.Timestamp(vs), pd.Timestamp(ve))
        return H, o, years

    def realtime(self, init):
        """실예측 F[M, L, G]와 목표 기간, 관측 y[L, G], 평년 표본 C0, C1 [30, L, G], 평년 임계값."""
        F = np.asarray(self.F[np.sort(self.frows[init])], np.float64)
        it = pd.Timestamp(init); b = self.O.slope(it) if self.var == "t15m" else 0.0
        y, c0, c1, vs_, ve_ = [], [], [], [], []
        for l in range(self.L):
            vs, ve = (pd.Timestamp(x) for x in self.pf[(init, l)])
            y.append(self.O.agg(self.var, vs, ve))
            c, tmid = self.O.clim(self.var, self.scale, vs, ve)
            tstar = self.O.dec([vs + (ve - vs) / 2])[0]
            c0.append(c); c1.append(c + b * (tstar - tmid)[:, None]); vs_.append(vs); ve_.append(ve)
        c0 = np.stack(c0, 1); c1 = np.stack(c1, 1)
        return dict(F=F, y=np.stack(y), c0=c0, c1=c1, vs=vs_, ve=ve_, slope=b)

    def neighbours(self, init, max_lag=14):
        """같은 체제의 직전 발행분 (발행일 차이 7, 14일). 반환 [(init, 날짜 차이)]."""
        t = pd.Timestamp(init); out = []
        for d in range(7, max_lag + 1, 7):
            n = (t - pd.Timedelta(days=d)).strftime("%Y%m%d")
            if n in self.regime and self.regime[n] == self.regime[init]: out.append((n, d))
        return out
