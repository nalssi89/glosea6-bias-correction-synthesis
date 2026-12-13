"""공통 채점기. 세 구현이 낸 보정 멤버(corrected_members)를 같은 관측, 같은 기준값, 같은 점수식으로 채점한다.

사용 (프로젝트 루트에서):  python final_synthesis/src/02_score.py
입력   final_synthesis/work/members/<set>/<init>/ocp_<var>_<scale>_<init>.nc   (gpt_op는 gpt/results/operational)
출력   final_synthesis/results/cases/<set>_<var>_<scale>.csv.gz   발행분·리드·영역별 점수 성분
       final_synthesis/results/cases/ref_<var>_<scale>.csv.gz     기준값(R0, R1) 점수
       final_synthesis/work/cells/*.npz                            격자별 삼분위 확률, PIT (신뢰도 진단용)

점수 성분 (격자별로 구한 뒤 cos(위도) 가중 평균)
  a  = E|X - y|           b  = E|X - X'| (공정 추정, M(M-1)로 나눔)
  e0 = E|X - C0|          e1 = E|X - C1|          (C0: R0 표본, C1: R1 표본)
  공정 CRPS = a - b/2.  혼합분포 (1-w)X + wC 의 CRPS = (1-w)a + w ac - [(1-w)^2 b + 2w(1-w) e + w^2 bc]/2.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path.cwd(); FS = ROOT / "final_synthesis"
OBSF = ROOT / "ERA5_ASOS/korea_era5_asos66_daily_1991_2026.nc"
SETS = {s: FS / "work/members" / s for s in ("claude_m1", "claude_op", "claude_k1_30", "claude_30", "gpt_m1", "gemini_m1", "gemini_op")}
SETS["gpt_op"] = ROOT / "gpt/results/operational"
PRODUCTS = [("t15m", "week"), ("t15m", "mon"), ("prcp", "week"), ("prcp", "mon")]
FVAR = {"t15m": "t2m", "prcp": "prcp"}
NORMAL = range(1991, 2021)
DELAY = 7          # 관측 지연(일). 세 구현의 운영 설정(delay_days)과 같다.


class Obs:
    def __init__(self):
        d = xr.open_dataset(OBSF)
        self.mask = d.land_mask.values > 0
        self.lat2d, self.lon2d = np.meshgrid(d.latitude.values, d.longitude.values, indexing="ij")
        lat = self.lat2d[self.mask]
        self.w = np.cos(np.deg2rad(lat))
        self.regions = {"all": np.ones(lat.size, bool), "south": d.land_mask_south.values[self.mask] > 0,
                        "north": d.land_mask_north.values[self.mask] > 0}
        ok = np.isfinite(d["t2m"].values[:, self.mask]).all(1) & np.isfinite(d["tp"].values[:, self.mask]).all(1)
        self.n = int(ok.sum()); assert ok[:self.n].all()          # 끝의 결측일(2026-11-29, 30)만 뺀다
        self.time = pd.DatetimeIndex(d.time.values[:self.n]); self.t0 = self.time[0]
        self.cs = {}
        for var, name in (("t15m", "t2m"), ("prcp", "tp")):
            x = d[name].values[:self.n][:, self.mask].astype(np.float64)
            self.cs[var] = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, 0)])
        # 추세 추정용: 육상 평균 월평균기온의 편차 (1991-2020 월 평년 대비)
        day = (self.cs["t15m"][1:] - self.cs["t15m"][:-1]) @ self.w / self.w.sum()
        s = pd.Series(day, index=self.time)
        m = s.resample("MS").mean(); cnt = s.resample("MS").count()
        m = m[cnt == m.index.days_in_month]
        base = m[(m.index.year >= 1991) & (m.index.year <= 2020)]
        self.m_anom = m - m.index.month.map(base.groupby(base.index.month).mean())
        self.m_end = self.m_anom.index + pd.offsets.MonthEnd(0)
        self.m_t = self.dec(self.m_anom.index + pd.to_timedelta(self.m_anom.index.days_in_month / 2, "D"))

    def dec(self, t):
        return np.asarray((pd.DatetimeIndex(t) - self.t0).days, float) / 365.25

    def agg(self, var, s, e):
        i = (s - self.t0).days; j = (e - self.t0).days + 1
        assert 0 <= i < j <= self.n, (s, e)
        x = self.cs[var][j] - self.cs[var][i]
        return x / (j - i) if var == "t15m" else x

    def slope(self, init):
        """발행 시점에 얻을 수 있는 관측만으로 구한 연중 공통 선형 추세 (degC/년)."""
        k = self.m_end <= init - pd.Timedelta(days=DELAY)
        return np.polyfit(self.m_t[k], self.m_anom.values[k], 1)[0]

    def clim(self, var, scale, s, e):
        """1991-2020 같은 달력 구간의 표본 [30, 403]과 각 표본의 중간 시점(십진 연)."""
        out, mid = [], []
        for y in NORMAL:
            if scale == "mon":
                a = pd.Timestamp(y, s.month, 1); b = a + pd.offsets.MonthEnd(0)
            else:
                a = pd.Timestamp(y, 3, 1) if (s.month == 2 and s.day == 29 and not pd.Timestamp(y, 1, 1).is_leap_year) \
                    else pd.Timestamp(y, s.month, s.day)
                b = a + (e - s)
            out.append(self.agg(var, a, b)); mid.append(a + (b - a) / 2)
        return np.stack(out), self.dec(mid)


def pairmean(x):
    """E|X - X'| 의 공정 추정 (서로 다른 두 멤버)."""
    m = x.shape[0]; xs = np.sort(x, 0); coef = 2.0 * np.arange(1, m + 1) - m - 1
    return 2.0 * (xs * coef[:, None]).sum(0) / (m * (m - 1))


def cross(x, c):
    return np.abs(x[:, None, :] - c[None, :, :]).mean((0, 1))


def probs(x, lo, hi):
    return (x < lo).mean(0), (x > hi).mean(0)


def rps(pbn, pan, cat, m=None):
    f1, f2 = pbn, 1.0 - pan
    r = (f1 - (cat <= 0)) ** 2 + (f2 - (cat <= 1)) ** 2
    if m is not None:
        r = r - (f1 * (1 - f1) + f2 * (1 - f2)) / (m - 1)
    return r


def pit(x, y, rng):
    m = x.shape[0]; lt = (x < y).sum(0); le = (x <= y).sum(0)
    return (lt + rng.random(y.shape) * (le - lt + 1)) / (m + 1)


def score_product(job):
    name, var, scale = job
    O = Obs(); W = O.w
    am = lambda v, r: float((v[O.regions[r]] * W[O.regions[r]]).sum() / W[O.regions[r]].sum())
    inits = sorted(p.name for p in SETS[name].iterdir() if p.name.isdigit())
    rows, refrows = [], []
    cells = {k: [] for k in ("p_bn", "p_an", "pit")}
    rcells = {k: [] for k in ("cat", "pc0_bn", "pc0_an", "pc1_bn", "pc1_an", "pit_c0", "pit_c1")}
    for init in inits:
        d = xr.open_dataset(SETS[name] / init / f"ocp_{FVAR[var]}_{scale}_{init}.nc")
        assert (d.land_mask.values > 0).tolist() == O.mask.tolist() and np.allclose(d.latitude.values, O.lat2d[:, 0])
        X = d.corrected_members.transpose("member", "lead", "latitude", "longitude").values[..., O.mask].astype(np.float64)
        X = X[~np.isnan(X).all((1, 2))]
        assert np.isfinite(X).all(), (name, init)
        vs = pd.to_datetime([str(v)[:10].replace("-", "") for v in d.valid_start.values], format="%Y%m%d")
        ve = pd.to_datetime([str(v)[:10].replace("-", "") for v in d.valid_end.values], format="%Y%m%d")
        it = pd.Timestamp(init); b = O.slope(it) if var == "t15m" else 0.0
        rng = np.random.default_rng(int(init))
        for l in range(X.shape[1]):
            x = X[:, l]; m = x.shape[0]
            lead = f"{'W' if scale == 'week' else 'M'}{l + 1:02d}"
            y = O.agg(var, vs[l], ve[l])
            c0, tmid = O.clim(var, scale, vs[l], ve[l])
            tstar = O.dec([vs[l] + (ve[l] - vs[l]) / 2])[0]
            c1 = c0 + b * (tstar - tmid)[:, None]
            lo, hi = np.quantile(c0, [1 / 3, 2 / 3], axis=0)
            cat = np.where(y < lo, 0, np.where(y > hi, 2, 1))
            a = np.abs(x - y).mean(0); bb = pairmean(x); e0 = cross(x, c0); e1 = cross(x, c1) if var == "t15m" else e0
            pbn, pan = probs(x, lo, hi); u = pit(x, y, rng)
            mean = x.mean(0); v = x.var(0, ddof=1)
            a0 = np.abs(c0 - y).mean(0); b0 = pairmean(c0); a1 = np.abs(c1 - y).mean(0); b1 = pairmean(c1)
            p0bn, p0an = probs(c0, lo, hi); p1bn, p1an = probs(c1, lo, hi)
            for k, val in (("p_bn", pbn), ("p_an", pan), ("pit", u)): cells[k].append(val.astype(np.float32))
            for k, val in (("cat", cat), ("pc0_bn", p0bn), ("pc0_an", p0an), ("pc1_bn", p1bn), ("pc1_an", p1an),
                           ("pit_c0", pit(c0, y, rng)), ("pit_c1", pit(c1, y, rng))): rcells[k].append(val.astype(np.float32))
            for r in O.regions:
                key = dict(init=int(init), lead=lead, region=r)
                rows.append(dict(key, target_start=int(vs[l].strftime("%Y%m%d")), n_members=m, a=am(a, r), b=am(bb, r), e0=am(e0, r), e1=am(e1, r),
                                 crps=am(a - bb / 2, r), crps_emp=am(a - bb / 2 * (m - 1) / m, r),
                                 rps=am(rps(pbn, pan, cat), r), rps_fair=am(rps(pbn, pan, cat, m), r),
                                 err=am(mean - y, r), sqerr=am((mean - y) ** 2, r), var=am(v, r)))
                refrows.append(dict(key, target_start=int(vs[l].strftime("%Y%m%d")), target_end=int(ve[l].strftime("%Y%m%d")),
                                    a0=am(a0, r), b0=am(b0, r), a1=am(a1, r), b1=am(b1, r),
                                    crps_r0=am(a0 - b0 / 2, r), crps_r0_emp=am(a0 - b0 / 2 * 29 / 30, r),
                                    crps_r1=am(a1 - b1 / 2, r), rps_r0=am(rps(p0bn, p0an, cat), r),
                                    rps_r1=am(rps(p1bn, p1an, cat), r), obs=am(y, r), clim=am(c0.mean(0), r),
                                    shift=float(b * (tstar - tmid.mean())), slope=float(b)))
    out = FS / "results/cases"; out.mkdir(parents=True, exist_ok=True); cdir = FS / "work/cells"; cdir.mkdir(parents=True, exist_ok=True)
    L = X.shape[1]
    pd.DataFrame(rows).to_csv(out / f"{name}_{var}_{scale}.csv.gz", index=False, float_format="%.6g")
    np.savez_compressed(cdir / f"{name}_{var}_{scale}.npz", init=np.array(inits, int),
                        **{k: np.stack(v).reshape(len(inits), L, -1) for k, v in cells.items()})
    if name == "claude_m1":      # 기준값은 구현과 무관하다. 한 번만 쓴다.
        pd.DataFrame(refrows).to_csv(out / f"ref_{var}_{scale}.csv.gz", index=False, float_format="%.6g")
        np.savez_compressed(cdir / f"ref_{var}_{scale}.npz", init=np.array(inits, int), w=O.w,
                            south=O.regions["south"], **{k: np.stack(v).reshape(len(inits), L, -1) for k, v in rcells.items()})
    return name, var, scale, len(inits), len(rows)


if __name__ == "__main__":
    jobs = [(s, v, sc) for s in (sys.argv[1:] or SETS) for v, sc in PRODUCTS]
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(score_product, jobs): print(*r, flush=True)
