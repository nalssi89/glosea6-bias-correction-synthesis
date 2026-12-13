"""Observation SSOT loader and exact period aggregator (ERA5 403-grid, G2 871-cell, ASOS 66 & KMA62)."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy import sparse

from ocp.clim.calendar import clim_calendar_intervals, parse_ymd
from ocp.grid.geometry import GridGeometry


@dataclass
class DailyObsStore:
    origin: dt.date
    n_days: int
    # ERA5 403 land grids: shape (n_days, 403)
    era5_t2m_land: np.ndarray
    era5_tp_land: np.ndarray
    # ERA5 G2 107 native-cell area-averaged series: shape (n_days, 107)
    era5_t2m_g2: np.ndarray
    era5_tp_g2: np.ndarray
    # ASOS 66 stations: shape (n_days, 66)
    asos_stations: np.ndarray
    asos_names: list[str]
    asos_groups: list[str]
    asos_is_kma62: np.ndarray
    asos_tmean: np.ndarray       # NaN for missing
    asos_prcp: np.ndarray        # flag==1 -> 0.0, flag==-1 -> NaN
    asos_prcp_flag: np.ndarray
    # Precomputed cumulative sums for O(1) ERA5 aggregation (length n_days+1)
    _cs_t2m_land: np.ndarray
    _cs_tp_land: np.ndarray
    _cs_valid_land: np.ndarray
    _cs_t2m_g2: np.ndarray
    _cs_tp_g2: np.ndarray
    _cs_valid_g2: np.ndarray

    def day_idx(self, d: dt.date) -> int:
        idx = (d - self.origin).days
        if idx < 0 or idx >= self.n_days:
            raise IndexError(f"Date {d} out of SSOT range [{self.origin}, +{self.n_days - 1}d]")
        return idx

    def period_era5_land(self, var: str, start: dt.date, end: dt.date) -> np.ndarray:
        """Exact ERA5 period aggregate over 403 land grids: mean (°C) for t15m, sum (mm) for prcp.

        Requires 100% finite days in [start, end] (§3.4).
        """
        i0 = self.day_idx(start)
        i1 = self.day_idx(end) + 1
        nd = i1 - i0
        valid_cnt = self._cs_valid_land[i1] - self._cs_valid_land[i0]
        if not np.all(valid_cnt == nd):
            return np.full(self.era5_t2m_land.shape[1], np.nan, dtype=np.float64)
        if var == "t15m":
            return (self._cs_t2m_land[i1] - self._cs_t2m_land[i0]) / nd
        elif var == "prcp":
            return self._cs_tp_land[i1] - self._cs_tp_land[i0]
        raise ValueError(f"Unknown var: {var}")

    def period_era5_g2(self, var: str, start: dt.date, end: dt.date) -> np.ndarray:
        """Exact ERA5 period aggregate over 107 active native GloSea6 cells (G2 path)."""
        i0 = self.day_idx(start)
        i1 = self.day_idx(end) + 1
        nd = i1 - i0
        valid_cnt = self._cs_valid_g2[i1] - self._cs_valid_g2[i0]
        if not np.all(valid_cnt == nd):
            return np.full(self.era5_t2m_g2.shape[1], np.nan, dtype=np.float64)
        if var == "t15m":
            return (self._cs_t2m_g2[i1] - self._cs_t2m_g2[i0]) / nd
        elif var == "prcp":
            return self._cs_tp_g2[i1] - self._cs_tp_g2[i0]
        raise ValueError(f"Unknown var: {var}")

    def period_asos_stations(self, var: str, scale: str, start: dt.date, end: dt.date) -> np.ndarray:
        """Station-level ASOS aggregate (66 stations) following §3.4 missing rules."""
        i0 = self.day_idx(start)
        i1 = self.day_idx(end) + 1
        if var == "t15m":
            sub = self.asos_tmean[i0:i1]
            miss = np.isnan(sub).sum(axis=0)
            max_miss = 1 if scale == "week" else 3
            with np.errstate(invalid="ignore"):
                val = np.nanmean(sub, axis=0)
            val = np.where(miss <= max_miss, val, np.nan)
            return val
        elif var == "prcp":
            sub = self.asos_prcp[i0:i1]
            miss = np.isnan(sub).sum(axis=0)
            val = np.where(miss == 0, np.nansum(sub, axis=0), np.nan)
            return val
        raise ValueError(f"Unknown var: {var}")

    def period_asos_kma62(self, var: str, start: dt.date, end: dt.date, min_stations: int = 50) -> float:
        """KMA 62-station daily-area-mean period aggregate following §3.4 rules."""
        i0 = self.day_idx(start)
        i1 = self.day_idx(end) + 1
        arr = self.asos_tmean if var == "t15m" else self.asos_prcp
        sub = arr[i0:i1, self.asos_is_kma62]
        daily_valid = np.sum(~np.isnan(sub), axis=1)
        if np.any(daily_valid < min_stations):
            return float("nan")
        daily_mean = np.nanmean(sub, axis=1)
        if var == "t15m":
            return float(np.mean(daily_mean))
        return float(np.sum(daily_mean))

    def clim_samples_era5_land(
        self,
        var: str,
        valid_start: dt.date,
        scale: str,
        clim_years: tuple[int, int] = (1991, 2020),
        exclude_intervals: list[tuple[dt.date, dt.date]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[dt.date, dt.date]]]:
        """Return (years, samples (N_clim, 403), used_intervals)."""
        intervals = clim_calendar_intervals(valid_start, scale, clim_years, exclude_intervals)
        yrs = np.array([yr for yr, _, _ in intervals], dtype=np.int32)
        vals = np.stack([self.period_era5_land(var, s, e) for _, s, e in intervals], axis=0)
        return yrs, vals, [(s, e) for _, s, e in intervals]

    def clim_samples_era5_g2(
        self,
        var: str,
        valid_start: dt.date,
        scale: str,
        clim_years: tuple[int, int] = (1991, 2020),
        exclude_intervals: list[tuple[dt.date, dt.date]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        intervals = clim_calendar_intervals(valid_start, scale, clim_years, exclude_intervals)
        yrs = np.array([yr for yr, _, _ in intervals], dtype=np.int32)
        vals = np.stack([self.period_era5_g2(var, s, e) for _, s, e in intervals], axis=0)
        return yrs, vals

    def clim_samples_asos_kma62(
        self,
        var: str,
        valid_start: dt.date,
        scale: str,
        clim_years: tuple[int, int] = (1991, 2020),
        exclude_intervals: list[tuple[dt.date, dt.date]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        intervals = clim_calendar_intervals(valid_start, scale, clim_years, exclude_intervals)
        yrs = np.array([yr for yr, _, _ in intervals], dtype=np.int32)
        vals = np.array([self.period_asos_kma62(var, s, e) for _, s, e in intervals], dtype=np.float64)
        return yrs, vals

    def clim_samples_asos_stations(
        self,
        var: str,
        valid_start: dt.date,
        scale: str,
        clim_years: tuple[int, int] = (1991, 2020),
        exclude_intervals: list[tuple[dt.date, dt.date]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        intervals = clim_calendar_intervals(valid_start, scale, clim_years, exclude_intervals)
        yrs = np.array([yr for yr, _, _ in intervals], dtype=np.int32)
        vals = np.stack([self.period_asos_stations(var, scale, s, e) for _, s, e in intervals], axis=0)
        return yrs, vals


def _build_cumsum(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(arr)
    clean = np.where(finite, arr, 0.0)
    cs = np.zeros((arr.shape[0] + 1, arr.shape[1]), dtype=np.float64)
    np.cumsum(clean, axis=0, out=cs[1:])
    cs_v = np.zeros((arr.shape[0] + 1, arr.shape[1]), dtype=np.int32)
    np.cumsum(finite.astype(np.int32), axis=0, out=cs_v[1:])
    return cs, cs_v


def load_daily_obs_store(
    obs_ssot_nc: str | Path,
    geom: GridGeometry,
    W_g2_obs: sparse.csr_matrix | None = None,
) -> DailyObsStore:
    """Load SSOT NetCDF into fast in-memory DailyObsStore."""
    with nc.Dataset(obs_ssot_nc) as ds:
        n_days = len(ds.dimensions["time"])
        # ERA5 full grid -> land 403 and optional G2 107
        t2m_full = np.asarray(ds["t2m"][:].filled(np.nan), dtype=np.float64)
        tp_full = np.asarray(ds["tp"][:].filled(np.nan), dtype=np.float64)

        era5_t2m_land = t2m_full[:, geom.land_mask]
        era5_tp_land = tp_full[:, geom.land_mask]

        if W_g2_obs is not None:
            # Project (n_days, 57*49) -> (n_days, 107) preserving NaN rows (last 2 days 2026-11-29/30)
            used_cols = np.nonzero(np.asarray(W_g2_obs.sum(axis=0)).ravel() > 0)[0]
            W_sub = W_g2_obs[:, used_cols].tocsr()
            t2m_sub = t2m_full.reshape(n_days, -1)[:, used_cols]
            tp_sub = tp_full.reshape(n_days, -1)[:, used_cols]
            t2m_valid_day = np.all(np.isfinite(t2m_sub), axis=1)
            tp_valid_day = np.all(np.isfinite(tp_sub), axis=1)
            era5_t2m_g2 = np.full((n_days, W_g2_obs.shape[0]), np.nan, dtype=np.float64)
            era5_tp_g2 = np.full((n_days, W_g2_obs.shape[0]), np.nan, dtype=np.float64)
            era5_t2m_g2[t2m_valid_day] = t2m_sub[t2m_valid_day] @ W_sub.T.toarray()
            era5_tp_g2[tp_valid_day] = tp_sub[tp_valid_day] @ W_sub.T.toarray()
        else:
            era5_t2m_g2 = np.empty((n_days, 0), dtype=np.float64)
            era5_tp_g2 = np.empty((n_days, 0), dtype=np.float64)

        stns = np.asarray(ds["station"][:], dtype=np.int32)
        names = [str(s) for s in ds["stn_name"][:]]
        groups = [str(s) for s in ds["stn_group"][:]]
        is_kma62 = np.array([g == "내륙62" for g in groups], dtype=bool)
        assert int(is_kma62.sum()) == 62

        asos_tmean = np.asarray(ds["stn_tmean"][:].filled(np.nan), dtype=np.float64)
        asos_prcp = np.asarray(ds["stn_prcp"][:].filled(np.nan), dtype=np.float64)
        asos_flag = np.asarray(ds["stn_prcp_flag"][:], dtype=np.int8)
        # Enforce §3.4 flag rules explicitly: 1 -> 0 mm, -1 -> NaN
        asos_prcp = np.where(asos_flag == 1, 0.0, asos_prcp)
        asos_prcp = np.where(asos_flag == -1, np.nan, asos_prcp)

    cs_t2m_l, cs_v_t2m_l = _build_cumsum(era5_t2m_land)
    cs_tp_l, cs_v_tp_l = _build_cumsum(era5_tp_land)
    assert np.array_equal(cs_v_t2m_l, cs_v_tp_l)

    if era5_t2m_g2.shape[1] > 0:
        cs_t2m_g2, cs_v_g2 = _build_cumsum(era5_t2m_g2)
        cs_tp_g2, _ = _build_cumsum(era5_tp_g2)
    else:
        cs_t2m_g2 = np.zeros((n_days + 1, 0), dtype=np.float64)
        cs_tp_g2 = np.zeros((n_days + 1, 0), dtype=np.float64)
        cs_v_g2 = np.zeros((n_days + 1, 0), dtype=np.int32)

    return DailyObsStore(
        origin=dt.date(1991, 1, 1),
        n_days=n_days,
        era5_t2m_land=era5_t2m_land,
        era5_tp_land=era5_tp_land,
        era5_t2m_g2=era5_t2m_g2,
        era5_tp_g2=era5_tp_g2,
        asos_stations=stns,
        asos_names=names,
        asos_groups=groups,
        asos_is_kma62=is_kma62,
        asos_tmean=asos_tmean,
        asos_prcp=asos_prcp,
        asos_prcp_flag=asos_flag,
        _cs_t2m_land=cs_t2m_l,
        _cs_tp_land=cs_tp_l,
        _cs_valid_land=cs_v_t2m_l,
        _cs_t2m_g2=cs_t2m_g2,
        _cs_tp_g2=cs_tp_g2,
        _cs_valid_g2=cs_v_g2,
    )


def verify_and_export_obs_periods(
    obs_store: DailyObsStore,
    periods_df: pd.DataFrame,
    out_dir: str | Path,
) -> dict[str, object]:
    """Verify zero missing ERA5 values over all unique forecast/hindcast periods (§8.2 criterion 6)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary: dict[str, object] = {}
    for scale in ("week", "mon"):
        sub = periods_df.loc[periods_df["scale"] == scale, ["valid_start", "valid_end"]].drop_duplicates().sort_values(
            ["valid_start", "valid_end"]
        )
        starts = sub["valid_start"].tolist()
        ends = sub["valid_end"].tolist()
        n_p = len(starts)

        t2m_l = np.empty((n_p, obs_store.era5_t2m_land.shape[1]), dtype=np.float32)
        tp_l = np.empty((n_p, obs_store.era5_tp_land.shape[1]), dtype=np.float32)
        t2m_g2 = np.empty((n_p, obs_store.era5_t2m_g2.shape[1]), dtype=np.float32)
        tp_g2 = np.empty((n_p, obs_store.era5_tp_g2.shape[1]), dtype=np.float32)
        kma62_t = np.empty(n_p, dtype=np.float64)
        kma62_p = np.empty(n_p, dtype=np.float64)
        stn_t = np.empty((n_p, len(obs_store.asos_stations)), dtype=np.float32)
        stn_p = np.empty((n_p, len(obs_store.asos_stations)), dtype=np.float32)

        for idx, (s_str, e_str) in enumerate(zip(starts, ends)):
            sd, ed = parse_ymd(s_str), parse_ymd(e_str)
            t2m_l[idx] = obs_store.period_era5_land("t15m", sd, ed)
            tp_l[idx] = obs_store.period_era5_land("prcp", sd, ed)
            t2m_g2[idx] = obs_store.period_era5_g2("t15m", sd, ed)
            tp_g2[idx] = obs_store.period_era5_g2("prcp", sd, ed)
            kma62_t[idx] = obs_store.period_asos_kma62("t15m", sd, ed)
            kma62_p[idx] = obs_store.period_asos_kma62("prcp", sd, ed)
            stn_t[idx] = obs_store.period_asos_stations("t15m", scale, sd, ed)
            stn_p[idx] = obs_store.period_asos_stations("prcp", scale, sd, ed)

        assert np.isfinite(t2m_l).all(), f"NaN in ERA5 land t2m ({scale})"
        assert np.isfinite(tp_l).all(), f"NaN in ERA5 land tp ({scale})"
        assert np.isfinite(t2m_g2).all(), f"NaN in ERA5 G2 t2m ({scale})"
        assert np.isfinite(tp_g2).all(), f"NaN in ERA5 G2 tp ({scale})"
        assert (tp_l >= 0).all() and (tp_g2 >= 0).all()

        np.savez_compressed(
            out / f"obs_periods_{scale}.npz",
            valid_start=np.array(starts),
            valid_end=np.array(ends),
            era5_t2m_land=t2m_l,
            era5_tp_land=tp_l,
            era5_t2m_g2=t2m_g2,
            era5_tp_g2=tp_g2,
            asos_kma62_t15m=kma62_t,
            asos_kma62_prcp=kma62_p,
            asos_stn_t15m=stn_t,
            asos_stn_prcp=stn_p,
        )
        summary[scale] = {
            "n_unique_periods": n_p,
            "era5_land_missing": 0,
            "era5_g2_missing": 0,
            "asos_kma62_t15m_missing": int(np.isnan(kma62_t).sum()),
            "asos_kma62_prcp_missing": int(np.isnan(kma62_p).sum()),
        }
    return summary
