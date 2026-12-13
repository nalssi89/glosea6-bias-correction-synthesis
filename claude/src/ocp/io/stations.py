"""ASOS stations for tracks S and R and the independent check (§3.2–3.4).

- Precipitation flag 1 (raw -9) -> 0 mm, flag -1 (no record) -> missing (§3.4).
- KMA regional mean: daily mean over the 62 inland stations when at least 50 are valid, else missing;
  a period with any missing day is dropped (§3.4).
- Model values at stations: nearest native grid point (§3.4, continuity with Pre_Task); the regional mean
  of the model is the mean over the 62 station values ("regional mean, then correct").
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr

from .. import dates as D
from .obs import ObsGrid

INLAND = "내륙62"
JEJU = "제주4"
MIN_STATIONS = 50


@dataclass
class PointDomain:
    """A domain of points with equal weights (one region)."""
    cell_lat: np.ndarray
    cell_lon: np.ndarray
    region_names: tuple = ("all",)

    @property
    def ncell(self) -> int:
        return len(self.cell_lat)

    @property
    def weights(self):
        return np.ones(self.ncell)

    def regions(self):
        return {"all": np.ones(self.ncell, bool)}

    def area_mean(self, x, region="all"):
        return x.mean(-1)


class PointMap:
    """Linear map from the native model grid to points: (..., ny, nx) -> (..., n)."""

    def __init__(self, W: np.ndarray):
        self.W = W

    def __call__(self, field):
        flat = field.reshape(field.shape[:-2] + (-1,))
        return flat @ self.W.T

    @classmethod
    def nearest(cls, src_lat, src_lon, lat, lon, mean=False):
        src_lat, src_lon = np.asarray(src_lat, float), np.asarray(src_lon, float)
        W = np.zeros((len(lat), src_lat.size * src_lon.size))
        for k, (a, b) in enumerate(zip(lat, lon)):
            i = int(np.argmin(np.abs(src_lat - a)))
            j = int(np.argmin(np.abs(src_lon - b)))
            W[k, i * src_lon.size + j] = 1.0
        if mean:
            W = W.mean(0, keepdims=True)
        return cls(W)


class Stations:
    def __init__(self, path):
        ds = xr.open_dataset(path)
        t0 = np.datetime64(D.EPOCH.isoformat())
        self.first_day = int((ds.time.values[0].astype("datetime64[D]") - t0).astype(int))
        self.ids = ds.station.values
        self.group = ds.stn_group.values.astype(str)
        self.lat = ds.stn_lat.values
        self.lon = ds.stn_lon.values
        self.name = ds.stn_name.values.astype(str)
        tm = ds.stn_tmean.values.astype(np.float64)
        pr = ds.stn_prcp.values.astype(np.float64)
        flag = ds.stn_prcp_flag.values
        pr = np.where(flag == 1, 0.0, np.where(flag == -1, np.nan, pr))
        self.daily = {"t15m": tm, "prcp": pr}
        ds.close()

    def sel(self, group: str) -> np.ndarray:
        return self.group == group

    def kma_mean(self) -> ObsGrid:
        """Daily KMA regional mean of the 62 inland stations as a one-point ObsGrid."""
        sel = self.sel(INLAND)
        daily = {}
        for v, a in self.daily.items():
            x = a[:, sel]
            n = np.isfinite(x).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                m = np.where(n >= MIN_STATIONS, np.where(np.isfinite(x), x, 0.0).sum(1) / np.maximum(n, 1), np.nan)
            daily[v] = m[:, None]
        dom = PointDomain(np.array([self.lat[sel].mean()]), np.array([self.lon[sel].mean()]))
        return ObsGrid(daily, self.first_day, dom, source="ASOS KMA62 regional mean")

    def points(self, sel: np.ndarray) -> ObsGrid:
        dom = PointDomain(self.lat[sel], self.lon[sel])
        return ObsGrid({v: a[:, sel] for v, a in self.daily.items()}, self.first_day, dom, source="ASOS stations")
