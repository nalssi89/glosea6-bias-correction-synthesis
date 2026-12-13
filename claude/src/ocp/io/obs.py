"""Observation SSOT: ERA5 KST daily fields on the 0.25-degree land cells, aggregated over periods.

Temperature: period mean (°C). Precipitation: period total (mm). Aggregation sums only the days of
each period, so the result cannot depend on any other day. Dates outside `allowed` can be blanked (NaN) to prove
that a computation does not read them (§12 leakage checks).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from .. import dates as D
from ..grid.domain import Domain

SSOT_VAR = {"t15m": "t2m", "prcp": "tp"}


class ObsGrid:
    def __init__(self, daily: dict[str, np.ndarray], first_day: int, domain: Domain, source: str = ""):
        self.daily = daily                  # var -> (T, ncell) float64
        self.first_day = first_day          # day number of row 0
        self.domain = domain
        self.source = source

    @classmethod
    def load(cls, path: Path, domain: Domain | None = None) -> "ObsGrid":
        ds = xr.open_dataset(path)
        domain = domain or Domain.from_dataset(ds)
        t0 = np.datetime64(D.EPOCH.isoformat())
        first = int((ds.time.values[0].astype("datetime64[D]") - t0).astype(int))
        daily = {}
        for v, name in SSOT_VAR.items():
            arr = ds[name].values.astype(np.float64)          # (T, lat, lon)
            daily[v] = arr[:, domain.mask]
        ds.close()
        return cls(daily, first, domain, source=str(path))

    @property
    def last_day(self) -> int:
        return self.first_day + next(iter(self.daily.values())).shape[0] - 1

    def period(self, var: str, start, end) -> np.ndarray:
        """Aggregate over inclusive periods. start/end: arrays of day numbers (any shape) -> (*shape, ncell)."""
        s = np.asarray(start, dtype=np.int64) - self.first_day
        e = np.asarray(end, dtype=np.int64) - self.first_day
        if (s < 0).any() or (e >= self.daily[var].shape[0]).any():
            raise IndexError("period outside the observation record")
        a = self.daily[var]
        shape = s.shape
        s, e = s.ravel(), e.ravel()
        n = e - s + 1
        width = int(n.max()) if n.size else 0
        off = np.arange(width)
        idx = s[:, None] + off[None, :]                                   # (P, width)
        inside = off[None, :] < n[:, None]
        vals = a[np.where(inside, idx, s[:, None])]                       # (P, width, ncell)
        vals = np.where(inside[..., None], vals, 0.0)
        tot = vals.sum(axis=1)                                            # exact: only the period's days
        tot = np.where(np.isnan(tot), np.nan, tot)
        if var == "t15m":
            tot = tot / n[:, None]
        tot = tot.reshape(*shape, a.shape[1])
        return tot

    def period_str(self, var: str, start, end) -> np.ndarray:
        return self.period(var, D.days(start), D.days(end))

    def restricted(self, allowed_days: np.ndarray) -> "ObsGrid":
        """Copy with every day outside `allowed_days` set to NaN (leakage test helper)."""
        keep = np.zeros(next(iter(self.daily.values())).shape[0], bool)
        idx = np.asarray(allowed_days, dtype=np.int64) - self.first_day
        keep[idx[(idx >= 0) & (idx < keep.size)]] = True
        daily = {v: np.where(keep[:, None], a, np.nan) for v, a in self.daily.items()}
        return ObsGrid(daily, self.first_day, self.domain, self.source + " [restricted]")
