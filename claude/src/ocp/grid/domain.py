"""Output domain: ERA5 0.25-degree grid (57 x 49, latitude descending) and the 403 land cells (§3.1)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Domain:
    lat: np.ndarray          # (57,) 45 -> 31
    lon: np.ndarray          # (49,) 122 -> 134
    mask: np.ndarray         # (57, 49) bool, land_mask == 1
    mask_south: np.ndarray   # (57, 49) bool
    mask_north: np.ndarray   # (57, 49) bool
    land_mask_raw: np.ndarray
    land_mask_south_raw: np.ndarray
    land_mask_north_raw: np.ndarray

    @classmethod
    def from_dataset(cls, ds) -> "Domain":
        m = ds["land_mask"].values
        s = ds["land_mask_south"].values
        n = ds["land_mask_north"].values
        dom = cls(ds.latitude.values.astype(np.float64), ds.longitude.values.astype(np.float64),
                  m == 1, s == 1, n == 1, m, s, n)
        dom.check()
        return dom

    def check(self):
        assert self.mask.sum() == 403 and self.mask_south.sum() == 178 and self.mask_north.sum() == 225
        assert np.array_equal(self.mask_south | self.mask_north, self.mask)
        assert not (self.mask_south & self.mask_north).any()

    @property
    def cell_lat(self) -> np.ndarray:
        return np.broadcast_to(self.lat[:, None], self.mask.shape)[self.mask]

    @property
    def cell_lon(self) -> np.ndarray:
        return np.broadcast_to(self.lon[None, :], self.mask.shape)[self.mask]

    @property
    def ncell(self) -> int:
        return int(self.mask.sum())

    @property
    def weights(self) -> np.ndarray:
        """cos(latitude) area weights of the 403 cells (not normalised)."""
        return np.cos(np.deg2rad(self.cell_lat))

    @property
    def south(self) -> np.ndarray:
        """Boolean over the 403 cells."""
        return self.mask_south[self.mask]

    @property
    def north(self) -> np.ndarray:
        return self.mask_north[self.mask]

    def regions(self) -> dict[str, np.ndarray]:
        return {"all": np.ones(self.ncell, bool), "south": self.south, "north": self.north}

    def area_mean(self, x: np.ndarray, region: str = "all") -> np.ndarray:
        """Area-weighted mean over the last axis (cells)."""
        sel = self.regions()[region]
        w = self.weights[sel]
        return (x[..., sel] * w).sum(-1) / w.sum()

    def to_full(self, x: np.ndarray) -> np.ndarray:
        """(..., 403) -> (..., 57, 49) with NaN outside the mask."""
        out = np.full(x.shape[:-1] + self.mask.shape, np.nan, dtype=np.float32)
        out[..., self.mask] = x
        return out
