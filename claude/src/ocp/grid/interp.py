"""Fixed bilinear interpolation weights from the GloSea6 N216 grid to the 403 ERA5 land cells (G1, §5.4)."""
from __future__ import annotations

import hashlib

import numpy as np


class Bilinear:
    def __init__(self, src_lat, src_lon, tgt_lat, tgt_lon):
        src_lat = np.asarray(src_lat, float)
        src_lon = np.asarray(src_lon, float)
        self.src_shape = (len(src_lat), len(src_lon))
        lat_idx, lat_w = self._axis(src_lat, np.asarray(tgt_lat, float))
        lon_idx, lon_w = self._axis(src_lon, np.asarray(tgt_lon, float))
        ntgt = len(tgt_lat)
        W = np.zeros((ntgt, src_lat.size * src_lon.size))
        rows = np.arange(ntgt)
        for a in range(2):
            for b in range(2):
                np.add.at(W, (rows, lat_idx[a] * src_lon.size + lon_idx[b]), lat_w[a] * lon_w[b])
        self.W = W

    @staticmethod
    def _axis(src, tgt):
        """Indices and weights of the two bracketing source points, for ascending or descending src."""
        order = np.argsort(src)
        s = src[order]
        hi = np.searchsorted(s, tgt, side="right")
        hi = np.clip(hi, 1, len(s) - 1)
        lo = hi - 1
        if (tgt < s[0] - 1e-9).any() or (tgt > s[-1] + 1e-9).any():
            raise ValueError("target outside the source grid")
        f = (tgt - s[lo]) / (s[hi] - s[lo])
        return (order[lo], order[hi]), (1.0 - f, f)

    def __call__(self, field: np.ndarray) -> np.ndarray:
        """(..., ny, nx) -> (..., ntgt)."""
        flat = field.reshape(field.shape[:-2] + (-1,))
        return flat @ self.W.T

    @property
    def n_sources(self) -> int:
        """Number of source points with a positive weight (107 for the real grid, §8.2)."""
        return int((self.W > 0).any(axis=0).sum())

    def digest(self) -> str:
        return hashlib.sha256(np.ascontiguousarray(self.W).tobytes()).hexdigest()[:16]
