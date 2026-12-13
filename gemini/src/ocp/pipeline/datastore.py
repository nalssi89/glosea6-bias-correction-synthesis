"""Fast indexed datastore over P0 interim cubes, ERA5/ASOS observations, and causal history (§4.5, §4.8)."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy import sparse

from ocp.clim.calendar import ClimStats, compute_clim_stats, compute_detrended_clim_stats, parse_ymd
from ocp.config import load_experiment_config
from ocp.grid.geometry import GridGeometry, load_era5_geometry
from ocp.io.obs import DailyObsStore, load_daily_obs_store
from ocp.methods.matching import (
    estimate_causal_prcp_group_n,
    estimate_causal_t15m_spread_ratio,
)


@dataclass
class CubeSliceIndex:
    """Fast lookup from (init, source_year) or (init) to contiguous row slice [start, end) in sorted cube."""
    arr: np.ndarray                         # memmap (N_rows, n_leads, G) float32
    meta: pd.DataFrame                      # sorted by (init, source_year, member_number)
    slices: dict[tuple[str, int], tuple[int, int]]
    member_ids: dict[tuple[str, int], np.ndarray]


def _build_slice_index(arr: np.ndarray, meta: pd.DataFrame) -> CubeSliceIndex:
    inits = meta["init"].astype(str).to_numpy()
    yrs = meta["source_year"].to_numpy(dtype=np.int32)
    mems = meta["member_number"].to_numpy(dtype=np.int32)
    slices: dict[tuple[str, int], tuple[int, int]] = {}
    member_ids: dict[tuple[str, int], np.ndarray] = {}

    n = len(meta)
    i = 0
    while i < n:
        key = (inits[i], int(yrs[i]))
        j = i + 1
        while j < n and inits[j] == key[0] and yrs[j] == key[1]:
            j += 1
        slices[key] = (i, j)
        member_ids[key] = mems[i:j]
        i = j
    return CubeSliceIndex(arr=arr, meta=meta, slices=slices, member_ids=member_ids)


class OCPDataStore:
    """Central read-only data store for Experiments A, A-T, B, C, Track S, and Track R."""

    def __init__(self, config_path: str | Path = "configs/experiment.yaml") -> None:
        self.cfg = load_experiment_config(config_path)
        self.paths = self.cfg["resolved_paths"]
        self.interim = self.paths["interim_dir"]
        self.cubes_dir = self.interim / "cubes"
        self.grid_dir = self.interim / "grid"

        self.geom: GridGeometry = load_era5_geometry(self.paths["obs_ssot_nc"])
        self.W_g1 = sparse.load_npz(self.grid_dir / "W_g1_bilinear.npz")
        self.W_g1_active107 = sparse.load_npz(self.grid_dir / "W_g1_active107.npz")
        self.W_g1_nearest = sparse.load_npz(self.grid_dir / "W_g1_nearest.npz")
        self.W_g2_obs = sparse.load_npz(self.grid_dir / "W_g2_era5_to_107.npz")
        self.W_kma62_nearest = sparse.load_npz(self.grid_dir / "W_kma62_nearest.npz")
        self.W_asos66_nearest = sparse.load_npz(self.grid_dir / "W_asos66_nearest.npz")
        self.asos66_map = pd.read_parquet(self.grid_dir / "asos66_grid_mapping.parquet")
        gm = np.load(self.grid_dir / "grid_meta.npz")
        self.active_native_107 = gm["active_native_107"]

        self.obs_store: DailyObsStore = load_daily_obs_store(
            self.paths["obs_ssot_nc"], self.geom, W_g2_obs=self.W_g2_obs
        )
        self.periods = pd.read_parquet(self.interim / "periods.parquet")
        self.all_inits = sorted(self.periods["init"].unique().tolist())
        self.regime_map = dict(
            self.periods[["init", "regime"]].drop_duplicates().itertuples(index=False, name=None)
        )

        # Build fast period lookup: (scale, kind, init, source_year, lead_idx) -> (valid_start, valid_end, outlook_lead)
        self.period_map: dict[tuple[str, str, str, int, int], tuple[str, str, int]] = {}
        for r in self.periods.itertuples(index=False):
            self.period_map[(r.scale, r.kind, str(r.init), int(r.source_year), int(r.lead_idx))] = (
                str(r.valid_start),
                str(r.valid_end),
                int(r.outlook_lead),
            )

        # Lazily loaded G1 cubes
        self._g1_cache: dict[tuple[str, str, str], CubeSliceIndex] = {}
        self._native107_cache: dict[tuple[str, str, str], CubeSliceIndex] = {}
        self._kma62_cache: dict[tuple[str, str, str], CubeSliceIndex] = {}
        self._asos66_cache: dict[tuple[str, str, str], CubeSliceIndex] = {}

        # Region group arrays for §4.7 spatial pooling
        self.region_all_403 = np.zeros(403, dtype=np.int32)
        self.region_sn_403 = np.where(self.geom.is_south, 0, 1).astype(np.int32)
        self.region_all_107 = np.zeros(107, dtype=np.int32)

    def get_g1_cube(self, var: str, scale: str, kind: str) -> CubeSliceIndex:
        key = (var, scale, kind.upper())
        if key not in self._g1_cache:
            tag = f"{var}_{scale}_{kind.lower()}"
            arr = np.load(self.cubes_dir / f"g1_{tag}.npy", mmap_mode="r")
            meta = pd.read_parquet(self.cubes_dir / f"meta_{tag}.parquet")
            self._g1_cache[key] = _build_slice_index(arr, meta)
        return self._g1_cache[key]

    def get_native107_cube(self, var: str, scale: str, kind: str) -> CubeSliceIndex:
        """Load 107 active native GloSea6 grid cells for Path G2 (BCSD comparison, §5.4)."""
        key = (var, scale, kind.upper())
        if key not in self._native107_cache:
            tag = f"{var}_{scale}_{kind.lower()}"
            meta = pd.read_parquet(self.cubes_dir / f"meta_{tag}.parquet")
            with nc.Dataset(self.cubes_dir / f"native_{tag}.nc") as ds:
                raw = np.asarray(ds["value"][:], dtype=np.float32)  # (N, L, 26, 14)
            flat = raw.reshape(raw.shape[0], raw.shape[1], 364)[:, :, self.active_native_107]
            self._native107_cache[key] = _build_slice_index(flat, meta)
        return self._native107_cache[key]

    def get_kma62_area_cube(self, var: str, scale: str, kind: str) -> CubeSliceIndex:
        """Extract KMA 62-station nearest-grid area mean (shape (N, L, 1)) for Track S (§3.4)."""
        key = (var, scale, kind.upper())
        if key not in self._kma62_cache:
            tag = f"{var}_{scale}_{kind.lower()}"
            meta = pd.read_parquet(self.cubes_dir / f"meta_{tag}.parquet")
            w_avg = np.asarray(self.W_kma62_nearest.mean(axis=0)).ravel().astype(np.float32)  # (364,)
            with nc.Dataset(self.cubes_dir / f"native_{tag}.nc") as ds:
                raw = np.asarray(ds["value"][:], dtype=np.float32)
            flat = raw.reshape(raw.shape[0], raw.shape[1], 364)
            am = np.tensordot(flat, w_avg, axes=([2], [0]))[:, :, None].astype(np.float32)
            self._kma62_cache[key] = _build_slice_index(am, meta)
        return self._kma62_cache[key]

    def get_asos66_station_cube(self, var: str, scale: str, kind: str) -> CubeSliceIndex:
        """Extract 66 ASOS station nearest-native-grid series (shape (N, L, 66)) for Track S (§3.4)."""
        key = (var, scale, kind.upper())
        if key not in self._asos66_cache:
            tag = f"{var}_{scale}_{kind.lower()}"
            meta = pd.read_parquet(self.cubes_dir / f"meta_{tag}.parquet")
            W_T = self.W_asos66_nearest.T.toarray().astype(np.float32)  # (364, 66)
            with nc.Dataset(self.cubes_dir / f"native_{tag}.nc") as ds:
                raw = np.asarray(ds["value"][:], dtype=np.float32)
            flat = raw.reshape(raw.shape[0], raw.shape[1], 364)
            st = np.tensordot(flat, W_T, axes=([2], [0])).astype(np.float32)
            self._asos66_cache[key] = _build_slice_index(st, meta)
        return self._asos66_cache[key]

    def hcst_slice(self, cube: CubeSliceIndex, init: str, source_year: int, lead_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (values (M_h, G) float64, member_numbers (M_h,))."""
        s, e = cube.slices[(init, source_year)]
        return np.asarray(cube.arr[s:e, lead_idx, :], dtype=np.float64), cube.member_ids[(init, source_year)]

    def fcst_slice(self, cube: CubeSliceIndex, init: str, lead_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (values (M_f, G) float64, member_numbers (M_f,))."""
        s, e = cube.slices[(init, 0)]
        return np.asarray(cube.arr[s:e, lead_idx, :], dtype=np.float64), cube.member_ids[(init, 0)]

    def get_valid_dates(self, scale: str, kind: str, init: str, source_year: int, lead_idx: int) -> tuple[dt.date, dt.date, int]:
        vs, ve, out_l = self.period_map[(scale, kind, init, source_year, lead_idx)]
        return parse_ymd(vs), parse_ymd(ve), out_l

    def compute_causal_matching_params(
        self,
        var: str,
        scale: str,
        *,
        allow_cross_20260511: bool = True,
    ) -> dict[tuple[str, int], dict[str, Any]]:
        """Precompute strictly causal member-matching parameters per (init, lead_idx) using model data ONLY (§4.8).

        Never reads any observation; for issue `t`, uses strictly issues `<= t` in the same regime.
        """
        hc_cube = self.get_g1_cube(var, scale, "HCST")
        fc_cube = self.get_g1_cube(var, scale, "FCST")
        n_leads = 8 if scale == "week" else 3
        mm_cfg = self.cfg["member_matching"][var]
        w_all = self.geom.area_weights_all

        def _eff_reg(ini: str) -> str:
            r = self.regime_map[ini]
            return "main" if (allow_cross_20260511 and r == "extended30") else r

        out: dict[tuple[str, int], dict[str, Any]] = {}
        for li in range(n_leads):
            # Maintain causal history per effective regime
            hist_fc_std: dict[str, list[tuple[int, float]]] = {}
            hist_hc_std: dict[str, list[tuple[int, float]]] = {}
            hist_prcp_fc: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {}
            hist_prcp_hc: dict[str, list[tuple[int, np.ndarray]]] = {}

            for ini in self.all_inits:
                reg = _eff_reg(ini)
                vs, _, _ = self.get_valid_dates(scale, "FCST", ini, 0, li)
                cal_m = vs.month

                fc_arr, fc_mems = self.fcst_slice(fc_cube, ini, li)
                # Area-mean std for t15m, grid arrays for prcp (common 1993-2016 HCST)
                hc_yrs = [yr for yr in range(1993, 2017) if (ini, yr) in hc_cube.slices]
                hc_stack = np.stack([self.hcst_slice(hc_cube, ini, yr, li)[0] for yr in hc_yrs], axis=0)  # (24, M_h, 403)

                if var == "t15m":
                    fc_am = fc_arr @ w_all  # (M_f,)
                    hc_am = np.tensordot(hc_stack, w_all, axes=([2], [0]))  # (24, M_h)
                    cur_fc_sd = float(np.std(fc_am, ddof=1))
                    cur_hc_sd = float(np.mean(np.std(hc_am, axis=1, ddof=1)))

                    prior_f = [v for _, v in hist_fc_std.get(reg, [])]
                    prior_h = [v for _, v in hist_hc_std.get(reg, [])]
                    same_f = [v for m, v in hist_fc_std.get(reg, []) if m == cal_m]
                    same_h = [v for m, v in hist_hc_std.get(reg, []) if m == cal_m]

                    ratio, src = estimate_causal_t15m_spread_ratio(
                        prior_f,
                        prior_h,
                        same_bin_fcst_stds=same_f,
                        same_bin_hcst_stds=same_h,
                        current_fcst_std=cur_fc_sd,
                        current_hcst_std=cur_hc_sd,
                        min_same_bin=int(mm_cfg["min_prior_same_bin"]),
                        min_any=int(mm_cfg["min_prior_any"]),
                        clip=tuple(mm_cfg["ratio_clip"]),
                    )
                    out[(ini, li)] = {"mode": "hcst_spread_restore", "spread_ratio": ratio, "source": src}
                    hist_fc_std.setdefault(reg, []).append((cal_m, cur_fc_sd))
                    hist_hc_std.setdefault(reg, []).append((cal_m, cur_hc_sd))
                else:
                    # Subsample 25 representative grids for fast causal prcp matching (model-only!)
                    g_sub = np.linspace(0, 402, 25, dtype=int)
                    fc_sub = fc_arr[:, g_sub]
                    hc_sub = hc_stack[:, :, g_sub]

                    cands = mm_cfg["candidate_n_week"] if scale == "week" else mm_cfg["candidate_n_mon"]
                    def_n = mm_cfg["default_n_week"] if scale == "week" else mm_cfg["default_n_mon"]

                    # Collect same-month prior (plus current) or all prior (up to last 12 issues)
                    same_fc = [(f, ms) for m, f, ms in hist_prcp_fc.get(reg, []) if m == cal_m] + [(fc_sub, fc_mems)]
                    same_hc = [h for m, h in hist_prcp_hc.get(reg, []) if m == cal_m] + [hc_sub]
                    if len(same_fc) >= int(mm_cfg["min_prior_same_bin"]) + 1:
                        use_fc, use_hc = same_fc[-8:], same_hc[-8:]
                    else:
                        use_fc = [(f, ms) for _, f, ms in hist_prcp_fc.get(reg, [])[-11:]] + [(fc_sub, fc_mems)]
                        use_hc = [h for _, h in hist_prcp_hc.get(reg, [])[-11:]] + [hc_sub]

                    n_opt, info = estimate_causal_prcp_group_n(
                        use_fc,
                        use_hc,
                        cands,
                        def_n,
                        min_samples=int(mm_cfg["min_prior_any"]),
                    )
                    out[(ini, li)] = {"mode": "fcst_group_average", "group_n": n_opt, **info}
                    hist_prcp_fc.setdefault(reg, []).append((cal_m, fc_sub, fc_mems))
                    hist_prcp_hc.setdefault(reg, []).append((cal_m, hc_sub))
        return out
