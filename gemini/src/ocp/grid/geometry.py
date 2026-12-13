"""Grid geometry, land masks, G1 bilinear interpolation, G2 area-averaging, and station mapping."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy import sparse


@dataclass
class GridGeometry:
    # ERA5 0.25° grid (57 x 49, lat descending 45 -> 31, lon ascending 122 -> 134)
    era5_lat: np.ndarray          # (57,)
    era5_lon: np.ndarray          # (49,)
    land_mask: np.ndarray         # (57, 49) bool, 403 True
    land_mask_south: np.ndarray   # (57, 49) bool, 178 True
    land_mask_north: np.ndarray   # (57, 49) bool, 225 True
    land_lat: np.ndarray          # (403,)
    land_lon: np.ndarray          # (403,)
    land_rows: np.ndarray         # (403,) int row idx in 57x49
    land_cols: np.ndarray         # (403,) int col idx in 57x49
    is_south: np.ndarray          # (403,) bool
    is_north: np.ndarray          # (403,) bool
    is_jeju: np.ndarray           # (403,) bool (5 cells)
    is_edge: np.ndarray           # (403,) bool (159 cells with any of 8 neighbors outside land_mask)
    area_weights_all: np.ndarray  # (403,) sum=1, proportional to cos(lat)
    area_weights_south: np.ndarray  # (403,) sum=1 over south, 0 outside
    area_weights_north: np.ndarray  # (403,) sum=1 over north, 0 outside


def load_era5_geometry(obs_ssot_nc: str | Path) -> GridGeometry:
    with nc.Dataset(obs_ssot_nc) as ds:
        lat = np.asarray(ds["latitude"][:], dtype=np.float64)
        lon = np.asarray(ds["longitude"][:], dtype=np.float64)
        mask = np.asarray(ds["land_mask"][:]) == 1
        south = np.asarray(ds["land_mask_south"][:]) == 1
        north = np.asarray(ds["land_mask_north"][:]) == 1

    assert lat.shape == (57,) and lon.shape == (49,)
    assert np.all(np.diff(lat) < 0), "ERA5 latitude must be descending 45->31"
    assert np.all(np.diff(lon) > 0), "ERA5 longitude must be ascending 122->134"
    assert int(mask.sum()) == 403
    assert int(south.sum()) == 178
    assert int(north.sum()) == 225
    assert np.array_equal(south | north, mask)
    assert not np.any(south & north)

    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    rows, cols = np.nonzero(mask)
    land_lat = lat2d[mask]
    land_lon = lon2d[mask]
    is_south = south[mask]
    is_north = north[mask]
    is_jeju = land_lat < 34.0
    assert int(is_jeju.sum()) == 5

    # Edge mask: any of 8 neighbors is outside land_mask (or grid boundary)
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    neighbor_all_in = np.ones_like(mask, dtype=bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            neighbor_all_in &= padded[1 + dr : 1 + dr + mask.shape[0], 1 + dc : 1 + dc + mask.shape[1]]
    is_edge = ~neighbor_all_in[mask]
    assert int(is_edge.sum()) == 159

    cos_w = np.cos(np.deg2rad(land_lat))
    w_all = cos_w / cos_w.sum()
    w_south = np.where(is_south, cos_w, 0.0)
    w_south /= w_south.sum()
    w_north = np.where(is_north, cos_w, 0.0)
    w_north /= w_north.sum()

    return GridGeometry(
        era5_lat=lat,
        era5_lon=lon,
        land_mask=mask,
        land_mask_south=south,
        land_mask_north=north,
        land_lat=land_lat,
        land_lon=land_lon,
        land_rows=rows,
        land_cols=cols,
        is_south=is_south,
        is_north=is_north,
        is_jeju=is_jeju,
        is_edge=is_edge,
        area_weights_all=w_all,
        area_weights_south=w_south,
        area_weights_north=w_north,
    )


def build_bilinear_weights(
    native_lat: np.ndarray,
    native_lon: np.ndarray,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    tol: float = 1e-12,
) -> sparse.csr_matrix:
    """Build sparse bilinear weight matrix (N_target, N_native) with zero entries omitted.

    Handles both ascending and descending native_lat/native_lon transparently.
    """
    nlat = len(native_lat)
    nlon = len(native_lon)
    lat_arr = np.asarray(native_lat, dtype=np.float64)
    lon_arr = np.asarray(native_lon, dtype=np.float64)
    t_lat = np.asarray(target_lat, dtype=np.float64)
    t_lon = np.asarray(target_lon, dtype=np.float64)

    lat_order = np.argsort(lat_arr)
    lon_order = np.argsort(lon_arr)
    lat_sorted = lat_arr[lat_order]
    lon_sorted = lon_arr[lon_order]

    assert np.all(t_lat >= lat_sorted[0] - 1e-9) and np.all(t_lat <= lat_sorted[-1] + 1e-9), "Target lat out of native bounds"
    assert np.all(t_lon >= lon_sorted[0] - 1e-9) and np.all(t_lon <= lon_sorted[-1] + 1e-9), "Target lon out of native bounds"

    hi_lat = np.clip(np.searchsorted(lat_sorted, t_lat, side="right"), 1, nlat - 1)
    lo_lat = hi_lat - 1
    f_lat = (t_lat - lat_sorted[lo_lat]) / (lat_sorted[hi_lat] - lat_sorted[lo_lat])
    f_lat = np.clip(f_lat, 0.0, 1.0)

    hi_lon = np.clip(np.searchsorted(lon_sorted, t_lon, side="right"), 1, nlon - 1)
    lo_lon = hi_lon - 1
    f_lon = (t_lon - lon_sorted[lo_lon]) / (lon_sorted[hi_lon] - lon_sorted[lo_lon])
    f_lon = np.clip(f_lon, 0.0, 1.0)

    rows_list = []
    cols_list = []
    data_list = []
    n_t = len(t_lat)
    t_idx = np.arange(n_t)

    lat_pairs = [(lat_order[lo_lat], 1.0 - f_lat), (lat_order[hi_lat], f_lat)]
    lon_pairs = [(lon_order[lo_lon], 1.0 - f_lon), (lon_order[hi_lon], f_lon)]

    for i_orig, wy in lat_pairs:
        for j_orig, wx in lon_pairs:
            w = wy * wx
            keep = w > tol
            if np.any(keep):
                rows_list.append(t_idx[keep])
                cols_list.append(i_orig[keep] * nlon + j_orig[keep])
                data_list.append(w[keep])

    W = sparse.csr_matrix(
        (np.concatenate(data_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(n_t, nlat * nlon),
        dtype=np.float64,
    )
    W.eliminate_zeros()
    # Renormalize tiny floating-point rounding after zero drop
    row_sums = np.asarray(W.sum(axis=1)).ravel()
    assert np.allclose(row_sums, 1.0, atol=1e-10)
    W = sparse.diags(1.0 / row_sums) @ W
    W = W.tocsr()
    return W


def build_nearest_weights(
    native_lat: np.ndarray,
    native_lon: np.ndarray,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Build nearest-gridpoint sparse matrix (N_target, N_native) using Euclidean deg distance."""
    nlon = len(native_lon)
    lat2d, lon2d = np.meshgrid(native_lat, native_lon, indexing="ij")
    flat_lat = lat2d.ravel()
    flat_lon = lon2d.ravel()
    d2 = (target_lat[:, None] - flat_lat[None, :]) ** 2 + (target_lon[:, None] - flat_lon[None, :]) ** 2
    idx = np.argmin(d2, axis=1)
    n_t = len(target_lat)
    W = sparse.csr_matrix((np.ones(n_t, dtype=np.float64), (np.arange(n_t), idx)), shape=(n_t, len(flat_lat)))
    return W, idx


def build_g2_era5_to_native_weights(
    era5_lat: np.ndarray,
    era5_lon: np.ndarray,
    native_lat: np.ndarray,
    native_lon: np.ndarray,
    active_native_indices: np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Build conservative spherical area-averaging matrix from ERA5 0.25° (57x49) to active native cells (§5.4).

    Uses cell boundaries defined by midpoints between adjacent grid centers, with spherical area
    weight = (sin(lat_top) - sin(lat_bot)) * (lon_right - lon_left).
    Returns:
      - W_g2: sparse CSR matrix (len(active_native_indices), 57*49), each row sums to 1.
      - era5_used_mask: (57, 49) bool mask of ERA5 cells with positive weight (871 cells).
    """
    # ERA5 cell edges (0.25 deg uniform spacing, lat descending 45 -> 31)
    dlat_e = 0.25
    dlon_e = 0.25
    e_lat_hi = era5_lat + dlat_e / 2.0
    e_lat_lo = era5_lat - dlat_e / 2.0
    e_lon_lo = era5_lon - dlon_e / 2.0
    e_lon_hi = era5_lon + dlon_e / 2.0

    # Native cell edges (midpoint boundaries)
    nlat_arr = np.asarray(native_lat, dtype=np.float64)
    nlon_arr = np.asarray(native_lon, dtype=np.float64)
    dlat_n = float(np.median(np.abs(np.diff(nlat_arr))))
    dlon_n = float(np.median(np.abs(np.diff(nlon_arr))))

    n_lat_lo = nlat_arr - dlat_n / 2.0
    n_lat_hi = nlat_arr + dlat_n / 2.0
    n_lon_lo = nlon_arr - dlon_n / 2.0
    n_lon_hi = nlon_arr + dlon_n / 2.0

    n_era5_lat, n_era5_lon = len(era5_lat), len(era5_lon)
    n_native_lon = len(native_lon)

    rows, cols, vals = [], [], []
    for out_row, flat_native in enumerate(active_native_indices):
        ni = int(flat_native) // n_native_lon
        nj = int(flat_native) % n_native_lon

        lat_ov_lo = np.maximum(e_lat_lo, n_lat_lo[ni])
        lat_ov_hi = np.minimum(e_lat_hi, n_lat_hi[ni])
        d_sin = np.maximum(0.0, np.sin(np.deg2rad(lat_ov_hi)) - np.sin(np.deg2rad(lat_ov_lo)))

        lon_ov_lo = np.maximum(e_lon_lo, n_lon_lo[nj])
        lon_ov_hi = np.minimum(e_lon_hi, n_lon_hi[nj])
        d_lon = np.maximum(0.0, lon_ov_hi - lon_ov_lo)

        ei_idx = np.nonzero(d_sin > 1e-12)[0]
        ej_idx = np.nonzero(d_lon > 1e-12)[0]
        w_sub = np.outer(d_sin[ei_idx], d_lon[ej_idx])
        w_sum = w_sub.sum()
        assert w_sum > 0, f"No ERA5 overlap for native cell ({ni}, {nj})"
        w_sub /= w_sum
        for ii, ei in enumerate(ei_idx):
            for jj, ej in enumerate(ej_idx):
                w = float(w_sub[ii, jj])
                if w > 1e-12:
                    rows.append(out_row)
                    cols.append(int(ei) * n_era5_lon + int(ej))
                    vals.append(w)

    W_g2 = sparse.csr_matrix(
        (vals, (rows, cols)),
        shape=(len(active_native_indices), n_era5_lat * n_era5_lon),
        dtype=np.float64,
    )
    W_g2.eliminate_zeros()
    used_flat = np.asarray(W_g2.sum(axis=0)).ravel() > 0
    era5_used_mask = used_flat.reshape(n_era5_lat, n_era5_lon)
    return W_g2, era5_used_mask


def build_station_era5_mapping(obs_ssot_nc: str | Path, geom: GridGeometry) -> pd.DataFrame:
    """Map 66 ASOS stations to nearest ERA5 0.25° cell and nearest land_mask==1 cell (§3.3)."""
    with nc.Dataset(obs_ssot_nc) as ds:
        stns = np.asarray(ds["station"][:], dtype=int)
        names = [str(s) for s in ds["stn_name"][:]]
        groups = [str(s) for s in ds["stn_group"][:]]
        slat = np.asarray(ds["stn_lat"][:], dtype=np.float64)
        slon = np.asarray(ds["stn_lon"][:], dtype=np.float64)

    lat2d, lon2d = np.meshgrid(geom.era5_lat, geom.era5_lon, indexing="ij")
    rows = []
    for k in range(len(stns)):
        d2_all = (lat2d - slat[k]) ** 2 + (lon2d - slon[k]) ** 2
        raw_r, raw_c = np.unravel_index(int(np.argmin(d2_all)), d2_all.shape)
        in_mask = bool(geom.land_mask[raw_r, raw_c])

        d2_land = (geom.land_lat - slat[k]) ** 2 + (geom.land_lon - slon[k]) ** 2
        land_idx = int(np.argmin(d2_land))
        rows.append(
            {
                "station": int(stns[k]),
                "stn_name": names[k],
                "stn_group": groups[k],
                "stn_lat": float(slat[k]),
                "stn_lon": float(slon[k]),
                "raw_era5_row": int(raw_r),
                "raw_era5_col": int(raw_c),
                "raw_in_land_mask": in_mask,
                "land_grid_idx": land_idx,
                "land_grid_lat": float(geom.land_lat[land_idx]),
                "land_grid_lon": float(geom.land_lon[land_idx]),
            }
        )
    df = pd.DataFrame(rows)
    assert int((~df["raw_in_land_mask"]).sum()) == 4, "Expected exactly 4 coastal stations outside land_mask"
    return df


def verify_interpolation_weights(
    W: sparse.csr_matrix,
    native_lat: np.ndarray,
    native_lon: np.ndarray,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
) -> dict[str, object]:
    """Verify §8.2 criterion 5 on bilinear interpolation weights."""
    row_sums = np.asarray(W.sum(axis=1)).ravel()
    assert np.allclose(row_sums, 1.0, atol=1e-12), "Row sums != 1"
    assert W.data.min() >= 0.0, "Negative weight detected"

    active_cols = np.nonzero(np.asarray(W.sum(axis=0)).ravel() > 0)[0]
    n_active = int(len(active_cols))
    nnz_per_row = np.diff(W.indptr)
    counts_by_npts = {int(k): int((nnz_per_row == k).sum()) for k in sorted(np.unique(nnz_per_row))}

    # Constant & linear field reproduction
    lat2d, lon2d = np.meshgrid(native_lat, native_lon, indexing="ij")
    const_field = np.full(lat2d.size, 17.5, dtype=np.float64)
    lin_field = (2.3 * lat2d - 0.7 * lon2d + 5.1).ravel()
    const_err = float(np.max(np.abs(W @ const_field - 17.5)))
    lin_err = float(np.max(np.abs(W @ lin_field - (2.3 * target_lat - 0.7 * target_lon + 5.1))))
    assert const_err < 1e-12 and lin_err < 1e-10

    # Reversed native latitude invariance
    W_rev = build_bilinear_weights(native_lat[::-1], native_lon, target_lat, target_lon)
    lin_rev = (2.3 * lat2d[::-1, :] - 0.7 * lon2d[::-1, :]).ravel() + 5.1
    rev_err = float(np.max(np.abs(W @ lin_field - W_rev @ lin_rev)))
    assert rev_err < 1e-10

    return {
        "n_target": int(W.shape[0]),
        "n_native": int(W.shape[1]),
        "n_positive_native_cells": n_active,
        "counts_by_npts": counts_by_npts,
        "const_max_err": const_err,
        "linear_max_err": lin_err,
        "reversed_lat_max_err": rev_err,
    }


def save_grid_artifacts(
    out_dir: str | Path,
    geom: GridGeometry,
    native_lat: np.ndarray,
    native_lon: np.ndarray,
    obs_ssot_nc: str | Path,
    kma62_coords_csv: str | Path,
) -> dict[str, object]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    W_g1 = build_bilinear_weights(native_lat, native_lon, geom.land_lat, geom.land_lon)
    interp_check = verify_interpolation_weights(W_g1, native_lat, native_lon, geom.land_lat, geom.land_lon)
    assert interp_check["n_positive_native_cells"] == 107

    W_nearest_land, nearest_land_idx = build_nearest_weights(native_lat, native_lon, geom.land_lat, geom.land_lon)
    n_nearest_unique = int(len(np.unique(nearest_land_idx)))
    assert n_nearest_unique == 71

    active_native = np.nonzero(np.asarray(W_g1.sum(axis=0)).ravel() > 0)[0]
    W_g2_obs, g2_era5_mask = build_g2_era5_to_native_weights(
        geom.era5_lat, geom.era5_lon, native_lat, native_lon, active_native
    )
    n_g2_cells = int(g2_era5_mask.sum())
    # Restrict G1 weights to active 107 native cells for G2 back-interpolation
    W_g1_active = W_g1[:, active_native].tocsr()

    # KMA 62 station mappings (Track R / S)
    kma62 = pd.read_csv(kma62_coords_csv)
    W_kma62_near, kma62_near_idx = build_nearest_weights(
        native_lat, native_lon, kma62["latitude_deg_north"].to_numpy(), kma62["longitude_deg_east"].to_numpy()
    )
    W_kma62_bil = build_bilinear_weights(
        native_lat, native_lon, kma62["latitude_deg_north"].to_numpy(), kma62["longitude_deg_east"].to_numpy()
    )

    # 66 ASOS station mappings (including Jeju 4)
    stn_df = build_station_era5_mapping(obs_ssot_nc, geom)
    W_asos66_near, _ = build_nearest_weights(
        native_lat, native_lon, stn_df["stn_lat"].to_numpy(), stn_df["stn_lon"].to_numpy()
    )
    W_asos66_bil = build_bilinear_weights(
        native_lat, native_lon, stn_df["stn_lat"].to_numpy(), stn_df["stn_lon"].to_numpy()
    )

    sparse.save_npz(out / "W_g1_bilinear.npz", W_g1)
    sparse.save_npz(out / "W_g1_active107.npz", W_g1_active)
    sparse.save_npz(out / "W_g1_nearest.npz", W_nearest_land)
    sparse.save_npz(out / "W_g2_era5_to_107.npz", W_g2_obs)
    sparse.save_npz(out / "W_kma62_nearest.npz", W_kma62_near)
    sparse.save_npz(out / "W_kma62_bilinear.npz", W_kma62_bil)
    sparse.save_npz(out / "W_asos66_nearest.npz", W_asos66_near)
    sparse.save_npz(out / "W_asos66_bilinear.npz", W_asos66_bil)
    stn_df.to_parquet(out / "asos66_grid_mapping.parquet", index=False)

    np.savez(
        out / "grid_meta.npz",
        era5_lat=geom.era5_lat,
        era5_lon=geom.era5_lon,
        land_mask=geom.land_mask,
        land_mask_south=geom.land_mask_south,
        land_mask_north=geom.land_mask_north,
        land_lat=geom.land_lat,
        land_lon=geom.land_lon,
        land_rows=geom.land_rows,
        land_cols=geom.land_cols,
        is_south=geom.is_south,
        is_north=geom.is_north,
        is_jeju=geom.is_jeju,
        is_edge=geom.is_edge,
        area_weights_all=geom.area_weights_all,
        area_weights_south=geom.area_weights_south,
        area_weights_north=geom.area_weights_north,
        native_lat=native_lat,
        native_lon=native_lon,
        active_native_107=active_native,
        g2_era5_mask=g2_era5_mask,
    )

    return {
        "interp_check": interp_check,
        "n_nearest_land_unique": n_nearest_unique,
        "n_g2_era5_cells": n_g2_cells,
        "n_g2_era5_outside_land_mask": int((g2_era5_mask & ~geom.land_mask).sum()),
        "n_kma62_nearest_unique": int(len(np.unique(kma62_near_idx))),
        "coastal_stations_outside_mask": stn_df.loc[~stn_df["raw_in_land_mask"], "stn_name"].tolist(),
    }
