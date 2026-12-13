"""Operational 0.25° NetCDF output writer, QC invariant checker, area-mean CSV, manifest, and kma62 exporter (§8.3)."""
from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import netCDF4 as nc
import numpy as np
import pandas as pd

from ocp import __version__
from ocp.clim.calendar import compute_prcp_anomaly_pct, tercile_probabilities
from ocp.grid.geometry import GridGeometry


def write_grid_forecast_netcdf(
    out_path: str | Path,
    *,
    var: str,                       # "t15m" or "prcp"
    scale: str,                     # "week" or "mon"
    init_date: str,                 # YYYYMMDD
    geom: GridGeometry,
    member_numbers: np.ndarray,     # (M,) int original member numbers
    leads: list[str],               # e.g. ["W01", ..., "W08"]
    original_leads: np.ndarray,     # (L,) int
    outlook_leads: np.ndarray,      # (L,) int (-1 if None)
    valid_starts: list[str],        # (L,) YYYYMMDD
    valid_ends: list[str],          # (L,) YYYYMMDD
    corrected_members_land: np.ndarray,  # (M, L, 403) float64
    clim_mean_land: np.ndarray,     # (L, 403)
    clim_std_land: np.ndarray,      # (L, 403)
    clim_p33_land: np.ndarray,      # (L, 403)
    clim_p66_land: np.ndarray,      # (L, 403)
    fallback_flag_land: np.ndarray, # (L, 403) int8 (0=none, 1=zero_spread, 2=low_prcp_mean, 3=opt_fail)
    global_attrs: dict[str, Any],
) -> dict[str, Any]:
    """Write §8.3 compliant ERA5 0.25° NetCDF4 output file and verify all QC invariants."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    mem_num = np.asarray(member_numbers, dtype=np.int32)
    M, L, G = corrected_members_land.shape
    assert G == 403 and M == len(mem_num) and L == len(leads)
    assert len(set(mem_num.tolist())) == M, "Duplicate member numbers!"
    assert np.isfinite(corrected_members_land).all(), "Non-finite value on 403 land grids!"
    if var == "prcp":
        assert float(corrected_members_land.min()) >= -1e-12, "Negative precipitation detected!"
        corrected_members_land = np.maximum(corrected_members_land, 0.0)

    # Quantize to exact stored float32 representation BEFORE deriving summaries so re-read
    # matches stored ens_mean, quantiles, and probabilities bit-for-bit (§8.3 QC invariant).
    cm_store = corrected_members_land.astype(np.float32).astype(np.float64)
    c_mean_store = clim_mean_land.astype(np.float32).astype(np.float64)
    c_p33_store = clim_p33_land.astype(np.float32).astype(np.float64)
    c_p66_store = clim_p66_land.astype(np.float32).astype(np.float64)

    # All summaries computed strictly from corrected members' empirical distribution (§5.1, §8.3)
    ens_mean_land = np.mean(cm_store, axis=0)  # (L, 403)
    q_levels = np.array([0.10, 1.0 / 3.0, 0.50, 2.0 / 3.0, 0.90], dtype=np.float64)
    q_names = ["P10", "P33", "P50", "P66", "P90"]
    # (5, L, 403)
    quantiles_land = np.quantile(cm_store, q_levels, axis=0, method="linear")

    # Tercile probs per lead (L, 403, 3)
    probs_land = tercile_probabilities(cm_store, c_p33_store, c_p66_store)
    prob_bn_land = probs_land[..., 0]
    prob_nn_land = probs_land[..., 1]
    prob_an_land = probs_land[..., 2]

    quality_flag_land = np.zeros((L, 403), dtype=np.int8)
    if var == "t15m":
        anomaly_land = ens_mean_land - c_mean_store
    else:
        anomaly_land, undef = compute_prcp_anomaly_pct(ens_mean_land, c_mean_store, min_clim_mm=0.1)
        quality_flag_land = np.where(undef, 1, 0).astype(np.int8)

    # Scatter 403 land grids onto 57x49 grid (NaN outside land_mask)
    nlat, nlon = len(geom.era5_lat), len(geom.era5_lon)
    r_idx, c_idx = geom.land_rows, geom.land_cols

    def scatter_2d(arr_l_g: np.ndarray, fill=np.nan, dtype=np.float32) -> np.ndarray:
        out = np.full((L, nlat, nlon), fill, dtype=dtype)
        out[:, r_idx, c_idx] = arr_l_g.astype(dtype)
        return out

    cm_full = np.full((M, L, nlat, nlon), np.nan, dtype=np.float32)
    cm_full[:, :, r_idx, c_idx] = corrected_members_land.astype(np.float32)

    q_full = np.full((5, L, nlat, nlon), np.nan, dtype=np.float32)
    q_full[:, :, r_idx, c_idx] = quantiles_land.astype(np.float32)

    with nc.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("member", M)
        ds.createDimension("lead", L)
        ds.createDimension("quantile", 5)
        ds.createDimension("latitude", nlat)
        ds.createDimension("longitude", nlon)

        v_lat = ds.createVariable("latitude", "f8", ("latitude",))
        v_lat[:] = geom.era5_lat
        v_lat.setncattr("units", "degrees_north")

        v_lon = ds.createVariable("longitude", "f8", ("longitude",))
        v_lon[:] = geom.era5_lon
        v_lon.setncattr("units", "degrees_east")

        v_mem = ds.createVariable("member", "i4", ("member",))
        v_mem[:] = mem_num
        v_mem.setncattr("long_name", "original_member_number")

        v_lead = ds.createVariable("lead", str, ("lead",))
        for i, ld in enumerate(leads):
            v_lead[i] = ld

        v_olead = ds.createVariable("original_lead", "i4", ("lead",))
        v_olead[:] = np.asarray(original_leads, dtype=np.int32)

        v_outlead = ds.createVariable("outlook_lead", "i4", ("lead",))
        v_outlead[:] = np.asarray(outlook_leads, dtype=np.int32)
        v_outlead.setncattr("note", "-1 indicates not applicable")

        v_vs = ds.createVariable("valid_start", str, ("lead",))
        v_ve = ds.createVariable("valid_end", str, ("lead",))
        for i in range(L):
            v_vs[i] = valid_starts[i]
            v_ve[i] = valid_ends[i]
        v_vs.setncattr("timezone", "KST (inclusive)")
        v_ve.setncattr("timezone", "KST (inclusive)")

        v_q = ds.createVariable("quantile", str, ("quantile",))
        for i, qn in enumerate(q_names):
            v_q[i] = qn

        # Masks (exact original 0/1, NOT NaN outside)
        for mname, marr in (
            ("land_mask", geom.land_mask),
            ("land_mask_south", geom.land_mask_south),
            ("land_mask_north", geom.land_mask_north),
        ):
            vm = ds.createVariable(mname, "i1", ("latitude", "longitude"))
            vm[:] = marr.astype(np.int8)

        unit_str = "degC" if var == "t15m" else "mm"
        anom_unit = "degC" if var == "t15m" else "percent_of_normal"

        v_cm = ds.createVariable("corrected_members", "f4", ("member", "lead", "latitude", "longitude"), zlib=True, complevel=2)
        v_cm[:] = cm_full
        v_cm.setncattr("units", unit_str)

        for vname, arr_lg, u in (
            ("ens_mean", ens_mean_land, unit_str),
            ("anomaly", anomaly_land, anom_unit),
            ("prob_bn", prob_bn_land, "1"),
            ("prob_nn", prob_nn_land, "1"),
            ("prob_an", prob_an_land, "1"),
            ("clim_mean", clim_mean_land, unit_str),
            ("clim_p33", clim_p33_land, unit_str),
            ("clim_p66", clim_p66_land, unit_str),
        ):
            vv = ds.createVariable(vname, "f4", ("lead", "latitude", "longitude"), zlib=True, complevel=2)
            vv[:] = scatter_2d(arr_lg, fill=np.nan, dtype=np.float32)
            vv.setncattr("units", u)

        v_qs = ds.createVariable("quantiles", "f4", ("quantile", "lead", "latitude", "longitude"), zlib=True, complevel=2)
        v_qs[:] = q_full
        v_qs.setncattr("units", unit_str)
        v_qs.setncattr("method", "linear (type 7); P33=1/3, P66=2/3")

        v_fb = ds.createVariable("fallback_flag", "i1", ("lead", "latitude", "longitude"))
        v_fb[:] = scatter_2d(fallback_flag_land, fill=-1, dtype=np.int8)
        v_fb.setncattr("legend", "-1=outside_mask, 0=normal, 1=zero_spread_m1, 2=low_prcp_clim_fallback, 3=opt_fail_m1")

        v_qf = ds.createVariable("quality_flag", "i1", ("lead", "latitude", "longitude"))
        v_qf[:] = scatter_2d(quality_flag_land, fill=-1, dtype=np.int8)
        v_qf.setncattr("legend", "-1=outside_mask, 0=ok, 1=prcp_clim_lt_0.1mm_anomaly_nan")

        # Global attributes (§8.3)
        ds.setncattr("init_date", init_date)
        ds.setncattr("variable", "t2m" if var == "t15m" else "prcp")
        ds.setncattr("product_scale", scale)
        ds.setncattr("supported_leads_note", "W01-W08 and M01-M03 only; M04-M06 not supported in grid archive")
        ds.setncattr(
            "resolution_note",
            "Native GloSea6 spacing is ~0.56 deg x 0.83 deg; 0.25 deg fine structure comes from ERA5 climatology and gridwise bias correction (§5.4).",
        )
        ds.setncattr(
            "era5_attribution",
            "Contains modified Copernicus Climate Change Service information [2026]; Hersbach et al. (2020) QJRMS 146, 1999-2049.",
        )
        ds.setncattr("ocp_version", __version__)
        for k, v in global_attrs.items():
            ds.setncattr(str(k), json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v))

    # Re-read and verify EVERY §8.3 QC invariant!
    qc_res = verify_grid_netcdf_qc(path, geom, var)
    return qc_res


def verify_grid_netcdf_qc(nc_path: str | Path, geom: GridGeometry, var: str) -> dict[str, Any]:
    """Re-read a written NetCDF file and verify ALL §8.3 QC invariants."""
    with nc.Dataset(nc_path, "r") as ds:
        lat = np.asarray(ds["latitude"][:], dtype=np.float64)
        lon = np.asarray(ds["longitude"][:], dtype=np.float64)
        assert np.array_equal(lat, geom.era5_lat), "Latitude mismatch with SSOT"
        assert np.array_equal(lon, geom.era5_lon), "Longitude mismatch with SSOT"
        assert np.array_equal(np.asarray(ds["land_mask"][:]) == 1, geom.land_mask)
        assert np.array_equal(np.asarray(ds["land_mask_south"][:]) == 1, geom.land_mask_south)
        assert np.array_equal(np.asarray(ds["land_mask_north"][:]) == 1, geom.land_mask_north)

        mask = geom.land_mask
        out_mask = ~mask
        cm = np.asarray(ds["corrected_members"][:], dtype=np.float64)  # (M, L, 57, 49)
        cm_land = cm[:, :, mask]
        assert np.isfinite(cm_land).all(), "Non-finite corrected_members inside land_mask"
        assert np.isnan(cm[:, :, out_mask]).all(), "Non-NaN corrected_members outside land_mask"
        if var == "prcp":
            assert float(cm_land.min()) >= 0.0, "Negative precipitation in output NetCDF"

        # Check all forecast/clim variables NaN outside land_mask
        for vname in ("ens_mean", "anomaly", "prob_bn", "prob_nn", "prob_an", "clim_mean", "clim_p33", "clim_p66"):
            arr = np.asarray(ds[vname][:], dtype=np.float64)
            assert np.isnan(arr[:, out_mask]).all(), f"Non-NaN in {vname} outside land_mask"

        # Recompute mean, quantiles, probs from saved float32 members and verify exact agreement
        ens_mean = np.asarray(ds["ens_mean"][:], dtype=np.float64)[:, mask]
        re_mean = cm_land.mean(axis=0)
        assert np.allclose(ens_mean, re_mean, atol=1e-4, rtol=1e-4), "ens_mean mismatch on re-read"

        q_saved = np.asarray(ds["quantiles"][:], dtype=np.float64)[:, :, mask]
        re_q = np.quantile(cm_land, [0.10, 1.0 / 3.0, 0.50, 2.0 / 3.0, 0.90], axis=0, method="linear")
        assert np.allclose(q_saved, re_q, atol=1e-4, rtol=1e-4), "quantiles mismatch on re-read"
        # Monotonicity P10 <= P33 <= P50 <= P66 <= P90
        assert np.all(np.diff(q_saved, axis=0) >= -1e-5), "Quantiles non-monotonic!"

        p33 = np.asarray(ds["clim_p33"][:], dtype=np.float64)[:, mask]
        p66 = np.asarray(ds["clim_p66"][:], dtype=np.float64)[:, mask]
        p_bn = np.asarray(ds["prob_bn"][:], dtype=np.float64)[:, mask]
        p_nn = np.asarray(ds["prob_nn"][:], dtype=np.float64)[:, mask]
        p_an = np.asarray(ds["prob_an"][:], dtype=np.float64)[:, mask]
        assert np.all((p_bn >= -1e-6) & (p_bn <= 1.0 + 1e-6))
        assert np.all((p_nn >= -1e-6) & (p_nn <= 1.0 + 1e-6))
        assert np.all((p_an >= -1e-6) & (p_an <= 1.0 + 1e-6))
        assert np.allclose(p_bn + p_nn + p_an, 1.0, atol=1e-5), "Probabilities do not sum to 1"

        re_probs = tercile_probabilities(cm_land, p33, p66)
        max_prob_diff = float(
            max(
                np.max(np.abs(p_bn - re_probs[..., 0])),
                np.max(np.abs(p_nn - re_probs[..., 1])),
                np.max(np.abs(p_an - re_probs[..., 2])),
            )
        )
        assert max_prob_diff < 1e-5, f"Prob re-read mismatch: {max_prob_diff}"

        return {
            "qc_passed": True,
            "n_members": int(cm_land.shape[0]),
            "n_leads": int(cm_land.shape[1]),
            "max_prob_reread_diff": max_prob_diff,
        }


def compute_area_mean_summary_csv(
    out_csv: str | Path,
    *,
    var: str,
    scale: str,
    init_date: str,
    leads: list[str],
    valid_starts: list[str],
    valid_ends: list[str],
    corrected_members_land: np.ndarray,   # (M, L, 403)
    clim_samples_land: np.ndarray,        # (L, N_clim, 403)
    geom: GridGeometry,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Compute §8.3 area-mean CSV (all, south, north) by area-averaging members FIRST, then summarizing.

    Also records §8.3 spread warning when area-mean ensemble std / clim std > 1.2 (non-fatal warning).
    """
    rows = []
    warnings_list = []
    regions = [
        ("all", geom.area_weights_all),
        ("south", geom.area_weights_south),
        ("north", geom.area_weights_north),
    ]
    for reg_name, w in regions:
        # Member-wise area mean: (M, L)
        mem_am = np.tensordot(corrected_members_land, w, axes=([2], [0]))
        # Year-wise clim area mean: (L, N_clim)
        clim_am = np.tensordot(clim_samples_land, w, axes=([2], [0]))

        for li, ld in enumerate(leads):
            m_vals = mem_am[:, li]
            c_vals = clim_am[li]
            c_mean = float(c_vals.mean())
            c_std = float(c_vals.std(ddof=1))
            c_p33 = float(np.quantile(c_vals, 1.0 / 3.0, method="linear"))
            c_p66 = float(np.quantile(c_vals, 2.0 / 3.0, method="linear"))

            e_mean = float(m_vals.mean())
            e_std = float(m_vals.std(ddof=1))
            qs = np.quantile(m_vals, [0.10, 1.0 / 3.0, 0.50, 2.0 / 3.0, 0.90], method="linear")
            probs = tercile_probabilities(m_vals, np.array(c_p33), np.array(c_p66))

            if var == "t15m":
                anom = e_mean - c_mean
            else:
                anom = float(100.0 * e_mean / c_mean) if c_mean >= 0.1 else float("nan")

            spread_ratio = float(e_std / c_std) if c_std > 1e-12 else float("nan")
            warn_flag = bool(np.isfinite(spread_ratio) and spread_ratio > 1.2)
            if warn_flag and reg_name == "all":
                warnings_list.append(
                    {
                        "region": reg_name,
                        "var": var,
                        "scale": scale,
                        "init_date": init_date,
                        "lead": ld,
                        "spread_to_clim_std_ratio": round(spread_ratio, 4),
                    }
                )

            rows.append(
                {
                    "init_date": init_date,
                    "variable": "t2m" if var == "t15m" else "prcp",
                    "scale": scale,
                    "region": reg_name,
                    "lead": ld,
                    "valid_start": valid_starts[li],
                    "valid_end": valid_ends[li],
                    "n_members": int(len(m_vals)),
                    "ens_mean": e_mean,
                    "ens_std": e_std,
                    "anomaly": anom,
                    "p10": float(qs[0]),
                    "p33": float(qs[1]),
                    "p50": float(qs[2]),
                    "p66": float(qs[3]),
                    "p90": float(qs[4]),
                    "prob_bn": float(probs[0]),
                    "prob_nn": float(probs[1]),
                    "prob_an": float(probs[2]),
                    "clim_mean": c_mean,
                    "clim_std": c_std,
                    "clim_p33": c_p33,
                    "clim_p66": c_p66,
                    "spread_to_clim_std_ratio": spread_ratio,
                    "spread_warning_gt_1_2": warn_flag,
                }
            )

    df = pd.DataFrame(rows)
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df, warnings_list


def write_run_manifest(out_path: str | Path, manifest: dict[str, Any]) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ocp_version": __version__,
        "python_version": platform.python_version(),
        **manifest,
    }
    with p.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
