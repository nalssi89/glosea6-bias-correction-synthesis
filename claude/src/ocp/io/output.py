"""Operational NetCDF on the ERA5 0.25-degree grid (§8.3)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from ..grid.domain import Domain
from ..pipeline.products import QUANTILES, QUANTILE_NAMES

GRID_NOTE = ("Native GloSea6 spacing is about 0.56 x 0.83 degrees; the 0.25-degree detail comes from the ERA5 "
             "normals and the per-cell correction (bilinear interpolation, path G1).")


def write(path: Path, f: dict, domain: Domain, *, var: str, init: str, lead_names, original_lead, outlook_lead,
          valid, members, attrs: dict) -> Path:
    units = "degC" if var == "t15m" else "mm"
    full = lambda a: domain.to_full(np.asarray(a, np.float32))
    dims3 = ("lead", "latitude", "longitude")
    flag = np.full((len(lead_names),) + domain.mask.shape, -1, np.int8)
    flag[:, domain.mask] = f["fallback_flag"]
    qual = np.full_like(flag, -1)
    qual[:, domain.mask] = f["quality_flag"]
    ds = xr.Dataset(
        {
            "corrected_members": (("member",) + dims3, full(f["corrected_members"]), {"units": units}),
            "ens_mean": (dims3, full(f["ens_mean"]), {"units": units}),
            "anomaly": (dims3, full(f["anomaly"]), {"units": units if var == "t15m" else "percent of normal",
                                                     "comment": "t: ens_mean - clim_mean; prcp: 100*ens_mean/clim_mean (NaN if clim_mean < 0.1 mm)"}),
            "quantiles": (("quantile",) + dims3, full(f["quantiles"]), {"units": units, "method": "linear (type 7) over members"}),
            "prob_bn": (dims3, full(f["prob_bn"])),
            "prob_nn": (dims3, full(f["prob_nn"])),
            "prob_an": (dims3, full(f["prob_an"])),
            "clim_mean": (dims3, full(f["clim_mean"]), {"units": units, "comment": "ERA5 1991-2020"}),
            "clim_p33": (dims3, full(f["clim_p33"]), {"units": units}),
            "clim_p66": (dims3, full(f["clim_p66"]), {"units": units}),
            "fallback_flag": (dims3, flag, {"flag_values": "0 none, 1 zero spread (mean only), 2 dry model -> climatological quantiles, 3 no convergence -> M1; -1 outside mask"}),
            "quality_flag": (dims3, qual, {"flag_values": "0 ok, 1 normal ratio undefined; -1 outside mask"}),
            "land_mask": (("latitude", "longitude"), domain.land_mask_raw),
            "land_mask_south": (("latitude", "longitude"), domain.land_mask_south_raw),
            "land_mask_north": (("latitude", "longitude"), domain.land_mask_north_raw),
            "original_lead": (("lead",), np.asarray(original_lead, np.int32)),
            "outlook_lead": (("lead",), np.asarray(outlook_lead, np.int32), {"comment": "-1 = not an outlook lead"}),
            "valid_start": (("lead",), np.asarray(valid)[:, 0].astype(str), {"comment": "KST, inclusive"}),
            "valid_end": (("lead",), np.asarray(valid)[:, 1].astype(str), {"comment": "KST, inclusive"}),
        },
        coords={"latitude": domain.lat, "longitude": domain.lon, "lead": list(lead_names),
                "member": np.asarray(members, np.int32), "quantile": QUANTILES,
                "quantile_name": ("quantile", QUANTILE_NAMES)},
        attrs={"init": init, "variable": var, "grid_note": GRID_NOTE, **{k: str(v) for k, v in attrs.items()}},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    enc = {k: {"zlib": True, "complevel": 4} for k, v in ds.data_vars.items() if v.dtype.kind == "f"}
    ds.to_netcdf(path, encoding=enc)
    return path


def read_back(path: Path, domain: Domain) -> dict:
    """Re-read a file and return the 403-cell arrays (for the QC re-computation)."""
    with xr.open_dataset(path) as ds:
        out = {k: ds[k].values[..., domain.mask] for k in
               ("corrected_members", "ens_mean", "quantiles", "prob_bn", "prob_nn", "prob_an", "clim_p33", "clim_p66")}
        outside = {k: ds[k].values[..., ~domain.mask] for k in ("corrected_members", "ens_mean", "clim_mean", "prob_an")}
        out["_outside_all_nan"] = all(np.isnan(v).all() for v in outside.values())
        out["_coords_ok"] = bool(np.array_equal(ds.latitude.values, domain.lat) and np.array_equal(ds.longitude.values, domain.lon)
                                 and np.array_equal(ds.land_mask.values, domain.land_mask_raw))
    return out
