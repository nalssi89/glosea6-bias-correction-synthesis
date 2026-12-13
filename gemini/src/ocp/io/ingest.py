"""Single-pass streaming ingestion of GloSea6 tar archive into native-grid cubes and G1 cubes (§8.1-8.2)."""
from __future__ import annotations

import csv
import datetime as dt
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy import sparse

from ocp.clim.calendar import parse_ymd
from ocp.grid.geometry import (
    GridGeometry,
    load_era5_geometry,
    save_grid_artifacts,
)


def _regime_of_init(init_str: str) -> str:
    if init_str <= "20221010":
        return "early"
    if init_str <= "20260504":
        return "main"
    return "extended30"


def load_model_obs_pairs_index(pairs_tar_path: str | Path) -> dict[tuple[str, int], tuple[str, str, int]]:
    """Stream model_obs_pairs.csv from PAIRS tar archive for 100% metadata cross-check."""
    pairs: dict[tuple[str, int], tuple[str, str, int]] = {}
    with tarfile.open(pairs_tar_path, "r|gz", bufsize=1 << 20) as tar:
        for item in tar:
            if item.isfile() and item.name.endswith("model_obs_pairs.csv"):
                f = tar.extractfile(item)
                assert f is not None
                reader = csv.DictReader(line.decode("utf-8") for line in f)
                for row in reader:
                    key = (row["model_path"], int(row["time_index_0based"]))
                    assert key not in pairs, f"Duplicate pair key {key}"
                    pairs[key] = (row["valid_start"], row["valid_end"], int(row["lead"]))
    return pairs


def _write_native_cube_nc(
    path: Path,
    values: np.ndarray,  # (N_samples, n_leads, 26, 14) float32
    meta_df: pd.DataFrame,
    native_lat: np.ndarray,
    native_lon: np.ndarray,
    var: str,
    scale: str,
    kind: str,
) -> None:
    """Write consolidated native-grid cube (26x14) as NetCDF4 with full metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples, n_leads, nlat, nlon = values.shape
    with nc.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("sample", n_samples)
        ds.createDimension("lead", n_leads)
        ds.createDimension("lat_0", nlat)
        ds.createDimension("lon_0", nlon)

        ds.setncattr("variable_code", var)
        ds.setncattr("time_scale", scale)
        ds.setncattr("dataset_kind", kind)
        ds.setncattr("units", "degC" if var == "t15m" else "mm")
        ds.setncattr("prcp_noise_cleaned", "yes (<1e-8 kg m-2 s-1 -> 0)" if var == "prcp" else "n/a")

        v_lat = ds.createVariable("lat_0", "f4", ("lat_0",))
        v_lon = ds.createVariable("lon_0", "f4", ("lon_0",))
        v_lead = ds.createVariable("lead_num", "i4", ("lead",))
        v_lat[:] = native_lat.astype(np.float32)
        v_lon[:] = native_lon.astype(np.float32)
        v_lead[:] = np.arange(1, n_leads + 1, dtype=np.int32)

        v_init = ds.createVariable("init", "i4", ("sample",))
        v_yr = ds.createVariable("source_year", "i4", ("sample",))
        v_mem = ds.createVariable("member_number", "i4", ("sample",))
        v_nmem = ds.createVariable("n_members", "i4", ("sample",))
        v_init[:] = meta_df["init"].astype(int).to_numpy(dtype=np.int32)
        v_yr[:] = meta_df["source_year"].to_numpy(dtype=np.int32)
        v_mem[:] = meta_df["member_number"].to_numpy(dtype=np.int32)
        v_nmem[:] = meta_df["n_members"].to_numpy(dtype=np.int32)

        # Store uncompressed or fast zlib=1 float32 for instant read
        v_val = ds.createVariable(
            "value",
            "f4",
            ("sample", "lead", "lat_0", "lon_0"),
            zlib=False,
            chunksizes=(min(256, max(1, n_samples)), n_leads, nlat, nlon),
        )
        v_val[:] = values


def ingest_glosea6_archive(
    grid_tar_path: str | Path,
    pairs_tar_path: str | Path,
    obs_ssot_nc: str | Path,
    kma62_coords_csv: str | Path,
    interim_dir: str | Path,
    prcp_noise_thresh: float = 1e-8,
) -> dict[str, Any]:
    """Stream the 46,576-file GloSea6 archive once, verify all P0 invariants, and build cubes.

    Outputs under `interim_dir`:
      - grid/W_*.npz, grid/grid_meta.npz, grid/asos66_grid_mapping.parquet
      - cubes/native_{var}_{scale}_{kind}.nc  (26x14 native grid cubes, §8.1)
      - cubes/g1_{var}_{scale}_{kind}.npy     (403 land grid float32 arrays, fast vectorized I/O)
      - cubes/meta_{var}_{scale}_{kind}.parquet
      - periods.parquet (unique valid_start/end, lead, outlook_lead, init, source_year, kind, scale)
      - p0_ingest_report.json
    """
    out = Path(interim_dir)
    cubes_dir = out / "cubes"
    grid_dir = out / "grid"
    cubes_dir.mkdir(parents=True, exist_ok=True)

    geom = load_era5_geometry(obs_ssot_nc)
    pairs = load_model_obs_pairs_index(pairs_tar_path)
    n_pairs_total = len(pairs)
    assert n_pairs_total == 128_084, f"Expected 128084 rows in model_obs_pairs.csv, got {n_pairs_total}"

    # Buffers collected in single pass
    json_meta: dict[str, dict[str, Any]] = {}
    nc_member_counts: dict[str, int] = {}
    native_lat: np.ndarray | None = None
    native_lon: np.ndarray | None = None
    W_g1: sparse.csr_matrix | None = None
    W_g1_dense_T: np.ndarray | None = None
    grid_summary: dict[str, Any] | None = None

    # Store per-(var, scale, kind) chunks in memory (raw prcp in kg m^-2 s^-1 converted using JSON periods)
    # Note: JSON and NC order in tar may vary; store temporary raw arrays keyed by nc_path,
    # then finalize unit conversions once JSON is paired (or immediately if JSON came first).
    # Actually let's check peak memory: 46,576 files -> 23,288 NCs ~ 1.6 GB float32 total!
    # We have 16 GB RAM, and even better, we can process and pack per (var, scale, kind) list
    # once both JSON & NC are seen, releasing temporary dicts as soon as paired!
    pending_json: dict[str, dict[str, Any]] = {}
    pending_nc: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    sample_meta_rows: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    native_chunks: dict[tuple[str, str, str], list[np.ndarray]] = defaultdict(list)
    g1_chunks: dict[tuple[str, str, str], list[np.ndarray]] = defaultdict(list)
    period_rows: list[dict[str, Any]] = []

    # P0 QC counters (§8.2 criteria 1, 7, 8, 10)
    hcst_year_counts_by_init: Counter[str] = Counter()
    spill_2016_leads: Counter[str] = Counter()
    spill_2016_inits: set[str] = set()
    spill_2016_max_end = ""
    fcst_week_year_cross: list[tuple[str, str, str, str]] = []
    prcp_zero_stats: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    prcp_domain_zero_members: list[dict[str, Any]] = []
    prcp_step_samples: dict[tuple[str, str], list[float]] = defaultdict(list)
    unique_periods: dict[str, set[tuple[str, str]]] = defaultdict(set)
    n_json = 0
    n_nc = 0

    def finalize_pair(nc_path: str) -> None:
        nonlocal spill_2016_max_end
        meta = pending_json.pop(nc_path)
        raw_val, member_ids = pending_nc.pop(nc_path)

        var, _, init, kind, scale, fname = nc_path.split("/")
        yr = int(fname.split("_")[-2][:4]) if kind == "HCST" else 0
        n_mem = int(meta["member_count"])
        assert len(member_ids) == n_mem, f"Member count mismatch in {nc_path}: NC={len(member_ids)} JSON={n_mem}"
        assert len(set(member_ids.tolist())) == n_mem, f"Duplicate member IDs in {nc_path}"

        logical_periods = meta["logical_periods"]
        n_leads = len(logical_periods)
        assert raw_val.shape == (n_mem, n_leads, 26, 14), f"Unexpected shape {raw_val.shape} in {nc_path}"

        # Period days per lead & pairs verification
        days_per_lead = np.empty(n_leads, dtype=np.float64)
        for j, lp in enumerate(logical_periods):
            vs, ve, orig_lead = lp["valid_start"], lp["valid_end"], int(lp["original_lead"])
            out_lead = lp.get("outlook_lead")
            expected = pairs.pop((nc_path, j))
            assert expected == (vs, ve, orig_lead), f"Pairs mismatch at {nc_path}[{j}]: {expected} != {(vs, ve, orig_lead)}"

            sd, ed = parse_ymd(vs), parse_ymd(ve)
            nd = (ed - sd).days + 1
            if scale == "week":
                assert nd == 7, f"Expected 7 calendar days for week {nc_path}[{j}], got {nd}"
            days_per_lead[j] = float(nd)

            lead_code = ("W" if scale == "week" else "M") + f"{orig_lead:02d}"
            unique_periods[scale].add((vs, ve))

            # Record period metadata once (on t15m so not duplicated across t15m/prcp)
            if var == "t15m":
                period_rows.append(
                    {
                        "init": init,
                        "kind": kind,
                        "scale": scale,
                        "source_year": yr,
                        "lead_idx": j,
                        "lead": lead_code,
                        "original_lead": orig_lead,
                        "outlook_lead": -1 if out_lead is None else int(out_lead),
                        "valid_start": vs,
                        "valid_end": ve,
                        "n_days": nd,
                        "n_members": n_mem,
                        "regime": _regime_of_init(init),
                    }
                )
                if kind == "FCST" and scale == "week" and vs[:4] != ve[:4]:
                    fcst_week_year_cross.append((init, lead_code, vs, ve))
                elif kind == "HCST" and yr == 2016 and ve >= "20170101":
                    spill_2016_leads[lead_code] += 1
                    spill_2016_inits.add(init)
                    if ve > spill_2016_max_end:
                        spill_2016_max_end = ve

        if var == "t15m" and kind == "HCST" and scale == "week":
            hcst_year_counts_by_init[init] += 1

        # Unit conversion & precipitation precision/zero checks (§2.4, §5.3, §8.1-8.2)
        val_f64 = raw_val.astype(np.float64)
        assert W_g1 is not None and W_g1_dense_T is not None

        if var == "t15m":
            conv = (val_f64 - 273.15).astype(np.float32)
            g1_arr = (conv.reshape(n_mem * n_leads, 364) @ W_g1_dense_T).reshape(n_mem, n_leads, 403).astype(np.float32)
        else:
            assert val_f64.min() >= 0.0, f"Negative prcp in {nc_path}"
            st = prcp_zero_stats[(kind, scale)]
            raw_zero = val_f64 == 0.0
            clean_zero = val_f64 < prcp_noise_thresh
            st["total"] += int(val_f64.size)
            st["raw_zero"] += int(raw_zero.sum())
            st["clean_zero"] += int(clean_zero.sum())

            # Collect positive step diffs on a sample of files for quantization verification (§2.4)
            if len(prcp_step_samples[(kind, scale)]) < 50:
                pos = np.unique(val_f64[val_f64 >= prcp_noise_thresh])
                if len(pos) > 5:
                    diffs = np.diff(pos)
                    diffs = diffs[diffs > 1e-9]
                    if len(diffs) > 0:
                        prcp_step_samples[(kind, scale)].append(float(np.min(diffs)))

            # Check all-domain-zero members (e.g. 20260209 W04 member 174)
            dom_zero = clean_zero.all(axis=(-2, -1))  # (n_mem, n_leads)
            if dom_zero.any():
                for mi, li in zip(*np.nonzero(dom_zero)):
                    prcp_domain_zero_members.append(
                        {
                            "init": init,
                            "kind": kind,
                            "scale": scale,
                            "source_year": yr,
                            "lead": ("W" if scale == "week" else "M") + f"{li + 1:02d}",
                            "member_pos": int(mi),
                            "member_number": int(member_ids[mi]),
                            "n_members": n_mem,
                        }
                    )

            # Interpolated 403-grid 0-tie counts (raw vs clean) on FCST (§2.4, §5.3)
            if kind == "FCST":
                # A bilinear-interpolated value is 0 iff all positive-weight contributing native corners are 0.
                # Equivalent to (W_g1 @ (~zero_flat)) == 0!
                W_bin = (W_g1 > 0).astype(np.float32)
                for tag, zmask in (("raw", raw_zero), ("clean", clean_zero)):
                    pos_flat = (~zmask).reshape(n_mem * n_leads, 364).astype(np.float32)
                    g1_pos_cnt = (pos_flat @ W_bin.T.toarray()).reshape(n_mem, n_leads, 403)
                    n_zero_mem = (g1_pos_cnt == 0).sum(axis=0)  # (n_leads, 403)
                    st[f"{tag}_g1_combos"] += int(n_zero_mem.size)
                    st[f"{tag}_g1_tie2plus"] += int((n_zero_mem >= 2).sum())
                    st[f"{tag}_g1_allzero"] += int((n_zero_mem == n_mem).sum())

            # Clean noise (< 1e-8 kg m-2 s-1 -> 0) then convert to period total mm (§8.1)
            cleaned = np.where(clean_zero, 0.0, val_f64)
            mm = cleaned * (86400.0 * days_per_lead[None, :, None, None])
            assert np.isfinite(mm).all() and mm.min() >= 0.0
            conv = mm.astype(np.float32)
            g1_arr = (conv.reshape(n_mem * n_leads, 364) @ W_g1_dense_T).reshape(n_mem, n_leads, 403).astype(np.float32)
            # Guard tiny negative float rounding
            np.maximum(g1_arr, 0.0, out=g1_arr)

        # Sort members by member_number ascending for deterministic canonical storage
        order = np.argsort(member_ids)
        member_ids_sorted = member_ids[order]
        conv = conv[order]
        g1_arr = g1_arr[order]

        key = (var, scale, kind)
        native_chunks[key].append(conv)
        g1_chunks[key].append(g1_arr)
        regime = _regime_of_init(init)
        for m_id in member_ids_sorted:
            sample_meta_rows[key].append(
                {
                    "init": init,
                    "source_year": yr,
                    "member_number": int(m_id),
                    "n_members": n_mem,
                    "regime": regime,
                }
            )

    # Single-pass streaming read of the 832 MB tar.gz
    with tarfile.open(grid_tar_path, "r|gz", bufsize=1 << 20) as tar:
        for item in tar:
            if not item.isfile():
                continue
            name = item.name
            if name.endswith(".json"):
                n_json += 1
                f = tar.extractfile(item)
                assert f is not None
                meta = json.load(f)
                nc_path = name[:-5] + ".nc"
                json_meta[nc_path] = {"member_count": meta["member_count"], "source_init": meta["source_init"]}
                pending_json[nc_path] = meta
                if nc_path in pending_nc:
                    finalize_pair(nc_path)
            elif name.endswith(".nc"):
                n_nc += 1
                f = tar.extractfile(item)
                assert f is not None
                raw_bytes = f.read()
                with nc.Dataset("mem", memory=raw_bytes) as ds:
                    ds.set_auto_mask(False)
                    lat0 = np.asarray(ds["lat_0"][:], dtype=np.float64)
                    lon0 = np.asarray(ds["lon_0"][:], dtype=np.float64)
                    if native_lat is None:
                        native_lat = lat0
                        native_lon = lon0
                        grid_summary = save_grid_artifacts(
                            grid_dir, geom, native_lat, native_lon, obs_ssot_nc, kma62_coords_csv
                        )
                        W_g1 = sparse.load_npz(grid_dir / "W_g1_bilinear.npz")
                        W_g1_dense_T = W_g1.T.toarray().astype(np.float32)
                    else:
                        assert np.allclose(lat0, native_lat, atol=1e-5) and np.allclose(lon0, native_lon, atol=1e-5), (
                            f"Grid coordinate mismatch in {name}"
                        )
                    ids = np.array([int(s.tobytes().split()[-1]) for s in ds["ensemble0_info"][:]], dtype=np.int32)
                    var_name = next(iter(ds.variables))
                    arr = np.asarray(ds[var_name][:], dtype=np.float32)
                    assert np.isfinite(arr).all() and np.max(np.abs(arr)) < 1e10, f"Invalid values in {name}"
                    nc_member_counts[name] = len(ids)
                pending_nc[name] = (arr, ids)
                if name in pending_json:
                    finalize_pair(name)

    assert n_json == 23_288 and n_nc == 23_288, f"Expected 23288 JSON & NC, got {n_json}, {n_nc}"
    assert not pending_json and not pending_nc, "Unpaired JSON/NC files remaining"
    assert not pairs, f"{len(pairs)} rows in model_obs_pairs.csv not matched"
    assert native_lat is not None and native_lon is not None and grid_summary is not None

    # Verify HCST counts: 5,592 total (218*24 + 12*30 = 5232 + 360 = 5592), 24y-only = 5,520
    hcst_total_cases = sum(hcst_year_counts_by_init.values())
    hcst_24y_cases = sum(min(24, c) for c in hcst_year_counts_by_init.values())
    assert hcst_total_cases == 5592, f"Expected 5592 HCST cases, got {hcst_total_cases}"
    assert hcst_24y_cases == 5520, f"Expected 5520 24y HCST cases, got {hcst_24y_cases}"
    assert len(unique_periods["week"]) == 6277
    assert len(unique_periods["mon"]) == 370
    assert sum(spill_2016_leads.values()) == 240
    assert spill_2016_max_end == "20170331"
    assert len(fcst_week_year_cross) == 24

    # Write consolidated native NetCDF4 cubes + G1 fast float32 arrays + Parquet indices
    cube_shapes: dict[str, list[int]] = {}
    for (var, scale, kind), chunks in native_chunks.items():
        meta_df = pd.DataFrame(sample_meta_rows[(var, scale, kind)])
        # Canonical sort by (init, source_year, member_number)
        sort_idx = np.lexsort(
            (meta_df["member_number"].to_numpy(), meta_df["source_year"].to_numpy(), meta_df["init"].to_numpy())
        )
        meta_df = meta_df.iloc[sort_idx].reset_index(drop=True)
        native_all = np.concatenate(chunks, axis=0)[sort_idx]
        g1_all = np.concatenate(g1_chunks[(var, scale, kind)], axis=0)[sort_idx]

        tag = f"{var}_{scale}_{kind.lower()}"
        _write_native_cube_nc(
            cubes_dir / f"native_{tag}.nc", native_all, meta_df, native_lat, native_lon, var, scale, kind
        )
        np.save(cubes_dir / f"g1_{tag}.npy", g1_all)
        meta_df.to_parquet(cubes_dir / f"meta_{tag}.parquet", index=False)
        cube_shapes[tag] = list(native_all.shape)

        # Free RAM promptly
        chunks.clear()
        g1_chunks[(var, scale, kind)].clear()

    periods_df = pd.DataFrame(period_rows).sort_values(
        ["scale", "kind", "init", "source_year", "lead_idx"]
    ).reset_index(drop=True)
    periods_df.to_parquet(out / "periods.parquet", index=False)

    # Format prcp zero stats
    prcp_stats_out: dict[str, Any] = {}
    for (kind, scale), st in prcp_zero_stats.items():
        tot = st["total"]
        entry: dict[str, Any] = {
            "total": tot,
            "raw_zero_pct": round(100.0 * st["raw_zero"] / tot, 4),
            "clean_zero_pct": round(100.0 * st["clean_zero"] / tot, 4),
            "min_positive_step_kg_m2_s": float(np.median(prcp_step_samples[(kind, scale)]))
            if prcp_step_samples[(kind, scale)]
            else None,
        }
        if kind == "FCST":
            entry["raw_g1_combos"] = st["raw_g1_combos"]
            entry["raw_g1_tie2plus"] = st["raw_g1_tie2plus"]
            entry["raw_g1_allzero"] = st["raw_g1_allzero"]
            entry["clean_g1_tie2plus"] = st["clean_g1_tie2plus"]
            entry["clean_g1_allzero"] = st["clean_g1_allzero"]
        prcp_stats_out[f"{kind}_{scale}"] = entry

    report = {
        "n_json_files": n_json,
        "n_nc_files": n_nc,
        "n_pairs_matched": n_pairs_total,
        "n_inits": len(hcst_year_counts_by_init),
        "hcst_total_cases": hcst_total_cases,
        "hcst_24y_cases": hcst_24y_cases,
        "hcst_year_distribution": dict(Counter(hcst_year_counts_by_init.values())),
        "unique_periods": {k: len(v) for k, v in unique_periods.items()},
        "spill_2016": {
            "n_inits": len(spill_2016_inits),
            "total_combos": int(sum(spill_2016_leads.values())),
            "week_combos": int(sum(v for k, v in spill_2016_leads.items() if k.startswith("W"))),
            "mon_combos": int(sum(v for k, v in spill_2016_leads.items() if k.startswith("M"))),
            "max_valid_end": spill_2016_max_end,
        },
        "fcst_week_year_cross_count": len(fcst_week_year_cross),
        "prcp_zero_stats": prcp_stats_out,
        "prcp_domain_zero_members": prcp_domain_zero_members,
        "grid_summary": grid_summary,
        "cube_shapes": cube_shapes,
    }
    with (out / "p0_ingest_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report
