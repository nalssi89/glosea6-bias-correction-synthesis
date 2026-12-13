"""Run P0 data ingestion, ERA5/ASOS period aggregation, Pre_Task reconciliation, and QC checks (§8.1-8.2)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from scipy import sparse

from ocp.config import load_experiment_config
from ocp.grid.geometry import load_era5_geometry
from ocp.io.ingest import ingest_glosea6_archive
from ocp.io.obs import load_daily_obs_store, verify_and_export_obs_periods
from ocp.io.pretask import run_p0_pretask_and_member_diagnostics


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_experiment_config()
    p = cfg["resolved_paths"]
    interim = p["interim_dir"]

    print("[P0.1] Streaming GloSea6 archive & building native (26x14) + G1 (403) cubes...")
    ingest_report = ingest_glosea6_archive(
        grid_tar_path=p["raw_grid_tar"],
        pairs_tar_path=p["raw_pairs_tar"],
        obs_ssot_nc=p["obs_ssot_nc"],
        kma62_coords_csv=p["kma62_coords_csv"],
        interim_dir=interim,
        prcp_noise_thresh=float(cfg["data"]["prcp_noise_threshold_kg_m2_s"]),
    )
    print(f"  Done in {time.perf_counter() - t0:.1f}s | NCs={ingest_report['n_nc_files']}, pairs={ingest_report['n_pairs_matched']}")
    print(f"  HCST cases={ingest_report['hcst_total_cases']} (24y={ingest_report['hcst_24y_cases']})")
    print(f"  Unique periods={ingest_report['unique_periods']}")
    print(f"  2016 spill={ingest_report['spill_2016']}, FCST week year-cross={ingest_report['fcst_week_year_cross_count']}")
    print(f"  G2 ERA5 cells={ingest_report['grid_summary']['n_g2_era5_cells']} (outside land={ingest_report['grid_summary']['n_g2_era5_outside_land_mask']})")

    t1 = time.perf_counter()
    print("[P0.2] Aggregating SSOT ERA5 (403 land + 107 G2) & ASOS (66 + KMA62) observations...")
    geom = load_era5_geometry(p["obs_ssot_nc"])
    W_g2_obs = sparse.load_npz(interim / "grid" / "W_g2_era5_to_107.npz")
    obs_store = load_daily_obs_store(p["obs_ssot_nc"], geom, W_g2_obs=W_g2_obs)
    periods_df = pd.read_parquet(interim / "periods.parquet")
    obs_summary = verify_and_export_obs_periods(obs_store, periods_df, interim / "obs")
    print(f"  Done in {time.perf_counter() - t1:.1f}s | {obs_summary}")

    t2 = time.perf_counter()
    print("[P0.3] Running Pre_Task reconciliation (RAW/HCST/DQM/ASOS daily) & member diagnostics (§2.5-2.6)...")
    pt_report = run_p0_pretask_and_member_diagnostics(interim, obs_store, p["pretask_tar"])
    print(f"  Done in {time.perf_counter() - t2:.1f}s")
    print("  Daily ASOS diff:", pt_report["daily_obs_diff"])
    print("  Pre_Task DQM repro:", pt_report["pretask_dqm_reproduction"])
    print("  Adjacent HCST corr:", pt_report["member_difference_diagnostics"]["adjacent_init_hcst_corr"])
    print("  FCST lag corr:", pt_report["member_difference_diagnostics"]["fcst_member_lag_corr"])

    full_summary = {
        "ingest": ingest_report,
        "obs_periods": obs_summary,
        "pretask_and_members": pt_report,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with (interim / "p0_full_summary.json").open("w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)
    print(f"[P0 COMPLETE] Total elapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
