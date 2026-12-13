"""CLI regression tests on 5 representative dates and real-SSOT observation-mutation leakage tests (§12)."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
import pytest

from ocp.clim.calendar import parse_ymd
from ocp.config import GEMINI_ROOT, load_experiment_config
from ocp.grid.geometry import load_era5_geometry
from ocp.io.output import verify_grid_netcdf_qc
from ocp.pipeline.cli import run_operational_correction


def _extract_selected_inits(tar_path: Path, inits: set[str], dest: Path) -> None:
    """Stream-extract ONLY files matching the specified init dates (zero future files, never full unpack)."""
    with tarfile.open(tar_path, "r|gz", bufsize=1 << 20) as tar:
        for item in tar:
            if not item.isfile():
                continue
            parts = item.name.split("/")
            if len(parts) >= 3 and parts[2] in inits:
                target = dest / item.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(item) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)


@pytest.mark.slow
def test_cli_five_representative_dates_and_obs_mutation_leakage(tmp_path: Path):
    """§12: CLI regression on 5 representative dates + future-deletion + obs-mutation leakage tests."""
    cfg = load_experiment_config()
    op_cfg_path = GEMINI_ROOT / "configs" / "operational.yaml"
    if not op_cfg_path.exists():
        pytest.skip("Run P3 & P4 first to generate configs/operational.yaml")

    obs_nc = cfg["resolved_paths"]["obs_ssot_nc"]
    grid_tar = cfg["resolved_paths"]["raw_grid_tar"]
    geom = load_era5_geometry(obs_nc)
    rep_dates = cfg["representative_cli_dates"]  # 20220829, 20240819, 20260209, 20260406, 20260727

    # Single streaming pass extracts ONLY the 5 representative dates into tmp archive
    full_arch = tmp_path / "arch_5dates"
    _extract_selected_inits(grid_tar, set(rep_dates), full_arch)

    cli_bin = GEMINI_ROOT / ".venv" / "bin" / "ocp-correct"
    for d in rep_dates:
        # Build strict future-free archive containing ONLY dates <= d (§12: 미래 파일을 지운 상태)
        no_future_arch = tmp_path / f"arch_upto_{d}"
        for var in ("t15m", "prcp"):
            for dd in rep_dates:
                if dd <= d:
                    src = full_arch / var / "NATIVE" / dd
                    dst = no_future_arch / var / "NATIVE" / dd
                    if src.exists():
                        shutil.copytree(src, dst)

        out_dir = tmp_path / f"out_{d}"
        cmd = [
            str(cli_bin),
            "--init", d,
            "--archive", str(no_future_arch),
            "--obs", str(obs_nc),
            "--config", str(op_cfg_path),
            "--out", str(out_dir),
            "--target", "kma62",
            "--tercile-ref", "obs_clim",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert "[ocp-correct] Completed" in proc.stdout

        # Re-read all 4 NetCDF files and verify QC invariants
        for v_tag, var_code in (("t2m", "t15m"), ("prcp", "prcp")):
            for sc in ("week", "mon"):
                nc_p = out_dir / f"ocp_{v_tag}_{sc}_{d}.nc"
                assert nc_p.exists()
                qc = verify_grid_netcdf_qc(nc_p, geom, var_code)
                assert qc["qc_passed"]
                csv_p = out_dir / f"ocp_{v_tag}_{sc}_{d}_area_mean.csv"
                assert csv_p.exists()
                am_df = pd.read_csv(csv_p)
                assert set(am_df["region"].unique()) == {"all", "south", "north"}

        # Check Pre_Task compatible 4 files under kma62/
        kma_dir = out_dir / "kma62"
        for fn in (
            "glosea6_asos_deterministic.csv",
            "hcst_reference_summary.csv",
            "glosea6_asos_probability.csv.gz",
            "glosea6_asos_corrected_members.csv.gz",
        ):
            assert (kma_dir / fn).exists(), f"Missing kma62 file {fn}"

        # Future-file invariance check on 20240819: running with future dates present in archive == without future dates
        if d == "20240819":
            out_with_future = tmp_path / "out_20240819_with_future"
            run_operational_correction(
                init_date=d, archive_dir=full_arch, obs_nc=obs_nc, config_path=op_cfg_path, out_dir=out_with_future
            )
            for v_tag in ("t2m", "prcp"):
                for sc in ("week", "mon"):
                    with nc.Dataset(out_dir / f"ocp_{v_tag}_{sc}_{d}.nc") as ds1, nc.Dataset(
                        out_with_future / f"ocp_{v_tag}_{sc}_{d}.nc"
                    ) as ds2:
                        assert np.allclose(ds1["corrected_members"][:], ds2["corrected_members"][:], equal_nan=True)

    # ---- Real SSOT observation-mutation leakage test on 20240819 (§12 lines 795-797) ----
    # Corrupt ALL observations after 2021-01-31 (outside BOTH fit_allowed_dates (<=2017) & clim_allowed_dates (<=2021-01))
    mut_obs = tmp_path / "mutated_obs.nc"
    shutil.copy2(obs_nc, mut_obs)
    origin = dt.date(1991, 1, 1)
    cut_idx = (dt.date(2021, 2, 1) - origin).days
    with nc.Dataset(mut_obs, "r+") as ds_m:
        ds_m["t2m"][cut_idx:] = 999.0
        ds_m["tp"][cut_idx:] = 999.0

    # Use ONLY 20240819 in archive (no prior inits, clean single-issue check)
    single_arch = tmp_path / "arch_single_20240819"
    for var in ("t15m", "prcp"):
        shutil.copytree(full_arch / var / "NATIVE" / "20240819", single_arch / var / "NATIVE" / "20240819")

    out_clean = tmp_path / "leak_clean"
    out_mut = tmp_path / "leak_mut"
    m_clean = run_operational_correction(
        init_date="20240819", archive_dir=single_arch, obs_nc=obs_nc, config_path=op_cfg_path, out_dir=out_clean
    )
    m_mut = run_operational_correction(
        init_date="20240819", archive_dir=single_arch, obs_nc=mut_obs, config_path=op_cfg_path, out_dir=out_mut
    )
    assert m_clean["obs_ssot_sha256"] != m_mut["obs_ssot_sha256"]

    # Every numerical array in all 4 NetCDF outputs must be bit-for-bit identical!
    for v_tag in ("t2m", "prcp"):
        for sc in ("week", "mon"):
            with nc.Dataset(out_clean / f"ocp_{v_tag}_{sc}_20240819.nc") as d1, nc.Dataset(
                out_mut / f"ocp_{v_tag}_{sc}_20240819.nc"
            ) as d2:
                for arr_name in ("corrected_members", "ens_mean", "anomaly", "quantiles", "prob_bn", "prob_nn", "prob_an", "clim_mean", "clim_p33", "clim_p66"):
                    assert np.array_equal(d1[arr_name][:], d2[arr_name][:], equal_nan=True), f"Leakage in {v_tag}_{sc} {arr_name}!"
