"""Unit & integration tests for P0 passing criteria (§8.2 criteria 1–10)."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from ocp.clim.calendar import clim_calendar_intervals, parse_ymd
from ocp.config import load_experiment_config
from ocp.grid.geometry import load_era5_geometry, verify_interpolation_weights


def test_p0_calendar_rules():
    """§8.2 criterion 9: leap year week, Feb 29 start, year-crossing week, Feb monthly."""
    # 1. 2024-02-26 week -> 7 days every year (Feb 26..Mar 4 in non-leap, Feb 26..Mar 3 in leap)
    ivs = clim_calendar_intervals(dt.date(2024, 2, 26), "week", (1991, 2020))
    assert len(ivs) == 30
    for yr, s, e in ivs:
        assert (e - s).days == 6
        assert s == dt.date(yr, 2, 26)
        expected_e = dt.date(yr, 3, 3) if (yr % 4 == 0 and (yr % 100 != 0 or yr % 400 == 0)) else dt.date(yr, 3, 4)
        assert e == expected_e

    # 2. Feb 29 start -> Mar 1 in non-leap years, Feb 29 in leap years
    ivs_29 = clim_calendar_intervals(dt.date(2024, 2, 29), "week", (1991, 2020))
    assert len(ivs_29) == 30
    for yr, s, e in ivs_29:
        assert (e - s).days == 6
        if yr % 4 == 0:
            assert s == dt.date(yr, 2, 29)
        else:
            assert s == dt.date(yr, 3, 1)

    # 3. Year-crossing week 2022-12-26..2023-01-01 -> rolls into yr+1 (2020 -> 2021-01-01)
    ivs_yc = clim_calendar_intervals(dt.date(2022, 12, 26), "week", (1991, 2020))
    assert ivs_yc[-1] == (2020, dt.date(2020, 12, 26), dt.date(2021, 1, 1))

    # 4. February monthly -> actual days (29 in leap, 28 in non-leap)
    ivs_feb = clim_calendar_intervals(dt.date(2024, 2, 1), "mon", (1991, 2020))
    assert len(ivs_feb) == 30
    for yr, s, e in ivs_feb:
        assert s == dt.date(yr, 2, 1)
        assert (e - s).days + 1 == (29 if yr % 4 == 0 else 28)

    # 5. Exclusion overlap removes overlapping sample (Exp A leaves 29)
    ivs_excl = clim_calendar_intervals(
        dt.date(2000, 7, 1), "mon", (1991, 2020), exclude_intervals=[(dt.date(2000, 7, 1), dt.date(2000, 7, 31))]
    )
    assert len(ivs_excl) == 29
    assert all(yr != 2000 for yr, _, _ in ivs_excl)


def test_p0_ingested_invariants():
    """Verify all §8.2 criteria on generated P0 interim outputs."""
    cfg = load_experiment_config()
    interim = cfg["resolved_paths"]["interim_dir"]
    summary_path = interim / "p0_full_summary.json"
    assert summary_path.exists(), "Run scripts/run_p0.py before P0 integration tests"

    with summary_path.open("r", encoding="utf-8") as f:
        rep = json.load(f)

    ing = rep["ingest"]
    # Criterion 1: Meta & counts
    assert ing["n_json_files"] == 23288
    assert ing["n_nc_files"] == 23288
    assert ing["n_pairs_matched"] == 128084
    assert ing["n_inits"] == 230
    assert ing["hcst_total_cases"] == 5592
    assert ing["hcst_24y_cases"] == 5520
    assert ing["unique_periods"] == {"week": 6277, "mon": 370}

    # Criterion 4: Special cases (regime shifts, 20260406 abnormal members, 20260209 W04 all-zero member)
    periods = pd.read_parquet(interim / "periods.parquet")
    p_0406_w = periods[(periods["init"] == "20260406") & (periods["kind"] == "FCST") & (periods["scale"] == "week")]
    p_0406_m = periods[(periods["init"] == "20260406") & (periods["kind"] == "FCST") & (periods["scale"] == "mon")]
    assert int(p_0406_w["n_members"].iloc[0]) == 58
    assert int(p_0406_m["n_members"].iloc[0]) == 52

    p_0829_w = periods[(periods["init"] == "20220829") & (periods["kind"] == "FCST") & (periods["scale"] == "week")]
    p_0829_m = periods[(periods["init"] == "20220829") & (periods["kind"] == "FCST") & (periods["scale"] == "mon")]
    assert int(p_0829_w["n_members"].iloc[0]) == 24
    assert int(p_0829_m["n_members"].iloc[0]) == 40

    fcst_dom_zero = [d for d in ing["prcp_domain_zero_members"] if d["kind"] == "FCST"]
    assert len(fcst_dom_zero) == 1
    assert fcst_dom_zero[0]["init"] == "20260209"
    assert fcst_dom_zero[0]["lead"] == "W04"
    assert fcst_dom_zero[0]["member_number"] == 174

    # Criterion 5: Bilinear weights
    geom = load_era5_geometry(cfg["resolved_paths"]["obs_ssot_nc"])
    gm = np.load(interim / "grid" / "grid_meta.npz")
    W_g1 = sparse.load_npz(interim / "grid" / "W_g1_bilinear.npz")
    ic = verify_interpolation_weights(W_g1, gm["native_lat"], gm["native_lon"], geom.land_lat, geom.land_lon)
    assert ic["n_positive_native_cells"] == 107
    assert ic["counts_by_npts"] == {1: 3, 2: 61, 4: 339}

    # Criterion 6: Zero missing ERA5 & 871 G2 cells
    assert rep["obs_periods"]["week"]["era5_land_missing"] == 0
    assert rep["obs_periods"]["week"]["era5_g2_missing"] == 0
    assert rep["obs_periods"]["mon"]["era5_land_missing"] == 0
    assert rep["obs_periods"]["mon"]["era5_g2_missing"] == 0
    assert ing["grid_summary"]["n_g2_era5_cells"] == 871
    assert ing["grid_summary"]["n_g2_era5_outside_land_mask"] == 468

    # Criterion 7: Prcp zero stats raw & clean match §2.4 and §5.3
    ps = ing["prcp_zero_stats"]
    assert abs(ps["HCST_week"]["raw_zero_pct"] - 14.2738) < 0.02
    assert abs(ps["HCST_week"]["clean_zero_pct"] - 14.5548) < 0.02
    assert abs(ps["HCST_mon"]["raw_zero_pct"] - 0.6495) < 0.02
    assert abs(ps["HCST_mon"]["clean_zero_pct"] - 3.4626) < 0.02
    assert abs(ps["FCST_week"]["raw_zero_pct"] - 28.8527) < 0.02
    assert abs(ps["FCST_mon"]["clean_zero_pct"] - 9.1712) < 0.02
    assert ps["FCST_week"]["raw_g1_tie2plus"] == 608219
    assert ps["FCST_week"]["clean_g1_tie2plus"] == 608293
    assert ps["FCST_week"]["clean_g1_allzero"] == 361
    assert ps["FCST_mon"]["raw_g1_tie2plus"] == 92979
    assert ps["FCST_mon"]["clean_g1_tie2plus"] == 95296
    assert ps["FCST_mon"]["clean_g1_allzero"] == 0

    # Criterion 2 & 3: Pre_Task daily ASOS diff (5d / 29d) & DQM reproduction
    ptm = rep["pretask_and_members"]
    assert ptm["daily_obs_diff"]["t15m_diff_gt_0_001_count"] == 5
    assert ptm["daily_obs_diff"]["prcp_diff_gt_0_001_count"] == 29
    assert ptm["pretask_dqm_reproduction"]["20221219_W02"]["max_err_valid_end_year_axis"] < 1e-10
    assert ptm["pretask_dqm_reproduction"]["20221219_W02"]["max_err_init_year_axis"] > 0.01

    # Criterion 8: Member spread & adjacent init HCST correlation
    adj = ptm["member_difference_diagnostics"]["adjacent_init_hcst_corr"]
    assert 0.55 < adj["week"]["same_member_corr"] < 0.75
    assert 0.80 < adj["mon"]["same_member_corr"] < 0.95
    assert adj["week"]["shifted_member_corr"] < 0.0

    # Criterion 10: 2016 spill (240 = 136 week + 104 mon, max 20170331) & 24 year-crossing FCST weeks
    sp = ing["spill_2016"]
    assert sp["n_inits"] == 52
    assert sp["total_combos"] == 240
    assert sp["week_combos"] == 136
    assert sp["mon_combos"] == 104
    assert sp["max_valid_end"] == "20170331"
    assert ing["fcst_week_year_cross_count"] == 24
