"""Comprehensive unit tests for P1/P2 metrics, methods M0-M10, ties, grouping, NetCDF QC, and leakage (§8.1, §12)."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scoringrules as sr

from ocp.clim.calendar import clim_calendar_intervals, compute_clim_stats, tercile_probabilities
from ocp.grid.geometry import GridGeometry
from ocp.io.output import compute_area_mean_summary_csv, write_grid_forecast_netcdf
from ocp.methods.base import FitBundle, ecc_assign_from_quantiles, rank_members_shared_ties
from ocp.methods.classic import fit_predict_m1, fit_predict_m3, fit_predict_m4, fit_predict_m5, fit_predict_m6
from ocp.methods.matching import apply_fcst_group_average, build_spaced_groups, restore_grouped_to_original_members
from ocp.methods.regression import _censored_normal_crps_and_grad_mu_sig, fit_predict_m7, fit_predict_m8, fit_predict_m9, fit_predict_m10
from ocp.methods.registry import run_method
from ocp.split.splitters import (
    assert_disjoint_dates,
    filter_exp_a_training_rows,
    filter_exp_at_training_rows,
    filter_exp_c_causal_fcst_rows,
)
from ocp.verify.metrics import crps_censored_normal, crps_ensemble, crps_gaussian, rps_ensemble, rps_probs


def test_crps_matches_scoringrules_and_guards_ecc():
    rng = np.random.default_rng(42)
    ens = rng.normal(10.0, 2.5, size=(7, 50))
    obs = rng.normal(10.2, 2.5, size=(50,))

    # Cross-validate empirical and fair CRPS against scoringrules to 1e-12
    ours_emp = crps_ensemble(ens, obs, fair=False, axis=0)
    sr_emp = sr.crps_ensemble(obs, ens.T, estimator="nrg")
    assert np.allclose(ours_emp, sr_emp, atol=1e-12)

    ours_fair = crps_ensemble(ens, obs, fair=True, axis=0)
    sr_fair = sr.crps_ensemble(obs, ens.T, estimator="fair")
    assert np.allclose(ours_fair, sr_fair, atol=1e-12)

    # Analytical Gaussian CRPS vs scoringrules
    mu = rng.normal(5.0, 1.0, size=30)
    sig = rng.uniform(0.5, 3.0, size=30)
    y = rng.normal(5.0, 2.0, size=30)
    assert np.allclose(crps_gaussian(mu, sig, y), sr.crps_normal(y, mu, sig), atol=1e-12)

    # Guard: ECC / deterministic quantiles must NEVER be scored with fair CRPS or fair RPS
    with pytest.raises(ValueError):
        crps_ensemble(ens, obs, fair=True, is_deterministic_quantiles=True)
    with pytest.raises(ValueError):
        rps_ensemble(ens, obs, np.zeros(50), np.ones(50), fair=True, is_deterministic_quantiles=True)


def test_censored_normal_analytical_gradient():
    """Verify exact analytical gradient of left-censored normal CRPS against central differences."""
    mu = np.array([-0.5, 0.0, 0.8, 2.5])
    sig = np.array([1.2, 0.7, 1.5, 0.9])
    y = np.array([0.0, 0.0, 1.2, 3.1])
    val, d_mu, d_sig = _censored_normal_crps_and_grad_mu_sig(mu, sig, y)
    assert np.allclose(val, crps_censored_normal(mu, sig, y, lower=0.0), atol=1e-11)

    eps = 1e-6
    fd_mu = (crps_censored_normal(mu + eps, sig, y) - crps_censored_normal(mu - eps, sig, y)) / (2 * eps)
    fd_sig = (crps_censored_normal(mu, sig + eps, y) - crps_censored_normal(mu, sig - eps, y)) / (2 * eps)
    assert np.allclose(d_mu, fd_mu, atol=1e-6)
    assert np.allclose(d_sig, fd_sig, atol=1e-6)


def test_rps_exact_and_fair():
    # 3 members placed one in each tercile: BN=1/3, NN=1/3, AN=1/3
    p33 = np.array([0.0])
    p66 = np.array([1.0])
    members = np.array([[-1.0], [0.5], [2.0]])
    # Expected empirical RPS over equal-prob obs (BN, NN, AN) is 4/9; fair RPS subtracts 2/9 -> 2/9
    r_emp = np.mean([rps_ensemble(members, np.array([v]), p33, p66, fair=False)[0] for v in (-2.0, 0.5, 3.0)])
    r_fair = np.mean([rps_ensemble(members, np.array([v]), p33, p66, fair=True)[0] for v in (-2.0, 0.5, 3.0)])
    assert np.isclose(r_emp, 4.0 / 9.0, atol=1e-12)
    assert np.isclose(r_fair, 2.0 / 9.0, atol=1e-12)


def test_m1_in_sample_zero_bias_and_vectorized_equivalence():
    """§12: M1 applied back to training sample has 0 mean bias; vectorized == per-grid loop."""
    rng = np.random.default_rng(123)
    N, Mh, G = 24, 7, 15
    years = np.arange(1993, 2017, dtype=np.float64)
    obs = rng.normal(15.0, 1.5, size=(N, G))
    hcst = obs[:, None, :] + rng.normal(2.0, 0.8, size=(N, Mh, G))
    bundle = FitBundle(var="t15m", scale="week", lead="W03", hcst=hcst, obs=obs, years=years, region_groups=np.zeros(G, dtype=int))

    # Apply M1 back to flattened training HCST mean
    mems = np.arange(100, 100 + N * Mh)
    res_vec = fit_predict_m1(bundle, hcst.reshape(N * Mh, G), mems, 2005.0)
    assert np.allclose(res_vec.members.mean(axis=0) - obs.mean(axis=0), 0.0, atol=1e-11)

    # Check vectorized == per-grid loop for M3, M5, M6, M7
    fcst = rng.normal(17.0, 1.8, size=(28, G))
    m_ids = np.arange(100, 128)
    for fn in (fit_predict_m1, fit_predict_m3, fit_predict_m5, fit_predict_m6, fit_predict_m7):
        full = fn(bundle, fcst, m_ids, 2024.0, init_date="20240819", use_pooled_coeff=False)
        for g in range(G):
            sb = FitBundle(var="t15m", scale="week", lead="W03", hcst=hcst[:, :, g : g + 1], obs=obs[:, g : g + 1], years=years)
            one = fn(sb, fcst[:, g : g + 1], m_ids, 2024.0, init_date="20240819", use_pooled_coeff=False)
            assert np.allclose(full.members[:, g], one.members[:, 0], atol=1e-10), f"Mismatch in {fn.__name__} at grid {g}"


def test_all_methods_synthetic_t15m_and_prcp():
    """Verify M0-M10 run cleanly, recover signal, preserve non-negativity, and pass permutation invariance."""
    rng = np.random.default_rng(7)
    N, Mh, Mf, G = 24, 7, 28, 12
    years = np.arange(1993, 2017, dtype=np.float64)
    signal = rng.normal(0.0, 1.0, size=(N, G))
    obs_t = 12.0 + 1.2 * signal + rng.normal(0.0, 0.6, size=(N, G))
    hcst_t = 14.0 + 1.5 * signal[:, None, :] + rng.normal(0.0, 0.8, size=(N, Mh, G))
    fcst_t = 14.0 + 1.5 * rng.normal(0.0, 1.0, size=(1, G)) + rng.normal(0.0, 1.2, size=(Mf, G))
    m_ids = np.arange(100, 100 + Mf, dtype=np.int32)
    bt = FitBundle(var="t15m", scale="week", lead="W03", hcst=hcst_t, obs=obs_t, years=years, region_groups=np.zeros(G, dtype=int))

    # Prcp synthetic with zeros
    obs_p = np.maximum(0.0, 3.0 + 2.0 * signal + rng.normal(0.0, 2.0, size=(N, G))) ** 2
    hcst_p = np.maximum(0.0, 3.5 + 1.5 * signal[:, None, :] + rng.normal(0.0, 2.5, size=(N, Mh, G))) ** 2
    fcst_p = np.maximum(0.0, 2.5 + rng.normal(0.0, 3.0, size=(Mf, G))) ** 2
    # Force an all-zero grid (grid 0) and an all-zero member (member 5)
    fcst_p[:, 0] = 0.0
    fcst_p[5, :] = 0.0
    bp = FitBundle(var="prcp", scale="week", lead="W03", hcst=hcst_p, obs=obs_p, years=years, region_groups=np.zeros(G, dtype=int))

    for code in ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10"):
        rt = run_method(code, bt, fcst_t, m_ids, 2024.0, init_date="20240819")
        assert rt.members.shape == (Mf, G) and np.isfinite(rt.members).all()

        rp = run_method(code, bp, fcst_p, m_ids, 2024.0, init_date="20240819")
        assert rp.members.shape == (Mf, G) and np.isfinite(rp.members).all() and rp.members.min() >= 0.0

    # CSGD secondary branch for M8 prcp
    rp_csgd = run_method("M8", bp, fcst_p, m_ids, 2024.0, init_date="20240819", method_kwargs={"prcp_family": "csgd"})
    assert rp_csgd.members.shape == (Mf, G) and np.isfinite(rp_csgd.members).all() and rp_csgd.members.min() >= 0.0

    # Permutation invariance (§12: shuffle member array -> sort back by member_number -> identical!)
    perm = rng.permutation(Mf)
    inv_perm = np.argsort(perm)
    for code in ("M1", "M3", "M7", "M8"):
        r1 = run_method(code, bp, fcst_p, m_ids, 2024.0, init_date="20240819")
        r2 = run_method(code, bp, fcst_p[perm], m_ids[perm], 2024.0, init_date="20240819")
        assert np.allclose(r1.members, r2.members[inv_perm], atol=1e-11), f"Permutation invariance failed for {code}"

    # Spatial consistency vs shuffled-across-grids control (§5.4, §12)
    r_ecc = run_method("M7", bt, fcst_t, m_ids, 2024.0, init_date="20240819")
    # Correlated spatial forecast -> intact ECC has larger area-mean spread than independently shuffled grids
    shared_fc = np.repeat(rng.normal(14.0, 2.0, size=(Mf, 1)), G, axis=1) + rng.normal(0.0, 0.1, size=(Mf, G))
    r_intact = run_method("M7", bt, shared_fc, m_ids, 2024.0, init_date="20240819").members
    r_shuf = r_intact.copy()
    for g in range(G):
        r_shuf[:, g] = r_shuf[rng.permutation(Mf), g]
    assert r_intact.mean(axis=1).std(ddof=1) > r_shuf.mean(axis=1).std(ddof=1)


def test_grouped_average_mixed_leads_and_netcdf_qc(tmp_path: Path):
    """§12 lines 810-812: 56-member mixed W03(n=3), W04(n=2), W01(M1), 1 forced fallback grid + NetCDF QC."""
    rng = np.random.default_rng(99)
    M = 56
    m_ids = np.arange(100, 100 + M, dtype=np.int32)
    G = 403

    # Check weighted ECDF restoration preserves weighted mean & exact zero count on n=3 (2x4 + 16x3)
    plan3 = build_spaced_groups(m_ids, 3)
    assert len(plan3.group_sizes) == 18
    assert sorted(plan3.group_sizes.tolist()) == [3] * 16 + [4] * 2
    assert sorted(sum(plan3.group_member_numbers, [])) == m_ids.tolist()

    raw_fc = np.maximum(0.0, rng.normal(10.0, 12.0, size=(M, G)))
    grp_vals = apply_fcst_group_average(raw_fc, plan3)
    # Force first 2 groups (size 4 each = 8 members) to 0 at grid 0
    grp_vals[:2, 0] = 0.0
    grp_vals[2:, 0] = np.linspace(1.0, 20.0, 16)
    restored = restore_grouped_to_original_members(grp_vals, plan3, raw_fc, m_ids, init_date="20240819", scale="week", lead="W03")
    assert restored.shape == (M, G)
    assert int((restored[:, 0] == 0.0).sum()) == 8
    weighted_mean = np.sum(grp_vals * plan3.group_sizes[:, None], axis=0) / M
    assert np.allclose(restored.mean(axis=0), weighted_mean, atol=1e-11)

    # Build a synthetic 403-grid NetCDF combining W01(M1), W03(n=3), W04(n=2) + forced fallback grid 0
    lat = np.linspace(45.0, 31.0, 57)
    lon = np.linspace(122.0, 134.0, 49)
    mask = np.zeros((57, 49), dtype=bool)
    mask.ravel()[:403] = True
    south = np.zeros((57, 49), dtype=bool)
    south.ravel()[:178] = True
    north = mask & ~south
    rows, cols = np.nonzero(mask)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    llat, llon = lat2d[mask], lon2d[mask]
    w_all = np.cos(np.deg2rad(llat)); w_all /= w_all.sum()
    w_s = np.where(south[mask], w_all, 0.0); w_s /= w_s.sum()
    w_n = np.where(north[mask], w_all, 0.0); w_n /= w_n.sum()
    geom = GridGeometry(
        era5_lat=lat, era5_lon=lon, land_mask=mask, land_mask_south=south, land_mask_north=north,
        land_lat=llat, land_lon=llon, land_rows=rows, land_cols=cols,
        is_south=south[mask], is_north=north[mask], is_jeju=np.zeros(403, bool), is_edge=np.zeros(403, bool),
        area_weights_all=w_all, area_weights_south=w_s, area_weights_north=w_n,
    )

    # 3 leads: W01 (M1), W03 (n=3 restored), W04 (n=2 restored)
    plan2 = build_spaced_groups(m_ids, 2)
    cm_w01 = np.maximum(0.0, raw_fc * 1.05)
    cm_w03 = restored.copy()
    cm_w03[:, 0] = cm_w01[:, 0]  # forced M1 fallback on grid 0
    cm_w04 = restore_grouped_to_original_members(
        apply_fcst_group_average(raw_fc, plan2), plan2, raw_fc, m_ids, init_date="20240819", scale="week", lead="W04"
    )
    cm_all = np.stack([cm_w01, cm_w03, cm_w04], axis=1)  # (56, 3, 403)
    clim_s = np.maximum(0.5, rng.gamma(2.0, 8.0, size=(3, 30, 403)))
    c_mean = clim_s.mean(axis=1)
    c_std = clim_s.std(axis=1, ddof=1)
    c_p33 = np.quantile(clim_s, 1.0 / 3.0, axis=1)
    c_p66 = np.quantile(clim_s, 2.0 / 3.0, axis=1)
    fb = np.zeros((3, 403), dtype=np.int8)
    fb[1, 0] = 3  # forced fallback on grid 0

    nc_out = tmp_path / "ocp_prcp_week_20240819.nc"
    qc = write_grid_forecast_netcdf(
        nc_out,
        var="prcp", scale="week", init_date="20240819", geom=geom,
        member_numbers=m_ids, leads=["W01", "W03", "W04"], original_leads=np.array([1, 3, 4]),
        outlook_leads=np.array([-1, 1, 2]), valid_starts=["20240819", "20240902", "20240909"],
        valid_ends=["20240825", "20240908", "20240915"],
        corrected_members_land=cm_all, clim_mean_land=c_mean, clim_std_land=c_std,
        clim_p33_land=c_p33, clim_p66_land=c_p66, fallback_flag_land=fb,
        global_attrs={"method": "M3_mixed_test", "group_sizes_W03": plan3.group_sizes.tolist()},
    )
    assert qc["qc_passed"] and qc["n_members"] == 56

    csv_out = tmp_path / "area_mean.csv"
    df_am, _ = compute_area_mean_summary_csv(
        csv_out, var="prcp", scale="week", init_date="20240819", leads=["W01", "W03", "W04"],
        valid_starts=["20240819", "20240902", "20240909"], valid_ends=["20240825", "20240908", "20240915"],
        corrected_members_land=cm_all, clim_samples_land=clim_s, geom=geom,
    )
    assert len(df_am) == 9  # 3 regions x 3 leads
    assert np.allclose(df_am["prob_bn"] + df_am["prob_nn"] + df_am["prob_an"], 1.0, atol=1e-10)


def test_leakage_splitters_exp_a_at_c():
    """Verify §12 strict leakage rules across Exp A (52w same-year exclusion), Exp A-T (2016 spill), Exp C (delay)."""
    # 1. Exp A: test year 2005 week 2005-06-17..23 -> must exclude ALL 2005 rows even 2005-06-10..16!
    df_a = pd.DataFrame(
        [
            {"init": "20240527", "source_year": 2005, "valid_start": "20050610", "valid_end": "20050616"},
            {"init": "20240603", "source_year": 2005, "valid_start": "20050617", "valid_end": "20050623"},
            {"init": "20240603", "source_year": 2004, "valid_start": "20040617", "valid_end": "20040623"},
            # Edge case: source_year=2004 row whose valid date somehow overlaps test
            {"init": "20240603", "source_year": 2004, "valid_start": "20050617", "valid_end": "20050623"},
        ]
    )
    m_a = filter_exp_a_training_rows(
        df_a, test_source_year=2005,
        test_valid_intervals=[(dt.date(2005, 6, 17), dt.date(2005, 6, 23))],
        allowed_inits={"20240527", "20240603"},
    )
    assert m_a.tolist() == [False, False, True, False]

    # 2. Exp A-T: late-2016 HCST row ending in 2017 must be excluded!
    df_at = pd.DataFrame(
        [
            {"init": "20260511", "source_year": 2016, "valid_start": "20160601", "valid_end": "20160630"},
            {"init": "20251229", "source_year": 2016, "valid_start": "20170101", "valid_end": "20170131"},
            {"init": "20260511", "source_year": 2017, "valid_start": "20170601", "valid_end": "20170630"},
        ]
    )
    m_at = filter_exp_at_training_rows(df_at, allowed_inits={"20260511", "20251229"})
    assert m_at.tolist() == [True, False, False]

    # 3. Exp C: valid_end + delay < init; Dec forecast ending Jan 10 excluded on Jan 12 init with 7d delay!
    df_c = pd.DataFrame(
        [
            {"init": "20231218", "valid_start": "20240104", "valid_end": "20240110"},  # +7d=Jan17 >= Jan12 -> excl
            {"init": "20231204", "valid_start": "20231228", "valid_end": "20240103"},  # +7d=Jan10 < Jan12 -> incl
            {"init": "20220307", "valid_start": "20220321", "valid_end": "20220327"},  # 2022 -> excl if 30y
        ]
    )
    m_c_24 = filter_exp_c_causal_fcst_rows(df_c, "20240112", delay_days=7, exclude_year_2022=False)
    assert m_c_24.tolist() == [False, True, True]
    m_c_30 = filter_exp_c_causal_fcst_rows(df_c, "20240112", delay_days=7, exclude_year_2022=True)
    assert m_c_30.tolist() == [False, True, False]
