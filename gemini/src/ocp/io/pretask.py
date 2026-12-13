"""Pre_Task streaming loader and P0 reproduction/comparison checks (§2.6, §8.2 criteria 2, 3, 8)."""
from __future__ import annotations

import gzip
import io
import json
import tarfile
from pathlib import Path
from typing import Any

import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy import sparse

from ocp.io.obs import DailyObsStore


def load_pretask_tables(pretask_tar_path: str | Path) -> dict[str, pd.DataFrame]:
    """Stream Pre_Task archive and return key DataFrames (common leads W01-W08, M01-M03)."""
    wanted = {
        "data/asos/asos_kma_daily.csv.gz",
        "data/asos/asos_kma_period_reference.csv.gz",
        "data/model/fcst_raw/1mon_t15m.csv.gz",
        "data/model/fcst_raw/1mon_prcp.csv.gz",
        "data/model/fcst_raw/3mon_t15m.csv.gz",
        "data/model/fcst_raw/3mon_prcp.csv.gz",
        "data/model/hcst_mapping/1mon_t15m.csv.gz",
        "data/model/hcst_mapping/1mon_prcp.csv.gz",
        "data/model/hcst_mapping/3mon_t15m.csv.gz",
        "data/model/hcst_mapping/3mon_prcp.csv.gz",
        "data/model/hcst_legacy_probability/1mon_t15m.csv.gz",
        "data/model/hcst_legacy_probability/1mon_prcp.csv.gz",
        "data/model/hcst_legacy_probability/3mon_t15m.csv.gz",
        "data/model/hcst_legacy_probability/3mon_prcp.csv.gz",
        "reference_output/glosea6_asos_deterministic.csv",
        "reference_output/glosea6_asos_probability.csv.gz",
        "reference_output/hcst_reference_summary.csv",
        "reference_output/glosea6_asos_corrected_members.csv.gz",
    }
    tables: dict[str, pd.DataFrame] = {}
    with tarfile.open(pretask_tar_path, "r|gz", bufsize=1 << 20) as tar:
        for item in tar:
            if not item.isfile():
                continue
            rel = item.name.split("/", 1)[1] if "/" in item.name else item.name
            if rel not in wanted:
                continue
            raw = tar.extractfile(item).read()
            if rel.endswith(".gz"):
                raw = gzip.decompress(raw)
            df = pd.read_csv(io.BytesIO(raw), low_memory=False)
            # Restrict to common leads W01-W08, M01-M03 where LEAD column exists
            if "LEAD" in df.columns:
                df = df[df["LEAD"].isin(["W01", "W02", "W03", "W04", "W05", "W06", "W07", "W08", "M01", "M02", "M03"])].copy()
            tables[rel] = df
    return tables


def run_p0_pretask_and_member_diagnostics(
    interim_dir: str | Path,
    obs_store: DailyObsStore,
    pretask_tar_path: str | Path,
) -> dict[str, Any]:
    """Run P0 criteria 2 (Pre_Task RAW/HCST/DQM), 3 (daily ASOS diff 5d/29d), and 8 (member spread/corr)."""
    interim = Path(interim_dir)
    cubes = interim / "cubes"
    grid_dir = interim / "grid"

    W_kma62_near = sparse.load_npz(grid_dir / "W_kma62_nearest.npz")
    W_kma62_bil = sparse.load_npz(grid_dir / "W_kma62_bilinear.npz")
    w_near_avg = np.asarray(W_kma62_near.mean(axis=0)).ravel().astype(np.float64)  # (364,)
    w_bil_avg = np.asarray(W_kma62_bil.mean(axis=0)).ravel().astype(np.float64)    # (364,)

    pt = load_pretask_tables(pretask_tar_path)

    # ---- Criterion 3: Daily ASOS diff (SSOT vs Pre_Task asos_kma_daily.csv.gz) ----
    pt_daily = pt["data/asos/asos_kma_daily.csv.gz"].copy()
    pt_daily["DATE"] = pt_daily["DATE"].astype(str)
    # Build SSOT KMA 62-station daily mean
    dates = pd.date_range("1991-01-01", periods=obs_store.n_days, freq="D").strftime("%Y%m%d")
    ssot_t = np.nanmean(obs_store.asos_tmean[:, obs_store.asos_is_kma62], axis=1)
    ssot_p = np.nanmean(obs_store.asos_prcp[:, obs_store.asos_is_kma62], axis=1)
    ssot_df = pd.DataFrame({"DATE": dates, "SSOT_T": ssot_t, "SSOT_P": ssot_p})
    merged_daily = pt_daily.merge(ssot_df, on="DATE", how="inner")
    diff_t = np.abs(merged_daily["T15M"].astype(float) - merged_daily["SSOT_T"])
    diff_p = np.abs(merged_daily["PRCP"].astype(float) - merged_daily["SSOT_P"])
    t_gt = merged_daily.loc[diff_t > 0.001, "DATE"].tolist()
    p_gt = merged_daily.loc[diff_p > 0.001, "DATE"].tolist()
    daily_obs_diff = {
        "n_common_days": int(len(merged_daily)),
        "t15m_diff_gt_0_001_count": len(t_gt),
        "t15m_diff_after_2022_count": sum(1 for d in t_gt if d >= "20220101"),
        "prcp_diff_gt_0_001_count": len(p_gt),
        "prcp_diff_after_2022_count": sum(1 for d in p_gt if d >= "20220101"),
        "t15m_max_abs_diff": float(diff_t.max()),
        "prcp_max_abs_diff": float(diff_p.max()),
    }

    # ---- Criterion 2a: Pre_Task FCST RAW & HCST mapping comparison (nearest vs bilinear) ----
    raw_offset_table: dict[str, Any] = {}
    scale_to_prod = {"week": "1mon", "mon": "3mon"}
    for var in ("t15m", "prcp"):
        for scale in ("week", "mon"):
            prod = scale_to_prod[scale]
            n_leads = 8 if scale == "week" else 3
            leads = [("W" if scale == "week" else "M") + f"{i:02d}" for i in range(1, n_leads + 1)]

            # FCST comparison
            pt_fc = pt[f"data/model/fcst_raw/{prod}_{var}.csv.gz"].copy()
            pt_fc["INIT_DATE"] = pt_fc["INIT_DATE"].astype(str)
            pt_fc["MEMBER_NUMBER"] = pt_fc["MEMBER_NUMBER"].astype(int)

            with nc.Dataset(cubes / f"native_{var}_{scale}_fcst.nc") as ds:
                arr = np.asarray(ds["value"][:], dtype=np.float64)  # (N, L, 26, 14)
                inits = [str(int(x)) for x in ds["init"][:]]
                mems = np.asarray(ds["member_number"][:], dtype=int)
            flat = arr.reshape(arr.shape[0], n_leads, 364)
            near_vals = np.tensordot(flat, w_near_avg, axes=([2], [0]))  # (N, L)
            bil_vals = np.tensordot(flat, w_bil_avg, axes=([2], [0]))

            rows_grid = []
            for j, ld in enumerate(leads):
                rows_grid.append(
                    pd.DataFrame(
                        {
                            "INIT_DATE": inits,
                            "MEMBER_NUMBER": mems,
                            "LEAD": ld,
                            "GRID_NEAR": near_vals[:, j],
                            "GRID_BIL": bil_vals[:, j],
                        }
                    )
                )
            gdf = pd.concat(rows_grid, ignore_index=True)
            m = pt_fc[["INIT_DATE", "MEMBER_NUMBER", "LEAD", "VALUE"]].merge(
                gdf, on=["INIT_DATE", "MEMBER_NUMBER", "LEAD"], how="inner"
            )
            dn = m["GRID_NEAR"] - m["VALUE"]
            db = m["GRID_BIL"] - m["VALUE"]
            raw_offset_table[f"FCST_{var}_{scale}"] = {
                "n_matched": int(len(m)),
                "near_bias": float(dn.mean()),
                "near_mae": float(dn.abs().mean()),
                "bil_bias": float(db.mean()),
                "bil_mae": float(db.abs().mean()),
            }

            # HCST mapping comparison (sample check + full match on member numbers & values)
            pt_hc = pt[f"data/model/hcst_mapping/{prod}_{var}.csv.gz"].copy()
            pt_hc["INIT_DATE"] = pt_hc["INIT_DATE"].astype(str)
            pt_hc["SOURCE_YEAR"] = pt_hc["SOURCE_YEAR"].astype(int)
            pt_hc["MEMBER_NUMBER"] = pt_hc["MEMBER_NUMBER"].astype(int)
            # Restrict to common 230 inits
            init_set = set(inits)
            pt_hc = pt_hc[pt_hc["INIT_DATE"].isin(init_set)]

            with nc.Dataset(cubes / f"native_{var}_{scale}_hcst.nc") as ds:
                h_arr = np.asarray(ds["value"][:], dtype=np.float64)
                h_inits = [str(int(x)) for x in ds["init"][:]]
                h_yrs = np.asarray(ds["source_year"][:], dtype=int)
                h_mems = np.asarray(ds["member_number"][:], dtype=int)
            h_flat = h_arr.reshape(h_arr.shape[0], n_leads, 364)
            h_near = np.tensordot(h_flat, w_near_avg, axes=([2], [0]))
            h_bil = np.tensordot(h_flat, w_bil_avg, axes=([2], [0]))
            h_rows = [
                pd.DataFrame(
                    {
                        "INIT_DATE": h_inits,
                        "SOURCE_YEAR": h_yrs,
                        "MEMBER_NUMBER": h_mems,
                        "LEAD": ld,
                        "GRID_NEAR": h_near[:, j],
                        "GRID_BIL": h_bil[:, j],
                    }
                )
                for j, ld in enumerate(leads)
            ]
            hgdf = pd.concat(h_rows, ignore_index=True)
            hm = pt_hc[["INIT_DATE", "SOURCE_YEAR", "MEMBER_NUMBER", "LEAD", "VALUE"]].merge(
                hgdf, on=["INIT_DATE", "SOURCE_YEAR", "MEMBER_NUMBER", "LEAD"], how="inner"
            )
            hdn = hm["GRID_NEAR"] - hm["VALUE"]
            hdb = hm["GRID_BIL"] - hm["VALUE"]
            raw_offset_table[f"HCST_{var}_{scale}"] = {
                "n_matched": int(len(hm)),
                "n_expected_pt_in_230": int(len(pt_hc)),
                "near_bias": float(hdn.mean()),
                "near_mae": float(hdn.abs().mean()),
                "bil_bias": float(hdb.mean()),
                "bil_mae": float(hdb.abs().mean()),
            }

    # ---- Criterion 2b: Reproduce Pre_Task DQM_GAUSSIAN_COMMON unpaired 1993-2016 vs 1993-2022 & year-boundary +1yr (§2.6) ----
    pretask_repro = _verify_pretask_dqm_mechanics(pt)

    # ---- Criterion 8: HCST vs FCST member spread ratio, 0-rate, adjacent init corr, FCST lag corr (§2.5) ----
    member_diag = _compute_member_difference_diagnostics(cubes, interim / "periods.parquet")

    # Save cleaned Pre_Task cache for Track R & Track S
    pt_cache = interim / "pretask_cache"
    pt_cache.mkdir(parents=True, exist_ok=True)
    pt["reference_output/glosea6_asos_deterministic.csv"].to_parquet(pt_cache / "ref_deterministic.parquet", index=False)
    pt["reference_output/glosea6_asos_probability.csv.gz"].to_parquet(pt_cache / "ref_probability.parquet", index=False)
    pt["reference_output/hcst_reference_summary.csv"].to_parquet(pt_cache / "ref_hcst_summary.parquet", index=False)
    pt["reference_output/glosea6_asos_corrected_members.csv.gz"].to_parquet(
        pt_cache / "ref_corrected_members.parquet", index=False
    )
    pt["data/asos/asos_kma_period_reference.csv.gz"].to_parquet(pt_cache / "asos_period_ref.parquet", index=False)
    for k in list(pt.keys()):
        if k.startswith("data/model/"):
            out_name = k.replace("data/model/", "").replace("/", "_").replace(".csv.gz", ".parquet")
            pt[k].to_parquet(pt_cache / out_name, index=False)

    out_report = {
        "daily_obs_diff": daily_obs_diff,
        "raw_offset_table": raw_offset_table,
        "pretask_dqm_reproduction": pretask_repro,
        "member_difference_diagnostics": member_diag,
    }
    with (interim / "p0_pretask_member_report.json").open("w", encoding="utf-8") as f:
        json.dump(out_report, f, indent=2, ensure_ascii=False)
    return out_report


def _verify_pretask_dqm_mechanics(pt: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Reproduce Pre_Task unpaired 1993-2016 HCST vs 1993-2022 ASOS DQM and 20221219 year-boundary bug (§2.6)."""
    obs_ref = pt["data/asos/asos_kma_period_reference.csv.gz"]
    hc_w = pt["data/model/hcst_mapping/1mon_t15m.csv.gz"]
    fc_w = pt["data/model/fcst_raw/1mon_t15m.csv.gz"]
    cm = pt["reference_output/glosea6_asos_corrected_members.csv.gz"]

    checks: dict[str, Any] = {}
    for init_str, lead, valid_end_yr in [("20221219", "W02", 2023), ("20240819", "W03", 2024)]:
        h_sub = hc_w[(hc_w["INIT_DATE"].astype(str) == init_str) & (hc_w["LEAD"] == lead)]
        f_sub = fc_w[(fc_w["INIT_DATE"].astype(str) == init_str) & (fc_w["LEAD"] == lead)]
        o_sub = obs_ref[
            (obs_ref["INIT_DATE"].astype(str) == init_str)
            & (obs_ref["LEAD"] == lead)
            & (obs_ref["VARIABLE"] == "t15m")
            & (obs_ref["REFERENCE_YEAR"].between(1993, 2022))
        ]
        ref_fc = cm[
            (cm["INIT_DATE"].astype(str) == init_str)
            & (cm["LEAD"] == lead)
            & (cm["VARIABLE"] == "t15m")
            & (cm["DATASET"] == "FCST")
        ]
        # HCST linear trend on SOURCE_YEAR (1993..2016)
        xh = h_sub["VALUE"].to_numpy(dtype=np.float64)
        th = h_sub["SOURCE_YEAR"].to_numpy(dtype=np.float64)
        bh, ah = np.polyfit(th, xh, 1)
        dh = xh - (ah + bh * th)

        # ASOS linear trend on REFERENCE_YEAR (1993..2022)
        yo = o_sub["VALUE"].to_numpy(dtype=np.float64)
        to = o_sub["REFERENCE_YEAR"].to_numpy(dtype=np.float64)
        bo, ao = np.polyfit(to, yo, 1)
        do = yo - (ao + bo * to)

        # Restore using valid_end_yr (Pre_Task bug on year-crossing 20221219 W02!)
        m_df = f_sub[["MEMBER_NUMBER", "VALUE"]].merge(
            ref_fc[["MEMBER_NUMBER", "VALUE"]], on="MEMBER_NUMBER", suffixes=("_RAW", "_REF")
        )
        xf = m_df["VALUE_RAW"].to_numpy(dtype=np.float64)
        pred_end_yr = (xf - (ah + bh * valid_end_yr)) * (do.std(ddof=1) / dh.std(ddof=1)) + (ao + bo * valid_end_yr)
        err_end_yr = float(np.max(np.abs(pred_end_yr - m_df["VALUE_REF"].to_numpy(dtype=np.float64))))

        pred_init_yr = (xf - (ah + bh * int(init_str[:4]))) * (do.std(ddof=1) / dh.std(ddof=1)) + (
            ao + bo * int(init_str[:4])
        )
        err_init_yr = float(np.max(np.abs(pred_init_yr - m_df["VALUE_REF"].to_numpy(dtype=np.float64))))

        checks[f"{init_str}_{lead}"] = {
            "max_err_valid_end_year_axis": err_end_yr,
            "max_err_init_year_axis": err_init_yr,
            "obs_years_used": [int(to.min()), int(to.max())],
            "hcst_years_used": [int(th.min()), int(th.max())],
        }
    return checks


def _compute_member_difference_diagnostics(cubes_dir: Path, periods_path: Path) -> dict[str, Any]:
    """Reproduce §2.5 table across all 3 regimes x leads + seasonal breakdown + adjacent init / lag corr."""
    out: dict[str, Any] = {"spread_ratio_by_regime": {}, "adjacent_init_hcst_corr": {}, "fcst_member_lag_corr": {}}
    periods = pd.read_parquet(periods_path)

    for var in ("t15m", "prcp"):
        for scale in ("week", "mon"):
            n_leads = 8 if scale == "week" else 3
            leads = [("W" if scale == "week" else "M") + f"{i:02d}" for i in range(1, n_leads + 1)]
            hc_meta = pd.read_parquet(cubes_dir / f"meta_{var}_{scale}_hcst.parquet")
            fc_meta = pd.read_parquet(cubes_dir / f"meta_{var}_{scale}_fcst.parquet")
            with nc.Dataset(cubes_dir / f"native_{var}_{scale}_hcst.nc") as ds:
                # Native domain mean (26x14) matching §2.5
                hc_dom = np.asarray(ds["value"][:], dtype=np.float64).mean(axis=(-2, -1))
            with nc.Dataset(cubes_dir / f"native_{var}_{scale}_fcst.nc") as ds:
                fc_dom = np.asarray(ds["value"][:], dtype=np.float64).mean(axis=(-2, -1))

            # Per regime spread ratio (FCST member std / HCST within-year member std)
            reg_tbl: dict[str, Any] = {}
            for reg in ("early", "main", "extended30"):
                h_idx = (hc_meta["regime"] == reg).to_numpy()
                f_idx = (fc_meta["regime"] == reg).to_numpy()
                if not h_idx.any() or not f_idx.any():
                    continue
                hm_sub = hc_meta.loc[h_idx].reset_index(drop=True)
                fm_sub = fc_meta.loc[f_idx].reset_index(drop=True)
                hd = hc_dom[h_idx]
                fd = fc_dom[f_idx]

                # Group by (init, source_year) for HCST and (init) for FCST
                lead_ratios = {}
                for j, ld in enumerate(leads):
                    hc_stds = (
                        pd.DataFrame({"init": hm_sub["init"], "yr": hm_sub["source_year"], "v": hd[:, j]})
                        .groupby(["init", "yr"])["v"]
                        .std(ddof=1)
                        .mean()
                    )
                    fc_stds = (
                        pd.DataFrame({"init": fm_sub["init"], "v": fd[:, j]})
                        .groupby("init")["v"]
                        .std(ddof=1)
                        .mean()
                    )
                    lead_ratios[ld] = round(float(fc_stds / hc_stds), 3) if hc_stds > 0 else None
                reg_tbl[reg] = lead_ratios
            out["spread_ratio_by_regime"][f"{var}_{scale}"] = reg_tbl

            # Adjacent init HCST same-member-number anomaly corr & FCST member lag corr (t15m, 2023-2024, §2.5)
            if var == "t15m":
                # 1. Adjacent init HCST (7d apart, 2023-2024, same source_year, same target period)
                # For week: W02 of init_t matches W01 of init_{t+7d}; for mon: M01 of same month inits match
                p_hc = periods[(periods["scale"] == scale) & (periods["kind"] == "HCST")]
                p_hc = p_hc[(p_hc["init"] >= "20230101") & (p_hc["init"] <= "20241231") & (p_hc["source_year"] <= 2016)]
                # Build lookup of within-(init, year, lead) member anomalies
                mask_2324 = (
                    (hc_meta["init"] >= "20230101")
                    & (hc_meta["init"] <= "20241231")
                    & (hc_meta["source_year"] <= 2016)
                ).to_numpy()
                hm2 = hc_meta.loc[mask_2324].reset_index(drop=True)
                hd2 = hc_dom[mask_2324]
                # Map (init, year, lead_idx) -> 7-member anomaly vector (members 100..106)
                anom_map: dict[tuple[str, int, int], np.ndarray] = {}
                for (ini, yr), grp in hm2.groupby(["init", "source_year"]):
                    if len(grp) != 7:
                        continue
                    rows = grp.index.to_numpy()
                    for j in range(n_leads):
                        v = hd2[rows, j]
                        anom_map[(ini, int(yr), j)] = v - v.mean()

                # Match adjacent inits targeting exact same (valid_start, valid_end)
                by_valid = p_hc.groupby(["valid_start", "valid_end"])
                same_pairs_a, same_pairs_b = [], []
                shift_pairs_a, shift_pairs_b = [], []
                for _, grp in by_valid:
                    grp = grp.sort_values("init")
                    inits_g = grp["init"].tolist()
                    yrs_g = grp["source_year"].tolist()
                    lidxs_g = grp["lead_idx"].tolist()
                    for k in range(len(inits_g) - 1):
                        d1 = pd.Timestamp(inits_g[k])
                        d2 = pd.Timestamp(inits_g[k + 1])
                        if (d2 - d1).days != 7:
                            continue
                        a = anom_map.get((inits_g[k], int(yrs_g[k]), int(lidxs_g[k])))
                        b = anom_map.get((inits_g[k + 1], int(yrs_g[k + 1]), int(lidxs_g[k + 1])))
                        if a is not None and b is not None:
                            same_pairs_a.append(a)
                            same_pairs_b.append(b)
                            shift_pairs_a.append(a)
                            shift_pairs_b.append(np.roll(b, 1))
                if same_pairs_a:
                    aa = np.concatenate(same_pairs_a)
                    bb = np.concatenate(same_pairs_b)
                    sa = np.concatenate(shift_pairs_a)
                    sb = np.concatenate(shift_pairs_b)
                    out["adjacent_init_hcst_corr"][scale] = {
                        "same_member_corr": round(float(np.corrcoef(aa, bb)[0, 1]), 3),
                        "shifted_member_corr": round(float(np.corrcoef(sa, sb)[0, 1]), 3),
                        "n_pairs": len(same_pairs_a),
                    }

                # 2. FCST member lag correlation on W01 (main regime, 56 members)
                if scale == "week":
                    f_main = fc_meta[(fc_meta["regime"] == "main") & (fc_meta["n_members"] == 56)]
                    lag_corrs = {}
                    for lag in (1, 4, 8, 12):
                        xs, ys = [], []
                        for _, grp in f_main.groupby("init"):
                            rows = grp.index.to_numpy()
                            v = fc_dom[rows, 0]  # W01
                            a = v - v.mean()
                            xs.append(a[:-lag])
                            ys.append(a[lag:])
                        if xs:
                            lag_corrs[f"lag_{lag}"] = round(
                                float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1]), 3
                            )
                    out["fcst_member_lag_corr"]["t15m_W01"] = lag_corrs

    return out
