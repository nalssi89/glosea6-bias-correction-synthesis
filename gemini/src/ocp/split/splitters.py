"""Leakage-free splitters and strict leakage assertions for Experiments A, A-T, B, and C (§4, §12)."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ocp.clim.calendar import clim_calendar_intervals, intervals_overlap, parse_ymd


@dataclass
class SplitSelection:
    train_mask: np.ndarray            # boolean mask over candidate training rows
    used_inits: list[str]
    actual_k: int
    allowed_fit_dates: set[dt.date]
    allowed_clim_dates: set[dt.date]


def expand_date_set(intervals: list[tuple[dt.date, dt.date]]) -> set[dt.date]:
    days: set[dt.date] = set()
    for s, e in intervals:
        cur = s
        while cur <= e:
            days.add(cur)
            cur += dt.timedelta(days=1)
    return days


def select_causal_window_inits(
    all_inits_sorted: list[str],
    current_init: str,
    k: int,
    *,
    regime_map: dict[str, str],
    allow_cross_20260511: bool = True,
    symmetric: bool = False,
) -> tuple[list[str], int]:
    """Select neighboring inits within the same HCST regime (§4.5).

    - Causal window `[-k, 0]` (operational default) or symmetric `[-k, +k]` (Exp A reference only).
    - In common 24y experiments (`allow_cross_20260511=True`), 'main' and 'extended30' share 7-member
      1993-2016 structure and remain continuous across 2026-05-11.
    - When `allow_cross_20260511=False`, cuts strictly at regime boundaries.
    """
    idx = all_inits_sorted.index(current_init)

    def _eff_regime(ini: str) -> str:
        r = regime_map[ini]
        if allow_cross_20260511 and r == "extended30":
            return "main"
        return r

    cur_reg = _eff_regime(current_init)
    chosen = [current_init]
    actual_left = 0
    for step in range(1, k + 1):
        if idx - step < 0:
            break
        cand = all_inits_sorted[idx - step]
        if _eff_regime(cand) != cur_reg:
            break
        chosen.append(cand)
        actual_left += 1

    if symmetric:
        for step in range(1, k + 1):
            if idx + step >= len(all_inits_sorted):
                break
            cand = all_inits_sorted[idx + step]
            if _eff_regime(cand) != cur_reg:
                break
            chosen.append(cand)

    return sorted(chosen), actual_left


def select_coeff_window_inits(
    all_inits_sorted: list[str],
    current_init: str,
    *,
    regime_map: dict[str, str],
    mode: str = "trailing_52w",
    valid_start_by_init: dict[str, dt.date] | None = None,
    allow_cross_20260511: bool = True,
) -> list[str]:
    """Select causal prior issues (up to 52 weeks) for M7/M8 pooled coefficient estimation (§4.5 + Neon/GPT v4.6)."""
    if mode == "none":
        return [current_init]

    idx = all_inits_sorted.index(current_init)

    def _eff_regime(ini: str) -> str:
        r = regime_map[ini]
        if allow_cross_20260511 and r == "extended30":
            return "main"
        return r

    cur_reg = _eff_regime(current_init)
    lo = max(0, idx - 51)
    cands = [ini for ini in all_inits_sorted[lo : idx + 1] if _eff_regime(ini) == cur_reg]

    if mode == "trailing_52w":
        return cands
    elif mode == "seasonal_6w":
        assert valid_start_by_init is not None
        ref_doy = valid_start_by_init[current_init].timetuple().tm_yday
        out = []
        for ini in cands:
            doy = valid_start_by_init[ini].timetuple().tm_yday
            diff = abs(doy - ref_doy)
            circ_diff = min(diff, 366 - diff)
            if circ_diff <= 42:  # ±6 weeks
                out.append(ini)
        return out if out else [current_init]
    raise ValueError(f"Unknown coeff window mode: {mode}")


def filter_exp_a_training_rows(
    hcst_periods_df: pd.DataFrame,
    test_source_year: int,
    test_valid_intervals: list[tuple[dt.date, dt.date]],
    allowed_inits: set[str],
    common_years: tuple[int, int] = (1993, 2016),
) -> np.ndarray:
    """Strict Experiment A training filter (§4.2 + Neon/GPT v4.6 §3):

    1. Restrict to `allowed_inits` and `common_years`.
    2. Exclude ENTIRE `source_year == test_source_year` (eliminates 52w same-year serial leakage).
    3. Also exclude any row whose actual `[valid_start, valid_end]` overlaps any test valid interval by >= 1 day
       (handles cross-year rows where source_year != test_source_year).
    """
    in_inits = hcst_periods_df["init"].isin(allowed_inits).to_numpy()
    in_yrs = (
        (hcst_periods_df["source_year"] >= common_years[0])
        & (hcst_periods_df["source_year"] <= common_years[1])
        & (hcst_periods_df["source_year"] != test_source_year)
    ).to_numpy()
    cand = in_inits & in_yrs
    if not cand.any():
        return cand

    vs_arr = hcst_periods_df["valid_start"].to_numpy()
    ve_arr = hcst_periods_df["valid_end"].to_numpy()
    keep = cand.copy()
    for i in np.nonzero(cand)[0]:
        s = parse_ymd(str(vs_arr[i]))
        e = parse_ymd(str(ve_arr[i]))
        if any(intervals_overlap(s, e, ts, te) for ts, te in test_valid_intervals):
            keep[i] = False
    return keep


def filter_exp_at_training_rows(
    hcst_periods_df: pd.DataFrame,
    allowed_inits: set[str],
    train_years: tuple[int, int] = (1993, 2016),
    max_obs_date: str = "20161231",
) -> np.ndarray:
    """Strict Experiment A-T training filter (§4.2 + GPT v4.6 §2 item 4):

    Requires source_year in [1993, 2016] AND valid_end <= 20161231 so late-2016 HCST rows
    never pull 2017 observations into A-T training or 52-week coefficient windows.
    """
    return (
        hcst_periods_df["init"].isin(allowed_inits)
        & (hcst_periods_df["source_year"] >= train_years[0])
        & (hcst_periods_df["source_year"] <= train_years[1])
        & (hcst_periods_df["valid_end"].astype(str) <= max_obs_date)
    ).to_numpy()


def filter_exp_c_causal_fcst_rows(
    fcst_periods_df: pd.DataFrame,
    current_init: str,
    delay_days: int = 7,
    *,
    exclude_year_2022: bool = False,
) -> np.ndarray:
    """Strict Experiment C causal FCST accumulation filter (§4.4): valid_end + delay_days < current_init.

    When running in 30-year regime (which already contains 2022 HCST), set `exclude_year_2022=True`
    so 2022 is never double-counted (§4.4).
    """
    init_d = parse_ymd(current_init)
    cutoff = init_d - dt.timedelta(days=delay_days + 1)
    cutoff_str = f"{cutoff.year:04d}{cutoff.month:02d}{cutoff.day:02d}"
    mask = (
        (fcst_periods_df["init"].astype(str) < current_init)
        & (fcst_periods_df["valid_end"].astype(str) <= cutoff_str)
    )
    if exclude_year_2022:
        mask &= fcst_periods_df["valid_start"].astype(str).str.slice(0, 4) != "2022"
    return mask.to_numpy()


def build_exp_b_allowed_date_lists(
    train_intervals: list[tuple[dt.date, dt.date]],
    fcst_valid_start: dt.date,
    scale: str,
    clim_years: tuple[int, int] = (1991, 2020),
) -> tuple[set[dt.date], set[dt.date]]:
    """Build exact (fit_allowed_dates, clim_allowed_dates) for §4.3 & §12 leakage checks."""
    fit_dates = expand_date_set(train_intervals)
    clim_ivs = [(s, e) for _, s, e in clim_calendar_intervals(fcst_valid_start, scale, clim_years)]
    clim_dates = expand_date_set(clim_ivs)
    return fit_dates, clim_dates


def assert_disjoint_dates(train_intervals: list[tuple[dt.date, dt.date]], test_intervals: list[tuple[dt.date, dt.date]]) -> None:
    """Leakage assertion: train observation dates and test observation dates must be strictly disjoint (§12)."""
    tr_days = expand_date_set(train_intervals)
    te_days = expand_date_set(test_intervals)
    overlap = tr_days & te_days
    assert not overlap, f"LEAKAGE DETECTED: {len(overlap)} overlapping obs dates (e.g. {min(overlap)})"
