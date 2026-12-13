"""Climatology calendar periods, tercile thresholds, category probabilities, and detrending (§3.5)."""
from __future__ import annotations

import calendar
import datetime as dt
from dataclasses import dataclass

import numpy as np


def parse_ymd(s: str) -> dt.date:
    return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def fmt_ymd(d: dt.date) -> str:
    return f"{d.year:04d}{d.month:02d}{d.day:02d}"


def intervals_overlap(a_start: dt.date, a_end: dt.date, b_start: dt.date, b_end: dt.date) -> bool:
    """Return True if closed date intervals [a_start, a_end] and [b_start, b_end] share >= 1 day."""
    return not (a_end < b_start or b_end < a_start)


def clim_calendar_intervals(
    valid_start: dt.date,
    scale: str,
    clim_years: tuple[int, int] = (1991, 2020),
    exclude_intervals: list[tuple[dt.date, dt.date]] | None = None,
) -> list[tuple[int, dt.date, dt.date]]:
    """Return list of (start_year, start_date, end_date) for §3.5 climatology samples.

    - week: start at (year, valid_start.month, valid_start.day) for 7 consecutive days;
      if valid_start is Feb 29 and `year` is non-leap, start at Mar 1.
      Year-crossing weeks naturally extend into year + 1.
    - mon: full calendar month of valid_start.month in `year` (actual month length for Feb).
    - exclude_intervals: exclude any sample overlapping any excluded interval by >= 1 day.
    """
    y0, y1 = clim_years
    out: list[tuple[int, dt.date, dt.date]] = []
    excl = exclude_intervals or []

    for yr in range(y0, y1 + 1):
        if scale == "week":
            try:
                s = dt.date(yr, valid_start.month, valid_start.day)
            except ValueError:
                # Feb 29 in non-leap year -> Mar 1 (§3.5)
                s = dt.date(yr, 3, 1)
            e = s + dt.timedelta(days=6)
        elif scale == "mon":
            ndays = calendar.monthrange(yr, valid_start.month)[1]
            s = dt.date(yr, valid_start.month, 1)
            e = dt.date(yr, valid_start.month, ndays)
        else:
            raise ValueError(f"Unknown scale: {scale}")

        if any(intervals_overlap(s, e, ex_s, ex_e) for ex_s, ex_e in excl):
            continue
        out.append((yr, s, e))
    return out


@dataclass
class ClimStats:
    years: np.ndarray         # (N_clim,)
    samples: np.ndarray       # (N_clim, ...)
    mean: np.ndarray          # (...)
    std: np.ndarray           # (...,) ddof=1
    p33: np.ndarray           # (...) 1/3 quantile (type 7)
    p66: np.ndarray           # (...) 2/3 quantile (type 7)
    ref_probs: np.ndarray     # (..., 3) empirical (BN, NN, AN) frequencies on clim samples


def compute_clim_stats(years: np.ndarray, samples: np.ndarray) -> ClimStats:
    """Compute climatology mean, std, P33/P66 (type 7), and empirical category probabilities (§3.5)."""
    arr = np.asarray(samples, dtype=np.float64)
    p33 = np.quantile(arr, 1.0 / 3.0, axis=0, method="linear")
    p66 = np.quantile(arr, 2.0 / 3.0, axis=0, method="linear")
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0, ddof=1)
    ref_probs = tercile_probabilities(arr, p33, p66)
    return ClimStats(
        years=np.asarray(years, dtype=np.int32),
        samples=arr,
        mean=mean,
        std=std,
        p33=p33,
        p66=p66,
        ref_probs=ref_probs,
    )


def compute_detrended_clim_stats(
    years: np.ndarray,
    samples: np.ndarray,
    target_year: int | float,
) -> ClimStats:
    """Fit linear trend on climatology samples only and extrapolate to target_year (§3.5, §4.6)."""
    yrs = np.asarray(years, dtype=np.float64)
    arr = np.asarray(samples, dtype=np.float64)
    t_mean = yrs.mean()
    dt_y = yrs - t_mean
    denom = float(np.dot(dt_y, dt_y))
    # slope along axis 0
    y_mean = arr.mean(axis=0)
    slope = np.tensordot(dt_y, arr - y_mean, axes=([0], [0])) / denom
    # shift each historical sample to target_year along fitted linear trend
    shift = slope[None, ...] * (float(target_year) - yrs).reshape((-1,) + (1,) * (arr.ndim - 1))
    shifted = arr + shift
    return compute_clim_stats(years, shifted)


def tercile_categories(values: np.ndarray, p33: np.ndarray, p66: np.ndarray) -> np.ndarray:
    """Assign category indices: 0=BN (<p33), 1=NN (p33<=x<=p66), 2=AN (>p66) (§3.5)."""
    bn = values < p33
    an = values > p66
    cat = np.ones(np.broadcast_shapes(values.shape, p33.shape, p66.shape), dtype=np.int8)
    cat = np.where(bn, 0, cat)
    cat = np.where(an, 2, cat)
    return cat


def tercile_probabilities(members: np.ndarray, p33: np.ndarray, p66: np.ndarray) -> np.ndarray:
    """Compute empirical tercile probabilities along axis 0 (member axis) -> shape (..., 3) [BN, NN, AN]."""
    p33_b = np.expand_dims(p33, axis=0)
    p66_b = np.expand_dims(p66, axis=0)
    bn = np.mean(members < p33_b, axis=0)
    an = np.mean(members > p66_b, axis=0)
    nn = 1.0 - bn - an
    # Clamp tiny floating-point drift while preserving exact sum = 1
    nn = np.clip(nn, 0.0, 1.0)
    probs = np.stack([bn, nn, an], axis=-1)
    probs /= probs.sum(axis=-1, keepdims=True)
    return probs


def compute_prcp_anomaly_pct(
    ens_mean: np.ndarray,
    clim_mean: np.ndarray,
    min_clim_mm: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (pct_of_normal, undef_flag). Normal = 100%, NaN if clim_mean < 0.1 mm (§3.5, §8.3)."""
    undef = clim_mean < min_clim_mm
    safe_clim = np.where(undef, 1.0, clim_mean)
    pct = np.where(undef, np.nan, 100.0 * ens_mean / safe_clim)
    return pct, undef
