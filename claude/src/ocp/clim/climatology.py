"""Normals and tercile boundaries (§3.5).

- Sample: one value per year, years counted by the window start.
- Weekly window: in each normal year, start on the month-day of valid_start and run for the same number
  of days (a week crossing the year end continues into the next year). A 29 Feb start becomes 1 Mar in
  a non-leap year.
- Monthly window: the whole calendar month of valid_start in that year (actual number of days).
- Terciles: type-7 (linear) 1/3 and 2/3 quantiles. Category: < P33 -> BN, > P66 -> AN, otherwise NN.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from .. import dates as D

NORMAL_YEARS = tuple(range(1991, 2021))


def window(valid_start: str, valid_end: str, scale: str, year: int) -> tuple[int, int]:
    """Day numbers (start, end) of the normal-year window for a target period."""
    s = D.parse(valid_start)
    if scale == "mon":
        first = dt.date(year, s.month, 1)
        nxt = dt.date(year + (s.month == 12), s.month % 12 + 1, 1)
        return (first - D.EPOCH).days, (nxt - D.EPOCH).days - 1
    length = (D.parse(valid_end) - s).days + 1
    if s.month == 2 and s.day == 29 and not D.is_leap(year):
        start = dt.date(year, 3, 1)
    else:
        start = dt.date(year, s.month, s.day)
    return (start - D.EPOCH).days, (start - D.EPOCH).days + length - 1


def windows(valid_start: str, valid_end: str, scale: str, years=NORMAL_YEARS) -> np.ndarray:
    return np.array([window(valid_start, valid_end, scale, y) for y in years], dtype=np.int64)


def overlaps(a: np.ndarray, b_start: int, b_end: int) -> np.ndarray:
    """Rows of a (N, 2) inclusive day ranges that share at least one day with [b_start, b_end]."""
    return (a[:, 0] <= b_end) & (a[:, 1] >= b_start)


def sample(obs, var: str, valid_start: str, valid_end: str, scale: str, years=NORMAL_YEARS,
           exclude: list[tuple[int, int]] | None = None):
    """Normal sample (n, ncell) and the years kept.

    exclude: day ranges (e.g. the test case of experiment A) — any normal year whose window overlaps
    one of them is dropped (§3.5, usually 29 of 30 remain).
    """
    years = np.asarray(years)
    w = windows(valid_start, valid_end, scale, years)
    keep = np.ones(len(years), bool)
    for s, e in exclude or []:
        keep &= ~overlaps(w, s, e)
    vals = obs.period(var, w[keep, 0], w[keep, 1])
    return vals, years[keep], w[keep]


def terciles(sample_values: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    q = np.quantile(sample_values, [1 / 3, 2 / 3], axis=axis, method="linear")
    return q[0], q[1]


def category(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """0 = BN, 1 = NN, 2 = AN (boundaries belong to NN)."""
    return np.where(x < lo, 0, np.where(x > hi, 2, 1))


def category_probs(members: np.ndarray, lo: np.ndarray, hi: np.ndarray, axis: int = 0) -> np.ndarray:
    """Member-count probabilities, stacked on a new last axis (BN, NN, AN)."""
    c = category(members, np.expand_dims(lo, axis), np.expand_dims(hi, axis))
    return np.stack([(c == k).mean(axis=axis) for k in range(3)], axis=-1)
