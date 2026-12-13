"""Date helpers. Dates are YYYYMMDD strings (inclusive periods) or day numbers since EPOCH."""
from __future__ import annotations

import datetime as dt

import numpy as np

EPOCH = dt.date(1991, 1, 1)


def parse(s: str) -> dt.date:
    s = str(s)
    return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def fmt(d: dt.date) -> str:
    return d.strftime("%Y%m%d")


def day(s) -> int:
    """YYYYMMDD -> days since 1991-01-01."""
    return (parse(s) - EPOCH).days


def days(arr) -> np.ndarray:
    a = np.asarray(arr)
    return np.vectorize(day, otypes=[np.int64])(a) if a.size else a.astype(np.int64)


def iso(s: str) -> str:
    s = str(s)
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}"


def is_leap(y: int) -> bool:
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
