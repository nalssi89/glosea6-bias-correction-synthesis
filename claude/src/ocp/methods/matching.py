"""HCST–FCST member matching (§4.8). No observations are used.

- hcst_inflate: widen hindcast members around their yearly ensemble mean by a factor (temperature).
- fcst_groups: average forecast members in groups of about n, members spaced apart in member-number
  order (neighbouring numbers are neighbouring init dates and strongly correlated). floor(M/n) groups;
  the remainder goes one by one to the first groups (sizes n or n+1).
- restore: back to the original M members by ECC levels (r-0.5)/M on the corrected group members —
  linear interpolation for temperature, step function for precipitation so that no small positive
  values appear between zeros (Neon v4.6 minor item 3).
"""
from __future__ import annotations

import numpy as np

from .base import ecc_levels, empirical_quantile


def hcst_inflate(hcst: np.ndarray, factor: np.ndarray) -> np.ndarray:
    em = hcst.mean(1, keepdims=True)
    return em + (hcst - em) * factor


def fcst_groups(fcst: np.ndarray, members: np.ndarray, n: int):
    M = fcst.shape[0]
    G = max(M // n, 1)
    order = np.argsort(members, kind="stable")
    groups = [order[g::G].tolist() for g in range(G)]          # spaced members; sizes n or n+1
    means = np.stack([fcst[g].mean(0) for g in groups])
    return means, [[int(members[i]) for i in g] for g in groups]


def restore(corrected_groups: np.ndarray, fcst: np.ndarray, tie_rank: np.ndarray, var: str) -> np.ndarray:
    lev = ecc_levels(fcst, tie_rank)
    s = np.sort(corrected_groups, axis=0)
    if var == "prcp":
        G = s.shape[0]
        idx = np.clip(np.ceil(lev * G).astype(np.int64) - 1, 0, G - 1)
        return np.take_along_axis(s, idx, axis=0)
    return empirical_quantile(s, lev)
