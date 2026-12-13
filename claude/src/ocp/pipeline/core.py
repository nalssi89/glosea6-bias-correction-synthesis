"""Case construction shared by the experiments and the operational CLI (path G1, §5.4)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .. import dates as D
from ..clim import climatology as CL
from ..grid.domain import Domain
from ..grid.interp import Bilinear
from ..io.cube import Cube
from ..io.obs import ObsGrid
from ..methods.base import Target, Train, tie_ranks

COMMON_YEARS = tuple(range(1993, 2017))


@dataclass
class Case:
    """One (var, scale, init) on the 403 cells."""
    var: str
    scale: str
    init: str
    hcst: np.ndarray          # (Y, Mh, L, C)
    hcst_years: np.ndarray    # (Y,)
    hcst_valid: np.ndarray    # (Y, L, 2)
    hcst_t: np.ndarray        # (Y, L) valid-start year
    hcst_obs: np.ndarray      # (Y, L, C)
    fcst: np.ndarray          # (M, L, C)
    fcst_members: np.ndarray
    fcst_valid: np.ndarray    # (L, 2)
    fcst_t: np.ndarray        # (L,)
    lead_names: list
    original_lead: np.ndarray
    outlook_lead: np.ndarray
    hcst_members: np.ndarray

    @property
    def product(self) -> str:
        return f"{self.var}_{self.scale}"

    def train(self, idx=None) -> Train:
        idx = slice(None) if idx is None else idx
        return Train(self.hcst[idx], self.hcst_obs[idx], self.hcst_t[idx])

    def fcst_target(self, seed: int = 20261212) -> Target:
        tr = tie_ranks(self.init, self.product, self.fcst_members, self.fcst.shape[1], seed)
        return Target(self.fcst, self.fcst_t, tr)

    def hcst_target(self, i: int, seed: int = 20261212) -> Target:
        members = self.hcst_members[i]
        tr = tie_ranks(f"{self.init}/{self.hcst_years[i]}", self.product, members, self.hcst.shape[2], seed)
        return Target(self.hcst[i], self.hcst_t[i], tr)

    def fit_days(self, idx=None) -> np.ndarray:
        """Observation days used by a fit on the selected hindcast years (allowed list, §12)."""
        v = self.hcst_valid if idx is None else self.hcst_valid[idx]
        s, e = D.days(v[..., 0]).ravel(), D.days(v[..., 1]).ravel()
        return np.unique(np.concatenate([np.arange(a, b + 1) for a, b in zip(s, e)]))


@dataclass
class Stack:
    """Training rows from the centre issue and its window neighbours (§4.5). Row = (issue, source year).

    The centre issue's rows come first (src == 0). Neighbours of the same regime only; the caller
    passes them already filtered."""
    hcst: np.ndarray        # (R, Mh, L, C)
    obs: np.ndarray         # (R, L, C)
    t: np.ndarray           # (R, L)
    ds: np.ndarray          # (R, L) day numbers
    de: np.ndarray
    years: np.ndarray       # (R,)
    src: np.ndarray         # (R,) index of the issue in `inits`
    inits: list

    @classmethod
    def of(cls, cases: list["Case"]) -> "Stack":
        cat = lambda f: np.concatenate([f(c) for c in cases])
        return cls(cat(lambda c: c.hcst), cat(lambda c: c.hcst_obs), cat(lambda c: c.hcst_t),
                   cat(lambda c: D.days(c.hcst_valid[..., 0])), cat(lambda c: D.days(c.hcst_valid[..., 1])),
                   cat(lambda c: c.hcst_years),
                   np.concatenate([np.full(len(c.hcst_years), k) for k, c in enumerate(cases)]),
                   [c.init for c in cases])

    def train(self, idx=None, hcst=None) -> Train:
        idx = slice(None) if idx is None else idx
        h = self.hcst if hcst is None else hcst
        return Train(h[idx], self.obs[idx], self.t[idx])

    def not_overlapping(self, s: int, e: int) -> np.ndarray:
        """Rows whose observation periods (any lead) share no day with [s, e]."""
        return ~((self.ds <= e) & (self.de >= s)).any(1)

    def fit_days(self, idx=None) -> np.ndarray:
        idx = slice(None) if idx is None else idx
        s, e = self.ds[idx].ravel(), self.de[idx].ravel()
        return np.unique(np.concatenate([np.arange(a, b + 1) for a, b in zip(s, e)]))


def valid_years(valid: np.ndarray) -> np.ndarray:
    return np.vectorize(lambda s: int(str(s)[:4]))(valid[..., 0])


PRCP_QUANTUM_PER_DAY = 1e-5 * 86400        # storage step of the precipitation rate (§2.4): 0.864 mm/day


def dequantize(x: np.ndarray, valid: np.ndarray, key: str, seed: int = 20261212) -> np.ndarray:
    """Spread stored precipitation inside its storage step (§5.3): zeros to [0, q/2), positives by ±q/2.
    x (..., L, ny, nx) on the native grid, valid (..., L, 2) matching the leading axes; reproducible seed."""
    ndays = (D.days(valid[..., 1]) - D.days(valid[..., 0]) + 1).astype(float)
    q = (PRCP_QUANTUM_PER_DAY * ndays)[..., None, None]
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}|dq|{key}".encode()).digest()[:8], "little"))
    u = rng.random(x.shape)
    return np.where(x <= 0, u * q / 2, np.maximum(x + (u - 0.5) * q, 0.0))


def build_case(cube: Cube, obs: ObsGrid | None, bil: Bilinear, years=COMMON_YEARS, dq: bool = False) -> Case:
    c = cube.select_years(years) if years is not None else cube
    h_raw, f_raw = c.hcst, c.fcst
    if dq and c.var == "prcp":
        key = f"{c.init}|{c.scale}"
        h_raw = dequantize(h_raw.astype(np.float64), c.hcst_valid[:, None], key + "|h")
        f_raw = dequantize(f_raw.astype(np.float64), c.fcst_valid[None], key + "|f")
    hcst = bil(h_raw).astype(np.float64)
    fcst = bil(f_raw).astype(np.float64)
    if c.var == "prcp":
        hcst, fcst = np.maximum(hcst, 0.0), np.maximum(fcst, 0.0)
    hobs = None
    if obs is not None:
        hobs = obs.period(c.var, D.days(c.hcst_valid[..., 0]), D.days(c.hcst_valid[..., 1]))
    return Case(c.var, c.scale, c.init, hcst, c.hcst_years, c.hcst_valid, valid_years(c.hcst_valid), hobs,
                fcst, c.fcst_members, c.fcst_valid, valid_years(c.fcst_valid[None])[0], c.lead_names,
                c.original_lead, c.outlook_lead, c.hcst_members)


def normals(obs: ObsGrid, case: Case, lead: int, valid=None, years=CL.NORMAL_YEARS, exclude=None):
    """Normal sample for one lead (n, C) — FCST valid period by default."""
    vs, ve = (case.fcst_valid[lead] if valid is None else valid)
    vals, yrs, _ = CL.sample(obs, case.var, vs, ve, case.scale, years, exclude)
    return vals, yrs


def normal_days(case: Case, years=CL.NORMAL_YEARS) -> np.ndarray:
    """Observation days used by the 1991–2020 normals of the FCST valid periods (allowed list, §12)."""
    out = []
    for l in range(case.fcst.shape[1]):
        w = CL.windows(case.fcst_valid[l, 0], case.fcst_valid[l, 1], case.scale, years)
        out.extend(np.arange(a, b + 1) for a, b in w)
    return np.unique(np.concatenate(out))
