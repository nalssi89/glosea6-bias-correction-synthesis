"""Per-init model cubes on the native GloSea6 grid (P0 output).

One file per (var, scale, init): data/interim/model/<var>_<scale>/<init>.npz
  fcst          (M, L, ny, nx)   float32, physical units
  fcst_members  (M,)
  fcst_valid    (L, 2)           YYYYMMDD strings
  hcst          (Y, Mh, L, ny, nx)
  hcst_years    (Y,)             hindcast source year
  hcst_members  (Y, Mh)
  hcst_valid    (Y, L, 2)
  original_lead, outlook_lead (L,)
  lat, lon      native coordinates (ascending)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .archive import ModelFile


@dataclass
class Cube:
    var: str
    scale: str
    init: str
    fcst: np.ndarray
    fcst_members: np.ndarray
    fcst_valid: np.ndarray
    hcst: np.ndarray
    hcst_years: np.ndarray
    hcst_members: np.ndarray
    hcst_valid: np.ndarray
    original_lead: np.ndarray
    outlook_lead: np.ndarray
    lat: np.ndarray
    lon: np.ndarray

    @property
    def n_leads(self) -> int:
        return self.fcst.shape[1]

    @property
    def lead_names(self) -> list[str]:
        p = "W" if self.scale == "week" else "M"
        return [f"{p}{int(x):02d}" for x in self.original_lead]

    def select_years(self, years) -> "Cube":
        """Restrict the hindcast to the given source years (e.g. the common 1993–2016, §4.1)."""
        years = np.asarray(sorted(years))
        idx = np.array([int(np.where(self.hcst_years == y)[0][0]) for y in years if y in self.hcst_years])
        if len(idx) != len(years):
            missing = sorted(set(years.tolist()) - set(self.hcst_years.tolist()))
            raise KeyError(f"{self.init}: hindcast years missing {missing}")
        return Cube(self.var, self.scale, self.init, self.fcst, self.fcst_members, self.fcst_valid,
                    self.hcst[idx], self.hcst_years[idx], self.hcst_members[idx], self.hcst_valid[idx],
                    self.original_lead, self.outlook_lead, self.lat, self.lon)


def assemble(files: list[ModelFile]) -> Cube:
    """Combine the FCST file and the per-year HCST files of one (var, scale, init)."""
    fc = [f for f in files if f.kind == "FCST"]
    hc = sorted((f for f in files if f.kind == "HCST"), key=lambda f: f.source_init)
    if len(fc) != 1:
        raise ValueError(f"expected one FCST file, got {len(fc)}")
    f = fc[0]
    years = np.array([int(h.source_init[:4]) for h in hc])
    if len(set(years.tolist())) != len(years):
        raise ValueError(f"{f.var} {f.init} {f.scale}: duplicate hindcast years")
    mh = {h.values.shape[0] for h in hc}
    if len(mh) != 1:
        raise ValueError(f"{f.var} {f.init} {f.scale}: hindcast member count varies by year {mh}")
    for h in hc:
        if h.values.shape[1:] != f.values.shape[1:]:
            raise ValueError(f"{f.var} {f.init} {f.scale}: hindcast shape {h.values.shape} vs {f.values.shape}")
        if h.original_lead != f.original_lead:
            raise ValueError(f"{f.var} {f.init} {f.scale}: lead mismatch")
    return Cube(
        var=f.var, scale=f.scale, init=f.init,
        fcst=f.values, fcst_members=f.members, fcst_valid=np.array(f.valid, dtype="U8"),
        hcst=np.stack([h.values for h in hc]), hcst_years=years,
        hcst_members=np.stack([h.members for h in hc]),
        hcst_valid=np.array([h.valid for h in hc], dtype="U8"),
        original_lead=np.array(f.original_lead), outlook_lead=np.array(f.outlook_lead),
        lat=f.lat, lon=f.lon,
    )


def cube_path(root: Path, var: str, scale: str, init: str) -> Path:
    return Path(root) / f"{var}_{scale}" / f"{init}.npz"


def save(cube: Cube, root: Path) -> Path:
    p = cube_path(root, cube.var, cube.scale, cube.init)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **{k: getattr(cube, k) for k in cube.__dataclass_fields__ if k not in ("var", "scale", "init")})
    return p


def load(root: Path, var: str, scale: str, init: str) -> Cube:
    with np.load(cube_path(root, var, scale, init)) as z:
        return Cube(var=var, scale=scale, init=init, **{k: z[k] for k in z.files})


def list_inits(root: Path, var: str = "t15m", scale: str = "week") -> list[str]:
    return sorted(p.stem for p in (Path(root) / f"{var}_{scale}").glob("*.npz"))
