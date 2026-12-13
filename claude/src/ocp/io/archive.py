"""Readers for the GloSea6 grid archive (NC + JSON pairs).

Layout: <var>/NATIVE/<init>/<HCST|FCST>/<week|mon>/glos_conv_kma_{hcst|fcst}_..._{var}_{date}_mem.{nc,json}
The tar is read as a stream (§8.1, P0): the 46,576 small files are never extracted to disk.
"""
from __future__ import annotations

import json
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import netCDF4
import numpy as np

FILL_LIMIT = 1e10          # values above this are fill values
NOISE_PRATE = 1e-8         # kg m-2 s-1; smaller precipitation rates are numerical noise (§5.3)


@dataclass
class ModelFile:
    var: str               # t15m | prcp
    init: str              # operational init YYYYMMDD
    kind: str              # HCST | FCST
    scale: str             # week | mon
    source_init: str       # init date of this file (hindcast year for HCST)
    values: np.ndarray     # (member, lead, lat, lon), physical units (°C or mm per period)
    members: np.ndarray    # (member,) member numbers from ensemble0_info
    lat: np.ndarray
    lon: np.ndarray
    valid: list            # [(valid_start, valid_end), ...] per lead, YYYYMMDD inclusive
    original_lead: list
    outlook_lead: list     # -1 where the JSON has null
    meta: dict = field(default_factory=dict)
    raw_zero: int = 0      # exact zeros before noise removal (precipitation)
    clean_zero: int = 0    # zeros after noise removal


def parse_path(name: str):
    """Return (var, init, kind, scale, stem) for an archive member path, or None."""
    parts = name.split("/")
    if len(parts) != 6 or parts[1] != "NATIVE":
        return None
    var, _, init, kind, scale, fname = parts
    stem = fname.rsplit(".", 1)[0]
    return var, init, kind, scale, stem


def member_numbers(info) -> np.ndarray:
    """'positively perturbed forecast # 100' -> 100."""
    arr = np.asarray(info)
    out = []
    for row in arr:
        text = b"".join(x for x in np.ravel(row) if x not in (b"", None)).decode(errors="ignore")
        out.append(int(text.split("#")[-1].split()[0]))
    return np.array(out, dtype=np.int32)


def days_inclusive(start: str, end: str) -> int:
    a = np.datetime64(f"{start[:4]}-{start[4:6]}-{start[6:]}")
    b = np.datetime64(f"{end[:4]}-{end[4:6]}-{end[6:]}")
    return int((b - a).astype(int)) + 1


def read_nc(data: bytes):
    """Return (values float64 (M,L,lat,lon), member numbers, lat, lon, variable name)."""
    with netCDF4.Dataset("inmemory.nc", memory=data) as ds:
        ds.set_auto_mask(False)
        name = next(k for k, v in ds.variables.items() if v.ndim == 4)
        vals = np.asarray(ds[name][:], dtype=np.float64)
        members = member_numbers(ds["ensemble0_info"][:])
        lat = np.asarray(ds["lat_0"][:], dtype=np.float64)
        lon = np.asarray(ds["lon_0"][:], dtype=np.float64)
    vals[np.abs(vals) > FILL_LIMIT] = np.nan
    return vals, members, lat, lon, name


def to_physical(vals: np.ndarray, var: str, valid: list):
    """K -> °C; precipitation rate -> period total in mm (noise below 1e-8 set to 0 first).

    Returns (values, raw_zero_count, clean_zero_count).
    """
    if var == "t15m":
        return (vals - 273.15).astype(np.float32), 0, 0
    raw_zero = int((vals == 0).sum())
    clean = np.where(vals < NOISE_PRATE, 0.0, vals)
    clean_zero = int((clean == 0).sum())
    ndays = np.array([days_inclusive(s, e) for s, e in valid], dtype=np.float64)
    mm = clean * 86400.0 * ndays[None, :, None, None]
    return mm.astype(np.float32), raw_zero, clean_zero


def build(var, init, kind, scale, meta: dict, nc_bytes: bytes) -> ModelFile:
    vals, members, lat, lon, _ = read_nc(nc_bytes)
    periods = meta["logical_periods"]
    valid = [(p["valid_start"], p["valid_end"]) for p in periods]
    if vals.shape[1] != len(valid):
        raise ValueError(f"lead count mismatch {var} {init} {kind} {scale}: {vals.shape} vs {len(valid)}")
    if int(meta["member_count"]) != vals.shape[0]:
        raise ValueError(f"member count mismatch {var} {init} {kind} {scale}")
    if len(set(members.tolist())) != len(members):
        raise ValueError(f"duplicate member numbers {var} {init} {kind} {scale}")
    phys, rz, cz = to_physical(vals, var, valid)
    return ModelFile(
        var=var, init=init, kind=kind, scale=scale, source_init=str(meta["source_init"]),
        values=phys, members=members, lat=lat, lon=lon, valid=valid,
        original_lead=[int(p["original_lead"]) for p in periods],
        outlook_lead=[-1 if p.get("outlook_lead") is None else int(p["outlook_lead"]) for p in periods],
        meta={k: meta[k] for k in ("sample_scope", "variable", "units", "member_count") if k in meta},
        raw_zero=rz, clean_zero=cz,
    )


def iter_tar(path: Path, inits: set[str] | None = None, variables: set[str] | None = None) -> Iterator[ModelFile]:
    """Stream the archive and yield complete ModelFile objects (JSON and NC may come in any order)."""
    pending: dict[str, dict] = {}
    with tarfile.open(path, "r|gz", bufsize=1 << 20) as tar:
        for item in tar:
            if not item.isfile():
                continue
            parsed = parse_path(item.name)
            if parsed is None:
                continue
            var, init, kind, scale, stem = parsed
            if (inits is not None and init not in inits) or (variables is not None and var not in variables):
                continue
            key = item.name.rsplit(".", 1)[0]
            slot = pending.setdefault(key, {})
            payload = tar.extractfile(item).read()
            if item.name.endswith(".json"):
                slot["meta"] = json.loads(payload)
            elif item.name.endswith(".nc"):
                slot["nc"] = payload
            if "meta" in slot and "nc" in slot:
                del pending[key]
                yield build(var, init, kind, scale, slot["meta"], slot["nc"])
    if pending:
        raise ValueError(f"{len(pending)} archive entries lack their NC or JSON partner")


def iter_dir(root: Path, init: str, variables=("t15m", "prcp")) -> Iterator[ModelFile]:
    """Read one init from an extracted archive directory (operational CLI input, §8.3)."""
    root = Path(root)
    for var in variables:
        base = root / var / "NATIVE" / init
        if not base.exists():
            raise FileNotFoundError(base)
        for js in sorted(base.glob("*/*/*.json")):
            kind, scale = js.parent.parent.name, js.parent.name
            nc_path = js.with_suffix(".nc")
            yield build(var, init, kind, scale, json.loads(js.read_text()), nc_path.read_bytes())
