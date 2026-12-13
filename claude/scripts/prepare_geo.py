"""Boundary lines for the dashboard maps: coastline, the inter-Korean border and first-level divisions.

Inputs (already in the project, ../gemini/data/geo, see its manifest.json for sources and licences):
  ne_10m_coastline_eastasia.geojson       Natural Earth 10m coastline (public domain)
  ne_10m_borders_eastasia.geojson         Natural Earth 10m land borders (public domain)
  skorea_provinces_kostat2018.geojson     South Korea 17 si/do, KOSTAT 2018 (southkorea-maps)
  prk_adm1_geoboundaries.geojson          North Korea provinces, geoBoundaries (CC BY 3.0 IGO)
Output: data/geo/korea_lines.json  {"coast": [...], "border": [...], "admin": [...]} as lists of [lon, lat] lines,
clipped to 123–132.5E, 32.5–43.5N and thinned to a minimum vertex spacing of 0.01 degree.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ocp import paths

SRC = paths.ROOT / "gemini" / "data" / "geo"
OUT = paths.CLAUDE / "data" / "geo" / "korea_lines.json"
BOX = (123.0, 132.5, 32.5, 43.5)
STEP = 0.01


def lines_of(geom):
    t, c = geom["type"], geom["coordinates"]
    if t == "LineString":
        return [c]
    if t == "MultiLineString":
        return c
    if t == "Polygon":
        return c
    if t == "MultiPolygon":
        return [ring for poly in c for ring in poly]
    return []


def clip_thin(line):
    a = np.asarray(line, float)[:, :2]
    inside = (a[:, 0] >= BOX[0]) & (a[:, 0] <= BOX[1]) & (a[:, 1] >= BOX[2]) & (a[:, 1] <= BOX[3])
    out, cur = [], []
    for p, ok in zip(a, inside):
        if ok:
            if not cur or np.abs(p - cur[-1]).max() >= STEP:
                cur.append(p)
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [np.round(np.array(s), 4).tolist() for s in out if len(s) >= 2]


def collect(name):
    d = json.loads((SRC / name).read_text())
    res = []
    for f in d["features"]:
        for ln in lines_of(f["geometry"]):
            res += clip_thin(ln)
    return res


def main():
    out = {"coast": collect("ne_10m_coastline_eastasia.geojson"),
           "border": collect("ne_10m_borders_eastasia.geojson"),
           "admin": collect("skorea_provinces_kostat2018.geojson") + collect("prk_adm1_geoboundaries.geojson"),
           "sources": {"coast": "Natural Earth 10m coastline", "border": "Natural Earth 10m land borders",
                       "admin": "KOSTAT 2018 si/do (South), geoBoundaries ADM1 (North, CC BY 3.0 IGO)"}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print({k: len(v) for k, v in out.items() if k != "sources"}, f"{OUT.stat().st_size / 1e6:.2f} MB -> {OUT}")


if __name__ == "__main__":
    main()
