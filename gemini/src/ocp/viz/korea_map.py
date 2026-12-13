"""Real-data Korean Peninsula cartography (coastline + 17 South Korea 광역시도 + North Korea provinces + DMZ).

Uses authentic vector boundaries stored in gemini/data/geo/:
  - Statistics Korea (KOSTAT 2018): 17 South Korea Metropolitan Cities & Provinces + coastline/islands
  - geoBoundaries Open (PRK ADM1 / ADM0): North Korea 11 provinces & coastline
  - Natural Earth 10m: East Asia neighboring coastlines & international borders (Amnok/Tumen/MDL 1953)
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from ocp.config import GEMINI_ROOT

GEO_DIR = GEMINI_ROOT / "data" / "geo"
KOREA_LON_LIM = (124.0, 132.1)
KOREA_LAT_LIM = (32.8, 43.4)
KOREA_MAP_ASPECT = float(1.0 / np.cos(np.deg2rad(38.0)))  # ~1.269 true-scale aspect at 38°N

MAP_SOURCE_CREDIT = (
    "지리경계 실데이터: 통계청(KOSTAT 2018) 대한민국 17개 광역시도·해안선 · "
    "geoBoundaries 북한 행정경계(ADM1/0) · Natural Earth 10m 해안선·국경"
)


def _rdp_indices(pts: np.ndarray, tol: float) -> np.ndarray:
    """Iterative Ramer-Douglas-Peucker simplification returning kept indices."""
    n = len(pts)
    if n <= 2 or tol <= 0.0:
        return np.arange(n, dtype=int)
    tol2 = tol * tol
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        s, e = stack.pop()
        if e - s <= 1:
            continue
        p0 = pts[s]
        v = pts[e] - p0
        v2 = float(v[0] * v[0] + v[1] * v[1])
        seg = pts[s + 1 : e]
        d = seg - p0
        if v2 < 1e-18:
            dist2 = d[:, 0] ** 2 + d[:, 1] ** 2
        else:
            t = np.clip((d[:, 0] * v[0] + d[:, 1] * v[1]) / v2, 0.0, 1.0)
            proj_x = t * v[0]
            proj_y = t * v[1]
            dist2 = (d[:, 0] - proj_x) ** 2 + (d[:, 1] - proj_y) ** 2
        idx_rel = int(np.argmax(dist2))
        if float(dist2[idx_rel]) > tol2:
            split = s + 1 + idx_rel
            keep[split] = True
            stack.append((s, split))
            stack.append((split, e))
    return np.flatnonzero(keep)


def _simplify_ring(coords: list[list[float]], tol: float) -> np.ndarray:
    arr = np.asarray(coords, dtype=np.float64)[:, :2]
    if len(arr) <= 3 or tol <= 0.0:
        return arr
    idx = _rdp_indices(arr, tol)
    return arr[idx]


def _ring_span(arr: np.ndarray) -> float:
    return float(max(arr[:, 0].max() - arr[:, 0].min(), arr[:, 1].max() - arr[:, 1].min()))


def _is_key_island(arr: np.ndarray) -> bool:
    """Always keep Ulleungdo, Dokdo, and Baengnyeongdo even if span is small."""
    lon_m = float(arr[:, 0].mean())
    lat_m = float(arr[:, 1].mean())
    if lon_m >= 130.7 and 37.0 <= lat_m <= 37.7:  # Ulleungdo & Dokdo
        return True
    if 124.5 <= lon_m <= 125.1 and 37.7 <= lat_m <= 38.1:  # Baengnyeongdo / Daecheongdo
        return True
    return False


def _extract_lines_from_geojson(
    path: Path,
    *,
    tol: float = 0.004,
    min_span: float = 0.015,
    bbox: tuple[float, float, float, float] | None = None,
    keep_props_filter=None,
) -> list[np.ndarray]:
    """Extract simplified polyline segments from a GeoJSON FeatureCollection."""
    gj = json.loads(path.read_text(encoding="utf-8"))
    lines: list[np.ndarray] = []

    def handle_ring(ring_coords: list[list[float]]) -> None:
        if len(ring_coords) < 2:
            return
        arr = np.asarray(ring_coords, dtype=np.float64)[:, :2]
        if bbox is not None:
            x0, y0, x1, y1 = bbox
            if arr[:, 0].max() < x0 or arr[:, 0].min() > x1 or arr[:, 1].max() < y0 or arr[:, 1].min() > y1:
                return
        sp = _ring_span(arr)
        if sp < min_span and not _is_key_island(arr):
            return
        simp = _simplify_ring(ring_coords, tol if not _is_key_island(arr) else min(tol, 0.002))
        if len(simp) >= 2:
            lines.append(simp)

    for feat in gj.get("features", []):
        props = feat.get("properties") or {}
        if keep_props_filter is not None and not keep_props_filter(props):
            continue
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        if gtype == "Polygon":
            for ring in coords:
                handle_ring(ring)
        elif gtype == "MultiPolygon":
            for poly in coords:
                for ring in poly:
                    handle_ring(ring)
        elif gtype == "LineString":
            handle_ring(coords)
        elif gtype == "MultiLineString":
            for line in coords:
                handle_ring(line)
    return lines


@lru_cache(maxsize=4)
def _load_map_layers(tol: float = 0.004, min_span: float = 0.018) -> dict[str, list[np.ndarray]]:
    """Load and cache all real vector layers for the Korean Peninsula domain."""
    bbox = (KOREA_LON_LIM[0] - 1.0, KOREA_LAT_LIM[0] - 1.0, KOREA_LON_LIM[1] + 1.0, KOREA_LAT_LIM[1] + 1.0)
    sk_p = GEO_DIR / "skorea_provinces_kostat2018.geojson"
    prk1_p = GEO_DIR / "prk_adm1_geoboundaries_simple.geojson"
    prk0_p = GEO_DIR / "prk_adm0_geoboundaries_simple.geojson"
    ne_coast_p = GEO_DIR / "ne_10m_coastline_eastasia.geojson"
    ne_bord_p = GEO_DIR / "ne_10m_borders_eastasia.geojson"

    layers: dict[str, list[np.ndarray]] = {
        "skorea_provinces": _extract_lines_from_geojson(sk_p, tol=tol, min_span=min_span, bbox=bbox),
        "prk_provinces": _extract_lines_from_geojson(prk1_p, tol=tol, min_span=min_span, bbox=bbox),
        "prk_outer": _extract_lines_from_geojson(prk0_p, tol=tol, min_span=min_span, bbox=bbox),
        "ne_coastline": _extract_lines_from_geojson(ne_coast_p, tol=tol, min_span=min_span, bbox=bbox),
        "mdl_dmz": _extract_lines_from_geojson(
            ne_bord_p,
            tol=tol,
            min_span=0.0,
            bbox=bbox,
            keep_props_filter=lambda p: (p.get("NAME") or "").startswith("Military Demarcation"),
        ),
        "intl_borders": _extract_lines_from_geojson(
            ne_bord_p,
            tol=tol,
            min_span=0.0,
            bbox=bbox,
            keep_props_filter=lambda p: "International boundary" in (p.get("FEATURECLA") or ""),
        ),
    }
    return layers


def overlay_korea_real_boundaries(
    ax: plt.Axes,
    *,
    lw_scale: float = 1.0,
    show_neighbors: bool = True,
) -> None:
    """Overlay authentic coastline, 17 South Korea 광역시도, North Korea provinces, and DMZ onto a Matplotlib Axes."""
    layers = _load_map_layers()

    # 1. Surrounding East Asia coastline (China / Russia / Japan Tsushima context)
    if show_neighbors and layers["ne_coastline"]:
        ax.add_collection(
            LineCollection(
                layers["ne_coastline"],
                colors="#7c8b99",
                linewidths=0.55 * lw_scale,
                alpha=0.72,
                zorder=3.0,
            )
        )

    # 2. International land borders (Amnok / Tumen rivers & China-Russia)
    if layers["intl_borders"]:
        ax.add_collection(
            LineCollection(
                layers["intl_borders"],
                colors="#2c3e50",
                linewidths=0.78 * lw_scale,
                alpha=0.85,
                zorder=4.5,
            )
        )

    # 3. North Korea 11 ADM1 provincial borders + coastline
    if layers["prk_provinces"]:
        ax.add_collection(
            LineCollection(
                layers["prk_provinces"],
                colors="#ffffff",
                linewidths=0.85 * lw_scale,
                alpha=0.28,
                zorder=4.7,
            )
        )
        ax.add_collection(
            LineCollection(
                layers["prk_provinces"],
                colors="#334155",
                linewidths=0.48 * lw_scale,
                alpha=0.80,
                zorder=4.8,
            )
        )

    # 4. North Korea national coastline / outer rim
    if layers["prk_outer"]:
        ax.add_collection(
            LineCollection(
                layers["prk_outer"],
                colors="#111827",
                linewidths=0.75 * lw_scale,
                alpha=0.88,
                zorder=5.2,
            )
        )

    # 5. South Korea 17 광역시도 (KOSTAT 2018) with subtle light halo for legibility on dark colormaps
    if layers["skorea_provinces"]:
        ax.add_collection(
            LineCollection(
                layers["skorea_provinces"],
                colors="#ffffff",
                linewidths=1.15 * lw_scale,
                alpha=0.36,
                zorder=5.5,
            )
        )
        ax.add_collection(
            LineCollection(
                layers["skorea_provinces"],
                colors="#111827",
                linewidths=0.66 * lw_scale,
                alpha=0.94,
                zorder=5.6,
            )
        )

    # 6. Military Demarcation Line (1953) — distinct dashed line separating South/North Korea
    if layers["mdl_dmz"]:
        ax.add_collection(
            LineCollection(
                layers["mdl_dmz"],
                colors="#ffffff",
                linewidths=1.65 * lw_scale,
                alpha=0.55,
                zorder=6.0,
            )
        )
        ax.add_collection(
            LineCollection(
                layers["mdl_dmz"],
                colors="#0f172a",
                linewidths=1.00 * lw_scale,
                linestyles=(0, (3.2, 1.8)),
                alpha=0.95,
                zorder=6.1,
            )
        )


def plot_korea_025_cell_map(
    ax: plt.Axes,
    grid2d: np.ndarray,
    geom,
    *,
    cmap: str,
    vmin: float,
    vmax: float,
    title: str,
    unit: str,
    lw_scale: float = 1.0,
) -> None:
    """Plot exact 0.25° ERA5 403-grid cells with authentic coastline & 17 광역시도 / North Korea boundaries."""
    lon_edges = np.concatenate([geom.era5_lon - 0.125, [geom.era5_lon[-1] + 0.125]])
    lat_asc = geom.era5_lat[::-1]
    lat_edges = np.concatenate([lat_asc - 0.125, [lat_asc[-1] + 0.125]])
    data_asc = grid2d[::-1, :]

    ax.set_facecolor("#eef4f9")
    im = ax.pcolormesh(lon_edges, lat_edges, data_asc, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat", zorder=2.0)

    overlay_korea_real_boundaries(ax, lw_scale=lw_scale, show_neighbors=True)

    ax.set_xlim(*KOREA_LON_LIM)
    ax.set_ylim(*KOREA_LAT_LIM)
    ax.set_aspect(KOREA_MAP_ASPECT)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("경도 (°E)", fontsize=8)
    ax.set_ylabel("위도 (°N)", fontsize=8)
    ax.set_xticks([124, 126, 128, 130, 132])
    ax.set_yticks([34, 36, 38, 40, 42])
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.25, linestyle=":", color="#64748b", zorder=1.0)
    cb = plt.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cb.set_label(unit, fontsize=8)
    cb.ax.tick_params(labelsize=8)


def export_korea_svg_layers(*, tol: float = 0.015, min_span: float = 0.045) -> dict[str, Any]:
    """Export compact real-data vector polylines (rounded to 3 decimals) for offline HTML5 SVG dashboard maps."""
    bbox = (KOREA_LON_LIM[0] - 0.3, KOREA_LAT_LIM[0] - 0.3, KOREA_LON_LIM[1] + 0.3, KOREA_LAT_LIM[1] + 0.3)
    layers = _load_map_layers(tol=tol, min_span=min_span)

    def pack(seg_list: list[np.ndarray]) -> list[list[list[float]]]:
        out: list[list[list[float]]] = []
        for arr in seg_list:
            if arr[:, 0].max() < bbox[0] or arr[:, 0].min() > bbox[2] or arr[:, 1].max() < bbox[1] or arr[:, 1].min() > bbox[3]:
                continue
            pts = [[round(float(x), 3), round(float(y), 3)] for x, y in arr]
            if len(pts) >= 2:
                out.append(pts)
        return out

    # Also include simplified province label centroids for South Korea 17 광역시도
    sk_gj = json.loads((GEO_DIR / "skorea_provinces_kostat2018.geojson").read_text(encoding="utf-8"))
    short_names = {
        "서울특별시": "서울", "부산광역시": "부산", "대구광역시": "대구", "인천광역시": "인천",
        "광주광역시": "광주", "대전광역시": "대전", "울산광역시": "울산", "세종특별자치시": "세종",
        "경기도": "경기", "강원도": "강원", "충청북도": "충북", "충청남도": "충남",
        "전라북도": "전북", "전라남도": "전남", "경상북도": "경북", "경상남도": "경남",
        "제주특별자치도": "제주",
    }
    prov_labels = []
    for feat in sk_gj.get("features", []):
        nm = feat["properties"].get("name", "")
        geom = feat["geometry"]
        # Use largest ring centroid for clean placement
        best_ring = None
        best_n = -1
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            ring = poly[0]
            if len(ring) > best_n:
                best_n = len(ring)
                best_ring = np.asarray(ring, dtype=np.float64)[:, :2]
        if best_ring is not None:
            prov_labels.append({
                "name": nm,
                "short": short_names.get(nm, nm),
                "lon": round(float(best_ring[:, 0].mean()), 3),
                "lat": round(float(best_ring[:, 1].mean()), 3),
            })

    return {
        "lon_lim": list(KOREA_LON_LIM),
        "lat_lim": list(KOREA_LAT_LIM),
        "aspect": round(KOREA_MAP_ASPECT, 4),
        "credit": MAP_SOURCE_CREDIT,
        "ne_coastline": pack(layers["ne_coastline"]),
        "intl_borders": pack(layers["intl_borders"]),
        "prk_provinces": pack(layers["prk_provinces"]),
        "prk_outer": pack(layers["prk_outer"]),
        "skorea_provinces": pack(layers["skorea_provinces"]),
        "mdl_dmz": pack(layers["mdl_dmz"]),
        "skorea_labels": prov_labels,
    }
