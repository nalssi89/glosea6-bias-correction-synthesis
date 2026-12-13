"""Download authentic Korean Peninsula coastline and administrative boundary GeoJSON data into gemini/data/geo/.

Sources:
  1. South Korea 17 Metropolitan Cities & Provinces (광역시도):
     Statistics Korea (KOSTAT / 통계청 2018) via southkorea/southkorea-maps
  2. North Korea Provinces (ADM1) & National Coastlines/Borders (KOR/PRK ADM0):
     geoBoundaries Open (William & Mary GeoLab, CC-BY / ODbL)
  3. Regional Coastline & International Borders (Amnok/Tumen rivers, China/Russia/Japan neighbors):
     Natural Earth 10m (Public Domain) cropped to East Asia (120–136°E, 30–46°N)
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

GEO_DIR = Path(__file__).resolve().parents[1] / "data" / "geo"
BBOX = (120.0, 30.0, 136.0, 46.0)  # min_lon, min_lat, max_lon, max_lat


def _fetch_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ocp-korea-map-fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _fetch_json(url: str, timeout: int = 60) -> Any:
    return json.loads(_fetch_bytes(url, timeout=timeout).decode("utf-8"))


def _coords_in_bbox(coords: Any, bbox: tuple[float, float, float, float]) -> bool:
    min_x, min_y, max_x, max_y = bbox
    if not coords:
        return False
    if isinstance(coords[0], (int, float)):
        x, y = float(coords[0]), float(coords[1])
        return min_x <= x <= max_x and min_y <= y <= max_y
    return any(_coords_in_bbox(c, bbox) for c in coords)


def _filter_geojson_bbox(gj: dict[str, Any], bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    kept = []
    for feat in gj.get("features", []):
        geom = feat.get("geometry") or {}
        if _coords_in_bbox(geom.get("coordinates"), bbox):
            kept.append(feat)
    return {"type": "FeatureCollection", "features": kept}


def main() -> None:
    GEO_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {}

    # 1. South Korea 17 광역시도 (KOSTAT 2018 official Statistics Korea boundaries)
    kostat_url = "https://raw.githubusercontent.com/southkorea/southkorea-maps/master/kostat/2018/json/skorea-provinces-2018-geo.json"
    print("Fetching South Korea KOSTAT 2018 provinces...")
    sk_gj = _fetch_json(kostat_url)
    sk_path = GEO_DIR / "skorea_provinces_kostat2018.geojson"
    sk_path.write_text(json.dumps(sk_gj, ensure_ascii=False), encoding="utf-8")
    provs = [f["properties"].get("name") for f in sk_gj.get("features", [])]
    print(f"  Saved {sk_path.name} ({sk_path.stat().st_size/1024:.1f} KB), {len(provs)} provinces: {provs}")
    manifest["skorea_provinces"] = {"file": sk_path.name, "source": kostat_url, "count": len(provs), "names": provs}

    # 2. geoBoundaries: PRK ADM1 (North Korea provinces), PRK ADM0, KOR ADM0
    for iso, adm, out_stem in [
        ("PRK", "ADM1", "prk_adm1_geoboundaries"),
        ("PRK", "ADM0", "prk_adm0_geoboundaries"),
        ("KOR", "ADM0", "kor_adm0_geoboundaries"),
    ]:
        api_url = f"https://www.geoboundaries.org/api/current/gbOpen/{iso}/{adm}/"
        print(f"Fetching geoBoundaries metadata for {iso} {adm}...")
        meta = _fetch_json(api_url)
        gj_url = meta.get("gjDownloadURL") or meta.get("simplifiedGeometryGeoJSON")
        simp_url = meta.get("simplifiedGeometryGeoJSON") or gj_url
        print(f"  Downloading full GeoJSON: {gj_url}")
        gj = _fetch_json(gj_url, timeout=90)
        p_full = GEO_DIR / f"{out_stem}.geojson"
        p_full.write_text(json.dumps(gj, ensure_ascii=False), encoding="utf-8")
        print(f"  Saved {p_full.name} ({p_full.stat().st_size/1024:.1f} KB), features={len(gj.get('features', []))}")

        p_simp = GEO_DIR / f"{out_stem}_simple.geojson"
        if simp_url != gj_url:
            gj_s = _fetch_json(simp_url, timeout=90)
            p_simp.write_text(json.dumps(gj_s, ensure_ascii=False), encoding="utf-8")
            print(f"  Saved {p_simp.name} ({p_simp.stat().st_size/1024:.1f} KB)")
        manifest[out_stem] = {
            "file": p_full.name,
            "simple_file": p_simp.name if p_simp.exists() else p_full.name,
            "source": meta.get("boundarySource"),
            "license": meta.get("boundaryLicense"),
            "gj_url": gj_url,
            "n_features": len(gj.get("features", [])),
        }

    # 3. Natural Earth 10m coastline & international land borders cropped to East Asia
    for ne_name, out_name in [
        ("ne_10m_coastline.geojson", "ne_10m_coastline_eastasia.geojson"),
        ("ne_10m_admin_0_boundary_lines_land.geojson", "ne_10m_borders_eastasia.geojson"),
    ]:
        ne_url = f"https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/{ne_name}"
        print(f"Fetching Natural Earth 10m {ne_name}...")
        ne_gj = _fetch_json(ne_url, timeout=90)
        cropped = _filter_geojson_bbox(ne_gj, BBOX)
        p_ne = GEO_DIR / out_name
        p_ne.write_text(json.dumps(cropped, ensure_ascii=False), encoding="utf-8")
        print(f"  Saved {p_ne.name} ({p_ne.stat().st_size/1024:.1f} KB), features={len(cropped['features'])}")
        manifest[out_name] = {"file": p_ne.name, "source": ne_url, "n_features": len(cropped["features"])}

    (GEO_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Done! Manifest written to", GEO_DIR / "manifest.json")


if __name__ == "__main__":
    main()
