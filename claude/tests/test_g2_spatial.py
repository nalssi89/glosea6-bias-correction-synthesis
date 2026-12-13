"""G2 area weights and spatial-consistency measures (§5.4)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_g2  # noqa: E402
import verify_full  # noqa: E402
from ocp.io.stations import PointDomain  # noqa: E402


def test_overlap_weights_cover_and_reproduce_constant():
    src_lat, src_lon = np.array([36.0, 37.0, 38.0]), np.array([126.0, 127.0])
    era_lat, era_lon = np.arange(35.0, 39.01, 0.25), np.arange(125.0, 128.01, 0.25)
    wl, wo, fl, fo = run_g2.overlap_weights(src_lat, src_lon, era_lat, era_lon)
    np.testing.assert_allclose(wl.sum(1), fl)          # every source cell fully inside the ERA5 domain
    np.testing.assert_allclose(wo.sum(1), fo)
    x = np.full((era_lat.size, era_lon.size), 3.5)
    m = wl @ x @ wo.T / np.outer(wl.sum(1), wo.sum(1))
    np.testing.assert_allclose(m, 3.5)
    # descending source axis gives the same weights row by row
    wl2, *_ = run_g2.overlap_weights(src_lat[::-1], src_lon, era_lat, era_lon)
    np.testing.assert_allclose(wl2[::-1], wl)


class _Dom(PointDomain):
    def regions(self):
        n = self.ncell
        s = np.zeros(n, bool)
        s[: n // 2] = True
        return {"all": np.ones(n, bool), "south": s, "north": ~s}


def test_spatial_measures_detect_structure():
    lat = np.repeat(np.arange(36.0, 37.0, 0.25), 4)
    lon = np.tile(np.arange(127.0, 128.0, 0.25), 4)
    dom = _Dom(lat, lon)
    pairs = verify_full.neighbour_pairs(dom)
    assert len(pairs) == 2 * 4 * 3                     # 4x4 block: 12 east-west + 12 north-south pairs
    rng = np.random.default_rng(0)
    M, L, C = 30, 2, lat.size
    common = rng.normal(size=(M, L, 1))                 # perfectly coherent members across cells
    mem = common + 0.01 * rng.normal(size=(M, L, C))
    y = rng.normal(size=(L, C))
    out = verify_full.spatial(mem, y, np.zeros((L, C)), dom, pairs, rng)
    assert (out["nd"] < 0.2 * out["nd_shuf"]).all()     # shuffling destroys the spatial coherence
    np.testing.assert_allclose(np.sort(mem, 0), np.sort(np.take_along_axis(mem, np.argsort(mem, 0), 0), 0))
