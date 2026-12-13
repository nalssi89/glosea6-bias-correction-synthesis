import numpy as np

from ocp import dates as D
from ocp.clim import climatology as CL
from ocp.grid.interp import Bilinear


def test_bilinear_reproduces_constant_and_linear_fields():
    lat = np.linspace(31.1, 45.0, 26)
    lon = np.linspace(122.5, 133.3, 14)
    rng = np.random.default_rng(0)
    tl, tn = rng.uniform(33, 43, 50), rng.uniform(124.5, 130.5, 50)
    b = Bilinear(lat, lon, tl, tn)
    assert np.allclose(b.W.sum(1), 1) and (b.W >= 0).all()
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    assert np.allclose(b(np.full((26, 14), 3.0)), 3.0)
    assert np.allclose(b(2 * LA - 0.5 * LO + 1), 2 * tl - 0.5 * tn + 1)


def test_bilinear_is_order_invariant():
    lat = np.linspace(31.1, 45.0, 26)
    lon = np.linspace(122.5, 133.3, 14)
    rng = np.random.default_rng(1)
    field = rng.normal(size=(26, 14))
    tl, tn = rng.uniform(33, 43, 20), rng.uniform(124.5, 130.5, 20)
    a = Bilinear(lat, lon, tl, tn)(field)
    b = Bilinear(lat[::-1], lon, tl, tn)(field[::-1])
    assert np.allclose(a, b)


def _span(w):
    return D.fmt(D.EPOCH + __import__("datetime").timedelta(days=int(w[0]))), \
        D.fmt(D.EPOCH + __import__("datetime").timedelta(days=int(w[1])))


def test_week_window_feb_26():
    # 2024-02-26..03-03 (leap year) -> in a non-leap normal year 26 Feb .. 4 Mar (7 days)
    s, e = _span(CL.window("20240226", "20240303", "week", 1999))
    assert (s, e) == ("19990226", "19990304")
    s, e = _span(CL.window("20240226", "20240303", "week", 2000))
    assert (s, e) == ("20000226", "20000303")


def test_week_window_feb_29_start_and_year_crossing():
    s, e = _span(CL.window("20240229", "20240306", "week", 1999))
    assert (s, e) == ("19990301", "19990307")
    s, e = _span(CL.window("20221226", "20230101", "week", 2020))
    assert (s, e) == ("20201226", "20210101")         # needs 2021-01-01 (GPT v4.5 #1)


def test_month_window_february():
    assert _span(CL.window("20240201", "20240229", "mon", 1999)) == ("19990201", "19990228")
    assert _span(CL.window("20240201", "20240229", "mon", 2000)) == ("20000201", "20000229")


def test_terciles_and_categories():
    s = np.arange(30.0)[:, None]
    lo, hi = CL.terciles(s)
    assert np.allclose(lo, np.quantile(np.arange(30.0), 1 / 3)) and np.allclose(hi, np.quantile(np.arange(30.0), 2 / 3))
    assert list(CL.category(np.array([lo[0] - 1, lo[0], hi[0], hi[0] + 1]), lo[0], hi[0])) == [0, 1, 1, 2]


def test_zero_boundary_precipitation_probs():
    s = np.array([0, 0, 0, 0, 0, 0, 0, 1, 2, 3.0])[:, None]
    lo, hi = CL.terciles(s)
    assert lo[0] == 0 and hi[0] == 0
    p = CL.category_probs(s, lo, hi)
    assert np.allclose(p.sum(-1), 1) and p[0, 0] == 0          # nothing below a zero boundary
