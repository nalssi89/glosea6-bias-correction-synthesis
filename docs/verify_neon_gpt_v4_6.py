"""Check Neon v4.6 notes from the project root. No B-period observations used."""
import calendar
import datetime as dt
import json
from collections import defaultdict
from math import sqrt, pi
from pathlib import Path
from statistics import NormalDist

import netCDF4 as nc
import numpy as np

from verify_plan_gpt_v4_5 import date, grid, interpolation, stream


def expected_scores():
    normal = NormalDist()
    truth = 1 / sqrt(pi)
    for m in (3, 7, 24, 56):
        # E|Y-x| for Y standard normal, deterministic midpoint quantiles x
        x = [normal.inv_cdf((r + 0.5) / m) for r in range(m)]
        a = sum(2 * normal.pdf(z) + z * (2 * normal.cdf(z) - 1) for z in x) / m
        b = sum(abs(u-v) for u in x for v in x) / (2 * m**2)
        empirical = a - b
        fair = a - b * m / (m-1)
        print("ECC", m, "empirical, fair, apparent skill", empirical, fair, 1 - fair/truth)


def archive():
    y, x, _ = grid()
    points = None
    fields, periods = {}, {}
    with stream("Glosea6/*prcp*.tar.gz") as tar:
        for item in tar:
            if not item.isfile() or not item.name.startswith("prcp/"):
                continue
            _, _, init, kind, scale, name = item.name.split("/")
            year = int(name.split("_")[-2][:4]) if kind == "HCST" else 0
            if name.endswith(".json"):
                meta = json.load(tar.extractfile(item))
                for r in meta["logical_periods"]:
                    key = (init, scale, year, r["original_lead"])
                    periods[key] = (date(r["valid_start"]), date(r["valid_end"]))
            elif year <= 2016:
                with nc.Dataset("field", memory=tar.extractfile(item).read()) as ds:
                    ds.set_auto_mask(False)
                    if points is None:
                        points = interpolation(ds, y, x)
                    val = ds[next(iter(ds.variables))][:].astype(float)
                    assert val.min() >= 0 and val.max() < 1
                    val[val < 1e-8] = 0
                    if year:
                        val = val.mean(axis=0)
                    fields[init, scale, year] = sum(val[..., i, j]*w for i, j, w in points)
    return y, fields, periods


def windows(periods):
    inits = sorted({key[0] for key in periods})
    assert len(inits) == 230 and inits[-12] == "20260511"
    print("52-week histories for final 12", [min(52, j-32) for j in range(218, 230)], list(range(12)))
    for scale, lead in [("week", 3), ("mon", 1)]:
        # Example calendar bins, not prescribed in the plan.
        for lo, hi in [(0, 32), (32, 84), (218, 230)]:
            seen = set()
            for init in inits[lo:hi]:
                seen.add(periods[init, scale, 0, lead][0].month)
            print(scale, lead, inits[lo], "prior same-month history", hi-lo-len(seen), "/", hi-lo)
        kept = []
        for j, init in enumerate(inits):
            if "20230102" <= init <= "20251229":
                for year in range(1993, 2017):
                    a, b = periods[init, scale, year, lead]
                    old = inits[max(32, j-52):j]
                    kept.append(sum(v < a or u > b for u, v in
                                    (periods[p, scale, year, lead] for p in old)))
        print(scale, lead, "same source year cases retained by date-only filter",
              np.min(kept), np.median(kept), np.max(kept))


def spread(y, fields, periods):
    weights = np.cos(np.deg2rad(y))
    weights /= weights.sum()
    with nc.Dataset(next(Path("ERA5_ASOS").glob("*.nc"))) as f:
        mask = f["land_mask"][:].data == 1
        obs = f["tp"][:].filled(np.nan)[:, mask]
    origin = dt.date(1991, 1, 1)

    def total(a, b):
        return obs[(a-origin).days:(b-origin).days+1].sum(axis=0, dtype=float)

    def clim(a, scale):
        days = []
        for year in range(1991, 2021):
            try:
                start = a.replace(year=year)
            except ValueError:
                start = dt.date(year, 3, 1)
            length = 7 if scale == "week" else calendar.monthrange(year, a.month)[1]
            days.append(total(start, start+dt.timedelta(days=length-1)))
        return np.array(days)

    ratios = defaultdict(list)
    fallback = 0
    for (init, scale, year, lead), (a, b) in periods.items():
        if year:
            continue
        hind, history = [], []
        for yr in range(1993, 2017):
            t, u = periods[init, scale, yr, lead]
            history.append(total(t, u))
            hind.append(fields[init, scale, yr][lead-1] * ((u-t).days+1) * 86400)
        mu = np.mean(hind, axis=0)
        raw = fields[init, scale, 0][:, lead-1] * ((b-a).days+1) * 86400
        climate = clim(a, scale)
        low = mu < 0.1
        fallback += low.sum()
        pred = raw * np.mean(history, axis=0) / np.where(low, 1, mu)
        if low.any():
            raise ValueError("Climatology fallback requires a rank assignment rule")
        r = (pred @ weights).std(ddof=1) / (climate @ weights).std(ddof=1)
        ratios[scale, lead].append(r)
    print("M1 fallback cells", fallback)
    for key in sorted(ratios):
        r = np.array(ratios[key])
        print("M1", key, len(r), "median", np.median(r), "warnings", (r > 1.2).sum())


if __name__ == "__main__":
    expected_scores()
    lat, values, dates = archive()
    windows(dates)
    spread(lat, values, dates)
