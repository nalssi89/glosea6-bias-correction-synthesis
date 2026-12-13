# Independent check of the 403-cell warming table (A-T): own interpolation, own date handling
import sys, tarfile, json, collections, pickle
import numpy as np, netCDF4, xarray as xr
from scipy.interpolate import RegularGridInterpolator
P = "/Users/mac_mini_seoul/Projects/objective_climate_prediction"
ds = xr.open_dataset(f"{P}/ERA5_ASOS/korea_era5_asos66_daily_1991_2026.nc")
mask = ds.land_mask.values == 1; south = (ds.land_mask_south.values == 1)[mask]
LAT, LON = np.meshgrid(ds.latitude.values, ds.longitude.values, indexing="ij"); pts = np.c_[LAT[mask], LON[mask]]
w = np.cos(np.deg2rad(pts[:, 0])); t2m = ds.t2m
print("cells", mask.sum(), "south", south.sum(), "t2m units", t2m.attrs.get("units"))
valid = {}; model = {}
with tarfile.open(f"{P}/Glosea6/GLOSEA6_KOREA_GRID_t15m_prcp_20220307-20260727_8week_3mon.tar.gz", "r|gz") as tf:
    for ti in tf:
        if not ti.isfile(): continue
        p = ti.name.split("/")
        if p[0] != "t15m" or p[3] != "HCST" or p[2] < "20260511": continue
        base = ti.name.rsplit(".", 1)[0]
        if ti.name.endswith(".json"):
            j = json.loads(tf.extractfile(ti).read()); valid[base] = [(r["valid_start"], r["valid_end"], r["original_lead"]) for r in j["logical_periods"]]
        elif ti.name.endswith(".nc"):
            nc = netCDF4.Dataset("m", memory=tf.extractfile(ti).read())
            vn = [v for v in nc.variables if nc.variables[v].ndim == 4][0]
            a = np.asarray(nc.variables[vn][:], dtype=np.float64).mean(0) - 273.15
            la, lo = np.asarray(nc.variables["lat_0"][:], float), np.asarray(nc.variables["lon_0"][:], float)
            if la[0] > la[-1]: la, a = la[::-1], a[:, ::-1, :]
            model[base] = np.stack([RegularGridInterpolator((la, lo), a[k], method="linear")(pts) for k in range(a.shape[0])])
print("files", len(model), len(valid))
rows = []
for base, m in model.items():
    p = base.split("/"); init, scale = p[2], p[4]; yr = int(base.split("_")[-2][:4])
    assert len(valid[base]) == m.shape[0], (base, len(valid[base]), m.shape)
    for k, (s, e, lead) in enumerate(valid[base]):
        fmt = lambda d: f"{d[:4]}-{d[4:6]}-{d[6:]}" if "-" not in d else d
        o = t2m.sel(time=slice(fmt(s), fmt(e))).values[:, mask]; nd = (np.datetime64(fmt(e)) - np.datetime64(fmt(s))).astype(int) + 1
        assert o.shape[0] == nd, (s, e, o.shape)
        o = o.mean(0)
        rows.append((init, ("W" if scale == "week" else "M") + f"{lead:02d}", yr, fmt(s)[5:7], (w * o).sum() / w.sum(), (w * m[k]).sum() / w.sum(),
                     (w[south] * o[south]).sum() / w[south].sum(), (w[south] * m[k][south]).sum() / w[south].sum(),
                     (w[~south] * o[~south]).sum() / w[~south].sum(), (w[~south] * m[k][~south]).sum() / w[~south].sum()))
import pandas as pd
R = pd.DataFrame(rows, columns=["init", "lead", "yr", "mon", "obs", "mod", "obs_s", "mod_s", "obs_n", "mod_n"]); R.to_pickle(sys.argv[1] + "/at_grid.pkl")
print("inits", R.init.nunique(), "years", R.yr.min(), R.yr.max(), "leads", sorted(R.lead.unique()))
G = {"W01-02": ["W01", "W02"], "W03-06": ["W03", "W04", "W05", "W06"], "W07-08": ["W07", "W08"], "M01-03": ["M01", "M02", "M03"]}
def change(d, lo, hi, cols):
    a = d[(d.yr >= lo) & (d.yr <= hi)].groupby(["init", "lead"])[cols].mean(); b = d[d.yr <= 2016].groupby(["init", "lead"])[cols].mean(); return a - b
for lo, hi in ((2017, 2021), (2017, 2022)):
    print(f"== {lo}-{hi} minus 1993-2016: simple mean over issue x lead | month-equal (target month of 2017, then lead)")
    for g, leads in G.items():
        d = R[R.lead.isin(leads)]; c = change(d, lo, hi, ["obs", "mod", "obs_s", "mod_s", "obs_n", "mod_n"]); s = c.mean()
        mon = d[d.yr == 2017].groupby(["init", "lead"]).mon.first(); cc = c.join(mon)
        me = cc.groupby(["lead", "mon"])[["obs", "mod"]].mean().groupby("lead").mean().mean()
        print(f"{g} n={len(c)} all403 obs {s.obs:.3f} mod {s['mod']:.3f} diff {s['mod']-s.obs:+.3f} | month-equal obs {me.obs:.3f} mod {me['mod']:.3f} diff {me['mod']-me.obs:+.3f} | south diff {s.mod_s-s.obs_s:+.3f} north diff {s.mod_n-s.obs_n:+.3f}")
# per-year excess (model anomaly - obs anomaly vs 1993-2016 mean), W03-06 and M01-03
for g in ("W03-06", "M01-03"):
    d = R[R.lead.isin(G[g])].copy(); b = d[d.yr <= 2016].groupby(["init", "lead"])[["obs", "mod"]].mean().rename(columns=lambda c: c + "_b")
    d = d.join(b, on=["init", "lead"]); d["ex"] = (d["mod"] - d.mod_b) - (d.obs - d.obs_b)
    print(g, "excess by year 2017-2022:", d[d.yr >= 2017].groupby("yr").ex.mean().round(2).to_dict(), "| sd of yearly excess 1993-2016:", round(float(d[d.yr <= 2016].groupby("yr").ex.mean().std()), 2))
