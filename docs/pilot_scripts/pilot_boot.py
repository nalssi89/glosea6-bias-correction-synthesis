import sys, pandas as pd, numpy as np
S = sys.argv[1]
a = pd.read_pickle(S + "/pilot_hcst.pkl"); b = pd.read_pickle(S + "/pilot_hcst2.pkl")
print("cols1", list(a.columns)); print("len", len(a), len(b))
rng = np.random.default_rng(0)
for var, pairs in (("t15m", [("REG_pool_year", "DQM_gauss"), ("REG_pool_year", "M1_mean"), ("M1_mean", "DQM_gauss"), ("M1_errspread", "DQM_gauss"), ("REG_pool_year", "CLIM")]),
                   ("prcp", [("NS_pool_year", "EQM"), ("NS_pool_year", "NS_rho0"), ("EQM", "NS_rho0"), ("EQM", "CLIM")])):
    x = a[a["var"] == var].reset_index(drop=True); y = b[b["var"] == var].reset_index(drop=True)
    assert len(x) == len(y) and (x.g.values == y.g.values).all()
    k = "M1_mean" if var == "t15m" else "EQM"
    print(var, "align check max|diff|", float(np.abs(x[k].values - y[k].values).max()), float(np.abs(x["CLIM"].values - y["CLIM"].values).max()))
    d = y.copy()
    if var == "t15m": d["DQM_gauss"] = x["DQM_gauss"].values
    d["yr"] = np.arange(len(d)) % 24
    for g in ("W01-02", "W03-06", "W07-08", "M01-03"):
        s = d[d.g == g].groupby("yr").mean(numeric_only=True)  # equal n per year
        for p, q in pairs:
            ref = "CLIM"
            pt = (s[q].mean() - s[p].mean()) / s[ref].mean()
            idx = rng.integers(0, 24, size=(2000, 24))
            bs = (s[q].values[idx].mean(1) - s[p].values[idx].mean(1)) / s[ref].values[idx].mean(1)
            lo, hi = np.percentile(bs, [5, 95])
            print(f"{var} {g} dCRPSS {p} - {q}: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]  P(>0)={np.mean(bs>0):.2f}")
