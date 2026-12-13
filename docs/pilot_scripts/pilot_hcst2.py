# Pilot 2: pooled-coefficient recalibration candidates (LOYO on HCST, KMA area mean, ASOS truth)
import pickle, sys, math, warnings
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from scipy.stats import norm
D = pickle.load(open(sys.argv[1] + "/pretask.pkl", "rb"))
ref = D["data/asos/asos_kma_period_reference.csv.gz"].copy(); ref["v"] = ref.VALUE.astype(float); ref["ry"] = ref.REFERENCE_YEAR.astype(int)
YRS = np.arange(1993, 2017); n = 23; PK = (np.arange(1, 100) - 0.5) / 99; ZK = norm.ppf(PK); PO = (np.arange(n) + 0.5) / n; ZO = norm.ppf(PO)
def fair(ens, y):
    M = len(ens); return np.abs(ens - y).mean() - np.abs(ens[:, None] - ens[None, :]).sum() / (2 * M * (M - 1))
def gcrps(mu, sg, y):
    z = (y - mu) / sg; return sg * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))
def qcrps(q, y):
    d = y - q; return 2 * np.mean(np.where(d >= 0, PK * d, (PK - 1) * d))
grp = lambda l: "W01-02" if l in ("W01", "W02") else "W03-06" if l in ("W03", "W04", "W05", "W06") else "W07-08" if l in ("W07", "W08") else "M01-03"
def nscore(v):  # normal scores of a train vector
    r = np.argsort(np.argsort(v)); return ZO[r]
res_all = []
for var in ("t15m", "prcp"):
    cases = []
    for prod in ("1mon", "3mon"):
        h = D[f"data/model/hcst_mapping/{prod}_{var}.csv.gz"]
        h = h[(h.INIT_DATE >= "20230102") & (h.INIT_DATE <= "20251229")].copy(); h["v"] = h.VALUE.astype(float); h["sy"] = h.SOURCE_YEAR.astype(int)
        if prod == "3mon": h = h[h.LEAD <= "M03"]
        X = h.pivot_table(index=["INIT_DATE", "LEAD", "sy"], columns="MEMBER_NUMBER", values="v")
        r = ref[(ref.PRODUCT == prod) & (ref.VARIABLE == var) & (ref.AREA_VALID == "1")].set_index(["INIT_DATE", "LEAD", "ry"]).v
        for (init, lead), xb in X.groupby(level=[0, 1]):
            x = xb.droplevel([0, 1]).reindex(YRS).values
            if (init, lead) not in r.index.droplevel(2): continue
            o = r.loc[(init, lead)].reindex(YRS).values
            if np.isnan(x).any() or np.isnan(o).any() or x.shape[1] != 7: continue
            cases.append((init, lead, x, o))
    C = len(cases); lead_arr = np.array([c[1] for c in cases]); woy = np.array([pd.Timestamp(c[0]).dayofyear / 7.0 for c in cases])
    X = np.stack([c[2] for c in cases]); O = np.stack([c[3] for c in cases]); EM = X.mean(2) if var == "t15m" else np.sqrt(X).mean(2)
    # per-case, per-left-out-year train correlations (Pearson for temp on raw; normal-score corr for both)
    Rp = np.zeros((C, 24)); Rn = np.zeros((C, 24))
    for i in range(24):
        tr = np.arange(24) != i
        e, o = EM[:, tr], O[:, tr]
        ec, oc = e - e.mean(1, keepdims=True), o - o.mean(1, keepdims=True)
        Rp[:, i] = (ec * oc).sum(1) / np.sqrt((ec ** 2).sum(1) * (oc ** 2).sum(1))
        ne = np.apply_along_axis(nscore, 1, e); no = np.apply_along_axis(nscore, 1, o)
        Rn[:, i] = (ne * no).sum(1) / (ZO ** 2).sum()
    # pooled rho: by lead all-year, and by lead within +-6 weeks (circular)
    def pool(R, seasonal):
        P = np.zeros_like(R)
        for c in range(C):
            m = lead_arr == lead_arr[c]
            if seasonal:
                d = np.abs(woy - woy[c]); d = np.minimum(d, 52.18 - d); m &= d <= 6
            P[c] = R[m].mean(0)
        return np.clip(P, 0, 0.99)
    Pp_all, Pp_sea, Pn_all, Pn_sea = pool(Rp, False), pool(Rp, True), pool(Rn, False), pool(Rn, True)
    for c in range(C):
        init, lead, x, o = cases[c]
        for i in range(24):
            tr = np.arange(24) != i; xt, ot, xe = x[tr], o[tr], x[i]; y = o[i]
            rec = dict(var=var, g=grp(lead))
            rec["CLIM"] = gcrps(ot.mean(), ot.std(ddof=1) * math.sqrt(1 + 1 / n), y) if var == "t15m" else fair(ot, y)
            et, ee = EM[c, tr], EM[c, i]
            if var == "t15m":
                mo, so, mm = ot.mean(), ot.std(ddof=1), xt.mean()
                rec["M1_mean"] = fair(xe - mm + mo, y)
                rec["DQM_gauss"] = np.nan
                err = (et - mm + mo) - ot; rec["M1_errspread"] = gcrps(ee - mm + mo, math.sqrt((err ** 2).sum() / (n - 1) * (1 + 1 / n)), y)
                ze = (ee - et.mean()) / et.std(ddof=1)
                for nm, P in (("REG_local", np.clip(Rp, 0, 0.99)), ("REG_pool_year", Pp_all), ("REG_pool_season", Pp_sea)):
                    rho = P[c, i]; rec[nm] = gcrps(mo + rho * so * ze, so * math.sqrt((1 - rho ** 2) * (1 + 1 / n)), y)
            else:
                rec["M1_mult"] = fair(xe * ot.mean() / max(xt.mean(), 1e-6), y)
                ms, os_ = np.sort(xt.ravel()), np.sort(ot); pm = (np.arange(len(ms)) + 0.5) / len(ms)
                rec["EQM"] = fair(np.interp(np.interp(xe, ms, pm), PO, os_), y)
            # normal-score CCR: reverts to empirical climatology when rho -> 0
            os_ = np.sort(ot); p = np.clip(np.interp(ee, np.sort(et), PO), PO[0], PO[-1]); ze = norm.ppf(p)
            for nm, P in (("NS_rho0", None), ("NS_local", np.clip(Rn, 0, 0.99)), ("NS_pool_year", Pn_all), ("NS_pool_season", Pn_sea)):
                rho = 0.0 if P is None else P[c, i]
                u = norm.cdf(rho * ze + math.sqrt(1 - rho ** 2) * ZK); rec[nm] = qcrps(np.interp(u, PO, os_), y)
            res_all.append(rec)
    print(var, "cases", C, "| pooled rho (normal-score) by lead group:", {g: round(float(Pn_all[np.array([grp(l) == g for l in lead_arr])].mean()), 3) for g in ("W01-02", "W03-06", "W07-08", "M01-03")}, "| local rho sd across cases:", round(float(Rn.std()), 3))
R = pd.DataFrame(res_all); R.to_pickle(sys.argv[1] + "/pilot_hcst2.pkl")
pd.set_option("display.width", 250)
for var in ("t15m", "prcp"):
    d = R[R["var"] == var].drop(columns=["var"]).dropna(axis=1, how="all"); m = d.groupby("g").mean()
    print(f"== {var}: CRPSS vs CLIM"); print((1 - m.div(m["CLIM"], axis=0)).drop(columns=["CLIM"]).round(3).to_string())
