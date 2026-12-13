# Pilot: leave-one-year-out on HCST (KMA area mean, ASOS truth). Does not touch FCST verification.
import pickle, sys, math
import pandas as pd, numpy as np
from scipy.stats import norm
D = pickle.load(open(sys.argv[1] + "/pretask.pkl", "rb"))
ref = D["data/asos/asos_kma_period_reference.csv.gz"].copy(); ref["v"] = ref.VALUE.astype(float); ref["ry"] = ref.REFERENCE_YEAR.astype(int)
YRS = np.arange(1993, 2017); ZK = norm.ppf((np.arange(1, 100) - 0.5) / 99)
def fair(ens, y):
    M = len(ens); return np.abs(ens - y).mean() - np.abs(ens[:, None] - ens[None, :]).sum() / (2 * M * (M - 1))
def gcrps(mu, sg, y):
    z = (y - mu) / sg; return sg * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))
def qcrps(q, y):
    p = (np.arange(1, 100) - 0.5) / 99; d = y - q; return 2 * np.mean(np.where(d >= 0, p * d, (p - 1) * d))
def lin(t, v):
    b, a = np.polyfit(t, v, 1); return a, b
grp = lambda l: "W01-02" if l in ("W01", "W02") else "W03-06" if l in ("W03", "W04", "W05", "W06") else "W07-08" if l in ("W07", "W08") else "M01-03"
out = []
for prod in ("1mon", "3mon"):
    for var in ("t15m", "prcp"):
        h = D[f"data/model/hcst_mapping/{prod}_{var}.csv.gz"]
        h = h[(h.INIT_DATE >= "20230102") & (h.INIT_DATE <= "20251229")].copy(); h["v"] = h.VALUE.astype(float); h["sy"] = h.SOURCE_YEAR.astype(int)
        if prod == "3mon": h = h[h.LEAD <= "M03"]
        X = h.pivot_table(index=["INIT_DATE", "LEAD", "sy"], columns="MEMBER_NUMBER", values="v")
        r = ref[(ref.PRODUCT == prod) & (ref.VARIABLE == var) & (ref.AREA_VALID == "1")].set_index(["INIT_DATE", "LEAD", "ry"]).v
        for (init, lead), xb in X.groupby(level=[0, 1]):
            x = xb.droplevel([0, 1]).reindex(YRS).values
            try: o = r.loc[(init, lead)].reindex(YRS).values
            except KeyError: continue
            if np.isnan(x).any() or np.isnan(o).any() or x.shape[1] != 7: continue
            for i, y in enumerate(YRS):
                tr = np.arange(24) != i; t = YRS[tr].astype(float); xt, ot = x[tr], o[tr]; xe = x[i]; n = 23
                rec = dict(prod=prod, var=var, g=grp(lead), init=init, lead=lead)
                if var == "t15m":
                    mo, so = ot.mean(), ot.std(ddof=1); mm, sm = xt.mean(), xt.std(ddof=1)
                    ao, bo = lin(t, ot); ro = ot - (ao + bo * t); am, bm = lin(t, xt.mean(1)); rm = xt - (am + bm * t)[:, None]
                    to_, tm_ = ao + bo * y, am + bm * y
                    lev = 1 + 1 / n + (y - t.mean()) ** 2 / ((t - t.mean()) ** 2).sum()
                    rec["CLIM"] = gcrps(mo, so * math.sqrt(1 + 1 / n), o[i])
                    rec["CLIM_trend"] = gcrps(to_, ro.std(ddof=2) * math.sqrt(lev), o[i])
                    rec["M1_mean"] = fair(xe - mm + mo, o[i])
                    rec["MVA"] = fair(mo + (xe - mm) * so / sm, o[i])
                    rec["DQM_gauss"] = fair(to_ + (xe - tm_) * ro.std(ddof=1) / rm.std(ddof=1), o[i])
                    e = rm.mean(1); b = (e * ro).sum() / (e * e).sum(); res = ro - b * e; s2 = (res ** 2).sum() / (n - 3)
                    ee = xe.mean() - tm_
                    rec["REG_trend"] = gcrps(to_ + b * ee, math.sqrt(s2 * (lev + ee ** 2 / (e * e).sum())), o[i])
                    e0 = xt.mean(1) - mm; b0 = (e0 * (ot - mo)).sum() / (e0 * e0).sum(); r0 = (ot - mo) - b0 * e0; s20 = (r0 ** 2).sum() / (n - 2); e00 = xe.mean() - mm
                    rec["REG_notrend"] = gcrps(mo + b0 * e00, math.sqrt(s20 * (1 + 1 / n + e00 ** 2 / (e0 * e0).sum())), o[i])
                    rec["corr_tr"] = b * np.sqrt((e * e).sum() / (ro * ro).sum())
                else:
                    rec["CLIM"] = fair(ot, o[i])
                    rec["M1_mult"] = fair(xe * ot.mean() / max(xt.mean(), 1e-6), o[i])
                    ms, os_ = np.sort(xt.ravel()), np.sort(ot)
                    pm = (np.arange(len(ms)) + 0.5) / len(ms); po = (np.arange(n) + 0.5) / n
                    rec["EQM"] = fair(np.interp(np.interp(xe, ms, pm), po, os_), o[i])
                    so_, sx = np.sqrt(ot), np.sqrt(xt).mean(1); mo, mx = so_.mean(), sx.mean()
                    e = sx - mx; b = (e * (so_ - mo)).sum() / (e * e).sum(); res = (so_ - mo) - b * e; s2 = (res ** 2).sum() / (n - 2); ee = np.sqrt(xe).mean() - mx
                    q = np.maximum(0, mo + b * ee + math.sqrt(s2 * (1 + 1 / n + ee ** 2 / (e * e).sum())) * ZK) ** 2
                    rec["REG_sqrt"] = qcrps(q, o[i])
                    qc = np.maximum(0, mo + so_.std(ddof=1) * math.sqrt(1 + 1 / n) * ZK) ** 2
                    rec["CLIM_sqrtN"] = qcrps(qc, o[i])
                out.append(rec)
R = pd.DataFrame(out); R.to_pickle(sys.argv[1] + "/pilot_hcst.pkl")
pd.set_option("display.width", 250)
for var, cols in (("t15m", ["CLIM", "CLIM_trend", "M1_mean", "MVA", "DQM_gauss", "REG_notrend", "REG_trend"]), ("prcp", ["CLIM", "CLIM_sqrtN", "M1_mult", "EQM", "REG_sqrt"])):
    d = R[R["var"] == var]; m = d.groupby("g")[cols].mean(); n = d.groupby("g").size()
    ss = (1 - m.div(m["CLIM"], axis=0)).round(3); ss["n_cases"] = n
    print(f"== {var}: CRPSS vs CLIM (LOYO, HCST 1993-2016, inits 2023-2025)"); print(ss.to_string())
    if var == "t15m": print("   mean detrended corr(ens mean, obs):", d.groupby("g").corr_tr.mean().round(3).to_dict())
