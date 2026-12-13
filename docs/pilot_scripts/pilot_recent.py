# Use of hindcast years 2017-2022 (30-year regime inits only): temporal holdout train 1993-2016 -> test 2017-2022
import pickle, sys, math, warnings
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from scipy.stats import norm
D = pickle.load(open(sys.argv[1] + "/pretask.pkl", "rb"))
ref = D["data/asos/asos_kma_period_reference.csv.gz"].copy(); ref["v"] = ref.VALUE.astype(float); ref["ry"] = ref.REFERENCE_YEAR.astype(int)
Y = np.arange(1993, 2023); TR = Y <= 2016; TE = np.where(~TR)[0]
def fair(ens, y):
    M = len(ens); return np.abs(ens - y).mean() - np.abs(ens[:, None] - ens[None, :]).sum() / (2 * M * (M - 1))
def gcrps(mu, sg, y):
    z = (y - mu) / sg; return sg * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))
def lin(t, v):
    b = np.polyfit(t, v, 1); return b
grp = lambda l: "W01-02" if l in ("W01", "W02") else "W03-06" if l in ("W03", "W04", "W05", "W06") else "W07-08" if l in ("W07", "W08") else "M01-03"
out = []
for var in ("t15m", "prcp"):
    cases = []
    for prod in ("1mon", "3mon"):
        h = D[f"data/model/hcst_mapping/{prod}_{var}.csv.gz"]
        h = h[h.INIT_DATE >= "20260511"].copy(); h["v"] = h.VALUE.astype(float); h["sy"] = h.SOURCE_YEAR.astype(int)
        if prod == "3mon": h = h[h.LEAD <= "M03"]
        X = h.pivot_table(index=["INIT_DATE", "LEAD", "sy"], columns="MEMBER_NUMBER", values="v")
        r = ref[(ref.PRODUCT == prod) & (ref.VARIABLE == var) & (ref.AREA_VALID == "1")].set_index(["INIT_DATE", "LEAD", "ry"]).v
        for (init, lead), xb in X.groupby(level=[0, 1]):
            x = xb.droplevel([0, 1]).reindex(Y).values
            if (init, lead) not in r.index.droplevel(2): continue
            o = r.loc[(init, lead)].reindex(Y).values
            if np.isnan(x).any() or np.isnan(o).any(): continue
            cases.append((init, lead, x, o))
    C = len(cases); leads = np.array([c[1] for c in cases])
    print(var, "cases", C, "inits", len(set(c[0] for c in cases)), "members", cases[0][2].shape)
    X = np.stack([c[2] for c in cases]); O = np.stack([c[3] for c in cases]); EM = X.mean(2)
    def rho_pool(mask_years, detr=False):
        e, o = EM[:, mask_years].copy(), O[:, mask_years].copy(); t = Y[mask_years]
        if detr:
            for c in range(C):
                e[c] -= np.polyval(lin(t, e[c]), t); o[c] -= np.polyval(lin(t, o[c]), t)
        ec, oc = e - e.mean(1, keepdims=True), o - o.mean(1, keepdims=True)
        r = (ec * oc).sum(1) / np.sqrt((ec ** 2).sum(1) * (oc ** 2).sum(1))
        return {l: float(np.clip(r[leads == l].mean(), 0, 0.99)) for l in set(leads)}
    R24 = rho_pool(TR); R24d = rho_pool(TR, True)
    R29 = {}
    for i in TE:
        m = np.ones(30, bool); m[i] = False; R29[i] = rho_pool(m)
    for c in range(C):
        init, lead, x, o = cases[c]; em = EM[c]; t24 = Y[TR]; n = 24
        xt, ot, et = x[TR], o[TR], em[TR]; mo, so, mm, se = ot.mean(), ot.std(ddof=1), xt.mean(), et.std(ddof=1)
        bo, bm = lin(t24, ot), lin(np.repeat(t24, x.shape[1]), xt.ravel())
        ro = ot - np.polyval(bo, t24); rm = xt - np.polyval(bm, t24)[:, None]; re_ = et - np.polyval(bm, t24)
        Sxx = ((t24 - t24.mean()) ** 2).sum()
        for i in TE:
            y, xe, ee, ty = o[i], x[i], em[i], Y[i]
            lev = 1 + 1 / n + (ty - t24.mean()) ** 2 / Sxx; to_, tm_ = np.polyval(bo, ty), np.polyval(bm, ty)
            rec = dict(var=var, g=grp(lead), yr=ty, obs_anom=y - mo, mod_anom=ee - mm, trend_anom=to_ - mo)
            if var == "t15m":
                rec["CLIM24"] = gcrps(mo, so * math.sqrt(1 + 1 / n), y)
                rec["CLIM24_trend"] = gcrps(to_, ro.std(ddof=2) * math.sqrt(lev), y)
                rec["M1_24"] = fair(xe - mm + mo, y)
                rec["DQM_24(trend)"] = fair(to_ + (xe - tm_) * ro.std(ddof=1) / rm.std(ddof=1), y)
                rho = R24[lead]; rec["REG_24"] = gcrps(mo + rho * so * (ee - mm) / se, so * math.sqrt((1 - rho ** 2) * (1 + 1 / n)), y)
                rho = R24d[lead]; sro, sre = ro.std(ddof=2), re_.std(ddof=2)
                rec["REG_24_trend"] = gcrps(to_ + rho * sro * (ee - tm_) / sre, sro * math.sqrt((1 - rho ** 2) * lev), y)
                m = np.ones(30, bool); m[i] = False; o29, x29, e29 = o[m], x[m], em[m]; n2 = 29
                mo2, so2 = o29.mean(), o29.std(ddof=1)
                rec["CLIM29"] = gcrps(mo2, so2 * math.sqrt(1 + 1 / n2), y)
                rec["M1_29"] = fair(xe - x29.mean() + mo2, y)
                rho = R29[i][lead]; rec["REG_29"] = gcrps(mo2 + rho * so2 * (ee - e29.mean()) / e29.std(ddof=1), so2 * math.sqrt((1 - rho ** 2) * (1 + 1 / n2)), y)
                rec["bias_M1_24"] = (ee - mm + mo) - y; rec["bias_DQM"] = (to_ + (ee - tm_)) - y; rec["bias_M1_29"] = (ee - x29.mean() + mo2) - y; rec["bias_CLIM24"] = mo - y
            else:
                def eqm(xtr, otr):
                    ms, os_ = np.sort(xtr.ravel()), np.sort(otr); pm = (np.arange(len(ms)) + 0.5) / len(ms); po = (np.arange(len(os_)) + 0.5) / len(os_)
                    return np.interp(np.interp(xe, ms, pm), po, os_)
                m = np.ones(30, bool); m[i] = False
                rec["CLIM24"] = fair(ot, y); rec["CLIM29"] = fair(o[m], y)
                rec["M1mult_24"] = fair(xe * mo / max(mm, 1e-6), y)
                rec["EQM_24"] = fair(eqm(xt, ot), y); rec["EQM_29"] = fair(eqm(x[m], o[m]), y)
            out.append(rec)
R = pd.DataFrame(out); R.to_pickle(sys.argv[1] + "/pilot_recent.pkl"); pd.set_option("display.width", 250)
G = ["W01-02", "W03-06", "W07-08", "M01-03"]
for var in ("t15m", "prcp"):
    d = R[R["var"] == var].dropna(axis=1, how="all")
    print(f"== {var}: 2017-2022 mean anomaly vs 1993-2016 mean (obs / model ens-mean / obs linear-trend extrapolation)")
    print(d.groupby("g")[["obs_anom", "mod_anom", "trend_anom"]].mean().reindex(G).round(2).to_string())
    sc = [c for c in d.columns if c not in ("var", "g", "yr", "obs_anom", "mod_anom", "trend_anom") and not c.startswith("bias")]
    m = d.groupby("g")[sc].mean().reindex(G)
    print(f"== {var}: CRPSS vs CLIM24 (test years 2017-2022)"); print((1 - m.div(m["CLIM24"], axis=0)).drop(columns=["CLIM24"]).round(3).to_string())
    if var == "t15m":
        print("== t15m mean error (fcst - obs)"); print(d.groupby("g")[[c for c in d.columns if c.startswith("bias")]].mean().reindex(G).round(2).to_string())
        yy = d.groupby("yr")[sc].mean()
        for a, b in (("M1_29", "M1_24"), ("REG_29", "REG_24"), ("REG_24_trend", "REG_24"), ("M1_24", "DQM_24(trend)"), ("REG_29", "DQM_24(trend)")):
            print(f"years (of 6) where {a} better than {b}: {(yy[a] < yy[b]).sum()}  | overall dCRPSS {(yy[b].mean() - yy[a].mean()) / yy['CLIM24'].mean():+.3f}")
        print(yy.div(yy["CLIM24"], axis=0).rsub(1).round(3).drop(columns=["CLIM24"]).to_string())
    else:
        yy = d.groupby("yr")[sc].mean()
        print(f"years (of 6) EQM_29 better than EQM_24: {(yy['EQM_29'] < yy['EQM_24']).sum()} | dCRPSS {(yy['EQM_24'].mean() - yy['EQM_29'].mean()) / yy['CLIM24'].mean():+.3f}")
