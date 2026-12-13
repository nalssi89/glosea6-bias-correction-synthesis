# Level from recent years, shape/correlation from all years (leave-one-out over 30 years; test years 2017-2022)
import pickle, sys, math, warnings
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from scipy.stats import norm
D = pickle.load(open(sys.argv[1] + "/pretask.pkl", "rb"))
ref = D["data/asos/asos_kma_period_reference.csv.gz"].copy(); ref["v"] = ref.VALUE.astype(float); ref["ry"] = ref.REFERENCE_YEAR.astype(int)
Y = np.arange(1993, 2023); TR = Y <= 2016; TE = np.where(~TR)[0]
def gcrps(mu, sg, y):
    z = (y - mu) / sg; return sg * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))
grp = lambda l: "W01-02" if l in ("W01", "W02") else "W03-06" if l in ("W03", "W04", "W05", "W06") else "W07-08" if l in ("W07", "W08") else "M01-03"
cases = []
for prod in ("1mon", "3mon"):
    h = D[f"data/model/hcst_mapping/{prod}_t15m.csv.gz"]; h = h[h.INIT_DATE >= "20260511"].copy(); h["v"] = h.VALUE.astype(float); h["sy"] = h.SOURCE_YEAR.astype(int)
    if prod == "3mon": h = h[h.LEAD <= "M03"]
    X = h.pivot_table(index=["INIT_DATE", "LEAD", "sy"], columns="MEMBER_NUMBER", values="v")
    r = ref[(ref.PRODUCT == prod) & (ref.VARIABLE == "t15m") & (ref.AREA_VALID == "1")].set_index(["INIT_DATE", "LEAD", "ry"]).v
    for (init, lead), xb in X.groupby(level=[0, 1]):
        x = xb.droplevel([0, 1]).reindex(Y).values; o = r.loc[(init, lead)].reindex(Y).values
        cases.append((init, lead, x.mean(1), o))
C = len(cases); leads = np.array([c[1] for c in cases]); EM = np.stack([c[2] for c in cases]); O = np.stack([c[3] for c in cases])
def rho_pool(m):
    e, o = EM[:, m], O[:, m]; ec, oc = e - e.mean(1, keepdims=True), o - o.mean(1, keepdims=True)
    r = (ec * oc).sum(1) / np.sqrt((ec ** 2).sum(1) * (oc ** 2).sum(1)); return {l: float(np.clip(r[leads == l].mean(), 0, 0.99)) for l in set(leads)}
def rho_pool_diff(m):  # correlation of (model, obs) after removing level difference between early/late halves is skipped; plain pooled
    return rho_pool(m)
out = []
for i in TE:
    m29 = np.ones(30, bool); m29[i] = False; R29 = rho_pool(m29); R24 = rho_pool(TR)
    for c in range(C):
        init, lead, em, o = cases[c]; y, ee = o[i], em[i]; rec = dict(g=grp(lead), yr=Y[i])
        o24, e24 = o[TR], em[TR]; rec["CLIM24"] = gcrps(o24.mean(), o24.std(ddof=1) * math.sqrt(1 + 1 / 24), y)
        rho = R24[lead]; rec["REG_24"] = gcrps(o24.mean() + rho * o24.std(ddof=1) * (ee - e24.mean()) / e24.std(ddof=1), o24.std(ddof=1) * math.sqrt((1 - rho ** 2) * (1 + 1 / 24)), y)
        o29, e29 = o[m29], em[m29]; so, se = o29.std(ddof=1), e29.std(ddof=1); rho = R29[lead]
        rec["REG_29"] = gcrps(o29.mean() + rho * so * (ee - e29.mean()) / se, so * math.sqrt((1 - rho ** 2) * (1 + 1 / 29)), y)
        idx = np.where(m29)[0]
        for k in (15, 10):
            rc = idx[-k:]; mo, me = o[rc].mean(), em[rc].mean()
            # spread: residual sd about level from all 29 years is inflated by trend; use sd within recent window pooled with detrended? keep simple: sd of 29-year obs
            rec[f"CLIM_rec{k}"] = gcrps(mo, so * math.sqrt(1 + 1 / k), y)
            rec[f"M1err_rec{k}"] = gcrps(ee - me + mo, math.sqrt(((em[rc] - me + mo - o[rc]) ** 2).sum() / (k - 1) * (1 + 1 / k)), y)
            rec[f"REG_rec{k}"] = gcrps(mo + rho * so * (ee - me) / se, so * math.sqrt((1 - rho ** 2) + 1 / k), y)
            rec[f"bias_REG_rec{k}"] = mo + rho * so * (ee - me) / se - y
        rec["bias_REG_29"] = o29.mean() + rho * so * (ee - e29.mean()) / se - y
        out.append(rec)
R = pd.DataFrame(out); pd.set_option("display.width", 250); G = ["W01-02", "W03-06", "W07-08", "M01-03"]
sc = [c for c in R.columns if c not in ("g", "yr") and not c.startswith("bias")]
m = R.groupby("g")[sc].mean().reindex(G); print("CRPSS vs CLIM24 (test 2017-2022)"); print((1 - m.div(m["CLIM24"], axis=0)).drop(columns=["CLIM24"]).round(3).to_string())
print(R.groupby("g")[[c for c in R.columns if c.startswith("bias")]].mean().reindex(G).round(2).to_string())
yy = R.groupby("yr")[sc].mean()
for a, b in (("REG_rec15", "REG_29"), ("REG_rec15", "CLIM_rec15"), ("REG_rec10", "REG_29"), ("REG_rec15", "REG_24")):
    print(f"years (of 6) {a} better than {b}: {(yy[a] < yy[b]).sum()} | dCRPSS {(yy[b].mean() - yy[a].mean()) / yy['CLIM24'].mean():+.3f}")
