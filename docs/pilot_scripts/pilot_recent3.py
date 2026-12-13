# Year-covariate regression (obs ~ ens-mean + year), coefficients pooled by lead; train 1993-2016, test 2017-2022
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
        cases.append((init, lead, xb.droplevel([0, 1]).reindex(Y).values.mean(1), r.loc[(init, lead)].reindex(Y).values))
C = len(cases); leads = np.array([c[1] for c in cases]); t = Y[TR].astype(float); tz = (t - t.mean()) / t.std(ddof=1)
B = np.zeros((C, 2)); B1 = np.zeros(C); BT = np.zeros(C)
st = []
for c, (init, lead, em, o) in enumerate(cases):
    e, ob = em[TR], o[TR]; ez, oz = (e - e.mean()) / e.std(ddof=1), (ob - ob.mean()) / ob.std(ddof=1)
    A = np.c_[ez, tz]; B[c] = np.linalg.lstsq(A, oz, rcond=None)[0]; B1[c] = (ez * oz).sum() / (ez ** 2).sum(); BT[c] = (tz * oz).sum() / (tz ** 2).sum()
out = []
for c, (init, lead, em, o) in enumerate(cases):
    m = leads == lead; b, cy = np.clip(B[m, 0].mean(), 0, None), B[m, 1].mean(); b1 = np.clip(B1[m].mean(), 0, 0.99); bt = BT[m].mean()
    e, ob = em[TR], o[TR]; mo, so, me, se = ob.mean(), ob.std(ddof=1), e.mean(), e.std(ddof=1); ez, oz = (e - me) / se, (ob - mo) / so
    s_j = math.sqrt(((oz - b * ez - cy * tz) ** 2).sum() / 21); s_1 = math.sqrt(((oz - b1 * ez) ** 2).sum() / 22); s_t = math.sqrt(((oz - bt * tz) ** 2).sum() / 22)
    for i in TE:
        y = o[i]; ze = (em[i] - me) / se; zt = (Y[i] - t.mean()) / t.std(ddof=1); infl = math.sqrt(1 + 1 / 24)
        rec = dict(g=grp(lead), yr=Y[i], b=b, c=cy)
        rec["CLIM24"] = gcrps(mo, so * infl, y)
        rec["TREND_pool"] = gcrps(mo + so * bt * zt, so * s_t * infl, y)
        rec["REG_pool"] = gcrps(mo + so * b1 * ze, so * s_1 * infl, y)
        rec["REG_year_pool"] = gcrps(mo + so * (b * ze + cy * zt), so * s_j * infl, y)
        rec["bias_REG_year"] = mo + so * (b * ze + cy * zt) - y; rec["bias_REG"] = mo + so * b1 * ze - y; rec["bias_TREND"] = mo + so * bt * zt - y
        out.append(rec)
R = pd.DataFrame(out); G = ["W01-02", "W03-06", "W07-08", "M01-03"]; pd.set_option("display.width", 250)
sc = ["CLIM24", "TREND_pool", "REG_pool", "REG_year_pool"]; m = R.groupby("g")[sc].mean().reindex(G)
print((1 - m.div(m["CLIM24"], axis=0)).drop(columns=["CLIM24"]).round(3).to_string())
print(R.groupby("g")[["b", "c", "bias_TREND", "bias_REG", "bias_REG_year"]].mean().reindex(G).round(2).to_string())
yy = R.groupby("yr")[sc].mean(); print((1 - yy.div(yy["CLIM24"], axis=0)).drop(columns=["CLIM24"]).round(3).to_string())
for a, bb in (("REG_year_pool", "REG_pool"), ("REG_year_pool", "TREND_pool")):
    print(f"years (of 6) {a} better than {bb}: {(yy[a] < yy[bb]).sum()} | dCRPSS {(yy[bb].mean() - yy[a].mean()) / yy['CLIM24'].mean():+.3f}")
