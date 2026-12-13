# Track-R style diagnosis of Pre_Task's existing corrected FCST output against ASOS (package's own daily obs)
import pickle, sys
import pandas as pd, numpy as np
D = pickle.load(open(sys.argv[1] + "/pretask.pkl", "rb"))
daily = D["data/asos/asos_kma_daily.csv.gz"].copy()
daily["d"] = pd.to_datetime(daily.DATE); daily = daily.set_index("d")
T = daily.T15M.astype(float).where(daily.QC_T15M == "OK"); Pp = daily.PRCP.astype(float).where(daily.QC_PRCP == "OK")
print("daily obs:", daily.index.min().date(), "~", daily.index.max().date(), "QC T", daily.QC_T15M.value_counts().to_dict(), "QC P", daily.QC_PRCP.value_counts().to_dict())
def fair(ens, y):
    ens = np.asarray(ens); M = len(ens)
    return np.abs(ens - y).mean() - np.abs(ens[:, None] - ens[None, :]).sum() / (2 * M * (M - 1))
cm = D["reference_output/glosea6_asos_corrected_members.csv.gz"]; cm = cm[cm.DATASET == "FCST"].copy(); cm["v"] = cm.VALUE.astype(float)
ref = D["data/asos/asos_kma_period_reference.csv.gz"].copy(); ref["v"] = ref.VALUE.astype(float); ref["ry"] = ref.REFERENCE_YEAR.astype(int)
rows = []
for prod in ("1mon", "3mon"):
    for var in ("t15m", "prcp"):
        raw = D[f"data/model/fcst_raw/{prod}_{var}.csv.gz"]
        per = raw.drop_duplicates(["INIT_DATE", "LEAD"])[["INIT_DATE", "LEAD", "VALID_START", "VALID_END"]]
        rawv = raw.assign(v=raw.VALUE.astype(float)).dropna(subset=["v"]).groupby(["INIT_DATE", "LEAD"]).v.apply(np.array)
        c = cm[(cm.PRODUCT == prod) & (cm.VARIABLE == var)].groupby(["INIT_DATE", "LEAD"]).v.apply(np.array)
        r = ref[(ref.PRODUCT == prod) & (ref.VARIABLE == var) & (ref.ry >= 1991) & (ref.ry <= 2020) & (ref.AREA_VALID == "1")].groupby(["INIT_DATE", "LEAD"]).v.apply(np.array)
        for _, p in per.iterrows():
            if prod == "3mon" and p.LEAD > "M03": continue
            s, e = pd.Timestamp(p.VALID_START), pd.Timestamp(p.VALID_END)
            if e > daily.index.max(): continue
            seg = (T if var == "t15m" else Pp).loc[s:e]
            if seg.isna().any() or len(seg) != (e - s).days + 1: continue
            y = seg.mean() if var == "t15m" else seg.sum()
            k = (p.INIT_DATE, p.LEAD)
            if k not in c.index or k not in r.index: continue
            ens, cl, rw = c[k], r[k], rawv[k]
            M = len(ens); rank = (ens < y).sum()
            rows.append(dict(prod=prod, var=var, lead=p.LEAD, init=p.INIT_DATE, crps=fair(ens, y), crps_clim=fair(cl, y), err=ens.mean() - y, var_ens=ens.var(ddof=1), u=(rank + 0.5) / (M + 1), out=(rank == 0) or (rank == M), M=M, clim_sd=cl.std(ddof=1), sd=ens.std(ddof=1), err_clim=cl.mean() - y))
R = pd.DataFrame(rows)
grp = lambda l: "W01-02" if l in ("W01", "W02") else "W03-06" if l in ("W03", "W04", "W05", "W06") else "W07-08" if l in ("W07", "W08") else "M01-03"
R["g"] = R.lead.map(grp)
R.to_pickle(sys.argv[1] + "/pilot_fcst.pkl")
g = R.groupby(["var", "g"]).apply(lambda d: pd.Series(dict(n=len(d), CRPSS=1 - d.crps.mean() / d.crps_clim.mean(), bias=d.err.mean(), RMSE=np.sqrt((d.err ** 2).mean()), RMSE_clim=np.sqrt((d.err_clim ** 2).mean()), spread=np.sqrt(d.var_ens.mean()), spread_over_RMSE=np.sqrt(d.var_ens.mean()) / np.sqrt((d.err ** 2).mean()), ens_sd_over_clim_sd=(d.sd / d.clim_sd).mean(), mid50=((d.u > 0.25) & (d.u < 0.75)).mean(), outside=d.out.mean(), outside_exp=(2 / (d.M + 1)).mean())))
pd.set_option("display.width", 250); print(g.round(3).to_string())
