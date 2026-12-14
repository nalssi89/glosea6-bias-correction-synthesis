"""대시보드(dashboard/index.html)를 결과 표와 격자 자료에서 만든다.

사용 (프로젝트 루트에서):  python final_synthesis/src/07_dashboard.py
입력: results/*.csv (raw_*.csv는 03b_raw.py, acc*.csv는 03c_acc.py, verif*.csv는 03d_verif.py), work/cells/*.npz, output/<init>/*.nc, dashboard/template.html, 해안선(gemini/data/geo, Natural Earth)
      최근 발행분의 원시 지도: gemini/data/interim/cubes/g1_<var>_<scale>_fcst.npy (Gemini P0 산출, 보간만 한 원시 멤버)
출력: dashboard/index.html (자료와 그림을 모두 담은 한 파일), dashboard/specs/*.json, dashboard/charts/*.svg (ztd-charts)
"""
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth import CELLS, CORE, FS, GROUPS, LEADS, PNAME, PRODUCTS, ROOT, TOP, selection  # noqa: E402

R, DASH = FS / "results", FS / "dashboard"
(DASH / "specs").mkdir(parents=True, exist_ok=True); (DASH / "charts").mkdir(exist_ok=True)
SEL = selection()                                               # config/final_method.yaml (03_analyze.py의 최종 묶음과 같다)
BASE = {p: v["base"] for p, v in SEL.items()}
MIXED = {p for p, v in SEL.items() if v["mix"]}; MIXNAME = "M1+기후값 혼합"
TRAIN = {p: f"{v['years']}년" for p, v in SEL.items()}
rd = lambda x, n=4: None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def records(df, cols, n=4):
    conv = lambda x: bool(x) if isinstance(x, (bool, np.bool_)) else rd(x, n) if isinstance(x, (float, np.floating)) else int(x) if isinstance(x, np.integer) else x
    return [{c: conv(r[c]) for c in cols} for _, r in df.iterrows()]


D = {"pname": {f"{v}_{s}": PNAME[(v, s)] for v, s in PRODUCTS}, "leads": LEADS, "top": TOP, "core": CORE, "train": TRAIN,
     "mixed": sorted(MIXED), "mixname": MIXNAME, "products": [f"{v}_{s}" for v, s in PRODUCTS]}
S = pd.read_csv(R / "lead_skill.csv")
D["skill"] = records(S, ["product", "forecast", "leads", "crps", "crpss_r0", "crpss_r0_lo", "crpss_r0_hi", "crpss_r1", "crpss_r1_lo", "crpss_r1_hi", "rpss_r0", "rpss_r0_lo", "rpss_r0_hi"], 6)
dec = pd.read_csv(R / "decisions.csv")
D["decisions"] = records(dec, ["decision", "product", "leads", "n_inits", "rel_pct", "lo", "hi", "p", "p_holm", "lo_rep", "hi_rep", "rule_outcome", "adopted"])
D["diag"] = records(pd.read_csv(R / "diagnostics.csv"), ["product", "forecast", "leads", "slope_bn", "slope_an", "cov80", "spread_err", "bias"])
D["regimes"] = records(pd.read_csv(R / "regimes.csv"), ["product", "forecast", "leads", "regime", "n_inits", "crpss_r0", "crpss_r0_lo", "crpss_r0_hi", "crpss_r1", "crpss_r1_lo", "crpss_r1_hi"])
D["sens"] = records(pd.read_csv(R / "sensitivity.csv"), ["product", "forecast", "leads", "reference", "setting", "crpss", "lo", "hi"])
D["cand"] = records(pd.read_csv(R / "candidates.csv"), ["product", "model", "method", "type", "leads", "rel_pct", "lo", "hi", "p"], 3)
# 원시 예측(RAW) 대 최종 보정 (03b_raw.py)
RV = pd.read_csv(R / "raw_vs_final.csv")
D["raw"] = records(RV, [c for c in RV.columns], 5)
D["rawreg"] = records(pd.read_csv(R / "raw_regions.csv").fillna(""), ["product", "leads", "region", "raw_crpss_r0", "final_crpss_r0", "final_note"])
D["rawregime"] = records(pd.read_csv(R / "raw_regimes.csv"), ["product", "regime", "n", "raw", "raw_lo", "raw_hi", "final", "final_lo", "final_hi"])
D["rawbias"] = records(pd.read_csv(R / "raw_bias_month.csv"), ["product", "lead", "month", "raw_bias", "final_bias", "n"], 3)
# ACC와 10–90% 적중률 (03c_acc.py)
AC = pd.read_csv(R / "acc.csv"); D["acc"] = records(AC, list(AC.columns), 4)
# 확장 기법 실험 (11_ext_analyze.py)
XS = pd.read_csv(R / "ext/summary.csv"); XL = pd.read_csv(R / "ext/levels.csv"); XD = pd.read_csv(R / "ext/decisions.csv")
XS = XS[XS.stat.isin(["tail", "rel_crps", "gap"])]
D["ext"] = records(XS, list(XS.columns), 4)
D["extlev"] = records(XL[XL.group.isin(["W03", "M01", "W03-W06", "M01-M03"])][["product", "group", "method", "crps", "hit", "width"]], ["product", "group", "method", "crps", "hit", "width"], 4)
D["extdec"] = records(XD[["product", "method", "name", "adopt", "reason"]], ["product", "method", "name", "adopt", "reason"], 4)
AM = pd.read_csv(R / "acc_map.csv")
D["accmap"] = {p_: {f: AM[(AM["product"] == p_) & (AM["lead"] == TOP[p_.split("_")[1]]) & (AM["forecast"] == f)].sort_values("cell")["acc"].round(3).tolist()
                    for f in ("raw", "final")} for p_ in D["products"]}
# RMSE·평균 오차·MSSS·ROC-AUC (03d_verif.py)
VF = pd.read_csv(R / "verif.csv"); D["verif"] = records(VF, list(VF.columns), 4)
VM = pd.read_csv(R / "verif_map.csv")
D["rocmap"] = {p_: {f: {k: [rd(x, 3) for x in VM[(VM["product"] == p_) & (VM["forecast"] == f) & (VM["cat"] == k)].sort_values("cell")["auc"]]
                        for k in ("bn", "an")} for f in ("raw", "final")} for p_ in D["products"]}
D["diag"] += records(pd.read_csv(R / "raw_diagnostics.csv"), ["product", "forecast", "leads", "slope_bn", "slope_an", "cov80", "spread_err", "bias"])
A = pd.read_csv(R / "agreement.csv")
D["agree"] = [{"product": p_, **{k: float(A[(A["product"] == p_) & A["check"].str.contains(key)]["max_abs_diff"].max())
                                 for k, key in (("m1", "대 claude_m1"), ("y30", "30년 학습"), ("stored", "저장 CRPS"), ("fair", "저장 공정"), ("clim", "저장 평년"))}} for p_ in D["products"]]

# ------------------------------------------------------------------ 격자: 신뢰도 곡선, PIT, 격자별 RPSS
MW = pd.read_csv(R / "mix_weights.csv")
D["rel"], D["pit"], D["rpssmap"] = {}, {}, {}


def curve(p, o, w):
    k = np.minimum((p * 10).astype(int), 9).ravel(); ww = np.broadcast_to(w, p.shape).ravel()
    n = np.bincount(k, ww, 10); sp = np.bincount(k, ww * p.ravel(), 10); so = np.bincount(k, ww * o.ravel(), 10)
    return [[rd(sp[i] / n[i], 3), rd(so[i] / n[i], 3), rd(n[i] / n.sum(), 4)] for i in range(10) if n[i] > 0]


for v, s in PRODUCTS:
    p_ = f"{v}_{s}"; c = np.load(CELLS / f"{BASE[p_]}_{p_}.npz"); r = np.load(CELLS / f"ref_{p_}.npz")
    assert (c["init"] == r["init"]).all()
    t = "1" if v == "t15m" else "0"; w = r["w"]; cat = r["cat"]
    W = MW[MW["product"] == p_].pivot(index="init", columns="lead", values="w").reindex(index=c["init"], columns=LEADS[s]).values[:, :, None]
    fc = {"M1": (c["p_bn"], c["p_an"], c["pit"]),
          MIXNAME: ((1 - W) * c["p_bn"] + W * r[f"pc{t}_bn"], (1 - W) * c["p_an"] + W * r[f"pc{t}_an"], (1 - W) * c["pit"] + W * r[f"pit_c{t}"])}
    rc = np.load(CELLS / f"raw_{p_}.npz"); assert (rc["init"] == r["init"]).all(); fc["RAW"] = (rc["p_bn"], rc["p_an"], rc["pit"])
    D["rel"][p_], D["pit"][p_] = {}, {}
    for g in (TOP[s], CORE[s]):
        js = [LEADS[s].index(l) for l in GROUPS[s][g]]
        D["rel"][p_][g] = {k: {"bn": curve(a[:, js], cat[:, js] == 0, w), "an": curve(b[:, js], cat[:, js] == 2, w)} for k, (a, b, u) in fc.items()}
        D["pit"][p_][g] = {}
        for k, (a, b, u) in fc.items():
            h = np.array([np.average(((u[:, js] >= i / 10) & ((u[:, js] < (i + 1) / 10) | (i == 9))).mean((0, 1)), weights=w) for i in range(10)])
            D["pit"][p_][g][k] = [rd(x, 4) for x in h]
    j = LEADS[s].index(TOP[s]); a, b, _ = fc[MIXNAME if p_ in MIXED else "M1"]
    rps = lambda f1, f3: ((f1[:, j] - (cat[:, j] <= 0)) ** 2 + ((1 - f3[:, j]) - (cat[:, j] <= 1)) ** 2).mean(0)
    D["rpssmap"][p_] = [rd(x, 3) for x in 1 - rps(a, b) / rps(r["pc0_bn"], r["pc0_an"])]
    a, b, _ = fc["RAW"]; D.setdefault("rpssraw", {})[p_] = [rd(x, 3) for x in 1 - rps(a, b) / rps(r["pc0_bn"], r["pc0_an"])]

# ------------------------------------------------------------------ 목표 월별 숙련도 (최우선 리드, 최종 예측)
F = pd.read_csv(R / "final_cases.csv.gz"); season = []
for v, s in PRODUCTS:
    p_ = f"{v}_{s}"; f = F[(F["product"] == p_) & (F["lead"] == TOP[s])].copy()
    f["fc"] = f["crps_mix"] if p_ in MIXED else f["crps_m1"]; f["ref"] = f["crps_r1"] if v == "t15m" else f["crps_r0"]
    g = f.groupby("target_start")[["fc", "ref"]].mean().reset_index(); g["mon"] = (g["target_start"] // 100) % 100
    for m, x in g.groupby("mon"):
        season.append({"product": p_, "panel": f"{PNAME[(v, s)]} {TOP[s]}", "mon": int(m), "month": f"{int(m)}월", "crpss": rd(1 - x["fc"].mean() / x["ref"].mean(), 3), "n": int(len(x))})
D["season"] = season

# ------------------------------------------------------------------ 최근 발행분의 격자 예측
init = sorted(d for d in os.listdir(FS / "output") if d.isdigit() and len(d) == 8)[-1]; D["init"] = init; D["fc"] = {}
for v, s in PRODUCTS:
    p_ = f"{v}_{s}"; d = xr.open_dataset(FS / "output" / init / f"final_{p_}_{init}.nc")
    m = d["land_mask"].values.astype(bool)
    if "grid" not in D:
        la, lo = d["latitude"].values, d["longitude"].values; ii, jj = np.nonzero(m)
        D["grid"] = {"lat": [float(x) for x in la[ii]], "lon": [float(x) for x in lo[jj]], "d": 0.25, "box": [float(lo.min()) - 0.125, float(lo.max()) + 0.125, float(la.min()) - 0.125, float(la.max()) + 0.125]}
    an = d["departure"].values[:, m]                                                       # 앙상블 평균 - 평년 (℃, mm)
    if v == "prcp": an = 100 * an / np.maximum(d["clim_mean"].values[:, m], 1e-6)          # 평년 대비 증감 % (평년 = 0). 파일의 anomaly는 평년비(평년 = 100)다
    D["fc"][p_] = {"valid": [f"{a}–{b}" for a, b in zip(d["valid_start"].values.astype(str), d["valid_end"].values.astype(str))],
                   "w": [rd(x, 2) for x in d["mix_weight"].values],
                   "anom": [[rd(x, 2 if v == "t15m" else 0) for x in row] for row in an],
                   **{k: [[rd(x, 2) for x in row] for row in d[f"prob_{k}"].values[:, m]] for k in ("bn", "nn", "an")}}
    meta = pd.read_parquet(ROOT / f"gemini/data/interim/cubes/meta_{v}_{s}_fcst.parquet"); ix = np.flatnonzero(meta["init"].astype(str).values == str(init))
    X = np.load(ROOT / f"gemini/data/interim/cubes/g1_{v}_{s}_fcst.npy", mmap_mode="r")[ix].astype(np.float64)       # [member, lead, 403], 보정 전
    cm, q1, q2 = (d[k].values[:, m] for k in ("clim_mean", "clim_p33", "clim_p66"))
    ra = X.mean(0) - cm
    if v == "prcp": ra = 100 * ra / np.maximum(cm, 1e-6)
    wt = np.cos(np.deg2rad(np.array(D["grid"]["lat"]))); amn = lambda z: float((z * wt).sum() / wt.sum())
    D["fc"][p_]["raw"] = {"n": int(len(ix)), "anom": [[rd(x, 2 if v == "t15m" else 0) for x in row] for row in ra],
                          "bn": [[rd(x, 2) for x in row] for row in (X < q1).mean(0)], "an": [[rd(x, 2) for x in row] for row in (X > q2).mean(0)],
                          "nn": [[rd(x, 2) for x in row] for row in 1 - (X < q1).mean(0) - (X > q2).mean(0)],
                          "dep": [rd(amn(X[:, l].mean(0) - cm[l]), 3) for l in range(X.shape[1])], "mean": [rd(amn(X[:, l].mean(0)), 3) for l in range(X.shape[1])]}
# 영역 요약 (전체·남한·북한). prob_*는 멤버별 영역평균으로 센 영역 확률, grid_prob_*는 격자 확률의 면적 가중 평균이다.
D["summary"] = records(pd.read_csv(FS / "output" / init / "area_summary.csv", dtype={"valid_start": str, "valid_end": str}),
                       ["product", "lead", "region", "valid_start", "valid_end", "n_members", "ens_mean", "clim_mean", "departure", "pct_of_normal",
                        "prob_bn", "prob_nn", "prob_an", "prob_bn_members", "prob_nn_members", "prob_an_members", "grid_prob_bn", "grid_prob_nn", "grid_prob_an",
                        "mix_weight", "spread_ratio", "spread_warning"], 3)

# ------------------------------------------------------------------ 해안선·경계 (Natural Earth 1:10m, 영역 안만)
x0, x1, y0, y1 = D["grid"]["box"]


def clip(coords, tol=0.03):
    out, cur = [], []
    for x, y in coords:
        if x0 - 0.5 <= x <= x1 + 0.5 and y0 - 0.5 <= y <= y1 + 0.5:
            if not cur or abs(x - cur[-1][0]) + abs(y - cur[-1][1]) >= tol: cur.append([round(x, 2), round(y, 2)])
        else:
            if len(cur) > 1: out.append(cur)
            cur = []
    if len(cur) > 1: out.append(cur)
    return out


def lines(path, minlen=4):
    out = []
    for f in json.load(open(ROOT / "gemini/data/geo" / path))["features"]:
        g = f["geometry"]
        for part in ([g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]):
            out += [c for c in clip(part) if len(c) >= minlen]
    return out


D["coast"] = lines("ne_10m_coastline_eastasia.geojson"); D["border"] = lines("ne_10m_borders_eastasia.geojson", 2)

# ------------------------------------------------------------------ ztd-charts (선, 막대처럼 지원되는 형식)
w = MW[(MW["product"] == "prcp_week") & MW["lead"].isin(["W01", "W03", "W04", "W06", "W08"])]
wl = MW[(MW["product"] == "prcp_week") & (MW["init"] == MW["init"].max())].set_index("lead")["w"]
specs = {"mix_weights": {
    "type": "line", "data": [{"date": f"{str(i)[:4]}-{str(i)[4:6]}-{str(i)[6:]}", "lead": l, "w": float(x)} for i, l, x in zip(w["init"], w["lead"], w["w"])],
    "encoding": {"x": "date", "y": "w", "series": "lead"},
    "options": {"curve": "step", "locale": "ko-KR", "highlight": "W03", "endLabels": True, "yDomain": [0, 1], "dots": False,
                "format": {"minimumFractionDigits": 2, "maximumFractionDigits": 2}}}}
for v, s in PRODUCTS:
    p_ = f"{v}_{s}"
    specs[f"season_{p_}"] = {"type": "bar", "data": [x for x in season if x["product"] == p_], "encoding": {"x": "month", "y": "crpss"},
                             "options": {"locale": "ko-KR", "highlight": "none", "showLabels": False, "format": {"minimumFractionDigits": 2, "maximumFractionDigits": 2}}}
ZTD = {}
for name, spec in specs.items():
    f = DASH / "specs" / f"{name}.json"; f.write_text(json.dumps(spec, ensure_ascii=False))
    o = DASH / "charts" / f"{name}.svg"; wd, ht = ("860", "280") if name == "mix_weights" else ("300", "200")
    r_ = subprocess.run(["npx", "--yes", "ztd-charts-cli", "render", str(f), "--out", str(o), "--theme", "light", "--no-frame", "--width", wd, "--height", ht, "--locale", "ko"],
                        capture_output=True, text=True)
    assert r_.returncode == 0, (name, r_.stderr[-400:], r_.stdout[-400:])
    svg = o.read_text()
    svg = re.sub(r'^<svg ([^>]*?)width="(\d+)" height="(\d+)"', r'<svg \1width="100%" role="img"', svg, count=1)      # viewBox는 그대로 둔다
    ZTD[name] = svg.replace('<rect width="%s"' % wd, '<rect fill-opacity="0" width="%s"' % wd, 1)
D["weights_latest"] = {l: float(wl[l]) for l in LEADS["week"]}

html = (DASH / "template.html").read_text()
for name, svg in ZTD.items():
    key = f"<!--ZTD:{name}-->"; assert html.count(key) == 1, name
    html = html.replace(key, svg)
key = "/*DATA*/null"; assert html.count(key) == 1
html = html.replace(key, json.dumps(D, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
(DASH / "index.html").write_text(html)
print("dashboard/index.html", f"{len(html) / 1e6:.2f} MB", "coast", len(D["coast"]), sum(len(c) for c in D["coast"]), "border", len(D["border"]))
