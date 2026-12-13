"""Track R (Pre_Task reproduction, §3.2) and the Pre_Task cross-checks of P0 (§8.2 items 2 and 3).

1. RAW difference table: our cubes at the 62 KMA stations (nearest / bilinear native grid points, station
   mean) minus the Pre_Task RAW members, matched by issue, lead, source year and member number.
2. Observation check: KMA regional daily mean from the SSOT stations minus the Pre_Task daily file.
3. Track R scores: Pre_Task's own RAW and corrected FCST members against Pre_Task's own ASOS periods,
   reference = Pre_Task's 1991–2020 ASOS period values of the same case. Common issues and leads
   (W01–W08, M01–M03); 2022 issues (leakage: their observations were in the fit) reported apart from
   2023–2026 (out of sample). RPS with the original boundaries (Pre_Task P33/P66 of the corrected hindcast,
   Pre_Task probabilities) and with unified boundaries (ASOS 1991–2020 terciles, member counts).
4. Reproduction of the Pre_Task temperature correction (Gaussian DQM, 1993–2022 ASOS trend) and
   precipitation QM from hcst_mapping + ASOS references; the variant closest to reference_output is reported.

Outputs: reports/track_r.md, results/track_r/*.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ocp import dates as D
from ocp import paths
from ocp.clim import climatology as CL
from ocp.grid.interp import Bilinear
from ocp.io import cube as CB
from ocp.io.stations import INLAND, Stations
from ocp.verify import scores as S
from ocp.verify import tables as T
from ocp.verify.aggregate import Aggregator

PT = paths.CLAUDE / "data" / "pretask" / "GLOSEA6_KMA_20220301-20260831_v1"
PROD = {"week": "1mon", "mon": "3mon"}
LEADS = {"week": [f"W{i:02d}" for i in range(1, 9)], "mon": ["M01", "M02", "M03"]}
OUT = paths.RESULTS / "track_r"
VAR_KO = {"t15m": "기온", "prcp": "강수"}


def read(rel, **kw):
    return pd.read_csv(PT / rel, dtype={"INIT_DATE": str, "VALID_START": str, "VALID_END": str, "SOURCE_DATE": str,
                                       "TARGET_START": str, "TARGET_END": str, "DATE": str}, **kw)


# ---------------------------------------------------------------------------------------------
def raw_difference():
    coords = pd.read_csv(paths.ROOT / "Pre_Task" / "asos_kma62_station_coordinates.csv", encoding="utf-8-sig")
    rows = []
    inits = CB.list_inits(paths.MODEL_CUBES)
    member_issue = 0
    for var in paths.VARS:
        for scale in paths.SCALES:
            fr = read(f"data/model/fcst_raw/{PROD[scale]}_{var}.csv.gz")
            hm = read(f"data/model/hcst_mapping/{PROD[scale]}_{var}.csv.gz")
            fr = fr[fr.LEAD.isin(LEADS[scale])].set_index(["INIT_DATE", "LEAD", "MEMBER_NUMBER"]).VALUE
            hm = hm[hm.LEAD.isin(LEADS[scale])].set_index(["INIT_DATE", "LEAD", "SOURCE_YEAR", "MEMBER_NUMBER"]).VALUE
            maps = None
            acc = {k: [] for k in ("near_f", "bil_f", "near_h", "bil_h")}
            for init in inits:
                c = CB.load(paths.MODEL_CUBES, var, scale, init)
                if maps is None:
                    near = np.zeros((len(coords), c.lat.size * c.lon.size))
                    for k, (a, b) in enumerate(zip(coords.latitude_deg_north, coords.longitude_deg_east)):
                        near[k, int(np.argmin(np.abs(c.lat - a))) * c.lon.size + int(np.argmin(np.abs(c.lon - b)))] = 1
                    bil = Bilinear(c.lat, c.lon, coords.latitude_deg_north.values, coords.longitude_deg_east.values).W
                    maps = {"near": near.mean(0), "bil": bil.mean(0)}
                ln = c.lead_names
                for name, w in maps.items():
                    f = c.fcst.reshape(c.fcst.shape[:2] + (-1,)) @ w            # (M, L)
                    h = c.hcst.reshape(c.hcst.shape[:3] + (-1,)) @ w            # (Y, Mh, L)
                    idx = pd.MultiIndex.from_tuples([(init, ln[l], int(m)) for m in c.fcst_members for l in range(len(ln))])
                    ours = np.array([f[mi, l] for mi in range(len(c.fcst_members)) for l in range(len(ln))])
                    pt = fr.reindex(idx).to_numpy()
                    if name == "near" and np.isnan(pt).any():
                        member_issue += int(np.isnan(pt).sum())
                    acc[f"{name}_f"].append(ours - pt)
                    hidx = [(init, ln[l], int(c.hcst_years[y]), int(c.hcst_members[y, m]))
                            for y in range(len(c.hcst_years)) for m in range(c.hcst.shape[1]) for l in range(len(ln))]
                    hours = np.array([h[y, m, l] for y in range(len(c.hcst_years)) for m in range(c.hcst.shape[1])
                                      for l in range(len(ln))])
                    hpt = hm.reindex(pd.MultiIndex.from_tuples(hidx)).to_numpy()
                    acc[f"{name}_h"].append(hours - hpt)
            for k, v in acc.items():
                d = np.concatenate(v)
                ok = np.isfinite(d)
                rows.append({"var": var, "scale": scale, "dataset": "FCST" if k.endswith("f") else "HCST",
                             "interp": "최근접" if k.startswith("near") else "쌍선형", "n_matched": int(ok.sum()),
                             "n_unmatched": int((~ok).sum()), "mean_diff": float(d[ok].mean()),
                             "mad": float(np.abs(d[ok]).mean())})
    return pd.DataFrame(rows), member_issue


def obs_difference(st: Stations):
    km = st.kma_mean()
    pt = read("data/asos/asos_kma_daily.csv.gz")
    days = D.days(pt.DATE.values)
    i = days - km.first_day
    ok = (i >= 0) & (i < km.daily["t15m"].shape[0])
    out = {}
    for var, col in (("t15m", "T15M"), ("prcp", "PRCP")):
        ours = km.daily[var][i[ok], 0]
        theirs = pt[col].to_numpy()[ok]
        d = ours - theirs
        bad = np.abs(d) > 0.001
        yrs = pd.Series(pt.DATE.values[ok][bad]).str[:4].value_counts().sort_index().to_dict()
        out[var] = {"n_days": int(ok.sum()), "n_diff_gt_0.001": int(np.nansum(bad)), "max_abs": float(np.nanmax(np.abs(d))),
                    "by_year": yrs, "nan_ours": int(np.isnan(ours).sum())}
    return out


# ---------------------------------------------------------------------------------------------
def pt_obs_periods(var):
    """Pre_Task ASOS period values from its own daily file (temperature mean, precipitation total)."""
    d = read("data/asos/asos_kma_daily.csv.gz")
    days = D.days(d.DATE.values)
    col = d["T15M" if var == "t15m" else "PRCP"].to_numpy()
    first = days.min()
    arr = np.full(days.max() - first + 1, np.nan)
    arr[days - first] = col
    cs = np.concatenate([[0], np.cumsum(np.nan_to_num(arr))])
    nn = np.concatenate([[0], np.cumsum(np.isnan(arr))])

    def period(s, e):
        a, b = D.day(s) - first, D.day(e) - first
        if a < 0 or b + 1 >= len(nn) or nn[b + 1] - nn[a] > 0:
            return np.nan
        tot = cs[b + 1] - cs[a]
        return tot / (b - a + 1) if var == "t15m" else tot
    return period


def track_r_scores():
    rows = []
    for var in paths.VARS:
        period = pt_obs_periods(var)
        ref = read("data/asos/asos_kma_period_reference.csv.gz")
        ref = ref[(ref.VARIABLE == var) & ref.REFERENCE_YEAR.between(1991, 2020)]
        refs = {k: g.VALUE.to_numpy() for k, g in ref.groupby(["INIT_DATE", "LEAD"])}
        cm = read("reference_output/glosea6_asos_corrected_members.csv.gz")
        cm = cm[(cm.VARIABLE == var) & (cm.DATASET == "FCST")]
        cmg = {k: g.VALUE.to_numpy() for k, g in cm.groupby(["INIT_DATE", "LEAD"])}
        prob = read("reference_output/glosea6_asos_probability.csv.gz")
        prob = prob[prob.VARIABLE == var].set_index(["INIT_DATE", "LEAD"])
        grid_inits = set(CB.list_inits(paths.MODEL_CUBES))
        for scale in paths.SCALES:
            fr = read(f"data/model/fcst_raw/{PROD[scale]}_{var}.csv.gz")
            fr = fr[fr.LEAD.isin(LEADS[scale]) & fr.INIT_DATE.isin(grid_inits)]
            for (init, lead), g in fr.groupby(["INIT_DATE", "LEAD"]):
                vs, ve = g.VALID_START.iloc[0], g.VALID_END.iloc[0]
                y = period(vs, ve)
                clim = refs.get((init, lead))
                if not np.isfinite(y) or clim is None or len(clim) != 30:
                    continue
                lo, hi = CL.terciles(clim)
                cat = int(CL.category(np.array(y), lo, hi))
                ref_crps = float(S.crps_ensemble(clim, np.array(y)))
                pc = CL.category_probs(clim, np.array(lo), np.array(hi))
                ref_rps = float(S.rps_probs(pc, np.array(cat)))
                base = dict(var=var, scale=scale, init=init, lead=lead, target_start=vs, target_end=ve,
                            ref_crps=ref_crps, ref_rps=ref_rps, period="2022" if init < "20230101" else "2023-2026")
                for name, mem in (("RAW", g.VALUE.to_numpy()), ("Pre_Task", cmg.get((init, lead)))):
                    if mem is None:
                        continue
                    r = dict(base, method=name, crps=float(S.crps_ensemble(mem, np.array(y))),
                             rps=float(S.rps_probs(CL.category_probs(mem, np.array(lo), np.array(hi)), np.array(cat))),
                             err=float(mem.mean() - y), n_members=len(mem))
                    if name == "Pre_Task" and (init, lead) in prob.index:
                        pr = prob.loc[(init, lead)]
                        p = np.array([pr.PROB_BN, pr.PROB_NN, pr.PROB_AN])
                        c0 = int(CL.category(np.array(y), np.array(pr.P33), np.array(pr.P66)))
                        r["rps_orig"] = float(S.rps_probs(p, np.array(c0)))
                        pc0 = CL.category_probs(clim, np.array(pr.P33), np.array(pr.P66))
                        r["ref_rps_orig"] = float(S.rps_probs(pc0, np.array(c0)))
                    rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
def reproduce():
    """Reproduce the Pre_Task FCST corrected members from hcst_mapping + ASOS (variants of the year axis)."""
    out = []
    for var in paths.VARS:
        ref = read("data/asos/asos_kma_period_reference.csv.gz")
        ref = ref[(ref.VARIABLE == var) & ref.REFERENCE_YEAR.between(1993, 2022)]
        refs = {k: (g.REFERENCE_YEAR.to_numpy(), g.VALUE.to_numpy()) for k, g in ref.groupby(["INIT_DATE", "LEAD"])}
        cm = read("reference_output/glosea6_asos_corrected_members.csv.gz")
        cm = cm[(cm.VARIABLE == var) & (cm.DATASET == "FCST")].set_index(["INIT_DATE", "LEAD", "MEMBER_NUMBER"]).VALUE
        for scale in paths.SCALES:
            fr = read(f"data/model/fcst_raw/{PROD[scale]}_{var}.csv.gz")
            hm = read(f"data/model/hcst_mapping/{PROD[scale]}_{var}.csv.gz")
            fr = fr[fr.LEAD.isin(LEADS[scale])]
            hmg = {k: g for k, g in hm[hm.LEAD.isin(LEADS[scale])].groupby(["INIT_DATE", "LEAD"])}
            diffs = {}
            for (init, lead), g in fr.groupby(["INIT_DATE", "LEAD"]):
                if (init, lead) not in refs or (init, lead) not in hmg:
                    continue
                oy, ov = refs[(init, lead)]
                h = hmg[(init, lead)]
                x = g.VALUE.to_numpy()
                target = cm.reindex(pd.MultiIndex.from_arrays([g.INIT_DATE, g.LEAD, g.MEMBER_NUMBER])).to_numpy()
                if var == "t15m":
                    iy = int(init[:4])
                    vy = int(g.VALID_END.iloc[0][:4])
                    for ddof in (0, 1):
                        bm, am = np.polyfit(h.SOURCE_YEAR, h.VALUE, 1)
                        bo, ao = np.polyfit(oy, ov, 1)
                        rm = h.VALUE - (am + bm * h.SOURCE_YEAR)
                        ro = ov - (ao + bo * oy)
                        ratio = ro.std(ddof=ddof) / rm.std(ddof=ddof)
                        for tm_name, tm in (("init", iy), ("valid_end", vy)):
                            for to_name, to in (("init", iy), ("valid_end", vy)):
                                pred = (ao + bo * to) + (x - (am + bm * tm)) * ratio
                                diffs.setdefault((ddof, tm_name, to_name), []).append(pred - target)
                else:
                    ms = np.sort(h.VALUE.to_numpy())
                    os_ = np.sort(ov)
                    for qname in ("plotting", "weibull", "rank_over_n"):
                        n = len(ms)
                        pm = {"plotting": (np.arange(1, n + 1) - 0.5) / n, "weibull": np.arange(1, n + 1) / (n + 1),
                              "rank_over_n": np.arange(1, n + 1) / n}[qname]
                        no = len(os_)
                        po = {"plotting": (np.arange(1, no + 1) - 0.5) / no, "weibull": np.arange(1, no + 1) / (no + 1),
                              "rank_over_n": np.arange(1, no + 1) / no}[qname]
                        lev = np.interp(x, ms, pm)
                        pred = np.interp(lev, po, os_)
                        diffs.setdefault((qname,), []).append(pred - target)
            for k, v in diffs.items():
                d = np.concatenate(v)
                d = d[np.isfinite(d)]
                out.append({"var": var, "scale": scale, "variant": "/".join(map(str, k)), "n": len(d),
                            "max_abs": float(np.abs(d).max()), "mad": float(np.abs(d).mean()),
                            "share_lt_0.01": float((np.abs(d) < 0.01).mean())})
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# 트랙 R: Pre_Task 재현과 P0 대조 (§3.2, §8.2의 2·3번)", "", "자동 생성: `scripts/track_r.py`.", ""]
    raw, miss = raw_difference()
    raw.to_csv(OUT / "raw_difference.csv", index=False)
    lines += ["## 1. RAW 차이표 (격자 큐브의 KMA 62지점 평균 − Pre_Task RAW)", "",
              "같은 초기일·리드·원천연도·멤버 번호로 맞춘 멤버값의 차이다. 계획서 §2.6·§3.4의 GPT 기준치: 주별 기온 HCST 최근접 +0.182°C, FCST +0.203°C, "
              "쌍선형 +0.252°C, +0.275°C. 평균 절대차 최근접 0.148°C·0.293 mm, 쌍선형 0.211°C·0.658 mm(주별).", "",
              "| 변수 | 상품 | 자료 | 보간 | 맞춘 멤버값 | 못 맞춘 수 | 평균 차 | 평균 절대차 |", "|---|---|---|---|---|---|---|---|"]
    for _, r in raw.iterrows():
        lines.append(f"| {VAR_KO[r['var']]} | {r.scale} | {r.dataset} | {r.interp} | {r.n_matched:,} | {r.n_unmatched:,} | {r.mean_diff:+.3f} | {r.mad:.3f} |")
    lines += ["", f"멤버 번호가 Pre_Task FCST에 없는 경우: {miss}건.", ""]
    st = Stations(paths.OBS_NC)
    od = obs_difference(st)
    lines += ["## 2. 관측 대조 (SSOT 지점자료로 만든 KMA 일평균 − Pre_Task 일자료)", "",
              "| 변수 | 비교 일수 | 차이 > 0.001인 날 | 최대 절대차 | 연도별 |", "|---|---|---|---|---|"]
    for v, r in od.items():
        lines.append(f"| {VAR_KO[v]} | {r['n_days']:,} | {r['n_diff_gt_0.001']} | {r['max_abs']:.3f} | {r['by_year']} |")
    lines += ["", "계획서 §8.2의 기준치는 기온 5일, 강수 29일이다. 강수 플래그 −1을 결측으로 둔 SSOT 규칙(§3.4)과 Pre_Task 처리의 차이가 섞인다.", ""]
    sc = track_r_scores()
    sc.to_csv(OUT / "track_r_scores.csv.gz", index=False)
    lines += ["## 3. 트랙 R 점수 (Pre_Task 자체 RAW·보정·관측, ASOS 1991–2020 기준)", "",
              "공식 집계식(실험 B 방식). 2022년 발행분은 그해 관측이 적합에 들어간 누설 구간이다. RPS(통일)는 ASOS 1991–2020 3분위와 멤버 계수, "
              "RPS(원래)는 Pre_Task 경계(보정 HCST P33/P66)와 Pre_Task 확률이다(기준 예보도 같은 경계).", "",
              "| 변수 | 상품 | 구간 | 기법 | 발행 | " + "CRPSS 묶음별 | RPSS(통일) 1차 | RPSS(원래) 1차 | 평균 오차 1차 |", "|---|---|---|---|---|---|---|---|---|"]
    for var in paths.VARS:
        for scale in paths.SCALES:
            for per in ("2022", "2023-2026"):
                d = sc[(sc["var"] == var) & (sc.scale == scale) & (sc.period == per)]
                for m in ("RAW", "Pre_Task"):
                    x = d[d.method == m]
                    if x.empty:
                        continue
                    cr = " / ".join(f"{g} {T.skill(x[x.lead.isin(ll)], 'B', 'crps', 'ref_crps'):.3f}"
                                    for g, ll in T.GROUPS[scale].items())
                    p = x[x.lead.isin(T.GROUPS[scale][T.PRIMARY[scale]])]
                    rp = T.skill(p, "B", "rps", "ref_rps")
                    ro = T.skill(p.dropna(subset=["rps_orig"]), "B", "rps_orig", "ref_rps_orig") if "rps_orig" in p and p.rps_orig.notna().any() else np.nan
                    err = float(Aggregator(p, "B").total(p[["err"]].to_numpy())[0])
                    lines.append(f"| {VAR_KO[var]} | {scale} | {per} | {m} | {x.init.nunique()} | {cr} | {rp:.3f} | "
                                 + ("–" if not np.isfinite(ro) else f"{ro:.3f}") + f" | {err:+.2f} |")
    rp = reproduce()
    rp.to_csv(OUT / "reproduction.csv", index=False)
    lines += ["", "## 4. Pre_Task 보정의 재현 (FCST 보정 멤버)", "",
              "기온: HCST(`hcst_mapping`, 원천연도 축)와 ASOS 1993–2022(`asos_kma_period_reference`)의 선형추세를 각각 빼고 잔차 표준편차 비로 사상한 뒤 "
              "ASOS 추세를 복원한다. 변형: ddof, 모델 추세를 평가하는 연도(초기 연도/valid 종료 연도), ASOS 추세를 복원하는 연도. "
              "강수: HCST 전 멤버의 경험분포 → ASOS 1993–2022 경험분포, 분위 위치 정의 3가지.", "",
              "| 변수 | 상품 | 변형 | 멤버값 수 | 최대 절대차 | 평균 절대차 | 차이 < 0.01 비율 |", "|---|---|---|---|---|---|---|"]
    for _, r in rp.sort_values(["var", "scale", "mad"]).iterrows():
        lines.append(f"| {VAR_KO[r['var']]} | {r.scale} | {r.variant} | {r.n:,} | {r.max_abs:.3f} | {r.mad:.4f} | {r['share_lt_0.01']:.3f} |")
    (paths.REPORTS / "track_r.md").write_text("\n".join(lines) + "\n")
    print("->", paths.REPORTS / "track_r.md")


if __name__ == "__main__":
    main()
