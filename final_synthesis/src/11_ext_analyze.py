"""확장 기법 판정 (config/ext_rule.yaml). 10_ext_run.py의 결과를 최종 설정(FINAL)과 짝지어 비교한다.

사용 (프로젝트 루트에서):  gemini/.venv/bin/python final_synthesis/src/11_ext_analyze.py
출력  final_synthesis/results/ext/summary.csv     상품 x 묶음 x 기법 x 통계량 (추정값, 90% 구간, p)
      final_synthesis/results/ext/levels.csv      상품 x 리드 묶음 x 기법의 균형 평균 점수
      final_synthesis/results/ext/decisions.csv   사전 등록 규칙의 판정

집계: 격자 cos 위도 가중 영역 평균(10번) -> 달력 월 균형 평균(synth.Agg). 구간: 발행 8회 블록 순환 부트스트랩 2,000회.
"""
import numpy as np
import pandas as pd

import synth
from synth import CORE, TOP, FS

OUT = FS / "results/ext"
TAIL = ["qs05", "qs95", "bs10", "bs90"]
METRICS = ["crps", "crps_fair", "qs05", "qs10", "qs50", "qs90", "qs95", "bs10", "bs33", "bs67", "bs90", "hit", "width", "err"]
NAMES = {"FINAL": "최종 설정", "M1_nomix": "M1 (평년 혼합 없음)", "E1": "퍼짐 스케일링", "E2": "3성분 혼합(기온)", "E3": "보정량 공간 평활",
         "E4": "인접 발행 가중", "E5": "분포형 + twCRPS", "E6": "PIT 재보정", "E8": "IDR", "E13": "SDM형(기온)", "QDM": "QDM"}


def arrays(var, scale, P):
    d = pd.read_csv(OUT / f"cases_{var}_{scale}.csv.gz")
    final = "M1"
    d["method"] = d["method"].replace({final: "FINAL"})
    out = {}
    for m, g in d.groupby("method"):
        g = g.set_index(["init", "lead"])
        out[m] = {k: g[k].unstack("lead").reindex(index=P.inits, columns=P.leads).values for k in METRICS if k in g}
        assert np.isfinite(out[m]["crps"]).all(), (var, scale, m)
    return out


def check_final(var, scale, P, A):
    """FINAL의 점수가 02_score.py의 최종 묶음 점수와 같은지 (같은 멤버, 같은 관측)."""
    sel = synth.selection()[f"{var}_{scale}"]; base = sel["base"]
    c = pd.read_csv(synth.CASES / f"{base}_{var}_{scale}.csv.gz"); c = c[c.region == "all"].set_index(["init", "lead"])
    key = "M1_nomix" if (var, scale) == ("prcp", "week") else "FINAL"
    for mine, ref in (("crps_fair", "crps"), ("crps", "crps_emp")):
        r = c[ref].unstack("lead").reindex(index=P.inits, columns=P.leads).values
        assert np.allclose(A[key][mine], r, rtol=1e-4, atol=1e-4), (var, scale, mine, np.abs(A[key][mine] - r).max())
    if (var, scale) == ("prcp", "week"):         # 혼합 FINAL의 공정 혼합 CRPS는 03번과 같은 가중으로 계산된다 (10번에서 가중 일치 확인)
        pass


def stats(P, A, m, leads):
    """한 묶음의 통계량 함수 dict: name -> fn(mean)."""
    F, C = A["FINAL"], A[m]
    rel = lambda k: (lambda mean: 100 * (mean(C[k], leads) - mean(F[k], leads)) / mean(F[k], leads))
    out = {f"rel_{k}": rel(k) for k in ["crps"] + TAIL + ["qs10", "qs50", "qs90", "bs33", "bs67"]}
    out["tail"] = lambda mean: float(np.mean([out[f"rel_{k}"](mean) for k in TAIL]))
    out["gap"] = lambda mean: abs(mean(C["hit"], leads) - 0.8) - abs(mean(F["hit"], leads) - 0.8)
    out["hit_diff"] = lambda mean: mean(C["hit"], leads) - mean(F["hit"], leads)
    return out


def boot(P, fns):
    agg = P.agg; BI = synth.boot_idx(P.n)
    def make(idx): return lambda V, leads: agg.mean(V, P.li(leads), idx)
    est = {k: f(make(None)) for k, f in fns.items()}
    bs = {k: np.empty(len(BI)) for k in fns}
    for b, idx in enumerate(BI):
        mean = make(idx)
        for k, f in fns.items(): bs[k][b] = f(mean)
    res = {}
    for k in fns:
        p = 2 * min((bs[k] <= 0).mean(), (bs[k] >= 0).mean())
        res[k] = (est[k], float(np.quantile(bs[k], 0.05)), float(np.quantile(bs[k], 0.95)), float(min(1, max(p, 1 / synth.NBOOT))))
    return res


def main():
    rows, lev = [], []
    for var, scale in synth.PRODUCTS:
        P = synth.Product(var, scale, [])
        A = arrays(var, scale, P); check_final(var, scale, P, A)
        groups = {TOP[scale]: [TOP[scale]], CORE[scale]: synth.GROUPS[scale][CORE[scale]]}
        for g, leads in {**groups, **{l: [l] for l in P.leads}}.items():
            for m in A:
                lev.append(dict(product=f"{var}_{scale}", group=g, method=m,
                                **{k: P.agg.mean(A[m][k], P.li(leads)) for k in METRICS if k in A[m]}))
        for m in A:
            if m == "FINAL": continue
            for g, leads in groups.items():
                for k, (e, lo, hi, p) in boot(P, stats(P, A, m, leads)).items():
                    rows.append(dict(product=f"{var}_{scale}", group=g, method=m, stat=k, est=e, lo=lo, hi=hi, p=p))
        print(var, scale, "done", flush=True)
    S = pd.DataFrame(rows); S.to_csv(OUT / "summary.csv", index=False, float_format="%.6g")
    pd.DataFrame(lev).to_csv(OUT / "levels.csv", index=False, float_format="%.6g")
    dec = []
    for (prod, m), g in S.groupby(["product", "method"]):
        if m == "M1_nomix": continue
        sc = prod.split("_")[1]; ok = True; why = []
        for grp in (TOP[sc], CORE[sc]):
            r = g[g.group == grp].set_index("stat")
            for stat, lim, lab in (("tail", 0.0, "꼬리 지수"), ("rel_crps", 2.0, "CRPS"), ("gap", 0.02, "적중률 간격")):
                if not r.loc[stat, "hi"] < lim: ok = False; why.append(f"{grp} {lab} 상한 {r.loc[stat, 'hi']:+.3g}")
        t = g[(g.group == TOP[sc]) & (g.stat == "tail")].iloc[0]
        dec.append(dict(product=prod, method=m, name=NAMES.get(m, m), adopt=ok, tail_top=t.est, tail_top_lo=t.lo, tail_top_hi=t.hi,
                        p_tail_top=t.p, reason="; ".join(why) if why else "모든 조건 통과"))
    D = pd.DataFrame(dec); D["p_holm"] = synth.holm(D["p_tail_top"].values)
    D.to_csv(OUT / "decisions.csv", index=False, float_format="%.6g")
    print(D[["product", "method", "adopt", "tail_top", "tail_top_hi", "p_holm"]].to_string(index=False))


if __name__ == "__main__":
    main()
