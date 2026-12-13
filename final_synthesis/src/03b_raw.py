"""원시 예측(RAW)과 최종 보정 예측을 같은 규칙으로 비교한다. 03_analyze.py 다음에 실행한다.

사용 (프로젝트 루트에서):  gemini/.venv/bin/python final_synthesis/src/03b_raw.py
입력   results/cases/raw_*.csv.gz (02b_raw.py), results/final_cases.csv.gz (03_analyze.py), results/cases/ref_*.csv.gz
출력   results/raw_vs_final.csv     리드·묶음별 RAW와 최종 설정의 CRPSS·RPSS(구간), 최종/RAW CRPS 변화율(구간), 평균 오차, 퍼짐/오차
       results/raw_regions.csv      전체·남한·북한의 CRPSS (점추정)
       results/raw_regimes.csv      체제(3멤버 32회, 본 구간 186회, 30년 12회)별 CRPSS (핵심 묶음)
       results/raw_diagnostics.csv  RAW의 삼분위 신뢰도 기울기, 80% 구간 포함률, 퍼짐/오차, 평균 오차
       results/raw_bias_month.csv   목표 시작월별 평균 오차 (RAW, 최종)
집계와 구간은 03번과 같다(달력 월 균형 평균, 발행 8회 순환 블록 부트스트랩 2,000회, 90%).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth as S  # noqa: E402

OUT = S.FS / "results"
fin = pd.read_csv(OUT / "final_cases.csv.gz")
SEL = S.selection()
out, regs, regm, dia, bm = [], [], [], [], []
for var, scale in S.PRODUCTS:
    key = f"{var}_{scale}"; sel = SEL[key]
    P = S.Product(var, scale, ["raw"])
    f = fin[fin["product"] == key]
    piv = lambda c: f.pivot(index="init", columns="lead", values=c).reindex(index=P.inits, columns=P.leads).values
    FC = piv("crps_mix") if sel["mix"] else piv("crps_m1"); FR = piv("rps_mix") if sel["mix"] else piv("rps_m1"); FE = piv("err")
    R = P.sets["raw"]["all"]; ref = P.ref["all"]
    RC, RR, RE = R["crps"], R["rps"], R["err"]
    C0, C1, P0 = ref["crps_r0"], ref["crps_r1"], ref["rps_r0"]
    m = R["n_members"]; spread_raw = lambda js: float(np.sqrt(((1 + 1 / m[:, js]) * R["var"][:, js]).mean() / R["sqerr"][:, js].mean()))
    for g, leads in S.rows(scale).items():
        js = P.li(leads); row = dict(product=key, leads=g, final=("M1+평년 혼합" if sel["mix"] else "M1") + f", {sel['years']}년")
        for nm, F, RP in (("raw", RC, RR), ("final", FC, FR)):
            e, lo, hi, p = S.test(P, S.skill(F, C0, leads)); row.update({f"{nm}_crpss_r0": e, f"{nm}_crpss_r0_lo": lo, f"{nm}_crpss_r0_hi": hi})
            if var == "t15m":
                e, lo, hi, p = S.test(P, S.skill(F, C1, leads)); row.update({f"{nm}_crpss_r1": e, f"{nm}_crpss_r1_lo": lo, f"{nm}_crpss_r1_hi": hi})
            e, lo, hi, p = S.test(P, S.skill(RP, P0, leads)); row.update({f"{nm}_rpss": e, f"{nm}_rpss_lo": lo, f"{nm}_rpss_hi": hi})
        e, lo, hi, p = S.test(P, S.rel(FC, RC, leads)); row.update(change_pct=e, change_lo=lo, change_hi=hi, change_p=p)
        row.update(raw_crps=P.agg.mean(RC, js), final_crps=P.agg.mean(FC, js),
                   raw_bias=P.agg.mean(RE, js), final_bias=P.agg.mean(FE, js),
                   raw_mae=P.agg.mean(np.abs(RE), js), final_mae=P.agg.mean(np.abs(FE), js), raw_spread_err=spread_raw(js))
        out.append(row)
        if g in (S.TOP[scale], S.CORE[scale]):
            d = S.diagnostics(P, "raw", leads); dia.append(dict(product=key, forecast="RAW", leads=g, **d))
            for reg in ("all", "south", "north"):
                rr = P.sets["raw"][reg]; ff = f  # 최종 설정의 남북 점수는 base 묶음에서 가져온다
                base = S.Product(var, scale, [sel["base"]]) if reg != "all" else None
                fc = (base.sets[sel["base"]][reg]["crps"] if base is not None else FC)
                c0 = P.ref[reg]["crps_r0"]
                regs.append(dict(product=key, leads=g, region=reg, raw_crpss_r0=1 - P.agg.mean(rr["crps"], js) / P.agg.mean(c0, js),
                                 final_crpss_r0=1 - P.agg.mean(fc, js) / P.agg.mean(c0, js),
                                 final_note="M1 (혼합 전)" if (reg != "all" and sel["mix"]) else ""))
    for rg, lab in (("early", "3멤버 과거재현 (32회)"), ("main", "본 구간 (186회)"), ("ext", "30년 과거재현 (12회)")):
        s = P.regime == rg; leads = S.GROUPS[scale][S.CORE[scale]]
        e, lo, hi, p = S.test(P, S.skill(RC, C0, leads), sel=s); e2, lo2, hi2, p2 = S.test(P, S.skill(FC, C0, leads), sel=s)
        regm.append(dict(product=key, regime=lab, n=int(s.sum()), raw=e, raw_lo=lo, raw_hi=hi, final=e2, final_lo=lo2, final_hi=hi2))
    mon = (P.start // 100) % 100
    for j, l in enumerate(P.leads):
        for mm in range(1, 13):
            k = mon[:, j] == mm
            if k.any(): bm.append(dict(product=key, lead=l, month=mm, raw_bias=float(RE[k, j].mean()), final_bias=float(FE[k, j].mean()), n=int(k.sum())))
    print(key, "done", flush=True)

fmt = dict(index=False, float_format="%.5g")
pd.DataFrame(out).to_csv(OUT / "raw_vs_final.csv", **fmt); pd.DataFrame(regs).to_csv(OUT / "raw_regions.csv", **fmt)
pd.DataFrame(regm).to_csv(OUT / "raw_regimes.csv", **fmt); pd.DataFrame(dia).to_csv(OUT / "raw_diagnostics.csv", **fmt)
pd.DataFrame(bm).to_csv(OUT / "raw_bias_month.csv", **fmt)
