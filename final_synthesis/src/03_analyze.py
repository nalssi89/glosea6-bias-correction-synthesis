"""통합 집계와 판정. config/evaluation_rule.yaml 의 규칙을 그대로 적용한다.

사용 (프로젝트 루트에서):  python final_synthesis/src/03_analyze.py
출력 (final_synthesis/results/)
  agreement.csv      세 구현의 기준(M1) 점수 일치, 저장 점수와의 대조
  decisions.csv      설정 판정 (k=1, 누적 학습, 30년 학습, 기후값 혼합). rule_outcome은 규칙이 가리키는 값, adopted는 설정에 넣은 값
  lead_skill.csv     최종 설정의 리드별 숙련도 (R0, R1 기준, 구간)
  diagnostics.csv    신뢰도 기울기, 80% 구간 포함률, 퍼짐/오차, 평균 오차
  regimes.csv        구간별 숙련도
  sensitivity.csv    집계 방식·블록 길이·재표집 방식 민감도
  candidates.csv     세 구현이 저장한 다른 기법의 점수를 같은 조건으로 M1과 비교
  mix_weights.csv    발행분·리드별 혼합 가중
  final_cases.csv.gz 최종 설정의 발행분·리드별 점수
최종 묶음은 config/final_method.yaml에서 읽는다. 규칙의 판정과 설정이 다르면 그 파일의 rule_exceptions에 사유가 있어야 한다.
누적 학습 판정은 results/cases/expc_prcp_week.csv.gz (01b_cumulative.py)를 쓴다.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth import *  # noqa: E402,F403

OUT = FS / "results"
SETNAMES = ["claude_m1", "gpt_m1", "gemini_m1", "claude_op", "gpt_op", "gemini_op", "claude_30"]
P = {(v, s): Product(v, s, SETNAMES) for v, s in PRODUCTS}
fmt = lambda x: round(float(x), 5)


def rec(**k):
    return {a: (fmt(b) if isinstance(b, (float, np.floating)) else b) for a, b in k.items()}


# ------------------------------------------------------------------ 1. 세 구현의 일치와 저장 점수 대조
agree = []
for (v, s), p in P.items():
    base = p.sets["claude_m1"]["all"]["crps"]
    for nm in ("gpt_m1", "gemini_m1"):
        x = p.sets[nm]["all"]
        agree.append(rec(product=f"{v}_{s}", check=f"{nm} 대 claude_m1 (공정 CRPS)", n=base.size,
                         max_abs_diff=np.abs(x["crps"] - base).max(), mean_a=x["crps"].mean(), mean_b=base.mean()))
    ref30 = "gemini_op" if (v, s) == ("t15m", "mon") else "gpt_op"          # GPT 운영은 기온 월별만 24년이다
    for nm in ("claude_30",) + (("gemini_op",) if ref30 == "gpt_op" else ()):
        x = p.sets[nm]["all"]["crps"]; y = p.sets[ref30]["all"]["crps"]
        agree.append(rec(product=f"{v}_{s}", check=f"{nm} 대 {ref30} (30년 학습, 공정 CRPS)", n=x.size,
                         max_abs_diff=np.abs(x - y).max(), mean_a=x.mean(), mean_b=y.mean()))
    c = pd.read_csv(ROOT / f"claude/results/scores/expB_s1b_{v}_{s}.csv.gz"); c = c[(c.method == "M1") & (c.region == "all")]
    st = c.pivot(index="init", columns="lead", values="crps").reindex(index=p.inits, columns=p.leads).values
    nb = c.pivot(index="init", columns="lead", values="crps_nb").reindex(index=p.inits, columns=p.leads).values
    rf = c.pivot(index="init", columns="lead", values="ref_crps").reindex(index=p.inits, columns=p.leads).values
    g = pd.read_parquet(ROOT / "gpt/results/scores/method_comparison.parquet")
    g = g[(g["var"] == v) & (g["scale"] == s) & (g["method"].astype(str) == "M1")]
    gs = g.assign(lead=("W" if s == "week" else "M") + g["lead"].astype(int).astype(str).str.zfill(2), init=g["init"].astype(int)) \
        .pivot(index="init", columns="lead", values="crps").reindex(index=p.inits, columns=p.leads).values
    m = pd.read_parquet(ROOT / f"gemini/results/scores/exp_b_by_method/{v}_{s}_M1.parquet")
    ms = m.assign(init=m["init"].astype(int), lead=m["lead"].astype(str)).pivot(index="init", columns="lead", values="crps_all") \
        .reindex(index=p.inits, columns=p.leads).values
    emp = base * 0 + p.sets["claude_m1"]["all"]["crps_emp"]
    for name, a, b in (("Claude 저장 CRPS(멤버 그대로) 대 재채점", st, emp), ("Claude 저장 공정 CRPS 대 재채점", nb, base),
                       ("Claude 저장 평년 CRPS 대 재채점", rf, p.ref["all"]["crps_r0_emp"]),
                       ("GPT 저장 CRPS(멤버 그대로) 대 재채점", gs, p.sets["gpt_m1"]["all"]["crps_emp"]),
                       ("Gemini 저장 CRPS(멤버 그대로) 대 재채점", ms, p.sets["gemini_m1"]["all"]["crps_emp"])):
        agree.append(rec(product=f"{v}_{s}", check=name, n=int(np.isfinite(a).sum()), max_abs_diff=np.nanmax(np.abs(a - b)),
                         mean_a=np.nanmean(a), mean_b=b.mean()))
pw = ("prcp", "week")
E = pd.read_csv(CASES / "expc_prcp_week.csv.gz")


def expc(mode):
    """실험 C 경로의 점수 성분 [n, L] (영역 all)."""
    d = E[E["mode"] == mode]; p = P[pw]
    out = {k: d.pivot(index="init", columns="lead", values=k).reindex(index=p.inits, columns=p.leads).values
           for k in ("a", "b", "e0", "a0", "b0", "crps", "target_end")}
    assert all(np.isfinite(x).all() for x in out.values()) and (out["target_end"].astype(int) == p.end).all(), mode
    assert np.allclose(out["a0"], p.ref["all"]["a0"], rtol=2e-5) and np.allclose(out["b0"], p.ref["all"]["b0"], rtol=2e-5), mode
    return out


EX = {m: expc(m) for m in ("fixed", "cumulative")}
# 실험 C의 고정 적합(앞 218회 24년, 뒤 12회 30년)은 운영 명령의 30년 묶음과 같아야 한다. 다르면 누적 비교의 기준이 틀린 것이다.
for nm in ("gpt_op", "gemini_op"):
    x = EX["fixed"]["crps"]; y = P[pw].sets[nm]["all"]["crps"]
    agree.append(rec(product="prcp_week", check=f"실험 C 고정 적합 대 {nm} (공정 CRPS)", n=x.size,
                     max_abs_diff=np.abs(x - y).max(), mean_a=x.mean(), mean_b=y.mean()))
    assert np.abs(x - y).max() < 2e-4, nm
pd.DataFrame(agree).to_csv(OUT / "agreement.csv", index=False)

# ------------------------------------------------------------------ 2. 설정 판정
dec = []


def judge(tag, prod, A, B, sel=None, note="", rep=False):
    """rep=True이면 최우선 리드와 핵심 묶음에 뽑힌 횟수를 보존한 재표집 구간(lo_rep, hi_rep, p_rep)도 적는다. 판정에는 쓰지 않는다."""
    p = P[prod]; out = {}
    for gname, leads in GROUPS[p.scale].items():
        est, lo, hi, pv = test(p, rel(A, B, leads), sel)
        out[gname] = (est, lo, hi, pv)
        row = rec(decision=tag, product="_".join(prod), leads=gname, n_inits=int(p.n if sel is None else sel.sum()),
                  rel_pct=est, lo=lo, hi=hi, p=pv, note=note)
        if rep and gname in (TOP[p.scale], CORE[p.scale]):
            _, lo2, hi2, pv2 = test(p, rel(A, B, leads), sel, repeat=True)
            row.update(rec(lo_rep=lo2, hi_rep=hi2, p_rep=pv2))
        dec.append(row)
    return out


def adopt(res, scale):
    """규칙: 핵심 묶음에서 유의하게 좋고(상한 < 0), 최우선 리드에서 나쁘지 않다(상한 < +2%)."""
    return res[CORE[scale]][2] < 0 and res[TOP[scale]][2] < 2


c = lambda prod, nm, col="crps": P[prod].sets[nm]["all"][col]
r_k1 = judge("k1_prcp_week", pw, c(pw, "claude_op"), c(pw, "claude_m1"), note="Claude 운영(k=1) 대 기준", rep=True)
for reg in ("early", "main", "ext"):
    judge(f"k1_prcp_week[{reg}]", pw, c(pw, "claude_op"), c(pw, "claude_m1"), sel=P[pw].regime == reg, note="구간별")
# 누적 학습: Gemini 운영 명령은 use_cumulative를 읽지 않아 gemini_op와 gpt_op의 산출이 같다. 실제 누적 적합은 실험 C 경로의 값이다.
r_cum = judge("cumulative_prcp_week", pw, EX["cumulative"]["crps"], EX["fixed"]["crps"], rep=True,
              note="Gemini 실험 C 경로의 누적 적합 대 고정 적합 (앞 218회 24년, 뒤 12회 30년)")
for reg in ("early", "main", "ext"):
    judge(f"cumulative_prcp_week[{reg}]", pw, EX["cumulative"]["crps"], EX["fixed"]["crps"], sel=P[pw].regime == reg, note="구간별")
judge("cumulative_prcp_week[운영 명령, 참고]", pw, c(pw, "gemini_op"), c(pw, "gpt_op"),
      note="Gemini 운영 명령(use_cumulative: true) 대 GPT 운영. 운영 명령이 옵션을 읽지 않아 산출이 같다")
r_30 = {}
for prod in PRODUCTS:
    a = "gemini_op" if prod == ("t15m", "mon") else "gpt_op"       # GPT 운영은 기온 월별만 24년이다
    sel = P[prod].regime == "ext"; js = P[prod].li(GROUPS[prod[1]][CORE[prod[1]]])
    worse = int(((c(prod, a) - c(prod, "claude_m1"))[sel][:, js].mean(1) > 0).sum())
    r_30[prod] = judge("train30", prod, c(prod, a), c(prod, "claude_m1"), sel=sel, rep=True,
                       note=f"{a}(30년) 대 기준(24년), 30년 구간 12회. 핵심 리드 평균이 30년에서 더 나쁜 발행분 {worse}/12")

K1 = adopt(r_k1, "week"); CUM = adopt(r_cum, "week")
# 30년: 유의하게 나쁘면(핵심 묶음 구간 하한 > 0) 24년, 아니면 계획서 기본값인 30년
T30 = {prod: not (r_30[prod][CORE[prod[1]]][1] > 0) for prod in PRODUCTS}
# 최종 묶음은 config/final_method.yaml이 정한다. 규칙의 판정(RULE)과 설정(CHOSEN)은 혼합 판정 뒤에 대조한다.
CFG = final_method(); SEL = selection(CFG); key = lambda prod: "_".join(prod)
BASE = {prod: SEL[key(prod)]["base"] for prod in PRODUCTS}
RULE = {"k1_prcp_week": K1, "cumulative_prcp_week": CUM, **{f"train30_{key(prod)}": T30[prod] for prod in PRODUCTS}}
CHOSEN = {"k1_prcp_week": int(CFG["common"]["window_k"]) != 0, "cumulative_prcp_week": bool(CFG["common"]["cumulative"]),
          **{f"train30_{key(prod)}": SEL[key(prod)]["years"] == 30 for prod in PRODUCTS}}

# ------------------------------------------------------------------ 3. 기후값 혼합
mixw, MIX, MIXRPS, Wc, r_mix = [], {}, {}, {}, {}
for prod in PRODUCTS:
    p = P[prod]; nm = BASE[prod]
    W, cm, G = causal_weights(p, nm); MIX[prod] = cm; Wc[prod] = W; MIXRPS[prod] = mix_rps(p, nm, W)
    r_mix[prod] = judge("clim_mix", prod, cm, c(prod, nm), rep=True, note=f"{nm} + 기후값 혼합(가중은 과거 발행분으로 결정) 대 {nm}")
    for j, l in enumerate(p.leads):
        for i in range(p.n): mixw.append(dict(product="_".join(prod), init=int(p.inits[i]), lead=l, w=W[i, j]))
        # 참고: 전 기간에서 사후에 가장 좋은 고정 가중 (판정에는 쓰지 않는다)
        best = WGRID[np.argmin([p.agg.lead(G[:, j, k], j) for k in range(len(WGRID))])]
        dec.append(rec(decision="clim_mix[사후 최적 고정 가중, 참고]", product="_".join(prod), leads=l, n_inits=p.n, rel_pct=np.nan,
                       lo=np.nan, hi=np.nan, p=np.nan, note=f"w={best:.2f}, 마지막 발행분의 가중 {W[-1, j]:.2f}"))
pd.DataFrame(mixw).to_csv(OUT / "mix_weights.csv", index=False)
MIXON = {prod: adopt(r_mix[prod], prod[1]) for prod in PRODUCTS}
RULE.update({f"clim_mix_{key(prod)}": MIXON[prod] for prod in PRODUCTS}); CHOSEN.update({f"clim_mix_{key(prod)}": SEL[key(prod)]["mix"] for prod in PRODUCTS})

# 누적 적합에 같은 방식의 혼합을 얹었을 때 (참고). 가중도 누적 적합의 점수로 다시 정한다.
r0 = P[pw].ref["all"]
Wx, MX = {}, {}
for m in ("fixed", "cumulative"):
    Wx[m], MX[m], _ = causal_weights(P[pw], (EX[m]["a"], EX[m]["b"], EX[m]["e0"], r0["a0"], r0["b0"]))
assert np.abs(MX["fixed"] - MIX[pw]).max() < 2e-4 and (Wx["fixed"] == Wc[pw]).mean() > 0.99        # 실험 C 고정 적합의 혼합은 최종 예측과 같다
wnote = "마지막 발행분의 가중: " + ", ".join(f"{l} {Wx['fixed'][-1, j]:.2f}→{Wx['cumulative'][-1, j]:.2f}" for j, l in enumerate(P[pw].leads))
judge("clim_mix[누적 적합 위, 참고]", pw, MX["cumulative"], EX["cumulative"]["crps"], rep=True, note="누적 적합 + 기후값 혼합 대 누적 적합")
judge("cumulative_after_mix[참고]", pw, MX["cumulative"], MX["fixed"], rep=True,
      note="누적 적합 + 혼합 대 고정 적합 + 혼합 (최종 상품끼리). " + wnote)

EXC = CFG.get("rule_exceptions") or {}
bad = sorted(k for k in RULE if RULE[k] != CHOSEN[k] and k not in EXC); stale = sorted(k for k in EXC if RULE.get(k) == CHOSEN.get(k))
if bad or stale:
    raise SystemExit(f"config/final_method.yaml과 판정이 맞지 않는다. 사유 없이 다른 항목: {bad}. 사유가 남았지만 판정과 같은 항목: {stale}. "
                     f"규칙의 판정 {RULE}")

D = pd.DataFrame(dec)
main = D["decision"].isin(["k1_prcp_week", "cumulative_prcp_week", "train30", "clim_mix"]) & D.apply(
    lambda x: x["leads"] == CORE[x["product"].split("_")[1]], axis=1)
D["p_holm"] = np.nan; D.loc[main, "p_holm"] = holm(D.loc[main, "p"].values)
dkey = D.apply(lambda x: x["decision"] if x["decision"].endswith("prcp_week") else f"{x['decision']}_{x['product']}", axis=1)
D["rule_outcome"] = dkey.map(RULE).where(main); D["adopted"] = dkey.map(CHOSEN).where(main)
D.to_csv(OUT / "decisions.csv", index=False)

# ------------------------------------------------------------------ 4. 최종 설정의 리드별 숙련도
skl, dia, regs, sens, fin = [], [], [], [], []
for prod in PRODUCTS:
    p = P[prod]; nm = BASE[prod]; s = p.sets[nm]["all"]; r = p.ref["all"]; pname = "_".join(prod)
    series = {"M1": (s["crps"], s["rps"], None), "M1+기후값 혼합": (MIX[prod], MIXRPS[prod], Wc[prod])}
    for fc, (F, R_, W) in series.items():
        for gname, leads in rows(p.scale).items():
            js = p.li(leads)
            row = dict(product=pname, forecast=fc, base_set=nm, leads=gname, crps=p.agg.mean(F, js), crps_r0=p.agg.mean(r["crps_r0"], js))
            for ref in ("r0", "r1") if prod[0] == "t15m" else ("r0",):
                e, lo, hi, pv = test(p, skill(F, r[f"crps_{ref}"], leads))
                row.update({f"crpss_{ref}": e, f"crpss_{ref}_lo": lo, f"crpss_{ref}_hi": hi, f"p_{ref}": pv})
            e, lo, hi, pv = test(p, skill(R_, r["rps_r0"], leads)); row.update(rpss_r0=e, rpss_r0_lo=lo, rpss_r0_hi=hi)
            skl.append(rec(**row))
            if gname in GROUPS[p.scale]:
                dia.append(rec(product=pname, forecast=fc, leads=gname, **diagnostics(p, nm, leads, W)))
                for reg in ("early", "main", "ext"):
                    sel = p.regime == reg
                    row = dict(product=pname, forecast=fc, leads=gname, regime=reg, n_inits=int(sel.sum()))
                    for ref in ("r0", "r1") if prod[0] == "t15m" else ("r0",):
                        e, lo, hi, pv = test(p, skill(F, r[f"crps_{ref}"], leads), sel)
                        row.update({f"crpss_{ref}": e, f"crpss_{ref}_lo": lo, f"crpss_{ref}_hi": hi})
                    regs.append(rec(**row))
                for label, kw in (("달력 월 균형, 블록 8 (기본)", {}), ("단순 평균, 블록 8", dict(balanced=False)),
                                  ("달력 월 균형, 블록 4", dict(block=4)), ("달력 월 균형, 블록 13", dict(block=13)),
                                  ("달력 월 균형, 블록 8, 뽑힌 횟수 보존", dict(repeat=True))):
                    ref = "r1" if prod[0] == "t15m" else "r0"
                    e, lo, hi, pv = test(p, skill(F, r[f"crps_{ref}"], leads), **kw)
                    sens.append(rec(product=pname, forecast=fc, leads=gname, reference=ref.upper(), setting=label, crpss=e, lo=lo, hi=hi))
        for reg in ("south", "north"):
            for gname in (TOP[p.scale], CORE[p.scale]):
                if fc != "M1": continue
                leads = GROUPS[p.scale][gname]; Fr = p.sets[nm][reg]["crps"]; rr = p.ref[reg]
                row = dict(product=pname, forecast=fc, leads=gname, regime=f"영역 {reg}", n_inits=p.n)
                for ref in ("r0", "r1") if prod[0] == "t15m" else ("r0",):
                    e, lo, hi, pv = test(p, skill(Fr, rr[f"crps_{ref}"], leads))
                    row.update({f"crpss_{ref}": e, f"crpss_{ref}_lo": lo, f"crpss_{ref}_hi": hi})
                regs.append(rec(**row))
    for i in range(p.n):
        for j, l in enumerate(p.leads):
            fin.append(dict(product=pname, init=int(p.inits[i]), lead=l, target_start=int(p.start[i, j]), regime=p.regime[i], base_set=nm,
                            n_members=int(s["n_members"][i, j]), crps_m1=s["crps"][i, j], crps_mix=MIX[prod][i, j], w=Wc[prod][i, j],
                            crps_r0=r["crps_r0"][i, j], crps_r1=r["crps_r1"][i, j], rps_m1=s["rps"][i, j], rps_mix=MIXRPS[prod][i, j],
                            rps_r0=r["rps_r0"][i, j], err=s["err"][i, j], obs=r["obs"][i, j], clim=r["clim"][i, j]))
pd.DataFrame(skl).to_csv(OUT / "lead_skill.csv", index=False); pd.DataFrame(dia).to_csv(OUT / "diagnostics.csv", index=False)
pd.DataFrame(regs).to_csv(OUT / "regimes.csv", index=False); pd.DataFrame(sens).to_csv(OUT / "sensitivity.csv", index=False)
pd.DataFrame(fin).to_csv(OUT / "final_cases.csv.gz", index=False, float_format="%.6g")

# ------------------------------------------------------------------ 5. 세 구현의 다른 기법 (같은 조건으로 M1과 비교)
DIST = ("M7", "M8", "M10")           # 분위수에 멤버를 놓는 분포형. 저장 점수에 표본 잡음이 없으므로 M1의 공정 CRPS와 비교한다.
CLAUDE_DIST = DIST + ("M6",)         # Claude의 M6(분위수 델타 사상)는 kind = "distribution"이다. 저장 점수(crps_nb)가 연속 CRPS다.
cand = []


def stored(model, prod):
    v, s = prod; p = P[prod]; out = {}
    piv = lambda d, col: d.pivot(index="init", columns="lead", values=col).reindex(index=p.inits, columns=p.leads).values
    if model == "Claude":
        d = pd.read_csv(ROOT / f"claude/results/scores/expB_s1b_{v}_{s}.csv.gz"); d = d[d.region == "all"]
        for m, g in d.groupby("method"): out[m] = (piv(g, "crps_nb"), "")
        return out, out["M1"][0]
    if model == "GPT":
        d = pd.read_parquet(ROOT / "gpt/results/scores/method_comparison.parquet"); d = d[(d["var"] == v) & (d["scale"] == s)]
        d = d.assign(init=d["init"].astype(int), lead=("W" if s == "week" else "M") + d["lead"].astype(int).astype(str).str.zfill(2),
                     method=d["method"].astype(str))
        for m, g in d.groupby("method"): out[m] = (piv(g, "crps"), "")
    else:
        for f in sorted(glob.glob(str(ROOT / f"gemini/results/scores/exp_b_by_method/{v}_{s}_M*.parquet"))):
            g = pd.read_parquet(f); g = g.assign(init=g["init"].astype(int), lead=g["lead"].astype(str))
            out[os.path.basename(f)[len(f"{v}_{s}_"):-8]] = (piv(g, "crps_all"), "")
    return out, out["M1"][0]


for prod in PRODUCTS:
    p = P[prod]; fair = p.sets["claude_m1"]["all"]["crps"]
    for model in ("Claude", "GPT", "Gemini"):
        st, m1 = stored(model, prod)
        for m, (x, how) in st.items():
            if m in ("M1", "M0") or not np.isfinite(x).all(): continue
            dist = m.split("_")[0].rstrip("w") in (CLAUDE_DIST if model == "Claude" else DIST)
            if model == "Claude":        # crps_nb: 멤버형은 공정 CRPS, 분포형은 연속 CRPS. 둘 다 M1의 저장 공정 CRPS와 비교한다
                ref_, how = m1, ("분포형 저장 연속 CRPS 대 M1 저장 공정 CRPS" if dist else "멤버형 저장 공정 CRPS 대 M1 저장 공정 CRPS")
            else:
                ref_, how = (fair, "분포형 저장값 대 M1 공정 CRPS") if dist else (m1, "멤버형끼리 저장값(멤버 그대로)")
            for gname in (TOP[p.scale], CORE[p.scale]):
                e, lo, hi, pv = test(p, rel(x, ref_, GROUPS[p.scale][gname]))
                cand.append(rec(product="_".join(prod), model=model, method=m, type="분포형" if dist else "멤버형", leads=gname,
                                rel_pct=e, lo=lo, hi=hi, p=pv, scoring=how))
pd.DataFrame(cand).to_csv(OUT / "candidates.csv", index=False)

print("규칙의 판정", RULE, "\n설정", CHOSEN, "\nBASE", BASE)
