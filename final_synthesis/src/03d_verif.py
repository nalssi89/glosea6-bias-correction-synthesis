"""RMSE, 평균 오차(Bias), MSSS, ROC-AUC(낮음·높음 범주)를 원시(RAW)와 최종 설정으로 집계한다.

사용 (프로젝트 루트에서):  gemini/.venv/bin/python final_synthesis/src/03d_verif.py
입력   work/cells/acc_<raw|final>_<var>_<scale>.npz (02c_acc.py: 앙상블 평균 편차 fa, 관측 편차 oa)
       work/cells/raw_*.npz, <최종 묶음>_*.npz (02_score.py, 02b_raw.py: 삼분위 확률 p_bn, p_an)
       work/cells/ref_*.npz (관측 범주 cat, 격자 가중 w, 기준 확률 pc0, pc1), results/mix_weights.csv (강수 주별 혼합 가중)
출력   results/verif.csv      상품·리드(묶음)·지표별 원시, 보정, 차이(보정 − 원시)와 90% 구간. ROC는 기준 R0, R1과 '보정 − R1'도 적는다
       results/verif_map.csv  격자별 ROC-AUC (최우선 리드, 원시와 보정, 낮음·높음 범주)
지표 (편차 = 1991–2020 같은 달력 구간 ERA5 평균과의 차이. 02c_acc.py와 같다)
  bias   평균 오차 = 앙상블 평균 − 관측. 발행분·리드마다 403격자 cos 위도 가중 평균 → 달력 월 균형 평균
  rmse   √(달력 월 균형 평균 MSE). MSE는 발행분·리드마다 (fa − oa)²의 격자 가중 평균
  rmse_clim  고정 기후값(1991–2020 평균, 편차 0) 예측의 RMSE = √(oa²의 같은 평균). 원시·보정 칸에 같은 값
  msss   1 − MSE / MSE_기후값 (고정 기후값 기준 평균제곱 숙련도)
  roc_bn, roc_an  관측 범주(1991–2020 30개 값의 삼분위)가 '낮음', '높음'인 사건에 대한 ROC 곡선 아래 넓이.
         리드마다 발행분 × 격자 표본을 모아 가중 Mann–Whitney 통계로 구한다(동률은 1/2).
         표본 가중 = 격자 가중 × 달력 월 균형 가중(03번 Agg와 같은 방식: 같은 목표 기간의 사례 평균 → 목표 시작월 평균 → 월 평균)
         확률은 0.001 간격 구간으로 묶어 계산한다(정확한 값과의 차이 < 0.001, 아래 점검)
         기준: R0 고정 기후값(확률이 늘 1/3이라 0.5), R1 추세 기후값(기온만). 강수 주별은 혼합 전 M1 확률(m1)도 적는다
묶음(W03–W06 등)은 리드별 값의 평균이다.
앙상블 평균과 확률: 원시는 원시 멤버. 최종은 config/final_method.yaml의 base 묶음 멤버이고, 강수 주별 확률은 평년 혼합 후 값이다.
  강수 주별의 앙상블 평균은 혼합 전 M1 평균이다(혼합은 확률에만 쓴다. 02c_acc.py와 같다).
구간: 발행 8회 블록 순환 부트스트랩 2,000회(synth.boot_idx, 다른 지표와 같은 재표집)의 5–95 백분위. 차이는 같은 재표집에서 짝지어 구했다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd(); FS = ROOT / "final_synthesis"; OUT = FS / "results"; CELLS = FS / "work/cells"
sys.path.insert(0, str(FS / "src"))
import synth  # noqa: E402

NB = 1001                                   # 확률 구간 0, 0.001, ..., 1


def area(x, w):
    return (x * w).sum(-1) / w.sum()


def case_weights(agg, j, idx):
    """재표집 idx(발행분 번호, 길이 n)에서 리드 j의 발행분별 가중 [n_원본]. 합은 1.
    Agg.lead(repeat=False)와 같다: 목표 기간마다 뽑힌 사례를 평균하고, 목표 시작월마다 목표 기간을 평균하고, 월을 평균한다."""
    c = agg.code[j][idx]; k = np.bincount(c, minlength=agg.ns[j]); ok = k > 0
    T = np.bincount(agg.mon[j][ok], minlength=12); M = (T > 0).sum()
    wd = 1.0 / (k[c] * T[agg.mon[j][c]] * M)
    return np.bincount(idx, wd, minlength=len(agg.code[j]))


def hist(p, o, w):
    """확률 p, 사건 o [n, L, c], 격자 가중 w [c] -> 사건·비사건 가중 히스토그램 [n, L, NB]."""
    b = np.clip(np.rint(p * (NB - 1)).astype(np.int64), 0, NB - 1)
    n, L, c = p.shape
    flat = (np.arange(n * L)[:, None] * NB + b.reshape(n * L, c))
    ww = np.broadcast_to(w, (n * L, c))
    E = np.bincount(flat.ravel(), (ww * o.reshape(n * L, c)).ravel(), n * L * NB).reshape(n, L, NB)
    A = np.bincount(flat.ravel(), ww.ravel(), n * L * NB).reshape(n, L, NB)
    return E, A - E


def auc_hist(E, N):
    """가중 히스토그램 [..., NB] -> AUC [...]: P(사건의 확률 > 비사건의 확률) + 1/2 P(같음)."""
    below = np.cumsum(N, -1) - N
    return (E * (below + 0.5 * N)).sum(-1) / (E.sum(-1) * N.sum(-1))


def auc_exact(p, o, w):
    """점검용: 구간 없이 정확한 가중 AUC (1차원 표본)."""
    o = o.astype(bool); order = np.argsort(p, kind="mergesort"); p, o, w = p[order], o[order], w[order]
    u, start = np.unique(p, return_index=True); end = np.r_[start[1:], len(p)]
    e = np.add.reduceat(w * o, start); a = np.add.reduceat(w, start); nn = a - e
    below = np.cumsum(nn) - nn
    return float((e * (below + 0.5 * nn)).sum() / (e.sum() * nn.sum()))


def main():
    SEL = synth.selection(); BOOT = synth.boot_idx(230)
    rows, maps, checks = [], [], []
    for v, s in synth.PRODUCTS:
        p = f"{v}_{s}"; P = synth.Product(v, s, []); sel = SEL[p]; agg = P.agg; L = len(P.leads)
        assert P.n == BOOT.shape[1]
        ref = np.load(CELLS / f"ref_{p}.npz"); w = ref["w"].astype(np.float64); cat = ref["cat"]
        assert (ref["init"].astype(int) == P.inits).all()
        # ---------------------------------------------------------------- 결정론 지표
        A = {f: np.load(CELLS / f"acc_{f}_{p}.npz") for f in ("raw", "final")}
        for f in A: assert (A[f]["init"].astype(int) == P.inits).all(), (f, p)
        oa = A["raw"]["oa"].astype(np.float64)
        assert np.allclose(oa, A["final"]["oa"], atol=1e-3)
        err = {f: A[f]["fa"].astype(np.float64) - oa for f in A}
        BIAS = {f: area(err[f], w) for f in A}; MSE = {f: area(err[f] ** 2, w) for f in A}; MSEC = area(oa ** 2, w)
        # ---------------------------------------------------------------- 확률
        prob = {}
        for f, name in (("raw", "raw"), ("final", sel["base"])):
            c = np.load(CELLS / f"{name}_{p}.npz"); assert (c["init"].astype(int) == P.inits).all(), (name, p)
            prob[f] = {"bn": c["p_bn"].astype(np.float64), "an": c["p_an"].astype(np.float64)}
        if sel["mix"]:                          # 혼합 전 M1 확률을 'm1'로 남겨 혼합의 효과를 따로 본다
            Wm = pd.read_csv(OUT / "mix_weights.csv"); Wm = Wm[Wm["product"] == p].pivot(index="init", columns="lead", values="w")
            Wm = Wm.reindex(index=P.inits, columns=P.leads).values[:, :, None]; assert np.isfinite(Wm).all()
            prob["m1"] = dict(prob["final"])
            prob["final"] = {k: (1 - Wm) * prob["m1"][k] + Wm * ref[f"pc0_{k}"] for k in ("bn", "an")}
        prob["r0"] = {k: ref[f"pc0_{k}"].astype(np.float64) for k in ("bn", "an")}
        if v == "t15m": prob["r1"] = {k: ref[f"pc1_{k}"].astype(np.float64) for k in ("bn", "an")}
        ev = {"bn": cat == 0, "an": cat == 2}
        H = {(f, k): hist(prob[f][k], ev[k], w) for f in prob for k in ev}
        # 리드별 AUC: 점추정 [L], 재표집 [nboot, L]
        W0 = np.stack([case_weights(agg, j, np.arange(P.n)) for j in range(L)])               # [L, n]
        WB = np.stack([np.stack([case_weights(agg, j, idx) for idx in BOOT]) for j in range(L)])  # [L, nboot, n]
        AU, AB = {}, {}
        for key, (E, N) in H.items():
            AU[key] = np.array([auc_hist(W0[j] @ E[:, j], W0[j] @ N[:, j]) for j in range(L)])
            AB[key] = np.stack([auc_hist(WB[j] @ E[:, j], WB[j] @ N[:, j]) for j in range(L)], -1)
        # 점검: 구간 묶음 대 정확한 값 (최우선 리드)
        jt = P.leads.index(synth.TOP[s])
        for f in ("raw", "final"):
            for k in ev:
                wx = (W0[jt][:, None] * w[None, :]).ravel()
                ex = auc_exact(prob[f][k][:, jt].ravel(), ev[k][:, jt].ravel(), wx)
                checks.append(dict(product=p, forecast=f, cat=k, binned=AU[(f, k)][jt], exact=ex))
                assert abs(ex - AU[(f, k)][jt]) < 1e-3, (p, f, k, ex, AU[(f, k)][jt])
        # R0 확률은 1/3로 일정하다. 강수는 0 mm 동률 때문에 0.05% 이하의 사례가 0.3이라 0.5에서 조금 벗어날 수 있다
        assert np.allclose(AU[("r0", "bn")], 0.5, atol=0.01) and np.allclose(AU[("r0", "an")], 0.5, atol=0.01), (AU[("r0", "bn")], AU[("r0", "an")])
        # ---------------------------------------------------------------- 묶음별 행
        for g, leads in synth.rows(s).items():
            js = P.li(leads); r = dict(product=p, leads=g)
            out = dict(r, metric="bias")
            for f in A:
                e, lo, hi, _ = synth.test(P, lambda mean, f=f: mean(BIAS[f], leads)); out.update({f: e, f"{f}_lo": lo, f"{f}_hi": hi})
            e, lo, hi, pv = synth.test(P, lambda mean: mean(BIAS["final"], leads) - mean(BIAS["raw"], leads))
            rows.append(dict(out, diff=e, diff_lo=lo, diff_hi=hi, diff_p=pv))
            out = dict(r, metric="rmse")
            for f in A:
                e, lo, hi, _ = synth.test(P, lambda mean, f=f: np.sqrt(mean(MSE[f], leads))); out.update({f: e, f"{f}_lo": lo, f"{f}_hi": hi})
            e, lo, hi, pv = synth.test(P, lambda mean: np.sqrt(mean(MSE["final"], leads)) - np.sqrt(mean(MSE["raw"], leads)))
            ec, loc, hic, _ = synth.test(P, lambda mean: np.sqrt(mean(MSEC, leads)))
            rows.append(dict(out, diff=e, diff_lo=lo, diff_hi=hi, diff_p=pv, r0=ec, r0_lo=loc, r0_hi=hic))
            out = dict(r, metric="msss")
            for f in A:
                e, lo, hi, _ = synth.test(P, synth.skill(MSE[f], MSEC, leads)); out.update({f: e, f"{f}_lo": lo, f"{f}_hi": hi})
            e, lo, hi, pv = synth.test(P, lambda mean: mean(MSE["raw"], leads) / mean(MSEC, leads) - mean(MSE["final"], leads) / mean(MSEC, leads))
            rows.append(dict(out, diff=e, diff_lo=lo, diff_hi=hi, diff_p=pv))
            for k in ev:
                out = dict(r, metric=f"roc_{k}")
                for f in prob:
                    b = AB[(f, k)][:, js].mean(1)
                    out.update({f: float(AU[(f, k)][js].mean()), f"{f}_lo": float(np.quantile(b, .05)), f"{f}_hi": float(np.quantile(b, .95))})
                for nm, ref_f in (("diff", "raw"), ("diffr1", "r1")):
                    if ref_f not in prob: continue
                    d = AB[("final", k)][:, js].mean(1) - AB[(ref_f, k)][:, js].mean(1)
                    out.update({nm: out["final"] - out[ref_f], f"{nm}_lo": float(np.quantile(d, .05)), f"{nm}_hi": float(np.quantile(d, .95)),
                                f"{nm}_p": float(min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / synth.NBOOT)))})
                rows.append(out)
        # ---------------------------------------------------------------- 격자별 ROC-AUC (최우선 리드)
        wt = W0[jt]
        for f in ("raw", "final"):
            for k in ev:
                pp, oo = prob[f][k][:, jt], ev[k][:, jt]
                for cell in range(pp.shape[1]):
                    o = oo[:, cell]
                    a = auc_exact(pp[:, cell], o, wt) if 0 < o.sum() < len(o) else np.nan
                    maps.append(dict(product=p, lead=synth.TOP[s], cat=k, cell=cell, forecast=f, auc=round(a, 4)))
        print(p, "done", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "verif.csv", index=False, float_format="%.5g")
    pd.DataFrame(maps).to_csv(OUT / "verif_map.csv", index=False)
    print(pd.DataFrame(checks).to_string(float_format="%.5f"))
    print(len(rows), "rows;", len(maps), "map cells")


if __name__ == "__main__":
    main()
