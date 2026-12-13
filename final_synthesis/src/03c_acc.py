"""ACC(공간·시간)와 10–90% 범위 적중률을 원시(RAW)와 최종 설정으로 집계한다.

사용 (프로젝트 루트에서):  gemini/.venv/bin/python final_synthesis/src/03c_acc.py
입력   final_synthesis/work/cells/acc_<raw|final>_<var>_<scale>.npz (02c_acc.py)
출력   final_synthesis/results/acc.csv       상품·리드(묶음)·지표별 원시, 보정, 차이(보정 − 원시)와 90% 구간
       final_synthesis/results/acc_map.csv   격자별 시간 ACC (상품·리드별 원시와 보정)
지표
  acc_spatial  공간 ACC: 발행분·리드마다 403격자의 편차 패턴 상관(cos 위도 가중 피어슨). 발행분 평균은 달력 월 균형 평균
  acc_temporal 시간 ACC: 격자마다 230회 발행분의 편차 시계열 상관(피어슨). 영역 평균은 cos 위도 가중
  hit1090      관측이 예측 10–90 백분위 범위에 든 비율(영역 가중 평균 → 달력 월 균형 평균). 알맞은 값은 0.80
  편차는 1991–2020 같은 달력 구간의 ERA5 평균에 대한 값이다. 예측과 관측에 같은 평년을 쓰므로 원시의 계통 오차도 ACC에 반영된다.
  묶음(W03–W06 등)은 리드별 값의 평균이다.
구간: 발행 8회 블록 순환 부트스트랩 2,000회의 5–95 백분위(나머지 지표와 같은 재표집). 차이는 같은 재표집에서 짝지어 구했다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd(); FS = ROOT / "final_synthesis"; OUT = FS / "results"
sys.path.insert(0, str(FS / "src"))
import synth  # noqa: E402

W = np.load(FS / "work/cells/ref_t15m_week.npz")["w"].astype(np.float64)


def spatial(fa, oa):
    """[n, L, c] -> [n, L] 가중 패턴 상관."""
    w = W / W.sum()
    fd = fa - (fa * w).sum(-1, keepdims=True); od = oa - (oa * w).sum(-1, keepdims=True)
    return (fd * od * w).sum(-1) / np.sqrt((fd ** 2 * w).sum(-1) * (od ** 2 * w).sum(-1))


def temporal(fa, oa, idx=None):
    """[n, L, c] -> [L, c] 격자별 시계열 상관 (idx: 재표집 발행분)."""
    if idx is not None: fa, oa = fa[idx], oa[idx]
    fd = fa - fa.mean(0); od = oa - oa.mean(0)
    return (fd * od).sum(0) / np.sqrt((fd ** 2).sum(0) * (od ** 2).sum(0))


area = lambda r: (r * W).sum(-1) / W.sum()
rows, maps = [], []
for v, s in synth.PRODUCTS:
    p = f"{v}_{s}"; P = synth.Product(v, s, [])
    C = {f: np.load(FS / f"work/cells/acc_{f}_{p}.npz") for f in ("raw", "final")}
    for f in C: assert (C[f]["init"].astype(int) == P.inits).all(), (f, p)
    fa = {f: C[f]["fa"].astype(np.float64) for f in C}; oa = C["raw"]["oa"].astype(np.float64)
    assert np.allclose(oa, C["final"]["oa"], atol=1e-3)
    V = {("acc_spatial", f): spatial(fa[f], oa) for f in C}
    V.update({("hit1090", f): area(C[f]["hit"].astype(np.float64)) for f in C})
    # 시간 ACC: 리드별 영역 평균과 부트스트랩
    T = {f: temporal(fa[f], oa) for f in C}
    for f in C:
        for j, l in enumerate(P.leads): maps += [dict(product=p, lead=l, cell=k, forecast=f, acc=round(float(x), 4)) for k, x in enumerate(T[f][j])]
    TB = {f: [] for f in C}
    for idx in synth.boot_idx(P.n):
        for f in C: TB[f].append(area(temporal(fa[f], oa, idx)))
    TB = {f: np.array(TB[f]) for f in C}                                  # [nboot, L]
    for g, leads in synth.rows(s).items():
        js = P.li(leads); r = dict(product=p, leads=g)
        for m in ("acc_spatial", "hit1090"):
            out = dict(r, metric=m)
            for f in C:
                e, lo, hi, _ = synth.test(P, lambda mean, f=f: mean(V[(m, f)], leads)); out.update({f: e, f"{f}_lo": lo, f"{f}_hi": hi})
            e, lo, hi, pv = synth.test(P, lambda mean: mean(V[(m, "final")], leads) - mean(V[(m, "raw")], leads))
            rows.append(dict(out, diff=e, diff_lo=lo, diff_hi=hi, diff_p=pv))
        out = dict(r, metric="acc_temporal")
        for f in C:
            b = TB[f][:, js].mean(1); out.update({f: float(area(T[f][js]).mean()), f"{f}_lo": float(np.quantile(b, .05)), f"{f}_hi": float(np.quantile(b, .95))})
        d = TB["final"][:, js].mean(1) - TB["raw"][:, js].mean(1)
        rows.append(dict(out, diff=out["final"] - out["raw"], diff_lo=float(np.quantile(d, .05)), diff_hi=float(np.quantile(d, .95)),
                         diff_p=float(min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / synth.NBOOT)))))
    print(p, "done", flush=True)
pd.DataFrame(rows).to_csv(OUT / "acc.csv", index=False, float_format="%.5g")
pd.DataFrame(maps).to_csv(OUT / "acc_map.csv", index=False)
print(len(rows), "rows;", len(maps), "map cells")
