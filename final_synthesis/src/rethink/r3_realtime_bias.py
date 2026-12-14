"""3차 점검: 실예측 기록의 잔차 편차 갱신. fa' = fa + λ·(최근 검증된 실예측의 평균 잔차), λ는 과거 사례로 인과 선택.
변형: 영역 평균 잔차(공동) / 격자별 잔차, 창 26·52발행, 같은 리드. 계절 잔차: 같은 목표 시작월±1개월만."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd() / "final_synthesis/src"))
import synth as S
_src = (Path(__file__).parent / "r1_lag_pers_recal.py").read_text()
exec(_src[:_src.index("for var, scale in S.PRODUCTS:")])
LG = np.round(np.arange(0, 1.001, 0.1), 2)

for var, scale in S.PRODUCTS:
    P = S.Product(var, scale, [])
    acc = np.load(S.CELLS / f"acc_final_{var}_{scale}.npz"); ref = np.load(S.CELLS / f"ref_{var}_{scale}.npz"); w = ref["w"]
    fa, oa = acc["fa"].astype(float), acc["oa"].astype(float); L = len(P.leads); A = avail(P)
    groups = {g: l for g, l in S.GROUPS[scale].items() if g in (S.TOP[scale], S.CORE[scale])}
    mon = (P.start // 100) % 100
    mse0 = amean((fa - oa) ** 2, w)
    for tag, win, cellwise, seas in (("dom52", 52, False, False), ("cell52", 52, True, False), ("cell104", 104, True, False), ("cellseas", 999, True, True)):
        res = oa - fa; corr = np.zeros_like(fa)
        for i in range(P.n):
            for j in range(L):
                k = np.flatnonzero(A[i, :, j])
                if seas: k = k[np.minimum(abs(mon[k, j] - mon[i, j]), 12 - abs(mon[k, j] - mon[i, j])) <= 1]
                k = k[-win:]
                if len(k) < 8: continue
                r = res[k, j].mean(0)
                corr[i, j] = r if cellwise else (r * w).sum() / w.sum()
        G = np.stack([amean((fa + l * corr - oa) ** 2, w) for l in LG], -1)  # [n, L, nl]
        new = np.empty_like(mse0); lam = []
        for j in range(L):
            for i in range(P.n):
                k = np.flatnonzero(A[i, :, j]); kk = 0
                if len(k) >= S.MIN_PAST: kk = G[k, j].mean(0).argmin()
                new[i, j] = G[i, j, kk]; lam.append(LG[kk])
        report(P, f"rtbias_{tag}_mse", new, mse0, groups)
        out.append(dict(product=f"{var}_{scale}", test=f"rtbias_{tag}_lambda", group="-", change_pct=float(np.mean(lam)), lo=np.nan, hi=np.nan, p=np.nan))

pd.DataFrame(out).to_csv(S.FS / "results/rethink/r3_realtime_bias.csv", index=False)
