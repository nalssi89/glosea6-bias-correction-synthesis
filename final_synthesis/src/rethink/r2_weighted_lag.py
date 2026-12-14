"""2차 점검: 인과 가중 시차 결합, 강수 주별 시차 + 평년 혼합. 가중은 발행 시점에 검증된 과거 사례로만 고른다."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd() / "final_synthesis/src"))
sys.path.insert(0, str(Path(__file__).parent))
import synth as S
_src = (Path(__file__).parent / "r1_lag_pers_recal.py").read_text()
exec(_src[:_src.index("for var, scale in S.PRODUCTS:")])   # 함수 정의만 가져온다
AG = np.round(np.arange(0, 0.801, 0.1), 2)


def lagged(x, P, j, m):
    y = np.empty_like(x[:, j]); old = np.empty_like(x[:, j])
    for i, g in enumerate(lag_groups(P, j, m)):
        y[i] = x[i, j]
        old[i] = x[[k for k, _ in g[1:]], [l for _, l in g[1:]]].mean(0) if len(g) > 1 else x[i, j]
    return y, old


def causal_pick(score, A, j, default):
    """score [n, ngrid] (발행별 영역 평균 점수). 과거 검증 사례 평균이 최소인 격자 인덱스."""
    idx = np.full(score.shape[0], default)
    for i in range(score.shape[0]):
        k = np.flatnonzero(A[i, :, j])
        if len(k) >= S.MIN_PAST: idx[i] = score[k].mean(0).argmin()
    return idx


for var, scale in S.PRODUCTS:
    P = S.Product(var, scale, []); sel = S.selection()[f"{var}_{scale}"]; base = sel["base"]
    acc = np.load(S.CELLS / f"acc_final_{var}_{scale}.npz"); ref = np.load(S.CELLS / f"ref_{var}_{scale}.npz")
    cel = np.load(S.CELLS / f"{base}_{var}_{scale}.npz"); w = ref["w"]
    fa, oa, cat = acc["fa"].astype(float), acc["oa"].astype(float), ref["cat"].astype(float)
    pb, pa = cel["p_bn"].astype(float), cel["p_an"].astype(float)
    L = len(P.leads); A = avail(P)
    groups = {g: l for g, l in S.GROUPS[scale].items() if g in (S.TOP[scale], S.CORE[scale])}
    t = "1" if var == "t15m" else "0"; cb, ca = ref[f"pc{t}_bn"].astype(float), ref[f"pc{t}_an"].astype(float)
    m = 4 if scale == "week" else 4
    mse_new = np.empty((P.n, L)); rps_new = np.empty((P.n, L)); alph = []
    for j in range(L):
        y, old = lagged(fa, P, j, m)
        G = np.stack([amean(((((1 - a) * y + a * old) - oa[:, j]) ** 2)[:, None], w)[:, 0] for a in AG], -1)
        k = causal_pick(G, A, j, 0); mse_new[:, j] = G[np.arange(P.n), k]; alph += list(AG[k])
        yb, ob = lagged(pb, P, j, m); ya, oaa = lagged(pa, P, j, m)
        R = np.stack([amean(rps((1 - a) * yb + a * ob, (1 - a) * ya + a * oaa, cat[:, j])[:, None], w)[:, 0] for a in AG], -1)
        k = causal_pick(R, A, j, 0); rps_new[:, j] = R[np.arange(P.n), k]
    report(P, "wlag_mse", mse_new, amean((fa - oa) ** 2, w), groups)
    report(P, "wlag_rps", rps_new, amean(rps(pb, pa, cat), w), groups)
    out.append(dict(product=f"{var}_{scale}", test="wlag_alpha_mean", group="-", change_pct=float(np.mean(alph)), lo=np.nan, hi=np.nan, p=np.nan))

    if (var, scale) == ("prcp", "week"):
        # 평년 혼합 가중을 RPS로 인과 선택: (가) 시차 없음 (나) 동일 가중 시차 m
        for tag, mm in (("mix_only", 1), ("lag2+mix", 2), ("lag4+mix", 4)):
            R = np.empty((P.n, L)); WW = []
            for j in range(L):
                if mm == 1: yb, ya = pb[:, j], pa[:, j]
                else:
                    a1, b1 = lagged(pb, P, j, mm); a2, b2 = lagged(pa, P, j, mm)
                    yb = (a1 + (mm - 1) * b1) / mm; ya = (a2 + (mm - 1) * b2) / mm
                G = np.stack([amean(rps((1 - u) * yb + u * cb[:, j], (1 - u) * ya + u * ca[:, j], cat[:, j])[:, None], w)[:, 0] for u in S.WGRID], -1)
                k = causal_pick(G, A, j, 10); R[:, j] = G[np.arange(P.n), k]; WW += list(S.WGRID[k])
            if tag == "mix_only": R0 = R
            else: report(P, f"{tag}_vs_mix_rps", R, R0, groups)
            out.append(dict(product="prcp_week", test=f"{tag}_w_mean", group="-", change_pct=float(np.mean(WW)), lo=np.nan, hi=np.nan, p=np.nan))

df = pd.DataFrame(out); df.to_csv(S.FS / "results/rethink/r2_weighted_lag.csv", index=False)
