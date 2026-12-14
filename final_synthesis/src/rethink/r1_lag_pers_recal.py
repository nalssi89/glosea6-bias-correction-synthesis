"""재검토 점검 1: 시차 결합, 지난 관측 지속성, 삼분위 확률 재보정.
모든 적합은 인과적: 발행 i에서는 target_end + DELAY < init_i 인 과거 사례만 쓴다.
실행 (프로젝트 루트): gemini/.venv/bin/python final_synthesis/src/rethink/r1_lag_pers_recal.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd() / "final_synthesis/src"))
import synth as S

DELAY = S.DELAY
out = []


def amean(x, w):  # [n,L,C] -> [n,L]
    m = np.isfinite(x)
    return np.where(m, x, 0).dot(w) / m.dot(w)


def rps(pb, pa, cat):
    pb = np.clip(pb, 0, 1); pa = np.clip(pa, 0, 1); s = pb + pa
    f = s > 1; pb = np.where(f, pb / s, pb); pa = np.where(f, pa / s, pa)
    o1 = (cat == 0).astype(float); o2 = (cat <= 1).astype(float)
    r = (pb - o1) ** 2 + ((1 - pa) - o2) ** 2
    return np.where(np.isfinite(cat), r, np.nan)


def avail(P):
    """A[i, k, j]: 발행 k의 리드 j 사례가 발행 i 시점에 검증 완료인가."""
    init = pd.to_datetime(P.inits.astype(str)).values.astype("datetime64[D]")
    end = pd.to_datetime(P.end.ravel().astype(str)).values.astype("datetime64[D]").reshape(P.end.shape)
    return (end[None, :, :] + np.timedelta64(DELAY, "D")) < init[:, None, None]


def lag_groups(P, j, m):
    """발행 i, 리드 j와 같은 목표 기간을 갖는 이전 발행(i 포함, 최대 m개)의 (발행, 리드) 목록."""
    res = []
    for i in range(P.n):
        g = [(i, j)]
        for k in range(i - 1, -1, -1):
            jj = np.flatnonzero(P.start[k] == P.start[i, j])
            if len(jj) and len(g) < m: g.append((k, jj[0]))
            if len(g) >= m or (P.date[i] - P.date[k]).days > 120: break
        res.append(g)
    return res


def logit(p): p = np.clip(p, 0.01, 0.99); return np.log(p / (1 - p))


def fit_logistic(x, y, wt, it=12):
    a, b = 0.0, 1.0
    for _ in range(it):
        z = a + b * x; p = 1 / (1 + np.exp(-z)); r = wt * (y - p); h = wt * p * (1 - p)
        g = np.array([r.sum(), (r * x).sum()]); H = np.array([[h.sum(), (h * x).sum()], [(h * x).sum(), (h * x * x).sum()]])
        try: d = np.linalg.solve(H + 1e-9 * np.eye(2), g)
        except np.linalg.LinAlgError: break
        a += d[0]; b += d[1]
    return a, b


def report(P, name, Fnew, Fbase, groups):
    for g, leads in groups.items():
        est, lo, hi, p = S.test(P, lambda mean: mean(Fnew, leads) / mean(Fbase, leads) - 1)
        out.append(dict(product=f"{P.var}_{P.scale}", test=name, group=g, change_pct=100 * est, lo=100 * lo, hi=100 * hi, p=p))


for var, scale in S.PRODUCTS:
    P = S.Product(var, scale, [])
    sel = S.selection()[f"{var}_{scale}"]; base = sel["base"]
    acc = np.load(S.CELLS / f"acc_final_{var}_{scale}.npz"); ref = np.load(S.CELLS / f"ref_{var}_{scale}.npz")
    cel = np.load(S.CELLS / f"{base}_{var}_{scale}.npz")
    w = ref["w"]; fa, oa, cat = acc["fa"].astype(float), acc["oa"].astype(float), ref["cat"].astype(float)
    pb, pa = cel["p_bn"].astype(float), cel["p_an"].astype(float)
    L = len(P.leads); A = avail(P)
    groups = {g: l for g, l in S.GROUPS[scale].items() if g in (S.TOP[scale], S.CORE[scale])}
    mse0 = amean((fa - oa) ** 2, w); rps0 = amean(rps(pb, pa, cat), w)

    # 1) 시차 결합 (같은 목표 기간의 이전 발행 평균, 동일 가중)
    for m in (2, 3, 4):
        fl = np.empty_like(fa); pbl = np.empty_like(pb); pal = np.empty_like(pa)
        for j in range(L):
            for i, g in enumerate(lag_groups(P, j, m)):
                ii, jj = zip(*g)
                fl[i, j] = fa[list(ii), list(jj)].mean(0); pbl[i, j] = pb[list(ii), list(jj)].mean(0); pal[i, j] = pa[list(ii), list(jj)].mean(0)
        report(P, f"lag{m}_mse", amean((fl - oa) ** 2, w), mse0, groups)
        report(P, f"lag{m}_rps", amean(rps(pbl, pal, cat), w), rps0, groups)
        if m == 2: pbL2, paL2 = pbl, pal

    # 2) 지난 관측 지속성: 발행 전 7일(주별) 또는 28일(월별) 관측 편차를 회귀로 더한다 (인과 적합, 리드별, 격자 공동)
    if scale == "week":
        W01 = 0
        pers = np.full((P.n, 403), np.nan)
        for i in range(1, P.n): pers[i] = oa[i - 1, W01]
        pers4 = np.full((P.n, 403), np.nan)
        for i in range(4, P.n): pers4[i] = oa[i - 4:i, W01].mean(0)
    else:
        wk = np.load(S.CELLS / f"acc_final_{var}_week.npz")["oa"].astype(float)
        pers = np.full((P.n, 403), np.nan); pers4 = np.full((P.n, 403), np.nan)
        for i in range(1, P.n): pers[i] = wk[i - 1, 0]
        for i in range(4, P.n): pers4[i] = wk[i - 4:i, 0].mean(0)
    for nm, pr in (("pers1w", pers), ("pers4w", pers4)):
        fp = fa.copy(); bs = []
        for i in range(P.n):
            for j in range(L):
                k = np.flatnonzero(A[i, :, j] & np.isfinite(pr).all(1))
                if len(k) < S.MIN_PAST or not np.isfinite(pr[i]).all(): continue
                r = (oa[k, j] - fa[k, j]); x = pr[k]
                b = (r * x * w).sum() / ((x * x) * w).sum()
                fp[i, j] = fa[i, j] + b * pr[i]; bs.append(b)
        report(P, f"{nm}_mse", amean((fp - oa) ** 2, w), mse0, groups)
        out.append(dict(product=f"{var}_{scale}", test=f"{nm}_coef_median", group="-", change_pct=float(np.median(bs)), lo=np.nan, hi=np.nan, p=np.nan))

    # 3) 삼분위 확률 로지스틱 재보정 (인과, 리드별, 격자 공동) — 원 확률과 시차2 확률 둘 다
    for tag, (PB, PA) in (("recal", (pb, pa)), ("lag2+recal", (pbL2, paL2))):
        nb, na = PB.copy(), PA.copy()
        for j in range(L):
            for i in range(P.n):
                k = np.flatnonzero(A[i, :, j])
                if len(k) < S.MIN_PAST: continue
                c = cat[k, j].ravel(); ok = np.isfinite(c); ww = np.broadcast_to(w, cat[k, j].shape).ravel()[ok]
                for src, dst, ev in ((PB, nb, 0), (PA, na, 2)):
                    a, b = fit_logistic(logit(src[k, j].ravel()[ok]), (c[ok] == ev).astype(float), ww / ww.sum() * 1000)
                    dst[i, j] = 1 / (1 + np.exp(-(a + b * logit(src[i, j]))))
        report(P, f"{tag}_rps", amean(rps(nb, na, cat), w), rps0, groups)

df = pd.DataFrame(out)
df.to_csv(Path(sys.argv[1]) if len(sys.argv) > 1 else S.FS / "results/rethink/r1_lag_pers_recal.csv", index=False)
pd.set_option("display.width", 200)
print(df.round(2).to_string(index=False))
