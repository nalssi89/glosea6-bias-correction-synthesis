"""재검토 점검 5: 리드 가중 시차 결합을 멤버 수준에서 채점한다 (CRPS, 분위수 점수, 10–90% 적중률, Brier).

예측 분포 (발행 i, 리드 j) = 혼합분포  (1-α)·[이번 발행 멤버] + α·[같은 목표 기간을 예측한 이전 발행 멤버]
  lag1: 직전 발행 1회만.  lag3: 이전 발행 최대 3회(35일 이내)를 같은 비중으로.
  강수 주별은 최종 설정처럼 평년(1991–2020 30개)과 한 번 더 섞는다: (1-w)·[위 혼합] + w·평년. α와 w를 함께 고른다.
  base는 α=0 (강수 주별은 w만 고른다)으로 최종 설정과 같은 예측이다.
가중 선택 (인과): 발행 i, 리드 j에서 목표 종료일 + 7일 <= 발행일인 과거 사례의 영역 평균 공정 혼합 CRPS가 최소인 값.
  과거 사례 26회 미만이면 α=0, w=0.5 (최종 설정의 평년 혼합 규칙과 같다).
점수
  crps_fair  성분 안은 공정(M(M-1)), 성분 사이는 교차 평균인 혼합 CRPS (02_score.py, synth.mix_crps와 같은 규약)
  crps, qs05..qs95, hit, width, bs10..bs90  제공 분포 그대로의 점수 (ext/dist.score_all, 6.6절 확장 실험과 같은 정의)
판정 통계는 6.6절과 같다: CRPS 변화율, 꼬리 지수(QS05, QS95, BS10, BS90 변화율 평균), 적중률 간격 |h-0.8| 변화.

실행 (프로젝트 루트): gemini/.venv/bin/python final_synthesis/src/rethink/r5_lag_members.py
출력: final_synthesis/results/rethink/r5_cases.csv.gz (발행·리드·변형별 점수와 가중), r5_summary.csv (통계량, 90% 구간)
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import synth  # noqa: E402
from ext import data as D, dist  # noqa: E402

S2 = D.S2
OUT = synth.FS / "results/rethink"
AG = np.round(np.arange(0, 0.801, 0.05), 2)
WG = synth.WGRID
K = 5                      # 성분: 0 이번 발행, 1–3 이전 발행, 4 평년
VARIANTS = ("base", "lag1", "lag3")
TAIL = ["qs05", "qs95", "bs10", "bs90"]
METRICS = ["crps_fair", "crps", "qs05", "qs10", "qs50", "qs90", "qs95", "bs10", "bs33", "bs67", "bs90", "hit", "width"]


def fullsum(V):
    """Σ_i Σ_j |v_i - v_j| (열마다)."""
    m = V.shape[0]; s = np.sort(V, 0); coef = 2.0 * np.arange(1, m + 1) - m - 1
    return 2.0 * (s * coef[:, None]).sum(0)


def load(base, var, scale, init, O):
    d = xr.open_dataset(S2.SETS[base] / str(init) / f"ocp_{S2.FVAR[var]}_{scale}_{init}.nc")
    X = d.corrected_members.transpose("member", "lead", "latitude", "longitude").values[..., O.mask].astype(np.float64)
    X = X[~np.isnan(X).all((1, 2))]; assert np.isfinite(X).all(), (base, init)
    return X


def lag_groups(P):
    """G[i][j] = [(k, jj), ...] 같은 목표 기간을 예측한 이전 발행 (최근 순, 최대 3회, 35일 이내)."""
    G = []
    for i in range(P.n):
        row = []
        for j in range(len(P.leads)):
            g = []
            for k in range(i - 1, -1, -1):
                if (P.date[i] - P.date[k]).days > 35 or len(g) == 3: break
                jj = np.flatnonzero(P.start[k] == P.start[i, j])
                if len(jj): g.append((k, int(jj[0])))
            row.append(g)
        G.append(row)
    return G


def weights(variant, alpha, w, n_old):
    """성분 가중 [K]. 이전 발행이 없으면 α는 이번 발행으로 돌린다."""
    v = np.zeros(K)
    if variant == "lag1": n = min(n_old, 1)
    elif variant == "lag3": n = n_old
    else: n = 0
    a = alpha if n > 0 else 0.0
    v[0] = 1 - a
    for g in range(n): v[1 + g] = a / n
    return np.concatenate([v[:4] * (1 - w), [w]])


def mix_fair(wv, A, B, E):
    out = (wv * np.nan_to_num(A)).sum() - 0.5 * (wv ** 2 * np.nan_to_num(B)).sum()
    for k in range(K):
        for l in range(k + 1, K):
            if wv[k] > 0 and wv[l] > 0: out -= wv[k] * wv[l] * E[k, l]
    return out


def choose(P, T, nold, mix):
    """인과 가중 선택. T = (A[n,L,K], B[n,L,K], E[n,L,K,K]). 반환 {variant: (alpha[n,L], w[n,L])}."""
    A, B, E = T; L = len(P.leads)
    end = pd.to_datetime(P.end.astype(str).ravel(), format="%Y%m%d").values.reshape(P.end.shape)
    grid_w = WG if mix else np.array([0.0])
    res = {}
    for v in VARIANTS:
        grid_a = AG if v != "base" else np.array([0.0])
        al = np.zeros((P.n, L)); ww = np.full((P.n, L), 0.5 if mix else 0.0)
        for j in range(L):
            # 사례별 후보 점수 표 [n, na, nw]
            S = np.array([[[mix_fair(weights(v, a, w, nold[i, j]), A[i, j], B[i, j], E[i, j]) for w in grid_w] for a in grid_a] for i in range(P.n)])
            for i in range(P.n):
                past = end[:, j] + np.timedelta64(synth.DELAY, "D") <= P.date[i].to_datetime64()
                if past.sum() < synth.MIN_PAST: continue
                m = S[past].mean(0); ia, iw = np.unravel_index(np.argmin(m), m.shape)
                al[i, j] = grid_a[ia]; ww[i, j] = grid_w[iw]
        res[v] = (al, ww)
    return res


def leak_check(P, T, nold, mix, ch):
    """미래(마지막 40회) 사례의 점수를 바꿔도 그 이전 발행의 가중이 같아야 한다."""
    A, B, E = (x.copy() for x in T); cut = P.n - 40; rng = np.random.default_rng(0)
    A[cut:] *= rng.uniform(0.5, 1.5, A[cut:].shape)
    ch2 = choose(P, (A, B, E), nold, mix)
    for v in VARIANTS:
        for k in (0, 1):
            assert np.array_equal(ch[v][k][:cut], ch2[v][k][:cut]), ("누설", v)
    return True


def run(job):
    var, scale = job; p = f"{var}_{scale}"; sel = synth.selection()[p]; base = sel["base"]; mix = sel["mix"]
    P = synth.Product(var, scale, []); O = S2.Obs(); w = O.w; L = len(P.leads)
    am = lambda x: float((x * w).sum() / w.sum())
    G = lag_groups(P); nold = np.array([[len(G[i][j]) for j in range(L)] for i in range(P.n)])
    cache = {}

    def X(i):
        if i not in cache:
            cache[i] = load(base, var, scale, P.inits[i], O)
            for k in [k for k in cache if k < i - 6]: del cache[k]
        return cache[i]

    def comps(i, j):
        vs, ve = (pd.Timestamp(str(int(t))) for t in (P.start[i, j], P.end[i, j]))
        y = O.agg(var, vs, ve); c0, _ = O.clim(var, scale, vs, ve)
        cs = [X(i)[:, j]] + [X(k)[:, jj] for k, jj in G[i][j]]
        cs += [None] * (4 - len(cs)) + [c0]
        return y, c0, cs

    # 1단계: 혼합 CRPS 성분
    A = np.full((P.n, L, K), np.nan); B = np.full((P.n, L, K), np.nan); E = np.full((P.n, L, K, K), np.nan)
    for i in range(P.n):
        for j in range(L):
            y, c0, cs = comps(i, j)
            S = [None if c is None else fullsum(c) for c in cs]
            for k, c in enumerate(cs):
                if c is None: continue
                m = c.shape[0]; A[i, j, k] = am(np.abs(c - y).mean(0)); B[i, j, k] = am(S[k] / (m * (m - 1)))
                for l in range(k + 1, K):
                    if cs[l] is None: continue
                    n = cs[l].shape[0]
                    E[i, j, k, l] = am((fullsum(np.concatenate([c, cs[l]])) - S[k] - S[l]) / (2 * m * n))
    T = (A, B, E); ch = choose(P, T, nold, mix); leak_check(P, T, nold, mix, ch)

    # 2단계: 고른 가중의 분포를 그대로 채점
    rows = []
    for i in range(P.n):
        for j in range(L):
            y, c0, cs = comps(i, j)
            q = dist.hazen(c0, [0.1, 1 / 3, 2 / 3, 0.9]); thr = dict(p10=q[0], p33=q[1], p67=q[2], p90=q[3])
            for v in VARIANTS:
                a, ww = ch[v][0][i, j], ch[v][1][i, j]; wv = weights(v, a, ww, nold[i, j])
                V, Pp = dist.mixture([(wv[k], cs[k], dist.equal(cs[k])) for k in range(K) if cs[k] is not None])
                s = dist.score_all(V, Pp, y, thr)
                r = dict(init=int(P.inits[i]), lead=P.leads[j], variant=v, alpha=a, w_mix=ww, n_old=int(nold[i, j]),
                         crps_fair=float(mix_fair(wv, A[i, j], B[i, j], E[i, j])))
                r.update({k: am(s[k]) for k in METRICS if k != "crps_fair"})
                rows.append(r)
    return p, pd.DataFrame(rows)


def summarize(p, d):
    var, scale = p.split("_"); P = synth.Product(var, scale, [])
    arr = {v: {k: g.set_index(["init", "lead"])[k].unstack("lead").reindex(index=P.inits, columns=P.leads).values
               for k in METRICS + ["alpha", "w_mix"]} for v, g in d.groupby("variant")}
    F = arr["base"]; out = []
    # 기준(base)이 최종 설정과 같은지: 공정 CRPS를 02_score.py 사례 점수와 대조 (혼합 없는 상품)
    if var != "prcp" or scale != "week":
        sel = synth.selection()[p]; c = pd.read_csv(synth.CASES / f"{sel['base']}_{p}.csv.gz"); c = c[c.region == "all"]
        r = c.set_index(["init", "lead"])["crps"].unstack("lead").reindex(index=P.inits, columns=P.leads).values
        assert np.allclose(F["crps_fair"], r, rtol=1e-4, atol=1e-4), (p, np.abs(F["crps_fair"] - r).max())
    else:   # 강수 주별: base가 고른 평년 혼합 가중이 최종 설정(results/mix_weights.csv)과 같은지
        W = pd.read_csv(synth.FS / "results/mix_weights.csv"); W = W[W["product"] == p].set_index(["init", "lead"])["w"]
        r = W.unstack("lead").reindex(index=P.inits, columns=P.leads).values
        assert np.allclose(F["w_mix"], r), (p, "혼합 가중 불일치", np.abs(F["w_mix"] - r).max())
    for v in ("lag1", "lag3"):
        C = arr[v]
        for g in (synth.TOP[scale], synth.CORE[scale]):
            leads = synth.GROUPS[scale][g]
            rel = lambda k: (lambda mean: 100 * (mean(C[k], leads) / mean(F[k], leads) - 1))
            fns = {f"rel_{k}": rel(k) for k in ["crps_fair", "crps"] + TAIL}
            fns["tail"] = lambda mean: float(np.mean([fns[f"rel_{k}"](mean) for k in TAIL]))
            fns["gap"] = lambda mean: abs(mean(C["hit"], leads) - 0.8) - abs(mean(F["hit"], leads) - 0.8)
            for name, fn in fns.items():
                est, lo, hi, pv = synth.test(P, fn)
                out.append(dict(product=p, variant=v, group=g, stat=name, est=est, lo=lo, hi=hi, p=pv))
            mean = lambda V, ls: P.agg.mean(V, P.li(ls))
            out.append(dict(product=p, variant=v, group=g, stat="hit_base", est=mean(F["hit"], leads)))
            out.append(dict(product=p, variant=v, group=g, stat="hit_new", est=mean(C["hit"], leads)))
            out.append(dict(product=p, variant=v, group=g, stat="alpha_mean", est=float(np.mean(C["alpha"][:, P.li(leads)]))))
    return pd.DataFrame(out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(run, synth.PRODUCTS))
    pd.concat([d.assign(product=p) for p, d in res.items()]).to_csv(OUT / "r5_cases.csv.gz", index=False, float_format="%.6g")
    summ = pd.concat([summarize(p, d) for p, d in res.items()])
    summ.to_csv(OUT / "r5_summary.csv", index=False, float_format="%.5g")
    print(summ.round(3).to_string(index=False))
