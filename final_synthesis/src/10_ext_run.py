"""확장 기법 실험 실행 (config/ext_rule.yaml, 실험 B: 실예측 230회).

사용 (프로젝트 루트에서):  gemini/.venv/bin/python final_synthesis/src/10_ext_run.py [var_scale ...] [--check]
출력  final_synthesis/results/ext/cases_<var>_<scale>.csv.gz   발행분 x 리드 x 기법의 영역 평균 점수
      final_synthesis/results/ext/weights_<var>_<scale>.csv.gz 인과 가중 (E2 성분 가중, 강수 주별 평년 혼합 가중)
      final_synthesis/results/ext/diag_<var>_<scale>.csv.gz    기법별 적합값 (ρ, s, 대역폭 등)

세 단계. 모두 발행분별로 병렬 처리하고, 과거 의존 값은 단계 사이에서 발행 순서대로 정한다.
  A  M1 기준 분포의 격자 PIT (E6), 기온 3성분 혼합 항 (E2)
  B  모든 후보 분포의 점수와 평년 혼합 항
  C  강수 주별만: 후보마다 인과 혼합 가중으로 평년과 섞은 분포의 점수
인과 규칙 (최종 설정과 같다): 발행일 i의 가중·재보정에는 목표 종료일 + 7일 <= 발행일인 과거 발행분만 쓰고, 26회 미만이면 기본값.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ext import data as D, dist, methods as X   # noqa: E402
import synth                                    # noqa: E402

OUT = synth.FS / "results/ext"
MEMBER = {"M1", "E1", "E3", "E4", "E13", "QDM"}          # 교환 가능한 멤버형 (혼합 가중 적합에 공정 b)
TEMP_ONLY = {"E2", "E13"}
WG = synth.WGRID; DELAY, MIN_PAST = synth.DELAY, synth.MIN_PAST
SIMPLEX = [(a, c) for a in WG for c in WG if a + c <= 1 + 1e-9]
W_ = {}


def init_worker(var, scale):
    p = D.ProductData(var, scale); W_["pd"] = p
    O = p.O; W_["K"] = X.kernels(O.lat2d[O.mask], O.lon2d[O.mask]); W_["w"] = O.w


def am(v):
    w = W_["w"]; return float((v * w).sum() / w.sum())


def load(init):
    p = W_["pd"]; H, o, years = p.hindcast(init); R = p.realtime(init)
    nb = []
    for n, d in p.neighbours(init):
        Hn, on, _ = p.hindcast(n); nb.append((n, d, Hn, on))
    return H, o, R, nb


def nb_parts(init, l, H, o, nb):
    p = W_["pd"]; parts = [(H[:, :, l], o[:, l], 1.0)]
    for n, d, Hn, on in nb:
        if p.scale == "week": ln = l
        else:
            vs = p.pf[(init, l)][0]; m = [k for k in range(p.L) if p.pf[(n, k)][0] == vs]
            if not m: continue
            ln = m[0]
        parts.append((Hn[:, :, ln], on[:, ln], float(np.exp(-d ** 2 / (2 * 7.0 ** 2)))))
    return parts


def distributions(init, l, H, o, R, nb, var, ginv=None, e2w=None):
    """리드 l의 후보 분포 {이름: (V, P, diag)}."""
    h, ol, f = H[:, :, l], o[:, l], R["F"][:, l]; w = W_["w"]
    f = f[np.isfinite(f).all(1)]
    c = X.m1_fit(h, ol, var); x = X.m1_apply(f, c, var); out = {"M1": (x, None, {})}
    V, d = X.e1(h, ol, f, var, w); out["E1"] = (V, None, d)
    if var == "t15m" and e2w is not None:
        a, cc = e2w; parts = [(a, x, dist.equal(x)), (cc, R["c1"][:, l], dist.equal(R["c1"][:, l])),
                              (1 - a - cc, R["c0"][:, l], dist.equal(R["c0"][:, l]))]
        V, P = dist.mixture(parts); out["E2"] = (V, P, dict(a=a, c=cc))
    V, d = X.e3(h, ol, f, var, w, W_["K"]); out["E3"] = (V, None, d)
    V, d = X.e4(nb_parts(init, l, H, o, nb), f, var); out["E4"] = (V, None, d)
    V, d = X.e5(h, ol, f, var, w); out["E5"] = (V, None, d)
    V, d = X.e6(x, var, ginv); out["E6"] = (V, None, dict(recal=ginv is not None))
    V, P, d = X.e8(h, ol, f, var, x); out["E8"] = (V, P, d)
    if var == "t15m": V, d = X.e13(h, ol, f, var); out["E13"] = (V, None, d)
    V, d = X.qdm(h, ol, f, var); out["QDM"] = (V, None, d)
    return out


def thresholds(c0):
    q = dist.hazen(c0, [0.1, 1 / 3, 2 / 3, 0.9]); return dict(p10=q[0], p33=q[1], p67=q[2], p90=q[3])


# ------------------------------------------------------------------ 단계 A
def stage_a(init):
    p = W_["pd"]; var = p.var
    H, o, R, nb = load(init); L = p.L; G = H.shape[-1]
    pit = np.empty((L, G), np.float32); terms = []
    for l in range(L):
        f = R["F"][:, l]; f = f[np.isfinite(f).all(1)]
        x = X.m1_apply(f, X.m1_fit(H[:, :, l], o[:, l], var), var); y = R["y"][l]
        rng = np.random.default_rng(int(init) * 10 + l)
        pit[l] = X.base_pit(x, y, var, rng)
        c0, c1 = R["c0"][:, l], R["c1"][:, l]
        terms.append(dict(a=am(np.abs(x - y).mean(0)), b=am(dist.pairmean_fair(x)), a0=am(np.abs(c0 - y).mean(0)),
                          b0=am(dist.pairmean_fair(c0)), a1=am(np.abs(c1 - y).mean(0)), b1=am(dist.pairmean_fair(c1)),
                          e0=am(dist.cross_term(x, dist.equal(x), c0)), e1=am(dist.cross_term(x, dist.equal(x), c1)),
                          e01=am(dist.cross_term(c0, dist.equal(c0), c1)),
                          end=pd.Timestamp(p.pf[(init, l)][1]).strftime("%Y%m%d")))
    return init, pit, terms


def past_masks(inits, ends):
    """past[i, j, k]: 발행분 k의 리드 j가 발행분 i 시점에 검증이 끝났는가."""
    d = pd.to_datetime(pd.Series(inits), format="%Y%m%d").values
    e = pd.to_datetime(pd.Series(ends.ravel()), format="%Y%m%d").values.reshape(ends.shape)
    return (e[None, :, :] + np.timedelta64(DELAY, "D") <= d[:, None, None]).transpose(0, 2, 1)


# ------------------------------------------------------------------ 단계 B, C
def score_rows(init, l, name, V, P, y, thr, diag, extra=None, fair=None):
    P = dist.equal(V) if P is None else P
    s = dist.score_all(V, P, y, thr)
    r = dict(init=int(init), lead=l, method=name, **{k: am(v) for k, v in s.items() if k != "mean"},
             err=am(s["mean"] - y))
    if fair is not None: r["crps_fair"] = am(fair)
    r.update({f"d_{k}": v for k, v in diag.items()}); r.update(extra or {})
    return r


def stage_b(args):
    init, ginv, e2w, mixw = args          # ginv[L] (J_OUT 또는 None), e2w[L] (a, c), mixw: None 또는 {방법: [L]}
    p = W_["pd"]; var = p.var
    H, o, R, nb = load(init); rows, mterms = [], []
    for l in range(p.L):
        y = R["y"][l]; c0 = R["c0"][:, l]; thr = thresholds(c0)
        ds = distributions(init, l, H, o, R, nb, var, ginv[l], e2w[l] if e2w is not None else None)
        for name, (V, P, diag) in ds.items():
            Pq = dist.equal(V) if P is None else np.broadcast_to(P, V.shape)
            if mixw is None:
                fair = (np.abs(V - y).mean(0) - dist.pairmean_fair(V) / 2) if name in MEMBER else None
                rows.append(score_rows(init, l, name, V, Pq, y, thr, diag, fair=fair))
                if p.var == "prcp" and p.scale == "week":
                    Vs, Ps = dist.sort_wsample(V, Pq)
                    b = dist.pairmean_fair(V) if name in MEMBER else dist.pair_term(Vs, Ps)
                    mterms.append(dict(init=int(init), lead=l, method=name, a=am(dist.abs_term(V, Pq, y)), b=am(b),
                                       e0=am(dist.cross_term(V, Pq, c0)), a0=am(np.abs(c0 - y).mean(0)), b0=am(dist.pairmean_fair(c0))))
            else:
                w = float(mixw[name][l])
                Vm, Pm = dist.mixture([(1 - w, V, Pq), (w, c0, dist.equal(c0))])
                rows.append(score_rows(init, l, name, Vm, Pm, y, thr, diag, extra=dict(w_mix=w)))
    return rows, mterms


def causal_choice(G, past, default_idx):
    """G[n, L, ncand] 과거 평균 최소 후보의 번호 [n, L]."""
    n, L, _ = G.shape; idx = np.full((n, L), default_idx)
    for i in range(n):
        for j in range(L):
            k = past[i, j]
            if k.sum() >= MIN_PAST: idx[i, j] = int(G[k, j].mean(0).argmin())
    return idx


def run(var, scale, workers=8):
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    p0 = D.ProductData(var, scale); inits = p0.inits; n, L = len(inits), p0.L
    ex = ProcessPoolExecutor(workers, initializer=init_worker, initargs=(var, scale))
    # A
    A = sorted(ex.map(stage_a, inits, chunksize=2), key=lambda r: r[0])
    pit = np.stack([a[1] for a in A]); T = {k: np.array([[t[k] for t in a[2]] for a in A]) for k in A[0][2][0]}
    past = past_masks(inits, T["end"])
    print(var, scale, "A", round(time.time() - t0), "s", flush=True)
    # E6: 과거 PIT의 Hazen 분위
    ginv = []
    for i in range(n):
        g = []
        for j in range(L):
            k = past[i, j]
            g.append(None if k.sum() < MIN_PAST else np.quantile(pit[k, j].ravel(), X.TAU_OUT, method="hazen"))
        ginv.append(g)
    # E2: 단체 격자
    e2w = None; wrows = []
    if var == "t15m":
        A_ = [T["a"], T["a1"], T["a0"]]; B_ = [T["b"], T["b1"], T["b0"]]; E_ = {(0, 1): T["e1"], (0, 2): T["e0"], (1, 2): T["e01"]}
        Gs = np.stack([dist.mix_crps_terms(np.array([a, c, 1 - a - c]), A_, B_, E_) for a, c in SIMPLEX], -1)
        idx = causal_choice(Gs, past, SIMPLEX.index((1.0, 0.0)))
        e2w = [[SIMPLEX[idx[i, j]] for j in range(L)] for i in range(n)]
        wrows += [dict(init=int(inits[i]), lead=j, kind="E2", a=e2w[i][j][0], c=e2w[i][j][1]) for i in range(n) for j in range(L)]
    # B
    jobs = [(inits[i], ginv[i], e2w[i] if e2w else None, None) for i in range(n)]
    rows, mterms = [], []
    for r, m in ex.map(stage_b, jobs, chunksize=2): rows += r; mterms += m
    print(var, scale, "B", round(time.time() - t0), "s", flush=True)
    # C (강수 주별)
    if var == "prcp" and scale == "week":
        mt = pd.DataFrame(mterms); mixw = {}
        for name, g in mt.groupby("method"):
            g = g.set_index(["init", "lead"]).sort_index()
            arr = {k: g[k].values.reshape(n, L) for k in ("a", "b", "e0", "a0", "b0")}
            Gm = np.stack([synth.mix_crps(w, arr["a"], arr["b"], arr["e0"], arr["a0"], arr["b0"]) for w in WG], -1)
            mixw[name] = WG[causal_choice(Gm, past, int(np.argmin(np.abs(WG - 0.5))))]
            wrows += [dict(init=int(inits[i]), lead=j, kind=f"mix_{name}", w=mixw[name][i, j]) for i in range(n) for j in range(L)]
        ref = pd.read_csv(synth.FS / "results/mix_weights.csv"); ref = ref[ref["product"] == "prcp_week"]
        mine = pd.DataFrame(dict(init=np.repeat(np.array(inits, int), L), lead=[f"W{j + 1:02d}" for j in range(L)] * n, w=mixw["M1"].ravel()))
        chk = ref.merge(mine, on=["init", "lead"])
        assert len(chk) == n * L and np.allclose(chk.w_x, chk.w_y), "M1 혼합 가중이 최종 설정(mix_weights.csv)과 다르다"
        print("prcp_week M1 혼합 가중 = mix_weights.csv (", len(chk), "개 일치)", flush=True)
        jobs = [(inits[i], ginv[i], None, {k: v[i] for k, v in mixw.items()}) for i in range(n)]
        nomix = [r for r in rows if r["method"] == "M1"]
        for r in nomix: r["method"] = "M1_nomix"
        rows = nomix
        for r, _ in ex.map(stage_b, jobs, chunksize=2): rows += r
        print(var, scale, "C", round(time.time() - t0), "s", flush=True)
    ex.shutdown()
    df = pd.DataFrame(rows); df["lead"] = [f"{'W' if scale == 'week' else 'M'}{j + 1:02d}" for j in df["lead"]]
    dcols = [c for c in df.columns if c.startswith("d_")]
    df.drop(columns=dcols).to_csv(OUT / f"cases_{var}_{scale}.csv.gz", index=False, float_format="%.6g")
    df[["init", "lead", "method"] + dcols].to_csv(OUT / f"diag_{var}_{scale}.csv.gz", index=False)
    if wrows: pd.DataFrame(wrows).to_csv(OUT / f"weights_{var}_{scale}.csv.gz", index=False)
    print(var, scale, "done", len(df), "rows", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for v, s in synth.PRODUCTS:
        if not args or f"{v}_{s}" in args: run(v, s)
