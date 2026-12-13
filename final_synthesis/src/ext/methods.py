"""확장 후보 기법. 한 발행분 x 한 리드의 격자 403개를 한꺼번에 처리한다.

기호: h[Y, n, G] 학습 과거재현 (연도 x 멤버), o[Y, G] 같은 기간 관측, f[M, G] 실예측 멤버.
     h̄_y = 연도별 멤버 평균, h̄ = 연도 평균, ō = 관측 평균, s_f² = 실예측 멤버 분산 (ddof 1).
모든 함수는 (V[K, G], P[K] 또는 [K, G])를 돌려준다. P 생략은 등가중.

M1   기온 x' = f + (ō - h̄),  강수 x' = max(f r, 0), r = ō / h̄  (h̄ < 0.1 mm이면 r = 1. 이번 자료에는 없다)
E1   퍼짐 스케일링. d_y = o_y - h̄_y,  v̂ = mean_y var_k(h_yk),  D̂ = var_y(d_y) - v̂/n  (E var(d) = D + v/n).
     실예측 평균의 오차 분산 = D + v_f/M (멤버 수 유한) + (D + v_h/n)/Y (편차 추정 오차).
     실예측 멤버 분산 v_f는 과거재현 v_h의 2~6배다(지연 앙상블). 그래서 D를 비율이 아닌 절대값으로 쓴다.
     퍼짐-오차 일치 E(o - x̄)² = D + v_f/M + (D + v_h/n)/Y = (1 + 1/M) s² v_f 가 되도록
         s² = (D̄ + v̄_f/M + (D̄ + v̄_h/n)/Y) / ((1 + 1/M) v̄_f)   (D̄, v̄는 격자 가중 영역 평균, D̄ >= 0).
     x'' = x̄' + s (x' - x̄').  강수는 보정 후 제곱근 공간에서 같은 계산을 하고 max(z, 0)²로 되돌린다 (근사).
E2   기온 혼합: a M1 + c C1 + (1 - a - c) C0. (a, c)는 과거 실예측으로 정한다 (10_ext_run.py).
E3   보정량 공간 평활: 기온 δ, 강수 r에 가우시안 커널 K_cc' = exp(-d²/(2 h²)) (육상 격자, 행 정규화).
     h ∈ {0, 25, 50, 100 km}은 과거재현 한 해 빼기(LOO) 제곱오차가 최소인 값. h = 0이면 M1과 같다.
E4   직전 발행분(7, 14일 전, 같은 체제)의 과거재현을 가중 exp(-Δd² / (2·7²)) (1, 0.61, 0.14)로 M1 적합에 포함.
     기온 δ = Σ w_k (ō_k - h̄_k) / Σ w_k,  강수 r = Σ w_k ō_k / Σ w_k h̄_k.
E5   분포형. 기온 N(x̄', σ²),  σ² = v̂_h (ρ' + (ρ' + 1/n)/Y) + s_f²/M  (D = ρ' v̂_h, 격자별).  ρ'는 과거재현 LOO 예측
         N(h̄_y + δ_(-y), v̂ (ρ' + 1/n) Y/(Y-1))   [오차 분산 (D + v/n)(1 + 1/(Y-1))]
     의 꼬리 가중 CRPS(twCRPS)를 최소로 하는 격자값. 강수는 제곱근 공간 정규 Z, X = max(Z, 0)²,
     Z의 평균은 E X가 M1 평균과 같도록 정한다. twCRPS: v(z) = min(z - a, 0) + max(z - b, 0),
     twCRPS = E|v(X) - v(y)| - ½ E|v(X) - v(X')|, a, b = 그 해를 뺀 학습 관측의 Hazen P10, P90.
     (그 해를 넣은 임계값은 채점 관측에 의존해 적정성이 깨진다. 합성 자료에서 ρ'를 1.6 대신 1.0으로 골랐다.)
E6   PIT 재보정. 기준 분포 = M1 멤버에 맞춘 정규(강수는 제곱근 공간 0 검열 정규).
     Ĝ = 과거 실예측 PIT의 경험분포 (같은 리드, 격자 풀링, 검증 끝난 발행분만), Q'(τ) = Q_base(Ĝ⁻¹(τ)).
E8   IDR. 공변량 = M1 앙상블 평균, 격자 표준화 후 풀링 (기온 (· - ō)/sd_o, 강수 ·/ō).
     문턱값 199개마다 1{o ≤ t}를 공변량에 대해 감소 등위회귀 (공변량은 같은 개수 구간으로 묶음), 공변량 사이 선형 보간.
E13  기온 SDM형: x'' = x̄' + (σ_o / σ_h)(x' - x̄'),  σ_o = sd_y(o_y), σ_h = sd(전체 과거재현 값).
QDM  Gemini M6과 같은 정의 (비교용).
"""
import numpy as np
from scipy.optimize import isotonic_regression
from scipy.special import ndtr, ndtri

from ext import dist

J_OUT = 1000
TAU_OUT = (np.arange(J_OUT) + 0.5) / J_OUT
Z_OUT = ndtri(TAU_OUT)
J_FIT = 100
Z_FIT = ndtri((np.arange(J_FIT) + 0.5) / J_FIT)
RHO_GRID = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8])
BANDWIDTHS = (0.0, 25.0, 50.0, 100.0)
PRCP_MIN = 0.1


# ------------------------------------------------------------------ M1
def m1_fit(h, o, var, wy=None):
    """δ (기온) 또는 r (강수) [G]. wy = 연도 가중 [Y] (E4)."""
    hb = h.mean(1)
    wy = np.ones(len(o)) if wy is None else np.asarray(wy, float)
    hm = wy @ hb / wy.sum(); om = wy @ o / wy.sum()
    if var == "t15m": return om - hm
    return np.where(hm < PRCP_MIN, 1.0, om / np.where(hm < PRCP_MIN, 1.0, hm))


def m1_apply(f, c, var):
    return f + c[None] if var == "t15m" else np.maximum(f * c[None], 0.0)


# ------------------------------------------------------------------ E1
def moments(d_years, h_years, w):
    """d_years[Y, G] = 관측 - 연도 앙상블 평균, h_years[Y, n, G]. 영역 가중 평균 D̄ (0 이상), v̄_h, n."""
    n = h_years.shape[1]
    v = h_years.var(1, ddof=1).mean(0)
    D = d_years.var(0, ddof=1) - v / n
    return max(0.0, float((w * D).sum() / w.sum())), float((w * v).sum() / w.sum()), n


def spread_factor(D, vh, vf, n, Y, M):
    """s² = (D + v_f/M + (D + v_h/n)/Y) / ((1 + 1/M) v_f).  실예측 퍼짐 v_f와 과거재현 퍼짐 v_h를 따로 둔다."""
    return np.sqrt((D + vf / M + (D + vh / n) / Y) / ((1 + 1 / M) * vf))


def e1(h, o, f, var, w):
    c = m1_fit(h, o, var); x = m1_apply(f, c, var); Y = len(o); M = f.shape[0]
    if var == "t15m":
        D, vh, n = moments(o - h.mean(1), h, w); zx = x
    else:
        z = np.sqrt(np.maximum(h * c[None, None], 0))
        D, vh, n = moments(np.sqrt(o) - z.mean(1), z, w); zx = np.sqrt(x)
    vf = float((w * zx.var(0, ddof=1)).sum() / w.sum())
    s = spread_factor(D, vh, vf, n, Y, M); m = zx.mean(0); out = m[None] + s * (zx - m[None])
    if var != "t15m": out = np.maximum(out, 0.0) ** 2
    return out, dict(D=D, vh=vh, vf=vf, s=s)


# ------------------------------------------------------------------ E3
def kernels(lat, lon):
    R = 6371.0
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    a = np.sin((la[:, None] - la[None]) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la[None]) * np.sin((lo[:, None] - lo[None]) / 2) ** 2
    d = 2 * R * np.arcsin(np.sqrt(np.minimum(a, 1)))
    out = {}
    for b in BANDWIDTHS:
        K = np.eye(len(lat)) if b == 0 else np.exp(-d ** 2 / (2 * b ** 2))
        out[b] = K / K.sum(1, keepdims=True)
    return out


def e3(h, o, f, var, w, K):
    """대역폭별 LOO 제곱오차 (격자 가중 평균)를 비교해 고른다."""
    Y = len(o); hb = h.mean(1)
    if var == "t15m":
        d = o - hb; dl = (d.sum(0)[None] - d) / (Y - 1)                 # δ_(-y) [Y, G]
        def loo(Kb): return ((d - dl @ Kb.T) ** 2 * w).sum() / (w.sum() * Y)
        full = d.mean(0)
    else:
        ol = (o.sum(0)[None] - o) / (Y - 1); hl = (hb.sum(0)[None] - hb) / (Y - 1)
        rl = np.where(hl < PRCP_MIN, 1.0, ol / np.where(hl < PRCP_MIN, 1.0, hl))
        def loo(Kb): return ((o - hb * (rl @ Kb.T)) ** 2 * w).sum() / (w.sum() * Y)
        full = m1_fit(h, o, var)
    err = {b: loo(K[b]) for b in BANDWIDTHS}
    b = min(err, key=err.get)
    return m1_apply(f, K[b] @ full, var), dict(bw=b)


# ------------------------------------------------------------------ E4
def e4(parts, f, var):
    """parts = [(h, o, 가중)] (현재 발행분 가중 1 포함)."""
    hs = np.concatenate([p[0].mean(1) for p in parts]); os_ = np.concatenate([p[1] for p in parts])
    wy = np.concatenate([np.full(len(p[1]), p[2]) for p in parts])
    hm = wy @ hs / wy.sum(); om = wy @ os_ / wy.sum()
    if var == "t15m": c = om - hm
    else: c = np.where(hm < PRCP_MIN, 1.0, om / np.where(hm < PRCP_MIN, 1.0, hm))
    return m1_apply(f, c, var), dict(n_nb=len(parts) - 1)


# ------------------------------------------------------------------ E5
def tw_crps_quant(X, y, a, b):
    """X[J, ...] 등가중 분위점(정렬), y, a, b [...]. 사슬 함수 v의 twCRPS."""
    vX = np.minimum(X - a, 0) + np.maximum(X - b, 0)
    vy = np.minimum(y - a, 0) + np.maximum(y - b, 0)
    J = X.shape[0]; coef = (2 * np.arange(1, J + 1) - 1 - J).reshape((J,) + (1,) * (X.ndim - 1))
    return np.abs(vX - vy).mean(0) - (vX * coef).sum(0) / J ** 2


def cens_sq_mean(mu, sig):
    """E[max(Z, 0)²], Z ~ N(mu, sig²) = (mu² + sig²) Φ(mu/sig) + mu sig φ(mu/sig)."""
    s = np.maximum(sig, 1e-12); t = mu / s
    return (mu ** 2 + s ** 2) * ndtr(t) + mu * s * np.exp(-t ** 2 / 2) / np.sqrt(2 * np.pi)


def solve_mu(target, sig, iters=60):
    """E[max(Z,0)²] = target 인 mu (mu에 대해 증가). target = 0이면 mu는 매우 작은 값."""
    lo = np.full(np.shape(target), -10.0) * np.maximum(sig, 1e-6) - 1.0
    hi = np.sqrt(np.maximum(target, 0)) + 1.0
    for _ in range(iters):
        mid = (lo + hi) / 2; up = cens_sq_mean(mid, sig) < target
        lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
    return (lo + hi) / 2


def loo_hazen(o, taus):
    """해마다 그 해를 뺀 나머지 관측의 Hazen 분위 [len(taus), Y, G]."""
    Y = len(o)
    return np.stack([dist.hazen(np.delete(o, y, 0), taus) for y in range(Y)], 1)


def e5(h, o, f, var, w):
    Y, n = h.shape[:2]; M = f.shape[0]
    c = m1_fit(h, o, var); x = m1_apply(f, c, var)
    a, b = loo_hazen(o, [0.1, 0.9])       # 채점하는 해의 관측이 임계값에 들어가면 twCRPS가 부적정해진다 (퍼짐을 작게 고른다)
    if var == "t15m":
        hb = h.mean(1); v = h.var(1, ddof=1).mean(0)
        d = o - hb; mu_h = hb + (d.sum(0)[None] - d) / (Y - 1)                       # [Y, G]
        def loss(rho):
            sg = np.sqrt(v * (rho + 1 / n) * Y / (Y - 1))
            X = mu_h[None] + sg[None, None] * Z_FIT[:, None, None]
            return (tw_crps_quant(X, o, a, b) * w).sum() / (w.sum() * Y)
        L = [loss(r) for r in RHO_GRID]; rho = float(RHO_GRID[int(np.argmin(L))])
        sig = np.sqrt(v * (rho + (rho + 1 / n) / Y) + x.var(0, ddof=1) / M)        # D = ρ' v_h, 실예측 평균의 표집 분산 s_f²/M
        V = x.mean(0)[None] + sig[None] * Z_OUT[:, None]
        return V, dict(rho=rho)
    hb = h.mean(1)
    ol = (o.sum(0)[None] - o) / (Y - 1); hl = (hb.sum(0)[None] - hb) / (Y - 1)
    rl = np.where(hl < PRCP_MIN, 1.0, ol / np.where(hl < PRCP_MIN, 1.0, hl))       # r_(-y) [Y, G]
    zh = np.sqrt(np.maximum(h * c[None, None], 0)); vz = zh.var(1, ddof=1).mean(0)
    target_h = rl * hb                                                             # LOO 보정 평균 [Y, G]
    def loss(rho):
        sg = np.broadcast_to(np.sqrt(vz * (rho + 1 / n) * Y / (Y - 1)), target_h.shape)
        mu = solve_mu(target_h, sg)
        X = np.maximum(mu[None] + sg[None] * Z_FIT[:, None, None], 0) ** 2
        return (tw_crps_quant(X, o, a, b) * w).sum() / (w.sum() * Y)
    L = [loss(r) for r in RHO_GRID]; rho = float(RHO_GRID[int(np.argmin(L))])
    sig = np.sqrt(vz * (rho + (rho + 1 / n) / Y) + np.sqrt(x).var(0, ddof=1) / M)
    mu = solve_mu(x.mean(0), sig)
    V = np.maximum(mu[None] + sig[None] * Z_OUT[:, None], 0) ** 2
    return V, dict(rho=rho)


# ------------------------------------------------------------------ E6
def gauss_base(x, var):
    """M1 멤버에 맞춘 기준 분포의 모수. 기온 (평균, 표준편차), 강수 제곱근 공간 (평균, 표준편차)."""
    if var == "t15m": return x.mean(0), np.maximum(x.std(0, ddof=1), 1e-6)
    z = np.sqrt(x); return z.mean(0), np.maximum(z.std(0, ddof=1), 1e-6)


def base_pit(x, y, var, rng):
    mu, s = gauss_base(x, var)
    if var == "t15m": return ndtr((y - mu) / s)
    u = ndtr((np.sqrt(y) - mu) / s); p0 = ndtr(-mu / s)
    return np.where(y <= 0, rng.random(y.shape) * p0, u)          # 0 강수는 검열 질량 안에서 무작위


def e6(x, var, ginv):
    """ginv[J_OUT] = Ĝ⁻¹(τ_j) (없으면 항등)."""
    mu, s = gauss_base(x, var)
    t = TAU_OUT if ginv is None else np.clip(ginv, 1e-6, 1 - 1e-6)
    V = mu[None] + s[None] * ndtri(t)[:, None]
    return (V if var == "t15m" else np.maximum(V, 0) ** 2), {}


# ------------------------------------------------------------------ E8
N_THR = 199; BIN = 50


def e8(h, o, f, var, x_m1):
    hb = h.mean(1); hm = hb.mean(0); om = o.mean(0)
    if var == "t15m":
        sd = o.std(0, ddof=1); xt = (hb - hm) / sd; yt = (o - om) / sd; xr = (f.mean(0) - hm) / sd; ok = sd > 0
    else:
        ok = om >= PRCP_MIN; den = np.where(hm < PRCP_MIN, 1.0, hm)
        xt = hb / den; yt = o / np.where(ok, om, 1.0); xr = f.mean(0) / den
    xt, yt = xt[:, ok].ravel(), yt[:, ok].ravel()
    lv = np.arange(1, N_THR + 1) / (N_THR + 1)
    thr = np.quantile(yt, lv, method="hazen")
    rep = np.quantile(yt, (np.arange(N_THR + 1) + 0.5) / (N_THR + 1), method="hazen")
    o_ = np.argsort(xt, kind="stable"); xs, ys = xt[o_], yt[o_]
    nb = max(1, len(xs) // BIN); edges = np.linspace(0, len(xs), nb + 1).astype(int)
    xb = np.array([xs[edges[i]:edges[i + 1]].mean() for i in range(nb)]); cnt = np.diff(edges).astype(float)
    Fx = np.empty((N_THR, len(xr)))
    for k, t in enumerate(thr):
        ind = ys <= t
        yb = np.add.reduceat(ind.astype(float), edges[:-1]) / cnt
        fit = isotonic_regression(yb, weights=cnt, increasing=False).x
        Fx[k] = np.interp(xr, xb, fit)
    Fx = np.maximum.accumulate(np.clip(Fx, 0, 1), axis=0)
    Fe = np.vstack([np.zeros((1, len(xr))), Fx, np.ones((1, len(xr)))])
    Pm = np.diff(Fe, axis=0)                                          # [200, G]
    if var == "t15m": V = om[None] + sd[None] * rep[:, None]
    else: V = np.maximum(om[None] * rep[:, None], 0.0)
    V = np.where(ok[None], V, np.broadcast_to(np.nan, V.shape))
    if not ok.all():                                                  # 표준화가 안 되는 격자는 M1 멤버
        K = max(V.shape[0], x_m1.shape[0]); Vf = np.zeros((K, V.shape[1])); Pf = np.zeros((K, V.shape[1]))
        Vf[:V.shape[0]] = np.nan_to_num(V); Pf[:Pm.shape[0]] = Pm
        bad = ~ok; Vf[:, bad] = 0; Pf[:, bad] = 0
        Vf[:x_m1.shape[0], bad] = x_m1[:, bad]; Pf[:x_m1.shape[0], bad] = 1 / x_m1.shape[0]
        return Vf, Pf, dict(n_bad=int(bad.sum()))
    return V, Pm, dict(n_bad=0)


# ------------------------------------------------------------------ E13
def e13(h, o, f, var):
    c = m1_fit(h, o, var); x = m1_apply(f, c, var)
    so = o.std(0, ddof=1); sh = h.reshape(-1, h.shape[-1]).std(0, ddof=1)
    m = x.mean(0)
    return m[None] + (so / sh)[None] * (x - m[None]), {}


# ------------------------------------------------------------------ QDM
def qdm(h, o, f, var):
    hf = h.reshape(-1, h.shape[-1]); M, G = f.shape
    hs = np.sort(hf, 0); os_ = np.sort(o, 0); ps = np.sort(f, 0)
    p_h = (np.arange(hs.shape[0]) + 0.5) / hs.shape[0]; p_o = (np.arange(os_.shape[0]) + 0.5) / os_.shape[0]
    p_p = (np.arange(M) + 0.5) / M
    out = np.empty((M, G))
    for g in range(G):
        fg = f[:, g]
        if hs[-1, g] - hs[0, g] < 1e-12:
            out[:, g] = fg + (os_[:, g].mean() - hs[:, g].mean()) if var == "t15m" else np.maximum(fg * os_[:, g].mean() / hs[:, g].mean(), 0)
            continue
        tau = np.interp(fg, ps[:, g], p_p) if ps[-1, g] - ps[0, g] > 1e-12 else np.full(M, 0.5)
        q_o = np.interp(tau, p_o, os_[:, g]); q_h = np.interp(tau, p_h, hs[:, g])
        if var == "t15m":
            out[:, g] = q_o + (fg - q_h)
        else:
            pdh = float(np.mean(hs[:, g] <= 0)); pdo = float(np.mean(os_[:, g] <= 0))
            rel = np.where(q_h > 0.1, np.clip(fg / np.maximum(q_h, 0.1), 0, 5), 1.0)
            pr = np.where(fg <= 0, 0.0, q_o * rel)
            if pdo > pdh: pr = np.where(tau <= pdo, 0.0, pr)
            out[:, g] = np.maximum(pr, 0)
    return out, {}
