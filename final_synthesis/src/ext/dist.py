"""가중 표본 분포와 점수.

모든 예측 분포를 격자별 가중 표본으로 나타낸다: 값 V[K, G], 확률 P[K, G] (각 열의 합 1).
멤버형은 P = 1/M, 분포형은 τ_j = (j - 0.5)/J 분위점에 P = 1/J, 혼합분포는 성분 가중 x 성분 내부 확률이다.

분위수 (가중 Hazen):  정렬한 값 v_(i)의 누적확률 C_i, 위치 P_i = C_i - p_i/2.
    Q(τ) = (P_i, v_(i))를 선형 보간, τ < P_1 이면 v_(1), τ > P_K 이면 v_(K).
    등가중이면 P_i = (i - 0.5)/K 이고 numpy method="hazen"과 같다.
CRPS (분포 그대로):  Σ p_i |v_i - y| - ½ Σ_i Σ_j p_i p_j |v_i - v_j|.
    정렬하면 Σ_i Σ_j p_i p_j |v_i - v_j| = 2 Σ_i p_i v_(i) (2C_i - p_i - 1).
    (v_(i)에 대해 아래쪽 질량 C_i - p_i, 위쪽 질량 1 - C_i: Σ_j p_j |v_i - v_j| 의 v_i 계수가 (C_i - p_i) - (1 - C_i).)
공정 CRPS (교환 가능한 M 멤버):  E|X - y| - ½ E|X - X'|, 두 번째 항은 서로 다른 멤버 쌍 평균 (M(M-1)로 나눔).
"""
import numpy as np


def sort_wsample(V, P):
    """열마다 값을 정렬하고 확률을 같이 옮긴다."""
    o = np.argsort(V, 0, kind="stable")
    return np.take_along_axis(V, o, 0), np.take_along_axis(np.broadcast_to(P, V.shape), o, 0)


def quantiles(Vs, Ps, taus):
    """정렬된 가중 표본의 Hazen 분위수 [len(taus), G]. 같은 값이 여러 개여도 위치가 단조라 문제없다."""
    C = np.cumsum(Ps, 0); pos = C - Ps / 2
    K, G = Vs.shape; out = np.empty((len(taus), G))
    for t, tau in enumerate(taus):
        k = (pos < tau).sum(0)                       # pos[k-1] < tau <= pos[k]
        lo = np.clip(k - 1, 0, K - 1); hi = np.clip(k, 0, K - 1)
        g = np.arange(G)
        p0, p1 = pos[lo, g], pos[hi, g]; v0, v1 = Vs[lo, g], Vs[hi, g]
        f = np.where(p1 > p0, (tau - p0) / np.where(p1 > p0, p1 - p0, 1.0), 0.0)
        f = np.clip(f, 0.0, 1.0)
        out[t] = v0 + f * (v1 - v0)                  # k=0: lo=hi=0 -> v_(1),  k=K: lo=hi=K-1 -> v_(K)
    return out


def pair_term(Vs, Ps):
    """Σ_i Σ_j p_i p_j |v_i - v_j| (정렬된 입력)."""
    C = np.cumsum(Ps, 0)
    return 2.0 * (Ps * Vs * (2 * C - Ps - 1)).sum(0)


def abs_term(V, P, y):
    return (P * np.abs(V - y[None])).sum(0)


def crps(Vs, Ps, y):
    return abs_term(Vs, Ps, y) - 0.5 * pair_term(Vs, Ps)


def pairmean_fair(X):
    """교환 가능한 멤버 X[M, G]의 E|X - X'| 공정 추정 (서로 다른 두 멤버)."""
    m = X.shape[0]; xs = np.sort(X, 0); coef = 2.0 * np.arange(1, m + 1) - m - 1
    return 2.0 * (xs * coef[:, None]).sum(0) / (m * (m - 1))


def cross_term(V, P, C, Q=None):
    """E|X - Z|, X ~ (V, P), Z ~ (C, Q). Q 없으면 등가중."""
    Q = np.full(C.shape, 1.0 / C.shape[0]) if Q is None else np.broadcast_to(Q, C.shape)
    P = np.broadcast_to(P, V.shape)
    out = np.zeros(V.shape[1])
    for k in range(C.shape[0]):
        out += Q[k] * (P * np.abs(V - C[k][None])).sum(0)
    return out


def qs(q, y, tau):
    """분위수 점수 (pinball): (1{y < q} - τ)(q - y). 0 이상, 작을수록 좋다."""
    return ((y < q).astype(float) - tau) * (q - y)


def prob_below(V, P, t):
    return (np.broadcast_to(P, V.shape) * (V < t[None])).sum(0)


def prob_above(V, P, t):
    return (np.broadcast_to(P, V.shape) * (V > t[None])).sum(0)


def hazen(X, taus):
    """등가중 표본의 Hazen 분위 (기준 임계값용)."""
    return np.quantile(X, taus, axis=0, method="hazen")


def mixture(parts):
    """parts = [(가중, V, P)]. 가중 0인 성분은 뺀다. 반환 V, P (정렬 안 됨)."""
    Vs, Ps = [], []
    for w, V, P in parts:
        if w <= 0: continue
        Vs.append(V); Ps.append(w * np.broadcast_to(P, V.shape))
    return np.concatenate(Vs, 0), np.concatenate(Ps, 0)


def equal(V):
    return np.full(V.shape, 1.0 / V.shape[0])


def mix_crps_terms(w, A, B, E):
    """혼합분포 Σ w_k F_k 의 CRPS = Σ w_k A_k - ½ Σ_k Σ_l w_k w_l E_kl  (E_kk = B_k).
    A[k] = E|X_k - y|, B[k] = E|X_k - X_k'|, E[(k, l)] = E|X_k - X_l| (k < l). w는 마지막 축이 성분인 배열."""
    w = np.asarray(w, float); K = w.shape[-1]
    out = sum(w[..., k] * A[k] for k in range(K))
    pair = sum(w[..., k] ** 2 * B[k] for k in range(K))
    for (k, l), e in E.items():
        pair = pair + 2 * w[..., k] * w[..., l] * e
    return out - 0.5 * pair


def score_all(V, P, y, thr, taus=(0.05, 0.10, 0.50, 0.90, 0.95)):
    """제공 분포의 격자별 점수. thr = dict(p10, p33, p67, p90) 평년 임계값 [G]."""
    Vs, Ps = sort_wsample(V, P)
    q = quantiles(Vs, Ps, list(taus) + [0.10, 0.90])
    out = {"crps": crps(Vs, Ps, y)}
    for t, tau in enumerate(taus):
        out[f"qs{int(round(tau * 100)):02d}"] = qs(q[t], y, tau)
    lo, hi = q[-2], q[-1]
    out["hit"] = ((y >= lo) & (y <= hi)).astype(float)
    out["width"] = hi - lo
    for k, t, below in (("bs10", thr["p10"], True), ("bs33", thr["p33"], True), ("bs67", thr["p67"], False), ("bs90", thr["p90"], False)):
        if below:
            p = prob_below(Vs, Ps, t); o = (y < t).astype(float)
        else:
            p = prob_above(Vs, Ps, t); o = (y > t).astype(float)
        out[k] = (p - o) ** 2
    out["mean"] = (Vs * Ps).sum(0)
    return out
