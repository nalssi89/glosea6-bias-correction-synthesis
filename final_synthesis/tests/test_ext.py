"""확장 실험(ext/)의 수식 시험. 자료 없이 합성 자료로 확인한다.

실행 (프로젝트 루트에서):  gemini/.venv/bin/python -m pytest final_synthesis/tests/test_ext.py -q
"""
import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import norm

from ext import dist, methods as X

RNG = np.random.default_rng(0)


def brute_crps(v, p, y):
    return (p * np.abs(v - y)).sum() - 0.5 * (p[:, None] * p[None] * np.abs(v[:, None] - v[None])).sum()


def test_hazen_quantile_equal_weights_matches_numpy():
    V = RNG.normal(size=(37, 5)); Vs, Ps = dist.sort_wsample(V, dist.equal(V))
    taus = [0.001, 0.05, 0.1, 0.33, 0.5, 0.9, 0.95, 0.999]
    assert np.allclose(dist.quantiles(Vs, Ps, taus), np.quantile(V, taus, axis=0, method="hazen"))


def test_weighted_quantile_and_crps_equal_duplicated_sample():
    v = RNG.normal(size=(6, 1)); p = np.array([2, 1, 1, 3, 1, 2], float)[:, None] / 10
    dup = np.repeat(v[:, 0], (p[:, 0] * 10).astype(int))[:, None]
    y = np.array([0.3])
    Vs, Ps = dist.sort_wsample(v, p); Ds, Dp = dist.sort_wsample(dup, dist.equal(dup))
    assert np.allclose(dist.crps(Vs, Ps, y), dist.crps(Ds, Dp, y))
    assert np.allclose(dist.crps(Vs, Ps, y), brute_crps(v[:, 0], p[:, 0], 0.3))
    # 가중 Hazen은 중복 표본의 Hazen과 같지 않다 (같은 값 묶음이 한 점) -> 값 범위 안, 단조만 확인
    q = dist.quantiles(Vs, Ps, np.linspace(0.01, 0.99, 50))[:, 0]
    assert np.all(np.diff(q) >= -1e-12) and q.min() >= v.min() and q.max() <= v.max()


def test_pair_term_equal_weights_is_empirical_pairmean():
    V = RNG.normal(size=(24, 7)); Vs, Ps = dist.sort_wsample(V, dist.equal(V)); m = 24
    assert np.allclose(dist.pair_term(Vs, Ps), dist.pairmean_fair(V) * (m - 1) / m)


def test_mixture_crps_terms_match_direct_mixture():
    G = 4; ens = RNG.normal(1, 1, (20, G)); c0 = RNG.normal(0, 1.5, (30, G)); c1 = c0 + 0.4; y = RNG.normal(size=G)
    w = np.array([0.5, 0.3, 0.2])
    V, P = dist.mixture([(w[0], ens, dist.equal(ens)), (w[1], c1, dist.equal(c1)), (w[2], c0, dist.equal(c0))])
    Vs, Ps = dist.sort_wsample(V, P); direct = dist.crps(Vs, Ps, y)
    def emp_pair(Z): Zs, Zp = dist.sort_wsample(Z, dist.equal(Z)); return dist.pair_term(Zs, Zp)
    A = [np.abs(Z - y).mean(0) for Z in (ens, c1, c0)]; B = [emp_pair(Z) for Z in (ens, c1, c0)]
    cx = lambda U, Z: dist.cross_term(U, dist.equal(U), Z)
    E = {(0, 1): cx(ens, c1), (0, 2): cx(ens, c0), (1, 2): cx(c1, c0)}
    assert np.allclose(dist.mix_crps_terms(w, A, B, E), direct)


def test_two_component_mix_matches_synth_formula():
    import synth
    a, b, e, ac, bc, w = 1.0, 0.8, 1.3, 1.1, 1.2, 0.35
    assert np.isclose(synth.mix_crps(w, a, b, e, ac, bc), dist.mix_crps_terms(np.array([1 - w, w]), [a, ac], [b, bc], {(0, 1): e}))


def test_normal_quantile_grid_crps_close_to_closed_form():
    mu, s, y = 0.3, 1.7, np.array([1.1, -2.0, 4.0])
    V = (mu + s * X.Z_OUT)[:, None].repeat(3, 1); Vs, Ps = dist.sort_wsample(V, dist.equal(V))
    z = (y - mu) / s; exact = s * (z * (2 * ndtr(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    assert np.allclose(dist.crps(Vs, Ps, y), exact, atol=2e-3 * s)


def test_tw_crps_matches_weighted_integral():
    mu, s, a, b = 0.2, 1.3, -0.8, 1.1
    Z = mu + s * X.ndtri((np.arange(4000) + 0.5) / 4000)
    t = np.linspace(-12, 12, 200001); dt = t[1] - t[0]; wt = ((t < a) | (t > b)).astype(float)
    for y in (-2.5, 0.0, 0.9, 3.0):
        num = ((norm.cdf(t, mu, s) - (y <= t)) ** 2 * wt).sum() * dt
        got = X.tw_crps_quant(Z[:, None], np.array([y]), np.array([a]), np.array([b]))[0]
        assert abs(got - num) < 2e-3, (y, got, num)


def test_censored_square_mean_and_solver():
    mu, s = np.array([-0.5, 0.3, 2.0]), np.array([1.0, 0.7, 0.4])
    mc = (np.maximum(mu[None] + s[None] * RNG.standard_normal((400000, 1)), 0) ** 2).mean(0)
    assert np.allclose(X.cens_sq_mean(mu, s), mc, rtol=1e-2)
    assert np.allclose(X.solve_mu(X.cens_sq_mean(mu, s), s), mu, atol=1e-6)


def synth_case(G=3000, Y=24, n=7, M=40, D=0.8, v=0.5, bias=1.5, sig=1.0, vf=None):
    """o_y = μ_y + ε (분산 D), 멤버 = μ_y + bias + η (분산 v). μ_y ~ N(0, sig²)는 예측 가능한 신호."""
    mu = RNG.normal(0, sig, (Y + 1, G))
    o = mu + RNG.normal(0, np.sqrt(D), (Y + 1, G))
    h = mu[:Y, None] + bias + RNG.normal(0, np.sqrt(v), (Y, n, G))
    f = mu[Y][None] + bias + RNG.normal(0, np.sqrt(v if vf is None else vf), (M, G))
    return h, o[:Y], f, o[Y]


def test_e1_spread_scaling_is_reliable_on_synthetic_data():
    h, o, f, y = synth_case(); w = np.ones(h.shape[-1])
    V, d = X.e1(h, o, f, "t15m", w)
    M = f.shape[0]; err2 = ((V.mean(0) - y) ** 2).mean(); spread = ((1 + 1 / M) * V.var(0, ddof=1)).mean()
    assert abs(d["D"] - 0.8) < 0.08
    assert abs(err2 / spread - 1) < 0.08, (err2, spread)
    x = X.m1_apply(f, X.m1_fit(h, o, "t15m"), "t15m")      # 보정 전에는 퍼짐이 모자라다
    assert ((x.mean(0) - y) ** 2).mean() / ((1 + 1 / M) * x.var(0, ddof=1)).mean() > 1.4   # 이론값 (D + v/M + (D + v/n)/Y) / ((1 + 1/M) v) = 1.65


def test_e1_reliable_when_realtime_spread_differs():
    """실예측 퍼짐이 과거재현의 3배인 경우 (실자료는 2~6배). D를 절대값으로 써야 맞는다."""
    h, o, f, y = synth_case(vf=1.5); w = np.ones(h.shape[-1])
    V, d = X.e1(h, o, f, "t15m", w); M = f.shape[0]
    assert abs(((V.mean(0) - y) ** 2).mean() / ((1 + 1 / M) * V.var(0, ddof=1)).mean() - 1) < 0.08
    V5, d5 = X.e5(h, o, f, "t15m", w)
    assert 0.9 < np.sqrt(((V5.mean(0) - y) ** 2).mean() / (V5.std(0) ** 2).mean()) < 1.1


def test_e5_temperature_spread_matches_moment_target():
    h, o, f, y = synth_case(G=1500); w = np.ones(h.shape[-1])
    V, d = X.e5(h, o, f, "t15m", w)
    assert d["rho"] in (1.5, 2.0)                       # 참값 D/v = 1.6 (임계값을 그 해를 빼고 정해야 맞게 고른다)
    sd = V.std(0); err = V.mean(0) - y
    assert 0.8 < np.sqrt((err ** 2).mean()) / np.sqrt((sd ** 2).mean()) < 1.2


def test_e3_zero_bandwidth_and_e4_without_neighbours_equal_m1():
    h, o, f, y = synth_case(G=50); w = np.ones(50)
    lat = np.linspace(33, 38, 50); lon = np.linspace(125, 129, 50)
    K = X.kernels(lat, lon); x = X.m1_apply(f, X.m1_fit(h, o, "t15m"), "t15m")
    assert np.allclose(K[0.0] @ X.m1_fit(h, o, "t15m"), X.m1_fit(h, o, "t15m"))
    assert np.allclose(X.e4([(h, o, 1.0)], f, "t15m")[0], x)
    assert all(np.allclose(K[b].sum(1), 1) for b in K)


def test_e4_weighting_formula():
    h1, o1, f, _ = synth_case(G=5); h2, o2, _, _ = synth_case(G=5)
    V, _ = X.e4([(h1, o1, 1.0), (h2, o2, 0.6)], f, "t15m")
    d = (1.0 * (o1.mean(0) - h1.mean((0, 1))) + 0.6 * (o2.mean(0) - h2.mean((0, 1)))) / 1.6
    assert np.allclose(V, f + d)


def test_pit_recalibration_identity_and_direction():
    x = RNG.normal(0, 1, (40, 6))
    V0, _ = X.e6(x, "t15m", None); V1, _ = X.e6(x, "t15m", X.TAU_OUT.copy())
    assert np.allclose(V0, V1)
    pits = ndtr(RNG.normal(0, 2, 20000))            # 과거 관측이 퍼짐보다 넓게 흩어짐 -> 재보정 분포가 넓어져야 한다
    g = np.quantile(pits, X.TAU_OUT, method="hazen"); V2, _ = X.e6(x, "t15m", g)
    assert np.all(V2.std(0) > V0.std(0) * 1.5)


def test_idr_masses_and_stochastic_order():
    h, o, f, y = synth_case(G=400)
    x = X.m1_apply(f, X.m1_fit(h, o, "t15m"), "t15m")
    V, P, d = X.e8(h, o, f, "t15m", x)
    assert np.all(P >= -1e-12) and np.allclose(P.sum(0), 1) and d["n_bad"] == 0
    m = (V * P).sum(0); xr = (f.mean(0) - h.mean((0, 1))) / o.std(0, ddof=1)     # e8의 표준화 공변량
    assert np.corrcoef(m, xr)[0, 1] > 0.5               # 공변량이 클수록 큰 분포
    Fc = np.cumsum(P, 0)[:, np.argsort(xr)]            # 표준화 공간의 조건부 CDF: 공변량이 커지면 작아진다
    assert np.all(np.diff(Fc, axis=1) <= 1e-9)


def test_qdm_preserves_quantile_change():
    h, o, f, y = synth_case(G=30)
    out, _ = X.qdm(h, o, f, "t15m")
    g = 3; hs = np.sort(h[..., g].ravel()); os_ = np.sort(o[:, g]); ps = np.sort(f[:, g]); M = len(ps)
    tau = np.interp(f[:, g], ps, (np.arange(M) + 0.5) / M)
    q_o = np.interp(tau, (np.arange(len(os_)) + 0.5) / len(os_), os_); q_h = np.interp(tau, (np.arange(len(hs)) + 0.5) / len(hs), hs)
    assert np.allclose(out[:, g] - q_o, f[:, g] - q_h)


def test_score_all_basic_properties():
    G = 8; V = RNG.normal(size=(50, G)); y = RNG.normal(size=G)
    thr = dict(p10=np.full(G, -1.28), p33=np.full(G, -0.43), p67=np.full(G, 0.43), p90=np.full(G, 1.28))
    s = dist.score_all(V, dist.equal(V), y, thr)
    q = np.quantile(V, [0.1, 0.9], axis=0, method="hazen")
    assert np.array_equal(s["hit"], ((y >= q[0]) & (y <= q[1])).astype(float))
    for k in ("qs05", "qs10", "qs50", "qs90", "qs95", "crps"): assert np.all(s[k] >= -1e-12)
    assert np.allclose(s["bs10"], ((V < -1.28).mean(0) - (y < -1.28)) ** 2)
    assert np.allclose(s["bs90"], ((V > 1.28).mean(0) - (y > 1.28)) ** 2)


def test_prcp_methods_nonnegative_and_mean_preserving():
    G = 60; Y, n, M = 24, 7, 40
    lam = RNG.gamma(2, 2, (Y + 1, G))
    o = RNG.gamma(0.8, lam[:Y] / 0.8); h = RNG.gamma(0.8, (1.4 * lam[:Y] / 0.8)[:, None].repeat(n, 1)); f = RNG.gamma(0.8, (1.4 * lam[Y] / 0.8)[None].repeat(M, 0))
    w = np.ones(G); x = X.m1_apply(f, X.m1_fit(h, o, "prcp"), "prcp")
    V5, _ = X.e5(h, o, f, "prcp", w); V1, _ = X.e1(h, o, f, "prcp", w); Vq, _ = X.qdm(h, o, f, "prcp")
    assert V5.min() >= 0 and V1.min() >= 0 and Vq.min() >= 0
    assert np.allclose(V5.mean(0), x.mean(0), rtol=0.02, atol=0.02)      # E5 강수는 평균을 M1과 맞춘다
