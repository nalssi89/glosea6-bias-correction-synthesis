import math

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from ocp.verify import scores as S


def brute_crps(ens, y, fair=False):
    m = len(ens)
    a = np.abs(ens - y).mean()
    b = np.abs(ens[:, None] - ens[None, :]).sum()
    return a - b / (2 * m * (m - 1) if fair else 2 * m * m)


def test_crps_ensemble_matches_definition():
    rng = np.random.default_rng(0)
    for m in (2, 3, 7, 56):
        ens = rng.normal(size=(m, 5))
        y = rng.normal(size=5)
        for fair in (False, True):
            got = S.crps_ensemble(ens, y, fair=fair)
            want = [brute_crps(ens[:, k], y[k], fair) for k in range(5)]
            np.testing.assert_allclose(got, want, rtol=1e-12)


def test_crps_gaussian_matches_integral():
    mu, sd, y = 0.3, 1.7, -0.4
    f = lambda x: (norm.cdf(x, mu, sd) - (x >= y)) ** 2
    num = quad(f, -30, y)[0] + quad(f, y, 30)[0]
    assert abs(S.crps_gaussian(mu, sd, y) - num) < 1e-7


def test_fair_crps_unbiased_for_random_members():
    rng = np.random.default_rng(1)
    m, n = 7, 200000
    ens = rng.standard_normal((m, n))
    y = rng.standard_normal(n)
    fair = S.crps_ensemble(ens, y, fair=True).mean()
    assert abs(fair - 1 / math.sqrt(math.pi)) < 0.005


def test_quantile_placed_members_bias_documented():
    """Quantile-placed (ECC) members score better than the true distribution under fair CRPS (Neon v4.6 #1)."""
    m = 7
    q = norm.ppf((np.arange(1, m + 1) - 0.5) / m)
    y = np.random.default_rng(2).standard_normal(400000)
    fair = S.crps_ensemble(np.repeat(q[:, None], y.size, 1), y, fair=True).mean()
    assert fair < 0.5                       # true continuous CRPS is 0.564


def test_crps_quantiles_converges_to_gaussian():
    lev = S.quantile_levels(999)
    q = norm.ppf(lev)
    for y in (-1.2, 0.0, 2.5):
        assert abs(S.crps_quantiles(q, np.array(y)) - S.crps_gaussian(0, 1, y)) < 2e-3


def test_rps_and_fair_rps():
    p = np.array([[0.2, 0.5, 0.3]])
    assert np.isclose(S.rps_probs(p, np.array([2])), 0.2 ** 2 + 0.7 ** 2)
    assert np.isclose(S.rps_probs(p, np.array([0])), 0.8 ** 2 + 0.3 ** 2)
    # fair RPS of member counts is unbiased for the underlying probabilities
    rng = np.random.default_rng(3)
    true = np.array([0.3, 0.4, 0.3])
    M, n = 5, 200000
    cats = rng.choice(3, size=(n, M), p=true)
    probs = np.stack([(cats == k).mean(1) for k in range(3)], -1)
    obs = rng.choice(3, size=n, p=true)
    fair = S.rps_probs(probs, obs, fair_m=M).mean()
    ideal = S.rps_probs(np.broadcast_to(true, (n, 3)), obs).mean()
    assert abs(fair - ideal) < 0.003


def test_roc_auc_and_reliability_and_spread_error():
    from ocp.verify import metrics as MX
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    ev = rng.random(20000) < p                     # perfectly reliable probabilities
    w = np.ones_like(p)
    auc = MX.roc_auc(p, ev, w)
    assert 0.82 < auc < 0.85                       # theoretical 5/6 for uniform p
    assert np.isclose(MX.roc_auc(p, p > 0.5, w), 1.0)
    rel = MX.reliability(p, ev.astype(float), w)
    assert np.nanmax(np.abs(np.array(rel["p"]) - np.array(rel["o"]))) < 0.03
    # an ensemble drawn from the true distribution: spread-error ratio ~ 1, flat PIT
    M, L, C = 20, 1, 4000
    mu = rng.normal(size=(L, C))
    y = mu + rng.normal(size=(L, C))
    mem = mu[None] + rng.normal(size=(M, L, C))
    clim = [mu[0][None] + rng.normal(size=(30, C)) * np.sqrt(2)]
    lo, hi = np.quantile(clim[0], [1 / 3, 2 / 3], axis=0)
    d = MX.case_stats(mem, y, clim, lo[None], hi[None], rng)
    s = MX.summarise({k: v.reshape(-1, C) for k, v in d.items()}, np.ones(C), "t15m")
    assert 0.93 < s["spread_error"] < 1.07 and s["pit_dev"] < 0.1
