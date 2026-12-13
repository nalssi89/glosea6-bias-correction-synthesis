import numpy as np
import pytest

from ocp import methods
from ocp.methods.base import Target, Train, ecdf_levels, member_ranks, tie_order, tie_ranks

Y, MH, L, C = 24, 7, 3, 5


def synthetic(var="t15m", seed=0, skill=0.6):
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal((Y, 1, L, C))
    obs = 10 + 2 * (skill * signal[:, 0] + np.sqrt(1 - skill ** 2) * rng.standard_normal((Y, L, C)))
    hcst = 12 + 1.5 * signal + 0.8 * rng.standard_normal((Y, MH, L, C))
    t = np.repeat(np.arange(1993, 1993 + Y)[:, None], L, 1)
    if var == "prcp":
        obs, hcst = np.maximum(obs * 3 - 20, 0), np.maximum(hcst * 4 - 30, 0)
    return Train(hcst, obs, t)


def target_from(train, i, members=None):
    x = train.hcst[i]
    members = np.arange(100, 100 + x.shape[0]) if members is None else members
    return Target(x, train.t[i], tie_ranks("20240101", "t", members, x.shape[1]))


@pytest.mark.parametrize("code", ["M1", "M2", "M5"])
def test_temperature_mean_bias_removed_on_training(code):
    tr = synthetic()
    m = methods.get(code, "t15m")
    p = m.fit(tr)
    out = np.stack([m.predict(p, target_from(tr, i))[0] for i in range(Y)])
    assert np.allclose(out.mean((0, 1)), tr.obs.mean(0), atol=1e-9)


def test_m1_precip_ratio_and_fallback():
    tr = synthetic("prcp")
    m = methods.get("M1", "prcp")
    p = m.fit(tr)
    out = np.stack([m.predict(p, target_from(tr, i))[0] for i in range(Y)])
    ok = p["mm"] >= 0.1
    assert np.allclose(out.mean((0, 1))[ok], tr.obs.mean(0)[ok])
    tr.hcst[..., 0, 0] = 0.0                                    # dry model -> climatology quantiles
    p = m.fit(tr)
    mem, flags = m.predict(p, target_from(tr, 0))
    assert flags[0, 0] == 2
    assert np.all(np.diff(np.sort(mem[:, 0, 0])) >= 0) and mem[:, 0, 0].min() >= 0


def test_qm_preserves_quantiles():
    rng = np.random.default_rng(5)
    obs = rng.gamma(2, 10, size=(Y, 1, 1))
    hc = rng.gamma(2, 20, size=(Y, MH, 1, 1))
    tr = Train(hc, obs, np.zeros((Y, 1), int))
    m = methods.get("M5", "prcp")
    p = m.fit(tr)
    allm = hc.reshape(Y * MH, 1, 1)
    tg = Target(allm, np.zeros(1), np.arange(Y * MH)[:, None])
    out, _ = m.predict(p, tg)
    # mapped pooled training members reproduce the observed distribution
    assert abs(np.median(out) - np.median(obs)) < 0.1 * np.median(obs)
    assert abs(out.mean() - obs.mean()) < 0.1 * obs.mean()


def test_member_order_invariance():
    tr = synthetic("prcp", seed=3)
    tr.hcst[:, :3] = 0.0                                           # many zero ties
    members = np.arange(100, 107)
    perm = np.random.default_rng(9).permutation(7)
    for code in ("M1", "M5", "M7"):
        m = methods.get(code, "prcp")
        p = m.fit(tr)
        x = tr.hcst[0]
        a, _ = m.predict(p, Target(x, tr.t[0], tie_ranks("i", "prcp_week", members, L)))
        b, _ = m.predict(p, Target(x[perm], tr.t[0], tie_ranks("i", "prcp_week", members[perm], L)))
        assert np.allclose(a[perm], b), code


def test_tie_order_depends_on_member_numbers_only():
    a = tie_order("20240101", "prcp_week", 3, [100, 101, 102, 103])
    b = tie_order("20240101", "prcp_week", 3, [103, 101, 100, 102])
    assert dict(zip([100, 101, 102, 103], a)) == dict(zip([103, 101, 100, 102], b))


def test_member_ranks_ties():
    x = np.array([0.0, 0.0, 1.0, 0.0])[:, None, None]
    tr = np.array([2, 0, 3, 1])[:, None]
    r = member_ranks(x, tr)[:, 0, 0]
    assert list(r) == [3, 1, 4, 2]


def test_ecdf_levels_spread_zero_ties():
    train = np.sort(np.array([0, 0, 0, 0, 1, 2, 3, 4.0]))[:, None, None]
    x = np.array([0, 0, 2.5])[:, None, None]
    lev = ecdf_levels(train, x, np.array([1, 0, 2])[:, None])[:, 0, 0]
    assert np.allclose(lev[:2], [(4 * 1.5 / 2) / 8, (4 * 0.5 / 2) / 8])  # zeros spread inside [0, 4/8]
    assert np.isclose(lev[2], (6 - 0.5 + 0.5) / 8)


def test_m7_recovers_correlation():
    tr = synthetic(seed=11, skill=0.8)
    tr = Train(np.concatenate([tr.hcst] * 1), tr.obs, tr.t)
    p = methods.get("M7", "t15m").fit(tr)
    assert 0.5 < p["rho"].mean() < 0.99
    tr0 = synthetic(seed=12, skill=0.0)
    p0 = methods.get("M7", "t15m").fit(tr0)
    assert p0["rho"].mean() < 0.35


def test_m7_no_skill_returns_climatology_precip():
    tr = synthetic("prcp", seed=4, skill=0.0)
    m = methods.get("M7", "prcp")
    p = m.fit(tr)
    p["rho"] = np.zeros_like(p["rho"])
    tg = target_from(tr, 0)
    q = m.ppf(p, tg, np.full((1, L, C), 0.5))
    assert np.allclose(q[0], np.median(tr.obs, axis=0), atol=1e-9)
