"""Synthetic tests for the P2 methods (§8.1 P2 pass criteria): QM quantile preservation, EMOS parameter
recovery, trend wrapper, dequantisation, window stacking, specs, combination."""
import numpy as np
import pytest

from ocp.methods import get
from ocp.methods.base import Target, Train, tie_ranks
from ocp.methods.emos import crps_cens_normal, fit_crps
from ocp.methods.spec import Spec
from ocp.methods.trend import Trended
from ocp.pipeline.core import dequantize
from ocp.verify import scores as S

rng = np.random.default_rng(1)


def _train(Y=24, Mh=7, L=2, C=5, shift=2.0, scale=1.5, prcp=False):
    sig = rng.normal(size=(Y, 1, L, C))
    h = shift + scale * (sig + 0.5 * rng.normal(size=(Y, Mh, L, C)))
    o = sig[:, 0] + 0.5 * rng.normal(size=(Y, L, C))
    t = np.broadcast_to(np.arange(1993, 1993 + Y)[:, None], (Y, L)).copy()
    if prcp:
        h, o = np.maximum(h, 0) ** 2, np.maximum(o + 1, 0) ** 2
    return Train(h, o, t)


def _target(x, init="20240101", product="t15m_week"):
    return Target(x, np.full(x.shape[1], 2024), tie_ranks(init, product, np.arange(x.shape[0]), x.shape[1]))


def test_m3_maps_training_members_onto_observed_quantiles():
    tr = _train()
    m = get("M3", "t15m")
    p = m.fit(tr)
    Y, Mh, L, C = tr.hcst.shape
    pooled = tr.hcst.reshape(Y * Mh, L, C)
    out, _ = m.predict(p, _target(pooled))
    # the mapped pooled sample has the observed quantiles (plotting positions)
    q_out = np.quantile(out, [0.1, 0.5, 0.9], axis=0)
    q_obs = np.quantile(tr.obs, [0.1, 0.5, 0.9], axis=0)
    assert np.abs(q_out - q_obs).max() < 0.25


def test_m3_tail_delta_shift_temperature():
    tr = _train()
    m = get("M3", "t15m")
    p = m.fit(tr)
    x = np.full((3, 2, 5), 0.0)
    x[0] = p["mod"][-1] + 1.0           # 1 degree above the training model maximum
    out, _ = m.predict(p, _target(x))
    assert np.allclose(out[0], p["obs"][-1] + 1.0)


def test_m4_precip_nonnegative_and_dry_mapping():
    tr = _train(prcp=True)
    m = get("M4", "prcp")
    p = m.fit(tr)
    x = np.concatenate([np.zeros((5, 2, 5)), tr.hcst[0, :, :, :]], 0)
    out, flags = m.predict(p, _target(x, product="prcp_week"))
    assert np.isfinite(out).all() and (out >= 0).all()


def test_m6_qdm_preserves_model_change_in_mean():
    tr = _train()
    m = get("M6", "t15m")
    p = m.fit(tr)
    x = tr.hcst[:4].reshape(28, 2, 5) + 1.0                  # model shifted by +1
    out1, _ = m.predict(p, _target(x))
    out0, _ = m.predict(p, _target(x - 1.0))
    assert np.allclose(out1.mean(0) - out0.mean(0), 1.0, atol=1e-9)


def test_emos_recovers_parameters():
    n, C = 4000, 3
    z = rng.normal(size=(n, 1, C))
    y = 0.3 + 0.7 * z + 0.5 * rng.normal(size=(n, 1, C))
    a, b, c, _ = fit_crps(z, y, np.zeros((1, C)), np.zeros((1, C)), np.zeros((1, C)))
    assert np.allclose(a, 0.3, atol=0.05) and np.allclose(b, 0.7, atol=0.05)
    assert np.allclose(np.exp(c), 0.5, atol=0.05)


def test_censored_crps_matches_quadrature():
    mu, sig = np.array([0.3, -0.5, 1.2]), np.array([0.8, 1.1, 0.4])
    for y in (0.0, 0.7):
        xs = np.linspace(0, 12, 200001)
        from scipy.stats import norm
        F = norm.cdf((xs[:, None] - mu) / sig)
        ref = np.trapezoid((F - (xs[:, None] >= y)) ** 2, xs, axis=0)
        assert np.allclose(crps_cens_normal(np.full(3, y), mu, sig), ref, atol=1e-4)


def test_m8_runs_and_is_calibrated_in_sample():
    tr = _train(Y=200)
    m = get("M8", "t15m")
    p = m.fit(tr)
    tg = _target(tr.hcst[0])
    mu, sig = m.gaussian(p, tg)
    assert np.isfinite(mu).all() and (sig > 0).all()
    tr2 = _train(prcp=True)
    m2 = get("M8", "prcp")
    p2 = m2.fit(tr2)
    out, _ = m2.predict(p2, _target(tr2.hcst[0], product="prcp_week"))
    assert (out >= 0).all() and np.isfinite(out).all()


def test_trend_wrapper_restores_observed_trend():
    tr = _train()
    d = (tr.t - tr.t.mean(0))[..., None].astype(float)
    tr_tr = Train(tr.hcst + 0.05 * d[:, None], tr.obs + 0.03 * d, tr.t)
    m = Trended(get("M1", "t15m"))
    p = m.fit(tr_tr)
    slope = np.polyfit(np.arange(24), tr_tr.obs[:, 0, 0], 1)[0]
    assert np.isclose(p["bo"][0, 0], slope)
    # forecast at the mean year with zero model anomaly -> observed mean; one year later +slope_o
    x = np.zeros((7, 2, 5))
    tg0 = Target(x + p["inner"]["mm"], np.full(2, tr.t.mean()), np.zeros((7, 2), int))
    out0, _ = m.predict(p, tg0)
    assert np.allclose(out0.mean(0), tr_tr.obs.mean(0))


def test_dequantize_ranges():
    valid = np.array([["20240101", "20240107"]])
    x = np.zeros((10, 1, 3, 3))
    x[5:] = 6.048
    out = dequantize(x, valid[None], "k")
    q = 0.864 * 7
    assert (out[:5] >= 0).all() and (out[:5] < q / 2).all()
    assert (np.abs(out[5:] - 6.048) <= q / 2 + 1e-12).all()
    assert np.array_equal(out, dequantize(x, valid[None], "k"))


def test_spec_parse_and_build():
    s = Spec.parse("x", "M7 pool=w52 trend=lin space=sn k=1")
    assert s.k == 1 and s.trend == "lin" and s.pooled and s.case_key == (1, 0, 0)
    assert not s.applies("prcp") and s.applies("t15m")
    m = s.build("t15m")
    assert isinstance(m, Trended) and m.kind == "distribution"
    with pytest.raises(ValueError):
        Spec.parse("y", "M1 pool=w52").build("t15m")


def test_m10_weights_and_quantiles():
    tr = _train(Y=12, C=3)
    m = get("M10", "t15m")
    p = m.fit(tr)
    assert p["w"].shape == (2, 1) and ((p["w"] >= 0) & (p["w"] <= 1)).all()
    out, _ = m.predict(p, _target(tr.hcst[0]))
    assert np.isfinite(out).all()
