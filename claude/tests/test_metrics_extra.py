import numpy as np

from ocp.verify import metrics as MX


def test_tercile_hss_perfect_and_constant():
    ocat = np.array([0, 1, 2, 0, 2, 1])
    pbn = (ocat == 0).astype(float)
    pan = (ocat == 2).astype(float)
    W = np.ones(6)
    r = MX.tercile_hss(pbn, pan, ocat, W)
    assert abs(r["pc"] - 1.0) < 1e-12 and abs(r["hss"] - 1.0) < 1e-12
    # always forecasting the normal tercile: PC = share of NN, chance agreement equals PC -> HSS 0
    r = MX.tercile_hss(np.zeros(6), np.zeros(6), ocat, W)
    assert abs(r["pc"] - 2 / 6) < 1e-12 and abs(r["hss"]) < 1e-12


def test_brier_decomposition_matches_brier_score_for_binned_forecasts():
    rng = np.random.default_rng(1)
    p = rng.choice(np.linspace(0.05, 0.95, 10), size=4000)       # one probability per bin -> exact identity
    o = (rng.random(4000) < p ** 1.3).astype(float)
    w = np.ones_like(p)
    rel = MX.reliability(p, o, w)
    t = MX.brier_decomposition(rel, o.mean())
    bs = np.mean((p - o) ** 2)
    assert abs(bs - (t["rel"] - t["res"] + t["unc"])) < 1e-12


def test_maess_zero_for_normal_forecast_and_one_for_perfect():
    rng = np.random.default_rng(2)
    y = rng.normal(size=(50, 4))
    c = np.zeros_like(y)
    base = {"s2": np.ones_like(y), "m": np.full_like(y, 10), "y": y, "c": c, "pit": rng.random(y.shape),
            "pbn": np.full_like(y, 1 / 3), "pan": np.full_like(y, 1 / 3), "cbn": np.full_like(y, 1 / 3),
            "can": np.full_like(y, 1 / 3), "ocat": np.where(y < -0.43, 0, np.where(y > 0.43, 2, 1))}
    w = np.ones(4)
    assert abs(MX.summarise(dict(base, f=c), w, "t15m")["maess"]) < 1e-12
    assert abs(MX.summarise(dict(base, f=y), w, "t15m")["maess"] - 1) < 1e-12
