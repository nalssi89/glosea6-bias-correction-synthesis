"""Leakage and consistency checks on the real data (§12). Skipped when P0 has not been run."""
import numpy as np
import pytest

from ocp import dates as D, methods, paths
from ocp.grid.interp import Bilinear
from ocp.io import cube as CB
from ocp.io.obs import ObsGrid
from ocp.pipeline import experiment as EX
from ocp.pipeline.core import COMMON_YEARS, build_case
from ocp.pipeline.pooling import Lite, Pool

pytestmark = pytest.mark.skipif(not (paths.MODEL_CUBES / "t15m_week").exists() or not paths.OBS_NC.exists(),
                                reason="P0 cubes or observations missing")


@pytest.fixture(scope="module")
def obs():
    return ObsGrid.load(paths.OBS_NC)


def _case(obs, var, scale, init, o=None):
    c = CB.load(paths.MODEL_CUBES, var, scale, init)
    dom = obs.domain
    return build_case(c, o or obs, Bilinear(c.lat, c.lon, dom.cell_lat, dom.cell_lon), COMMON_YEARS)


def test_exp_a_scores_ignore_other_folds_test_obs(obs):
    """Changing the observation of test year k must not change the scores of any other fold's fit."""
    case = _case(obs, "t15m", "mon", "20241202")             # crosses the year end
    ms = [methods.get(c, "t15m") for c in ("M1", "M5", "M7")]
    i = 5
    ds, de = D.days(case.hcst_valid[..., 0]), D.days(case.hcst_valid[..., 1])
    overlap = ((ds <= de[i][None]) & (de >= ds[i][None])).any(1)
    train_idx = np.where(~overlap)[0]
    p1 = [m.fit(case.train(train_idx)) for m in ms]
    case.hcst_obs[i] += 5.0                                   # perturb only the test year
    p2 = [m.fit(case.train(train_idx)) for m in ms]
    for a, b in zip(p1, p2):
        for k in a:
            assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k


def test_exp_a_normals_exclude_test_period(obs):
    case = _case(obs, "prcp", "week", "20240101")
    i = 3
    samples, yrs, _, _ = EX.normal_block(obs, case, case.hcst_valid[i], exclude_test=True)
    assert all(case.hcst_years[i] not in y and len(y) == 29 for y in yrs)


def test_pooled_rho_cross_validation_does_not_see_test_period(obs):
    inits = [i for i in CB.list_inits(paths.MODEL_CUBES) if "20231002" <= i <= "20240101"]
    lites = {i: Lite.of(_case(obs, "t15m", "mon", i)) for i in inits}
    target = "20240101"
    k = 10
    s, e = lites[target].ds[k].min(), lites[target].de[k].max()
    m = methods.get("M7", "t15m")
    fn = lambda tr: m.param_coefs(m.fit(tr))
    rho1, n = Pool(lites).cross_validation(target, s, e, "M7", fn)
    assert n == len(inits)
    rng = np.random.default_rng(0)
    for lt in lites.values():                                 # scramble every observation sharing a day with the test case
        hit = (lt.ds <= e) & (lt.de >= s)
        lt.obs[hit] = rng.normal(size=lt.obs[hit].shape) * 50
    rho2, _ = Pool(lites).cross_validation(target, s, e, "M7", fn)
    assert np.array_equal(rho1["rho"], rho2["rho"])


def test_restricted_obs_period_is_exact(obs):
    days = np.arange(D.day("20000101"), D.day("20000107") + 1)
    r = obs.restricted(days)
    a = obs.period("prcp", np.array([days[0]]), np.array([days[-1]]))
    b = r.period("prcp", np.array([days[0]]), np.array([days[-1]]))
    assert np.array_equal(a, b)
    assert np.isnan(r.period("prcp", np.array([days[0] - 1]), np.array([days[-1]]))).all()


def _cases(obs, var, scale, init, years=COMMON_YEARS, k=0, o=None):
    from ocp.pipeline.core import Stack
    inits = CB.list_inits(paths.MODEL_CUBES)
    j = inits.index(init)
    dom = obs.domain
    out = []
    for n, i in enumerate([init] + inits[j - k:j][::-1]):
        c = CB.load(paths.MODEL_CUBES, var, scale, i)
        out.append(build_case(c, o or obs, Bilinear(c.lat, c.lon, dom.cell_lat, dom.cell_lon),
                              years if n == 0 else COMMON_YEARS))
    return {(k, 0, 0): (out[0], Stack.of(out)), (0, 0, 0): (out[0], Stack.of(out[:1]))}


def test_at_predictions_blind_to_test_years(obs):
    """A-T: blanking every observation day of 2017–2022 leaves normals, fits and forecasts unchanged (§12)."""
    from ocp.methods.spec import load_specs
    specs = load_specs({"M1": "M1", "M7+tr": "M7 trend=lin", "M8k1": "M8 k=1", "M5": "M5"})
    init = "20260608"
    years = list(range(1993, 2022))
    days = np.arange(D.day("19910101"), D.day("20161231") + 1)
    blind = obs.restricted(days)
    r1 = EX.run_at(_cases(obs, "t15m", "mon", init, years, k=1), obs, obs.domain, specs, EX.Ctx())
    r2 = EX.run_at(_cases(obs, "t15m", "mon", init, years, k=1, o=blind), blind, obs.domain, specs, EX.Ctx())
    assert len(r1) == len(r2) > 0
    for a, b in zip(r1, r2):
        assert a["fmean"] == b["fmean"] and a["method"] == b["method"]
        assert np.isnan(b["crps"]) and np.isfinite(a["crps"])


def test_window_stack_drops_overlapping_rows(obs):
    cases = _cases(obs, "t15m", "week", "20240819", k=2)
    case, st = cases[(2, 0, 0)]
    assert len(st.inits) == 3 and len(st.years) == 72
    i = 4
    s, e = D.days(case.hcst_valid[i, :, 0]).min(), D.days(case.hcst_valid[i, :, 1]).max()
    keep = st.not_overlapping(s, e)
    assert not keep[st.years == case.hcst_years[i]].any()
    assert keep[st.years != case.hcst_years[i]].all()
