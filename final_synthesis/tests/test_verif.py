"""03d_verif.py의 ROC-AUC와 달력 월 균형 가중 시험.

실행 (프로젝트 루트에서):  gemini/.venv/bin/python -m pytest final_synthesis/tests -q
"""
import importlib.util

import numpy as np
import pytest

import synth
from synth import FS

spec = importlib.util.spec_from_file_location("verif", FS / "src/03d_verif.py")
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)


def brute_auc(p, o, w):
    """모든 사건·비사건 쌍을 직접 비교한 가중 AUC."""
    e, n = o.astype(bool), ~o.astype(bool)
    pe, pn, we, wn = p[e][:, None], p[n][None, :], w[e][:, None], w[n][None, :]
    s = (we * wn * ((pe > pn) + 0.5 * (pe == pn))).sum()
    return s / (we.sum() * wn.sum())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_auc_exact_matches_pairwise(seed):
    rng = np.random.default_rng(seed)
    p = np.round(rng.random(400) * 10) / 10                 # 동률이 많은 확률
    o = rng.random(400) < 0.2 + 0.6 * p
    w = rng.random(400)
    assert V.auc_exact(p, o, w) == pytest.approx(brute_auc(p, o, w), abs=1e-12)


def test_auc_hist_matches_exact_on_grid():
    rng = np.random.default_rng(3)
    p = rng.integers(0, 57, (5, 2, 30)) / 56.0             # 56멤버 확률
    o = rng.random(p.shape) < p
    w = rng.random(30)
    E, N = V.hist(p, o, w)
    got = V.auc_hist(E.sum(0)[0], N.sum(0)[0])
    want = V.auc_exact(p[:, 0].ravel(), o[:, 0].ravel(), np.tile(w, 5))
    assert got == pytest.approx(want, abs=1e-12)


def test_auc_bounds():
    p = np.array([0.1, 0.2, 0.8, 0.9]); w = np.ones(4)
    assert V.auc_exact(p, np.array([0, 0, 1, 1]), w) == 1.0
    assert V.auc_exact(p, np.array([1, 1, 0, 0]), w) == 0.0
    assert V.auc_exact(np.full(4, 1 / 3), np.array([0, 1, 0, 1]), w) == 0.5


@pytest.mark.skipif(not (FS / "results/cases/ref_t15m_week.csv.gz").is_file(), reason="results/cases가 없다 (02_score.py)")
def test_case_weights_reproduce_balanced_mean():
    """발행분 가중으로 낸 가중평균이 Agg.lead(repeat=False)의 달력 월 균형 평균과 같아야 한다 (재표집 포함)."""
    P = synth.Product("t15m", "week", []); rng = np.random.default_rng(4)
    v = rng.normal(size=P.n)
    for idx in [np.arange(P.n), *synth.boot_idx(P.n, nboot=5)]:
        for j in (0, 2, 7):
            w = V.case_weights(P.agg, j, idx)
            assert w.sum() == pytest.approx(1.0)
            assert (w * v).sum() == pytest.approx(P.agg.lead(v, j, idx))
