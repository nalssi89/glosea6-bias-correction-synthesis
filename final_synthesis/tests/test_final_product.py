"""최종 산출물 생성기의 회귀 시험: 혼합 가중 검증, 결측 발행 차단, 발행 전 검사, 재표집 방식, 설정 읽기.

실행 (프로젝트 루트에서):  gemini/.venv/bin/python -m pytest final_synthesis/tests -q
발행분 시험은 final_synthesis/work/members에 20260727 발행분이 있어야 한다 (README 13절). 없으면 건너뛴다.
"""
import copy
import importlib.util
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import product
import synth
from synth import FS, LEADS, ROOT

INIT = "20260727"
WEEK = LEADS["week"]
HAVE = all((FS / "work/members" / s / INIT).is_dir() for s in ("gpt_m1", "gemini_m1", "claude_m1", "gemini_op", "claude_30")) \
    and (ROOT / "gpt/results/operational" / INIT).is_dir() and (FS / "results/mix_weights.csv").is_file()
needs_issue = pytest.mark.skipif(not HAVE, reason="work/members에 20260727 발행분이 없다 (01_run_models.py --init 20260727)")


def table(w=None, leads=WEEK, init=INIT):
    w = np.linspace(0, 1, len(leads)) if w is None else w
    return pd.DataFrame({"product": "prcp_week", "init": int(init), "lead": leads, "w": w})


def cli():
    spec = importlib.util.spec_from_file_location("final_product", FS / "src/05_final_product.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.main


# ------------------------------------------------------------------ 혼합 가중 검증
def test_weights_complete_table_is_returned_in_lead_order():
    t = table().sample(frac=1, random_state=1)
    assert np.allclose(product.lead_weights(t, "prcp_week", INIT, WEEK), np.linspace(0, 1, 8))


@pytest.mark.parametrize("change, word", [
    (lambda t: t[t["lead"] != "W03"], "없는 리드"),
    (lambda t: pd.concat([t, t[t["lead"] == "W03"]]), "겹친 리드"),
    (lambda t: t.assign(w=t["w"].where(t["lead"] != "W03", 1.2)), "벗어나"),
    (lambda t: t.assign(w=t["w"].where(t["lead"] != "W03", -0.05)), "벗어나"),
    (lambda t: t.assign(w=t["w"].where(t["lead"] != "W03", np.nan)), "벗어나"),
    (lambda t: t.assign(w=t["w"].astype(object).where(t["lead"] != "W03", "x")), "벗어나"),
    (lambda t: pd.concat([t, t[t["lead"] == "W08"].assign(lead="W09")]), "알 수 없는 리드"),
    (lambda t: t.assign(init=20260720), "없는 리드"),
    (lambda t: t.drop(columns="w"), "열이 없다"),
])
def test_weights_incomplete_table_stops_the_issue(change, word):
    with pytest.raises(product.IssueError, match=word):
        product.lead_weights(change(table()), "prcp_week", INIT, WEEK)


def test_target_periods_follow_the_issue_date():
    assert product.expected_dates(INIT, "week")[2] == ("20260810", "20260816")
    assert product.expected_dates(INIT, "mon") == [("20260801", "20260831"), ("20260901", "20260930"), ("20261001", "20261031")]
    assert product.expected_dates("20240226", "week")[0] == ("20240226", "20240303")


def test_issue_date_must_be_a_monday(tmp_path):
    for bad in ("20260728", "2026072", "20260230"):
        with pytest.raises(product.IssueError):
            product.issue(bad, out_root=tmp_path)
    assert not any(tmp_path.iterdir())


# ------------------------------------------------------------------ 설정 읽기
def test_selection_follows_the_config_file():
    sel = synth.selection()
    assert {k: (v["years"], v["mix"]) for k, v in sel.items()} == {"t15m_week": (30, False), "t15m_mon": (24, False), "prcp_week": (30, True), "prcp_mon": (24, False)}
    assert "gpt_op" not in synth.selection({**synth.final_method(), "products": {**synth.final_method()["products"],
                                                                                 "t15m_mon": {"training_years": 30, "clim_mix": False}}})["t15m_mon"]["sets"]


@pytest.mark.parametrize("path, value", [(("common", "cumulative"), True), (("common", "window_k"), 1), (("common", "method"), "M7"),
                                         (("products", "prcp_week", "training_years"), 27), (("products", "prcp_week", "clim_mix"), "yes")])
def test_selection_refuses_settings_it_cannot_run(path, value):
    cfg = copy.deepcopy(synth.final_method()); d = cfg
    for k in path[:-1]: d = d[k]
    d[path[-1]] = value
    with pytest.raises(ValueError):
        synth.selection(cfg)


# ------------------------------------------------------------------ 재표집 방식
def test_repeat_preserving_resampling_keeps_the_point_estimate_and_counts_repeats():
    start = np.array([[20240101], [20240108], [20240115], [20240205], [20240212]]); v = np.array([1.0, 2.0, 6.0, 10.0, 20.0])
    agg = synth.Agg(start)
    assert agg.lead(v, 0) == pytest.approx(agg.lead(v, 0, repeat=True)) == pytest.approx((3.0 + 15.0) / 2)
    idx = np.array([2, 2, 2, 0, 3])          # 1월 셋째 주가 세 번 뽑혔다
    assert agg.lead(v, 0, idx) == pytest.approx(((6.0 + 1.0) / 2 + 10.0) / 2)                 # 기본: 목표 기간마다 한 번
    assert agg.lead(v, 0, idx, repeat=True) == pytest.approx(((3 * 6.0 + 1.0) / 4 + 10.0) / 2)  # 뽑힌 횟수 보존


def test_repeat_preserving_resampling_gives_each_target_period_unit_mass():
    start = np.array([[20240101], [20240101], [20240108]]); v = np.array([2.0, 4.0, 9.0])       # 첫 목표 기간은 발행분이 둘
    agg = synth.Agg(start)
    assert agg.lead(v, 0) == pytest.approx(agg.lead(v, 0, repeat=True)) == pytest.approx((3.0 + 9.0) / 2)
    assert agg.lead(v, 0, np.array([0, 0, 2]), repeat=True) == pytest.approx((0.5 * 2 + 0.5 * 2 + 9.0) / 2)


# ------------------------------------------------------------------ 발행분 (실제 20260727 자료)
@pytest.fixture(scope="module")
def good(tmp_path_factory):
    out = tmp_path_factory.mktemp("issue")
    assert cli()([INIT, "--out", str(out)]) == 0
    return out / INIT


@pytest.fixture(scope="module")
def obs():
    return product.scorer().Obs()


@needs_issue
def test_complete_issue_follows_the_output_spec(good):
    assert sorted(p.name for p in good.iterdir()) == sorted([f"final_{p}_{INIT}.nc" for p in synth.selection()] + ["area_summary.csv", "run_manifest.json"])
    with xr.open_dataset(good / f"final_prcp_week_{INIT}.nc") as d:
        assert d.sizes["member"] == 70 and d["member"].values.min() >= 100 and len(set(d["member"].values.tolist())) == 70
        assert {"quantiles", "fallback_flag", "quality_flag", "land_mask_south", "land_mask_north", "original_lead", "outlook_lead", "departure"} <= set(d.variables)
        assert d["anomaly"].attrs["units"] == "%" and d["departure"].attrs["units"] == "mm"
        assert (d["mix_weight"].values == pd.read_csv(FS / "results/mix_weights.csv").query("product == 'prcp_week' and init == 20260727").set_index("lead")["w"].reindex(WEEK).values).all()
    a = pd.read_csv(good / "area_summary.csv")
    assert len(a) == 66 and set(a["region"]) == {"all", "south", "north"} and a["cells"].drop_duplicates().tolist() == [403, 178, 225]
    assert np.allclose(a[["prob_bn", "prob_nn", "prob_an"]].sum(axis=1), 1) and a.loc[a["product"].str.startswith("t15m"), "pct_of_normal"].isna().all()


@needs_issue
def test_area_probability_is_computed_from_area_mean_members(good):
    """강수 M02: 멤버별 영역평균으로 세면 '비슷'이 가장 크고, 격자 확률을 평균하면 '낮음'이 가장 크다."""
    r = pd.read_csv(good / "area_summary.csv").set_index(["product", "lead", "region"]).loc[("prcp_mon", "M02", "all")]
    assert r["prob_nn"] == pytest.approx(43 / 84) and r["prob_nn"] > max(r["prob_bn"], r["prob_an"])
    assert r["grid_prob_bn"] > max(r["grid_prob_nn"], r["grid_prob_an"])
    assert r["pct_of_normal"] == pytest.approx(75.33, abs=0.01) and r["departure"] == pytest.approx(-31.20, abs=0.01)


@needs_issue
@pytest.mark.parametrize("change", [
    lambda t: t[~((t["product"] == "prcp_week") & (t["init"] == int(INIT)) & (t["lead"] == "W03"))],
    lambda t: pd.concat([t, t[(t["product"] == "prcp_week") & (t["init"] == int(INIT)) & (t["lead"] == "W03")]]),
    lambda t: t.assign(w=t["w"].where(~((t["product"] == "prcp_week") & (t["init"] == int(INIT)) & (t["lead"] == "W03")), 1.2)),
], ids=["missing", "duplicate", "out_of_range"])
def test_bad_weights_exit_nonzero_and_leave_the_published_folder_untouched(good, tmp_path, change):
    out = tmp_path / "out"; shutil.copytree(good.parent, out); before = (out / INIT / "run_manifest.json").read_text()
    w = tmp_path / "w.csv"; change(pd.read_csv(FS / "results/mix_weights.csv")).to_csv(w, index=False)
    r = subprocess.run([sys.executable, "-B", str(FS / "src/05_final_product.py"), INIT, "--weights", str(w), "--out", str(out)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 1 and "발행 중단" in r.stderr and "W03" in r.stderr
    assert sorted(p.name for p in out.iterdir()) == [INIT] and (out / INIT / "run_manifest.json").read_text() == before


@needs_issue
def test_missing_weight_never_creates_a_first_issue(tmp_path):
    w = tmp_path / "w.csv"; t = pd.read_csv(FS / "results/mix_weights.csv")
    t[~((t["product"] == "prcp_week") & (t["init"] == int(INIT)))].to_csv(w, index=False)
    assert cli()([INIT, "--weights", str(w), "--out", str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


def tampered(good, tmp_path, name, edit):
    out = tmp_path / INIT; shutil.copytree(good, out); f = out / f"final_{name}_{INIT}.nc"
    with xr.open_dataset(f) as d: d = d.load()
    changed = edit(d); d = d if changed is None else changed       # 제자리에서 고치는 편집은 None을 돌려준다
    f.unlink(); d.to_netcdf(f)
    return out


@needs_issue
def test_publication_check_passes_the_complete_issue(good, obs):
    errors, warns = product.check_folder(good, INIT, obs, synth.selection(), pd.read_csv(FS / "results/mix_weights.csv"))
    assert errors == [] and len(warns) == 2 and all("prcp_mon M03" in w for w in warns)       # 퍼짐 경고는 실패가 아니다


@needs_issue
@pytest.mark.parametrize("name, edit, word", [
    ("prcp_week", lambda d: d["prob_bn"].values.__setitem__((2, d["land_mask"].values == 1), np.nan), "prob_bn: 육상 결측 403개"),
    ("prcp_week", lambda d: d["prob_an"].values.__setitem__((0, 20, 20), 0.9), "합이 1이 아니다"),
    ("prcp_mon", lambda d: d["corrected_members"].values.__setitem__((0, 0, 20, 20), -1.0), "음의 강수"),
    ("t15m_week", lambda d: d["corrected_members"].values.__setitem__((5, 3, 20, 20), np.nan), "보정 멤버 결측"),
    ("t15m_mon", lambda d: d["ens_mean"].values.__setitem__((1, 20, 20), 99.0), "다시 계산한 값과 다르다"),
    ("t15m_week", lambda d: d["quantiles"].values.__setitem__((0, 0, 20, 20), 99.0), "분위수 순서"),
    ("prcp_week", lambda d: d["mix_weight"].values.__setitem__(2, 0.0), "혼합 가중이 가중 표와 다르다"),
    ("t15m_week", lambda d: d.assign_coords(member=np.r_[d["member"].values[:1], d["member"].values[:1], d["member"].values[2:]]), "멤버 번호가 겹치"),
    ("t15m_mon", lambda d: d["land_mask_south"].values.__setitem__((20, 20), 1 - int(d["land_mask_south"].values[20, 20])), "land_mask_south"),
])
def test_publication_check_catches_a_damaged_file(good, obs, tmp_path, name, edit, word):
    assert (xr.open_dataset(good / f"final_{name}_{INIT}.nc")["land_mask"].values[20, 20]) == 1
    out = tampered(good, tmp_path, name, edit)
    errors, _ = product.check_folder(out, INIT, obs, synth.selection(), pd.read_csv(FS / "results/mix_weights.csv"))
    assert any(word in e for e in errors), errors[:5]


@needs_issue
def test_publication_check_catches_a_short_area_summary(good, obs, tmp_path):
    out = tmp_path / INIT; shutil.copytree(good, out)
    a = pd.read_csv(out / "area_summary.csv", dtype=str); a[~((a["lead"] == "W03") & (a["region"] == "north"))].to_csv(out / "area_summary.csv", index=False)
    errors, _ = product.check_folder(out, INIT, obs, synth.selection(), pd.read_csv(FS / "results/mix_weights.csv"))
    assert any("66줄" in e for e in errors) and any("영역 요약에 줄이 없다" in e for e in errors)
