"""강수 주별 누적 학습(계획서 §4.4, 실험 C)을 실제로 계산한다.

Gemini의 운영 명령(ocp-correct)은 설정의 use_cumulative를 읽지 않는다. 그래서 01_run_models.py의 gemini_op 묶음은
누적 학습이 꺼진 산출이다. 누적 학습은 Gemini의 실험 C 경로(ocp.pipeline.runner.evaluate_exp_b, exp_c_mode)에만 있다.
이 스크립트는 그 경로로 같은 230회를 고정 적합과 누적 적합으로 각각 실행하고 02_score.py와 같은 점수 성분을 남긴다.

  학습 연수: 앞 218회는 1993-2016, 30년 과거재현이 있는 뒤 12회는 1993-2022 (최종 설정의 강수 주별과 같다)
  누적 적합: 목표 종료 + 7일이 발행일보다 앞선 과거 발행분 중 같은 리드, 같은 달력 월을 연도별로 묶어 더한다 (연도 균등 가중).
             30년 구간에서는 2022년 사례를 빼서 이중 학습을 막는다.

구현 폴더의 파일은 바꾸지 않는다. 보정 멤버를 얻으려고 runner의 채점 함수를 실행 중에만 감싼다.
사용 (프로젝트 루트에서, Gemini 가상환경으로):  gemini/.venv/bin/python final_synthesis/src/01b_cumulative.py
출력   final_synthesis/results/cases/expc_prcp_week.csv.gz   (mode = fixed | cumulative, 영역 all)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from ocp.pipeline import runner
from ocp.pipeline.datastore import OCPDataStore

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth import CASES, FS, LEADS  # noqa: E402

N24 = 218                      # 30년 과거재현이 없는 발행분 수 (2022-03-07 ~ 2026-05-04)
ds = OCPDataStore()
cfg = yaml.safe_load((FS / "config/models/gemini_op.yaml").read_text())
spec = runner.MethodSpec(**cfg["targets"]["prcp_week"]["spec"]); delay = int(cfg["delay_days"])
assert spec.method_code == "M1" and spec.window_k == 0 and spec.path == "G1" and len(ds.all_inits) == 230
w = ds.geom.area_weights_all; assert abs(w.sum() - 1) < 1e-9
original = runner._score_prediction_exp_b


def terms(x, y):
    """E|X - y| 와 E|X - X'| (서로 다른 두 멤버)의 영역 평균. 02_score.py의 a, b와 같다."""
    m = len(x)
    return float(np.abs(x - y).mean(0) @ w), float((2 * np.arange(1, m + 1) - m - 1) @ np.sort(x, 0) @ w * 2 / (m * (m - 1)))


def capture(pred, obs, clim, *args, **kw):
    out = original(pred, obs, clim, *args, **kw)
    x, y, c = (np.asarray(v, float) for v in (pred.members, obs, clim.samples))
    a, b = terms(x, y); a0, b0 = terms(c, y)
    seen.append(dict(n_members=len(x), a=a, b=b, e0=float(np.abs(x[:, None, :] - c[None, :, :]).mean((0, 1)) @ w), a0=a0, b0=b0))
    return out


frames = []
runner._score_prediction_exp_b = capture
try:
    for mode, exp_c in (("fixed", None), ("cumulative", "cumulative_equal")):
        for inits, last in ((ds.all_inits[:N24], 2016), (ds.all_inits[N24:], 2022)):
            seen = []
            r = runner.evaluate_exp_b(ds, "prcp", "week", [spec], inits=inits, max_hcst_year=last, exp_c_mode=exp_c,
                                      delay_days=delay)["scores"][spec.name].reset_index(drop=True)
            assert len(seen) == len(r) == len(LEADS["week"]) * len(inits)
            assert list(zip(r["init"], r["lead"])) == [(i, l) for i in inits for l in LEADS["week"]]
            f = pd.DataFrame(seen)
            f.insert(0, "mode", mode); f.insert(1, "init", r["init"].astype(int)); f.insert(2, "lead", r["lead"]); f.insert(3, "region", "all")
            f.insert(4, "target_start", r["valid_start"].astype(int)); f.insert(5, "target_end", r["valid_end"].astype(int))
            f["crps"] = f["a"] - f["b"] / 2; f["crps_emp"] = r["crps_all"].values; f["train_last_year"] = last
            frames.append(f); print(mode, inits[0], inits[-1], last, len(f), flush=True)
finally:
    runner._score_prediction_exp_b = original
d = pd.concat(frames, ignore_index=True)
assert not d.duplicated(["mode", "init", "lead"]).any() and np.isfinite(d.select_dtypes("number").values).all()
d.to_csv(CASES / "expc_prcp_week.csv.gz", index=False, float_format="%.6g")
piv = lambda m: d[d["mode"] == m].pivot(index="init", columns="lead", values="crps")
print("cases", len(d), "| 고정 대비 누적의 공정 CRPS가 0.0001 mm 넘게 다른 사례", int((np.abs(piv("cumulative") - piv("fixed")).values > 1e-4).sum()))
