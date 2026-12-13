"""Attach paired fixed-training maps to the offline dashboard snapshot."""
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from ocp.pipeline.selection import core, RULE, read_config
from ocp.verify.bootstrap import weights

path = Path("dashboard/src/data.json")
data = json.loads(path.read_text())
rule = dict(read_config(RULE), replicates=1)
grid = pd.DataFrame(data["queries"]["grid"]["rows"])
records, files = [], []
for product, cells in grid.groupby("product", sort=False):
    prefix = "results/scores/map_" + product
    files.extend([prefix+".parquet",prefix+".npy"])
    meta = core(pd.read_parquet(prefix+".parquet"), rule)
    losses = np.load(prefix+".npy", mmap_mode="r")
    coords = cells[["product","lat","lon"]].reset_index(drop=True)
    assert len(coords) == losses.shape[-1] == 403
    for method, cases in meta.groupby("method"):
        w = weights(cases, cases.scale.iloc[0], rule)[0]
        scores = np.einsum("i,ijk->jk", w, losses[cases.index,:6])
        frame = coords.assign(method=method, crpss=1-scores[0]/scores[4],
                              rpss=1-scores[1]/scores[5], bias=scores[2], mae=scores[3])
        records.extend(frame.to_dict("records"))
data["queries"]["pairedMaps"] = dict(rows=records, source=dict(
    label="24년 고정 적합 · 핵심 리드 · 발행 230회", files=files,
    filters=["W03–06 / M01–03"], metricDefinitions=[dict(label="CRPSS / RPSS",
    definition="격자별로 대상 기간 중복을 조정한 후 월과 리드를 균등 가중해 평년 대비 손실 감소율을 계산합니다.",
    sourceLineage=[dict(files=files)])]),
    methods=[dict(language="text", code="scripts/21_map_dashboard.py")])

print(len(records))

# Keep the existing field charts available in the offline export.
assets = Path("dashboard/src/content/dashboard")
fields = []
for product in grid["product"].unique():
    shutil.copyfile(f"charts/field_{product}.png", assets / f"field_{product}.png")
    fields.append(dict(product=product, issue="2026-07-27",
                       lead="W03" if product.endswith("week") else "M01",
                       file=f"charts/field_{product}.png"))
data["queries"]["fields"] = dict(rows=fields, source=dict(
    label="2026년 7월 27일 발행 원시·보정 예측장", files=[r["file"] for r in fields],
    filters=["W03 / M01"]), methods=[dict(language="text",code="scripts/12_charts.py")])
path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")))
