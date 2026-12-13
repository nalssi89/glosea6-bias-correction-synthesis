"""Area-weighted skill at the core, individual lead, season, month and year levels."""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ocp.pipeline.experiments import SCORES, context
from ocp.pipeline.selection import core, RULE, read_config, REPORT
from ocp.verify.bootstrap import weights

rule = dict(read_config(RULE), replicates=1)
products = ["t15m_week","t15m_mon","prcp_week","prcp_mon"]
fields = ["crps","rps","ref_crps","ref_rps","bias","mae","mse","spread","ref_mse",
          "brier_bn","brier_an","ref_bn","ref_an","area_crps","area_ref"]
metrics = ["crpss","rpss","bss_bn","bss_an","acc","msss","area_crpss","mae","rmse","bias","spread_error","crps"]

def subsets(frame, scale):
    prefix = "W" if scale == "week" else "M"
    for lead, group in frame.groupby("lead"):
        yield "리드", f"{prefix}{lead:02}", group
    main = core(frame,rule)
    yield "전체","전체",main
    for month, group in main.groupby("month"):
        yield "월", f"{month}월", group
    for season, group in main.groupby(main.month.map(lambda m:["겨울","봄","여름","가을"][m%12//3])):
        yield "계절",season,group
    for year, group in main.groupby(main.start.map(lambda n:date.fromordinal(int(n)).year)):
        yield "연도",str(year),group

def score(group, anomalies, w, area):
    loss = dict(zip(fields,w @ group[fields].to_numpy()))
    values = anomalies[group.index].astype(float)
    forecast, observed = (values - np.einsum("i,ijk->jk",w,values)).transpose(1,0,2)
    denom = np.sqrt((w @ forecast**2)*(w @ observed**2))
    keep = denom > 0
    correlations = (w @ (forecast*observed))[keep]/denom[keep]
    acc = np.average(correlations,weights=area[keep]) if keep.any() else np.nan
    def skill(a,b):
        return 1-loss[a]/loss[b] if loss[b]>0 else np.nan
    return dict(crpss=skill("crps","ref_crps"), rpss=skill("rps","ref_rps"),
        bss_bn=skill("brier_bn","ref_bn"), bss_an=skill("brier_an","ref_an"),
        acc=acc, msss=skill("mse","ref_mse"), area_crpss=skill("area_crps","area_ref"),
        mae=loss["mae"],rmse=np.sqrt(loss["mse"]),bias=loss["bias"],
        spread_error=np.sqrt(loss["spread"]/loss["mse"]) if loss["mse"]>0 else np.nan,crps=loss["crps"])

def run():
    area=context()[1].weight["all"]
    records=[]
    files=[]
    for product in products:
        scale=product.split("_")[1]
        files.extend([f"results/scores/extended_{product}.parquet", f"results/scores/anomaly_{product}.npy"])
        frame=pd.read_parquet(files[-2])
        anomalies=np.load(files[-1],mmap_mode="r")
        assert len(frame)==len(anomalies)
        for dimension, period, part in subsets(frame,scale):
            base=part[part.method=="M1"]
            w=weights(base,scale,rule)[0]
            for method,group in part.groupby("method",sort=False):
                assert np.array_equal(group[["init","lead","start"]].values,base[["init","lead","start"]].values)
                records.append(dict(product=product,method=method,분할=dimension,구간=period,
                                    cases=len(group),**score(group,anomalies,w,area)))
    result=pd.DataFrame(records)
    overall=result[result.분할=="전체"].copy()
    assert len(overall)==52 and np.isfinite(overall[metrics]).all().all()
    path=Path("dashboard/src/data.json")
    data=json.loads(path.read_text())
    q=data["queries"]
    for name,segment,keys in [("performance","전체",["product","method"]),("leads","리드",["product","method","구간"]),
                               ("time","계절",["product","method","구간"]),("time","연도",["product","method","구간"])]:
        old=pd.DataFrame(q[name]["rows"]).rename(columns={"리드":"구간"})
        if name=="time":
            old=old[old.분할==segment]
        ref=old.set_index(keys)
        new=result[result.분할==segment].set_index(keys)
        assert len(new)==len(ref)
        for col in ["crpss","rpss","mae","rmse","bias","crps"]:
            np.testing.assert_allclose(new.loc[ref.index,col],ref[col],atol=1e-10)
    overall.to_csv(REPORT/"all_metrics.csv",index=False)
    result.to_csv(REPORT/"metrics_by_period.csv",index=False)
    q["extended"]=dict(rows=json.loads(result.to_json(orient="records",double_precision=14)),
        source=dict(label="실제 예측 230회 · 24년 고정 적합 · ERA5 육상 403격자",files=files,
            filters=["리드별은 전체 리드, 나머지는 W03–06 / M01–03"],
            metricDefinitions=[dict(label="ACC",definition="격자별 예측과 관측의 평년 편차 시계열 상관을 유효 격자 면적으로 가중 평균",sourceLineage=[dict(files=files)]),
            dict(label="BSS",definition="평년 하위 또는 상위 삼분위 사건의 1 − 예측 Brier 점수 / 동일 사례 평년 Brier 점수",sourceLineage=[dict(files=files)])]),
        methods=[dict(language="text",code="scripts/22_extended.py → scripts/23_metric_table.py")])
    data["buildStatus"]="updating"
    path.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(",",":")))
    print(result.groupby("분할").size(),result[metrics].isna().sum().to_dict())

if __name__=="__main__":
    run()
