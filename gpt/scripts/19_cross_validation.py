"""Compact sufficient statistics for simultaneous lead/year/season/test filters."""
from pathlib import Path
from datetime import date
import json
import numpy as np
import pandas as pd
from ocp.pipeline.experiments import SCORES
from ocp.pipeline.selection import read_config,RULE,core,REPORT

fields=['crps','rps','ref_crps','ref_rps','bias']
def monthly(stage,filename):
    incoming=pd.read_parquet(SCORES/(filename+'.parquet'))
    is_b=stage=='B'
    if is_b:
        incoming['fold']=incoming.start.map({v:date.fromordinal(int(v)).year for v in incoming.start.unique()})
    keys=['var','scale','method','fold','lead','month']
    metrics=fields+(['mae','mse'] if is_b else [])
    grouped=incoming.groupby(keys+['start'],observed=True)
    targets=grouped[metrics].mean()
    targets['cases']=grouped.size()
    by_month=targets.groupby(level=keys)
    compact=by_month[metrics].mean()
    compact['cases']=by_month.cases.sum()
    compact['periods']=by_month.size()
    compact=compact.reset_index()
    assert compact.cases.sum()==len(incoming)
    # Weight target months within each lead. HCST folds are independent scoring units.
    z=core(compact,read_config(RULE))
    base=keys[:3]
    if is_b:
        z=z.assign(**{k:z[k]*z.periods for k in metrics}).groupby(base+['lead','month'])[metrics+['periods']].sum()
        z=z[metrics].div(z.periods,axis=0).groupby(level=base+['lead']).mean().groupby(level=base).mean()
    else:
        z=z.groupby(base+['fold','lead'])[metrics].mean().groupby(level=base+['fold']).mean().groupby(level=base).mean()
    expected=pd.read_csv(REPORT/(filename+'.csv')).set_index(base)
    assert len(z)==len(expected)==52
    for k in metrics:
        np.testing.assert_allclose(z[k],expected.loc[z.index,k],atol=1e-11)
    print(stage,len(incoming),len(compact),flush=True)
    compact['product']=compact['var']+'_'+compact.scale
    return compact.drop(columns=['var','scale'])

def run():
    path=SCORES/'dashboard.json'
    data=json.loads(path.read_text())
    for stage,filename in [('A','A'),('AT','AT'),('B','method_comparison')]:
        frame=monthly(stage,filename)
        file='results/scores/'+filename+'.parquet'
        title={'A':'과거예측 연도 교차검증 · 1993–2016년','AT':'시간 분리 검증 · 2017–2021년','B':'실제 예측 230회 · 대상 시작연도 2022–2026년'}[stage]
        steps='목표 시작일이 같은 사례를 리드별로 평균한 후 월별 손실을 계산한다. 실제 예측은 같은 달의 고유 기간 수로 가중한 뒤 달과 리드를 균등 집계한다. 과거예측은 시험 원천연도 안에서 월과 리드를 균등 집계한 후 시험연도를 균등 평균한다. 평년 손실이 0이면 기술점수를 계산하지 않는다.'
        data['queries']['monthly'+stage]=dict(rows=json.loads(frame.to_json(orient='records',double_precision=15)),
           source=dict(label=title,files=[file],filters=[title],metricDefinitions=[
           dict(label='CRPSS · RPSS',definition='1 − 집계 예측 손실 / 동일 사례 평년 손실',sourceLineage=[dict(files=[file])]),
           dict(label='사례 수',definition='발행분과 리드의 조합 수. 과거예측에서는 시험연도도 구분한다.',sourceLineage=[dict(files=[file])])],
           evidenceFlow=[dict(title='기초 손실',detail=file),dict(title='집계',detail=steps)]),
           methods=[dict(language='text',code='gpt/scripts/19_cross_validation.py · '+steps)])
    target=Path('dashboard/src/data.json')
    current=json.loads(target.read_text())
    data['id']=current['id']
    data['buildStatus']='updating'
    target.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))
if __name__=='__main__': run()
