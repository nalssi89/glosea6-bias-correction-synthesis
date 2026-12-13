"""Build dashboard evidence from reviewed outputs without touching the deployment."""
from datetime import datetime, date, timezone
from pathlib import Path
import json
import numpy as np
import pandas as pd
from ocp.pipeline.selection import core, aggregate, RULE, read_config, REPORT
from ocp.pipeline.experiments import SCORES

names = dict(t15m_week="주별 기온",t15m_mon="월별 기온",prcp_week="주별 강수",prcp_mon="월별 강수")
order = ['M0','M1','M2','M3','M4','M5','M6','M7','M7_area','M7_history','M8','M8_history','M10']
queries = {}
def load(file):
    x=pd.read_csv(REPORT/(file+'.csv'))
    if 'var' in x and 'scale' in x:
        x['product']=x['var']+'_'+x.scale
    return x

def add(key,d,source,desc,method,period='2022-03-07 ~ 2026-07-27 발행 · 230회'):
    files=source.split()
    data=d.copy()
    if 'product' in data: data['상품']=data['product'].map(names)
    if 'method' in data: data['기법']=data.method
    metrics=[]
    for col,title,meaning in [('crpss','CRPSS','1 − 평균 CRPS / 평년분포 평균 CRPS. 분포 전체의 오차를 비교한다.'),
        ('rpss','RPSS','1 − 평균 RPS / 평년 평균 RPS. 하위·중간·상위 3분위의 누적확률 오차를 비교한다.'),
        ('rmse','RMSE','면적 및 기간 가중 평균제곱오차의 제곱근. 기온 °C, 강수 mm.'),
        ('bias','평균 편차','예측 앙상블 평균에서 관측을 뺀 값. 기온 °C, 강수 mm.'),
        ('low90','90% 구간','M1과 같은 사례에서 CRPS 차이를 2,000회 재표집. 주 8개 초기일, 월 3개 대상 월 단위의 원형 블록.'),
        ('acc','ACC','각 격자에서 예측과 관측의 평년편차 상관을 구한 뒤 면적 가중평균한다.'),
        ('q','q값','상품 내 403개 격자의 CRPS 차이에 대한 FDR 보정값.')]:
        if col in data:
            metrics.append(dict(label=title,definition=meaning,sourceLineage=[dict(files=files)]))
    if not metrics: metrics=[dict(label=key,definition=desc,sourceLineage=[dict(files=files)])]
    queries[key]=dict(rows=json.loads(data.to_json(orient='records',force_ascii=False,double_precision=14)),
       source=dict(label=desc,files=files,filters=[period],metricDefinitions=metrics,
                   evidenceFlow=[dict(title='프로젝트 검증 결과',detail='gpt/ 아래 '+', '.join(files)),dict(title='산출 방법',detail=method)]),
       methods=[dict(language='text',code=method+' 재생성은 gpt/scripts/18_dashboard.py를 사용한다.')])

def main():
    cfg=read_config(RULE)
    raw=pd.read_parquet(SCORES/'method_comparison.parquet')
    assert len(raw)==65780 and not raw.duplicated(['var','scale','method','init','lead']).any()
    z=core(raw,cfg).copy()
    z['product']=z['var']+'_'+z.scale
    z['year']=z.start.map(lambda n:date.fromordinal(n).year)
    z['season']=z.month.map(lambda n:['겨울','봄','여름','가을'][n%12//3])
    measures=['crps','rps','ref_crps','ref_rps','bias','mae','mse']
    def compute(data,extra):
        keys=['product','method']+extra
        ag=aggregate(data,keys,measures)
        ag['rmse']=np.sqrt(ag.mse)
        counts=data.groupby(keys).agg(cases=('init','size'),periods=('start','nunique'),months=('month','nunique')).reset_index()
        assert np.isfinite(ag[['crpss','rpss']]).all().all()
        return ag.merge(counts,on=keys,validate='one_to_one')
    base=compute(z,[])
    orig=load('method_comparison')
    check=base.merge(orig,on=['product','method'],validate='one_to_one')
    assert len(check)==52
    for k in ['crpss','rpss','mae','rmse','bias','crps']:
        np.testing.assert_allclose(check[k+'_x'],check[k+'_y'],atol=1e-11)
    pop='면적 가중 격자 손실을 같은 대상 기간으로 묶고 시작월과 리드를 각각 균등 가중한다. 24년 고정, W03–06과 M01–03.'
    add('performance',orig.merge(base[['product','method','periods','cases']],on=['product','method']),
        'reports/method_comparison.csv results/scores/method_comparison.parquet','13개 설정의 실제 예측 사후 비교',pop)
    lead=load('method_leads')
    lead['리드']=[('W' if s=='week' else 'M')+f'{l:02d}' for s,l in zip(lead.scale,lead.lead_no)]
    lead['rmse']=np.sqrt(lead.mse)
    assert len(lead)==286
    add('leads',lead,'reports/method_leads.csv','리드별 24년 고정 성능','같은 상품·리드의 발행 230회를 대상 기간 및 시작월로 집계했다.')
    parts=[]
    for k in ['year','season']:
        tab=compute(z,[k])
        tab['구간']=tab[k].astype(str)
        tab['분할']='연도' if k=='year' else '계절'
        parts.append(tab.drop(columns=k))
        assert tab.groupby(['product','method']).cases.sum().sum()==len(z)
    for yr in sorted(z.year.unique()):
        tab=compute(z[z.year!=yr],[])
        tab['구간']=str(yr)
        tab['분할']='연도 제외'
        parts.append(tab)
    seg=pd.concat(parts,ignore_index=True)
    seg['순위']=seg.groupby(['product','분할','구간']).crpss.rank(ascending=False,method='min').astype(int)
    seg.to_csv(REPORT/'method_validation.csv',index=False)
    add('time',seg,'results/scores/method_comparison.parquet','대상 시작일 기준 연도·계절 및 연도 제외 검증',pop+' 연도 제외는 해당 시작연도의 검증 손실만 제외하고 재집계한다. 모형을 재학습하지 않는다.')
    for stage,period in [('A','2023–2025년 157회 · 1993–2016년 24개 분할'),('AT','2026년 12회 · 2017–2021년 시험')]:
        add(stage,load(stage),'reports/'+stage+'.csv','과거예측 검증 '+stage,
            '원천연도 및 날짜 중첩 제외. A는 한 해씩 제외, AT는 1993–2016년 학습 후 5년 별도 시험. 평년과 표본형 기법은 fair 점수 사용.',period)
    op=load('operational')
    op['지역']=op.area.map(dict(all='전체',south='남한',north='북한',jeju='제주',edge='가장자리'))
    op['격자']=op.area.map(dict(all=403,south=178,north=225,jeju=5,edge=159))
    assert len(op)==20
    add('operating',op,'reports/operational.csv','운영 M1 배포 파일 검산','전체 230회 M1. 초기 218회는 24년, 마지막 12회는 월별 기온 24년, 나머지 30년. 제주와 가장자리는 다른 지역과 중첩된다.')
    maps=[]
    for product in names:
        grid=load('map_'+product)
        assert len(grid)==403 and not grid.duplicated(['lat','lon']).any()
        grid['product']=product
        maps.append(grid)
    add('grid',pd.concat(maps),' '.join('reports/map_'+x+'.csv' for x in names),'운영 M1 격자별 성능','0.25° 격자별로 대상 기간, 월, 리드를 균등 집계한 배포 파일의 점수다. 북한 검증 기준은 ERA5다.')
    cal=load('calibration')
    assert np.allclose(cal.groupby(['product','event']).mass.sum(),1)
    cal['구간']=cal.bin.map(lambda b:f'{b*10}–{(b+1)*10}%')
    add('calibration',cal,'reports/calibration.csv','운영 M1 신뢰도 및 PIT','면적 및 기간 가중치를 적용해 확률을 10구간으로 나누고 동률은 고정 난수로 처리한다.')
    st=load('ASOS_outside')
    st['지점군']=np.where(st.outside,'마스크 밖 4곳','마스크 안 62곳')
    add('station',st,'reports/ASOS_outside.csv','남한 66개 ASOS 비교','24년 적합. 예측은 가장 가까운 육상격자에서 추출한다. 유효한 지점 관측과 ASOS 평년 기준으로 검증한다.')
    add('gates',load('decisions'),'reports/decisions.csv','사전 판정과 기간·갱신 비교','B는 고정 후보와 M1, 30은 30년과 24년, C는 최근 오차 갱신과 고정 적합의 차이다. 30년 비교는 마지막 12회에 한정한다.')
    qc=load('QC')
    assert len(qc)==920 and qc['rows'].sum()==15180
    add('qc',qc.groupby('product').agg(files=('init','size'),rows=('rows','sum'),warnings=('warnings','sum'),fallback=('fallback','sum')).reset_index(),
        'reports/QC.csv','배포 파일 품질 관리','영역평균 앙상블 산포가 평년의 1.2배를 넘는 행과 대체 플래그 수를 합산한다.')
    snap=dict(surface='dashboard',title='GloSea6 한반도 예측 성능',generatedAt=datetime.now(timezone.utc).isoformat(),status='reviewed',buildStatus='creating',filters=[],queries=queries)
    (SCORES/'dashboard.json').write_text(json.dumps(snap,ensure_ascii=False,allow_nan=False))
    print({k:len(v['rows']) for k,v in queries.items()})
    print(seg[(seg['분할']=='연도 제외')&(seg['순위']==1)][['product','구간','method','crpss']].to_string(index=False))
if __name__=='__main__':
    main()
