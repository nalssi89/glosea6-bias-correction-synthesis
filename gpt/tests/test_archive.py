from datetime import date
import json
import numpy as np
import pytest
from ocp.pipeline.experiments import ROOT,context,list_cases,load_cube,read_config,default_obs
from ocp.pipeline.cli import forecast,run
from ocp.pipeline import year

pytestmark=pytest.mark.skipif(not (ROOT/'index.parquet').exists(),reason='requires ingested archive')

def test_masks_and_dates():
    o,g=context()
    assert [a.sum() for a in g.region.values()]==[403,178,225,5,159]
    assert len(g.cells)==871 and len(g.coarse)==107 and g.outside.sum()==4
    n=[]
    counts=[]
    end=0
    cross=0
    for scale in ['week','mon']:
        times=[]
        for init in list_cases():
            c=load_cube(ROOT,init,'t15m',scale)
            if scale=='week':
                n.append(len(c['year']))
                cross+=sum(year(a)!=year(b) for a,b in c['ft'])
            times.extend(b for a,b in c['ht'][23] if year(b)>2016)
        end=max(end,max(times))
        counts.append(len(times))
    assert counts==[136,104] and cross==24
    assert date.fromordinal(int(end))==date(2017,3,31)
    assert len(n)==230 and sum(n)==5592

@pytest.mark.parametrize('init,m,k',[('20220829',24,40),('20240819',56,84),('20260209',70,84),
                                  ('20260406',58,52),('20260727',70,84)])
def test_issues(init,m,k):
    week,month=[load_cube(ROOT,init,'prcp',s) for s in ('week','mon')]
    assert len(week['fid'])==m and len(month['fid'])==k
    if init=='20260209':
        assert (week['fc'][:,3].max((1,2))==0).any()

def test_replay(tmp_path):
    init='20240819'
    cfg='configs/experiment.yaml'
    first=tmp_path/'one'
    second=tmp_path/'two'
    run(init,str(ROOT),default_obs(),cfg,first)
    run(init,str(ROOT),default_obs(),cfg,second,first/'run_manifest.json')
    for f in first.glob('*.nc'):
        import netCDF4 as nc
        with nc.Dataset(f) as a,nc.Dataset(second/f.name) as b:
            for key in a.variables:
                np.testing.assert_array_equal(a[key][:],b[key][:])
    assert (first/'area_summary.csv').read_bytes()==(second/'area_summary.csv').read_bytes()

def test_no_future_observations():
    o,g=context()
    cfg=read_config('configs/experiment.yaml')
    cfg['methods']['prcp_mon']='M6'
    def issue():
        return forecast(ROOT,'20240819','prcp','mon',o,g,cfg)[1:3]
    p,cl=issue()
    values=o.series['prcp','land'][0]
    start=date(2022,1,1).toordinal()-o.first
    copy=values[start:].copy()
    try:
        values[start:]=np.nan
        q,qcl=issue()
        np.testing.assert_array_equal(cl,qcl)
        for a,b in zip(p,q):
            np.testing.assert_array_equal(a.values,b.values)
    finally:
        values[start:]=copy

@pytest.mark.parametrize('stamp',['20220829','20240819','20260209','20260406','20260727'])
def test_isolated_issue(tmp_path,stamp):
    import netCDF4 as nc
    import pandas as pd
    from ocp.pipeline.deploy import CONFIG
    from ocp.pipeline.experiments import SCORES
    from pathlib import Path
    import shutil
    config=CONFIG if Path(CONFIG).is_file() else 'configs/experiment.yaml'
    archive=tmp_path/'archive'
    shutil.copytree(ROOT/stamp,archive/stamp)
    path=tmp_path/'outputs'
    run(stamp,archive,default_obs(),config,path)
    assert len(list(path.glob('*.nc')))==4
    ref=Path('results/operational')/stamp
    if ref.is_dir() and config==CONFIG:
        for f in path.glob('*.nc'):
            with nc.Dataset(f) as first,nc.Dataset(ref/f.name) as second:
                for key in first.variables:
                    np.testing.assert_array_equal(first[key][:],second[key][:])
    run(stamp,archive,default_obs(),config,path/'kma62',target='kma62')
    outputs=list((path/'kma62').glob('*.csv*'))
    assert len(outputs)==4
    for csv in outputs:
        df=pd.read_csv(csv)
        cols=pd.read_parquet(ROOT/(csv.name.split('.')[0]+'.parquet')).columns
        assert set(df.columns)-{'SOURCE_FILE'}==set(cols)
        assert df.LEAD.nunique()==11

def test_operational_alignment_and_update():
    o,g=context()
    cfg=read_config('configs/experiment.yaml')
    cfg['methods']['prcp_week']={'default':'M6','1':'M1'}
    cfg['alignment']=3
    c,p,*_=forecast(ROOT,'20240819','prcp','week',o,g,cfg)
    assert all(len(v.values)==56 for v in p)
    assert not p[0].groups and len(p[2].groups)==18
    cfg['methods']['prcp_week']='M1'
    cfg['causal']={'prcp_week':True}
    c,p,_,state=forecast(ROOT,'20220411','prcp','week',o,g,cfg)
    assert state['shifts'][0]['count']==4 and state['shifts'][-1]['count']==0
    replay=forecast(ROOT,'20220411','prcp','week',o,g,cfg,state=state)[1]
    for a,b in zip(p,replay):
        np.testing.assert_array_equal(a.values,b.values)
