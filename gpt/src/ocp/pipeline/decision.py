"""Stage 2. Do not promote a runner-up after seeing the FCST scores."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from ocp.io import require,sha
from ocp.pipeline.selection import REPORT,RULE,LOCK,read_config,validate,aggregate,core,LOSSES
from ocp.pipeline.experiments import SCORES
from ocp.verify.bootstrap import weights,interval

def frame(d,option,mode):
    if mode=='C':
        mask=np.where(d.regime=='extended',option+'_30',option)
        a=d[d.method==option+'_C']
        b=d[d.method==mask]
    elif mode=='30':
        a=d[d.method==option+'_30']
        b=d[(d.method==option)&(d.regime=='extended')]
    else:
        a=d[d.method==option]
        b=d[d.method=='M1']
    idx=['lead','start','init','month','area']
    paired=a.merge(b,on=idx,validate='one_to_one',suffixes=('_a','_b'))
    require(len(paired)==len(a)==len(b) and len(a)>0,'not paired')
    return paired

def gates(d,key,method,mode,r,records,length=None):
    scale=d.scale.iloc[0]
    pair=frame(d,method,mode)
    passed={}
    for group,leads in [('core',r['core'][scale])]+([('early',[1,2]),('late',[7,8])] if scale=='week' else []):
        subset=pair[pair.lead.isin(leads)]
        cases=subset[subset.area=='all'].sort_values(['lead','init'])
        W=weights(cases,scale,r,length)
        tests=[('all','crps')]
        if group=='core':
            tests.extend([('south','crps'),('north','crps'),('all','rps')])
        ok=True
        for area,metric in tests:
            data=subset[subset.area==area].sort_values(['lead','init'])
            require(np.array_equal(data[['lead','init']],cases[['lead','init']]),'case mismatch')
            x,y=[data[metric+'_'+suffix].to_numpy() for suffix in ('a','b')]
            diff,low,high=interval(W,x,y,r['alpha'])
            ref=W[0]@y
            margin=r['margin']*ref
            strict=(group,area,metric)==('core','all','crps') and mode!='30'
            passed_test=diff<=margin if mode=='30' else (high<0 if strict else high<=margin)
            ok=ok and passed_test
            records.append(dict(product=key,experiment=mode,method=method,group=group,area=area,
                         metric=metric,n=len(data),periods=data.start.nunique(),loss=ref+diff,baseline=ref,
                         diff=diff,low=low,high=high,limit=0. if strict else margin,passed=passed_test,
                         block=length or r['blocks'][scale]))
        passed[group]=bool(ok)
    return passed

def decide():
    r=read_config(RULE)
    cfg=validate()
    require(json.loads((SCORES/'locked.json').read_text())['sha']==sha(LOCK),'not the frozen config')
    deploy=read_config('configs/experiment.yaml')
    deploy.update(status='verified',rule_sha=sha(RULE),candidate_sha=sha(LOCK),training_by_product={},causal={})
    rows=[]
    extra=[]
    reports=[]
    stations=[]
    for key,method in cfg['methods'].items():
        d=pd.read_parquet(SCORES/(key+'.parquet'))
        require(d.init.nunique()==230,'missing FCST')
        reports.append(d)
        stations.append(pd.read_parquet(SCORES/('asos_'+key+'.parquet')))
        week=key.endswith('week')
        if method!='M1':
            result=gates(d,key,method,'B',r,rows)
            for n in ([4,12] if week else [2,6]):
                gates(d,key,method,'B',r,extra,n)
            if result['core']:
                selected={'default':method}
                for group,leads in [('early',[1,2]),('late',[7,8])]:
                    if not result.get(group,True):
                        selected.update({str(j):'M1' for j in leads})
                deploy['methods'][key]=method if len(selected)==1 else selected
        # C and the training extension use the method actually retained per lead.
        opted=deploy['methods'][key]
        compare=opted['default'] if isinstance(opted,dict) else opted
        current=d.copy()
        if isinstance(opted,dict):
            exception=d.lead.isin([int(k) for k in opted if k!='default'])
            current=current.loc[~exception|d.method.isin(['M1','M1_30','M1_C'])].copy()
            current.loc[exception.loc[current.index],'method']=current.loc[exception.loc[current.index],'method'].str.replace('M1',compare,regex=False)
        extend=gates(current,key,compare,'30',r,rows)['core']
        deploy['training_by_product'][key]=30 if extend else 24
        updated=gates(current,key,compare,'C',r,rows)
        deploy['causal'][key]=bool(extend and all(updated.values()))
    scores=pd.concat(reports,ignore_index=True)
    keys=['var','scale','method','area']
    metrics=LOSSES+['mae','mse','bias','spread','brier_bn','brier_an']
    main=core(scores,r)
    def table(d,labels,filename):
        tab=aggregate(d,labels,metrics)
        sizes=d.groupby(labels).agg(cases=('init','size'),periods=('start','nunique'),simple=('crps','mean'),fallback=('fallback','sum')).reset_index()
        tab=tab.merge(sizes,on=labels)
        tab['rmse']=np.sqrt(tab.mse)
        tab['spread_error']=np.sqrt(tab.spread/tab.mse)
        tab.to_csv(REPORT/filename,index=False)
    table(main,keys,'BC.csv')
    table(main,keys+['regime'],'regimes.csv')
    table(scores.assign(lead_no=scores.lead),keys+['lead_no'],'lead.csv')
    stations=core(pd.concat(stations,ignore_index=True),r).dropna(subset=LOSSES)
    for group in ['station','outside','jeju']:
        aggregate(stations,['var','scale','method',group],LOSSES+['mae','bias']).to_csv(REPORT/('ASOS_'+group+'.csv'),index=False)
    pd.DataFrame(rows).to_csv(REPORT/'decisions.csv',index=False)
    pd.DataFrame(extra).to_csv(REPORT/'block_sensitivity.csv',index=False)
    Path('configs/operational.yaml').write_text(yaml.safe_dump(deploy,sort_keys=False))
    print(yaml.safe_dump(deploy))
