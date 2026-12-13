"""Freeze candidates before reading any FCST verification losses."""
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
import yaml
from ocp.io import require,sha
from ocp.pipeline import read_config
from ocp.pipeline.experiments import SCORES
RULE=Path('configs/selection_rule.yaml')
LOCK=Path('configs/candidate.yaml')
REPORT=Path('reports')
LOSSES=['crps','rps','ref_crps','ref_rps']

def aggregate(d,keys,metrics=LOSSES):
    # Cases sharing target period and lead count only once. Missing months drop.
    fields=keys+['lead','month','start']
    a=d.groupby(fields,observed=True)[metrics].mean()
    for i in range(3):
        a=a.groupby(level=list(range(len(fields)-i-1))).mean()
    a['crpss']=1-a.crps/a.ref_crps.replace(0,np.nan)
    a['rpss']=1-a.rps/a.ref_rps.replace(0,np.nan)
    return a.reset_index()

def core(d,r):
    return d.loc[((d.scale=='week')&d.lead.isin(r['core']['week']))|
                 ((d.scale=='mon')&d.lead.isin(r['core']['mon']))]

def choose():
    r=read_config(RULE)
    cfg=read_config('configs/experiment.yaml')
    cfg.update(status='frozen',rule_sha=sha(RULE),reserve={},training=24)
    for stage in ('A1','AT','A','A_G2'):
        p=SCORES/(stage+'.parquet')
        if stage=='A_G2' and not p.exists(): continue
        data=pd.read_parquet(p)
        d=core(data,r)
        keys=['var','scale','method']
        byyear=aggregate(d,keys+['fold'],LOSSES+['bias','empirical','fallback'])
        byyear.to_csv(REPORT/(stage+'_years.csv'),index=False)
        tab=byyear.groupby(keys).mean().drop(columns=['crpss','rpss','fold']).reset_index()
        for m in ['crps','rps']:
            tab[m+'s']=1-tab[m]/tab['ref_'+m]
        if stage=='A':
            require(len(data)==157*24*22*(1+len(r['priority'])),'incomplete A')
            cfg['stage_a_sha']=sha(p)
            draws=np.random.default_rng(r['seed']).integers(0,24,(r['replicates'],24))
            for (v,s),group in byyear.groupby(['var','scale']):
                wide=group.pivot(index='fold',columns='method',values='crps')[r['priority']]
                require(wide.shape[0]==24 and wide.notna().all().all(),'unpaired A')
                best=wide.mean().idxmin()
                x=wide.to_numpy()
                diff=(x-wide[best].to_numpy()[:,None])[draws].mean(1)
                low,high=np.quantile(diff,[r['alpha']/2,1-r['alpha']/2],axis=0)
                eligible=[]
                for i,m in enumerate(wide.columns):
                    mask=(tab['var']==v)&(tab.scale==s)&(tab.method==m)
                    tab.loc[mask,['best','lower','upper']]=[best,low[i],high[i]]
                    if low[i]<=0<=high[i]: eligible.append(m)
                ranking=eligible+[m for m in wide.mean().sort_values().index if m not in eligible]
                cfg['methods'][v+'_'+s]=ranking[0]
                cfg['reserve'][v+'_'+s]=ranking[1]
        tab.sort_values(['var','scale','crps']).to_csv(REPORT/(stage+'.csv'),index=False)
    LOCK.write_text(yaml.safe_dump(cfg,sort_keys=False))
    print(LOCK.read_text(),sha(LOCK))

def validate():
    cfg=read_config(LOCK)
    require(cfg['rule_sha']==sha(RULE) and cfg['stage_a_sha']==sha(SCORES/'A.parquet'),'selection changed')
    return cfg
