"""Exploratory HCST sensitivity only. Does not update the pre-registered choices."""
from concurrent.futures import ProcessPoolExecutor
from datetime import date,timedelta
from hashlib import sha256
import numpy as np
import pandas as pd
from ocp.pipeline.experiments import ROOT,context,load_cube,read_config,year,SCORES
from ocp.pipeline.selection import REPORT,validate,aggregate,RULE
from ocp.methods import match,predict
from ocp.split import training
from ocp.verify import score,reference

def dequantize(x,dates,stamp):
    step=(dates[...,1]-dates[...,0]+1)*.864
    seed=int.from_bytes(sha256(('4612/'+stamp).encode()).digest()[:8])
    u=np.random.default_rng(seed).random(x.shape)
    return x+np.where(x>0,u-.5,u*.5)*step[:,None,:,None,None]

def trial(job):
    key,method,stamps=job
    var,scale=key.split('_')
    r=read_config(RULE)
    o,g=context()
    o.prepare(g,var,'land')
    rain=var=='prcp'
    rows=[]
    for stamp in stamps:
        cubes=[]
        for step in range(-2,3):
            init=(date.fromisoformat(stamp)+timedelta(weeks=step)).strftime('%Y%m%d')
            cubes.append(load_cube(ROOT,init,var,scale))
        source=cubes[2]
        f=g.project(source['fc'])
        h=np.stack([g.project(c['hc']) for c in cubes])
        periods=np.stack([c['ht'] for c in cubes])
        obs=o.values(var,periods)
        if rain:
            jitter=g.project(dequantize(source['hc'],source['ht'],stamp))
        for lead in r['core'][scale]:
            j=lead-1
            align=None if rain else match(h[2,:,:,j],f[:,j],source['fid'],False)
            for fold,yr in enumerate(source['year']):
                a,b=periods[2,fold,j]
                y=obs[2,fold,j]
                clim=o.normal(var,scale,a,blocked=[(a,b)])
                ref=reference(y,clim,True)
                patterns=[('k0',[2]),('k1',[1,2]),('k2',[0,1,2]),('center1',[1,2,3]),('center2',list(range(5)))]
                if rain: patterns.append(('jitter',[2]))
                for label,sel in patterns:
                    u=periods[sel,:,j].reshape(-1,2)
                    use=training(np.tile(source['year'],len(sel)),u,yr,[(a,b)])
                    target=obs[sel,:,j].reshape(-1,403)[use]
                    x=h[sel,:,:,j].reshape(-1,7,403) if label!='jitter' else jitter[:,:,j]
                    raw=h[2,fold,:,j] if label!='jitter' else jitter[fold,:,j]
                    X=x[use]
                    if align:
                        X=X.mean(1,keepdims=True)+(X-X.mean(1,keepdims=True))*align
                        raw=raw.mean(0)+(raw-raw.mean(0))*align
                    times=[year(t) for t in u[use,0]]
                    p=predict(method,X,target,times,raw,year(a),rain,source['hid'],f'{stamp}/{yr}/{j}')
                    c,d=score(p,y,clim,True)
                    w=g.weight['all']
                    rows.append((key,method,label,stamp,yr,lead,int(a),date.fromordinal(int(a)).month,len(X),
                                 len(np.unique(u[use],axis=0)),c@w,d@w,ref[0]@w,ref[1]@w))
    return pd.DataFrame(rows,columns='product method window init year lead start month samples periods crps rps ref_crps ref_rps'.split())

def run():
    jobs=[(k,v,read_config('configs/case_lists/stage1a.yaml')) for k,v in validate()['methods'].items()]
    with ProcessPoolExecutor(4) as ex:
        d=pd.concat(ex.map(trial,jobs),ignore_index=True)
    d.to_parquet(SCORES/'sensitivity.parquet',index=False)
    tab=aggregate(d,['product','method','window'],['crps','rps','ref_crps','ref_rps','samples','periods'])
    tab.to_csv(REPORT/'sensitivity.csv',index=False)
    print(tab.to_string(index=False))
if __name__=='__main__':
    run()
