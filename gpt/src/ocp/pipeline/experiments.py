"""Fold-local A / A-T scoring. Each process owns its NetCDF handles."""
import os
from collections import defaultdict
from datetime import date
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from ocp.io import load_cube
from ocp.methods import predict, pooled_rho, match
from ocp.split import past, training
from ocp.verify import score,reference,crps,rps
from ocp.pipeline import setup,default_obs,year,read_config

ROOT=Path('data/interim')
SCORES=Path('results/scores')
VARIABLES=('t15m','prcp')
SCALES=('week','mon')

@lru_cache(maxsize=1)
def context():
    return setup(ROOT,default_obs(),'20240819')

def history_coeff(history,year_out,blocked,cutoff=None):
    # Each issue contributes one coefficient. Repeated dates are not new years.
    values=[]
    for h,y,years,dates,rain in history:
        keep=training(years,dates,year_out,blocked,cutoff=cutoff)
        if keep.sum()>=4:
            values.append(pooled_rho(h[keep],y[keep],rain))
    return np.mean(values,0) if values else None

def get_history(root,init,var,scale,obs,g,target='land',count=52):
    rows=defaultdict(list)
    for stamp in past(init,count):
        if not (Path(root)/stamp).exists() and not (Path(root)/var/'NATIVE'/stamp).exists():
            continue
        c=load_cube(root,stamp,var,scale)
        h=g.project(c['hc'][:24],target)
        y=obs.values(var,c['ht'][:24],target)
        for j in range(len(c['ft'])):
            rows[j].append((h[:,:,j],y[:,j],c['year'][:24],c['ht'][:24,j],var=='prcp'))
    return rows

def historic_correlations(h,o,years,dates,rain,folds,cutoff=None):
    # Precompute per-issue coefficients under source-year exclusion for rolling pooling.
    ans=[]
    for fold in folds:
        mask=training(years,dates,fold,last=2016,cutoff=cutoff)
        ans.append(pooled_rho(h[mask],o[mask],rain))
    return np.stack(ans)

def fold_job(args):
    var,scale,stamps,options,at,target=args
    obs,g=context()
    obs.prepare(g,var,'land')
    obs.prepare(g,var,target)
    rain=var=='prcp'
    folds=list(range(2017,2022) if at else range(1993,2017))
    cutoff=date(2017,1,1).toordinal() if at else None
    rows=[]
    from collections import deque
    hist=defaultdict(lambda:deque(maxlen=52))
    dates=sorted(set(stamps).union(past(stamps[0],52))) if any('history' in op for op in options) else stamps
    # A subset may have gaps. Include every intervening lookback issue.
    if any('history' in op for op in options):
        dates=sorted(set(stamps).union(*(past(d,52) for d in stamps)))
    for stamp in dates:
        c=load_cube(ROOT,stamp,var,scale)
        h=g.project(c['hc'],target)
        ot=obs.values(var,c['ht'],target)
        current=stamp in stamps
        f=g.project(c['fc'],target) if current else None
        for j in range(len(c['ft'])):
            times=c['ht'][:,j]
            x=h[:,:,j]
            y=ot[:,j]
            if current:
                align=None if rain else match(x[:24],f[:,j],c['fid'],False)
                for z,fold in enumerate(folds):
                    test=fold-1993
                    a,b=times[test]
                    use=training(c['year'],times,fold,[(a,b)],cutoff=cutoff)
                    train=x[use]
                    truth=y[use]
                    X=x[test]
                    years=np.array([year(t) for t in times[use,0]])
                    if align:
                        X=X.mean(0)+(X-X.mean(0))*align
                        train=train.mean(1,keepdims=True)+(train-train.mean(1,keepdims=True))*align
                    o=obs.values(var,[a,b])
                    clim=obs.normal(var,scale,a,blocked=[(a,b)],at=at)
                    ref=reference(o,clim,True)
                    lo,hi=np.quantile(clim,[1/3,2/3],axis=0)
                    pool=None
                    if hist[j]:
                        # Additionally purge overlapping valid periods in adjacent source years.
                        prev=[]
                        for coeff,pt,px,py,yrs in hist[j]:
                            overlap=(pt[:,0]<=b)&(pt[:,1]>=a)&(yrs!=fold)&(yrs<=2016)
                            if overlap.any():
                                keep=training(yrs,pt,fold,[(a,b)],cutoff=cutoff)
                                prev.append(pooled_rho(px[keep],py[keep],rain))
                            else:
                                prev.append(coeff[z])
                        pool=np.mean(prev,axis=0)
                    for opt in options:
                        method=opt.split('_')[0]
                        coef=pool if 'history' in opt else None
                        if 'area' in opt:
                            coef=pooled_rho(train,truth,rain).mean()
                        kwargs=dict(pool=coef)
                        hx,fx=(x[use],x[test]) if method in ('M0','M1') else (train,X)
                        p=predict(method,hx,truth,years,fx,year(a),rain,c['hid'],f'{stamp}/{fold}/{j}',**kwargs)
                        if target=='G2':
                            coarse=obs.normal(var,scale,a,'G2',blocked=[(a,b)],at=at)
                            p.values,_=g.detail(p.values,coarse.mean(0),clim,rain)
                            p.flag=np.zeros(len(o),'i1')
                            p.distribution=None
                        empirical=crps(p.values,o)
                        if method=='M10' or (target=='G2' and method in ('M7','M8')):
                            loss=(empirical,rps(p.values,o,lo,hi))
                        else:
                            loss=score(p,o,clim,fair=True,distribution=True)
                        w=g.weight['all']
                        rows.append((var,scale,stamp,fold,j+1,int(a),date.fromordinal(int(a)).month,
                                     opt,w@loss[0],w@loss[1],w@ref[0],w@ref[1],w@empirical,
                                     w@(p.values.mean(0)-o),int(np.count_nonzero(p.flag))))
            if any('history' in op for op in options):
                coef=historic_correlations(x,y,c['year'],times,rain,folds,cutoff)
                hist[j].append((coef,times.copy(),x.copy(),y.copy(),c['year']))
    df=pd.DataFrame(rows,columns='var scale init fold lead start month method crps rps ref_crps ref_rps empirical bias fallback'.split())
    return df

def list_cases():
    return sorted(pd.read_parquet(ROOT/'index.parquet',columns=['init']).init.unique())

def run_folds(stage,workers,options=None,target='land',limit=None):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import yaml
    stamps=list_cases()
    stamps=[s for s in stamps if '20230102'<=s<='20251229'] if stage!='AT' else stamps[-12:]
    if stage=='A1':
        stamps=[s for s in stamps if s.startswith('2024')][::4]
        Path('configs/case_lists/stage1a.yaml').write_text(yaml.safe_dump(stamps))
    stamps=stamps[:limit]
    if options is None:
        options=['M0']+read_config('configs/selection_rule.yaml')['priority']
    jobs=[]
    for var in VARIABLES:
        for scale in SCALES:
            methods=options[var+'_'+scale] if isinstance(options,dict) else options
            chunks=(3 if scale=='week' else 1) if len(stamps)>30 else 1
            for part in np.array_split(stamps,chunks):
                jobs.append((var,scale,part.tolist(),methods,stage=='AT',target))
    SCORES.mkdir(exist_ok=True,parents=True)
    name=stage+('_G2' if target=='G2' else '')+('_sample' if limit else '')
    results=[]
    with ProcessPoolExecutor(workers,mp_context=get_context('spawn')) as ex:
        for i,result in enumerate(ex.map(fold_job,jobs)):
            results.append(result)
            print(name,i+1,'/',len(jobs),len(result),flush=True)
    df=pd.concat(results,ignore_index=True)
    df.to_parquet(SCORES/(name+'.parquet'),index=False)
    return df
