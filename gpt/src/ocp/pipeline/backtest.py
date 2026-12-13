"""FCST hindcast-trained benchmarks. Observation updates use completed periods only."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import json
import numpy as np
import pandas as pd
from ocp.clim import normal_times
from ocp.io import load_cube, require, sha
from ocp.methods import match,predict,trend,pooled_rho
from ocp.pipeline import year
from ocp.pipeline.selection import LOCK,validate
from ocp.pipeline.experiments import context,list_cases,ROOT,SCORES,VARIABLES,SCALES
from ocp.verify import crps,rps
from ocp.split import available

def losses(x,y,lo,hi):
    err=x.mean(0)-y
    return np.stack([crps(x,y),rps(x,y,lo,hi),err,abs(err),err**2,
                     x.var(0,ddof=1),((x<lo).mean(0)-(y<lo))**2,((x>hi).mean(0)-(y>hi))**2])

def correction(history,init,delay,extended):
    # One update per completed target period. Duplicate monthly forecasts are averaged.
    valid=defaultdict(list)
    for a,b,e in history:
        if available(b,init,delay) and (not extended or year(a)>2022):
            valid[b].append(e)
    value=0.
    for end,rows in sorted(valid.items()):
        value=.9*value+.1*np.mean(rows,0)
    return value,len(valid),max(valid,default=0)

def evaluate(job):
    var,scale,cfg=job
    o,g=context()
    o.prepare(g,var,'land')
    o.prepare(g,var,'station')
    key=var+'_'+scale
    candidate=cfg['methods'][key]
    reserve=cfg['reserve'][key]
    rain=var=='prcp'
    stats=[]
    station=[]
    maps=[]
    periods=[]
    history=defaultdict(list)
    coeff=defaultdict(list)
    dates=[]
    for i,init in enumerate(list_cases()):
        c=load_cube(ROOT,init,var,scale)
        ext=len(c['year'])==30
        regime='extended' if ext else ('early' if i<32 else 'main')
        H=g.project(c['hc'])
        F=g.project(c['fc'])
        Y=o.values(var,c['ht'])
        require(c['ht'][:,:,1].max()<date.fromisoformat(init).toordinal(),'future observations')
        for j,(a,b) in enumerate(c['ft']):
            tag=(var,scale,init,regime,j+1,int(a),date.fromordinal(int(a)).month)
            clim=o.normal(var,scale,a)
            lo,hi=np.quantile(clim,[1/3,2/3],axis=0)
            y=o.values(var,[a,b])
            sy=o.values(var,[a,b],'station')
            scl=o.normal(var,scale,a,'station')
            slo,shi=np.nanquantile(scl,[1/3,2/3],axis=0)
            refs=losses(clim,y,lo,hi)[:2]
            sref=losses(scl,sy,slo,shi)[:2]
            raw=F[:,j]
            years=np.array([year(t) for t in c['ht'][:,j,0]])
            h=H[:,:,j]
            obs=Y[:,j]
            dates.append(dict(init=init,lead=j+1,fit24=c['ht'][:24,j].tolist(),
                              additional=c['ht'][24:,j].tolist(),clim=normal_times(a,scale).tolist()))
            tx,fx=trend(obs[:24],years[:24],year(a))
            forecasts={'trend':(np.maximum(0,obs[:24]-tx+fx) if rain else obs[:24]-tx+fx,0)}
            for n in ([24,30] if ext else [24]):
                alignment=match(h[:n],raw,c['fid'],rain)
                for name in (dict.fromkeys(['M0','M1','M5',candidate,reserve,'unaligned']) if n==24
                             else dict.fromkeys(['M1',candidate])):
                    method=candidate if name=='unaligned' else name
                    base=method.split('_')[0]
                    pool=None
                    if 'history' in method and coeff[j]:
                        pool=np.mean(coeff[j][-52:],axis=0)
                    if 'area' in method:
                        pool=pooled_rho(h[:n],obs[:n],rain).mean()
                    pred=predict(base,h[:n],obs[:n],years[:n],raw,year(a),rain,c['fid'],
                        f"{cfg['seed']}/{init}/{key}/{j}",alignment=None if name=='unaligned' else alignment,
                        pool=pool,clim=clim)
                    label=name+('_30' if n==30 else '')
                    forecasts[label]=(pred.values,np.count_nonzero(pred.flag))
            coeff[j].append(pooled_rho(h[:24],obs[:24],rain))
            updates={}
            for name in dict.fromkeys([candidate,'M1']):
                v,flag=forecasts[name+('_30' if ext else '')]
                shift,count,last=correction(history[j,name],init,cfg['delay_days'],ext)
                require(last==0 or available(last,init,cfg['delay_days']),'update leak')
                updates[name+'_C']=(np.maximum(0,v+shift) if rain else v+shift,flag)
                history[j,name].append((a,b,y-v.mean(0)))
            forecasts.update(updates)
            for name,(x,flag) in forecasts.items():
                loss=losses(x,y,lo,hi)
                for area,w in g.weight.items():
                    stats.append((*tag,name,area,*(loss@w),*(refs@w),flag,count,last))
                    if area in ('all','south','north'):
                        rc=clim@w
                        ll,hh=np.quantile(rc,[1/3,2/3])
                        stats.append((*tag,name,'avg_'+area,*losses(x@w,y@w,ll,hh),
                                      *losses(rc,y@w,ll,hh)[:2],flag,count,last))
                if name in ('M0','M1',candidate):
                    sx=x[:,g.near]
                    sl=losses(sx,sy,slo,shi)
                    for k in range(len(sy)):
                        station.append((*tag,name,int(o.stn[k]),k>=62,g.outside[k],*sl[:4,k],*sref[:,k]))
                    maps.append(np.stack([*loss[:4],*refs,(x<lo).mean(0),(y<lo),(x>hi).mean(0),(y>hi),
                        ((x<y).mean(0)+(x<=y).mean(0))/2,x.mean(0)-clim.mean(0),y-clim.mean(0)]).astype('f4'))
                    periods.append((*tag,name))
    prefix='var scale init regime lead start month method '
    df=pd.DataFrame(stats,columns=(prefix+'area crps rps bias mae mse spread brier_bn brier_an ref_crps ref_rps fallback updates latest').split())
    require(np.isfinite(df[['crps','rps','ref_crps','ref_rps']]).all().all(),'invalid B')
    df.to_parquet(SCORES/(key+'.parquet'),index=False)
    pd.DataFrame(station,columns=(prefix+'station jeju outside crps rps bias mae ref_crps ref_rps').split()).to_parquet(SCORES/('asos_'+key+'.parquet'),index=False)
    pd.DataFrame(periods,columns=prefix.split()).to_parquet(SCORES/('map_'+key+'.parquet'),index=False)
    np.save(SCORES/('map_'+key+'.npy'),np.stack(maps))
    (SCORES/('dates_'+key+'.json')).write_text(json.dumps(dates))
    return key,len(df)

def run(workers=4):
    cfg=validate()
    signature=sha(LOCK)
    (SCORES/'locked.json').write_text(json.dumps({'config':cfg,'sha':signature},indent=2))
    with ProcessPoolExecutor(workers) as ex:
        for result in ex.map(evaluate,[(v,s,cfg) for v in VARIABLES for s in SCALES]):
            print(result,flush=True)
    require(signature==sha(LOCK),'candidate changed')
