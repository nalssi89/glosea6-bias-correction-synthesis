"""S fits and R replay, kept separate from grid selection."""
from datetime import date
from pathlib import Path
import io
import numpy as np
import pandas as pd
from ocp.pipeline.experiments import ROOT,SCORES,context,list_cases,VARIABLES,SCALES
from ocp.pipeline.selection import validate,aggregate,core,RULE,read_config,REPORT
from ocp.pipeline.backtest import losses
from ocp.pipeline import year
from ocp.io import stream,load_cube,require
from ocp.methods import predict,match
from ocp.clim import normal_times

def pretask_daily():
    with stream(next(Path('../Pre_Task').glob('*.gz'))) as tar:
        for member in tar:
            if 'asos_kma_daily' in member.name and member.isfile():
                d=pd.read_csv(io.BytesIO(tar.extractfile(member).read()),
                              compression='gzip' if member.name.endswith('gz') else None,dtype={'DATE':str})
                d.index=[date.fromisoformat(s).toordinal() for s in d.DATE]
                require(np.all(np.diff(d.index)==1),'Pre_Task calendar')
                return d

def run():
    cfg=validate()
    o,g=context()
    daily=pretask_daily()
    keys=['INIT_DATE','VARIABLE','LEAD']
    members=pd.read_parquet(ROOT/'glosea6_asos_corrected_members.parquet').groupby(keys).VALUE
    values={k:d.to_numpy() for k,d in members}
    prob=pd.read_parquet(ROOT/'glosea6_asos_probability.parquet').set_index(keys)
    results=[]
    for var in VARIABLES:
        rain=var=='prcp'
        dailyv=daily[var.upper()].to_numpy()
        prefix=np.r_[0,np.cumsum(dailyv)]
        def actual(period):
            a,b=(np.array(period)-daily.index.min()).T
            require((a>=0).all() and (b<len(daily)).all(),'Pre_Task date range')
            return (prefix[b+1]-prefix[a])/(1 if rain else b+1-a)
        for scale in SCALES:
            key=var+'_'+scale
            for target in ('kma62','station'):
                o.prepare(g,var,target)
            for init in list_cases():
                c=load_cube(ROOT,init,var,scale)
                for target in ('kma62','station'):
                    h=g.project(c['hc'][:24],target)
                    f=g.project(c['fc'],target)
                    t=o.values(var,c['ht'][:24],target)
                    for j,(a,b) in enumerate(c['ft']):
                        tag=(var,scale,init,'2022' if init[:4]=='2022' else '2023+',j+1,int(a),date.fromordinal(int(a)).month)
                        if target=='kma62' and b<=daily.index.max():
                            idx=(init,var,scale[0].upper()+f'{j+1:02d}')
                            x=values[idx]
                            p=prob.loc[idx]
                            y=actual([a,b])
                            cl=actual(normal_times(a,scale))
                            for name,(lo,hi) in [('original',(p.P33,p.P66)),('obs_clim',np.quantile(cl,[1/3,2/3]))]:
                                score=losses(x,y,lo,hi)
                                if name=='original':
                                    score[1]=(p.PROB_BN-(y<lo))**2+(p.PROB_AN-(y>hi))**2
                                results.append((*tag,'R',name,'kma62',0,*score[:4],*losses(cl,y,lo,hi)[:2]))
                        y=o.values(var,[a,b],target)
                        cl=o.normal(var,scale,a,target)
                        keep=np.isfinite(y)&np.isfinite(t[:,j]).all(0)&np.isfinite(cl).all(0)
                        y=y[keep]
                        cl=cl[:,keep]
                        lo,hi=np.quantile(cl,[1/3,2/3],axis=0)
                        reference=losses(cl,y,lo,hi)[:2]
                        train=h[:,:,j][:,:,keep]
                        fc=f[:,j][:,keep]
                        years=np.array([year(r) for r in c['ht'][:24,j,0]])
                        align=match(train,fc,c['fid'],rain)
                        for method in dict.fromkeys(['M0','M1','M5',cfg['methods'][key]]):
                            pred=predict(method.split('_')[0],train,t[:,j][:,keep],years,fc,year(a),rain,
                                c['fid'],f"{cfg['seed']}/{init}/{key}/{j}",alignment=align,clim=cl)
                            scores=losses(pred.values,y,lo,hi)
                            for col,k in enumerate(np.flatnonzero(keep)):
                                area='kma62' if target=='kma62' else ('inland' if k<62 else 'jeju')
                                results.append((*tag,'S',method,area,0 if target=='kma62' else int(o.stn[k]),
                                                *scores[:4,col],*reference[:,col]))
            print(key,flush=True)
    df=pd.DataFrame(results,columns='var scale init regime lead start month track method area station crps rps bias mae ref_crps ref_rps'.split())
    df.to_parquet(SCORES/'stations.parquet',index=False)
    keys=['var','scale','track','method','area']
    d=core(df,read_config(RULE))
    aggregate(d,keys+['regime']).to_csv(REPORT/'RS_by_period.csv',index=False)
    aggregate(d,keys+['station']).to_csv(REPORT/'stations.csv',index=False)
    aggregate(d,keys).to_csv(REPORT/'RS.csv',index=False)
