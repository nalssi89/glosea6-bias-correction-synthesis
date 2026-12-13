"""Exploratory contrasts only. No deployment changes."""
from pathlib import Path
import numpy as np
import pandas as pd
from ocp.pipeline.selection import validate,core,REPORT,RULE,read_config,aggregate
from ocp.pipeline.experiments import SCORES,ROOT,context,list_cases,load_cube,year
from ocp.methods import trend
from ocp.verify import crps,rps
from ocp.verify.bootstrap import weights

def run():
    cfg=validate()
    r=read_config(RULE)
    rows=[]
    diagnostics=[]
    trend_scores=[]
    o,g=context()
    for key,selected in cfg['methods'].items():
        v,s=key.split('_')
        o.prepare(g,v,'land')
        d=core(pd.read_parquet(SCORES/(key+'.parquet')),r)
        d=d[d.area=='all']
        for option in [cfg['reserve'][key],'unaligned']:
            block=d.pivot(index=['init','start','month','lead'],columns='method',values='crps').reset_index()
            w=weights(block,s,r)
            loss=w@(block[option]-block.M1).to_numpy()
            p=(1+(np.abs(loss[1:]-loss[0])>=abs(loss[0])).sum())/len(loss)
            rows.append([key,option,loss[0],p])
        for init in list_cases()[-12:]:
            c=load_cube(ROOT,init,v,s)
            y=o.values(v,c['ht'])
            h=g.project(c['hc']).mean(1)
            for j in range(len(c['ft'])):
                yrs=np.array([year(a) for a in c['ht'][:24,j,0]])
                for z in range(24,29):
                    a,b=c['ht'][z,j]
                    D=y[z,j]-y[:24,j].mean(0)
                    H=h[z,j]-h[:24,j].mean(0)
                    w=g.weight['all']
                    diagnostics.append([key,init,j+1,z+1993,D@w,H@w,(H-D)@w])
                    if j+1 not in r['core'][s]: continue
                    cl=o.normal(v,s,a,at=True)
                    tx,fx=trend(y[:24,j],yrs,year(a))
                    x=y[:24,j]-tx+fx
                    if v=='prcp': x=np.maximum(0,x)
                    ll,hh=np.quantile(cl,[1/3,2/3],axis=0)
                    obs=y[z,j]
                    from datetime import date
                    trend_scores.append([key,j+1,z+1993,int(a),date.fromordinal(int(a)).month,
                        w@crps(x,obs,True),w@rps(x,obs,ll,hh,True),w@crps(cl,obs,True),w@rps(cl,obs,ll,hh,True)])
    tab=pd.DataFrame(rows,columns=['product','comparison','diff_vs_M1','p']).sort_values('p')
    tab['holm']=np.minimum(1,np.maximum.accumulate(tab.p.to_numpy()*np.arange(len(tab),0,-1)))
    tab.to_csv(REPORT/'exploratory.csv',index=False)
    warm=pd.DataFrame(diagnostics,columns='product init lead fold observed model excess'.split())
    warm.to_csv(REPORT/'AT_changes.csv',index=False)
    annual=warm.groupby(['product','lead','fold'])[['observed','model','excess']].mean()
    stats=annual.groupby(level=[0,1]).mean()
    stats['se']=annual.excess.groupby(level=[0,1]).sem()
    stats.to_csv(REPORT/'AT_lead.csv')
    df=pd.DataFrame(trend_scores,columns='product lead fold start month crps rps ref_crps ref_rps'.split())
    aggregate(df,['product','fold']).to_csv(REPORT/'AT_trend.csv',index=False)
if __name__=='__main__':
    run()
