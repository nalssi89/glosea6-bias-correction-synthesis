"""Regime and seasonal member diagnostics on the native grid."""
from datetime import date
import numpy as np
import pandas as pd
from ocp.pipeline.experiments import ROOT,context,list_cases,load_cube,VARIABLES,SCALES
from ocp.pipeline.selection import REPORT
from ocp.methods import bundle,match

def corr(a,b):
    return np.corrcoef(a.ravel(),b.ravel())[0,1]

def run():
    rows=[]
    pairs=[]
    spacing=[]
    o,g=context()
    for var in VARIABLES:
        for scale in SCALES:
            prev=None
            for i,stamp in enumerate(list_cases()):
                c=load_cube(ROOT,stamp,var,scale)
                f,h=c['fc'].astype(float),c['hc'].astype(float)
                r='early' if i<32 else ('main' if i<218 else 'extended')
                for j,(a,b) in enumerate(c['ft']):
                    x,y=f[:,j],h[:,:,j]
                    if var=='prcp':
                        x=x/(b-a+1)
                        y=y/(c['ht'][:,j,1]-c['ht'][:,j,0]+1)[:,None,None,None]
                    t=date.fromordinal(int(a))
                    raw=g.project(x)
                    train=g.project(y)
                    m=match(train,raw,c['fid'],var=='prcp')
                    if var=='prcp':
                        raw=bundle(raw,c['fid'],m)[0]
                    else:
                        train=train.mean(1,keepdims=True)+m*(train-train.mean(1,keepdims=True))
                    rows.append([var,scale,r,stamp,j+1,['DJF','MAM','JJA','SON'][(t.month%12)//3],
                                 len(x),x.mean(),y.mean(),x.std(0,ddof=1).mean(),y.std(1,ddof=1).mean(),
                                 (x==0).mean(),(y==0).mean(),m,raw.std(0,ddof=1).mean(),train.std(1,ddof=1).mean(),
                                 (raw==0).mean(),(train==0).mean(),np.quantile(raw,.9),np.quantile(train,.9)])
                    if var=='t15m' and stamp[:4] in ('2023','2024'):
                        d=x-x.mean(0)
                        for lag in [1,4,8,12]:
                            spacing.append((stamp,scale,j+1,lag,corr(d[:-lag],d[lag:])))
                        if prev is not None:
                            for k,q in enumerate(prev['ft']):
                                if not np.array_equal(q,[a,b]): continue
                                for tag in ['hc','fc']:
                                    u,v=(prev[tag][...,k,:,:],c[tag][...,j,:,:])
                                    u=u-u.mean(-3,keepdims=True)
                                    v=v-v.mean(-3,keepdims=True)
                                    pairs.append([tag,scale,stamp,j+1,corr(u,v),corr(u,np.roll(v,1,axis=-3))])
                if stamp[:4] in ('2023','2024'): prev=c
    df=pd.DataFrame(rows,columns='var scale regime init lead season members fmean hmean fsd hsd fzero hzero alignment after_fsd after_hsd after_fzero after_hzero after_f90 after_h90'.split())
    df.to_csv(REPORT/'member_detail.csv',index=False)
    for by in [[],['season']]:
        avg=df.drop(columns='init').groupby(['var','scale','regime','lead']+by).mean(numeric_only=True)
        avg['ratio']=avg.fsd/avg.hsd
        avg['aligned_ratio']=avg.after_fsd/avg.after_hsd
        avg.to_csv(REPORT/('members_season.csv' if by else 'members.csv'))
    pc=pd.DataFrame(pairs,columns='source scale init lead matched shifted'.split()).groupby(['source','scale'])[['matched','shifted']].mean()
    pc.to_csv(REPORT/'adjacent.csv')
    print(pc)
    sc=pd.DataFrame(spacing,columns='init scale lead lag corr'.split()).groupby(['scale','lead','lag'])['corr'].mean()
    sc.to_csv(REPORT/'member_lag.csv')
    print(sc.loc['week',1])
if __name__=='__main__':
    run()
