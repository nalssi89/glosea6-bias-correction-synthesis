"""Root invocation with gemini/.venv/bin/python -B, writes audit evidence. Direct calculation from retained scores and cells."""
from pathlib import Path
import numpy as np
import pandas as pd

from bootstrap import named_leads, pairs, wts

D=Path(__file__).resolve().parents[1] / "evidence"
P=Path('final_synthesis/results')
F=pd.read_csv(P/'final_cases.csv.gz')
S=pd.read_csv(P/'lead_skill.csv')
Dec=pd.read_csv(P/'decisions.csv')
Weights=pd.read_csv(P/'mix_weights.csv')
checks=[]
decs=[]
summary=[]
dates=pd.date_range('2022-03-07','2026-07-27',freq='W-MON')
inits=dates.strftime('%Y%m%d').astype(int).to_numpy()
for prod in ('t15m_week','t15m_mon','prcp_week','prcp_mon'):
    wk=prod.endswith('week')
    leads=[f'W{i:02}' for i in range(1,9)] if wk else [f'M{i:02}' for i in range(1,4)]
    top='W03' if wk else 'M01'
    core='W03-W06' if wk else 'M01-M03'
    choice='gpt_op' if wk else 'claude_m1'
    rel='1' if prod.startswith('t15m') else '0'
    def cases(series):
        if series in ['final','weights']:
            d=(F if series=='final' else Weights).query('product==@prod')
        else:
            d=pd.read_csv(P/f'cases/{series}_{prod}.csv.gz').query('region=="all"')
        d=d.set_index(['init','lead']).sort_index()
        assert len(d)==len(inits)*len(leads)
        assert d.index.equals(pd.MultiIndex.from_product([inits,leads]))
        return d
    r=cases('ref')
    x=cases(choice)
    c=cases('final')
    z=cases('weights')
    a={name:cases(name) for name in ('gpt_op','claude_m1','claude_op','gemini_op')}
    for name in a.keys():
        assert np.array_equal(a[name].target_start,r.target_start)
    assert np.array_equal(c.target_start,r.target_start)
    assert (c.base_set==choice).all()
    assert np.array_equal(c.w,z.w)
    assert np.array_equal(c.crps_m1,x.crps)
    assert np.array_equal(c.crps_r0,r.crps_r0)
    assert np.array_equal(c.crps_r1,r.crps_r1)
    assert np.array_equal(c.rps_r0,r.rps_r0)
    assert np.array_equal(c.rps_m1,x.rps)
    all_st=r.target_start.values.reshape(len(inits),-1)
    all_en=r.target_end.values.reshape(len(inits),-1)
    for j,l in enumerate(leads):
        exp_st=dates+pd.Timedelta(weeks=j) if wk else dates+pd.offsets.MonthBegin(j+1)
        exp_end=exp_st+pd.Timedelta(days=6) if wk else exp_st+pd.offsets.MonthEnd(0)
        assert np.array_equal(exp_st.strftime('%Y%m%d').astype(int),all_st[:,j])
        assert np.array_equal(exp_end.strftime('%Y%m%d').astype(int),all_en[:,j])
    # Quadratic form of independent reconstruction
    a0=x.a-.5*x.b
    a1=r['a'+rel]-.5*r['b'+rel]
    curvature=x['e'+rel]-.5*(x.b+r['b'+rel])
    grid=np.arange(21)/20
    loss=a0.values[:,None]+(a1-a0).values[:,None]*grid-curvature.values[:,None]*grid*(1-grid)
    loss=loss.reshape(len(inits),len(leads),21)
    exact_weights=np.zeros_like(all_st,float)
    flt=np.zeros_like(all_st,float)
    for j,l in enumerate(leads):
        at=pd.to_datetime(all_en[:,j].astype(str))+pd.Timedelta(days=7)
        available=np.searchsorted(at.values,dates.values,side='right')
        assert np.all(available<=np.arange(len(inits)))
        best=np.vstack([np.zeros((1,21)),np.cumsum(loss[:,j,:],axis=0)])
        exact_weights[:,j]=np.where(available<26,.5,grid[np.argmin(best[available,:],axis=1)])
        flt[:,j]=loss[np.arange(len(inits)),j,np.rint(exact_weights[:,j]*20).astype(int)]
    assert np.array_equal(exact_weights.ravel(),z.w)
    assert np.allclose(flt.ravel(),c.crps_mix,rtol=5.1e-6)
    # Recompute mixed probabilities and RPS from grid-level files
    cells=P.parent/'work/cells'
    with np.load(cells/f'{choice}_{prod}.npz') as cx,np.load(cells/f'ref_{prod}.npz') as cr:
        assert (cx['init']==inits).all() and (cr['init']==inits).all()
        w=exact_weights[:,:,None]
        low=(1-w)*cx['p_bn']+w*cr[f'pc{rel}_bn']
        high=(1-w)*cx['p_an']+w*cr[f'pc{rel}_an']
        cat=cr['cat']
        mixed_rps=np.average((low-(cat==0))**2+(high-(cat==2))**2,axis=-1,weights=cr['w'])
        assert np.allclose(mixed_rps.ravel(),c.rps_mix,rtol=5.2e-6)
    vals={
        'mix':flt, 'mixr':mixed_rps,
        'R0':r.crps_r0.values.reshape(len(dates),-1), 'R1':r.crps_r1.values.reshape(len(dates),-1),
        'RPS0':r.rps_r0.values.reshape(len(dates),-1),'m1r':x.rps.values.reshape(len(dates),-1),
        'base':x.crps.values.reshape(len(dates),-1),
        **{key:d.crps.values.reshape(len(dates),-1) for key,d in a.items()}
    }
    summary.append(dict(product=prod,cases=len(c),distinct_targets=len(np.unique(all_st)),first=all_st.min(),last=all_en.max(),
                        unique_targets_latest12=len(np.unique(all_st[-12:])),w_mismatch=int((exact_weights.ravel()!=z.w).sum()),
                        largest_absCRPSdiff=np.max(np.abs(flt.ravel()-c.crps_mix)),largest_absRPSdiff=np.max(np.abs(mixed_rps.ravel()-c.rps_mix))))
    def aggregate(ext):
        weights=[np.array(wts(d[-12:] if ext else d)) for d in all_st.T]
        rows={}
        for j,l in enumerate(leads):
            rows[l]={k: weights[j] @ (v[-12:,j] if ext else v[:,j]) for k,v in vals.items()}
        for group in ([core,'W01-W02','W07-W08'] if wk else [core]):
            rows[group]={k:np.mean([rows[l][k] for l in named_leads(group)],axis=0) for k in vals}
        return rows
    full=aggregate(False)
    reduced=aggregate(True)
    for row in S.query('product==@prod').itertuples():
        mv=full[row.leads]
        key='base' if row.forecast=='M1' else 'mix'
        assert abs(mv[key][0,0]-row.crps)<=5.01e-6
        for col,k,ref in [('crpss_r0',key,'R0'),('rpss_r0','m1r' if key=='base' else 'mixr','RPS0')]+([('crpss_r1',key,'R1')] if rel=='1' else []):
            vals0=pairs(1-mv[k]/mv[ref])
            diff=np.max(np.abs([vals0['reported_'+q]-getattr(row,col+suffix) for q,suffix in [('est',''),('lo','_lo'),('hi','_hi')]]))
            checks.append(dict(product=prod,forecast=row.forecast,lead=row.leads,metric=col,maximum_error=diff,**vals0))
    for decision,A,B in [('train30','gemini_op' if prod=='t15m_mon' else 'gpt_op','claude_m1'),('clim_mix','mix','base')]+([('k1_prcp_week','claude_op','claude_m1'),('cumulative_prcp_week','gemini_op','gpt_op')] if prod=='prcp_week' else []):
        for l in [top,core]:
            orig=Dec.query('decision==@decision and product==@prod and leads==@l').iloc[0]
            data=(reduced if decision=='train30' else full)[l]
            dd=pairs(100*(data[A]-data[B])/data[B])
            diff=np.max(np.abs([dd['reported_'+k]-orig[key] for k,key in [('est','rel_pct'),('lo','lo'),('hi','hi'),('p','p')]]))
            decs.append(dict(product=prod,decision=decision,lead=l,maximum_error=diff,**dd))
pd.DataFrame(summary).to_csv(D/'summary.csv',index=False)
T=pd.DataFrame(checks)
T.to_csv(D/'skills.csv',index=False)
R=pd.DataFrame(decs)
for name in ['reported','repeat']:
    ind=R.lead.str.contains('-')
    p=R.loc[ind,name+'_p']
    r=p.sort_values()
    R.loc[ind,name+'_holm']=np.minimum((r*np.arange(10,0,-1)).cummax(),1.)
Dcheck=R.merge(Dec.dropna(subset=['p_holm']),left_on=['product','decision','lead'],right_on=['product','decision','leads'],validate='1:1')
assert np.allclose(Dcheck.reported_holm,Dcheck.p_holm)
R.to_csv(D/'decisions.csv',index=False)
print('Recomputed',len(T),'metrics, largest discrepancy',T.maximum_error.max(), 'recomputed',len(R),'decisions, largest discrepancy',R.maximum_error.max())
print(pd.DataFrame(summary).to_string(index=False))
assert T.maximum_error.max() <= 5.01e-6 and R.maximum_error.max() <= 5.01e-6
assert len(Dcheck) == 10 and len(T) == 150 and len(R) == 20
