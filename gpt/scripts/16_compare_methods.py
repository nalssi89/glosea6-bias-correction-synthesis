"""Additional retrospective comparison only. No changes to the selection lock."""
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import numpy as np
import pandas as pd

from ocp.pipeline.experiments import context, list_cases, ROOT, SCORES, load_cube, year
from ocp.pipeline.selection import validate, read_config, RULE, REPORT, aggregate, core
from ocp.pipeline.backtest import losses
from ocp.methods import pooled_rho, predict, match
from ocp.verify import crps
from ocp.verify.bootstrap import weights, interval

METRICS = 'crps rps ref_crps ref_rps bias mae mse'.split()
RULES = read_config(RULE)
OPTIONS = ['M0'] + RULES['priority']
KEYS = ['var','scale','method']
PRODUCTS = ['t15m_week','t15m_mon','prcp_week','prcp_mon']

def evaluate(product):
    cfg = validate()
    var, scale = product.split('_')
    obs, grid = context()
    obs.prepare(grid,var,'land')
    w = grid.weight['all']
    rain = var == 'prcp'
    hist = defaultdict(lambda: deque(maxlen=52))
    rows = []
    extra = []
    anomalies = []
    for stamp in list_cases():
        cube = load_cube(ROOT,stamp,var,scale)
        times = cube['ht'][:24]
        assert times[...,1].max() < date.fromisoformat(stamp).toordinal()
        h = grid.project(cube['hc'][:24])
        truth = obs.values(var,times)
        f = grid.project(cube['fc'])
        for j,(a,b) in enumerate(cube['ft']):
            clim = obs.normal(var,scale,a)
            lo,hi = np.quantile(clim,[1/3,2/3],axis=0)
            y = obs.values(var,[a,b])
            normal_loss = losses(clim,y,lo,hi) @ w
            ref = normal_loss[:2]
            area_ref = crps(clim @ w, y @ w)
            normal = clim.mean(0)
            years = np.array([year(t) for t in times[:,j,0]])
            align = match(h[:,:,j],f[:,j],cube['fid'],rain)
            rho = pooled_rho(h[:,:,j],truth[:,j],rain)
            previous = np.mean(hist[j],axis=0) if hist[j] else None
            for name in OPTIONS:
                pool = previous if name.endswith('_history') else (rho.mean() if name.endswith('_area') else None)
                pred = predict(name.split('_')[0],h[:,:,j],truth[:,j],years,f[:,j],year(a),rain,
                               cube['fid'],f"{cfg['seed']}/{stamp}/{product}/{j}",alignment=align,
                               pool=pool,clim=clim)
                loss = losses(pred.values,y,lo,hi) @ w
                extra.append((*loss[5:],normal_loss[4],*normal_loss[6:],crps(pred.values @ w,y @ w),area_ref))
                anomalies.append(np.stack([pred.values.mean(0)-normal,y-normal]))
                rows.append((var,scale,name,stamp,j+1,int(a),date.fromordinal(int(a)).month,
                             *loss[:2],*ref,*loss[2:5],np.count_nonzero(pred.flag)))
            hist[j].append(rho)
    frame = pd.DataFrame(rows,columns=KEYS+['init','lead','start','month']+METRICS+['fallback'])
    # Check every overlapping row, prior to calendar aggregation.
    old = pd.read_parquet(SCORES/(product+'.parquet'))
    old = old[(old.area=='all') & old.method.isin(OPTIONS)]
    overlap = frame.merge(old,on=KEYS+['init','lead','start','month'],validate='one_to_one')
    assert len(overlap)==len(old) and len(old)>0
    for k in METRICS:
        np.testing.assert_allclose(overlap[k+'_x'],overlap[k+'_y'],rtol=1e-10,atol=1e-10)
    print(product,len(frame),'confirmed',len(overlap),flush=True)
    columns = 'spread brier_bn brier_an ref_mse ref_bn ref_an area_crps area_ref'.split()
    frame[columns] = extra
    np.save(SCORES/f'anomaly_{product}.npy', np.asarray(anomalies,dtype=np.float32))
    frame.to_parquet(SCORES/f'extended_{product}.parquet',index=False)
    return frame

def summarize(df):
    assert len(df)==230*22*len(OPTIONS) and np.isfinite(df[METRICS]).all().all()
    assert df.groupby(KEYS+['lead']).init.nunique().eq(230).all()
    d = core(df,RULES)
    table = aggregate(d,KEYS,METRICS)
    table['rmse'] = np.sqrt(table.mse)
    for (v,s),z in d.groupby(['var','scale']):
        paired = z.pivot(index=['init','lead','month','start'],columns='method',values='crps').reset_index()
        W = weights(paired,s,RULES)
        for name in OPTIONS:
            diff = interval(W,paired[name].to_numpy(),paired.M1.to_numpy(),RULES['alpha'])
            mask = (table['var']==v)&(table.scale==s)&(table.method==name)
            table.loc[mask,['crps_minus_m1','low90','high90']] = diff
            np.testing.assert_allclose(table.loc[mask,'crps'].item(),W[0]@paired[name])
            if name != 'M1':
                dist = W[1:] @ (paired[name] - paired.M1).to_numpy()
                table.loc[mask,'p_raw'] = (1+np.sum(np.abs(dist-diff[0])>=abs(diff[0])))/len(W)
    pv = table.p_raw.dropna().sort_values()
    table.loc[pv.index,'p_holm'] = np.minimum(1,np.maximum.accumulate(pv.to_numpy()*np.arange(len(pv),0,-1)))
    table['crpss_rank'] = table.groupby(['var','scale']).crpss.rank(ascending=False,method='min').astype(int)
    table.sort_values(['var','scale','crpss_rank']).to_csv(REPORT/'method_comparison.csv',index=False)
    lead = aggregate(df.assign(lead_no=df.lead),KEYS+['lead_no'],METRICS)
    lead.to_csv(REPORT/'method_leads.csv',index=False)

if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        all_scores = pd.concat(pool.map(evaluate,PRODUCTS),ignore_index=True)
    all_scores.to_parquet(SCORES/'method_comparison.parquet',index=False)
    summarize(all_scores)
