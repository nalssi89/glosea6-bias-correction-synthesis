"""Independently compare ERA5 observations, R0, R1 and GPT operational members to published common scoring components."""
from pathlib import Path
from datetime import date, timedelta
from calendar import monthrange
from functools import lru_cache
import netCDF4 as nc
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[1] / "evidence"
P = Path('final_synthesis/results/cases')
t0 = date(1991, 1, 1)
day=lambda x: (x-t0).days
parse=lambda x:date.fromisoformat(str(x))
with nc.Dataset(next(Path('ERA5_ASOS').glob('*1991*.nc'))) as era:
    assert era['time'].units.startswith('days since 1991-01-01')
    assert np.array_equal(era['time'][:],np.arange(len(era['time'])))
    land=np.array(era['land_mask'][:])>0
    lat=era['latitude'][:].data
    lon=era['longitude'][:].data
    weight=np.cos(np.radians(lat[np.where(land)[0]]))
    weight/=weight.sum()
    obs={var:era[name][:].filled(np.nan)[:,land].astype(float) for var,name in [('t15m','t2m'),('prcp','tp')]}
for v,x in obs.items():
    finite=np.isfinite(x).all(axis=1)
    print(v,finite.sum(),t0+timedelta(days=int(np.where(finite)[0][-1])))
    assert finite[:day(date(2026,10,31))+1].all()
ts=obs['t15m']@weight
months=pd.DataFrame({'t':ts},index=pd.date_range('1991-01-01',periods=len(ts))).resample('ME').mean()
months['a']=months['t']-months.index.month.map(months.loc[:'2020','t'].groupby(lambda d:d.month).mean())
months['x']=np.array([day(d.date())-(d.days_in_month-1)//2 for d in months.index])/365.25
@lru_cache(None)
def slope(dt):
    m=months.loc[:str(dt-timedelta(days=7))]
    return m['a'].cov(m['x'])/m['x'].var()
def period(v,a,b):
    x=obs[v][day(a):day(b)+1]
    return x.mean(axis=0) if v=='t15m' else x.sum(axis=0)
@lru_cache(None)
def clim(v,wk,m,d):
    y=[]; cent=[]
    for yr in range(1991,2021):
        first=date(yr,m,d)
        last=first+timedelta(days=6) if wk else date(yr,m,monthrange(yr,m)[1])
        y.append(period(v,first,last));cent.append((day(first)+day(last))//2)
    return np.stack(y),np.array(cent)
def fair_crps(members,y):
    n=len(members)
    gaps=np.diff(np.sort(members,axis=0),axis=0)
    k=np.arange(1,n)[:,None]
    spread=(gaps*k*(n-k)).sum(axis=0)/(n*(n-1))
    return (abs(members-y).mean(axis=0)-spread)@weight
def rps(members,y,lo,hi):
    return ((((members<lo).mean(axis=0)-(y<lo))**2+((members>hi).mean(axis=0)-(y>hi))**2)@weight)
results=[]
for var,typ in [('t15m','week'),('t15m','mon'),('prcp','week'),('prcp','mon')]:
    prod=var+'_'+typ
    ref=pd.read_csv(P/f'ref_{prod}.csv.gz').query('region=="all"').sort_values(['init','lead'])
    fc=pd.read_csv(P/f'gpt_op_{prod}.csv.gz').query('region=="all"').sort_values(['init','lead'])
    assert np.all(ref[['init','lead']].values==fc[['init','lead']].values)
    read=[]
    for init,block in ref.groupby('init'):
        name=prod.replace('t15m','t2m')
        with nc.Dataset(f'gpt/results/operational/{init}/ocp_{name}_{init}.nc') as file:
            assert np.array_equal(file['latitude'][:],lat) and np.array_equal(file['longitude'][:],lon)
            assert np.array_equal(file['land_mask'][:],land)
            assert np.array_equal([int(d.strftime('%Y%m%d')) for d in nc.num2date(file['valid_start'][:],file['valid_start'].units)],block.target_start)
            assert np.array_equal([int(d.strftime('%Y%m%d')) for d in nc.num2date(file['valid_end'][:],file['valid_end'].units)],block.target_end)
            arr=file['corrected_members'][:].filled(np.nan)[:,:,land].astype(float)
            assert np.isfinite(arr).all()
        for k,r in enumerate(block.itertuples()):
            X=arr[:,k,:]
            a,b=parse(r.target_start),parse(r.target_end)
            y=period(var,a,b)
            c,days=clim(var,typ=='week',a.month,a.day)
            sl=slope(parse(r.init)) if var=='t15m' else 0.
            ct=c+sl*(((day(a)+day(b))//2-days)/365.25)[:,None]
            ordered=np.sort(c,axis=0)
            lo=(ordered[9]+2*ordered[10])/3
            hi=(2*ordered[19]+ordered[20])/3
            read.append(dict(obs=y@weight,clim=c.mean(axis=0)@weight,slope=sl,crps_r0=fair_crps(c,y),crps_r1=fair_crps(ct,y),crps=fair_crps(X,y),rps_r0=rps(c,y,lo,hi),rps_r1=rps(ct,y,lo,hi),rps=rps(X,y,lo,hi)))
    rc=pd.DataFrame(read)
    for metric in rc.columns:
        comparison=(ref if metric in ref else fc)[metric].values
        diff=abs(rc[metric].values-comparison)
        bad=~np.isclose(rc[metric].values,comparison,rtol=5.1e-6,atol=1e-8)
        results.append(dict(product=prod,metric=metric,source='gpt_op' if metric in fc else 'ref',rows=len(diff),largest_abs_error=diff.max(),errors=bad.sum()))
        if bad.any():
            print(prod,metric, 'failed',bad.sum(),'max',diff.max(),np.where(bad)[0][:4])
    print(prod,len(ref))
out=pd.DataFrame(results)
print("raw comparisons", out.rows.sum(), "outside tolerance", out.errors.sum())
out.to_csv(D/'raw_check.csv',index=False)

assert out.errors.sum() == 0 and out.rows.sum() == 45540
