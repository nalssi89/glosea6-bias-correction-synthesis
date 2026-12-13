import calendar
from datetime import date
from functools import lru_cache
import netCDF4 as nc
import numpy as np
from ocp.io import require
from ocp.split import disjoint

@lru_cache(maxsize=50000)
def normal_times(start,scale,first=1991,last=2020):
    ref=date.fromordinal(int(start))
    rows=[]
    for yr in range(first,last+1):
        try:
            a=ref.replace(year=yr)
        except ValueError:
            a=date(yr,3,1)
        n=7 if scale=='week' else calendar.monthrange(yr,a.month)[1]
        rows.append([a.toordinal(),a.toordinal()+n-1])
    return np.array(rows)

LEVELS=np.array([.1,1/3,.5,2/3,.9])

def summary(x,obs,rain):
    avg=x.mean(0)
    base=obs.mean(0)
    lo,hi=np.quantile(obs,[1/3,2/3],axis=0)
    bn=(x<lo).mean(0)
    an=(x>hi).mean(0)
    anomaly=avg-base
    if rain:
        anomaly=np.divide(100*avg,base,out=np.full_like(avg,np.nan),where=base>=.1)
    return dict(ens_mean=avg,anomaly=anomaly,quantiles=np.quantile(x,LEVELS,axis=0),
                prob_bn=bn,prob_nn=1-(bn+an),prob_an=an,clim_mean=base,clim_p33=lo,clim_p66=hi)

class Observations:
    def __init__(self,path):
        self.path=path
        with nc.Dataset(path) as f:
            self.lat,self.lon=[f[k][:].data for k in ('latitude','longitude')]
            require(np.array_equal(self.lat,np.arange(45,30.9,-.25)) and
                    np.array_equal(self.lon,np.arange(122,134.1,.25)),'SSOT coordinates')
            self.masks={k:f[k][:].data for k in ('land_mask','land_mask_south','land_mask_north')}
            all_,s,n=self.masks.values()
            require((all_.sum(),s.sum(),n.sum())==(403,178,225) and
                    np.array_equal(all_,s+n) and not (s*n).any(),'land masks')
            ids=np.argsort(f['stn_group'][:]!='내륙62',kind='stable')
            self.stn,self.sy,self.sx=[f[k][:].data[ids] for k in ('station','stn_lat','stn_lon')]
            self.station={v:f[k][:].filled(np.nan)[:,ids].astype(float)
                          for v,k in [('t15m','stn_tmean'),('prcp','stn_prcp')]}
            flag=f['stn_prcp_flag'][:].data[:,ids]
            self.station['prcp'][flag==1]=0
            self.station['prcp'][flag<0]=np.nan
            t=f['time']
            origin=nc.num2date(t[0],t.units)
            self.first=date(origin.year,origin.month,origin.day).toordinal()
            require(np.allclose(np.diff(t[:]),1) and t.units.startswith('days'),'time axis')
        self.series={}

    def prepare(self,grid,var,target):
        if (var,target) in self.series:
            return
        if target in ('land','G2'):
            with nc.Dataset(self.path) as f:
                raw=f['tp' if var=='prcp' else 't2m'][:].filled(np.nan)
            daily=raw[:,grid.mask] if target=='land' else raw.reshape(len(raw),-1)[:,grid.cells]@grid.down.T
        elif target=='kma62':
            a=self.station[var][:,:62]
            count=np.isfinite(a).sum(1,keepdims=True)
            daily=np.where(count>=50,np.nansum(a,axis=1,keepdims=True)/np.maximum(count,1),np.nan)
        else:
            daily=self.station[var]
        def prefix(vals,dtype):
            return np.vstack([np.zeros((1,vals.shape[1]),dtype=dtype),np.cumsum(vals,axis=0,dtype=dtype)])
        self.series[var,target]=(prefix(np.nan_to_num(daily),float),prefix(~np.isfinite(daily),np.int32))

    def values(self,var,times,target='land'):
        limits=np.asarray(times)-self.first
        a,b=limits[...,0],limits[...,1]+1
        s,bad=self.series[var,target]
        require(np.all(a>=0) and np.all(a<b) and np.all(b<len(s)),'period outside observation record')
        v=s[b]-s[a]
        miss=bad[b]-bad[a]
        days=(b-a)[...,None]
        allow=np.where(days==7,1,3) if target=='station' and var=='t15m' else 0
        if var=='t15m':
            v=v/np.maximum(1,days-miss)
        return np.where(miss<=allow,v,np.nan)

    def normal(self,var,scale,start,target='land',blocked=(),at=False):
        times=normal_times(start,scale,1993,2016) if at else normal_times(start,scale)
        return self.values(var,times[disjoint(times,blocked)],target)
