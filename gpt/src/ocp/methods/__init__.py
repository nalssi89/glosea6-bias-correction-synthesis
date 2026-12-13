"""Member-first prediction. Training inputs have (case, member, cell) axes."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from scipy.special import ndtri, ndtr, gammainc, gammaincinv
from ocp.io import require

EPS=1e-9
ALL=('M0','M1','M2','M3','M4','M5','M6','M7','M8','M10')

def ratio(x,y):
    return np.divide(x,y,out=np.zeros(np.broadcast_shapes(np.shape(x),np.shape(y))),where=np.abs(y)>EPS)

def ranks(fc,ids,seed):
    # One random tie order per issue/lead, shared by every cell.
    u=np.array([sha256(f'{seed}/{int(i)}'.encode()).digest() for i in ids])
    perm=u.argsort()
    r=np.empty(fc.shape,dtype=int)
    r[perm]=fc[perm].argsort(0,kind='stable').argsort(0)
    return r

def ecc(sorted_values,raw,ids,seed):
    return np.take_along_axis(sorted_values,ranks(raw,ids,seed),axis=0)

def qlookup(sorted_values,p):
    t=np.clip(np.asarray(p)*(len(sorted_values)-1),0,len(sorted_values)-1)
    i=t.astype(int)
    j=np.minimum(i+1,len(sorted_values)-1)
    return (np.take_along_axis(sorted_values,i,axis=0)*(1-t+i)+
            np.take_along_axis(sorted_values,j,axis=0)*(t-i))

def restore(values,counts,raw,ids,seed):
    # Weighted step quantiles at (rank+.5)/M repeat each group exactly by size.
    return ecc(np.sort(np.repeat(values,counts,axis=0),axis=0),raw,ids,seed)

def bundle(raw,ids,n):
    require(1<=n<=len(ids),'group size')
    order=np.argsort(ids)
    groups=[order[j::(len(ids)//n)] for j in range(len(ids)//n)]
    return np.stack([raw[g].mean(0) for g in groups]),[ids[g].tolist() for g in groups]

def match(h,f,ids,rain):
    """Causal diagnostics from this issue alone. No future FCST or verifying obs."""
    target=h.std(1,ddof=1).mean(0)
    if not rain:
        return float(np.clip(np.median(ratio(f.std(0,ddof=1),target)),1,3))
    options=[]
    dry=np.mean(h<=0)
    for n in (1,2,3,4,5,6):
        if n*2>len(ids):
            continue
        x,_=bundle(f,ids,n)
        err=abs(np.log(max(EPS,x.std(0,ddof=1).mean())/max(EPS,target.mean())))
        err+=abs(np.mean(x<=0)-dry)+abs(np.quantile(x,.9)-np.quantile(h,.9))/max(1,np.quantile(h,.9))
        options.append((err,n))
    return min(options)[1]

def mean_correct(h,o,f,rain):
    a,b=h.mean((0,1)),o.mean(0)
    return f*ratio(b,a) if rain else f+(b-a)

def trend(a,t,target):
    x=t-t.mean()
    slope=ratio(x@a,x@x)
    return a.mean(0)+x[:,None]*slope,a.mean(0)+(target-t.mean())*slope

def empirical(x,y,f,rain,delta,ids,seed):
    source=np.sort(x,axis=0)
    dest=np.sort(y,axis=0)
    if delta:
        p=(ranks(f,ids,seed)+.5)/len(f)
        base=qlookup(source,p)
    else:
        # Column-wise binary search, with randomized ranks over tied dry values.
        lo=np.zeros(f.shape,int)
        hi=np.full(f.shape,len(x),int)
        for _ in range(len(x).bit_length()):
            mid=(lo+hi)//2
            le=np.take_along_axis(source,np.minimum(mid,len(x)-1),0)<=f
            lo=np.where(le & (mid<len(x)),mid+1,lo)
            hi=np.where(le,hi,mid)
        right=np.minimum(lo,len(x)-1)
        left=np.maximum(lo-1,0)
        a=np.take_along_axis(source,left,0)
        b=np.take_along_axis(source,right,0)
        p=(left+np.clip(ratio(f-a,b-a),0,1))/(len(x)-1)
        if rain:
            p=np.where(f==0,(ranks(f,ids,seed)+.5)/np.maximum(1,(f==0).sum(0))*(x==0).mean(0),p)
        base=np.clip(f,source[0],source[-1])
    mapped=qlookup(dest,p)
    if delta and rain:
        return np.where(base>.1,mapped*f/np.maximum(.1,base),mapped+f-base)
    return mapped+f-base

def gamma_params(a):
    wet=a>0
    count=wet.sum(0)
    mu=ratio(a.sum(0),count)
    var=np.maximum(0,ratio((a*a).sum(0),count)-mu*mu)
    shape=np.clip(mu*mu/np.maximum(var,1e-5),.05,1e3)
    return shape,np.maximum(mu/shape,1e-5),1-wet.mean(0)

def gamma_map(x,o,f,ids,seed):
    a,b,d=gamma_params(x)
    u,v,z=gamma_params(o)
    p=d+(1-d)*gammainc(a,f/b)
    p=np.where(f<=0,d*(ranks(f,ids,seed)+.5)/np.maximum(1,(f<=0).sum(0)),p)
    return v*gammaincinv(u,np.clip(ratio(p-z,1-z),0,1-1e-7))

def scale_map(x,y,f):
    return (f-x.mean(0))*ratio(y.std(0,ddof=1),x.std(0,ddof=1))+y.mean(0)

def regression(h,o,f,rain,pool=None,emos=False):
    # Regression in sqrt space gives a censored transformed normal for rain.
    if rain:
        h,o,f=np.sqrt(h),np.sqrt(o),np.sqrt(f)
    x=h.mean(1)
    sx,sy=x.std(0,ddof=1),o.std(0,ddof=1)
    xz=ratio(x-x.mean(0),sx)
    oz=ratio(o-o.mean(0),sy)
    rho=(xz*oz).sum(0)/(len(o)-1)
    if pool is not None:
        rho=np.broadcast_to(pool,rho.shape)
    # Sampling noise is estimated separately for train and prediction ensembles.
    train_noise=h.var(1,ddof=1).mean(0)/h.shape[1]
    fc_noise=f.var(0,ddof=1)/len(f)
    target_sd=np.sqrt(np.maximum(sx*sx-train_noise+fc_noise,.25*sx*sx))
    rho=np.clip(rho,0,.98)
    mu=o.mean(0)+rho*sy*ratio(f.mean(0)-x.mean(0),target_sd)
    variance=(1-rho*rho)*sy*sy*(1+1/len(o))
    if emos:
        # Nonnegative linear spread regression with a ridge on the slope.
        s=h.var(1,ddof=1)
        r2=((oz-rho*xz)*sy)**2
        centered=s-s.mean(0)
        slope=ratio((centered*r2).mean(0),centered.var(0)+.1*s.mean(0)**2)
        slope=np.clip(slope,0,ratio(.95*variance,s.mean(0)))
        variance=variance+slope*(f.var(0,ddof=1)-s.mean(0))
    return mu,np.sqrt(np.maximum(variance,EPS))

def normal_members(mu,sd,p,rain):
    a=mu+sd*ndtri(p[:,None])
    return np.maximum(0,a)**2 if rain else a

def pooled_rho(h,o,rain):
    if rain:
        h,o=np.sqrt(h),np.sqrt(o)
    e=h.mean(1)
    return ratio(((e-e.mean(0))*(o-o.mean(0))).mean(0),e.std(0)*o.std(0))

def mix_weight(h,o,rain,years):
    # Three contiguous year blocks. Inner fits never see their validation year.
    aa=bb=0.
    p=(np.arange(h.shape[1])+.5)/h.shape[1]
    for block in np.array_split(np.unique(years),3):
        use=~np.isin(years,block)
        for i in np.flatnonzero(~use):
            a=np.sort(mean_correct(h[use],o[use],h[i],rain),axis=0)
            mu,sd=regression(h[use],o[use],h[i],rain)
            b=normal_members(mu,sd,p,rain)
            aa+=np.sum((a-b)*(o[i]-b))
            bb+=np.sum((a-b)**2)
    return float(np.clip(aa/max(EPS,bb),0,1))

@dataclass
class Prediction:
    values: np.ndarray
    flag: np.ndarray
    groups: list
    distribution: tuple | None = None

def predict(method,h,o,years,fc,target_year,rain,ids,seed,*,alignment=None,pool=None,clim=None,weight=None):
    require(method in ALL,'unsupported method '+method)
    require(len(h)==len(o)==len(years) and len(o)>=3 and len(fc)==len(ids),'sample dimensions')
    raw=fc
    m,g=fc.shape
    groups=[]
    flag=np.zeros(g,'i1')
    dist=None
    if method not in ('M0','M1','M7','M8','M10') and alignment:
        if rain and alignment>1:
            fc,groups=bundle(fc,ids,int(alignment))
        elif not rain:
            h=h.mean(1,keepdims=True)+(h-h.mean(1,keepdims=True))*alignment
    ids2=ids if not groups else np.array([a[0] for a in groups])
    x=h.reshape(-1,g)
    y=o
    t=np.asarray(years,dtype=float)
    if method=='M0':
        return Prediction(raw.copy(),flag,[])
    if method=='M1':
        a=mean_correct(h,o,fc,rain)
    elif method=='M2' or (method=='M4' and not rain):
        if rain:
            a=np.maximum(0,scale_map(np.sqrt(x),np.sqrt(y),np.sqrt(fc)))**2
        else:
            a=scale_map(x,y,fc)
    elif method=='M4':
        a=gamma_map(x,y,fc,ids2,seed)
    elif method=='M5' and not rain:
        tx,fx=trend(h.mean(1),t,target_year)
        ty,fy=trend(y,t,target_year)
        dx=(h-tx[:,None,:]).reshape(-1,g)
        a=scale_map(dx,y-ty,fc-fx)+fy
    elif method in ('M3','M5','M6'):
        a=empirical(x,y,fc,rain,method=='M6',ids2,seed)
    else:
        p=(np.arange(m)+.5)/m
        mu,sd=regression(h,y,fc,rain,pool,method=='M8')
        quant=normal_members(mu,sd,p,rain)
        if method=='M10':
            w=mix_weight(h,o,rain,t) if weight is None else weight
            base=mean_correct(h,o,fc,rain)
            quant=w*np.sort(base,0)+(1-w)*quant
        else:
            dist=(mu,sd,rain)
        a=ecc(quant,raw,ids,seed)
    if groups:
        a=restore(a,[len(v) for v in groups],raw,ids,seed)
    bad=~np.isfinite(a).all(0)
    flat=x.std(0)<EPS
    if (bad|flat).any():
        flag[flat]=1
        flag[bad]=3
        a=np.where(bad|flat,mean_correct(h,y,raw,rain),a)
    if rain:
        a=np.maximum(0,a)
        low=(x.mean(0)<.1)&((method=='M1')|flat|bad)
        if low.any():
            q=np.quantile(y if clim is None else clim,(np.arange(m)+.5)/m,axis=0)
            a[:,low]=ecc(q,raw,ids,seed)[:,low]
            flag[low]=2
    require(a.shape==raw.shape and np.isfinite(a).all(),'prediction invalid')
    return Prediction(a,flag,groups,dist)
