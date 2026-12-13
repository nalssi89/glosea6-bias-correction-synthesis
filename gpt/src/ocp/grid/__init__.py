"""Spatial transforms. Only strictly positive stencil entries are evaluated."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.ndimage import binary_erosion
from ocp.io import require

def matrix(lat,lon,y,x,nearest=False):
    def axes(src,dst):
        order=np.argsort(src)
        s=src[order]
        require(np.all(np.diff(s)>0) and dst.min()>=s[0] and dst.max()<=s[-1],'extrapolation')
        hi=np.clip(s.searchsorted(dst),1,len(s)-1)
        w=(dst-s[hi-1])/(s[hi]-s[hi-1])
        if nearest:
            w=(w>0.5).astype(float)
        return [(order[hi-1],1-w),(order[hi],w)]
    A=np.zeros((len(y),len(lat)*len(lon)))
    for i,b in axes(lat,y):
        for j,c in axes(lon,x):
            A[np.arange(len(y)),i*len(lon)+j]+=b*c
    require(np.allclose(A.sum(1),1) and A.min()>=0,'weights')
    return A

def transform(a,W):
    x=a.reshape(-1,W.shape[1])
    return (csr_matrix(W)@x.T).T.reshape(*a.shape[:-2],len(W))

def overlap(era,raw,latitude):
    lo=raw[:,None]-np.gradient(raw)[:,None]/2
    hi=raw[:,None]+np.gradient(raw)[:,None]/2
    lower=np.maximum(lo,era[None,:]-.125)
    upper=np.minimum(hi,era[None,:]+.125)
    if latitude:
        return np.maximum(0,np.sin(np.deg2rad(upper))-np.sin(np.deg2rad(lower)))
    return np.maximum(0,upper-lower)

class Grid:
    def __init__(self,obs,c):
        self.mask=obs.masks['land_mask']==1
        self.y,self.x=obs.lat[np.where(self.mask)[0]],obs.lon[np.where(self.mask)[1]]
        self.W=matrix(c['lat'],c['lon'],self.y,self.x)
        self.coarse=np.flatnonzero(self.W.sum(0)>0)
        self.up=self.W[:,self.coarse]
        a=overlap(obs.lat,c['lat'],True)
        b=overlap(obs.lon,c['lon'],False)
        out=(a[:,None,:,None]*b[None,:,None,:]).reshape(self.W.shape[1],-1)[self.coarse]
        self.cells=np.flatnonzero(out.sum(0)>0)
        self.down=out[:,self.cells]/out.sum(1,keepdims=True)
        require((self.W.shape,len(self.coarse),len(self.cells))==((403,364),107,871),'grid mismatch')
        self.region={'all':self.mask[self.mask], 'south':obs.masks['land_mask_south'][self.mask]==1,
                     'north':obs.masks['land_mask_north'][self.mask]==1,'jeju':self.y<34,
                     'edge':~binary_erosion(self.mask,np.ones((3,3)))[self.mask]}
        self.weight={}
        for k,v in self.region.items():
            w=v*np.cos(np.deg2rad(self.y))
            self.weight[k]=w/w.sum()
        self.station=matrix(c['lat'],c['lon'],obs.sy,obs.sx,True)
        self.station_bilinear=matrix(c['lat'],c['lon'],obs.sy,obs.sx)
        self.near=(((self.y-obs.sy[:,None])**2)+((self.x-obs.sx[:,None])*np.cos(np.deg2rad(obs.sy[:,None])))**2).argmin(1)
        self.outside=~self.mask[abs(obs.sy[:,None]-obs.lat).argmin(1),abs(obs.sx[:,None]-obs.lon).argmin(1)]

    def project(self,a,target='land'):
        if target=='G2':
            return a.reshape(*a.shape[:-2],-1)[...,self.coarse]
        if target=='land':
            return transform(a,self.W)
        vals=transform(a,self.station)
        return vals[...,:62].mean(-1,keepdims=True) if target=='kma62' else vals

    def expand(self,a):
        x=np.full((*a.shape[:-1],*self.mask.shape),np.nan)
        x[...,self.mask]=a
        return x

    def detail(self,values,base,clim,rain):
        if rain:
            out=((values/np.maximum(base,.1))@self.up.T)*clim.mean(0)
            return np.minimum(out,2*clim.max(0)),out>2*clim.max(0)
        out=(values-base)@self.up.T+clim.mean(0)
        return out,np.zeros_like(out,bool)
