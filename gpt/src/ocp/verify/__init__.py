import numpy as np
from scipy.special import ndtr
from ocp.methods import normal_members

def crps(x,y,fair=False):
    m=len(x)
    coeff=(2*np.arange(m)+1-m)/(m*(m-int(fair)))
    return np.abs(x-y).mean(0)-np.tensordot(coeff,np.sort(x,axis=0),axes=1)

def rps(x,y,lo,hi,fair=False):
    lower=(x<lo).mean(0)
    upper=(x>hi).mean(0)
    s=(lower-(y<lo))**2+(upper-(y>hi))**2
    if fair:
        s-=(lower*(1-lower)+upper*(1-upper))/(len(x)-1)
    return s

def score(pred,y,clim,fair=False,distribution=False):
    lo,hi=np.quantile(clim,[1/3,2/3],axis=0)
    x=pred.values
    c=crps(x,y)
    r=rps(x,y,lo,hi)
    if distribution and pred.distribution is not None:
        mu,sd,rain=pred.distribution
        if rain:
            q=normal_members(mu,sd,(np.arange(99)+.5)/99,True)
            cd=crps(q,y)
            bn=np.where(lo<=0,0,ndtr((np.sqrt(lo)-mu)/sd))
            an=ndtr((mu-np.sqrt(hi))/sd)
        else:
            z=(y-mu)/sd
            cd=sd*(z*(2*ndtr(z)-1)+np.sqrt(2/np.pi)*np.exp(-z*z/2)-1/np.sqrt(np.pi))
            bn=ndtr((lo-mu)/sd)
            an=ndtr((mu-hi)/sd)
        rd=(bn-(y<lo))**2+(an-(y>hi))**2
        return np.where(pred.flag,c,cd),np.where(pred.flag,r,rd)
    if fair and not pred.groups and pred.distribution is None:
        return np.where(pred.flag,c,crps(x,y,True)),np.where(pred.flag,r,rps(x,y,lo,hi,True))
    return c,r

def reference(y,clim,fair):
    lo,hi=np.quantile(clim,[1/3,2/3],axis=0)
    return crps(clim,y,fair),rps(clim,y,lo,hi,fair)

def skill(loss,ref):
    return 1-loss/ref if ref>0 else np.nan
