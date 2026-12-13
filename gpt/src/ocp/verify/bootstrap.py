import numpy as np
import pandas as pd
from ocp.io import require

def weights(d,scale,rule,length=None):
    """Paired circular blocks. Row zero contains the point-estimate weights."""
    init_or_month='init' if scale=='week' else 'start'
    timeline,ix=np.unique(d[init_or_month],return_inverse=True)
    n=len(timeline)
    length=length or rule['blocks'][scale]
    rng=np.random.default_rng(rule['seed'])
    k=rule['replicates']
    starts=rng.integers(0,n,(k,(n+length-1)//length))
    sample=((starts[:,:,None]+np.arange(length))%n).reshape(k,-1)[:,:n]
    counts=np.ones((k+1,n))
    counts[1:]=0
    np.add.at(counts,(np.arange(k)[:,None]+1,sample),1)
    # Split each target's weight among same-lead issues before calendar balancing.
    copies=d.groupby(['lead','start']).start.transform('size').to_numpy()
    w=counts[:,ix]/copies
    labels=d[['lead','month']].to_numpy()
    for level in (2,1):
        for group in np.unique(labels[:,:level],axis=0):
            keep=np.all(labels[:,:level]==group,axis=1)
            total=w[:,keep].sum(1,keepdims=True)
            w[:,keep]/=np.where(total>0,total,1)
    w/=w.sum(1,keepdims=True)
    require(np.isfinite(w).all(),'invalid bootstrap')
    return w

def interval(matrix,a,b,alpha):
    scores=matrix@(a-b)
    low,high=np.quantile(scores[1:],[alpha/2,1-alpha/2])
    return float(scores[0]),float(low),float(high)
