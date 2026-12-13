"""Two resampling conventions for the same calendar-balanced point estimates."""
import numpy as np

rng_seed=20261213

def boot_counts(n,b=8,nsim=2000):
    starts=np.random.default_rng(rng_seed).integers(n,size=(nsim,(n+b-1)//b))
    rows=np.concatenate([(s[:,None]+np.arange(b))%n for s in starts.T],axis=1)[:,:n]
    return np.vstack([np.ones(n), *[np.bincount(row,minlength=n) for row in rows]])

def wts(dates,blk=8):
    # Estimates + original resampling convention vs multiplicity preserved
    n=len(dates)
    reps=boot_counts(n,blk)
    periods,ic=np.unique(dates,return_inverse=True)
    n_yearmonth=np.bincount(ic)
    tally=reps @ (ic[:,None]==np.arange(len(periods))).astype(float)
    # Each target period has mass 1 if present in the reported procedure
    orig=reps/np.maximum(tally[:,ic],1.)
    # Sensitivity: each original exact target period has mass 1 before resampling,
    # then resample those mass-weighted individual observations with replacement.
    mult=reps/n_yearmonth[ic]
    def normalize(unadjusted):
        m=dates//100%100
        bymonth=unadjusted@(m[:,None]==np.arange(1,13)).astype(float)
        r=unadjusted/np.maximum(bymonth[:,m-1],1.e-30)
        return r/r.sum(axis=1,keepdims=True)
    return normalize(orig),normalize(mult)

def stats(t):
    return dict(est=t[0],lo=np.quantile(t[1:],.05),hi=np.quantile(t[1:],.95),p=max(1/2000,min(1,2*(t[1:]<=0).mean(),2*(t[1:]>=0).mean())))
def pairs(t):
    return {name+k:v for name,x in zip(('reported_','repeat_'),t) for k,v in stats(x).items()}
def named_leads(leads):
    lead=leads[0]
    return [leads] if '-' not in leads else [f'{lead}{j:02}' for j in range(int(leads[1:3]),int(leads[-2:])+1)]
