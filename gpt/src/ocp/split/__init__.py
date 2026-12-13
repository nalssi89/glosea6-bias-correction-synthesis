"""Dates are inclusive Gregorian ordinals. No dependence on local timezone."""
from datetime import date, timedelta
import numpy as np

def disjoint(periods,blocked):
    periods=np.asarray(periods)
    ok=np.ones(periods.shape[:-1],dtype=bool)
    for a,b in np.asarray(blocked).reshape(-1,2):
        ok &= (periods[...,1]<a)|(periods[...,0]>b)
    return ok

def training(years, periods, test_year=None, blocked=(), last=2016,cutoff=None):
    keep=(np.asarray(years)<=last)&disjoint(periods,blocked)
    if test_year is not None:
        keep &= np.asarray(years)!=test_year
    if cutoff is not None:
        keep &= np.asarray(periods)[...,1]<cutoff
    return keep

def available(end,init,delay):
    return np.asarray(end)+delay<date.fromisoformat(init).toordinal()

def past(init,count,extended=False):
    begin='20260511' if extended and init>='20260511' else ('20221017' if init>='20221017' else '20220307')
    days=[(date.fromisoformat(init)-timedelta(weeks=i)).strftime('%Y%m%d') for i in range(1,count+1)]
    return [s for s in days if s>=begin]
