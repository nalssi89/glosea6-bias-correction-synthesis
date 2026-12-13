from datetime import date
import numpy as np
import pandas as pd
import pytest
from ocp.split import training,available,past
from ocp.grid import matrix
from ocp.clim import normal_times,summary
from ocp.methods import predict,ALL,mean_correct,ecc,bundle,restore,empirical
from ocp.verify import crps,rps,score
from ocp.verify.bootstrap import weights
from ocp.pipeline.selection import aggregate
from ocp.pipeline.backtest import correction

@pytest.mark.parametrize('s,scale,yr,expected',[
    ('2024-02-26','week',2023,'2023-03-04'),('2024-02-29','week',2023,'2023-03-07'),
    ('2024-12-30','week',2020,'2021-01-05'),('2023-02-01','mon',2024,'2024-02-29')])
def test_calendar(s,scale,yr,expected):
    row=normal_times(date.fromisoformat(s).toordinal(),scale,yr,yr)[0]
    assert row[1]==date.fromisoformat(expected).toordinal()

def test_purging():
    mask=training([2013,2014,2015,2016,2017],[[1,3],[4,8],[8,10],[13,15],[17,18]],2015,[(8,10)],cutoff=15)
    assert mask.tolist()==[True,False,False,False,False]
    today=date(2023,1,2).toordinal()
    assert not available(today-7,'20230102',7)
    assert available(today-8,'20230102',7)
    history=[(today-15,today-8,10.),(today-10,today-7,100.)]
    assert correction(history,'20230102',7,True)[1]==0
    assert correction(history,'20230102',7,False)[0]==1.
    assert not past('20221017',2)
    assert not past('20260511',2,True)

def test_scores():
    x=np.array([[1.,0],[2.,0],[4.,4]])
    y=np.array([3.,2.])
    d=abs(x[:,None]-x[None,:]).sum((0,1))
    for fair in [True,False]:
        expected=abs(x-y).mean(0)-d/(2*len(x)*(len(x)-fair))
        np.testing.assert_allclose(crps(x,y,fair),expected)
    assert rps(np.arange(3),1,1,1)==pytest.approx(2/9)
    assert rps(np.arange(3),1,1,1,True)==pytest.approx(0)
    s=summary(np.zeros((3,1)),np.zeros((30,1)),True)
    assert s['prob_nn']==1 and np.isnan(s['anomaly'])

@pytest.mark.parametrize('rain',[True,False])
@pytest.mark.parametrize('method',ALL)
def test_vector(method,rain):
    gen=np.random.default_rng(3)
    h,o,f=[gen.normal(size=s) for s in [(24,7,4),(24,4),(56,4)]]
    if rain:
        h,o,f=[np.maximum(0,x) for x in (h,o,f)]
    ids=np.arange(56)+101
    def fit(idx,order):
        return predict(method,h[:,:,idx],o[:,idx],np.arange(1993,2017),f[order][:,idx],2025,rain,
                       ids[order],'shared',alignment=3 if rain else 1.7,weight=.3).values
    original=fit(slice(None),np.arange(len(f)))
    for j in range(4):
        np.testing.assert_allclose(original[:,j:j+1],fit(slice(j,j+1),np.arange(len(f))),atol=1e-9)
    perm=gen.permutation(len(f))
    np.testing.assert_allclose(original[perm],fit(slice(None),perm),atol=1e-9)
    if rain:
        assert original.min()>=0
    if method=='M1':
        fitted=mean_correct(h,o,h.reshape(-1,4),rain)
        np.testing.assert_allclose(fitted.mean(0),o.mean(0))

def test_zero_fallback():
    h=np.zeros((24,7,3))
    o=np.ones((24,3))
    f=np.zeros((56,3))
    ids=np.arange(len(f))
    p=predict('M1',h,o,np.arange(24),f,25,True,ids,'seed')
    assert np.all(p.flag==2) and np.all(p.values==1)
    q=np.arange(56)[:,None]*np.ones((1,3))
    order=ecc(q,f,ids,'seed')
    assert np.all(order==order[:,[0]])
    assert np.all(np.sort(order,axis=0)==q)

@pytest.mark.parametrize('n',[2,3,5])
def test_groups(n):
    ids=np.arange(56)+100
    raw=np.arange(56)[:,None]
    x,groups=bundle(raw,ids,n)
    assert sorted(sum(groups,[]))==ids.tolist()
    assert len(groups)==56//n and max(map(len,groups))<=n+1
    y=restore(x,list(map(len,groups)),raw,ids,7)
    np.testing.assert_array_equal(y.ravel(),np.sort(np.repeat(x.ravel(),list(map(len,groups)))))

def test_bilinear():
    x=np.array([1.,2.,3.])
    y=np.array([3.,2.,1.])
    a=np.array([1.,1.5,2.8])
    b=np.array([1.2,1.,2.7])
    w=matrix(y,x,a,b)
    np.testing.assert_allclose(w.sum(1),1.)
    assert (w>=0).all()
    for yy in (y,y[::-1]):
        np.testing.assert_allclose(matrix(yy,x,a,b)@(yy[:,None]+2*x).ravel(),a+2*b)
    with pytest.raises(ValueError):
        matrix(y,x,a+5,b)

def test_month_balancing():
    d=pd.DataFrame(dict(start=[1,1,2,3,4],lead=[1,1,1,1,2],month=[1,1,1,2,2],
                        crps=[1.,3.,4.,8.,6.],group='all',rps=1.,ref_crps=1.,ref_rps=1.))
    w=weights(d,'mon',dict(blocks={'mon':2},seed=8,replicates=80))
    np.testing.assert_allclose(w.sum(1),1)
    expected=(((2+4)/2+8)/2+6)/2
    assert w[0]@d.crps==expected
    assert aggregate(d,['group']).crps[0]==expected

def test_qm_knots_and_ecc_scores():
    from ocp.methods import Prediction
    f=np.arange(10.)[:,None]
    y=f**2
    z=empirical(f,y,f,False,False,np.arange(10),'seed')
    np.testing.assert_allclose(y,z)
    p=Prediction(f,np.zeros(1),[[0,1]])
    loss=score(p,np.array([2.]),y,fair=True)
    np.testing.assert_allclose(loss[0],crps(f,2.))

def test_gaussian_score():
    from ocp.methods import Prediction
    p=Prediction(np.zeros((3,1)),np.zeros(1),[],(np.zeros(1),np.ones(1),False))
    loss=score(p,np.zeros(1),np.arange(-4.,5.)[:,None],fair=True,distribution=True)
    np.testing.assert_allclose(loss[0],(np.sqrt(2)-1)/np.sqrt(np.pi))

def test_regression_recovery():
    from ocp.methods import regression
    rng=np.random.default_rng(47)
    x=rng.normal(size=(6000,1))
    h=x[:,None,:]+rng.normal(scale=.01,size=(6000,7,1))
    o=1.2+.6*x+rng.normal(scale=.8,size=x.shape)
    mean,sd=regression(h,o,np.zeros((56,1)),False,emos=True)
    np.testing.assert_allclose(mean,1.2,atol=.05)
    np.testing.assert_allclose(sd,.8,atol=.06)
