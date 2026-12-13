"""Independent checks on the actual delivered members and CSV, plus spatial controls."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from datetime import date
import json
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control,rankdata
from ocp.io import require,sha,load_cube
from ocp.io.output import check_file,area_rows
from ocp.pipeline.experiments import ROOT,SCORES,context,list_cases,VARIABLES,SCALES
from ocp.pipeline.selection import REPORT,read_config,RULE,core
from ocp.pipeline.backtest import losses
from ocp.verify.bootstrap import weights
from ocp.verify import crps
from ocp.clim import normal_times

def inspect(args):
    v,s=args
    key=v+'_'+s
    o,g=context()
    o.prepare(g,v,'land')
    rng=np.random.default_rng(4612)
    r=read_config(RULE)
    records=[]
    spatial=[]
    fields=[]
    checks=[]
    A=np.full(g.mask.shape,-1)
    A[g.mask]=np.arange(403)
    pairs=np.concatenate([np.stack([A[:-1].ravel(),A[1:].ravel()],1),np.stack([A[:,:-1].ravel(),A[:,1:].ravel()],1)])
    left,right=pairs[(pairs>=0).all(1)].T
    for init in list_cases():
        root=Path('results/operational')/init
        tag='prcp' if v=='prcp' else 't2m'
        path=root/f'ocp_{tag}_{s}_{init}.nc'
        meta=json.loads((root/'run_manifest.json').read_text())
        require(sha(path)==meta['products'][key]['output_sha'],'checksum')
        require(meta['config_sha']==sha('configs/operational.yaml'),'configuration')
        c=load_cube(ROOT,init,v,s)
        normals=[o.normal(v,s,a) for a,b in c['ft']]
        values=check_file(path,g,o,c,v,normals)
        csv=pd.read_csv(root/'area_summary.csv',dtype={'init':str})
        csv=csv.loc[(csv.variable==v)&(csv['product']==s)].reset_index(drop=True)
        expected=pd.DataFrame(area_rows(values,normals,g,v,init,s))
        pd.testing.assert_frame_equal(csv,expected,check_dtype=False,atol=1e-9,rtol=1e-9)
        checks.append([init,key,len(c['fid']),len(csv),int(expected.spread_warning.sum()),
                       meta['products'][key]['years'],meta['products'][key]['fallback_cells'],sha(path)])
        for j,(a,b) in enumerate(c['ft']):
            if j+1 not in r['core'][s]: continue
            x=values[j]
            y=o.values(v,[a,b])
            cl=normals[j]
            lo,hi=np.quantile(cl,[1/3,2/3],axis=0)
            loss=losses(x,y,lo,hi)
            ref=losses(cl,y,lo,hi)
            pin=y-np.quantile(x,.9,axis=0)
            root_mae=abs(np.sqrt(np.maximum(0,x.mean(0)))-np.sqrt(np.maximum(0,y))) if v=='prcp' else np.zeros_like(y)
            dry=(x<1).mean(0)-(y<1) if v=='prcp' else np.zeros_like(y)
            fields.append(np.stack([*loss,*ref,(x<lo).mean(0),y<lo,(x>hi).mean(0),y>hi,
                ((x<y).mean(0)+rng.random(len(y))*(x==y).mean(0)),x.mean(0)-cl.mean(0),y-cl.mean(0),
                np.maximum(.9*pin,-.1*pin),root_mae,dry]))
            records.append([init,j+1,int(a),date.fromordinal(int(a)).month])
            for kind,z in [('original',x),('shuffled',rng.permuted(x,axis=0))]:
                delta=abs(z[:,left]-z[:,right])
                pattern=np.corrcoef(z.mean(0)-cl.mean(0),y-cl.mean(0))[0,1]
                for area in ('all','south','north'):
                    w=g.weight[area]
                    spatial.append([v,s,init,j+1,area,kind,crps(z@w,y@w),(z@w).std(ddof=1),
                                    z.mean(0)@w-y@w,delta.mean(),np.quantile(delta,.9),pattern])
    d=pd.DataFrame(records,columns=['init','lead','start','month'])
    W=weights(d,s,r)
    x=np.array(fields)
    a=np.einsum('i,ijk->jk',W[0],x)
    p=np.minimum(1,2*(np.minimum((W[1:]@(x[:,0]-x[:,8])>=0).sum(0),(W[1:]@(x[:,0]-x[:,8])<=0).sum(0))+1)/(len(W)))
    maps=pd.DataFrame(dict(lat=g.y,lon=g.x,bias=a[2],mae=a[3],crpss=1-a[0]/a[8],rpss=1-a[1]/a[9],
        p=p,q=false_discovery_control(p),msss=1-a[4]/a[12],acc=a[0]*0))
    def acc(i,j):
        a1=x[:,i]-a[i]
        a2=x[:,j]-a[j]
        return (W[0]@(a1*a2))/np.sqrt((W[0]@(a1*a1))*(W[0]@(a2*a2)))
    maps['acc']=acc(21,22)
    maps.to_csv(REPORT/('map_'+key+'.csv'),index=False)
    w=np.outer(W[0],g.weight['all']).ravel()
    result=[]
    for area in ['all','south','north','edge','jeju']:
        u=g.weight[area]
        result.append(dict(product=key,area=area,crps=a[0]@u,crpss=1-(a[0]@u)/(a[8]@u),rpss=1-(a[1]@u)/(a[9]@u),
            bias=a[2]@u,mae=a[3]@u,rmse=np.sqrt(a[4]@u),acc=maps.acc@u,msss=1-(a[4]@u)/(a[12]@u),
            bss_bn=1-(a[6]@u)/(a[14]@u),bss_an=1-(a[7]@u)/(a[15]@u),spread_error=np.sqrt((a[5]@u)/(a[4]@u)),
            pinball90=a[23]@u,sqrt_mae=a[24]@u if v=='prcp' else np.nan,dry_bias=a[25]@u if v=='prcp' else np.nan))
    bins=np.linspace(0,1,11)
    rel=[]
    for i,name in [(16,'BN'),(18,'AN')]:
        prob,yes=x[:,i].ravel(),x[:,i+1].ravel()
        pos=w*yes
        neg=w*(1-yes)
        rank=np.unique(prob,return_inverse=True)[1]
        a1=np.bincount(rank,weights=pos)
        a2=np.bincount(rank,weights=neg)
        result[0]['auc_'+name]=(a1@(a2.cumsum()-.5*a2))/(pos.sum()*neg.sum())
        mass,frequency,mean=[np.histogram(prob,bins,weights=z)[0] for z in [w,pos,w*prob]]
        result[0]['reliability_'+name]=np.nansum((frequency-mean)**2/np.maximum(mass,1e-15))
        result[0]['resolution_'+name]=np.nansum((frequency-mass*pos.sum())**2/np.maximum(mass,1e-15))
        for k in range(10):
            rel.append([key,name,k,mass[k],mean[k]/mass[k] if mass[k] else None,frequency[k]/mass[k] if mass[k] else None])
    pit=np.histogram(x[:,20].ravel(),bins,weights=w)[0]
    for k in range(10): rel.append([key,'PIT',k,pit[k],None,None])
    return (pd.DataFrame(checks,columns='init product members rows warnings years fallback sha256'.split()),
            pd.DataFrame(spatial,columns='var scale init lead area experiment crps spread error adjacent_mean adjacent_p90 pattern'.split()),
            pd.DataFrame(result),pd.DataFrame(rel,columns='product event bin mass mean frequency'.split()))

def run():
    with ProcessPoolExecutor(4) as ex:
        out=list(ex.map(inspect,[(v,s) for v in VARIABLES for s in SCALES]))
    for file,parts in zip(['QC','spatial','operational','calibration'],zip(*out)):
        data=pd.concat(parts,ignore_index=True)
        data.to_csv(REPORT/(file+'.csv'),index=False)
        print(file,len(data))
if __name__=='__main__':
    run()
