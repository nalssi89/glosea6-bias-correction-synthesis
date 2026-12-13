"""Reverse checks on Pre_Task. These models do not contribute to the selection."""
import io
from pathlib import Path
import numpy as np
import pandas as pd
from ocp.io import stream
from ocp.pipeline.experiments import ROOT
from ocp.pipeline.selection import REPORT

def prepare():
    with stream(next(Path('../Pre_Task').glob('*.gz'))) as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith('csv.gz'): continue
            if 'period_reference' in m.name or '/fcst_raw/' in m.name or '/hcst_mapping/' in m.name:
                df=pd.read_csv(io.BytesIO(tar.extractfile(m).read()),compression='gzip',
                               dtype={'INIT_DATE':str},low_memory=False)
                df.drop(columns=['SOURCE_FILE'],errors='ignore').to_parquet(ROOT/(m.name.split('/')[-2]+'_'+Path(m.name).stem+'.parquet'),index=False)

def trend(y,t,yr):
    x=t-t.mean()
    slope=x@(y-y.mean())/(x@x)
    return y-y.mean()-slope*x, y.mean()+slope*(yr-t.mean()),slope

def run():
    path=ROOT/'asos_asos_kma_period_reference.csv.parquet'
    if not path.exists(): prepare()
    ref=pd.read_parquet(path)
    out=pd.read_parquet(ROOT/'glosea6_asos_corrected_members.parquet')
    results=[]
    for prod in ('1mon','3mon'):
        for var in ('t15m','prcp'):
            h,f=[pd.read_parquet(ROOT/f'{p}_{prod}_{var}.csv.parquet') for p in ('hcst_mapping','fcst_raw')]
            keys=['INIT_DATE','LEAD']
            hist=h.groupby(keys)
            fut=f.groupby(keys)
            cl=ref[(ref.VARIABLE==var)&(ref.PRODUCT==prod)].groupby(keys)
            results_df=out[(out.VARIABLE==var)&(out.PRODUCT==prod)].groupby(keys)
            for idx,fc in fut:
                init,lead=idx
                if init>'20260727' or (prod=='3mon' and int(lead[1:])>3): continue
                c=cl.get_group(idx)
                o=c[c.REFERENCE_YEAR.between(1993,2022)].sort_values('REFERENCE_YEAR')
                x=hist.get_group(idx)
                raw=fc.sort_values('MEMBER_NUMBER').VALUE.to_numpy()
                true=results_df.get_group(idx).sort_values('MEMBER_NUMBER').VALUE.to_numpy()
                tgt=int(str(o.TARGET_END.iloc[0])[:4])
                orig=int(init[:4])
                hy=x.SOURCE_YEAR.to_numpy()
                vals=x.VALUE.to_numpy()
                for paired in (True,False):
                    obs=o[o.REFERENCE_YEAR<=hy.max()] if paired else o
                    oy=obs.REFERENCE_YEAR.to_numpy()
                    y=obs.VALUE.to_numpy()
                    if var=='t15m':
                        dx,base,slope=trend(vals,hy,orig)
                        dy,end,obs_slope=trend(y,oy,tgt)
                        variants={}
                        for ddof in (0,1):
                            ratio=dy.std(ddof=ddof)/dx.std(ddof=ddof)
                            variants[f'init_to_end_{ddof}']=(raw-base)*ratio+end
                            variants[f'end_to_end_{ddof}']=(raw-base-slope*(tgt-orig))*ratio+end
                            variants[f'init_to_init_{ddof}']=(raw-base)*ratio+end-obs_slope*(tgt-orig)
                    else:
                        src=np.sort(vals)
                        p=np.linspace(0,1,len(src))
                        right=np.interp(raw,src,p)
                        left=1-np.interp(-raw,-src[::-1],p)
                        variants={'tied':np.quantile(y,np.where(raw<=src[0],0,np.where(raw>=src[-1],1,(left+right)/2))),'left':np.quantile(y,left),
                                  'endpoints':np.quantile(y,np.where(raw<=src[0],0,right)),
                                  'first':np.quantile(y,np.where(raw>=src[-1],1,left)),
                                  'midrank':np.quantile(y,(left+right)/2),
                                  'linear':np.quantile(y,np.interp(raw,src,p)),
                                  'cdf':np.quantile(y,np.searchsorted(src,raw,side='right')/len(src)),
                                  'mid':np.quantile(y,np.interp(raw,src,(np.arange(len(src))+.5)/len(src)))}
                    for method,z in variants.items():
                        diff=np.abs(z-true)
                        results.append([init,prod,var,lead,tgt!=orig,int(hy.max()-1992),len(oy),method,diff.mean(),diff.max()])
    d=pd.DataFrame(results,columns='init product var lead crossing hcst obs model mae max_error'.split())
    d.to_parquet(ROOT/'pretask_fit.parquet',index=False)
    tab=d.groupby(['var','product','crossing','hcst','obs','model']).mae.mean().reset_index()
    tab.to_csv(REPORT/'pretask_fit.csv',index=False)
    print(tab[tab.hcst==24].sort_values('mae').groupby(['var','product','crossing','obs']).head(1).to_string(index=False))

if __name__=='__main__':
    run()
