"""Reconcile Pre_Task without using it to train the grid methods."""
import io
from pathlib import Path
from collections import defaultdict
import json
import pandas as pd
import numpy as np
from ocp.io import load_cube, stream, require
from ocp.grid import Grid, matrix, transform
from ocp.clim import Observations

folder=Path('data/interim')
o=Observations(next(Path('../ERA5_ASOS').glob('*.nc')))
sample=load_cube(folder,'20240819','t15m','week')
g=Grid(o,sample)
np.savez(folder/'weights.npz',W=g.W,coarse=g.coarse,up=g.up,down=g.down,cells=g.cells,
         mask=g.mask,lat=o.lat,lon=o.lon,**g.weight)
idx=pd.read_parquet(folder/'index.parquet')
p=pd.read_csv(next(Path('../Pre_Task').glob('*coordinates.csv')))
require(set(p.stn)==set(o.stn[:62]),'KMA list')
y,x=p.latitude_deg_north.to_numpy(),p.longitude_deg_east.to_numpy()
W=[matrix(sample['lat'],sample['lon'],y,x,b) for b in (True,False)]
for v in ('t15m','prcp'):
    for target in ('land','G2','kma62','station'):
        o.prepare(g,v,target)
    for scale in ('week','mon'):
        u=idx.loc[(idx.variable==v)&(idx['product']==scale)]
        limits=np.unique(np.column_stack([np.concatenate(u.valid_start.tolist()),np.concatenate(u.valid_end.tolist())]),axis=0)
        require(len(limits)==(6277 if scale=='week' else 370),'unique periods')
        dest={'limits':limits}
        for target in ('land','G2','kma62','station'):
            a=o.values(v,limits,target)
            if target!='station':
                require(np.isfinite(a).all(),target+' missing')
            dest[target]=a.astype('f4')
        np.savez(folder/f'obs_{v}_{scale}.npz',**dest)
dates=sorted(idx.init.unique())
print('observations and weights saved',flush=True)
checks={}
with stream(next(Path('../Pre_Task').glob('*.gz'))) as tar:
    for m in tar:
        if not m.isfile() or not m.name.endswith(('.csv.gz','.csv')):
            continue
        filename=Path(m.name).name
        if 'legacy_probability' in m.name or 'period_reference' in m.name:
            continue
        if not any(s in m.name for s in ('/fcst_raw/','/hcst_mapping/','/reference_output/','asos_kma_daily')):
            continue
        df=pd.read_csv(io.BytesIO(tar.extractfile(m).read()),compression='gzip' if m.name.endswith('gz') else None,
                       dtype={'INIT_DATE':str,'DATE':str})
        if 'asos_kma_daily' in filename:
            from datetime import date
            day=np.array([date.fromisoformat(d).toordinal() for d in df.DATE])
            for v in ('t15m','prcp'):
                actual=o.values(v,np.column_stack([day,day]),'kma62').ravel()
                checks[v+'_daily_discrepancies']=int((abs(actual-df[v.upper()])>.001).sum())
            continue
        if '/reference_output/' in m.name:
            if filename.startswith('glosea6_asos_corrected_members'):
                df=df.loc[df.DATASET=='FCST']
            df.drop(columns=['SOURCE_FILE'],errors='ignore').to_parquet(folder/(filename.split('.')[0]+'.parquet'),index=False)
            continue
        var='t15m' if 't15m' in filename else 'prcp'
        scale='week' if '1mon' in filename else 'mon'
        hc='/hcst_mapping/' in m.name
        role='hc' if hc else 'fc'
        errors=[[],[]]
        df=df.loc[(df.INIT_DATE.isin(dates))&(df.LEAD.str[1:].astype(int)<=(8 if scale=='week' else 3))]
        for init,group in df.groupby('INIT_DATE'):
            c=load_cube(folder,init,var,scale)
            dims=(['SOURCE_YEAR'] if hc else [])+['MEMBER_NUMBER','LEAD']
            group=group.sort_values(dims)
            ids=group.MEMBER_NUMBER.unique()
            require(np.array_equal(ids,c['hid' if hc else 'fid']),init+' mismatch')
            if hc:
                require(np.array_equal(group.SOURCE_YEAR.unique(),c['year']),init+' years')
            for j,w in enumerate(W):
                vals=transform(c[role],w).mean(-1).ravel()
                errors[j].append(vals-group.VALUE.to_numpy())
        for j,kind in enumerate(['nearest','bilinear']):
            e=np.concatenate(errors[j])
            checks['_'.join([role,var,scale,kind])]=dict(n=len(e),mae=float(np.mean(abs(e))),bias=float(e.mean()))
        print(role,var,scale,checks['_'.join([role,var,scale,'nearest'])],flush=True)
Path('reports/p0.json').write_text(json.dumps(checks,indent=2))
require(checks['t15m_daily_discrepancies']==5 and checks['prcp_daily_discrepancies']==29,'daily check')
for key,ref in [('t15m_week',(.148,.211)),('prcp_week',(.293,.658)),
                ('t15m_mon',(.142,.204)),('prcp_mon',(.881,1.935))]:
    for kind,value in zip(['nearest','bilinear'],ref):
        require(abs(checks['fc_'+key+'_'+kind]['mae']-value)<.00055,'RAW regression '+key+kind)
