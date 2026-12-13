"""Streaming GloSea6 archive ingestion and issue-local cubes."""
import csv
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import netCDF4 as nc
import numpy as np

def sha(path):
    with open(path,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def stream(path):
    return tarfile.open(path, 'r|gz', bufsize=2**20)

def parse(blob, name, meta):
    with nc.Dataset('raw',memory=blob) as ds:
        ds.set_auto_mask(False)
        a = ds[meta['variable']][:]
        lat,lon = (ds[k][:].astype(float) for k in ('lat_0','lon_0'))
        ids = np.array([int(s.tobytes().split()[-1]) for s in ds['ensemble0_info'][:]])
        require(ds[meta['variable']].units == meta['units'],name+' units')
    periods = meta['logical_periods']
    n = 8 if '/week/' in name else 3
    require(a.shape==(len(ids),n,26,14) and len(ids)==len(set(ids))==meta['member_count'],name+' members')
    require(len(periods)==n and [p['original_lead'] for p in periods]==list(range(1,n+1)),name+' leads')
    require(np.isfinite(a).all() and np.abs(a).max()<1e10,name+' missing')
    require(hashlib.sha256(blob).hexdigest()==meta['output_sha256'], name+' hash')
    times=np.array([[date.fromisoformat(p[k]).toordinal() for k in ('valid_start','valid_end')] for p in periods])
    days=times[:,1]-times[:,0]+1
    require(((days==7) if n==8 else ((days>=28)&(days<=31))).all(), name+' dates')
    var=name.split('/')[0]
    require(str(meta['source_init'])==name.split('_')[-2] and var==meta['element_code']
            and meta['dataset'].upper()==name.split('/')[3],name+' source')
    require(meta['units']==('K' if var=='t15m' else 'kg m-2 s-1'),name+' unit')
    order=ids.argsort()
    a=a[order]
    stats=Counter()
    if var=='prcp':
        require(a.min()>=0,name+' negative rain')
        stats.update(total=a.size,raw=int((a==0).sum()),clean=int((a<1e-8).sum()))
        a[a<1e-8]=0
        a=(a.astype(float)*(days*86400)[None,:,None,None]).astype('f4')
    else:
        a=(a.astype(float)-273.15).astype('f4')
    return dict(values=a,ids=ids[order],times=times,lat=lat,lon=lon,stats=stats,
                outlook=np.array([p['outlook_lead'] or -1 for p in periods]),sha=meta['output_sha256'])

def combine(rows):
    require(0 in rows and len(rows)>1,'missing FCST or HCST')
    fc=rows[0]
    years=sorted(set(rows)-{0})
    for r in rows.values():
        for key in ['lat','lon','outlook']:
            require(np.array_equal(r[key],fc[key]),'coordinate mismatch: '+key)
    require(all(np.array_equal(rows[yr]['ids'],rows[years[0]]['ids']) for yr in years),'HCST ids differ')
    return dict(lat=fc['lat'],lon=fc['lon'],outlook=fc['outlook'],fc=fc['values'],ft=fc['times'],
                fid=fc['ids'],hid=rows[years[0]]['ids'],year=np.array(years),
                hc=np.stack([rows[y]['values'] for y in years]),ht=np.stack([rows[y]['times'] for y in years]))

def cube_path(root,init,var,scale):
    return Path(root)/init/f'{var}_{scale}.nc'

def save_cube(path,init,c):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with nc.Dataset(tmp,'w') as ds:
        dims={'year':len(c['year']),'fid':len(c['fid']),'hid':len(c['hid']),'lead':len(c['ft']),
              'lat':26,'lon':14,'bounds':2}
        ds.init=init
        for k,n in dims.items():
            ds.createDimension(k,n)
        shapes=dict(ft='lead bounds',ht='year lead bounds',hc='year hid lead lat lon',
                    fc='fid lead lat lon',outlook='lead')
        for k,a in c.items():
            v=ds.createVariable(k,a.dtype,shapes.get(k,k).split())
            v[:]=a
            if k in ['fc','hc']:
                v.units='degC' if path.name.startswith('t15m') else 'mm'
            if k in ['ft','ht']:
                v.units='Gregorian ordinal, 1=0001-01-01 KST calendar label'
    tmp.replace(path)

def load_cube(root,init,var,scale):
    path=cube_path(root,init,var,scale)
    if path.is_file():
        with nc.Dataset(path) as ds:
            ds.set_auto_mask(False)
            require(ds.init==init,'init mismatch')
            c={k:v[:] for k,v in ds.variables.items()}
            for member,array in [('fid','fc'),('hid','hc')]:
                ids=c[member]
                require(len(np.unique(ids))==len(ids)==c[array].shape[-4],'duplicate or invalid member')
                require(np.isfinite(c[array]).all() and np.abs(c[array]).max()<1e10,'invalid values')
                if var=='prcp':
                    require(np.min(c[array])>=0,'negative precipitation')
            require(len(c['ft'])==(8 if scale=='week' else 3) and c['ht'].shape[1]==len(c['ft']),'leads')
            return c
    rows={}
    folder=Path(root)/var/'NATIVE'/init
    for file in sorted(folder.glob('*/'+scale+'/*.nc')):
        name=file.relative_to(root).as_posix()
        year=int(file.name.split('_')[-2][:4]) if '/HCST/' in name else 0
        require(year not in rows,name+' duplicate')
        rows[year]=parse(file.read_bytes(),name,json.loads(file.with_suffix('.json').read_text()))
    return combine(rows)

def ingest(root,dest):
    import pandas as pd
    source,=root.glob('Glosea6/*prcp*gz')
    pairs,=root.glob('Glosea6/*PAIRS*gz')
    expected={}
    with stream(pairs) as tar:
        for item in tar:
            if item.name.endswith('model_obs_pairs.csv'):
                for r in csv.DictReader(line.decode() for line in tar.extractfile(item)):
                    key=(r['model_path'],int(r['time_index_0based']))
                    require(key not in expected,'duplicate pair')
                    expected[key]=(int(r['lead']),r['valid_start'],r['valid_end'])
    require(len(expected)==128084,'unexpected pair count')
    count=Counter(path for path,j in expected if j==0)
    files=Counter(tuple(p.split('/')[k] for k in (2,0,4)) for p in count)
    waiting={}
    groups=defaultdict(dict)
    stats=defaultdict(Counter)
    manifest=[]
    coord=None
    with stream(source) as tar:
        for member in tar:
            if not member.isfile():
                continue
            stem,ext=member.name.rsplit('.',1)
            pair=waiting.setdefault(stem,{})
            pair[ext]=tar.extractfile(member).read()
            if len(pair)<2:
                continue
            waiting.pop(stem)
            name=stem+'.nc'
            var,_,init,kind,scale,basename=name.split('/')
            meta=json.loads(pair['json'])
            for j,p in enumerate(meta['logical_periods']):
                require(expected.pop((name,j))==(p['original_lead'],p['valid_start'],p['valid_end']),name)
            row=parse(pair['nc'],name,meta)
            xy=(row['lat'].tobytes(),row['lon'].tobytes())
            if coord is None:
                coord=xy
            require(xy==coord,'grid changed')
            stats[kind+'_'+scale].update(row['stats'])
            yr=int(meta['source_init'][:4]) if kind=='HCST' else 0
            key=init,var,scale
            require(yr not in groups[key],name+' duplicate')
            groups[key][yr]=row
            manifest.append(dict(init=init,variable=var,product=scale,kind=kind,source_year=yr,
                                 path=name,sha256=row['sha'],n_members=len(row['ids']),member_ids=row['ids'],
                                 valid_start=row['times'][:,0],valid_end=row['times'][:,1],outlook=row['outlook']))
            if len(groups[key])==files[key]:
                c=combine(groups.pop(key))
                require(list(c['year'])==list(range(1993,2023 if init>='20260511' else 2017)),name+' years')
                save_cube(cube_path(dest,init,var,scale),init,c)
    require(not expected and not waiting and not groups and len(manifest)==23288,'incomplete archive')
    df=pd.DataFrame(manifest).sort_values(['init','variable','product','source_year'])
    df.to_parquet(dest/'index.parquet',index=False)
    report=dict(pairs=128084,files=len(df),inits=int(df.init.nunique()),precipitation=stats,
                source_hash=sha(source),pair_hash=sha(pairs))
    (dest/'archive.json').write_text(json.dumps(report,indent=2))
    print(report)
