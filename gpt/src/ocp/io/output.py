"""Write, reopen and verify one product before publishing."""
import csv
from datetime import date
import json
from pathlib import Path
import netCDF4 as nc
import numpy as np
from ocp.clim import LEVELS,summary
from ocp.io import require

def area_rows(values,normals,g,var,init,scale):
    for region in ('all','south','north'):
        w=g.weight[region]
        for j,(x,y) in enumerate(zip(values,normals)):
            members=x@w
            climate=y@w
            stats=summary(members,climate,var=='prcp')
            rel=members.std(ddof=1)/max(1e-12,climate.std(ddof=1))
            row=dict(init=init,variable=var,product=scale,lead=j+1,area=region,
                     spread_ratio=rel,spread_warning=int(rel>1.2))
            row.update(zip(('P10','P33','P50','P66','P90'),stats.pop('quantiles')))
            row.update(stats)
            yield row

def check_file(path,g,o,c,var,normals):
    with nc.Dataset(path) as ds:
        ds.set_auto_mask(False)
        for k,a in dict(latitude=o.lat,longitude=o.lon,member=c['fid'],**o.masks).items():
            require(np.array_equal(ds[k][:],a),k+' coordinates')
        a=ds['corrected_members'][:]
        require(np.isfinite(a[...,g.mask]).all() and np.isnan(a[...,~g.mask]).all(),'member mask')
        if var=='prcp':
            require(np.all(a[...,g.mask]>=0),'negative rain')
        values=a[...,g.mask].transpose(1,0,2)
        stats=summary(values.transpose(1,0,2),np.stack(normals,axis=1),var=='prcp')
        for k,s in stats.items():
            raw=ds[k][:]
            require(np.isnan(raw[...,~g.mask]).all(),k+' ocean')
            require(np.allclose(raw[...,g.mask],s,rtol=1e-10,atol=1e-10,equal_nan=True),k+' mismatch')
        probs=np.stack([stats['prob_'+v] for v in ('bn','nn','an')])
        require(probs.min()>=0 and probs.max()<=1 and np.allclose(probs.sum(0),1),'probability')
        require(np.all(np.diff(stats['quantiles'],axis=0)>=0),'quantiles')
        return values

def publish(out,init,var,scale,c,preds,normals,g,o,meta):
    rain=var=='prcp'
    path=out/f"ocp_{'prcp' if rain else 't2m'}_{scale}_{init}.nc"
    tmp=path.with_suffix('.tmp')
    values=np.stack([p.values for p in preds],axis=1)
    normals_array=np.stack(normals,axis=1)
    stats=summary(values,normals_array,rain)
    flags=np.stack([p.flag for p in preds])
    units='mm' if rain else 'degree_Celsius'
    with nc.Dataset(tmp,'w') as ds:
        ds.setncatts(meta)
        ds.init=init
        ds.member_groups=json.dumps([p.groups for p in preds])
        ds.member_count=len(c['fid'])
        ds.time_note='Inclusive operational calendar dates paired with KST observations. No shift of model values.'
        ds.grid_note='0.25 degree output. Model spacing ~0.56 x 0.83 degrees. M04-M06 unsupported.'
        ds.source='Contains modified Copernicus Climate Change Service information [2026]. Hersbach et al. (2020). GloSea6 KMA.'
        for k,a in dict(latitude=o.lat,longitude=o.lon,lead=np.arange(1,len(preds)+1),
                        member=c['fid'],quantile=LEVELS).items():
            ds.createDimension(k,len(a))
            ds.createVariable(k,a.dtype,(k,))[:]=a
        ds['latitude'].units='degrees_north'
        ds['longitude'].units='degrees_east'
        for k,a in o.masks.items():
            ds.createVariable(k,'i1',('latitude','longitude'))[:]=a
        for k,a in dict(original_lead=np.arange(1,len(preds)+1),outlook_lead=c['outlook'],
                        valid_start=c['ft'][:,0],valid_end=c['ft'][:,1]).items():
            v=ds.createVariable(k,'i4',('lead',))
            if k.startswith('valid'):
                v.units='days since 1970-01-01'
                v.calendar='proleptic_gregorian'
                a=a-date(1970,1,1).toordinal()
            v[:]=a
        dims=('lead','latitude','longitude')
        for k,a in dict(corrected_members=values,**stats).items():
            extra={'corrected_members':('member',),'quantiles':('quantile',)}.get(k,())
            v=ds.createVariable(k,'f8',extra+dims,zlib=True,complevel=2,fill_value=np.nan)
            v.units='1' if k.startswith('prob_') else ('%' if k=='anomaly' and rain else units)
            v[:]=g.expand(a)
        for k,a,meaning in [('fallback_flag',flags,'normal constant dry_climatology numerical'),
                            ('quality_flag',np.isnan(stats['anomaly']),'normal undefined_ratio')]:
            v=ds.createVariable(k,'i1',dims,fill_value=-1)
            v.flag_meanings=meaning
            v.flag_values=np.arange(len(meaning.split()),dtype='i1')
            v[:]=np.nan_to_num(g.expand(a),nan=-1)
    actual=check_file(tmp,g,o,c,var,normals)
    rows=list(area_rows(actual,normals,g,var,init,scale))
    tmp.replace(path)
    return path,rows

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
