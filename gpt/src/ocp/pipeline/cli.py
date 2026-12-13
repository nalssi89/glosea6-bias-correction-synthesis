"""Operational CLI. Inputs can be native NC+JSON directories or validated cubes."""
import argparse
from datetime import date
import json
from pathlib import Path
import warnings
import numpy as np
from ocp.clim import summary
from ocp.io import require, sha, load_cube, cube_path
from ocp.io.output import publish, write_csv
from ocp.methods import match, predict
from ocp.pipeline import setup, read_config, year
from ocp.pipeline.experiments import get_history, history_coeff
from ocp.split import past

def inputs(root,stamp,var,scale):
    cube=cube_path(root,stamp,var,scale)
    if cube.exists():
        return [cube]
    return sorted(p for p in (Path(root)/var/'NATIVE'/stamp).glob('*/'+scale+'/*') if p.suffix in ('.nc','.json'))

def for_lead(config,key,j):
    option=config['methods'][key]
    if isinstance(option,dict):
        return option.get(str(j+1),option['default'])
    return option

def forecast(root,init,var,scale,o,g,config,target='land',state=None):
    key=var+'_'+scale
    c=load_cube(root,init,var,scale)
    rain=var=='prcp'
    training=config.get('training_by_product',{}).get(key,config.get('training',24))
    require(training in (24,30) and config.get('k',0) in (0,1,2),'training or k')
    extended=training==30 and init>='20260511'
    n=30 if extended else 24
    require(len(c['year'])>=n,'missing training years')
    o.prepare(g,var,target)
    stamps=[init]
    for stamp in past(init,config.get('k',0),extended):
        if not inputs(root,stamp,var,scale):
            warnings.warn('Shortened training window at '+stamp)
            break
        stamps.append(stamp)
    cubes=[c]+[load_cube(root,s,var,scale) for s in stamps[1:]]
    for cube in cubes:
        require(np.array_equal(cube['year'][:n],np.arange(1993,1993+n)),'year list')
        require(cube['hc'].shape[1]==c['hc'].shape[1],'regime boundary')
    h=g.project(np.concatenate([v['hc'][:n] for v in cubes]),target)
    times=np.concatenate([v['ht'][:n] for v in cubes])
    require(times[...,1].max()<date.fromisoformat(init).toordinal(),'future training date')
    obs=o.values(var,times,target)
    f=g.project(c['fc'],target)
    methods=[for_lead(config,key,j) for j in range(len(c['ft']))]
    hist={}
    history=[]
    if any('history' in m for m in methods):
        if state is None:
            hist=get_history(root,init,var,scale,o,g,target)
            history=[s for s in past(init,52) if inputs(root,s,var,scale)]
            if len(history)<52:
                warnings.warn(f'{key}: {len(history)} prior issues')
        else:
            history=state['history']
            require(all(s<init for s in history),'future history')
    preds=[]
    normals=[]
    params=[]
    for j,period in enumerate(c['ft']):
        a=period[0]
        normal=o.normal(var,scale,a,target)
        require(np.isfinite(normal).all(),'missing climatology')
        train=h[:,:,j]
        raw=f[:,j]
        years=np.array([year(t) for t in times[:,j,0]])
        method=methods[j]
        pool=None
        if 'history' in method and state is None:
            pool=history_coeff(hist[j],None,[])
        elif 'area' in method:
            from ocp.methods import pooled_rho
            pool=pooled_rho(train,obs[:,j],rain).mean()
        align=config.get('alignment','auto')
        if align=='auto':
            align=match(train,raw,c['fid'],rain) if method not in ('M0','M1','M7','M8','M10') else None
        if state is not None:
            pool=state['leads'][j]['pool']
            align=state['leads'][j]['alignment']
        p=predict(method.split('_')[0],train,obs[:,j],years,raw,year(a),rain,c['fid'],
                  f"{config['seed']}/{init}/{key}/{j}",alignment=align,pool=pool,clim=normal)
        params.append(dict(method=method,alignment=align,pool=None if pool is None else np.asarray(pool).tolist()))
        preds.append(p)
        normals.append(normal)
    require(not (set(history)-set(past(init,52))),'invalid history')
    updates=[]
    shifts=[]
    if config.get('causal',{}).get(key,False):
        from ocp.pipeline.backtest import correction
        from ocp.split import available
        from datetime import timedelta
        delay=config['delay_days']
        require(delay>=0,'invalid delay')
        if state is not None:
            shifts=state['shifts']
            updates=state['updates']
            require(all(x<init for x in updates),'future update')
        else:
            # Reconstruct only fixed predictions. Never update twice on a residual.
            errors=[[] for _ in preds]
            day=date(2022,3,7)
            while day<date.fromisoformat(init):
                prev=day.strftime('%Y%m%d')
                day+=timedelta(weeks=1)
                if not inputs(root,prev,var,scale):
                    continue
                prior,values,_,_=forecast(root,prev,var,scale,o,g,{**config,'causal':{}},target)
                updates.append(prev)
                for j,(a,b) in enumerate(prior['ft']):
                    if available(b,init,delay):
                        y=o.values(var,[a,b],target)
                        errors[j].append((a,b,y-values[j].values.mean(0)))
            for hst in errors:
                shift,count,last=correction(hst,init,delay,extended)
                shifts.append(dict(delta=np.asarray(shift).tolist(),count=count,last_end=int(last)))
        for p,shift in zip(preds,shifts,strict=True):
            require(not shift['last_end'] or available(shift['last_end'],init,delay),'invalid update date')
            p.values+=np.asarray(shift['delta'])
            if rain:
                p.values=np.maximum(p.values,0.)
    return c,preds,normals,dict(stamps=stamps,history=history,leads=params,years=n,
                                  shifts=shifts,updates=updates,delay_days=config.get('delay_days'))

def kma_tables(records,c,ps,clims,var,scale,init,o,g,config,ref):
    rain=var=='prcp'
    H=g.project(c['hc'],'kma62')
    Y=o.values(var,c['ht'],'kma62')
    n=min(len(c['year']),config.get('training_by_product',{}).get(var+'_'+scale,config['training']))
    for j,(p,clim) in enumerate(zip(ps,clims)):
        method=for_lead(config,var+'_'+scale,j).split('_')[0]
        common=dict(INIT_DATE=init,PRODUCT='1mon' if scale=='week' else '3mon',
                    VARIABLE=var,METHOD=method,LEAD=scale[0].upper()+f'{j+1:02d}',AREA='kma')
        years=np.array([year(v) for v in c['ht'][:n,j,0]])
        values=[]
        for k,t in enumerate(years):
            fitted=predict(method,H[:n,:,j],Y[:n,j],years,H[k,:,j],t,rain,c['hid'],f'{init}/{j}',clim=clim)
            values.append(fitted.values.ravel())
        hist=np.concatenate(values)
        baseline=hist.mean()
        for kind,arr in [('HCST',hist),('FCST',p.values[:,0])]:
            q=np.quantile(arr,[.1,1/3,.5,2/3,.9])
            records['hcst_reference_summary' if kind=='HCST' else 'glosea6_asos_deterministic'].append(
                dict(**common,DATASET=kind,N_SAMPLE=len(arr),MEAN=arr.mean(),STD=arr.std(ddof=1),
                     **dict(zip(['P10','P33','P50','P66','P90'],q))))
            for k,value in enumerate(arr):
                mid=int(c['hid'][k%len(c['hid'])] if kind=='HCST' else c['fid'][k])
                src=str(c['year'][k//len(c['hid'])])+init[4:] if kind=='HCST' else init
                records['glosea6_asos_corrected_members'].append(dict(**common,DATASET=kind,SOURCE_DATE=src,
                    MEMBER=f'{src}_m{mid}',MEMBER_NUMBER=mid,VALUE=value,ANOM=value-baseline,SOURCE_FILE='ocp'))
        s=summary(p.values[:,0],clim.ravel() if ref=='obs_clim' else hist,rain)
        records['glosea6_asos_probability'].append(dict(**common,N_MEMBER=len(p.values),PROB_BN=s['prob_bn'],
            PROB_NN=s['prob_nn'],PROB_AN=s['prob_an'],P33=s['clim_p33'],P66=s['clim_p66'],SOURCE_FILE='ocp'))

def run(init,archive,obs,config,out,state=None,target='land',tercile_ref='obs_clim',cache=None):
    from collections import defaultdict
    import pandas as pd
    require(len(init)==8 and date.fromisoformat(init).weekday()==0,'init must be a Monday YYYYMMDD')
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    cfg=read_config(config)
    if cache is None:
        o,g=setup(archive,obs,init)
        obs_digest=sha(obs)
    else:
        o,g,obs_digest=cache

    rule=Path(config).with_name('selection_rule.yaml')
    if not rule.is_file():
        rule=Path(__file__).resolve().parents[3]/'configs/selection_rule.yaml'
    from hashlib import sha256
    package=Path(__file__).parents[1]
    modules={str(f.relative_to(package)):sha(f) for f in sorted(package.rglob('*.py'))}
    code=sha256(json.dumps(modules,sort_keys=True).encode()).hexdigest()
    require(cfg.get('rule_sha',sha(rule))==sha(rule),'selection rules have changed')
    info=dict(init=init,config_sha=sha(config),rule_sha=sha(rule),obs_sha=obs_digest,
              code_sha=code,modules=modules,observations=str(obs),target=target,tercile_ref=tercile_ref,
              obs_start=date.fromordinal(o.first).isoformat(),obs_end=date.fromordinal(o.first+len(o.station['prcp'])-1).isoformat(),
              inputs={},products={})
    info['weights_sha']=sha256(g.W.tobytes()).hexdigest()
    info['mask_sha']=sha256(g.mask.tobytes()).hexdigest()
    saved=json.loads(Path(state).read_text()) if state else None
    if saved:
        for k in ('init','config_sha','obs_sha','target','weights_sha','mask_sha','rule_sha','code_sha'):
            require(saved[k]==info[k],'invalid state '+k)
    rows=[]
    kma=defaultdict(list)
    for var in ('t15m','prcp'):
        for scale in ('week','mon'):
            key=var+'_'+scale
            c,ps,normals,params=forecast(archive,init,var,scale,o,g,cfg,target,saved['products'][key] if saved else None)
            if len(c['fid']) not in ([28,56,70] if scale=='week' else [42,84]):
                warnings.warn(f"{key}: {len(c['fid'])} members")
            for s in set(params['stamps']+params['history']+params['updates']):
                for p in inputs(archive,s,var,scale):
                    info['inputs'][str(p)]=sha(p)
                    if saved:
                        require(saved['inputs'].get(str(p))==info['inputs'][str(p)],'state inputs changed')
            if saved:
                require(params['stamps']==saved['products'][key]['stamps'],'training window changed')
                for path,digest in saved['inputs'].items():
                    info['inputs'].setdefault(path,digest)
            from ocp.clim import normal_times
            params['fitting_periods']=c['ht'][:params['years']].tolist()
            params['normal_periods']=[normal_times(a,scale).tolist() for a,b in c['ft']]
            params['fallback_cells']=int(sum(np.count_nonzero(p.flag) for p in ps))
            info['products'][key]=params
            if target=='kma62':
                kma_tables(kma,c,ps,normals,var,scale,init,o,g,cfg,tercile_ref)
            else:
                meta=dict(method=','.join(r['method'] for r in params['leads']),training_years=params['years'],
                          actual_k=len(params['stamps'])-1,hcst_regime=len(c['year']),
                          alignment=json.dumps([a['alignment'] for a in params['leads']]),
                          config_sha256=info['config_sha'],selection_rule_sha256=info['rule_sha'])
                p,area=publish(out,init,var,scale,c,ps,normals,g,o,meta)
                params['output_sha']=sha(p)
                params['spread_warnings']=[dict(area=row['area'],lead=row['lead']) for row in area if row['spread_warning']]
                if params['spread_warnings']:
                    warnings.warn(f"{key} spread ratio > 1.2, see area_summary.csv")
                rows.extend(area)
    if target=='land':
        write_csv(out/'area_summary.csv',rows)
    else:
        for name,records in kma.items():
            suffix='.csv.gz' if name.endswith(('members','probability')) else '.csv'
            columns=['INIT_DATE','PRODUCT','VARIABLE','METHOD']
            if 'DATASET' in records[0]:
                columns.append('DATASET')
            if 'MEMBER' in records[0]:
                columns.extend(['SOURCE_DATE','MEMBER','MEMBER_NUMBER'])
            columns.extend(['LEAD','AREA'])
            columns.extend(k for k in records[0] if k not in columns)
            pd.DataFrame(records,columns=columns).to_csv(out/(name+suffix),index=False)
    (out/'run_error.json').unlink(missing_ok=True)
    (out/'run_manifest.json').write_text(json.dumps(info,indent=2,allow_nan=False))
    print(init,target,'verified',out)

def main():
    a=argparse.ArgumentParser()
    for k in ('init','archive','obs','config','out'):
        a.add_argument('--'+k,required=True)
    a.add_argument('--state')
    a.add_argument('--target',choices=['land','kma62'],default='land')
    a.add_argument('--tercile-ref',choices=['obs_clim','hcst_corrected'],default='obs_clim')
    args=a.parse_args()
    try:
        run(**vars(args))
    except Exception as exc:
        dest=Path(args.out)
        dest.mkdir(parents=True,exist_ok=True)
        (dest/'run_error.json').write_text(json.dumps(dict(init=args.init,error=str(exc))))
        raise
