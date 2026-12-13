"""Reproduce the Gemini CLI comparison on a full input archive. All heavy products are temporary."""
from pathlib import Path
import json
import os
import subprocess
import tempfile

import numpy as np
import xarray as xr

D = Path(__file__).resolve().parents[1] / "evidence"
src = Path('final_synthesis/config/models/gemini_op.yaml')
assert src.read_text().count('use_cumulative: true') == 1
archive = next(Path('Glosea6').glob('*t15m*.tar.gz'))
obs = next(Path('ERA5_ASOS').glob('*1991*.nc'))
with tempfile.TemporaryDirectory(prefix='ocp_metrics_toggle_') as temp:
    path = Path(temp)
    ar = path/'archive'
    ar.mkdir()
    subprocess.run(['tar','-xzf',str(archive),'-C',str(ar)], check=True)
    inits = sorted(x.name for x in (ar/'prcp'/'NATIVE').iterdir() if x.name.isdigit())
    assert len(inits)==230
    off = path/'off.yaml'
    off.write_text(src.read_text().replace('use_cumulative: true','use_cumulative: false'))
    records=[]
    for init in ['20240819','20260727']:
        arrays=[]
        ex={'init':init, 'archive_inits':len(inits),'prior_inits':sum(x<init for x in inits)}
        for mode,cfg in (('on',src), ('off',off)):
            out=path/f'{init}_{mode}'
            subprocess.run(['gemini/.venv/bin/ocp-correct','--init',init,'--archive',str(ar),'--obs',str(obs.resolve()),'--config',str(cfg.resolve()),'--out',str(out)],check=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            manifest=json.loads((out/'run_manifest.json').read_text())
            result=manifest['outputs']['prcp_week']
            ex[mode]={k:result[k] for k in ('hcst_regime','actual_k','n_prior_history_inits','fit_allowed_date_range')}
            ex[mode]['config_sha256']=manifest['config_sha256']
            with xr.open_dataset(out/f'ocp_prcp_week_{init}.nc') as dat:
                arrays.append(dat.corrected_members.values)
        ex['finite_count']=int(np.isfinite(arrays[0]).sum())
        ex['max_abs_diff']=float(np.nanmax(np.abs(arrays[0]-arrays[1])))
        ex['equal']=np.array_equal(*arrays,equal_nan=True)
        records.append(ex)
    print(json.dumps(records,indent=2))
    (D/'cumulative.json').write_text(json.dumps(records,indent=2)+'\n')
