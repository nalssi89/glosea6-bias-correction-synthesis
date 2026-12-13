"""Check the five dates and one missing-weight scenario in a disposable copy."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path.cwd()
OUT = Path(__file__).resolve().parents[1] / 'evidence'
MEMBERS = Path(sys.argv[1]).resolve() / 'final_synthesis/work/members'
DATES = ['20220829','20240819','20260209','20260406','20260727']
PRODS = ['t15m_week', 't15m_mon', 'prcp_week', 'prcp_mon']
WEIGHTS = pd.read_csv('final_synthesis/results/mix_weights.csv')
CASES = pd.read_csv('final_synthesis/results/final_cases.csv.gz')
G6 = ROOT/'gpt/results/operational'
rows = []
with tempfile.TemporaryDirectory(prefix='ocp_checks_') as tmpname:
    tmp = Path(tmpname)
    fs = tmp/'final_synthesis'
    shutil.copytree('final_synthesis/src', fs/'src')
    (fs/'work').mkdir()
    (fs/'work/members').symlink_to(MEMBERS, target_is_directory=True)
    (tmp/'ERA5_ASOS').symlink_to(ROOT/'ERA5_ASOS', target_is_directory=True)
    (tmp/'gpt/results').mkdir(parents=True)
    (tmp/'gpt/results/operational').symlink_to(G6, target_is_directory=True)
    (fs/'results').mkdir()
    for init, condition in [(i,'complete') for i in DATES] + [(DATES[-1],'missing_prcp_week_W03')]:
        wt = WEIGHTS
        if condition != 'complete':
            wt = wt[~((wt['product']=='prcp_week') & (wt['init']==int(init)) & (wt['lead']=='W03'))]
            assert len(wt) == len(WEIGHTS)-1
            shutil.move(fs/'output'/init, tmp/'unmodified-output')
        wt.to_csv(fs/'results/mix_weights.csv', index=False)
        proc = subprocess.run([sys.executable,'-B', 'final_synthesis/src/05_final_product.py',init],
                              env={**os.environ, 'PYTHONDONTWRITEBYTECODE':'1'}, cwd=tmp,
                              capture_output=True, text=True, timeout=90)
        sub = fs/'output'/init
        rec = dict(init=init, scenario=condition, exit_code=proc.returncode,
                   netcdf_count=len(list(sub.glob('*.nc'))), summary=(sub/'area_summary.csv').is_file(),
                   missing_prob_values=0, max_probability_sum_error=0.0)
        if proc.returncode:
            print(proc.stderr[-400:])
        for prod in PRODS:
            f = sub/f'final_{prod}_{init}.nc'
            if not f.exists():
                continue
            with xr.open_dataset(f) as ds:
                use = ds.land_mask.values.astype(bool)
                x = ds.corrected_members.values
                assert np.isfinite(x[...,use]).all() and np.isnan(x[...,~use]).all()
                assert use.sum() == 403
                if prod.startswith('prcp'):
                    assert x[...,use].min() >= 0
                block = CASES[(CASES['product']==prod) & (CASES.init==int(init))].sort_values('lead')
                assert ds.sizes['member'] == block.n_members.iloc[0]
                assert np.array_equal(ds.valid_start.values.astype(int), block.target_start.to_numpy())
                ps = np.stack([ds['prob_'+c].values[:,use] for c in ('bn','nn','an')], axis=0)
                rec['missing_prob_values'] += int((~np.isfinite(ps)).sum())
                rec['max_probability_sum_error'] = max(rec['max_probability_sum_error'],
                                                        float(np.nanmax(abs(ps.sum(axis=0)-1))))
                rec[prod+'_members'] = x.shape[0]
                rec[prod+'_missing_leads'] = '|'.join(ds.lead.values[~np.isfinite(ps).all(axis=(0,2))])
        guard = subprocess.run([sys.executable, '-B', str(Path(__file__).with_name('check_issue.py')),
                                str(sub), '--weights', str(fs/'results/mix_weights.csv')],
                               capture_output=True, text=True, timeout=60)
        rec['separate_check_exit'] = guard.returncode
        rec['separate_check_message'] = (guard.stderr or guard.stdout).strip()
        print(rec, flush=True)
        rows.append(rec)
        pd.DataFrame(rows).to_csv(OUT/'example_probes.csv', index=False)
        if condition == 'complete':
            assert guard.returncode == 0
            assert proc.returncode == 0 and rec['netcdf_count']==4 and rec['summary']
            assert rec['missing_prob_values']==0 and rec['max_probability_sum_error'] <= 1e-6
        else:
            assert proc.returncode != 0 or guard.returncode != 0
