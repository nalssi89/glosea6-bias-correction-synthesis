"""Check all matched member IDs, not just area-mean scores. Requires replay step 01."""
from pathlib import Path
from itertools import combinations
import sys

import netCDF4 as nc
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / 'evidence'
SCRATCH = Path(sys.argv[1]).resolve()
S = SCRATCH / 'final_synthesis/work/members'
OP = Path('gpt/results/operational')
DATES = pd.date_range('2022-03-07', '2026-07-27', freq='W-MON').strftime('%Y%m%d')
with nc.Dataset('ERA5_ASOS/korea_era5_asos66_daily_1991_2026.nc') as era:
    mask = era['land_mask'][:].data.astype(bool)
    lat, lon = era['latitude'][:].data, era['longitude'][:].data


def get(group, init, prod):
    root = OP if group == 'gpt_op' else S/group
    file = root/init/f'ocp_{prod.replace("t15m","t2m")}_{init}.nc'
    with nc.Dataset(file) as d:
        assert np.array_equal(d['land_mask'][:], mask)
        assert np.array_equal(d['latitude'][:], lat) and np.array_equal(d['longitude'][:], lon)
        assert d['corrected_members'].dimensions == ('member','lead','latitude','longitude')
        array = d['corrected_members'][:].filled(np.nan)
        ids = np.asarray(d['member'][:])
        assert len(set(ids)) == len(ids)
        assert np.isnan(array[:, :, ~mask]).all()
        x = array[:, :, mask]
        assert np.isfinite(x).all() and (not prod.startswith('prcp') or x.min() >= 0)
        return np.sort(ids), x[np.argsort(ids)].astype(float)


rows = []
for prod in ('t15m_week','t15m_mon','prcp_week','prcp_mon'):
    for init in DATES:
        sets = {'common24': ['gpt_m1', 'claude_m1', 'gemini_m1']}
        if prod.endswith('week'):
            sets['weekly_adaptive'] = ['gpt_op', 'claude_30', 'gemini_op']
        for group, names in sets.items():
            data = [get(name, init, prod) for name in names]
            ids = data[0][0]
            assert all(np.array_equal(i, ids) for i, x in data)
            row = dict(product=prod, init=init, group=group, n_members=len(ids), n_values=data[0][1].size,
                       id_sets_equal=True)
            for a,b in combinations(range(3), 2):
                pair = names[a].split('_')[0] + '_vs_' + names[b].split('_')[0]
                row[pair] = abs(data[a][1] - data[b][1]).max()
            row['max_abs_diff'] = max(v for k,v in row.items() if '_vs_' in k)
            rows.append(row)
    print('Complete', prod, flush=True)
df = pd.DataFrame(rows)
assert len(df) == 1380
df.to_csv(OUT/'member_comparison.csv', index=False, float_format='%.10g')
print(df.groupby(['group','product']).agg({'n_values':'sum', 'max_abs_diff':'max'}))
