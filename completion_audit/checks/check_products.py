"""Verify the July 2026 example and calculate the area-first alternative in plan §8.3.

The example uses grid averages of probabilities. The alternative applies the final
mixture weight after classifying the area-mean members against area-mean normals.
Neither the source files nor the operational settings are updated.
"""
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
import xarray as xr
import yaml

OUT = Path(__file__).resolve().parents[1] / 'evidence'
FS = Path('final_synthesis')
INIT = '20260727'
EX = FS / 'output' / INIT
OBS = Path('ERA5_ASOS/korea_era5_asos66_daily_1991_2026.nc')
CONFIG = yaml.safe_load((FS / 'config/final_method.yaml').read_text())
SUMMARY = pd.read_csv(EX / 'area_summary.csv').set_index(['product', 'lead'])
CASES = pd.read_csv(FS / 'results/final_cases.csv.gz').query('init==20260727').set_index(['product', 'lead'])
CATS = ['bn', 'nn', 'an']
FIELDS = ['ens_mean', 'anomaly', 'prob_bn', 'prob_nn', 'prob_an',
          'prob_bn_members', 'prob_an_members', 'clim_mean', 'clim_p33', 'clim_p66']
CONTRACT = ['original_lead', 'outlook_lead', 'quantiles', 'fallback_flag', 'quality_flag',
            'land_mask_south', 'land_mask_north']
assert SUMMARY.index.is_unique and len(SUMMARY) == len(CASES) == 22
assert len(list(EX.glob('*.nc'))) == 4


def probabilities(members, lower, upper):
    low = np.mean(members < lower, axis=0)
    high = np.mean(members > upper, axis=0)
    return np.stack([low, 1 - low - high, high])


def normal(data, start, weekly):
    sample = []
    for yr in range(1991, 2021):
        # The 20260727 example has no leap-day start.
        a = start.replace(year=yr)
        b = a + (pd.Timedelta(days=6) if weekly else pd.offsets.MonthEnd(0))
        block = data[(a - epoch).days:(b - epoch).days + 1]
        assert len(block) == (b - a).days + 1
        sample.append(block.mean(0) if temp else block.sum(0))
    return np.array(sample)


def avg(x, which):
    return np.average(x[..., which], axis=-1, weights=weights[which])


def mode(x):
    labels = np.flatnonzero(np.isclose(x, max(x), atol=1e-7, rtol=0))
    return CATS[labels[0]] if len(labels) == 1 else 'tie'


with xr.open_dataset(OBS) as era:
    lat, lon = era.latitude.values, era.longitude.values
    land = era.land_mask.values.astype(bool)
    south = era.land_mask_south.values[land].astype(bool)
    north = era.land_mask_north.values[land].astype(bool)
    assert land.shape == (57, 49) and land.sum() == 403
    assert (south.sum(), north.sum()) == (178, 225) and np.all(south != north)
    regions = {'all': np.ones(403, bool), 'south': south, 'north': north}
    weights = np.cos(np.deg2rad(lat[np.where(land)[0]].astype(float)))
    epoch = pd.Timestamp(era.time.values[0])
    daily = {k: era[k].values[:, land].astype(float) for k in ('t2m', 'tp')}

checks, areas, files = [], [], []
for product in CONFIG['products']:
    var, scale = product.split('_')
    temp, weekly = var == 't15m', scale == 'week'
    nlead, nmem = (8, 70) if weekly else (3, 84)
    data = daily['t2m' if temp else 'tp']
    raw_dir = Path(f'claude/data/interim/archive_sample/{INIT}/{var}/NATIVE/{INIT}/FCST/{scale}')
    with nc.Dataset(next(raw_dir.glob('*.nc'))) as raw:
        ids = sorted(int(y.tobytes().split()[-1]) for y in raw['ensemble0_info'][:])
    assert len(ids) == len(set(ids)) == nmem
    assert set(SUMMARY.loc[product].index) == set(CASES.loc[product].index)
    with xr.open_dataset(EX / f'final_{product}_{INIT}.nc') as ds:
        assert ds.attrs['init'] == INIT and ds.attrs['variable'] == var and ds.attrs['scale'] == scale
        assert ds.sizes == dict(member=nmem, lead=nlead, latitude=57, longitude=49)
        for key, expected in [('latitude', lat), ('longitude', lon), ('land_mask', land)]:
            np.testing.assert_array_equal(ds[key].values, expected)
        assert ds.attrs['max_abs_diff_between_implementations'] < 1e-4
        x = ds.corrected_members.values
        assert np.isnan(x[..., ~land]).all() and np.isfinite(x[..., land]).all()
        if not temp:
            assert x[..., land].min() >= 0
        vals = {}
        for key in FIELDS:
            arr = ds[key].values
            assert np.isnan(arr[:, ~land]).all() and np.isfinite(arr[:, land]).all()
            vals[key] = arr[:, land].astype(float)
        files.append(dict(product=product, leads=nlead, members=nmem, valid_member_values=x[..., land].size,
                          raw_id_min=min(ids), raw_id_max=max(ids), output_id_min=ds.member.values.min(),
                          output_id_max=ds.member.values.max(), shared_ids=len(set(ids) & set(ds.member.values)),
                          absent_contract_fields='|'.join(v for v in CONTRACT if v not in ds.variables),
                          stored_intermodel_diff=ds.attrs['max_abs_diff_between_implementations'],
                          run_manifest=(EX / 'run_manifest.json').is_file()))
        for j, lead in enumerate(ds.lead.values):
            assert lead == ('W' if weekly else 'M') + f'{j+1:02d}'
            start = pd.Timestamp(INIT) + (pd.Timedelta(weeks=j) if weekly else pd.offsets.MonthBegin(j + 1))
            end = start + (pd.Timedelta(days=6) if weekly else pd.offsets.MonthEnd(0))
            entry, case = SUMMARY.loc[product, lead], CASES.loc[product, lead]
            assert str(ds.valid_start.values[j]) == start.strftime('%Y%m%d') == str(int(entry.valid_start))
            assert str(ds.valid_end.values[j]) == end.strftime('%Y%m%d') == str(int(entry.valid_end))
            assert entry.n_members == case.n_members == nmem
            mix = product == 'prcp_week'
            w = CONFIG['clim_mix']['weights_at_20260727'][lead] if mix else 0
            assert ds.mix_weight.values[j] == entry.mix_weight == w == (case.w if mix else 0)
            clim = normal(data, start, weekly)
            lo, hi = np.quantile(clim, [1/3, 2/3], axis=0, method='linear')
            members = x[:, j][:, land].astype(float)
            mean, cm = members.mean(0), clim.mean(0)
            p = probabilities(members, lo, hi)
            prob = (1-w) * p + w * probabilities(clim, lo, hi)
            stored = np.stack([vals['prob_' + k][j] for k in CATS])
            assert np.min(stored) >= -1e-7 and np.max(stored) <= 1 + 1e-7
            assert np.max(np.abs(stored.sum(0) - 1)) <= 1e-6
            expected = dict(ens_mean=mean, anomaly=mean-cm, clim_mean=cm, clim_p33=lo, clim_p66=hi,
                            prob_bn_members=p[0], prob_an_members=p[2],
                            **{'prob_'+k: v for k, v in zip(CATS, prob)})
            errs = {k: np.max(np.abs(v-vals[k][j])) for k, v in expected.items()}
            for k, v in expected.items():
                tolerance = 1e-6 if k.startswith('prob') else 0.0002
                np.testing.assert_allclose(v, vals[k][j], rtol=0, atol=tolerance, err_msg=f'{product} {lead} {k}')
            diffs = [abs(avg(vals[k][j], regions['all']) - entry[k])
                     for k in ['ens_mean', 'clim_mean', 'anomaly', 'prob_bn', 'prob_nn', 'prob_an']]
            assert max(diffs) <= .00051
            checks.append(dict(product=product, lead=lead, start=entry.valid_start, end=entry.valid_end,
                               members=nmem, land_cells=403, w=w, max_area_error=max(diffs),
                               max_probability_sum_error=np.max(np.abs(stored.sum(0)-1)),
                               **{'maxerr_' + k: val for k, val in errs.items()}))
            observed = data[(start - epoch).days:(end - epoch).days + 1]
            truth = observed.mean(0) if temp else observed.sum(0)
            assert np.isfinite(truth).all()
            for region, mask in regions.items():
                xx, cc = avg(members, mask), avg(clim, mask)
                low, high = np.quantile(cc, [1/3, 2/3], method='linear')
                area_member = probabilities(xx, low, high)
                area = (1-w) * area_member + w * probabilities(cc, low, high)
                grid = avg(stored, mask)
                observed_area = avg(truth, mask)
                observed_class = 'bn' if observed_area < low else 'an' if observed_area > high else 'nn'
                spread = xx.std(ddof=1) / cc.std(ddof=1)
                if region == 'all':
                    assert np.isclose(observed_area, case.obs, rtol=5.1e-6, atol=1e-8)
                areas.append(dict(product=product, lead=lead, region=region, cells=int(mask.sum()),
                                  start=start.strftime('%Y%m%d'), end=end.strftime('%Y%m%d'), n=nmem, w=w,
                                  unit='degC' if temp else 'mm', mean=xx.mean(), clim=cc.mean(),
                                  difference=xx.mean()-cc.mean(), ratio_pct=100*xx.mean()/cc.mean()
                                  if not temp and cc.mean() >= .1 else None,
                                  p33_area=low, p66_area=high, era5=observed_area, observed_class=observed_class,
                                  mean_error=xx.mean()-observed_area, spread_ratio=spread, spread_warning=spread>1.2,
                                  **{'grid_avg_'+k: v for k, v in zip(CATS, grid)},
                                  **{'area_member_'+k: v for k, v in zip(CATS, area_member)},
                                  **{'area_final_'+k: v for k, v in zip(CATS, area)},
                                  grid_mode=mode(grid), area_mode=mode(area),
                                  max_diff_pct_points=100*np.max(abs(area-grid))))
for filename, records in [('product_checks', checks), ('product_contract', files), ('area_comparison', areas)]:
    pd.DataFrame(records).to_csv(OUT / (filename + '.csv'), index=False, float_format='%.10g')
print('Checked leads', len(checks), 'member values', sum(r['valid_member_values'] for r in files))
print('Largest absolute probability-sum error', max(r['max_probability_sum_error'] for r in checks))
for r in areas:
    if r['region'] == 'all' and r['grid_mode'] != r['area_mode']:
        print(r['product'], r['lead'], r['grid_mode'], r['area_mode'], r['max_diff_pct_points'])
