"""Validate keys, counts, bounds, provenance and published values for this snapshot."""
from pathlib import Path
import hashlib
import json
import re
import sys

import numpy as np
import pandas as pd
import xarray as xr
import yaml

OUT = Path(__file__).resolve().parents[1] / 'evidence'
FS = Path('final_synthesis')
R = FS / 'results'
O = FS / 'output/20260727'
config = yaml.safe_load((FS / 'config/evaluation_rule.yaml').read_text())
models = [p.stem for p in sorted((FS / 'config/models').glob('*.yaml'))]
assert set(models) == {'claude_op', 'claude_m1', 'claude_k1_30', 'claude_30',
                       'gpt_op', 'gpt_m1', 'gemini_op', 'gemini_m1'}
products = ['t15m_week', 't15m_mon', 'prcp_week', 'prcp_mon']
dates = pd.date_range('2022-03-07', '2026-07-27', freq='W-MON')
inits = dates.strftime('%Y%m%d').astype(int).to_numpy()
assert len(dates) == config['data']['inits'] == 230
obs = Path(config['data']['obs'])
with xr.open_dataset(obs) as era:
    land = era.land_mask.values.astype(bool)
    weights = np.cos(np.deg2rad(era.latitude.values[np.where(land)[0]]))
    south = era.land_mask_south.values[land].astype(bool)
    assert land.sum() == 403
assert len(list((R / 'cases').glob('*.csv.gz'))) == 36
assert len(list((FS / 'work/cells').glob('*.npz'))) == 36


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def leads_for(product):
    return [f'W{i:02}' for i in range(1, 9)] if product.endswith('week') else ['M01', 'M02', 'M03']


def output(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f'{name}.csv', index=False)


def check_cases():
    rows = []
    for prod in products:
        leads = leads_for(prod)
        keys = pd.MultiIndex.from_product([inits, leads, ['all', 'north', 'south']])
        reference = None
        for group in ['ref', *models]:
            stem = group + '_' + prod
            f = pd.read_csv(R / f'cases/{stem}.csv.gz').set_index(['init', 'lead', 'region']).sort_index()
            assert f.index.is_unique and f.index.equals(keys), stem
            assert np.isfinite(f.to_numpy()).all()
            if group == 'ref':
                reference = f.target_start
            else:
                assert np.array_equal(f.target_start, reference) and (f.n_members > 1).all()
                assert f.n_members.groupby(level=[0,1]).nunique().max() == 1
            shape = (len(dates), len(leads), 403)
            with np.load(FS / f'work/cells/{stem}.npz') as archive:
                assert np.array_equal(archive['init'], inits)
                vars_ = {k:archive[k] for k in archive.files if k not in ('init', 'w', 'south')}
                if group == 'ref':
                    assert np.allclose(archive['w'], weights) and np.array_equal(archive['south'], south)
                    assert np.isin(vars_['cat'], [0,1,2]).all()
                    prefixes = ['pc0', 'pc1']
                else:
                    prefixes = ['p']
                for key, x in vars_.items():
                    assert x.shape == shape and np.isfinite(x).all()
                    if key != 'cat':
                        assert x.min() >= 0 and x.max() <= 1
                for prefix in prefixes:
                    assert (vars_[prefix+'_bn'] + vars_[prefix+'_an']).max() <= 1 + 1e-6
            rows.append(dict(group=group, product=prod, n_inits=len(inits), leads=len(leads),
                             regions=3, rows=len(f), duplicate_keys=f.index.duplicated().sum(),
                             missing=f.isna().sum().sum(), cell_arrays=len(vars_), cells=403,
                             target_start_min=f.target_start.min(), target_start_max=f.target_start.max()))
    assert sum(x['rows'] for x in rows) == 136620
    output('case_inventory', rows)


def check_ops():
    df = pd.read_csv('gpt/reports/QC.csv').set_index(['init','product']).sort_index()
    assert df.index.equals(pd.MultiIndex.from_product([inits, sorted(products)]))
    results = []
    for (init, prod), row in df.iterrows():
        name = prod.replace('t15m', 't2m')
        f = Path(f'gpt/results/operational/{init}/ocp_{name}_{init}.nc')
        results.append(dict(init=init, product=prod, path=str(f), sha256=digest(f),
                            expected_sha256=row.sha256, members=row.members, spread_warnings=row.warnings,
                            fallback=row.fallback))
    output('gpt_hashes', results)
    print('GPT operational files', len(results), 'checksum mismatches',
          sum(row['sha256'] != row['expected_sha256'] for row in results))
    assert all(row['sha256'] == row['expected_sha256'] for row in results)


def check_report():
    content = (FS/'README.md').read_text()
    linked = re.findall(r'\]\(([^)]+)\)', content)
    assert all((FS / dest).exists() for dest in linked)
    tbl = pd.read_csv(R/'lead_skill.csv').set_index(['product','forecast','leads'])
    section = content.split('## 5. ')[1].split('## 6. ')[0]
    panels = section.split('### ')[1:]
    assert len(panels) == 4
    rows = []
    for product, panel in zip(products, panels):
        chosen = 'M1+기후값 혼합' if product == 'prcp_week' else 'M1'
        for line in panel.splitlines():
            line = line.replace('**', '')
            if not re.match(r'^\| [WM]\d', line):
                continue
            pieces = [v.strip() for v in line.split('|')[1:-1]]
            lead = pieces[0]
            record = tbl.loc[product, chosen, lead]
            def ci(name, row=record):
                return f"{row[name]:+.3f} [{row[name+'_lo']:+.3f}, {row[name+'_hi']:+.3f}]"
            if product.startswith('t15m'):
                expected = [f'{record.crps:.3f}', ci('crpss_r0'), ci('crpss_r1'), ci('rpss_r0')]
            else:
                expected = [f'{record.crps:.2f}', ci('crpss_r0'), ci('rpss_r0'),
                            ci('crpss_r0', tbl.loc[product,'M1',lead])]
            assert pieces[1:] == expected, (product, lead, pieces, expected)
            rows.append(dict(product=product, lead=lead, display_matches=True, forecast=chosen,
                             reference='R1' if product.startswith('t15m') else 'R0',
                             crpss=expected[2] if product.startswith('t15m') else expected[1],
                             rpss=ci('rpss_r0'), crps=expected[0]))
    assert len(rows) == 26
    output('published_leads', rows)
    candidates = pd.read_csv(R/'candidates.csv')
    assert not candidates.duplicated(['model','method','product','leads']).any()
    print('Links', len(linked), 'lead rows', len(rows), 'candidates', len(candidates),
          'unique labels', candidates.method.nunique(), 'upper CI <0', (candidates.hi < 0).sum())


def check_dashboard():
    html = (FS/'dashboard/index.html').read_text()
    assert '/*DATA*/null' not in html and '<!--ZTD:' not in html
    data = json.JSONDecoder().raw_decode(html.split('const D=')[1])[0]
    rows = []
    for key, filename, decimals in [
        ('skill','lead_skill',6), ('decisions','decisions',4), ('diag','diagnostics',4),
        ('regimes','regimes',4), ('sens','sensitivity',4), ('cand','candidates',3),
        ('summary','area_summary',3),
    ]:
        source = (O if key=='summary' else R) / f'{filename}.csv'
        table = pd.read_csv(source)
        assert len(data[key]) == len(table)
        for published, actual in zip(data[key], table.to_dict('records')):
            for col, a in published.items():
                b = actual[col]
                if pd.isna(b):
                    assert a is None
                elif isinstance(b, str):
                    assert a == b
                else:
                    assert abs(a - b) <= .500001 * 10 ** (-decimals), (key, col, a, b)
        rows.append(dict(dataset=key, source=str(source), records=len(table), fields=len(data[key][0]),
                         precision=decimals, mismatch=0))
    for prod in products:
        nc = O / f'final_{prod}_20260727.nc'
        with xr.open_dataset(nc) as ds:
            forecasts = data['fc'][prod]
            assert np.allclose(data['grid']['lat'], ds.latitude.values[np.where(land)[0]])
            assert np.allclose(data['grid']['lon'], ds.longitude.values[np.where(land)[1]])
            assert forecasts['valid'] == [f'{a}–{b}' for a,b in zip(ds.valid_start.values, ds.valid_end.values)]
            np.testing.assert_allclose(forecasts['w'], ds.mix_weight.values, rtol=0, atol=1e-10)
            for cat in ('bn','nn','an'):
                np.testing.assert_allclose(forecasts[cat], ds['prob_'+cat].values[:,land], atol=.005001, rtol=0)
            rain = prod.startswith('prcp')
            orig = ds.anomaly.values[:,land]
            if rain:
                orig = 100*orig/ds.clim_mean.values[:,land]
            np.testing.assert_allclose(forecasts['anom'], orig, atol=.50001 if rain else .00501, rtol=0)
            rows.append(dict(dataset='fc_'+prod, source=str(nc), records=orig.size, fields=4,
                             precision='0,2' if rain else '2', mismatch=0))
    output('dashboard_bindings', rows)


def manifest():
    paths = [p for p in FS.rglob('*') if p.is_file() and not p.name.startswith('.') and '__pycache__' not in p.parts]
    for pattern in ('docs/implementation_plan.md','docs/final_recommendation.md','Glosea6/*tar.gz',
                    'ERA5_ASOS/*.nc','Pre_Task/*tar.gz','*/configs/operational.yaml','*/pyproject.toml',
                    '*/src/ocp/**/*.py','gpt/reports/QC.csv','gpt/results/scores/method_comparison.parquet',
                    'claude/results/scores/expB_s1b_*.csv.gz','gemini/results/scores/exp_b_by_method/*_M*.parquet',
                    'gemini/data/geo/ne_10m*eastasia.geojson'):
        paths.extend(Path().glob(pattern))
    paths = sorted(set(paths))
    output('manifest', [dict(path=str(f), size_bytes=f.stat().st_size, sha256=digest(f)) for f in paths])
    print('Manifest', len(paths), 'files including', sum(f.is_relative_to(FS) for f in paths), 'in final_synthesis')


if __name__ == '__main__':
    if sys.flags.optimize:
        raise RuntimeError('Run without -O so the assertions run.')
    check_cases()
    print('Case keys, missing values, grid shapes and probability bounds OK')
    check_report()
    check_dashboard()
    check_ops()
    manifest()
