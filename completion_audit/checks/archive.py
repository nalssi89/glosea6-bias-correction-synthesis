"""Verify paired native metadata, checksums, issuance continuity and forecast dates."""
from pathlib import Path
import hashlib
import json
import sys
import pandas as pd

out = Path(__file__).resolve().parents[1] / 'evidence'
archive = Path(sys.argv[1]).resolve() / 'final_synthesis/work/archive'
dates = set(pd.date_range('2022-03-07','2026-07-27',freq='W-MON').strftime('%Y%m%d'))
cases = Path('final_synthesis/results/cases')
groups = []
for var in ['t15m','prcp']:
    base = archive / var / 'NATIVE'
    assert {p.name for p in base.iterdir() if p.is_dir()} == dates
    for scale in ['week', 'mon']:
        prod = var + '_' + scale
        ref = pd.read_csv(cases / f'ref_{prod}.csv.gz').query('region=="all"').set_index(['init','lead'])
        counts = pd.read_csv(cases / f'gpt_op_{prod}.csv.gz').query('region=="all"').set_index(['init','lead'])
        for init in sorted(dates):
            n, mismatches, periods = 0, 0, 0
            years = []
            row = dict(product=prod, init=init)
            for kind in ['HCST','FCST']:
                folder = base / init / kind / scale
                files = sorted(folder.glob('*.json'))
                assert {f.stem for f in files} == {f.stem for f in folder.glob('*.nc')}
                members = set()
                for f in files:
                    doc = json.loads(f.read_text())
                    assert doc['element_code']==var and doc['dataset']==kind.lower()
                    assert not doc['missing_requested_leads']
                    assert len(doc['logical_periods']) == (8 if scale=='week' else 3)
                    members.add(doc['member_count'])
                    periods += len(doc['logical_periods'])
                    with f.with_suffix('.nc').open('rb') as h:
                        actual = hashlib.file_digest(h,'sha256').hexdigest()
                    mismatches += int(doc['output_sha256'] != actual)
                    n += 1
                    if kind=='FCST':
                        assert len(files) == 1 and doc['source_init'] == init
                        for p in doc['logical_periods']:
                            lead = ('W' if scale=='week' else 'M') + f"{p['original_lead']:02d}"
                            key = (int(init),lead)
                            assert int(p['valid_start'])==ref.at[key,'target_start']
                            assert int(p['valid_end'])==ref.at[key,'target_end']
                            assert doc['member_count'] == counts.at[key,'n_members']
                    else:
                        years.append(int(doc['source_init'][:4]))
                assert len(members)==1
                row[kind.lower()+'_member_count'] = members.pop()
            assert sorted(years) == list(range(1993, 2023 if init >= '20260511' else 2017))
            assert row['hcst_member_count'] == (3 if init < '20221017' else 7)
            groups.append(dict(**row, hcst_years=len(years), file_pairs=n, periods=periods, sha_mismatches=mismatches))
    print(var, 'complete', flush=True)
df = pd.DataFrame(groups)
df.to_csv(out/'input_archive.csv',index=False)
print(df[['file_pairs','periods','sha_mismatches']].sum())
assert len(df)==920 and df.file_pairs.sum()==23288 and df.periods.sum()==128084 and not df.sha_mismatches.sum()
