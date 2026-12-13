"""Compare reviewed results with the clean-room replay. Ignore only container encodings."""
from pathlib import Path
import gzip
import hashlib
import sys

import numpy as np
import pandas as pd
import xarray as xr

OUT = Path(__file__).resolve().parents[1] / 'evidence'
FS = Path('final_synthesis')
NEW = Path(sys.argv[1]).resolve() / 'final_synthesis'
assert NEW != FS.resolve()


def content(p):
    return gzip.decompress(p.read_bytes()) if p.suffix == '.gz' else p.read_bytes()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def equivalent(a,b):
    if a.suffix == '.nc':
        with xr.open_dataset(a) as left, xr.open_dataset(b) as right:
            xr.testing.assert_identical(left, right)
        return 'xarray identical'
    if a.suffix == '.npz':
        with np.load(a) as x, np.load(b) as y:
            assert set(x.files) == set(y.files)
            for key in x.files:
                np.testing.assert_array_equal(x[key], y[key])
        return 'arrays equal'
    if content(a) == content(b):
        return 'uncompressed bytes' if a.suffix == '.gz' else 'identical bytes'
    return 'different'


records = []
for path in sorted(FS.rglob('*')):
    rel = path.relative_to(FS)
    if not path.is_file() or path.name.startswith('.') or rel.parts[0] in ('src','config') or path.name == 'template.html':
        continue
    rerun = NEW / rel
    comparison = 'missing'
    if rerun.exists():
        try:
            comparison = equivalent(path, rerun)
        except (AssertionError, ValueError) as exc:
            print(rel, str(exc)[:350])
            comparison = 'different'
    records.append(dict(path=str(rel), comparison=comparison, original_sha256=digest(content(path)),
                        replay_sha256=digest(content(rerun)) if rerun.exists() else ''))
df = pd.DataFrame(records)
df.to_csv(OUT / 'replay_comparison.csv', index=False)
print(df.groupby('comparison').size())
failed = df[df.comparison.isin(['different', 'missing'])]
if not failed.empty:
    print(failed[['path', 'comparison']].to_string(index=False))
if not failed.empty or len(df) != 104:
    raise SystemExit(f'Expected 104 matching artifacts, found {len(df) - len(failed)}.')
