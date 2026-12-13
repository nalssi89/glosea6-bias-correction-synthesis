"""Read-only guard for final_synthesis examples. Exit nonzero on incomplete probabilities."""
from pathlib import Path
import argparse
from datetime import date

import numpy as np
import pandas as pd
import xarray as xr


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(folder, weights_path):
    folder = Path(folder)
    stamp = folder.name
    require(len(stamp) == 8 and stamp.isdigit() and date.fromisoformat(stamp).weekday() == 0,
            '초기일 디렉터리는 월요일 YYYYMMDD여야 합니다.')
    origin = pd.Timestamp(stamp)
    summary = pd.read_csv(folder/'area_summary.csv').set_index(['product','lead'])
    require(len(summary)==22 and summary.index.is_unique, '영역 요약의 리드 키 22개를 확인하세요.')
    tab = pd.read_csv(weights_path)
    wt = tab[(tab['product']=='prcp_week') & (tab.init==int(stamp))].set_index('lead').w
    errors = []
    if len(wt)!=8 or not wt.index.is_unique or set(wt.index)!={f'W{i:02}' for i in range(1,9)}:
        errors.append('주별 강수 혼합 가중치가 W01–W08에 각 한 행씩 필요합니다.')
    elif not wt.between(0,1).all():
        errors.append('유효하지 않은 혼합 가중치가 있습니다.')
    for product in ['t15m_week','t15m_mon','prcp_week','prcp_mon']:
        wk = product.endswith('week')
        keys = [f'W{i:02}' for i in range(1,9)] if wk else ['M01','M02','M03']
        with xr.open_dataset(folder/f'final_{product}_{stamp}.nc') as ds:
            require(str(ds.attrs['init'])==stamp and ds.lead.values.tolist()==keys, f'{product} 날짜·리드 오류')
            mask = ds.land_mask.values == 1
            require(mask.sum()==403, f'{product} 육상 격자 수 오류')
            fields = [ds[f'prob_{name}'].values[:,mask].astype(float) for name in ['bn','nn','an']]
            for j, lead in enumerate(keys):
                key = f'{product}/{lead}'
                row = summary.loc[product, lead]
                start = origin + (pd.Timedelta(weeks=j) if wk else pd.offsets.MonthBegin(j+1))
                end = start + (pd.Timedelta(days=6) if wk else pd.offsets.MonthEnd(0))
                for name, value in [('valid_start',start),('valid_end',end)]:
                    if not (str(ds[name].values[j]) == value.strftime('%Y%m%d') == str(int(row[name]))):
                        errors.append(f'{key} {name} 불일치')
                prob = np.stack([x[j] for x in fields])
                bad = int((~np.isfinite(prob)).sum())
                if bad:
                    errors.append(f'{key} 육상 확률 결측 {bad}개')
                elif prob.min() < -1e-7 or prob.max() > 1+1e-7 or np.max(abs(prob.sum(0)-1)) > 1e-6:
                    errors.append(f'{key} 확률 범위 또는 합계 오류')
                expected = wt.get(lead,np.nan) if product=='prcp_week' and wt.index.is_unique else 0
                if not (ds.mix_weight.values[j] == row.mix_weight == expected):
                    errors.append(f'{key} 가중치 불일치')
                if not np.isfinite([row.prob_bn,row.prob_nn,row.prob_an]).all():
                    errors.append(f'{key} 영역 요약 확률 결측')
    require(not errors, ' / '.join(errors))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--weights', type=Path, default=Path('final_synthesis/results/mix_weights.csv'))
    args = p.parse_args()
    try:
        validate(args.folder, args.weights)
    except (ValueError, KeyError, OSError) as exc:
        p.exit(1, f'검사 실패 — {exc}\n')
    print(f'{args.folder.name} 예시 4종, 22개 리드의 날짜, 가중치, 육상 확률 검사 통과')
