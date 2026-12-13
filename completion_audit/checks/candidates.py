"""Rebuild stored candidate comparisons, including different score paths for Claude.

The member/continuous label describes the stored scoring path, not whether a
method should have been fitted as a distribution in a different implementation.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from bootstrap import named_leads, stats, wts

OUT = Path(__file__).resolve().parents[1] / 'evidence'
R = Path('final_synthesis/results')
candidates = pd.read_csv(R/'candidates.csv')
gpt = pd.read_parquet('gpt/results/scores/method_comparison.parquet')
all_rows, exclusions = [], []
for prod in ['t15m_week','t15m_mon','prcp_week','prcp_mon']:
    var, scale = prod.split('_')
    raw = pd.read_csv(R/f'cases/claude_m1_{prod}.csv.gz').query('region=="all"')
    dates = raw.pivot(index='init', columns='lead', values='target_start').sort_index()
    leads = list(dates.columns)
    matrices = {k:wts(dates[k].values)[0] for k in leads}

    def align(frame, value_col):
        frame = frame.assign(init=frame.init.astype(int),lead=frame.lead.astype(str))
        return frame.pivot(index='init',columns='lead',values=value_col).reindex_like(dates)

    def aggregate(df):
        return {lead: matrices[lead] @ df[lead].to_numpy() for lead in leads}

    def block(means, key):
        return np.mean([means[k] for k in named_leads(key)], axis=0)

    reference = aggregate(align(raw,'crps'))
    for model in ['Claude','Gemini','GPT']:
        if model=='Claude':
            src = pd.read_csv(f'claude/results/scores/expB_s1b_{prod}.csv.gz').query('region=="all"')
            store = {method:align(g,'crps_nb') for method,g in src.groupby('method')}
        elif model=='GPT':
            src = gpt[(gpt['var']==var) & (gpt.scale==scale)].copy()
            src['lead'] = [('W' if scale=='week' else 'M') + f'{int(k):02}' for k in src.lead]
            store = {str(method):align(g,'crps') for method,g in src.groupby('method',observed=True)}
        else:
            folder = Path('gemini/results/scores/exp_b_by_method')
            store = {f.stem.removeprefix(prod+'_'):align(pd.read_parquet(f),'crps_all')
                     for f in folder.glob(prod+'_M*.parquet')}
        source_m1 = aggregate(store['M1'])
        group = candidates[(candidates.model==model) & (candidates['product']==prod)]
        for method, table in store.items():
            if method in ['M0','M1']:
                continue
            if not np.isfinite(table.values).all():
                exclusions.append([model, prod, method, int((~np.isfinite(table.values)).sum())])
                continue
            comp = group[group.method==method]
            assert len(comp)==2, (prod, model, method)
            est = aggregate(table)
            family = method.split('_')[0].rstrip('w')
            dist = family in ['M7','M8','M10'] or (model=='Claude' and family=='M6')
            base = source_m1 if model=='Claude' or not dist else reference
            for x in comp.itertuples():
                a = block(est,x.leads)
                b = block(base,x.leads)
                s = stats(100*(a-b)/b)
                diff = max(abs(s[k]-v) for k,v in zip(['est','lo','hi','p'],[x.rel_pct,x.lo,x.hi,x.p]))
                assert diff <= 5.01e-6, (prod,model,method,x.leads,diff)
                all_rows.append(dict(model=model, product=prod, method=method, leads=x.leads,
                                     published_type=x.type,
                                     scoring_type='분포형' if dist else '멤버형',
                                     source_column='crps_nb' if model=='Claude' else 'crps' if model=='GPT' else 'crps_all',
                                     reference_column='crps_nb' if model=='Claude' else 'M1 fair' if dist else 'M1 empirical',
                                     **s, maximum_error=diff))
df = pd.DataFrame(all_rows)
assert len(df)==len(candidates)==262
df.to_csv(OUT/'candidate_checks.csv', index=False, float_format='%.10g')
print('Comparisons',len(df),'largest error',df.maximum_error.max(),'upper bound below zero',(df.hi<0).sum())
print('Label mismatch vs scoring path', (df.published_type!=df.scoring_type).sum())
print('Excluded incomplete combinations', exclusions)
