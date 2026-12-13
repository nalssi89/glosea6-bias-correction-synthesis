"""Render the two confidence-interval estimates from independent.py."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

out = Path(__file__).resolve().parents[1]
df = pd.read_csv(out / 'evidence/skills.csv')
plt.rcParams.update({'font.family':['Apple SD Gothic Neo', 'NanumGothic', 'sans-serif'],
                     'axes.unicode_minus':False, 'font.size':12})
ink, sub, blue, ochre = '#172D43', '#41566C', '#14618E', '#AA481D'
fig = plt.figure(figsize=(11.4, 5.45), facecolor='white')
ax = fig.add_axes([.205, .168, .51, .61])
fig.text(.025, .924, '기온 W03과 M01은 두 계산법 모두에서 추세 기후값보다 우수했습니다',
         fontsize=18, weight='bold', color=ink)
fig.text(.025, .857, '여러 리드를 묶으면 재표집 횟수를 보존할 때 90% 구간이 0을 포함합니다.',
         fontsize=13, color=sub)
fig.text(.747, .798, 'CRPSS와 90% 구간', fontsize=11, color=sub)
ax.axvline(0, lw=1.25, color='#41566C', zorder=1)
ax.set(xlim=(-.041,.23), ylim=(-.51,3.58))
ax.set_xticks([0,.05,.10,.15,.2])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: '0' if x==0 else f'+{x:.2f}'))
ax.grid(axis='x', color='#e4e8ed', linewidth=1, zorder=0)
for y in [.5,1.5,2.5]:
    ax.axhline(y, color='#e8edf1', lw=.9)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_yticks([])
ax.tick_params(axis='x', colors=sub, length=0, labelsize=11, pad=8)
rows = [('t15m_week','W03','주별  W03'), ('t15m_week','W03-W06','주별  W03–W06'),
        ('t15m_mon','M01','월별  M01'), ('t15m_mon','M01-M03','월별  M01–M03')]
for j, (p, l, label) in enumerate(rows):
    r = df[(df['product']==p) & (df.lead==l) & (df.forecast=='M1') & (df.metric=='crpss_r1')].iloc[0]
    ax.text(-.35, 3-j, label, va='center', color=ink, fontsize=12.5,
            transform=ax.get_yaxis_transform(), weight='bold', clip_on=False)
    for method, offset, color, marker, desc in [('reported',.145,blue,'o','종합판'),('repeat',-.145,ochre,'D','반복 횟수 보존')]:
        est, lo, hi = (r[method+'_'+k] for k in ['est','lo','hi'])
        y = 3-j+offset
        ax.plot([lo,hi], [y,y], lw=2.2, color=color, solid_capstyle='round', zorder=2)
        ax.scatter([est],[y], color=color, s=47, marker=marker, edgecolors='white', linewidth=.9,
                   label=desc if j==0 else None, zorder=3)
        ax.text(1.06,y, f'{est:+.3f}  [{lo:+.3f}, {hi:+.3f}]', color=color, fontsize=11.7, va='center',
                transform=ax.get_yaxis_transform(), clip_on=False)
ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0,.971), ncol=2, fontsize=11.4,
          labelcolor=ink, handletextpad=.25, columnspacing=1.25)
fig.text(.025,.028,'2022.03.07–2026.07.27 발행 230회  ·  기온 M1, 기준 R1  ·  순환 블록 8회, 재표집 2,000회  ·  양수이면 기후값 대비 개선', fontsize=10.7, color=sub)
fig.savefig(out/'intervals.png', dpi=145)
