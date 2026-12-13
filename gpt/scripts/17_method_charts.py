"""Static comparison figures for the GPT report. Run after 16_compare_methods.py."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager, colors, patches
import pandas as pd
import numpy as np

for family in ['Apple SD Gothic Neo','Noto Sans CJK KR','NanumGothic','Malgun Gothic']:
    if any(f.name==family for f in font_manager.fontManager.ttflist):
        plt.rcParams['font.family']=family
        break
ink,muted,blue,ochre='#102E43','#4A6373','#006961','#A0440A'
plt.rcParams.update({'axes.unicode_minus':False,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink})
charts=Path('charts')
names={'M0':'원시 예측','M1':'평균 편의보정','M2':'평균·분산 보정','M3':'경험적 QM','M4':'모수적 QM',
       'M5':'기온 DQM · 강수 QM','M6':'QDM · 분위별 변화 보존',
       'M7':'앙상블 평균 회귀','M7_area':'회귀 · 영역 공통 계수','M7_history':'회귀 · 52주 이력',
       'M8':'EMOS · 산포 회귀','M8_history':'EMOS · 52주 이력','M10':'M1과 M7 결합'}
columns=['t15m_week','t15m_mon','prcp_week','prcp_mon']
titles=['주별 기온','월별 기온','주별 강수','월별 강수']

def matrix(source,actual=True):
    d=pd.read_csv('reports/'+source+'.csv')
    d['key']=d['var']+'_'+d.scale
    assert not d.duplicated(['key','method']).any() and len(d)==52
    fig=plt.figure(figsize=(14,9.25),facecolor='white')
    top='실제 예측 230회' if actual else '과거예측 교차검증'
    fig.text(.035,.947,top+'에서 비교한 편의보정 기법',fontsize=24,weight='bold',va='center')
    subtitle='2022.03–2026.07  ·  HCST 24년 고정  ·  사후 비교' if actual else '2023–2025년 발행 157회  ·  24개 시험연도  ·  실험 A'
    fig.text(.035,.897,subtitle+'  /  한반도 육상 403격자  /  주별 W03–W06, 월별 M01–M03',color=muted,fontsize=13)
    ax=fig.add_axes([.032,.114,.946,.755])
    ax.set_xlim(-3.62,8.26)
    ax.set_ylim(13.13,-2)
    ax.axis('off')
    cmap=colors.LinearSegmentedColormap.from_list('div',[(0,'#ac380c'),(.32,'#ffdfbe'),(.5,'#f6f8fa'),(.68,'#a9e3da'),(1,'#006359')])
    spread=max(.01,d[['crpss','rpss']].max().max())
    norm=colors.TwoSlopeNorm(0,min(-.01,d[['crpss','rpss']].min().min()),spread)
    for i,m in enumerate(names):
        emph=m in ('M1','M6')
        if emph:
            ax.add_patch(patches.Rectangle((-3.6,i+.04),3.57,.92,fc='#e3f2ee' if m=='M1' else '#fff1df',ec='none'))
        col=blue if m=='M1' else (ochre if m=='M6' else ink)
        ax.text(-3.52,i+.5,m.split('_')[0],color=col,weight='bold',fontsize=12.8,va='center')
        ax.text(-2.95,i+.5,names[m],color=col,fontsize=12.8,va='center',weight='bold' if emph else 'normal')
    ax.text(-3.52,-.5,'기법 및 계수 추정 방식',color=muted,va='center',fontsize=13,weight='bold')
    for n,(metric,desc) in enumerate([('crpss','예측분포 전체'),('rpss','3분위 범주 확률')]):
        left=4.24*n
        ax.text(left+2,-1.53,metric.upper()+'   /   '+desc,fontsize=15,weight='bold',ha='center',va='center')
        tab=d.pivot(index='method',columns='key',values=metric).loc[list(names),columns]
        for k,title in enumerate(titles):
            ax.text(left+k+.5,-.5,title,fontsize=12,ha='center',va='center',color=muted)
            for i,val in enumerate(tab.iloc[:,k]):
                best=np.isclose(val,tab.iloc[:,k].max(),rtol=0,atol=1e-10)
                color=cmap(norm(val))
                ax.add_patch(patches.Rectangle((left+k+.018,i+.037),.964,.926,fc=color,ec=ink if best else 'none',lw=2))
                fg='white' if np.dot(color[:3],[.21,.72,.07])<.50 else ink
                ax.text(left+k+.5,i+.5,(f'{val:+.5f}' if actual and k==2 and n==0 else f'{val:+.4f}'),ha='center',va='center',color=fg,fontsize=12.6,weight='bold' if best else 'normal')
    fig.text(.036,.069,'청록  평년보다 우수',color=blue,weight='bold',fontsize=12.5)
    fig.text(.201,.069,'주황  평년보다 낮음',color=ochre,weight='bold',fontsize=12.5)
    fig.text(.372,.069,'진한 테두리  각 열의 최고 점수',color=ink,weight='bold',fontsize=12.5)
    fig.text(.036,.031,'점수는 클수록 좋습니다. 최고 점수는 통계적 우월성이나 운영 채택을 뜻하지 않습니다.     자료  gpt/reports/'+source+'.csv',color=muted,fontsize=11.3)
    fig.savefig(charts/('methods_fcst.png' if actual else 'methods_hcst.png'),dpi=175)
    plt.close(fig)

def rain():
    df=pd.read_csv('reports/method_leads.csv')
    df=df[(df['var']=='prcp') & df.method.isin(['M1','M6'])]
    fig=plt.figure(figsize=(13,5.5))
    fig.text(.05,.90,'강수 예측에서 QDM과 평균 편의보정 비교',weight='bold',fontsize=22)
    fig.text(.05,.827,'실제 예측 230회  /  CRPSS가 0보다 크면 평년보다 우수  /  음영은 주별 핵심 평가 구간',fontsize=13,color=muted)
    for j,(s,l,w) in enumerate([('week',.07,.59),('mon',.713,.25)]):
        ax=fig.add_axes([l,.19,w,.52])
        data=df[df.scale==s].pivot(index='lead_no',columns='method',values='crpss')
        x=np.arange(len(data))
        if not j: ax.axvspan(1.5,5.5,color='#f2f5f7',zorder=-2)
        ax.set_title('월별 강수' if j else '주별 강수',fontsize=15,weight='bold',loc='left',pad=10)
        for code,offset,c in [('M1',-.19,blue),('M6',.19,ochre)]:
            bars=ax.bar(x+offset,data[code],width=.36,color=c,label=code)
            for pos,value in zip(x+offset,data[code]):
                above=value>=0
                ax.text(pos,value+(.012 if above else -.012),f'{value:.3f}',fontsize=9,
                        color=c,ha='center',va='bottom' if above else 'top')
        ax.axhline(0,color=ink,lw=.9)
        ax.set_xticks(x,[('M' if j else 'W')+f'{k:02d}' for k in data.index],fontsize=11)
        ax.set_xlim(-.5,len(data)-.5)
        ax.set_ylim(df.crpss.min()-.043,df.crpss.max()+.049)
        ax.grid(axis='y',color='#d8e0e6',lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7)
        for side in ax.spines.values(): side.set_visible(False)
    fig.legend(handles=[patches.Patch(color=blue,label='M1   평균 편의보정'),patches.Patch(color=ochre,label='M6   QDM')],loc='lower center',ncol=2,frameon=False,fontsize=13,bbox_to_anchor=(.5,.008))
    fig.savefig(charts/'qdm_rain.png',dpi=175)
    plt.close(fig)
if __name__=='__main__':
    matrix('method_comparison')
    matrix('A',False)
    rain()
