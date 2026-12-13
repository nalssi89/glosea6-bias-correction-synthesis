"""Charts for score diagnostics and published operational forecasts."""
import json
from pathlib import Path
import subprocess
import shutil
import netCDF4 as nc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from ocp.pipeline.experiments import context,load_cube,ROOT
from ocp.pipeline.selection import REPORT,validate
from ocp.clim import summary

for font in ('Apple SD Gothic Neo','Noto Sans CJK KR','Malgun Gothic'):
    if any(f.name==font for f in font_manager.fontManager.ttflist):
        plt.rcParams['font.family']=font
        break
plt.rcParams['axes.unicode_minus']=False
plt.rcParams['axes.spines.top']=False
plt.rcParams['axes.spines.right']=False
charts=Path('charts')
charts.mkdir(exist_ok=True)
names=dict(t15m_week='주별 기온',t15m_mon='월별 기온',prcp_week='주별 강수',prcp_mon='월별 강수')
def save(fig,file):
    fig.savefig(charts/(file+'.png'),dpi=175,bbox_inches='tight')
    plt.close(fig)

def mapplot(ax,x,y,z,title,signed=False,limits=None,marks=None):
    if limits is None:
        m=max(np.quantile(abs(z),.99),1.e-6)
        limits=(-m,m) if signed else (0,m)
    ax.set_facecolor('#f1f5f8')
    # The grid is almost exactly 4 marker points per degree in data space.
    from matplotlib.collections import PolyCollection
    pts=np.stack([x,y],1)[:,None,:]+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*.125
    h=PolyCollection(pts,array=np.array(z),edgecolors='face',linewidths=.1,cmap='RdBu_r' if signed else 'viridis')
    h.set_clim(*limits)
    ax.add_collection(h)
    ax.set(xlim=(123.5,131.5),ylim=(32.8,43.4),xticks=[124,127,130],yticks=[34,37,40,43],title=title)
    ax.set_aspect(1.25)
    if marks is not None:
        ax.scatter(x[marks],y[marks],s=2,c='black')
    ax.figure.colorbar(h,ax=ax,shrink=.72,pad=.03,orientation='horizontal')

def render():
    o,g=context()
    cfg=validate()
    cal=pd.read_csv(REPORT/'calibration.csv')
    lead=pd.read_csv(REPORT/'lead.csv')
    for key,title in names.items():
        v,s=key.split('_')
        rain=v=='prcp'
        u='mm' if rain else '°C'
        m=pd.read_csv(REPORT/('map_'+key+'.csv'))
        fig,axes=plt.subplots(1,4,figsize=(12,5.4),layout='constrained')
        for ax,k,t in zip(axes,['bias','mae','crpss','rpss'],['평균 편차 ('+u+')','평균 절대오차 ('+u+')','CRPSS','RPSS']):
            mapplot(ax,m.lon,m.lat,m[k],t,k!='mae',marks=m.q<.1 if k=='crpss' else None)
        fig.suptitle(title+'   |   운영 예측장 검증     ·     점은 CRPS 차이의 FDR 보정 q < 0.10',fontsize=15)
        save(fig,'skill_'+key)
        c=cal[cal['product']==key]
        fig,axes=plt.subplots(1,3,figsize=(10,3.1),layout='constrained')
        for ev,ax in zip(['BN','AN','PIT'],axes):
            z=c[c.event==ev]
            if ev=='PIT':
                ax.bar(z.bin/10+.05,z.mass,width=.09,color='#257483')
                ax.axhline(.1,ls='--',c='#996632')
                ax.set(xlabel='무작위 PIT',ylabel='가중 빈도')
            else:
                ax.plot([0,1],[0,1],c='gray',ls='--')
                ax.plot(z['mean'],z.frequency,'o-',c='#244885')
                ax.set(xlabel='예측 확률',ylabel='관측 빈도',xlim=(0,1),ylim=(0,1))
            ax.set_title(ev)
        fig.suptitle(title+'   |   신뢰도와 예측분포')
        save(fig,'calibration_'+key)
        init='20260727'
        j=0 if s=='mon' else 2
        o.prepare(g,v,'land')
        cube=load_cube(ROOT,init,v,s)
        cl=o.normal(v,s,cube['ft'][j,0])
        raw=summary(g.project(cube['fc'][:,j]),cl,rain)
        var='prcp' if rain else 't2m'
        with nc.Dataset(Path('results/operational')/init/f'ocp_{var}_{s}_{init}.nc') as ds:
            corr={k:ds[k][j].data[g.mask] for k in ['anomaly','prob_bn','prob_nn','prob_an']}
        fig,axes=plt.subplots(2,4,figsize=(11,9.2),layout='constrained')
        mx=max(np.quantile(abs(a['anomaly']),.99) for a in (raw,corr))
        for row,f,label in zip(axes,[raw,corr],['원시','보정']):
            mapplot(row[0],g.x,g.y,f['anomaly'],label+(' 평년비 (%)' if rain else ' 평년편차 (°C)'),not rain,(0 if rain else -mx,mx))
            for ax,event in zip(row[1:],['bn','nn','an']):
                mapplot(ax,g.x,g.y,100*f['prob_'+event],label+' '+event.upper()+' (%)',False,(0,100))
        fig.suptitle(title+'   |   2026-07-27    '+('M01' if s=='mon' else 'W03'))
        save(fig,'field_'+key)
        d=lead[(lead['var']==v)&(lead.scale==s)&(lead.area=='all')&lead.method.isin(['M0','M1',cfg['methods'][key]])]
        for metric in ['crpss','rpss']:
            spec={'type':'line','data':[{'lead':('W' if s=='week' else 'M')+f'{z.lead_no:02d}','model':z.method,'score':round(getattr(z,metric),4)} for z in d.sort_values('lead_no').itertuples()],
                  'options':{'highlight':'M1'},'encoding':{'x':'lead','y':'score','series':'model'},
                  'card':{'title':title+' 리드별 '+metric.upper(),'subtitle':'실험 B  ·  24년 고정  ·  한반도 육상 403격자',
                          'takeaway':'0보다 크면 평년보다 우수합니다.','level':'basic'}}
            path=charts/(metric+'_'+key+'.json')
            path.write_text(json.dumps(spec,ensure_ascii=False,indent=2))
            if shutil.which('ztd-charts'):
                subprocess.run(['ztd-charts','render',str(path),'--out',str(path.with_suffix('.png')),'--scale','2','--locale','ko-KR','--width','820','--height','340'],check=True)
            else:
                fig,ax=plt.subplots()
                for name,z in d.groupby('method'):
                    ax.plot(z.lead_no,z[metric],label=name,marker='o')
                ax.axhline(0,c='gray')
                ax.legend()
                ax.set_title(spec['card']['title'])
                save(fig,path.stem)
if __name__=='__main__':
    render()
