"""Static overview of the same fixed-training results as the interactive dashboard."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import to_rgb

q = json.loads(Path("dashboard/src/data.json").read_text())["queries"]
methods = json.loads(Path("dashboard/src/content/dashboard/methods.json").read_text())
products = {"t15m_week":"주별 기온","t15m_mon":"월별 기온","prcp_week":"주별 강수","prcp_mon":"월별 강수"}
scores = {(r["product"],r["method"]):r["crpss"] for r in q["performance"]["rows"]}
ink, dim, blue, green, red = "#172334","#53657c","#1b4f72","#16856b","#c5513e"
plt.rcParams["font.family"] = "Apple SD Gothic Neo"
fig,ax = plt.subplots(figsize=(14,8.45))
fig.subplots_adjust(0,0,1,1)
fig.set_facecolor("#f3f6fa")
ax.set(xlim=(0,1400),ylim=(845,0))
ax.axis("off")

def box(x,y,w,h,color,r=6):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",facecolor=color,edgecolor="none"))

def label(x,y,s,size=10,c=ink,bold=False,align="left"):
    ax.text(x,y,s,fontsize=size,color=c,weight="bold" if bold else "normal",ha=align,va="center")

box(0,0,1400,85,blue,0)
label(26,29,"GloSea6 편의보정 종합 성능 대시보드",19,"white",True)
label(26,61,"ERA5 0.25° 한반도 육상 403격자     /     13개 기법     /     실제 예측 230회 (2022–2026)     /     CRPSS · 24년 고정 적합",11,"white")
box(24,240,1352,43,"#fcebe9")
label(40,261,"QDM  vs  Mean Bias Correction",11,red,True)
for i,(p,title) in enumerate(products.items()):
    x=24+341*i
    box(x,101,329,126,"white")
    box(x,101,329,4,blue if i<2 else green,2)
    label(x+14,125,title,12,ink,True)
    baseline=scores[p,"M1"]
    label(x+14,157,f"{baseline:+.1%}",19,green if baseline>0 else red,True)
    label(x+124,157,"Mean Bias Correction",10,blue,True)
    label(x+14,185,f"보정 전  {scores[p,'M0']:+.1%}     →     보정 후  {baseline:+.1%}",10,dim)
    winner=max(methods,key=lambda m:scores[p,m])
    label(x+14,209,"최고   "+methods[winner]["name"],10,ink,True)
    improved=scores[p,"M6"]>baseline
    label(334+i*260,261,title+("   ▲ 우세" if improved else "   ▼ 열세"),11,green if improved else red,True)
for i,t in enumerate(["종합 비교 · 기법 정의","리드 타임별 성능","계절 · 달력월별 성능","연도별 성능","검증 방법 · 채택 판정","한반도 지도 · 신뢰도 · PIT"]):
    x=24+226*i
    box(x,298,218,37,blue if i==0 else "white")
    label(x+109,317,t,11,"white" if i==0 else dim,True,"center")
for x in [24,706]:
    box(x,350,670,480,"white",12)
label(42,381,"주별 기온  ·  기법별 성능 순위",14,ink,True)
label(725,381,"13개 기법 × 4개 상품",14,ink,True)
for i,t in enumerate(products.values()):
    label(963+112*i,413,t,10,dim,True,"center")
ranked=sorted(methods,key=lambda m:-scores["t15m_week",m])
low=min(-.01,min(scores["t15m_week",m] for m in ranked))
high=max(scores["t15m_week",m] for m in ranked)
zero=260-402*low/(high-low)
ax.plot([zero,zero],[431,791],color=dim,lw=.8)
label(zero,416,"평년",9,dim,False,"center")
for i,(m,n) in enumerate(zip(ranked,methods)):
    y=445+i*28
    label(43,y,methods[m]["name"],10,ink,m in ("M1","M6"))
    v=402*scores["t15m_week",m]/(high-low)
    box(zero+min(0,v),y-8,abs(v),16,methods[m]["color"],2)
    label(725,y,methods[n]["name"],9,ink,n in ("M1","M6"))
    for j,p in enumerate(products):
        val=scores[p,n]
        strength=min(.62,.06+abs(val)**.5*1.05)
        color=[1-strength*(1-c) for c in to_rgb(green if val>=0 else red)]
        box(910+112*j,y-12,106,24,color,3)
        if val==max(scores[p,k] for k in methods):
            label(963+112*j,y,"◆",10,ink,True,"center")
label(43,807,"왼쪽은 평년보다 낮은 성능, 오른쪽은 평년보다 높은 성능입니다.",10,dim)
label(725,807,"주황   오차 증가",10,red,True)
label(896,807,"청록   오차 감소",10,green,True)
label(1070,807,"◆   상품별 최고",10,ink,True)
fig.savefig("charts/dashboard_preview.png",dpi=115)
