"""Printable single-page table of core-lead metrics."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
import pandas as pd

df = pd.read_csv("reports/all_metrics.csv")
methods = json.loads(Path("dashboard/src/content/dashboard/methods.json").read_text())
products = {"t15m_week":"주별 기온   W03–06   (°C)", "t15m_mon":"월별 기온   M01–03   (°C)",
            "prcp_week":"주별 강수   W03–06   (mm)", "prcp_mon":"월별 강수   M01–03   (mm)"}
columns = ["crpss","rpss","bss_bn","bss_an","acc","msss","area_crpss","mae","rmse","bias","spread_error","crps"]
names = ["CRPSS","RPSS","BSS(BN)","BSS(AN)","ACC","MSSS","영역 CRPSS","MAE","RMSE","Bias","산포비","CRPS"]
targets = ["↑"]*7+["↓","↓","→0","→1","↓"]
plt.rcParams.update({"font.family":["Apple SD Gothic Neo","DejaVu Sans"],"pdf.fonttype":42})
fig, ax = plt.subplots(figsize=(11.69,16.54))
fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
ax.set(xlim=(0,1169),ylim=(1654,0))
ax.axis("off")
ink, blue, gray = "#142d41","#16486d","#486176"

def text(x,y,value,size=9,color=ink,bold=False,align="left"):
    ax.text(x,y,value,ha=align,va="center",fontsize=size,color=color,weight="bold" if bold else "normal")

def rect(x,y,w,h,color,edge="none"):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=color,edgecolor=edge,linewidth=.9))

text(28,36,"GloSea6   한반도 편의보정 전체 성능표",19,blue,True)
text(28,70,"ERA5 육상 403격자   /   2022–2026년 실제 예측 230회   /   1993–2016년 24년 고정 적합   /   상품별 CRPSS 순",10,gray)
text(28,98,"청록은 상품 내 상위, 주황은 하위이며 테두리는 지표별 최고입니다.  ↑ 높을수록   ↓ 낮을수록   →0·→1 해당 값에 가까울수록 우수",9,gray)
left=240
width=75
for i,(product,title) in enumerate(products.items()):
    group=df[df["product"]==product].sort_values("crpss",ascending=False)
    top=121+i*354
    rect(28,top,1112,33,blue)
    text(36,top+16,title,10,"white",True)
    for j,label in enumerate(names):
        text(left+(j+.5)*width,top+16,label+" "+targets[j],7.9,"white",True,"center")
    for k,(_,row) in enumerate(group.iterrows()):
        y=top+34+24*k
        rect(28,y,211,23,"#eff4f9" if k%2==0 else "#f8fafc")
        method=methods[row.method]
        rect(31,y+4,4,15,method["color"])
        text(41,y+11.5,method["name"],9,ink,row.method in ["M1","M6"])
        for j,col in enumerate(columns):
            target=1 if col=="spread_error" else 0
            values=group[col] if j<7 else -(group[col]-target).abs()
            rank=(values>values.iloc[k]+1e-10).sum()
            strength=.36*abs(1-rank/6)
            tint=to_rgb("#088772" if rank<6 else "#ea7c46")
            bg=[1-strength*(1-v) for v in tint]
            rect(left+j*width,y,width-1,23,bg,"#007461" if rank==0 else "none")
            text(left+(j+.5)*width,y+11.5,f"{row[col]:.3f}",8.6,ink,rank==0,"center")
text(28,1554,"BN·AN은 평년 하위·상위 삼분위 사건입니다. BSS·CRPSS·RPSS·MSSS는 0보다 크면 평년보다 우수합니다.",9,gray)
text(28,1578,"ACC는 격자별 평년 편차 시계열 상관의 면적 가중 평균입니다. 영역 CRPSS는 한반도 면적 평균 예측의 기술점수입니다.",9,gray)
text(28,1602,"MAE·RMSE·Bias·CRPS는 상품별 단위를 사용합니다. 산포비는 앙상블 산포와 RMSE의 비입니다. 순위는 반올림 전 값으로 계산했습니다.",9,gray)
text(28,1626,"2022년과 2026년은 일부 기간만 포함합니다. 운영 예측은 마지막 12회 중 월별 기온 외 상품에 30년을 적용해 비교표와 차이가 있습니다.",9,gray)
fig.savefig("reports/GloSea6_all_metrics.pdf")
fig.savefig("charts/all_metrics.png",dpi=160)
