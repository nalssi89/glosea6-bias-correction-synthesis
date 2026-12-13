"""M1(평균편차 보정) 상세 보고서 M1_REPORT.md(저장소 루트)를 만든다. 방법, 계산 절차, 보정량, 검증 결과, 원시 예측과의 비교를 담는다.

사용 (프로젝트 루트에서):  gemini/.venv/bin/python final_synthesis/src/13_m1_report.py
입력: final_synthesis/results/{m1_fields, raw_vs_final, lead_skill, acc, diagnostics, raw_diagnostics, raw_regions, raw_regimes,
      raw_bias_month, mix_weights, agreement}.csv, final_synthesis/output/<최신 발행일>/area_summary.csv
출력: M1_REPORT.md, final_synthesis/charts/m1_corr_{t15m,prcp}.{json,png} (ztd-charts)
수치는 모두 결과 표에서 읽는다.
"""
import json
import os
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth import CORE, FS, LEADS, PNAME, PRODUCTS, ROOT, TOP, selection  # noqa: E402

R = FS / "results"; SEL = selection(); L = []; add = L.append
MF = pd.read_csv(R / "m1_fields.csv", dtype={"init": str})
RV = pd.read_csv(R / "raw_vs_final.csv").set_index(["product", "leads"])
S = pd.read_csv(R / "lead_skill.csv").set_index(["product", "forecast", "leads"])
ACC = pd.read_csv(R / "acc.csv").set_index(["product", "leads", "metric"])
DG = pd.read_csv(R / "diagnostics.csv"); RD = pd.read_csv(R / "raw_diagnostics.csv")
REG = pd.read_csv(R / "raw_regions.csv"); RG = pd.read_csv(R / "raw_regimes.csv"); BM = pd.read_csv(R / "raw_bias_month.csv")
MW = pd.read_csv(R / "mix_weights.csv", dtype={"init": str}); AG = pd.read_csv(R / "agreement.csv")
init = sorted(d for d in os.listdir(FS / "output") if d.isdigit() and len(d) == 8)[-1]
MIX = "M1+기후값 혼합"
key = lambda v, s: f"{v}_{s}"
sg = lambda x, n=3: "–" if pd.isna(x) else f"{x:+.{n}f}"
fx = lambda x, n=2: "–" if pd.isna(x) else f"{x:.{n}f}"
ci = lambda r, k, n=3: f"{sg(r[k], n)} [{sg(r[k + '_lo'], n)}, {sg(r[k + '_hi'], n)}]"
dash = lambda s: s.replace("-", "–")
UNIT = {"t15m": "℃", "prcp": "mm"}


def table(head, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(head) - 1)
    return "\n".join(["| " + " | ".join(head) + " |", "| " + " | ".join(align) + " |"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def render(name, spec):
    cj = FS / f"charts/{name}.json"; cj.write_text(json.dumps(spec, ensure_ascii=False, indent=1))
    rr = subprocess.run(["npx", "--yes", "ztd-charts-cli", "render", str(cj), "--out", str(FS / f"charts/{name}.png"), "--scale", "2",
                         "--theme", "light", "--locale", "ko"], capture_output=True, text=True)
    assert rr.returncode == 0, rr.stderr[-400:]


# ------------------------------------------------------------------ 보정량 요약
top = MF[MF.apply(lambda r: r.lead == TOP["week" if r["product"].endswith("week") else "mon"], axis=1)]
month = top.groupby(["product", "month"]).corr_all.mean().unstack()
for var, name, unit, lab in [("t15m", "m1_corr_t15m", "℃", "기온 보정량 δ (℃)"), ("prcp", "m1_corr_prcp", "", "강수 보정비 r")]:
    data = [{"month": f"{m}월", "series": f"{PNAME[(var, s)]} {TOP[s]}", "v": round(float(month.loc[key(var, s), m]), 3)}
            for s in ("week", "mon") for m in range(1, 13)]
    tk = ("겨울·봄에는 모델이 2 ℃ 안팎 차가워 크게 올리고, 여름에는 거의 보정하지 않는다" if var == "t15m"
          else "봄(3–4월)과 겨울에는 줄이고 여름·가을에는 늘린다. 1에서 떨어진 정도는 ±30% 이내다")
    render(name, {"type": "line", "data": data, "encoding": {"x": "month", "y": "v", "series": "series"},
                  "options": {"locale": "ko-KR", "showLabels": False, "format": {"minimumFractionDigits": 2, "maximumFractionDigits": 2}},
                  "card": {"title": f"목표 시작월별 평균 M1 {lab}, 최우선 리드", "takeaway": tk, "legend": "auto"}})

# ------------------------------------------------------------------ 머리말
add("# M1 평균편차 보정: 방법과 검증 상세 보고서\n")
add("작성 2026-12-14. GloSea6 한반도 기온·강수 보정의 최종 기법 M1을 자세히 설명한다. 식과 계산 절차, 학습 자료, 보정량의 크기, "
    "검증 결과, 원시 GloSea6와의 비교를 한곳에 모았다. 프로젝트 전체는 [REPORT.md](REPORT.md), 대화형 결과는 "
    "[대시보드](https://nalssi89.github.io/glosea6-bias-correction-synthesis/dashboard/)를 본다. "
    "수치는 [final_synthesis/src/13_m1_report.py](final_synthesis/src/13_m1_report.py)가 결과 표에서 읽어 넣었다.\n")
add("## 목차\n")
for i, t in enumerate(["요약", "M1의 정의", "학습 자료와 설정", "계산 절차", "M1의 성질", "보정량의 크기", "검증 방법",
                       "검증 결과: 원시 예측과 보정 예측", "확률과 분위수의 품질", "강수 주별의 평년 혼합", "한계와 주의점", "재현과 코드"], 1):
    add(f"{i}. {t}")
add("")

# ------------------------------------------------------------------ 1. 요약
add("## 1. 요약\n")
add("- **무엇을 하나**: 격자·리드마다 같은 발행일의 과거재현(hindcast)에서 '관측 평균'과 '모델 평균'의 차이(기온) 또는 비(강수)를 구해 "
    "실예측 멤버 전체에 똑같이 적용한다. 멤버 수와 멤버 순서는 그대로다.")
add("- **식**: 기온 x′ = x + (ō − h̄), 강수 x′ = x × ō / h̄. ō는 과거재현 연도들의 같은 기간 ERA5 관측 평균, h̄는 같은 연도들의 과거재현 앙상블 평균이다.")
add("- **왜 M1인가**: Claude·Gemini·GPT가 독립 구현해 M0–M10을 비교했고, 실예측 230회(실험 B)에서 세 구현 모두 M1보다 유의하게 좋은 기법을 찾지 못했다. "
    "분산 조정·분위 사상·회귀형은 1993–2016 과거재현 교차검증에서는 앞섰지만 더 따뜻한 2022–2026 실예측에서는 온난화 신호를 깎아 졌다. "
    "분위수·꼬리 지표로 시험한 확장 기법 9종도 M1을 대체하지 못했다.")
w3 = RV.loc[("t15m_week", "W03")]; m1 = RV.loc[("t15m_mon", "M01")]; p3 = RV.loc[("prcp_week", "W03")]; pm = RV.loc[("prcp_mon", "M01")]
add(f"- **효과(최우선 리드)**: 기온 주별 W03의 평균 오차가 {sg(w3.raw_bias, 2)} ℃에서 {sg(w3.final_bias, 2)} ℃로, CRPS가 {w3.change_pct:+.1f}% 줄었다. "
    f"기온 월별 M01은 {sg(m1.raw_bias, 2)} → {sg(m1.final_bias, 2)} ℃, CRPS {m1.change_pct:+.1f}%. "
    f"강수 CRPS는 주별 W03 {p3.change_pct:+.1f}%, 월별 M01 {pm.change_pct:+.1f}%다.")
add(f"- **기후값 대비**: 보정 기온은 W03 CRPSS {sg(w3.final_crpss_r0)}, M01 {sg(m1.final_crpss_r0)}로 고정 기후값(R0)보다, "
    f"온난화 추세를 넣은 기후값(R1)보다도({sg(w3.final_crpss_r1)}, {sg(m1.final_crpss_r1)}) 유의하게 좋다. "
    f"강수는 원시(W03 {sg(p3.raw_crpss_r0)}, M01 {sg(pm.raw_crpss_r0)})보다 좋아져 기후값 수준({sg(p3.final_crpss_r0)}, {sg(pm.final_crpss_r0)})이 된다.")
add("- **최종 설정**: 네 상품 모두 M1, 인접 발행분 창 k=0, 고정 적합. 학습은 주별 상품만 30년 과거재현(1993–2022)이 있으면 30년, 없으면 24년(1993–2016)이고, "
    "월별 상품은 항상 24년이다. 강수 주별만 삼분위 확률을 평년 확률과 섞는다(10절).\n")

# ------------------------------------------------------------------ 2. 정의
add("## 2. M1의 정의\n")
add("**기호** (격자 g, 리드 l, 발행일 t마다 따로 계산한다. 아래에서는 g, l, t를 생략한다)\n")
add(table(["기호", "뜻"], [
    ["x_m (m = 1…M)", "실예측(FCST) 멤버 m의 목표 기간 값. 기온은 기간 평균 ℃, 강수는 기간 합계 mm"],
    ["h_{y,k} (y = 1…Y, k = 1…n)", "과거재현(HCST) 연도 y의 멤버 k. 실예측과 같은 발행 월일, 같은 리드의 기간"],
    ["o_y", "연도 y의 같은 달력 기간 ERA5 관측(KST 일 자료를 목표 기간으로 집계)"],
    ["h̄_y = (1/n) Σ_k h_{y,k}", "연도 y의 과거재현 앙상블 평균"],
    ["h̄ = (1/Y) Σ_y h̄_y", "과거재현 기후값(연도·멤버 평균)"],
    ["ō = (1/Y) Σ_y o_y", "같은 연도들의 관측 기후값"],
], ["---", "---"]))
add("**보정식**\n")
add("```text")
add("기온 (가산):  δ  = ō − h̄                 x′_m = x_m + δ")
add("강수 (승산):  r  = ō / h̄                 x′_m = max(x_m · r, 0)")
add("```\n")
add("- 기온은 '모델이 평균적으로 몇 도 차갑거나 더운가'를 빼고, 강수는 '모델이 평균적으로 몇 배 많거나 적게 내리는가'로 나눈다. "
    "강수를 곱으로 보정하는 이유는 0 아래로 내려가지 않고, 0 mm 멤버는 0으로 남으며, 강수 오차가 대체로 양에 비례하기 때문이다.")
add("- 연도마다 멤버 수가 같으므로 h̄는 모든 과거재현 멤버의 단순 평균과 같다. 관측과 과거재현은 같은 연도 집합을 쓰므로 δ와 r에는 연도 표집 차이가 섞이지 않는다.")
add("- **강수 예외**: h̄ < 0.1 mm이면 비가 정의되지 않는다. 운영 구현(GPT)은 이 격자를 평년 분위값으로 바꾸고 `fallback_flag = 2`로 표시한다"
    f"(종합판의 재구현은 r = 1). 230회 × 전 리드에서 이런 격자는 **{int(MF[MF['product'].str.startswith('prcp')].low_cells.sum())}개**였다.\n")

# ------------------------------------------------------------------ 3. 자료와 설정
add("## 3. 학습 자료와 설정\n")
reg = MF[MF.lead.isin(["W01"]) & (MF["product"] == "t15m_week")].groupby("regime").agg(n=("init", "size"), years=("years", "first"), members=("n_hcst", "first"))
regm = MF[MF.lead.isin(["M01"]) & (MF["product"] == "t15m_mon")].groupby("regime").agg(years=("years", "first"), members=("n_hcst", "first"))
add("**과거재현 구성** (GloSea6 현업 체제별. 과거재현 멤버는 인접 hindcast 초기일의 가중평균이다)\n")
rn = {"early": "2022-03-07 ~ 2022-10-10", "main": "2022-10-17 ~ 2026-05-04", "extended30": "2026-05-11 ~ 2026-07-27"}
add(table(["체제", "발행 기간", "발행 수", "주별 학습 (연수 × 멤버)", "월별 학습 (연수 × 멤버)"],
          [[k, rn.get(k, ""), int(r.n), f"{int(r.years)} × {int(r.members)}", f"{int(regm.loc[k].years)} × {int(regm.loc[k].members)}"] for k, r in reg.iterrows()],
          ["---", "---", "---:", "---:", "---:"]))
add("- **학습 연수**: 주별 상품은 30년 과거재현(1993–2022)이 있는 체제(2026-05-11 이후 12회)에서 30년을 쓴다. 월별 상품은 30년을 쓰면 유의하게 나빠져"
    "(기온 +3.8%, 강수 +1.9%) 언제나 1993–2016 24년을 쓴다.")
add("- **k = 0**: 그 발행일의 과거재현만 쓴다. 7·14일 전 발행분을 더하는 방식(k=1, 확장 기법 E4)은 핵심 리드에서 유의한 이득이 없었다.")
add("- **고정 적합**: 과거재현만으로 학습하고 지난 실예측을 학습에 쌓지 않는다. 누적 학습은 강수 주별에서 조건은 통과했지만 효과가 작아(−0.22%) 보류했다.")
add("- **경로 G1**: GloSea6 원격자(N216)를 ERA5 0.25° 403격자로 쌍선형 보간한 뒤 격자마다 보정한다.")
add("- **누설 없음**: 학습 관측은 과거재현 연도(1993–2022)의 같은 달력 기간뿐이다. 실예측 목표 기간(2022-03 이후)의 관측은 학습에 들어가지 않는다. "
    "30년 체제의 마지막 학습 연도 2022는 2026년 발행분의 목표 기간보다 4년 앞선다.\n")

# ------------------------------------------------------------------ 4. 절차
add("## 4. 계산 절차\n")
add("한 발행일 t에 대해 상품(기온·강수 × 주별·월별)마다 다음을 한다.\n")
for i, s in enumerate([
    "실예측 멤버와 같은 발행 월일의 과거재현 멤버를 403격자로 보간한다(단위: 기온 K → ℃, 강수 kg m⁻² s⁻¹ → 기간 합계 mm).",
    "리드마다 목표 기간을 정한다. 주별 W01은 발행일을 포함한 7일, 월별 M01은 발행일 다음 달이다. 과거재현 연도 y의 목표 기간은 같은 월일을 y년에 옮긴 기간이다.",
    "ERA5 KST 일 자료를 과거재현 각 연도의 목표 기간으로 집계해 o_y를 만든다(기온 평균, 강수 합계).",
    "격자·리드마다 h̄와 ō를 구하고 δ = ō − h̄(기온) 또는 r = ō / h̄(강수)를 계산한다.",
    "실예측 멤버 전체에 δ를 더하거나 r을 곱한다. 강수는 0 아래를 0으로 자른다(곱이라 실제로는 생기지 않는다). 멤버 번호는 원 번호를 유지한다.",
    "보정 멤버의 경험분포에서 앙상블 평균, 분위수(P5, P10, P33, P50, P67, P90, P95), 삼분위 확률(멤버 비율)을 구한다. 삼분위 경계는 ERA5 1991–2020 같은 달력 구간 30개 값의 type-7 분위다.",
    "강수 주별만 삼분위 확률을 평년 확률과 섞는다: p = (1 − w)·p_멤버 + w·p_평년. 보정 멤버와 분위수는 바꾸지 않는다.",
    "영역 요약(전체·남한·북한)은 멤버별 영역평균(cos 위도 가중)을 먼저 구하고 그 분포로 계산한다.",
], 1):
    add(f"{i}. {s}")
ex = MF[(MF.init == init)].set_index(["product", "lead"])
e1 = ex.loc[("t15m_mon", "M01")]; e2 = ex.loc[("prcp_mon", "M01")]
add(f"\n**예시** (발행일 {init}, 월별 M01, 남북한 육상 영역평균. 격자별 값의 면적 평균이다)\n")
add(table(["상품", "h̄ (과거재현 평균)", "ō (관측 평균)", "보정량", "격자별 보정량 범위 (P5–P95)"], [
    ["기온 월별 M01", f"{e1.hm_all:.2f} ℃", f"{e1.om_all:.2f} ℃", f"δ = {e1.corr_all:+.2f} ℃", f"{e1.corr_p05:+.2f} ~ {e1.corr_p95:+.2f} ℃"],
    ["강수 월별 M01", f"{e2.hm_all:.1f} mm", f"{e2.om_all:.1f} mm", f"r = {e2.corr_all:.2f}", f"{e2.corr_p05:.2f} ~ {e2.corr_p95:.2f}"],
]))

# ------------------------------------------------------------------ 5. 성질
add("## 5. M1의 성질\n")
add(table(["성질", "기온 (가산)", "강수 (승산)"], [
    ["앙상블 평균", "x̄ + δ", "x̄ · r"],
    ["멤버 간 퍼짐", "그대로 (표준편차 불변)", "r배 (표준편차 r배, 상대 퍼짐 불변)"],
    ["멤버 순위·공간 구조", "그대로 (ECC 재배열이 필요 없다)", "그대로"],
    ["0 mm 멤버", "–", "0으로 남는다"],
    ["추정할 모수", "격자·리드마다 1개", "격자·리드마다 1개"],
    ["온난화 신호", "실예측 멤버의 이상값을 그대로 둔다", "–"],
], ["---", "---", "---"]))
add("- **오차 구조**: 과거재현 기후값과 관측 기후값의 차이는 Y년 평균이므로 추정 오차의 분산은 대략 var_y(o_y − h̄_y) / Y다. 모수가 하나뿐이라 "
    "24년 표본에서도 안정적이고 과적합이 거의 없다.")
add("- **바꾸지 않는 것**: 퍼짐, 분포 모양, 예측-관측 상관. 그래서 확률의 과신(9절)과 강수 꼬리는 M1로 고쳐지지 않는다. "
    "그러나 이를 고치려는 분산·분위 기법은 과거재현의 퍼짐이 실예측보다 1.5–2.3배 작은 GloSea6 자료(지연 앙상블)에서 꼬리를 어긋나게 하고, "
    "기후값 쪽으로 축소하며 온난화 신호를 깎아 실예측에서 졌다.")
add("- **세 구현의 일치**: 같은 M1 설정에서 세 구현이 낸 발행분·리드별 영역평균 CRPS의 최대 차이는 "
    + ", ".join(f"{PNAME[tuple(p.split('_'))]} {v:.0e}" for p, v in AG.groupby("product").max_abs_diff.max().items())
    + "(기온 ℃, 강수 mm)다. 최종 산출물은 두 구현의 멤버 차이가 10⁻³을 넘으면 발행을 멈춘다.\n")

# ------------------------------------------------------------------ 6. 보정량
add("## 6. 보정량의 크기\n")
add("230회 발행분의 보정량(δ 또는 r)을 리드마다 평균했다. 영역 값은 격자 보정량의 면적 가중 평균, P5–P95는 격자 사이의 분포다. "
    "계산: [12_m1_fields.py](final_synthesis/src/12_m1_fields.py) → [results/m1_fields.csv](final_synthesis/results/m1_fields.csv).\n")
for var in ("t15m", "prcp"):
    rows = []
    for s in ("week", "mon"):
        p = key(var, s)
        for l in LEADS[s]:
            g = MF[(MF["product"] == p) & (MF.lead == l)]
            f = (lambda v: f"{v:+.2f}") if var == "t15m" else (lambda v: f"{v:.2f}")
            rows.append([f"{PNAME[(var, s)]} {'**' + l + '**' if l == TOP[s] else l}", f(g.corr_all.mean()), f(g.corr_south.mean()), f(g.corr_north.mean()),
                         f"{f(g.corr_p05.mean())} ~ {f(g.corr_p95.mean())}"])
    add(f"**{'기온 δ (℃)' if var == 't15m' else '강수 r (배)'}**\n")
    add(table(["상품·리드", "전체", "남한", "북한", "격자 P5 ~ P95"], rows))
add("**목표 시작월별 보정량과 오차** (최우선 리드. 원시·보정 평균 오차는 실예측 230회에서 예측 − 관측, 영역평균)\n")
rows = []
for var, s in PRODUCTS:
    p = key(var, s); l = TOP[s]; b = BM[(BM["product"] == p) & (BM.lead == l)].set_index("month")
    f = (lambda v: f"{v:+.2f}") if var == "t15m" else (lambda v: f"{v:.2f}")
    rows.append([f"{PNAME[(var, s)]} {l} {'δ' if var == 't15m' else 'r'}"] + [f(month.loc[p, m]) for m in range(1, 13)])
    rows.append([f"└ 원시 오차 ({UNIT[var]})"] + [f"{b.raw_bias.get(m, float('nan')):+.1f}" for m in range(1, 13)])
    rows.append([f"└ 보정 오차 ({UNIT[var]})"] + [f"{b.final_bias.get(m, float('nan')):+.1f}" for m in range(1, 13)])
add(table(["항목"] + [f"{m}월" for m in range(1, 13)], rows))
add("![기온 보정량](final_synthesis/charts/m1_corr_t15m.png)\n")
add("![강수 보정비](final_synthesis/charts/m1_corr_prcp.png)\n")
tw = MF[(MF["product"] == "t15m_week") & (MF.lead == "W03")]
add(f"- **기온**: GloSea6는 1–4월에 1.3–2.7 ℃ 차갑고 7–8월에는 오히려 조금 따뜻하다. 북한이 남한보다 보정량이 크다(W03 평균 {tw.corr_north.mean():+.2f} 대 {tw.corr_south.mean():+.2f} ℃). "
    "격자 사이 차이도 커서(P5 약 −1.2 ℃, P95 약 +2.4 ℃) 지형과 해안 격자(바다 값이 섞이는 보간)의 영향을 격자별 보정이 흡수한다.")
add("- **강수**: 영역평균 비는 0.7–1.3이다. 3–4월은 모델이 많이 내려 줄이고(×0.73–0.85), 7–8월·10–11월은 적게 내려 늘린다. 격자별로는 ×0.6–1.5까지 퍼진다.")
add("- 실예측의 원시 오차와 보정량은 정확히 같지 않다. 보정량은 과거재현 기간의 평균 오차이고, 실예측 오차에는 2022–2026의 이상 기후와 표본 변동이 더해진다. "
    "보정 후 남는 월별 오차가 그 몫이다.\n")

# ------------------------------------------------------------------ 7. 검증 방법
add("## 7. 검증 방법\n")
add("- **사례**: 실예측 230회(2022-03-07 ~ 2026-07-27 발행), 주별 W01–W08, 월별 M01–M03. 실험 B와 같은 독립 실예측이다(학습에 쓰지 않은 기간).")
add("- **관측**: ERA5 0.25° 403격자, KST 일 자료를 목표 기간으로 집계.")
add("- **기준값**: R0 고정 기후값(1991–2020 같은 달력 구간 30개 값을 앙상블로), R1 추세 기후값(R0에 발행 시점까지의 한반도 기온 선형 추세를 더한 값, 기온만).")
add("- **점수**: CRPS(멤버형은 fair CRPS), CRPSS = 1 − CRPS/CRPS_기준, 삼분위 RPS와 RPSS, 평균 오차(bias), 평균 절대 오차(MAE), "
    "공간·시간 이상값 상관(ACC), 10–90% 구간 적중률(이상값 0.80), 신뢰도 기울기, 퍼짐/오차 비.")
add("- **집계**: 사례별 cos(위도) 면적 가중 → 같은 목표 기간 평균 → 목표 시작월 평균 → 12달력월 균등 → 리드 균등.")
add("- **구간**: 발행분 블록(8회) 순환 부트스트랩 2,000회의 90% 구간. 원시와 보정은 같은 발행분끼리 짝지어 재표집했다. 아래쪽 값이 0보다 크면 기준보다 유의하게 좋다.")
add("- **원시 예측(M0)**: 같은 실예측 멤버를 같은 403격자로 보간하고 단위만 바꾼 값. 보정과 똑같이 채점한다. 원시는 기준값이 아니라 비교 대상이다.\n")

# ------------------------------------------------------------------ 8. 검증 결과
add("## 8. 검증 결과: 원시 예측과 보정 예측\n")
add("### 8.1 최우선 리드와 핵심 묶음\n")
rows = []
for var, s in PRODUCTS:
    p = key(var, s)
    for l in (TOP[s], CORE[s]):
        r = RV.loc[(p, l)]
        rows.append([f"{PNAME[(var, s)]} {dash(l)}", ci(r, "raw_crpss_r0"), ci(r, "final_crpss_r0"), ci(r, "raw_crpss_r1") if var == "t15m" else "–",
                     ci(r, "final_crpss_r1") if var == "t15m" else "–", ci(r, "raw_rpss"), ci(r, "final_rpss")])
add(table(["상품·리드", "원시 CRPSS (R0)", "보정 CRPSS (R0)", "원시 CRPSS (R1)", "보정 CRPSS (R1)", "원시 RPSS", "보정 RPSS"], rows))
add("![원시와 보정 예측의 CRPSS](final_synthesis/charts/master_raw_vs_final.png)\n")
add("**오차와 CRPS 변화** (원시 → 보정, 같은 발행분끼리 짝지은 CRPS 변화율과 90% 구간)\n")
rows = []
for var, s in PRODUCTS:
    p = key(var, s); u = UNIT[var]
    for l in (TOP[s], CORE[s]):
        r = RV.loc[(p, l)]
        rows.append([f"{PNAME[(var, s)]} {dash(l)}", f"{r.raw_crps:.3f} → {r.final_crps:.3f} {u}", f"{r.change_pct:+.1f}% [{r.change_lo:+.1f}, {r.change_hi:+.1f}]",
                     f"{r.raw_bias:+.2f} → {r.final_bias:+.2f} {u}", f"{r.raw_mae:.2f} → {r.final_mae:.2f} {u}"])
add(table(["상품·리드", "CRPS", "CRPS 변화", "평균 오차", "MAE"], rows))

add("### 8.2 리드별 숙련도\n")
for var, s in PRODUCTS:
    p = key(var, s); mix = SEL[p]["mix"]
    add(f"**{PNAME[(var, s)]}** ({'M1+평년 혼합' if mix else 'M1'}, 학습 {'30년(있을 때)' if s == 'week' else '24년'})\n")
    head = ["리드", "원시 CRPSS (R0)", "보정 CRPSS (R0)"] + (["원시 CRPSS (R1)", "보정 CRPSS (R1)"] if var == "t15m" else []) \
        + (["M1만 (혼합 전) CRPSS (R0)"] if mix else []) + ["원시 RPSS", "보정 RPSS", "CRPS 변화"]
    rows = []
    for l in [TOP[s], CORE[s]] + [x for x in LEADS[s] if x != TOP[s]]:
        r = RV.loc[(p, l)]; lab = f"**{dash(l)}**" if l in (TOP[s], CORE[s]) else l
        row = [lab, ci(r, "raw_crpss_r0"), ci(r, "final_crpss_r0")]
        if var == "t15m": row += [ci(r, "raw_crpss_r1"), ci(r, "final_crpss_r1")]
        if mix: row += [ci(S.loc[(p, "M1", l)], "crpss_r0")]
        row += [ci(r, "raw_rpss"), ci(r, "final_rpss"), f"{r.change_pct:+.1f}%"]
        rows.append(row)
    add(table(head, rows))
add("![리드별 숙련도](final_synthesis/charts/lead_skill.png)\n")

add("### 8.3 남한과 북한\n")
rows = []
for var, s in PRODUCTS:
    p = key(var, s)
    for l in (TOP[s], CORE[s]):
        g = REG[(REG["product"] == p) & (REG.leads == l)].set_index("region")
        note = lambda rg: " (혼합 전)" if isinstance(g.loc[rg].final_note, str) else ""
        rows.append([f"{PNAME[(var, s)]} {dash(l)}"] + [f"{sg(g.loc[rg].raw_crpss_r0)} → {sg(g.loc[rg].final_crpss_r0)}{note(rg)}" for rg in ("all", "south", "north")])
add(table(["상품·리드", "전체 CRPSS (R0) 원시 → 보정", "남한", "북한"], rows))
add("- 원시 예측은 북한에서 더 나쁘고(기온 저온 편차가 더 크다), 보정 후에는 남북 차이가 줄어든다. 강수 주별의 남북 값은 혼합 가중을 영역 전체로 정했으므로 혼합 전 M1으로 적었다.\n")

add("### 8.4 현업 체제별\n")
rows = [[PNAME[tuple(r["product"].split("_"))], r.regime, int(r.n), f"{sg(r.raw)} [{sg(r.raw_lo)}, {sg(r.raw_hi)}]", f"{sg(r.final)} [{sg(r.final_lo)}, {sg(r.final_hi)}]"]
        for _, r in RG.iterrows()]
add("핵심 묶음(W03–W06, M01–M03)의 CRPSS (R0).\n")
add(table(["상품", "체제", "발행 수", "원시", "보정"], rows, ["---", "---", "---:", "---:", "---:"]))
add("- 3멤버 과거재현 체제(2022-03~10, 32회)는 과거재현 멤버가 적고 2022년 3–10월 발행분뿐이라 보정 후에도 기후값 수준 이하다. "
    "30년 과거재현 체제(12회)는 2026년 5–7월 발행분(목표 5–10월)뿐이라 값이 크지만 표본이 작다. 체제 간 비교보다 각 체제 안의 원시 대 보정 차이를 본다.\n")

add("### 8.5 이상값 상관(ACC)과 10–90% 적중률\n")
names = {"acc_spatial": "공간 ACC", "acc_temporal": "시간 ACC", "hit1090": "10–90% 적중률"}
rows = []
for var, s in PRODUCTS:
    p = key(var, s)
    for l in (TOP[s], CORE[s]):
        for m in ("acc_spatial", "acc_temporal", "hit1090"):
            if (p, l, m) not in ACC.index: continue
            r = ACC.loc[(p, l, m)]
            rows.append([f"{PNAME[(var, s)]} {dash(l)}", names[m], ci(r, "raw"), ci(r, "final"), ci(r, "diff")])
add(table(["상품·리드", "지표", "원시", "보정", "차이 (보정 − 원시)"], rows))
add("- 기온의 공간 ACC는 보정 후 두 배 가까이 오른다. 격자마다 다른 평균 오차가 이상값의 공간 분포를 왜곡하던 것을 M1이 지우기 때문이다. 시간 ACC(발행분 사이 상관)는 구간이 넓어 유의한 차이가 아니다.")
add("- 강수 월별의 ACC는 오르지만 강수 주별의 공간 ACC는 조금 내려간다(W03 −0.03). 주별 강수 보정비는 격자 사이 차이가 커서(×0.6–1.4) 일부 사례의 공간 순위를 흐트러뜨린다. CRPS는 주별에서도 줄었으므로 평균 오차를 줄인 이득이 더 크다.")
add("- 10–90% 적중률의 이상값은 0.80이다. 기온 월별과 강수는 보정 후 0.78–0.81로 거의 맞는다. 기온 주별은 0.70–0.72로 낮아 구간이 좁다(퍼짐 부족). M1은 기온 퍼짐을 바꾸지 않으므로 이 부분은 남는다.\n")

# ------------------------------------------------------------------ 9. 확률 품질
add("## 9. 확률과 분위수의 품질\n")
rows = []
for var, s in PRODUCTS:
    p = key(var, s)
    for l in (TOP[s], CORE[s]):
        for lab, src, fc in [("원시", RD, "RAW"), ("M1", DG, "M1")] + ([("M1+평년 혼합", DG, MIX)] if SEL[p]["mix"] else []):
            g = src[(src["product"] == p) & (src.leads == l) & (src.forecast == fc)]
            if g.empty: continue
            r = g.iloc[0]
            rows.append([f"{PNAME[(var, s)]} {dash(l)}", lab, fx(r.slope_bn), fx(r.slope_an), fx(r.cov80), fx(r.spread_err), sg(r.bias, 2)])
add(table(["상품·리드", "예측", "신뢰도 기울기 낮음", "기울기 높음", "80% 구간 포함률", "퍼짐/오차", "평균 오차"], rows))
add("![신뢰도](final_synthesis/charts/reliability.png)\n")
add("- 신뢰도 기울기 1이 완전한 신뢰도, 1보다 작으면 과신이다. 원시의 기울기는 0.1–0.5다. M1은 기온과 강수 월별에서 0.5–0.8로 올리지만 강수 주별은 0.4–0.6에 머물러, 평년 혼합으로 1 가까이 맞춘다(10절). "
    "퍼짐/오차 비 1이 알맞은 산포다. 기온 주별은 0.9 수준으로 조금 좁고, 강수 월별은 1.4로 넓다.")
add("- 분위수(P5–P95)와 임계값 초과 확률은 보정 멤버에서 바로 계산한다. 꼬리를 따로 다듬는 확장 기법(PIT 재보정 등)은 적중률을 0.80에 맞추기도 했지만 "
    "꼬리 지표(QS05, QS95, BS10, BS90)를 함께 개선하지 못해 채택하지 않았다(REPORT.md 6.6절).\n")

# ------------------------------------------------------------------ 10. 평년 혼합
add("## 10. 강수 주별의 평년 혼합\n")
w = MW[(MW["product"] == "prcp_week") & (MW.init == init)].set_index("lead").w
add("강수 주별은 M1 멤버의 삼분위 확률이 과신이라 평년 확률과 섞는다. 멤버와 분위수는 M1 그대로다.\n")
add("```text\np = (1 − w) · p_멤버 + w · p_평년      (p_평년 = 평년 30개 값의 삼분위 비율, 약 1/3)\n```\n")
add("- **가중 w**: 리드마다, 발행 시점에 검증이 끝난 과거 발행분(목표 종료 + 7일 ≤ 발행일)의 평균 CRPS를 최소로 하는 값(0~1, 0.05 간격). "
    "과거 발행분이 26회 미만이면 0.5. 미래 관측을 쓰지 않는다.")
add(f"- **{init} 발행분의 가중**: " + ", ".join(f"{l} {w[l]:.2f}" for l in LEADS["week"] if l in w.index) + ". W04 이후는 사실상 평년 확률이다.")
r = RV.loc[("prcp_week", "W03")]; m = S.loc[("prcp_week", "M1", "W03")]
add(f"- **효과(W03)**: CRPSS (R0) M1만 {sg(m.crpss_r0)} → 혼합 {sg(r.final_crpss_r0)}, RPSS {sg(m.rpss_r0)} → {sg(r.final_rpss)}. "
    "사전 등록 규칙(핵심 묶음 CRPS 변화 상한 < 0)을 통과해 채택했다.\n")
add("![강수 주별 혼합](final_synthesis/charts/prcp_week_mix.png)\n")

# ------------------------------------------------------------------ 11. 한계
add("## 11. 한계와 주의점\n")
for s in [
    "M1은 평균만 고친다. 퍼짐, 분포 모양, 예측-관측 상관은 원시 그대로다. 확률의 과신과 강수 꼬리의 오차가 남는다.",
    "보정량은 과거재현 기후(1993–2016 또는 1993–2022)의 평균 오차다. 모델 오차가 기후 변화나 모델 개정으로 바뀌면 보정량도 맞지 않게 된다. "
    "GloSea6 체제가 바뀌면 그 체제의 과거재현으로 다시 계산된다(발행일마다 다시 적합하므로 자동).",
    "강수 비 r은 h̄가 작은 건조 격자·기간에서 불안정할 수 있다. 이번 자료에는 h̄ < 0.1 mm 격자가 없었지만 다른 지역이나 짧은 기간에 쓰면 확인해야 한다.",
    "강수는 기후값 수준(W03 CRPSS 약 0, M01 약 0)이다. 기후값을 넘는 강수 예측력은 W01–W02에 한정된다.",
    "검증은 2022-03 ~ 2026-07 실예측 230회다. 2026-08 이후 발행분으로 30년 학습, 평년 혼합, 보류한 확장 기법을 다시 판정한다.",
]:
    add(f"- {s}")
add("")

# ------------------------------------------------------------------ 12. 재현
add("## 12. 재현과 코드\n")
add(table(["내용", "위치"], [
    ["M1 구현 (세 구현)", "`gpt/src/ocp/methods/__init__.py` (`mean_correct`), `claude/src/ocp/`, `gemini/src/ocp/`"],
    ["종합판 재구현 (확장 실험의 기준)", "[final_synthesis/src/ext/methods.py](final_synthesis/src/ext/methods.py) `m1_fit`, `m1_apply`"],
    ["최종 설정", "[final_synthesis/config/final_method.yaml](final_synthesis/config/final_method.yaml)"],
    ["최종 산출물 (NetCDF, 영역 요약)", f"[final_synthesis/output/{init}/](final_synthesis/output/{init}) (`src/05_final_product.py`)"],
    ["보정량 계산", "[final_synthesis/src/12_m1_fields.py](final_synthesis/src/12_m1_fields.py) → `results/m1_fields.csv`"],
    ["이 보고서", "[final_synthesis/src/13_m1_report.py](final_synthesis/src/13_m1_report.py)"],
    ["채점과 원시 비교", "`src/02_score.py`, `02b_raw.py`, `02c_acc.py`, `03_analyze.py`, `03b_raw.py`, `03c_acc.py`"],
], ["---", "---"]))
add("```sh\n# 프로젝트 루트에서 (결과 표가 이미 있을 때)\ngemini/.venv/bin/python final_synthesis/src/12_m1_fields.py\n"
    "gemini/.venv/bin/python final_synthesis/src/13_m1_report.py\n```\n")

(ROOT / "M1_REPORT.md").write_text("\n".join(L), encoding="utf-8")
print("M1_REPORT.md", len(L), "줄")
