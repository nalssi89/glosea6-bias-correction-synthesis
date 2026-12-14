"""최종 보고서(README.md)를 결과 표에서 만든다. 사용 (프로젝트 루트에서):  python final_synthesis/src/06_report.py

최종 설정(학습 연수, 평년 혼합)은 config/final_method.yaml에서 읽는다. 판정 문구는 results/decisions.csv의 rule_outcome, adopted를 따른다.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth import CASES, CORE, FS, GROUPS, LEADS, PNAME, PRODUCTS, TOP, selection  # noqa: E402

R = FS / "results"
S = pd.read_csv(R / "lead_skill.csv").set_index(["product", "forecast", "leads"])
D = pd.read_csv(R / "decisions.csv"); A = pd.read_csv(R / "agreement.csv"); G = pd.read_csv(R / "diagnostics.csv").set_index(["product", "forecast", "leads"])
RG = pd.read_csv(R / "regimes.csv"); SE = pd.read_csv(R / "sensitivity.csv"); C = pd.read_csv(R / "candidates.csv"); W = pd.read_csv(R / "mix_weights.csv")
SEL = selection()
MIXNAME = "M1+기후값 혼합"; MIXED = {p for p, v in SEL.items() if v["mix"]}
TRAIN = {p: f"{v['years']}년" for p, v in SEL.items()}
REP = "달력 월 균형, 블록 8, 뽑힌 횟수 보존"
MOBILE = ("헤드리스 Chrome에서 화면 폭 390px과 360px(휴대전화 에뮬레이션), 1280px로 열어 확인했다. 스크립트 오류와 가로 넘침이 없고, 판정·기법·신뢰도·지도·영역 전환 59회가 모두 반영됐다. 범례는 줄을 바꿔 겹치지 않는다. 좁은 화면에서는 전환 버튼을 키우고(높이 38px), 표는 첫 열을 고정해 옆으로 밀어 보게 했으며, 혼합 가중 그림도 옆으로 밀어 보게 했다. 실제 기기에서는 확인하지 않았다")
pn = lambda p: PNAME[tuple(p.split("_"))]
sg = lambda x, n=3: "–" if pd.isna(x) else f"{x:+.{n}f}"
ci = lambda r, k, n=3: "–" if pd.isna(r[k]) else f"{r[k]:+.{n}f} [{r[k + '_lo']:+.{n}f}, {r[k + '_hi']:+.{n}f}]"
pc = lambda r, n=1: f"{r['rel_pct']:+.{n}f}% [{r['lo']:+.{n}f}, {r['hi']:+.{n}f}]"
pcr = lambda r, n=1: f"[{r['lo_rep']:+.{n}f}, {r['hi_rep']:+.{n}f}]"
yes = lambda x: str(x) == "True"
sens = lambda p_, fc, g, setting=REP: SE[(SE["product"] == p_) & (SE["forecast"] == fc) & (SE["leads"] == g) & (SE["setting"] == setting)].iloc[0]
si = lambda r: f"[{r['lo']:+.3f}, {r['hi']:+.3f}]"
above = lambda lo: "0보다 위다" if lo > 0 else "0을 포함한다"
pv = lambda x: "<0.001" if x < 0.001 else f"{x:.3f}"
dd = lambda x: "0" if x < 5e-7 else f"{x:.5f}".rstrip("0")
final = lambda p: MIXNAME if p in MIXED else "M1"


def table(head, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(head) - 1)
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join(align) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def dec(tag, prod, leads):
    return D[(D["decision"] == tag) & (D["product"] == prod) & (D["leads"] == leads)].iloc[0]


L = []
add = L.append
t3, tm = S.loc[("t15m_week", "M1", "W03")], S.loc[("t15m_mon", "M1", "M01")]
p3m, p3 = S.loc[("prcp_week", MIXNAME, "W03")], S.loc[("prcp_week", "M1", "W03")]
pcore = S.loc[("prcp_week", "M1", "W03-W06")]; pm = S.loc[("prcp_mon", "M1", "M01")]
wl = W[(W["product"] == "prcp_week") & (W["init"] == W["init"].max())].set_index("lead")["w"]
nbetter = int((C["hi"] < 0).sum()); ncomp = len(C)
pwk = lambda fc, l: S.loc[("prcp_week", fc, l)]; pcm = pwk(MIXNAME, "W03-W06")
pos = [l for l in LEADS["week"] if pwk(MIXNAME, l)["crpss_r0_lo"] > 0]; neg = [l for l in LEADS["week"] if pwk(MIXNAME, l)["crpss_r0_hi"] < 0]
t3r, tmr, t3c, tmc = sens("t15m_week", "M1", "W03"), sens("t15m_mon", "M1", "M01"), sens("t15m_week", "M1", "W03-W06"), sens("t15m_mon", "M1", "M01-M03")
cu_t, cu_c, cu_12 = (dec("cumulative_prcp_week", "prcp_week", g) for g in ("W03", "W03-W06", "W01-W02"))
cam_t, cam = (dec("cumulative_after_mix[참고]", "prcp_week", g) for g in ("W03", "W03-W06"))
cmx = dec("clim_mix[누적 적합 위, 참고]", "prcp_week", "W03-W06")
init = sorted(d for d in os.listdir(FS / "output") if d.isdigit() and len(d) == 8)[-1]
E = pd.read_csv(FS / "output" / init / "area_summary.csv", dtype={"valid_start": str, "valid_end": str}); MAN = json.loads((FS / "output" / init / "run_manifest.json").read_text())
maxd = A[A["check"].str.contains("대 claude_m1")].groupby(A["product"].str.split("_").str[0])["max_abs_diff"].max()

add("# GloSea6 한반도 편의보정: 세 구현(Claude·Gemini·GPT) 종합 최종 결과\n")
add("2026-12-13 작성. 실예측 230회(2022-03-07 ~ 2026-07-27 발행)를 ERA5(KST, 0.25°, 육상 403격자)로 검증했다. "
    "같은 날 [완결성 점검](../completion_audit/README.md)의 지적을 반영해 고쳤다(14절).\n")
add("## 1. 결론\n")
add("**네 상품 모두 M1(평균편차 보정, k=0)을 적용한다. 강수 주별만 삼분위 확률을 평년 확률과 섞어 낸다.**\n")
add(table(["상품", "기법", "학습 기간", "확률 산출", "최우선 리드의 숙련도 (CRPSS, 90% 구간)"], [
    ["기온 주별", "M1", "1993–2022 (30년 과거재현이 없는 발행분은 1993–2016)", "멤버 비율", f"W03: 추세 기후값 대비 {ci(t3, 'crpss_r1')}"],
    ["기온 월별", "M1", "1993–2016", "멤버 비율", f"M01: 추세 기후값 대비 {ci(tm, 'crpss_r1')}"],
    ["강수 주별", "M1", "1993–2022 (없으면 1993–2016)", "멤버 비율과 평년 확률의 혼합", f"W03: 기후값 대비 {ci(p3m, 'crpss_r0')}"],
    ["강수 월별", "M1", "1993–2016", "멤버 비율", f"M01: 기후값 대비 {ci(pm, 'crpss_r0')}"]], ["---", "---", "---", "---", "---"]))
add("")
add(f"- **세 구현의 M1 산출은 같다.** 같은 설정에서 발행분·리드별 공정 CRPS의 차이가 기온 {dd(maxd['t15m'])} ℃, 강수 {dd(maxd['prcp'])} mm 이하다(4절).")
add(f"- **기온은 W03과 M01에서 추세 기후값보다 유의하게 좋다.** 고정 기후값(1991–2020) 대비 CRPSS는 W03 {sg(t3['crpss_r0'])}, M01 {sg(tm['crpss_r0'])}이고, "
    f"온난화 추세를 반영한 기후값 대비로는 {sg(t3['crpss_r1'])}, {sg(tm['crpss_r1'])}이다. W04 이후와 M02 이후는 추세 기후값 대비 구간에 0이 들어간다(5절). "
    f"재표집에서 뽑힌 횟수를 보존해도 W03 {si(t3r)}과 M01 {si(tmr)}의 구간은 {above(min(t3r['lo'], tmr['lo']))}. "
    f"묶음은 그 방식에서 W03–W06 {si(t3c)}, M01–M03 {si(tmc)}로 구간이 {above(min(t3c['lo'], tmc['lo']))}. 묶음의 개선은 최우선 리드만큼 확실하지 않다(10절).")
add(f"- **강수 주별은 CRPSS로 보면 {'·'.join(pos)}에서만 기후값보다 좋다.** 평년 혼합 후 CRPSS는 " + ", ".join(f"{l} {sg(pwk(MIXNAME, l)['crpss_r0'])}" for l in pos) +
    f"이고 이 리드들만 90% 구간이 0보다 위다. W03은 CRPSS {ci(p3m, 'crpss_r0')}로 기후값과 구별되지 않는다. "
    f"삼분위 확률만 채점하는 RPSS로는 W03이 {ci(p3m, 'rpss_r0')}로 구간이 {above(p3m['rpss_r0_lo'])}. 강수의 예측 기술은 지표와 리드를 함께 적어야 한다(5절).")
add(f"- **M1만 쓰면 강수 주별 W03–W06은 기후값보다 나쁘다**({ci(pcore, 'crpss_r0')}). 평년 확률과 섞으면 W03–W06 묶음은 기후값과 구별되지 않는다({ci(pcm, 'crpss_r0')}). "
    + (f"다만 {'·'.join(neg)}은 혼합 후에도 " + ", ".join(ci(pwk(MIXNAME, l), 'crpss_r0') for l in neg) + "로 기후값보다 조금 나쁘다. 혼합이 모든 리드에서 기후값 수준을 보장하지는 않는다. " if neg else "")
    + f"최근 발행분의 평년 가중은 W03 {wl['W03']:.2f}, W04–W08 {wl[['W04', 'W05', 'W06', 'W07', 'W08']].min():.2f}~{wl[['W04', 'W05', 'W06', 'W07', 'W08']].max():.2f}이다.")
add(f"- **강수 월별은 기후값과 차이가 없다**(M01 {ci(pm, 'crpss_r0')}). M1을 내되 평년 예측을 함께 제시한다.")
add(f"- **M1보다 유의하게 좋은 기법은 없다.** 세 구현이 저장한 다른 기법 {C['method'].nunique()}종의 비교 {ncomp}건 중 같은 채점 조건에서 M1보다 유의하게 좋은 것은 {nbetter}건이다(7절).")
add(f"- **강수 주별 누적 학습은 규칙의 조건을 통과했지만 설정에 넣지 않았다.** 실제 누적 적합의 CRPS는 W03–W06에서 고정 적합보다 낮다({pc(cu_c, 2)}). "
    f"효과가 작고 Holm 보정 p가 {cu_c['p_holm']:.2f}이며, 평년 혼합 뒤에는 고정 적합과의 차이가 {pc(cam, 3)}로 불확실하다. 새 발행분으로 다시 판정한다(6절).")
add("- **영역 확률은 멤버별 영역평균으로 계산한다.** 격자 확률을 평균한 값과 다르고, 가장 큰 범주가 바뀌는 리드가 있다(11절).")
add("- **이 결과는 사후 분석이다.** 같은 230회가 이미 여러 번 비교에 쓰였다. 2026-08 이후 발행분으로 다시 확인해야 한다. 그때까지 운영 인수는 보류한다(12절).\n")
add("설정 파일은 [config/final_method.yaml](config/final_method.yaml), 평가 규칙은 [config/evaluation_rule.yaml](config/evaluation_rule.yaml)이다.\n")

add("## 2. 두 버전의 문제와 이 종합판의 처리\n")
add(table(["문제", "어느 버전", "종합판의 처리"], [
    ["기법마다 채점 조건이 달랐다. 무작위 멤버(M1)는 표본 잡음만큼 불리했다", "현재(실험 B), 지난주(B1 대 회귀)", "예측과 기준 모두 공정 CRPS로 채점. 분포형 기법의 저장 점수는 M1의 공정 CRPS와 비교"],
    ["기준 기후값이 약했다 (30개 값을 그대로 채점)", "현재", "기준도 공정 CRPS로 채점. 기준 CRPS가 2~3% 낮아져 숙련도가 그만큼 엄격해진다"],
    ["추세 기준이 약했다. 강수의 추세 기준 숙련도는 의미가 없었다", "현재", "지난주의 추세 기후값 방식을 발행 시점에 얻을 수 있는 관측만으로 다시 구현(R1). 기온에만 적용"],
    ["달력 월 균형이 없었다", "지난주", "달력 월 균형 집계. 단순 평균은 민감도로 확인"],
    ["신뢰구간이 좁았다 (발행 연월 블록, 발행 1회 블록)", "지난주, 현재(Claude)", "발행 8회 순환 블록. 4회와 13회로 민감도 확인"],
    ["검증 기간에서 기법을 골랐고 사전 등록이 약했다", "둘 다", "규칙을 채점 전에 파일로 고정. 기준은 세 구현 공통 M1, 판정은 네 가지뿐. 사후 분석임을 밝힘"],
    ["사전 기준을 통과하지 못한 기법을 권고했다", "지난주", "규칙을 통과한 변경만 채택"],
    ["운영 설정이 구현마다 달랐다 (k, 학습 연수, 누적 학습)", "현재", "세 구현의 운영 산출을 같은 채점기로 직접 비교해 하나로 정함(6절). 누적 학습은 어느 운영 명령에도 없어 Gemini의 실험 C 경로로 따로 계산"],
    ["확률 예보의 신뢰도가 선정에 없었다", "현재", "신뢰도 기울기와 80% 구간 포함률을 리드별로 보고하고, 평년과의 혼합을 판정(8절)"],
    ["강수 W03 이후에 기후값보다 나쁜 예측을 그대로 냈다", "현재 (지난주는 50:50 고정 혼합)", "과거 발행분으로 정한 가중으로 평년 확률과 혼합"],
    ["교차검증과 실시간의 계산식·앙상블 크기가 달랐다", "둘 다", "판정은 실예측 230회만으로 함. 과거재현은 M1의 편차 계산에만 씀"],
    ["관측 평년 연도 오류", "지난주 (정정됨)", "공통 채점기가 세 구현의 저장 평년 점수를 그대로 재현하는지 대조(차이 0)"]], ["---", "---", "---"]))
add("")
add("추세를 보존하는 회귀(지난주의 `regM` 방식)는 넣지 않았다. 세 구현 어디에도 없는 기법이고, 지난주 결과에서 M1 대비 우위(주별 +1.9%, 월별 +2.9%)가 "
    "멤버 표본 잡음 크기(1.4~1.8%)와 비슷했다. M1은 모형의 온난화를 그대로 유지하므로 추세 손실 문제가 없다.\n")

add("## 3. 방법\n")
add("- **예측**: 각 구현의 운영 명령(`ocp-correct`)을 230회 발행분에 실행해 0.25° 격자의 보정 멤버를 얻었다. 구현 폴더는 바꾸지 않았다.")
add("  - 기준 묶음: 세 구현 모두 M1, k=0, 학습 1993–2016.")
add("  - 운영 묶음: 각 구현의 운영 설정. Claude는 강수 주별 k=1, Gemini는 30년 학습, GPT는 30년 학습(기온 월별만 24년). "
    "Gemini 설정에는 강수 주별 누적 학습이 켜져 있지만 운영 명령이 이 옵션을 읽지 않는다. 따라서 Gemini 운영 묶음은 고정 적합이다.")
add("- **누적 학습**: Gemini의 실험 C 경로(`runner.evaluate_exp_b`, `cumulative_equal`)로 같은 230회를 고정 적합과 누적 적합으로 각각 계산했다"
    "([src/01b_cumulative.py](src/01b_cumulative.py)). 누적 적합은 목표 종료 + 7일이 발행일보다 앞선 과거 발행분 중 같은 리드, 같은 달력 월의 사례를 연도별로 묶어 학습에 더한다. "
    "학습 연수는 최종 설정과 같이 앞 218회 24년, 뒤 12회 30년이다. 30년 구간에서는 2022년 사례를 빼 이중 학습을 막는다. "
    f"이 경로의 고정 적합은 운영 명령의 산출과 발행분·리드별 CRPS 차이가 {dd(A[A['check'].str.contains('실험 C')]['max_abs_diff'].max())} mm 이하로 같다.")
add("- **채점**: 한 채점기([src/02_score.py](src/02_score.py))가 모든 묶음을 같은 관측, 같은 기준값, 같은 점수식으로 채점한다.")
add("- **기준 R0**: 1991–2020 같은 달력 구간의 30개 값. 세 구현과 같은 정의이고 공정 CRPS로 채점한다.")
add("- **기준 R1** (기온): R0 표본에서 추세를 빼고 목표 시점의 추세값을 더한다. 추세는 육상 평균 월 편차의 연중 공통 선형 추세이고, 발행일 7일 전까지 끝난 달만 쓴다.")
add("- **집계**: 리드별로 달력 월 균형 평균(목표 시작월별 평균의 12개월 평균). 묶음은 W03–W06, M01–M03.")
add("- **구간**: 쌍대 순환 블록 부트스트랩(발행 8회 블록, 2,000회), 90% 구간. 재표집한 발행분은 같은 목표 기간끼리 먼저 평균한다. "
    "그래서 한 목표 기간이 여러 번 뽑혀도 한 번만 반영되고, 구간이 통상의 부트스트랩보다 좁다. 뽑힌 횟수를 보존한 구간을 6절과 10절에 함께 적는다.")
add("- **판정 규칙**: 설정을 바꾸려면 핵심 묶음에서 기준보다 유의하게 좋고(구간 상한 < 0), W03 또는 M01에서 나쁘지 않아야 한다(구간 상한 < +2%).\n")

add("## 4. 세 구현의 일치\n")
rows = []
for p_ in ["t15m_week", "t15m_mon", "prcp_week", "prcp_mon"]:
    a = A[A["product"] == p_]
    g = lambda key: a[a["check"].str.contains(key)]["max_abs_diff"].max()
    rows.append([pn(p_), dd(g('대 claude_m1')), dd(g('30년 학습')), dd(g('저장 CRPS')), dd(g('저장 공정')), dd(g('저장 평년'))])
add(table(["상품", "기준 묶음: 구현 간 차이", "30년 학습 묶음: 구현 간 차이", "저장 CRPS 대 재채점", "Claude 저장 공정 CRPS 대 재채점", "저장 평년 CRPS 대 재채점"], rows))
add("")
add("- 값은 발행분·리드별 영역 평균 CRPS 차이의 최댓값이다(기온 ℃, 강수 mm). 저장 점수는 소수 4~6자리로 반올림돼 있다.")
add("- 세 구현은 독립적으로 작성됐지만 같은 설정에서는 같은 보정장을 낸다. 따라서 어느 구현을 써도 된다.")
add("- 전체 표: [results/agreement.csv](results/agreement.csv)\n")

add("## 5. 최종 설정의 리드별 숙련도\n")
add("![리드별 숙련도](charts/lead_skill.png)\n")
for v, s in PRODUCTS:
    p_ = f"{v}_{s}"; fc = final(p_)
    add(f"### {PNAME[(v, s)]} ({fc}, 학습 {TRAIN[p_]})\n")
    order = [TOP[s], CORE[s]] + [l for l in LEADS[s] if l != TOP[s]]
    if v == "t15m":
        head = ["리드", "CRPS (℃)", "CRPSS: 고정 기후값 R0", "CRPSS: 추세 기후값 R1", "RPSS"]
        rows = [[f"**{l}**" if l == TOP[s] else l, f"{S.loc[(p_, fc, l)]['crps']:.3f}", ci(S.loc[(p_, fc, l)], "crpss_r0"), ci(S.loc[(p_, fc, l)], "crpss_r1"),
                 ci(S.loc[(p_, fc, l)], "rpss_r0")] for l in order]
    else:
        head = ["리드", "CRPS (mm)", "CRPSS: 기후값 R0", "RPSS", "M1만 썼을 때 CRPSS"]
        rows = [[f"**{l}**" if l == TOP[s] else l, f"{S.loc[(p_, fc, l)]['crps']:.2f}", ci(S.loc[(p_, fc, l)], "crpss_r0"), ci(S.loc[(p_, fc, l)], "rpss_r0"),
                 ci(S.loc[(p_, "M1", l)], "crpss_r0")] for l in order]
    add(table(head, rows)); add("")
add("![기온 주별의 기준별 숙련도](charts/t15m_week_reference.png)\n")
add("![강수 주별의 M1과 최종 예측](charts/prcp_week_mix.png)\n")
add("- 기온의 RPSS는 고정 기후값의 삼분위 확률 대비다.")
add("- 추세 기후값 R1은 고정 기후값 R0보다 CRPS가 주별 12%, 월별 26% 낮다. 기온 숙련도의 큰 부분이 온난화 수준 차이에서 나온다는 뜻이다.")
add("- 전체 표: [results/lead_skill.csv](results/lead_skill.csv), 발행분별 점수: [results/final_cases.csv.gz](results/final_cases.csv.gz)\n")
RV = pd.read_csv(R / "raw_vs_final.csv").set_index(["product", "leads"])
add("### 원시 예측(RAW) 대비\n")
add("원시 예측은 GloSea6 실예측 멤버를 403격자로 쌍선형 보간만 한 것이다(Gemini P0 산출, [src/02b_raw.py](src/02b_raw.py)). 같은 채점기로 채점했고 집계와 구간은 위와 같다([src/03b_raw.py](src/03b_raw.py)). "
    "변화율은 최종 설정의 CRPS를 원시 예측과 비교한 값이고 음수가 개선이다.\n")
rows = []
for v, s_ in PRODUCTS:
    p_ = f"{v}_{s_}"
    for l in (TOP[s_], CORE[s_]):
        r = RV.loc[(p_, l)]
        rows.append([f"{PNAME[(v, s_)]} {l.replace('-', '–')}", ci(r, "raw_crpss_r0"), ci(r, "final_crpss_r0"), ci(r, "raw_rpss"), ci(r, "final_rpss"),
                     f"{r['change_pct']:+.1f}% [{r['change_lo']:+.1f}, {r['change_hi']:+.1f}]", f"{r['raw_bias']:+.2f} → {r['final_bias']:+.2f}"])
add(table(["상품·리드", "CRPSS 원시", "CRPSS 보정", "RPSS 원시", "RPSS 보정", "CRPS 변화율", "평균 오차 원시 → 보정"], rows)); add("")
add("- 원시 예측은 네 상품 모두 고정 기후값보다 나쁘다. 원시 기온은 W03 이후 리드와 월별 리드에서 영역 평균 0.75–0.94 ℃ 차갑다. 퍼짐/오차 비는 기온 0.55–0.77로 과소산포, 강수 1.06–1.19로 과대산포다.")
add("- 보정은 모든 리드와 묶음에서 CRPS를 유의하게 줄인다. 전체 표: [results/raw_vs_final.csv](results/raw_vs_final.csv), 영역·구간·월별 오차: `results/raw_regions.csv`, `raw_regimes.csv`, `raw_bias_month.csv`, `raw_diagnostics.csv`\n")

add("## 6. 설정 판정\n")
rows = []; robust = []


def verdict(tag, c_):
    """판정 문구. rule_outcome은 규칙이 가리키는 값, adopted는 config/final_method.yaml에 넣은 값이다."""
    rule, adopted = yes(c_["rule_outcome"]), yes(c_["adopted"])
    if tag == "train30": return "30년 (차이가 유의하지 않음)" if adopted else "24년 (30년이 유의하게 나쁨)"
    if rule and not adopted: return "조건 통과, 보류 (효과가 작고 혼합 뒤 차이가 불확실)"
    if tag == "k1_prcp_week" and not adopted: return "미채택 (핵심 리드에서 유의하지 않음)"
    return "채택" if adopted else "미채택"


for tag, p_, label in [("k1_prcp_week", "prcp_week", "강수 주별 k=1 (Claude 운영)"), ("cumulative_prcp_week", "prcp_week", "강수 주별 누적 학습 (Gemini 실험 C 경로)")] + \
        [("train30", p_, f"{pn(p_)} 30년 학습") for p_ in TRAIN] + [("clim_mix", p_, f"{pn(p_)} 기후값 혼합") for p_ in TRAIN]:
    s = p_.split("_")[1]; t, c_ = dec(tag, p_, TOP[s]), dec(tag, p_, CORE[s]); n = 2 if tag == "cumulative_prcp_week" else 1
    rows.append([label, f"{TOP[s]} {pc(t, n)}", f"{CORE[s]} {pc(c_, n)}", pcr(c_, n), pv(c_['p']), pv(c_['p_holm']), verdict(tag, c_)])
    robust.append((c_["hi"] < 0) == (c_["hi_rep"] < 0) and (c_["lo"] > 0) == (c_["lo_rep"] > 0) and (t["hi"] < 2) == (t["hi_rep"] < 2))
add(table(["변경", "최우선 리드", "핵심 묶음", "핵심 묶음, 뽑힌 횟수 보존", "p", "Holm p", "판정"], rows, ["---", "---", "---", "---", "---:", "---:", "---"]))
add("")
add("값은 기준 대비 공정 CRPS의 변화율이고 음수가 개선이다. 넷째 열은 재표집에서 뽑힌 횟수를 보존했을 때의 90% 구간이다. "
    + ("이 구간으로 바꿔도 열 가지 판정의 결론은 같다.\n" if all(robust) else f"이 구간으로 바꾸면 결론이 달라지는 판정이 {len(robust) - sum(robust)}건 있다.\n"))
k12 = dec("k1_prcp_week", "prcp_week", "W01-W02"); km = dec("k1_prcp_week[main]", "prcp_week", "W03-W06"); ke = dec("k1_prcp_week[ext]", "prcp_week", "W03-W06")
add(f"- **k=1**: W01–W02에서는 유의하게 좋다({pc(k12)}). 핵심 리드에서는 본 구간(186회) {pc(km)}로 효과가 없고, 30년 구간(12회) {pc(ke)}에서만 좋다. "
    "W01–W02는 참고 리드이므로 규칙대로 k=0을 유지한다. W01–W02를 중시한다면 k=1을 써도 핵심 리드에 손해는 없다.")
cre = {reg: dec(f"cumulative_prcp_week[{reg}]", "prcp_week", "W03-W06") for reg in ("early", "main", "ext")}
w03 = re.search(r"W03 ([0-9.]+)→([0-9.]+)", cam["note"]).groups()
add("- **누적 학습**: 이전 판은 Gemini 운영 산출과 GPT 운영 산출이 같다는 이유로 ‘산출이 같음’이라고 적었다. 이는 누적 학습의 효과가 아니었다. "
    "Gemini 운영 명령이 `use_cumulative`를 읽지 않아 두 산출이 모두 고정 적합이었기 때문이다. 실험 C 경로로 다시 계산한 결과는 다음과 같다.")
add(f"  - 누적 적합의 CRPS는 고정 적합보다 낮다. 차이는 W03 {pc(cu_t, 2)}, W03–W06 {pc(cu_c, 2)}, W01–W02 {pc(cu_12, 2)}이다. "
    f"구간별 W03–W06은 3멤버 구간 {pc(cre['early'], 2)}, 본 구간 {pc(cre['main'], 2)}, 30년 구간 {pc(cre['ext'], 2)}이다. "
    f"규칙의 두 조건(핵심 묶음 상한 < 0, W03 상한 < +2%)을 통과하고, 뽑힌 횟수를 보존한 구간 {pcr(cu_c, 2)}도 0보다 아래다.")
add(f"  - 그래도 설정에는 넣지 않았다. 규칙에서 벗어난 결정이므로 사유를 적는다. 첫째, 효과가 CRPS의 {abs(cu_c['rel_pct']):.1f}%이고 Holm 보정 p가 {cu_c['p_holm']:.3f}이다. "
    f"둘째, 평년 혼합을 얹은 최종 상품끼리 비교하면 W03–W06의 차이가 {pc(cam, 3)}로 0을 포함한다(W03은 {pc(cam_t, 3)}). "
    f"누적 적합에서는 혼합 가중이 조금 낮아질 뿐이다(마지막 발행분 W03 {w03[0]} → {w03[1]}). "
    "셋째, 세 구현 어느 운영 명령도 누적 학습을 지원하지 않는다. 넣으면 4절의 ‘어느 구현으로 실행해도 같다’는 확인을 쓸 수 없다.")
add(f"  - 누적 적합 위에 평년 혼합을 얹어도 혼합은 조건을 통과한다({pc(cmx, 2)}). 누적 학습은 2026-08 이후 발행분으로 다시 판정한다.")
t30 = {p_: D[(D["decision"] == "train30") & (D["product"] == p_)]["note"].iloc[0].split("발행분 ")[-1] for p_ in TRAIN}
add(f"- **30년 학습**: 근거가 30년 과거재현이 있는 12회(2026-05-11 ~ 07-27 발행)뿐이다. 핵심 리드 평균이 30년 학습에서 더 나쁜 발행분은 "
    f"기온 주별 {t30['t15m_week']}, 기온 월별 {t30['t15m_mon']}, 강수 주별 {t30['prcp_week']}, 강수 월별 {t30['prcp_mon']}회다. "
    "월별 두 상품은 유의하게 나빠서 24년을 유지하고, 주별 두 상품은 유의하지 않아 계획서 기본값(30년)을 따른다. "
    f"다만 기온 주별 W03은 30년 학습이 점 추정으로 더 나쁘다({pc(dec('train30', 't15m_week', 'W03'))}). 구간이 0을 포함해 규칙상 30년이지만, 네 판정 중 근거가 가장 약하다.")
add("- **기후값 혼합**: 네 상품 중 강수 주별만 규칙을 통과한다. 다중 비교를 보정하면 p = "
    f"{dec('clim_mix', 'prcp_week', 'W03-W06')['p_holm']:.2f}이므로 확정적인 결과는 아니다. 기온은 CRPS가 나아지지 않아 채택하지 않았다.")
add("- 전체 표: [results/decisions.csv](results/decisions.csv), 혼합 가중: [results/mix_weights.csv](results/mix_weights.csv)\n")

add("## 7. 세 구현의 다른 기법\n")
add("세 구현이 실험 B에서 저장한 기법별 점수를 M1과 같은 조건으로 다시 비교했다.\n")
ctype = C.groupby(["model", "type"])["method"].nunique()
add("- GPT와 Gemini의 멤버형(M2~M6)은 같은 구현의 M1과 멤버 그대로 채점한 값끼리 비교했다.")
add("- GPT와 Gemini의 분포형(M7, M8, M10)은 분위수에 멤버를 놓아 표본 잡음이 없으므로 M1의 공정 CRPS와 비교했다.")
add("- Claude는 저장 점수가 이미 잡음을 뺀 값이다. 멤버형(M1 창, M2~M5)은 공정 CRPS, 분포형(M6, M7, M8, M10)은 연속 CRPS다. 둘 다 Claude M1의 저장 공정 CRPS와 비교했다. "
    f"Claude의 M6(분위수 델타 사상)은 분포형이다. 이전 판은 M6 계열 {int((C['model'].eq('Claude') & C['method'].str.match('M6')).sum())}건을 멤버형으로 잘못 적었다. 비교한 수치는 그대로다.")
add(f"- 유형별 설정 수: Claude 멤버형 {ctype[('Claude', '멤버형')]}종·분포형 {ctype[('Claude', '분포형')]}종, GPT {ctype[('GPT', '멤버형')]}·{ctype[('GPT', '분포형')]}, "
    f"Gemini {ctype[('Gemini', '멤버형')]}·{ctype[('Gemini', '분포형')]}.\n")
rows = []
for v, s in PRODUCTS:
    p_ = f"{v}_{s}"
    for g in (TOP[s], CORE[s]):
        c_ = C[(C["product"] == p_) & (C["leads"] == g)]; b = c_.nsmallest(1, "rel_pct").iloc[0]
        rows.append([PNAME[(v, s)], g, len(c_), int((c_["hi"] < 0).sum()), int((c_["lo"] > 0).sum()), f"{b['model']} `{b['method']}` {pc(b)}"])
add(table(["상품", "리드", "비교 수", "M1보다 유의하게 좋음", "유의하게 나쁨", "가장 좋은 설정 (M1 대비 CRPS 변화율)"], rows, ["---", "---", "---:", "---:", "---:", "---"]))
add("")
add("- 이전 문서에서 강수 주별 W03–W08에 권고했던 M7 회귀는 같은 조건에서 M1과 차이가 없다.")
add("- 전체 표: [results/candidates.csv](results/candidates.csv)\n")

add("## 8. 확률 예보의 신뢰도\n")
add("![신뢰도](charts/reliability.png)\n")
rows = []
for v, s in PRODUCTS:
    p_ = f"{v}_{s}"
    for g in (TOP[s], CORE[s]):
        for fc in ("M1", MIXNAME):
            d = G.loc[(p_, fc, g)]
            rows.append([PNAME[(v, s)], g, fc + (" (최종)" if fc == final(p_) else ""), f"{d['slope_bn']:.2f}", f"{d['slope_an']:.2f}", f"{d['cov80']:.2f}",
                         "–" if pd.isna(d["spread_err"]) else f"{d['spread_err']:.2f}", f"{d['bias']:+.2f}"])
add(table(["상품", "리드", "예측", "기울기: 낮음", "기울기: 높음", "80% 구간 포함률", "퍼짐/오차", "평균 오차"], rows, ["---", "---", "---", "---:", "---:", "---:", "---:", "---:"]))
add("")
add("- 신뢰도 기울기는 1이 이상적이고 1보다 작으면 확률이 과신이다. 80% 구간 포함률은 0.80이 이상적이다. 평균 오차의 단위는 기온 ℃, 강수 mm다.")
add("- **M1의 삼분위 확률은 과신이다.** 기울기가 기온 0.6~0.8, 강수 0.4~0.8이다. 기온 주별은 퍼짐이 작고(퍼짐/오차 0.91), 강수는 퍼짐이 크다(1.25~1.41).")
add("- 기온 주별은 평년을 섞으면 기울기가 1에 가까워지지만 CRPS는 나아지지 않았다. 기온 월별은 기울기 개선도 일정하지 않다. 확률 신뢰도를 우선한다면 선택할 수 있는 설정이다.")
add("- 강수 주별 W04 이후는 혼합 가중이 1에 가까워 확률이 거의 평년값이다. 이때 기울기 값은 의미가 없다.")
add("- 전체 표: [results/diagnostics.csv](results/diagnostics.csv)\n")

add("## 9. 구간별 숙련도 (M1)\n")
rows = []
for v, s in PRODUCTS:
    p_ = f"{v}_{s}"; ref = "crpss_r1" if v == "t15m" else "crpss_r0"
    for g in (TOP[s], CORE[s]):
        d = RG[(RG["product"] == p_) & (RG["forecast"] == "M1") & (RG["leads"] == g)].set_index("regime")
        rows.append([PNAME[(v, s)], g, "R1" if v == "t15m" else "R0"] + [ci(d.loc[k], ref) for k in ("early", "main", "ext", "영역 south", "영역 north")])
add(table(["상품", "리드", "기준", "3멤버 과거재현 (32회)", "본 구간 (186회)", "30년 과거재현 (12회)", "남한", "북한"], rows, ["---", "---", "---", "---:", "---:", "---:", "---:", "---:"]))
add("")
add("- 3멤버 과거재현 구간(2022-03 ~ 2022-10 발행, 실시간 멤버 28·42개)에서는 기온 숙련도가 없거나 음수다. 지금 운영 체계(7멤버 과거재현)의 값은 본 구간 열이다.")
add("- 전체 표: [results/regimes.csv](results/regimes.csv)\n")

add("## 10. 민감도\n")
rows = []
for v, s in PRODUCTS:
    p_ = f"{v}_{s}"
    for g in (TOP[s], CORE[s]):
        d = SE[(SE["product"] == p_) & (SE["forecast"] == "M1") & (SE["leads"] == g)].set_index("setting")
        rows.append([PNAME[(v, s)], g, d["reference"].iloc[0]] + [f"{r['crpss']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]" for _, r in d.iterrows()])
add(table(["상품", "리드", "기준", "달력 월 균형, 블록 8 (기본)", "단순 평균, 블록 8", "블록 4", "블록 13", "블록 8, 뽑힌 횟수 보존"], rows, ["---", "---", "---", "---:", "---:", "---:", "---:", "---:"]))
add("")
add("- W03과 M01의 기온 결론은 집계 방식, 블록 길이, 재표집 방식에 따라 바뀌지 않는다. 기온 W03–W06은 구간 하한이 0 근처라서 설정에 따라 0을 포함한다.")
add("- **재표집 방식**: 기본 방식은 재표집한 발행분을 목표 기간별로 먼저 평균한다. 주별은 목표 기간마다 발행분이 하나라서 여러 번 뽑혀도 한 번만 반영된다. "
    "마지막 열은 뽑힌 횟수를 가중으로 살린 것이고 점 추정값은 같다. 이 방식에서는 구간이 넓어진다. "
    f"기온 W03 {si(t3r)}과 M01 {si(tmr)}은 {above(min(t3r['lo'], tmr['lo']))}. W03–W06 {si(t3c)}과 M01–M03 {si(tmc)}은 {above(min(t3c['lo'], tmc['lo']))}. "
    "본문의 구간은 기본 방식이므로 실제 불확실성보다 좁을 수 있다.\n")

add(f"## 11. 최근 발행분 예시 ({init})\n")
add(f"최종 설정으로 만든 산출물이 [output/{init}/](output/{init}/)에 있다. 형식은 계획서 8.3절을 따른다. 아래는 전체 육상 영역의 값이다.\n")
Ea = E.set_index(["product", "lead", "region"]); KS = ("bn", "nn", "an"); CAT = {"bn": "낮음", "nn": "비슷", "an": "높음"}; RNAME = {"all": "전체", "south": "남한", "north": "북한"}
p3f = lambda r, pre: " / ".join(f"{r[pre + k]:.2f}" for k in KS)
rows = []
for p_ in SEL:
    for lead in [l for l in LEADS[p_.split("_")[1]] if l in ("W03", "W04", "M01", "M02")]:
        r = Ea.loc[(p_, lead, "all")]
        rows.append([pn(p_), lead, f"{r['valid_start']}–{r['valid_end']}", int(r["n_members"]), f"{r['ens_mean']:.2f}", f"{r['departure']:+.2f}",
                     "–" if pd.isna(r["pct_of_normal"]) else f"{r['pct_of_normal']:.1f}%", p3f(r, "prob_"), p3f(r, "grid_prob_"), f"{r['mix_weight']:.2f}",
                     f"{r['max_diff_3models']:.6f}".rstrip("0")])
add(table(["상품", "리드", "대상 기간", "멤버", "영역 평균", "평년 편차", "평년비", "영역 확률 (낮음 / 비슷 / 높음)", "격자 확률의 평균", "평년 가중", "세 구현 간 최대 차이"], rows,
          ["---", "---", "---", "---:", "---:", "---:", "---:", "---", "---", "---:", "---:"]))
add("")
top = lambda r, pre: max(KS, key=lambda k: r[pre + k])
flips = [(k, r) for k, r in Ea.iterrows() if top(r, "prob_") != top(r, "grid_prob_")]
add("- 기온은 ℃(기간 평균), 강수는 mm(기간 합계)다. 평년 편차는 영역 평균에서 평년을 뺀 값이고, 평년비는 100 × 영역 평균 / 평년이다(평년과 같으면 100%).")
add("- **영역 확률**은 멤버마다 영역평균을 먼저 구한 뒤, 1991–2020년 각 해의 영역평균으로 정한 삼분위 경계와 비교해 센 비율이다(계획서 3.5절, 8.3절). "
    "강수 주별은 여기에 같은 평년 가중을 적용한다. **격자 확률의 평균**은 격자마다 구한 확률을 면적 가중으로 평균한 값이다. 격자 지도를 요약하는 값이고 영역 강수량의 확률이 아니다. "
    "이전 판은 격자 확률의 평균을 영역의 확률처럼 적었다.")
if flips:
    (p_, lead, reg), r = max(flips, key=lambda x: (x[0][2] == "all", max(abs(x[1]["prob_" + k] - x[1]["grid_prob_" + k]) for k in KS)))
    a_, g_ = top(r, "prob_"), top(r, "grid_prob_")
    add(f"- 두 값은 가장 큰 범주가 다를 수 있다. 이 발행분에서는 영역·리드 {len(Ea)}개 중 {len(flips)}개가 그렇다("
        + ", ".join(f"{pn(k[0])} {k[1]} {RNAME[k[2]]}" for k, _ in flips) + f"). {pn(p_)} {lead}의 {RNAME[reg]} 영역은 격자 확률의 평균으로는 ‘{CAT[g_]}’ {r['grid_prob_' + g_]:.2f}이 가장 크지만, "
        f"영역 확률로는 ‘{CAT[a_]}’ {r['prob_' + a_]:.2f}이 가장 크다(멤버 {int(r['n_members'])}개 중 {round(r['prob_' + a_ + '_members'] * r['n_members'])}개). "
        f"이 리드의 영역 평균 {r['ens_mean']:.2f} mm는 평년 {r['clim_mean']:.2f} mm의 {r['pct_of_normal']:.1f}%이고 편차는 {r['departure']:+.2f} mm다.")
warn = E[E["spread_warning"]]
if len(warn):
    add("- **퍼짐 경고**: 영역평균 앙상블의 표준편차가 평년 표준편차의 1.2배를 넘는 곳은 "
        + ", ".join(f"{pn(r['product'])} {r['lead']} {RNAME[r['region']]}({r['spread_ratio']:.3f}배)" for _, r in warn.iterrows())
        + "이다. 계획서 8.3절대로 경고만 남기고 발행은 막지 않는다. 이 리드는 예측 분산을 확인한 뒤 쓴다.")
add("- 파일에는 원 멤버 번호의 보정 멤버, 앙상블 평균, 편차(`departure`), 계획서 정의의 `anomaly`(기온 ℃, 강수 평년비 %), 분위수(P10·P33·P50·P66·P90), "
    "최종 확률과 혼합 전 멤버 확률, 평년값과 삼분위 경계, 대체·품질 플래그, 전체·남한·북한 마스크가 들어 있다. "
    f"`area_summary.csv`는 전체·남한·북한의 {len(E)}줄이고, `run_manifest.json`은 입력·설정·코드의 해시와 검사 결과를 담는다.")
add("- **발행 전 검사**: 혼합 가중이 리드마다 한 줄씩 0~1 범위로 있는지 계산 전에 확인한다. 파일을 쓴 뒤에는 다시 읽어 계획서 8.3절의 불변조건을 검산한다. "
    "하나라도 실패하면 발행 폴더를 바꾸지 않고 종료 코드 1로 끝난다([src/product.py](src/product.py), 시험은 [tests/](tests/)). "
    f"이 발행분은 검사를 통과했고 경고는 {len(MAN['qc']['warnings'])}건이다.")
add("- 연구 산출물이다. 운영 인수 전이다(12절).\n")

add("## 12. 한계와 남은 검증\n")
add("- **사후 분석이다.** 규칙은 통합 채점 전에 고정했지만, 같은 230회가 세 구현과 지난주 버전에서 이미 여러 번 비교됐다. 2026-08 이후 발행분으로 판정 네 가지와 누적 학습을 다시 확인해야 한다.")
add("- **독립 검증이 아직 없다.** 보유 자료에 2026-08 이후 발행분이 없다. 운영 인수는 독립 검증 뒤로 미룬다. 새 발행분에는 이 설정과 평가 규칙을 바꾸지 않고 그대로 적용한다.")
add("- **30년 학습 판정은 12회 근거다.** 모두 2026년 5~7월 발행분이라 한 계절의 결과다. 월별 목표는 리드마다 석 달뿐이다.")
add("- **기후값 혼합은 다중 비교 보정 후 유의하지 않다.** 가중은 발행분이 쌓일 때마다 다시 계산해야 한다.")
add("- **누적 학습은 보류 상태다.** 규칙의 조건은 통과했다(6절). 채택하려면 운영 명령에 누적 학습을 구현하고 세 구현의 일치를 다시 확인해야 한다.")
add("- **본문의 구간은 실제보다 좁을 수 있다.** 재표집에서 같은 목표 기간이 한 번만 반영된다. 뽑힌 횟수를 보존한 구간은 6절과 10절에 있다.")
add("- **세 구현의 개별 운영 명령은 최종 설정과 다르다.** Claude는 강수 주별 k=1, Gemini는 월별도 30년, GPT는 강수 월별 30년이다. 구현의 설정 파일은 바꾸지 않았다. 최종 산출물은 13절의 절차로 만든다.")
add("- **새 발행분의 혼합 가중이 없다.** `results/mix_weights.csv`에는 채점이 끝난 230회의 가중만 있다. 새 발행분을 내려면 그 발행일의 가중을 같은 규칙으로 계산해 넣어야 한다. 없으면 05번이 발행을 멈춘다.")
add("- **검증 기준은 ERA5다.** 북한은 관측소 검증이 없다. 모형 기간은 UTC, 관측은 KST 기준이라 최대 9시간 어긋난다.")
add("- **R1은 선형 추세다.** 최근 온난화가 선형보다 빠르면 기온의 추세 대비 숙련도가 실제보다 크게 나온다.")
add("- **원격자 해상도는 약 0.56° × 0.83°다.** 0.25° 격자의 세부 구조는 ERA5 평년에서 온다.\n")

add("## 13. 파일과 재현 방법\n")
add(table(["경로", "내용"], [
    ["[config/evaluation_rule.yaml](config/evaluation_rule.yaml)", "채점 전에 고정한 평가 규칙"],
    ["[config/final_method.yaml](config/final_method.yaml)", "최종 설정과 구현별 설정 방법. 03·05·06·07번이 이 파일에서 학습 연수와 평년 혼합 여부를 읽는다"],
    ["`config/models/`", "세 구현에 넘긴 설정 사본 (운영 설정 `_op`, 공통 기준 `_m1`, 30년 학습 `claude_30`, `claude_k1_30`)"],
    ["`src/01_run_models.py` ~ `07_dashboard.py`", "모델 실행, 공통 채점, 집계·판정, 그림, 최종 산출물, 보고서, 대시보드"],
    ["[src/01b_cumulative.py](src/01b_cumulative.py)", "강수 주별 누적 학습 (Gemini 실험 C 경로). Gemini 가상환경으로 실행한다"],
    ["[src/02b_raw.py](src/02b_raw.py), [src/03b_raw.py](src/03b_raw.py)", "원시 예측(RAW)의 채점과 보정 예측과의 비교. Gemini P0의 보간 큐브를 읽는다"],
    ["[src/02c_acc.py](src/02c_acc.py), [src/03c_acc.py](src/03c_acc.py)", "원시와 최종 설정의 ACC(시간·공간)와 10–90% 범위 적중률. results/acc.csv, acc_map.csv"],
    ["[src/03d_verif.py](src/03d_verif.py)", "원시와 최종 설정의 RMSE, 평균 오차, MSSS, ROC-AUC(낮음·높음, 기준 R1 포함). results/verif.csv, verif_map.csv"],
    ["[src/ext/](src/ext), [src/10_ext_run.py](src/10_ext_run.py), [src/11_ext_analyze.py](src/11_ext_analyze.py), [config/ext_rule.yaml](config/ext_rule.yaml)", "확장 기법 9종의 분위수·꼬리 지표 실험과 판정. results/ext/"],
    ["[src/product.py](src/product.py)", "최종 산출물의 구성, 영역 요약, 발행 전 검사"],
    ["[tests/](tests/)", "혼합 가중 검증, 결측 발행 차단, 발행 전 검사, 재표집 방식, 설정 읽기의 회귀 시험"],
    ["`results/cases/`", "묶음·상품별 발행분 점수 성분 (영역 all, south, north). `expc_prcp_week.csv.gz`는 실험 C 경로의 고정·누적 적합"],
    ["`results/*.csv`", "일치표, 판정, 리드별 숙련도, 신뢰도, 구간별, 민감도, 다른 기법, 혼합 가중"],
    ["`charts/`", "리드별 숙련도, 신뢰도 그림. 막대 그림 두 개는 ztd-charts로 그렸고 사양은 `charts/specs/`에 있다"],
    [f"`output/{init}/`", "최종 설정의 산출물 예시 (NetCDF 4개, `area_summary.csv`, `run_manifest.json`)"],
    ["[dashboard/index.html](dashboard/index.html)", "대시보드 (한 파일, 브라우저로 연다). 구간 그림, 신뢰도 곡선, PIT, 격자 지도, 최근 발행분의 확률 지도"]], ["---", "---"]))
add("")
add("```sh\n# 프로젝트 루트에서 실행한다. pandas, pyarrow, xarray, netCDF4, matplotlib, pyyaml이 있는 파이썬이면 된다.\n"
    "# 01b번과 시험은 Gemini 구현을 불러오므로 아래는 모두 Gemini 가상환경을 쓴다.\n"
    "PY=gemini/.venv/bin/python\n"
    "mkdir -p final_synthesis/work/archive\n"
    "tar xzf Glosea6/GLOSEA6_KOREA_GRID_t15m_prcp_20220307-20260727_8week_3mon.tar.gz -C final_synthesis/work/archive\n"
    "$PY final_synthesis/src/01_run_models.py      # 세 구현의 ocp-correct 실행 (약 10분, 6.5 GB). 실패한 작업이 있으면 종료 코드 1\n"
    "$PY final_synthesis/src/01b_cumulative.py     # 강수 주별 누적 학습 (약 4분). gemini/data/interim의 준비된 자료를 읽는다\n"
    "$PY final_synthesis/src/02_score.py           # 공통 채점 (약 2분)\n"
    "$PY final_synthesis/src/02b_raw.py            # 원시 예측 채점 (약 10초). gemini/data/interim/cubes를 읽는다\n"
    "$PY final_synthesis/src/03_analyze.py         # 집계와 판정 (약 10분). 설정 파일과 판정이 어긋나면 멈춘다\n"
    "$PY final_synthesis/src/03b_raw.py            # 원시 대 보정 비교 (약 15초)\n"
    "$PY final_synthesis/src/02c_acc.py            # ACC·10–90% 적중률 격자 성분 (약 1분)\n"
    "$PY final_synthesis/src/03c_acc.py            # ACC·적중률 집계 (약 1분)\n"
    "$PY final_synthesis/src/03d_verif.py          # RMSE·평균 오차·MSSS·ROC-AUC 집계 (약 30초)\n"
    "$PY final_synthesis/src/10_ext_run.py         # 확장 기법 실험 (약 9분)\n"
    "$PY final_synthesis/src/11_ext_analyze.py     # 확장 기법 판정 (약 5분)\n"
    "$PY final_synthesis/src/04_figures.py\n"
    "$PY final_synthesis/src/05_final_product.py   # 최종 산출물. 가중이나 검사에 문제가 있으면 종료 코드 1\n"
    "$PY final_synthesis/src/06_report.py\n"
    "$PY final_synthesis/src/07_dashboard.py       # 대시보드 (work/cells와 gemini/data/geo의 해안선을 읽는다)\n"
    "$PY -m pytest final_synthesis/tests -q        # 회귀 시험\n```\n")
add(f"`work/archive`와 `work/members`(보정 멤버 원본)는 용량 때문에 {init} 발행분만 남겼다(약 40 MB). 05번과 회귀 시험이 이 발행분을 읽는다. 전체는 위 명령으로 다시 만들 수 있다. "
    f"한 발행분만 만들려면 `tar xzf <파일> -C final_synthesis/work/archive '*/NATIVE/{init}/*'`로 그 발행분만 풀고 `01_run_models.py --init {init}`을 실행한다. "
    "02~04번은 `results/cases`와 `work/cells`가 있으면 01번 없이 다시 실행할 수 있다.\n")

add("## 14. 완결성 점검 반영 내역\n")
add("[완결성 점검](../completion_audit/README.md)의 [조치표](../completion_audit/checklist.csv) 가운데 조치가 필요한 13개 항목을 아래처럼 처리했다. "
    "점검 폴더는 점검 당시의 기록이므로 바꾸지 않았다. 그 폴더의 해시 대조(`verify_files.py`)는 이번에 고친 종합판 파일을 변경된 파일로 표시한다.\n")
add(table(["ID", "점검 항목", "조치", "상태"], [
    ["R01", "강수 누적 학습", "실험 C 경로로 실제 누적 적합을 계산해 다시 판정했다(`01b_cumulative.py`, `03_analyze.py`). 1·3·6·12절, 설정 파일, 대시보드를 고쳤다. 구간, Holm p, 혼합 뒤 비교를 함께 적었다", "반영"],
    ["R02", "영역 강수 확률", "영역 확률을 멤버별 영역평균과 연도별 영역 경계로 계산한다. 격자 확률의 평균은 이름을 달리해 함께 적었다(11절, `area_summary.csv`, 대시보드)", "반영"],
    ["R03", "Claude M6 유형", "`03_analyze.py`의 분류와 채점 설명, `06_report.py`의 7절 문구를 고치고 `candidates.csv`와 대시보드를 다시 만들었다. 비교 수치는 그대로다", "반영"],
    ["R04", "강수 예측력 해석", "1절과 대시보드에 지표(CRPSS, RPSS)와 리드를 밝혔다. W03의 RPSS와 W07의 예외를 함께 적었다", "반영"],
    ["R05", "기온 묶음 구간", "뽑힌 횟수를 보존한 구간을 1·6·10절과 `sensitivity.csv`, `decisions.csv`에 넣었다. 최우선 리드와 묶음을 나눠 적었다", "반영"],
    ["O01", "결측 발행 차단", "혼합 가중을 계산 전에 검증하고, 발행 전 검사에 실패하면 발행 폴더를 바꾸지 않은 채 종료 코드 1로 끝난다. 누락·중복·범위 초과 회귀 시험을 넣었다", "반영"],
    ["O02", "운영 출력 명세", "원 멤버 번호, 원 리드와 전망 리드, 분위수, 대체·품질 플래그, 남북 마스크, 실행 기록을 넣었다. 파일을 다시 읽어 검산한다", "반영"],
    ["O03", "영역표와 단위", "전체·남한·북한 66줄을 낸다. 편차(mm), 평년비(%), 상대 편차(%)를 나누고 혼합 전후 확률을 따로 적었다", "반영"],
    ["O04", "최종 설정 실행", "03·05·06·07번이 `final_method.yaml`을 읽는다. 판정과 설정이 사유 없이 다르면 03번이 멈춘다. 예시를 새 형식으로 다시 만들어 검산했다. 구현별 운영 설정은 바꾸지 않았고 새 발행분의 가중 계산은 남았다(12절)", "일부 반영"],
    ["O05", "재시작·실패 처리", "01번은 설정·관측·입력 해시가 같고 파일 내부 검사를 통과한 산출만 다시 쓴다. 실패한 작업이 있으면 종료 코드 1로 끝난다", "반영"],
    ["O06", "강수 분산 경고", "영역·리드별 퍼짐 비와 경고를 `area_summary.csv`, 실행 기록, 11절에 남긴다. 발행을 막는 기준으로는 쓰지 않는다", "반영"],
    ["V01", "독립 검증", "2026-08 이후 발행분이 없어 할 수 없다. 설정과 평가 규칙을 고정해 두었다(12절)", "미완료"],
    ["V02", "좁은 화면 조작", MOBILE, "반영 (에뮬레이션)"]], ["---", "---", "---", "---"]))
add("")
add("- 통과로 분류된 8개 항목(P01~P08)은 조치가 없다. 다만 P06(발행 예시)과 P07(대시보드 수치)의 대상 파일은 이번에 형식이 바뀌어 다시 만들었다.")
add("- 점검 폴더의 `checks/check_issue.py`는 22줄 영역표를 전제로 한다. 그래서 66줄로 바뀐 발행 예시에서는 줄 수 검사에서 멈춘다. 전체 영역 22줄만 남긴 사본에서는 날짜, 가중, 육상 확률 검사를 모두 통과한다. 66줄 기준의 같은 검사는 `src/product.py`의 `check_folder`가 한다.")
add("- 이번 수정으로 5절, 8절, 9절의 수치와 6절의 기존 구간·p값은 바뀌지 않았다. 바뀐 수치는 누적 학습 판정(6절)과 그에 따른 Holm p 한 건, 11절의 영역 확률이다.\n")
(FS / "README.md").write_text("\n".join(L))
print("README.md", len(L), "blocks")
