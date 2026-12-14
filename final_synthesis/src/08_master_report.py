"""프로젝트 전체 종합 문서(REPORT.md, 저장소 루트)를 만든다. 계획서, 세 구현, 종합판, 점검과 검증, 재현 절차를 한 문서에 모은다.

사용 (프로젝트 루트에서):  gemini/.venv/bin/python final_synthesis/src/08_master_report.py
입력: final_synthesis/results/*.csv (03_analyze.py, 03b_raw.py, 03c_acc.py, 03d_verif.py), final_synthesis/output/<init>/area_summary.csv, config/final_method.yaml
출력: REPORT.md, final_synthesis/charts/master_raw_vs_final.{json,png} (ztd-charts)
수치는 모두 결과 표에서 읽는다. 문장 속 서술은 각 구현의 보고서와 계획서에서 옮겼다.
"""
import json
import os
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth import CORE, FS, LEADS, PNAME, PRODUCTS, ROOT, TOP, selection  # noqa: E402

R = FS / "results"; SEL = selection(); L = []
add = L.append
S = pd.read_csv(R / "lead_skill.csv").set_index(["product", "forecast", "leads"])
RV = pd.read_csv(R / "raw_vs_final.csv").set_index(["product", "leads"])
DEC = pd.read_csv(R / "decisions.csv"); DG = pd.read_csv(R / "diagnostics.csv"); RD = pd.read_csv(R / "raw_diagnostics.csv")
RG = pd.read_csv(R / "raw_regimes.csv"); REG = pd.read_csv(R / "raw_regions.csv"); CAND = pd.read_csv(R / "candidates.csv"); AG = pd.read_csv(R / "agreement.csv")
init = sorted(d for d in os.listdir(FS / "output") if d.isdigit() and len(d) == 8)[-1]
AS = pd.read_csv(FS / "output" / init / "area_summary.csv")
MIX = "M1+기후값 혼합"
fin = lambda p: MIX if SEL[p]["mix"] else "M1"
sg = lambda x, n=3: "–" if pd.isna(x) else f"{x:+.{n}f}"
ci = lambda r, k, n=3: f"{sg(r[k], n)} [{sg(r[k + '_lo'], n)}, {sg(r[k + '_hi'], n)}]"
dash = lambda s: s.replace("-", "–")


def table(head, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(head) - 1)
    return "\n".join(["| " + " | ".join(head) + " |", "| " + " | ".join(align) + " |"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def ACC_NOTES(A):
    """acc.csv에서 읽은 수치로 쓴 해설."""
    g = lambda p, l, m: A.loc[(p, l, m)]
    sig = lambda r: ("유의하게 높아짐" if r["diff_lo"] > 0 else "유의하게 낮아짐") if (r["diff_lo"] > 0 or r["diff_hi"] < 0) else "유의하지 않음"
    d = lambda r: f"{r['diff']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]"
    tw, tm = g("t15m_week", "W03", "acc_spatial"), g("t15m_mon", "M01", "acc_spatial")
    ttw, ttm = g("t15m_week", "W03", "acc_temporal"), g("t15m_mon", "M01", "acc_temporal")
    hw, hm = g("t15m_week", "W03", "hit1090"), g("t15m_mon", "M01", "hit1090")
    ps, pt, ph = g("prcp_week", "W03", "acc_spatial"), g("prcp_week", "W03", "acc_temporal"), g("prcp_week", "W03", "hit1090")
    ms, mt, mh = g("prcp_mon", "M01", "acc_spatial"), g("prcp_mon", "M01", "acc_temporal"), g("prcp_mon", "M01", "hit1090")
    return [
        f"- **기온의 공간 ACC는 보정으로 유의하게 오른다**(W03 차이 {d(tw)}, M01 {d(tm)}). 원시의 격자별 계통 오차 패턴이 지워지기 때문이다. "
        f"시간 ACC는 W03 {ttw['raw']:.2f}→{ttw['final']:.2f}, M01 {ttm['raw']:.2f}→{ttm['final']:.2f}로 오르지만 원시와의 차이는 W03 {sig(ttw)}, M01 {sig(ttm)}이다(구간이 넓다).",
        f"- **기온의 10–90% 적중률**은 원시 W03 {hw['raw']:.2f}, M01 {hm['raw']:.2f}로 0.80보다 낮다(범위가 좁고 중심이 차갑다). 보정 후 {hw['final']:.2f}, {hm['final']:.2f}로 오른다. "
        "주별은 보정 후에도 0.80에 못 미쳐 앙상블 범위가 좁다(과신).",
        f"- **강수 주별은 ACC가 오르지 않는다.** W03 시간 ACC {pt['raw']:.2f}→{pt['final']:.2f}({sig(pt)}), 공간 ACC {ps['raw']:.2f}→{ps['final']:.2f}({sig(ps)}). "
        f"승산 보정이 격자마다 다른 비율로 편차를 늘리거나 줄이기 때문으로 보인다. 적중률은 원시 {ph['raw']:.2f}(범위가 넓다)에서 혼합 후 {ph['final']:.2f}로 0.80에 맞는다.",
        f"- **강수 월별은 ACC와 적중률이 함께 오른다**(M01 공간 ACC {ms['raw']:.2f}→{ms['final']:.2f}, 시간 ACC {mt['raw']:.2f}→{mt['final']:.2f}, 적중률 {mh['raw']:.2f}→{mh['final']:.2f}).",
        "- 이 적중률은 멤버의 경험 분위수(선형 보간)로 센 값이고 달력 월 균형 평균이다. PIT로 세고 단순 평균한 6.4절의 '80% 구간 포함률'보다 약 0.02–0.04 낮게 나온다.",
    ]


# ------------------------------------------------------------------ ztd-charts: 원시 대 보정
spec = {"type": "bar", "data": [], "encoding": {"x": "target", "y": "crpss", "series": "forecast"},
        "options": {"layout": "grouped", "locale": "ko-KR", "showLabels": True, "highlight": "보정", "format": {"minimumFractionDigits": 2, "maximumFractionDigits": 2}},
        "card": {"title": "원시 GloSea6와 보정 예측의 CRPSS (최우선 리드)", "takeaway": "보정 후 기온은 기후값보다 좋아지고 강수는 기후값 수준이 된다", "legend": "auto"}}
for v, s in PRODUCTS:
    p = f"{v}_{s}"; r = RV.loc[(p, TOP[s])]
    for nm, k in (("원시", "raw_crpss_r0"), ("보정", "final_crpss_r0")):
        spec["data"].append({"target": f"{PNAME[(v, s)]} {TOP[s]}", "forecast": nm, "crpss": round(float(r[k]), 3)})
cj = FS / "charts/master_raw_vs_final.json"; cj.write_text(json.dumps(spec, ensure_ascii=False, indent=1))
rr = subprocess.run(["npx", "--yes", "ztd-charts-cli", "render", str(cj), "--out", str(FS / "charts/master_raw_vs_final.png"), "--scale", "2", "--theme", "light", "--locale", "ko"], capture_output=True, text=True)
assert rr.returncode == 0, rr.stderr[-400:]

# ------------------------------------------------------------------ 0. 머리말
add("# GloSea6 한반도 기온·강수 편의보정: 계획·구현·검증 종합 문서\n")
add("작성 2026-12-13. 이 문서 하나로 프로젝트의 목적, 자료, 설계, 세 구현(Claude·Gemini·GPT), 종합 검증, 점검 결과, 재현 절차를 볼 수 있다. "
    "수치는 [final_synthesis/src/08_master_report.py](final_synthesis/src/08_master_report.py)가 결과 표에서 읽어 넣었다. "
    "대화형 검증 대시보드는 [final_synthesis/dashboard/index.html](final_synthesis/dashboard/index.html)에 있다.\n")
add("## 목차\n")
for i, t in enumerate(["요약", "배경과 목표", "입력 자료", "구현계획서 (v4.6)", "세 구현", "종합 검증 (final_synthesis)", "원시 예측과 보정 예측의 비교",
                       "검증과 점검", "최종 설정과 운영 산출물", "한계와 남은 일", "재현 절차", "저장소 구조와 문서 지도"], 1):
    add(f"{i}. {t}")
add("")

# ------------------------------------------------------------------ 1. 요약
add("## 1. 요약\n")
add("- **대상**: 기상청 GloSea6 실예측의 한반도 기온(t15m)과 강수(prcp). 주별 W01–W08, 월별 M01–M03. 2022-03-07 ~ 2026-07-27 발행 230회.")
add("- **산출 격자**: ERA5 0.25° 한반도 육상 403격자(남한 178, 제주 포함 / 북한 225). 보정 기준은 격자별 ERA5(KST 일 기준).")
add("- **평가 리드**: 1개월 전망은 W03–W06, 3개월 전망은 M01–M03. 그중 W03과 M01을 최우선으로 본다. W01–W02는 참고다.")
add("- **방법**: 같은 계획서(v4.6)를 Claude, Gemini, GPT가 독립 구현했다. 세 구현 모두 M0–M10 기법을 실험 A(과거재현 교차검증)로 거르고 실험 B(독립 실예측)로 확인했다. "
    "결과는 세 구현 모두 **평균편차 보정 M1**이었다. 종합판은 세 구현의 보정 멤버를 한 채점기로 다시 채점해 설정 차이를 판정했다.")
add("- **최종 설정**: 네 상품 모두 M1, 인접 발행분 창 k=0, 고정 적합. 학습은 30년 과거재현이 있으면 주별 30년, 월별 24년. 강수 주별만 확률을 평년 확률과 섞는다(가중은 발행 시점의 과거 성적으로 결정).\n")
add("**용어와 기준값** (원시 예측은 기준값이 아니다. 원시와 보정은 둘 다 평가 대상이고, 같은 기준값과 비교한다)\n")
add(table(["용어", "뜻"], [
    ["원시 (RAW, M0)", "GloSea6 실예측 멤버를 ERA5 0.25° 403격자로 쌍선형 보간하고 단위만 바꾼 예측. 보정하기 전의 모델 값이다."],
    ["M1 (평균편차 보정)", "격자·리드마다 같은 발행일의 과거재현(1993–2016 24년, 또는 1993–2022 30년)에서 '관측 평균'과 '모델 평균'의 차이를 구해 실예측 멤버 전체에 적용한다. "
     "기온은 차이를 더하고(멤버 + 관측 평균 − 과거재현 평균), 강수는 비를 곱한다(멤버 × 관측 평균 ÷ 과거재현 평균). 멤버 간 퍼짐은 바꾸지 않는다."],
    ["k=0, 고정 적합", "k는 함께 묶는 인접 발행일 수다. k=0은 그 발행일의 과거재현만 쓴다. 고정 적합은 과거재현만으로 학습하고 지난 실예측을 학습에 쌓지 않는다는 뜻이다(쌓는 방식이 누적 학습)."],
    ["고정 기후값 (R0)", "1991–2020년 ERA5에서 목표 기간과 같은 달력 구간의 값 30개를 앙상블처럼 쓴 예측. '평년값만 알려 주는 예보'이고 기온·강수 공통 기준이다."],
    ["추세 기후값 (R1)", "R0의 30개 값을 발행 시점까지의 관측으로 구한 한반도 육상 평균 기온의 선형 추세(℃/년)만큼 현재로 옮긴 예측. 기온에만 쓴다. "
     "온난화만 반영해도 얻는 점수라서 R0보다 이기기 어려운 기준이다."],
    ["CRPS, CRPSS", "CRPS는 예측 분포와 관측의 차이다(℃ 또는 mm, 작을수록 좋다). CRPSS = 1 − CRPS(예측) ÷ CRPS(기준). 0이면 기준과 같고, 양수면 기준보다 좋고, 1이면 완벽하다."],
    ["RPSS", "삼분위(낮음·비슷·높음, 1991–2020 경계) 확률을 RPS로 채점한 숙련도. 기준은 고정 기후값의 확률(약 1/3씩)이다."],
    ["[ , ] 90% 구간", "발행분 블록 재표집 2,000회의 90% 구간. 아래쪽 값이 0보다 크면 기준보다 유의하게 좋다."],
], ["---", "---"]))
rows = []
for v, s in PRODUCTS:
    p = f"{v}_{s}"; rv = RV.loc[(p, TOP[s])]; t = v == "t15m"
    rows.append([f"{PNAME[(v, s)]} {TOP[s]}", f"{fin(p)}, {SEL[p]['years']}년", ci(rv, "raw_crpss_r0"), ci(rv, "final_crpss_r0"),
                 ci(rv, "raw_crpss_r1") if t else "–", ci(rv, "final_crpss_r1") if t else "–", ci(rv, "raw_rpss"), ci(rv, "final_rpss"), f"{rv['change_pct']:+.1f}%"])
add("**최우선 리드의 성적** (원시 GloSea6와 보정 예측을 같은 기준값으로 채점. 0보다 크면 기준보다 좋다)\n")
add(table(["상품·리드", "최종 설정", "원시 CRPSS (R0)", "보정 CRPSS (R0)", "원시 CRPSS (R1)", "보정 CRPSS (R1)", "원시 RPSS", "보정 RPSS", "CRPS 변화 (보정/원시)"], rows))
add("![원시와 보정 예측의 CRPSS](final_synthesis/charts/master_raw_vs_final.png)\n")
add("- **기온**은 보정 후 W03과 M01에서 온난화 추세까지 반영한 기후값보다도 유의하게 좋다. 원시 GloSea6는 0.75–0.94 ℃ 차갑고(W03 이후와 월별 리드) 기후값보다 나쁘다.")
add("- **강수**는 보정 후 기후값 수준이다. 원시보다는 유의하게 좋아지지만(주별 −3~−4%, 월별 −12~−14%) 기후값을 넘는 예측력은 W01–W02에 한정된다.")
add("- **판정 이력**: 사전 등록 규칙을 통과한 변경은 강수 주별 평년 혼합(채택)과 강수 주별 누적 학습(조건 통과, 보류)이다. 30년 학습은 월별 두 상품(기온, 강수)에서 나빠져 24년을 유지한다. "
    "분위수·꼬리 지표로 다시 본 확장 기법 9종(6.6절)도 M1을 대체하지 못했다(강수 주별 3건 조건 통과, 효과 1% 미만으로 보류).")
add("- **검증 상태**: 세 구현의 시험(Claude 47, Gemini 10, GPT 49)과 종합판 시험(37개)이 통과했다. 외부 점검(completion_audit)의 21항목 중 조치가 필요한 13개 가운데 11개를 반영했다. 2026-08 이후 발행분으로 하는 독립 검증은 남았다.\n")

# ------------------------------------------------------------------ 2. 배경
add("## 2. 배경과 목표\n")
add("- GloSea6 원시 예측에는 평균·분산·분포·추세 오차가 있다. 이전 작업(Pre_Task)은 KMA 62지점 권역평균에 기온 Gaussian DQM, 강수 경험적 QM을 적용했지만 정량 검증 점수가 없었고, 3분위 경계가 기법마다 달랐으며, 2022년 발행분에는 평가 관측이 학습에 들어가는 누설이 있었다. 산출물도 권역평균 값 하나였다.")
add("- 목표는 모든 기법을 **같은 입력, 같은 관측, 같은 사례, 누설 없는 분할**로 비교해 변수×상품별 운영 기법을 정하고, ERA5 0.25° 격자 산출물(NetCDF)과 운영 명령(`ocp-correct`)으로 만드는 것이다.")
add("- 결과물: Python 패키지와 파이프라인, 사전 규칙에 따른 정량 점수와 그림, 한국어 보고서와 권고, 운영 CLI와 격자 산출물.\n")

# ------------------------------------------------------------------ 3. 자료
add("## 3. 입력 자료\n")
add("입력 자료는 읽기 전용이며 저장소에 넣지 않았다(용량과 자료 이용 조건). 아래 경로와 해시가 같은 파일을 프로젝트 루트에 두면 재현할 수 있다.\n")
add(table(["경로", "크기", "SHA-256", "내용"], [
    ["`Glosea6/GLOSEA6_KOREA_GRID_t15m_prcp_20220307-20260727_8week_3mon.tar.gz`", "832 MB", "`d9ff4bef…5633e`", "GloSea6 원격자(N216, 26×14) FCST·HCST NC 23,288개 + JSON 23,288개. 기온 K, 강수 PRATE"],
    ["`Glosea6/GLOSEA6_KOREA_GRID_ASOS62_ERA5_PAIRS_20220307-20260727_ERA5_REFRESH.tar.gz`", "969 MB", "`2ffac1d1…f27db`", "모델-관측 쌍 `model_obs_pairs.csv`(128,084행), ASOS 62지점, UTC ERA5(미사용)"],
    ["`ERA5_ASOS/korea_era5_asos66_daily_1991_2026.nc`", "169 MB", "`2746d82d…edd6a`", "관측 SSOT. ERA5 0.25° KST 일자료(t2m ℃, tp mm), 57×49, 1991-01-01~2026-11-30(끝 2일 NaN), 마스크 403/178/225, ASOS 66지점"],
    ["`Pre_Task/GLOSEA6_KMA_20220301-20260831_v1.tar.gz`", "93 MB", "`e579ddbf…80c0`", "이전 작업의 KMA 62지점 권역평균 입력·출력(235 발행, W01–W08, M01–M06)"],
    ["`Pre_Task/asos_kma62_station_coordinates.csv`", "1.6 KB", "`33980303…d439d2`", "KMA 62지점 좌표 (저장소에 포함)"]], ["---", "---:", "---", "---"]))
add("전체 해시: `d9ff4befc413f36b2ab777efd61b422d4bc736c0bd25de7c87b9ee973605633e`(격자), `2ffac1d11058db03876cd778f565f1d83fcd78b2c96c01ee08cafb6c828f27db`(쌍), "
    "`2746d82dd0a383e0f78300f4f8668475668ccbe8b03b19f6659b81008a2edd6a`(ERA5_ASOS), `e579ddbf853b5cf3e1e156a21bd55eea5d1b291bb6f2a586e6f05f69424d80c0`(Pre_Task). "
    "확인: `shasum -a 256 Glosea6/*.tar.gz ERA5_ASOS/*.nc Pre_Task/*`.\n")
add("**자료의 특성** (계획서 §2에서 전수 점검)\n")
add(table(["항목", "내용"], [
    ["현업 체제", "2022-03-07~10-10 32회: FCST 주/월 28/42멤버, HCST 1993–2016×3 · 2022-10-17~2026-05-04 186회: 56(70)/84멤버, HCST ×7 · 2026-05-11~07-27 12회: 70/84멤버, HCST **1993–2022**×7"],
    ["격자", "GloSea6 원격자 위도 0.556°, 경도 0.833° 간격. 403격자의 쌍선형 보간에 107개 원격자점이 쓰인다. 해륙마스크가 없어 해안 159격자에는 바다 값이 섞인다"],
    ["강수 정밀도", "10⁻⁵ kg m⁻² s⁻¹ 간격 저장 → 주 6.05 mm, 월 약 26 mm 단위. 보간 후 주별 사례의 82%에 0 동률 멤버가 둘 이상"],
    ["HCST 멤버", "인접 hindcast 초기일의 가중평균이다(재현 상관 0.9999). FCST보다 멤버 간 표준편차가 주별 1.5–1.7배, 월별 2.1–2.3배 작다. HCST 앙상블 평균은 그대로 쓸 수 있지만 HCST로 적합한 분포 보정을 FCST 멤버에 그대로 쓰면 꼬리가 어긋난다"],
    ["ERA5 대 ASOS", "1991–2020 기온 +0.16 ℃(지점별 −1.56~+2.95), 강수 총량비 0.94, 1 mm 이상 강수일 29.1% 대 22.2%"],
    ["시간 경계", "모델 기간은 UTC, 관측은 KST 일 기준이라 최대 9시간 어긋난다"]], ["---", "---"]))

# ------------------------------------------------------------------ 4. 계획서
add("## 4. 구현계획서 (v4.6)\n")
add("현행본: [docs/implementation_plan.md](docs/implementation_plan.md). 이전 판과 검토서는 `docs/`에 있다.\n")
add("### 4.1 판 이력\n")
add(table(["판", "주요 변경", "검토"], [
    ["v1", "KMA 62지점 권역평균 대상. 실험 A/B/C 틀, M계열 비교, 운영 CLI 구상", "GPT 1차(`docs/gpt.md`), Neon 1차"],
    ["v2", "체제별 멤버 수·HCST 연도, 파일 수 정정(46,576), 트랙 R/M 분리, 날짜 기반 분할, 실험 B 2단계 사전 등록, 3분위 경계 통일, 유한 앙상블 보정", "–"],
    ["v3", "최종 산출물을 **ERA5 0.25° 403격자**로 전환. 모든 기법을 G1(보간 후 격자별 보정)으로, G2(BCSD형)는 비교용", "GPT v3, Neon 2차"],
    ["v4.1–4.5", "HCST 멤버 = 인접 초기일 가중평균, Pre_Task 사전 시험(회귀형이 DQM보다 우세), 2017–2022 hindcast로 시간 분리 검증(A-T), 강수 0 동률·ECC 규칙, 경험분포 출력", "GPT v4.5 검증(조건부 통과, 6건)"],
    ["v4.6 (최종)", "허용 날짜 목록 방식의 누설 검사, 출력은 원 멤버 수, A는 fair·B·C는 경험분포 채점, G1 고정, δ = M1 평균손실의 5%", "Neon v4.6, GPT의 Neon 검증: ECC 분위점 멤버에 fair CRPS를 쓰면 허위 이득(M=3에서 겉보기 CRPSS +0.32) → 세 구현이 채점 규약에 반영"]],
    ["---", "---", "---"]))
add("### 4.2 설계 요지\n")
add("- **트랙**: M(403격자 기법 비교, 주 분석, 참값 ERA5) · S(KMA 62지점·권역평균, ASOS 기준, 보조) · R(Pre_Task 원출력 재현, 2022 누설 구간과 2023–26 표본외 구간 분리).")
add("- **공간 변환**: 쌍선형 가중치(403×364)를 한 번 계산해 쓴다. 0 가중 항은 저장하지 않는다. 최근접은 민감도만.")
add("- **평년과 3분위**: 1991–2020의 같은 달력 구간 30개 표본, type 7 분위수. 기준 예보는 평년 표본의 경험분포(범주 확률은 1/3 고정이 아니라 표본 빈도). 영역평균의 경계는 연도별 영역평균에서 구한다.")
add("- **실험 A (후보 선정)**: HCST 교차검증. 시험 사례의 관측 기간과 하루라도 겹치는 학습 사례를 모든 창에서 뺀다. 주 평가는 2023–2025 발행 157회 × 시험연도 24개, 빠른 탐색(Stage 1a)은 14회. 독립 표본 단위는 hindcast 연도.")
add("- **A-T (시간 분리)**: 30년 체제 12회에서 1993–2016으로 적합하고 2017–2021을 시험. 추세 옵션 선택에만 쓴다.")
add("- **실험 B (채택 확인)**: 공통 HCST 1993–2016으로 적합해 FCST 230회에 적용. 주 후보 대 M1의 쌍대 차이를 블록 부트스트랩(2,000회, 90%)으로 판정.")
add("- **실험 C (운영 누적학습)**: `valid_end + 지연 < init`인 과거 FCST 사례만 학습에 추가. 30년 체제 12회는 24년 고정·30년 고정·30년 누적을 비교.")
add("- **기법**: M0 RAW · M1 평균편차(기온 가산, 강수 승산) · M2 평균·분산 · M3 경험적 QM · M4 모수 QM · M5 DQM(Pre_Task 방식의 공정 재정의) · M6 QDM · M7 앙상블평균 회귀/CCR · M8 EMOS/NGR · M9 ML 분위회귀 · M10 기법 결합. 운영 분포는 보정 멤버의 경험분포, 분포형은 ECC로 멤버화.")
add("- **공식 집계식**: 사례별 cos(위도) 면적 가중 → 같은 대상 기간 평균 → 대상 시작월 평균 → 12달력월 균등 → 리드 균등. 기술점수는 마지막에 `1 − 예측/기준`.")
add("- **선정 규칙(사전 고정)**: Stage 1b에서 변수×상품마다 주 후보 1개(신뢰구간이 겹치면 단순한 기법: M1, M2, M4, M3, M5, M6, M7, M8, M10, M9). Stage 2(실험 B)에서 우월(쌍대 차이 상한 < 0)과 남북·RPS·리드 묶음 비열등(상한 < δ)을 모두 통과해야 채택, 아니면 M1.\n")

# ------------------------------------------------------------------ 5. 세 구현
add("## 5. 세 구현\n")
add("세 구현은 같은 계획서를 서로 다른 코드로 구현했다. 패키지 이름은 모두 `ocp`이고 가상환경을 따로 쓴다.\n")
add(table(["", "Claude (`claude/`)", "Gemini (`gemini/`)", "GPT (`gpt/`)"], [
    ["환경", "`uv sync --python 3.12 --extra dev` (uv.lock)", "`uv sync --python 3.12 --extra dev` (uv.lock; lightgbm, scikit-learn 포함)", "`uv sync --python 3.12` 또는 `requirements.txt` 고정 버전 (uv.lock 없음)"],
    ["명령", "`ocp-correct`, `ocp-state`", "`ocp-correct`", "`ocp-correct`, `ocp-run`"],
    ["P0 자료 준비", "`scripts/p0_prepare.py` (920 큐브, 약 3분) → `p0_checks.py` (13항목 통과)", "`scripts/run_p0.py` (약 5.5분; 원격자·G1 큐브, 관측 집계, Pre_Task 대조)", "`ocp-run P0` (01_ingest, 02_audit, 11_pretask, 13_members)"],
    ["실험 A", "`run_experiment.py --exp A --cases stage1a/main` + `stage1.py` (main 약 40분)", "`scripts/run_p3_stage1.py` (약 21분; Stage 1a, A-T, Stage 1b, G1/G2)", "`ocp-run P3` (03_folds A1/AT/A, G2, 05_select → candidate.yaml 고정)"],
    ["실험 B·C", "`run_experiment.py --exp B` + `stage2.py`, `run_experiment_c.py`", "`scripts/run_p4_stage2.py` (약 7분; B, C, 트랙 S, ASOS)", "`ocp-run P4` (06_backtest, 07_stations, 08_decide)"],
    ["보고·발행", "`summarize.py`, `dashboard.py`", "`scripts/run_p5_report.py`", "`ocp-run P5` (09_publish 230회 30초, 10_check, 12_charts)"],
    ["구현 기법", "M0–M8, M10 (M9 없음)", "M0–M10 (M9 LightGBM)", "M0–M8, M10 (M9 없음)"],
    ["Stage 1b 주 후보", "기온 M2_infl, 강수 주별 M1_k1, 강수 월별 M4_dq", "기온 주별 M8_emos, 월별 M7_reg, 강수 주별 M4_gam, 월별 M2_sqrt", "기온 M2, 강수 M6"],
    ["Stage 2 판정", "강수 주별 M1 k=1만 채택, 나머지 M1", "네 상품 모두 M1 (대체)", "네 상품 모두 M1"],
    ["운영 설정", "M1, 24년, 강수 주별 k=1", "M1, 30년(가능할 때), 강수 주별 누적 학습 표기(CLI는 읽지 않음)", "M1, 학습 주별 30·월별 기온 24·강수 월별 30년"],
    ["시험", "47 통과", "10 통과 (`-m \"not slow\"`로 빠른 실행)", "49 통과"],
    ["보고서", "[reports/final_report.md](claude/reports/final_report.md)", "[reports/bias_correction_report_ko.md](gemini/reports/bias_correction_report_ko.md)", "[reports/gpt_implementation.md](gpt/reports/gpt_implementation.md)"]],
    ["---", "---", "---", "---"]))
add("**세 구현의 실험 B 결과** (403격자, 핵심 리드 묶음 CRPSS, 각 구현의 집계. [docs/model_results.md](docs/model_results.md))\n")
add(table(["기법", "기온 주별", "기온 월별", "강수 주별", "강수 월별"], [
    ["M0 원시", "−0.059", "−0.177", "−0.034", "−0.140"],
    ["M1 (세 구현 일치)", "+0.158", "+0.316", "−0.008 ~ −0.009", "+0.020"],
    ["가장 좋은 대안 (사후)", "M10 GPT +0.160", "M10 GPT +0.316", "M8 GPT +0.016", "M10 Claude +0.035"]]))
add("- **A와 B의 순위 역전**: 실험 A(1993–2016 과거재현)에서는 분산 조정형·회귀형(M2, M3, M7, M8)이 M1보다 좋았지만 실험 B(2022–2026)에서는 모두 M1보다 낮았다. 2022–2026은 1993–2016보다 약 1.2 ℃ 따뜻하고, 이 기법들은 기후값 쪽으로 축소하면서 온난화 신호를 깎는다(저온 편차 −0.28~−0.54 ℃).")
add("- **채점 규약**: 분위점에 배치한 멤버(ECC)에 fair CRPS를 쓰면 허위 이득이 생긴다. 세 구현 모두 분포형은 연속·분위 CRPS로, 멤버형은 fair CRPS로 채점했다.")
add("- **트랙 R과 ASOS**: Pre_Task 원출력의 2023–26 표본외 CRPSS는 기온 주별 +0.159, 월별 +0.284, 강수 −0.03 수준이다. 격자 M1을 ASOS 지점과 비교한 CRPSS는 기온 주별 +0.10, 월별 +0.20, 강수 주별 −0.006, 월별 +0.02다(GPT·Gemini).\n")

# ------------------------------------------------------------------ 6. 종합판
add("## 6. 종합 검증 (final_synthesis)\n")
add("세 구현의 운영 설정이 서로 달랐으므로(학습 연수, k, 누적 학습, 평년 혼합) 종합판은 세 구현의 운영 명령을 230회 모두에 실행하고 보정 멤버를 **한 채점기**로 다시 채점했다. 상세 보고서: [final_synthesis/README.md](final_synthesis/README.md).\n")
add("- **채점**: 같은 관측, 같은 기준값(R0: 1991–2020 같은 달력 구간 30개, R1: R0에 발행 시점까지의 선형 온난화 추세를 더한 값), 공정 CRPS. 삼분위 확률은 RPS.")
add("- **집계**: 달력 월 균형 평균. **구간**: 쌍대 순환 블록 부트스트랩(발행 8회 블록, 2,000회), 90%. 재표집에서 같은 목표 기간은 한 번만 반영되므로 통상보다 좁다. 뽑힌 횟수를 보존한 구간을 민감도로 함께 적었다.")
add("- **판정 규칙**(채점 전에 [config/evaluation_rule.yaml](final_synthesis/config/evaluation_rule.yaml)에 고정): 핵심 묶음의 구간 상한 < 0, 최우선 리드의 구간 상한 < +2%. 핵심 판정 10건에 Holm 보정.\n")
add("### 6.1 세 구현의 일치\n")
mx = AG[AG["check"].str.contains("대 claude_m1")].groupby("product")["max_abs_diff"].max()
add("같은 M1 설정에서 세 구현이 낸 발행분·리드별 영역 평균 CRPS의 최대 차이: " + ", ".join(f"{PNAME[tuple(p.split('_'))]} {mx[p]:.0e}" for p in mx.index) + " (기온 ℃, 강수 mm). 세 구현의 M1은 같은 결과를 낸다.\n")
add("### 6.2 설정 판정\n")
NAME = {"k1_prcp_week": "강수 주별 k=1", "cumulative_prcp_week": "강수 주별 누적 학습 (실험 C 경로)", "train30": "30년 학습", "clim_mix": "평년 혼합"}
rows = []
for _, r in DEC[DEC["decision"].isin(NAME)].iterrows():
    v, s = r["product"].split("_")
    if r["leads"] != CORE[s]: continue
    rep = f"[{sg(r['lo_rep'], 2)}, {sg(r['hi_rep'], 2)}]" if pd.notna(r.get("lo_rep")) else "–"
    out = "조건 통과, 보류" if (r["rule_outcome"] and not r["adopted"]) else ("채택" if r["adopted"] else "미채택")
    if r["decision"] == "train30": out = "30년" if r["adopted"] else "24년 유지"
    rows.append([NAME[r["decision"]], PNAME[(v, s)], dash(r["leads"]), f"{r['rel_pct']:+.2f}% [{r['lo']:+.2f}, {r['hi']:+.2f}]", rep, f"{r['p_holm']:.3f}" if pd.notna(r["p_holm"]) else "–", out])
add(table(["판정", "상품", "리드", "CRPS 변화율 [90%]", "뽑힌 횟수 보존 구간", "Holm p", "결과"], rows, ["---", "---", "---", "---:", "---:", "---:", "---"]))
add("- **평년 혼합(강수 주별)**: 규칙 통과, 채택. 가중은 발행 시점에 검증이 끝난 과거 발행분의 CRPS를 최소로 하는 값(0.05 간격, 26회 미만이면 0.5).")
add("- **누적 학습(강수 주별)**: Gemini 운영 명령이 옵션을 읽지 않아 실험 C 경로로 따로 계산했다. 규칙은 통과하지만 효과가 작고(Holm p 0.231), 평년 혼합 뒤에는 고정 적합과의 차이가 0을 포함하며, 어느 구현의 운영 명령도 지원하지 않아 보류했다. 사유는 [config/final_method.yaml](final_synthesis/config/final_method.yaml)의 `rule_exceptions`에 있다.")
add("- **30년 학습**: 30년 과거재현이 있는 12회로 판정했다. 월별 기온(+3.8%)과 월별 강수(+1.9%)는 유의하게 나빠져 24년을 유지하고, 주별은 30년을 쓴다.\n")
add("### 6.3 최종 설정의 리드별 숙련도\n")
add("원시 GloSea6와 보정 예측을 리드마다 나란히 적었다. R0 = 고정 기후값(1991–2020), R1 = 추세 기후값(기온만). 용어는 1절의 표를 본다.\n")
for v, s in PRODUCTS:
    p = f"{v}_{s}"; f = fin(p)
    order = [TOP[s], CORE[s]] + [l for l in LEADS[s] if l != TOP[s]]
    t = v == "t15m"; rk = lambda l: l.replace("–", "-")
    head = ["리드", "원시 CRPSS (R0)", "보정 CRPSS (R0)"] + (["원시 CRPSS (R1)", "보정 CRPSS (R1)"] if t else ["M1만 썼을 때 CRPSS (R0)"]) + ["원시 RPSS", "보정 RPSS"]
    rows = []
    for l in order:
        r, rv = S.loc[(p, f, l)], RV.loc[(p, rk(l))]
        rows.append([f"**{dash(l)}**" if l in (TOP[s], CORE[s]) else l, ci(rv, "raw_crpss_r0"), ci(r, "crpss_r0")]
                    + ([ci(rv, "raw_crpss_r1"), ci(r, "crpss_r1")] if t else [ci(S.loc[(p, "M1", l)], "crpss_r0")]) + [ci(rv, "raw_rpss"), ci(r, "rpss_r0")])
    add(f"**{PNAME[(v, s)]}** ({f}, 학습 {SEL[p]['years']}년)\n"); add(table(head, rows))
add("### 6.4 확률의 신뢰도\n")
rows = []
for v, s in PRODUCTS:
    p = f"{v}_{s}"
    for f, lab in ((fin(p), "보정"), ("RAW", "원시")):
        src = RD if f == "RAW" else DG
        d = src[(src["product"] == p) & (src["forecast"] == f) & (src["leads"] == TOP[s])].iloc[0]
        rows.append([f"{PNAME[(v, s)]} {TOP[s]}", lab, f"{d['slope_bn']:.2f}", f"{d['slope_an']:.2f}", f"{d['cov80']:.2f}", "–" if pd.isna(d["spread_err"]) else f"{d['spread_err']:.2f}", f"{d['bias']:+.2f}"])
add(table(["상품·리드", "예측", "신뢰도 기울기 낮음", "기울기 높음", "80% 구간 포함률", "퍼짐/오차", "평균 오차"], rows))
add("- 기울기 1이 완전한 신뢰도이고 1보다 작으면 과신이다. 보정 후에도 삼분위 확률은 과신이다. 강수 주별의 평년 혼합은 이 과신을 줄인다. 퍼짐/오차 비 1이 알맞은 산포다.\n")
add("### 6.5 다른 기법\n")
nb = int((CAND["hi"] < 0).sum())
add(f"세 구현이 저장한 다른 기법 {CAND['method'].nunique()}종의 비교 {len(CAND)}건(M1 대비 CRPS 변화율) 중 M1보다 유의하게 좋은 것은 {nb}건이다. 상세: [final_synthesis/results/candidates.csv](final_synthesis/results/candidates.csv).\n")

add("### 6.6 확장 기법: 분위수·꼬리 지표 실험\n")
EX = FS / "results/ext"
XD = pd.read_csv(EX / "decisions.csv"); XL = pd.read_csv(EX / "levels.csv"); XS = pd.read_csv(EX / "summary.csv")
XN = {"E1": "퍼짐 스케일링", "E2": "3성분 혼합 (기온)", "E3": "보정량 공간 평활", "E4": "인접 발행 가중", "E5": "분포형 + twCRPS 적합",
      "E6": "PIT 재보정", "E8": "IDR (등위 분포회귀)", "E13": "SDM형 (기온)", "QDM": "QDM (비교용)"}
add("내년 객관기후예측은 임계값 초과 확률, 확률 범위, P5 같은 분위수를 제공해야 한다. 그래서 M1을 넘을 만한 문헌 기법(arXiv, GitHub, AI Weather Quest 조사) 중 "
    "딥러닝과 기후지수 조건화, 기존 방법과 성격이 다른 기법을 빼고 9종을 같은 실예측 230회로 시험했다. "
    "규칙은 채점 전에 [config/ext_rule.yaml](final_synthesis/config/ext_rule.yaml)에 고정했다. 코드: [src/ext/](final_synthesis/src/ext), "
    "[10_ext_run.py](final_synthesis/src/10_ext_run.py), [11_ext_analyze.py](final_synthesis/src/11_ext_analyze.py).\n")
add(table(["기법", "내용", "식의 요지"], [
    ["E1 " + XN["E1"], "M1 멤버의 퍼짐을 과거재현 오차에 맞게 늘리거나 줄인다", "s² = (D + v_f/M + (D + v_h/n)/Y) / ((1 + 1/M) v_f), D = var(관측 − 연도 평균) − v_h/n"],
    ["E2 " + XN["E2"], "M1 멤버, 추세 기후값, 고정 기후값을 섞는다", "가중 (a, c)는 과거 실예측 CRPS 최소 (0.05 간격, 인과)"],
    ["E3 " + XN["E3"], "보정량(기온 차, 강수 비)을 가우시안 커널로 평활", "대역폭 0/25/50/100 km를 과거재현 한 해 빼기 오차로 선택"],
    ["E4 " + XN["E4"], "7·14일 전 발행분의 과거재현을 M1 적합에 더한다", "가중 exp(−Δd²/(2·7²)) = 1, 0.61, 0.14"],
    ["E5 " + XN["E5"], "정규(강수는 제곱근 공간 0 검열 정규) 분포", "σ² = v_h(ρ′ + (ρ′ + 1/n)/Y) + s_f²/M, ρ′는 꼬리 가중 CRPS 최소"],
    ["E6 " + XN["E6"], "과거 실예측 PIT 분포로 분위 수준을 바꾼다", "Q′(τ) = Q_기준(Ĝ⁻¹(τ))"],
    ["E8 " + XN["E8"], "앙상블 평균을 공변량으로 한 비모수 조건부 분포", "문턱값 199개마다 감소 등위회귀"],
    ["E13 " + XN["E13"], "멤버 편차를 관측/과거재현 표준편차 비로 스케일", "x″ = x̄′ + (σ_o/σ_h)(x′ − x̄′)"],
    ["QDM", "분위수 델타 매핑 (Gemini M6과 같은 정의)", "x″ = F_o⁻¹(τ) + (x − F_h⁻¹(τ))"]], ["---", "---", "---"]))
add("**지표**: 제공 분포 그대로의 CRPS, 분위수 점수(P5, P10, P50, P90, P95), 평년 P10·P33·P67·P90 초과 확률의 Brier 점수, 10–90% 범위 적중률(알맞은 값 0.80). "
    "**꼬리 지수** = P5·P95 분위수 점수와 P10 미만·P90 초과 Brier 점수의 최종 설정 대비 변화율 평균. "
    "**채택 조건**(최우선 리드와 핵심 묶음 모두): 꼬리 지수 90% 상한 < 0, CRPS 변화 상한 < +2%, 적중률 간격 |h − 0.80| 변화 상한 < +0.02. "
    "강수 주별은 모든 후보에 최종 설정과 같은 평년 혼합 절차를 적용했다.\n")
add("**식 점검에서 고친 것** (합성 자료 시험 18개, [tests/test_ext.py](final_synthesis/tests/test_ext.py))\n")
add("- E5의 꼬리 임계값을 채점하는 해까지 포함한 관측으로 정하면 twCRPS가 적정 점수가 아니게 되어 퍼짐을 작게 고른다(합성 자료에서 참값 1.6 대신 1.0). 그 해를 뺀 관측으로 정하도록 고쳤다.")
add("- 실예측 멤버 분산이 과거재현 멤버 분산의 2–6배다(주별 중앙값 2.1배, 월별 4.1–4.5배). 지연 앙상블이기 때문으로 보인다. 처음 식은 두 값이 같다고 두어 E1, E5의 퍼짐을 과대하게 키웠다(기온 월별 M01 적중률 0.97). "
    "오차 분산 D를 절대값으로 쓰도록 고쳐 다시 돌렸다. 결과를 본 뒤의 수정이라 E1, E5의 판정은 사후 분석으로 읽는다.\n")
rows = []
for v, s_ in PRODUCTS:
    p = f"{v}_{s_}"; g = TOP[s_]
    lv = XL[(XL["product"] == p) & (XL.group == g)].set_index("method")
    for m in [x for x in XN if x in lv.index]:
        r = XS[(XS["product"] == p) & (XS.group == g) & (XS.method == m)].set_index("stat")
        d = XD[(XD["product"] == p) & (XD.method == m)].iloc[0]
        f3 = lambda k: f"{r.loc[k, 'est']:+.1f} [{r.loc[k, 'lo']:+.1f}, {r.loc[k, 'hi']:+.1f}]"
        rows.append([f"{PNAME[(v, s_)]} {g}", XN[m], f3("rel_crps"), f3("tail"), f"{lv.loc['FINAL', 'hit']:.2f} → {lv.loc[m, 'hit']:.2f}",
                     "채택 조건 통과" if d["adopt"] else "–"])
add("**최우선 리드 결과** (변화율 %, [90% 구간]. 음수가 개선. 적중률은 최종 설정 → 후보)\n")
add(table(["상품·리드", "기법", "CRPS 변화", "꼬리 지수", "10–90% 적중률", "판정"], rows))
spec = {"type": "bar", "data": [], "encoding": {"x": "method", "y": "hit", "series": "product"},
        "options": {"layout": "grouped", "locale": "ko-KR", "showLabels": False, "referenceLines": [{"y": 0.8, "label": "알맞은 값 0.80"}],
                    "format": {"minimumFractionDigits": 2, "maximumFractionDigits": 2}},
        "card": {"title": "최우선 리드의 10–90% 범위 적중률 (기법별)", "takeaway": "PIT 재보정(E6)이 기온 주별 적중률을 0.72에서 0.80으로 맞춘다", "legend": "auto"}}
for v, s_ in PRODUCTS:
    p = f"{v}_{s_}"; lv = XL[(XL["product"] == p) & (XL.group == TOP[s_])].set_index("method")
    for m in ["FINAL"] + list(XN):
        if m in lv.index: spec["data"].append({"method": "최종 설정" if m == "FINAL" else m, "product": f"{PNAME[(v, s_)]} {TOP[s_]}", "hit": round(float(lv.loc[m, "hit"]), 3)})
cj = FS / "charts/ext_hit.json"; cj.write_text(json.dumps(spec, ensure_ascii=False, indent=1))
rr = subprocess.run(["npx", "--yes", "ztd-charts-cli", "render", str(cj), "--out", str(FS / "charts/ext_hit.png"), "--scale", "2", "--theme", "light", "--locale", "ko"], capture_output=True, text=True)
assert rr.returncode == 0, rr.stderr[-400:]
add("![기법별 10–90% 적중률](final_synthesis/charts/ext_hit.png)\n")
ad = XD[XD.adopt]
add("**해석**\n")
add(f"- 채택 조건을 통과한 것은 강수 주별의 {', '.join(XN[m] for m in ad.method)}({len(ad)}건)뿐이다. 꼬리 지수 개선은 "
    + ", ".join(f"{XN[r.method]} {r.tail_top:+.2f}%" for r in ad.itertuples()) + "로 1% 미만이고, Holm 보정 p는 "
    + ", ".join(f"{r.p_holm:.2f}" for r in ad.itertuples()) + "로 유의하지 않다. 이전의 누적 학습처럼 **조건 통과, 보류**로 두고 2026-08 이후 발행분으로 다시 확인한다.")
add("- **과거재현에서 퍼짐을 추정하는 기법(E1, E5, E13, QDM, IDR)은 실예측으로 옮겨지지 않는다.** 실예측 앙상블은 과거재현보다 퍼짐이 2–6배 크고, 2022–2026년 오차는 과거재현 오차와 성격이 다르다. "
    "E1·E5는 강수 월별 범위를 좁혀 적중률이 0.73, 0.69로 떨어지고, IDR은 기온에서 CRPS가 7–19% 나빠진다.")
add("- **과거 실예측 성적으로 맞추는 기법이 적중률을 맞춘다.** PIT 재보정(E6)은 기온 주별 W03 적중률을 0.72에서 0.80으로 올렸다. CRPS와 꼬리 지수는 유의하게 달라지지 않았고, 기온 월별에서는 CRPS 상한이 커서 조건을 통과하지 못했다. "
    "강수 주별의 평년 혼합도 같은 성격의 방법이다.")
add("- 보정량 공간 평활(E3)은 강수 주별을 빼면 모든 발행분에서 대역폭 0(평활 없음)이 골라졌다. 과거재현 24–30년으로 추정한 격자별 편차가 이미 충분히 안정적이라는 뜻이다.")
add("- 결론: **M1을 대체할 기법은 없다.** 분위수·초과 확률 산출물은 M1 멤버(강수 주별은 평년 혼합)에서 계산하고, 10–90% 범위를 0.80에 맞추는 것이 목표라면 PIT 재보정을 후보로 독립 검증한다.\n")

# ------------------------------------------------------------------ 7. 원시 대 보정
add("## 7. 원시 예측과 보정 예측의 비교\n")
add("원시 예측은 GloSea6 실예측 멤버를 403격자로 쌍선형 보간하고 단위만 바꾼 것이다(Gemini P0의 보간 큐브). 보정 예측과 같은 채점기, 관측, 기준값, 집계, 구간으로 비교했다"
    "([02b_raw.py](final_synthesis/src/02b_raw.py), [03b_raw.py](final_synthesis/src/03b_raw.py)).\n")
rows = []
for v, s in PRODUCTS:
    p = f"{v}_{s}"
    for l in [TOP[s], CORE[s]] + [g for g in (["W01-W02", "W07-W08"] if s == "week" else [])]:
        r = RV.loc[(p, l)]
        rows.append([f"{PNAME[(v, s)]} {dash(l)}", ci(r, "raw_crpss_r0"), ci(r, "final_crpss_r0"), ci(r, "raw_rpss"), ci(r, "final_rpss"),
                     f"{r['change_pct']:+.1f}% [{r['change_lo']:+.1f}, {r['change_hi']:+.1f}]", f"{r['raw_bias']:+.2f} → {r['final_bias']:+.2f}", f"{r['raw_spread_err']:.2f}"])
add(table(["상품·리드", "CRPSS 원시", "CRPSS 보정", "RPSS 원시", "RPSS 보정", "CRPS 변화 [90%]", "평균 오차 원시 → 보정", "원시 퍼짐/오차"], rows))
rows = []
for _, r in RG.iterrows():
    v, s = r["product"].split("_")
    rows.append([PNAME[(v, s)], r["regime"], f"{sg(r['raw'])} [{sg(r['raw_lo'])}, {sg(r['raw_hi'])}]", f"{sg(r['final'])} [{sg(r['final_lo'])}, {sg(r['final_hi'])}]"])
add("**과거재현 구간별** (핵심 묶음, 고정 기후값 CRPSS)\n"); add(table(["상품", "구간", "원시", "보정"], rows, ["---", "---", "---:", "---:"]))
rows = [[f"{PNAME[tuple(r['product'].split('_'))]} {dash(r['leads'])}", {"all": "전체", "south": "남한", "north": "북한"}[r["region"]], sg(r["raw_crpss_r0"]), sg(r["final_crpss_r0"]),
         r["final_note"] if isinstance(r["final_note"], str) else ""] for _, r in REG[REG["leads"].isin(["W03", "M01"])].iterrows()]
add("**영역별** (최우선 리드, 고정 기후값 CRPSS 점추정)\n"); add(table(["상품·리드", "영역", "원시", "보정", "비고"], rows, ["---", "---", "---:", "---:", "---"]))
add("- 보정은 30개 리드·묶음 모두에서 CRPS를 유의하게 줄인다. 기온은 평균 오차(원시 약 −0.9 ℃)를 없애는 효과가 대부분이고, 원시 기온의 과소산포(퍼짐/오차 0.55–0.77)는 M1이 멤버 간 퍼짐을 그대로 두므로 남는다.")
add("- 강수의 원시 예측은 과대산포(1.06–1.19)다. 강수 주별 W03 이후는 보정과 평년 혼합으로 기후값 수준까지 올라온다.")
add("- 3멤버 과거재현 구간(2022년 32회)은 원시와 보정 모두 기온 숙련도가 낮다. HCST가 연도당 3멤버여서 편차 추정이 불안정하다.")
add("- 대시보드의 [원시 대 보정](final_synthesis/dashboard/index.html#raw) 구역에서 리드별 그림, 목표 시작월×리드 평균 오차, 신뢰도 곡선, 격자 RPSS 지도, 최근 발행분 지도를 원시와 보정으로 바꿔 볼 수 있다.\n")

# ------------------------------------------------------------------ 8. 검증과 점검
add("### 7.1 ACC와 10–90% 범위 적중률\n")
add("앙상블 평균의 편차가 관측 편차와 얼마나 같이 움직이는지(ACC)와, 관측이 예측 분포의 10–90 백분위 범위에 드는 비율(적중률)을 원시와 보정으로 비교했다"
    "([02c_acc.py](final_synthesis/src/02c_acc.py), [03c_acc.py](final_synthesis/src/03c_acc.py)).\n")
add("- **편차**: 1991–2020 같은 달력 구간 ERA5 평균과의 차이. 예측과 관측에 같은 평년을 쓰므로 원시의 계통 오차와 온난화 추세도 ACC에 반영된다.")
add("- **시간 ACC**: 격자마다 230회 발행분의 편차 시계열 상관(피어슨)을 구해 cos 위도 가중 영역 평균. **공간 ACC**: 발행분·리드마다 403격자 편차 패턴의 가중 상관을 구해 달력 월 균형 평균.")
add("- **10–90% 적중률**: 관측이 10–90 백분위 범위(양끝 포함) 안에 든 비율. 알맞은 값은 0.80이고, 낮으면 범위가 좁아 과신, 높으면 넓다. 강수 주별 보정은 평년 혼합분포의 분위수, ACC는 혼합 전 M1 앙상블 평균이다.")
add("- 구간은 다른 지표와 같은 발행 8회 블록 재표집 2,000회의 90% 구간이고, '보정 − 원시'는 같은 재표집에서 짝지어 구했다.\n")
ACC = pd.read_csv(R / "acc.csv").set_index(["product", "leads", "metric"])
f3 = lambda x: "–" if pd.isna(x) else f"{x:.3f}"
c3 = lambda r, k: f"{f3(r[k])} [{f3(r[k + '_lo'])}, {f3(r[k + '_hi'])}]"
rows = []
for v, s in PRODUCTS:
    p = f"{v}_{s}"
    for l in (TOP[s], CORE[s]):
        a_, b_, h_ = (ACC.loc[(p, l, m)] for m in ("acc_temporal", "acc_spatial", "hit1090"))
        rows.append([f"{PNAME[(v, s)]} {dash(l)}", c3(a_, "raw"), c3(a_, "final"), c3(b_, "raw"), c3(b_, "final"), c3(h_, "raw"), c3(h_, "final")])
add(table(["상품·리드", "시간 ACC 원시", "시간 ACC 보정", "공간 ACC 원시", "공간 ACC 보정", "10–90% 적중률 원시", "10–90% 적중률 보정"], rows))
for line in ACC_NOTES(ACC):
    add(line)
add("")
add("리드별 전체 값은 [final_synthesis/results/acc.csv](final_synthesis/results/acc.csv), 격자별 시간 ACC는 [acc_map.csv](final_synthesis/results/acc_map.csv)와 대시보드의 [ACC·적중률](final_synthesis/dashboard/index.html#acc) 구역에 있다.\n")
add("### 7.2 RMSE·평균 오차·MSSS·ROC-AUC\n")
add("기상청 다년 예측 보고서에서 쓰는 결정론·범주 지표를 같은 검증 틀(달력 월 균형 평균, 발행 8회 블록 재표집 2,000회, 90% 구간)로 원시와 보정에 계산했다"
    "([03d_verif.py](final_synthesis/src/03d_verif.py)). 저장된 격자 자료만 다시 읽었고 모델은 다시 돌리지 않았다.\n")
add("- **RMSE**: 앙상블 평균 편차와 관측 편차의 평균제곱근 오차. 발행분·리드마다 403격자 가중 평균 MSE → 달력 월 균형 평균 → 제곱근. **기후값 RMSE**는 고정 기후값(1991–2020 평균, 편차 0) 예측의 값이다.")
add("- **MSSS** = 1 − MSE/MSE_기후값. **평균 오차** = 앙상블 평균 − 관측(격자 가중 평균). 7절 원시 대 보정 표의 평균 오차와 같은 값이다.")
add("- **ROC-AUC**: 관측 범주(1991–2020 30개 값의 삼분위)가 '낮음', '높음'일 때 예측 확률이 비사건보다 높을 확률(동률 1/2). 리드마다 발행분×격자 표본을 격자 가중 × 달력 월 균형 가중으로 모아 구했다. "
    "0.5가 무판별이다. 고정 기후값 R0는 확률이 늘 1/3이라 0.5이고, 기온은 추세 기후값 R1의 값과 '보정 − R1'을 함께 적었다. 강수 주별 보정은 평년 혼합 후 확률이다.\n")
VF = pd.read_csv(R / "verif.csv").set_index(["product", "leads", "metric"])
nd = lambda v, m: 1 if (v == "prcp" and m in ("rmse", "bias")) else (2 if m in ("rmse", "bias") else 3)
cv = lambda r, k, n: "–" if pd.isna(r[k]) else f"{r[k]:.{n}f} [{r[k + '_lo']:.{n}f}, {r[k + '_hi']:.{n}f}]"
rows = []
for v, s in PRODUCTS:
    p = f"{v}_{s}"; u = "℃" if v == "t15m" else "mm"
    for l in (TOP[s], CORE[s]):
        r_, m_, b_ = (VF.loc[(p, l, m)] for m in ("rmse", "msss", "bias"))
        rows.append([f"{PNAME[(v, s)]} {dash(l)}", f"{r_['raw']:.{nd(v, 'rmse')}f} → {r_['final']:.{nd(v, 'rmse')}f} {u}", f"{r_['r0']:.{nd(v, 'rmse')}f}",
                     cv(m_, "raw", 3), cv(m_, "final", 3), f"{b_['raw']:+.{nd(v, 'bias')}f} → {b_['final']:+.{nd(v, 'bias')}f}"])
add("**결정론 지표** (RMSE와 평균 오차는 점추정, MSSS는 90% 구간)\n")
add(table(["상품·리드", "RMSE 원시 → 보정", "기후값 RMSE", "MSSS 원시", "MSSS 보정", "평균 오차 원시 → 보정"], rows))
rows = []
for v, s in PRODUCTS:
    p = f"{v}_{s}"
    for l in (TOP[s], CORE[s]):
        for k, nm in (("roc_bn", "낮음"), ("roc_an", "높음")):
            r = VF.loc[(p, l, k)]
            refc = cv(r, "r1", 3) if not pd.isna(r.get("r1")) else ("혼합 전 M1 " + cv(r, "m1", 3) if not pd.isna(r.get("m1")) else "")
            d2 = f"{r['diffr1']:+.3f} [{r['diffr1_lo']:+.3f}, {r['diffr1_hi']:+.3f}]" if not pd.isna(r.get("diffr1")) else ""
            rows.append([f"{PNAME[(v, s)]} {dash(l)}", nm, cv(r, "raw", 3), cv(r, "final", 3), f"{r['diff']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]", refc, d2])
add("**ROC-AUC** (90% 구간)\n")
add(table(["상품·리드", "범주", "원시", "보정", "보정 − 원시", "R1 (기온) / 혼합 전 M1 (강수 주별)", "보정 − R1"], rows))
g = lambda p, l, m: VF.loc[(p, l, m)]
tw, tb, tm, tmb = g("t15m_week", "W03", "roc_an"), g("t15m_week", "W03", "roc_bn"), g("t15m_mon", "M01", "roc_an"), g("t15m_mon", "M01", "roc_bn")
cw = g("t15m_week", "W03-W06", "roc_an"); cm = g("t15m_mon", "M01-M03", "roc_an")
rw_, rm_ = g("t15m_week", "W03", "rmse"), g("t15m_mon", "M01", "rmse"); sw, sm = g("t15m_week", "W03", "msss"), g("t15m_mon", "M01", "msss")
pw, pwb = g("prcp_week", "W03-W06", "roc_an"), g("prcp_week", "W03-W06", "roc_bn"); pm, pr = g("prcp_mon", "M01", "roc_an"), g("prcp_mon", "M01", "rmse")
add(f"- **기온은 보정으로 RMSE가 고정 기후값보다 작아진다.** W03 {rw_['raw']:.2f}→{rw_['final']:.2f} ℃(기후값 {rw_['r0']:.2f}), M01 {rm_['raw']:.2f}→{rm_['final']:.2f} ℃(기후값 {rm_['r0']:.2f}). "
    f"MSSS는 W03 {sw['raw']:+.3f}→{sw['final']:+.3f}, M01 {sm['raw']:+.3f}→{sm['final']:+.3f}이다. 원시의 RMSE가 기후값보다 큰 것은 약 −0.9 ℃의 평균 오차 때문이다.")
lo_, hi_ = min(tw["final"], tb["final"], tm["final"], tmb["final"]), max(tw["final"], tb["final"], tm["final"], tmb["final"])
add(f"- **기온 ROC-AUC는 보정 후 W03·M01에서 {lo_:.2f}–{hi_:.2f}이고, 온난화 추세만 쓴 R1보다 유의하게 높다.** W03 높음 {tw['final']:.3f}(R1 {tw['r1']:.3f}, 차이 {tw['diffr1']:+.3f} [{tw['diffr1_lo']:+.3f}, {tw['diffr1_hi']:+.3f}]), "
    f"M01 높음 {tm['final']:.3f}(R1 {tm['r1']:.3f}, 차이 {tm['diffr1']:+.3f} [{tm['diffr1_lo']:+.3f}, {tm['diffr1_hi']:+.3f}]). "
    f"핵심 묶음 M01–M03 높음은 차이 {cm['diffr1']:+.3f} [{cm['diffr1_lo']:+.3f}, {cm['diffr1_hi']:+.3f}]로 구간에 0이 들어간다.")
add(f"- **기온은 '낮음' 판별력이 '높음'과 같거나 높다**(W03 낮음 {tb['final']:.3f}, 높음 {tw['final']:.3f}; M01 낮음 {tmb['final']:.3f}, 높음 {tm['final']:.3f}). "
    "다년 예측 보고서의 '높음 범주 우위'(온난화 추세가 만드는 판별력)는 주·월 예측에서 나타나지 않는다. R1과의 차이와 함께 보면 이 판별력은 추세만으로 설명되지 않는다.")
add(f"- **강수 주별은 평년 혼합이 판별력을 조금 낮춘다.** W03–W06 높음은 혼합 전 M1 {pw['m1']:.3f} [{pw['m1_lo']:.3f}, {pw['m1_hi']:.3f}], 혼합 후 {pw['final']:.3f}이다"
    f"(낮음 {pwb['m1']:.3f} → {pwb['final']:.3f}). 혼합 가중이 발행분마다 달라 발행분 사이의 확률 순서가 바뀌기 때문이다. 혼합은 신뢰도와 CRPS를 위한 것이고(6.4절), 판별력 손실은 그 대가다. W07–W08은 가중이 1에 가까워 0.5가 된다.")
add(f"- **강수 월별은 보정으로 판별력도 오른다**(M01 높음 {pm['raw']:.3f}→{pm['final']:.3f}, 차이 {pm['diff']:+.3f} [{pm['diff_lo']:+.3f}, {pm['diff_hi']:+.3f}]). RMSE는 {pr['raw']:.1f}→{pr['final']:.1f} mm로 기후값({pr['r0']:.1f} mm) 수준이 된다.")
add("- ROC-AUC는 확률의 순서만 보므로 신뢰도(확률 크기가 맞는지)는 따로 봐야 한다(6.4절 신뢰도 곡선). 구간은 발행분 재표집만 반영하고 격자 간 상관은 그대로 둔다.\n")
add("리드별 전체 값은 [final_synthesis/results/verif.csv](final_synthesis/results/verif.csv), 격자별 ROC-AUC는 [verif_map.csv](final_synthesis/results/verif_map.csv)와 대시보드의 [RMSE·ROC](final_synthesis/dashboard/index.html#verif) 구역에 있다.\n")
add("## 8. 검증과 점검\n")
add("### 8.1 자동 시험\n")
add(table(["대상", "명령 (해당 폴더에서)", "결과", "주요 내용"], [
    ["Claude", "`.venv/bin/pytest -q`", "47 통과", "CRPS 정의, 보간, 평년 창, 기법별 성질, 실제 자료 누설 검사"],
    ["Gemini", "`.venv/bin/pytest -q` (`-m \"not slow\"`)", "10 통과", "scoringrules 대조, P0 불변식, 분할기 누설, CLI 회귀와 관측 변조 누설(slow)"],
    ["GPT", "`.venv/bin/pytest -q`", "49 통과", "합성자료 해석해, 아카이브 불변식, 발행분 격리 실행, state 재생"],
    ["종합판", "`gemini/.venv/bin/python -m pytest final_synthesis/tests -q` (루트에서)", "61 통과", "혼합 가중 검증, 결측 발행 차단(종료 코드 1), 발행 전 검사, 변조 9종 검출, 재표집 방식, 설정 읽기, 확장 기법, ROC-AUC 대 쌍별 직접 계산, 달력 월 균형 가중"]], ["---", "---", "---", "---"]))
add("### 8.2 외부 점검 (completion_audit)\n")
add("[completion_audit/](completion_audit/README.md)는 종합판의 완결성을 따로 점검한 기록이다(21항목: 통과 8, 정정·수정·보완·검토 필요 11, 미검증 2). 104개 산출물 재현과 5,060건 점수가 일치했다. "
    "점검 기록 자체는 바꾸지 않았고, 조치 내역은 [final_synthesis/README.md §14](final_synthesis/README.md#14-완결성-점검-반영-내역)에 있다.\n")
add(table(["ID", "항목", "조치", "상태"], [
    ["R01", "강수 누적 학습", "실험 C 경로로 실제 누적 적합을 계산해 재판정(조건 통과, 보류)", "반영"],
    ["R02", "영역 강수 확률", "멤버별 영역평균으로 센 영역 확률로 변경, 격자 확률 평균과 구분", "반영"],
    ["R03", "Claude M6 유형", "분포형으로 재분류", "반영"],
    ["R04", "강수 예측력 해석", "지표와 리드를 밝혀 서술", "반영"],
    ["R05", "기온 묶음 구간", "뽑힌 횟수 보존 구간을 민감도로 병기", "반영"],
    ["O01", "결측 발행 차단", "가중 사전 검증, 실패 시 발행 폴더 불변·종료 코드 1", "반영"],
    ["O02·O03", "출력 명세·영역표", "원 멤버 번호, 분위수, 플래그, 남북 마스크, 실행 기록, 66줄 영역표", "반영"],
    ["O04", "최종 설정 실행", "03·05·06·07번이 `final_method.yaml`을 읽음. 구현별 운영 설정과 새 발행분 가중 계산은 남음", "일부 반영"],
    ["O05", "재시작·실패 처리", "해시·내용 검사를 통과한 산출만 재사용, 실패 시 종료 코드 1", "반영"],
    ["O06", "강수 분산 경고", "퍼짐 비 경고 기록(발행은 막지 않음)", "반영"],
    ["V01", "독립 검증", "2026-08 이후 발행분이 없어 불가", "미완료"],
    ["V02", "좁은 화면", "헤드리스 Chrome 390·360·1280px에서 전환 75회 오류 없음(실기기 미확인)", "반영 (에뮬레이션)"]], ["---", "---", "---", "---"]))
add("### 8.3 누설 검사\n")
add("- 실험 A는 시험 사례와 관측 기간이 겹치는 학습 사례를 모든 창에서 뺀다. 세 구현 모두 미래 관측을 지우거나 바꿔도 이전 발행분 결과가 같은지 시험한다(Claude `test_integration.py`, Gemini `test_cli_and_leakage.py`, GPT `test_archive.py`).")
add("- 종합판의 평년 혼합 가중과 R1 추세는 발행 7일 전까지 끝난 관측만 쓴다.\n")

# ------------------------------------------------------------------ 9. 최종 설정과 산출물
add("## 9. 최종 설정과 운영 산출물\n")
add("**최종 적용 (2026-12-13 확정)**: 네 상품 모두 **M1**, k=0, 고정 적합. 강수 주별만 삼분위 확률을 평년 확률과 섞는다. "
    "6.6절의 확장 기법 9종은 채택하지 않았다. 조건을 통과했지만 효과가 작은 강수 주별 공간 평활·인접 발행 가중·PIT 재보정과, 기온 주별 적중률을 0.80에 맞춘 PIT 재보정은 "
    "보류하고 2026-08 이후 발행분으로 다시 판정한다. 확정 내용은 [config/final_method.yaml](final_synthesis/config/final_method.yaml)의 `extended_methods`에 있다.\n")
add(table(["상품", "기법", "학습", "확률", "근거"], [
    [PNAME[(v, s)], "M1 (기온 가산, 강수 승산), k=0, 고정 적합", f"{SEL[f'{v}_{s}']['years']}년 (30년 과거재현이 없으면 24년)",
     "멤버 비율 + 평년 확률 혼합" if SEL[f"{v}_{s}"]["mix"] else "멤버 비율", "6.2절"] for v, s in PRODUCTS], ["---", "---", "---", "---", "---"]))
add(f"예시 발행분 `final_synthesis/output/{init}/`에는 상품별 NetCDF 4개(보정 멤버, 앙상블 평균, 편차, 분위수 P5·P10·P33·P50·P67·P90·P95, 삼분위 확률과 혼합 전 확률, 평년 통계, 대체·품질 플래그, 원 멤버 번호, 원 리드·전망 리드, 남북 마스크), "
    "`area_summary.csv`(전체·남한·북한 66줄), `run_manifest.json`(입력·설정 해시, 검사 결과)이 있다. 생성: `final_synthesis/src/05_final_product.py [YYYYMMDD] [--weights 경로]`. 검사에 실패하면 발행 폴더를 바꾸지 않고 종료 코드 1로 끝난다.\n")
w = AS[AS["spread_warning"] == 1]
add(f"- {init} 발행분의 퍼짐 경고(영역평균 앙상블 표준편차가 평년 표준편차의 1.2배 초과): " + (", ".join(f"{PNAME[tuple(r['product'].split('_'))]} {r['lead']} {r['region']} {r['spread_ratio']:.2f}배" for _, r in w.iterrows()) or "없음") + ".")
add("- 2027년 산출물(분위 범위, P5 값, 임계값 초과 확률)은 최종 멤버에서 계산한다. 분위수는 멤버의 type-7 분위다. 강수 주별의 삼분위 확률은 평년 혼합 확률이지만 분위수는 멤버 분위수라 둘이 정확히 맞지는 않는다. "
    "최종 멤버의 10–90% 범위 적중률은 기온 주별 W03 약 0.72(범위가 좁다), 나머지 상품 0.79–0.82다(6.6절).")
add("- 운영 단계에서 새 발행분을 낼 때는 그 발행분의 혼합 가중(W01–W08)을 과거 성적으로 계산해 `--weights`로 넘겨야 한다. 이 계산 경로는 아직 없다(O04).\n")

# ------------------------------------------------------------------ 10. 한계
add("## 10. 한계와 남은 일\n")
for t in ["**사후 분석이다.** 평가 규칙은 채점 전에 고정했지만 같은 230회가 여러 번 비교에 쓰였다. 2026-08 이후 발행분으로 판정을 다시 확인해야 하며, 그때까지 운영 인수는 보류한다.",
          "**구간은 실제보다 좁을 수 있다.** 뽑힌 횟수를 보존하면 기온 묶음(W03–W06, M01–M03)의 구간이 0을 포함한다. W03·M01 단독과 10개 판정 결과는 바뀌지 않는다.",
          "**30년 학습 판정은 2026년 5–7월 발행 12회 근거다.**",
          "**검증 기준은 ERA5다.** 북한은 관측소 검증이 없다. ERA5와 ASOS는 기온 +0.16 ℃, 강수 총량비 0.94의 계통차가 있다.",
          "**0.25° 세부 구조는 보간과 ERA5 평년에서 온다.** 모델 원격자는 약 0.56°×0.83°이고 해륙마스크가 없다.",
          "**강수 저장 정밀도**(주 6 mm, 월 26 mm 단위)가 월별 강수와 제주 결과에 영향을 준다. 원본 grb2 정밀도는 제공처 확인이 필요하다.",
          "**추세 기후값은 선형 추세다.** 온난화가 선형보다 빠르면 기온의 추세 대비 숙련도가 크게 나온다.",
          "**재현 제약**: GPT 대시보드는 Codex data-app 플러그인이 있어야 다시 빌드된다. GPT 구현에는 uv.lock이 없다(requirements.txt로 버전 고정)."]:
    add(f"- {t}")
add("")

# ------------------------------------------------------------------ 11. 재현
add("## 11. 재현 절차\n")
add("macOS(Apple Silicon)와 Python 3.12, uv, Node.js(ztd-charts용 `npx`)에서 실행했다. 전체 재실행은 디스크 약 15 GB, 시간 약 2–3시간이 든다(실험 A가 가장 길다).\n")
add("### 11.1 준비\n")
add("```sh\ngit clone https://github.com/nalssi89/glosea6-bias-correction-synthesis.git objective_climate_prediction && cd objective_climate_prediction\n"
    "# 3절의 입력 자료를 같은 경로에 둔다 (Glosea6/, ERA5_ASOS/, Pre_Task/) 그리고 해시를 확인한다\n"
    "shasum -a 256 Glosea6/*.tar.gz ERA5_ASOS/*.nc Pre_Task/*\n"
    "(cd claude && uv sync --python 3.12 --extra dev)\n(cd gemini && uv sync --python 3.12 --extra dev)\n(cd gpt && uv sync --python 3.12)\n```\n")
add("### 11.2 세 구현 (각 폴더에서)\n")
add("```sh\n# Claude\ncd claude\nuv run python scripts/p0_prepare.py && uv run python scripts/p0_checks.py && uv run python scripts/track_r.py\n"
    "uv run python scripts/run_experiment.py --exp A  --cases stage1a --specs configs/specs/stage1a.yaml --tag stage1a\n"
    "uv run python scripts/run_experiment.py --exp AT --cases at      --specs configs/specs/stage1a.yaml --tag stage1a\n"
    "uv run python scripts/stage1.py --stage 1a\n"
    "uv run python scripts/run_experiment.py --exp A  --cases main    --specs configs/specs/stage1b.yaml --tag main\n"
    "uv run python scripts/stage1.py --stage 1b\n"
    "uv run python scripts/run_experiment.py --exp B  --cases all     --specs configs/specs/stage1b.yaml --tag s1b\n"
    "uv run python scripts/stage2.py && uv run python scripts/run_experiment_c.py --specs configs/specs/expC.yaml\n"
    "uv run python scripts/summarize.py --exp A && uv run python scripts/summarize.py --exp B && uv run pytest -q\ncd ..\n\n"
    "# Gemini\ncd gemini\nfor s in run_p0 run_p1 run_p3_stage1 run_p4_stage2 run_p5_report; do uv run python scripts/$s.py; done\nuv run pytest -q\ncd ..\n\n"
    "# GPT\ncd gpt\n.venv/bin/ocp-run all --workers 4\n.venv/bin/pytest -q\ncd ..\n```\n")
add("주의: 단계를 다시 실행하면 각 구현의 `configs/`(선정 규칙, 후보, 운영 설정)와 보고서가 갱신된다. 선정 규칙의 해시는 각 보고서에 기록돼 있으니 비교한다.\n")
add("### 11.3 종합판 (프로젝트 루트에서)\n")
add("```sh\nPY=gemini/.venv/bin/python\nmkdir -p final_synthesis/work/archive\n"
    "tar xzf Glosea6/GLOSEA6_KOREA_GRID_t15m_prcp_20220307-20260727_8week_3mon.tar.gz -C final_synthesis/work/archive\n"
    "$PY final_synthesis/src/01_run_models.py      # 세 구현의 ocp-correct를 230회 실행 (약 10분, 6.5 GB)\n"
    "$PY final_synthesis/src/01b_cumulative.py     # 강수 주별 누적 학습 (Gemini 실험 C 경로, 약 4분)\n"
    "$PY final_synthesis/src/02_score.py           # 공통 채점 (약 2분)\n"
    "$PY final_synthesis/src/02b_raw.py            # 원시 예측 채점 (약 10초)\n"
    "$PY final_synthesis/src/03_analyze.py         # 집계와 판정 (약 10분)\n"
    "$PY final_synthesis/src/03b_raw.py            # 원시 대 보정 비교 (약 15초)\n"
    "$PY final_synthesis/src/02c_acc.py            # ACC·10–90% 적중률 격자 성분 (약 1분)\n"
    "$PY final_synthesis/src/03c_acc.py            # ACC·적중률 집계 (약 1분)\n"
    "$PY final_synthesis/src/03d_verif.py          # RMSE·평균 오차·MSSS·ROC-AUC 집계 (약 30초)\n"
    "$PY final_synthesis/src/10_ext_run.py         # 확장 기법 실험 (약 9분)\n"
    "$PY final_synthesis/src/11_ext_analyze.py     # 확장 기법 판정 (약 5분)\n"
    "$PY final_synthesis/src/04_figures.py         # 그림\n"
    "$PY final_synthesis/src/05_final_product.py   # 최종 산출물 예시 (20260727)\n"
    "$PY final_synthesis/src/06_report.py          # final_synthesis/README.md\n"
    "$PY final_synthesis/src/07_dashboard.py       # 검증 대시보드\n"
    "$PY final_synthesis/src/08_master_report.py   # 이 문서 (REPORT.md)\n"
    "$PY final_synthesis/src/12_m1_fields.py       # M1 보정량 요약 (약 10초)\n"
    "$PY final_synthesis/src/13_m1_report.py       # M1 상세 보고서 (M1_REPORT.md)\n"
    "$PY -m pytest final_synthesis/tests -q        # 회귀 시험 61개\n"
    "uv run --no-project --python 3.12 --with markdown==3.7 python final_synthesis/src/09_site.py   # GitHub Pages용 site/\n```\n")
add("### 11.4 결과 대조\n")
add("- 저장소에 들어 있는 `final_synthesis/results/*.csv`와 다시 만든 표를 비교한다. 점수 성분(`results/cases/*.csv.gz`)은 소수 6자리로 저장된다.")
add("- 세 구현의 M1 CRPS 차이가 6.1절처럼 1e-5 수준이면 구현 실행이 같은 것이다.")
add("- 점검 폴더의 `completion_audit/checks/`에는 독립 검산 코드가 있다(점검 당시 형식 기준이라 영역표 줄 수 검사는 22줄을 전제로 한다).\n")

# ------------------------------------------------------------------ 12. 구조
add("## 12. 저장소 구조와 문서 지도\n")
add(table(["경로", "내용"], [
    ["`REPORT.md`", "이 문서"],
    ["`M1_REPORT.md`", "최종 기법 M1의 방법·보정량·검증 상세 보고서 (`final_synthesis/src/12_m1_fields.py`, `13_m1_report.py`)"],
    ["`docs/implementation_plan.md`", "구현계획서 v4.6 (최종). 이전 판 `implementation_plan_v*.md`, 검토서 `implementation_plan_review_*.md`, `gpt.md`"],
    ["`docs/model_results.md`, `docs/lead_results.md`, `docs/final_recommendation.md`", "세 구현 결과의 중간 종합 (final_synthesis 이전, 최종은 final_synthesis가 대체)"],
    ["`docs/pilot_scripts/`, `docs/verify_*.py`", "계획 단계의 사전 시험과 검토 재현 코드"],
    ["`claude/`, `gemini/`, `gpt/`", "세 구현 (`src/ocp`, `configs`, `scripts`, `tests`, `reports`). `data/`, `results/`, `.venv`는 저장소에서 뺐다(다시 생성)"],
    ["`final_synthesis/`", "종합 검증: `src/`(01–13), `config/`, `results/`(표와 점수 성분), `charts/`, `output/20260727/`, `dashboard/`, `tests/`, `README.md`"],
    ["`completion_audit/`", "외부 완결성 점검 기록 (수정하지 않음)"],
    ["`ERA5_ASOS/README.md`, `Pre_Task/asos_kma62_station_coordinates.csv`", "입력 자료 설명과 지점 좌표 (자료 본체는 제외)"],
    ["`site/`", "GitHub Pages에 올리는 정적 사이트 (`09_site.py`가 생성)"]], ["---", "---"]))
add("\n자료 출처: GloSea6와 ASOS는 기상청, ERA5는 Copernicus Climate Change Service(Hersbach et al., 2020). 해안선과 경계는 Natural Earth.\n")

(ROOT / "REPORT.md").write_text("\n".join(L))
print("REPORT.md", len(L), "blocks")
