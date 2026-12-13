# GloSea6 계절·확장예측 편의보정(Bias Correction) 최적화 구현계획서

## 1. Context (배경과 목표)

- **문제**: GloSea6 원시(RAW) 예측은 한반도 기온(t15m)·강수(prcp)에 계통오차(평균·분산·분포 형태·추세)를 가진다. Pre_Task에서는 KMA 62지점 권역평균에 대해 기온=Gaussian DQM(추세 제거·복원), 강수=경험적 QM을 적용했지만, **정량 검증 점수가 없고**, 평가 연도가 보정 학습기간(1993–2022)에 포함되는 **누설(known_leakage)**을 감수했다.
- **목표**: 디렉토리의 자료만으로 여러 편의보정 기법을 **누설 없는 동일 실험틀**에서 비교·검증하고, 현업(매주 신규 초기시각 예측)에 바로 적용 가능한 최적 방법(변수×상품×리드별)과 운영 파이프라인을 제시한다.
- **결과물**: ① 재사용 가능한 Python 패키지/파이프라인, ② 기법별 정량 검증 점수표·그림, ③ 한국어 최종 보고서(권고안 포함), ④ 신규 예측에 바로 쓰는 운영용 CLI.

## 2. 자료 현황 (탐색 결과)

| 자료 | 위치 | 핵심 내용 |
|---|---|---|
| GloSea6 격자 | `Glosea6/GLOSEA6_KOREA_GRID_t15m_prcp_20220307-20260727_8week_3mon.tar.gz` (832 MB, 49,798 파일) | 초기시각 230회(2022-03-07~2026-07-27, 주 1회). 격자 26×14(N216, 31–45N, 122.5–133.3E). **FCST**: 주별 W01–W08(멤버 56, 래그앙상블), 월별 M01–M03(멤버 84). **HCST**: 초기시각마다 1993–2016 24년 × 7멤버. 기온 K, 강수 PRATE(kg m⁻² s⁻¹). 파일별 JSON에 valid 기간 메타 |
| 모델-관측 쌍 | `Glosea6/..._ERA5_PAIRS_..._ERA5_REFRESH.tar.gz` (위 tar 중첩 포함) | `model_obs_pairs.csv`(128k행: 파일·리드·valid 기간 매핑), ASOS 62지점 일자료, ERA5 1993–2026 월별 원시파일 |
| ERA5+ASOS | `ERA5_ASOS/korea_era5_asos66_daily_1991_2026.nc` | ERA5 0.25° KST 일평균 t2m·일합계 tp(육상마스크 403격자, 남/북 구분), ASOS 66지점 일평균·최고·최저·강수(1991-01-01~2026-11-30) |
| Pre_Task | `Pre_Task/GLOSEA6_KMA_20220301-20260831_v1.tar.gz` | KMA 권역평균(62지점) 기준. fcst_raw, hcst_mapping(SOURCE_YEAR 1993–2022), ASOS 기간값, 보정 결과(멤버·결정론·3분위 확률). 1mon W01–W08, 3mon M01–M06, 235 초기시각 |

주의사항: HCST 멤버(7)와 FCST 멤버(56/84) 수 불일치, HCST 기간(1993–2016)과 예측기간(2022–2026) 사이 6년 공백(온난화 추세), 주간 강수 0값(혼합분포), Pre_Task의 FCST 멤버 수(28)·HCST 출처(1993–2022)가 격자자료와 다름 → 0단계에서 정합성 확인.

## 3. 검증 대상(보정 목표) — 기본값

1. **주 목표: KMA 62지점 권역평균** (현업 상품·Pre_Task와 직접 비교 가능)
2. **지점별 62(66)지점** (지점 규모 보정 성능, 공간 일관성)
3. **보조: ERA5 0.25° 육상 격자(남한/북한)** — BCSD 방식 상세화 겸 격자 검증

모델→지점은 쌍선형 보간, 권역평균은 지점값 평균(≥50지점 유효 규칙, Pre_Task와 동일). 관측 집계는 KST 기준 valid_start~valid_end(포함) 주/월 평균기온·누적강수.

## 4. 실험 설계 (누설 방지가 핵심)

- **실험 A – Hindcast 교차검증**: 1993–2016 Leave-one-year-out(LOYO). 시험연도는 추세 추정·분포 적합·기후값 산정에서 모두 제외. 표본: 230 초기 × 24년 → 리드·계절별 통계 안정.
- **실험 B – 독립 예측검증 (최종 판정 기준)**: 전체 HCST(1993–2016)로 학습 → 2022–2026 실제 FCST 230회에 적용 → ASOS/ERA5로 검증. 완전 표본외(out-of-sample).
- **실험 C – 운영 누적학습(rolling-origin)**: 과거 운영 FCST-관측 쌍(예: 2022–2024)을 학습에 추가하여 2025–2026 검증 → 최근 기후·모델 변화 반영 효과 평가.
- **학습 창(window) 옵션**: 동일 초기시각만 vs 인접 초기시각 ±1~2주 풀링(표본 168→최대 840), 리드별 개별 적합.
- **추세 처리 옵션**: 무처리 / 관측·모델 선형추세 제거 후 목표연도 추세 복원(Pre_Task 방식) / 최근 N년 관측 기후값 갱신.
- 멤버 수 불일치는 fair CRPS 사용 및 앙상블 평균·분산 기반 기법으로 보완.

## 5. 비교할 편의보정 기법

공통 인터페이스 `fit(hcst, obs, meta) → model`, `apply(model, fcst) → 보정 멤버 또는 예측분포(CDF)`로 등록(registry)하여 동일 조건 비교.

| 코드 | 기법 | 적용 | 비고 |
|---|---|---|---|
| M0 | RAW | 공통 | 기준선 |
| M1 | 평균편차 보정(MBC, 가산/승산) | 기온/강수 | 최소 기준 |
| M2 | 평균·분산 보정(MVA / variance scaling) | 기온 | |
| M3 | 경험적 QM(EQM) | 공통 | 강수 0값 처리(건조빈도 보정) |
| M4 | 모수적 QM (Gaussian / Gamma) | 기온 / 강수 | |
| M5 | DQM (Pre_Task 재현: 추세제거 Gaussian DQM, 강수 QM) | 공통 | Pre_Task 기준선 |
| M6 | QDM (Cannon et al. 2015) | 공통 | 모델 신호(변화량) 보존 |
| M7 | CCR / 앙상블평균 회귀 + 산포 보정 (Weigel 2009, Doblas-Reyes 2005) | 공통 | 신뢰도(reliability) 개선 목적 |
| M8 | EMOS/NGR (Gneiting 2005), 강수 CSGD (Scheuerer & Hamill 2015) | 기온 / 강수 | 확률예측 보정 |
| M9 | ML 후처리(분위회귀·LightGBM 등; 예측인자: 앙상블 평균·산포·리드·계절·대규모 신호) | 공통 | 과적합 위험 → 선택적, 엄격 CV |
| M10 | 기법 결합(보정 CDF 가중평균/동일가중) | 공통 | 견고성 확보 |
| +α | 3분위 확률 산정법 비교: 멤버 계수 vs 분포적합 vs 로지스틱 회귀 | 공통 | 현업 BN/NN/AN 상품 |

## 6. 검증 지표

- **결정론**: Bias, MAE, RMSE, ACC(아노말리 상관), MSSS(기후값 대비)
- **확률**: CRPS·fair CRPS·CRPSS, RPSS(3분위, 현업 핵심), BSS(BN·AN), ROC AUC, 신뢰도 다이어그램, PIT 히스토그램, 산포-오차 비(spread-skill)
- **기준 예보**: 관측 기후값(1991–2020 평년, 추세보정 기후값 병행)
- **유의성**: 초기시각 블록 부트스트랩 95% 신뢰구간, 기법 간 쌍대 비교(Diebold-Mariano 유형)
- **층화**: 변수 × 상품(주/월) × 리드 × 계절 × 지역(권역/지점/격자)

## 7. 현업 적용 최적 방법 선정 기준

1. 실험 B(독립검증)의 CRPSS·RPSS 우선, 2차로 ACC·RMSE·신뢰도
2. 리드·계절·지점 전반의 **안정성**(성능 역전 빈도, 부트스트랩 CI)
3. 소표본(7멤버×24년) 견고성, 추세 변화에 대한 강건성
4. 운영 단순성·계산비용·재현성 → 변수×상품별 최종 권고(예: 기온=추세처리+EMOS, 강수=QM+CCR 등은 결과로 결정)

## 8. 구현 단계

| 단계 | 내용 | 산출 / 점검 |
|---|---|---|
| **P0 환경·자료 정비** | uv 프로젝트(Python 3.12; xarray, netCDF4, numpy, scipy, pandas, scikit-learn, xskillscore/properscoring, lightgbm 선택, cartopy). 원본 tar는 보존하고 `data/raw/`에 압축해제. NetCDF+JSON → 통합 큐브 `data/interim/glosea6_{var}_{week,mon}.nc` (dims: init, [year], member, lead, lat, lon), 단위 변환(K→°C, PRATE→mm/기간). 관측 집계 `obs_{asos,era5}_{week,mon}` | **정합성 검사**: 격자→권역평균 RAW가 Pre_Task `fcst_raw`/`hcst_mapping`와 일치하는지, valid 기간이 `model_obs_pairs.csv`와 일치하는지, 결측 요약 |
| **P1 검증 프레임워크** | `verify/` 지표 모듈(단위시험: 알려진 해석해와 비교), 기준 기후값, 부트스트랩, 점수 저장(parquet 장표) | RAW·Pre_Task 결과 점수화 → 기준선 확정 |
| **P2 기법 구현** | `methods/` M1–M8, M10 공통 인터페이스, 학습창·추세 옵션 | 합성자료 단위시험(QM 분위 보존, EMOS 회복 등) |
| **P3 실험 실행** | 실험 A/B/C 전 조합 실행(config YAML 구동, 병렬 처리). M9은 A/B에서 개선 여지 확인 후 진행 | `results/scores/*.parquet` |
| **P4 비교·선정** | 점수 집계, 유의성, 안정성 분석, 최종 권고안 결정 | 점수표·스코어카드 |
| **P5 운영화·보고** | `ocp-correct --init YYYYMMDD` CLI: 신규 FCST → 보정 멤버·결정론·3분위 확률(Pre_Task 출력 형식 호환) 산출. 한국어 보고서 | `reports/` 보고서, `charts/` 그림 |

## 9. 디렉토리 구조(안)

```
objective_climate_prediction/
  pyproject.toml, configs/experiment.yaml
  src/ocp/io/        # tar/NetCDF/JSON 로더, 관측 집계
  src/ocp/methods/   # 편의보정 기법 registry
  src/ocp/verify/    # 지표, 부트스트랩, 기후값
  src/ocp/pipeline/  # 실험 A/B/C 실행, 운영 CLI
  scripts/           # 01_extract, 02_build_cube, 03_run_experiments, 04_report
  tests/             # 단위시험
  data/raw, data/interim   results/scores   charts/   reports/
```

## 10. 그림·보고서

- 막대·선·히트맵(스코어카드, 리드별 CRPSS/RPSS 등): **ztd-charts**(locale ko-KR, PNG scale 2, `charts/`에 저장).
- 지도(지점/격자 skill map), 신뢰도 다이어그램·PIT 등 ztd-charts 미지원 과학 그림: matplotlib/cartopy.
- 보고서: 한국어 Markdown(필요 시 HWPX/문서 변환), 방법·실험설계·결과·권고·한계 포함.

## 11. 위험요인과 대응

- HCST 소표본 → 인접 초기시각 풀링, 모수적 기법, 축소추정
- 2016 이후 추세 공백 → 추세 처리 옵션과 실험 C로 정량 비교
- 독립검증 기간 짧음(약 4.5년) → 부트스트랩 CI 제시, 실험 A와 교차 확인
- 주간 강수 0값/편향 분포 → 건조빈도 보정 QM, 검열분포(CSGD)
- Pre_Task와 자료 출처 차이 → P0 정합성 검사에서 차이 문서화

## 12. 검증(Verification) 방법

- `uv run pytest`로 지표·기법 단위시험 통과
- P0 정합성 검사 리포트: RAW 권역평균 vs Pre_Task 차이 통계(허용오차 명시)
- 누설 점검: 실험 A에서 시험연도 정보가 학습에 쓰이지 않음을 assert로 강제
- 재현성: config + 고정 난수로 점수 재생성 시 동일 결과
- 운영 CLI를 최신 초기시각(20260727)에 실행 → 출력 형식이 Pre_Task `reference_output`과 호환되는지 확인
