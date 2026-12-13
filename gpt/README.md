# GloSea6 한반도 육상 편의보정 · GPT

[구현계획서 v4.6](../docs/implementation_plan.md)과 [Neon 검토에 대한 재검증](../docs/implementation_plan_review_gpt_neon_v4_6.md)을 바탕으로 만들었다. 원자료는 상위 디렉토리에서 읽고 생성물은 이 디렉토리 안에 저장한다.

- [실험 결과와 한계](reports/gpt_implementation.md)
- [운영 설정](configs/operational.yaml) · [사전 선정 규칙](configs/selection_rule.yaml) · [B 실행 전 고정 후보](configs/candidate.yaml)
- [전체 230회 산출물](results/operational/) · [2026년 7월 27일 예측장](results/operational/20260727/) · [영역평균](results/operational/20260727/area_summary.csv)
- [920개 파일 검산 목록](reports/QC.csv) · [운영 성능표](reports/operational.csv) · [그림](charts/)

## 현재 환경에서 실행

프로젝트 루트에서 시작한다. Python 3.12 가상환경과 변환 자료가 준비돼 있다. 아래 명령은 예측장 네 개와 CSV, 실행 기록을 새 디렉토리에 만든다.

```sh
cd gpt
.venv/bin/ocp-correct --init 20260727 --archive data/interim \
  --obs ../ERA5_ASOS/korea_era5_asos66_daily_1991_2026.nc \
  --config configs/operational.yaml --out results/example/20260727
.venv/bin/pytest -q
```

새 환경에서는 이 디렉토리에서 `uv sync --python 3.12`를 실행한다. 실행 당시의 설치 버전은 [requirements.txt](requirements.txt)에 기록했다. 설치 버전을 고정해 복원하려면 아래를 사용한다. 이 작업 환경에서는 네트워크 접근이 제한돼 로컬 캐시와 편집 가능 설치를 사용했다. uv.lock은 만들지 않았다.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
uv pip install --no-build-isolation --no-deps -e .
```

### 신규 발행분

`--archive`는 변환 큐브의 상위 경로 또는 원본 NC와 JSON을 함께 둔 디렉토리다. 원본은 `<변수>/NATIVE/<YYYYMMDD>/<HCST 또는 FCST>/<week 또는 mon>/` 구조를 사용한다. 변수명은 t15m과 prcp다. 초기일은 월요일이다. 공개된 tar 전체는 P0에서 처리한다. GRIB2 직접 입력과 M04 이후 리드는 지원하지 않는다.

`--state <run_manifest.json>`으로 같은 발행일의 상태를 재사용할 수 있다. 코드, 설정, 관측, 입력 경로와 해시가 같은 상태로 재생하는 용도다. 다른 발행일로 계수를 이월하지 않는다. `--target kma62`는 ASOS 내륙 62지점 권역평균의 보조 파일 4종을 만든다. 별도 출력 폴더를 지정한다. `--tercile-ref obs_clim`이 기본이며 `hcst_corrected`도 지원한다. 운영 설정은 고정 적합이며 실시간 관측 수집은 하지 않는다.

## 단계별 재실행

상위 디렉토리의 Glosea6, ERA5_ASOS, Pre_Task가 필요하다. 같은 이름의 결과와 설정을 갱신하므로 기존 검증과 비교하려면 실행 전 기존 결과를 보존한다. 전체 실행은 `.venv/bin/ocp-run all --workers 4`다. 병렬도 인자는 A 계열과 운영 파일 생성에 적용된다. B, QC, 추가 민감도는 상품별 최대 4개 프로세스를 쓴다.

| 명령의 마지막 인자 | 수행 작업 | 주요 결과 |
|---|---|---|
| P0 | tar 스트리밍, 쌍 대조, 관측 집계, Pre_Task 역산, 멤버 분석 | data/interim, reports/p0.json |
| P1 | 대표일 5건의 24년 M1 출력과 자료 회귀시험 | results/grid |
| P2 | 기법·점수·분할·보간 합성시험 | tests/test_core.py |
| P3 | A1, A-T, A, G2 비교와 후보 고정 | results/scores, configs/candidate.yaml |
| P4 | B·C, ASOS 점검, S·R, 블록 판정과 탐색 비교 | reports/decisions.csv, configs/operational.yaml |
| P5 | 운영 발행 230회, 재검산, 지도와 차트 | results/operational, reports, charts |
| examples | 운영 설정으로 대표일 5건만 발행 | results/operational |
| qc 또는 charts | 기존 운영 파일 검산 또는 그림 재생성 | reports/QC.csv 또는 charts |
| sensitivity | A1에서 학습 창과 역양자화 사후 비교 | reports/sensitivity.csv |

세부 실행은 [scripts](scripts/)에 있다. P3 전체 계산 전에는 `.venv/bin/python scripts/03_folds.py A1 --limit 1 --workers 1 --methods M0 M1 M5`로 한 발행분을 시험할 수 있다. 축소 실행의 결과 파일명에는 `_sample`이 붙는다. 전체 실행 후 보조 실험은 후보를 갱신하지 않는다. 일반 차트는 ztd-charts가 설치돼 있으면 한국어 PNG 2배율로 렌더링한다. 지도와 신뢰도는 matplotlib를 사용한다.

## 파일 읽기

- `results/operational/YYYYMMDD/ocp_{t2m,prcp}_{week,mon}_YYYYMMDD.nc`가 주 산출물이다. `results/grid`는 24년 M1 회귀시험 결과다.
- `corrected_members`는 원 멤버 번호 × 리드 × 위도 57 × 경도 49 순이다. `land_mask == 1`인 403개만 유효하다. 위도는 45°에서 31°까지 내려가고 경도는 122°에서 134°까지 증가한다.
- 기온은 기간 평균 °C, 강수는 기간 누적 mm다. 기온 anomaly는 평년편차, 강수 anomaly는 평년비(%)다. 강수 평년이 0.1 mm 미만이면 평년비를 결측으로 두고 quality_flag를 기록한다.
- `valid_start`와 `valid_end`는 양끝을 포함한다. W03–W06이 전망 1–4주다. 월별은 M01–M03이다. 원시 모델의 UTC 경계와 KST 일자료는 최대 9시간 차이가 날 수 있다.
- `area_summary.csv`는 멤버별 cos(위도) 가중평균을 먼저 계산한다. 앙상블 표준편차가 평년 표준편차의 1.2배를 초과하면 spread_warning이 1이다.
- `run_manifest.json`에는 모듈·자료·설정 해시, 발행분, 적합 및 평년 구간, 실제 학습 연수, 정합 옵션과 경고가 있다. CLI 오류는 `run_error.json`에 기록된다.

자료 출처와 이용 조건은 [통합 관측 README](../ERA5_ASOS/README.md)와 [실험 보고서](reports/gpt_implementation.md)를 따른다.
