# OCP (Objective Climate Prediction) — GloSea6 편의보정 파이프라인

`docs/implementation_plan.md` v4.6 및 Neon/GPT v4.6 합의를 구현한 GloSea6 계절·확장예측 편의보정 최적화 패키지(`ocp`)입니다.

## 디렉토리 구조

```
gemini/
  pyproject.toml                # uv Python 3.12 프로젝트 및 ocp-correct CLI 엔트리포인트
  configs/
    experiment.yaml             # 자료 경로, 체제, 실험 A/A-T/B/C, 멤버 정합 규칙
    selection_rule.yaml         # 사전 등록 방법 선정 규칙 (Stage 1b 후 SHA-256 고정)
    operational.yaml            # Stage 2 채택 판정 후 확정된 현업 운영 설정
    case_lists/stage1a.yaml     # Stage 1a 빠른 탐색 14회 고정 초기시각 목록
  src/ocp/
    io/                         # tar 스트리밍 로더, SSOT 관측 집계, NetCDF4 쓰기·QC, Pre_Task 로더
    grid/                       # 0.25° 403격자 보간(G1), G2(871셀→107원격자), 지점 매핑
    clim/                       # 평년 달력 구간, P33/P66, 3분위 확률, 탈추세 평년
    split/                      # 실험 A/A-T/B/C 누설 방지 분할기 및 누설 assert
    methods/                    # 기법 M0–M10, ECC, 공유 동률 해소, 멤버 정합, 대체 규칙
    verify/                     # CRPS/fair CRPS/RPS/신뢰도/PIT, §6 공식 집계식, 블록 부트스트랩
    pipeline/                   # Datastore, 평가 엔진, 운영 CLI(ocp-correct)
  scripts/                      # P0, P1, P3(Stage 1), P4(Stage 2), P5(차트·보고서) 실행 스크립트
  tests/                        # P0/P1/P2/CLI/누설 pytest 스위트
  data/interim/                 # 원격자(26×14) 및 G1(403격자) 큐브, 가중치, 관측 집계
  results/{scores,grid}/        # 실험 점수(Parquet/CSV/JSON) 및 운영 0.25° NetCDF 산출물
  charts/                       # ztd-charts(ko-KR @2x) 및 matplotlib 403격자 지도·신뢰도·PIT
  reports/                      # 최종 한국어 검증 보고서
```

## 재현 실행 순서

```bash
cd gemini
uv sync --extra dev
uv run python scripts/run_p0.py          # P0: 원자료 스트리밍·검증·큐브 생성
uv run python scripts/run_p1.py          # P1: 검증틀·멤버 정합·트랙 R·G1 최소 경로 QC
uv run python scripts/run_p3_stage1.py   # P3: Stage 1a/A-T/Stage 1b·G1/G2 비교·선정 규칙 잠금
uv run python scripts/run_p4_stage2.py   # P4: Stage 2(실험 B 채택)·실험 C·트랙 S·ASOS 독립 점검
uv run python scripts/run_p5_report.py   # P5: 대표일 NetCDF·차트(ztd-charts/matplotlib)·보고서
uv run pytest -v                         # 전체 단위·누설·대표일 5개 CLI 회귀 시험
```

## 운영 CLI

```bash
uv run ocp-correct \
  --init YYYYMMDD \
  --archive <archive_dir> \
  --obs ../ERA5_ASOS/korea_era5_asos66_daily_1991_2026.nc \
  --config configs/operational.yaml \
  --out results/grid/YYYYMMDD \
  [--state state.json] [--target kma62] [--tercile-ref obs_clim]
```
