# ocp — GloSea6 편의보정 구현 (구현계획서 v4.6 기준)

GloSea6 주별(W01–W08)·월별(M01–M03) 기온(t15m)·강수(prcp)를 ERA5 0.25° 한반도 육상 403격자(남한 178, 북한 225)에 편의보정한다.
계획서: [`../docs/implementation_plan.md`](../docs/implementation_plan.md). 결과 요약: [`reports/final_report.md`](reports/final_report.md).
성능 대시보드: [`dashboard/index.html`](dashboard/index.html) (리드타임·계절·연도·검증지표·남북·공간·경로별 비교). 게시본: https://claude.ai/artifact/4MAfC9wNFJZy1ieVDo8PF5

## 설치와 실행 순서

```sh
cd claude
uv sync --python 3.12 --extra dev

# P0 자료 정비, P1 검증틀
uv run python scripts/p0_prepare.py          # 원자료 tar 스트리밍 -> data/interim/model/<var>_<scale>/<init>.npz
uv run python scripts/p0_checks.py           # §8.2 통과 기준 -> reports/p0_checks.md
uv run pytest tests/                         # 단위·통합 시험

# 트랙 R: Pre_Task 재현 (§3)
uv run python scripts/track_r.py             # -> reports/track_r.md

# Stage 1a (빠른 탐색: A 14회 + A-T 12회) -> Stage 1b (A 157회) -> 선정 규칙 고정 -> Stage 2 (B 230회)
uv run python scripts/run_experiment.py --exp A  --cases stage1a --specs configs/specs/stage1a.yaml --tag stage1a
uv run python scripts/run_experiment.py --exp AT --cases at      --specs configs/specs/stage1a.yaml --tag stage1a
uv run python scripts/stage1.py --stage 1a   # -> reports/stage1a.md, configs/specs/stage1b.yaml
uv run python scripts/run_experiment.py --exp A  --cases main    --specs configs/specs/stage1b.yaml --tag main
uv run python scripts/stage1.py --stage 1b   # -> reports/stage1b.md, results/selection_candidates.yaml
uv run python scripts/run_experiment.py --exp B  --cases all     --specs configs/specs/stage1b.yaml --tag s1b
uv run python scripts/stage2.py              # configs/selection_rule.yaml 고정·해시, 판정 -> reports/stage2.md, results/selection.yaml

# 보조 실험과 점검
uv run python scripts/run_experiment_c.py --specs configs/specs/expC.yaml          # 실험 C 누적 학습
uv run python scripts/run_g2.py --specs configs/specs/final.yaml                    # 경로 G2 (탐색)
uv run python scripts/asos_check.py --specs configs/specs/final.yaml                # ASOS 독립 점검
uv run python scripts/run_experiment.py --exp B --cases all --specs configs/specs/trackS.yaml --tag ts --track S  # 트랙 S
uv run python scripts/verify_full.py --specs configs/specs/stage1b.yaml             # 다양한 검증지표·공간 일관성 배열
uv run python scripts/dashboard.py           # ztd-charts 차트 + matplotlib 지도 -> dashboard/index.html

# 운영
uv run ocp-state   --init 20260727 --archive data/interim/model --obs ../ERA5_ASOS/korea_era5_asos66_daily_1991_2026.nc \
    --config configs/operational.yaml --out state_20260727.json
uv run ocp-correct --init 20260727 --archive data/interim/model --obs ../ERA5_ASOS/korea_era5_asos66_daily_1991_2026.nc \
    --config configs/operational.yaml --state state_20260727.json --out results/grid/20260727 [--target kma62]
uv run python scripts/cli_regression.py      # 대표일 5개: 상태파일·원자료 표본·누설·kma62 -> reports/cli_regression.json
```

`--archive`는 압축을 푼 원자료 디렉토리(`<var>/NATIVE/<init>/...`)와 P0 큐브 디렉토리를 모두 받는다. 52주 계수 창(`pool=w52`)과
퍼짐 복원(`match=infl`)은 이전 발행분이 필요하다. 아카이브에 과거 발행분이 없으면 `ocp-state`로 만든 상태 파일을 `--state`로 준다.

## 조합 표기 (`configs/specs/*.yaml`, `configs/operational.yaml`)

`"M7 pool=w52 trend=lin space=sn k=1 sym=0 dq=0 match=infl"`처럼 기법과 옵션을 적는다.

| 옵션 | 뜻 | 계획서 |
|---|---|---|
| `trend=lin` | 관측·HCST 앙상블평균의 선형 추세를 빼고 적합, 목표연도 관측 추세를 더함 (기온만) | §4.6 |
| `pool=w52` | 회귀형 계수를 직전 52주 발행분에서 합쳐 추정 (인과, 체제별) | §4.5 |
| `space=sn` / `all` | 남북별 / 전체 영역 평균 계수 | §4.7 |
| `k`, `sym` | 인접 발행분 k개를 학습 표본에 쌓음 (`sym=1`은 앞뒤 대칭, 분석 전용) | §4.5 |
| `dq=1` | 강수 역양자화 (원격자, 저장 간격 0.864 mm/일 × 일수) | §2.4 |
| `match=infl` / `grp<n>` | 기온 HCST 산포 복원(FCST/HCST 표준편차 비, 인과) / 강수 FCST 군평균 | §4.8 |

## 구조

| 경로 | 내용 | 계획서 |
|---|---|---|
| `src/ocp/io/` | 원자료 tar 스트리밍, 큐브, ERA5 SSOT 기간 집계, ASOS 지점(`stations.py`), NetCDF 출력 | §2, §3, §8 |
| `src/ocp/grid/` | 403격자 영역·면적가중·남북 층화, 고정 쌍선형 가중치(G1) | §3.1, §5.4 |
| `src/ocp/clim/` | 1991–2020 평년 구간, 3분위 경계(type 7) | §3.5 |
| `src/ocp/methods/` | M0, M1, M2, M3(경험 QM), M4(모수 QM), M5(Pre_Task식), M6(QDM, 분포형), M7(앙상블평균 회귀), M8(EMOS), M10(분위 평균 결합), 추세 래퍼, 조합 표기 | §5 |
| `src/ocp/pipeline/` | 사례 구성·쌓기, 실험 A/A-T/B 채점, 계수 창 풀링, 산출물, 운영 CLI(`ocp-correct`, `ocp-state`) | §4, §8.3 |
| `src/ocp/verify/` | CRPS·RPS, 공식 집계식, 쌍대 블록 부트스트랩, 표 도구, 추가 검증지표(ACC, MSSS, BSS, ROC, 신뢰도, PIT, 퍼짐/오차, 강수 전용) | §6, §7 |
| `scripts/` | 실험·선정·점검·대시보드 실행 스크립트 (위 실행 순서) | |
| `dashboard/` | `index.html`, `charts/*.png`(ztd-charts), `maps/*.png`(matplotlib), `specs/*.json` | |

## 계획서와 다르게 하거나 보탠 점

- **채점 규약(Neon v4.6 반영)**: 분위점으로 배치한 멤버에는 fair CRPS를 쓰지 않는다. 분포형 기법(M6, M7, M8, M10)은 실험 A에서 연속·99분위 CRPS로 채점한다. 실험 B는 내보낸 멤버의 경험 CRPS가 주 지표다.
- **M6**는 분포형으로 채점한다. 멤버형으로 채점하면 순위 배치 효과로 점수가 부풀었다.
- **M7 계수 창**은 2026-05-11에서 끊지 않는다. 실험 A에서는 창 안 모든 발행분에서 시험 사례와 관측 기간이 겹치는 연도를 뺀다.
- **강수 추세 옵션은 적용하지 않는다**(기온만). **M9는 구현하지 않았다**(조건부 기법).
- **Pre_Task 강수 QM은 정확히 재현하지 못했다**(트랙 R, 최선 변형의 평균절대차 주별 0.56 mm). 기온 보정은 완전히 재현했다.
- **Stage 1b 이후 B를 전 조합에 대해 돌렸다.** 판정(Stage 2)은 A만으로 고정한 `selection_rule.yaml`의 주 후보 대 M1에만 적용했고, 나머지 조합의 B 점수는 대시보드에서 "참고"로만 보인다.
- **추가 검증지표**(ACC, MSSS, BSS, ROC, 신뢰도, PIT, 퍼짐/오차, 강수 √MAE·P90 핀볼·무강수 빈도)는 403격자·전 사례를 통합한 단순 지표다. 공식 집계식은 CRPSS·RPSS에만 쓴다.
