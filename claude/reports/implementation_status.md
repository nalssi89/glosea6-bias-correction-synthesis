# 구현 현황 (계획서 v4.6 전 단계)

2026-12-12 · 기준 계획서: [implementation_plan.md v4.6](../../docs/implementation_plan.md) · 실행 방법: [README](../README.md) · 결론: [final_report.md](final_report.md)

## 단계별 완료 상태

| 단계 | 내용 | 산출물 |
|---|---|---|
| P0 | tar 스트리밍 → 초기시각별 원격자 큐브 920개, 점검 13개 항목 통과 | [p0_checks.md](p0_checks.md) |
| P1 | 검증틀(CRPS·RPS·공식 집계·쌍대 블록 부트스트랩), G1 보간, 운영 CLI `ocp-correct` | 시험 통과 |
| P2 | M0–M8, M10, 학습 창 k, 격자 풀링(남북 `sn`, 52주 `w52`), 강수 역양자화(`dq`), 멤버 정합(`infl`), 추세 옵션 | `configs/specs/*.yaml` |
| 실험 A·A-T | 재예측 교차검증(2023–2025 발행 157회), 2017–2021 시간 분리 | [experiment_A_main.md](experiment_A_main.md), [stage1a.md](stage1a.md) |
| Stage 1a·1b | 추세 옵션 기각, 상품별 주·예비 후보 | [stage1b.md](stage1b.md), `results/selection_candidates.yaml` |
| 규칙 고정 | `configs/selection_rule.yaml` (SHA-256 `1beb64521f139afa…`) | |
| 실험 B·Stage 2 | 2022–2026 실예측 230회, 채택 판정 | [stage2.md](stage2.md), `results/selection.yaml` |
| 운영 설정 | 기온 M1, 강수 주별 M1 k=1, 강수 월별 M1 | `configs/operational.yaml` |
| CLI 회귀 | 운영 설정으로 대표일 5개: QC, 원자료·큐브 동일, 누설 없음, `--target kma62` | [cli_regression.json](cli_regression.json) 모두 통과 |
| 실험 C | 누적 학습(fix24·cum24·decay·fix30·cum30) | `results/scores/expC_*` |
| 트랙 R·S | Pre_Task 재현 대조, KMA62 지점 평균 직접 보정 | [track_r.md](track_r.md), `results/scores/expB_ts_S_*` |
| 추가 검증 | ACC·MSSS·BSS·ROC·신뢰도·PIT·산포/오차, 강수 전용 지표, 공간 일관성, G2 경로, ASOS 독립 점검 | `results/verify/*.npz`, `results/scores/expB_g2_*`, `expB_asos_*` |
| 대시보드 | 상품 × 관점(종합·리드·계절·연도·검증지표·남북·공간·점검) 통합, 밝은/어두운 화면, 해안선·시도 경계 지도 | `dashboard/index.html` |
| 시험 | `uv run pytest -q` | 47개 모두 통과 (2026-12-12, 추가 지표 시험 3개 포함) |

## 계획서와 다르게 한 점

[final_report.md §5](final_report.md#5-계획서와-다르게-한-점) 참고. 핵심은 실험 B를 모든 기법에 실행한 점이다. 그래서 B 표는 탐색 결과로만 읽어야 한다. 선정은 고정 규칙과 Stage 2 판정만으로 했다.
