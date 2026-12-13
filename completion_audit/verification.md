# 검증 범위와 재현 절차

[완결성 보고서](README.md) · [종료 전 조치표](checklist.csv) · [항목별 근거](evidence/review_scope.json) · [검사 코드](checks/)

2026년 12월 13일 점검 결과는 **수정 필요 · 부분 검증**입니다. 연구 수치의 재현, 보고서 주장, 운영 인수 요건을 따로 판정했습니다. [기존 권고문](../docs/final_recommendation.md)이 지정한 [종합판](../final_synthesis/README.md)을 최종본으로, [계획서](../docs/implementation_plan.md) 3.5·4.4·8.3·12절을 계산 정의와 운영 검사의 기준으로 삼았습니다.

[20260727 폴더](../final_synthesis/output/20260727/)에 있는 NetCDF 4개와 영역표 한 개는 종합판 11·13절에서 명시한 연구용 예시입니다. 나머지 229회의 최종 파일은 누락으로 집계하지 않았습니다. [GPT가 저장한 920개](evidence/gpt_hashes.csv)는 별도의 운영 설정으로 계산했습니다.

아래 수치는 **발견한 결함이 있는 항목 수 / 점검 범위에 넣은 항목 수**입니다. 항목 간에 같은 결함이 겹칠 수 있어 합산하지 않습니다. 0건도 점검한 범위 안에서만 유효합니다. 좁은 화면 1건은 미확인 상태입니다.

## 결과물 품질과 활용성

| 항목 | 관찰된 결함 | 평가 |
|---|---:|---|
| 의사결정에 필요한 답 | 2 / 6 | 설정, 기온, 강수, 누적 효과, 영역 확률, 한계 중 누적과 영역 확률을 보완해야 한다. |
| 설명의 명확성 | 3 / 9 | 대시보드 9개 절 중 설정 판정, 다른 기법, 최근 발행분에서 실행 경로나 계산 정의가 불명확하다. |
| 화면과 조작 | 0 / 4 | 데스크톱의 요약, 판정 전환, 발행분 지도를 표본 확인했다. 좁은 화면은 확인하지 않았다. |

## 분석의 정확성과 신뢰성

| 항목 | 관찰된 결함 | 평가 |
|---|---:|---|
| 비교 근거 | 1 / 4 | k=1, 누적, 학습 연수, 혼합 중 누적 옵션만 실제 실험 경로와 달랐다. |
| 수치 정확성 | 0 / 26 | 본문 5절의 개별 리드 22행과 묶음 4행이 재계산 및 표기 정밀도와 일치했다. |
| 그림 안의 값과 표기 | 0 / 6 | 요약 카드 4개, 핵심 묶음 판정도, 강수 M02 지도에서 표시값과 원표를 대조했다. |
| 출처와 실행 이력 | 4 / 4 | 최종 예시 4종 모두 원 멤버 번호와 실행 기록이 없어 운영 명세를 충족하지 못한다. |
| 산출물 간 일관성 | 3 / 6 | 6개 대조 중 누적 옵션, Claude M6 분류, 영역 확률의 정의가 어긋났다. |
| 데이터 품질 통제 | 1 / 5 | 입력 일치, 관측 범위, 혼합 가중의 날짜, 격자 유효성, 결측 시 중단 중 마지막 통제가 실패했다. |
| 결론의 근거 | 1 / 7 | 핵심 결론 7개 중 누적 효과 불변 주장은 실제 실험 C와 충돌한다. 강수 결론에는 점수 종류를 명시해야 한다. |

## 입력부터 발행까지 확인한 범위

| 단계 | 확인 결과 | 근거 |
|---|---|---|
| 대상 고정 | 종합판 123개를 포함해 입력·설정·코드·결과물 261개의 파일 크기와 SHA-256을 남겼습니다. | [목록](evidence/manifest.csv) |
| 모형 자료 | 발행일과 상품 조합 920건에서 원자료 23,288쌍의 파일 대응과 해시, 과거재현 연도·멤버 수, 예측 대상일을 확인했습니다. 과거재현 3멤버 32회, 주 구간 186회, 30년 자료 12회입니다. | [원자료](evidence/input_archive.csv) |
| 관측 자료 | ERA5 육상 403격자에서 1991년 1월 1일~2026년 11월 28일 13,116일의 기온·강수 자료가 유효했습니다. 끝의 이틀 결측은 마지막 검증 대상인 9월 20일(주별), 10월 31일(월별) 이후입니다. 모형 UTC와 관측 KST는 최대 9시간 차이가 납니다. | [확인 기록](evidence/raw_score.log) |
| 발행별 표 | 8개 설정과 기준 1개에 상품 4개를 곱한 표 36개, 세 영역 136,620행에 키 중복·누락·결측이 없습니다. 대응하는 격자 배열 36개도 확인했습니다. | [표별 목록](evidence/case_inventory.csv) |
| 관측 기반 검산 | 5,060건에서 관측·평년·추세와 기준 및 GPT 운영 멤버의 CRPS·RPS 등 9개 값을 각각 재계산했습니다. 상대 허용 오차 5.1×10⁻⁶, 절대 허용 오차 10⁻⁸ 기준으로 45,540건 모두 일치합니다. | [값별 오차](evidence/raw_check.csv) |
| 같은 입력의 구현 간 비교 | 공통 24년 920건과 주별 가용 연수 설정 460건에서 원 번호를 맞췄습니다. 세 구현 간 멤버 최대 차이는 기온 약 0.00000382°C, 강수 약 0.000245 mm입니다. 두 설정은 발행분이 겹칩니다. | [멤버 대조](evidence/member_comparison.csv) |
| 지표와 판정 | 리드별 표 60행의 지표·구간 150건과 우선·핵심 판정 20건의 최대 절대 오차가 모두 0.000005 미만입니다. | [지표](evidence/skills.csv) · [판정](evidence/decisions.csv) |
| 발행 예시 | 22개 리드의 육상 멤버 값 654,472개가 유효했습니다. 주별 70개, 월별 84개입니다. 음의 강수는 없었고 세 확률의 합과 1의 최대 차이는 0.000000045 미만입니다. | [출력 검산](evidence/product_checks.csv) |
| 보고서와 대시보드 | 본문 5절 26행, 내장 표 7개의 618행, 지도 8,866개 격자·리드의 편차와 세 확률을 대조했습니다. Chrome에서 요약 카드, 핵심·우선 판정 전환, 기온 W03과 강수 M01·M02 지도를 확인했습니다. | [본문](evidence/published_leads.csv) · [화면](evidence/dashboard_bindings.csv) |
| 자동 시험 | Claude 47개, Gemini 10개, GPT 49개가 통과했습니다. Gemini의 미래 관측 누출 시험도 포함합니다. 경고 24건은 Claude의 시험용 0 나눗셈 2건, GPT의 작은 멤버 수와 분산 경고 22건입니다. | [pytest 기록](evidence/pytest.log) |

### 점수와 불확실성

- 혼합 가중치는 리드별로 대상 종료일에서 7일이 지난 발행분만 사용했습니다. 26회 미만은 0.5를 쓰고, 이후에는 0부터 1까지 0.05 간격으로 평균 공정 CRPS가 가장 작은 값을 골랐습니다. [5,060건](evidence/summary.csv) 모두 저장 가중치와 같습니다. 실제 최종안은 강수 주별에만 혼합을 적용합니다.
- 단일 리드의 서로 다른 목표 기간은 주별 230주, 월별 53개월입니다. 리드를 합치면 237주, 55개월입니다. 최근 12회만 보면 월별은 리드당 3개월, 합쳐도 5개월입니다. 같은 달을 여러 번 예측하므로 230회를 독립된 230개월로 볼 수 없습니다.
- [평가 규칙](../final_synthesis/config/evaluation_rule.yaml)의 8회 발행 단위 순환 블록을 2,000회 재표집했습니다. 난수 시드는 20261213이고 5·95백분위수를 사용했습니다. [보조 분석](checks/bootstrap.py)은 각 목표일의 원래 발행 횟수로 먼저 나누고 뽑힌 횟수를 반영한 뒤 달력 월별 가중치를 다시 맞췄습니다. `skills.csv`의 `reported_`와 `repeat_` 열을 비교하면 됩니다.

### 결론이 달라지거나 설명이 필요한 항목

1. **누적 실험** — [운영 명령](../gemini/src/ocp/pipeline/cli.py)과 [실험 C](../gemini/src/ocp/pipeline/runner.py)의 실행 경로가 다릅니다. [옵션 비교](evidence/cumulative.json) 후 실험 C의 `cumulative_equal`로 같은 리드와 달의 과거 자료를 연도별로 묶었습니다. 실험 C는 대상 종료일에 7일을 더한 날짜가 발행일보다 앞선 경우만 사용했습니다. 앞 218회는 24년, 뒤 12회는 30년을 유지했고, 30년 학습 때는 중복을 피하려고 2022년 사례를 누적분에서 제외했습니다. 고정안은 저장 점수와 최대 0.00005 mm 차이였고 누적 시 1,840건 중 1,483건에서 차이가 0.0001 mm를 넘었습니다. 가중치도 재추정해 마지막 W03은 0.65에서 0.60으로 바뀌었습니다. [개별 결과](evidence/cumulative_cases.csv) · [재실험](evidence/cumulative_review.csv)
2. **판정 해석** — 핵심 10개 판정에서 누적과 해당 혼합 비교 두 개를 교체해 Holm 보정했습니다. 후보 간 상대 변화율은 분모가 비교 기준의 평균 CRPS이고 음수이면 개선입니다. 90% 구간으로 정한 원래 채택 조건과 다중비교 보정의 결론을 구분했습니다. 혼합한 두 방식의 직접 비교는 추가 분석입니다.
3. **후보 분류** — [Claude의 분위수 보정](../claude/src/ocp/methods/quantile.py)과 [채점 경로](../claude/src/ocp/pipeline/experiment.py)에서 M6 계열은 연속분포를 사용합니다. [종합판 분류](../final_synthesis/src/03_analyze.py)와 [보고서 코드](../final_synthesis/src/06_report.py)의 유형 표시가 어긋납니다. [후보 검산](evidence/candidate_checks.csv)은 저장 점수로 비교를 재계산했습니다.
4. **영역과 단위** — [영역 비교표](evidence/area_comparison.csv)의 `grid_avg_`는 격자 확률 평균, `area_member_`는 영역평균 멤버의 범주 비율입니다. `area_final_`은 후자에 종합판의 강수 주별 혼합 가중치를 적용한 검토안입니다. 전체 403개, 남한 178개, 북한 225개 격자에 각각 면적 가중치를 적용했습니다. 강수의 파일 편차는 mm, 지도는 평년 대비 증감률(평년 0%), 운영 명세는 평년비(평년 100%)입니다. M03의 멤버 표준편차와 평년 표준편차의 비는 전체 1.240, 북한 1.516입니다. 1.2 초과 경고로 표시했습니다.
5. **품질 경고** — [GPT 자료](evidence/gpt_hashes.csv)는 [기존 품질 기록](../gpt/reports/QC.csv)과 해시가 모두 일치했습니다. 영역·리드 15,180행 중 퍼짐 경고는 3,634행이고 대체 처리 건수 합은 0입니다. 경고는 검토 대상으로 분류했습니다.

## 최종 설정을 실행할 때 주의할 점

각 구현의 `configs/operational.yaml`은 [종합판에 복사된 설정](../final_synthesis/config/models/)과 일치합니다. 다음 표는 [채택 설정](../final_synthesis/config/final_method.yaml)과의 차이입니다.

| 구현 | 개별 운영 명령의 주요 차이 |
|---|---|
| [Claude](../claude/reports/final_report.md) | 전체 24년이며 강수 주별에 이전 발행까지 포함하는 k=1을 적용합니다. |
| [Gemini](../gemini/reports/bias_correction_report_ko.md) | 30년 자료가 있으면 월별에도 적용합니다. 강수 주별 누적 옵션은 운영 실행에서 반영되지 않았습니다. |
| [GPT](../gpt/reports/gpt_implementation.md) | 기온 월별만 24년으로 고정합니다. 강수 월별에는 30년 자료도 씁니다. |

[최종 예시 생성기](../final_synthesis/src/05_final_product.py)는 선별한 멤버와 저장 가중치를 조합합니다. 05~07번 코드에 선택값이 직접 들어가므로 설정 파일 변경만으로 일괄 변경을 보장할 수 없습니다. [01번 코드](../final_synthesis/src/01_run_models.py)는 기존 파일 네 개가 있으면 재사용하고 작업 실패를 집계합니다. 이번 검사는 새 폴더에서 시작해 6,440개 파일 수와 실패 0건을 확인했습니다. [결측 실험](evidence/example_probes.csv)은 복사본에서만 수행했습니다.

## 재현 방법

저장소 루트에서 아래 명령을 실행합니다. 기존 세 가상환경과 각 구현의 준비된 P0 자료, GPT 운영 결과, 후보별 실험 B 점수, Gemini 지도 자료를 사용합니다. 그림 렌더링에는 로컬에 설치된 Node와 `ztd-charts-cli` 0.13.1을 사용했습니다. 별도 환경 설치, 전체 과거 실험 A·A-T, Pre_Task의 재구축, 2026년 8월 이후 신규 발행분 검증은 범위에서 제외했습니다.

**보존본의 무결성**은 아래 명령으로 확인합니다. [점검 폴더 해시](SHA256SUMS)와 원본 261개, GPT 운영 파일 920개의 SHA-256을 비교합니다. 점검 폴더만 옮겼다면 폴더 안에서 Python 3.11 이상으로 `python3 checks/verify_files.py --audit-only`를 실행할 수 있습니다. 표나 그림을 다시 생성한 뒤에는 변경된 파일이 표시될 수 있습니다.

```sh
gemini/.venv/bin/python -B completion_audit/checks/verify_files.py
```

**현재 발행본만 검사**할 때는 다음 한 줄을 실행합니다. [검사기](checks/check_issue.py)는 날짜·가중치·육상 확률 위반에 종료 코드 1을 반환합니다. 원본 프로그램에 연결하지 않았습니다.

```sh
gemini/.venv/bin/python -B completion_audit/checks/check_issue.py final_synthesis/output/20260727
```

**전체 검산**은 `evidence/` 안의 같은 이름의 결과표와 구간 그림을 다시 씁니다. 이번 기록을 유지하려면 점검 폴더 사본을 먼저 보관하십시오. Python의 검증문을 끄는 `-O` 옵션은 사용하지 마십시오.

```sh
set -e
PY=gemini/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$(mktemp -d)"
sh completion_audit/checks/test_projects.sh
for job in inventory raw_score independent candidates check_products intervals cumulative cumulative_mixture
do
    "$PY" -B "completion_audit/checks/$job.py"
done
```

**종합판 재생성**에는 별도의 빈 임시 폴더를 사용합니다. 스크립트는 입력을 연결하고 종합판의 코드와 설정을 복사합니다. 01 → 02 → 03 → 05 → 06 → 04 → 07 순으로 실행합니다. 비교 후에는 자신이 만든 임시 폴더만 정리하십시오.

```sh
set -e
scratch="$(mktemp -d)"
sh completion_audit/checks/replay.sh "$scratch"
for job in archive compare_members probe_examples compare_replay
do
    gemini/.venv/bin/python -B "completion_audit/checks/$job.py" "$scratch"
done
```

[첫 실행](evidence/replay.log)에서 일곱 단계가 출력을 마친 뒤 제가 실행 도중 점검용 셸 스크립트를 수정해 구문 오류가 발생했습니다. 스크립트를 고친 뒤 새 폴더에서 원자료를 다시 풀고 첫 실행이 만든 멤버 6,440개를 재사용해 [두 번째 실행](evidence/replay_second.log)을 정상 종료했습니다. 두 실행 모두 [104개 비교 결과](evidence/replay_comparison.csv)가 같았습니다. 27개는 바이트, 압축표 37개는 해제한 내용, NPZ 36개는 배열, NetCDF 4개는 좌표·변수·속성을 대조했습니다. 압축 방식과 파일 내부 구조 차이로 파일 해시가 달라도 배열은 일치할 수 있습니다.
