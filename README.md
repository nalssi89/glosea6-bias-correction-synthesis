# GloSea6 한반도 기온·강수 편의보정: 계획·구현·검증 종합

기상청 GloSea6 실예측(2022-03-07 ~ 2026-07-27 발행 230회)의 한반도 기온·강수 주별(W01–W08)·월별(M01–M03) 예측을 ERA5 0.25° 육상 403격자 기준으로 편의보정하고 검증한 프로젝트다. 같은 구현계획서(v4.6)를 세 구현(Claude·Gemini·GPT)이 따로 구현했고, `final_synthesis/`가 세 결과를 한 채점기로 다시 채점해 최종 설정을 정했다.

- **종합 문서 (재현 절차 포함)**: [REPORT.md](REPORT.md)
- **M1 방법·검증 상세 보고서**: [M1_REPORT.md](M1_REPORT.md) ([웹](https://nalssi89.github.io/glosea6-bias-correction-synthesis/docs/m1_report.html)): 식, 계산 절차, 보정량, 원시 대비 검증
- **웹에서 보기**: https://nalssi89.github.io/glosea6-bias-correction-synthesis/
  - [검증 대시보드](https://nalssi89.github.io/glosea6-bias-correction-synthesis/dashboard/): 리드별 숙련도, 설정 판정, 신뢰도, 지도, 최근 발행분
  - [원시 대 보정](https://nalssi89.github.io/glosea6-bias-correction-synthesis/dashboard/#raw): GloSea6 원시 예측과 보정 예측 비교
- **상세 검증 보고서**: [final_synthesis/README.md](final_synthesis/README.md)
- **구현계획서**: [docs/implementation_plan.md](docs/implementation_plan.md)

## 결론 한 줄

네 상품 모두 평균편차 보정(M1, k=0, 고정 적합)을 쓰고 강수 주별만 평년 확률을 섞는다. 보정은 원시 GloSea6보다 모든 리드에서 CRPS를 유의하게 줄인다. 기온 W03의 CRPSS는 −0.01에서 +0.19로, M01은 −0.16에서 +0.34로 오른다. 강수는 기후값 수준(CRPSS 약 0)까지 올라온다.

## 저장소에 없는 것

입력 자료(`Glosea6/`, `ERA5_ASOS/*.nc`, `Pre_Task/*.tar.gz`, 약 2 GB)와 각 구현의 중간 자료·결과(`*/data`, `*/results`, `final_synthesis/work`)는 크기 때문에 뺐다. 입력 자료의 파일명, 크기, SHA-256은 [REPORT.md 3절](REPORT.md#3-입력-자료)에 있고, 나머지는 [11절](REPORT.md#11-재현-절차)의 명령으로 다시 만든다.

`site/`는 GitHub Pages로 서비스하는 정적 사이트이며 `final_synthesis/src/09_site.py`로 다시 만든다.
