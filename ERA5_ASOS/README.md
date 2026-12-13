# 한반도 ERA5 일자료 + 남한 ASOS 66지점 일자료 (1991–2026)

파일 하나: `korea_era5_asos66_daily_1991_2026.nc` (NetCDF4, zlib 압축, 약 169 MB)

GloSea6 편의보정 벤치마크에서 관측으로 쓴 자료 중 따로 받은 두 가지를 값 변경 없이 묶었다.
- ERA5: ECMWF ARCO 저장소에서 받음
- 남한 ASOS: 기상청 API허브에서 받음

GloSea6 원자료 압축 파일에 들어 있던 ASOS 62지점 CSV(`data/pairs/asos_kma62_daily.csv`)는 이 66지점에 모두 들어 있어서 따로 넣지 않았다.

## 내용

| 변수 | 차원 | 단위 | 설명 |
|---|---|---|---|
| `t2m` | time, latitude, longitude | °C | ERA5 2 m 기온 KST 일평균(00–23시 KST 매시 값 24개 평균) |
| `tp` | time, latitude, longitude | mm | ERA5 강수 KST 일합계(01–24시 KST에 끝나는 1시간 누적 24개 합) |
| `land_mask` | latitude, longitude | 0/1 | 벤치마크 산출 영역, 한반도 육상 403격자 |
| `land_mask_south` / `land_mask_north` | latitude, longitude | 0/1 | 남한(제주 포함) 178격자 / 북한 225격자 |
| `stn_tmean`, `stn_tmax`, `stn_tmin` | time, station | °C | ASOS 일평균·최고·최저 기온 |
| `stn_prcp` | time, station | mm | ASOS 일강수량. 원값 −9를 0으로 바꿈(벤치마크와 같은 처리) |
| `stn_prcp_flag` | time, station | −1/0/1 | 1 = 원값이 −9였음(무강수와 결측을 구분할 수 없음), 0 = 측정값, −1 = 그날 기록 없음 |
| `stn_lat`, `stn_lon`, `stn_height` | station | °, m | 지점 위치와 해발고도 |
| `stn_name`, `stn_group` | station | | 지점명, 묶음(`내륙62` 62지점, `제주4` 4지점) |

**좌표**

| 좌표 | 범위 | 개수 |
|---|---|---|
| `time` | 1991-01-01 – 2026-11-30, 하루 간격 | 13,118 |
| `latitude` | 45.0 → 31.0 (**내림차순**), 0.25° 간격 | 57 |
| `longitude` | 122.0 → 134.0, 0.25° 간격 | 49 |
| `station` | 기상청 지점번호 | 66 |

## 처리 방법과 주의

- **날짜 경계는 한국표준시(KST, UTC+9)다.** UTC 일 기준인 일반 ERA5 일자료와 하루 경계가 9시간 다르다.
- **ERA5는 원래 0.25° 격자를 잘라내기만 했다.** 보간은 하지 않았다. 매시 값 24개가 다 있는 날만 담았다. 2026-11-29와 2026-11-30은 ERA5가 아직 없어 NaN이다(ASOS는 있음).
- **ASOS 기온 결측(−9 계열)은 NaN이다.** 66지점 × 13,118일 중 24일치 지점-일은 기록이 없다(`stn_prcp_flag == -1`).
- **ASOS 강수 원값 −9는 해석에 주의해야 한다.** 이 API에서 −9는 "강수 없음"과 "결측"을 모두 뜻한다. 이 파일은 벤치마크처럼 0 mm로 두었다. 다른 규칙을 쓰려면 `stn_prcp_flag == 1`인 칸을 바꾸면 된다.
- **ASOS 기온은 float32로 저장했다.** 원자료(0.1 °C 단위)와의 차이는 2e−6 이하다. ERA5 값은 원본과 비트 단위로 같다.

## 읽기

Python (xarray):
```python
import xarray as xr
d = xr.open_dataset("korea_era5_asos66_daily_1991_2026.nc")
seoul = d.sel(station=108)                                   # 서울 지점
grid = d.t2m.sel(latitude=seoul.stn_lat, longitude=seoul.stn_lon, method="nearest")
land = d.t2m.where(d.land_mask == 1).mean(("latitude", "longitude"))   # 육상 평균
```

R (ncdf4):
```r
library(ncdf4); nc <- nc_open("korea_era5_asos66_daily_1991_2026.nc")
t2m <- ncvar_get(nc, "t2m")      # [longitude, latitude, time] 순서
```

CDO:
```bash
cdo -selname,t2m,tp korea_era5_asos66_daily_1991_2026.nc era5_only.nc
```

## 출처와 이용 조건

- ERA5: Copernicus Climate Change Service (C3S). 쓸 때 "Contains modified Copernicus Climate Change Service information [2026]"을 밝히고 Hersbach et al. (2020), *Q. J. R. Meteorol. Soc.*, 146, 1999–2049를 인용한다.
- ASOS: 기상청 API허브(apihub.kma.go.kr) 지상관측 일자료(`kma_sfcdd3`). 기상청 공공데이터 이용 조건을 따른다.

## 다시 만들기

벤치마크 저장소 루트에서:
```bash
.venv/bin/python -I src/data/export_obs.py data/era5_kst/era5_kst_daily_1991_2026.nc data/obs/asos66_daily_raw.parquet data/static/asos66_stations_meta.csv data/static/korea_land_mask_025deg.npz data/share/korea_era5_asos66_daily_1991_2026.nc
```

원자료 수집 스크립트:
- ERA5: `src/data/era5_arco.py`
- ASOS: `src/data/asos_fetch.py`
