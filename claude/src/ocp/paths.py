"""Default locations of the raw inputs and of this implementation's outputs."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # objective_climate_prediction/
CLAUDE = ROOT / "claude"

GRID_TAR = ROOT / "Glosea6" / "GLOSEA6_KOREA_GRID_t15m_prcp_20220307-20260727_8week_3mon.tar.gz"
PAIRS_TAR = ROOT / "Glosea6" / "GLOSEA6_KOREA_GRID_ASOS62_ERA5_PAIRS_20220307-20260727_ERA5_REFRESH.tar.gz"
OBS_NC = ROOT / "ERA5_ASOS" / "korea_era5_asos66_daily_1991_2026.nc"
PRETASK_TAR = ROOT / "Pre_Task" / "GLOSEA6_KMA_20220301-20260831_v1.tar.gz"

INTERIM = CLAUDE / "data" / "interim"
MODEL_CUBES = INTERIM / "model"
RESULTS = CLAUDE / "results"
REPORTS = CLAUDE / "reports"
CONFIGS = CLAUDE / "configs"

VARS = ("t15m", "prcp")
SCALES = ("week", "mon")
OUT_VAR_NAME = {"t15m": "t2m", "prcp": "prcp"}     # output file naming (§8.3)
