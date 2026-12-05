from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw_pulls"
FASTF1_RAW = RAW / "fastf1"
IMG = ROOT / "assets" / "img"

COMBINED_RAW_CSV = DATA / "combined_raw_snapshot.csv"
CLEANED_CSV = DATA / "f1_driver_race_cleaned.csv"
CLEANING_LOG = DATA / "cleaning_log.txt"
CHART_DATA = DATA / "chart_data.json"
FASTF1_CACHE = ROOT / "fastf1_cache"

# Milestone 2 (clustering + PCA)
M2_IMG = IMG / "m2"
M2_DATA = DATA / "milestone2"

# Milestone 3 (naive bayes + decision trees)
M3_IMG = IMG / "m3"
M3_DATA = DATA / "milestone3"

# Milestone 4 (regression + adaboost)
M4_IMG = IMG / "m4"
M4_DATA = DATA / "milestone4"

# Milestone 5 (gradient boosting + xgboost + conclusions)
M5_IMG = IMG / "m5"
M5_DATA = DATA / "milestone5"
