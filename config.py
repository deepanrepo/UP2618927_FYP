"""Central configuration for the vulnerability data pipeline."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Year range for NVD pulls -------------------------------------------------
# Phase 1: START_YEAR = 2024, END_YEAR = 2025 (small test pull)
# Phase 3: START_YEAR = 2016, END_YEAR = current year (full range)
START_YEAR = int(os.getenv("START_YEAR", 2016))
END_YEAR = int(os.getenv("END_YEAR", 2026))

# --- Paths ---------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

NVD_RAW_DIR = RAW_DIR / "nvd"
EPSS_RAW_DIR = RAW_DIR / "epss"
EPSS_HISTORICAL_DIR = RAW_DIR / "epss_historical"
KEV_RAW_DIR = RAW_DIR / "kev"

for d in (NVD_RAW_DIR, EPSS_RAW_DIR, EPSS_HISTORICAL_DIR, KEV_RAW_DIR, PROCESSED_DIR):
    d.mkdir(parents=True, exist_ok=True)

MERGED_OUTPUT_PATH = PROCESSED_DIR / "merged_cves.parquet"

# --- NVD API ---------------------------------------------------------------------
NVD_API_KEY = os.getenv("NVD_API_KEY", "").strip() or None
NVD_BASE_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"
NVD_RESULTS_PER_PAGE = 2000

# Rate limits: 5 requests/30s without key, 50 requests/30s with key.
# Keep a small safety margin below the documented limits.
if NVD_API_KEY:
    NVD_MAX_REQUESTS_PER_WINDOW = 45
else:
    NVD_MAX_REQUESTS_PER_WINDOW = 4
NVD_RATE_WINDOW_SECONDS = 30

NVD_MAX_RETRIES = 6
NVD_BACKOFF_BASE_SECONDS = 5

# --- EPSS ---------------------------------------------------------------------
EPSS_URL = "https://epss.cyentia.com/epss_scores-current.csv.gz"

# Daily historical EPSS snapshots, available from EPSS's public launch date.
EPSS_HISTORICAL_URL_TEMPLATE = "https://epss.cyentia.com/epss_scores-{date}.csv.gz"
EPSS_LAUNCH_DATE = "2021-04-14"

# --- CISA KEV ---------------------------------------------------------------------
KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"

# --- MLflow experiment tracking -------------------------------------------------
# Local sqlite backend - no tracking server needed. View with:
#   mlflow ui --backend-store-uri sqlite:///mlflow.db
MLFLOW_TRACKING_URI = f"sqlite:///{ROOT_DIR / 'mlflow.db'}"
MLFLOW_EXPERIMENT_NAME = "vulnerability-prioritisation"
