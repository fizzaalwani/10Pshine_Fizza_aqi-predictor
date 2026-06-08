"""
config/settings.py
------------------
Central configuration for the AQI Predictor project.
All values can be overridden via environment variables or .env file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root (one level up from config/)
load_dotenv(Path(__file__).parent.parent / ".env")

# ── Paths ──────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# ── API Keys ───────────────────────────────────────────────────
AQICN_API_KEY: str = os.getenv("AQICN_API_KEY", "")
OPENWEATHER_API_KEY: str = os.getenv("OPENWEATHER_API_KEY", "")

# ── Hopsworks ──────────────────────────────────────────────────
HOPSWORKS_API_KEY: str = os.getenv("HOPSWORKS_API_KEY", "")
HOPSWORKS_PROJECT: str = os.getenv("HOPSWORKS_PROJECT", "aqi_predictor")
FEATURE_GROUP_NAME: str = "aqi_features"
FEATURE_GROUP_VERSION: int = 1
MODEL_NAME: str = "aqi_forecaster"

# ── Target City ────────────────────────────────────────────────
CITY_NAME: str = os.getenv("CITY_NAME", "Karachi")
CITY_LAT: float = float(os.getenv("CITY_LAT", "24.8607"))
CITY_LON: float = float(os.getenv("CITY_LON", "67.0011"))

# ── Feature Engineering ────────────────────────────────────────
# How many past hours of AQI to use as lag features
LAG_HOURS: list[int] = [1, 2, 3, 6, 12, 24, 48]
# Rolling window sizes (hours) for mean/std features
ROLLING_WINDOWS: list[int] = [3, 6, 12, 24]
# Forecast horizons (hours ahead to predict)
FORECAST_HORIZONS: list[int] = [24, 48, 72]   # 1, 2, 3 days

# ── AQI Categories ─────────────────────────────────────────────
AQI_CATEGORIES = {
    (0, 50):    ("Good",                          "#00e400"),
    (51, 100):  ("Moderate",                      "#ffff00"),
    (101, 150): ("Unhealthy for Sensitive Groups", "#ff7e00"),
    (151, 200): ("Unhealthy",                     "#ff0000"),
    (201, 300): ("Very Unhealthy",                "#8f3f97"),
    (301, 500): ("Hazardous",                     "#7e0023"),
}

HAZARDOUS_THRESHOLD: int = 150  # trigger alert above this

# ── Model Training ─────────────────────────────────────────────
TEST_SIZE: float = 0.2
RANDOM_STATE: int = 42
CV_FOLDS: int = 5
