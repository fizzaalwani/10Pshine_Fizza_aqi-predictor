"""
src/feature_pipeline/backfill.py
---------------------------------
Backfills the Feature Store with historical data for model training.

Strategy:
  - Uses OpenWeatherMap Historical Air Pollution API (free, goes back 1 year)
  - Falls back to synthetic generation for testing without API keys

Usage:
    python src/feature_pipeline/backfill.py --city Karachi --days 90
    python src/feature_pipeline/backfill.py --city Karachi --days 30 --dry-run
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from config.settings import (
    CITY_LAT,
    CITY_LON,
    CITY_NAME,
    OPENWEATHER_API_KEY,
)
from src.feature_pipeline.feature_engineering import build_feature_dataframe
from src.feature_pipeline.feature_store import insert_features
from src.utils.logger import logger


# ── OpenWeatherMap Historical Air Pollution ─────────────────────────────────

def fetch_ow_historical_air_pollution(
    lat: float, lon: float, start: datetime, end: datetime
) -> list[dict]:
    """
    Fetch hourly historical air pollution data from OWM.
    Free tier supports up to 1 year back.
    """
    url = "https://api.openweathermap.org/data/2.5/air_pollution/history"
    params = {
        "lat":   lat,
        "lon":   lon,
        "start": int(start.timestamp()),
        "end":   int(end.timestamp()),
        "appid": OPENWEATHER_API_KEY,
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        records = []
        for item in data.get("list", []):
            comp = item["components"]
            ts   = datetime.fromtimestamp(item["dt"], tz=timezone.utc)
            records.append({
                "timestamp":   ts.isoformat(),
                "aqi":         item["main"]["aqi"] * 50,   # map 1-5 scale → ~AQI
                "pm25":        comp.get("pm2_5", 0),
                "pm10":        comp.get("pm10",  0),
                "o3":          comp.get("o3",    0),
                "no2":         comp.get("no2",   0),
                "so2":         comp.get("so2",   0),
                "co":          comp.get("co",    0),
                "temperature": 30.0,   # placeholder (OWM historical weather is paid)
                "humidity":    60.0,
                "wind_speed":  3.0,
                "wind_deg":    180.0,
                "pressure":    1013.0,
                "clouds":      30.0,
                "weather_main": "Clear",
            })
        logger.info(f"OWM historical: {len(records)} records fetched")
        return records

    except requests.RequestException as exc:
        logger.warning(f"OWM historical API failed: {exc}")
        return []


# ── Synthetic data generator (for testing / demo) ──────────────────────────

def generate_synthetic_records(
    city: str, days: int, lat: float, lon: float
) -> list[dict]:
    """
    Generate realistic-looking synthetic hourly AQI data for testing
    when API keys are not available.

    Uses:
      - Diurnal AQI pattern (higher midday)
      - Seasonal variation
      - Gaussian noise
      - Autocorrelation (AQI doesn't jump randomly)
    """
    logger.warning("Generating SYNTHETIC data — for testing only!")
    rng = np.random.default_rng(42)
    records = []
    base_aqi = 80.0  # Karachi baseline

    now = datetime.now(timezone.utc)
    start = now - timedelta(days=days)
    ts = start

    aqi = base_aqi
    while ts <= now:
        hour  = ts.hour
        month = ts.month

        # Diurnal pattern: higher AQI during morning rush (8-10) & evening (18-20)
        diurnal = (
            15 * np.exp(-((hour - 9) ** 2) / 8)
            + 10 * np.exp(-((hour - 19) ** 2) / 8)
        )
        # Winter is worse (Nov-Feb) in South Asia
        seasonal = 20 if month in (11, 12, 1, 2) else 0

        target_aqi = base_aqi + diurnal + seasonal + rng.normal(0, 5)
        # Smooth with exponential moving average (autocorrelation)
        aqi = 0.8 * aqi + 0.2 * target_aqi
        aqi = max(0, aqi)

        records.append({
            "timestamp":    ts.isoformat(),
            "aqi":          round(aqi, 1),
            "pm25":         round(aqi * 0.4 + rng.normal(0, 3), 1),
            "pm10":         round(aqi * 0.6 + rng.normal(0, 5), 1),
            "o3":           round(rng.uniform(20, 60), 1),
            "no2":          round(rng.uniform(10, 50), 1),
            "so2":          round(rng.uniform(5,  30), 1),
            "co":           round(rng.uniform(0.3, 2), 2),
            "temperature":  round(25 + 8 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 2), 1),
            "humidity":     round(60 - 15 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 5), 1),
            "wind_speed":   round(abs(rng.normal(3, 1.5)), 1),
            "wind_deg":     round(rng.uniform(0, 360), 0),
            "pressure":     round(1013 + rng.normal(0, 3), 1),
            "clouds":       round(rng.uniform(0, 80), 0),
            "weather_main": rng.choice(["Clear", "Clouds", "Haze", "Smoke"]),
        })
        ts += timedelta(hours=1)

    logger.info(f"Generated {len(records)} synthetic records for {days} days")
    return records


# ── Main backfill orchestrator ──────────────────────────────────────────────

def backfill(
    city: str = CITY_NAME,
    lat: float = CITY_LAT,
    lon: float = CITY_LON,
    days: int = 90,
    dry_run: bool = False,
    use_synthetic: bool = False,
) -> pd.DataFrame:
    """
    Run the full backfill:
      1. Fetch/generate historical records
      2. Build feature DataFrame
      3. Insert into Feature Store (unless dry_run)
    """
    logger.info(f"Backfill: {days} days for {city} (dry_run={dry_run})")

    end   = datetime.now(timezone.utc)
    start = end - timedelta(days=days)

    if use_synthetic or not OPENWEATHER_API_KEY:
        records = generate_synthetic_records(city, days, lat, lon)
    else:
        records = fetch_ow_historical_air_pollution(lat, lon, start, end)
        if not records:
            logger.info("Falling back to synthetic data")
            records = generate_synthetic_records(city, days, lat, lon)

    # Build features
    df = build_feature_dataframe(records)
    logger.info(f"Feature DataFrame shape: {df.shape}")

    if dry_run:
        logger.info("DRY RUN — not inserting into Feature Store")
        output_path = f"data/backfill_{city}_{days}d.csv"
        df.to_csv(output_path, index=False)
        logger.info(f"Saved to {output_path}")
    else:
        # Insert in monthly batches to avoid timeout
        df["month_batch"] = pd.to_datetime(df["timestamp"]).dt.to_period("M")
        for period, batch in df.groupby("month_batch"):
            batch = batch.drop(columns=["month_batch"])
            logger.info(f"Inserting batch {period}: {len(batch)} rows")
            insert_features(batch)
            time.sleep(2)  # Be kind to the API

    return df


# ── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill AQI Feature Store")
    parser.add_argument("--city",      default=CITY_NAME, help="City name")
    parser.add_argument("--lat",       type=float, default=CITY_LAT)
    parser.add_argument("--lon",       type=float, default=CITY_LON)
    parser.add_argument("--days",      type=int,   default=90, help="Days to backfill")
    parser.add_argument("--dry-run",   action="store_true",
                        help="Save CSV locally, don't push to Hopsworks")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic data (for testing without API keys)")
    args = parser.parse_args()

    backfill(
        city=args.city,
        lat=args.lat,
        lon=args.lon,
        days=args.days,
        dry_run=args.dry_run,
        use_synthetic=args.synthetic,
    )
