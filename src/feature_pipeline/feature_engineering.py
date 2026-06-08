"""
src/feature_pipeline/feature_engineering.py
--------------------------------------------
Transforms raw API data into model-ready features and targets.

Features:
  - Pollutant concentrations: pm25, pm10, o3, no2, so2, co
  - Meteorological: temperature, humidity, wind_speed, pressure, clouds
  - Time-based: hour, day_of_week, month, is_weekend, hour_sin/cos
  - Lag features: aqi_lag_{h}h for h in LAG_HOURS
  - Rolling statistics: aqi_rolling_mean/std_{w}h for w in ROLLING_WINDOWS
  - Derived: aqi_change_rate, aqi_change_1h, wind_x, wind_y

Targets (for supervised learning):
  - aqi_next_24h, aqi_next_48h, aqi_next_72h
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config.settings import (
    FORECAST_HORIZONS,
    LAG_HOURS,
    ROLLING_WINDOWS,
)
from src.utils.logger import logger


# ── Single-row feature computation ─────────────────────────────────────────

def compute_time_features(ts: datetime) -> dict:
    """Extract cyclical and categorical time features from a timestamp."""
    hour  = ts.hour
    dow   = ts.weekday()  # 0 = Monday
    month = ts.month

    # Cyclical encoding — prevents discontinuity at midnight / year wrap
    hour_sin  = math.sin(2 * math.pi * hour  / 24)
    hour_cos  = math.cos(2 * math.pi * hour  / 24)
    month_sin = math.sin(2 * math.pi * month / 12)
    month_cos = math.cos(2 * math.pi * month / 12)
    dow_sin   = math.sin(2 * math.pi * dow   / 7)
    dow_cos   = math.cos(2 * math.pi * dow   / 7)

    return {
        "hour":        hour,
        "day_of_week": dow,
        "month":       month,
        "is_weekend":  int(dow >= 5),
        "hour_sin":    hour_sin,
        "hour_cos":    hour_cos,
        "month_sin":   month_sin,
        "month_cos":   month_cos,
        "dow_sin":     dow_sin,
        "dow_cos":     dow_cos,
    }


def compute_wind_components(speed: float, deg: float) -> dict:
    """Convert wind speed + direction into u/v Cartesian components."""
    rad = math.radians(deg)
    return {
        "wind_x": speed * math.sin(rad),
        "wind_y": speed * math.cos(rad),
    }


def raw_to_base_features(raw: dict) -> dict:
    """
    Convert a raw merged API dict to a flat base-feature dict
    (no lag/rolling features yet — those need the full history DataFrame).
    """
    ts_str = raw.get("timestamp", datetime.now(timezone.utc).isoformat())
    ts = datetime.fromisoformat(ts_str)

    time_feats = compute_time_features(ts)
    wind_feats = compute_wind_components(
        raw.get("wind_speed", 0), raw.get("wind_deg", 0)
    )

    features = {
        "timestamp":    ts_str,
        "aqi":          float(raw.get("aqi", 0)),
        "pm25":         float(raw.get("pm25", 0)),
        "pm10":         float(raw.get("pm10", 0)),
        "o3":           float(raw.get("o3", 0)),
        "no2":          float(raw.get("no2", 0)),
        "so2":          float(raw.get("so2", 0)),
        "co":           float(raw.get("co", 0)),
        "temperature":  float(raw.get("temperature", 0)),
        "humidity":     float(raw.get("humidity", 0)),
        "wind_speed":   float(raw.get("wind_speed", 0)),
        "pressure":     float(raw.get("pressure", 1013)),
        "clouds":       float(raw.get("clouds", 0)),
        **time_feats,
        **wind_feats,
    }
    return features


# ── DataFrame-level feature computation ────────────────────────────────────

def add_lag_features(df: pd.DataFrame, lags: list[int] = LAG_HOURS) -> pd.DataFrame:
    """Add AQI lag features (past values) to a time-sorted DataFrame."""
    df = df.copy().sort_values("timestamp").reset_index(drop=True)
    for lag in lags:
        df[f"aqi_lag_{lag}h"] = df["aqi"].shift(lag)
    logger.debug(f"Added {len(lags)} lag features")
    return df


def add_rolling_features(
    df: pd.DataFrame, windows: list[int] = ROLLING_WINDOWS
) -> pd.DataFrame:
    """Add rolling mean and std of AQI."""
    df = df.copy().sort_values("timestamp").reset_index(drop=True)
    for w in windows:
        df[f"aqi_rolling_mean_{w}h"] = df["aqi"].shift(1).rolling(w).mean()
        df[f"aqi_rolling_std_{w}h"]  = df["aqi"].shift(1).rolling(w).std()
    logger.debug(f"Added rolling features for windows {windows}")
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add change-rate and other derived AQI features."""
    df = df.copy().sort_values("timestamp").reset_index(drop=True)
    df["aqi_change_1h"]    = df["aqi"].diff(1)
    df["aqi_change_3h"]    = df["aqi"].diff(3)
    # Rate of change as percentage
    df["aqi_change_rate"]  = df["aqi"].pct_change(1).replace([np.inf, -np.inf], 0)
    # Interaction: pm25 × humidity (aerosol formation proxy)
    df["pm25_humidity"]    = df["pm25"] * df["humidity"] / 100.0
    return df


def add_target_columns(
    df: pd.DataFrame, horizons: list[int] = FORECAST_HORIZONS
) -> pd.DataFrame:
    """
    Add future AQI values as target columns.
    These are the values the model will learn to predict.
    """
    df = df.copy().sort_values("timestamp").reset_index(drop=True)
    for h in horizons:
        df[f"aqi_next_{h}h"] = df["aqi"].shift(-h)
    logger.debug(f"Added target columns for horizons {horizons}h")
    return df


def build_feature_dataframe(records: list[dict]) -> pd.DataFrame:
    """
    Given a list of raw-API dicts (one per observation), build the full
    feature-engineered DataFrame ready for the feature store.

    Steps:
      1. Convert each record to base features
      2. Assemble into DataFrame
      3. Add lag, rolling, derived features
      4. Add target columns
      5. Drop rows with NaNs (incomplete windows / future targets)
    """
    if not records:
        logger.warning("build_feature_dataframe called with empty records list")
        return pd.DataFrame()

    base_rows = [raw_to_base_features(r) for r in records]
    df = pd.DataFrame(base_rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_derived_features(df)
    df = add_target_columns(df)

    before = len(df)
    df = df.dropna().reset_index(drop=True)
    logger.info(
        f"Feature DataFrame: {before} raw rows → {len(df)} clean rows, "
        f"{len(df.columns)} columns"
    )
    return df


# ── Feature column list (used by training pipeline) ────────────────────────

def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return all feature column names (excludes timestamp and target columns)."""
    exclude = {"timestamp"} | {
        col for col in df.columns if col.startswith("aqi_next_")
    }
    return [c for c in df.columns if c not in exclude]


def get_target_columns() -> list[str]:
    return [f"aqi_next_{h}h" for h in FORECAST_HORIZONS]
