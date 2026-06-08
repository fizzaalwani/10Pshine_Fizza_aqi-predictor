"""
tests/test_features.py
-----------------------
Unit tests for the feature engineering pipeline.
Run with: pytest tests/ -v
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.feature_pipeline.feature_engineering import (
    add_derived_features,
    add_lag_features,
    add_rolling_features,
    add_target_columns,
    build_feature_dataframe,
    compute_time_features,
    compute_wind_components,
    raw_to_base_features,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_raw_record():
    return {
        "timestamp":   "2024-01-15T12:00:00+00:00",
        "aqi":         95.0,
        "pm25":        35.0,
        "pm10":        55.0,
        "o3":          40.0,
        "no2":         25.0,
        "so2":         10.0,
        "co":          0.8,
        "temperature": 28.0,
        "humidity":    65.0,
        "wind_speed":  3.5,
        "wind_deg":    180.0,
        "pressure":    1013.0,
        "clouds":      40.0,
        "weather_main": "Clouds",
    }


@pytest.fixture
def sample_records(sample_raw_record):
    """72 hourly records for testing lag/rolling features."""
    from datetime import datetime, timedelta, timezone
    import copy

    records = []
    base_ts = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    rng = np.random.default_rng(42)

    for i in range(150):  # needs > max_lag(48) + max_horizon(72) = 120
        rec = copy.deepcopy(sample_raw_record)
        rec["timestamp"] = (base_ts + timedelta(hours=i)).isoformat()
        rec["aqi"] = 80 + 20 * math.sin(2 * math.pi * i / 24) + rng.normal(0, 5)
        records.append(rec)
    return records


# ── Time features ─────────────────────────────────────────────────────────────

def test_time_features_range():
    from datetime import datetime, timezone
    ts = datetime(2024, 6, 15, 14, 30, 0, tzinfo=timezone.utc)
    feats = compute_time_features(ts)

    assert feats["hour"] == 14
    assert feats["month"] == 6
    assert feats["day_of_week"] == 5  # Saturday
    assert feats["is_weekend"] == 1

    # Cyclical features should be in [-1, 1]
    for key in ("hour_sin", "hour_cos", "month_sin", "month_cos"):
        assert -1.01 <= feats[key] <= 1.01, f"{key} out of range: {feats[key]}"


def test_time_features_midnight():
    from datetime import datetime, timezone
    ts = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    feats = compute_time_features(ts)
    assert feats["hour"] == 0
    # sin(0) = 0
    assert abs(feats["hour_sin"]) < 1e-9


# ── Wind components ───────────────────────────────────────────────────────────

def test_wind_components_north():
    result = compute_wind_components(speed=10.0, deg=0.0)
    assert abs(result["wind_x"]) < 1e-9, "North wind → zero x"
    assert abs(result["wind_y"] - 10.0) < 1e-9, "North wind → full y"


def test_wind_components_east():
    result = compute_wind_components(speed=10.0, deg=90.0)
    assert abs(result["wind_x"] - 10.0) < 1e-6
    assert abs(result["wind_y"]) < 1e-6


# ── Base features ─────────────────────────────────────────────────────────────

def test_raw_to_base_features(sample_raw_record):
    feats = raw_to_base_features(sample_raw_record)

    assert "aqi" in feats
    assert feats["aqi"] == 95.0
    assert "hour_sin" in feats
    assert "wind_x" in feats
    assert feats["hour"] == 12


def test_base_features_zero_defaults():
    """Missing fields should default to 0, not raise an error."""
    feats = raw_to_base_features({"timestamp": "2024-01-01T00:00:00+00:00"})
    assert feats["aqi"] == 0.0
    assert feats["pm25"] == 0.0


# ── Lag features ──────────────────────────────────────────────────────────────

def test_add_lag_features(sample_records):
    df = pd.DataFrame([raw_to_base_features(r) for r in sample_records])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    df_lag = add_lag_features(df, lags=[1, 6, 24])

    assert "aqi_lag_1h"  in df_lag.columns
    assert "aqi_lag_6h"  in df_lag.columns
    assert "aqi_lag_24h" in df_lag.columns

    # Row 0 should be NaN for all lags
    assert pd.isna(df_lag["aqi_lag_1h"].iloc[0])
    # Row 1 should have lag_1h = row 0's aqi
    assert df_lag["aqi_lag_1h"].iloc[1] == pytest.approx(df_lag["aqi"].iloc[0])


# ── Rolling features ──────────────────────────────────────────────────────────

def test_add_rolling_features(sample_records):
    df = pd.DataFrame([raw_to_base_features(r) for r in sample_records])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    df_roll = add_rolling_features(df, windows=[3])

    assert "aqi_rolling_mean_3h" in df_roll.columns
    assert "aqi_rolling_std_3h"  in df_roll.columns


# ── Derived features ──────────────────────────────────────────────────────────

def test_add_derived_features(sample_records):
    df = pd.DataFrame([raw_to_base_features(r) for r in sample_records])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    df_d = add_derived_features(df)

    assert "aqi_change_1h"   in df_d.columns
    assert "aqi_change_rate" in df_d.columns
    assert "pm25_humidity"   in df_d.columns


# ── Full pipeline ─────────────────────────────────────────────────────────────

def test_build_feature_dataframe(sample_records):
    df = build_feature_dataframe(sample_records)

    assert not df.empty, "Result should not be empty"
    assert "aqi_next_24h" in df.columns, "Should have 24h target"
    assert "aqi_next_48h" in df.columns, "Should have 48h target"
    assert "aqi_next_72h" in df.columns, "Should have 72h target"
    assert df.isna().sum().sum() == 0, "No NaN values after dropna"


def test_build_feature_dataframe_empty():
    df = build_feature_dataframe([])
    assert df.empty


def test_build_feature_dataframe_minimum_rows():
    """Need at least max_lag + max_horizon = 24+72 = 96 rows to have any non-NaN targets."""
    # With only 10 rows, after dropping NaN there should be nothing left
    from datetime import datetime, timedelta, timezone
    records = [
        {
            "timestamp": (datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i)).isoformat(),
            "aqi": 80.0,
        }
        for i in range(10)
    ]
    df = build_feature_dataframe(records)
    # Either empty or very small (depends on lag config)
    assert len(df) < 10
