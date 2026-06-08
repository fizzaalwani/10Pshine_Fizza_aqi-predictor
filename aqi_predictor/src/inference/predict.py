"""
src/inference/predict.py
-------------------------
Real-time AQI inference:
  1. Load latest features from Feature Store (or live API)
  2. Load best trained model from Model Registry
  3. Return predictions for next 24h, 48h, 72h

Used by the Streamlit dashboard.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import FORECAST_HORIZONS
from src.feature_pipeline.feature_engineering import (
    add_derived_features,
    add_lag_features,
    add_rolling_features,
    build_feature_dataframe,
    get_feature_columns,
)
from src.training_pipeline.model_registry import load_model
from src.utils.alerts import check_alerts
from src.utils.logger import logger


def load_latest_features() -> pd.DataFrame:
    """
    Try Feature Store → fall back to live API → fall back to local CSV.
    Returns a DataFrame of the most recent hourly observations.
    """
    try:
        from src.feature_pipeline.feature_store import read_latest_features
        df = read_latest_features(n_rows=120)
        if not df.empty:
            return df
    except Exception as exc:
        logger.warning(f"Feature Store unavailable: {exc}")

    # Live API fallback
    try:
        from src.feature_pipeline.fetch_data import fetch_all
        raw = fetch_all()
        if raw:
            df = build_feature_dataframe([raw])
            return df
    except Exception as exc:
        logger.warning(f"Live API unavailable: {exc}")

    # Local CSV fallback
    csvs = list(Path("data").glob("backfill_*.csv"))
    if csvs:
        latest = sorted(csvs)[-1]
        logger.info(f"Using cached backfill CSV: {latest}")
        df = pd.read_csv(latest)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df.tail(120)

    raise RuntimeError("No feature data available for inference")


def predict_next_3_days(use_live_api: bool = True) -> dict:
    """
    Generate AQI predictions for the next 3 days.

    Returns a dict:
    {
        "predictions": {
            "Day 1 (2024-01-16)": 85.3,
            "Day 2 (2024-01-17)": 92.1,
            "Day 3 (2024-01-18)": 78.6,
        },
        "alerts": [...],
        "current_aqi": 81.0,
        "feature_importance": {...},
        "last_updated": "2024-01-15T12:00:00+00:00",
    }
    """
    logger.info("Running inference for next 3 days")

    # Load features
    df = load_latest_features()

    # Re-engineer lag/rolling in case the df is raw
    if "aqi_lag_1h" not in df.columns:
        df = add_lag_features(df)
        df = add_rolling_features(df)
        df = add_derived_features(df)
        df = df.dropna()

    if df.empty:
        logger.error("Empty feature DataFrame — cannot predict")
        return {}

    # Use most recent row for inference
    latest_row = df.sort_values("timestamp").iloc[[-1]]

    now = datetime.now(timezone.utc)
    predictions = {}
    feature_importances = {}

    for horizon in FORECAST_HORIZONS:
        target = f"aqi_next_{horizon}h"
        model_candidates = [
            f"xgboost_{target}",
            f"random_forest_{target}",
            f"ridge_{target}",
        ]

        model = None
        meta  = {}
        for candidate in model_candidates:
            try:
                model, meta = load_model(candidate)
                logger.info(f"Loaded model: {candidate}")
                break
            except FileNotFoundError:
                continue

        if model is None:
            logger.warning(f"No model found for {target}, using fallback heuristic")
            # Fallback: use current AQI + random noise
            current = float(df["aqi"].iloc[-1])
            predictions[target] = round(current + np.random.normal(0, 5), 1)
            continue

        # Align features
        feature_cols = meta.get("feature_columns", get_feature_columns(latest_row))
        available = [c for c in feature_cols if c in latest_row.columns]
        X = latest_row[available].values

        pred = float(model.predict(X)[0])
        predictions[target] = max(0, round(pred, 1))

        # Load SHAP importance if available
        shap_path = Path("models") / "shap_importance.json"
        if shap_path.exists() and not feature_importances:
            import json
            with open(shap_path) as f:
                feature_importances = json.load(f)

    # Build human-readable output
    labeled = {}
    for i, horizon in enumerate(FORECAST_HORIZONS):
        future_date = (now + timedelta(hours=horizon)).strftime("%Y-%m-%d")
        day_label   = f"Day {i+1} ({future_date})"
        labeled[day_label] = predictions.get(f"aqi_next_{horizon}h", 0)

    alerts = check_alerts(labeled)
    current_aqi = float(df["aqi"].iloc[-1]) if "aqi" in df.columns else 0.0

    return {
        "predictions":        labeled,
        "alerts":             alerts,
        "current_aqi":        current_aqi,
        "feature_importance": feature_importances,
        "last_updated":       now.isoformat(),
        "raw_predictions":    predictions,
    }


if __name__ == "__main__":
    import json
    result = predict_next_3_days()
    print(json.dumps(result, indent=2, default=str))
