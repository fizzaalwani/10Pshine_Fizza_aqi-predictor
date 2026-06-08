"""
src/feature_pipeline/__main__.py  (also runnable as a script)
--------------------------------------------------------------
Feature Pipeline — runs every hour via GitHub Actions.

Steps:
  1. Fetch raw data from AQICN + OpenWeatherMap
  2. Compute features
  3. Store in Hopsworks Feature Store

Usage:
    python -m src.feature_pipeline
    # or
    python src/feature_pipeline/run_pipeline.py
"""

from src.feature_pipeline.fetch_data import fetch_all
from src.feature_pipeline.feature_engineering import (
    build_feature_dataframe,
    raw_to_base_features,
)
from src.feature_pipeline.feature_store import insert_features
from src.utils.logger import logger


def run_feature_pipeline() -> None:
    logger.info("═══ Feature Pipeline START ═══")

    # Step 1: Fetch raw data
    raw = fetch_all()
    if not raw:
        logger.error("No data fetched — aborting pipeline")
        return

    # Step 2: Build feature row (single observation)
    # For a single row we skip lag/rolling (those need history).
    # We insert the base features; lag/rolling are computed at training time
    # from the accumulated feature store history.
    base = raw_to_base_features(raw)

    import pandas as pd
    df = pd.DataFrame([base])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    # Step 3: Store in Feature Store
    insert_features(df)

    logger.info("═══ Feature Pipeline DONE ═══")


if __name__ == "__main__":
    run_feature_pipeline()
