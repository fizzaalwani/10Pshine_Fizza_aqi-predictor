"""
src/feature_pipeline/feature_store.py
--------------------------------------
All Hopsworks Feature Store interactions:
  - Connect to project
  - Get or create Feature Group
  - Insert new feature rows
  - Read historical features for training
  - Read latest features for inference
"""

from __future__ import annotations

import pandas as pd

from config.settings import (
    FEATURE_GROUP_NAME,
    FEATURE_GROUP_VERSION,
    HOPSWORKS_API_KEY,
    HOPSWORKS_PROJECT,
)
from src.utils.logger import logger


def get_hopsworks_project():
    """Login to Hopsworks and return the project handle."""
    try:
        import hopsworks
        project = hopsworks.login(
            project=HOPSWORKS_PROJECT,
            api_key_value=HOPSWORKS_API_KEY,
        )
        logger.info(f"Connected to Hopsworks project: {HOPSWORKS_PROJECT}")
        return project
    except Exception as exc:
        logger.error(f"Hopsworks login failed: {exc}")
        raise


def get_or_create_feature_group(fs, df: pd.DataFrame):
    """
    Get an existing Feature Group or create it from the DataFrame schema.
    """
    try:
        fg = fs.get_or_create_feature_group(
            name=FEATURE_GROUP_NAME,
            version=FEATURE_GROUP_VERSION,
            primary_key=["timestamp"],
            event_time="timestamp",
            description="Hourly AQI features + meteorological data",
            online_enabled=True,
        )
        logger.info(
            f"Feature group '{FEATURE_GROUP_NAME}' v{FEATURE_GROUP_VERSION} ready"
        )
        return fg
    except Exception as exc:
        logger.error(f"Failed to get/create feature group: {exc}")
        raise


def insert_features(df: pd.DataFrame) -> None:
    """
    Insert a DataFrame of features into the Hopsworks Feature Store.
    """
    if df.empty:
        logger.warning("insert_features: DataFrame is empty, skipping.")
        return

    project = get_hopsworks_project()
    fs = project.get_feature_store()
    fg = get_or_create_feature_group(fs, df)

    # Hopsworks expects timestamp as datetime, not string
    df = df.copy()
    if df["timestamp"].dtype == object:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    fg.insert(df, write_options={"wait_for_job": True})
    logger.info(f"Inserted {len(df)} rows into feature store")


def read_training_data(
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """
    Read historical features + targets from the Feature Store for training.

    Parameters
    ----------
    start_date : 'YYYY-MM-DD' or None
    end_date   : 'YYYY-MM-DD' or None
    """
    project = get_hopsworks_project()
    fs = project.get_feature_store()

    try:
        fg = fs.get_feature_group(
            name=FEATURE_GROUP_NAME, version=FEATURE_GROUP_VERSION
        )
        query = fg.select_all()

        # Build a training dataset (point-in-time correct)
        td = fs.get_or_create_training_dataset(
            name="aqi_training_dataset",
            version=1,
            description="Full historical features for AQI model training",
            data_format="csv",
            splits={},
        )

        df = query.read()
        if start_date:
            df = df[df["timestamp"] >= pd.Timestamp(start_date, tz="UTC")]
        if end_date:
            df = df[df["timestamp"] <= pd.Timestamp(end_date, tz="UTC")]

        logger.info(f"Read {len(df)} rows from feature store for training")
        return df

    except Exception as exc:
        logger.error(f"Failed to read training data: {exc}")
        raise


def read_latest_features(n_rows: int = 72) -> pd.DataFrame:
    """
    Read the most recent `n_rows` rows from the online feature store
    for real-time inference.
    """
    project = get_hopsworks_project()
    fs = project.get_feature_store()

    try:
        fg = fs.get_feature_group(
            name=FEATURE_GROUP_NAME, version=FEATURE_GROUP_VERSION
        )
        df = fg.read()
        df = df.sort_values("timestamp", ascending=False).head(n_rows)
        logger.info(f"Fetched {len(df)} latest rows for inference")
        return df
    except Exception as exc:
        logger.error(f"Failed to read latest features: {exc}")
        raise
