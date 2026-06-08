"""
src/training_pipeline/model_registry.py
-----------------------------------------
Save trained models to Hopsworks Model Registry and load them back.

Models are stored with:
  - Serialised model artifact (joblib for sklearn, SavedModel for Keras)
  - Performance metrics (RMSE, MAE, R²)
  - Feature column list (to ensure consistent inference)
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np

from config.settings import HOPSWORKS_API_KEY, HOPSWORKS_PROJECT, MODEL_NAME
from src.utils.logger import logger


def _get_model_registry():
    """Return the Hopsworks Model Registry handle."""
    import hopsworks
    project = hopsworks.login(
        project=HOPSWORKS_PROJECT,
        api_key_value=HOPSWORKS_API_KEY,
    )
    return project.get_model_registry()


def save_model(
    model,
    model_name: str,
    metrics: dict,
    feature_columns: list[str],
    target: str,
    description: str = "",
) -> None:
    """
    Serialise and push a trained model + metadata to the Model Registry.

    Parameters
    ----------
    model           : fitted sklearn / keras model
    model_name      : name in the registry (e.g. 'xgboost_24h')
    metrics         : {'rmse': ..., 'mae': ..., 'r2': ...}
    feature_columns : ordered list of feature names used during training
    target          : target column name (e.g. 'aqi_next_24h')
    description     : free-text description
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Save model artifact
        artifact_path = Path(tmpdir) / "model.joblib"

        try:
            # Try Keras save first
            keras_path = Path(tmpdir) / "keras_model"
            model.model.save(str(keras_path))
            logger.info("Saved as Keras SavedModel")
            artifact_path = keras_path
        except AttributeError:
            joblib.dump(model, artifact_path)
            logger.info("Saved as joblib artifact")

        # Save feature metadata
        meta = {
            "feature_columns": feature_columns,
            "target": target,
            "metrics": metrics,
        }
        meta_path = Path(tmpdir) / "meta.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        # Push to Hopsworks
        try:
            mr = _get_model_registry()
            hops_model = mr.sklearn.create_model(
                name=model_name,
                metrics=metrics,
                description=description or f"AQI predictor for {target}",
                input_example=np.zeros((1, len(feature_columns))),
                model_schema=None,
            )
            hops_model.save(tmpdir)
            logger.info(f"Model '{model_name}' saved to Hopsworks registry")
        except Exception as exc:
            # Fallback: save locally
            local_path = Path("models") / model_name
            local_path.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, local_path / "model.joblib")
            with open(local_path / "meta.json", "w") as f:
                json.dump(meta, f, indent=2)
            logger.warning(
                f"Hopsworks unavailable ({exc}), saved locally to {local_path}"
            )


def load_model(model_name: str, version: int | None = None):
    """
    Load a model from the Hopsworks Model Registry.
    Falls back to local ./models/ directory if Hopsworks is unavailable.

    Returns (model, meta_dict)
    """
    try:
        mr = _get_model_registry()
        if version:
            hops_model = mr.get_model(model_name, version=version)
        else:
            hops_model = mr.get_best_model(model_name, metric="rmse", direction="min")

        model_dir = hops_model.download()

        meta_path = Path(model_dir) / "meta.json"
        with open(meta_path) as f:
            meta = json.load(f)

        # Try Keras first
        keras_path = Path(model_dir) / "keras_model"
        if keras_path.exists():
            from tensorflow import keras
            model = keras.models.load_model(str(keras_path))
        else:
            model = joblib.load(Path(model_dir) / "model.joblib")

        logger.info(f"Loaded '{model_name}' from Hopsworks registry")
        return model, meta

    except Exception as exc:
        logger.warning(f"Hopsworks load failed ({exc}), trying local fallback")

        local_path = Path("models") / model_name
        if not local_path.exists():
            raise FileNotFoundError(
                f"Model '{model_name}' not found locally or in Hopsworks"
            )

        meta_path = local_path / "meta.json"
        with open(meta_path) as f:
            meta = json.load(f)
        model = joblib.load(local_path / "model.joblib")
        logger.info(f"Loaded '{model_name}' from local fallback")
        return model, meta
