"""
src/training_pipeline/models.py
--------------------------------
Defines all models used for AQI forecasting.

Models:
  1. RidgeRegression   — fast baseline
  2. RandomForest      — robust, interpretable
  3. XGBoost           — usually best for tabular data
  4. LSTM              — sequence-aware deep learning

Each model is wrapped in a common interface:
  .fit(X_train, y_train)
  .predict(X)
  .name  → str
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    import tensorflow as tf
    from tensorflow import keras
    _HAS_TF = True
except ImportError:
    _HAS_TF = False

from config.settings import RANDOM_STATE
from src.utils.logger import logger


# ── Scikit-learn models ─────────────────────────────────────────────────────

def build_ridge(alpha: float = 1.0) -> Pipeline:
    """Ridge regression with standard scaling."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge",  Ridge(alpha=alpha)),
    ])


def build_random_forest(
    n_estimators: int = 200,
    max_depth: int | None = None,
) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def build_xgboost(
    n_estimators: int = 300,
    learning_rate: float = 0.05,
    max_depth: int = 6,
) -> "xgb.XGBRegressor":
    if not _HAS_XGB:
        raise ImportError("xgboost not installed. Run: pip install xgboost")
    return xgb.XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        verbosity=0,
    )


# ── LSTM model ──────────────────────────────────────────────────────────────

def build_lstm(
    input_shape: tuple[int, int],
    units: int = 64,
    dropout: float = 0.2,
) -> "keras.Model":
    """
    LSTM model for sequence-based AQI prediction.

    Parameters
    ----------
    input_shape : (timesteps, n_features)
    units       : LSTM hidden units
    dropout     : Dropout rate
    """
    if not _HAS_TF:
        raise ImportError("TensorFlow not installed. Run: pip install tensorflow")

    model = keras.Sequential([
        keras.layers.LSTM(
            units, return_sequences=True,
            input_shape=input_shape,
            dropout=dropout,
        ),
        keras.layers.LSTM(units // 2, dropout=dropout),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1),
    ], name="aqi_lstm")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],
    )
    return model


class LSTMWrapper:
    """
    Sklearn-compatible wrapper for the Keras LSTM model.
    Handles sequence reshaping internally.
    """
    def __init__(
        self,
        sequence_length: int = 24,
        units: int = 64,
        dropout: float = 0.2,
        epochs: int = 30,
        batch_size: int = 32,
    ):
        self.sequence_length = sequence_length
        self.units = units
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.scaler = StandardScaler()
        self.name = "LSTM"

    def _make_sequences(self, X: np.ndarray) -> np.ndarray:
        """Convert 2D array to 3D sequences: (samples, timesteps, features)."""
        seqs = []
        for i in range(self.sequence_length, len(X)):
            seqs.append(X[i - self.sequence_length: i])
        return np.array(seqs)

    def fit(self, X: np.ndarray, y: np.ndarray):
        if not _HAS_TF:
            raise ImportError("TensorFlow not installed")

        X_scaled = self.scaler.fit_transform(X)
        X_seq    = self._make_sequences(X_scaled)
        y_seq    = y[self.sequence_length:]

        self.model = build_lstm(
            input_shape=(self.sequence_length, X.shape[1]),
            units=self.units,
            dropout=self.dropout,
        )
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )
        self.model.fit(
            X_seq, y_seq,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.1,
            callbacks=[early_stop],
            verbose=0,
        )
        logger.info(f"LSTM training complete ({self.epochs} epochs)")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        X_seq    = self._make_sequences(X_scaled)
        return self.model.predict(X_seq, verbose=0).flatten()


# ── Model registry / factory ────────────────────────────────────────────────

def get_all_models() -> dict:
    """Return a dict of {name: model_instance} for all available models."""
    models = {
        "ridge":         build_ridge(),
        "random_forest": build_random_forest(),
    }
    if _HAS_XGB:
        models["xgboost"] = build_xgboost()
    if _HAS_TF:
        models["lstm"] = LSTMWrapper()

    logger.info(f"Available models: {list(models.keys())}")
    return models
