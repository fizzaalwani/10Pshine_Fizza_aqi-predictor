"""
tests/test_models.py
---------------------
Unit tests for the training pipeline.
Run with: pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training_pipeline.models import (
    build_random_forest,
    build_ridge,
    get_all_models,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def regression_data():
    """Simple synthetic regression dataset."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 10))
    y = X[:, 0] * 30 + X[:, 1] * -10 + rng.normal(0, 5, 200) + 80
    return X, y


# ── Ridge ─────────────────────────────────────────────────────────────────────

def test_ridge_fit_predict(regression_data):
    X, y = regression_data
    model = build_ridge()
    model.fit(X[:150], y[:150])
    preds = model.predict(X[150:])
    assert preds.shape == (50,)
    assert not np.isnan(preds).any()


# ── Random Forest ─────────────────────────────────────────────────────────────

def test_rf_fit_predict(regression_data):
    X, y = regression_data
    model = build_random_forest(n_estimators=10)
    model.fit(X[:150], y[:150])
    preds = model.predict(X[150:])
    assert preds.shape == (50,)
    assert not np.isnan(preds).any()


def test_rf_feature_importance(regression_data):
    X, y = regression_data
    model = build_random_forest(n_estimators=10)
    model.fit(X, y)
    imp = model.feature_importances_
    assert imp.shape == (10,)
    assert abs(imp.sum() - 1.0) < 1e-6, "Feature importances should sum to 1"


# ── XGBoost (optional) ────────────────────────────────────────────────────────

def test_xgboost_fit_predict(regression_data):
    try:
        from src.training_pipeline.models import build_xgboost
        X, y = regression_data
        model = build_xgboost(n_estimators=50)
        model.fit(X[:150], y[:150])
        preds = model.predict(X[150:])
        assert preds.shape == (50,)
        assert not np.isnan(preds).any()
    except ImportError:
        pytest.skip("xgboost not installed")


# ── All models ────────────────────────────────────────────────────────────────

def test_get_all_models_returns_dict():
    models = get_all_models()
    assert isinstance(models, dict)
    assert len(models) >= 2  # At minimum ridge + random_forest


def test_all_models_fit_predict(regression_data):
    """All models should fit and predict without errors."""
    X, y = regression_data
    models = get_all_models()

    for name, model in models.items():
        if name == "lstm":
            pytest.skip("LSTM requires TF and sequence data")
        model.fit(X[:150], y[:150])
        preds = model.predict(X[150:])
        assert preds.shape[0] > 0, f"{name}: empty predictions"
        assert not np.isnan(preds).any(), f"{name}: NaN in predictions"


# ── Metrics ───────────────────────────────────────────────────────────────────

def test_evaluate_metrics(regression_data):
    from src.training_pipeline.train import evaluate

    X, y = regression_data
    model = build_ridge()
    model.fit(X[:150], y[:150])
    metrics = evaluate(model, X[150:], y[150:])

    assert "rmse" in metrics
    assert "mae"  in metrics
    assert "r2"   in metrics
    assert metrics["rmse"] >= 0
    assert metrics["mae"]  >= 0
    assert metrics["r2"]   <= 1.0


# ── Alerts ────────────────────────────────────────────────────────────────────

def test_alerts_triggered():
    from src.utils.alerts import check_alerts

    predictions = {
        "Day 1 (2024-01-16)": 160.0,  # Unhealthy → should trigger
        "Day 2 (2024-01-17)":  90.0,  # Moderate  → no alert
    }
    alerts = check_alerts(predictions)
    assert len(alerts) == 1
    assert alerts[0]["date"] == "Day 1 (2024-01-16)"
    assert alerts[0]["aqi"] == 160.0


def test_no_alerts_for_good_aqi():
    from src.utils.alerts import check_alerts

    predictions = {"Day 1": 30.0, "Day 2": 45.0}
    alerts = check_alerts(predictions)
    assert len(alerts) == 0


def test_aqi_category_boundaries():
    from src.utils.alerts import get_aqi_category

    assert get_aqi_category(0)[0]   == "Good"
    assert get_aqi_category(50)[0]  == "Good"
    assert get_aqi_category(51)[0]  == "Moderate"
    assert get_aqi_category(100)[0] == "Moderate"
    assert get_aqi_category(151)[0] == "Unhealthy"
    assert get_aqi_category(300)[0] == "Very Unhealthy"
    assert get_aqi_category(350)[0] == "Hazardous"
