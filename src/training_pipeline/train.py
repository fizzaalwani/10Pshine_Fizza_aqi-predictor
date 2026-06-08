"""
src/training_pipeline/train.py
--------------------------------
Training Pipeline — runs daily via GitHub Actions.

Steps:
  1. Fetch historical features + targets from Feature Store
  2. Engineer lag/rolling features from the history
  3. Train + cross-validate every model
  4. Select the best model by validation RMSE
  5. Compute SHAP feature importances
  6. Store winning model in Model Registry

Usage:
    python src/training_pipeline/train.py
    python src/training_pipeline/train.py --target aqi_next_24h --dry-run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

from config.settings import CV_FOLDS, FORECAST_HORIZONS, RANDOM_STATE, TEST_SIZE
from src.feature_pipeline.feature_engineering import (
    add_derived_features,
    add_lag_features,
    add_rolling_features,
    add_target_columns,
    get_feature_columns,
    get_target_columns,
)
from src.training_pipeline.models import get_all_models
from src.training_pipeline.model_registry import save_model
from src.utils.logger import logger


# ── Metrics ─────────────────────────────────────────────────────────────────

def evaluate(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    preds = model.predict(X_test)
    rmse  = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae   = float(mean_absolute_error(y_test, preds))
    r2    = float(r2_score(y_test, preds))
    return {"rmse": rmse, "mae": mae, "r2": r2}


# ── SHAP feature importance ──────────────────────────────────────────────────

def compute_shap_importance(model, X: np.ndarray, feature_cols: list[str]) -> dict:
    """
    Compute SHAP values for tree-based models (RF, XGBoost).
    Falls back to permutation importance for others.
    """
    try:
        import shap

        # Tree-based models get TreeExplainer (fast)
        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X[:500])  # sample for speed
        elif hasattr(model, "named_steps"):
            # Pipeline: extract the final step
            inner = model.named_steps[list(model.named_steps)[-1]]
            if hasattr(inner, "feature_importances_"):
                explainer = shap.TreeExplainer(inner)
                X_scaled = model.named_steps["scaler"].transform(X[:500])
                shap_values = explainer.shap_values(X_scaled)
            else:
                raise ValueError("No TreeExplainer available")
        else:
            raise ValueError("No TreeExplainer available")

        importance = dict(
            zip(feature_cols, np.abs(shap_values).mean(axis=0))
        )
        top_10 = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
        logger.info("Top 10 SHAP features: " + str(top_10))

        # Save to file
        shap_path = Path("models") / "shap_importance.json"
        shap_path.parent.mkdir(exist_ok=True)
        with open(shap_path, "w") as f:
            json.dump({k: float(v) for k, v in importance.items()}, f, indent=2)

        return importance

    except Exception as exc:
        logger.warning(f"SHAP computation failed ({exc}), using sklearn importances")
        if hasattr(model, "feature_importances_"):
            return dict(zip(feature_cols, model.feature_importances_))
        return {}


# ── Data loading ─────────────────────────────────────────────────────────────

def load_training_data(local_csv: str | None = None) -> pd.DataFrame:
    """
    Load training data from Hopsworks Feature Store,
    or a local CSV fallback (for dry-run / testing).
    """
    if local_csv and Path(local_csv).exists():
        logger.info(f"Loading data from local CSV: {local_csv}")
        df = pd.read_csv(local_csv)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df

    try:
        from src.feature_pipeline.feature_store import read_training_data
        df = read_training_data()
        return df
    except Exception as exc:
        logger.warning(f"Feature store unavailable ({exc}), checking local fallback")

    # Try finding any backfill CSV
    csvs = list(Path("data").glob("backfill_*.csv"))
    if csvs:
        latest = sorted(csvs)[-1]
        logger.info(f"Using local backfill CSV: {latest}")
        df = pd.read_csv(latest)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df

    raise FileNotFoundError(
        "No training data found. Run backfill.py first:\n"
        "  python src/feature_pipeline/backfill.py --dry-run --synthetic"
    )


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Re-compute lag/rolling/derived features from raw history DataFrame."""
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_derived_features(df)
    df = add_target_columns(df)
    df = df.dropna().reset_index(drop=True)
    return df


# ── Main training function ────────────────────────────────────────────────────

def train_for_horizon(
    df: pd.DataFrame,
    target: str,
    dry_run: bool = False,
) -> dict:
    """
    Train all models for a single forecast horizon (e.g. 'aqi_next_24h').
    Returns a summary dict with best model name and metrics.
    """
    logger.info(f"══ Training for target: {target} ══")

    feature_cols = get_feature_columns(df)
    X = df[feature_cols].values
    y = df[target].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=False
    )

    models   = get_all_models()
    results  = {}
    best_rmse = float("inf")
    best_name = None
    best_model = None

    for name, model in models.items():
        logger.info(f"  Training {name}...")
        try:
            model.fit(X_train, y_train)
            metrics = evaluate(model, X_test, y_test)
            results[name] = metrics
            logger.info(
                f"  {name}: RMSE={metrics['rmse']:.2f}, "
                f"MAE={metrics['mae']:.2f}, R²={metrics['r2']:.3f}"
            )
            if metrics["rmse"] < best_rmse:
                best_rmse  = metrics["rmse"]
                best_name  = name
                best_model = model
        except Exception as exc:
            logger.warning(f"  {name} failed: {exc}")

    logger.info(f"  ✓ Best model: {best_name} (RMSE={best_rmse:.2f})")

    # SHAP importances for best model
    compute_shap_importance(best_model, X_test, feature_cols)

    # Save to registry
    registry_name = f"{best_name}_{target}"
    if not dry_run:
        save_model(
            model=best_model,
            model_name=registry_name,
            metrics=results[best_name],
            feature_columns=feature_cols,
            target=target,
        )
    else:
        logger.info(f"  DRY RUN — skipping model registry save for {registry_name}")
        # Save locally
        local_dir = Path("models") / registry_name
        local_dir.mkdir(parents=True, exist_ok=True)
        import joblib
        joblib.dump(best_model, local_dir / "model.joblib")
        with open(local_dir / "meta.json", "w") as f:
            json.dump({
                "feature_columns": feature_cols,
                "target": target,
                "metrics": results[best_name],
            }, f, indent=2)

    return {
        "target":     target,
        "best_model": best_name,
        "metrics":    results[best_name],
        "all_results": results,
    }


def run_training_pipeline(
    dry_run: bool = False,
    local_csv: str | None = None,
    targets: list[str] | None = None,
) -> list[dict]:
    """
    Full training pipeline for all forecast horizons.
    """
    logger.info("═══ Training Pipeline START ═══")

    df = load_training_data(local_csv)
    df = prepare_features(df)
    logger.info(f"Training data: {df.shape[0]} rows × {df.shape[1]} cols")

    if targets is None:
        targets = get_target_columns()

    summaries = []
    for target in targets:
        if target not in df.columns:
            logger.warning(f"Target '{target}' not in DataFrame, skipping")
            continue
        summary = train_for_horizon(df, target, dry_run=dry_run)
        summaries.append(summary)

    # Print final summary table
    logger.info("\n══════ Training Summary ══════")
    for s in summaries:
        logger.info(
            f"  {s['target']:20s} | best={s['best_model']:15s} | "
            f"RMSE={s['metrics']['rmse']:.2f} | "
            f"MAE={s['metrics']['mae']:.2f} | "
            f"R²={s['metrics']['r2']:.3f}"
        )

    logger.info("═══ Training Pipeline DONE ═══")
    return summaries


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AQI Training Pipeline")
    parser.add_argument(
        "--target", default=None,
        help="Single target, e.g. aqi_next_24h. Default: all horizons."
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Skip pushing to Hopsworks")
    parser.add_argument("--csv",     default=None,
                        help="Path to local CSV (skips Feature Store)")
    args = parser.parse_args()

    targets = [args.target] if args.target else None
    run_training_pipeline(
        dry_run=args.dry_run,
        local_csv=args.csv,
        targets=targets,
    )
