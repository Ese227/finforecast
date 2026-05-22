"""
backend/ml/models.py
Three ML models: Linear Regression, Random Forest, Gradient Boosting.
Uses time-series cross-validation (no data leakage).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

MODEL_DIR = Path(os.getenv("MODEL_DIR", "./models"))
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ── feature columns used by all models ─────────────────────────────────────
FEATURE_COLS = [
    "daily_return", "ma_7", "ma_14", "ma_20", "ma_30",
    "volatility_10", "volatility_20", "rsi_14",
    "lag_1", "lag_2", "lag_3", "lag_5",
    "macd", "macd_signal", "bb_upper", "bb_lower",
]


class FinancialForecaster:
    """
    Trains and evaluates three models for a single asset.

    Model types
    ───────────
    linear_regression  — Ridge regression with feature scaling
    random_forest      — RandomForestRegressor (100 estimators)
    gradient_boosting  — GradientBoostingRegressor (200 estimators)
    """

    MODEL_CONFIGS: Dict[str, dict] = {
        "linear_regression": {
            "pipeline": lambda: Pipeline([
                ("scaler", StandardScaler()),
                ("model",  Ridge(alpha=1.0)),
            ]),
            "hyperparams": {"alpha": 1.0},
        },
        "random_forest": {
            "pipeline": lambda: Pipeline([
                ("scaler", StandardScaler()),
                ("model",  RandomForestRegressor(
                    n_estimators=100,
                    max_depth=10,
                    min_samples_split=5,
                    random_state=42,
                    n_jobs=-1,
                )),
            ]),
            "hyperparams": {"n_estimators": 100, "max_depth": 10},
        },
        "gradient_boosting": {
            "pipeline": lambda: Pipeline([
                ("scaler", StandardScaler()),
                ("model",  GradientBoostingRegressor(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=4,
                    subsample=0.8,
                    random_state=42,
                )),
            ]),
            "hyperparams": {"n_estimators": 200, "learning_rate": 0.05},
        },
    }

    def __init__(self, symbol: str):
        self.symbol   = symbol
        self.pipelines: Dict[str, Pipeline] = {}

    # ── public ──────────────────────────────────────────────────────────────

    def prepare_data(self, feat_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Build X (features) and y (next-day close price) from the feature matrix.
        Target is the *next day's* close price — standard 1-step-ahead forecast.
        """
        df = feat_df.copy()
        # target: next-day close
        df["target"] = df["close"].shift(-1)
        df = df.dropna()

        X = df[FEATURE_COLS]
        y = df["target"]
        return X, y

    def train_all(self, feat_df: pd.DataFrame) -> Dict[str, dict]:
        """Train all three models. Returns evaluation metrics per model."""
        X, y = self.prepare_data(feat_df)
        metrics: Dict[str, dict] = {}

        for model_type, cfg in self.MODEL_CONFIGS.items():
            logger.info("Training %s on %s (%d samples)…", model_type, self.symbol, len(X))
            pipeline = cfg["pipeline"]()

            # Time-series cross-validation evaluation
            cv_metrics = self._time_series_cv(pipeline, X, y)

            # Re-train on full dataset for production use
            pipeline.fit(X, y)
            self.pipelines[model_type] = pipeline

            # Persist model to disk
            path = self._save_pipeline(model_type, pipeline)

            metrics[model_type] = {**cv_metrics, "model_path": str(path), "hyperparams": cfg["hyperparams"]}
            logger.info("  %s → MAE=%.4f  RMSE=%.4f  DirAcc=%.2f%%",
                        model_type, cv_metrics["mae"], cv_metrics["rmse"],
                        cv_metrics["direction_accuracy"] * 100)

        return metrics

    def predict(self, model_type: str, X: pd.DataFrame) -> np.ndarray:
        """Generate predictions using the named model."""
        if model_type not in self.pipelines:
            pipeline = self._load_pipeline(model_type)
            self.pipelines[model_type] = pipeline
        return self.pipelines[model_type].predict(X)

    def predict_next_day(self, feat_df: pd.DataFrame) -> Dict[str, float]:
        """Predict tomorrow's close price for every model."""
        X, _ = self.prepare_data(feat_df)
        last_row = X.iloc[[-1]]
        results = {}
        for model_type in self.MODEL_CONFIGS:
            try:
                pred = self.predict(model_type, last_row)[0]
                results[model_type] = float(pred)
            except Exception as exc:
                logger.warning("Prediction failed for %s/%s: %s", self.symbol, model_type, exc)
        return results

    # ── private ─────────────────────────────────────────────────────────────

    @staticmethod
    def _time_series_cv(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series,
                        n_splits: int = 5) -> dict:
        """
        Walk-forward time-series cross-validation.
        Never uses future data for training — no leakage.
        """
        tscv = TimeSeriesSplit(n_splits=n_splits)
        maes, rmses, r2s, dir_accs, mapes = [], [], [], [], []

        for train_idx, test_idx in tscv.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)

            maes.append(mean_absolute_error(y_test, y_pred))
            rmses.append(np.sqrt(mean_squared_error(y_test, y_pred)))
            r2s.append(r2_score(y_test, y_pred))

            # Direction accuracy
            actual_dir  = np.sign(y_test.values[1:]   - y_test.values[:-1])
            pred_dir    = np.sign(y_pred[1:]           - y_pred[:-1])
            dir_accs.append(np.mean(actual_dir == pred_dir))

            # MAPE
            mask = y_test.values != 0
            if mask.any():
                mapes.append(np.mean(np.abs((y_test.values[mask] - y_pred[mask]) / y_test.values[mask])) * 100)

        return {
            "mae":                float(np.mean(maes)),
            "rmse":               float(np.mean(rmses)),
            "r2_score":           float(np.mean(r2s)),
            "direction_accuracy": float(np.mean(dir_accs)),
            "mape":               float(np.mean(mapes)) if mapes else None,
        }

    def _save_pipeline(self, model_type: str, pipeline: Pipeline) -> Path:
        path = MODEL_DIR / f"{self.symbol.replace('/', '_')}_{model_type}.pkl"
        joblib.dump(pipeline, path)
        return path

    def _load_pipeline(self, model_type: str) -> Pipeline:
        path = MODEL_DIR / f"{self.symbol.replace('/', '_')}_{model_type}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"Model not found at {path}. Train it first.")
        return joblib.load(path)
