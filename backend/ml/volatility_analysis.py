"""
backend/ml/volatility_analysis.py

Core distinctive contribution:
  Evaluates ML model reliability under different volatility regimes.

Research question:
  How does market volatility affect the reliability of machine learning
  predictions across multiple asset classes?
"""
from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .models import FEATURE_COLS

logger = logging.getLogger(__name__)

VOLATILITY_WINDOW   = 20    # days for rolling volatility
ROLLING_TRAIN_SIZE  = 120   # minimum training window (days)
ROLLING_STEP        = 20    # step size for walk-forward evaluation


def classify_volatility(rolling_vol: pd.Series) -> pd.Series:
    """
    Classify each date into Low / Medium / High volatility regime
    using tertile thresholds of the rolling volatility series.
    """
    low_thresh  = rolling_vol.quantile(0.33)
    high_thresh = rolling_vol.quantile(0.67)

    def _label(v):
        if v <= low_thresh:
            return "Low"
        elif v <= high_thresh:
            return "Medium"
        else:
            return "High"

    return rolling_vol.apply(_label)


def run_volatility_experiment(feat_df: pd.DataFrame) -> Dict:
    """
    Walk-forward evaluation with volatility regime labelling.

    For each rolling window:
      1. Train all 3 models on the training slice
      2. Predict on the test slice
      3. Assign a volatility label to each test window
      4. Record MAE, RMSE, direction accuracy per model per regime

    Returns a structured dict ready for the API and dashboard.
    """
    if len(feat_df) < ROLLING_TRAIN_SIZE + ROLLING_STEP * 2:
        raise ValueError("Insufficient data for volatility experiment (need ≥200 rows).")

    # ── Compute rolling volatility label for each date ─────────────────────
    returns     = feat_df["close"].pct_change()
    rolling_vol = returns.rolling(VOLATILITY_WINDOW).std()
    vol_labels  = classify_volatility(rolling_vol.dropna())

    # ── Prepare X / y ──────────────────────────────────────────────────────
    df = feat_df.copy().dropna()
    df["target"] = df["close"].shift(-1)
    df = df.dropna()

    X = df[FEATURE_COLS]
    y = df["target"]

    # ── Walk-forward loop ──────────────────────────────────────────────────
    model_configs = {
        "Linear Regression": Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))]),
        "Random Forest":     Pipeline([("sc", StandardScaler()), ("m", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))]),
        "Gradient Boosting": Pipeline([("sc", StandardScaler()), ("m", GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42))]),
    }

    # results[model][volatility_group] = list of window metrics
    results: Dict[str, Dict[str, List[dict]]] = {m: {"Low": [], "Medium": [], "High": []} for m in model_configs}

    n = len(X)
    windows = []
    start = ROLLING_TRAIN_SIZE

    while start + ROLLING_STEP <= n:
        train_end  = start
        test_start = start
        test_end   = min(start + ROLLING_STEP, n)
        windows.append((train_end, test_start, test_end))
        start += ROLLING_STEP

    logger.info("Running volatility experiment: %d windows", len(windows))

    for train_end, test_start, test_end in windows:
        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]
        X_test  = X.iloc[test_start:test_end]
        y_test  = y.iloc[test_start:test_end]

        if len(X_test) < 3:
            continue

        # Determine volatility label for this window (mode of test dates)
        test_dates = X_test.index
        window_labels = [vol_labels.get(d, "Medium") for d in test_dates if d in vol_labels]
        if not window_labels:
            vol_label = "Medium"
        else:
            vol_label = max(set(window_labels), key=window_labels.count)

        for model_name, pipeline in model_configs.items():
            try:
                pipeline.fit(X_train, y_train)
                y_pred = pipeline.predict(X_test)

                mae  = float(mean_absolute_error(y_test, y_pred))
                rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

                # Direction accuracy
                actual_dir = np.sign(np.diff(y_test.values))
                pred_dir   = np.sign(np.diff(y_pred))
                dir_acc    = float(np.mean(actual_dir == pred_dir)) if len(actual_dir) > 0 else 0.5

                # Normalised MAE (as % of mean price) for cross-asset comparability
                mean_price = float(y_test.mean())
                nmae = mae / mean_price if mean_price != 0 else mae

                results[model_name][vol_label].append({
                    "mae":       mae,
                    "rmse":      rmse,
                    "dir_acc":   dir_acc,
                    "nmae":      nmae,
                    "window_end": str(test_dates[-1].date()),
                })
            except Exception as e:
                logger.warning("Window failed for %s: %s", model_name, e)

    # ── Aggregate by volatility group ──────────────────────────────────────
    summary = {}
    for model_name in model_configs:
        summary[model_name] = {}
        for vol_group in ["Low", "Medium", "High"]:
            windows_data = results[model_name][vol_group]
            if not windows_data:
                summary[model_name][vol_group] = {"mae": None, "rmse": None, "dir_acc": None, "nmae": None, "n_windows": 0}
                continue
            summary[model_name][vol_group] = {
                "mae":       round(float(np.mean([w["mae"]     for w in windows_data])), 4),
                "rmse":      round(float(np.mean([w["rmse"]    for w in windows_data])), 4),
                "dir_acc":   round(float(np.mean([w["dir_acc"] for w in windows_data])), 4),
                "nmae":      round(float(np.mean([w["nmae"]    for w in windows_data])), 6),
                "n_windows": len(windows_data),
            }

    # ── Time series of direction accuracy per model (for charting) ─────────
    timeseries: Dict[str, List[dict]] = {m: [] for m in model_configs}
    for train_end, test_start, test_end in windows:
        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]
        X_test  = X.iloc[test_start:test_end]
        y_test  = y.iloc[test_start:test_end]
        if len(X_test) < 3:
            continue
        window_date = str(X_test.index[-1].date())
        test_dates  = X_test.index
        window_labels = [vol_labels.get(d, "Medium") for d in test_dates if d in vol_labels]
        vol_label   = max(set(window_labels), key=window_labels.count) if window_labels else "Medium"

        for model_name, pipeline in model_configs.items():
            try:
                pipeline.fit(X_train, y_train)
                y_pred   = pipeline.predict(X_test)
                act_dir  = np.sign(np.diff(y_test.values))
                pred_dir = np.sign(np.diff(y_pred))
                dir_acc  = float(np.mean(act_dir == pred_dir)) if len(act_dir) > 0 else 0.5
                timeseries[model_name].append({"date": window_date, "dir_acc": round(dir_acc, 4), "vol_regime": vol_label})
            except Exception:
                pass

    return {
        "summary":    summary,
        "timeseries": timeseries,
        "vol_thresholds": {
            "low":  round(float(rolling_vol.quantile(0.33)), 6),
            "high": round(float(rolling_vol.quantile(0.67)), 6),
        },
    }
