"""
backend/ml/feature_engineering.py
Computes technical indicators and lag features from raw OHLCV data.
All features are persisted to the `features` table.
"""
from __future__ import annotations

import logging
from datetime import date

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session
from sqlalchemy.dialects.mysql import insert as mysql_insert

from ..db.models import Asset, Feature, Price

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Transforms raw price data into a rich feature matrix.

    Features computed
    ─────────────────
    • Daily return
    • Moving averages (5, 10, 20, 50)
    • Rolling volatility (10, 20)
    • RSI-14
    • Lag prices (1, 2, 3, 5 days)
    • MACD & Signal line
    • Bollinger Bands (upper / lower)
    """

    def __init__(self, db: Session):
        self.db = db

    # ── public ──────────────────────────────────────────────────────────────

    def compute_and_store(self, symbol: str) -> pd.DataFrame:
        """
        Load prices for *symbol*, engineer features, persist, and return the
        feature DataFrame (indexed by date).
        """
        asset = self.db.query(Asset).filter_by(symbol=symbol).first()
        if not asset:
            raise ValueError(f"Unknown symbol '{symbol}'.")

        df = self._load_prices(asset.id)
        if len(df) < 60:
            raise ValueError(f"Insufficient price data for {symbol} (need ≥60 rows).")

        feat = self._engineer(df)
        self._upsert_features(asset.id, feat)
        return feat

    def get_feature_dataframe(self, symbol: str) -> pd.DataFrame:
        """Return the stored feature matrix for *symbol*."""
        asset = self.db.query(Asset).filter_by(symbol=symbol).first()
        if not asset:
            raise ValueError(f"Unknown symbol '{symbol}'.")

        rows = (
            self.db.query(Feature)
            .filter_by(asset_id=asset.id)
            .order_by(Feature.feature_date)
            .all()
        )
        if not rows:
            return self.compute_and_store(symbol)

        columns = [
            "daily_return", "ma_7", "ma_14", "ma_20", "ma_30",
            "volatility_10", "volatility_20", "rsi_14",
            "lag_1", "lag_2", "lag_3", "lag_5",
            "macd", "macd_signal", "bb_upper", "bb_lower",
        ]
        data = {col: [float(getattr(r, col) or 0) for r in rows] for col in columns}
        data["date"] = [r.feature_date for r in rows]

        df = pd.DataFrame(data)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")

        # Add close price so models can build targets
        price_rows = (
            self.db.query(Price)
            .filter_by(asset_id=asset.id)
            .order_by(Price.price_date)
            .all()
        )
        price_map = {r.price_date: float(r.close_price) for r in price_rows}
        df["close"] = [price_map.get(d.date(), None) for d in df.index]
        df = df.dropna(subset=["close"])
        return df

    # ── private ─────────────────────────────────────────────────────────────

    def _load_prices(self, asset_id: int) -> pd.DataFrame:
        rows = (
            self.db.query(Price)
            .filter_by(asset_id=asset_id)
            .order_by(Price.price_date)
            .all()
        )
        df = pd.DataFrame(
            {
                "date":   [r.price_date for r in rows],
                "close":  [float(r.close_price) for r in rows],
                "high":   [float(r.high_price  or r.close_price) for r in rows],
                "low":    [float(r.low_price   or r.close_price) for r in rows],
                "volume": [r.volume or 0 for r in rows],
            }
        )
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date")

    @staticmethod
    def _engineer(df: pd.DataFrame) -> pd.DataFrame:
        c = df["close"].copy()

        feat                  = pd.DataFrame(index=df.index)
        feat["close"]         = c
        feat["daily_return"]  = c.pct_change()
        feat["ma_7"]          = c.rolling(7).mean()
        feat["ma_14"]         = c.rolling(14).mean()
        feat["ma_20"]         = c.rolling(20).mean()
        feat["ma_30"]         = c.rolling(30).mean()
        feat["volatility_10"] = feat["daily_return"].rolling(10).std()
        feat["volatility_20"] = feat["daily_return"].rolling(20).std()

        # RSI-14
        delta = c.diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rs    = gain / loss.replace(0, np.nan)
        feat["rsi_14"] = 100 - (100 / (1 + rs))

        # Lag features
        for lag in (1, 2, 3, 5):
            feat[f"lag_{lag}"] = c.shift(lag)

        # MACD (12-26-9)
        ema12              = c.ewm(span=12, adjust=False).mean()
        ema26              = c.ewm(span=26, adjust=False).mean()
        feat["macd"]       = ema12 - ema26
        feat["macd_signal"]= feat["macd"].ewm(span=9, adjust=False).mean()

        # Bollinger Bands (20, 2σ)
        bb_mid             = c.rolling(20).mean()
        bb_std             = c.rolling(20).std()
        feat["bb_upper"]   = bb_mid + 2 * bb_std
        feat["bb_lower"]   = bb_mid - 2 * bb_std

        return feat.dropna()

    def _upsert_features(self, asset_id: int, feat: pd.DataFrame) -> None:
        cols = [
            "daily_return", "ma_7", "ma_14", "ma_20", "ma_30",
            "volatility_10", "volatility_20", "rsi_14",
            "lag_1", "lag_2", "lag_3", "lag_5",
            "macd", "macd_signal", "bb_upper", "bb_lower",
        ]
        records = []
        for idx, row in feat.iterrows():
            rec = {"asset_id": asset_id, "feature_date": idx.date()}
            for col in cols:
                val = row.get(col, None)
                rec[col] = round(float(val), 8) if pd.notna(val) else None
            records.append(rec)

        if not records:
            return

        for rec in records:
            existing = (
                self.db.query(Feature)
                .filter_by(asset_id=rec["asset_id"], feature_date=rec["feature_date"])
                .first()
            )
            if existing:
                for col in cols:
                    setattr(existing, col, rec[col])
            else:
                self.db.add(Feature(**rec))

        self.db.commit()
        logger.info("Upserted %d feature rows for asset_id=%d", len(records), asset_id)
