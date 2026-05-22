"""
backend/ml/data_ingestion.py
Fetches historical OHLCV data via yfinance and persists it in MySQL.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import List, Optional

import pandas as pd
import yfinance as yf
from sqlalchemy.orm import Session
from sqlalchemy.dialects.mysql import insert as mysql_insert

from ..db.models import Asset, Price

logger = logging.getLogger(__name__)

# ── asset registry ──────────────────────────────────────────────────────────
ASSET_REGISTRY: list[dict] = [
    {"symbol": "EURUSD=X",  "name": "Euro / US Dollar",          "asset_type": "forex",     "base_currency": "USD"},
    {"symbol": "GBPUSD=X",  "name": "British Pound / US Dollar", "asset_type": "forex",     "base_currency": "USD"},
    {"symbol": "JPY=X",     "name": "US Dollar / Japanese Yen",  "asset_type": "forex",     "base_currency": "JPY"},
    {"symbol": "GC=F",      "name": "Gold Futures",              "asset_type": "commodity", "base_currency": "USD"},
    {"symbol": "SI=F",      "name": "Silver Futures",            "asset_type": "commodity", "base_currency": "USD"},
    {"symbol": "AAPL",      "name": "Apple Inc.",                "asset_type": "stock",     "base_currency": "USD"},
    {"symbol": "TSLA",      "name": "Tesla Inc.",                "asset_type": "stock",     "base_currency": "USD"},
    {"symbol": "BTC-USD",   "name": "Bitcoin / US Dollar",       "asset_type": "crypto",    "base_currency": "USD"},
    {"symbol": "MSFT",      "name": "Microsoft Corporation",       "asset_type": "stock",  "base_currency": "USD"},
    {"symbol": "NVDA",      "name": "NVIDIA Corporation",            "asset_type": "stock",  "base_currency": "USD"},
    {"symbol": "AMZN",      "name": "Amazon.com Inc.",               "asset_type": "stock",  "base_currency": "USD"},
    {"symbol": "ETH-USD",   "name": "Ethereum / US Dollar",          "asset_type": "crypto", "base_currency": "USD"},
    {"symbol": "SOL-USD",   "name": "Solana / US Dollar",            "asset_type": "crypto", "base_currency": "USD"},
    {"symbol": "AUDUSD=X",  "name": "Australian Dollar / US Dollar", "asset_type": "forex",  "base_currency": "USD"},
    {"symbol": "CADUSD=X",  "name": "Canadian Dollar / US Dollar",   "asset_type": "forex",  "base_currency": "USD"},
]


class DataIngestionService:
    """Orchestrates fetching and storing market data for all supported assets."""

    def __init__(self, db: Session):
        self.db = db

    # ── public interface ────────────────────────────────────────────────────

    def ensure_assets_exist(self) -> None:
        """Upsert all assets from the registry into the database."""
        for rec in ASSET_REGISTRY:
            asset = self.db.query(Asset).filter_by(symbol=rec["symbol"]).first()
            if not asset:
                asset = Asset(**rec)
                self.db.add(asset)
        self.db.commit()
        logger.info("Asset registry synchronised (%d assets).", len(ASSET_REGISTRY))

    def ingest_all(self, lookback_days: int = 730) -> dict[str, int]:
        """
        Fetch and store price data for every asset.

        Returns a mapping of symbol → rows inserted.
        """
        self.ensure_assets_exist()
        results: dict[str, int] = {}
        for rec in ASSET_REGISTRY:
            try:
                rows = self.ingest_asset(rec["symbol"], lookback_days=lookback_days)
                results[rec["symbol"]] = rows
            except Exception as exc:
                logger.error("Failed to ingest %s: %s", rec["symbol"], exc)
                results[rec["symbol"]] = -1
        return results

    def ingest_asset(self, symbol: str, lookback_days: int = 730) -> int:
        """
        Fetch OHLCV data for *symbol* and upsert into the prices table.

        Returns the number of rows written.
        """
        asset = self.db.query(Asset).filter_by(symbol=symbol).first()
        if not asset:
            raise ValueError(f"Unknown symbol '{symbol}' — run ensure_assets_exist() first.")

        end_date   = date.today()
        start_date = end_date - timedelta(days=lookback_days)

        logger.info("Fetching %s  %s → %s", symbol, start_date, end_date)
        df = self._download(symbol, start_date, end_date)
        if df.empty:
            logger.warning("No data returned for %s", symbol)
            return 0

        rows_written = self._upsert_prices(asset.id, df)
        logger.info("Stored %d rows for %s", rows_written, symbol)
        return rows_written

    def get_price_dataframe(self, symbol: str, lookback_days: int = 730) -> pd.DataFrame:
        """
        Return a clean DataFrame of close prices for *symbol* from the DB.
        Falls back to yfinance if the DB is empty.
        """
        asset = self.db.query(Asset).filter_by(symbol=symbol).first()
        if not asset:
            raise ValueError(f"Unknown symbol '{symbol}'.")

        cutoff = date.today() - timedelta(days=lookback_days)
        rows = (
            self.db.query(Price)
            .filter(Price.asset_id == asset.id, Price.price_date >= cutoff)
            .order_by(Price.price_date)
            .all()
        )
        if not rows:
            # fallback — fetch live and return without storing
            df = self._download(symbol, cutoff, date.today())
            return df

        df = pd.DataFrame(
            {
                "date":   [r.price_date for r in rows],
                "open":   [float(r.open_price  or 0) for r in rows],
                "high":   [float(r.high_price  or 0) for r in rows],
                "low":    [float(r.low_price   or 0) for r in rows],
                "close":  [float(r.close_price)      for r in rows],
                "volume": [r.volume or 0             for r in rows],
            }
        )
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        return df

    # ── private helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _download(symbol: str, start: date, end: date) -> pd.DataFrame:
        """Download OHLCV from yfinance and normalise column names."""
        raw = yf.download(symbol, start=str(start), end=str(end), progress=False, auto_adjust=True)
        if raw.empty:
            return pd.DataFrame()

        # yfinance sometimes returns MultiIndex columns
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [c[0].lower() for c in raw.columns]
        else:
            raw.columns = [c.lower() for c in raw.columns]

        raw.index = pd.to_datetime(raw.index)
        raw = raw.rename(columns={"adj close": "close"})
        return raw[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])

    def _upsert_prices(self, asset_id: int, df: pd.DataFrame) -> int:
        """Upsert OHLCV rows — compatible with all MySQL configurations."""
        count = 0
        for idx, row in df.iterrows():
            price_date = idx.date()
            existing = self.db.query(Price).filter_by(
                asset_id=asset_id, price_date=price_date
            ).first()
            if existing:
                existing.open_price  = round(float(row["open"]),  6)
                existing.high_price  = round(float(row["high"]),  6)
                existing.low_price   = round(float(row["low"]),   6)
                existing.close_price = round(float(row["close"]), 6)
                existing.volume      = int(row["volume"]) if pd.notna(row["volume"]) else None
            else:
                self.db.add(Price(
                    asset_id    = asset_id,
                    price_date  = price_date,
                    open_price  = round(float(row["open"]),  6),
                    high_price  = round(float(row["high"]),  6),
                    low_price   = round(float(row["low"]),   6),
                    close_price = round(float(row["close"]), 6),
                    volume      = int(row["volume"]) if pd.notna(row["volume"]) else None,
                ))
            count += 1
        self.db.commit()
        return count
