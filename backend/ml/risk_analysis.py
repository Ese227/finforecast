"""
backend/ml/risk_analysis.py
Professional-grade risk metrics for each asset.
"""
from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from ..db.models import Asset, RiskMetric

logger = logging.getLogger(__name__)

TRADING_DAYS = 252  # annualisation constant


class RiskAnalyser:
    """
    Computes and stores a comprehensive set of risk metrics.

    Metrics
    ───────
    • Annualised volatility
    • Maximum drawdown (and recovery)
    • Value-at-Risk (95% and 99%)
    • Conditional Value-at-Risk / Expected Shortfall (95%)
    • Sharpe ratio (risk-free = 0 for simplicity)
    • Sortino ratio
    • Calmar ratio
    """

    def __init__(self, db: Session):
        self.db = db

    # ── public ──────────────────────────────────────────────────────────────

    def compute_and_store(self, symbol: str, prices: pd.Series) -> Dict[str, float]:
        """
        Compute all metrics from a price *Series* indexed by date and persist.
        Returns a dict of metric name → value.
        """
        metrics = self._compute(prices)

        asset = self.db.query(Asset).filter_by(symbol=symbol).first()
        if asset:
            rec = RiskMetric(
                asset_id       = asset.id,
                period_days    = len(prices),
                annualised_vol = metrics.get("annualised_vol"),
                max_drawdown   = metrics.get("max_drawdown"),
                var_95         = metrics.get("var_95"),
                var_99         = metrics.get("var_99"),
                cvar_95        = metrics.get("cvar_95"),
                sharpe_ratio   = metrics.get("sharpe_ratio"),
                sortino_ratio  = metrics.get("sortino_ratio"),
                calmar_ratio   = metrics.get("calmar_ratio"),
            )
            self.db.add(rec)
            self.db.commit()

        return metrics

    def get_latest(self, symbol: str) -> Optional[Dict[str, float]]:
        """Return the most recently stored metrics for *symbol*."""
        asset = self.db.query(Asset).filter_by(symbol=symbol).first()
        if not asset:
            return None
        row = (
            self.db.query(RiskMetric)
            .filter_by(asset_id=asset.id)
            .order_by(RiskMetric.calculated_at.desc())
            .first()
        )
        if not row:
            return None
        return {
            "annualised_vol": float(row.annualised_vol or 0),
            "max_drawdown":   float(row.max_drawdown   or 0),
            "var_95":         float(row.var_95         or 0),
            "var_99":         float(row.var_99         or 0),
            "cvar_95":        float(row.cvar_95        or 0),
            "sharpe_ratio":   float(row.sharpe_ratio   or 0),
            "sortino_ratio":  float(row.sortino_ratio  or 0),
            "calmar_ratio":   float(row.calmar_ratio   or 0),
        }

    # ── private ─────────────────────────────────────────────────────────────

    @staticmethod
    def _compute(prices: pd.Series) -> Dict[str, float]:
        returns = prices.pct_change().dropna()
        if len(returns) < 20:
            return {}

        # ── Volatility ──────────────────────────────────────────────────────
        daily_vol       = returns.std()
        annualised_vol  = daily_vol * np.sqrt(TRADING_DAYS)

        # ── Maximum Drawdown ────────────────────────────────────────────────
        cumulative      = (1 + returns).cumprod()
        rolling_max     = cumulative.cummax()
        drawdown_series = (cumulative - rolling_max) / rolling_max
        max_drawdown    = drawdown_series.min()          # negative

        # ── Value-at-Risk (Historical Simulation) ───────────────────────────
        var_95  = float(np.percentile(returns, 5))       # 1-day 95% VaR (negative)
        var_99  = float(np.percentile(returns, 1))       # 1-day 99% VaR (negative)

        # ── Conditional VaR / Expected Shortfall ────────────────────────────
        cvar_95 = float(returns[returns <= var_95].mean())

        # ── Sharpe Ratio (daily, annualised, risk-free = 0) ─────────────────
        mean_return  = returns.mean()
        sharpe_ratio = (mean_return / daily_vol) * np.sqrt(TRADING_DAYS) if daily_vol != 0 else 0

        # ── Sortino Ratio ───────────────────────────────────────────────────
        downside_returns = returns[returns < 0]
        downside_std     = downside_returns.std() if len(downside_returns) > 1 else daily_vol
        sortino_ratio    = (mean_return / downside_std) * np.sqrt(TRADING_DAYS) if downside_std != 0 else 0

        # ── Calmar Ratio ────────────────────────────────────────────────────
        annual_return = mean_return * TRADING_DAYS
        calmar_ratio  = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0

        return {
            "annualised_vol": round(float(annualised_vol), 6),
            "max_drawdown":   round(float(max_drawdown),   6),
            "var_95":         round(float(var_95),         6),
            "var_99":         round(float(var_99),         6),
            "cvar_95":        round(float(cvar_95),        6),
            "sharpe_ratio":   round(float(sharpe_ratio),   4),
            "sortino_ratio":  round(float(sortino_ratio),  4),
            "calmar_ratio":   round(float(calmar_ratio),   4),
            "drawdown_series": drawdown_series.tolist(),   # for charting
        }
