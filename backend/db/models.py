"""
backend/db/models.py
SQLAlchemy ORM — model_runs is parent of predictions, model_performance, risk_metrics.
"""
from __future__ import annotations
from datetime import datetime
from sqlalchemy import (
    BigInteger, Boolean, Column, Date, DateTime, Enum,
    ForeignKey, Integer, JSON, String, Numeric, UniqueConstraint,
)
from sqlalchemy.orm import relationship
from .database import Base


class Asset(Base):
    __tablename__ = "assets"
    id            = Column(Integer, primary_key=True, autoincrement=True)
    symbol        = Column(String(20), nullable=False, unique=True)
    name          = Column(String(100), nullable=False)
    asset_type    = Column(Enum("forex", "commodity", "stock", "crypto"), nullable=False)
    base_currency = Column(String(10), default="USD")
    created_at    = Column(DateTime, default=datetime.utcnow)
    prices        = relationship("Price",            back_populates="asset", cascade="all, delete")
    features      = relationship("Feature",          back_populates="asset", cascade="all, delete")
    models        = relationship("MLModel",          back_populates="asset", cascade="all, delete")
    predictions   = relationship("Prediction",       back_populates="asset", cascade="all, delete")
    risk          = relationship("RiskMetric",       back_populates="asset", cascade="all, delete")
    performance   = relationship("ModelPerformance", back_populates="asset", cascade="all, delete")
    runs          = relationship("ModelRun",         back_populates="asset", cascade="all, delete")


class Price(Base):
    __tablename__ = "prices"
    __table_args__ = (UniqueConstraint("asset_id", "price_date"),)
    id          = Column(BigInteger, primary_key=True, autoincrement=True)
    asset_id    = Column(Integer, ForeignKey("assets.id", ondelete="CASCADE"), nullable=False)
    price_date  = Column(Date, nullable=False)
    open_price  = Column(Numeric(18, 6))
    high_price  = Column(Numeric(18, 6))
    low_price   = Column(Numeric(18, 6))
    close_price = Column(Numeric(18, 6), nullable=False)
    volume      = Column(BigInteger)
    created_at  = Column(DateTime, default=datetime.utcnow)
    asset = relationship("Asset", back_populates="prices")


class Feature(Base):
    __tablename__ = "features"
    __table_args__ = (UniqueConstraint("asset_id", "feature_date"),)
    id             = Column(BigInteger, primary_key=True, autoincrement=True)
    asset_id       = Column(Integer, ForeignKey("assets.id", ondelete="CASCADE"), nullable=False)
    feature_date   = Column(Date, nullable=False)
    daily_return   = Column(Numeric(12, 8))
    ma_7           = Column(Numeric(18, 6))
    ma_14          = Column(Numeric(18, 6))
    ma_20          = Column(Numeric(18, 6))
    ma_30          = Column(Numeric(18, 6))
    volatility_10  = Column(Numeric(12, 8))
    volatility_20  = Column(Numeric(12, 8))
    rsi_14         = Column(Numeric(8, 4))
    lag_1          = Column(Numeric(18, 6))
    lag_2          = Column(Numeric(18, 6))
    lag_3          = Column(Numeric(18, 6))
    lag_5          = Column(Numeric(18, 6))
    macd           = Column(Numeric(12, 8))
    macd_signal    = Column(Numeric(12, 8))
    bb_upper       = Column(Numeric(18, 6))
    bb_lower       = Column(Numeric(18, 6))
    created_at     = Column(DateTime, default=datetime.utcnow)
    asset = relationship("Asset", back_populates="features")


class MLModel(Base):
    __tablename__ = "models"
    id          = Column(Integer, primary_key=True, autoincrement=True)
    asset_id    = Column(Integer, ForeignKey("assets.id", ondelete="CASCADE"), nullable=False)
    model_type  = Column(String(50), nullable=False)
    trained_at  = Column(DateTime, default=datetime.utcnow)
    model_path  = Column(String(255))
    is_active   = Column(Boolean, default=True)
    hyperparams = Column(JSON)
    asset       = relationship("Asset",           back_populates="models")
    predictions = relationship("Prediction",      back_populates="model", cascade="all, delete")
    performance = relationship("ModelPerformance", back_populates="model", cascade="all, delete")


class ModelRun(Base):
    """
    Parent entity for all experiment outputs.
    Each row = one complete training + evaluation run for one asset.
    predictions, model_performance, and risk_metrics all carry run_id FK here.
    """
    __tablename__ = "model_runs"
    run_id      = Column(Integer, primary_key=True, autoincrement=True)
    asset_id    = Column(Integer, ForeignKey("assets.id", ondelete="CASCADE"), nullable=False)
    model_name  = Column(String(50), nullable=False)
    start_date  = Column(Date)
    end_date    = Column(Date)
    created_at  = Column(DateTime, default=datetime.utcnow)
    notes       = Column(String(255))
    asset       = relationship("Asset",           back_populates="runs")
    predictions = relationship("Prediction",      back_populates="run", cascade="all, delete")
    performance = relationship("ModelPerformance", back_populates="run", cascade="all, delete")
    risk        = relationship("RiskMetric",       back_populates="run", cascade="all, delete")


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (UniqueConstraint("asset_id", "model_id", "prediction_date"),)
    id              = Column(BigInteger, primary_key=True, autoincrement=True)
    run_id          = Column(Integer, ForeignKey("model_runs.run_id", ondelete="SET NULL"), nullable=True)
    asset_id        = Column(Integer, ForeignKey("assets.id",         ondelete="CASCADE"), nullable=False)
    model_id        = Column(Integer, ForeignKey("models.id",         ondelete="CASCADE"), nullable=False)
    prediction_date = Column(Date, nullable=False)
    predicted_price = Column(Numeric(18, 6), nullable=False)
    actual_price    = Column(Numeric(18, 6))
    created_at      = Column(DateTime, default=datetime.utcnow)
    run   = relationship("ModelRun", back_populates="predictions")
    asset = relationship("Asset",    back_populates="predictions")
    model = relationship("MLModel",  back_populates="predictions")


class ModelPerformance(Base):
    __tablename__ = "model_performance"
    id                 = Column(Integer, primary_key=True, autoincrement=True)
    run_id             = Column(Integer, ForeignKey("model_runs.run_id", ondelete="SET NULL"), nullable=True)
    asset_id           = Column(Integer, ForeignKey("assets.id",         ondelete="CASCADE"), nullable=False)
    model_id           = Column(Integer, ForeignKey("models.id",         ondelete="CASCADE"), nullable=False)
    evaluation_date    = Column(DateTime, default=datetime.utcnow)
    mae                = Column(Numeric(18, 8))
    rmse               = Column(Numeric(18, 8))
    direction_accuracy = Column(Numeric(8, 4))
    r2_score           = Column(Numeric(10, 6))
    mape               = Column(Numeric(10, 4))
    test_start_date    = Column(Date)
    test_end_date      = Column(Date)
    n_test_samples     = Column(Integer)
    run   = relationship("ModelRun", back_populates="performance")
    asset = relationship("Asset",    back_populates="performance")
    model = relationship("MLModel",  back_populates="performance")


class RiskMetric(Base):
    __tablename__ = "risk_metrics"
    id             = Column(Integer, primary_key=True, autoincrement=True)
    run_id         = Column(Integer, ForeignKey("model_runs.run_id", ondelete="SET NULL"), nullable=True)
    asset_id       = Column(Integer, ForeignKey("assets.id",         ondelete="CASCADE"), nullable=False)
    calculated_at  = Column(DateTime, default=datetime.utcnow)
    period_days    = Column(Integer, default=252)
    annualised_vol = Column(Numeric(12, 8))
    max_drawdown   = Column(Numeric(12, 8))
    var_95         = Column(Numeric(12, 8))
    var_99         = Column(Numeric(12, 8))
    cvar_95        = Column(Numeric(12, 8))
    sharpe_ratio   = Column(Numeric(10, 4))
    sortino_ratio  = Column(Numeric(10, 4))
    calmar_ratio   = Column(Numeric(10, 4))
    run   = relationship("ModelRun", back_populates="risk")
    asset = relationship("Asset",    back_populates="risk")
