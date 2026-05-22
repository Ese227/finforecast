"""
backend/api/main.py
FastAPI application — all REST endpoints.
"""
from __future__ import annotations

import csv
import io
import logging
from typing import List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sqlalchemy.orm import Session
from starlette.requests import Request

from ..db.database import get_db, init_db, check_connection
from ..db.models import Asset, MLModel, ModelPerformance, ModelRun, Prediction, Price, RiskMetric
from ..ml.data_ingestion import DataIngestionService, ASSET_REGISTRY
from ..ml.feature_engineering import FeatureEngineer
from ..ml.models import FinancialForecaster
from ..ml.risk_analysis import RiskAnalyser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── app setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI Financial Forecasting & Risk Analysis",
    description="CTEC3451 Development Project — ML-powered market forecasting",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="frontend/static"), name="static")
templates = Jinja2Templates(directory="frontend/templates")


@app.on_event("startup")
async def startup():
    init_db()
    logger.info("Database tables verified/created.")


# ── Pydantic schemas ─────────────────────────────────────────────────────────

class TrainRequest(BaseModel):
    symbol: str

class IngestRequest(BaseModel):
    symbol: Optional[str] = None
    lookback_days: int = 730


# ── health ───────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    db_ok = check_connection()
    return {"status": "ok", "database": "connected" if db_ok else "disconnected"}


# ── frontend ─────────────────────────────────────────────────────────────────

@app.get("/")
def dashboard(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ── assets ───────────────────────────────────────────────────────────────────

@app.get("/api/assets")
def list_assets(db: Session = Depends(get_db)):
    assets = db.query(Asset).order_by(Asset.asset_type, Asset.symbol).all()
    return [
        {
            "id": a.id, "symbol": a.symbol, "name": a.name,
            "asset_type": a.asset_type, "base_currency": a.base_currency,
        }
        for a in assets
    ]


# ── data ingestion ───────────────────────────────────────────────────────────

@app.post("/api/ingest")
def ingest_data(req: IngestRequest, db: Session = Depends(get_db)):
    svc = DataIngestionService(db)
    if req.symbol:
        rows = svc.ingest_asset(req.symbol, lookback_days=req.lookback_days)
        return {"symbol": req.symbol, "rows_written": rows}
    else:
        results = svc.ingest_all(lookback_days=req.lookback_days)
        return {"results": results}


# ── prices ───────────────────────────────────────────────────────────────────

@app.get("/api/prices/{symbol}")
def get_prices(
    symbol: str,
    limit: int = Query(365, ge=10, le=1000),
    db: Session = Depends(get_db),
):
    asset = db.query(Asset).filter_by(symbol=symbol).first()
    if not asset:
        raise HTTPException(404, f"Asset '{symbol}' not found.")
    rows = (
        db.query(Price)
        .filter_by(asset_id=asset.id)
        .order_by(Price.price_date.desc())
        .limit(limit)
        .all()
    )
    rows.reverse()
    return {
        "symbol": symbol,
        "name":   asset.name,
        "prices": [
            {
                "date":  str(r.price_date),
                "open":  float(r.open_price  or 0),
                "high":  float(r.high_price  or 0),
                "low":   float(r.low_price   or 0),
                "close": float(r.close_price),
                "volume": r.volume,
            }
            for r in rows
        ],
    }


# ── feature engineering ──────────────────────────────────────────────────────

@app.post("/api/features/{symbol}")
def compute_features(symbol: str, db: Session = Depends(get_db)):
    try:
        eng = FeatureEngineer(db)
        feat = eng.compute_and_store(symbol)
        return {
            "symbol":  symbol,
            "rows":    len(feat),
            "columns": list(feat.columns),
        }
    except Exception as e:
        import traceback, sys
        tb = traceback.format_exc()
        print(f"\n\n===FEATURES ERROR===\n{tb}\n===END===\n", flush=True, file=sys.stderr)
        raise HTTPException(500, f"Feature computation error: {str(e)}")


# ── model training ───────────────────────────────────────────────────────────

@app.post("/api/train/{symbol}")
def train_models(symbol: str, db: Session = Depends(get_db)):
    # 1. Ensure features exist
    eng  = FeatureEngineer(db)
    feat = eng.get_feature_dataframe(symbol)
    if feat.empty:
        raise HTTPException(400, f"No features for '{symbol}'. Run /api/features/{symbol} first.")

    asset = db.query(Asset).filter_by(symbol=symbol).first()
    if not asset:
        raise HTTPException(404, f"Asset '{symbol}' not found.")

    # 2. Train
    forecaster = FinancialForecaster(symbol)
    all_metrics = forecaster.train_all(feat)

    # 3. Persist model records, run record, and performance
    import datetime
    response = {}
    for model_type, metrics in all_metrics.items():
        # Upsert model record
        ml_model = (
            db.query(MLModel)
            .filter_by(asset_id=asset.id, model_type=model_type)
            .first()
        )
        if ml_model:
            ml_model.model_path  = metrics["model_path"]
            ml_model.hyperparams = metrics["hyperparams"]
        else:
            ml_model = MLModel(
                asset_id    = asset.id,
                model_type  = model_type,
                model_path  = metrics["model_path"],
                hyperparams = metrics["hyperparams"],
            )
            db.add(ml_model)
        db.flush()

        # Create a ModelRun record for this training run
        run = ModelRun(
            asset_id   = asset.id,
            model_name = model_type,
            start_date = feat.index.min().date() if not feat.empty else None,
            end_date   = feat.index.max().date() if not feat.empty else None,
            notes      = "Walk-forward training run",
        )
        db.add(run)
        db.flush()

        # Save performance linked to both model and run
        perf = ModelPerformance(
            run_id             = run.run_id,
            asset_id           = asset.id,
            model_id           = ml_model.id,
            mae                = metrics.get("mae"),
            rmse               = metrics.get("rmse"),
            r2_score           = metrics.get("r2_score"),
            direction_accuracy = metrics.get("direction_accuracy"),
            mape               = metrics.get("mape"),
            n_test_samples     = None,
        )
        db.add(perf)

        response[model_type] = {
            "mae":                round(metrics["mae"], 4),
            "rmse":               round(metrics["rmse"], 4),
            "r2_score":           round(metrics.get("r2_score", 0), 4),
            "direction_accuracy": round(metrics["direction_accuracy"] * 100, 2),
            "mape":               round(metrics.get("mape") or 0, 2),
            "run_id":             run.run_id,
        }

    db.commit()
    return {"symbol": symbol, "models": response}


# ── predictions ──────────────────────────────────────────────────────────────

@app.get("/api/predictions/{symbol}")
def get_predictions(symbol: str, db: Session = Depends(get_db)):
    asset = db.query(Asset).filter_by(symbol=symbol).first()
    if not asset:
        raise HTTPException(404, f"Asset '{symbol}' not found.")

    # Generate fresh next-day predictions
    eng  = FeatureEngineer(db)
    feat = eng.get_feature_dataframe(symbol)
    if feat.empty:
        raise HTTPException(400, "Features not available. Train the model first.")

    forecaster = FinancialForecaster(symbol)
    preds = forecaster.predict_next_day(feat)

    # Also return last-30-day historical predictions for charting
    history: List[dict] = []
    X, y = forecaster.prepare_data(feat)
    last30 = X.tail(30)

    for model_type in ["linear_regression", "random_forest", "gradient_boosting"]:
        try:
            vals = forecaster.predict(model_type, last30)
            for i, (dt, pred) in enumerate(zip(last30.index, vals)):
                history.append({
                    "date":       str(dt.date()),
                    "model":      model_type,
                    "predicted":  round(float(pred), 4),
                    "actual":     round(float(y.loc[dt]), 4) if dt in y.index else None,
                })
        except Exception:
            pass

    return {
        "symbol":          symbol,
        "next_day":        {k: round(v, 4) for k, v in preds.items()},
        "current_price":   round(float(feat["close"].iloc[-1]), 4),
        "last_30_days":    history,
    }


# ── performance metrics ──────────────────────────────────────────────────────

@app.get("/api/performance/{symbol}")
def get_performance(symbol: str, db: Session = Depends(get_db)):
    asset = db.query(Asset).filter_by(symbol=symbol).first()
    if not asset:
        raise HTTPException(404, f"Asset '{symbol}' not found.")

    results = []
    for model in db.query(MLModel).filter_by(asset_id=asset.id).all():
        perf = (
            db.query(ModelPerformance)
            .filter_by(model_id=model.id)
            .order_by(ModelPerformance.evaluation_date.desc())
            .first()
        )
        if perf:
            results.append({
                "model_type":         model.model_type,
                "mae":                float(perf.mae or 0),
                "rmse":               float(perf.rmse or 0),
                "r2_score":           float(perf.r2_score or 0),
                "direction_accuracy": float(perf.direction_accuracy or 0),
                "mape":               float(perf.mape or 0),
                "evaluated_at":       str(perf.evaluation_date),
            })
    return {"symbol": symbol, "performance": results}


# ── risk analysis ─────────────────────────────────────────────────────────────

@app.get("/api/risk/{symbol}")
def get_risk(symbol: str, db: Session = Depends(get_db)):
    svc = DataIngestionService(db)
    df  = svc.get_price_dataframe(symbol)
    if df.empty:
        raise HTTPException(400, "No price data available.")

    analyser = RiskAnalyser(db)
    metrics  = analyser.compute_and_store(symbol, df["close"])

    # Remove internal list (too large for JSON)
    drawdown_series = metrics.pop("drawdown_series", [])

    return {
        "symbol":          symbol,
        "metrics":         metrics,
        "drawdown_series": drawdown_series[-180:],   # last 6 months
    }


# ── export ───────────────────────────────────────────────────────────────────

@app.get("/api/export/{symbol}")
def export_csv(symbol: str, data_type: str = "prices", db: Session = Depends(get_db)):
    asset = db.query(Asset).filter_by(symbol=symbol).first()
    if not asset:
        raise HTTPException(404, f"Asset '{symbol}' not found.")

    output = io.StringIO()

    if data_type == "prices":
        rows = db.query(Price).filter_by(asset_id=asset.id).order_by(Price.price_date).all()
        writer = csv.writer(output)
        writer.writerow(["date", "open", "high", "low", "close", "volume"])
        for r in rows:
            writer.writerow([r.price_date, r.open_price, r.high_price, r.low_price, r.close_price, r.volume])

    elif data_type == "predictions":
        rows = db.query(Prediction).filter_by(asset_id=asset.id).order_by(Prediction.prediction_date).all()
        writer = csv.writer(output)
        writer.writerow(["date", "model_id", "predicted_price", "actual_price"])
        for r in rows:
            writer.writerow([r.prediction_date, r.model_id, r.predicted_price, r.actual_price])

    elif data_type == "performance":
        rows = db.query(ModelPerformance).filter_by(asset_id=asset.id).all()
        writer = csv.writer(output)
        writer.writerow(["model_type", "mae", "rmse", "r2_score", "direction_accuracy", "mape"])
        for r in rows:
            model = db.query(MLModel).get(r.model_id)
            writer.writerow([
                model.model_type if model else r.model_id,
                r.mae, r.rmse, r.r2_score, r.direction_accuracy, r.mape
            ])

    elif data_type == "risk":
        rows = db.query(RiskMetric).filter_by(asset_id=asset.id).order_by(RiskMetric.calculated_at.desc()).limit(1).all()
        writer = csv.writer(output)
        writer.writerow(["annualised_vol", "max_drawdown", "var_95", "var_99", "cvar_95",
                          "sharpe_ratio", "sortino_ratio", "calmar_ratio"])
        for r in rows:
            writer.writerow([r.annualised_vol, r.max_drawdown, r.var_95, r.var_99, r.cvar_95,
                              r.sharpe_ratio, r.sortino_ratio, r.calmar_ratio])
    else:
        raise HTTPException(400, "data_type must be prices | predictions | performance | risk")

    output.seek(0)
    filename = f"{symbol.replace('/', '_')}_{data_type}.csv"
    return StreamingResponse(
        iter([output.read()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ── volatility experiment ─────────────────────────────────────────────────────

@app.get("/api/volatility-experiment/{symbol}")
def run_volatility_experiment(symbol: str, db: Session = Depends(get_db)):
    """
    Core research contribution:
    Evaluates ML model reliability under Low / Medium / High volatility regimes.
    Uses walk-forward rolling evaluation — no data leakage.
    """
    from ..ml.volatility_analysis import run_volatility_experiment

    asset = db.query(Asset).filter_by(symbol=symbol).first()
    if not asset:
        raise HTTPException(404, f"Asset '{symbol}' not found.")

    eng  = FeatureEngineer(db)
    feat = eng.get_feature_dataframe(symbol)
    if feat.empty or len(feat) < 200:
        raise HTTPException(400, "Insufficient data for volatility experiment (need ≥200 rows). Ingest more data first.")

    try:
        results = run_volatility_experiment(feat)
        return {"symbol": symbol, **results}
    except Exception as e:
        logger.error("Volatility experiment failed for %s: %s", symbol, e)
        raise HTTPException(500, f"Experiment error: {str(e)}")
