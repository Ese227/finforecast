# FinForecast — AI-Powered Multi-Asset Financial Forecasting

> CTEC3451 Development Project — First-Class Implementation

## Quick Start

### 1. Prerequisites
- Python 3.10+
- MySQL 8.0+

### 2. Database Setup
```bash
mysql -u root -p < scripts/init_db.sql
```

### 3. Configure Environment
```bash
cp .env.example .env
# Edit .env with your MySQL credentials
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the Application
```bash
python run.py
```
Open http://localhost:8000 in your browser.

### 6. First-Time Data Loading
Using the dashboard:
1. Select any asset from the sidebar
2. Click **↓ Ingest Data** — fetches 2 years of OHLCV data
3. Click **⚙ Features** — computes all technical indicators
4. Click **▶ Train Models** — trains LR, RF, GB with time-series CV

Or use the API directly:
```bash
# Ingest all assets at once
curl -X POST http://localhost:8000/api/ingest \
  -H "Content-Type: application/json" \
  -d '{"lookback_days": 730}'
```

## Running Tests
```bash
pytest tests/test_suite.py -v
```

## Project Structure
```
finforecast/
├── backend/
│   ├── api/main.py              FastAPI routes
│   ├── db/database.py           SQLAlchemy engine & session
│   ├── db/models.py             ORM models
│   └── ml/
│       ├── data_ingestion.py    yfinance → MySQL
│       ├── feature_engineering.py  Technical indicators
│       ├── models.py            LR / RF / GB + time-series CV
│       └── risk_analysis.py     VaR, CVaR, drawdown, Sharpe…
├── frontend/
│   └── templates/index.html    Single-page dashboard
├── tests/test_suite.py         Unit + integration + manual tests
├── scripts/init_db.sql         Database schema
├── requirements.txt
└── run.py
```

## Assets Supported
| Symbol     | Name                    | Type      |
|------------|-------------------------|-----------|
| EURUSD=X   | Euro / US Dollar        | Forex     |
| GBPUSD=X   | British Pound / USD     | Forex     |
| JPY=X      | USD / Japanese Yen      | Forex     |
| GC=F       | Gold Futures            | Commodity |
| SI=F       | Silver Futures          | Commodity |
| AAPL       | Apple Inc.              | Stock     |
| TSLA       | Tesla Inc.              | Stock     |
| BTC-USD    | Bitcoin / USD           | Crypto    |

## API Endpoints
| Method | Endpoint                    | Description                        |
|--------|-----------------------------|------------------------------------|
| GET    | /api/health                 | System health check                |
| GET    | /api/assets                 | List all supported assets          |
| POST   | /api/ingest                 | Fetch & store price data           |
| GET    | /api/prices/{symbol}        | Retrieve stored prices             |
| POST   | /api/features/{symbol}      | Compute technical indicators       |
| POST   | /api/train/{symbol}         | Train all 3 ML models              |
| GET    | /api/predictions/{symbol}   | Get next-day forecasts             |
| GET    | /api/performance/{symbol}   | Model evaluation metrics           |
| GET    | /api/risk/{symbol}          | Risk analysis (VaR, drawdown…)     |
| GET    | /api/export/{symbol}        | Download CSV export                |
