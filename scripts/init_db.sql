-- ============================================================
-- AI Financial Forecasting System — Database Schema
-- CTEC3451 Development Project
-- ============================================================

CREATE DATABASE IF NOT EXISTS finforecast;
USE finforecast;

-- --------------------------------------------------------
-- Table: assets
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS assets (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    symbol      VARCHAR(20)  NOT NULL UNIQUE,
    name        VARCHAR(100) NOT NULL,
    asset_type  ENUM('forex','commodity','stock','crypto') NOT NULL,
    base_currency VARCHAR(10) DEFAULT 'USD',
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_symbol (symbol),
    INDEX idx_asset_type (asset_type)
) ENGINE=InnoDB;

-- --------------------------------------------------------
-- Table: prices
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS prices (
    id          BIGINT AUTO_INCREMENT PRIMARY KEY,
    asset_id    INT          NOT NULL,
    price_date  DATE         NOT NULL,
    open_price  DECIMAL(18,6),
    high_price  DECIMAL(18,6),
    low_price   DECIMAL(18,6),
    close_price DECIMAL(18,6) NOT NULL,
    volume      BIGINT,
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_asset_date (asset_id, price_date),
    FOREIGN KEY (asset_id) REFERENCES assets(id) ON DELETE CASCADE,
    INDEX idx_price_date (price_date),
    INDEX idx_asset_date (asset_id, price_date)
) ENGINE=InnoDB;

-- --------------------------------------------------------
-- Table: features
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS features (
    id              BIGINT AUTO_INCREMENT PRIMARY KEY,
    asset_id        INT          NOT NULL,
    feature_date    DATE         NOT NULL,
    daily_return    DECIMAL(12,8),
    ma_7            DECIMAL(18,6),
    ma_14           DECIMAL(18,6),
    ma_20           DECIMAL(18,6),
    ma_30           DECIMAL(18,6),
    volatility_10   DECIMAL(12,8),
    volatility_20   DECIMAL(12,8),
    rsi_14          DECIMAL(8,4),
    lag_1           DECIMAL(18,6),
    lag_2           DECIMAL(18,6),
    lag_3           DECIMAL(18,6),
    lag_5           DECIMAL(18,6),
    macd            DECIMAL(12,8),
    macd_signal     DECIMAL(12,8),
    bb_upper        DECIMAL(18,6),
    bb_lower        DECIMAL(18,6),
    created_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_feature_asset_date (asset_id, feature_date),
    FOREIGN KEY (asset_id) REFERENCES assets(id) ON DELETE CASCADE,
    INDEX idx_feature_date (feature_date)
) ENGINE=InnoDB;

-- --------------------------------------------------------
-- Table: models
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS models (
    id           INT AUTO_INCREMENT PRIMARY KEY,
    asset_id     INT          NOT NULL,
    model_type   VARCHAR(50)  NOT NULL,   -- 'linear_regression', 'random_forest', 'gradient_boosting'
    trained_at   DATETIME     DEFAULT CURRENT_TIMESTAMP,
    model_path   VARCHAR(255),
    is_active    TINYINT(1)   DEFAULT 1,
    hyperparams  JSON,
    FOREIGN KEY (asset_id) REFERENCES assets(id) ON DELETE CASCADE,
    INDEX idx_model_asset (asset_id, model_type)
) ENGINE=InnoDB;

-- --------------------------------------------------------
-- Table: predictions
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS predictions (
    id               BIGINT AUTO_INCREMENT PRIMARY KEY,
    asset_id         INT          NOT NULL,
    model_id         INT          NOT NULL,
    prediction_date  DATE         NOT NULL,
    predicted_price  DECIMAL(18,6) NOT NULL,
    actual_price     DECIMAL(18,6),
    created_at       DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_pred_asset_model_date (asset_id, model_id, prediction_date),
    FOREIGN KEY (asset_id) REFERENCES assets(id) ON DELETE CASCADE,
    FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE,
    INDEX idx_pred_date (prediction_date)
) ENGINE=InnoDB;

-- --------------------------------------------------------
-- Table: model_performance
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS model_performance (
    id               INT AUTO_INCREMENT PRIMARY KEY,
    asset_id         INT          NOT NULL,
    model_id         INT          NOT NULL,
    evaluation_date  DATETIME     DEFAULT CURRENT_TIMESTAMP,
    mae              DECIMAL(18,8),
    rmse             DECIMAL(18,8),
    direction_accuracy DECIMAL(8,4),
    r2_score         DECIMAL(10,6),
    mape             DECIMAL(10,4),
    sharpe_ratio     DECIMAL(10,4),
    test_start_date  DATE,
    test_end_date    DATE,
    n_test_samples   INT,
    FOREIGN KEY (asset_id) REFERENCES assets(id) ON DELETE CASCADE,
    FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE,
    INDEX idx_perf_model (model_id)
) ENGINE=InnoDB;

-- --------------------------------------------------------
-- Table: risk_metrics
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS risk_metrics (
    id               INT AUTO_INCREMENT PRIMARY KEY,
    asset_id         INT          NOT NULL,
    calculated_at    DATETIME     DEFAULT CURRENT_TIMESTAMP,
    period_days      INT          DEFAULT 252,
    annualised_vol   DECIMAL(12,8),
    max_drawdown     DECIMAL(12,8),
    var_95           DECIMAL(12,8),
    var_99           DECIMAL(12,8),
    cvar_95          DECIMAL(12,8),
    sharpe_ratio     DECIMAL(10,4),
    sortino_ratio    DECIMAL(10,4),
    calmar_ratio     DECIMAL(10,4),
    FOREIGN KEY (asset_id) REFERENCES assets(id) ON DELETE CASCADE,
    INDEX idx_risk_asset (asset_id)
) ENGINE=InnoDB;

-- --------------------------------------------------------
-- Seed: assets
-- --------------------------------------------------------
INSERT IGNORE INTO assets (symbol, name, asset_type, base_currency) VALUES
  ('EURUSD=X',  'Euro / US Dollar',          'forex',     'USD'),
  ('GBPUSD=X',  'British Pound / US Dollar', 'forex',     'USD'),
  ('JPY=X',     'US Dollar / Japanese Yen',  'forex',     'JPY'),
  ('GC=F',      'Gold Futures',              'commodity', 'USD'),
  ('SI=F',      'Silver Futures',            'commodity', 'USD'),
  ('AAPL',      'Apple Inc.',                'stock',     'USD'),
  ('TSLA',      'Tesla Inc.',                'stock',     'USD'),
  ('BTC-USD',   'Bitcoin / US Dollar',       'crypto',    'USD');

-- Add model_runs table
CREATE TABLE IF NOT EXISTS model_runs (
    run_id     INT AUTO_INCREMENT PRIMARY KEY,
    asset_id   INT NOT NULL,
    model_name VARCHAR(50) NOT NULL,
    start_date DATE,
    end_date   DATE,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    notes      VARCHAR(255),
    FOREIGN KEY (asset_id) REFERENCES assets(id) ON DELETE CASCADE
) ENGINE=InnoDB;

-- Add MSFT
INSERT IGNORE INTO assets (symbol, name, asset_type, base_currency) VALUES
  ('MSFT', 'Microsoft Corporation', 'stock', 'USD');

-- New assets (run these in MySQL Workbench if already set up)
INSERT IGNORE INTO assets (symbol, name, asset_type, base_currency) VALUES
  ('NVDA',     'NVIDIA Corporation',            'stock',     'USD'),
  ('AMZN',     'Amazon.com Inc.',               'stock',     'USD'),
  ('ETH-USD',  'Ethereum / US Dollar',          'crypto',    'USD'),
  ('SOL-USD',  'Solana / US Dollar',            'crypto',    'USD'),
  ('AUDUSD=X', 'Australian Dollar / US Dollar', 'forex',     'USD'),
  ('CADUSD=X', 'Canadian Dollar / US Dollar',   'forex',     'USD');
