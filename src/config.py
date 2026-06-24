"""
Configuration module for Enterprise Credit Risk Scoring Platform.
Centralizes all paths, parameters, and settings.
"""

from pathlib import Path

# ============================================================
# PROJECT PATHS
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

# Create directories if they don't exist
for dir_path in [PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, METRICS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ============================================================
# DATA FILES
# ============================================================
APPLICATION_TRAIN = RAW_DATA_DIR / "application_train.csv"
APPLICATION_TEST = RAW_DATA_DIR / "application_test.csv"
BUREAU = RAW_DATA_DIR / "bureau.csv"
BUREAU_BALANCE = RAW_DATA_DIR / "bureau_balance.csv"
PREVIOUS_APPLICATION = RAW_DATA_DIR / "previous_application.csv"
POS_CASH_BALANCE = RAW_DATA_DIR / "POS_CASH_balance.csv"
INSTALLMENTS_PAYMENTS = RAW_DATA_DIR / "installments_payments.csv"
CREDIT_CARD_BALANCE = RAW_DATA_DIR / "credit_card_balance.csv"
COLUMNS_DESCRIPTION = RAW_DATA_DIR / "HomeCredit_columns_description.csv"

# Processed files
TRAIN_FEATURES = PROCESSED_DATA_DIR / "train_features.parquet"
TEST_FEATURES = PROCESSED_DATA_DIR / "test_features.parquet"

# ============================================================
# MODEL PARAMETERS
# ============================================================
RANDOM_STATE = 42
N_FOLDS = 5
TEST_SIZE = 0.2

# Target variable
TARGET_COL = "TARGET"
ID_COL = "SK_ID_CURR"

# ============================================================
# FEATURE ENGINEERING
# ============================================================
# Outlier handling
IQR_MULTIPLIER = 1.5
WINSORIZE_LIMITS = (0.01, 0.99)

# Encoding thresholds
LOW_CARDINALITY_THRESHOLD = 10  # One-hot encode if unique values <= this
HIGH_CARDINALITY_THRESHOLD = 10  # Target encode if unique values > this

# ============================================================
# MODEL TRAINING
# ============================================================
OPTUNA_N_TRIALS = 50
EARLY_STOPPING_ROUNDS = 100

# Class imbalance strategies
IMBALANCE_STRATEGIES = ["none", "class_weight", "smote"]

# Models to train
MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
]

# ============================================================
# MLFLOW
# ============================================================
MLFLOW_TRACKING_URI = "mlruns"
MLFLOW_EXPERIMENT_NAME = "credit_risk_scoring"

# ============================================================
# DASHBOARD
# ============================================================
DASHBOARD_TITLE = "Enterprise Credit Risk Scoring Platform"
RISK_THRESHOLDS = {
    "low": 0.3,
    "medium": 0.6,
    "high": 1.0,
}

# ============================================================
# LOGGING
# ============================================================
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
