"""
config.py
---------
Central configuration for the AI Customer Churn Prediction System.
All paths, constants and hyperparameter search spaces live here so that
train.py, predict.py and app.py stay in sync.
"""

import os

# --------------------------------------------------------------------------- #
# Base paths
# --------------------------------------------------------------------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
STATIC_DIR = os.path.join(BASE_DIR, "static")
STATIC_IMAGES_DIR = os.path.join(STATIC_DIR, "images")
REPORTS_DIR = os.path.join(BASE_DIR, "logs", "reports")

for _d in (DATASET_DIR, MODELS_DIR, LOGS_DIR, STATIC_IMAGES_DIR, REPORTS_DIR):
    os.makedirs(_d, exist_ok=True)

RAW_DATA_PATH = os.path.join(DATASET_DIR, "telco_churn.csv")
PREDICTION_HISTORY_PATH = os.path.join(LOGS_DIR, "prediction_history.csv")

# --------------------------------------------------------------------------- #
# Artifact paths (produced by train.py, consumed by app.py / predict.py)
# --------------------------------------------------------------------------- #
MODEL_PATH = os.path.join(MODELS_DIR, "saved_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(MODELS_DIR, "encoder.pkl")
FEATURE_NAMES_PATH = os.path.join(MODELS_DIR, "feature_names.pkl")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")
SHAP_EXPLAINER_PATH = os.path.join(MODELS_DIR, "shap_explainer.pkl")
LEADERBOARD_PATH = os.path.join(MODELS_DIR, "leaderboard.json")

# --------------------------------------------------------------------------- #
# Dataset schema
# --------------------------------------------------------------------------- #
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERIC_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

ALL_FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS

RANDOM_STATE = 42
TEST_SIZE = 0.2

# --------------------------------------------------------------------------- #
# Flask
# --------------------------------------------------------------------------- #
SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")
DEBUG = os.environ.get("FLASK_DEBUG", "1") == "1"
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", 5000))

RISK_THRESHOLDS = {
    "low": 0.33,
    "medium": 0.66,
}
