"""
predict.py
----------
Loads the trained model + preprocessing artifacts and exposes simple
functions to run predictions for a single customer or a batch (CSV) of
customers. Used by app.py.
"""

import os
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from config import (
    ENCODER_PATH,
    FEATURE_NAMES_PATH,
    MODEL_PATH,
    RISK_THRESHOLDS,
    SCALER_PATH,
    SHAP_EXPLAINER_PATH,
)
from preprocessing import load_preprocessing_artifacts, preprocess_single_record
from utils.logger import get_logger

logger = get_logger(__name__)

_model_cache = {}


def artifacts_available() -> bool:
    """Check whether a trained model + preprocessing artifacts exist on disk."""
    return all(
        os.path.exists(p) for p in (MODEL_PATH, SCALER_PATH, ENCODER_PATH, FEATURE_NAMES_PATH)
    )


def load_artifacts(force_reload: bool = False):
    """Load (and cache) the model bundle + preprocessing artifacts."""
    if not _model_cache or force_reload:
        bundle = joblib.load(MODEL_PATH)
        scaler, encoders, feature_names = load_preprocessing_artifacts()
        shap_explainer = None
        if os.path.exists(SHAP_EXPLAINER_PATH):
            try:
                shap_explainer = joblib.load(SHAP_EXPLAINER_PATH)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not load SHAP explainer: %s", exc)

        _model_cache.update(
            {
                "model_name": bundle["name"],
                "model": bundle["model"],
                "scaler": scaler,
                "encoders": encoders,
                "feature_names": feature_names,
                "shap_explainer": shap_explainer,
            }
        )
    return _model_cache


def risk_level(probability: float) -> str:
    """Map a churn probability to a human-readable risk tier."""
    if probability < RISK_THRESHOLDS["low"]:
        return "Low"
    if probability < RISK_THRESHOLDS["medium"]:
        return "Medium"
    return "High"


def recommendation_for(risk: str) -> str:
    """Simple, business-friendly retention recommendation per risk tier."""
    return {
        "Low": "Customer appears stable. Continue standard engagement and loyalty communications.",
        "Medium": "Proactively reach out with a loyalty offer or contract upgrade incentive.",
        "High": "Immediate retention action recommended: personalized discount, dedicated support "
        "call, or contract renegotiation.",
    }.get(risk, "Monitor customer engagement.")


def predict_single(record: dict) -> dict:
    """
    Predict churn for a single customer record.

    Args:
        record: dict of raw form values (see templates/predict.html for keys).

    Returns:
        Dict with prediction, probability, confidence, risk level and a
        recommendation, plus the top contributing features when available.
    """
    artifacts = load_artifacts()
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    encoders = artifacts["encoders"]
    feature_names = artifacts["feature_names"]

    X = preprocess_single_record(record, scaler, encoders, feature_names)

    proba = float(model.predict_proba(X)[0, 1])
    pred = int(proba >= 0.5)
    confidence = float(max(proba, 1 - proba))
    risk = risk_level(proba)

    top_features = None
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])

    if importances is not None:
        order = np.argsort(importances)[::-1][:5]
        top_features = [
            {"feature": feature_names[i], "importance": round(float(importances[i]), 4)}
            for i in order
        ]

    return {
        "prediction": "Churn" if pred == 1 else "No Churn",
        "prediction_binary": pred,
        "probability": round(proba, 4),
        "confidence": round(confidence, 4),
        "risk_level": risk,
        "recommendation": recommendation_for(risk),
        "model_used": artifacts["model_name"],
        "top_features": top_features,
    }


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run predictions for every row of an uploaded customer CSV.

    Args:
        df: Raw dataframe uploaded by the user (same schema as the training
            dataset, target column optional).

    Returns:
        The original dataframe with Prediction / Probability / RiskLevel
        columns appended.
    """
    artifacts = load_artifacts()
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    encoders = artifacts["encoders"]
    feature_names = artifacts["feature_names"]

    results = []
    for _, row in df.iterrows():
        record = row.to_dict()
        try:
            X = preprocess_single_record(record, scaler, encoders, feature_names)
            proba = float(model.predict_proba(X)[0, 1])
            pred = "Churn" if proba >= 0.5 else "No Churn"
            results.append({"Prediction": pred, "Probability": round(proba, 4), "RiskLevel": risk_level(proba)})
        except Exception as exc:  # noqa: BLE001
            logger.warning("Row prediction failed: %s", exc)
            results.append({"Prediction": "Error", "Probability": None, "RiskLevel": None})

    results_df = pd.DataFrame(results)
    return pd.concat([df.reset_index(drop=True), results_df], axis=1)
