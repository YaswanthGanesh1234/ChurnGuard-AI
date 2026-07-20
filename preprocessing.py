"""
preprocessing.py
-----------------
All data-cleaning, feature-engineering, encoding and scaling logic for the
Churn Prediction System. Designed so that the exact same transformations
can be applied at training time and at inference time (via predict.py).
"""

from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import (
    ALL_FEATURE_COLUMNS,
    CATEGORICAL_COLUMNS,
    ENCODER_PATH,
    FEATURE_NAMES_PATH,
    ID_COLUMN,
    NUMERIC_COLUMNS,
    SCALER_PATH,
    TARGET_COLUMN,
)
from utils.logger import get_logger

logger = get_logger(__name__)


def load_raw_data(path: str) -> pd.DataFrame:
    """Load the raw CSV dataset from disk."""
    logger.info("Loading raw dataset from %s", path)
    df = pd.read_csv(path)
    logger.info("Loaded dataset with shape %s", df.shape)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values, fix dtypes, and remove duplicate rows.

    - TotalCharges is sometimes stored as a blank string for customers with
      zero tenure; we coerce it to numeric and impute with MonthlyCharges.
    - Duplicate customerIDs are dropped, keeping the first occurrence.
    """
    df = df.copy()

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        missing_mask = df["TotalCharges"].isna()
        if missing_mask.any():
            logger.info("Imputing %d missing TotalCharges values.", missing_mask.sum())
            df.loc[missing_mask, "TotalCharges"] = df.loc[missing_mask, "MonthlyCharges"]

    before = len(df)
    if ID_COLUMN in df.columns:
        df = df.drop_duplicates(subset=[ID_COLUMN])
    else:
        df = df.drop_duplicates()
    after = len(df)
    if before != after:
        logger.info("Removed %d duplicate rows.", before - after)

    # Drop rows that are still missing critical target/feature information.
    critical_cols = [c for c in ALL_FEATURE_COLUMNS + [TARGET_COLUMN] if c in df.columns]
    df = df.dropna(subset=critical_cols)

    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a small number of engineered features that tend to help churn
    models: tenure buckets and an average monthly spend ratio.
    """
    df = df.copy()

    df["tenure"] = df["tenure"].astype(float)
    df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"].replace(0, 1)
    df["TenureYears"] = df["tenure"] / 12.0

    return df


def encode_features(
    df: pd.DataFrame, encoders: dict = None, fit: bool = True
) -> Tuple[pd.DataFrame, dict]:
    """
    Label-encode all categorical columns.

    Args:
        df: Dataframe containing the raw categorical columns.
        encoders: Existing dict of {column: LabelEncoder} to reuse at
            inference time. Ignored if fit=True.
        fit: If True, fit new encoders and return them. If False, use the
            provided encoders to transform (handles unseen labels safely).

    Returns:
        (encoded_df, encoders_dict)
    """
    df = df.copy()
    encoders = encoders or {}

    for col in CATEGORICAL_COLUMNS:
        if col not in df.columns:
            continue
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            df[col] = df[col].astype(str).map(
                lambda v, le=le: v if v in le.classes_ else le.classes_[0]
            )
            df[col] = le.transform(df[col])

    return df, encoders


def full_preprocessing_pipeline(
    raw_path: str,
) -> Tuple[pd.DataFrame, pd.Series, StandardScaler, dict, list]:
    """
    Run the complete preprocessing pipeline used at TRAINING time.

    Returns:
        X_scaled: DataFrame of model-ready features (scaled + encoded).
        y: Target series (1 = churn, 0 = no churn).
        scaler: Fitted StandardScaler.
        encoders: Dict of fitted LabelEncoders per categorical column.
        feature_names: Ordered list of final feature column names.
    """
    df = load_raw_data(raw_path)
    df = clean_data(df)
    df = engineer_features(df)

    y = (df[TARGET_COLUMN].astype(str).str.strip().str.lower() == "yes").astype(int)

    feature_cols = ALL_FEATURE_COLUMNS + ["AvgMonthlySpend", "TenureYears"]
    X = df[feature_cols].copy()

    X_encoded, encoders = encode_features(X, fit=True)

    scaler = StandardScaler()
    X_scaled_array = scaler.fit_transform(X_encoded)
    X_scaled = pd.DataFrame(X_scaled_array, columns=X_encoded.columns, index=X_encoded.index)

    feature_names = list(X_scaled.columns)

    logger.info("Preprocessing complete. Final feature matrix shape: %s", X_scaled.shape)
    return X_scaled, y, scaler, encoders, feature_names


def save_preprocessing_artifacts(scaler, encoders, feature_names) -> None:
    """Persist scaler, encoders and feature name ordering to disk."""
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(encoders, ENCODER_PATH)
    joblib.dump(feature_names, FEATURE_NAMES_PATH)
    logger.info("Saved scaler -> %s", SCALER_PATH)
    logger.info("Saved encoders -> %s", ENCODER_PATH)
    logger.info("Saved feature names -> %s", FEATURE_NAMES_PATH)


def load_preprocessing_artifacts():
    """Load scaler, encoders and feature name ordering from disk."""
    scaler = joblib.load(SCALER_PATH)
    encoders = joblib.load(ENCODER_PATH)
    feature_names = joblib.load(FEATURE_NAMES_PATH)
    return scaler, encoders, feature_names


def preprocess_single_record(record: dict, scaler, encoders, feature_names) -> pd.DataFrame:
    """
    Apply the fitted preprocessing pipeline to a single new customer record
    (as used by the live prediction page / API).

    Args:
        record: Dict of raw feature values keyed by the original column
            names (gender, SeniorCitizen, tenure, MonthlyCharges, ...).
        scaler: Fitted StandardScaler (from training).
        encoders: Dict of fitted LabelEncoders (from training).
        feature_names: Ordered feature list produced at training time.

    Returns:
        A single-row DataFrame ready to feed into model.predict().
    """
    df = pd.DataFrame([record])

    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(float)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0).astype(float)

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    else:
        df["TotalCharges"] = np.nan
    missing_total = df["TotalCharges"].isna()
    df.loc[missing_total, "TotalCharges"] = df.loc[missing_total, "MonthlyCharges"] * df.loc[missing_total, "tenure"]

    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    df = engineer_features(df)

    X = df[[c for c in feature_names if c in df.columns]].copy()
    # Make sure every expected raw column exists before encoding.
    for col in ALL_FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0
    X = df[ALL_FEATURE_COLUMNS + ["AvgMonthlySpend", "TenureYears"]].copy()

    X_encoded, _ = encode_features(X, encoders=encoders, fit=False)
    X_encoded = X_encoded[feature_names]

    X_scaled_array = scaler.transform(X_encoded)
    X_scaled = pd.DataFrame(X_scaled_array, columns=feature_names)

    return X_scaled
