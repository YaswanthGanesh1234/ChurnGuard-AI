"""
tests/test_preprocessing.py
----------------------------
Unit tests for preprocessing.py.
"""

import os
import sys

import pandas as pd
import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing import clean_data, encode_features, engineer_features  # noqa: E402


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "customerID": ["0001-AAA", "0002-BBB", "0002-BBB"],
            "gender": ["Female", "Male", "Male"],
            "SeniorCitizen": [0, 1, 1],
            "Partner": ["Yes", "No", "No"],
            "Dependents": ["No", "No", "No"],
            "tenure": [1, 0, 0],
            "PhoneService": ["Yes", "Yes", "Yes"],
            "MultipleLines": ["No", "No", "No"],
            "InternetService": ["DSL", "Fiber optic", "Fiber optic"],
            "OnlineSecurity": ["No", "No", "No"],
            "OnlineBackup": ["Yes", "No", "No"],
            "DeviceProtection": ["No", "No", "No"],
            "TechSupport": ["No", "No", "No"],
            "StreamingTV": ["No", "No", "No"],
            "StreamingMovies": ["No", "No", "No"],
            "Contract": ["Month-to-month", "Month-to-month", "Month-to-month"],
            "PaperlessBilling": ["Yes", "Yes", "Yes"],
            "PaymentMethod": ["Electronic check", "Mailed check", "Mailed check"],
            "MonthlyCharges": [29.85, 55.0, 55.0],
            "TotalCharges": ["29.85", " ", " "],
            "Churn": ["No", "Yes", "Yes"],
        }
    )


def test_clean_data_handles_missing_total_charges(sample_df):
    cleaned = clean_data(sample_df)
    assert cleaned["TotalCharges"].isna().sum() == 0
    # Row 2 had blank TotalCharges + zero tenure -> imputed with MonthlyCharges
    assert cleaned.loc[cleaned["customerID"] == "0002-BBB", "TotalCharges"].iloc[0] == 55.0


def test_clean_data_removes_duplicates(sample_df):
    cleaned = clean_data(sample_df)
    assert cleaned["customerID"].duplicated().sum() == 0
    assert len(cleaned) == 2


def test_engineer_features_adds_columns(sample_df):
    cleaned = clean_data(sample_df)
    engineered = engineer_features(cleaned)
    assert "AvgMonthlySpend" in engineered.columns
    assert "TenureYears" in engineered.columns


def test_encode_features_returns_numeric(sample_df):
    cleaned = clean_data(sample_df)
    engineered = engineer_features(cleaned)
    encoded, encoders = encode_features(engineered, fit=True)
    assert pd.api.types.is_numeric_dtype(encoded["gender"])
    assert "gender" in encoders
