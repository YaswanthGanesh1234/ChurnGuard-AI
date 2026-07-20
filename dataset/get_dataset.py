"""
dataset/get_dataset.py
-----------------------
Prepares the Telco Customer Churn dataset used to train the models.

Behaviour:
1. If dataset/telco_churn.csv already exists, do nothing.
2. Otherwise, try to download the well-known public IBM Telco Customer
   Churn CSV from a couple of known raw-GitHub mirrors.
3. If no internet connection is available (or all mirrors fail), generate
   a realistic SYNTHETIC dataset with the exact same schema and
   statistically similar churn patterns, so the rest of the pipeline
   (train.py, app.py) works immediately with zero manual steps.

Run directly:
    python dataset/get_dataset.py
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import RAW_DATA_PATH, RANDOM_STATE  # noqa: E402
from utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)

# Known public mirrors of the IBM Telco Customer Churn dataset.
CANDIDATE_URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
]


def _try_download() -> bool:
    """Attempt to download the real dataset from known mirrors."""
    try:
        import urllib.request
    except ImportError:
        return False

    for url in CANDIDATE_URLS:
        try:
            logger.info("Attempting to download dataset from %s", url)
            urllib.request.urlretrieve(url, RAW_DATA_PATH)
            df = pd.read_csv(RAW_DATA_PATH)
            if "Churn" in df.columns and len(df) > 100:
                logger.info("Downloaded real dataset with %d rows.", len(df))
                return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Download failed from %s: %s", url, exc)
            continue
    return False


def _generate_synthetic(n_customers: int = 7043) -> pd.DataFrame:
    """
    Generate a synthetic dataset that mirrors the schema and rough
    statistical properties of the IBM Telco Customer Churn dataset.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    logger.info("Generating synthetic Telco-style dataset with %d rows.", n_customers)

    gender = rng.choice(["Male", "Female"], n_customers)
    senior_citizen = rng.choice([0, 1], n_customers, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], n_customers, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], n_customers, p=[0.3, 0.7])
    tenure = rng.integers(0, 73, n_customers)

    phone_service = rng.choice(["Yes", "No"], n_customers, p=[0.9, 0.1])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], n_customers, p=[0.42, 0.58]),
    )

    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], n_customers, p=[0.34, 0.44, 0.22]
    )

    def _dependent_internet_feature(p_yes=0.4):
        base = rng.choice(["Yes", "No"], n_customers, p=[p_yes, 1 - p_yes])
        return np.where(internet_service == "No", "No internet service", base)

    online_security = _dependent_internet_feature(0.29)
    online_backup = _dependent_internet_feature(0.35)
    device_protection = _dependent_internet_feature(0.34)
    tech_support = _dependent_internet_feature(0.29)
    streaming_tv = _dependent_internet_feature(0.38)
    streaming_movies = _dependent_internet_feature(0.39)

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], n_customers, p=[0.55, 0.21, 0.24]
    )
    paperless_billing = rng.choice(["Yes", "No"], n_customers, p=[0.59, 0.41])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        n_customers,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    base_charge = 18.0
    monthly_charges = (
        base_charge
        + (phone_service == "Yes") * rng.uniform(15, 25, n_customers)
        + (internet_service == "DSL") * rng.uniform(15, 30, n_customers)
        + (internet_service == "Fiber optic") * rng.uniform(35, 55, n_customers)
        + (online_security == "Yes") * rng.uniform(3, 8, n_customers)
        + (online_backup == "Yes") * rng.uniform(3, 8, n_customers)
        + (device_protection == "Yes") * rng.uniform(3, 8, n_customers)
        + (tech_support == "Yes") * rng.uniform(3, 8, n_customers)
        + (streaming_tv == "Yes") * rng.uniform(5, 12, n_customers)
        + (streaming_movies == "Yes") * rng.uniform(5, 12, n_customers)
    )
    monthly_charges = np.round(monthly_charges, 2)
    total_charges = np.round(monthly_charges * tenure + rng.normal(0, 20, n_customers), 2)
    total_charges = np.clip(total_charges, 0, None)

    # --- Build a churn probability signal correlated with realistic drivers ---
    churn_score = (
        0.9 * (contract == "Month-to-month")
        + 0.35 * (internet_service == "Fiber optic")
        + 0.4 * (payment_method == "Electronic check")
        - 0.03 * tenure
        + 0.15 * (paperless_billing == "Yes")
        - 0.3 * (partner == "Yes")
        - 0.3 * (dependents == "Yes")
        + 0.25 * (online_security == "No")
        + 0.2 * (tech_support == "No")
        + 0.15 * senior_citizen
        + rng.normal(0, 0.6, n_customers)
    )
    churn_prob = 1 / (1 + np.exp(-(churn_score - 1.0)))
    churn = (rng.uniform(0, 1, n_customers) < churn_prob).astype(int)
    churn_labels = np.where(churn == 1, "Yes", "No")

    customer_id = [f"{rng.integers(1000, 9999)}-{''.join(rng.choice(list('ABCDEFGHIJKLMNOP'), 5))}"
                   for _ in range(n_customers)]

    df = pd.DataFrame(
        {
            "customerID": customer_id,
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn_labels,
        }
    )

    # Sprinkle a few missing TotalCharges values, exactly like the real dataset does
    # for customers with zero tenure (a known quirk of the original data).
    zero_tenure_mask = df["tenure"] == 0
    df.loc[zero_tenure_mask, "TotalCharges"] = np.nan

    return df


def prepare_dataset(force: bool = False) -> str:
    """
    Ensure a dataset CSV exists at RAW_DATA_PATH. Returns the path.
    """
    if os.path.exists(RAW_DATA_PATH) and not force:
        logger.info("Dataset already present at %s", RAW_DATA_PATH)
        return RAW_DATA_PATH

    if not force and _try_download():
        return RAW_DATA_PATH

    df = _generate_synthetic()
    df.to_csv(RAW_DATA_PATH, index=False)
    logger.info("Synthetic dataset written to %s (%d rows).", RAW_DATA_PATH, len(df))
    return RAW_DATA_PATH


if __name__ == "__main__":
    prepare_dataset(force=True)
