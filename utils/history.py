"""
utils/history.py
-----------------
Appends every prediction made through the web UI to a CSV log, and lets the
dashboard / history page read it back with pagination, filtering and search.
"""

import os
from datetime import datetime

import pandas as pd

from config import PREDICTION_HISTORY_PATH

_COLUMNS = [
    "timestamp",
    "customer_name",
    "gender",
    "Contract",
    "tenure",
    "MonthlyCharges",
    "prediction",
    "probability",
    "risk_level",
]


def log_prediction(record: dict, result: dict) -> None:
    """Append one prediction event to the history CSV."""
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "customer_name": record.get("customer_name", "N/A"),
        "gender": record.get("gender", ""),
        "Contract": record.get("Contract", ""),
        "tenure": record.get("tenure", ""),
        "MonthlyCharges": record.get("MonthlyCharges", ""),
        "prediction": result.get("prediction", ""),
        "probability": result.get("probability", ""),
        "risk_level": result.get("risk_level", ""),
    }
    df_row = pd.DataFrame([row], columns=_COLUMNS)
    write_header = not os.path.exists(PREDICTION_HISTORY_PATH)
    df_row.to_csv(PREDICTION_HISTORY_PATH, mode="a", header=write_header, index=False)


def load_history(search: str = "", page: int = 1, per_page: int = 10):
    """
    Load prediction history with optional search (by customer name / contract)
    and pagination.

    Returns:
        (rows_for_page: list[dict], total_rows: int, total_pages: int)
    """
    if not os.path.exists(PREDICTION_HISTORY_PATH):
        return [], 0, 0

    df = pd.read_csv(PREDICTION_HISTORY_PATH)
    if search:
        mask = df.apply(lambda r: search.lower() in str(r.values).lower(), axis=1)
        df = df[mask]

    df = df.sort_values("timestamp", ascending=False)
    total_rows = len(df)
    total_pages = max(1, (total_rows + per_page - 1) // per_page)
    page = max(1, min(page, total_pages))

    start = (page - 1) * per_page
    end = start + per_page
    page_df = df.iloc[start:end]

    return page_df.to_dict(orient="records"), total_rows, total_pages
