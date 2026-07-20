"""
model.py
--------
Defines the candidate model zoo, their hyperparameter search grids, and
shared evaluation utilities used by train.py.
"""

from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import RANDOM_STATE
from utils.logger import get_logger

logger = get_logger(__name__)


def get_model_zoo() -> Dict[str, dict]:
    """
    Returns a dictionary mapping model name -> {"estimator": ..., "params": ...}
    describing each candidate model and a (small, CI-friendly) hyperparameter
    grid for GridSearchCV.
    """
    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "params": {"C": [0.1, 1.0, 10.0]},
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE),
            "params": {"n_estimators": [150, 300], "max_depth": [None, 10]},
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "params": {"max_depth": [5, 10, None]},
        },
        "Gradient Boosting": {
            "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "params": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1]},
        },
        "XGBoost": {
            "estimator": XGBClassifier(
                eval_metric="logloss",
                random_state=RANDOM_STATE,
            ),
            "params": {"n_estimators": [150, 300], "max_depth": [3, 5]},
        },
        "Support Vector Machine": {
            "estimator": SVC(probability=True, random_state=RANDOM_STATE),
            "params": {"C": [0.5, 1.0], "kernel": ["rbf"]},
        },
        "KNN": {
            "estimator": KNeighborsClassifier(),
            "params": {"n_neighbors": [5, 9, 15]},
        },
        "Naive Bayes": {
            "estimator": GaussianNB(),
            "params": {"var_smoothing": [1e-9, 1e-8]},
        },
    }


def train_and_tune(name: str, spec: dict, X_train, y_train, cv: int = 3):
    """
    Run GridSearchCV for a single model spec and return the best fitted
    estimator plus its best cross-validated ROC-AUC score.
    """
    logger.info("Training & tuning: %s", name)
    grid = GridSearchCV(
        estimator=spec["estimator"],
        param_grid=spec["params"],
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)
    logger.info(
        "%s best CV ROC-AUC=%.4f best_params=%s", name, grid.best_score_, grid.best_params_
    )
    return grid.best_estimator_, grid.best_score_, grid.best_params_


def evaluate_model(model, X_test, y_test) -> dict:
    """
    Compute the full evaluation metric suite for a fitted model on held-out
    test data.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
    }
    return metrics


def cross_validate_model(model, X, y, cv: int = 5) -> Tuple[float, float]:
    """Return (mean, std) of ROC-AUC across cv folds."""
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    return float(np.mean(scores)), float(np.std(scores))
