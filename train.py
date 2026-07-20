"""
train.py
--------
End-to-end training pipeline for the AI Customer Churn Prediction System.

Usage:
    python train.py

What it does:
    1. Ensures the dataset exists (downloads or generates it).
    2. Runs the full preprocessing pipeline.
    3. Trains + hyperparameter-tunes 8 candidate models.
    4. Evaluates every model on a held-out test set + 5-fold CV.
    5. Picks the model with the highest ROC-AUC as the "best model".
    6. Saves the best model, scaler, encoders and feature names to /models.
    7. Generates every visualization (EDA + evaluation) into
       static/images/ so the Flask app can serve them directly.
    8. Fits a SHAP explainer on the best model for the explainability page.
"""

import json
import os
import time

import joblib
import matplotlib

matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from config import (  # noqa: E402
    LEADERBOARD_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    SHAP_EXPLAINER_PATH,
    STATIC_IMAGES_DIR,
    TEST_SIZE,
)
from dataset.get_dataset import prepare_dataset  # noqa: E402
from model import cross_validate_model, evaluate_model, get_model_zoo, train_and_tune  # noqa: E402
from preprocessing import full_preprocessing_pipeline, save_preprocessing_artifacts  # noqa: E402
from utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)

sns.set_theme(style="whitegrid")


def generate_eda_visualizations(raw_path: str) -> None:
    """Generate exploratory data analysis charts from the raw dataset."""
    df = pd.read_csv(raw_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Churn distribution
    plt.figure(figsize=(6, 5))
    df["Churn"].value_counts().plot(kind="bar", color=["#2ecc71", "#e74c3c"])
    plt.title("Churn Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMAGES_DIR, "churn_distribution.png"), dpi=120)
    plt.close()

    # Monthly charges distribution
    plt.figure(figsize=(6, 5))
    sns.histplot(df["MonthlyCharges"], kde=True, color="#3498db")
    plt.title("Monthly Charges Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMAGES_DIR, "monthly_charges_distribution.png"), dpi=120)
    plt.close()

    # Tenure distribution
    plt.figure(figsize=(6, 5))
    sns.histplot(df["tenure"], kde=True, color="#9b59b6")
    plt.title("Tenure Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMAGES_DIR, "tenure_distribution.png"), dpi=120)
    plt.close()

    # Customer distribution by contract type
    plt.figure(figsize=(6, 5))
    df["Contract"].value_counts().plot(kind="bar", color="#f39c12")
    plt.title("Customer Distribution by Contract Type")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMAGES_DIR, "customer_distribution.png"), dpi=120)
    plt.close()

    # Correlation heatmap (numeric columns only)
    numeric_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(7, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMAGES_DIR, "correlation_heatmap.png"), dpi=120)
    plt.close()

    logger.info("EDA visualizations saved to %s", STATIC_IMAGES_DIR)


def generate_evaluation_visualizations(best_name, best_model, X_test, y_test, feature_names) -> None:
    """Generate confusion matrix, ROC curve, PR curve and feature importance."""
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        PrecisionRecallDisplay,
        RocCurveDisplay,
    )

    y_proba = best_model.predict_proba(X_test)[:, 1]

    # Confusion matrix
    plt.figure(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, best_model.predict(X_test), cmap="Blues")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMAGES_DIR, "confusion_matrix.png"), dpi=120)
    plt.close()

    # ROC curve
    plt.figure(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.title(f"ROC Curve - {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMAGES_DIR, "roc_curve.png"), dpi=120)
    plt.close()

    # Precision-Recall curve
    plt.figure(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_test, y_proba)
    plt.title(f"Precision-Recall Curve - {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMAGES_DIR, "precision_recall_curve.png"), dpi=120)
    plt.close()

    # Feature importance (if the model exposes it)
    importances = None
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
    elif hasattr(best_model, "coef_"):
        importances = np.abs(best_model.coef_[0])

    if importances is not None:
        order = np.argsort(importances)[::-1]
        plt.figure(figsize=(8, 6))
        sns.barplot(
            x=importances[order],
            y=np.array(feature_names)[order],
            color="#16a085",
        )
        plt.title(f"Feature Importance - {best_name}")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(os.path.join(STATIC_IMAGES_DIR, "feature_importance.png"), dpi=120)
        plt.close()

    logger.info("Evaluation visualizations saved to %s", STATIC_IMAGES_DIR)


def fit_shap_explainer(best_name, best_model, X_train, feature_names):
    """
    Fit a SHAP explainer appropriate for the winning model type and save it,
    along with a global summary plot, for the explainability page.
    """
    try:
        import shap
    except ImportError:
        logger.warning(
            "SHAP is not installed — skipping explainability charts. "
            "Install it with `pip install shap` if you want them."
        )
        return

    logger.info("Fitting SHAP explainer for %s", best_name)

    background = X_train.sample(min(100, len(X_train)), random_state=RANDOM_STATE)

    tree_based = {"Random Forest", "Decision Tree", "Gradient Boosting", "XGBoost"}
    try:
        if best_name in tree_based:
            explainer = shap.TreeExplainer(best_model)
            shap_values = explainer.shap_values(background)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
        else:
            explainer = shap.KernelExplainer(best_model.predict_proba, background)
            shap_values = explainer.shap_values(background, nsamples=100)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]

        plt.figure()
        shap.summary_plot(shap_values, background, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(STATIC_IMAGES_DIR, "shap_summary.png"), dpi=120, bbox_inches="tight")
        plt.close()

        joblib.dump(explainer, SHAP_EXPLAINER_PATH)
        logger.info("SHAP explainer saved to %s", SHAP_EXPLAINER_PATH)
    except Exception as exc:  # noqa: BLE001
        logger.warning("SHAP explainability step failed (non-fatal): %s", exc)


def main() -> None:
    start = time.time()
    logger.info("=== Starting training pipeline ===")

    raw_path = prepare_dataset()
    generate_eda_visualizations(raw_path)

    X, y, scaler, encoders, feature_names = full_preprocessing_pipeline(raw_path)
    save_preprocessing_artifacts(scaler, encoders, feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    zoo = get_model_zoo()
    leaderboard = []
    best_name, best_model, best_auc = None, None, -1.0
    all_metrics = {}

    for name, spec in zoo.items():
        try:
            fitted, cv_auc, best_params = train_and_tune(name, spec, X_train, y_train)
            metrics = evaluate_model(fitted, X_test, y_test)
            cv_mean, cv_std = cross_validate_model(fitted, X, y)

            metrics["cv_roc_auc_mean"] = cv_mean
            metrics["cv_roc_auc_std"] = cv_std
            metrics["best_params"] = best_params
            all_metrics[name] = metrics

            leaderboard.append(
                {
                    "model": name,
                    "roc_auc": metrics["roc_auc"],
                    "accuracy": metrics["accuracy"],
                    "f1_score": metrics["f1_score"],
                    "cv_roc_auc_mean": cv_mean,
                }
            )

            logger.info(
                "%s -> test ROC-AUC=%.4f | Accuracy=%.4f | F1=%.4f",
                name, metrics["roc_auc"], metrics["accuracy"], metrics["f1_score"],
            )

            if metrics["roc_auc"] > best_auc:
                best_auc = metrics["roc_auc"]
                best_name = name
                best_model = fitted
        except Exception as exc:  # noqa: BLE001
            logger.error("Training failed for %s: %s", name, exc)

    if best_model is None:
        raise RuntimeError("No model was trained successfully.")

    logger.info("=== BEST MODEL: %s (ROC-AUC=%.4f) ===", best_name, best_auc)

    joblib.dump({"name": best_name, "model": best_model}, MODEL_PATH)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "models": all_metrics}, f, indent=2)

    leaderboard.sort(key=lambda r: r["roc_auc"], reverse=True)
    with open(LEADERBOARD_PATH, "w", encoding="utf-8") as f:
        json.dump(leaderboard, f, indent=2)

    generate_evaluation_visualizations(best_name, best_model, X_test, y_test, feature_names)
    fit_shap_explainer(best_name, best_model, X_train, feature_names)

    elapsed = time.time() - start
    logger.info("=== Training pipeline complete in %.1fs ===", elapsed)
    print(f"\nBest model: {best_name} | ROC-AUC: {best_auc:.4f}")
    print(f"Artifacts saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
