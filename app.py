"""
app.py
------
Flask web application for the AI Customer Churn Prediction System.

Routes:
    /                    Homepage
    /about               About page
    /model-info          Model information / leaderboard
    /predict             Single-customer prediction form + result
    /dashboard           Aggregate dashboard with KPIs and charts
    /visualizations      Static + interactive Plotly visualizations
    /contact             Contact page
    /batch-predict       CSV upload for batch predictions
    /history             Prediction history (search + pagination)
    /retrain             Trigger model retraining
    /download-report     Download the last prediction as a PDF
    /api/predict         JSON API for programmatic predictions
    404 error handler
"""

import io
import json
import os
import subprocess
import sys
import uuid

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.utils
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

from config import (
    LEADERBOARD_PATH,
    METRICS_PATH,
    RAW_DATA_PATH,
    SECRET_KEY,
)
import predict as predict_module
from utils.history import load_history, log_prediction
from utils.logger import get_logger
from utils.pdf_report import build_prediction_pdf

logger = get_logger(__name__)

app = Flask(__name__)
app.secret_key = SECRET_KEY

FORM_FIELDS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]

BATCH_RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "batch_results")
os.makedirs(BATCH_RESULTS_DIR, exist_ok=True)


def _models_ready() -> bool:
    return predict_module.artifacts_available()


@app.context_processor
def inject_globals():
    return {"models_ready": _models_ready()}


# --------------------------------------------------------------------------- #
# Core pages
# --------------------------------------------------------------------------- #
@app.route("/")
def home():
    stats = {}
    if os.path.exists(RAW_DATA_PATH):
        df = pd.read_csv(RAW_DATA_PATH)
        stats["total_customers"] = len(df)
        stats["churn_rate"] = round((df["Churn"] == "Yes").mean() * 100, 1)
    return render_template("index.html", stats=stats)


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/model-info")
def model_info():
    leaderboard = []
    metrics = None
    if os.path.exists(LEADERBOARD_PATH):
        with open(LEADERBOARD_PATH, "r", encoding="utf-8") as f:
            leaderboard = json.load(f)
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return render_template("model_info.html", leaderboard=leaderboard, metrics=metrics)


@app.route("/contact")
def contact():
    return render_template("contact.html")


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    if not _models_ready():
        flash("No trained model found yet. Please run `python train.py` first.", "warning")
        return render_template("predict.html", result=None)

    if request.method == "POST":
        try:
            record = {field: request.form.get(field, "") for field in FORM_FIELDS}
            record["customer_name"] = request.form.get("customer_name", "Customer")
            record["SeniorCitizen"] = int(record["SeniorCitizen"] or 0)
            record["tenure"] = float(record["tenure"] or 0)
            record["MonthlyCharges"] = float(record["MonthlyCharges"] or 0)
            record["TotalCharges"] = float(record["TotalCharges"] or record["MonthlyCharges"])

            result = predict_module.predict_single(record)
            log_prediction(record, result)

            session["last_record"] = record
            session["last_result"] = result

            return render_template("predict.html", result=result, record=record)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Prediction failed")
            flash(f"Prediction failed: {exc}", "danger")
            return render_template("predict.html", result=None)

    return render_template("predict.html", result=None)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API endpoint for programmatic predictions."""
    if not _models_ready():
        return jsonify({"error": "Model not trained yet. Run train.py first."}), 503
    try:
        payload = request.get_json(force=True)
        result = predict_module.predict_single(payload)
        return jsonify(result)
    except Exception as exc:  # noqa: BLE001
        logger.exception("API prediction failed")
        return jsonify({"error": str(exc)}), 400


@app.route("/download-report")
def download_report():
    record = session.get("last_record")
    result = session.get("last_result")
    if not record or not result:
        flash("No recent prediction to export. Please make a prediction first.", "warning")
        return redirect(url_for("predict_page"))

    pdf_bytes = build_prediction_pdf(record, result)
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name="churn_prediction_report.pdf",
    )


# --------------------------------------------------------------------------- #
# Batch prediction
# --------------------------------------------------------------------------- #
@app.route("/batch-predict", methods=["GET", "POST"])
def batch_predict():
    if not _models_ready():
        flash("No trained model found yet. Please run `python train.py` first.", "warning")
        return render_template("batch_predict.html", table=None)

    if request.method == "POST":
        file = request.files.get("csv_file")
        if not file or file.filename == "":
            flash("Please choose a CSV file to upload.", "warning")
            return render_template("batch_predict.html", table=None)
        try:
            df = pd.read_csv(file)
            results_df = predict_module.predict_batch(df)

            batch_id = str(uuid.uuid4())
            results_path = os.path.join(BATCH_RESULTS_DIR, f"{batch_id}.csv")
            results_df.to_csv(results_path, index=False)
            session["last_batch_id"] = batch_id

            table_html = results_df.head(50).to_html(
                classes="table table-striped table-hover align-middle",
                index=False,
                border=0,
            )
            return render_template(
                "batch_predict.html",
                table=table_html,
                row_count=len(results_df),
                churn_count=int((results_df["Prediction"] == "Churn").sum()),
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Batch prediction failed")
            flash(f"Batch prediction failed: {exc}", "danger")
            return render_template("batch_predict.html", table=None)

    return render_template("batch_predict.html", table=None)


@app.route("/download-batch-csv")
def download_batch_csv():
    batch_id = session.get("last_batch_id")
    if not batch_id:
        flash("No batch prediction results to download yet.", "warning")
        return redirect(url_for("batch_predict"))

    results_path = os.path.join(BATCH_RESULTS_DIR, f"{batch_id}.csv")
    if not os.path.exists(results_path):
        flash("Batch results have expired. Please re-run the batch prediction.", "warning")
        return redirect(url_for("batch_predict"))

    return send_file(
        results_path,
        mimetype="text/csv",
        as_attachment=True,
        download_name="batch_predictions.csv",
    )


# --------------------------------------------------------------------------- #
# Dashboard & visualizations
# --------------------------------------------------------------------------- #
@app.route("/dashboard")
def dashboard():
    if not os.path.exists(RAW_DATA_PATH):
        flash("Dataset not found yet. Please run `python train.py` first.", "warning")
        return render_template("dashboard.html", kpis=None)

    df = pd.read_csv(RAW_DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    kpis = {
        "total_customers": len(df),
        "churn_pct": round((df["Churn"] == "Yes").mean() * 100, 1),
        "high_risk": int((df["Churn"] == "Yes").sum()),
        "avg_monthly_charges": round(df["MonthlyCharges"].mean(), 2),
        "avg_tenure": round(df["tenure"].mean(), 1),
    }

    # Interactive Plotly: churn by contract type
    churn_by_contract = (
        df.groupby(["Contract", "Churn"]).size().reset_index(name="Count")
    )
    fig1 = px.bar(
        churn_by_contract, x="Contract", y="Count", color="Churn", barmode="group",
        title="Churn by Contract Type", color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"},
    )
    fig1.update_layout(template="plotly_white", margin=dict(t=50, b=30))

    # Interactive Plotly: monthly charges vs tenure scatter colored by churn
    fig2 = px.scatter(
        df, x="tenure", y="MonthlyCharges", color="Churn",
        title="Monthly Charges vs Tenure", opacity=0.6,
        color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"},
    )
    fig2.update_layout(template="plotly_white", margin=dict(t=50, b=30))

    # Interactive Plotly: churn rate by internet service
    churn_rate_by_internet = (
        df.groupby("InternetService")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
        .reset_index(name="ChurnRate")
    )
    fig3 = px.bar(
        churn_rate_by_internet, x="InternetService", y="ChurnRate",
        title="Churn Rate (%) by Internet Service", color="ChurnRate",
        color_continuous_scale="Reds",
    )
    fig3.update_layout(template="plotly_white", margin=dict(t=50, b=30))

    graphs_json = {
        "contract_chart": json.dumps(fig1, cls=plotly.utils.PlotlyJSONEncoder),
        "scatter_chart": json.dumps(fig2, cls=plotly.utils.PlotlyJSONEncoder),
        "internet_chart": json.dumps(fig3, cls=plotly.utils.PlotlyJSONEncoder),
    }

    return render_template("dashboard.html", kpis=kpis, graphs=graphs_json)


@app.route("/visualizations")
def visualizations():
    images = [
        ("churn_distribution.png", "Churn Distribution"),
        ("monthly_charges_distribution.png", "Monthly Charges Distribution"),
        ("tenure_distribution.png", "Tenure Distribution"),
        ("customer_distribution.png", "Customer Distribution by Contract"),
        ("correlation_heatmap.png", "Feature Correlation Heatmap"),
        ("confusion_matrix.png", "Confusion Matrix"),
        ("roc_curve.png", "ROC Curve"),
        ("precision_recall_curve.png", "Precision-Recall Curve"),
        ("feature_importance.png", "Feature Importance"),
        ("shap_summary.png", "SHAP Global Feature Importance"),
    ]
    available = [
        (fname, title)
        for fname, title in images
        if os.path.exists(os.path.join("static", "images", fname))
    ]
    return render_template("visualizations.html", images=available)


# --------------------------------------------------------------------------- #
# History & retraining
# --------------------------------------------------------------------------- #
@app.route("/history")
def history():
    search = request.args.get("q", "").strip()
    page = int(request.args.get("page", 1))
    rows, total_rows, total_pages = load_history(search=search, page=page, per_page=10)
    return render_template(
        "history.html", rows=rows, total_rows=total_rows, total_pages=total_pages,
        page=page, search=search,
    )


@app.route("/retrain", methods=["POST"])
def retrain():
    """
    Kick off a full retraining run synchronously. For a small demo dataset
    this completes in well under a minute; for production use this should
    be pushed to a background task queue (Celery/RQ).
    """
    try:
        logger.info("Retraining triggered from the web UI.")
        result = subprocess.run(
            [sys.executable, "train.py"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True,
            text=True,
            timeout=900,
        )
        if result.returncode == 0:
            flash("Model retrained successfully!", "success")
        else:
            logger.error("Retrain stderr: %s", result.stderr[-2000:])
            flash("Retraining finished with errors. Check logs/app.log for details.", "danger")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Retraining failed")
        flash(f"Retraining failed: {exc}", "danger")

    return redirect(url_for("model_info"))


# --------------------------------------------------------------------------- #
# Error handlers
# --------------------------------------------------------------------------- #
@app.errorhandler(404)
def not_found(e):
    return render_template("404.html"), 404


@app.errorhandler(500)
def server_error(e):
    logger.exception("Internal server error")
    return render_template("404.html", server_error=True), 500


if __name__ == "__main__":
    from config import DEBUG, HOST, PORT

    app.run(host=HOST, port=PORT, debug=DEBUG)
