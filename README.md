# 📊 ChurnGuard AI — Customer Churn Prediction System

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-3.0-black?logo=flask)
![Scikit--learn](https://img.shields.io/badge/scikit--learn-1.5-orange?logo=scikitlearn)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)
![Status](https://img.shields.io/badge/status-active-success)

An end-to-end **Machine Learning web application** that predicts whether a
telecom customer is likely to churn, explains *why* using SHAP, and gives a
retention recommendation — wrapped in a modern, responsive Flask + Bootstrap
5 UI.

---

## ✨ Features

- 🔮 **Single-customer prediction** with probability, confidence, risk tier & recommendation
- 📂 **Batch prediction** via CSV upload, with CSV export of results
- 🧠 **8 competing ML models** (Logistic Regression, Random Forest, Decision Tree,
  Gradient Boosting, XGBoost, SVM, KNN, Naive Bayes) — best one auto-selected by ROC-AUC
- 📈 **Interactive Plotly dashboard** with live KPIs and charts
- 🖼️ **Static visualization gallery** (EDA charts, confusion matrix, ROC/PR curves, feature importance, SHAP)
- 🩻 **Explainable AI** via SHAP (global + per-prediction local feature importance)
- 📄 **PDF report export** for any individual prediction
- 🕘 **Prediction history** with search & pagination
- 🔁 **One-click model retraining** from the Model Info page
- 🌗 **Dark / light theme toggle**, toast notifications, loading spinners
- 📱 Fully responsive, mobile-friendly UI
- ✅ Unit + integration tests (pytest)

---

## 🏗️ Architecture

```
                ┌────────────────┐
                │   Raw Dataset   │  (auto-downloaded or synthetic fallback)
                └───────┬────────┘
                        ▼
              ┌───────────────────┐
              │  preprocessing.py  │  clean → engineer → encode → scale
              └───────┬────────────┘
                        ▼
     ┌───────────────────────────────────┐
     │  train.py  (model.py model zoo)    │
     │  8 models × GridSearchCV × 5-fold  │
     │  CV → pick best ROC-AUC            │
     └───────┬─────────────────┬─────────┘
             ▼                 ▼
     models/*.pkl      static/images/*.png (viz + SHAP)
             │
             ▼
     ┌───────────────┐        ┌─────────────┐
     │  predict.py    │◄──────┤   app.py     │──► templates/ (Bootstrap 5 UI)
     │  inference API  │      │  Flask routes │
     └───────────────┘        └─────────────┘
```

---

## 📁 Folder Structure

```
project/
├── app.py                  # Flask application & routes
├── train.py                # Full training pipeline orchestration
├── predict.py               # Inference (single + batch)
├── preprocessing.py         # Cleaning, feature engineering, encoding, scaling
├── model.py                 # Model zoo, tuning, evaluation utilities
├── config.py                 # Central configuration & paths
├── requirements.txt
├── pytest.ini
├── .gitignore
├── README.md
├── templates/                # Jinja2 / Bootstrap 5 HTML templates
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   └── images/                # generated charts (populated by train.py)
├── models/                    # saved_model.pkl, scaler.pkl, encoder.pkl, ...
├── dataset/
│   └── get_dataset.py         # dataset download / synthetic generator
├── utils/
│   ├── logger.py
│   ├── history.py
│   └── pdf_report.py
├── logs/                      # app.log, prediction_history.csv
├── tests/                     # pytest unit & integration tests
├── notebooks/                 # exploratory data analysis notebook
└── screenshots/                # UI screenshots for documentation
```

---

## 🚀 Installation

```bash
# 1. Clone / unzip the project
cd project

# 2. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the models (downloads/generates the dataset automatically)
python train.py

# 5. Run the app
python app.py
```

Then open **http://localhost:5000** in your browser.

That's it — no Docker, no external services, no deployment step required.
Everything (dataset, model, database-free history log) lives inside this
folder.

---

## 📊 Dataset

This project uses the schema of the well-known **IBM Telco Customer Churn**
dataset (7,043 customers, 21 columns: demographics, account info, services
subscribed, billing, and the `Churn` target).

`dataset/get_dataset.py` will:
1. Reuse `dataset/telco_churn.csv` if it already exists.
2. Otherwise attempt to download the public dataset from known mirrors.
3. If no internet connection is available, **generate a realistic synthetic
   dataset** with the same schema and statistically similar churn drivers
   (contract type, tenure, fiber optic internet, payment method, etc.), so
   the whole pipeline works with **zero manual setup**.

To force a fresh download/regeneration:
```bash
python dataset/get_dataset.py
```

---

## 🧠 Model Details

| Step | Description |
|---|---|
| Cleaning | Missing `TotalCharges` imputed, duplicates dropped by `customerID` |
| Feature Engineering | `AvgMonthlySpend`, `TenureYears` |
| Encoding | Label encoding of all categorical fields |
| Scaling | `StandardScaler` on the full feature matrix |
| Models | Logistic Regression, Random Forest, Decision Tree, Gradient Boosting, XGBoost, SVM, KNN, Naive Bayes |
| Tuning | `GridSearchCV` per model (ROC-AUC scoring, 3-fold) |
| Selection | Highest test-set ROC-AUC wins |
| Validation | 5-fold cross-validation reported alongside test metrics |
| Explainability | SHAP `TreeExplainer` (tree models) or `KernelExplainer` (others) |

All metrics (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix,
Classification Report, CV scores) are saved to `models/metrics.json` and the
full leaderboard to `models/leaderboard.json`, both rendered on the
**Model Info** page.

---

## 🖼️ Screenshots

> Run the app and take your own screenshots — placeholders below.

| Homepage | Prediction | Dashboard |
|---|---|---|
| `screenshots/home.png` | `screenshots/predict.png` | `screenshots/dashboard.png` |

---

## 🧪 Testing

```bash
pytest
```

Covers preprocessing correctness (missing-value handling, deduplication,
encoding), model evaluation utilities, and Flask route smoke tests.

---

## 🔮 Future Improvements

- Background task queue (Celery/RQ) for non-blocking retraining
- User authentication & multi-tenant customer datasets
- Model versioning / A-B comparison across retrains
- Dockerfile + CI/CD pipeline
- Real-time streaming predictions via webhook/Kafka integration
- Deep learning baseline (TabNet / FT-Transformer) for comparison

---

## 📜 License

MIT License — free to use, modify and distribute.

---

## 🛠️ Built With

Python 3.12 · Flask · Scikit-learn · XGBoost · Pandas · NumPy · SHAP ·
Matplotlib · Plotly · Bootstrap 5 · Gunicorn
