"""
tests/test_model.py
--------------------
Unit tests for model.py's evaluation utilities, plus a lightweight
integration test for the Flask app's public routes.
"""

import os
import sys

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import evaluate_model  # noqa: E402


@pytest.fixture
def toy_classification_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return train_test_split(X, y, test_size=0.25, random_state=0)


def test_evaluate_model_returns_expected_keys(toy_classification_data):
    X_train, X_test, y_train, y_test = toy_classification_data
    model = LogisticRegression().fit(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "confusion_matrix"):
        assert key in metrics

    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_evaluate_model_confusion_matrix_shape(toy_classification_data):
    X_train, X_test, y_train, y_test = toy_classification_data
    model = LogisticRegression().fit(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    cm = metrics["confusion_matrix"]
    assert len(cm) == 2
    assert len(cm[0]) == 2


# --------------------------------------------------------------------------- #
# Flask integration tests (routes that don't require a trained model)
# --------------------------------------------------------------------------- #
@pytest.fixture
def client():
    from app import app

    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_homepage_loads(client):
    resp = client.get("/")
    assert resp.status_code == 200


def test_about_page_loads(client):
    resp = client.get("/about")
    assert resp.status_code == 200


def test_404_page(client):
    resp = client.get("/this-route-does-not-exist")
    assert resp.status_code == 404
