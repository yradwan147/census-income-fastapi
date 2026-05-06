"""Tests for the FastAPI app and the ML helper functions."""
import os
import pickle

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from main import app
from starter.ml.data import process_data
from starter.ml.model import (
    compute_model_metrics,
    inference,
    train_model,
)

CAT = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
]
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "census_clean.csv")


# ------------------- ML unit tests -------------------

def test_train_model_returns_a_fitted_estimator():
    df = pd.read_csv(DATA).sample(2000, random_state=0)
    X, y, _, _ = process_data(df, categorical_features=CAT,
                              label="salary", training=True)
    model = train_model(X, y)
    assert hasattr(model, "predict")
    assert model.score(X, y) > 0.5


def test_inference_shape_matches():
    df = pd.read_csv(DATA).sample(500, random_state=1)
    X, y, _, _ = process_data(df, categorical_features=CAT,
                              label="salary", training=True)
    model = train_model(X, y)
    preds = inference(model, X)
    assert preds.shape == y.shape
    assert set(np.unique(preds)).issubset({0, 1})


def test_compute_model_metrics_handles_perfect_predictions():
    y = np.array([0, 1, 0, 1, 1, 0])
    p, r, f1 = compute_model_metrics(y, y.copy())
    assert p == r == f1 == 1.0


# ------------------- API integration tests -------------------

client = TestClient(app)


def test_get_root_returns_welcome():
    r = client.get("/")
    assert r.status_code == 200
    assert "Welcome" in r.json()["message"]


HIGH_INCOME_PAYLOAD = {
    "age": 52, "workclass": "Self-emp-inc", "fnlgt": 287927,
    "education": "HS-grad", "education-num": 9,
    "marital-status": "Married-civ-spouse", "occupation": "Exec-managerial",
    "relationship": "Wife", "race": "White", "sex": "Female",
    "capital-gain": 15024, "capital-loss": 0, "hours-per-week": 40,
    "native-country": "United-States",
}

LOW_INCOME_PAYLOAD = {
    "age": 19, "workclass": "Private", "fnlgt": 200000,
    "education": "HS-grad", "education-num": 9,
    "marital-status": "Never-married", "occupation": "Other-service",
    "relationship": "Own-child", "race": "White", "sex": "Female",
    "capital-gain": 0, "capital-loss": 0, "hours-per-week": 20,
    "native-country": "United-States",
}


def test_post_predict_high_income_returns_above_50k():
    r = client.post("/predict", json=HIGH_INCOME_PAYLOAD)
    assert r.status_code == 200
    assert r.json()["prediction"] == ">50K"


def test_post_predict_low_income_returns_below_50k():
    r = client.post("/predict", json=LOW_INCOME_PAYLOAD)
    assert r.status_code == 200
    assert r.json()["prediction"] == "<=50K"
