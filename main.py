"""FastAPI service for the census-income classifier.

Endpoints:
  GET  /          welcome message
  POST /predict   predict salary band (`>50K` or `<=50K`) from a single record
"""
import os
import pickle
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from starter.ml.data import process_data
from starter.ml.model import inference

# Render's read-only filesystem requires DVC pulls *before* startup; if a
# `.dvc` cache lives at /tmp we let DVC refresh artefacts at boot. (No-op
# unless DVC is installed and DVC_REMOTE is configured.)
if os.path.isdir(".dvc") and not os.environ.get("DYNO_NO_DVC"):
    try:
        os.system("dvc pull --quiet")  # nosec
    except Exception:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")

with open(os.path.join(MODEL_DIR, "model.pkl"),   "rb") as f: MODEL    = pickle.load(f)
with open(os.path.join(MODEL_DIR, "encoder.pkl"), "rb") as f: ENCODER  = pickle.load(f)
with open(os.path.join(MODEL_DIR, "lb.pkl"),      "rb") as f: LB       = pickle.load(f)

CAT_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


class CensusRecord(BaseModel):
    """One record from the UCI census dataset.

    Hyphenated column names are mapped to underscored field aliases that the
    pydantic model accepts; we restore the hyphens before feeding it back to
    the trained encoder.
    """
    age:             int   = Field(..., example=39)
    workclass:       str   = Field(..., example="State-gov")
    fnlgt:           int   = Field(..., example=77516)
    education:       str   = Field(..., example="Bachelors")
    education_num:   int   = Field(..., example=13, alias="education-num")
    marital_status:  str   = Field(..., example="Never-married", alias="marital-status")
    occupation:      str   = Field(..., example="Adm-clerical")
    relationship:    str   = Field(..., example="Not-in-family")
    race:            str   = Field(..., example="White")
    sex:             str   = Field(..., example="Male")
    capital_gain:    int   = Field(..., example=2174, alias="capital-gain")
    capital_loss:    int   = Field(..., example=0,    alias="capital-loss")
    hours_per_week:  int   = Field(..., example=40,   alias="hours-per-week")
    native_country:  str   = Field(..., example="United-States", alias="native-country")

    class Config:
        populate_by_name = True
        json_schema_extra = {
            "example": {
                "age": 39, "workclass": "State-gov", "fnlgt": 77516,
                "education": "Bachelors", "education-num": 13,
                "marital-status": "Never-married", "occupation": "Adm-clerical",
                "relationship": "Not-in-family", "race": "White", "sex": "Male",
                "capital-gain": 2174, "capital-loss": 0, "hours-per-week": 40,
                "native-country": "United-States",
            }
        }


app = FastAPI(
    title="Census Income API",
    description="Predicts whether a US-census record's salary is above $50k.",
    version="1.0.0",
)


@app.get("/")
def root():
    """GET / — landing message."""
    return {"message": "Welcome to the Census Income API"}


@app.post("/predict")
def predict(record: CensusRecord):
    """POST /predict — return the predicted salary band for a record."""
    raw = record.model_dump(by_alias=True)
    df = pd.DataFrame([raw])
    X, _, _, _ = process_data(
        df, categorical_features=CAT_FEATURES, label=None,
        training=False, encoder=ENCODER, lb=LB,
    )
    pred = inference(MODEL, X)
    label: Literal[">50K", "<=50K"] = LB.inverse_transform(pred)[0]
    return {"prediction": label}
