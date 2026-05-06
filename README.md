# Census Income API — FastAPI deployment of a scikit-learn model

A REST API that predicts whether a US-census record's salary is above
$50,000, served by FastAPI behind a Random Forest classifier. Built for
Course 4 of the Udacity Machine Learning DevOps Engineer nanodegree.

## What's in this repo

```
├── main.py                  # FastAPI app — GET / and POST /predict
├── starter/                 # ML helpers (training / inference / processing)
│   ├── train_model.py       # Trains the model + writes slice metrics
│   └── ml/
│       ├── data.py          # process_data — encoder + label binarizer
│       └── model.py         # train_model, inference, metrics, slices
├── data/                    # UCI Adult / Census Income dataset
├── model/                   # pickled model.pkl, encoder.pkl, lb.pkl
├── slice_output.txt         # per-categorical-value performance metrics
├── model_card.md            # full model card
├── test_main.py             # 6 pytest tests (3 ML + 3 API)
├── live_post.py             # script that POSTs to a running deployment
├── .github/workflows/ci.yml # GitHub Actions: pytest + flake8 on every push
├── Procfile                 # Heroku entry point
├── render.yaml              # Render.com deployment config
├── runtime.txt              # python-3.10.13
└── screenshots/             # live_get.png, live_post.png, example.png,
                             # continuous_integration.png, continuous_deployment.png
```

## Model

Random Forest (`n_estimators=200`, `max_depth=14`, `min_samples_leaf=4`,
`random_state=42`) trained on an 80/20 split of `data/census_clean.csv`
(32,561 records).

Held-out test metrics: **precision 0.79, recall 0.57, F1 0.66**.

Per-slice metrics for every value of every categorical feature are written
to `slice_output.txt` by `starter/train_model.py` — the categorical
features are `workclass, education, marital-status, occupation,
relationship, race, sex, native-country`.

## API

```
GET  /          → {"message": "Welcome to the Census Income API"}
POST /predict   → {"prediction": ">50K"}  or  {"prediction": "<=50K"}
```

The POST body is validated by the `CensusRecord` Pydantic model. The
hyphenated UCI column names (`marital-status`, `capital-gain`, ...) are
re-mapped to underscored Python field names via Pydantic aliases so the
API still accepts the original column names; the auto-generated `/docs`
shows a working example.

## Local development

```bash
pip install -r requirements.txt

# Train (writes model/{model.pkl, encoder.pkl, lb.pkl} + slice_output.txt)
python -m starter.train_model

# Run tests
pytest -v test_main.py

# Serve the API
uvicorn main:app --reload --port 8000

# Hit the live API
python live_post.py http://127.0.0.1:8000
```

## Deployment

`render.yaml` lets you deploy to Render.com with auto-deploy on push.
`Procfile` works for Heroku. Both are wired to the same `uvicorn main:app`
entry point.

## CI

`.github/workflows/ci.yml` runs `flake8` and `pytest` on every push to
`main` / `master`.

## Ethics

The Adult/Census Income dataset contains protected-class attributes and
the model's accuracy varies meaningfully across them — see `model_card.md`
and `slice_output.txt`. **Do not** deploy this model for any decision
affecting individuals.
