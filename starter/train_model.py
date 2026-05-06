"""Train the census-income classifier and persist the model + encoders.
Also computes per-slice performance metrics and writes them to slice_output.txt.
"""
import os
import pickle

import pandas as pd
from sklearn.model_selection import train_test_split

from starter.ml.data import process_data
from starter.ml.model import (
    compute_model_metrics,
    compute_slice_metrics,
    inference,
    train_model,
)


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_PATH = os.path.join(ROOT, "data", "census_clean.csv")
MODEL_DIR = os.path.join(ROOT, "model")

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


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    data = pd.read_csv(DATA_PATH)
    train_df, test_df = train_test_split(data, test_size=0.20, random_state=42)

    X_train, y_train, encoder, lb = process_data(
        train_df, categorical_features=CAT_FEATURES, label="salary", training=True,
    )
    X_test, y_test, _, _ = process_data(
        test_df, categorical_features=CAT_FEATURES, label="salary",
        training=False, encoder=encoder, lb=lb,
    )

    model = train_model(X_train, y_train)

    preds = inference(model, X_test)
    precision, recall, fbeta = compute_model_metrics(y_test, preds)
    print(f"Test  precision={precision:.4f}  recall={recall:.4f}  F1={fbeta:.4f}")

    # Persist the artefacts the FastAPI app will load.
    with open(os.path.join(MODEL_DIR, "model.pkl"),   "wb") as f: pickle.dump(model,   f)
    with open(os.path.join(MODEL_DIR, "encoder.pkl"), "wb") as f: pickle.dump(encoder, f)
    with open(os.path.join(MODEL_DIR, "lb.pkl"),      "wb") as f: pickle.dump(lb,      f)

    # ---- Compute slice metrics on each value of every categorical feature ----
    slice_path = os.path.join(ROOT, "slice_output.txt")
    with open(slice_path, "w") as f:
        f.write(f"Overall:  precision={precision:.4f}  recall={recall:.4f}  F1={fbeta:.4f}\n\n")
        for cat in CAT_FEATURES:
            f.write(f"=== Slice metrics for feature: {cat} ===\n")
            for value in sorted(test_df[cat].unique()):
                mask = (test_df[cat] == value).values
                p, r, b = compute_slice_metrics(model, X_test, y_test, mask)
                if p is None:
                    continue
                f.write(f"  {cat}={value!r}  n={int(mask.sum())}  "
                        f"precision={p:.4f}  recall={r:.4f}  F1={b:.4f}\n")
            f.write("\n")
    print(f"Slice metrics written to {slice_path}")


if __name__ == "__main__":
    main()
