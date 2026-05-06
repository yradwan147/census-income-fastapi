"""Training and inference helpers for the census-income classifier."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score


def train_model(X_train, y_train):
    """Fit a RandomForest classifier on the training set and return it."""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def compute_model_metrics(y, preds):
    """Return (precision, recall, F1) for the given predictions."""
    fbeta = fbeta_score(y, preds, beta=1, zero_division=1)
    precision = precision_score(y, preds, zero_division=1)
    recall = recall_score(y, preds, zero_division=1)
    return precision, recall, fbeta


def inference(model, X):
    """Run the model on a feature matrix and return predictions."""
    return model.predict(X)


def compute_slice_metrics(model, X, y, slice_mask):
    """Compute precision/recall/F1 on the rows selected by a boolean mask."""
    if slice_mask.sum() == 0:
        return None, None, None
    preds = inference(model, X[slice_mask])
    return compute_model_metrics(y[slice_mask], preds)
