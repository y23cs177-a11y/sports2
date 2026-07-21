from __future__ import annotations

import json

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from config import REPORTS_DIR, TRAINED_RF_PATH
from preprocessing import load_dataset, preprocess_pipeline
from train_cart import split_features_target


def train_random_forest():
    df = preprocess_pipeline(load_dataset())
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=7,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }

    joblib.dump(model, TRAINED_RF_PATH)
    with open(REPORTS_DIR / "rf_metrics.json", "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)

    return metrics


if __name__ == "__main__":
    print(json.dumps(train_random_forest(), indent=2))
