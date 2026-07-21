from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from config import PLOTS_DIR, REPORTS_DIR, STATIC_IMAGES_DIR, TRAINED_XGB_PATH
from preprocessing import load_dataset, preprocess_pipeline
from train_cart import split_features_target


def train_xgboost():
    df = preprocess_pipeline(load_dataset())
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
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

    joblib.dump(model, TRAINED_XGB_PATH)
    with open(REPORTS_DIR / "xgb_metrics.json", "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)

    return metrics


def build_model_comparison_figure():
    with open(REPORTS_DIR / "cart_metrics.json", "r", encoding="utf-8") as fp:
        cart = json.load(fp)
    with open(REPORTS_DIR / "rf_metrics.json", "r", encoding="utf-8") as fp:
        rf = json.load(fp)
    with open(REPORTS_DIR / "xgb_metrics.json", "r", encoding="utf-8") as fp:
        xgb = json.load(fp)

    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    rows = []
    for model_name, scores in [("CART", cart), ("Random Forest", rf), ("XGBoost", xgb)]:
        for metric in metrics:
            rows.append({"model": model_name, "metric": metric, "value": scores[metric]})
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_DIR / "model_comparison_table.csv", index=False)
    df.to_csv(REPORTS_DIR / "table4_model_comparison.csv", index=False)

    pivot = df.pivot(index="metric", columns="model", values="value")
    pivot.plot(kind="bar", figsize=(10, 5))
    plt.title("Figure 5: Model Performance Comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "figure5_model_comparison.png")
    plt.savefig(STATIC_IMAGES_DIR / "figure5_model_comparison.png")
    plt.close()


if __name__ == "__main__":
    print(json.dumps(train_xgboost(), indent=2))
    build_model_comparison_figure()
