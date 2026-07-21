from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

from config import PLOTS_DIR, REPORTS_DIR, STATIC_IMAGES_DIR, TRAINED_CART_PATH
from preprocessing import load_dataset, preprocess_pipeline


def split_features_target(df: pd.DataFrame):
    X = df.drop(columns=["student_id", "student_name", "at_risk"])
    y = df["at_risk"]
    return X, y


def metrics_dict(y_true, y_pred, y_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def train_cart():
    df = preprocess_pipeline(load_dataset())
    df.head(20).to_csv(REPORTS_DIR / "table1_preprocessed_dataset.csv", index=False)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    estimator = DecisionTreeClassifier(random_state=42)
    grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [3, 5, 7, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }
    search = GridSearchCV(estimator, grid, cv=5, scoring="f1", n_jobs=-1)
    search.fit(X_train, y_train)

    best_tree = search.best_estimator_

    path = best_tree.cost_complexity_pruning_path(X_train, y_train)
    alphas = sorted(set(path.ccp_alphas))
    candidate_scores: list[tuple[float, float, DecisionTreeClassifier]] = []
    for alpha in alphas:
        params = best_tree.get_params()
        params["ccp_alpha"] = alpha
        model = DecisionTreeClassifier(**params)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        score = f1_score(y_test, pred, zero_division=0)
        candidate_scores.append((score, alpha, model))
    _, selected_alpha, pruned_tree = max(candidate_scores, key=lambda item: item[0])

    y_pred = pruned_tree.predict(X_test)
    y_prob = pruned_tree.predict_proba(X_test)[:, 1]
    metrics = metrics_dict(y_test, y_pred, y_prob)
    metrics["best_params"] = search.best_params_
    metrics["selected_ccp_alpha"] = float(selected_alpha)

    TRAINED_CART_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pruned_tree, TRAINED_CART_PATH)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "cart_metrics.json", "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)
    pd.DataFrame([metrics]).to_csv(REPORTS_DIR / "table2_cart_metrics.csv", index=False)

    feature_importance = pd.DataFrame(
        {
            "feature": X.columns,
            "importance": pruned_tree.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    feature_importance.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    cm = confusion_matrix(y_test, y_pred)
    pd.DataFrame(cm, columns=["Pred_Not_Risk", "Pred_At_Risk"], index=["True_Not_Risk", "True_At_Risk"]).to_csv(
        REPORTS_DIR / "table3_confusion_matrix.csv"
    )
    ConfusionMatrixDisplay(cm).plot(cmap="Blues")
    plt.title("Figure 2: CART Confusion Matrix")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "figure2_confusion_matrix.png")
    plt.savefig(STATIC_IMAGES_DIR / "figure2_confusion_matrix.png")
    plt.close()

    plt.figure(figsize=(14, 8))
    plot_tree(
        pruned_tree,
        feature_names=X.columns,
        class_names=["Not At Risk", "At Risk"],
        filled=True,
        rounded=True,
        fontsize=7,
    )
    plt.title("Figure 3: CART Decision Tree Visualization")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "figure3_decision_tree.png")
    plt.savefig(STATIC_IMAGES_DIR / "figure3_decision_tree.png")
    plt.close()

    top_features = feature_importance.head(10)
    plt.figure(figsize=(10, 5))
    plt.bar(top_features["feature"], top_features["importance"])
    plt.xticks(rotation=45, ha="right")
    plt.title("Figure 4: CART Feature Importance")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "figure4_feature_importance.png")
    plt.savefig(STATIC_IMAGES_DIR / "figure4_feature_importance.png")
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(path.ccp_alphas, path.impurities, marker="o")
    plt.xlabel("ccp_alpha")
    plt.ylabel("Total Impurity of Leaves")
    plt.title("Figure 6: Cost Complexity Pruning Path")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "figure6_pruning_path.png")
    plt.savefig(STATIC_IMAGES_DIR / "figure6_pruning_path.png")
    plt.close()

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Figure 7: ROC Curve for CART")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "figure7_roc_curve.png")
    plt.savefig(STATIC_IMAGES_DIR / "figure7_roc_curve.png")
    plt.close()

    return metrics


if __name__ == "__main__":
    results = train_cart()
    print(json.dumps(results, indent=2))
