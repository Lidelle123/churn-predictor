"""
Model training: Logistic Regression, Random Forest, XGBoost.
Saves the best model and a comparison report.
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from preprocess import load_data, split

DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/telco_churn.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "../models")


def evaluate(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }


def train_all(data_path: str = DATA_PATH):
    df = load_data(data_path)
    X_train, X_test, y_train, y_test = split(df)

    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42
        ),
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        ),
    }

    results = {}
    trained = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)
        results[name] = metrics
        trained[name] = model
        print(f"{name}: accuracy={metrics['accuracy']} | f1={metrics['f1']} | auc={metrics['roc_auc']}")

    # Select best model by ROC-AUC
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = trained[best_name]
    print(f"\nBest model: {best_name} (AUC={results[best_name]['roc_auc']})")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
    joblib.dump(X_train.columns.tolist(), os.path.join(MODEL_DIR, "feature_columns.pkl"))

    with open(os.path.join(MODEL_DIR, "results.json"), "w") as f:
        json.dump({"results": results, "best": best_name}, f, indent=2)

    print(f"Model saved to {MODEL_DIR}/best_model.pkl")
    return trained, results, best_name, X_test, y_test


if __name__ == "__main__":
    train_all()
