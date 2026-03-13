"""
Data preprocessing pipeline for churn prediction.
Handles encoding, type coercion, and train/test splitting.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


BINARY_COLS = ["tech_support", "online_security", "senior_citizen"]
CATEGORICAL_COLS = ["contract_type", "payment_method", "internet_service"]
NUMERIC_COLS = ["tenure", "monthly_charges", "total_charges", "num_products"]
TARGET = "churn"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
    df["total_charges"] = df["total_charges"].fillna(df["total_charges"].median())
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Binary yes/no columns
    for col in ["tech_support", "online_security"]:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0}).fillna(0).astype(int)

    # senior_citizen is already 0/1 in this dataset
    if "senior_citizen" in df.columns:
        df["senior_citizen"] = df["senior_citizen"].astype(int)

    # One-hot encode categoricals
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=False)

    # Encode target
    if TARGET in df.columns:
        df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0}).astype(int)

    return df


def get_feature_matrix(df: pd.DataFrame):
    drop_cols = [TARGET, "customer_id"] if "customer_id" in df.columns else [TARGET]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df[TARGET]
    return X, y


def split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    df_encoded = encode_features(df)
    X, y = get_feature_matrix(df_encoded)
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
