"""
data_loader.py
Handles loading, combining, and preprocessing the student performance datasets.
Uses an expanded feature set (15 features) for better model accuracy.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_and_combine_data(data_dir="data"):
    """Load student-mat.csv and student-por.csv and combine them."""
    mat_path = os.path.join(data_dir, "student-mat.csv")
    por_path = os.path.join(data_dir, "student-por.csv")

    df_mat = pd.read_csv(mat_path, sep=";")
    df_por = pd.read_csv(por_path, sep=";")

    df_mat["subject"] = "Math"
    df_por["subject"] = "Portuguese"

    df_combined = pd.concat([df_mat, df_por], ignore_index=True)
    print(f"[INFO] Loaded Math: {len(df_mat)} rows, Portuguese: {len(df_por)} rows")
    print(f"[INFO] Combined: {len(df_combined)} rows, {len(df_combined.columns)} columns")
    return df_combined


def classify_grade(g3):
    """Map G3 numeric score to a 3-class label."""
    if g3 <= 9:
        return 0   # Low
    elif g3 <= 14:
        return 1   # Medium
    else:
        return 2   # High


GRADE_LABELS = {0: "Low (0-9)", 1: "Medium (10-14)", 2: "High (15-20)"}

# Expanded feature set — these are all numeric in the UCI dataset
DEFAULT_FEATURES = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "Dalc", "health",
    "absences", "G1", "G2",
]


def preprocess_data(df, features=None, target="G3"):
    """
    Preprocess the dataset:
      - Select the feature columns
      - Encode any object-dtype columns that end up in the feature list
      - Build a 3-class target from G3
      - Stratified 80/20 train-test split
      - StandardScaler fitted on training data only
    """
    df = df.copy()

    if features is None:
        features = DEFAULT_FEATURES.copy()

    # Encode object columns if any are in the feature list
    label_encoders = {}
    for col in features:
        if col in df.columns and df[col].dtype == "object":
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le

    # Invert absences: higher value now means fewer absences (better attendance)
    if "absences" in df.columns:
        df["absences"] = df["absences"].max() - df["absences"]

    # Target
    df["performance"] = df[target].apply(classify_grade)

    # Drop rows with missing values in selected columns
    df = df.dropna(subset=features + ["performance"])

    X = df[features].values.astype(np.float64)
    y = df["performance"].values

    # Stratified split preserves class proportions in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    class_dist = {int(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))}
    print(f"[INFO] Features ({len(features)}): {features}")
    print(f"[INFO] Train: {len(X_train)}, Test: {len(X_test)}")
    print(f"[INFO] Class distribution (train): {class_dist}")

    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_names": features,
        "label_encoders": label_encoders,
        "df": df,
        "class_distribution": class_dist,
    }
