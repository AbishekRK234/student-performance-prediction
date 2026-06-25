"""
Random Forest Model
An ensemble of 200 decision trees trained on bootstrap samples.
Key ideas (university-level):
  - Bootstrap aggregation (bagging) reduces variance
  - max_features='sqrt' introduces randomness to decorrelate trees (Breiman 2001)
  - OOB score gives a free validation estimate without a separate hold-out set
  - class_weight='balanced' handles class imbalance automatically
Random Forest typically outperforms a single Decision Tree significantly.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)


def train_random_forest(X_train, y_train):
    """
    Train a Random Forest with 200 trees.
    OOB score is computed for free using the samples not selected in each bootstrap.
    """
    model = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",       # √p features per split — Breiman's recommendation
        min_samples_leaf=2,
        min_samples_split=5,
        oob_score=True,            # Free internal validation estimate
        class_weight="balanced",   # Adjust weights inversely to class frequency
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    print(f"[Random Forest] Training complete. OOB Score: {model.oob_score_:.4f}")
    return model


def evaluate_random_forest(model, X_test, y_test, X_train=None, y_train=None):
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(
            y_test, y_pred,
            target_names=["Low (0-9)", "Medium (10-14)", "High (15-20)"],
            zero_division=0,
        ),
        "y_pred": y_pred,
        "oob_score": float(model.oob_score_),
    }

    if X_train is not None and y_train is not None:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        metrics["cv_scores"] = cv_scores.tolist()
        metrics["cv_mean"] = float(cv_scores.mean())
        metrics["cv_std"] = float(cv_scores.std())

    print(f"\n[Random Forest] Test Accuracy: {metrics['accuracy']:.4f}  "
          f"OOB: {metrics['oob_score']:.4f}")
    if "cv_mean" in metrics:
        print(f"  CV Accuracy: {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
    return metrics


def get_feature_importance(model, feature_names):
    importances = model.feature_importances_
    return dict(sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True))


def predict_random_forest(model, scaler, input_values):
    arr = np.array(input_values).reshape(1, -1)
    arr_scaled = scaler.transform(arr)
    prediction = model.predict(arr_scaled)[0]
    probabilities = model.predict_proba(arr_scaled)[0]
    return prediction, probabilities
