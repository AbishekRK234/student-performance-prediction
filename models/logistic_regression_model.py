"""
Logistic Regression Model
Uses LogisticRegressionCV to automatically select the best regularization
strength C from a candidate list via internal 5-fold cross-validation.
This is a classic technique taught at university level for avoiding overfitting.
"""

import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)


def train_logistic_regression(X_train, y_train):
    """
    Train Logistic Regression with automatic C selection via CV.
    LogisticRegressionCV internally does k-fold CV to choose the best
    regularization parameter from the Cs list.
    """
    model = LogisticRegressionCV(
        Cs=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        cv=5,
        multi_class="multinomial",
        solver="lbfgs",
        max_iter=2000,
        scoring="accuracy",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    print(f"[Logistic Regression] Training complete. Best C = {model.C_[0]:.4f}")
    return model


def evaluate_logistic_regression(model, X_test, y_test, X_train=None, y_train=None):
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
        "best_C": float(model.C_[0]),
    }

    # 5-fold CV on training data to estimate generalisation
    if X_train is not None and y_train is not None:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        metrics["cv_scores"] = cv_scores.tolist()
        metrics["cv_mean"] = float(cv_scores.mean())
        metrics["cv_std"] = float(cv_scores.std())

    print(f"\n[Logistic Regression] Test Accuracy: {metrics['accuracy']:.4f}")
    if "cv_mean" in metrics:
        print(f"  CV Accuracy: {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
    return metrics


def predict_logistic_regression(model, scaler, input_values):
    arr = np.array(input_values).reshape(1, -1)
    arr_scaled = scaler.transform(arr)
    prediction = model.predict(arr_scaled)[0]
    probabilities = model.predict_proba(arr_scaled)[0]
    return prediction, probabilities
