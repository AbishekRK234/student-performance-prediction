"""
Artificial Neural Network (Multi-Layer Perceptron)
Architecture: Input → 128 → 64 → 32 → 3-class softmax output
  - L2 regularisation (alpha) prevents overfitting
  - Early stopping monitors a held-out validation set
  - Adaptive learning rate reduces LR when training plateaus
This is a solid ANN setup for a university-level ML project.
"""

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)


def train_ann(X_train, y_train):
    """
    Train a 3-hidden-layer MLP.
    Early stopping uses 15% of training data as a validation set and stops
    if the validation score doesn't improve for 25 consecutive iterations.
    """
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=0.001,               # L2 weight decay — reduces overfitting
        batch_size="auto",
        learning_rate="adaptive",
        learning_rate_init=0.001,
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=25,
        random_state=42,
        verbose=False,
    )
    model.fit(X_train, y_train)
    print(f"[ANN] Training complete. Iterations: {model.n_iter_}  "
          f"Best val score: {model.best_validation_score_:.4f}")
    return model


def evaluate_ann(model, X_test, y_test, X_train=None, y_train=None):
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
        "n_iterations": model.n_iter_,
        "loss_curve": model.loss_curve_ if hasattr(model, "loss_curve_") else [],
    }

    if X_train is not None and y_train is not None:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        metrics["cv_scores"] = cv_scores.tolist()
        metrics["cv_mean"] = float(cv_scores.mean())
        metrics["cv_std"] = float(cv_scores.std())

    print(f"\n[ANN] Test Accuracy: {metrics['accuracy']:.4f}")
    if "cv_mean" in metrics:
        print(f"  CV Accuracy: {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
    return metrics


def predict_ann(model, scaler, input_values):
    arr = np.array(input_values).reshape(1, -1)
    arr_scaled = scaler.transform(arr)
    prediction = model.predict(arr_scaled)[0]
    probabilities = model.predict_proba(arr_scaled)[0]
    return prediction, probabilities
