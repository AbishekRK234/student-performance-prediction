"""
Decision Tree Model
Uses GridSearchCV with StratifiedKFold to find the best combination of
max_depth, min_samples_leaf, and min_samples_split — a standard university-level
approach to hyperparameter tuning.
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)


def train_decision_tree(X_train, y_train):
    """
    Tune a Decision Tree using GridSearchCV over a small but meaningful grid.
    Optimises for weighted F1-score to account for class imbalance.
    """
    param_grid = {
        "max_depth": [3, 5, 7, 10, None],
        "min_samples_leaf": [1, 3, 5, 10],
        "min_samples_split": [2, 5, 10],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid,
        cv=cv,
        scoring="f1_weighted",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best = grid.best_estimator_
    print(f"[Decision Tree] Best params: {grid.best_params_}")
    print(f"[Decision Tree] Best CV F1: {grid.best_score_:.4f}")
    print(f"[Decision Tree] Tree depth: {best.get_depth()}, Leaves: {best.get_n_leaves()}")
    return best


def evaluate_decision_tree(model, X_test, y_test, X_train=None, y_train=None):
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
        "tree_depth": model.get_depth(),
        "n_leaves": model.get_n_leaves(),
    }

    if X_train is not None and y_train is not None:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        metrics["cv_scores"] = cv_scores.tolist()
        metrics["cv_mean"] = float(cv_scores.mean())
        metrics["cv_std"] = float(cv_scores.std())

    print(f"\n[Decision Tree] Test Accuracy: {metrics['accuracy']:.4f}")
    if "cv_mean" in metrics:
        print(f"  CV Accuracy: {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
    return metrics


def get_feature_importance(model, feature_names):
    importances = model.feature_importances_
    return dict(sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True))


def predict_decision_tree(model, scaler, input_values):
    arr = np.array(input_values).reshape(1, -1)
    arr_scaled = scaler.transform(arr)
    prediction = model.predict(arr_scaled)[0]
    probabilities = model.predict_proba(arr_scaled)[0]
    return prediction, probabilities
