"""
app.py — Flask web application for the Student Performance Predictor.
Run:   python app.py
Open:  http://127.0.0.1:5000
"""

import io
import base64

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — must be before pyplot import
import matplotlib.pyplot as plt
import seaborn as sns
from flask import Flask, jsonify, render_template, request

from data_loader import (
    DEFAULT_FEATURES,
    GRADE_LABELS,
    load_and_combine_data,
    preprocess_data,
)
from models.ann_model import evaluate_ann, predict_ann, train_ann
from models.decision_tree_model import evaluate_decision_tree, predict_decision_tree, train_decision_tree
from models.logistic_regression_model import evaluate_logistic_regression, predict_logistic_regression, train_logistic_regression
from models.random_forest_model import evaluate_random_forest, predict_random_forest, train_random_forest

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Global app state  (fine for a single-user PBL demo)
# ---------------------------------------------------------------------------
_state: dict = {
    "data": None,
    "models": {},
    "metrics": {},
}

MODEL_CONFIG = {
    "logistic_regression": {
        "label": "Logistic Regression",
        "train": train_logistic_regression,
        "evaluate": evaluate_logistic_regression,
        "predict": predict_logistic_regression,
    },
    "decision_tree": {
        "label": "Decision Tree",
        "train": train_decision_tree,
        "evaluate": evaluate_decision_tree,
        "predict": predict_decision_tree,
    },
    "ann": {
        "label": "Neural Network (ANN)",
        "train": train_ann,
        "evaluate": evaluate_ann,
        "predict": predict_ann,
    },
    "random_forest": {
        "label": "Random Forest",
        "train": train_random_forest,
        "evaluate": evaluate_random_forest,
        "predict": predict_random_forest,
    },
}


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------
def fig_to_b64(fig) -> str:
    """Render matplotlib figure → base-64 PNG string, then close figure."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded


def make_cm_plot(cm, title: str) -> str:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["Low", "Medium", "High"],
        yticklabels=["Low", "Medium", "High"],
        linewidths=0.5,
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    return fig_to_b64(fig)


def make_fi_plot(model, feature_names: list, title: str) -> str:
    importances = model.feature_importances_
    idx = np.argsort(importances)
    norm = importances.max() + 1e-9
    colors = plt.cm.RdYlGn(importances[idx] / norm)
    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.barh([feature_names[i] for i in idx], importances[idx], color=colors)
    ax.set_xlabel("Feature Importance (mean impurity decrease)", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xlim(0, importances.max() * 1.28)
    return fig_to_b64(fig)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/train", methods=["POST"])
def train():
    df = load_and_combine_data("data")
    data = preprocess_data(df)
    _state["data"] = data
    _state["models"] = {}
    _state["metrics"] = {}

    results: dict = {}
    cm_plots: dict = {}
    fi_plots: dict = {}

    for key, cfg in MODEL_CONFIG.items():
        model = cfg["train"](data["X_train"], data["y_train"])
        metrics = cfg["evaluate"](
            model, data["X_test"], data["y_test"],
            X_train=data["X_train"], y_train=data["y_train"],
        )
        _state["models"][key] = model
        _state["metrics"][key] = metrics

        results[key] = {
            "label": cfg["label"],
            "accuracy":  round(metrics["accuracy"],  4),
            "precision": round(metrics["precision"], 4),
            "recall":    round(metrics["recall"],    4),
            "f1_score":  round(metrics["f1_score"],  4),
            "cv_mean":   round(metrics.get("cv_mean", 0), 4),
            "cv_std":    round(metrics.get("cv_std",  0), 4),
            "classification_report": metrics["classification_report"],
            "confusion_matrix": metrics["confusion_matrix"].tolist(),
            # model-specific extras
            "oob_score":    metrics.get("oob_score"),
            "best_C":       metrics.get("best_C"),
            "n_iterations": metrics.get("n_iterations"),
        }

        cm_plots[key] = make_cm_plot(
            metrics["confusion_matrix"], f"Confusion Matrix — {cfg['label']}"
        )
        if hasattr(model, "feature_importances_"):
            fi_plots[key] = make_fi_plot(
                model, data["feature_names"], f"Feature Importance — {cfg['label']}"
            )

    # ── Model comparison grouped bar chart ──────────────────────────────────
    keys = list(MODEL_CONFIG.keys())
    x = np.arange(len(keys))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - w, [results[k]["accuracy"]  for k in keys], w, label="Test Accuracy",     color="#4C72B0")
    b2 = ax.bar(x,     [results[k]["f1_score"]   for k in keys], w, label="Test F1-Score",     color="#DD8452")
    b3 = ax.bar(x + w, [results[k]["cv_mean"]    for k in keys], w, label="5-Fold CV Accuracy", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_CONFIG[k]["label"] for k in keys], rotation=12, ha="right")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison", fontsize=13, fontweight="bold")
    ax.legend()
    for bars in (b1, b2, b3):
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7.5)
    comparison_plot = fig_to_b64(fig)

    # ── ANN loss curve ───────────────────────────────────────────────────────
    ann_loss_plot = None
    ann_curve = _state["metrics"].get("ann", {}).get("loss_curve", [])
    if ann_curve:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(ann_curve, color="#4C72B0", linewidth=2)
        ax.set_xlabel("Training Iteration")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.set_title("ANN Training Loss Curve", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ann_loss_plot = fig_to_b64(fig)

    return jsonify({
        "results":          results,
        "cm_plots":         cm_plots,
        "fi_plots":         fi_plots,
        "comparison_plot":  comparison_plot,
        "ann_loss_plot":    ann_loss_plot,
        "feature_names":    data["feature_names"],
        "dataset_info": {
            "train_size":  int(len(data["X_train"])),
            "test_size":   int(len(data["X_test"])),
            "n_features":  len(data["feature_names"]),
            "class_distribution": {
                GRADE_LABELS[k]: int(v)
                for k, v in data["class_distribution"].items()
            },
        },
    })


@app.route("/predict", methods=["POST"])
def predict():
    if not _state["models"]:
        return jsonify({"error": "Please train the models first."}), 400

    body = request.get_json()
    model_key    = body.get("model", "random_forest")
    input_values = body.get("features", [])

    if not input_values:
        return jsonify({"error": "No feature values provided."}), 400
    if model_key not in _state["models"]:
        return jsonify({"error": f"Unknown model: {model_key}"}), 400

    model      = _state["models"][model_key]
    scaler     = _state["data"]["scaler"]
    predict_fn = MODEL_CONFIG[model_key]["predict"]

    try:
        prediction, probabilities = predict_fn(model, scaler, input_values)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    # ── Probability bar chart ────────────────────────────────────────────────
    class_labels = ["Low (0-9)", "Medium (10-14)", "High (15-20)"]
    bar_colors   = ["#e74c3c", "#f39c12", "#27ae60"]
    fig, ax = plt.subplots(figsize=(5, 3))
    bars = ax.barh(class_labels, probabilities, color=bar_colors)
    ax.set_xlabel("Probability")
    ax.set_title("Prediction Confidence", fontweight="bold")
    ax.set_xlim(0, 1)
    ax.bar_label(bars, fmt="%.3f", padding=4)
    prob_plot = fig_to_b64(fig)

    return jsonify({
        "prediction":    int(prediction),
        "label":         GRADE_LABELS[int(prediction)],
        "probabilities": {class_labels[i]: round(float(probabilities[i]), 4) for i in range(3)},
        "prob_plot":     prob_plot,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
