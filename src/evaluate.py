"""Metrics and plots."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from . import config


def compute_metrics(y_true, y_pred) -> dict:
    """Accuracy, precision, recall and F1 (phishing = positive class)."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1-score": f1_score(y_true, y_pred),
    }


def evaluate_models(models: dict, X_test, y_test) -> pd.DataFrame:
    """Evaluate every trained model on the test set; one row per model."""
    rows = {name: compute_metrics(y_test, m.predict(X_test)) for name, m in models.items()}
    return pd.DataFrame(rows).T


def plot_confusion_matrices(models: dict, X_test, y_test, save_path=None):
    """One confusion matrix per model, side by side."""
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4))
    for ax, (name, model) in zip(np.atleast_1d(axes), models.items()):
        ConfusionMatrixDisplay.from_estimator(
            model,
            X_test,
            y_test,
            display_labels=config.CLASS_NAMES,
            cmap="Blues",
            colorbar=False,
            ax=ax,
        )
        ax.set_title(name)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_feature_importance(rf_model, feature_names, top_n: int = 15, save_path=None):
    """Horizontal bar chart of the top-N Random Forest feature importances."""
    importances = (
        pd.Series(rf_model.feature_importances_, index=feature_names)
        .sort_values(ascending=False)
        .head(top_n)
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    importances.plot.barh(ax=ax, color="steelblue")
    ax.set_title(f"Top {top_n} features (Random Forest)")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
