"""Feature-group ablation: retrain the models with groups of features removed.

The 87 features come in three groups:
  - URL-based (56):     structure and syntax of the URL itself
  - Content-based (24): the HTML content of the web page
  - External (7):       looked up from outside services (WHOIS, DNS, Google, page rank, traffic)
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from . import config
from .evaluate import compute_metrics
from .models import build_models

def check_groups(columns) -> None:
    """Make sure the three groups cover every column exactly once."""
    grouped = config.URL_FEATURES + config.CONTENT_FEATURES + config.EXTERNAL_FEATURES
    if len(grouped) != len(set(grouped)):
        raise ValueError("A feature appears in more than one group.")
    not_grouped = set(columns) - set(grouped)
    not_in_data = set(grouped) - set(columns)
    if not_grouped or not_in_data:
        raise ValueError(
            f"Feature groups do not match the data. "
            f"Columns without a group: {sorted(not_grouped)}. "
            f"Grouped features missing from the data: {sorted(not_in_data)}."
        )


def build_feature_sets(columns) -> dict:
    """The feature sets to compare: all, each group alone, and each group removed."""
    check_groups(columns)
    return {
        "All features": list(columns),
        "URL only": config.URL_FEATURES,
        "Content only": config.CONTENT_FEATURES,
        "External only": config.EXTERNAL_FEATURES,
        "Without URL": config.CONTENT_FEATURES + config.EXTERNAL_FEATURES,
        "Without content": config.URL_FEATURES + config.EXTERNAL_FEATURES,
        "Without external": config.URL_FEATURES + config.CONTENT_FEATURES,
    }


def run_ablation(X_train, X_test, y_train, y_test, cv_folds: int = 5) -> pd.DataFrame:
    """Train every model on every feature set; one row per (feature set, model).

    Columns: number of features, cross-validated accuracy on the training data
    (mean and std, skipped if cv_folds=0) and test-set accuracy, recall and F1.
    """
    cv = None
    if cv_folds:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config.RANDOM_STATE)

    rows = []
    for set_name, cols in build_feature_sets(X_train.columns).items():
        for model_name, model in build_models().items():
            print(f"{set_name:<18} | {model_name}")
            row = {"Feature set": set_name, "Model": model_name, "Features": len(cols)}
            if cv is not None:
                scores = cross_val_score(model, X_train[cols], y_train, cv=cv, scoring="accuracy")
                row["CV accuracy"] = scores.mean()
                row["CV std"] = scores.std(ddof=1)
            model.fit(X_train[cols], y_train)
            metrics = compute_metrics(y_test, model.predict(X_test[cols]))
            row["Test accuracy"] = metrics["Accuracy"]
            row["Test recall"] = metrics["Recall"]
            row["Test F1"] = metrics["F1-score"]
            rows.append(row)
    return pd.DataFrame(rows)


def plot_ablation(results: pd.DataFrame, metric: str = "Test F1", save_path=None):
    """Grouped bar chart: one group of bars per feature set, one bar per model."""
    table = results.pivot(index="Feature set", columns="Model", values=metric)
    table = table.reindex(results["Feature set"].unique())[list(results["Model"].unique())]

    fig, ax = plt.subplots(figsize=(10, 5))
    table.plot.bar(ax=ax, width=0.8)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel(f"{metric} (axis starts at 0.5)")
    ax.set_xlabel("")
    ax.set_title(f"Feature-group ablation: {metric}")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(title="Model", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
