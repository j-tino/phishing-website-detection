"""Look at *which* test URLs the models get wrong, and what sets them apart."""
import numpy as np
import pandas as pd


def collect_predictions(models: dict, X_test, y_test) -> pd.DataFrame:
    """One row per test URL: the true label and each model's prediction."""
    preds = pd.DataFrame({"true": y_test.values}, index=y_test.index)
    for name, model in models.items():
        preds[name] = model.predict(X_test)
    return preds


def error_overlap(preds: pd.DataFrame) -> pd.DataFrame:
    """For each true class, how many URLs were misclassified by 0, 1, 2... models.

    Phishing URLs that are misclassified are misses (false negatives);
    legitimate URLs that are misclassified are false alarms (false positives).
    """
    model_cols = [c for c in preds.columns if c != "true"]
    n = len(model_cols)
    n_wrong = preds[model_cols].ne(preds["true"], axis=0).sum(axis=1)

    def label(k):
        if k == 0:
            return "No model wrong"
        if k == n:
            return f"All {n} wrong"
        return f"{k} model(s) wrong"

    rows = {}
    for true_value, name in ((1, "Phishing URLs"), (0, "Legitimate URLs")):
        counts = n_wrong[preds["true"] == true_value].value_counts()
        row = {label(k): int(counts.get(k, 0)) for k in range(n + 1)}
        row["Total"] = int(counts.sum())
        rows[name] = row
    return pd.DataFrame(rows).T


def split_by_outcome(preds: pd.DataFrame, model_name: str) -> dict:
    """Boolean masks for the four outcomes of one model (phishing = positive)."""
    true, pred = preds["true"], preds[model_name]
    return {
        "caught_phishing": (true == 1) & (pred == 1),
        "missed_phishing": (true == 1) & (pred == 0),
        "correct_legit": (true == 0) & (pred == 0),
        "false_alarm": (true == 0) & (pred == 1),
    }


def compare_groups(X, mask_a, mask_b, name_a: str, name_b: str, top_n: int = 10) -> pd.DataFrame:
    """Compare the average feature values of two groups of URLs.

    'Std. difference' is (mean of B - mean of A) divided by the feature's
    standard deviation over both groups, so features on different scales can be
    ranked together. Larger absolute values mean the two groups differ more.
    """
    a, b = X[mask_a], X[mask_b]
    spread = X[mask_a | mask_b].std().replace(0, np.nan)
    table = pd.DataFrame(
        {
            name_a: a.mean(),
            name_b: b.mean(),
            "Std. difference": (b.mean() - a.mean()) / spread,
        }
    ).dropna()
    order = table["Std. difference"].abs().sort_values(ascending=False).index
    return table.reindex(order).head(top_n)
