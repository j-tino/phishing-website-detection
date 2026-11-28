"""Model definitions.

Logistic Regression and SVM are sensitive to feature scale, so each one is
wrapped in a Pipeline together with a StandardScaler. The scaler is fitted on
the training data only (no leakage) and is applied automatically at predict
time. Random Forest does not need scaling.
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config


def build_models() -> dict:
    """Return a dict of {model name: untrained estimator}."""
    return {
        "Logistic Regression": Pipeline(
            [("scaler", StandardScaler()), ("model", LogisticRegression())]
        ),
        "SVM": Pipeline([("scaler", StandardScaler()), ("model", SVC())]),
        "Random Forest": RandomForestClassifier(random_state=config.RANDOM_STATE),
    }
