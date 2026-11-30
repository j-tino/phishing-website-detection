"""Run the whole pipeline: load -> clean -> split -> train -> evaluate -> save.

Usage (from the project root):
    python -m src.train
"""
import joblib
import matplotlib.pyplot as plt

from . import config
from .data import load_raw_data
from .evaluate import (
    cross_validate_models,
    evaluate_models,
    plot_confusion_matrices,
    plot_feature_importance,
    summarize_cv,
)
from .models import build_models
from .preprocess import clean_data, split_data, split_features_target
from .models import build_models
from .evaluate import evaluate_models, plot_confusion_matrices, plot_feature_importance

def train_models(models: dict, X_train, y_train) -> dict:
    """Fit every model on the training data and return them."""
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
    return models

def save_models(models: dict) -> None:
    """Save each trained model (scaler included for pipelines) to models/."""
    config.MODELS_DIR.mkdir(exist_ok=True)
    for name, model in models.items():
        filename = name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(model, config.MODELS_DIR / filename)

def main() -> None:
    for folder in (config.PROCESSED_DIR, config.FIGURES_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    
    # 1. Data
    df = clean_data(load_raw_data())
    df.to_csv(config.PROCESSED_DIR / "phishing_clean.csv", index=False)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")

    # 2. Train
    models = train_models(build_models(), X_train, y_train)
    save_models(models)

    # 3. Evaluate
    results = evaluate_models(models, X_test, y_test)
    results.round(4).to_csv(config.RESULTS_DIR / "metrics.csv", index_label="Model")
    print("\n", results.round(4))

    plot_confusion_matrices(
        models, X_test, y_test, save_path=config.FIGURES_DIR / "confusion_matrices.png"
    )
    plot_feature_importance(
        models["Random Forest"],
        X.columns,
        save_path=config.FIGURES_DIR / "feature_importance.png",
    )
    plt.close("all")

    # 4. Cross-validation (training data only; the test set stays untouched)
    folds = cross_validate_models(build_models(), X_train, y_train)
    folds.round(4).to_csv(config.RESULTS_DIR / "cv_folds.csv", index=False)
    cv_summary = summarize_cv(folds)
    cv_summary.to_csv(config.RESULTS_DIR / "cv_summary.csv", index_label="Model")
    print("\n5-fold cross-validation (mean ± std):\n", cv_summary)

    print(f"\nSaved metrics, figures and cross-validation results to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()