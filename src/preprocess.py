"""Cleaning, label encoding and train/test splitting."""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the raw URL column and encode the target (legitimate=0, phishing=1)."""
    df = df.drop(columns=config.DROP_COLUMNS)
    df[config.TARGET] = df[config.TARGET].map(config.LABEL_MAP)
    if df[config.TARGET].isnull().any():
        raise ValueError(
            f"Unexpected values in '{config.TARGET}'. "
            f"Expected only: {list(config.LABEL_MAP)}"
        )
    return df


def split_features_target(df: pd.DataFrame):
    """Separate the feature matrix X from the target vector y."""
    X = df.drop(columns=config.TARGET)
    y = df[config.TARGET]
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series):
    """Stratified 80/20 train/test split (keeps the class balance in both sets)."""
    return train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )