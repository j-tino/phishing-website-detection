"""Loading the raw dataset (downloads it from Kaggle on first use)."""
import shutil
from pathlib import Path

import pandas as pd

from . import config


def download_dataset() -> Path:
    """Download the dataset with kagglehub and copy the CSV into data/raw/."""
    import kagglehub  # imported here so the rest of the package works without it

    downloaded = Path(kagglehub.dataset_download(config.KAGGLE_DATASET))
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    destination = config.RAW_DIR / config.DATASET_FILE
    shutil.copy(downloaded / config.DATASET_FILE, destination)
    return destination


def load_raw_data() -> pd.DataFrame:
    """Return the raw dataframe, downloading the CSV first if it is missing."""
    csv_path = config.RAW_DIR / config.DATASET_FILE
    if not csv_path.exists():
        print(f"{csv_path} not found. Downloading from Kaggle...")
        download_dataset()
    return pd.read_csv(csv_path)
