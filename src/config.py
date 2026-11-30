"""Central place for paths and settings, so nothing is hard-coded elsewhere."""
from pathlib import Path

# --- Paths -------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = ROOT_DIR / "models"

# --- Dataset -----------------------------------------------------------
KAGGLE_DATASET = "mdsultanulislamovi/phishing-website-detection-datasets"
DATASET_FILE = "dataset3.csv"
TARGET = "status"
DROP_COLUMNS = ["url"]  # unique text; 
LABEL_MAP = {"legitimate": 0, "phishing": 1}
CLASS_NAMES = ["Legitimate", "Phishing"]
CV_SCORING = {
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
    "F1-score": "f1",
}

# --- Experiment settings -----------------------------------------------
TEST_SIZE = 0.2
RANDOM_STATE = 42