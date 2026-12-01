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
URL_FEATURES = [
    "length_url", "length_hostname", "ip", "nb_dots", "nb_hyphens", "nb_at", "nb_qm",
    "nb_and", "nb_or", "nb_eq", "nb_underscore", "nb_tilde", "nb_percent", "nb_slash",
    "nb_star", "nb_colon", "nb_comma", "nb_semicolumn", "nb_dollar", "nb_space", "nb_www",
    "nb_com", "nb_dslash", "http_in_path", "https_token", "ratio_digits_url",
    "ratio_digits_host", "punycode", "port", "tld_in_path", "tld_in_subdomain",
    "abnormal_subdomain", "nb_subdomains", "prefix_suffix", "random_domain",
    "shortening_service", "path_extension", "nb_redirection", "nb_external_redirection",
    "length_words_raw", "char_repeat", "shortest_words_raw", "shortest_word_host",
    "shortest_word_path", "longest_words_raw", "longest_word_host", "longest_word_path",
    "avg_words_raw", "avg_word_host", "avg_word_path", "phish_hints", "domain_in_brand",
    "brand_in_subdomain", "brand_in_path", "suspecious_tld", "statistical_report",
]

CONTENT_FEATURES = [
    "nb_hyperlinks", "ratio_intHyperlinks", "ratio_extHyperlinks", "ratio_nullHyperlinks",
    "nb_extCSS", "ratio_intRedirection", "ratio_extRedirection", "ratio_intErrors",
    "ratio_extErrors", "login_form", "external_favicon", "links_in_tags", "submit_email",
    "ratio_intMedia", "ratio_extMedia", "sfh", "iframe", "popup_window", "safe_anchor",
    "onmouseover", "right_clic", "empty_title", "domain_in_title", "domain_with_copyright",
]

EXTERNAL_FEATURES = [
    "whois_registered_domain", "domain_registration_length", "domain_age", "web_traffic",
    "dns_record", "google_index", "page_rank",
]

FEATURE_GROUPS = {
    "URL": URL_FEATURES,
    "Content": CONTENT_FEATURES,
    "External": EXTERNAL_FEATURES,
}

# --- Experiment settings -----------------------------------------------
TEST_SIZE = 0.2
RANDOM_STATE = 42