# Phishing Website Detection

A machine learning project that classifies URLs as **legitimate** or **phishing** using engineered URL and webpage features. Three classifiers (Logistic Regression, SVM, Random Forest) are trained and compared.

## Dataset

- **Source:** [Phishing Website Detection Datasets](https://www.kaggle.com/datasets/mdsultanulislamovi/phishing-website-detection-datasets) on Kaggle (`dataset3.csv`)
- **Size:** 11,430 URLs, 87 numeric features plus the raw `url` and the `status` label
- **Target:** `status` (`legitimate` = 0, `phishing` = 1)
- **Balance:** perfectly balanced (5,715 per class)
- **Quality:** no missing values, no duplicate rows

Features describe the URL itself (length, number of dots, hyphens, `@`, etc.) as well as page and domain information (domain age, web traffic, DNS record, Google index, page rank).

The data is **not** stored in this repo. It downloads automatically into `data/raw/` the first time you run the code (see below). The data checks are in [`notebooks/01_data_inspection.ipynb`](notebooks/01_data_inspection.ipynb) and the visual exploration is in [`notebooks/02_eda.ipynb`](notebooks/02_eda.ipynb).

### Feature groups

The 87 features are grouped by where their information comes from. This grouping is used in the ablation (notebook 04).

| Group    | Features | What they describe |
|----------|:--------:|--------------------|
| URL      | 56       | Structure and syntax of the URL (length, special characters, subdomains, digit ratios, suspicious terms) |
| Content  | 24       | The page's HTML (hyperlinks, forms, iframes, media, title) |
| External | 7        | Lookups from outside services (WHOIS, DNS, Google index, page rank, web traffic) |

The Kaggle page does not state the dataset's origin, but its 87 features match, one-to-one, the feature list and classes in Hannousse & Yahiouche (2021). The grouping above follows that paper's classification.

## Approach

1. **Inspect and explore** the data: shape, types, class balance, missing values, duplicates, then correlations, distributions by class and outliers.
2. **Preprocess:** drop the `url` column (unique text, already summarised by the numeric features), encode the label, and make a stratified 80/20 train/test split (`random_state=42`).
3. **Scale** features with `StandardScaler` for Logistic Regression and SVM (fitted on the training set only, via a scikit-learn `Pipeline`). Random Forest uses the raw features.
4. **Train** the three models with default hyperparameters.
5. **Evaluate** on the held-out test set with accuracy, precision, recall and F1 (phishing = positive class).
6. **Cross-validate**: 5-fold stratified cross-validation on the training data to check that the model ranking is stable.
7. **Ablation & Error Analysis**: Analyse errors and run a feature-group ablation (URL / content / external) to see what the models depend on.

## Results

### Test-set results

Test set of 2,286 URLs:

| Model               | Accuracy | Precision | Recall | F1-score |
|---------------------|:--------:|:---------:|:------:|:--------:|
| Logistic Regression | 0.9361   | 0.9392    | 0.9326 | 0.9359   |
| SVM                 | 0.9541   | 0.9577    | 0.9501 | 0.9539   |
| Random Forest       | 0.9593   | 0.9549    | 0.9641 | 0.9595   |

Random Forest scores best overall and has the highest recall, which matters most here because a missed phishing site is costlier than a false alarm.

![Confusion matrices](results/figures/confusion_matrices.png)
![Feature importance](results/figures/feature_importance.png)

### Cross-validation results

5-fold stratified cross-validation on the training data (mean ± standard deviation across folds):

| Model               | Accuracy (5-fold CV) | F1-score (5-fold CV) |
|---------------------|:--------------------:|:--------------------:|
| Logistic Regression | 0.9467 ± 0.0090      | 0.9467 ± 0.0090      |
| SVM                 | 0.9572 ± 0.0071      | 0.9572 ± 0.0072      |
| Random Forest       | 0.9648 ± 0.0072      | 0.9647 ± 0.0072      |

## How to run

```bash
git clone https://github.com/j-tino/phishing-website-detection.git
cd phishing-website-detection
pip install -r requirements.txt
```

**Option A – run the full pipeline from the command line**

```bash
python -m src.train
```

This downloads the data (if needed), trains all models, and writes:
- `results/metrics.csv`: the comparison table
- `results/cv_folds.csv` and `results/cv_summary.csv`: cross-validation scores
- `results/figures/`: confusion matrices and feature importance
- `models/*.joblib`: the trained models
- `data/processed/phishing_clean.csv`: the cleaned dataset

**Option B – step through the notebooks**

1. `notebooks/01_data_inspection.ipynb`: explore the data
2. `notebooks/02_eda.ipynb`: examining and visualizing of data
3. `notebooks/03_modeling.ipynb`: train and compare the models
4. `notebooks/04_error_analysis_and_ablation.ipynb`: analyse the models' mistakes and run the feature-group ablation (takes a few minutes; writes `results/ablation.csv` and `results/figures/ablation_f1.png`)

> The Kaggle download uses `kagglehub`. If it asks for credentials, see the [kagglehub docs](https://github.com/Kaggle/kagglehub#authenticate). Alternatively, download `dataset3.csv` manually and place it in `data/raw/`.

## Project structure

```
phishing-website-detection/
├── README.md
├── LICENSE
├── requirements.txt
├── data/
│   ├── raw/             # original CSV (downloaded, not tracked by git)
│   └── processed/       # cleaned data (generated)
├── notebooks/
│   ├── 01_data_inspection.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_error_analysis_and_ablation.ipynb
├── src/
│   ├── ablation.py         # feature-group ablation (retrain with groups removed)
│   ├── config.py           # paths and settings
│   ├── data.py             # load / download the dataset
│   ├── error_analysis.py   # error analysis (which URLs are misclassified, and why)
│   ├── evaluate.py         # metrics and plots
│   ├── models.py           # model definitions (with scaling pipelines)
│   ├── preprocess.py       # cleaning, label encoding, train/test split
│   └── train.py            # runs the whole pipeline
├── models/                 # saved models (generated)
└── results/
    ├── metrics.csv      # generated
    ├── cv_folds.csv     # generated
    ├── cv_summary.csv   # generated
    ├── ablation.csv     # generated by notebook 04
    └── figures/         # generated
```

## Limitations and future work

- Models use **default hyperparameters**. A next step is tuning (e.g. `GridSearchCV`).
- Many features rely on **external lookups** (domain age, web traffic, page rank, Google index). The ablation in notebook 04 measures how much the models depend on them, but a real-time detector would still need to fetch these values, or use a model trained without them.
- Try other models (Gradient Boosting, XGBoost) and add a `predict.py` that classifies a new URL.
- Add ROC curves and a precision–recall analysis.

## Tools

Python, pandas, scikit-learn, matplotlib, Jupyter.

## References

Hannousse, A., & Yahiouche, S. (2021). Towards benchmark datasets for machine learning based website phishing detection: An experimental study. *Engineering Applications of Artificial Intelligence, 104*, 104347. https://doi.org/10.1016/j.engappai.2021.104347