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

## How to Run

### Requirements

- Python 3.x (tested with Python 3.14)
- pip
- Git
- Internet connection for the first run (to download the dataset)

A virtual environment is recommended to keep project dependencies isolated.

### 1. Clone the repository and install dependencies

```bash
git clone https://github.com/j-tino/phishing-website-detection.git
cd phishing-website-detection

python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run all commands from the project root directory.

### 2. Run the project

There are two ways to execute the project:

**Option A – Run the full pipeline from the command line (Recommended)**

```bash
python -m src.train
```

This downloads the dataset (if needed), preprocesses the data, trains all three models, performs evaluation and cross-validation, and generates the following outputs:

- `results/metrics.csv`: Model comparison results
- `results/cv_folds.csv` and `results/cv_summary.csv`: Cross-validation scores
- `results/figures/`: Confusion matrices and feature importance plots
- `models/*.joblib`: Trained models
- `data/processed/phishing_clean.csv`: Cleaned dataset

**Option B – Step through the notebooks**

The notebooks can be executed using Jupyter Notebook or an IDE that supports Jupyter notebooks (such as VS Code with the Python and Jupyter extensions).

To use Jupyter Notebook, run:

```bash
jupyter notebook
```

Open the `notebooks/` directory and execute the notebooks in the following order:

1. `01_data_inspection.ipynb`: Explore and inspect the dataset.
2. `02_eda.ipynb`: Perform exploratory data analysis and visualizations.
3. `03_modeling.ipynb`: Train and compare the models.
4. `04_error_analysis_and_ablation.ipynb`: Analyze model errors and perform feature-group ablation. This notebook takes a few minutes to complete and generates `results/ablation.csv` and `results/figures/ablation_f1.png`.

The notebooks include previously generated outputs for reference, allowing results to be reviewed without executing them. To reproduce the results, execute the cells sequentially or use **Run All**. Existing outputs do not prevent the notebooks from being executed again. You may clear the outputs before running if you want to distinguish newly generated results.

### 3. Dataset download

The dataset is downloaded automatically using `kagglehub` during the first run and stored in `data/raw/`.

If Kaggle requests authentication, refer to the [kagglehub authentication documentation](https://github.com/Kaggle/kagglehub#authenticate).

Alternatively, download `dataset3.csv` manually from the [Kaggle dataset page](https://www.kaggle.com/datasets/mdsultanulislamovi/phishing-website-detection-datasets) and place it in `data/raw/`.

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