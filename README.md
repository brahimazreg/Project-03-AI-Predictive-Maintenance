![AI Predictive Maintenance](assets/predictive_maintenance_readme_banner.png)
# AI-Powered Predictive Maintenance for Oil & Gas Equipment

A machine learning project that predicts potential industrial equipment failures using operating-condition data. The goal is to support predictive maintenance, reduce unexpected downtime, and improve equipment reliability.

## Project Overview

Unexpected equipment failures can lead to production interruptions, maintenance costs, and operational risks in industrial environments.

This project explores how machine learning can help identify potential equipment failures before they occur.

Using the **AI4I 2020 Predictive Maintenance Dataset**, three classification algorithms were trained and evaluated:

- Logistic Regression
- Random Forest
- XGBoost

An interactive Streamlit application allows users to enter machine operating conditions and receive a predicted failure outcome.

## Application Preview

The Streamlit application provides:

- A project overview and dataset statistics
- A machine prediction page
- Input fields for operating conditions
- Predicted failure probability
- A maintenance recommendation when a failure is predicted

## Dataset

**Source:** [AI4I 2020 Predictive Maintenance Dataset — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

Dataset characteristics:

| Description | Value |
|---|---:|
| Total records | 10,000 |
| Normal operating records | 9,661 |
| Failure records | 339 |
| Failure rate | 3.39% |

### Input Features

The following six features are used for prediction:

| Feature | Description |
|---|---|
| Type | Product quality type (L, M, H) |
| Air temperature [K] | Ambient air temperature |
| Process temperature [K] | Machine process temperature |
| Rotational speed [rpm] | Rotational speed |
| Torque [Nm] | Machine torque |
| Tool wear [min] | Accumulated tool wear |

The target variable is `Machine failure`.

Failure-mode columns are excluded from the input features to prevent target leakage.

## Exploratory Data Analysis

Exploratory analysis was conducted to understand:

- Class imbalance
- Feature distributions
- Relationships between operating conditions and machine failure
- Potential patterns associated with equipment failures

Detailed findings are available in `reports/eda_findings.md`.

## Machine Learning Models

Three classification models were developed and compared.

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Accuracy | 82.45% | 97.95% | **98.30%** |
| ROC-AUC | 0.9070 | 0.9612 | **0.9693** |
| PR-AUC | 0.3818 | 0.7551 | **0.8220** |
| Failure Precision | 14.18% | 72.13% | **74.29%** |
| Failure Recall | **82.35%** | 64.71% | 76.47% |
| Failure F1-score | 24.19% | 68.22% | **75.36%** |

### Model Selection

XGBoost achieved the highest overall failure F1-score and the strongest ROC-AUC and PR-AUC among the evaluated models.

Logistic Regression achieved the highest failure recall, while Random Forest provided a useful alternative with fewer false-positive predictions.

XGBoost was selected as the current application model.

Further probability calibration and decision-threshold optimization are recommended before real-world deployment.

## Technology Stack

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Streamlit
- Pytest
- uv for Python dependency management

## Project Structure

```text
Project-03-AI-Predictive-Maintenance/
│
├── data/
│   └── raw/
│       └── ai4i2020.csv
│
├── notebooks/
│   └── 01_exploratory_data_analysis.py
│
├── reports/
│   ├── eda_findings.md
│   └── model_comparison.md
│
├── src/
│   ├── app/
│   │   └── streamlit_app.py
│   ├── data/
│   ├── features/
│   │   └── build_features.py
│   └── models/
│       ├── predict.py
│       ├── logistic_regression.py
│       ├── random_forest.py
│       ├── xgboost_model.py
│       ├── train_model.py
│       ├── train_random_forest.py
│       ├── train_xgboost.py
│       └── compare_models.py
│
├── tests/
│   ├── test_preprocessing.py
│   └── test_prediction.py
│
├── .gitignore
├── LICENSE
├── pyproject.toml
├── README.md
└── uv.lock
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/brahimazreg/Project-03-AI-Predictive-Maintenance.git
cd Project-03-AI-Predictive-Maintenance
```

### 2. Install dependencies

Install [uv](https://docs.astral.sh/uv/) if it is not already installed.

Then run:

```bash
uv sync
```

### 3. Train the XGBoost model

The trained model files are excluded from Git. Generate the model locally by running:

```bash
uv run python -m src.models.train_xgboost
```

The application expects the resulting model at:

```text
src/models/Xgboost__balanced.pkl
```

### 4. Launch the Streamlit application

```bash
uv run streamlit run src/app/streamlit_app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## Running Tests

Run the automated tests with:

```bash
uv run pytest -v
```

The current test suite checks:

- Feature preprocessing
- Prediction function behavior

## Limitations and Future Improvements

Potential future improvements include:

- Hyperparameter optimization
- Probability calibration
- Classification threshold optimization
- Additional model evaluation
- Model explainability using SHAP
- Improved monitoring and maintenance recommendations
- Deployment to a cloud environment

**Important:** This project is an educational machine learning prototype. Predictions are decision-support estimates and should not replace professional engineering inspections or established maintenance procedures.

## Author

**Brahim Azreg**

GitHub: [@brahimazreg](https://github.com/brahimazreg)