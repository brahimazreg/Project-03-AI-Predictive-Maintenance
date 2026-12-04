![AI Predictive Maintenance](assets/predictive_maintenance_readme_banner.png)

# AI-Powered Predictive Maintenance for Oil & Gas Equipment

An end-to-end machine learning and MLOps project that predicts potential industrial equipment failures using operating-condition data.

The project combines machine learning, model evaluation, MLflow experiment tracking, model registry, prediction logging, and an interactive Streamlit monitoring dashboard.

The objective is to support predictive maintenance, reduce unexpected downtime, and improve equipment reliability.

## Live Application

**Streamlit Application:**  
https://project-03-ai-predictive-maintenance-7zsv4nd5fsbk2mrptqff7a.streamlit.app/

The application provides:
- Project overview and dataset information.
- Interactive machine failure predictions.
- Failure probability estimates.
- Maintenance recommendations.
- Prediction monitoring dashboard.

## Project Overview

Unexpected equipment failures can lead to production interruptions, maintenance costs, and operational risks in industrial environments.

This project explores how machine learning can help identify potential equipment failures using machine operating conditions.

Using the **AI4I 2020 Predictive Maintenance Dataset**, three classification algorithms were trained and evaluated:

- Logistic Regression
- Random Forest
- XGBoost

XGBoost was selected as the application model based on its overall evaluation results.

The project was subsequently extended with MLOps capabilities using MLflow and a prediction monitoring system.

## Dataset

**Source:** [AI4I 2020 Predictive Maintenance Dataset – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

| Description              | Value  |
|--------------------------|------- |
| Total records            | 10,000 |
| Normal operating records | 9,661  |
| Failure records          | 339    |
| Failure rate             | 3.39%  |

### Input Features

The following six features are used for prediction:

| Feature                     | Description                    |
|-----------------------------|--------------------------------|
| Type                        | Product quality type (L, M, H) |
| Air temperature [K]         | Ambient air temperature        |
| Process temperature [K]     | Machine process temperature    |
| Rotational speed [rpm]      | Rotational speed               |
| Torque [Nm]                 | Machine torque                 |
| Tool wear [min]             | Accumulated tool wear          |

The target variable is `Machine failure`.

Failure-mode columns are excluded from the input features to prevent target leakage.

## Exploratory Data Analysis

Exploratory analysis was conducted to understand:

- Class imbalance.
- Feature distributions.
- Relationships between operating conditions and machine failure.
- Potential patterns associated with equipment failures.

Detailed findings are available in `reports/eda_findings.md`.

## Machine Learning Models

Three classification models were developed and compared.

### Model Comparison

| Metric           | Logistic Regression | Random Forest | XGBoost (200 trees) |
|------------------|---------------------|---------------|---------------------|
| Accuracy         | 82.45%              | 97.95%        | **98.30%**          |
| ROC-AUC          | 0.9070              | 0.9612        | **0.9693**          |
| PR-AUC           | 0.3818              | 0.7551        | **0.8220**          |
| Failure Precision| 14.18%              | 72.13%        | **74.29%**          |
| Failure Recall   | **82.35%**          | 64.71%        | 76.47%              |
| Failure F1-score | 24.19%              | 68.22%        | **75.36%**          |

### Model Selection

XGBoost achieved the highest overall failure F1-score and the strongest ROC-AUC and PR-AUC among the evaluated models.

Logistic Regression achieved the highest failure recall, while Random Forest provided a useful alternative.

XGBoost was selected as the application model.

Further probability calibration and decision-threshold optimization are recommended before real-world deployment.

## MLOps with MLflow

MLflow was integrated to track model training experiments, evaluation metrics, parameters, and model artifacts.

### Experiment Tracking

The experiment is named:

`Predictive_Maintenance_XGBoost`

The training process records:

**Parameters**
- Number of estimators.
- Random state.
- Class imbalance parameter (`scale_pos_weight`).
- Evaluation metric.
- Training and testing dataset sizes.

**Metrics**
- Accuracy.
- ROC-AUC.
- PR-AUC for machine failure.
- Failure precision.
- Failure recall.
- Failure F1-score.

Classification reports and trained model artifacts are also logged.

### Experiment Comparison

Two XGBoost configurations were evaluated:

| Metric             | 200 Trees | 300 Trees |
|--------------------|-----------|-----------|
| Accuracy           | 98.30%    | 98.40%    |
| ROC-AUC            | 0.9693    | 0.9685    |
| PR-AUC             | 0.8220    | 0.8233    |
| Failure Precision  | 74.29%    | 76.47%    |
| Failure Recall     | 76.47%    | 76.47%    |
| Failure F1-score   | 75.36%    | 76.47%    |

The 300-tree experiment showed a small improvement in several metrics on the same test split.

However, this result requires further validation before replacing the application model.

### MLflow Model Registry

The project uses the MLflow Model Registry to manage model versions.

Current registry information:

- Registered model: `PredictiveMaintenanceModel`
- Version: `1`
- Status: `READY`
- Configuration: 300 estimators
- Role: Candidate model

The 300-tree model remains a candidate and has not been promoted to replace the application model.

The Streamlit application continues to use the existing 200-tree XGBoost model.

### Launching the MLflow Dashboard

After installing project dependencies, run:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open:

```text
http://127.0.0.1:5000
```

The MLflow interface provides access to experiment runs, parameters, metrics, and registered models.

**Note:** MLflow tracking data and artifacts are currently stored locally in `mlflow.db` and `mlruns/`. They are excluded from Git.

## Prediction Monitoring

A prediction logging system was implemented to record model predictions.

Each prediction records:

- Timestamp.
- Machine operating conditions.
- Predicted failure class.
- Failure probability.
- Model filename.

Prediction records are stored locally in:

```text
data/monitoring/prediction_logs.csv
```

The logging functionality is implemented in:

```text
src/monitoring/prediction_logger.py
```

### Streamlit Monitoring Dashboard

The Streamlit application includes a dedicated Monitoring page.

The dashboard displays:

- Total predictions.
- Normal predictions.
- Failure predictions.
- Average failure probability.
- Failure probability over time.
- Prediction distribution.
- Recent prediction records.

This provides an initial way to observe model predictions and their distribution.

**Monitoring limitation:** The current implementation uses local CSV storage. Prediction logs are not persistent production monitoring data, and predicted failures are not confirmed real-world failures. Actual model performance monitoring requires collecting equipment outcomes and comparing them with predictions.

Persistent storage and data drift monitoring can be introduced in future improvements.

## Technology Stack

| Category             | Technologies         |
|----------------------|----------------------|
| Programming Language | Python 3.11          |
| Data Processing      | Pandas, NumPy        |
| Machine Learning     | Scikit-learn, XGBoost|
| Data Visualization   | Matplotlib, Seaborn  |
| Experiment Tracking  | MLflow               |
| Model Registry       | MLflow Model Registry|
| Application          | Streamlit            |
| Testing              | Pytest               |
| Dependency Management| uv                   |
| Version Control      | Git and GitHub       |

## Project Structure

```text
Project-03-AI-Predictive-Maintenance/
│
├── assets/
│   └── predictive_maintenance_logo.png
│
├── data/
│   ├── raw/
│   │   └── ai4i2020.csv
│   └── monitoring/
│       └── prediction_logs.csv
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
│   │
│   ├── data/
│   │
│   ├── features/
│   │   └── build_features.py
│   │
│   ├── monitoring/
│   │   └── prediction_logger.py
│   │
│   └── models/
│       ├── predict.py
│       ├── logistic_regression.py
│       ├── random_forest.py
│       ├── xgboost_model.py
│       ├── train_model.py
│       ├── train_random_forest.py
│       ├── train_xgboost.py
│       ├── compare_models.py
│       ├── evaluate_model.py
│       └── Xgboost__balanced.pkl
│
├── tests/
│   ├── test_preprocessing.py
│   └── test_prediction.py
│
├── .gitignore
├── LICENSE
├── README.md
├── progress.md
├── pyproject.toml
└── uv.lock
```

*Note: MLflow tracking databases, generated artifacts, and local monitoring logs are runtime files and are excluded from Git. The trained XGBoost model shown above is currently tracked in the repository.*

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

Run:

```bash
uv run python -m src.models.train_xgboost
```

The training process saves the model to:

```text
src/models/Xgboost__balanced.pkl
```

It also logs the training experiment to MLflow.

### 4. Launch the Streamlit application

```bash
uv run streamlit run src/app/streamlit_app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

### 5. Launch MLflow

In a separate terminal, from the project root:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open:

```text
http://127.0.0.1:5000
```

## Running Tests

Run the automated tests with:

```bash
uv run pytest -v
```

The current test suite checks:

- Feature preprocessing.
- Prediction function behavior.

Latest verified result:

```text
2 passed
```




## Author

**Brahim Azreg**

