# Project 3 – AI-Powered Predictive Maintenance for Oil & Gas Equipment

## Progress Report – 2 December 2026

### 1. Project objective
Build a machine learning model that predicts whether industrial equipment is likely to experience a failure, using the UCI AI4I 2020 Predictive Maintenance dataset.

### 2. Completed work

- [x] Set up the Python 3.11 environment.
- [x] Installed the required Python libraries.
- [x] Downloaded and stored the dataset at `data/raw/ai4i2020.csv`.
- [x] Performed exploratory data analysis (EDA).
- [x] Created `reports/eda_findings.md`.
- [x] Identified the six input features and the target variable.
- [x] Built the preprocessing pipeline in `src/features/build_features.py`.
- [x] Tested preprocessing successfully.
- [x] Created the Logistic Regression model in `src/models/logistic_regression.py`.
- [x] Trained the model using `src/models/train_model.py`.
- [x] Evaluated the model using `src/models/evaluate_model.py`.
- [x] Saved the balanced Logistic Regression model at:
  `src/models/logistic_regression_balanced.pkl`
- [x] Created `src/models/predict.py` and started implementing prediction functionality.

### 3. Dataset information

- Total records: 10,000
- Normal records: 9,661 (96.61%)
- Failure records: 339 (3.39%)
- Input features: 6
- Target: `Machine failure`

### 4. Model evaluation results

The Logistic Regression model uses `class_weight="balanced"` to help detect the minority failure class.

- Accuracy: 82.45%
- ROC-AUC: 0.907
- Failure recall: 82%
- Failure precision: 14%

Confusion matrix:

| | Predicted normal | Predicted failure |
|---|---:|---:|
| Actual normal | 1,593 | 339 |
| Actual failure | 12 | 56 |

**Important observation:** The model detects 56 out of 68 actual failures, but produces 339 false alarms. Improving precision and reducing false alarms will be an important next step.

### 5. Current project structure

Important files:

- `src/features/build_features.py`
- `src/models/logistic_regression.py`
- `src/models/train_model.py`
- `src/models/evaluate_model.py`
- `src/models/predict.py`
- `reports/eda_findings.md`

### 6. Next steps – Resume here tomorrow

**Current focus: Complete `src/models/predict.py`.**

1. Load the saved model from `src/models/logistic_regression_balanced.pkl`.
2. Load new machine measurements from a CSV file rather than creating artificial machine data.
3. Pass the new measurements to the model using `model.predict()`.
4. Display the prediction:
   - 0 = Normal operation
   - 1 = Machine failure predicted
5. Test the prediction functionality.

After completing prediction, continue with model improvement and comparison of results.

### 7. Important learning points

- The preprocessing steps are included in the saved machine learning pipeline.
- New data must contain the same six input features used during training.
- The model should not receive the failure-mode columns (TWF, HDF, PWF, OSF, RNF), because they would cause target leakage.
- Accuracy alone is not enough for this imbalanced dataset. Failure recall, precision, and false alarms are also important.

**Resume instruction:** Continue step by step from `src/models/predict.py`. Explain each concept before introducing code, and wait for confirmation after each step.