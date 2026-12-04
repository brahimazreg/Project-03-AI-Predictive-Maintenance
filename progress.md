# Project 03 – AI Predictive Maintenance for Oil & Gas Equipment

## Daily Progress Report – December 4, 2026

### 1. MLOps Upgrade

Started upgrading the existing predictive maintenance project with MLOps capabilities while preserving the original model and deployed Streamlit application.

**MLflow Experiment Tracking**
- Installed MLflow 3.18.0 using `uv`.
- Configured MLflow with a local SQLite tracking database.
- Created the experiment `Predictive_Maintenance_XGBoost`.
- Logged model parameters, training metrics, and classification reports.
- Compared XGBoost experiments using 200 and 300 estimators.
- Logged trained models in MLflow.

**MLflow Model Registry**
- Created the registered model `PredictiveMaintenanceModel`.
- Successfully registered version 1 (300-tree XGBoost candidate).
- Verified that version 1 has status `READY`.
- Kept the original 200-tree model for the existing deployed application.
- No production model promotion has been performed.

### 2. Prediction Monitoring

Implemented an initial prediction monitoring system.

Created:
`src/monitoring/prediction_logger.py`

Features:
- Records prediction timestamps in UTC.
- Stores machine input measurements.
- Records predicted machine failure class.
- Stores failure probability.
- Records the model filename.
- Automatically creates the monitoring directory and CSV file.

Monitoring log:
`data/monitoring/prediction_logs.csv`

### 3. Streamlit Monitoring Dashboard

Updated:
`src/app/streamlit_app.py`

Added a Monitoring page displaying:
- Total predictions.
- Normal predictions.
- Failure predictions.
- Average failure probability.
- Failure probability over time.
- Prediction distribution.
- Recent prediction records.

Successfully tested the dashboard locally with four prediction records.

**Important:** Recorded predictions are model outputs, not confirmed real-world machine failures.

### 4. Testing

Executed:

`uv run pytest -v`

Result:
- `tests/test_prediction.py` – PASSED
- `tests/test_preprocessing.py` – PASSED

**Total: 2 tests passed in 2.33 seconds.**

### 5. Git and GitHub

Created and worked on the feature branch:

`feature/mlops-upgrade`

Commit:
- Hash: `f3f0a25`
- Message: `Add MLflow and prediction monitoring`

Successfully pushed the branch to GitHub.

Repository:
https://github.com/brahimazreg/Project-03-AI-Predictive-Maintenance

Pull request:
https://github.com/brahimazreg/Project-03-AI-Predictive-Maintenance/pull/new/feature/mlops-upgrade

### 6. Current Project Status

| Component | Status |
|---|---|
| Exploratory Data Analysis | Complete |
| Data preprocessing | Complete |
| Model training and comparison | Complete |
| XGBoost model | Complete |
| Model evaluation | Complete |
| Streamlit application | Deployed |
| Automated tests | Passing |
| MLflow experiment tracking | Complete |
| MLflow Model Registry | Complete |
| Prediction logging | Complete |
| Streamlit monitoring dashboard | Complete |
| Data drift monitoring with Evidently | Future enhancement |
| GitHub Actions CI/CD | Future enhancement |
| Docker | Future enhancement |

### 7. Important Technical Notes

- The deployed Streamlit application continues to use `Xgboost__balanced.pkl` (200 estimators).
- MLflow Registry version 1 is a 300-estimator candidate and has not been promoted to production.
- The MLflow SQLite database and local MLflow artifacts are local resources. Preserve `mlflow.db` and `mlruns/` to retain the current local experiment and registry history.
- Prediction logs are local monitoring data and should not be committed as production records.
- The `classification_report.txt` file was included in the latest Git commit.

### 8. Next Session – Resume Plan

Resume from the `feature/mlops-upgrade` branch.

Recommended next steps:

1. Review the GitHub pull request.
2. Merge the MLOps upgrade into `main` when satisfied.
3. Review and update project documentation and README.
4. Consider Evidently for data drift monitoring.
5. Implement GitHub Actions for automated testing.
6. Consider Docker for reproducible deployment.
7. Keep the existing production model unchanged until a candidate is properly validated.

### 9. Final Achievement

The project now includes a deployed predictive maintenance application, MLflow experiment tracking, model registration, prediction logging, and a Streamlit monitoring dashboard.

The core project and initial MLOps upgrade are functional. Further monitoring and automation improvements are planned for future sessions.