# Project 03 – AI Predictive Maintenance for Oil & Gas Equipment

## Progress Report – MLOps & Monitoring Upgrade

**Date:** 04 December 2026

**Current status:** Core project completed and deployed. MLOps upgrade initiated.

### 1. Completed milestones

- Exploratory Data Analysis (EDA).
- Data preprocessing and feature engineering.
- Machine learning model training and comparison.
- XGBoost model training with class balancing.
- Model saved as `Xgboost__balanced.pkl`.
- Prediction pipeline implemented.
- Automated tests successfully executed (2/2 passed).
- Streamlit application developed.
- Application successfully deployed on Streamlit Community Cloud.
- Tested three prediction scenarios:
  - 0.00% – Machine Operating Normally.
  - 0.16% – Machine Operating Normally.
  - 100.00% – Machine Failure Predicted.
- Deployment URL added to README.
- Trained model included in the public GitHub repository.

### 2. Project links

**GitHub repository:**
https://github.com/brahimazreg/Project-03-AI-Predictive-Maintenance

**Live Streamlit application:**
https://project-03-ai-predictive-maintenance-7zsv4nd5fsbk2mrptqff7a.streamlit.app/

### 3. New objective: MLOps and model monitoring

Upgrade the existing project into an end-to-end ML engineering project while preserving the working application and existing architecture.

Planned technologies:

- MLflow – Experiment tracking and model versioning.
- GitHub Actions – Automated testing and CI/CD.
- Evidently AI – Data drift and model monitoring.
- Streamlit – Monitoring dashboard.
- Docker – Reproducible application environment.

### 4. Implementation roadmap

| Phase | Objective | Status |
|---|---|---|
| 1 | MLflow experiment tracking | Not started |
| 2 | Model versioning and reproducible training | Not started |
| 3 | GitHub Actions CI/CD | Not started |
| 4 | Data drift and prediction monitoring | Not started |
| 5 | Monitoring dashboard in Streamlit | Not started |
| 6 | Docker integration | Not started |
| 7 | Documentation and final validation | Not started |

### 5. Current development status

- Existing application: Working.
- Existing XGBoost model: Available.
- Existing automated tests: 2/2 passed.
- GitHub repository: Public.
- Streamlit deployment: Working.
- MLOps integration: Not yet implemented.
- Monitoring integration: Not yet implemented.

### 6. Git safety and development workflow

The MLOps upgrade will be developed on a separate Git branch:

`feature/mlops-upgrade`

The `main` branch will remain the stable version of the working application.

Changes will be tested before merging into `main`.

### 7. Immediate next steps

1. Check Git status and current branch.
2. Create the `feature/mlops-upgrade` branch.
3. Inspect the existing `pyproject.toml`.
4. Inspect `src/models/train_model.py`.
5. Inspect `src/models/xgboost_model.py`.
6. Integrate MLflow into the existing training pipeline.
7. Test the integration before proceeding to Phase 2.

### 8. Important instruction for resuming

Continue from Phase 1 – MLflow experiment tracking.

Preserve the existing project architecture, avoid unnecessary file duplication, and do not modify the stable production application until changes have been tested successfully.

Proceed step by step, explaining each modification and providing the exact PowerShell commands required.