# Model Comparison and Evaluation

## Evaluation Results

| Metric   | Logistic Regression | Random Forest | XGBoost |
|--------  |---------------------|---------------|---------|
| Accuracy | 82.45%              | 97.95%        | 98.30%  |
| ROC-AUC  | 0.9070              | 0.9612        | 0.9693  |
| PR-AUC   | 0.3818              | 0.7551        | 0.8220  |
| Precision| 14.18%              | 72.13%        | 74.29%  |
| Recall   | 82.35%              | 64.71%        | 76.47%  |
| F1-score | 24.19%              | 68.22%        | 75.36%  |

## Discussion

### Logistic Regression

- Accuracy: 82.45%
- ROC-AUC: 0.9070
- PR-AUC: 0.3818
- Failure precision: 14.18%
- Failure recall: 82.35%
- Failure F1-score: 24.19%

### Random Forest

- Accuracy: 97.95%
- ROC-AUC: 0.9612
- PR-AUC: 0.7551
- Failure precision: 72.13%
- Failure recall: 64.71%
- Failure F1-score: 68.22%

### XGBoost

- Accuracy: 98.30%
- ROC-AUC: 0.9693
- PR-AUC: 0.8220
- Failure precision: 74.29%
- Failure recall: 76.47%
- Failure F1-score: 75.36%

## Final Model Selection

**XGBoost** achieved the highest failure F1-score among the evaluated models.

Model selection should also consider the operational cost of missed failures versus unnecessary maintenance alerts. Further threshold optimization is recommended before deployment.