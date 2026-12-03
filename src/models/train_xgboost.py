from src.models.train_model import load_data ,split_data

import joblib

from src.models.xgboost_model import build_xgboost_pipeline
from src.models.evaluate_model import evaluate_model

def train_model():

    X,y = load_data()

    X_train, X_test, y_train, y_test  = split_data(X,y)
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()

    scale_value = neg / pos

    model = build_xgboost_pipeline(scale_value)

    model.fit(X_train, y_train)

    joblib.dump(model, "src/models/Xgboost__balanced.pkl")
    print("Model saved successfully!")
    
    print("Xgboost training completed!")
    
    return model, X_train, X_test, y_test

# -----------------------------------
# Run training
# -----------------------------------

if __name__ == "__main__":

    model, X_train, X_test, y_test = train_model()

    
    accuracy, roc_auc, report = evaluate_model(
        model,
        X_test,
        y_test
    )

    print("\n--- MODEL EVALUATION RESULTS  For xgboost---")
    print("Accuracy:", accuracy)
    print("ROC-AUC:", roc_auc)
    print("\nClassification Report:")
    print(report)

    from sklearn.metrics import average_precision_score

    y_prob = model.predict_proba(X_test)[:, 1]

    pr_auc = average_precision_score(y_test, y_prob)

    print("PR-AUC:", pr_auc)