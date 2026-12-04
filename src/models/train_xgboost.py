
import joblib
import mlflow
import mlflow.sklearn

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)

from src.models.train_model import load_data, split_data
from src.models.xgboost_model import build_xgboost_pipeline
from src.models.evaluate_model import evaluate_model


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "src" / "models" / "Xgboost__balanced.pkl"

MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"

TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"

def train_model(n_estimators=200, save_model=True):

    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()

    scale_value = neg / pos

  

    model = build_xgboost_pipeline(
        scale_value,
        n_estimators=n_estimators
        )

    model.fit(X_train, y_train)

    # Preserve the model file used by the Streamlit application

    if save_model:
        joblib.dump(model, MODEL_PATH)
        print("Model saved successfully!")
    

    print("Model saved successfully!")
    print("XGBoost training completed!")

    return model, X_train, X_test, y_test


if __name__ == "__main__":

    # Configure local MLflow tracking
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("Predictive_Maintenance_XGBoost")

    with mlflow.start_run() as run:

        model, X_train, X_test, y_test = train_model(
            n_estimators=300,
            save_model=False
        )

        # Evaluate model
        accuracy, roc_auc, report = evaluate_model(
            model,
            X_test,
            y_test
        )

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        pr_auc = average_precision_score(y_test, y_prob)

        precision = precision_score(
            y_test, y_pred, zero_division=0
        )

        recall = recall_score(
            y_test, y_pred, zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred, zero_division=0
        )

        # Extract actual parameters from the trained classifier
        classifier = model.named_steps["classifier"]
        model_params = classifier.get_params()

        params_to_log = {
            "n_estimators": model_params["n_estimators"],
            "random_state": model_params["random_state"],
            "scale_pos_weight": model_params["scale_pos_weight"],
            "eval_metric": model_params["eval_metric"],
            "train_records": len(X_train),
            "test_records": len(X_test),
        }

        # Log parameters
        mlflow.log_params(params_to_log)

        # Log evaluation metrics
        metrics = {
            "accuracy": float(accuracy),
            "roc_auc": float(roc_auc),
            "pr_auc_failure": float(pr_auc),
            "precision_failure": float(precision),
            "recall_failure": float(recall),
            "f1_failure": float(f1),
        }

        mlflow.log_metrics(metrics)

        # Log classification report
        report_path = PROJECT_ROOT / "classification_report.txt"

        report_path.write_text(report, encoding="utf-8")
        mlflow.log_artifact(str(report_path))

        # Log the complete sklearn pipeline
        mlflow.sklearn.log_model(
            sk_model=model,
            name="xgboost_predictive_maintenance",
            skops_trusted_types=[
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )

        print("\n--- MODEL EVALUATION RESULTS ---")
        print("Accuracy:", accuracy)
        print("ROC-AUC:", roc_auc)
        print("PR-AUC:", pr_auc)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1-score:", f1)
        print("\nClassification Report:")
        print(report)

        print("\n--- MLFLOW RESULTS ---")
        print("Experiment: Predictive_Maintenance_XGBoost")
        print("Run ID:", run.info.run_id)
        print("Tracking database:", MLFLOW_DB_PATH)
        print("Model saved:", MODEL_PATH)
