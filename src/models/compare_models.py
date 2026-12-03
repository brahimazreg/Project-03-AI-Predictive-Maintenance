
import joblib
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
)

from src.models.train_model import load_data, split_data


def compare_models():

    # Load and split dataset
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Saved models
    models = {
        "Logistic Regression": "src/models/logistic_regression_balanced.pkl",
        "Random Forest": "src/models/Random_forest_balanced.pkl",
        "XGBoost": "src/models/Xgboost__balanced.pkl"
    }

    results = {}

    # Evaluate each model
    for model_name, model_path in models.items():

        model = joblib.load(model_path)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        report = classification_report(
            y_test,
            y_pred,
            output_dict=True,
            zero_division=0
        )

        results[model_name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_prob),
            "pr_auc": average_precision_score(y_test, y_prob),
            "precision": report["1"]["precision"],
            "recall": report["1"]["recall"],
            "f1": report["1"]["f1-score"],
            "classification_report": report
        }

    # Generate Markdown report
    generate_report(results)

    return results


def generate_report(results):

    report = []

    report.append("# Model Comparison and Evaluation\n")

    report.append("## Evaluation Results\n")

    report.append(
        "| Metric | Logistic Regression | Random Forest | XGBoost |"
    )
    report.append(
        "|---|---:|---:|---:|"
    )

    metrics = [
        ("Accuracy", "accuracy", True),
        ("ROC-AUC", "roc_auc", False),
        ("PR-AUC (Average Precision)", "pr_auc", False),
        ("Failure Precision", "precision", True),
        ("Failure Recall", "recall", True),
        ("Failure F1-score", "f1", True)
    ]

    model_names = [
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ]

    for metric_name, key, percentage in metrics:

        values = []

        for model_name in model_names:

            value = results[model_name][key]

            if percentage:
                values.append(f"{value * 100:.2f}%")
            else:
                values.append(f"{value:.4f}")

        report.append(
            f"| {metric_name} | {values[0]} | "
            f"{values[1]} | {values[2]} |"
        )

    # Discussion
    report.append("\n## Discussion\n")

    for model_name in model_names:

        result = results[model_name]

        report.append(f"### {model_name}\n")

        report.append(
            f"- Accuracy: {result['accuracy'] * 100:.2f}%"
        )
        report.append(
            f"- ROC-AUC: {result['roc_auc']:.4f}"
        )
        report.append(
            f"- PR-AUC: {result['pr_auc']:.4f}"
        )
        report.append(
            f"- Failure precision: {result['precision'] * 100:.2f}%"
        )
        report.append(
            f"- Failure recall: {result['recall'] * 100:.2f}%"
        )
        report.append(
            f"- Failure F1-score: {result['f1'] * 100:.2f}%\n"
        )

    # Select model with highest failure F1-score
    best_model = max(
        results,
        key=lambda name: results[name]["f1"]
    )

    report.append("## Final Model Selection\n")

    report.append(
        f"**{best_model}** achieved the highest failure F1-score "
        f"among the evaluated models."
    )

    report.append(
        "\nModel selection should also consider the operational "
        "cost of missed failures versus unnecessary maintenance alerts. "
        "Further threshold optimization is recommended before deployment."
    )

    # Save report
    output_path = Path("reports/model_comparison.md")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print(f"\nReport saved successfully: {output_path}")


if __name__ == "__main__":

    results = compare_models()

    print("\n--- MODEL COMPARISON COMPLETED ---")
