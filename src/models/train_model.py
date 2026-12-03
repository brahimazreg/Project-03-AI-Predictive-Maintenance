import pandas as pd
from sklearn.model_selection import train_test_split

from src.models.evaluate_model import evaluate_model

from src.models.logistic_regression import (
    build_logistic_regression_pipeline
)

import joblib

# -----------------------------------
# Load dataset
# -----------------------------------

def load_data():

    df = pd.read_csv("data/raw/ai4i2020.csv")

    FEATURES = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Type"
    ]

    TARGET = "Machine failure"

    X = df[FEATURES]
    y = df[TARGET]

    return X, y


# -----------------------------------
# Split dataset
# -----------------------------------

def split_data(X, y):

    # Original training/testing split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

  

    return  X_train, X_test, y_train, y_test 


# -----------------------------------
# Train Logistic Regression
# -----------------------------------

def train_model():
    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    model = build_logistic_regression_pipeline()

    model.fit(X_train, y_train)
    # Scikit-learn automatically: 1. Fits the preprocessor on X_train. 2. Transforms X_train. 
    # 3. Trains Logistic Regression using the transformed features and y_train.

    joblib.dump(model, "src/models/logistic_regression_balanced.pkl")

    print("Model saved successfully!")

    print("Logistic Regression training completed!")

    return model, X_train, X_test, y_test


# -----------------------------------
# Run training
# -----------------------------------

if __name__ == "__main__":

    model, X_train, X_test, y_test = train_model()

    print("\n--- DATASET SPLIT RESULTS ---")
    print("Training records:", X_train.shape[0])
    print("Testing records:", X_test.shape[0])

    accuracy, roc_auc, report = evaluate_model(
        model,
        X_test,
        y_test
    )

    print("\n--- MODEL EVALUATION RESULTS ---")
    print("Accuracy:", accuracy)
    print("ROC-AUC:", roc_auc)
    print("\nClassification Report:")
    print(report)