from src.models.train_model import load_data ,split_data

import joblib

from src.models.random_forest import build_random_forest_pipeline
from src.models.evaluate_model import evaluate_model


def train_model():

    X,y = load_data()

    X_train, X_test, y_train, y_test  = split_data(X,y)

    model=build_random_forest_pipeline()

    model.fit(X_train, y_train)

    joblib.dump(model, "src/models/Random_forest_balanced.pkl")
    print("Model saved successfully!")
    
    print("Random Forest training completed!")
    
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

    print("\n--- MODEL EVALUATION RESULTS  For Random Forest---")
    print("Accuracy:", accuracy)
    print("ROC-AUC:", roc_auc)
    print("\nClassification Report:")
    print(report)