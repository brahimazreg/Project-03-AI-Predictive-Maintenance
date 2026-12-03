import joblib


def load_model():

    model = joblib.load(
        "src/models/logistic_regression_balanced.pkl"
    )

    return model