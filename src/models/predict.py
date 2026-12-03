
import joblib


def load_model(model_name):

    model_path = f"src/models/{model_name}"

    model = joblib.load(model_path)

    return model

import pandas as pd


def predict_failure(model, machine_data):

    # Convert new measurements into a DataFrame
    input_data = pd.DataFrame([machine_data])

    # Predict the class: 0 = Normal, 1 = Failure
    prediction = model.predict(input_data)[0]

    # Get the probability of machine failure
    failure_probability = model.predict_proba(input_data)[0][1]

    return prediction, failure_probability