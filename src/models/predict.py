
from pathlib import Path

import joblib
import pandas as pd


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_model(model_name):

    model_path = PROJECT_ROOT / "src" / "models" / model_name

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model = joblib.load(model_path)

    return model


def predict_failure(model, machine_data):

    # Convert machine measurements into a DataFrame
    input_data = pd.DataFrame([machine_data])

    # Predict machine failure
    prediction = model.predict(input_data)[0]

    # Calculate failure probability
    failure_probability = model.predict_proba(input_data)[0][1]

    return prediction, failure_probability
