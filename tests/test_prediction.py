
import numpy as np
from unittest.mock import Mock

from src.models.predict import predict_failure


def test_predict_failure():
    # Create a mock model with predictable outputs
    model = Mock()

    model.predict.return_value = np.array([1])
    model.predict_proba.return_value = np.array([[0.2, 0.8]])

    # Example machine measurements
    machine_data = {
        "Type": "L",
        "Air temperature [K]": 303,
        "Process temperature [K]": 313,
        "Rotational speed [rpm]": 1300,
        "Torque [Nm]": 60,
        "Tool wear [min]": 250
    }

    # Make prediction
    prediction, probability = predict_failure(model, machine_data)

    # Verify results
    assert prediction == 1
    assert probability == 0.8

    # Verify the model received the input
    model.predict.assert_called_once()
    model.predict_proba.assert_called_once()
