
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOG_DIR = PROJECT_ROOT / "data" / "monitoring"
LOG_FILE = LOG_DIR / "prediction_logs.csv"


def log_prediction(machine_data, prediction, probability):
    """Save a machine prediction for monitoring."""

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **machine_data,
        "prediction": int(prediction),
        "failure_probability": float(probability),
        "model": "Xgboost__balanced.pkl",
    }

    df = pd.DataFrame([record])

    df.to_csv(
        LOG_FILE,
        mode="a",
        header=not LOG_FILE.exists(),
        index=False,
    )
