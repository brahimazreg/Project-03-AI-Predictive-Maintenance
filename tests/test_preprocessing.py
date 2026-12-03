import pandas as pd

from sklearn.model_selection import train_test_split

from src.features.build_features import get_preprocessor


def test_preprocessing_pipeline():
    # Load dataset
    df = pd.read_csv("data/raw/ai4i2020.csv")

    # Select features and target
    features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Type"
    ]

    X = df[features]
    y = df["Machine failure"]

    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create and fit the preprocessor using training data only
    preprocessor = get_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Check processed data dimensions
    assert X_train_processed.shape[0] == len(X_train)
    assert X_test_processed.shape[0] == len(X_test)

    # Check that all transformed features are present
    assert X_train_processed.shape[1] == 8

    # Check target dimensions
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)