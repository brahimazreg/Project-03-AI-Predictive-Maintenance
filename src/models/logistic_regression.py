from src.features.build_features import get_preprocessor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_logistic_regression_pipeline():
    
    model = Pipeline(
        steps=[
            ("preprocessor", get_preprocessor()),

            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            ))
        ]
    )

    return model