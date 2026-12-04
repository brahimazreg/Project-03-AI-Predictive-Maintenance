
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline

from src.features.build_features import get_preprocessor


def build_xgboost_pipeline(scale_value, n_estimators=200):
    model = Pipeline(
        steps=[
            ("preprocessor", get_preprocessor()),
            ("classifier", XGBClassifier(
                n_estimators=n_estimators,
                random_state=42,
                scale_pos_weight=scale_value,
                eval_metric="logloss"
            ))
        ]
    )
    return model

