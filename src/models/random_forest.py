from sklearn.ensemble import RandomForestClassifier

from src.features.build_features import get_preprocessor

from sklearn.pipeline import Pipeline


def build_random_forest_pipeline():
    
    model = Pipeline(
        steps=[
            ("preprocessor", get_preprocessor()),

            ("classifier", RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
        )   )
        ]
    )

    return model

