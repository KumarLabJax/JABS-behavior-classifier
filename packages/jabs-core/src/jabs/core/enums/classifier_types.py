from enum import Enum


class ClassifierType(str, Enum):
    """Classifier type for the project."""

    RANDOM_FOREST = "Random Forest"
    CATBOOST = "CatBoost"
    XGBOOST = "XGBoost"
    LIGHTGBM = "LightGBM"
    HIST_GRADIENT_BOOSTING = "HistGradientBoosting"
