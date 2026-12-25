from enum import Enum


class ClassifierType(str, Enum):
    """Classifier type for the project."""

    RANDOM_FOREST = "Random Forest"
    CATBOOST = "CatBoost"
    XGBOOST = "XGBoost"
    LIGHT_GBM = "LightGBM"
    HIST_GRADIENT_BOOSTING = "HistGradientBoosting"
    CALIBRATED_ENSEMBLE = "Calibrated Ensemble"
