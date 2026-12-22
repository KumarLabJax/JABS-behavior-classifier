"""
The `jabs.classifier` package provides tools for training, evaluating, saving, and loading machine learning classifiers for behavioral data analysis.

It includes the `Classifier` and `MultiClassClassifier` classes, which support multiple classification algorithms (Random Forest,
HistGradientBoosting, XGBoost, CatBoost, and LightGBM), utilities for feature management, data splitting, model evaluation, and serialization.
"""

from jabs.behavior.postprocessing import enabled_stage_configs

from .base import ClassifierFeatureVersionError, UnsupportedClassifierError
from .classifier import Classifier
from .cross_validation import (
    NO_VALID_SPLITS_WARNING,
    included_row_mask,
    run_leave_one_group_out_cv,
)
from .cv_postprocessing import (
    FoldPostprocessingEvaluation,
    evaluate_group_with_postprocessing,
)
from .inference import IdentityPrediction, predict_identity
from .mlflow_logging import (
    MlflowLoggingError,
    log_cross_validation_to_mlflow,
    mlflow_available,
    parse_kv_tags,
)
from .multi_class_classifier import MultiClassClassifier
from .persistence import ClassifierRebuildError
from .protocols import ClassifierProtocol
from .training_report import (
    BinaryCVResult,
    CrossValidationResult,
    MultiClassCVResult,
    PostprocessedMetrics,
    TrainingReportData,
    generate_markdown_report,
    postprocessed_results,
    save_training_report,
)

__all__ = [
    "NO_VALID_SPLITS_WARNING",
    "BinaryCVResult",
    "Classifier",
    "ClassifierFeatureVersionError",
    "ClassifierProtocol",
    "ClassifierRebuildError",
    "CrossValidationResult",
    "FoldPostprocessingEvaluation",
    "IdentityPrediction",
    "MlflowLoggingError",
    "MultiClassCVResult",
    "MultiClassClassifier",
    "PostprocessedMetrics",
    "TrainingReportData",
    "UnsupportedClassifierError",
    "enabled_stage_configs",
    "evaluate_group_with_postprocessing",
    "generate_markdown_report",
    "included_row_mask",
    "log_cross_validation_to_mlflow",
    "mlflow_available",
    "parse_kv_tags",
    "postprocessed_results",
    "predict_identity",
    "run_leave_one_group_out_cv",
    "save_training_report",
]
