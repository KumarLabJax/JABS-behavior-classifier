"""Factory functions and registry for behavior classifiers.

``XGBOOST_AVAILABLE`` and ``LIGHTGBM_AVAILABLE`` are set at
import time by probing for their respective packages. The factory registry below
maps each ``ClassifierType`` to its constructor for both binary and multi-class
modes; mode-specific lookup is exposed via :func:`get_factory` and
:func:`supported_classifier_types`.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import typing
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from jabs.core.enums import ClassifierType

logger = logging.getLogger(__name__)

try:
    import xgboost as _xgboost  # noqa: F401

    XGBOOST_AVAILABLE: bool = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning(
        "Unable to import xgboost. XGBoost support will be unavailable. "
        "You may need to install xgboost and/or libomp."
    )

LIGHTGBM_AVAILABLE: bool = importlib.util.find_spec("lightgbm") is not None


ClassifierFactory = typing.Callable[[int, int | None], typing.Any]


def choose_auto_calibration_method(
    labels: npt.NDArray[Any], calibration_cv: int = 3
) -> tuple[str, dict[str, int | str]]:
    """Choose ``'isotonic'`` or ``'sigmoid'`` calibration based on per-fold class sample size.

    Ported from ``origin/add-model-calibration`` (``79608e853``) and generalized to both
    binary and multi-class label vectors:
      - Computes the smallest class count across all present classes.
      - Estimates per-fold calibration set size as ``min_per_class // calibration_cv``.
      - Uses ``'isotonic'`` when ``per_fold_per_class >= 500``, else ``'sigmoid'`` (Platt
        scaling) to prevent isotonic step-function overfitting on small classes.

    Args:
        labels: 1-D array of training class labels.
        calibration_cv: Number of internal calibration folds.

    Returns:
        Tuple of ``(method_name, info_dict)``.
    """
    _, counts = np.unique(labels, return_counts=True)
    min_per_class = int(np.min(counts)) if len(counts) > 0 else 0
    per_fold_per_class = max(0, min_per_class // max(1, calibration_cv))
    threshold = 500
    method = "isotonic" if per_fold_per_class >= threshold else "sigmoid"
    return method, {
        "min_per_class": min_per_class,
        "cv": calibration_cv,
        "per_fold_per_class": per_fold_per_class,
        "threshold": threshold,
        "method": method,
    }


class JabsLightGBMWrapper(ClassifierMixin, BaseEstimator):
    """Scikit-learn compatible wrapper around ``lightgbm.LGBMClassifier``.

    Preserves original JABS feature column names (which contain spaces and parentheses)
    in ``feature_names_in_`` while passing sanitized column names to LightGBM internally
    to avoid LightGBM's JSON/special-character column name restrictions.
    """

    def __init__(
        self,
        n_jobs: int = 1,
        random_state: int | None = None,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        num_leaves: int = 63,
        max_depth: int = -1,
        min_child_samples: int = 25,
        subsample: float = 0.8,
        colsample_bytree: float = 0.7,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
    ) -> None:
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda

    @staticmethod
    def _sanitize_columns(columns: list[str]) -> list[str]:
        sanitized: list[str] = []
        seen: dict[str, int] = {}
        for col in columns:
            clean = re.sub(r"[^A-Za-z0-9_]", "_", str(col))
            if clean in seen:
                seen[clean] += 1
                clean = f"{clean}_{seen[clean]}"
            else:
                seen[clean] = 0
            sanitized.append(clean)
        return sanitized

    def _to_sanitized_df(self, X: pd.DataFrame | npt.NDArray[Any], *, is_fit: bool) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            orig_cols = [str(c) for c in X.columns]
            arr = X.to_numpy(dtype=np.float32, copy=False)
        else:
            arr = np.asarray(X, dtype=np.float32)
            orig_cols = [f"feature_{i}" for i in range(arr.shape[1])]
        if is_fit:
            self.feature_names_in_ = np.asarray(orig_cols, dtype=object)
            self.n_features_in_ = len(orig_cols)
            self._sanitized_cols_ = self._sanitize_columns(orig_cols)
        return pd.DataFrame(arr, columns=self._sanitized_cols_)

    def fit(self, X: pd.DataFrame | npt.NDArray[Any], y: npt.NDArray[Any]) -> JabsLightGBMWrapper:
        """Fit the wrapped LightGBM classifier on tabular features."""
        try:
            import lightgbm
        except ImportError as e:
            raise RuntimeError(
                "LightGBM classifier requested but 'lightgbm' is not available in this environment."
            ) from e

        df_clean = self._to_sanitized_df(X, is_fit=True)
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)
        self._model_ = lightgbm.LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            n_jobs=self.n_jobs,
            force_col_wise=bool(df_clean.shape[1] >= 512 and self.n_jobs != 1),
            random_state=self.random_state,
            verbose=-1,
        )
        self._model_.fit(df_clean, y_arr)
        imp = np.asarray(self._model_.feature_importances_, dtype=np.float64)
        total = imp.sum()
        self.feature_importances_ = (imp / total if total > 0 else imp).astype(np.float32)
        return self

    def predict_proba(self, X: pd.DataFrame | npt.NDArray[Any]) -> npt.NDArray[np.float32]:
        """Predict class probabilities for feature matrix X."""
        df_clean = self._to_sanitized_df(X, is_fit=False)
        return np.asarray(self._model_.predict_proba(df_clean), dtype=np.float32)

    def predict(self, X: pd.DataFrame | npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Predict discrete class labels for feature matrix X."""
        df_clean = self._to_sanitized_df(X, is_fit=False)
        return np.ravel(self._model_.predict(df_clean))


class JabsHistGradientBoostingWrapper(ClassifierMixin, BaseEstimator):
    """Wrapper around ``sklearn.ensemble.HistGradientBoostingClassifier`` with ``feature_importances_``.

    Provides a fast, zero-extra-dependency histogram gradient boosting option (using the
    LightGBM histogram binning algorithm built into scikit-learn) with native ``NaN``
    support and automatic feature importance attribution.
    """

    def __init__(
        self,
        random_state: int | None = None,
        max_iter: int = 300,
        learning_rate: float = 0.05,
        max_leaf_nodes: int = 63,
        min_samples_leaf: int = 25,
        l2_regularization: float = 1.0,
    ) -> None:
        self.random_state = random_state
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization

    def fit(
        self, X: pd.DataFrame | npt.NDArray[Any], y: npt.NDArray[Any]
    ) -> JabsHistGradientBoostingWrapper:
        """Fit the wrapped HistGradientBoosting classifier on tabular features."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray([str(c) for c in X.columns], dtype=object)
            X_arr = X.to_numpy(dtype=np.float32, copy=False)
        else:
            X_arr = np.asarray(X, dtype=np.float32)
            self.feature_names_in_ = np.asarray(
                [f"feature_{i}" for i in range(X_arr.shape[1])], dtype=object
            )
        self.n_features_in_ = X_arr.shape[1]
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)

        self._model_ = HistGradientBoostingClassifier(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            early_stopping=False,
            random_state=self.random_state,
        )
        self._model_.fit(X_arr, y_arr)

        # Extract exact split-gain feature importances across all fitted trees in _predictors
        gains = np.zeros(self.n_features_in_, dtype=np.float64)
        for iter_predictors in getattr(self._model_, "_predictors", []):
            for tree in iter_predictors:
                nodes = getattr(tree, "nodes", None)
                if nodes is not None and "feature_idx" in nodes.dtype.names:
                    is_split = nodes["is_leaf"] == 0
                    feat_idxs = nodes["feature_idx"][is_split]
                    node_gains = nodes["gain"][is_split]
                    np.add.at(gains, feat_idxs, np.maximum(node_gains, 0.0))
        total = gains.sum()
        self.feature_importances_ = (gains / total if total > 0 else gains).astype(np.float32)
        return self

    def predict_proba(self, X: pd.DataFrame | npt.NDArray[Any]) -> npt.NDArray[np.float32]:
        """Predict class probabilities for feature matrix X."""
        X_arr = X.to_numpy(dtype=np.float32, copy=False) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)
        return np.asarray(self._model_.predict_proba(X_arr), dtype=np.float32)

    def predict(self, X: pd.DataFrame | npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Predict discrete class labels for feature matrix X."""
        X_arr = X.to_numpy(dtype=np.float32, copy=False) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)
        return np.ravel(self._model_.predict(X_arr))


class CalibratedEnsembleClassifier(ClassifierMixin, BaseEstimator):
    """Probability-Calibrated Soft-Voting Ensemble of Diverse Gradient-Boosted Trees.

    Combines:
      - ``CatBoostClassifier`` (symmetric oblivious trees)
      - ``XGBClassifier`` (level-wise trees, if installed)
      - ``JabsLightGBMWrapper`` or ``JabsHistGradientBoostingWrapper`` (leaf-wise histogram trees)
    and calibrates each member's probability outputs via :class:`CalibratedClassifierCV`
    using the auto-selected ``'isotonic'`` or ``'sigmoid'`` method from
    ``origin/add-model-calibration`` (``79608e853``). Exposes averaged
    ``feature_importances_`` across all ensemble members and folds.
    """

    def __init__(
        self,
        n_jobs: int = 1,
        random_state: int | None = None,
        multiclass: bool = False,
        calibration_cv: int = 3,
        calibration_method: str = "auto",
    ) -> None:
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.multiclass = multiclass
        self.calibration_cv = calibration_cv
        self.calibration_method = calibration_method

    def _make_base_members(self) -> list[tuple[str, Any]]:
        members: list[tuple[str, Any]] = []
        cb = (
            make_catboost_multiclass(self.n_jobs, self.random_state)
            if self.multiclass
            else make_catboost(self.n_jobs, self.random_state)
        )
        cb.set_params(iterations=180, rsm=0.25)
        members.append(("catboost", cb))

        if XGBOOST_AVAILABLE:
            xgb = make_xgboost(self.n_jobs, self.random_state)
            xgb.set_params(n_estimators=180, max_depth=6, learning_rate=0.06, subsample=0.8, colsample_bytree=0.5)
            members.append(("xgboost", xgb))

        if LIGHTGBM_AVAILABLE:
            members.append(("lightgbm", make_lightgbm(self.n_jobs, self.random_state)))
        else:
            members.append(
                ("hist_gb", make_hist_gradient_boosting(self.n_jobs, self.random_state))
            )
        return members

    def fit(
        self, X: pd.DataFrame | npt.NDArray[Any], y: npt.NDArray[Any]
    ) -> CalibratedEnsembleClassifier:
        """Fit the probability-calibrated tree ensemble on tabular features."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray([str(c) for c in X.columns], dtype=object)
            X_arr = X.to_numpy(dtype=np.float32, copy=False)
        else:
            X_arr = np.asarray(X, dtype=np.float32)
            self.feature_names_in_ = np.asarray(
                [f"feature_{i}" for i in range(X_arr.shape[1])], dtype=object
            )
        self.n_features_in_ = X_arr.shape[1]
        y_arr = np.asarray(y)
        self.classes_, y_idx = np.unique(y_arr, return_inverse=True)

        _, counts = np.unique(y_idx, return_counts=True)
        min_class_count = int(np.min(counts)) if len(counts) > 0 else 0
        eff_cv = min(int(self.calibration_cv), min_class_count)

        if self.calibration_method == "auto":
            method, info = choose_auto_calibration_method(y_idx, calibration_cv=max(2, eff_cv))
            self.calibration_info_ = info
        else:
            method = self.calibration_method
            self.calibration_info_ = {"method": method, "cv": eff_cv}

        base_members = self._make_base_members()
        self.calibrated_models_: list[Any] = []
        imp_vectors: list[npt.NDArray[np.float64]] = []

        for _name, base_est in base_members:
            if eff_cv >= 2:
                cv_splitter = StratifiedKFold(
                    n_splits=eff_cv, shuffle=True, random_state=self.random_state
                )
                cal = CalibratedClassifierCV(
                    estimator=base_est, method=method, cv=cv_splitter
                )
                cal.fit(X_arr, y_idx)
                self.calibrated_models_.append(cal)
                for cc in getattr(cal, "calibrated_classifiers_", []):
                    est = getattr(cc, "estimator", None)
                    if est is not None and hasattr(est, "feature_importances_"):
                        imp = np.asarray(est.feature_importances_, dtype=np.float64).reshape(-1)
                        total = imp.sum()
                        if total > 0:
                            imp_vectors.append(imp / total)
            else:
                base_est.fit(X_arr, y_idx)
                self.calibrated_models_.append(base_est)
                if hasattr(base_est, "feature_importances_"):
                    imp = np.asarray(base_est.feature_importances_, dtype=np.float64).reshape(-1)
                    total = imp.sum()
                    if total > 0:
                        imp_vectors.append(imp / total)

        if imp_vectors:
            stacked = np.vstack(imp_vectors)
            mean_imp = stacked.mean(axis=0)
            self.feature_importances_std_ = stacked.std(axis=0).astype(np.float32)
            self.feature_importances_ = (mean_imp / max(mean_imp.sum(), 1e-12)).astype(np.float32)
        else:
            self.feature_importances_ = np.zeros(self.n_features_in_, dtype=np.float32)
            self.feature_importances_std_ = np.zeros(self.n_features_in_, dtype=np.float32)

        return self

    def predict_proba(self, X: pd.DataFrame | npt.NDArray[Any]) -> npt.NDArray[np.float32]:
        """Predict soft-voted ensemble class probabilities for feature matrix X."""
        X_arr = X.to_numpy(dtype=np.float32, copy=False) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)
        prob_sum = np.zeros((len(X_arr), len(self.classes_)), dtype=np.float64)
        for model in self.calibrated_models_:
            prob_sum += np.asarray(model.predict_proba(X_arr), dtype=np.float64)
        probs = prob_sum / max(1, len(self.calibrated_models_))
        row_sums = probs.sum(axis=1, keepdims=True)
        probs = np.where(row_sums > 0, probs / row_sums, 1.0 / len(self.classes_))
        return probs.astype(np.float32)

    def predict(self, X: pd.DataFrame | npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Predict discrete class labels from ensemble argmax probabilities."""
        probs = self.predict_proba(X)
        if len(probs) == 0:
            return np.zeros(0, dtype=self.classes_.dtype)
        return self.classes_[np.argmax(probs, axis=1)]


def make_random_forest(n_jobs: int, random_seed: int | None) -> RandomForestClassifier:
    """Construct a RandomForest classifier.

    Args:
        n_jobs: Number of parallel jobs.
        random_seed: Random seed for reproducibility.

    Returns:
        A configured ``RandomForestClassifier``.
    """
    return RandomForestClassifier(n_jobs=n_jobs, random_state=random_seed)


def make_catboost(n_jobs: int, random_seed: int | None) -> CatBoostClassifier:
    """Construct a CatBoost classifier for binary classification.

    Args:
        n_jobs: Number of parallel jobs.
        random_seed: Random seed for reproducibility.

    Returns:
        A configured ``CatBoostClassifier``.
    """
    return CatBoostClassifier(
        thread_count=n_jobs,
        random_state=random_seed,
        verbose=False,
        allow_writing_files=False,
    )


def make_catboost_multiclass(n_jobs: int, random_seed: int | None) -> CatBoostClassifier:
    """Construct a CatBoost classifier for multi-class classification.

    Uses ``loss_function="MultiClass"`` (softmax over all classes), required
    when the label set has more than two classes.

    Args:
        n_jobs: Number of parallel jobs.
        random_seed: Random seed for reproducibility.

    Returns:
        A configured ``CatBoostClassifier`` with multi-class loss.
    """
    return CatBoostClassifier(
        loss_function="MultiClass",
        thread_count=n_jobs,
        random_state=random_seed,
        verbose=False,
        allow_writing_files=False,
    )


def make_xgboost(n_jobs: int, random_seed: int | None) -> ClassifierMixin:
    """Construct an XGBoost classifier.

    XGBoost may not be available in all environments (e.g., macOS without
    libomp), so the import is deferred to call time.

    Args:
        n_jobs: Number of parallel jobs.
        random_seed: Random seed for reproducibility.

    Returns:
        A configured ``XGBClassifier``. Typed as ``ClassifierMixin`` to avoid a
        hard dependency on xgboost in type hints.

    Raises:
        RuntimeError: If XGBoost is not available in the current environment.
    """
    try:
        import xgboost
    except ImportError as e:
        raise RuntimeError(
            "XGBoost classifier requested but 'xgboost' is not available in this environment."
        ) from e
    return xgboost.XGBClassifier(n_jobs=n_jobs, random_state=random_seed)


def make_lightgbm(n_jobs: int, random_seed: int | None) -> JabsLightGBMWrapper:
    """Construct a LightGBM classifier wrapped for JABS column-name compatibility.

    Args:
        n_jobs: Number of parallel jobs.
        random_seed: Random seed for reproducibility.

    Returns:
        A configured :class:`JabsLightGBMWrapper`.

    Raises:
        RuntimeError: If ``lightgbm`` is not available in the current environment.
    """
    try:
        import lightgbm  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "LightGBM classifier requested but 'lightgbm' is not available in this environment."
        ) from e
    return JabsLightGBMWrapper(n_jobs=n_jobs, random_state=random_seed)


def make_hist_gradient_boosting(
    n_jobs: int, random_seed: int | None
) -> JabsHistGradientBoostingWrapper:
    """Construct a Histogram Gradient Boosting classifier (built-in scikit-learn LightGBM analog).

    Args:
        n_jobs: Number of parallel jobs (unused by sklearn HistGradientBoosting, kept for signature parity).
        random_seed: Random seed for reproducibility.

    Returns:
        A configured :class:`JabsHistGradientBoostingWrapper`.
    """
    _ = n_jobs
    return JabsHistGradientBoostingWrapper(random_state=random_seed)


def make_calibrated_ensemble_binary(
    n_jobs: int, random_seed: int | None
) -> CalibratedEnsembleClassifier:
    """Construct a probability-calibrated soft-voting ensemble for binary classification."""
    return CalibratedEnsembleClassifier(
        n_jobs=n_jobs, random_state=random_seed, multiclass=False
    )


def make_calibrated_ensemble_multiclass(
    n_jobs: int, random_seed: int | None
) -> CalibratedEnsembleClassifier:
    """Construct a probability-calibrated soft-voting ensemble for multi-class classification."""
    return CalibratedEnsembleClassifier(
        n_jobs=n_jobs, random_state=random_seed, multiclass=True
    )


_BINARY_FACTORIES: dict[ClassifierType, ClassifierFactory] = {
    ClassifierType.RANDOM_FOREST: make_random_forest,
    ClassifierType.CATBOOST: make_catboost,
    ClassifierType.HIST_GRADIENT_BOOSTING: make_hist_gradient_boosting,
    ClassifierType.CALIBRATED_ENSEMBLE: make_calibrated_ensemble_binary,
}

_MULTICLASS_FACTORIES: dict[ClassifierType, ClassifierFactory] = {
    ClassifierType.RANDOM_FOREST: make_random_forest,
    ClassifierType.CATBOOST: make_catboost_multiclass,
    ClassifierType.HIST_GRADIENT_BOOSTING: make_hist_gradient_boosting,
    ClassifierType.CALIBRATED_ENSEMBLE: make_calibrated_ensemble_multiclass,
}

if XGBOOST_AVAILABLE:
    _BINARY_FACTORIES[ClassifierType.XGBOOST] = make_xgboost
    _MULTICLASS_FACTORIES[ClassifierType.XGBOOST] = make_xgboost

if LIGHTGBM_AVAILABLE:
    _BINARY_FACTORIES[ClassifierType.LIGHT_GBM] = make_lightgbm
    _MULTICLASS_FACTORIES[ClassifierType.LIGHT_GBM] = make_lightgbm


def get_factory(classifier_type: ClassifierType, *, multiclass: bool) -> ClassifierFactory:
    """Look up the factory function for a classifier type and mode.

    Args:
        classifier_type: Which underlying algorithm to construct.
        multiclass: True for multi-class mode, False for binary mode.

    Returns:
        The factory callable producing an instance of the requested type.

    Raises:
        ValueError: If the classifier type is not supported in the current
            environment for the requested mode.
    """
    table = _MULTICLASS_FACTORIES if multiclass else _BINARY_FACTORIES
    try:
        return table[classifier_type]
    except KeyError:
        raise ValueError(f"Unsupported classifier type: {classifier_type!r}") from None


def supported_classifier_types(*, multiclass: bool) -> set[ClassifierType]:
    """Return the set of classifier types available in the current environment.

    Args:
        multiclass: True for multi-class mode, False for binary mode.

    Returns:
        Set of supported ``ClassifierType`` values.
    """
    table = _MULTICLASS_FACTORIES if multiclass else _BINARY_FACTORIES
    return set(table.keys())
