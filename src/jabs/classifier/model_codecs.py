"""Conversion of fitted estimators to and from plain arrays, one codec per algorithm.

XGBoost, LightGBM and CatBoost each document a model format that is stable across
platforms and versions, so their codecs store that. scikit-learn has none, and its
pickles only load in the version that wrote them. Its codecs store the arrays
describing the decision trees instead, and put them into an estimator that the
*installed* scikit-learn has just fit on a few placeholder rows. Whatever else that
version keeps on a fitted estimator or a tree node (such as ``split_kind``, new in
1.10) therefore already holds a valid value.

That relies on scikit-learn internals, so :mod:`jabs.classifier.persistence` checks
every rebuilt model against stored predictions before it is used.
"""

from __future__ import annotations

import copy
import logging
import tempfile
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from jabs.core.enums import ClassifierType

logger = logging.getLogger(__name__)

ModelArrays: typing.TypeAlias = Mapping[str, npt.NDArray[typing.Any]]

# Fields of a scikit-learn tree node that define the model. The rest of a node is
# bookkeeping that differs between scikit-learn versions.
_RANDOM_FOREST_NODE_FIELDS = (
    "left_child",
    "right_child",
    "feature",
    "threshold",
    "missing_go_to_left",
    "impurity",
    "n_node_samples",
    "weighted_n_node_samples",
)
_HIST_GRADIENT_BOOSTING_NODE_FIELDS = (
    "value",
    "count",
    "feature_idx",
    "num_threshold",
    "missing_go_to_left",
    "left",
    "right",
    "gain",
    "depth",
    "is_leaf",
    "bin_threshold",
)

# Placeholder rows per class; HistGradientBoosting only splits nodes of 40 or more rows.
_PLACEHOLDER_ROWS_PER_CLASS = 30


@dataclass(frozen=True)
class ModelCodec:
    """How to store and rebuild the fitted estimator of one algorithm.

    Attributes:
        package: Distribution that provides the algorithm.
        encode: Returns the arrays that define a fitted estimator.
        decode: Rebuilds the estimator from those arrays and the feature names.
    """

    package: str
    encode: Callable[[typing.Any], dict[str, npt.NDArray[typing.Any]]]
    decode: Callable[[ModelArrays, Sequence[str]], typing.Any]


def _placeholder_data(
    classes: npt.NDArray[typing.Any], feature_names: Sequence[str]
) -> tuple[pd.DataFrame, npt.NDArray[typing.Any]]:
    """Return a tiny training set with the given classes and columns that a tree can split."""
    features = np.zeros(
        (len(classes) * _PLACEHOLDER_ROWS_PER_CLASS, len(feature_names)), dtype=np.float32
    )
    features[:, 0] = np.repeat(np.arange(len(classes)), _PLACEHOLDER_ROWS_PER_CLASS)
    labels = np.repeat(classes, _PLACEHOLDER_ROWS_PER_CLASS)
    return pd.DataFrame(features, columns=list(feature_names)), labels


def _encode_nodes(
    trees: Sequence[npt.NDArray[np.void]], fields: Sequence[str]
) -> dict[str, npt.NDArray[typing.Any]]:
    """Join the node tables of all trees and return one array per field.

    ``tree_offsets`` holds where each tree starts, plus the total node count.
    """
    nodes = np.concatenate(trees)
    offsets = np.cumsum([0, *(len(tree) for tree in trees)], dtype=np.int64)
    return {"tree_offsets": offsets, **{name: nodes[name] for name in fields}}


def _decode_nodes(
    model: ModelArrays,
    fields: Sequence[str],
    is_leaf: npt.NDArray[np.bool_],
    template: npt.NDArray[np.void],
    template_is_leaf: npt.NDArray[np.bool_],
) -> list[npt.NDArray[np.void]]:
    """Rebuild every tree's node table in the installed scikit-learn's node layout.

    Args:
        model: Stored arrays.
        fields: Node fields to take from ``model``.
        is_leaf: Which stored nodes are leaves.
        template: Node table of a placeholder tree, which supplies the layout and the
            value of any field that is not in ``fields``.
        template_is_leaf: Which template nodes are leaves.

    Returns:
        One node table per tree.
    """
    nodes = np.empty(len(is_leaf), dtype=template.dtype)
    nodes[is_leaf] = template[template_is_leaf][0]
    # a model trained on one class has no splits, and neither has its placeholder
    if not is_leaf.all():
        nodes[~is_leaf] = template[~template_is_leaf][0]
    for name in fields:
        nodes[name] = model[name]
    # copies, because scikit-learn needs each tree's nodes in their own array
    return [tree.copy() for tree in np.split(nodes, model["tree_offsets"][1:-1])]


def _encode_random_forest(
    estimator: RandomForestClassifier,
) -> dict[str, npt.NDArray[typing.Any]]:
    """Return the node tables and class fractions of every tree in the forest."""
    trees = [tree.tree_ for tree in estimator.estimators_]
    return {
        "classes": estimator.classes_,
        **_encode_nodes(
            [tree.__getstate__()["nodes"] for tree in trees], _RANDOM_FOREST_NODE_FIELDS
        ),
        "class_fractions": np.concatenate([tree.value[:, 0, :] for tree in trees]),
        "max_depth": np.array([tree.max_depth for tree in trees], dtype=np.int64),
    }


def _decode_random_forest(
    model: ModelArrays, feature_names: Sequence[str]
) -> RandomForestClassifier:
    """Rebuild a random forest from its stored trees."""
    forest = RandomForestClassifier(n_estimators=1, bootstrap=False, max_features=None)
    forest.fit(*_placeholder_data(model["classes"], feature_names))
    placeholder = forest.estimators_[0]
    tree_class, tree_args, tree_state = placeholder.tree_.__reduce__()

    template = tree_state["nodes"]
    node_tables = _decode_nodes(
        model,
        _RANDOM_FOREST_NODE_FIELDS,
        is_leaf=model["left_child"] == -1,
        template=template,
        template_is_leaf=template["left_child"] == -1,
    )
    fractions = np.split(model["class_fractions"], model["tree_offsets"][1:-1])
    forest.estimators_ = []
    for nodes, values, depth in zip(node_tables, fractions, model["max_depth"], strict=True):
        tree = tree_class(*tree_args)
        tree.__setstate__(
            {
                **tree_state,
                "max_depth": int(depth),
                "node_count": len(nodes),
                "nodes": nodes,
                "values": np.ascontiguousarray(values[:, np.newaxis, :]),
            }
        )
        member = copy.copy(placeholder)
        member.tree_ = tree
        forest.estimators_.append(member)
    forest.n_estimators = len(forest.estimators_)
    return forest


def _encode_hist_gradient_boosting(
    estimator: HistGradientBoostingClassifier,
) -> dict[str, npt.NDArray[typing.Any]]:
    """Return the node tables of every boosted tree and the baseline prediction."""
    trees = [tree.nodes for iteration in estimator._predictors for tree in iteration]
    if any(nodes["is_categorical"].any() for nodes in trees):
        raise ValueError("Models with categorical features cannot be saved.")
    return {
        "classes": estimator.classes_,
        **_encode_nodes(trees, _HIST_GRADIENT_BOOSTING_NODE_FIELDS),
        # one column per tree in a boosting iteration
        "baseline_prediction": estimator._baseline_prediction,
    }


def _decode_hist_gradient_boosting(
    model: ModelArrays, feature_names: Sequence[str]
) -> HistGradientBoostingClassifier:
    """Rebuild a HistGradientBoosting model from its stored trees."""
    estimator = HistGradientBoostingClassifier(max_iter=1, early_stopping=False)
    estimator.fit(*_placeholder_data(model["classes"], feature_names))
    placeholder = estimator._predictors[0][0]

    node_tables = _decode_nodes(
        model,
        _HIST_GRADIENT_BOOSTING_NODE_FIELDS,
        is_leaf=model["is_leaf"].astype(bool),
        template=placeholder.nodes,
        template_is_leaf=placeholder.nodes["is_leaf"].astype(bool),
    )
    predictors = []
    for nodes in node_tables:
        predictor = copy.copy(placeholder)
        predictor.nodes = nodes
        predictors.append(predictor)
    baseline = model["baseline_prediction"]
    per_iteration = baseline.shape[-1]
    estimator._predictors = [
        predictors[start : start + per_iteration]
        for start in range(0, len(predictors), per_iteration)
    ]
    estimator._baseline_prediction = baseline
    estimator.max_iter = len(estimator._predictors)
    return estimator


def _encode_xgboost(estimator: typing.Any) -> dict[str, npt.NDArray[typing.Any]]:
    """Return the model in XGBoost's UBJSON format."""
    return {"xgboost_ubj": np.frombuffer(estimator.get_booster().save_raw("ubj"), np.uint8)}


def _decode_xgboost(model: ModelArrays, feature_names: Sequence[str]) -> typing.Any:
    """Load a model from XGBoost's UBJSON format, which includes the feature names."""
    del feature_names
    import xgboost  # optional: may be missing or unloadable (e.g. macOS without libomp)

    estimator = xgboost.XGBClassifier()
    estimator.load_model(bytearray(model["xgboost_ubj"].tobytes()))
    return estimator


def _encode_lightgbm(estimator: typing.Any) -> dict[str, npt.NDArray[typing.Any]]:
    """Return the model in LightGBM's text format."""
    text = estimator.booster_.model_to_string()
    return {
        "classes": estimator.classes_,
        "lightgbm_text": np.frombuffer(text.encode(), np.uint8),
    }


def _decode_lightgbm(model: ModelArrays, feature_names: Sequence[str]) -> typing.Any:
    """Load a model from LightGBM's text format.

    The text describes only the booster, and ``LGBMClassifier`` cannot be built from
    one, so a placeholder fit supplies the rest of the classifier.
    """
    import lightgbm  # optional: installed with the extra-classifiers extra

    estimator = lightgbm.LGBMClassifier(n_estimators=1, verbose=-1, importance_type="gain")
    estimator.fit(*_placeholder_data(model["classes"], feature_names))
    estimator._Booster = lightgbm.Booster(model_str=model["lightgbm_text"].tobytes().decode())
    return estimator


def _encode_catboost(estimator: typing.Any) -> dict[str, npt.NDArray[typing.Any]]:
    """Return the model in CatBoost's binary format, plus its feature importances.

    CatBoost computes the importances while training and leaves them out of its format.
    """
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.cbm"
        estimator.save_model(str(path), format="cbm")
        content = path.read_bytes()
    return {
        "catboost_cbm": np.frombuffer(content, np.uint8),
        "feature_importances": np.asarray(estimator.feature_importances_, dtype=np.float64),
    }


def _decode_catboost(model: ModelArrays, feature_names: Sequence[str]) -> typing.Any:
    """Load a model from CatBoost's binary format, which includes the feature names."""
    del feature_names
    import catboost  # optional: installed with the extra-classifiers extra

    estimator = catboost.CatBoostClassifier()
    estimator.load_model(blob=model["catboost_cbm"].tobytes())
    # what CatBoostClassifier.feature_importances_ returns
    estimator._prediction_values_change = model["feature_importances"]
    return estimator


MODEL_CODECS: dict[ClassifierType, ModelCodec] = {
    ClassifierType.RANDOM_FOREST: ModelCodec(
        "scikit-learn", _encode_random_forest, _decode_random_forest
    ),
    ClassifierType.HIST_GRADIENT_BOOSTING: ModelCodec(
        "scikit-learn", _encode_hist_gradient_boosting, _decode_hist_gradient_boosting
    ),
    ClassifierType.XGBOOST: ModelCodec("xgboost", _encode_xgboost, _decode_xgboost),
    ClassifierType.LIGHTGBM: ModelCodec("lightgbm", _encode_lightgbm, _decode_lightgbm),
    ClassifierType.CATBOOST: ModelCodec("catboost", _encode_catboost, _decode_catboost),
}
