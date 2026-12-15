"""Which embedding BALE's map needs (``jabs.bale.embedding_params``)."""

from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from jabs.bale import embedding_params
from jabs.bale.embedding_params import (
    EmbeddingParams,
    effective_feature_lens,
    effective_forced_k,
    effective_space,
    effective_subtype_scope,
    embedding_needs_recompute,
    recompute_embedding,
)

PARAMS = EmbeddingParams(
    space="unsupervised",
    subtype_scope="pos_only",
    feature_lens="intrinsic",
    target_behavior=None,
    forced_k=None,
)


def test_effective_subtype_scope() -> None:
    """The chosen scope applies only in Sub-Types mode."""
    assert effective_subtype_scope("subtypes", "pos_only") == "pos_only"
    assert effective_subtype_scope("audit", "pos_only") == "all_labeled"


@pytest.mark.parametrize(
    ("mode", "lens_ui", "expected"),
    [
        ("subtypes", "posture", "posture"),
        ("subtypes", "classifier_weighted", "classifier_weighted"),
        ("subtypes", "rf_proximity", "all"),
        ("subtypes", "unknown", "intrinsic"),
        ("predict", "posture", "all"),
    ],
    ids=["lens", "weighted", "rf-proximity", "unknown", "other-mode"],
)
def test_effective_feature_lens(mode: str, lens_ui: str, expected: str) -> None:
    """Lens choices map to feature lenses; RF proximity uses all features."""
    assert effective_feature_lens(mode, lens_ui) == expected


def test_effective_forced_k() -> None:
    """A fixed group count applies only in Sub-Types mode."""
    assert effective_forced_k("subtypes", 4) == 4
    assert effective_forced_k("audit", 4) is None


@pytest.mark.parametrize(
    ("mode", "override", "lens_ui", "expected"),
    [
        ("audit", "unsupervised", "intrinsic", "unsupervised"),
        ("audit", "auto", "rf_proximity", "classifier"),
        ("subtypes", "auto", "rf_proximity", "rf_proximity"),
        ("subtypes", "auto", "classifier_weighted", "classifier"),
        ("subtypes", "auto", "posture", "unsupervised"),
    ],
    ids=["override", "other-mode", "rf-proximity", "weighted", "unsupervised"],
)
def test_effective_space(mode: str, override: str, lens_ui: str, expected: str) -> None:
    """The Space menu wins; otherwise Sub-Types follows its lens."""
    assert effective_space(mode, override, lens_ui) == expected


def _report(**emb: Any) -> SimpleNamespace:
    """Build a report whose embedding matches ``PARAMS``, with PCA only, unless given."""
    fields: dict[str, Any] = {
        "subtype_scope": "pos_only",
        "feature_lens": "intrinsic",
        "target_behavior": None,
        "forced_k": None,
        "coords_tsne_2d": None,
        "coords_mds_2d": None,
    }
    fields.update(emb)
    return SimpleNamespace(space="unsupervised", embedding=SimpleNamespace(**fields))


@pytest.mark.parametrize(
    ("report_kw", "params_kw", "projection", "expected"),
    [
        ({}, {}, "pca", False),
        ({}, {"space": "classifier"}, "pca", True),
        ({}, {"subtype_scope": "all_labeled"}, "pca", True),
        ({}, {"feature_lens": "social"}, "pca", True),
        ({}, {"target_behavior": "Grooming"}, "pca", True),
        ({}, {"forced_k": 3}, "pca", True),
        ({}, {}, "tsne", True),
        ({"coords_tsne_2d": object()}, {}, "tsne", False),
        ({}, {}, "mds", True),
        ({"coords_mds_2d": object()}, {}, "mds", False),
    ],
    ids=[
        "same",
        "space",
        "scope",
        "lens",
        "behavior",
        "k",
        "tsne-missing",
        "tsne-present",
        "mds-missing",
        "mds-present",
    ],
)
def test_embedding_needs_recompute(
    report_kw: dict[str, Any], params_kw: dict[str, Any], projection: str, expected: bool
) -> None:
    """A recompute is needed when a setting changed or a needed projection is missing."""
    params = EmbeddingParams(**{**PARAMS.__dict__, **params_kw})
    assert embedding_needs_recompute(_report(**report_kw), params, projection=projection) is (
        expected
    )


def test_embedding_needs_recompute_rf_proximity_needs_mds() -> None:
    """The RF proximity space needs MDS coordinates whatever the projection."""
    params = EmbeddingParams(**{**PARAMS.__dict__, "space": "rf_proximity"})
    report = _report()
    report.space = "rf_proximity"
    assert embedding_needs_recompute(report, params, projection="pca") is True


@pytest.mark.parametrize(
    ("space", "projection", "tsne", "mds"),
    [
        ("unsupervised", "pca", False, False),
        ("unsupervised", "tsne", True, False),
        ("unsupervised", "mds", False, True),
        ("rf_proximity", "pca", False, True),
    ],
)
def test_recompute_embedding(space: str, projection: str, tsne: bool, mds: bool) -> None:
    """Recomputing passes the settings and the projections the map needs to the engine."""
    params = EmbeddingParams(**{**PARAMS.__dict__, "space": space, "forced_k": 3})
    report = object()
    with mock.patch.object(embedding_params, "recompute_embedding_only") as engine:
        assert recompute_embedding(report, params, projection=projection) is engine.return_value
    engine.assert_called_once_with(
        report,
        space=space,
        subtype_scope="pos_only",
        feature_lens="intrinsic",
        target_behavior=None,
        compute_tsne=tsne,
        compute_mds=mds,
        forced_k=3,
    )
