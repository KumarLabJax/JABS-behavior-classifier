"""Data models for the Bout Continuum visualizer (`jabs.continuum`)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from jabs.bale.models import (
    BoutFeatureMatrix,
    BoutRecord,
    ClusterAndEmbeddingResult,
    ConfusionAndOutlierResult,
    FeatureLens,
    RepresentationSpace,
)

logger = logging.getLogger(__name__)

ContinuumViewMode = Literal["review", "continuum", "rows", "paired", "neighbors"]
AlignmentMode = Literal["onset_12h", "spine_locked"]
TemporalSyncMode = Literal["peak_motion", "onset"]
CohortScope = Literal["labeled_only", "preds_only", "labeled_and_preds", "bookmarks"]
FocusBand = Literal["border_zone", "full_spectrum", "all_classes_tour"]
PairedOrderMode = Literal["shared_axis", "matched_twins"]
BvLensKey = Literal[
    "classifier_weighted",
    "rf_proximity",
    "intrinsic",
    "locomotion",
    "posture",
    "social",
]
EmbeddingOrderMethod = Literal[
    "typical_to_outlier",
    "confusion",
    "contrast_axis",
    "pca",
    "mds",
    "tsne",
    "bale_outlier",
]
ReviewDensity = Literal["large", "standard", "compact"]
ALL_BEHAVIORS_KEY = "__ALL__"


@dataclass(frozen=True)
class FilterOption:
    """Selectable BALE triage or hashtag comment filter entry for BV controls."""

    key: str
    label: str
    count: int
    requires_supervised: bool = False
    group: str = "checks"


@dataclass(frozen=True)
class BufferWindowConfig:
    """Pre- and post-bout context buffer configuration in physical seconds."""

    pre_seconds: float = 0.2
    post_seconds: float = 0.2
    max_clip_seconds: float = 6.0


@dataclass(frozen=True)
class ClipCacheKey:
    """Immutable cache key identifying decoded pixels and alignment geometry for a bout."""

    video: str
    identity: int
    start_frame: int
    end_frame: int
    alignment_mode: AlignmentMode
    sync_mode: TemporalSyncMode
    pre_ms: int
    post_ms: int
    tile_size_px: int
    arena_size_px: int


@dataclass(frozen=True)
class DecodedClipFrames:
    """Immutable cached pixel and timing payload independent of label or rank metadata."""

    egocentric_rgb: npt.NDArray[np.uint8]
    arena_gray: npt.NDArray[np.uint8]
    relative_time_sec: npt.NDArray[np.float64]
    bout_start_sec: float
    bout_end_sec: float
    actual_fps: float
    anchor_frame: int
    context_start_frame: int
    context_end_frame: int
    alignment_mode: AlignmentMode
    unrotated_fallback: bool

    @property
    def nbytes(self) -> int:
        """Total pixel and timing byte footprint."""
        return int(
            self.egocentric_rgb.nbytes + self.arena_gray.nbytes + self.relative_time_sec.nbytes
        )


@dataclass(frozen=True)
class ContinuumSample:
    """Single selected bout positioned inside a Bout Continuum comparison grid."""

    bout_index: int
    record: BoutRecord
    continuum_score: float
    rank: int
    role_tag: str
    anchor_frame: int
    fps: float
    context_start_frame: int
    context_end_frame: int
    grid_row: int = 0
    grid_col: int = 0


@dataclass(frozen=True)
class GridPlacement:
    """Positioned bout candidate inside a Behavior Grid or Matched Twins layout."""

    bout_index: int
    role_tag: str
    continuum_score: float
    grid_row: int
    grid_col: int


@dataclass(frozen=True)
class ReviewPageMeta:
    """Pagination and ordering metadata for Single-Behavior Review Mode."""

    behavior: str
    page_index: int
    page_count: int
    page_size: int
    total_bouts: int
    start_rank: int
    end_rank: int
    descending: bool


@dataclass(frozen=True)
class ContinuumCohortBundle:
    """Per-scope cached BALE feature matrix and diagnostics computed once per scope."""

    scope: CohortScope
    feature_matrix: BoutFeatureMatrix
    diagnostics: ConfusionAndOutlierResult
    available_classes: tuple[str, ...]
    is_multiclass: bool
    has_supervised_model: bool
    skipped_stale_cache_count: int
    comment_tags_by_bout: tuple[tuple[str, ...], ...] = ()
    comment_summaries_by_bout: tuple[str, ...] = ()


@dataclass(frozen=True)
class RepresentationView:
    """Cached BALE representation space and embedding projection over a cohort bundle."""

    lens_key: BvLensKey
    feature_lens: FeatureLens
    space: RepresentationSpace
    X_repr: npt.NDArray[np.float32]
    rf_proximity: npt.NDArray[np.float32] | None
    embedding: ClusterAndEmbeddingResult


@dataclass(frozen=True)
class ContinuumCohort:
    """Standardized bout feature cohort and class inventory for similarity ordering."""

    records: list[BoutRecord]
    X_std: npt.NDArray[np.float64]
    feature_names: list[str]
    available_classes: list[str]
    is_multiclass: bool
    skipped_stale_cache_count: int
    rf_proximity: npt.NDArray[np.float32] | None = None
    outlier_scores: npt.NDArray[np.float64] | None = None
    coords_pca_2d: npt.NDArray[np.float32] | None = None
    coords_mds_2d: npt.NDArray[np.float32] | None = None
    coords_tsne_2d: npt.NDArray[np.float32] | None = None
    lens_key: BvLensKey = "intrinsic"
    has_supervised_model: bool = False
    confusion_scores: npt.NDArray[np.float64] | None = None
    oof_mean_probs: npt.NDArray[np.float64] | None = None
    outlier_votes: npt.NDArray[np.int32] | None = None
    ood_scores: npt.NDArray[np.float64] | None = None
    has_boundary_issue: npt.NDArray[np.bool_] | None = None
    oof_top_class: tuple[str, ...] = ()
    comment_tags_by_bout: tuple[tuple[str, ...], ...] = ()
    comment_summaries_by_bout: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContinuumSelectionResult:
    """Ordered list of bouts and metadata returned for a view configuration."""

    samples: list[ContinuumSample]
    class_a: str
    class_b: str
    mode: ContinuumViewMode
    focus_band: FocusBand
    cohort_size_a: int
    cohort_size_b: int
    anchor_bout_index: int | None
    row_behaviors: tuple[str, ...] = ()
    n_cols: int = 5
    order_method: EmbeddingOrderMethod = "contrast_axis"
    review_meta: ReviewPageMeta | None = None


@dataclass(frozen=True)
class EgocentricTransform:
    """Per-frame 2D rigid alignment parameters mapping arena pixels to 12 o'clock."""

    center_x: float
    center_y: float
    angle_rad: float
    crop_size_px: float
    valid: bool
    unrotated_fallback: bool


@dataclass(frozen=True)
class TileFrameBuffer:
    """Pre-cropped egocentric and arena-context frame buffers for one bout tile."""

    sample: ContinuumSample
    egocentric_rgb: npt.NDArray[np.uint8]
    arena_gray: npt.NDArray[np.uint8]
    relative_time_sec: npt.NDArray[np.float64]
    bout_start_sec: float
    bout_end_sec: float
    actual_fps: float
    alignment_mode: AlignmentMode
    unrotated_fallback: bool
