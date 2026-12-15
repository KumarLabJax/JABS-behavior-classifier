"""Interactive non-modal BALE - Bout & Label Explorer Dialog (`Ctrl+Shift+B`).

Simplified 4-Mode Triage & Screening workflow
(`1. Audit Labels` | `2. Review Predictions` | `3. Sub-Types` | `4. Videos`)
with `< 25 ms` in-place relabeling, whole-video 50k-style outlier & zero-behavior screening,
user-controlled bout/video selection & one-way Picker -> Video linking,
1-click video clip playback (`Space`), frame-probability / whole-video timeline click scrubbing,
JABS Set1/Binary color parity, and macOS ARM64 PySide6 safety.
"""

from __future__ import annotations

import contextlib
import logging
import math
import re
import textwrap
import threading
import time
import warnings
from collections.abc import Callable, Sequence, Sized
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.path import Path as MplPath
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from shiboken6 import isValid as _shiboken_is_valid

from jabs.bale import (
    DEFAULT_BOUTS_TSV_HEADER,
    DEFAULT_NEAREST_BOUTS_LIMIT,
    DEFAULT_TAG_COLOR,
    DEFAULT_VIDEO_FPS,
    BaleReport,
    BaleUndoStack,
    BatchBoutEditItem,
    BatchEditAction,
    BoutRecord,
    BoutSpatialResult,
    CVGroupImpact,
    EditAction,
    ExaminedBoutStore,
    FeatureLens,
    ProjectionMethod,
    RepresentationSpace,
    SubtypeScope,
    VideoMetricSource,
    VideoScreenerReport,
    VideoScreeningPreset,
    VideoSummaryRecord,
    apply_batch_bout_edits,
    apply_bout_edit,
    build_batch_edit_items,
    classify_video_outliers,
    collect_video_panel_spans,
    draw_arena_static_landmarks,
    evaluate_batch_cv_group_impact,
    evaluate_cv_group_impact,
    export_bale_summary_figure,
    extract_bout_spatial_locations,
    filter_batch_action_indices,
    filter_video_records,
    format_bout_tsv_row,
    format_bouts_tsv,
    frames_to_seconds,
    is_manual_label,
    load_bout_pose_trajectory,
    matches_tag_filter,
    nearest_bouts,
    normalize_tag_selection,
    recompute_embedding_only,
    relabel_record,
    resolve_video_animal_id,
    resolve_video_fps,
    run_bale,
    scale_bale_feature_matrix,
    select_batch_targets,
    simulate_track_count_delta,
    summarize_cv_track_counts,
    summarize_project_videos,
    tally_comment_tags,
)
from jabs.bale.comment_tags import (
    UNTAGGED_FILTER_KEY,
    VideoCommentAnnotation,
    build_comment_search_text,
    format_comment_summary,
)
from jabs.bale.relabel_guard import (
    MIN_DUAL_CLASS_CV_TRACKS,
    MIN_DUAL_CLASS_FRAMES_PER_TRACK,
    _project_cv_grouping,
    collect_multiclass_counts_by_behavior,
    refresh_multiclass_video_counts,
    summarize_multiclass_counts_by_behavior,
)
from jabs.bale.spatial_localization import clear_spatial_cache
from jabs.bale.trajectory_and_export import clear_pose_cache
from jabs.behavior_search import SearchHit
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode
from jabs.project import TrackLabels
from jabs.ui.colors import BEHAVIOR_COLOR, NOT_BEHAVIOR_COLOR, make_behavior_color_map

from .bale_batch_dialog import BatchLabelConfirmDialog
from .bale_menu_help import MenuHoverHelpController
from .bale_theme import (
    AMBER_ACCENT,
    AMBER_TEXT,
    ANY_TAG_BTN_QSS,
    BALE_MPL_RC,
    BORDER_CONTROL,
    BORDER_INNER,
    DIALOG_QSS,
    DIALOG_WINDOW_QSS,
    FILTER_ACTIVE_TOOL_QSS,
    FILTER_ALL_BTN_QSS,
    FILTER_INACTIVE_TOOL_QSS,
    FILTER_ONLY_BTN_QSS,
    FILTER_POPUP_QSS,
    FILTER_RESET_BTN_QSS,
    FOOTER_BAR_QSS,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    INK_SUBTLE,
    ISSUE_SEVERITY_STYLES,
    PAPER_BG,
    PLAY_CLIP_QUIET_CSS,
    PLUM_TAG_TEXT,
    RECALC_BUSY_BTN_QSS,
    RECALC_DIRTY_BTN_QSS,
    SAGE_ACCENT,
    SAGE_DARK,
    SECONDARY_ACTION_BTN_QSS,
    SEEN_ACTIVE_BTN_QSS,
    SELECTED_SAGE_BG,
    SETTINGS_BTN_QSS,
    SLATE_BLUE_ACCENT,
    SLATE_STEEL_ACCENT,
    SPINNER_ARC_COLOR,
    SPINNER_TRACK_COLOR,
    STONE_BG,
    SUB_BAR_QSS,
    TABLE_QSS,
    TERRACOTTA_ACCENT,
    TODO_TOGGLE_BTN_QSS,
    TOP_BAR_QSS,
    UNBIASED_ACTION_BTN_QSS,
    UTIL_BTN_QSS,
    IssueSeverity,
    clear_icon_cache,
    cv_badge_qss,
    make_color_dot_icon,
    make_monochrome_svg_icon,
)
from .bale_widgets import (
    ActiveFilterChipsBar,
    BoutInspectorCard,
    ClosestBoutRowDisplay,
    ClosestBoutsPanel,
    ElidedLabel,
    FlowLayout,
    MapOverlayToolbar,
)
from .message_dialog import MessageDialog
from .user_guide_dialog import UserGuideDialog

if TYPE_CHECKING:
    from jabs.project import Project, VideoLabels
    from jabs.ui.main_window.central_widget import CentralWidget

logger = logging.getLogger(__name__)


class _SortableTableItem(QtWidgets.QTableWidgetItem):
    """QTableWidgetItem that sorts by an explicit Python key without Qt QVariant marshaling."""

    def __init__(self, text: str = "", sort_key: Any = None) -> None:
        super().__init__(text)
        self._sort_key: Any = sort_key

    def __lt__(self, other: QtWidgets.QTableWidgetItem) -> bool:
        a = getattr(self, "_sort_key", None)
        b = getattr(other, "_sort_key", None)
        if a is not None and b is not None:
            try:
                return bool(a < b)
            except TypeError:
                pass
        return self.text().lower() < other.text().lower()


ExplorerWorkflowMode = Literal["audit", "predict", "subtypes", "videos"]
QueueFilterMode = Literal["needs_review", "label_edges", "all", "reviewed"]
VideoQuickPillMode = Literal["all", "high_frames", "high_bouts", "zero_all", "any_outlier"]
ScatterDragMode = Literal["box", "lasso", "zoom"]
InspectorViewMode = Literal["prob", "feat", "pose", "clusters"]

_VIDEO_BUCKET_SEVERITY: dict[str, IssueSeverity] = {
    "E1 High Frames & Bouts": "info",
    "E1 High Frames": "info",
    "E1 High Bouts": "info",
    "E1 Chiral Asymmetry": "tag",
    "E2 Long Bout": "info",
    "E3a+E3b Uncertain": "error",
    "E3a Low-Conf Beh": "error",
    "E3b Near-Miss None": "warn",
    "E4 Fragile / Disagree": "error",
    "E5 Zero (+ Near-Miss)": "warn",
    "E5 Zero (High-Conf)": "ok",
    "E5 Zero Behavior": "neutral",
    "Normal": "neutral",
}

_VIDEO_BUCKET_DISPLAY: dict[str, str] = {
    "E1 High Frames & Bouts": "High Time & Bouts",
    "E1 High Frames": "High Behavior Time",
    "E1 High Bouts": "High Bout Count",
    "E1 Chiral Asymmetry": "Left/Right Imbalance",
    "E2 Long Bout": "Long Bout",
    "E3a+E3b Uncertain": "Uncertain & Near-Miss",
    "E3a Low-Conf Beh": "Uncertain Bouts",
    "E3b Near-Miss None": "Possible Missed Bouts",
    "E4 Fragile / Disagree": "Borderline Filter Shift",
    "E5 Zero (+ Near-Miss)": "Zero (Possible Miss)",
    "E5 Zero (High-Conf)": "Zero (High Conf)",
    "E5 Zero Behavior": "Zero Behavior",
    "Normal": "Normal",
}


def _display_video_bucket(bucket: str) -> str:
    """Return a plain behavioral label for an internal video screening bucket."""
    return _VIDEO_BUCKET_DISPLAY.get(str(bucket), str(bucket))


def _format_elapsed_duration(ms: float) -> str:
    """Format elapsed milliseconds cleanly as `12.3 s` when >= 1 second or `840 ms`."""
    val = max(0.0, float(ms))
    if val >= 1000.0:
        return f"{val / 1000.0:.1f} s"
    return f"{val:.0f} ms"


_FEATURE_LABEL_REPLACEMENTS = (
    ("centroid_velocity_mag", "centroid speed"),
    ("angular_velocity", "ang vel"),
    ("huddle_features", "huddle"),
    ("pairwise_distances", "dist"),
    ("shape_descriptor", "shape"),
    ("point_speeds", "speed"),
    ("hu_moments", "hu"),
    ("connected group size", "grp sz"),
    ("angles", "angle"),
)


def _short_feature_label(name: str, max_len: int = 20) -> str:
    """Shorten verbose JABS per-frame feature statistic names for compact plots."""
    txt = str(name)
    for stat_suf, short_suf in (
        ("_mean", " mean"),
        ("_q10", " p10"),
        ("_q25", " p25"),
        ("_q50", " p50"),
        ("_q75", " p75"),
        ("_q90", " p90"),
        ("_mad", " mad"),
        ("_iqr", " iqr"),
    ):
        if txt.endswith(stat_suf):
            txt = txt[: -len(stat_suf)] + short_suf
            break
    for src, dst in _FEATURE_LABEL_REPLACEMENTS:
        txt = txt.replace(src, dst)
    txt = " ".join(txt.split())
    if len(txt) <= max_len:
        return txt
    return f"{txt[: max(4, max_len - 1)].rstrip()}…"


_PLAIN_BODY_PARTS: tuple[tuple[str, str], ...] = (
    ("RIGHT_REAR_PAW", "R Rear"),
    ("LEFT_REAR_PAW", "L Rear"),
    ("RIGHT_FRONT_PAW", "R Front"),
    ("LEFT_FRONT_PAW", "L Front"),
    ("CENTER_SPINE", "Spine"),
    ("BASE_NECK", "Neck"),
    ("BASE_TAIL", "Tail Base"),
    ("MID_TAIL", "Mid Tail"),
    ("TIP_TAIL", "Tail Tip"),
    ("LEFT_EAR", "L Ear"),
    ("RIGHT_EAR", "R Ear"),
    ("NOSE", "Nose"),
)


def _plain_feature_label(name: str, max_len: int = 16) -> str:
    """Convert raw pose/kinematic feature names into short plain-English labels."""
    txt = str(name)
    for stat_suf in (
        "_median",
        "_mean",
        "_mad",
        "_iqr",
        "_std",
        "_q10",
        "_q25",
        "_q50",
        "_q75",
        "_q90",
    ):
        if txt.endswith(stat_suf):
            txt = txt[: -len(stat_suf)]
            break
    for stat_word in (" median", " mean", " mad", " iqr"):
        if txt.endswith(stat_word):
            txt = txt[: -len(stat_word)]
            break
    if "ellipse_major_length" in txt:
        return "Body Length"
    if "ellipse_minor_length" in txt:
        return "Body Width"
    if "ellipse_ratio" in txt:
        return "Body Aspect"
    if "hole_area_ratio" in txt:
        return "Contour Gaps"
    for raw_part, plain_part in _PLAIN_BODY_PARTS:
        txt = txt.replace(raw_part, plain_part)
    txt = txt.replace("pairwise_distances", "Dist").replace("shape_descriptor", "Shape")
    txt = txt.replace("centroid_velocity_mag", "Speed").replace("angular_velocity", "Turn Rate")
    txt = txt.replace("point_speeds", "Speed").replace("huddle_features", "Huddle")
    txt = txt.replace("hu_moments", "Shape Hu").replace("moments hu", "Shape Hu")
    if txt.startswith("Dist ") and "-" in txt:
        txt = f"{txt.removeprefix('Dist ').strip()} Dist"
    elif txt.startswith("dist ") and "-" in txt:
        txt = f"{txt.removeprefix('dist ').strip()} Dist"
    txt = " ".join(txt.replace("_", " ").split())
    if len(txt) <= max_len:
        return txt
    return f"{txt[: max(4, max_len - 1)].rstrip()}…"


# High-contrast, colorblind-aware cluster palette (restrained journal tones)
_CLUSTER_PALETTE: tuple[str, ...] = (
    "#1E40AF",
    "#0F766E",
    "#B91C1C",
    "#7C3AED",
    "#C2410C",
    "#0369A1",
    "#4D7C0F",
    "#BE185D",
)

_CAGE_DATE_RE = re.compile(r"(cage_\d+).*?(\d{4}-(\d{2}-\d{2}))[._](\d{2})[._](\d{2})")


def _short_video_name(video: str) -> str:
    """Format long JABS filenames into scannable `cage • MM-DD HH:MM` labels."""
    m = _CAGE_DATE_RE.search(video)
    if m:
        return f"{m.group(1)} • {m.group(3)} {m.group(4)}:{m.group(5)}"
    stem = Path(video).stem
    if stem.endswith(".top"):
        stem = stem[:-4]
    return stem if len(stem) <= 28 else f"{stem[:14]}…{stem[-11:]}"


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    """Return natural singular/plural text (e.g. `1 bout` vs. `4 bouts`)."""
    form = singular if int(count) == 1 else (plural or f"{singular}s")
    return f"{int(count)} {form}"


MAX_CLOSEST_BOUTS = 10


def _qcolor_to_hex(color: QtGui.QColor, darken_light: bool = True) -> str:
    """Convert a `QColor` to hex, slightly darkening bright yellow fills for white plots."""
    r, g, b = color.red(), color.green(), color.blue()
    if darken_light and (0.2126 * r + 0.7152 * g + 0.0722 * b) > 210:
        return "#CA8A04"  # readable warm gold for Set1 Yellow on white background
    return f"#{r:02X}{g:02X}{b:02X}"


class _BaleWorkerSignals(QtCore.QObject):
    """Signals emitted by the background `QRunnable` explorer worker."""

    finished = QtCore.Signal(object, bool)  # BaleReport, included_preds
    error = QtCore.Signal(str)


class _VideoScreenerSignals(QtCore.QObject):
    """Signals emitted by the background Mode 4 video screener worker."""

    finished = QtCore.Signal(object, object, int)  # VideoScreenerReport, key, req_id
    cancelled = QtCore.Signal(int)  # req_id
    error = QtCore.Signal(str, int)  # err_msg, req_id


class _ExplorerComputeTask(QtCore.QRunnable):
    """Background worker task for `run_bale` so the Qt GUI thread never blocks."""

    def __init__(
        self,
        project: Project,
        behavior: str | None,
        *,
        include_positive: bool,
        include_negative: bool,
        include_all_multiclass: bool,
        include_predictions: bool,
        max_predicted_bouts: int,
        space: RepresentationSpace,
        subtype_scope: SubtypeScope = "all_labeled",
        feature_lens: FeatureLens = "all",
        target_behavior: str | None = None,
        forced_k: int | None = None,
        compute_tsne: bool = False,
        compute_mds: bool = False,
        compute_spatial: bool = False,
    ) -> None:
        super().__init__()
        self.project = project
        self.behavior = behavior
        self.include_positive = include_positive
        self.include_negative = include_negative
        self.include_all_multiclass = include_all_multiclass
        self.include_predictions = include_predictions
        self.max_predicted_bouts = max_predicted_bouts
        self.space = space
        self.subtype_scope = subtype_scope
        self.feature_lens = feature_lens
        self.target_behavior = target_behavior
        self.forced_k = forced_k
        self.compute_tsne = compute_tsne
        self.compute_mds = compute_mds
        self.compute_spatial = compute_spatial
        self.cancel_event = threading.Event()
        self.signals = _BaleWorkerSignals()

    def run(self) -> None:
        if self.cancel_event.is_set():
            return
        try:
            report = run_bale(
                self.project,
                self.behavior,
                include_positive=self.include_positive,
                include_negative=self.include_negative,
                include_all_multiclass=self.include_all_multiclass,
                include_predictions=self.include_predictions,
                max_predicted_bouts=self.max_predicted_bouts,
                space=self.space,
                subtype_scope=self.subtype_scope,
                feature_lens=self.feature_lens,
                target_behavior=self.target_behavior,
                forced_k=self.forced_k,
                compute_tsne=self.compute_tsne,
                compute_mds=self.compute_mds,
                compute_spatial=self.compute_spatial,
                cancel_event=self.cancel_event,
            )
            if self.cancel_event.is_set():
                return
            with contextlib.suppress(RuntimeError):
                self.signals.finished.emit(report, self.include_predictions)
        except Exception as exc:
            if self.cancel_event.is_set():
                return
            logger.exception("BALE background task failed")
            with contextlib.suppress(RuntimeError):
                self.signals.error.emit(str(exc))


class _SpatialWorkerSignals(QtCore.QObject):
    """Signals emitted by the lazy arena spatial-localization worker."""

    finished = QtCore.Signal(int, object)  # req_id, BoutSpatialResult
    cancelled = QtCore.Signal(int)  # req_id
    error = QtCore.Signal(int, str)


class _SpatialComputeTask(QtCore.QRunnable):
    """Background worker computing arena coordinates off the Qt GUI thread."""

    def __init__(
        self,
        req_id: int,
        project: Project,
        records: list[BoutRecord],
    ) -> None:
        super().__init__()
        self.req_id = int(req_id)
        self.project = project
        self.records = list(records)
        self.cancel_event = threading.Event()
        self.signals = _SpatialWorkerSignals()

    def run(self) -> None:
        if self.cancel_event.is_set():
            with contextlib.suppress(RuntimeError):
                self.signals.cancelled.emit(self.req_id)
            return
        try:
            res = extract_bout_spatial_locations(
                self.project, self.records, cancel_event=self.cancel_event
            )
            if self.cancel_event.is_set():
                with contextlib.suppress(RuntimeError):
                    self.signals.cancelled.emit(self.req_id)
                return
            with contextlib.suppress(RuntimeError):
                self.signals.finished.emit(self.req_id, res)
        except Exception as exc:
            if self.cancel_event.is_set():
                with contextlib.suppress(RuntimeError):
                    self.signals.cancelled.emit(self.req_id)
                return
            logger.exception("BALE spatial localization failed")
            with contextlib.suppress(RuntimeError):
                self.signals.error.emit(self.req_id, str(exc))


class _VideoScreenerTask(QtCore.QRunnable):
    """Background worker task for `summarize_project_videos` so the GUI never blocks."""

    def __init__(
        self,
        project: Project,
        behavior: str | None,
        *,
        include_all_multiclass: bool,
        use_postprocessed: bool = True,
        source: VideoMetricSource = "predictions",
        key: tuple[str, bool] = ("", False),
        req_id: int = 0,
    ) -> None:
        super().__init__()
        self.project = project
        self.behavior = behavior
        self.include_all_multiclass = include_all_multiclass
        self.use_postprocessed = use_postprocessed
        self.source = source
        self.key = key
        self.req_id = int(req_id)
        self.cancel_event = threading.Event()
        self.signals = _VideoScreenerSignals()

    def run(self) -> None:
        if self.cancel_event.is_set():
            with contextlib.suppress(RuntimeError):
                self.signals.cancelled.emit(self.req_id)
            return
        try:
            report = summarize_project_videos(
                self.project,
                self.behavior,
                include_all_multiclass=self.include_all_multiclass,
                use_postprocessed=self.use_postprocessed,
                source=self.source,
                cancel_event=self.cancel_event,
            )
            if self.cancel_event.is_set():
                with contextlib.suppress(RuntimeError):
                    self.signals.cancelled.emit(self.req_id)
                return
            with contextlib.suppress(RuntimeError):
                self.signals.finished.emit(report, self.key, self.req_id)
        except Exception as exc:
            if self.cancel_event.is_set():
                with contextlib.suppress(RuntimeError):
                    self.signals.cancelled.emit(self.req_id)
                return
            logger.exception("BALE video screener task failed")
            with contextlib.suppress(RuntimeError):
                self.signals.error.emit(str(exc), self.req_id)


_BatchLabelConfirmDialog = BatchLabelConfirmDialog
_ElidedLabel = ElidedLabel
_FlowLayout = FlowLayout
_FILTER_UNSET: Any = object()


class _FilterPopup(QtWidgets.QFrame):
    """Floating frameless popup container tracking dismiss time for toggle-button debouncing."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Initialize the floating frameless filter popup frame."""
        super().__init__(
            parent,
            Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint,
        )
        self.setObjectName("baleFilterPopup")
        self.setStyleSheet(FILTER_POPUP_QSS)
        self.last_closed_monotonic: float = 0.0

    def hideEvent(self, event: QtGui.QHideEvent) -> None:
        """Record dismiss timestamp so clicking the anchor button toggles instead of reopening."""
        self.last_closed_monotonic = time.monotonic()
        super().hideEvent(event)


class _CategoryFilterButton(QtWidgets.QToolButton):
    """Stay-open multi-select category & state filter popup button shared by Map and Queue bars."""

    def __init__(
        self,
        *,
        get_spec_fn: Callable[[], dict[str, Any]],
        on_toggle_fn: Callable[[str, str, bool], None],
        on_solo_fn: Callable[[str, str], None],
        on_section_all_fn: Callable[[str], None],
        on_reset_all_fn: Callable[[], None],
        on_section_extra_fn: Callable[[str], None] | None = None,
        max_width: int = 235,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """Initialize the stay-open multi-select category filter button and scroll popup."""
        super().__init__(parent)
        self._get_spec_fn = get_spec_fn
        self._on_toggle_fn = on_toggle_fn
        self._on_solo_fn = on_solo_fn
        self._on_section_all_fn = on_section_all_fn
        self._on_section_extra_fn = on_section_extra_fn
        self._on_reset_all_fn = on_reset_all_fn
        self._schema_sig: tuple[Any, ...] | None = None
        self._checkboxes: dict[tuple[str, str], QtWidgets.QCheckBox] = {}
        self._only_buttons: dict[tuple[str, str], QtWidgets.QPushButton] = {}
        self._section_all_buttons: dict[str, QtWidgets.QPushButton] = {}
        self._section_extra_buttons: dict[str, QtWidgets.QPushButton] = {}
        self._footer_summary_label: QtWidgets.QLabel | None = None
        self._reset_btn: QtWidgets.QPushButton | None = None

        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMaximumWidth(int(max_width))
        self.setText("Filter: All ▾")
        self.setToolTip("Combine behavior classes, review states, and selection cohorts")

        self._popup = _FilterPopup(self)
        popup_layout = QtWidgets.QVBoxLayout(self._popup)
        popup_layout.setContentsMargins(1, 1, 1, 1)
        popup_layout.setSpacing(0)

        self._scroll = QtWidgets.QScrollArea(self._popup)
        self._scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._scroll.viewport().setStyleSheet(f"background-color: {PAPER_BG};")
        popup_layout.addWidget(self._scroll)

        self._panel = QtWidgets.QWidget()
        self._panel.setStyleSheet(f"background-color: {PAPER_BG};")
        self._panel_layout = QtWidgets.QVBoxLayout(self._panel)
        self._panel_layout.setContentsMargins(12, 10, 12, 10)
        self._panel_layout.setSpacing(6)
        self._scroll.setWidget(self._panel)

        self.clicked.connect(self._on_button_clicked)
        self.apply_button_appearance("Filter: All ▾", "", is_filtered=False)

    def popup_widget(self) -> QtWidgets.QFrame:
        """Return the floating popup container widget."""
        return self._popup

    def _on_button_clicked(self) -> None:
        """Toggle popup visibility while debouncing immediate reopen after focus-loss dismiss."""
        if self._popup.isVisible():
            self._popup.hide()
            return
        if time.monotonic() - self._popup.last_closed_monotonic < 0.22:
            return
        self.open_popup()

    def open_popup(self) -> None:
        """Populate, size, position within screen bounds, and show the filter popup."""
        self.sync_menu_contents()
        self._resize_popup_to_contents()
        pos = self.mapToGlobal(QtCore.QPoint(0, self.height() + 2))
        screen = (
            QtGui.QGuiApplication.screenAt(pos)
            or self.screen()
            or QtWidgets.QApplication.primaryScreen()
        )
        if screen is not None:
            avail = screen.availableGeometry()
            pop_w = self._popup.width()
            pop_h = self._popup.height()
            if pos.y() + pop_h > avail.bottom():
                above_y = self.mapToGlobal(QtCore.QPoint(0, -pop_h - 2)).y()
                if above_y >= avail.top():
                    pos.setY(above_y)
                else:
                    pos.setY(max(avail.top(), avail.bottom() - pop_h))
            if pos.x() + pop_w > avail.right():
                pos.setX(max(avail.left(), avail.right() - pop_w))
            if pos.x() < avail.left():
                pos.setX(avail.left())
        self._popup.move(pos)
        self._popup.show()
        self._popup.raise_()

    def apply_button_appearance(self, text: str, tooltip: str, *, is_filtered: bool) -> None:
        """Update button summary label, tooltip, and active-filter highlight styling."""
        self.setText(text)
        self.setToolTip(
            tooltip or "Combine behavior classes, review states, and selection cohorts"
        )
        self.setStyleSheet(FILTER_ACTIVE_TOOL_QSS if is_filtered else FILTER_INACTIVE_TOOL_QSS)

    def sync_menu_contents(self) -> None:
        """Build rows on schema change or refresh checkmarks and counts in-place."""
        spec = self._get_spec_fn()
        sections: list[dict[str, Any]] = spec["sections"]
        sig = tuple((s["group"], tuple(r["key"] for r in s["rows"])) for s in sections)
        if sig != self._schema_sig:
            self._rebuild_panel_widgets(spec)
            self._schema_sig = sig
        else:
            self._update_panel_widgets_in_place(spec)

    def sync_open_panel_in_place(self, spec: dict[str, Any] | None = None) -> None:
        """Refresh checkmarks and counts, or rebuild and resize if schema changed while open."""
        active_spec = self._get_spec_fn() if spec is None else spec
        sections: list[dict[str, Any]] = active_spec["sections"]
        sig = tuple((s["group"], tuple(r["key"] for r in s["rows"])) for s in sections)
        if sig != self._schema_sig:
            if self._popup.isVisible():
                self._rebuild_panel_widgets(active_spec)
                self._schema_sig = sig
            return
        if self._checkboxes:
            self._update_panel_widgets_in_place(active_spec)

    def _on_section_all_clicked(self) -> None:
        """Reset all rows in the clicked filter section to their inclusive state."""
        sender = self.sender()
        if isinstance(sender, QtWidgets.QPushButton):
            group = sender.property("filter_group")
            if isinstance(group, str) and group:
                self._on_section_all_fn(group)

    def _on_section_extra_clicked(self) -> None:
        """Trigger the optional secondary section header action (e.g., `Any Tag`)."""
        sender = self.sender()
        if isinstance(sender, QtWidgets.QPushButton) and self._on_section_extra_fn is not None:
            group = sender.property("filter_group")
            if isinstance(group, str) and group:
                self._on_section_extra_fn(group)

    def _on_checkbox_toggled(self, checked: bool) -> None:
        """Forward row checkbox state changes to the parent dialog filter handler."""
        sender = self.sender()
        if isinstance(sender, QtWidgets.QCheckBox):
            group = sender.property("filter_group")
            key = sender.property("filter_key")
            if isinstance(group, str) and isinstance(key, str):
                self._on_toggle_fn(group, key, bool(checked))

    def _on_only_clicked(self) -> None:
        """Solo the clicked filter row within its section via the parent handler."""
        sender = self.sender()
        if isinstance(sender, QtWidgets.QPushButton):
            group = sender.property("filter_group")
            key = sender.property("filter_key")
            if isinstance(group, str) and isinstance(key, str):
                self._on_solo_fn(group, key)

    def _clear_layout_items(self, layout: QtWidgets.QLayout) -> None:
        """Recursively detach and schedule deletion for all child widgets and sublayouts."""
        while layout.count():
            item = layout.takeAt(0)
            if item is None:
                continue
            child_widget = item.widget()
            if child_widget is not None:
                child_widget.hide()
                child_widget.setParent(None)
                child_widget.deleteLater()
            child_layout = item.layout()
            if child_layout is not None:
                self._clear_layout_items(child_layout)

    def _resize_popup_to_contents(self) -> None:
        """Measure polished layout height and size popup cleanly within available screen height."""
        self._panel.ensurePolished()
        for child in self._panel.findChildren(QtWidgets.QWidget):
            child.ensurePolished()
        self._panel_layout.invalidate()
        self._panel_layout.activate()
        content_sz = (
            self._panel_layout.sizeHint()
            .expandedTo(self._panel.sizeHint())
            .expandedTo(self._panel_layout.minimumSize())
        )
        screen = self.screen() or QtWidgets.QApplication.primaryScreen()
        avail_h = screen.availableGeometry().height() if screen is not None else 720
        max_h = max(240, min(580, avail_h - 48))
        needs_scroll = (content_sz.height() + 10) > max_h
        target_w = max(310, min(460, content_sz.width() + (24 if needs_scroll else 12)))
        target_h = min(content_sz.height() + 10, max_h)
        self._panel.setMinimumWidth(target_w - (22 if needs_scroll else 4))
        self._popup.setFixedSize(target_w, target_h)

    def _rebuild_panel_widgets(self, spec: dict[str, Any]) -> None:
        """Rebuild popup section headers, row checkboxes, Only buttons, and footer from `spec`."""
        self._checkboxes.clear()
        self._only_buttons.clear()
        self._section_all_buttons.clear()
        self._section_extra_buttons.clear()
        self._footer_summary_label = None
        self._reset_btn = None
        self._clear_layout_items(self._panel_layout)

        sections: list[dict[str, Any]] = spec["sections"]
        for s_idx, sec in enumerate(sections):
            group = str(sec["group"])
            if s_idx > 0:
                sep = QtWidgets.QFrame(self._panel)
                sep.setFrameShape(QtWidgets.QFrame.Shape.HLine)
                sep.setStyleSheet(f"color: {BORDER_INNER};")
                self._panel_layout.addWidget(sep)

            hdr = QtWidgets.QHBoxLayout()
            hdr.setContentsMargins(0, 0, 0, 0)
            hdr.setSpacing(6)
            title_lbl = QtWidgets.QLabel(str(sec["title"]), self._panel)
            title_lbl.setStyleSheet(
                f"font-size: 10.5px; font-weight: 700; color: {INK_MUTED}; letter-spacing: 0.4px;"
            )
            hdr.addWidget(title_lbl, 1)

            extra_lbl = sec.get("extra_label")
            if extra_lbl:
                extra_btn = QtWidgets.QPushButton(str(extra_lbl), self._panel)
                extra_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                extra_btn.setStyleSheet(ANY_TAG_BTN_QSS)
                extra_btn.setEnabled(bool(sec.get("extra_enabled", True)))
                extra_btn.setProperty("filter_group", group)
                extra_btn.clicked.connect(self._on_section_extra_clicked)
                hdr.addWidget(extra_btn, 0)
                self._section_extra_buttons[group] = extra_btn

            all_btn = QtWidgets.QPushButton(str(sec.get("all_label", "All")), self._panel)
            all_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            all_btn.setStyleSheet(FILTER_ALL_BTN_QSS)
            all_btn.setEnabled(not bool(sec["is_default"]))
            all_btn.setProperty("filter_group", group)
            all_btn.clicked.connect(self._on_section_all_clicked)
            hdr.addWidget(all_btn, 0)
            self._section_all_buttons[group] = all_btn
            self._panel_layout.addLayout(hdr)

            for row in sec["rows"]:
                r_key = str(row["key"])
                row_hl = QtWidgets.QHBoxLayout()
                row_hl.setContentsMargins(0, 0, 0, 0)
                row_hl.setSpacing(6)

                chk = QtWidgets.QCheckBox(str(row["label"]), self._panel)
                chk.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                chk.setChecked(bool(row["checked"]))
                txt_hex = str(row.get("color") or INK_PRIMARY)
                chk.setStyleSheet(
                    f"QCheckBox {{ color: {txt_hex}; font-size: 11.5px; font-weight: 600; "
                    "spacing: 6px; padding: 2px 0px; }"
                )
                chk.setProperty("filter_group", group)
                chk.setProperty("filter_key", r_key)
                chk.toggled.connect(self._on_checkbox_toggled)
                row_hl.addWidget(chk, 1)
                self._checkboxes[(group, r_key)] = chk

                only_btn = QtWidgets.QPushButton("Only", self._panel)
                only_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                only_btn.setStyleSheet(FILTER_ONLY_BTN_QSS)
                only_btn.setProperty("filter_group", group)
                only_btn.setProperty("filter_key", r_key)
                only_btn.clicked.connect(self._on_only_clicked)
                row_hl.addWidget(only_btn, 0)
                self._only_buttons[(group, r_key)] = only_btn
                self._panel_layout.addLayout(row_hl)

        footer_sep = QtWidgets.QFrame(self._panel)
        footer_sep.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        footer_sep.setStyleSheet(f"color: {BORDER_CONTROL};")
        self._panel_layout.addWidget(footer_sep)

        footer = QtWidgets.QHBoxLayout()
        footer.setContentsMargins(0, 2, 0, 0)
        footer.setSpacing(8)
        unit_lbl = str(spec.get("unit_label", "bouts"))
        summary_lbl = QtWidgets.QLabel(
            f"Showing {spec['n_shown']} / {spec['n_eligible']} {unit_lbl}",
            self._panel,
        )
        summary_lbl.setStyleSheet(f"font-size: 11.0px; font-weight: 600; color: {INK_SECONDARY};")
        footer.addWidget(summary_lbl, 1)
        self._footer_summary_label = summary_lbl

        reset_btn = QtWidgets.QPushButton("Reset All", self._panel)
        reset_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        reset_btn.setEnabled(bool(spec["is_filtered"]))
        reset_btn.setStyleSheet(FILTER_RESET_BTN_QSS)
        reset_btn.clicked.connect(self._on_reset_all_fn)
        footer.addWidget(reset_btn, 0)
        self._reset_btn = reset_btn
        self._panel_layout.addLayout(footer)
        for child in self._panel.findChildren(
            QtWidgets.QWidget,
            options=Qt.FindChildOption.FindDirectChildrenOnly,
        ):
            child.show()
        self._panel_layout.activate()
        self._resize_popup_to_contents()

    def _update_panel_widgets_in_place(self, spec: dict[str, Any]) -> None:
        """Update popup row labels, checkmarks, header buttons, and summary counts in-place."""
        sections: list[dict[str, Any]] = spec["sections"]
        for sec in sections:
            group = str(sec["group"])
            extra_btn = self._section_extra_buttons.get(group)
            if extra_btn is not None:
                extra_btn.setEnabled(bool(sec.get("extra_enabled", True)))
            all_btn = self._section_all_buttons.get(group)
            if all_btn is not None:
                all_btn.setEnabled(not bool(sec["is_default"]))
            for row in sec["rows"]:
                r_key = str(row["key"])
                chk = self._checkboxes.get((group, r_key))
                if chk is not None:
                    chk.blockSignals(True)
                    chk.setText(str(row["label"]))
                    chk.setChecked(bool(row["checked"]))
                    chk.blockSignals(False)
        if self._footer_summary_label is not None:
            unit_lbl = str(spec.get("unit_label", "bouts"))
            self._footer_summary_label.setText(
                f"Showing {spec['n_shown']} / {spec['n_eligible']} {unit_lbl}"
            )
        if self._reset_btn is not None:
            self._reset_btn.setEnabled(bool(spec["is_filtered"]))
        if self._popup.isVisible():
            self._resize_popup_to_contents()


def _place_outside_top_legend(
    ax: Any,
    title_text: str,
    fig_w_in: float,
    *,
    title_fontsize: float = 11.5,
    visible: bool = True,
) -> None:
    """Place a borderless horizontal legend outside above `ax` so it never obscures points."""
    old_leg = ax.get_legend()
    if old_leg is not None:
        old_leg.remove()
    handles, labels = ax.get_legend_handles_labels()
    if not visible or not labels:
        ax.set_title(
            title_text,
            fontsize=title_fontsize,
            fontweight="medium",
            color=INK_PRIMARY,
            pad=8.0,
        )
        return
    n_items = len(labels)
    max_len = max((len(lbl) for lbl in labels), default=12)
    col_w_in = max(1.15, 0.42 + 0.062 * max_len)
    avail_w_in = max(2.2, float(fig_w_in) - 0.35)
    leg_ncol = max(1, min(n_items, int(avail_w_in // col_w_in)))
    leg_rows = (n_items + leg_ncol - 1) // leg_ncol
    title_pad = 8.0 + 13.5 * leg_rows
    ax.set_title(
        title_text,
        fontsize=title_fontsize,
        fontweight="medium",
        color=INK_PRIMARY,
        pad=title_pad,
    )
    ax.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=leg_ncol,
        fontsize=8.2,
        frameon=False,
        handletextpad=0.50,
        columnspacing=1.00,
        borderaxespad=0.0,
        labelspacing=0.25,
        labelcolor=INK_SECONDARY,
        markerscale=0.85,
    )


def _video_ethogram_target_height(n_animals: int, leg_rows: int) -> int:
    """Compute a landscape-proportioned maximum pixel height for the Videos-mode ethogram.

    Args:
        n_animals: Number of animal lanes displayed on the ethogram.
        leg_rows: Number of wrapped legend rows above the tracks.

    Returns:
        Clamped canvas height in logical pixels (`168..320`).
    """
    return max(168, min(320, 68 + max(1, int(n_animals)) * 36 + 17 * max(0, int(leg_rows))))


def _place_video_timeline_legend(ax: Any, fig_w_in: float) -> tuple[float, int]:
    """Wrap the Videos-mode ethogram legend cleanly above `ax` without shrinking axes width.

    Args:
        ax: Target inspection Matplotlib axes.
        fig_w_in: Available logical figure width in inches.

    Returns:
        Tuple of `(top_pad_px, legend_rows)` for reserving headroom above the tracks.
    """
    old_leg = ax.get_legend()
    if old_leg is not None:
        old_leg.remove()
    handles, labels = ax.get_legend_handles_labels()
    if not labels:
        return 0.0, 0
    n_items = len(labels)
    max_len = max((len(lbl) for lbl in labels), default=12)
    col_w_in = max(0.90, 0.40 + 0.056 * max_len)
    avail_w_in = max(1.4, float(fig_w_in) - 0.24)
    leg_ncol = max(1, min(n_items, int(avail_w_in // col_w_in)))
    leg_rows = (n_items + leg_ncol - 1) // leg_ncol
    leg = ax.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.992),
        bbox_transform=ax.figure.transFigure,
        ncol=leg_ncol,
        fontsize=8.2,
        frameon=False,
        handlelength=1.4,
        handletextpad=0.50,
        columnspacing=1.05,
        borderaxespad=0.0,
        labelspacing=0.25,
        labelcolor=INK_SECONDARY,
    )
    leg.set_in_layout(False)
    return 8.0 + 16.5 * leg_rows, leg_rows


def _apply_video_timeline_xlabel(
    ax: Any,
    max_f: int,
    fig_w_in: float,
    *,
    fps: float = DEFAULT_VIDEO_FPS,
) -> None:
    """Set the Videos-mode ethogram x-axis label sized cleanly for `fig_w_in`.

    Args:
        ax: Target inspection Matplotlib axes.
        max_f: Maximum frame index on the video timeline.
        fig_w_in: Available logical figure width in inches.
        fps: Video frame rate used to convert frame indices into seconds.
    """
    dur_s = frames_to_seconds(max_f, fps)
    if float(fig_w_in) < 3.4:
        lbl = f"Frame (0\u2013{max_f}, {dur_s:.0f}s \u2022 scrub)"
        fs = 8.5
    else:
        lbl = f"Frame (0\u2013{max_f} = {dur_s:.0f}s \u2022 click to scrub)"
        fs = 8.8
    ax.set_xlabel(lbl, fontsize=fs, fontweight="regular", color=INK_SECONDARY)


class _InteractiveAggCanvas(QtWidgets.QWidget):
    """Pure-Qt interactive Matplotlib canvas rendered offscreen via `FigureCanvasAgg`.

    Eliminates `FigureCanvasQTAgg` / `NavigationToolbar2QT` / `RectangleSelector`
    cursor mutations inside `paintEvent` (`QWidget::setCursor` -> `QImage::toCGImage()`
    pointer authentication crash on macOS ARM64 with PySide6 6.11).
    Supports click-to-inspect, box/lasso selection (`Shift` additive), wheel zoom,
    zoom-box, smooth right/middle/Alt+left pan, double-click zoom reset, and cohort
    context menus with zero `QWidget` cursor mutations.
    """

    point_clicked = QtCore.Signal(int)
    box_selected = QtCore.Signal(float, float, float, float, bool)
    lasso_selected = QtCore.Signal(object, bool)
    zoom_box_selected = QtCore.Signal(float, float, float, float)
    wheel_zoomed = QtCore.Signal(float, float, float)
    pan_dragged = QtCore.Signal(float, float, float, float)
    reset_zoom_requested = QtCore.Signal()
    context_menu_requested = QtCore.Signal(QtCore.QPoint, int)
    x_value_clicked = QtCore.Signal(float)
    y_value_clicked = QtCore.Signal(float)

    def __init__(
        self,
        figure: Figure,
        ax: Any,
        *,
        interactive_scatter: bool = False,
        interactive_x_scrub: bool = False,
        interactive_y_pick: bool = False,
        on_before_layout: Callable[[float], None] | None = None,
        on_resized: Callable[[int, int], None] | None = None,
        top_pad_px: float = 0.0,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.figure = figure
        self.ax = ax
        self._agg = FigureCanvasAgg(self.figure)
        self._interactive_scatter = interactive_scatter
        self._interactive_x_scrub = interactive_x_scrub
        self._interactive_y_pick = interactive_y_pick
        self._on_before_layout = on_before_layout
        self._on_resized = on_resized
        self._top_pad_px = max(0.0, float(top_pad_px))
        self._drag_mode: ScatterDragMode = "box"
        self._last_click_y: float | None = None
        self._pixmap: QtGui.QPixmap | None = None
        self._pick_coords: np.ndarray | None = None
        self._pick_global_indices: np.ndarray | None = None
        self._hover_labels: list[str] = []
        self._hover_idx: int | None = None
        self._hover_pos: QtCore.QPointF | None = None
        self._press_pos: QtCore.QPointF | None = None
        self._drag_pos: QtCore.QPointF | None = None
        self._lasso_screen_pts: list[QtCore.QPointF] = []
        self._panning = False
        self._pan_button: Qt.MouseButton | None = None
        self._pan_press_pos: QtCore.QPointF | None = None
        self._pan_drag_exceeded = False
        self._pan_start_mpl: tuple[float, float] = (0.0, 0.0)
        self._pan_start_xlim: tuple[float, float] = (0.0, 1.0)
        self._pan_start_ylim: tuple[float, float] = (0.0, 1.0)
        self._pan_bbox_wh: tuple[float, float] = (1.0, 1.0)
        self._scrubbing_x = False
        self._render_pending = False
        self._layout_dirty = True
        self._last_layout_key: tuple[int, int, float] | None = None
        self._rendered_xlim: tuple[float, float] | None = None
        self._rendered_ylim: tuple[float, float] | None = None
        self._rendered_ax_rect: QtCore.QRectF | None = None
        self._is_disposed = False
        self._idle_render_timer = QtCore.QTimer(self)
        self._idle_render_timer.setSingleShot(True)
        self._idle_render_timer.setInterval(0)
        self._idle_render_timer.timeout.connect(self._render_now)
        self._resize_timer = QtCore.QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(50)
        self._resize_timer.timeout.connect(self._render_now)
        self._viewport_timer = QtCore.QTimer(self)
        self._viewport_timer.setSingleShot(True)
        self._viewport_timer.setInterval(60)
        self._viewport_timer.timeout.connect(self._render_now)
        self.setMouseTracking(interactive_scatter)
        self.setMinimumSize(160, 120)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )

    @property
    def drag_mode(self) -> ScatterDragMode:
        """Return active left-drag scatter interaction mode (`box`, `lasso`, or `zoom`)."""
        return self._drag_mode

    def set_drag_mode(self, mode: ScatterDragMode) -> None:
        """Switch left-drag behavior between `'box'`, `'lasso'`, and `'zoom'`."""
        self._drag_mode = mode
        self._press_pos = None
        self._drag_pos = None
        self._lasso_screen_pts.clear()
        self._hover_idx = None
        self._hover_pos = None
        self.update()

    def mark_layout_dirty(self) -> None:
        """Request `tight_layout` recalculation at the exact widget geometry on next render."""
        self._layout_dirty = True

    def set_top_pad_px(self, top_pad_px: float) -> None:
        """Set top padding in logical pixels reserved above the axes for outside legends.

        Args:
            top_pad_px: Non-negative pixel reserve at the top of the figure.
        """
        self._top_pad_px = max(0.0, float(top_pad_px))

    def set_pick_points(
        self,
        coords_2d: np.ndarray | None,
        global_indices: np.ndarray | None = None,
        hover_labels: list[str] | None = None,
    ) -> None:
        """Store visible `(M, 2)` coordinates and their global bout indices for picking & tooltips."""
        self._pick_coords = coords_2d
        if coords_2d is not None and global_indices is None:
            self._pick_global_indices = np.arange(len(coords_2d), dtype=np.int32)
        else:
            self._pick_global_indices = global_indices
        self._hover_labels = list(hover_labels) if hover_labels is not None else []
        self._hover_idx = None
        self._hover_pos = None

    def dispose(self) -> None:
        """Stop all queued and coalesced render timers before widget deletion."""
        self._is_disposed = True
        self._render_pending = False
        self._on_before_layout = None
        self._on_resized = None
        self._idle_render_timer.stop()
        self._resize_timer.stop()
        self._viewport_timer.stop()

    def draw_idle(self) -> None:
        """Schedule a coalesced offscreen Agg render on the Qt event loop."""
        if self._is_disposed:
            return
        self._resize_timer.stop()
        self._viewport_timer.stop()
        if not self._render_pending:
            self._render_pending = True
            self._idle_render_timer.start()

    def draw_viewport_preview(self) -> None:
        """Blit cached plot pixels immediately during pan/wheel zoom (`60+ FPS`), settling cleanly after 60 ms."""
        if self._is_disposed:
            return
        if (
            self._pixmap is None
            or self._pixmap.isNull()
            or not self.isVisible()
            or self._rendered_ax_rect is None
            or self._rendered_xlim is None
            or self._rendered_ylim is None
        ):
            self.draw_idle()
            return
        self._viewport_timer.start()
        self.update()

    def _render_now(self) -> None:
        self._render_pending = False
        if self._is_disposed:
            return
        self._resize_timer.stop()
        self._viewport_timer.stop()
        w_log = max(80, self.width())
        h_log = max(80, self.height())
        dpr = max(1.0, float(self.devicePixelRatioF()))
        base_dpi = 100.0
        self.figure.set_dpi(base_dpi * dpr)
        self.figure.set_size_inches(w_log / base_dpi, h_log / base_dpi, forward=False)
        layout_key = (w_log, h_log, round(dpr, 3))
        try:
            with matplotlib.rc_context(BALE_MPL_RC):
                if self._layout_dirty or layout_key != self._last_layout_key:
                    self.figure.subplots_adjust(left=0.125, right=0.95, bottom=0.12, top=0.90)
                    if self._on_before_layout is not None:
                        self._on_before_layout(w_log / base_dpi)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        try:
                            if self._top_pad_px > 0.0:
                                top_frac = max(
                                    0.55, 1.0 - (self._top_pad_px / max(1.0, float(h_log)))
                                )
                                self.figure.tight_layout(pad=0.65, rect=(0.0, 0.0, 1.0, top_frac))
                            else:
                                self.figure.tight_layout(pad=0.65)
                        except (ValueError, RuntimeError, np.linalg.LinAlgError):
                            logger.debug("Skipping transient tight_layout failure during resize")
                    self._last_layout_key = layout_key
                    self._layout_dirty = False
                self._agg.draw()
            buf = self._agg.buffer_rgba()
            w_px, h_px = self._agg.get_width_height()
            qimg = QtGui.QImage(
                buf,
                w_px,
                h_px,
                4 * w_px,
                QtGui.QImage.Format.Format_RGBA8888,
            ).copy()
            qimg.setDevicePixelRatio(dpr)
            self._pixmap = QtGui.QPixmap.fromImage(qimg)
            bbox = self.ax.bbox
            self._rendered_xlim = tuple(float(v) for v in self.ax.get_xlim())
            self._rendered_ylim = tuple(float(v) for v in self.ax.get_ylim())
            self._rendered_ax_rect = QtCore.QRectF(
                float(bbox.x0) / dpr,
                float(h_log) - float(bbox.y1) / dpr,
                max(1.0, float(bbox.width) / dpr),
                max(1.0, float(bbox.height) / dpr),
            )
        except Exception:
            logger.exception("Failed to rasterize Matplotlib figure via FigureCanvasAgg")
        self.update()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._is_disposed:
            return
        if self._on_resized is not None:
            self._on_resized(self.width(), self.height())
        if self._pixmap is None or self._pixmap.isNull() or not self.isVisible():
            self.draw_idle()
        else:
            self._viewport_timer.stop()
            self._resize_timer.start()
            self.update()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """Position any child canvas overlays as soon as initial widget geometry is ready."""
        super().showEvent(event)
        if not self._is_disposed and self._on_resized is not None:
            self._on_resized(self.width(), self.height())

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        """Clear in-canvas scatter hover callout cleanly on cursor exit (zero NSWindow tooltip moves)."""
        if self._hover_idx is not None or self._hover_pos is not None:
            self._hover_idx = None
            self._hover_pos = None
            self.update()
        super().leaveEvent(event)

    def _draw_hover_card(self, painter: QtGui.QPainter) -> None:
        """Paint an in-canvas callout pill near the hovered bout without spawning/moving a native tooltip window."""
        if self._hover_idx is None or not (0 <= self._hover_idx < len(self._hover_labels)):
            return
        anchor = self._hover_pos
        if self._pick_coords is not None and 0 <= self._hover_idx < len(self._pick_coords):
            try:
                px, py = self.ax.transData.transform(self._pick_coords[self._hover_idx])
                dpr = max(1.0, float(self.devicePixelRatioF()))
                anchor = QtCore.QPointF(float(px) / dpr, float(self.height()) - float(py) / dpr)
            except Exception:
                anchor = self._hover_pos
        if anchor is None:
            return
        text = self._hover_labels[self._hover_idx]
        lines = text.splitlines() or [text]
        font = QtGui.QFont("Arial", 10)
        fm = QtGui.QFontMetricsF(font)
        line_h = fm.height() + 1.5
        max_w = max((fm.horizontalAdvance(line) for line in lines), default=0.0)
        pad_x, pad_y = 8.0, 5.0
        box_w = max_w + 2.0 * pad_x
        box_h = len(lines) * line_h + 2.0 * pad_y

        bounds = QtCore.QRectF(self.rect()).adjusted(6.0, 6.0, -6.0, -6.0)
        bx = anchor.x() + 12.0
        if bx + box_w > bounds.right():
            bx = anchor.x() - 12.0 - box_w
        by = anchor.y() - 0.5 * box_h
        bx = max(bounds.left(), min(bx, max(bounds.left(), bounds.right() - box_w)))
        by = max(bounds.top(), min(by, max(bounds.top(), bounds.bottom() - box_h)))
        box_rect = QtCore.QRectF(bx, by, box_w, box_h)

        painter.save()
        painter.setFont(font)
        painter.setBrush(QtGui.QColor(255, 255, 255, 245))
        painter.setPen(QtGui.QPen(QtGui.QColor(BORDER_CONTROL), 1.1))
        painter.drawRoundedRect(box_rect, 5.0, 5.0)
        painter.setPen(QtGui.QColor(INK_PRIMARY))
        for i, line in enumerate(lines):
            y_text = by + pad_y + i * line_h + fm.ascent()
            painter.drawText(QtCore.QPointF(bx + pad_x, y_text), line)
        painter.restore()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QtGui.QColor(PAPER_BG))
        if self._pixmap is not None and not self._pixmap.isNull():
            dpr_pix = max(1.0, float(self._pixmap.devicePixelRatio()))
            pix_w = float(self._pixmap.width()) / dpr_pix
            pix_h = float(self._pixmap.height()) / dpr_pix
            if abs(pix_w - float(self.width())) > 1.0 or abs(pix_h - float(self.height())) > 1.0:
                painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
                painter.drawPixmap(self.rect(), self._pixmap)
            else:
                painter.drawPixmap(0, 0, self._pixmap)
                if (
                    self._viewport_timer.isActive()
                    and self._rendered_ax_rect is not None
                    and self._rendered_xlim is not None
                    and self._rendered_ylim is not None
                ):
                    cx0, cx1 = (float(v) for v in self.ax.get_xlim())
                    cy0, cy1 = (float(v) for v in self.ax.get_ylim())
                    rx0, rx1 = self._rendered_xlim
                    ry0, ry1 = self._rendered_ylim
                    if (
                        abs(cx1 - cx0) > 1e-12
                        and abs(cy1 - cy0) > 1e-12
                        and ((cx0, cx1) != (rx0, rx1) or (cy0, cy1) != (ry0, ry1))
                    ):
                        ax_r = self._rendered_ax_rect
                        fx0 = (rx0 - cx0) / (cx1 - cx0)
                        fx1 = (rx1 - cx0) / (cx1 - cx0)
                        dst_x0 = ax_r.left() + min(fx0, fx1) * ax_r.width()
                        dst_x1 = ax_r.left() + max(fx0, fx1) * ax_r.width()
                        fy_top = (cy1 - ry1) / (cy1 - cy0)
                        fy_bot = (cy1 - ry0) / (cy1 - cy0)
                        dst_y0 = ax_r.top() + min(fy_top, fy_bot) * ax_r.height()
                        dst_y1 = ax_r.top() + max(fy_top, fy_bot) * ax_r.height()
                        dst_r = QtCore.QRectF(
                            dst_x0, dst_y0, max(1.0, dst_x1 - dst_x0), max(1.0, dst_y1 - dst_y0)
                        )
                        src_r = QtCore.QRectF(
                            ax_r.left() * dpr_pix,
                            ax_r.top() * dpr_pix,
                            ax_r.width() * dpr_pix,
                            ax_r.height() * dpr_pix,
                        )
                        painter.save()
                        painter.setClipRect(ax_r)
                        painter.fillRect(ax_r, QtGui.QColor(PAPER_BG))
                        painter.drawPixmap(dst_r, self._pixmap, src_r)
                        painter.restore()
        if (
            self._interactive_scatter
            and self._press_pos is not None
            and self._drag_pos is not None
        ):
            if self._drag_mode == "lasso" and len(self._lasso_screen_pts) >= 2:
                path = QtGui.QPainterPath(self._lasso_screen_pts[0])
                for pt in self._lasso_screen_pts[1:]:
                    path.lineTo(pt)
                path.closeSubpath()
                painter.fillPath(path, QtGui.QColor(30, 64, 175, 34))
                pen = QtGui.QPen(QtGui.QColor(SLATE_BLUE_ACCENT), 1.6, Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawPath(path)
            else:
                rect = QtCore.QRectF(self._press_pos, self._drag_pos).normalized()
                if rect.width() >= 5.0 and rect.height() >= 5.0:
                    if self._drag_mode == "zoom":
                        painter.fillRect(rect, QtGui.QColor(46, 107, 78, 30))
                        pen = QtGui.QPen(QtGui.QColor(SAGE_ACCENT), 1.6, Qt.PenStyle.DashLine)
                    else:
                        painter.fillRect(rect, QtGui.QColor(62, 92, 118, 32))
                        pen = QtGui.QPen(
                            QtGui.QColor(SLATE_BLUE_ACCENT), 1.5, Qt.PenStyle.DashLine
                        )
                    painter.setPen(pen)
                    painter.drawRect(rect)
        if (
            self._interactive_scatter
            and self._hover_idx is not None
            and self._press_pos is None
            and not self._panning
            and 0 <= self._hover_idx < len(self._hover_labels)
        ):
            self._draw_hover_card(painter)
        painter.end()

    def _screen_to_data(self, pos: QtCore.QPointF) -> tuple[float, float] | None:
        dpr = max(1.0, float(self.devicePixelRatioF()))
        x_mpl = pos.x() * dpr
        y_mpl = (float(self.height()) - pos.y()) * dpr
        try:
            xd, yd = self.ax.transData.inverted().transform((x_mpl, y_mpl))
            return float(xd), float(yd)
        except Exception:
            return None

    def _emit_x_at_pos(self, pos: QtCore.QPointF) -> None:
        pt = self._screen_to_data(pos)
        if pt is not None:
            self._last_click_y = pt[1]
            self.x_value_clicked.emit(pt[0])

    def _emit_y_at_pos(self, pos: QtCore.QPointF) -> None:
        dpr = max(1.0, float(self.devicePixelRatioF()))
        x_mpl = pos.x() * dpr
        y_mpl = (float(self.height()) - pos.y()) * dpr
        if not self.ax.bbox.contains(x_mpl, y_mpl):
            return
        pt = self._screen_to_data(pos)
        if pt is not None:
            self.y_value_clicked.emit(pt[1])

    def _nearest_visible_point(
        self, pos: QtCore.QPointF, *, flush_pending: bool = False
    ) -> int | None:
        if (
            self._pick_coords is None
            or self._pick_global_indices is None
            or len(self._pick_coords) == 0
        ):
            return None
        if self._render_pending or (
            flush_pending and (self._viewport_timer.isActive() or self._resize_timer.isActive())
        ):
            self._render_now()
        dpr = max(1.0, float(self.devicePixelRatioF()))
        x_mpl = pos.x() * dpr
        y_mpl = (float(self.height()) - pos.y()) * dpr
        pick_tol = 14.0 * dpr
        bbox = self.ax.bbox
        if not (
            float(bbox.x0) - pick_tol <= x_mpl <= float(bbox.x1) + pick_tol
            and float(bbox.y0) - pick_tol <= y_mpl <= float(bbox.y1) + pick_tol
        ):
            return None
        x0, x1 = sorted(float(v) for v in self.ax.get_xlim())
        y0, y1 = sorted(float(v) for v in self.ax.get_ylim())
        dx_pad = 0.02 * max(1e-6, x1 - x0)
        dy_pad = 0.02 * max(1e-6, y1 - y0)
        in_view = (
            (self._pick_coords[:, 0] >= x0 - dx_pad)
            & (self._pick_coords[:, 0] <= x1 + dx_pad)
            & (self._pick_coords[:, 1] >= y0 - dy_pad)
            & (self._pick_coords[:, 1] <= y1 + dy_pad)
        )
        in_idx = np.flatnonzero(in_view)
        if in_idx.size == 0:
            return None
        try:
            pts_px = self.ax.transData.transform(self._pick_coords[in_idx])
        except Exception:
            return None
        dists = np.hypot(pts_px[:, 0] - x_mpl, pts_px[:, 1] - y_mpl)
        best_sub = int(np.argmin(dists))
        if float(dists[best_sub]) <= pick_tol:
            return int(in_idx[best_sub])
        return None

    def _begin_pan(self, pos: QtCore.QPointF, button: Qt.MouseButton) -> None:
        dpr = max(1.0, float(self.devicePixelRatioF()))
        self._panning = True
        self._pan_button = button
        self._pan_press_pos = pos
        self._pan_drag_exceeded = False
        self._hover_idx = None
        self._hover_pos = None
        self._pan_start_mpl = (pos.x() * dpr, (float(self.height()) - pos.y()) * dpr)
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        self._pan_start_xlim = (float(x0), float(x1))
        self._pan_start_ylim = (float(y0), float(y1))
        bbox = self.ax.bbox
        self._pan_bbox_wh = (
            max(1.0, float(bbox.width)),
            max(1.0, float(bbox.height)),
        )

    def _zoom_anchor_for_screen_pos(self, pos: QtCore.QPointF) -> tuple[float, float]:
        """Return clamped data-space zoom anchor `(xa, ya)` for widget coordinates `pos`."""
        pt = self._screen_to_data(pos)
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        if pt is None:
            return 0.5 * (float(x0) + float(x1)), 0.5 * (float(y0) + float(y1))
        xmin, xmax = sorted((float(x0), float(x1)))
        ymin, ymax = sorted((float(y0), float(y1)))
        return min(max(pt[0], xmin), xmax), min(max(pt[1], ymin), ymax)

    def event(self, event: QtCore.QEvent) -> bool:
        """Handle macOS/trackpad native pinch-to-zoom gestures on interactive scatter maps."""
        if (
            self._interactive_scatter
            and event.type() == QtCore.QEvent.Type.NativeGesture
            and isinstance(event, QtGui.QNativeGestureEvent)
        ):
            gesture_type = event.gestureType()
            if gesture_type in (
                QtCore.Qt.NativeGestureType.BeginNativeGesture,
                QtCore.Qt.NativeGestureType.EndNativeGesture,
            ):
                event.accept()
                return True
            if gesture_type == QtCore.Qt.NativeGestureType.ZoomNativeGesture:
                value = float(event.value())
                if math.isfinite(value) and value != 0.0:
                    scale = float(math.exp(-max(-2.0, min(2.0, value * 1.5))))
                    xa, ya = self._zoom_anchor_for_screen_pos(event.position())
                    self.wheel_zoomed.emit(xa, ya, scale)
                    event.accept()
                    return True
        return super().event(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        if not self._interactive_scatter:
            super().wheelEvent(event)
            return
        dy = float(event.angleDelta().y())
        if abs(dy) < 1e-3:
            dy = float(event.pixelDelta().y()) * 2.0
        if abs(dy) < 1e-3:
            super().wheelEvent(event)
            return
        steps = max(-3.0, min(3.0, dy / 120.0))
        scale = float(0.84**steps)
        xa, ya = self._zoom_anchor_for_screen_pos(event.position())
        self.wheel_zoomed.emit(xa, ya, scale)
        event.accept()

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        if (
            self._interactive_scatter
            and event.button() == Qt.MouseButton.LeftButton
            and self._nearest_visible_point(event.position(), flush_pending=True) is None
        ):
            self._press_pos = None
            self._drag_pos = None
            self._lasso_screen_pts.clear()
            self.reset_zoom_requested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        btn = event.button()
        if self._interactive_scatter:
            if btn in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) or (
                btn == Qt.MouseButton.LeftButton
                and bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
            ):
                self._begin_pan(event.position(), btn)
                event.accept()
                return
            if btn == Qt.MouseButton.LeftButton:
                self._press_pos = event.position()
                self._drag_pos = event.position()
                self._lasso_screen_pts = [event.position()]
                self._hover_idx = None
                self._hover_pos = None
        elif self._interactive_x_scrub and btn == Qt.MouseButton.LeftButton:
            self._scrubbing_x = True
            self._emit_x_at_pos(event.position())
        elif self._interactive_y_pick and btn == Qt.MouseButton.LeftButton:
            self._emit_y_at_pos(event.position())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._interactive_scatter:
            if self._panning:
                if self._pan_button == Qt.MouseButton.RightButton and not self._pan_drag_exceeded:
                    p0 = self._pan_press_pos or event.position()
                    if (
                        abs(event.position().x() - p0.x()) < 5.0
                        and abs(event.position().y() - p0.y()) < 5.0
                    ):
                        event.accept()
                        return
                self._pan_drag_exceeded = True
                dpr = max(1.0, float(self.devicePixelRatioF()))
                x_mpl = event.position().x() * dpr
                y_mpl = (float(self.height()) - event.position().y()) * dpr
                dx_mpl = x_mpl - self._pan_start_mpl[0]
                dy_mpl = y_mpl - self._pan_start_mpl[1]
                x0, x1 = self._pan_start_xlim
                y0, y1 = self._pan_start_ylim
                w_px, h_px = self._pan_bbox_wh
                dx_data = -dx_mpl * (x1 - x0) / w_px
                dy_data = -dy_mpl * (y1 - y0) / h_px
                self.pan_dragged.emit(x0 + dx_data, x1 + dx_data, y0 + dy_data, y1 + dy_data)
                event.accept()
                return
            if self._press_pos is not None:
                cur = event.position()
                self._drag_pos = cur
                if self._drag_mode == "lasso":
                    last_pt = self._lasso_screen_pts[-1]
                    if abs(cur.x() - last_pt.x()) + abs(cur.y() - last_pt.y()) >= 3.0:
                        self._lasso_screen_pts.append(cur)
                self.update()
            elif self._hover_labels:
                local_idx = self._nearest_visible_point(event.position())
                new_idx = (
                    local_idx
                    if (local_idx is not None and local_idx < len(self._hover_labels))
                    else None
                )
                if new_idx != self._hover_idx:
                    self._hover_idx = new_idx
                    self._hover_pos = event.position() if new_idx is not None else None
                    self.update()
        elif self._interactive_x_scrub and self._scrubbing_x:
            self._emit_x_at_pos(event.position())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        btn = event.button()
        if self._interactive_scatter and self._panning and btn == self._pan_button:
            end_pos = event.position()
            was_right = btn == Qt.MouseButton.RightButton
            exceeded = self._pan_drag_exceeded
            self._panning = False
            self._pan_button = None
            self._pan_press_pos = None
            self._pan_drag_exceeded = False
            if was_right and not exceeded:
                local_idx = self._nearest_visible_point(end_pos, flush_pending=True)
                hit_gi = (
                    int(self._pick_global_indices[local_idx])
                    if (local_idx is not None and self._pick_global_indices is not None)
                    else -1
                )
                self.context_menu_requested.emit(event.globalPosition().toPoint(), hit_gi)
            elif exceeded and self._viewport_timer.isActive():
                self._render_now()
            event.accept()
            return

        if not self._interactive_scatter and btn == Qt.MouseButton.RightButton:
            self.context_menu_requested.emit(event.globalPosition().toPoint(), -1)
            event.accept()
            return

        if btn == Qt.MouseButton.LeftButton:
            if self._interactive_x_scrub and self._scrubbing_x:
                self._scrubbing_x = False
            if self._interactive_scatter and self._press_pos is not None:
                end_pos = event.position()
                dx = abs(end_pos.x() - self._press_pos.x())
                dy = abs(end_pos.y() - self._press_pos.y())
                p0 = self._press_pos
                lasso_pts = list(self._lasso_screen_pts)
                self._press_pos = None
                self._drag_pos = None
                self._lasso_screen_pts.clear()
                self.update()

                shift_held = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
                dpr = max(1.0, float(self.devicePixelRatioF()))
                h_log = float(self.height())
                if dx < 6.0 and dy < 6.0:
                    local_idx = self._nearest_visible_point(end_pos, flush_pending=True)
                    if local_idx is not None and self._pick_global_indices is not None:
                        self.point_clicked.emit(int(self._pick_global_indices[local_idx]))
                elif self._drag_mode == "lasso" and len(lasso_pts) >= 3:
                    if (
                        self._render_pending
                        or self._viewport_timer.isActive()
                        or self._resize_timer.isActive()
                    ):
                        self._render_now()
                    try:
                        inv = self.ax.transData.inverted()
                        mpl_pts = np.array(
                            [(pt.x() * dpr, (h_log - pt.y()) * dpr) for pt in lasso_pts],
                            dtype=np.float64,
                        )
                        poly_xy = inv.transform(mpl_pts)
                        self.lasso_selected.emit(poly_xy, shift_held)
                    except Exception:
                        logger.debug("Could not invert scatter axes transform for lasso select")
                else:
                    if (
                        self._render_pending
                        or self._viewport_timer.isActive()
                        or self._resize_timer.isActive()
                    ):
                        self._render_now()
                    x0_mpl = min(p0.x(), end_pos.x()) * dpr
                    x1_mpl = max(p0.x(), end_pos.x()) * dpr
                    y0_mpl = (h_log - max(p0.y(), end_pos.y())) * dpr
                    y1_mpl = (h_log - min(p0.y(), end_pos.y())) * dpr
                    try:
                        inv = self.ax.transData.inverted()
                        d0 = inv.transform((x0_mpl, y0_mpl))
                        d1 = inv.transform((x1_mpl, y1_mpl))
                        xmin, xmax = sorted([float(d0[0]), float(d1[0])])
                        ymin, ymax = sorted([float(d0[1]), float(d1[1])])
                        if self._drag_mode == "zoom":
                            self.zoom_box_selected.emit(xmin, xmax, ymin, ymax)
                        else:
                            self.box_selected.emit(xmin, xmax, ymin, ymax, shift_held)
                    except Exception:
                        logger.debug("Could not invert scatter axes transform for box/zoom select")
        super().mouseReleaseEvent(event)


_BUSY_SPINNER_CACHE: tuple[int, list[QtGui.QIcon]] | None = None


def _get_busy_spinner_icons() -> list[QtGui.QIcon]:
    """Return cached 12-frame HiDPI spinner icons for the active background button."""
    global _BUSY_SPINNER_CACHE
    app = QtWidgets.QApplication.instance()
    if app is None:
        return []
    app_id = id(app)
    if _BUSY_SPINNER_CACHE is not None and _BUSY_SPINNER_CACHE[0] == app_id:
        return _BUSY_SPINNER_CACHE[1]

    icons: list[QtGui.QIcon] = []
    arc_rect = QtCore.QRectF(2.0, 2.0, 10.0, 10.0)
    track_pen = QtGui.QPen(QtGui.QColor(SPINNER_TRACK_COLOR), 2.0)
    arc_pen = QtGui.QPen(QtGui.QColor(SPINNER_ARC_COLOR), 2.2)
    arc_pen.setCapStyle(Qt.PenCapStyle.RoundCap)

    for step in range(12):
        pm = QtGui.QPixmap(28, 28)
        pm.fill(Qt.GlobalColor.transparent)
        pm.setDevicePixelRatio(2.0)
        painter = QtGui.QPainter(pm)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setPen(track_pen)
        painter.drawEllipse(arc_rect)
        painter.setPen(arc_pen)
        painter.drawArc(arc_rect, (90 - step * 30) * 16, -110 * 16)
        painter.end()

        icon = QtGui.QIcon()
        icon.addPixmap(pm, QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.Off)
        # Keep the active blue spinner vibrant while the busy button is disabled.
        icon.addPixmap(pm, QtGui.QIcon.Mode.Disabled, QtGui.QIcon.State.Off)
        icons.append(icon)

    _BUSY_SPINNER_CACHE = (app_id, icons)
    return icons


class BaleDialog(QtWidgets.QDialog):
    """Simplified, fast non-modal companion window for triaging labels & predictions in JABS."""

    _AUTO_ADVANCE_DELAY_MS: int = 400
    bout_focus_changed = QtCore.Signal(str, int, int, int)

    def __init__(
        self,
        project: Project,
        central_widget: CentralWidget | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.WindowSystemMenuHint
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setSizeGripEnabled(True)
        self.setWindowTitle("BALE - Bout & Label Explorer")
        self.setMinimumSize(640, 480)

        self._project = project
        self._central_widget = central_widget
        self._report: BaleReport | None = None
        self._report_includes_predictions: bool = False

        # Core workflow state
        self._mode: ExplorerWorkflowMode = "audit"
        self._queue_filter: QueueFilterMode = "needs_review"
        self._selected_class_filters: set[str] | None = None
        self._selected_state_filters: set[str] | None = None
        self._selected_tag_filters: set[str] | None = None
        self._selected_cohort_filters: set[str] | None = None
        self._inspector_view: InspectorViewMode = "prob"
        self._subtypes_scope: SubtypeScope = "pos_only"
        self._subtypes_lens_ui: str = "intrinsic"
        self._subtypes_forced_k: int | None = None
        self._selected_bout_idx: int | None = None
        self._last_card_bout_idx: int | None = None
        self._scrubbed_frame: int | None = None
        self._lasso_selected_indices: list[int] = []
        self._custom_selection_label: str = ""
        self._custom_selection_preserve_order: bool = False
        self._scatter_default_limits: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._scatter_view_limits: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._map_expanded: bool = False
        self._saved_upper_sizes: list[int] | None = None
        self._saved_main_sizes: list[int] | None = None
        self._repr_matrix_cache: tuple[int, str, np.ndarray] | None = None
        self._identity_label_cache: dict[tuple[str, int], str] = {}
        self._video_ext_id_cache: dict[str, list[str] | None] = {}
        self._video_fps_cache: dict[str, float] = {}
        self._insp_video_fps: float = DEFAULT_VIDEO_FPS
        self._quick_select_submenus: list[QtWidgets.QMenu] = []
        self._consumed_central_edit_seq: int = 0
        self._consumed_central_edit_range: tuple[int, str, int, int] | None = None
        self._consume_central_edit()

        # Fast in-place triage state (< 25 ms per edit without cold 5-fold CV reload)
        self._examined_store = ExaminedBoutStore(Path(project.project_paths.project_dir))
        self._undo_stack = BaleUndoStack(max_depth=200)
        self._ui_undo_history: list[dict[str, Any]] = []
        self._last_table_multi_sel_count: int = 0
        self._last_table_multi_sel_rows: tuple[int, ...] = ()
        self._reviewed_bout_ids: set[int] = set()
        self._examined_only_bout_ids: set[int] = set()
        self._pinned_needs_review_bout_ids: set[int] = set()
        self._deleted_bout_ids: set[int] = set()
        self._unlabeled_bout_ids: set[int] = set()
        self._saved_notes_by_bout: dict[int, str] = {}
        self._orig_boundary_flags: dict[int, tuple[bool, bool]] = {}
        self._table_sort_col: int | None = None
        self._table_sort_order: Qt.SortOrder = Qt.SortOrder.DescendingOrder
        self._reselect_bout_key_on_finish: tuple[str, int, int, int] | None = None
        self._pending_recalc_count: int = 0
        self._external_labels_dirty: bool = False
        self._video_labels_dirty: bool = False
        self._ignoring_self_label_signal: bool = False
        self._ignoring_self_seek_signal: bool = False
        self._central_widget_connections: list[tuple[Any, Any]] = []
        self._table_mouse_press_col: int | None = None
        self._table_mouse_press_btn: Qt.MouseButton | None = None
        self._bout_seek_epoch: int = 0
        self._video_seek_epoch: int = 0

        # Advanced overrides (tucked inside Settings menu)
        self._proj_method: ProjectionMethod = "spatial"
        self._proj_method_by_mode: dict[str, ProjectionMethod] = {
            "audit": "spatial",
            "predict": "spatial",
            "subtypes": "pca",
        }
        self._last_feature_proj: Literal["pca", "mds", "tsne"] = "pca"
        self._diagnosis_details_expanded: bool = False
        self._show_map_legend: bool = True
        self._last_external_sync_auto_advanced: bool = False
        self._options_menu: QtWidgets.QMenu | None = None
        self._cv_badge_last_counts: tuple[int, bool, bool] | None = None
        self._proj_menu_actions: dict[str, QtGui.QAction] = {}
        self._space_menu_actions: dict[str, QtGui.QAction] = {}
        self._proj_menu: QtWidgets.QMenu | None = None
        self._space_menu: QtWidgets.QMenu | None = None
        self._color_menu: QtWidgets.QMenu | None = None
        self._send_queue_action: QtGui.QAction | None = None
        self._export_action: QtGui.QAction | None = None
        self._space_override: Literal["auto", "classifier", "unsupervised", "rf_proximity"] = (
            "auto"
        )
        self._color_override: Literal[
            "auto", "class", "confusion", "cluster", "identity", "video"
        ] = "auto"
        self._max_pred_bouts: int = 500

        self._thread_pool = QtCore.QThreadPool.globalInstance()
        self._active_worker: _ExplorerComputeTask | None = None
        self._spatial_worker: _SpatialComputeTask | None = None
        self._spatial_request_id: int = 0
        self._queued_refresh: bool = False
        self._is_closing: bool = False
        self._suppress_auto_seek: bool = False
        self._suppress_external_bout_signal: bool = False
        self._pending_click_already_sought_row: int | None = None
        self._pending_bring_main_window_to_front: bool = False
        self._standalone_help_dialog: UserGuideDialog | None = None
        self._initial_splitters_applied: bool = False

        # Whole-video screener (`4. Videos`) state — zero Parquet I/O, lazy-cached per scope
        self._video_report: VideoScreenerReport | None = None
        self._video_report_key: tuple[str, bool] | None = None
        self._video_worker: _VideoScreenerTask | None = None
        self._queued_video_refresh: bool = False
        self._video_request_id: int = 0
        self._analysis_needed_on_bout_mode: bool = False
        self._video_source: VideoMetricSource = "predictions"
        self._video_preset: VideoScreeningPreset = "all"
        self._video_unlabeled_only: bool = False
        self._video_unseen_only: bool = True
        self._selected_video_tag_filters: set[str] | None = None
        self._video_lasso_selected: set[str] = set()
        self._selected_video_name: str | None = None
        self._video_scrubbed_frame: int | None = None
        self._video_scrubbed_identity: int | None = None
        self._video_table_sort_col: int = 2  # Default: Frames (%) descending
        self._video_table_sort_order: Qt.SortOrder = Qt.SortOrder.DescendingOrder
        self._video_scatter_coords: np.ndarray | None = None
        self._video_scatter_names: list[str] = []
        self._video_scatter_sel_artist: Any = None
        self._bout_scatter_sel_artist: Any = None
        self._bout_scatter_vis_coords: np.ndarray | None = None
        self._bout_scatter_vis_map: dict[int, int] = {}
        self._scatter_legend_title: str = ""
        self._scatter_legend_title_fontsize: float = 11.5
        self._scatter_outside_legend_active: bool = False
        self._insp_video_legend_active: bool = False
        self._insp_video_max_frame: int = 1800
        self._insp_video_n_animals: int = 4
        self._insp_video_idents: list[int] = [0]
        self._video_table_mouse_press_btn: Qt.MouseButton | None = None
        self._video_table_mouse_press_col: int | None = None
        self._pinned_todo_video_names: set[str] = set()
        self._pending_video_click_already_sought_name: str | None = None
        self._pending_select_video_after_refresh: str | None = None

        self._menu_help = MenuHoverHelpController(self)
        self._menu_help_popover = self._menu_help.popover
        self._menu_help_show_timer = self._menu_help.show_timer
        self._ui_ready: bool = False

        self._build_ui()
        self._ui_ready = True
        self._apply_initial_window_geometry()
        self._populate_behaviors()
        self._wire_central_widget_signals()
        self._scatter_redraw_timer = QtCore.QTimer(self)
        self._scatter_redraw_timer.setSingleShot(True)
        self._scatter_redraw_timer.setInterval(45)
        self._scatter_redraw_timer.timeout.connect(self._draw_scatter)
        self._bout_search_timer = QtCore.QTimer(self)
        self._bout_search_timer.setSingleShot(True)
        self._bout_search_timer.setInterval(120)
        self._bout_search_timer.timeout.connect(self._on_bout_search_applied)
        self._video_search_timer = QtCore.QTimer(self)
        self._video_search_timer.setSingleShot(True)
        self._video_search_timer.setInterval(120)
        self._video_search_timer.timeout.connect(self._on_video_search_applied)
        self._init_refresh_timer = QtCore.QTimer(self)
        self._init_refresh_timer.setSingleShot(True)
        self._init_refresh_timer.timeout.connect(self._on_initial_refresh_timeout)
        self._init_refresh_timer.start(60)
        self._auto_advance_delay_ms: int = self._AUTO_ADVANCE_DELAY_MS
        self._pending_auto_advance: tuple[int | None, int, str, int] | None = None
        self._live_annotation_signatures: dict[str, tuple[Any, ...]] = {}
        self._auto_advance_timer = QtCore.QTimer(self)
        self._auto_advance_timer.setSingleShot(True)
        self._auto_advance_timer.timeout.connect(self._on_auto_advance_timeout)
        self._busy_spinner_frame: int = 0
        self._busy_spinner_timer = QtCore.QTimer(self)
        self._busy_spinner_timer.setInterval(80)
        self._busy_spinner_timer.timeout.connect(self._on_busy_spinner_tick)

    @property
    def project(self) -> Project:
        """Loaded JABS project bound to this BALE window."""
        return self._project

    @property
    def is_closing(self) -> bool:
        """Return ``True`` once window shutdown has started."""
        return self._is_closing

    def _apply_default_splitter_sizes(
        self, total_w: int | None = None, total_h: int | None = None
    ) -> None:
        """Apply default 2/3 : 1/3 horizontal (2D Plot vs Inspector) and 60% : 40% vertical splits."""
        avail_w = max(420, int((total_w if total_w is not None else self.width()) - 24))
        left_w = round((2.0 / 3.0) * avail_w)
        right_w = max(260, avail_w - left_w)
        left_w = max(180, avail_w - right_w)
        self._upper_splitter.setSizes([left_w, right_w])

        avail_h = max(360, int((total_h if total_h is not None else self.height()) - 96))
        top_h = round(0.60 * avail_h)
        bot_h = max(140, avail_h - top_h)
        self._main_splitter.setSizes([top_h, bot_h])

    def _apply_initial_window_geometry(self) -> None:
        """Size dialog comfortably within the active screen so all edges stay resizable on every OS."""
        target_w, target_h = 1340, 820
        screen = self.screen() or QtWidgets.QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            if avail.width() > 0 and avail.height() > 0:
                target_w = max(self.minimumWidth(), min(target_w, avail.width() - 40))
                target_h = max(self.minimumHeight(), min(target_h, avail.height() - 60))
        self.resize(target_w, target_h)
        self._apply_default_splitter_sizes(target_w, target_h)

    # ------------------------------------------------------------------
    # UI Construction (Clean, Minimalist, Progressive Disclosure)
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self.setObjectName("baleDialog")
        self.setStyleSheet(DIALOG_WINDOW_QSS)

        outer_layout = QtWidgets.QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        self._bale_root = QtWidgets.QWidget(self)
        self._bale_root.setObjectName("baleRoot")
        self._bale_root.setStyleSheet(DIALOG_QSS)
        outer_layout.addWidget(self._bale_root)

        root_layout = QtWidgets.QVBoxLayout(self._bale_root)
        root_layout.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetDefaultConstraint)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # 1. Calm Editorial Top Bar (Behavior + Underline Tabs + CV + Undo/Recalc + Settings)
        top_bar = QtWidgets.QFrame()
        top_bar.setObjectName("baleTopBar")
        top_bar.setStyleSheet(TOP_BAR_QSS)
        top_bar.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Minimum,
        )
        tb = _FlowLayout(top_bar, h_spacing=8, v_spacing=4)
        tb.setContentsMargins(16, 5, 16, 5)

        self.beh_lbl = QtWidgets.QLabel("Behavior:")
        self.beh_lbl.setStyleSheet(f"font-weight: 600; color: {INK_MUTED}; border: none;")
        tb.addWidget(self.beh_lbl)

        self.behavior_title_lbl = QtWidgets.QLabel("")
        self.behavior_title_lbl.setStyleSheet(
            f"font-weight: 600; color: {INK_PRIMARY}; font-size: 14px; "
            "border: none; padding-right: 8px;"
        )
        self.behavior_title_lbl.setVisible(False)
        tb.addWidget(self.behavior_title_lbl)

        self.behavior_combo = QtWidgets.QComboBox()
        self.behavior_combo.setMinimumWidth(110)
        self.behavior_combo.setMaximumWidth(240)
        self.behavior_combo.setMinimumContentsLength(10)
        self.behavior_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.behavior_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.behavior_combo.currentIndexChanged.connect(self._on_behavior_combo_changed)
        tb.addWidget(self.behavior_combo)

        self.mode_group = QtWidgets.QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_audit_btn = QtWidgets.QPushButton("Labels")
        self.mode_audit_btn.setObjectName("modePill")
        self.mode_audit_btn.setCheckable(True)
        self.mode_audit_btn.setChecked(True)
        self.mode_audit_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.mode_audit_btn.setToolTip(
            "Review human labels that look mislabeled or need boundary trimming"
        )

        self.mode_predict_btn = QtWidgets.QPushButton("Predictions")
        self.mode_predict_btn.setObjectName("modePill")
        self.mode_predict_btn.setCheckable(True)
        self.mode_predict_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.mode_predict_btn.setToolTip(
            "Inspect classifier predictions and turn false-positives or uncertain clips into labels"
        )

        self.mode_subtypes_btn = QtWidgets.QPushButton("Groups")
        self.mode_subtypes_btn.setObjectName("modePill")
        self.mode_subtypes_btn.setCheckable(True)
        self.mode_subtypes_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.mode_subtypes_btn.setToolTip("Explore behavior sub-types and unusual motion patterns")

        self.mode_videos_btn = QtWidgets.QPushButton("Videos")
        self.mode_videos_btn.setObjectName("modePill")
        self.mode_videos_btn.setCheckable(True)
        self.mode_videos_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.mode_videos_btn.setToolTip(
            "Screen whole videos by behavior time, clip counts, zero-behavior videos, and rare videos"
        )

        self.mode_group.addButton(self.mode_audit_btn, 0)
        self.mode_group.addButton(self.mode_predict_btn, 1)
        self.mode_group.addButton(self.mode_subtypes_btn, 2)
        self.mode_group.addButton(self.mode_videos_btn, 3)
        self.mode_group.idClicked.connect(self._on_mode_pill_clicked)

        tb.addWidget(self.mode_audit_btn)
        tb.addWidget(self.mode_predict_btn)
        tb.addWidget(self.mode_subtypes_btn)
        tb.addWidget(self.mode_videos_btn)

        self.cv_badge = QtWidgets.QLabel("CV Tracks: --")
        self.cv_badge.setStyleSheet(cv_badge_qss("warn"))
        self.cv_badge.setVisible(False)
        tb.addWidget(self.cv_badge)

        self.undo_btn = QtWidgets.QPushButton("↶")
        self.undo_btn.setEnabled(False)
        self.undo_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.undo_btn.setStyleSheet(UTIL_BTN_QSS)
        self.undo_btn.setToolTip("Undo last label change (⌘Z / Ctrl+Z)")
        self.undo_btn.clicked.connect(self._on_undo_clicked)
        tb.addWidget(self.undo_btn)

        self.recalc_btn = QtWidgets.QPushButton("↻")
        self.recalc_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.recalc_btn.setIconSize(QtCore.QSize(14, 14))
        self.recalc_btn.setStyleSheet(UTIL_BTN_QSS)
        self.recalc_btn.setToolTip(
            "Re-run cross-validation scores and update the map from disk labels [R]"
        )
        self.recalc_btn.clicked.connect(self._on_recalc_btn_clicked)
        tb.addWidget(self.recalc_btn)

        self.options_btn = QtWidgets.QToolButton()
        self.options_btn.setText("Settings ▾")
        self.options_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.options_btn.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.options_btn.setStyleSheet(SETTINGS_BTN_QSS)
        self.options_btn.setToolTip("Map settings, triage preferences, CV status, and export")
        self._build_options_menu()
        tb.addWidget(self.options_btn)

        self.help_btn = QtWidgets.QPushButton("?")
        self.help_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.help_btn.setStyleSheet(UTIL_BTN_QSS)
        self.help_btn.setToolTip("Open the BALE User Guide")
        self.help_btn.clicked.connect(self._open_help_guide)
        tb.addWidget(self.help_btn)

        root_layout.addWidget(top_bar)

        # 1b. Slim Progressive-Disclosure Sub-Types Bar (Visible ONLY in 3. Sub-Types mode)
        self.subtypes_bar = QtWidgets.QFrame()
        self.subtypes_bar.setObjectName("baleSubBar")
        self.subtypes_bar.setStyleSheet(SUB_BAR_QSS)
        self.subtypes_bar.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Minimum,
        )
        stb = _FlowLayout(self.subtypes_bar, h_spacing=7, v_spacing=4)
        stb.setContentsMargins(16, 4, 16, 4)

        scope_lbl = QtWidgets.QLabel("Scope:")
        scope_lbl.setStyleSheet(f"font-weight: 600; color: {INK_SECONDARY}; border: none;")
        stb.addWidget(scope_lbl)

        self.subtypes_scope_combo = QtWidgets.QComboBox()
        self.subtypes_scope_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.subtypes_scope_combo.setMinimumContentsLength(10)
        self.subtypes_scope_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.subtypes_scope_combo.addItem("Positive Only", "pos_only")
        self.subtypes_scope_combo.addItem("All Labeled (Pos + Neg)", "all_labeled")
        self.subtypes_scope_combo.setToolTip(
            "Cluster only positive target bouts (default) or include Not-Behavior bouts"
        )
        self.subtypes_scope_combo.currentIndexChanged.connect(self._on_subtypes_controls_changed)
        stb.addWidget(self.subtypes_scope_combo)

        lens_lbl = QtWidgets.QLabel("Lens:")
        lens_lbl.setStyleSheet(f"font-weight: 600; color: {INK_SECONDARY}; border: none;")
        stb.addWidget(lens_lbl)

        self.subtypes_lens_combo = QtWidgets.QComboBox()
        self.subtypes_lens_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.subtypes_lens_combo.setMinimumContentsLength(12)
        self.subtypes_lens_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.subtypes_lens_combo.addItem("All Movement", "intrinsic")
        self.subtypes_lens_combo.addItem("Speed & Turning", "locomotion")
        self.subtypes_lens_combo.addItem("Body Posture", "posture")
        self.subtypes_lens_combo.addItem("Social Distance", "social")
        self.subtypes_lens_combo.addItem("Model-Weighted", "classifier_weighted")
        self.subtypes_lens_combo.addItem("Model Similarity", "rf_proximity")
        self.subtypes_lens_combo.setToolTip(
            "Choose which movement measurements separate bouts into groups"
        )
        self.subtypes_lens_combo.currentIndexChanged.connect(self._on_subtypes_lens_combo_changed)
        stb.addWidget(self.subtypes_lens_combo)

        k_lbl = QtWidgets.QLabel("Groups:")
        k_lbl.setStyleSheet(f"font-weight: 600; color: {INK_SECONDARY}; border: none;")
        stb.addWidget(k_lbl)

        self.subtypes_k_combo = QtWidgets.QComboBox()
        self.subtypes_k_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.subtypes_k_combo.setMinimumContentsLength(8)
        self.subtypes_k_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.subtypes_k_combo.addItem("Auto (2\u20136)", None)
        for k_val in range(2, 7):
            self.subtypes_k_combo.addItem(f"{k_val} groups", k_val)
        self.subtypes_k_combo.setToolTip(
            "Choose how many movement groups to form, or let BALE pick automatically"
        )
        self.subtypes_k_combo.currentIndexChanged.connect(self._on_subtypes_controls_changed)
        stb.addWidget(self.subtypes_k_combo)

        self.subtypes_summary_lbl = _ElidedLabel("")
        self.subtypes_summary_lbl.setStyleSheet(
            f"color: {INK_SECONDARY}; font-size: 11.5px; border: none;"
        )
        stb.addWidget(self.subtypes_summary_lbl)

        self.cage_skew_badge = QtWidgets.QLabel("")
        self.cage_skew_badge.setStyleSheet(
            f"background-color: #F6F0DF; color: {AMBER_TEXT}; border: none; "
            "border-radius: 4px; padding: 2px 8px; font-weight: 600; font-size: 11px;"
        )
        self.cage_skew_badge.setVisible(False)
        stb.addWidget(self.cage_skew_badge)

        self.subtypes_bar.setVisible(False)
        root_layout.addWidget(self.subtypes_bar)

        # 1c. Slim Progressive-Disclosure Whole-Video Screener Bar (Visible ONLY in 4. Videos mode)
        self.videos_bar = QtWidgets.QFrame()
        self.videos_bar.setObjectName("baleSubBar")
        self.videos_bar.setStyleSheet(SUB_BAR_QSS)
        self.videos_bar.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Minimum,
        )
        vtb = _FlowLayout(self.videos_bar, h_spacing=7, v_spacing=4)
        vtb.setContentsMargins(16, 4, 16, 4)

        vsrc_lbl = QtWidgets.QLabel("Source:")
        vsrc_lbl.setStyleSheet(f"font-weight: 600; color: {INK_SECONDARY}; border: none;")
        vtb.addWidget(vsrc_lbl)

        self.videos_source_combo = QtWidgets.QComboBox()
        self.videos_source_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.videos_source_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.videos_source_combo.setMaximumWidth(145)
        self.videos_source_combo.addItem("Predictions", "predictions")
        self.videos_source_combo.addItem("Human Labels", "labels")
        self.videos_source_combo.setToolTip(
            "Choose whether whole-video counts and screening use classifier predictions or human labels"
        )
        self.videos_source_combo.currentIndexChanged.connect(self._on_video_source_changed)
        vtb.addWidget(self.videos_source_combo)

        vpre_lbl = QtWidgets.QLabel("Filter:")
        vpre_lbl.setStyleSheet(f"font-weight: 600; color: {INK_SECONDARY}; border: none;")
        vtb.addWidget(vpre_lbl)

        self.videos_preset_combo = QtWidgets.QComboBox()
        self.videos_preset_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.videos_preset_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.videos_preset_combo.setMaximumWidth(210)
        for p_lbl, p_key in (
            ("All Videos", "all"),
            ("Unusual Videos (All)", "any_outlier"),
            ("High Behavior Time (%)", "high_frames"),
            ("High Bout Count", "high_bouts"),
            ("Long Bout", "long_bout"),
            ("Uncertain Bouts", "low_conf_pos"),
            ("Possible Missed Bouts", "low_conf_none"),
            ("Borderline Filter Shift", "fragile"),
            ("Zero Behavior", "zero_all"),
            ("Zero (High Conf)", "zero_high_conf"),
            ("Unlabeled w/ Behavior", "unlabeled_with_behavior"),
            ("Labeled Only", "labeled_only"),
            ("Has Hashtag / Comment", "has_comment"),
        ):
            self.videos_preset_combo.addItem(p_lbl, p_key)
        self.videos_preset_combo.setToolTip(
            "Filter videos by behavior amount, uncertain predictions, possible missed bouts, hashtags, or zero behavior"
        )
        self.videos_preset_combo.currentIndexChanged.connect(self._on_video_preset_changed)
        vtb.addWidget(self.videos_preset_combo)

        self.videos_unlabeled_btn = QtWidgets.QPushButton("Unlabeled Only")
        self.videos_unlabeled_btn.setObjectName("subPill")
        self.videos_unlabeled_btn.setCheckable(True)
        self.videos_unlabeled_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.videos_unlabeled_btn.setToolTip(
            "Restrict the video list to videos that have no human annotations yet"
        )
        self.videos_unlabeled_btn.toggled.connect(self._on_video_unlabeled_toggled)
        vtb.addWidget(self.videos_unlabeled_btn)

        self.videos_tag_filter_btn = _CategoryFilterButton(
            get_spec_fn=self._build_video_tag_filter_spec,
            on_toggle_fn=self._on_video_tag_item_toggled,
            on_solo_fn=self._on_video_tag_item_soloed,
            on_section_all_fn=self._on_video_tag_section_all,
            on_section_extra_fn=self._on_video_tag_section_extra,
            on_reset_all_fn=self._on_video_tag_reset_all,
            max_width=215,
            parent=self,
        )
        self.videos_tag_filter_btn.setToolTip(
            "Filter videos by JABS timeline #hashtags and comments"
        )
        self.videos_tag_filter_btn.setVisible(False)
        vtb.addWidget(self.videos_tag_filter_btn)

        self.videos_summary_lbl = _ElidedLabel("")
        self.videos_summary_lbl.setStyleSheet(
            f"color: {INK_SECONDARY}; font-size: 11.5px; border: none;"
        )
        vtb.addWidget(self.videos_summary_lbl)

        self.videos_bar.setVisible(False)
        root_layout.addWidget(self.videos_bar)

        # 2. Full-Height Workspace: Left Warm Stone [Map / Queue] | Right White Paper [Inspector]
        upper_splitter = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        self._upper_splitter = upper_splitter

        self._left_stone_pane = QtWidgets.QFrame()
        self._left_stone_pane.setObjectName("leftStonePane")
        self._left_stone_pane.setStyleSheet(
            f"QFrame#leftStonePane {{ background-color: {STONE_BG}; border: none; }}"
        )
        left_stone_lay = QtWidgets.QVBoxLayout(self._left_stone_pane)
        left_stone_lay.setContentsMargins(16, 8, 14, 6)
        left_stone_lay.setSpacing(0)

        main_splitter = QtWidgets.QSplitter(Qt.Orientation.Vertical)
        self._main_splitter = main_splitter

        # Left Top: Clean 2D Map Canvas on Warm Stone with Monochrome Floating Overlays
        scatter_panel = QtWidgets.QFrame()
        scatter_panel.setMinimumWidth(180)
        scatter_panel.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        scatter_panel.setStyleSheet(f"QFrame {{ background-color: {STONE_BG}; border: none; }}")
        scatter_vbox = QtWidgets.QVBoxLayout(scatter_panel)
        scatter_vbox.setContentsMargins(0, 0, 0, 2)
        scatter_vbox.setSpacing(0)

        self.scatter_fig = Figure(figsize=(6.4, 4.2), dpi=100, facecolor=STONE_BG)
        self.scatter_ax = self.scatter_fig.add_subplot(111)
        self.scatter_ax.set_facecolor(STONE_BG)
        self.scatter_canvas = _InteractiveAggCanvas(
            self.scatter_fig,
            self.scatter_ax,
            interactive_scatter=True,
            on_before_layout=self._on_scatter_before_layout,
            on_resized=lambda _w, _h: self._position_scatter_overlays(),
            top_pad_px=34.0,
            parent=scatter_panel,
        )
        self.scatter_canvas.point_clicked.connect(self._on_scatter_point_clicked)
        self.scatter_canvas.box_selected.connect(self._on_scatter_box_selected)
        self.scatter_canvas.lasso_selected.connect(self._on_scatter_lasso_selected)
        self.scatter_canvas.zoom_box_selected.connect(self._on_scatter_zoom_box)
        self.scatter_canvas.wheel_zoomed.connect(self._on_scatter_wheel_zoom)
        self.scatter_canvas.pan_dragged.connect(self._on_scatter_pan_dragged)
        self.scatter_canvas.reset_zoom_requested.connect(self._reset_scatter_zoom)
        self.scatter_canvas.context_menu_requested.connect(self._on_scatter_context_menu)

        self._map_overlays = MapOverlayToolbar(
            self.scatter_canvas,
            show_legend=self._show_map_legend,
            parent=self,
        )
        self.map_view_overlay = self._map_overlays.view_overlay
        self.map_tools_overlay = self._map_overlays.tools_overlay
        self.map_legend_overlay = self._map_overlays.legend_overlay
        self.map_view_group = self._map_overlays.view_group
        self.map_view_cage_btn = self._map_overlays.cage_btn
        self.map_view_sim_btn = self._map_overlays.sim_btn
        self.drag_mode_group = self._map_overlays.drag_mode_group
        self.drag_box_btn = self._map_overlays.drag_box_btn
        self.drag_lasso_btn = self._map_overlays.drag_lasso_btn
        self.drag_zoom_btn = self._map_overlays.drag_zoom_btn
        self.map_zoom_out_btn = self._map_overlays.zoom_out_btn
        self.map_zoom_in_btn = self._map_overlays.zoom_in_btn
        self.map_reset_zoom_btn = self._map_overlays.reset_zoom_btn
        self.expand_map_btn = self._map_overlays.expand_btn
        self.map_legend_toggle_btn = self._map_overlays.legend_toggle_btn
        self._map_overlays.view_mode_clicked.connect(self._on_map_view_pill_clicked)
        self._map_overlays.drag_mode_clicked.connect(self._on_drag_mode_pill_clicked)
        self._map_overlays.zoom_out_clicked.connect(lambda: self._zoom_scatter_by_step(1.28))
        self._map_overlays.zoom_in_clicked.connect(lambda: self._zoom_scatter_by_step(0.76))
        self._map_overlays.reset_zoom_clicked.connect(self._reset_scatter_zoom)
        self._map_overlays.expand_clicked.connect(self._toggle_expand_map)
        self._map_overlays.legend_toggled.connect(self._on_map_legend_overlay_toggled)

        scatter_vbox.addWidget(self.scatter_canvas, 1)
        main_splitter.addWidget(scatter_panel)

        # Left Bottom: Borderless Triage / Whole-Video Queue Table
        bottom_widget = QtWidgets.QWidget()
        bottom_widget.setMinimumWidth(0)
        bottom_widget.setStyleSheet(f"background-color: {STONE_BG};")
        bottom_vbox = QtWidgets.QVBoxLayout(bottom_widget)
        bottom_vbox.setContentsMargins(0, 6, 0, 0)
        bottom_vbox.setSpacing(5)

        self.bout_qbar_widget = QtWidgets.QWidget()
        qbar = _FlowLayout(self.bout_qbar_widget, h_spacing=6, v_spacing=4)
        qbar.setContentsMargins(0, 0, 0, 0)

        self.qfilter_group = QtWidgets.QButtonGroup(self)
        self.qfilter_group.setExclusive(True)
        self.qf_needs_btn = QtWidgets.QPushButton("To Do (0)")
        self.qf_needs_btn.setObjectName("subPill")
        self.qf_needs_btn.setCheckable(True)
        self.qf_needs_btn.setChecked(True)
        self.qf_needs_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.qf_needs_btn.setToolTip("Bouts you have not reviewed yet in this session")

        self.qf_done_btn = QtWidgets.QPushButton("Done (0)")
        self.qf_done_btn.setObjectName("subPill")
        self.qf_done_btn.setCheckable(True)
        self.qf_done_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.qf_done_btn.setToolTip("Bouts you have already reviewed or relabeled")

        self.qf_all_btn = QtWidgets.QPushButton("All (0)")
        self.qf_all_btn.setObjectName("subPill")
        self.qf_all_btn.setCheckable(True)
        self.qf_all_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.qf_all_btn.setToolTip("Show both unreviewed and reviewed bouts")

        self.qfilter_group.addButton(self.qf_needs_btn, 0)
        self.qfilter_group.addButton(self.qf_all_btn, 1)
        self.qfilter_group.addButton(self.qf_done_btn, 2)
        self.qfilter_group.idClicked.connect(self._on_queue_filter_pill_clicked)

        qbar.addWidget(self.qf_needs_btn)
        qbar.addWidget(self.qf_done_btn)
        qbar.addWidget(self.qf_all_btn)

        self.table_filter_btn = _CategoryFilterButton(
            get_spec_fn=self._build_category_filter_spec,
            on_toggle_fn=self._on_filter_item_toggled,
            on_solo_fn=self._on_filter_item_soloed,
            on_section_all_fn=self._on_filter_section_all,
            on_section_extra_fn=self._on_filter_section_extra,
            on_reset_all_fn=self._on_filter_reset_all,
            max_width=230,
            parent=self,
        )
        qbar.addWidget(self.table_filter_btn)

        self.quick_select_btn = QtWidgets.QToolButton()
        self.quick_select_btn.setText("Focus ▾")
        self.quick_select_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.quick_select_btn.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.quick_select_btn.setStyleSheet(SETTINGS_BTN_QSS)
        self.quick_select_btn.setToolTip(
            "Focus on a cohort: current video, animal track, borderline predictions, short flickers, or movement groups"
        )
        self.quick_select_menu = QtWidgets.QMenu(self)
        self.quick_select_menu.aboutToShow.connect(self._populate_quick_select_menu)
        self._attach_menu_hover_tooltips(self.quick_select_menu)
        self.quick_select_btn.setMenu(self.quick_select_menu)
        qbar.addWidget(self.quick_select_btn)

        self.search_input = QtWidgets.QLineEdit()
        self.search_input.setPlaceholderText("Search cage, video, #tag, comment…")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setMinimumWidth(140)
        self.search_input.setMaximumWidth(230)
        self.search_input.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.search_input.textChanged.connect(self._on_bout_search_text_changed)
        qbar.addWidget(self.search_input)

        bottom_vbox.addWidget(self.bout_qbar_widget)

        # Active Filter / Cohort Chips Strip (hidden when nothing is narrowing the list)
        self.active_chips_bar = ActiveFilterChipsBar()
        self.active_chips_layout = self.active_chips_bar.flow_layout
        bottom_vbox.addWidget(self.active_chips_bar)

        # Whole-Video Queue Filter Bar (Visible ONLY in 4. Videos mode)
        self.video_qbar_widget = QtWidgets.QWidget()
        vqbar = _FlowLayout(self.video_qbar_widget, h_spacing=6, v_spacing=4)
        vqbar.setContentsMargins(0, 0, 0, 0)

        self.video_todo_btn = QtWidgets.QPushButton("To Do (0)")
        self.video_todo_btn.setCheckable(True)
        self.video_todo_btn.setChecked(True)
        self.video_todo_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.video_todo_btn.setStyleSheet(TODO_TOGGLE_BTN_QSS)
        self.video_todo_btn.setToolTip(
            "Show only videos not yet marked Seen (uncheck to show all videos including Seen)"
        )
        self.video_todo_btn.toggled.connect(self._on_video_todo_toggled)
        vqbar.addWidget(self.video_todo_btn)

        self.vfilter_group = QtWidgets.QButtonGroup(self)
        self.vfilter_group.setExclusive(True)

        self.vf_all_btn = QtWidgets.QPushButton("All Videos (0)")
        self.vf_all_btn.setObjectName("subPill")
        self.vf_all_btn.setCheckable(True)
        self.vf_all_btn.setChecked(True)
        self.vf_all_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.vf_high_frames_btn = QtWidgets.QPushButton("Most Frames (0)")
        self.vf_high_frames_btn.setObjectName("subPill")
        self.vf_high_frames_btn.setCheckable(True)
        self.vf_high_frames_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.vf_high_frames_btn.setToolTip(
            "Videos with the highest total behavior frames / % time across the whole video"
        )

        self.vf_high_bouts_btn = QtWidgets.QPushButton("Most Bouts (0)")
        self.vf_high_bouts_btn.setObjectName("subPill")
        self.vf_high_bouts_btn.setCheckable(True)
        self.vf_high_bouts_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.vf_high_bouts_btn.setToolTip(
            "Videos with the highest total behavior bout count across the whole video"
        )

        self.vf_zero_btn = QtWidgets.QPushButton("Zero Beh (0)")
        self.vf_zero_btn.setObjectName("subPill")
        self.vf_zero_btn.setCheckable(True)
        self.vf_zero_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.vf_zero_btn.setToolTip(
            "Videos with 0 behavior frames and 0 behavior bouts (clean zero controls and missed-bout check)"
        )

        self.vf_outliers_btn = QtWidgets.QPushButton("Unusual Videos (0)")
        self.vf_outliers_btn.setObjectName("subPill")
        self.vf_outliers_btn.setCheckable(True)
        self.vf_outliers_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.vf_outliers_btn.setToolTip(
            "Videos flagged as unusual (high time/bouts, long bouts, uncertain bouts, or possible misses)"
        )

        self.vfilter_group.addButton(self.vf_all_btn, 0)
        self.vfilter_group.addButton(self.vf_high_frames_btn, 1)
        self.vfilter_group.addButton(self.vf_high_bouts_btn, 2)
        self.vfilter_group.addButton(self.vf_zero_btn, 3)
        self.vfilter_group.addButton(self.vf_outliers_btn, 4)
        self.vfilter_group.idClicked.connect(self._on_video_quick_pill_clicked)

        vqbar.addWidget(self.vf_all_btn)
        vqbar.addWidget(self.vf_high_frames_btn)
        vqbar.addWidget(self.vf_high_bouts_btn)
        vqbar.addWidget(self.vf_zero_btn)
        vqbar.addWidget(self.vf_outliers_btn)

        self.video_clear_sel_btn = QtWidgets.QPushButton("✕ Clear Map Selection")
        self.video_clear_sel_btn.setVisible(False)
        self.video_clear_sel_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.video_clear_sel_btn.setStyleSheet(
            f"QPushButton {{ background-color: {SELECTED_SAGE_BG}; color: {SAGE_DARK}; "
            f"font-weight: 600; padding: 3px 9px; border-radius: 5px; border: 1px solid #B7D3C2; }}"
        )
        self.video_clear_sel_btn.setToolTip("Clear active 2D video map selection [Esc]")
        self.video_clear_sel_btn.clicked.connect(self._on_clear_video_map_selection)
        vqbar.addWidget(self.video_clear_sel_btn)

        self.video_clear_tags_btn = QtWidgets.QPushButton("✕ Tags")
        self.video_clear_tags_btn.setVisible(False)
        self.video_clear_tags_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.video_clear_tags_btn.setStyleSheet(
            f"QPushButton {{ background-color: #EFEBF1; color: {PLUM_TAG_TEXT}; "
            "font-weight: 600; padding: 3px 9px; border-radius: 5px; border: 1px solid #D5CADB; }"
            "QPushButton:hover { background-color: #E4DDE8; }"
        )
        self.video_clear_tags_btn.setToolTip("Clear active #hashtag / comment filter [Esc]")
        self.video_clear_tags_btn.clicked.connect(self._on_video_tag_reset_all)
        vqbar.addWidget(self.video_clear_tags_btn)

        self.video_search_input = QtWidgets.QLineEdit()
        self.video_search_input.setPlaceholderText("Search video, cage, #tag, comment…")
        self.video_search_input.setClearButtonEnabled(True)
        self.video_search_input.setMinimumWidth(145)
        self.video_search_input.setMaximumWidth(230)
        self.video_search_input.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.video_search_input.textChanged.connect(self._on_video_search_text_changed)
        vqbar.addWidget(self.video_search_input)

        self.send_videos_btn = QtWidgets.QPushButton("Send to JABS")
        self.send_videos_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.send_videos_btn.setStyleSheet(SECONDARY_ACTION_BTN_QSS)
        self.send_videos_btn.setEnabled(self._central_widget is not None)
        self.send_videos_btn.setToolTip(
            "Load the currently displayed videos (in table sort order) into JABS's bottom < Prev | Next > Search Bar"
        )
        self.send_videos_btn.clicked.connect(self._on_send_videos_to_search_bar)
        vqbar.addWidget(self.send_videos_btn)

        self.export_videos_btn = QtWidgets.QPushButton("Export CSV")
        self.export_videos_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.export_videos_btn.setStyleSheet(SECONDARY_ACTION_BTN_QSS)
        self.export_videos_btn.setToolTip(
            "Export the whole-video summary table and screening categories to CSV"
        )
        self.export_videos_btn.clicked.connect(self._on_export_videos_csv_clicked)
        vqbar.addWidget(self.export_videos_btn)

        self.video_qbar_widget.setVisible(False)
        bottom_vbox.addWidget(self.video_qbar_widget)

        # Clean 5-Column Sortable Triage Table (Modes 1-3) + 10-Column Whole-Video Table (Mode 4)
        self.bottom_table_stack = QtWidgets.QStackedWidget()
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            [
                "Status",
                "Label",
                "Clip",
                "Duration",
                "Seen",
            ]
        )
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(False)
        self.table.setShowGrid(False)
        self.table.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._on_table_context_menu)
        self.table.setStyleSheet(TABLE_QSS)
        hdr = self.table.horizontalHeader()
        hdr.setStretchLastSection(False)
        hdr.setSectionsClickable(True)
        hdr.setSortIndicatorShown(False)
        hdr.sectionClicked.connect(self._on_table_header_clicked)
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(4, QtWidgets.QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(0, 128)
        self.table.setColumnWidth(1, 130)
        self.table.setColumnWidth(3, 118)
        self.table.setColumnWidth(4, 58)
        self.table.setTabKeyNavigation(False)
        self.table.installEventFilter(self)
        self.table.viewport().installEventFilter(self)
        self.table.itemSelectionChanged.connect(self._on_table_selection_changed)
        self.table.cellClicked.connect(self._on_table_cell_clicked)
        self.bottom_table_stack.addWidget(self.table)

        # Clean 10-Column Sortable Whole-Video Screening Table (Visible ONLY in 4. Videos mode)
        self.video_table = QtWidgets.QTableWidget(0, 10)
        self.video_table.setHorizontalHeaderLabels(
            [
                "Video",
                "Screening",
                "Frames (%)",
                "Bouts",
                "Max Bout",
                "Low-Conf",
                "Near-Miss",
                "Conf",
                "Labels",
                "Seen",
            ]
        )
        self.video_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.video_table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        self.video_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.video_table.setAlternatingRowColors(False)
        self.video_table.setShowGrid(False)
        self.video_table.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.video_table.verticalHeader().setVisible(False)
        self.video_table.verticalHeader().setDefaultSectionSize(27)
        self.video_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.video_table.customContextMenuRequested.connect(self._on_video_table_context_menu)
        self.video_table.setStyleSheet(TABLE_QSS)
        vhdr = self.video_table.horizontalHeader()
        vhdr.setStretchLastSection(False)
        vhdr.setSectionsClickable(True)
        vhdr.setSortIndicatorShown(True)
        vhdr.setSortIndicator(self._video_table_sort_col, self._video_table_sort_order)
        vhdr.sectionClicked.connect(self._on_video_table_header_clicked)
        # Keep all columns Interactive (never permanent ResizeToContents) to prevent O(N^2) Qt freezes
        for c_i in range(10):
            vhdr.setSectionResizeMode(c_i, QtWidgets.QHeaderView.ResizeMode.Interactive)
        self.video_table.setColumnWidth(0, 195)
        self.video_table.setTabKeyNavigation(False)
        self.video_table.installEventFilter(self)
        self.video_table.viewport().installEventFilter(self)
        self.video_table.itemSelectionChanged.connect(self._on_video_table_selection_changed)
        self.video_table.cellClicked.connect(self._on_video_table_cell_clicked)
        self.video_table.cellDoubleClicked.connect(
            lambda _r, c: None if c == 9 else self._on_video_open_clicked()
        )
        self.bottom_table_stack.addWidget(self.video_table)

        bottom_vbox.addWidget(self.bottom_table_stack, 1)

        main_splitter.addWidget(bottom_widget)
        main_splitter.setStretchFactor(0, 58)
        main_splitter.setStretchFactor(1, 42)
        left_stone_lay.addWidget(main_splitter, 1)

        upper_splitter.addWidget(self._left_stone_pane)

        # Right Pane: Modular Inspection Card + Canvas + Closest Bouts Panel
        card_panel = BoutInspectorCard()
        self._inspector_card = card_panel
        self._card_panel = card_panel
        self.card_eyebrow_lbl = card_panel.card_eyebrow_lbl
        self.card_title_lbl = card_panel.card_title_lbl
        self.play_clip_btn = card_panel.play_clip_btn
        self.card_meta_lbl = card_panel.card_meta_lbl
        self.card_tags_lbl = card_panel.card_tags_lbl
        self.diagnosis_frame = card_panel.diagnosis_frame
        self.diagnosis_summary_lbl = card_panel.diagnosis_summary_lbl
        self.diagnosis_details_btn = card_panel.diagnosis_details_btn
        self.diagnosis_lbl = card_panel.diagnosis_lbl
        self.bout_act_container = card_panel.bout_act_container
        self.mc_target_lbl = card_panel.mc_target_lbl
        self.target_pos_combo = card_panel.target_pos_combo
        self.primary_pos_btn = card_panel.primary_pos_btn
        self.secondary_neg_btn = card_panel.secondary_neg_btn
        self.trim_btn = card_panel.trim_btn
        self.examine_btn = card_panel.examine_btn
        self.more_actions_btn = card_panel.more_actions_btn
        self.more_actions_menu = card_panel.more_actions_menu
        self.clear_label_action = card_panel.clear_label_action
        self.split_bout_action = card_panel.split_bout_action
        self.similar_bouts_action = card_panel.similar_bouts_action
        self.send_queue_action = card_panel.send_queue_action
        self.batch_label_menu = card_panel.batch_label_menu
        self.batch_mark_pos_action = card_panel.batch_mark_pos_action
        self.batch_mark_neg_action = card_panel.batch_mark_neg_action
        self.batch_clear_action = card_panel.batch_clear_action
        self.video_action_bar = card_panel.video_action_bar
        self.video_open_btn = card_panel.video_open_btn
        self.video_open_start_btn = card_panel.video_open_start_btn
        self.video_inspect_preds_btn = card_panel.video_inspect_preds_btn
        self.video_inspect_labels_btn = card_panel.video_inspect_labels_btn
        self.video_seen_btn = card_panel.video_seen_btn
        self.bout_plot_hdr_container = card_panel.bout_plot_hdr_container
        self.view_group = card_panel.view_group
        self.view_prob_btn = card_panel.view_prob_btn
        self.view_feat_btn = card_panel.view_feat_btn
        self.view_pose_btn = card_panel.view_pose_btn
        self.view_clusters_btn = card_panel.view_clusters_btn

        for hdr_lbl in (self.card_title_lbl, self.card_meta_lbl, self.card_tags_lbl):
            hdr_lbl.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            hdr_lbl.customContextMenuRequested.connect(
                lambda pos, w=hdr_lbl: self._on_inspection_panel_context_menu(w.mapToGlobal(pos))
            )
        self.play_clip_btn.clicked.connect(self._on_play_clip_clicked)
        self.diagnosis_details_btn.setChecked(self._diagnosis_details_expanded)
        self.diagnosis_lbl.setVisible(self._diagnosis_details_expanded)
        self.diagnosis_details_btn.toggled.connect(self._toggle_diagnosis_details)
        self.target_pos_combo.currentIndexChanged.connect(self._on_target_pos_combo_changed)
        self.primary_pos_btn.clicked.connect(self._on_primary_action_1_clicked)
        self.secondary_neg_btn.clicked.connect(self._on_secondary_action_2_clicked)
        self.trim_btn.clicked.connect(self._on_trim_clicked)
        self.examine_btn.clicked.connect(self._on_toggle_examined_v_clicked)
        self.clear_label_action.triggered.connect(self._on_no_label_x_clicked)
        self.split_bout_action.triggered.connect(self._on_split_clicked)
        self.similar_bouts_action.triggered.connect(
            lambda: self._select_nearest_similar_bouts(DEFAULT_NEAREST_BOUTS_LIMIT)
        )
        self.send_queue_action.triggered.connect(self._on_send_queue_to_search_bar)
        self.batch_mark_pos_action.triggered.connect(
            lambda: self._trigger_batch_from_menu("set_behavior")
        )
        self.batch_mark_neg_action.triggered.connect(
            lambda: self._trigger_batch_from_menu("set_not_behavior")
        )
        self.batch_clear_action.triggered.connect(
            lambda: self._trigger_batch_from_menu("clear_label")
        )
        self._attach_menu_hover_tooltips(self.batch_label_menu)
        self.more_actions_menu.aboutToShow.connect(self._refresh_more_batch_menu)
        self._attach_menu_hover_tooltips(self.more_actions_menu)
        self.video_open_btn.clicked.connect(self._on_video_open_clicked)
        self.video_open_start_btn.clicked.connect(self._on_video_open_start_clicked)
        self.video_inspect_preds_btn.clicked.connect(
            lambda: self._on_video_inspect_bouts_clicked("predict")
        )
        self.video_inspect_labels_btn.clicked.connect(
            lambda: self._on_video_inspect_bouts_clicked("audit")
        )
        self.video_seen_btn.clicked.connect(self._on_toggle_video_seen_clicked)
        self.view_group.idClicked.connect(self._on_inspector_view_pill_clicked)

        # Single clean canvas inside the Inspection Paper
        self.insp_fig = Figure(figsize=(5.6, 2.3), dpi=100, facecolor=PAPER_BG)
        self.insp_ax = self.insp_fig.add_subplot(111)
        self.insp_ax.set_facecolor(PAPER_BG)
        self.insp_canvas = _InteractiveAggCanvas(
            self.insp_fig,
            self.insp_ax,
            interactive_x_scrub=True,
            on_before_layout=self._on_insp_before_layout,
            parent=card_panel,
        )
        self.insp_canvas.setMinimumSize(140, 110)
        self.insp_canvas.x_value_clicked.connect(self._on_prob_curve_frame_clicked)
        self.insp_canvas.y_value_clicked.connect(self._on_cluster_heatmap_row_clicked)
        self.insp_canvas.context_menu_requested.connect(
            lambda pos, _hit: self._on_inspection_panel_context_menu(pos)
        )
        card_panel.set_plot_canvas(self.insp_canvas, stretch=8)

        # Bottom-Right: Closest Bouts Comparison List (up to 10 closest bouts to working bout)
        self.closest_bouts_panel = ClosestBoutsPanel(card_panel)
        self.closest_bouts_eyebrow_lbl = self.closest_bouts_panel.eyebrow_lbl
        self.closest_bouts_summary_lbl = self.closest_bouts_panel.summary_lbl
        self.closest_bouts_filter_btn = self.closest_bouts_panel.filter_btn
        self.closest_bouts_table = self.closest_bouts_panel.table
        self.closest_bouts_panel.filter_similar_clicked.connect(
            lambda: self._select_nearest_similar_bouts(DEFAULT_NEAREST_BOUTS_LIMIT)
        )
        self.closest_bouts_panel.context_menu_requested.connect(
            self._on_closest_bouts_context_menu
        )
        self.closest_bouts_panel.bout_clicked.connect(self._on_closest_bout_idx_clicked)
        card_panel.add_bottom_widget(self.closest_bouts_panel, stretch=11)

        self._video_bottom_spacer = QtWidgets.QWidget()
        self._video_bottom_spacer.setStyleSheet("background: transparent; border: none;")
        self._video_bottom_spacer.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self._video_bottom_spacer.setVisible(False)
        card_panel.add_bottom_widget(self._video_bottom_spacer, stretch=10)

        upper_splitter.addWidget(card_panel)
        upper_splitter.setStretchFactor(0, 2)
        upper_splitter.setStretchFactor(1, 1)
        root_layout.addWidget(upper_splitter, 1)

        # 4. Calm Hairline Footer Bar (Elided Status Toast + Shortcut Hint)
        footer_frame = QtWidgets.QFrame()
        footer_frame.setStyleSheet(FOOTER_BAR_QSS)
        footer_bar = QtWidgets.QHBoxLayout(footer_frame)
        footer_bar.setContentsMargins(16, 4, 16, 5)
        footer_bar.setSpacing(10)

        self.status_summary_label = _ElidedLabel("")
        self.status_summary_label.setStyleSheet(
            "color: #4D6B57; font-size: 11.5px; font-weight: 400; border: none;"
        )
        footer_bar.addWidget(self.status_summary_label, 1)

        self.shortcut_hint_label = _ElidedLabel(
            "Keys: ↑/↓ Bout • Space Play • Z Keep • C Not • V Seen • T Trim • N Similar • M Expand • ⌘Z Undo"
        )
        self.shortcut_hint_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.shortcut_hint_label.setStyleSheet(
            f"color: {INK_MUTED}; font-size: 11.2px; border: none;"
        )
        footer_bar.addWidget(self.shortcut_hint_label, 1)

        root_layout.addWidget(footer_frame)

    def _build_options_menu(self) -> None:
        menu = QtWidgets.QMenu(self)
        self._options_menu = menu

        self.cv_status_menu_action = menu.addAction("Dual-Class CV Tracks: --")
        self.cv_status_menu_action.setEnabled(False)
        self.cv_status_menu_action.setToolTip(
            "Counts mouse tracks with both Behavior and Not-Behavior labels required for cross-validation."
        )
        menu.addSeparator()

        # 2D Projection submenu
        proj_menu = menu.addMenu("2D Map Projection")
        self._proj_menu = proj_menu
        proj_menu.menuAction().setToolTip(
            "Choose how bouts are arranged on the 2D map: spatial cage coordinates or movement similarity."
        )
        proj_grp = QtGui.QActionGroup(self)
        self._proj_menu_actions.clear()
        proj_tips = {
            "spatial": "Plot bouts at the mouse's physical (x, y) location inside the cage.",
            "pca": "Plot bouts by global movement similarity using fast PCA axes.",
            "mds": "Plot bouts by classifier Random Forest leaf proximity using MDS.",
            "tsne": "Plot bouts in local movement neighborhoods using t-SNE (slower on large cohorts).",
        }
        for label, key in (
            ("Cage Map (Spatial Arena)", "spatial"),
            ("Similarity (PCA)", "pca"),
            ("MDS (RF Proximity)", "mds"),
            ("t-SNE (Neighborhoods)", "tsne"),
        ):
            act = proj_menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(key == self._proj_method)
            act.setToolTip(proj_tips[key])
            act.triggered.connect(lambda _c=False, k=key: self._set_projection_method(k))
            proj_grp.addAction(act)
            self._proj_menu_actions[key] = act

        # Feature Space submenu
        space_menu = menu.addMenu("Feature Geometry")
        self._space_menu = space_menu
        self._space_menu_actions.clear()
        space_menu.menuAction().setToolTip(
            "Choose which movement features drive 2D map positions and Closest Bouts matching."
        )
        space_grp = QtGui.QActionGroup(self)
        space_tips = {
            "auto": "Uses classifier-weighted features in Labels/Predictions and all movement features in Groups.",
            "classifier": "Weights pose features by their importance in the trained JABS classifier.",
            "unsupervised": "Weights standardized movement features equally regardless of classifier importance.",
            "rf_proximity": "Measures distance by how often bouts land in the same Random Forest leaves.",
        }
        for label, key in (
            ("Auto (Match Active Mode)", "auto"),
            ("Classifier-Weighted", "classifier"),
            ("Unsupervised Kinematic", "unsupervised"),
            ("RF Leaf Proximity", "rf_proximity"),
        ):
            act = space_menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(key == self._space_override)
            act.setToolTip(space_tips[key])
            act.triggered.connect(lambda _c=False, k=key: self._set_space_override(k))
            space_grp.addAction(act)
            self._space_menu_actions[key] = act

        # Color By submenu
        color_menu = menu.addMenu("Color 2D Map By")
        self._color_menu = color_menu
        color_menu.menuAction().setToolTip("Override how dots are colored on the 2D map.")
        color_grp = QtGui.QActionGroup(self)
        color_tips = {
            "auto": "Colors dots to match the active tab (labels, predictions, or groups).",
            "class": "Colors each dot by its behavior class (Behavior vs. Not-Behavior).",
            "confusion": "Highlights suspected mislabels, trim candidates, and uncertain predictions.",
            "cluster": "Colors each dot by its movement sub-type group (G1..Gk).",
            "identity": "Colors dots by Animal ID (0..3) to spot mouse-specific patterns.",
            "video": "Colors dots by recording/cage to check for batch or camera effects.",
        }
        for label, key in (
            ("Auto (Match Active Mode)", "auto"),
            ("Behavior Class", "class"),
            ("Issue Severity", "confusion"),
            ("Group (G1..Gk)", "cluster"),
            ("Animal ID", "identity"),
            ("Video / Cage", "video"),
        ):
            act = color_menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(key == self._color_override)
            act.setToolTip(color_tips[key])
            act.triggered.connect(lambda _c=False, k=key: self._set_color_override(k))
            color_grp.addAction(act)

        # Prediction sample cap submenu
        cap_menu = menu.addMenu("Max Sampled Predictions")
        cap_menu.menuAction().setToolTip(
            "Caps how many predicted bouts BALE loads on the Predictions tab to keep scanning fast."
        )
        cap_grp = QtGui.QActionGroup(self)
        for n_cap in (300, 500, 1000, 2000):
            act = cap_menu.addAction(f"{n_cap} bouts")
            act.setCheckable(True)
            act.setChecked(n_cap == self._max_pred_bouts)
            act.setToolTip(
                f"Load up to {n_cap} predicted bouts when screening predictions (higher shows more bouts but loads slower)."
            )
            act.triggered.connect(lambda _c=False, n=n_cap: self._set_max_pred_bouts(n))
            cap_grp.addAction(act)

        menu.addSeparator()

        self.auto_seek_action = menu.addAction("Auto-Seek JABS Player on Selection")
        self.auto_seek_action.setCheckable(True)
        self.auto_seek_action.setChecked(True)
        self.auto_seek_action.setToolTip(
            "Automatically loads the video and jumps JABS to the selected bout, video, or next auto-advanced bout."
        )

        self.bring_jabs_to_front_action = menu.addAction("Bring JABS Window to Front on Click")
        self.bring_jabs_to_front_action.setCheckable(True)
        self.bring_jabs_to_front_action.setChecked(True)
        self.bring_jabs_to_front_action.setToolTip(
            "Raises the main JABS video window in front of BALE whenever you click a bout, video, map dot, timeline, or Play/Open."
        )

        self.auto_mark_viewed_action = menu.addAction(
            "Auto-Mark Seen (V) When Played or Opened in JABS"
        )
        self.auto_mark_viewed_action.setCheckable(True)
        self.auto_mark_viewed_action.setChecked(True)
        self.auto_mark_viewed_action.setToolTip(
            "Automatically marks bouts and videos as Seen when opened or played in JABS so you can track what you have already checked."
        )

        self.auto_advance_action = menu.addAction("Auto-Advance to Next Bout After Edit")
        self.auto_advance_action.setCheckable(True)
        self.auto_advance_action.setChecked(False)
        self.auto_advance_action.toggled.connect(self._on_auto_advance_toggled)
        self.auto_advance_action.setToolTip(
            "After you label, confirm (Z), mark Not-Behavior (C), trim (T), split, or clear a bout in BALE or in the JABS window, pauses briefly (~0.4 s) so you see the updated label on the ethogram before automatically selecting the next bout and seeking JABS to it (applies on Labels, Predictions, and Groups tabs)."
        )

        self.pair_opposite_action = menu.addAction(
            "Auto-Pair Opposite Class on Single-Class Tracks (Dual-Class CV)"
        )
        self.pair_opposite_action.setCheckable(True)
        self.pair_opposite_action.setChecked(True)
        self.pair_opposite_action.setToolTip(
            "For binary behaviors: when you confirm a bout on a mouse track with no other labels yet, adds a short matching Not-Behavior label on a quiet stretch so JABS cross-validation can include that track."
        )

        self.show_pred_backdrop_action = menu.addAction(
            "Show Labeled Context Backdrop in Prediction Map"
        )
        self.show_pred_backdrop_action.setCheckable(True)
        self.show_pred_backdrop_action.setChecked(True)
        self.show_pred_backdrop_action.setToolTip(
            "Draws your existing human labels as faint background dots on the Predictions 2D map so you can compare predictions against your labeled Behavior and Not-Behavior clusters."
        )
        self.show_pred_backdrop_action.toggled.connect(lambda _c=False: self._draw_scatter())

        self.sync_plot_to_queue_tab_action = menu.addAction(
            "Restrict 2D Map to Active Queue Tab (To Do / Done)"
        )
        self.sync_plot_to_queue_tab_action.setCheckable(True)
        self.sync_plot_to_queue_tab_action.setChecked(False)
        self.sync_plot_to_queue_tab_action.setToolTip(
            "By default the 2D map shows all bouts. Turn this on to hide dots that are not in the active To Do or Done table tab."
        )
        self.sync_plot_to_queue_tab_action.toggled.connect(lambda _c=False: self._draw_scatter())

        self.show_map_legend_action = menu.addAction("Show 2D Map Legend")
        self.show_map_legend_action.setCheckable(True)
        self.show_map_legend_action.setChecked(self._show_map_legend)
        self.show_map_legend_action.setToolTip(
            "Show or hide the legend above the 2D map (mirrors the Legend button on the map toolbar)."
        )
        self.show_map_legend_action.toggled.connect(self._on_show_map_legend_toggled)

        menu.addSeparator()
        reset_beh_act = menu.addAction("↺ Reset Seen Flags (Current Behavior)…")
        reset_beh_act.setToolTip(
            "Clears saved Seen checkmarks for the current behavior only without changing any labels."
        )
        reset_beh_act.triggered.connect(lambda: self._on_reset_examined_flags(all_behaviors=False))

        reset_all_act = menu.addAction("↺ Reset All Seen Flags (Project)…")
        reset_all_act.setToolTip(
            "Clears all saved Seen checkmarks across every behavior and video in this project."
        )
        reset_all_act.triggered.connect(lambda: self._on_reset_examined_flags(all_behaviors=True))

        menu.addSeparator()
        send_q_act = menu.addAction("Send Current Queue to JABS Search Bar")
        send_q_act.setToolTip(
            "Sends the currently filtered list of bouts or videos to the main JABS Search panel."
        )
        send_q_act.triggered.connect(self._on_send_queue_to_search_bar)
        self._send_queue_action = send_q_act

        export_act = menu.addAction("Export CSV + Summary Figure (PNG & SVG)…")
        export_act.setToolTip(
            "Exports the active bout/video table as a CSV spreadsheet plus a summary figure."
        )
        export_act.triggered.connect(self._on_export_clicked)
        self._export_action = export_act

        menu.aboutToShow.connect(self._sync_options_menu_state)
        for target_menu in (menu, proj_menu, space_menu, color_menu, cap_menu):
            self._attach_menu_hover_tooltips(target_menu)

        self.options_btn.setMenu(menu)

    def _sync_options_menu_state(self) -> None:
        """Keep Settings menu enabled states and export labels synced to active mode."""
        is_bout = self._mode != "videos"
        if self._proj_menu is not None:
            self._proj_menu.menuAction().setEnabled(is_bout)
        if self._space_menu is not None:
            self._space_menu.menuAction().setEnabled(is_bout)
        if self._color_menu is not None:
            self._color_menu.menuAction().setEnabled(is_bout)
        self.show_pred_backdrop_action.setEnabled(is_bout)
        self.sync_plot_to_queue_tab_action.setEnabled(is_bout)
        self.auto_advance_action.setEnabled(is_bout)
        if self._send_queue_action is not None:
            self._send_queue_action.setEnabled(self._central_widget is not None)
        if self._export_action is not None:
            if is_bout:
                self._export_action.setText("Export CSV + Summary Figure (PNG & SVG)…")
                self._export_action.setToolTip(
                    "Exports all bouts as a CSV spreadsheet plus a 4-panel summary figure (PNG & SVG)."
                )
            else:
                self._export_action.setText("Export Video Summary CSV…")
                self._export_action.setToolTip(
                    "Exports whole-video screening stats and buckets as a CSV spreadsheet."
                )
        for key, act in self._space_menu_actions.items():
            act.blockSignals(True)
            act.setChecked(key == self._space_override)
            act.blockSignals(False)

    def _attach_menu_hover_tooltips(self, menu: QtWidgets.QMenu) -> None:
        """Enable debounced side-positioned explanation popovers for hovered menu items."""
        self._menu_help.attach(menu)

    def _show_pending_menu_help(self) -> None:
        """Show the menu help popover beside the currently hovered menu action."""
        self._menu_help.show_pending()

    def _hide_menu_help(self) -> None:
        """Hide the menu help popover and cancel any pending hover timers."""
        self._menu_help.hide()

    # ------------------------------------------------------------------
    # Signal Wiring, Lifecycle & Populate Helpers
    # ------------------------------------------------------------------
    def _wire_central_widget_signals(self) -> None:
        if self._central_widget is None:
            return
        if hasattr(self._central_widget, "labels_modified"):
            sig = self._central_widget.labels_modified
            sig.connect(self._on_external_jabs_labels_modified)
            self._central_widget_connections.append((sig, self._on_external_jabs_labels_modified))
        if hasattr(self._central_widget, "search_hit_loaded"):
            sig = self._central_widget.search_hit_loaded
            sig.connect(self._on_external_search_hit_loaded)
            self._central_widget_connections.append((sig, self._on_external_search_hit_loaded))

    def _on_initial_refresh_timeout(self) -> None:
        if not self._is_closing and self._report is None and self._active_worker is None:
            self.refresh_analysis()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """Apply default 2/3 : 1/3 horizontal splitter proportions on first window reveal."""
        super().showEvent(event)
        if not self._initial_splitters_applied:
            self._initial_splitters_applied = True
            if not self._map_expanded:
                self._apply_default_splitter_sizes()
        self._position_scatter_overlays()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Keep Mode 4 Video column well-proportioned when resizing between desktop and compact widths."""
        super().resizeEvent(event)
        if self._mode == "videos" and self.video_table.rowCount() > 0:
            self._fit_video_table_columns()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Cancel pending background scans, release caches, and close the explorer dialog safely."""
        self._is_closing = True
        self._queued_refresh = False
        self._queued_video_refresh = False
        self._pending_bring_main_window_to_front = False
        self._init_refresh_timer.stop()
        self._auto_advance_timer.stop()
        self._pending_auto_advance = None
        self._busy_spinner_timer.stop()
        self._scatter_redraw_timer.stop()
        self._bout_search_timer.stop()
        self._video_search_timer.stop()
        self._menu_help.shutdown()
        for obj in (
            self.table,
            self.table.viewport(),
            self.video_table,
            self.video_table.viewport(),
        ):
            obj.removeEventFilter(self)
        help_dlg = self._standalone_help_dialog
        if help_dlg is not None:
            self._standalone_help_dialog = None
            help_dlg.close()
        for btn in (self.table_filter_btn, self.videos_tag_filter_btn):
            popup = btn.popup_widget()
            if popup is not None:
                popup.hide()
        self.scatter_canvas.dispose()
        self.insp_canvas.dispose()
        for worker in (self._active_worker, self._spatial_worker, self._video_worker):
            if worker is not None:
                if hasattr(worker, "cancel_event"):
                    worker.cancel_event.set()
                if hasattr(worker, "signals"):
                    with contextlib.suppress(RuntimeError, TypeError):
                        worker.signals.disconnect(self)
        self._active_worker = None
        self._spatial_worker = None
        self._video_worker = None
        self._identity_label_cache.clear()
        self._video_ext_id_cache.clear()
        self._video_fps_cache.clear()
        self._quick_select_submenus.clear()
        self._repr_matrix_cache = None
        clear_pose_cache()
        clear_spatial_cache()
        clear_icon_cache()
        while self._central_widget_connections:
            sig, slot = self._central_widget_connections.pop()
            with contextlib.suppress(TypeError, RuntimeError):
                sig.disconnect(slot)
        super().closeEvent(event)

    @staticmethod
    def _ensure_origin_snapshot(rec: BoutRecord) -> None:
        """Preserve original pre-edit bout identity fields so clearing restores cleanly."""
        if rec.origin_source is None:
            rec.origin_source = rec.source
        if not rec.origin_class_name:
            rec.origin_class_name = rec.class_name
        if not rec.origin_behavior:
            rec.origin_behavior = rec.behavior
        if rec.origin_is_positive is None:
            rec.origin_is_positive = rec.is_positive

    def _schedule_scatter_redraw(self) -> None:
        """Coalesce rapid 2D scatter redraws so sequential hotkey edits never stutter."""
        if self._is_closing or self._report is None:
            return
        self._scatter_redraw_timer.start()

    def _loaded_video_name(self) -> str | None:
        """Return basename of the video currently loaded in JABS, or None."""
        if self._central_widget is None:
            return None
        loaded = getattr(self._central_widget, "loaded_video", None)
        if not isinstance(loaded, str | Path):
            return None
        return Path(loaded).name or None

    @staticmethod
    def _live_annotation_signature(live_labels: Any) -> tuple[Any, ...] | None:
        """Build a comparable snapshot of `VideoLabels.timeline_annotations`."""
        t_anns = getattr(live_labels, "timeline_annotations", None)
        serialize_fn = getattr(t_anns, "serialize", None) if t_anns is not None else None
        if callable(serialize_fn):
            items = [
                (
                    d.get("start"),
                    d.get("end"),
                    d.get("tag"),
                    d.get("description"),
                    d.get("identity"),
                    d.get("color"),
                )
                for d in serialize_fn()
            ]
            return tuple(sorted(items, key=str))
        if isinstance(t_anns, Sized):
            return (len(t_anns),)
        return None

    def _cw_controls(self) -> Any | None:
        """Return public ``CentralWidget.controls`` when attached, or ``None``."""
        cw = self._central_widget
        return getattr(cw, "controls", None) if cw is not None else None

    def _cw_labels(self) -> VideoLabels | None:
        """Return public ``CentralWidget.labels`` when attached, or ``None``."""
        cw = self._central_widget
        return getattr(cw, "labels", None) if cw is not None else None

    def _cw_pose_est(self) -> Any | None:
        """Return public ``CentralWidget.pose_est`` when attached, or ``None``."""
        cw = self._central_widget
        return getattr(cw, "pose_est", None) if cw is not None else None

    def _cw_last_edited_range(self) -> tuple[int, str, int, int] | None:
        """Return public ``CentralWidget.last_edited_range`` when available."""
        cw = self._central_widget
        edited = getattr(cw, "last_edited_range", None) if cw is not None else None
        if isinstance(edited, tuple) and len(edited) == 4:
            return (int(edited[0]), str(edited[1]), int(edited[2]), int(edited[3]))
        return None

    def _cw_last_edit_seq(self) -> int | None:
        """Return public ``CentralWidget.last_edit_seq`` when available."""
        cw = self._central_widget
        seq = getattr(cw, "last_edit_seq", None) if cw is not None else None
        if isinstance(seq, int) and not isinstance(seq, bool):
            return int(seq)
        return None

    def _consume_central_edit(self) -> None:
        """Mark the latest central-widget manual edit as consumed by BALE."""
        edit_seq = self._cw_last_edit_seq()
        if edit_seq is not None and edit_seq > self._consumed_central_edit_seq:
            self._consumed_central_edit_seq = edit_seq
        self._consumed_central_edit_range = self._cw_last_edited_range()

    def _video_fps(self, video: str) -> float:
        """Resolve and cache actual fps for ``video`` (falling back to 30.0 if unavailable)."""
        return resolve_video_fps(
            self._project,
            video,
            live_pose=self._live_pose_for_video(video),
            cache=self._video_fps_cache,
        )

    def _snapshot_live_annotation_count(self) -> None:
        """Record current timeline-annotation snapshot for the loaded JABS video."""
        if self._central_widget is None:
            return
        loaded_name = self._loaded_video_name()
        live_labels = self._cw_labels()
        if loaded_name is None or live_labels is None:
            return
        sig = self._live_annotation_signature(live_labels)
        if sig is not None:
            self._live_annotation_signatures[loaded_name] = sig

    def _is_external_edit_on_selected_bout(self, rec: BoutRecord, loaded_name: str) -> bool:
        """Return True only when an unconsumed main-window edit matches bout identity, behavior, and frames."""
        if self._report is None or Path(rec.video).name != loaded_name:
            return False
        edited = self._cw_last_edited_range()
        if edited is None:
            return False
        edit_seq = self._cw_last_edit_seq()
        if edit_seq is not None:
            if edit_seq <= self._consumed_central_edit_seq:
                return False
        elif edited == self._consumed_central_edit_range:
            return False
        ed_ident, ed_behavior, ed_start, ed_end = edited
        if int(ed_ident) != int(rec.identity):
            return False
        if self._report.is_multiclass:
            valid_behaviors = {
                MULTICLASS_NONE_BEHAVIOR,
                *list(self._project.settings_manager.behavior_names),
            }
            expected_beh = (
                rec.behavior or getattr(rec, "origin_behavior", "") or self._report.behavior
            )
            if (
                not ed_behavior
                or ed_behavior not in valid_behaviors
                or (expected_beh and ed_behavior != expected_beh)
            ):
                return False
        else:
            expected_beh = self._report.behavior or rec.behavior
            if not ed_behavior or ed_behavior != expected_beh:
                return False
        return int(ed_start) <= int(rec.end_frame) and int(ed_end) >= int(rec.start_frame)

    def _sync_bouts_from_central_labels(self) -> int:
        """Reconcile in-memory bouts & table rows with edits made in the main JABS GUI (`< 1 ms`)."""
        if self._report is None or self._central_widget is None:
            return 0
        loaded_name = self._loaded_video_name()
        live_labels = self._cw_labels()
        if loaded_name is None or live_labels is None:
            return 0

        ann_sig = self._live_annotation_signature(live_labels)
        prev_ann_sig = self._live_annotation_signatures.get(loaded_name)
        annotations_changed = (
            prev_ann_sig is not None and ann_sig is not None and ann_sig != prev_ann_sig
        )
        if ann_sig is not None:
            self._live_annotation_signatures[loaded_name] = ann_sig

        records = self._report.feature_matrix.records
        sm = self._project.settings_manager
        is_mc = self._report.is_multiclass
        pos_val = int(TrackLabels.Label.BEHAVIOR.value)
        neg_val = int(TrackLabels.Label.NOT_BEHAVIOR.value)
        mc_behaviors = [MULTICLASS_NONE_BEHAVIOR, *list(sm.behavior_names)] if is_mc else []

        changed_indices: list[int] = []
        touched_identities: set[int] = set()
        cur_idx = self._selected_bout_idx
        cur_new_labeled: bool | None = None
        n_frames_live = int(getattr(live_labels, "num_frames", 0) or 0)

        for b_idx, rec in enumerate(records):
            if Path(rec.video).name != loaded_name:
                continue
            self._ensure_origin_snapshot(rec)
            origin_src = str(getattr(rec, "origin_source", rec.source))
            ident_str = str(rec.identity)
            s = max(0, int(rec.start_frame))
            e = int(rec.end_frame)
            if n_frames_live > 0:
                e = min(n_frames_live - 1, e)
            if s > e:
                continue

            new_labeled = False
            new_is_pos = False
            new_beh = rec.behavior
            new_cls = rec.class_name

            if is_mc:
                best_cnt = 0
                best_name = ""
                for b_name in mc_behaviors:
                    try:
                        arr = live_labels.get_track_labels(ident_str, b_name).get_labels()
                    except Exception:
                        continue
                    if len(arr) <= s:
                        continue
                    cnt = int(np.count_nonzero(np.asarray(arr[s : e + 1]) == pos_val))
                    if cnt > best_cnt:
                        best_cnt = cnt
                        best_name = b_name
                if best_cnt > 0:
                    new_labeled = True
                    new_beh = best_name
                    new_cls = best_name
                    new_is_pos = best_name != MULTICLASS_NONE_BEHAVIOR
            else:
                beh_key = (
                    rec.behavior
                    if (rec.behavior and rec.behavior != MULTICLASS_NONE_BEHAVIOR)
                    else self._report.behavior
                )
                try:
                    arr = live_labels.get_track_labels(ident_str, beh_key).get_labels()
                except Exception:
                    arr = None
                if arr is not None and len(arr) > s:
                    sl = np.asarray(arr[s : e + 1])
                    n_pos = int(np.count_nonzero(sl == pos_val))
                    n_neg = int(np.count_nonzero(sl == neg_val))
                    if n_pos > 0 or n_neg > 0:
                        new_labeled = True
                        new_beh = beh_key
                        new_is_pos = n_pos >= n_neg
                        new_cls = beh_key if new_is_pos else f"Not-{beh_key}"

            if b_idx == cur_idx:
                cur_new_labeled = new_labeled

            if new_labeled:
                was_same = (
                    rec.source == "labeled"
                    and rec.class_name == new_cls
                    and rec.is_positive == new_is_pos
                    and rec.bout_id not in self._unlabeled_bout_ids
                    and rec.bout_id not in self._deleted_bout_ids
                )
                if not was_same:
                    rec.source = "labeled"
                    rec.behavior = new_beh
                    rec.class_name = new_cls
                    rec.is_positive = new_is_pos
                    self._deleted_bout_ids.discard(rec.bout_id)
                    self._unlabeled_bout_ids.discard(rec.bout_id)
                    self._examined_only_bout_ids.discard(rec.bout_id)
                    self._reviewed_bout_ids.add(rec.bout_id)
                    self._pinned_needs_review_bout_ids.add(rec.bout_id)
                    gui_note = f"✓ Labeled {new_cls} in JABS"
                    self._saved_notes_by_bout[rec.bout_id] = gui_note
                    self._examined_store.mark(rec, action="gui_edit", note=gui_note, persist=False)
                    changed_indices.append(b_idx)
                    touched_identities.add(int(rec.identity))
            else:
                if origin_src == "predicted" and rec.source == "labeled":
                    rec.source = "predicted"
                    rec.behavior = str(getattr(rec, "origin_behavior", rec.behavior))
                    rec.class_name = str(getattr(rec, "origin_class_name", rec.class_name))
                    rec.is_positive = bool(getattr(rec, "origin_is_positive", True))
                    self._reviewed_bout_ids.discard(rec.bout_id)
                    self._examined_only_bout_ids.discard(rec.bout_id)
                    self._unlabeled_bout_ids.discard(rec.bout_id)
                    self._saved_notes_by_bout.pop(rec.bout_id, None)
                    self._examined_store.unmark(rec, persist=False)
                    changed_indices.append(b_idx)
                    touched_identities.add(int(rec.identity))
                elif (
                    origin_src == "labeled"
                    and rec.source == "labeled"
                    and rec.bout_id not in self._unlabeled_bout_ids
                ):
                    rec.class_name = "No Label"
                    rec.is_positive = False
                    self._unlabeled_bout_ids.add(rec.bout_id)
                    self._examined_only_bout_ids.discard(rec.bout_id)
                    self._reviewed_bout_ids.add(rec.bout_id)
                    self._pinned_needs_review_bout_ids.add(rec.bout_id)
                    gui_clr = "○ Cleared (No Label) in JABS"
                    self._saved_notes_by_bout[rec.bout_id] = gui_clr
                    self._examined_store.mark(rec, action="no_label", note=gui_clr, persist=False)
                    changed_indices.append(b_idx)
                    touched_identities.add(int(rec.identity))

        if (
            not changed_indices
            and not annotations_changed
            and self._mode != "videos"
            and cur_idx is not None
            and 0 <= cur_idx < len(records)
            and self._is_external_edit_on_selected_bout(records[cur_idx], loaded_name)
        ):
            cur_rec = records[cur_idx]
            if cur_new_labeled is True:
                if cur_rec.bout_id not in self._reviewed_bout_ids:
                    self._deleted_bout_ids.discard(cur_rec.bout_id)
                    self._unlabeled_bout_ids.discard(cur_rec.bout_id)
                    self._examined_only_bout_ids.discard(cur_rec.bout_id)
                    self._reviewed_bout_ids.add(cur_rec.bout_id)
                    self._pinned_needs_review_bout_ids.add(cur_rec.bout_id)
                    gui_note = f"✓ Confirmed {cur_rec.class_name} in JABS"
                    self._saved_notes_by_bout[cur_rec.bout_id] = gui_note
                    self._examined_store.mark(
                        cur_rec, action="confirmed", note=gui_note, persist=False
                    )
                    changed_indices.append(cur_idx)
                elif self.auto_advance_action.isChecked():
                    changed_indices.append(cur_idx)
            elif cur_new_labeled is False and self.auto_advance_action.isChecked():
                if cur_rec.bout_id not in self._reviewed_bout_ids:
                    self._unlabeled_bout_ids.add(cur_rec.bout_id)
                    self._examined_only_bout_ids.discard(cur_rec.bout_id)
                    self._reviewed_bout_ids.add(cur_rec.bout_id)
                    self._pinned_needs_review_bout_ids.add(cur_rec.bout_id)
                    gui_clr = "○ Cleared (No Label) in JABS"
                    self._saved_notes_by_bout[cur_rec.bout_id] = gui_clr
                    self._examined_store.mark(
                        cur_rec, action="no_label", note=gui_clr, persist=False
                    )
                changed_indices.append(cur_idx)

        self._consume_central_edit()
        if not changed_indices:
            self._last_external_sync_auto_advanced = False
            return 0
        self._examined_store.save()

        # Refresh CV track counts for touched video using JABS's fragmented counts
        touched_videos = {records[i].video for i in changed_indices if 0 <= i < len(records)} or {
            loaded_name
        }
        self._refresh_cv_badge_from_project(touched_videos)

        self._update_queue_filter_counts()
        self._update_table_rows_in_place(changed_indices)
        self._cancel_pending_auto_advance()

        auto_advanced = False
        if (
            self._mode != "videos"
            and self.auto_advance_action.isChecked()
            and cur_idx is not None
            and cur_idx in set(changed_indices)
        ):
            next_b_idx = self._peek_next_bout_after_current(cur_idx)
            if next_b_idx is not None:
                self._update_inspector_card(sync_mc_target=False, redraw_plot=False)
                self._schedule_auto_advance(
                    expected_selected=cur_idx,
                    target_b_idx=next_b_idx,
                    source="external",
                )
                auto_advanced = True

        self._last_external_sync_auto_advanced = auto_advanced
        if not auto_advanced and self._selected_bout_idx in set(changed_indices):
            self._update_inspector_card(sync_mc_target=False, redraw_plot=False)
        elif not auto_advanced and self._selected_bout_idx is not None:
            self._update_closest_bouts_panel(self._selected_bout_idx)
        self._schedule_scatter_redraw()
        return len(changed_indices)

    def _on_auto_advance_toggled(self, checked: bool) -> None:
        """Cancel any queued auto-advance transition when the user disables Auto-Advance."""
        if not checked:
            self._cancel_pending_auto_advance()

    def _cancel_pending_auto_advance(self) -> None:
        """Stop any pending post-edit auto-advance dwell timer and clear its target."""
        self._auto_advance_timer.stop()
        self._pending_auto_advance = None

    def _schedule_auto_advance(
        self,
        *,
        expected_selected: int | None,
        target_b_idx: int,
        source: str,
    ) -> None:
        """Pause briefly after an edit so ethogram changes remain visible before advancing."""
        self._cancel_pending_auto_advance()
        if (
            self._is_closing
            or self._report is None
            or self._mode == "videos"
            or not self.auto_advance_action.isChecked()
        ):
            return
        self._pending_auto_advance = (
            expected_selected,
            int(target_b_idx),
            source,
            id(self._report),
        )
        self._auto_advance_timer.start(max(0, int(self._auto_advance_delay_ms)))

    def _on_auto_advance_timeout(self) -> None:
        """Complete a queued auto-advance transition once the visual confirmation dwell elapses."""
        pending = self._pending_auto_advance
        self._pending_auto_advance = None
        if (
            pending is None
            or self._is_closing
            or self._report is None
            or self._mode == "videos"
            or not self.auto_advance_action.isChecked()
        ):
            return
        expected_sel, target_b_idx, source_tag, expected_report_id = pending
        if id(self._report) != expected_report_id or self._selected_bout_idx != expected_sel:
            return
        records = self._report.feature_matrix.records
        if not (0 <= target_b_idx < len(records)):
            return
        nxt_row = self._find_table_row_for_bout(target_b_idx)
        if nxt_row is None:
            return
        self._selected_bout_idx = target_b_idx
        self.table.blockSignals(True)
        self._suppress_auto_seek = True
        try:
            self._select_and_scroll_row(self.table, nxt_row)
        finally:
            self._suppress_auto_seek = False
            self.table.blockSignals(False)
        sel_rows = tuple(sorted({it.row() for it in self.table.selectedItems()}))
        self._last_table_multi_sel_rows = sel_rows if len(sel_rows) >= 2 else ()
        self._last_table_multi_sel_count = len(self._last_table_multi_sel_rows)
        self._refresh_active_filter_chips()
        self._update_inspector_card(redraw_plot=True)
        self._schedule_scatter_redraw()
        if self.auto_seek_action.isChecked():
            self._seek_bout_in_main_window(
                records[target_b_idx], b_idx=target_b_idx, mark_viewed=True
            )
        if source_tag == "external":
            self.status_summary_label.setText("Synced label from JABS and advanced to next bout.")

    def _on_external_jabs_labels_modified(self) -> None:
        if self._ignoring_self_label_signal or self._is_closing:
            return
        self._external_labels_dirty = True
        self._video_labels_dirty = True
        self._video_report_key = None
        self._update_recalc_button_badge()
        n_synced = self._sync_bouts_from_central_labels()
        if self._mode == "videos":
            self._mark_loaded_jabs_video_seen()
            self.refresh_video_summary(force=True)
            return
        if self._last_external_sync_auto_advanced:
            self.status_summary_label.setText("Synced label from JABS — advancing to next bout...")
        elif n_synced > 0:
            self.status_summary_label.setText(
                f"Synced {n_synced} bout{'s' if n_synced != 1 else ''} from JABS timeline — "
                "click ↻ (R) to rescore."
            )
        else:
            self.status_summary_label.setText("Timeline labels updated — click ↻ (R) to rescore.")

    def _resolve_animal_id(self, video: str, identity: int) -> str:
        """Resolve canonical animal ID string (without prefix) for display and TSV export."""
        idx = int(identity)
        key = (video, idx)
        loaded_name = self._loaded_video_name()
        pose_live = self._cw_pose_est()
        disp = resolve_video_animal_id(
            self._project,
            video,
            idx,
            ext_id_cache=self._video_ext_id_cache,
            pose_live=pose_live,
            loaded_video_name=loaded_name,
        )
        self._identity_label_cache[key] = disp
        return disp

    def _animal_display_text(self, video: str, identity: int) -> str:
        """Format ``identity`` to match JABS's Animal pane (``PoseEstimation.identity_index_to_display``)."""
        return f"Animal {self._resolve_animal_id(video, identity)}"

    def _populate_behaviors(self) -> None:
        self.behavior_combo.blockSignals(True)
        self.behavior_combo.clear()
        sm = self._project.settings_manager
        behaviors = list(sm.behavior_names)
        is_mc = sm.classifier_mode == ClassifierMode.MULTICLASS
        if is_mc:
            self.behavior_combo.addItem("All Classes (Multi-Class)", "__ALL_MC__")
        for b in behaviors:
            self.behavior_combo.addItem(b, b)
        if self._central_widget is not None:
            curr = getattr(self._central_widget, "behavior", None)
            if isinstance(curr, str) and curr:
                idx = self.behavior_combo.findData(curr)
                if idx >= 0:
                    self.behavior_combo.setCurrentIndex(idx)
        self.behavior_combo.blockSignals(False)
        single_beh = self.behavior_combo.count() <= 1
        self.behavior_combo.setVisible(not single_beh)
        if single_beh and self.behavior_combo.count() == 1:
            self.behavior_title_lbl.setText(self.behavior_combo.currentText())
            self.behavior_title_lbl.setVisible(True)
            self.beh_lbl.setVisible(False)
        else:
            self.behavior_title_lbl.setVisible(False)
            self.beh_lbl.setVisible(True)
        self._refresh_target_pos_combo()

    def _refresh_target_pos_combo(self) -> None:
        sm = self._project.settings_manager
        is_mc = sm.classifier_mode == ClassifierMode.MULTICLASS
        behaviors = list(sm.behavior_names)
        self.target_pos_combo.blockSignals(True)
        self.target_pos_combo.clear()
        for b in behaviors:
            self.target_pos_combo.addItem(b, b)
        chosen = self.behavior_combo.currentData()
        if isinstance(chosen, str) and chosen != "__ALL_MC__":
            idx = self.target_pos_combo.findData(chosen)
            if idx >= 0:
                self.target_pos_combo.setCurrentIndex(idx)
        elif is_mc and self._central_widget is not None:
            curr = getattr(self._central_widget, "behavior", None)
            if curr:
                idx = self.target_pos_combo.findData(curr)
                if idx >= 0:
                    self.target_pos_combo.setCurrentIndex(idx)
        self.target_pos_combo.blockSignals(False)
        # Progressive disclosure: only show Target Class picker in Multi-Class triage modes
        show_mc = is_mc and self._mode not in ("subtypes", "videos")
        self.mc_target_lbl.setVisible(show_mc)
        self.target_pos_combo.setVisible(show_mc)

    def _on_target_pos_combo_changed(self) -> None:
        if self._report is not None and self._selected_bout_idx is not None:
            self._update_inspector_card(sync_mc_target=False)

    def _behavior_color_hex_map(self) -> dict[str, str]:
        sm = self._project.settings_manager
        behaviors = list(sm.behavior_names)
        if sm.classifier_mode == ClassifierMode.MULTICLASS:
            try:
                qmap = make_behavior_color_map(behaviors)
            except Exception:
                qmap = {}
            out = {b: _qcolor_to_hex(c) for b, c in qmap.items()}
            out[MULTICLASS_NONE_BEHAVIOR] = _qcolor_to_hex(NOT_BEHAVIOR_COLOR, darken_light=False)
            return out
        pos_hex = _qcolor_to_hex(BEHAVIOR_COLOR, darken_light=False)
        neg_hex = _qcolor_to_hex(NOT_BEHAVIOR_COLOR, darken_light=False)
        out = dict.fromkeys(behaviors, pos_hex)
        for b in behaviors:
            out[f"Not-{b}"] = neg_hex
        return out

    def _effective_subtype_scope(self) -> SubtypeScope:
        if self._mode != "subtypes":
            return "all_labeled"
        return self._subtypes_scope

    def _effective_feature_lens(self) -> FeatureLens:
        if self._mode != "subtypes":
            return "all"
        if self._subtypes_lens_ui == "rf_proximity":
            return "all"
        if self._subtypes_lens_ui in (
            "all",
            "intrinsic",
            "locomotion",
            "posture",
            "social",
            "classifier_weighted",
        ):
            return self._subtypes_lens_ui  # type: ignore[return-value]
        return "intrinsic"

    def _effective_forced_k(self) -> int | None:
        return self._subtypes_forced_k if self._mode == "subtypes" else None

    def _effective_subtype_target_behavior(self) -> str | None:
        if (
            self._mode != "subtypes"
            or self._project.settings_manager.classifier_mode != ClassifierMode.MULTICLASS
        ):
            return None
        return self._selected_single_behavior()

    def _effective_space(self) -> RepresentationSpace:
        if self._space_override != "auto":
            return self._space_override
        if self._mode == "subtypes":
            if self._subtypes_lens_ui == "rf_proximity":
                return "rf_proximity"
            if self._subtypes_lens_ui == "classifier_weighted":
                return "classifier"
            return "unsupervised"
        return "classifier"

    def _effective_color_mode(self) -> str:
        if self._color_override != "auto":
            return self._color_override
        if self._mode == "subtypes":
            return "cluster"
        return "class"

    def _sync_subtypes_bar_from_report(self) -> None:
        if self._report is None:
            self.subtypes_summary_lbl.setText("")
            self.subtypes_summary_lbl.setToolTip("")
            self.cage_skew_badge.setVisible(False)
            return
        emb = self._report.embedding
        cnt_parts = " • ".join(f"G{c}:{n}" for c, n in sorted(emb.cluster_counts.items()))
        scope_tag = "Pos-Only" if emb.subtype_scope == "pos_only" else "Pos+Neg"
        top_txt = ""
        top_detail = ""
        if emb.cluster_feature_eta2:
            f0, e0 = next(iter(emb.cluster_feature_eta2.items()))
            if e0 > 0.0:
                top_txt = f" • Top: {_plain_feature_label(f0, 16)}"
                top_detail = f"Top feature: {_short_feature_label(f0, 28)} (η²={e0 * 100:.0f}%)"
        self.subtypes_summary_lbl.setText(f"{emb.optimal_k} groups ({cnt_parts}){top_txt}")
        tip_parts = [f"Scope: {scope_tag}", f"Separation score (Silhouette): {emb.silhouette:.2f}"]
        if top_detail:
            tip_parts.append(top_detail)
        self.subtypes_summary_lbl.setToolTip(" | ".join(tip_parts))

        p_val = emb.cage_skew_p
        v_val = emb.cage_skew_cramers_v
        if p_val is not None and v_val is not None and p_val < 0.005 and v_val >= 0.35:
            dom_lines = [
                f"Group {cid}: {cage} ({frac * 100:.0f}%)"
                for cid, (cage, frac) in sorted(emb.dominant_cage_by_cluster.items())
            ]
            self.cage_skew_badge.setText("⚠ Concentrated in few cages")
            self.cage_skew_badge.setToolTip(
                f"Movement groups correlate strongly with specific cages "
                f"(chi2 p={p_val:.2e}, Cramér's V={v_val:.2f}).\n" + "\n".join(dom_lines)
            )
            self.cage_skew_badge.setVisible(True)
        else:
            self.cage_skew_badge.setVisible(False)

    def _on_subtypes_lens_combo_changed(self) -> None:
        self._subtypes_lens_ui = str(self.subtypes_lens_combo.currentData() or "intrinsic")
        self._space_override = "auto"
        for key, act in self._space_menu_actions.items():
            act.blockSignals(True)
            act.setChecked(key == "auto")
            act.blockSignals(False)
        self._on_subtypes_controls_changed()

    def _on_subtypes_controls_changed(self) -> None:
        """Apply Sub-Types scope, lens, or k changes and recompute the embedding."""
        scope_val = self.subtypes_scope_combo.currentData()
        self._subtypes_scope = "all_labeled" if scope_val == "all_labeled" else "pos_only"
        self._subtypes_lens_ui = str(self.subtypes_lens_combo.currentData() or "intrinsic")
        raw_k = self.subtypes_k_combo.currentData()
        self._subtypes_forced_k = int(raw_k) if raw_k is not None else None
        if (
            self._subtypes_scope == "pos_only"
            and self._selected_class_filters is not None
            and "neg" in self._selected_class_filters
        ):
            self._selected_class_filters = None
            self._refresh_category_filter_buttons()
        if self._report is None or self._mode != "subtypes":
            return

        self._clear_custom_selection_state()
        self._scatter_view_limits = None
        self._sync_zoom_reset_button()
        target_space = self._effective_space()
        self._report = recompute_embedding_only(
            self._report,
            space=target_space,
            subtype_scope=self._effective_subtype_scope(),
            feature_lens=self._effective_feature_lens(),
            target_behavior=self._effective_subtype_target_behavior(),
            compute_tsne=(self._proj_method == "tsne"),
            compute_mds=(target_space == "rf_proximity" or self._proj_method == "mds"),
            forced_k=self._effective_forced_k(),
        )
        self._repr_matrix_cache = None
        self._sync_subtypes_bar_from_report()
        self._populate_table(auto_fallback_if_clean=True, redraw_scatter_on_change=False)
        if self._proj_method == "spatial" and self._report.spatial is None:
            self._request_spatial_computation()
        self._draw_scatter()
        self._update_inspector_card()

    def _on_cluster_heatmap_row_clicked(self, y_val: float) -> None:
        if self._report is None or self._inspector_view != "clusters":
            return
        z_mat = self._report.embedding.cluster_z_matrix
        if z_mat is None or z_mat.shape[0] <= 0:
            return
        row_idx = round(y_val)
        if 0 <= row_idx < z_mat.shape[0]:
            self._select_cluster_cohort(row_idx + 1)

    # ------------------------------------------------------------------
    # Mode & Option Switching (Instant Warm Switch Where Possible)
    # ------------------------------------------------------------------
    def _on_recalc_btn_clicked(self) -> None:
        """Recompute either the video summary or bout embedding for the active mode."""
        if self._mode == "videos":
            self._pinned_todo_video_names.clear()
            self.refresh_video_summary(force=True)
        else:
            self.refresh_analysis()

    def _on_behavior_combo_changed(self) -> None:
        self._video_report_key = None
        self._pinned_todo_video_names.clear()
        self._selected_class_filters = None
        self._selected_state_filters = None
        self._selected_cohort_filters = None
        self._refresh_category_filter_buttons()
        self._refresh_video_tag_filter_button()
        self._refresh_target_pos_combo()
        if self._mode == "videos":
            self._analysis_needed_on_bout_mode = True
            self.refresh_video_summary(force=True)
            return
        self._analysis_needed_on_bout_mode = False
        self.refresh_analysis()

    def _on_mode_pill_clicked(self, mode_id: int) -> None:
        new_mode: ExplorerWorkflowMode = (
            "audit"
            if mode_id == 0
            else ("predict" if mode_id == 1 else ("subtypes" if mode_id == 2 else "videos"))
        )
        if new_mode == self._mode and (
            (new_mode == "videos" and self._video_report is not None)
            or (new_mode != "videos" and self._report is not None)
        ):
            return
        self._cancel_pending_auto_advance()
        self._mode = new_mode
        self._pinned_needs_review_bout_ids.clear()
        self._pinned_todo_video_names.clear()
        self._clear_custom_selection_state()
        self._selected_state_filters = None
        if (
            new_mode == "subtypes"
            and self._effective_subtype_scope() == "pos_only"
            and self._selected_class_filters is not None
            and "neg" in self._selected_class_filters
        ):
            self._selected_class_filters = None
        self._scatter_view_limits = None
        self._scatter_default_limits = None
        self._sync_zoom_reset_button()
        self._refresh_target_pos_combo()

        # Progressive disclosure across the 4 workflow modes
        is_sub = new_mode == "subtypes"
        is_vid = new_mode == "videos"
        self.subtypes_bar.setVisible(is_sub)
        self.videos_bar.setVisible(is_vid)
        self.undo_btn.setVisible(not is_vid)
        self.bout_act_container.setVisible(not is_vid)
        self.bout_plot_hdr_container.setVisible(not is_vid)
        self.closest_bouts_panel.setVisible(not is_vid)
        self._video_bottom_spacer.setVisible(is_vid)
        if is_vid:
            self.insp_canvas.setMaximumHeight(_video_ethogram_target_height(4, 2))
        else:
            self._insp_video_legend_active = False
            self.insp_canvas.set_top_pad_px(0.0)
            self.insp_canvas.setMaximumHeight(16777215)
        self.video_action_bar.setVisible(is_vid)
        self.bout_qbar_widget.setVisible(not is_vid)
        self.video_qbar_widget.setVisible(is_vid)
        self.bottom_table_stack.setCurrentIndex(1 if is_vid else 0)
        self.view_clusters_btn.setVisible(is_sub)
        self.view_prob_btn.setVisible(not is_sub)
        self.map_view_overlay.setVisible(not is_vid)
        self._position_scatter_overlays()
        if is_vid:
            self.active_chips_bar.setVisible(False)
        else:
            self._refresh_category_filter_buttons()

        if is_vid:
            self.insp_canvas._interactive_x_scrub = True
            self.insp_canvas._interactive_y_pick = False
            self.play_clip_btn.setText("▶ Play (Space)")
            self.play_clip_btn.setStyleSheet(PLAY_CLIP_QUIET_CSS)
            self.play_clip_btn.updateGeometry()
            self._update_recalc_button_badge()
            self.shortcut_hint_label.setText(
                "Keys: ↑/↓ Video • Enter Open • Space Play • V Seen • Click Timeline Scrub • M Expand • R Rescan"
            )
            self.refresh_video_summary(force=False)
            return

        # Restore per-mode default/last map projection (Cage Map in Labels/Predictions, Similarity in Groups)
        desired_proj = self._proj_method_by_mode.get(new_mode, "spatial")
        if (
            desired_proj == "spatial"
            and self._report is not None
            and self._report.spatial is not None
            and int(np.sum(self._report.spatial.valid_mask)) == 0
        ):
            desired_proj = self._last_feature_proj
        self._proj_method = desired_proj
        self._sync_projection_controls()

        self.play_clip_btn.setText("▶ Play (Space)")
        self.play_clip_btn.setStyleSheet(PLAY_CLIP_QUIET_CSS)
        self.play_clip_btn.updateGeometry()
        self._update_recalc_button_badge()
        if is_sub:
            self.shortcut_hint_label.setText(
                "Keys: ↑/↓ Bout • Space Play • V Seen • N Similar • M Expand"
            )
        else:
            self.shortcut_hint_label.setText(
                "Keys: ↑/↓ Bout • Space Play • Z Keep • C Not • V Seen • T Trim • N Similar • M Expand • ⌘Z Undo"
            )

        # Default queue filter & inspector view per bout mode
        if is_sub:
            self._set_queue_filter("all", redraw=False)
            self._set_inspector_view("clusters", redraw=False)
        else:
            self._set_queue_filter("needs_review", redraw=False)
            self._set_inspector_view("prob", redraw=False)

        # If behavior changed while in 4. Videos (or initial bout report isn't ready), run bout CV now
        if self._analysis_needed_on_bout_mode or self._report is None:
            self._analysis_needed_on_bout_mode = False
            self.refresh_analysis()
            return

        # If switching to Review Predictions and predictions aren't loaded yet, fetch them once
        if new_mode == "predict" and not self._report_includes_predictions:
            self.refresh_analysis()
            return

        # Otherwise warm-switch geometry in < 60 ms without touching disk!
        if self._report is not None:
            target_space = self._effective_space()
            target_scope = self._effective_subtype_scope()
            target_lens = self._effective_feature_lens()
            target_beh = self._effective_subtype_target_behavior()
            target_k = self._effective_forced_k()
            emb = self._report.embedding
            need_tsne = self._proj_method == "tsne" and emb.coords_tsne_2d is None
            need_mds = (
                target_space == "rf_proximity" or self._proj_method == "mds"
            ) and emb.coords_mds_2d is None
            if (
                target_space != self._report.space
                or target_scope != emb.subtype_scope
                or target_lens != emb.feature_lens
                or target_beh != emb.target_behavior
                or target_k != emb.forced_k
                or need_tsne
                or need_mds
            ):
                self._report = recompute_embedding_only(
                    self._report,
                    space=target_space,
                    subtype_scope=target_scope,
                    feature_lens=target_lens,
                    target_behavior=target_beh,
                    compute_tsne=self._proj_method == "tsne",
                    compute_mds=(target_space == "rf_proximity" or self._proj_method == "mds"),
                    forced_k=target_k,
                )
                self._repr_matrix_cache = None
            self._sync_subtypes_bar_from_report()
            self._populate_table(auto_fallback_if_clean=True, redraw_scatter_on_change=False)
            self._draw_scatter()

    def _toggle_arena_map(self, checked: bool | None = None) -> None:
        """Toggle between Cage Map (`spatial`) and Similarity (`pca`/`mds`/`tsne`) projection."""
        if self._mode == "videos":
            self._sync_projection_controls()
            return
        want_arena = (self._proj_method != "spatial") if checked is None else bool(checked)
        self._set_projection_method("spatial" if want_arena else self._last_feature_proj)

    def _on_map_view_pill_clicked(self, pill_id: int) -> None:
        """Handle clicks on the floating Cage Map | Similarity overlay toggle."""
        if self._mode == "videos":
            return
        self._set_projection_method("spatial" if pill_id == 0 else self._last_feature_proj)

    def _sync_projection_controls(self) -> None:
        """Keep the floating map view overlay and Options menu actions in sync."""
        is_arena = self._proj_method == "spatial"
        self.map_view_cage_btn.blockSignals(True)
        self.map_view_sim_btn.blockSignals(True)
        self.map_view_cage_btn.setChecked(is_arena)
        self.map_view_sim_btn.setChecked(not is_arena)
        self.map_view_cage_btn.blockSignals(False)
        self.map_view_sim_btn.blockSignals(False)
        for key, act in self._proj_menu_actions.items():
            act.blockSignals(True)
            act.setChecked(key == self._proj_method)
            act.blockSignals(False)

    def _position_scatter_overlays(self) -> None:
        """Position the floating plot overlays cleanly without overlapping each other."""
        self._map_overlays.reposition(show_view_toggle=(self._mode != "videos"))

    def _on_map_legend_overlay_toggled(self, checked: bool) -> None:
        """Toggle legend visibility from the floating Legend button and sync Options menu."""
        want = bool(checked)
        self._show_map_legend = want
        self.show_map_legend_action.blockSignals(True)
        self.show_map_legend_action.setChecked(want)
        self.show_map_legend_action.blockSignals(False)
        self._on_show_map_legend_toggled(want)

    def _toggle_diagnosis_details(self, expanded: bool) -> None:
        """Expand or collapse the secondary diagnostic paragraph inside the triage card."""
        want = bool(expanded)
        self._diagnosis_details_expanded = want
        self.diagnosis_lbl.setVisible(want)
        self.diagnosis_details_btn.blockSignals(True)
        self.diagnosis_details_btn.setChecked(want)
        self.diagnosis_details_btn.setText("Hide ▴" if want else "Details ▾")
        self.diagnosis_details_btn.blockSignals(False)

    def _refresh_active_filter_chips(self) -> None:
        """Render dismissible active cohort, filter, and search chips below the queue bar."""
        bar = self.active_chips_bar
        if self._mode == "videos":
            bar.setVisible(False)
            return

        chips: list[tuple[str, str, Callable[[], None]]] = []
        table_multi = self._selected_table_bout_indices()
        if len(table_multi) >= 2:
            chips.append(
                (
                    f"✕ {len(table_multi)} Rows Selected",
                    "Clear multi-row highlight in table",
                    self._clear_table_multi_selection,
                )
            )
        if self._lasso_selected_indices:
            eligible_set = (
                set(self._mode_eligible_indices()) if self._report is not None else set()
            )
            n_act = sum(1 for gi in self._lasso_selected_indices if gi in eligible_set)
            lbl = self._custom_selection_label or "Selection"
            chips.append(
                (
                    f"✕ {lbl} ({n_act})",
                    "Clear this focused selection [Esc]",
                    self._on_clear_box_filter,
                )
            )
        if self._report is not None:
            eligible = self._mode_eligible_indices()
            if self._selected_class_filters is not None:
                class_rows = self._available_class_rows(eligible)
                sel_names = [str(r["short"]) for r in class_rows if r["checked"]]
                cls_summary = (
                    "None"
                    if not sel_names
                    else (
                        " + ".join(sel_names)
                        if len(sel_names) <= 2
                        else f"{len(sel_names)} classes"
                    )
                )
                chips.append(
                    (
                        f"✕ Class: {cls_summary}",
                        "Clear class filter",
                        lambda: self._set_category_filters(classes=None),
                    )
                )
            if self._selected_state_filters is not None:
                state_rows = self._available_state_rows(eligible)
                sel_states = [str(r["short"]) for r in state_rows if r["checked"]]
                st_summary = (
                    "None"
                    if not sel_states
                    else (
                        " + ".join(sel_states)
                        if len(sel_states) <= 2
                        else f"{len(sel_states)} states"
                    )
                )
                chips.append(
                    (
                        f"✕ Status: {st_summary}",
                        "Clear status filter",
                        lambda: self._set_category_filters(states=None),
                    )
                )
            if self._selected_tag_filters is not None:
                tag_rows = self._available_tag_rows(eligible)
                if tag_rows:
                    sel_tags = [str(r["short"]) for r in tag_rows if r["checked"]]
                    real_keys = {
                        str(r["key"]) for r in tag_rows if str(r["key"]) != UNTAGGED_FILTER_KEY
                    }
                    if not sel_tags:
                        tag_summary = "None"
                    elif real_keys and self._selected_tag_filters == real_keys:
                        tag_summary = "Any Tag"
                    elif len(sel_tags) <= 2:
                        tag_summary = " + ".join(sel_tags)
                    else:
                        tag_summary = f"{len(sel_tags)} tags"
                    chips.append(
                        (
                            f"✕ Tags: {tag_summary}",
                            "Clear hashtag / comment filter",
                            lambda: self._set_category_filters(tags=None),
                        )
                    )
            if (
                self._lasso_selected_indices
                and self._selected_cohort_filters is not None
                and self._selected_cohort_filters != {"selected"}
            ):
                coh_rows = self._available_selection_rows(eligible)
                sel_coh = [str(r["short"]) for r in coh_rows if r["checked"]]
                coh_summary = " + ".join(sel_coh) if sel_coh else "None"
                chips.append(
                    (
                        f"✕ Cohort: {coh_summary}",
                        "Reset cohort override to Selected only",
                        lambda: self._set_category_filters(selection=None),
                    )
                )
        q_txt = self.search_input.text().strip()
        if q_txt:
            disp_q = q_txt if len(q_txt) <= 18 else f"{q_txt[:15]}…"
            chips.append(
                (
                    f"✕ Search: {disp_q}",
                    "Clear text search filter",
                    self.search_input.clear,
                )
            )

        batch_targets, batch_source_lbl = self._resolve_batch_target_bouts(
            prefer_visible_fallback=False
        )
        has_batch_chip = len(batch_targets) >= 2 or (
            len(batch_targets) >= 1 and bool(self._lasso_selected_indices)
        )
        trailing: list[QtWidgets.QWidget] = []
        if has_batch_chip:
            batch_btn = QtWidgets.QToolButton()
            batch_btn.setText(f"Batch Label ({len(batch_targets)}) ▾")
            batch_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            batch_btn.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
            batch_btn.setStyleSheet(SETTINGS_BTN_QSS)
            batch_btn.setToolTip(
                f"Batch mark or clear {len(batch_targets)} selected bouts ({batch_source_lbl}) "
                "with manual-label protection and single-step Undo"
            )
            b_menu = QtWidgets.QMenu(batch_btn)

            def _sync_chip_batch_menu(m: QtWidgets.QMenu = b_menu) -> None:
                m.clear()
                cur_targets, cur_lbl = self._resolve_batch_target_bouts(
                    prefer_visible_fallback=False
                )
                if cur_targets:
                    self._populate_batch_actions_menu(m, cur_targets, cur_lbl)

            _sync_chip_batch_menu()
            b_menu.aboutToShow.connect(_sync_chip_batch_menu)
            self._attach_menu_hover_tooltips(b_menu)
            batch_btn.setMenu(b_menu)
            trailing.append(batch_btn)

        def _reset_all_chips() -> None:
            self._clear_custom_selection_state()
            self._set_category_filters(
                classes=None, states=None, tags=None, selection=None, redraw=False
            )
            self.search_input.blockSignals(True)
            self.search_input.clear()
            self.search_input.blockSignals(False)
            self._populate_table(redraw_scatter_on_change=False)
            self._draw_scatter()
            self._refresh_active_filter_chips()

        bar.set_chips(chips, trailing_widgets=trailing, reset_callback=_reset_all_chips)

    def _request_spatial_computation(self) -> None:
        if self._report is None or self._is_closing:
            return
        if self._spatial_worker is not None and hasattr(self._spatial_worker, "cancel_event"):
            self._spatial_worker.cancel_event.set()
        self._spatial_request_id += 1
        req_id = self._spatial_request_id
        self.status_summary_label.setText("Mapping bout arena locations…")
        worker = _SpatialComputeTask(req_id, self._project, self._report.feature_matrix.records)
        self._spatial_worker = worker
        self._update_recalc_button_badge()
        worker.signals.finished.connect(self._on_spatial_finished)
        worker.signals.cancelled.connect(self._on_spatial_cancelled)
        worker.signals.error.connect(self._on_spatial_error)
        self._thread_pool.start(worker)

    def _on_spatial_cancelled(self, req_id: int) -> None:
        if self._is_closing or req_id != self._spatial_request_id:
            return
        if (
            self._spatial_worker is not None
            and getattr(self._spatial_worker, "req_id", None) == req_id
        ):
            self._spatial_worker = None
            self._update_recalc_button_badge()

    def _on_spatial_finished(self, req_id: int, spatial_res: BoutSpatialResult) -> None:
        if self._is_closing or req_id != self._spatial_request_id or self._report is None:
            return
        self._spatial_worker = None
        self._update_recalc_button_badge()
        if len(spatial_res.coords_xy) != len(self._report.feature_matrix.records):
            return
        self._report.spatial = spatial_res
        self._report.timings_ms["spatial_ms"] = float(spatial_res.elapsed_ms)
        if self._proj_method == "spatial" and self._mode != "videos":
            n_mapped = int(np.sum(spatial_res.valid_mask))
            if n_mapped == 0:
                self._set_projection_method(self._last_feature_proj)
                self.status_summary_label.setText(
                    "Arena coordinates unavailable - showing Similarity map"
                )
                return
            self._scatter_view_limits = None
            self._scatter_default_limits = None
            self._redraw_scatter_and_inspector()
            self.status_summary_label.setText(
                f"Cage Map ready ({n_mapped}/{len(spatial_res.coords_xy)} bouts mapped in "
                f"{_format_elapsed_duration(spatial_res.elapsed_ms)})"
            )

    def _on_spatial_error(self, req_id: int, message: str) -> None:
        if self._is_closing or req_id != self._spatial_request_id:
            return
        self._spatial_worker = None
        self._update_recalc_button_badge()
        self.status_summary_label.setText(f"Arena spatial mapping failed: {message}")
        if self._proj_method == "spatial":
            self._draw_scatter()

    def _set_projection_method(self, method: ProjectionMethod) -> None:
        if method in ("pca", "mds", "tsne"):
            self._last_feature_proj = method
        self._proj_method = method
        if self._mode in self._proj_method_by_mode:
            self._proj_method_by_mode[self._mode] = method
        self._sync_projection_controls()
        self._scatter_view_limits = None
        self._scatter_default_limits = None
        self._sync_zoom_reset_button()
        if method == "spatial":
            if self._report is not None and self._report.spatial is None:
                self._request_spatial_computation()
            self._redraw_scatter_and_inspector()
            return
        if self._report is not None and (
            (method == "tsne" and self._report.embedding.coords_tsne_2d is None)
            or (method == "mds" and self._report.embedding.coords_mds_2d is None)
        ):
            target_space = self._effective_space()
            self._report = recompute_embedding_only(
                self._report,
                space=target_space,
                subtype_scope=self._effective_subtype_scope(),
                feature_lens=self._effective_feature_lens(),
                target_behavior=self._effective_subtype_target_behavior(),
                compute_tsne=(method == "tsne"),
                compute_mds=(target_space == "rf_proximity" or method == "mds"),
                forced_k=self._effective_forced_k(),
            )
            self._sync_subtypes_bar_from_report()
        if self._report is not None:
            emb = self._report.embedding
            if method == "tsne" and emb.coords_tsne_2d is None:
                self.status_summary_label.setText(
                    "t-SNE needs at least 6 bouts — showing PCA Similarity map instead."
                )
            elif method == "mds" and emb.coords_mds_2d is None:
                self.status_summary_label.setText(
                    "MDS (RF Proximity) unavailable here — showing PCA Similarity map instead."
                )
        self._redraw_scatter_and_inspector()

    def _set_space_override(
        self, override: Literal["auto", "classifier", "unsupervised", "rf_proximity"]
    ) -> None:
        self._space_override = override
        for key, act in self._space_menu_actions.items():
            act.blockSignals(True)
            act.setChecked(key == override)
            act.blockSignals(False)
        self._scatter_view_limits = None
        self._sync_zoom_reset_button()
        if self._report is not None:
            target_space = self._effective_space()
            if target_space != self._report.space:
                self._report = recompute_embedding_only(
                    self._report,
                    space=target_space,
                    subtype_scope=self._effective_subtype_scope(),
                    feature_lens=self._effective_feature_lens(),
                    target_behavior=self._effective_subtype_target_behavior(),
                    compute_tsne=self._proj_method == "tsne",
                    compute_mds=(target_space == "rf_proximity" or self._proj_method == "mds"),
                    forced_k=self._effective_forced_k(),
                )
                self._repr_matrix_cache = None
                self._sync_subtypes_bar_from_report()
                if self._mode == "subtypes":
                    self._populate_table(redraw_scatter_on_change=False)
            self._redraw_scatter_and_inspector()

    def _set_color_override(
        self,
        override: Literal["auto", "class", "confusion", "cluster", "identity", "video"],
    ) -> None:
        self._color_override = override
        self._redraw_scatter_and_inspector()

    def _set_max_pred_bouts(self, n_cap: int) -> None:
        self._max_pred_bouts = int(n_cap)
        self._report_includes_predictions = False
        if self._mode == "predict":
            self.refresh_analysis()

    def _set_queue_filter(self, qf: QueueFilterMode, *, redraw: bool = True) -> None:
        self._cancel_pending_auto_advance()
        if qf == "label_edges":
            qf = "all"
        self._queue_filter = qf
        self.qf_needs_btn.setChecked(qf == "needs_review")
        self.qf_all_btn.setChecked(qf == "all")
        self.qf_done_btn.setChecked(qf == "reviewed")
        if redraw:
            self._populate_table()

    def _on_queue_filter_pill_clicked(self, pill_id: int) -> None:
        qf: QueueFilterMode = (
            "needs_review" if pill_id == 0 else ("all" if pill_id == 1 else "reviewed")
        )
        self._pinned_needs_review_bout_ids.clear()
        had_custom = bool(self._lasso_selected_indices)
        if had_custom:
            self._clear_custom_selection_state()
            self._set_queue_filter(qf, redraw=False)
            self._populate_table(redraw_scatter_on_change=False)
            self._draw_scatter()
        else:
            self._set_queue_filter(qf, redraw=True)

    @staticmethod
    def _is_bout_unlabeled(rec: BoutRecord, unlabeled_ids: set[int]) -> bool:
        """Return True if a bout was cleared to No Label in the active session."""
        return rec.bout_id in unlabeled_ids

    def _is_all_multiclass_view(self) -> bool:
        """Return whether the active report or behavior selector displays all multiclass labels."""
        if self._report is None:
            return False
        return bool(
            getattr(self._report, "include_all_multiclass", False)
            or self.behavior_combo.currentData() == "__ALL_MC__"
        )

    def _bout_class_key(self, b_idx: int) -> str:
        """Return canonical class-filter key for bout `b_idx` (`pos`, `neg`, `unlabeled`, or `class:<Name>`)."""
        assert self._report is not None
        rec = self._report.feature_matrix.records[b_idx]
        if self._is_bout_unlabeled(rec, self._unlabeled_bout_ids):
            return "unlabeled"
        if (
            self._is_all_multiclass_view()
            and rec.is_positive
            and rec.class_name != MULTICLASS_NONE_BEHAVIOR
        ):
            return f"class:{rec.class_name}"
        return "pos" if rec.is_positive else "neg"

    def _bout_state_key(self, b_idx: int) -> str:
        """Return disjoint status-filter key (`predicted`, `label_edge`, `flagged`, `reviewed`, `unreviewed`)."""
        assert self._report is not None
        rec = self._report.feature_matrix.records[b_idx]
        is_rev = rec.bout_id in self._reviewed_bout_ids or (
            self._mode == "predict" and rec.source == "labeled"
        )
        if is_rev:
            return "reviewed"
        if self._mode == "predict":
            if self._bout_is_label_halo(b_idx):
                return "label_edge"
            if self._bout_is_flagged(b_idx):
                return "flagged"
            return "predicted"
        if self._bout_is_flagged(b_idx):
            return "flagged"
        return "unreviewed"

    def _available_class_rows(self, eligible: list[int]) -> list[dict[str, Any]]:
        """Build ordered Behavior Class rows with live counts for `eligible` bouts."""
        if self._report is None:
            return []
        beh_cmap = self._behavior_color_hex_map()
        counts: dict[str, int] = {}
        for gi in eligible:
            ck = self._bout_class_key(gi)
            counts[ck] = counts.get(ck, 0) + 1

        include_all_mc = self._is_all_multiclass_view()
        selected_classes = self._selected_class_filters
        hide_neg_row = (
            self._mode == "subtypes"
            and self._effective_subtype_scope() == "pos_only"
            and counts.get("neg", 0) == 0
        )
        rows: list[dict[str, Any]] = []
        if include_all_mc:
            cls_keys = sorted(k for k in counts if k.startswith("class:"))
            for k in cls_keys:
                cname = k.split(":", 1)[1]
                n = counts.get(k, 0)
                rows.append(
                    {
                        "key": k,
                        "label": f"● {cname} ({n})",
                        "short": cname,
                        "count": n,
                        "color": beh_cmap.get(cname, "#1E40AF"),
                        "checked": selected_classes is None or k in selected_classes,
                    }
                )
            if not hide_neg_row:
                n_neg = counts.get("neg", 0)
                rows.append(
                    {
                        "key": "neg",
                        "label": f"- None ({n_neg})",
                        "short": "None",
                        "count": n_neg,
                        "color": "#377EB8",
                        "checked": selected_classes is None or "neg" in selected_classes,
                    }
                )
        else:
            beh = self._selected_single_behavior() or self._report.behavior
            neg_lbl = "None" if self._report.is_multiclass else f"Not-{beh}"
            n_pos = counts.get("pos", 0)
            n_neg = counts.get("neg", 0)
            rows.append(
                {
                    "key": "pos",
                    "label": f"+ {beh} ({n_pos})",
                    "short": f"+ {beh}",
                    "count": n_pos,
                    "color": beh_cmap.get(beh, "#1E40AF"),
                    "checked": selected_classes is None or "pos" in selected_classes,
                }
            )
            if not hide_neg_row:
                rows.append(
                    {
                        "key": "neg",
                        "label": f"- {neg_lbl} ({n_neg})",
                        "short": f"- {neg_lbl}",
                        "count": n_neg,
                        "color": "#475569",
                        "checked": selected_classes is None or "neg" in selected_classes,
                    }
                )

        n_unlbl = counts.get("unlabeled", 0)
        if n_unlbl > 0:
            rows.append(
                {
                    "key": "unlabeled",
                    "label": f"○ No Label ({n_unlbl})",
                    "short": "No Label",
                    "count": n_unlbl,
                    "color": "#64748B",
                    "checked": selected_classes is None or "unlabeled" in selected_classes,
                }
            )
        return rows

    def _sanitize_class_filters(self, eligible: list[int]) -> None:
        """Drop stale or invalid keys from `_selected_class_filters`, resetting to `all` if none stay valid."""
        if (
            self._report is None
            or self._selected_class_filters is None
            or not self._selected_class_filters
        ):
            return
        valid_keys = {str(r["key"]) for r in self._available_class_rows(eligible)}
        kept = self._selected_class_filters & valid_keys
        if not kept or (valid_keys and kept >= valid_keys):
            self._selected_class_filters = None
        else:
            self._selected_class_filters = kept

    def _available_state_rows(self, eligible: list[int]) -> list[dict[str, Any]]:
        """Build disjoint Status/Category rows matching legend categories with live counts."""
        if self._report is None:
            return []
        counts: dict[str, int] = {}
        for gi in eligible:
            sk = self._bout_state_key(gi)
            counts[sk] = counts.get(sk, 0) + 1

        selected_states = self._selected_state_filters
        if self._mode == "predict":
            defs = [
                ("predicted", "◆ Predicted", "Predicted", "#D97706"),
                ("label_edge", "▲ Label Edge", "Label Edge", "#6D28D9"),
                ("flagged", "◉ Flagged (Priority)", "Flagged", "#B91C1C"),
                ("reviewed", "✓ Reviewed", "Reviewed", "#15803D"),
            ]
        elif self._mode == "audit":
            defs = [
                ("unreviewed", "○ Unreviewed", "Unreviewed", "#334155"),
                ("flagged", "◉ Flagged (Priority)", "Flagged", "#B91C1C"),
                ("reviewed", "✓ Reviewed", "Reviewed", "#15803D"),
            ]
        else:
            defs = [
                ("unreviewed", "○ Unreviewed", "Unreviewed", "#334155"),
                ("reviewed", "✓ Reviewed", "Reviewed", "#15803D"),
            ]
        rows: list[dict[str, Any]] = []
        for key, lbl, short, col in defs:
            n = counts.get(key, 0)
            rows.append(
                {
                    "key": key,
                    "label": f"{lbl} ({n})",
                    "short": short,
                    "count": n,
                    "color": col,
                    "checked": selected_states is None or key in selected_states,
                }
            )
        return rows

    def _available_selection_rows(self, eligible: list[int]) -> list[dict[str, Any]]:
        """Build Selected vs Unselected rows when a Box/Lasso/Quick-Select cohort is active."""
        if not self._lasso_selected_indices:
            return []
        cohort_set = set(self._lasso_selected_indices)
        n_sel = sum(1 for gi in eligible if gi in cohort_set)
        n_unsel = len(eligible) - n_sel
        active = (
            self._selected_cohort_filters
            if self._selected_cohort_filters is not None
            else {"selected"}
        )
        return [
            {
                "key": "selected",
                "label": f"◎ Selected ({n_sel})",
                "short": "Selected",
                "count": n_sel,
                "color": "#1D4ED8",
                "checked": "selected" in active,
            },
            {
                "key": "unselected",
                "label": f"○ Unselected ({n_unsel})",
                "short": "Unselected",
                "count": n_unsel,
                "color": "#475569",
                "checked": "unselected" in active,
            },
        ]

    def _video_comment_annotations_for(
        self, video_name: str | None
    ) -> list[VideoCommentAnnotation]:
        """Return timeline comment & `#hashtag` annotations attached to `video_name`."""
        if not video_name:
            return []
        v_base = Path(str(video_name)).name
        if self._report is not None:
            v_map = getattr(self._report, "video_comment_annotations", None) or {}
            anns = v_map.get(video_name) or v_map.get(v_base)
            if anns:
                return list(anns)
        v_rec = self._get_video_record(video_name) or self._get_video_record(v_base)
        if v_rec is not None and v_rec.comment_annotations:
            return list(v_rec.comment_annotations)
        return []

    def _bout_matching_comment_annotations(self, rec: BoutRecord) -> list[VideoCommentAnnotation]:
        """Return timeline comment and `#hashtag` annotations overlapping `rec`."""
        return [
            ann
            for ann in self._video_comment_annotations_for(rec.video)
            if ann.matches_bout(
                identity=rec.identity,
                start_frame=rec.start_frame,
                end_frame=rec.end_frame,
            )
        ]

    def _build_tag_rows_from_tally(
        self,
        counts: dict[str, int],
        colors: dict[str, str],
        untagged_cnt: int,
        selected_tags: set[str] | None,
    ) -> list[dict[str, Any]]:
        """Format counted comment tags and untagged count into filter-menu row dicts."""
        if not counts:
            return []
        rows: list[dict[str, Any]] = [
            {
                "key": tag,
                "label": f"#{tag} ({cnt})",
                "short": f"#{tag}",
                "count": cnt,
                "color": colors.get(tag, DEFAULT_TAG_COLOR),
                "checked": selected_tags is None or tag in selected_tags,
            }
            for tag, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        rows.append(
            {
                "key": UNTAGGED_FILTER_KEY,
                "label": f"(No Tag / Comment) ({untagged_cnt})",
                "short": "Untagged",
                "count": untagged_cnt,
                "color": INK_SECONDARY,
                "checked": selected_tags is None or UNTAGGED_FILTER_KEY in selected_tags,
            }
        )
        return rows

    def _available_tag_rows(self, eligible: list[int]) -> list[dict[str, Any]]:
        """Build Hashtags & Comments rows across ``eligible`` bouts, seeding active tags."""
        if self._report is None:
            return []
        records = self._report.feature_matrix.records
        items: list[tuple[list[str], dict[str, str]]] = []
        for gi in eligible:
            anns = self._bout_matching_comment_annotations(records[gi])
            tags = [ht for ann in anns for ht in ann.hashtags]
            cmap = {ht: ann.color for ann in anns for ht in ann.hashtags}
            items.append((tags, cmap))
        seed_tags: list[tuple[str, str]] = []
        if self._selected_tag_filters:
            known_colors = {
                ht: ann.color
                for anns in (
                    getattr(self._report, "video_comment_annotations", None) or {}
                ).values()
                for ann in anns
                for ht in ann.hashtags
            }
            seed_tags = [
                (tag, known_colors.get(tag, DEFAULT_TAG_COLOR))
                for tag in sorted(self._selected_tag_filters)
                if tag != UNTAGGED_FILTER_KEY
            ]
        counts, colors, untagged_cnt = tally_comment_tags(
            items, seed_tags=seed_tags, default_color=DEFAULT_TAG_COLOR
        )
        return self._build_tag_rows_from_tally(
            counts, colors, untagged_cnt, self._selected_tag_filters
        )

    def _sanitize_tag_filters(self, eligible: list[int]) -> list[dict[str, Any]]:
        """Build tag rows and prune obsolete keys when active bout scope changes."""
        tag_rows = self._available_tag_rows(eligible)
        if not tag_rows:
            self._selected_tag_filters = None
            return []
        if self._selected_tag_filters is not None:
            valid_keys = {str(r["key"]) for r in tag_rows}
            self._selected_tag_filters = normalize_tag_selection(
                self._selected_tag_filters, valid_keys
            )
            tag_rows = self._available_tag_rows(eligible)
        return tag_rows

    def _has_active_category_filter(self) -> bool:
        """Return whether any Class, Status, Hashtag, or Cohort Selection override filter is active."""
        has_cohort_override = bool(
            self._lasso_selected_indices
            and self._selected_cohort_filters is not None
            and self._selected_cohort_filters != {"selected"}
        )
        return bool(
            self._selected_class_filters is not None
            or self._selected_state_filters is not None
            or self._selected_tag_filters is not None
            or has_cohort_override
        )

    def _build_category_filter_spec(self) -> dict[str, Any]:
        """Build complete section spec, live counts, and button summary for `_CategoryFilterButton`."""
        if self._report is None:
            return {
                "sections": [],
                "n_shown": 0,
                "n_eligible": 0,
                "is_filtered": False,
                "button_text": "Filter: All (0) ▾",
                "tooltip": "",
            }
        eligible = self._mode_eligible_indices()
        self._sanitize_class_filters(eligible)
        class_rows = self._available_class_rows(eligible)
        state_rows = self._available_state_rows(eligible)
        tag_rows = self._sanitize_tag_filters(eligible)
        sel_rows = self._available_selection_rows(eligible)

        sections: list[dict[str, Any]] = [
            {
                "group": "class",
                "title": "BEHAVIOR CLASS",
                "all_label": "All",
                "is_default": self._selected_class_filters is None,
                "rows": class_rows,
            },
            {
                "group": "state",
                "title": "STATUS / CATEGORY",
                "all_label": "All",
                "is_default": self._selected_state_filters is None,
                "rows": state_rows,
            },
        ]
        if tag_rows:
            real_tag_keys = {
                str(r["key"]) for r in tag_rows if str(r["key"]) != UNTAGGED_FILTER_KEY
            }
            has_untagged = any(
                str(r["key"]) == UNTAGGED_FILTER_KEY and int(r["count"]) > 0 for r in tag_rows
            )
            sections.append(
                {
                    "group": "tag",
                    "title": "HASHTAGS & COMMENTS",
                    "all_label": "All",
                    "extra_label": "Any Tag",
                    "extra_enabled": bool(real_tag_keys)
                    and has_untagged
                    and (self._selected_tag_filters != real_tag_keys),
                    "is_default": self._selected_tag_filters is None,
                    "rows": tag_rows,
                }
            )
        if sel_rows:
            is_sel_both = self._selected_cohort_filters == {"selected", "unselected"}
            sections.append(
                {
                    "group": "selection",
                    "title": "SELECTION COHORT",
                    "all_label": "Both",
                    "is_default": is_sel_both,
                    "rows": sel_rows,
                }
            )

        n_shown = len(self._filtered_bout_indices())
        is_filtered = self._has_active_category_filter()

        parts: list[str] = []
        tip_lines: list[str] = []
        if self._selected_class_filters is not None:
            sel_names = [str(r["short"]) for r in class_rows if r["checked"]]
            if not sel_names:
                parts.append("No Class")
                tip_lines.append("Classes: None checked")
            else:
                parts.append(
                    " + ".join(sel_names) if len(sel_names) <= 2 else f"{len(sel_names)} Classes"
                )
                tip_lines.append("Classes: " + ", ".join(sel_names))
        if self._selected_state_filters is not None:
            sel_states = [str(r["short"]) for r in state_rows if r["checked"]]
            if not sel_states:
                parts.append("No Status")
                tip_lines.append("Status: None checked")
            else:
                parts.append(
                    " + ".join(sel_states) if len(sel_states) <= 2 else f"{len(sel_states)} States"
                )
                tip_lines.append("Status: " + ", ".join(sel_states))
        if self._selected_tag_filters is not None and tag_rows:
            sel_tags = [str(r["short"]) for r in tag_rows if r["checked"]]
            if not sel_tags:
                parts.append("No Tags")
                tip_lines.append("Tags: None checked")
            else:
                parts.append(
                    " + ".join(sel_tags) if len(sel_tags) <= 2 else f"{len(sel_tags)} Tags"
                )
                tip_lines.append("Tags: " + ", ".join(sel_tags))
        if (
            sel_rows
            and self._selected_cohort_filters is not None
            and self._selected_cohort_filters != {"selected"}
        ):
            sel_coh = [str(r["short"]) for r in sel_rows if r["checked"]]
            if not sel_coh:
                parts.append("No Cohort")
                tip_lines.append("Cohort: None checked")
            else:
                parts.append(" + ".join(sel_coh))
                tip_lines.append("Cohort: " + ", ".join(sel_coh))

        if parts:
            btn_text = f"Filter ({len(parts)}) ▾"
            tip = "\n".join(tip_lines) + f"\nShowing {n_shown} / {len(eligible)} bouts"
        else:
            btn_text = "Filter ▾"
            tip = f"Filter by behavior class or flag\nShowing {n_shown} / {len(eligible)} bouts"

        return {
            "sections": sections,
            "n_shown": n_shown,
            "n_eligible": len(eligible),
            "is_filtered": is_filtered,
            "button_text": btn_text,
            "tooltip": tip,
        }

    def _refresh_category_filter_buttons(self) -> None:
        """Synchronize the Table Filter button label, open menu state, and active filter chips."""
        spec = self._build_category_filter_spec()
        text = str(spec["button_text"])
        tip = str(spec["tooltip"])
        is_filtered = bool(spec["is_filtered"])
        for btn in (self.table_filter_btn,):
            btn.apply_button_appearance(text, tip, is_filtered=is_filtered)
            btn.sync_open_panel_in_place(spec)
        self._refresh_active_filter_chips()

    def _ensure_subtypes_scope_allows_negative(self, selected_classes: set[str] | None) -> bool:
        """Expand Sub-Types `pos_only` scope to `all_labeled` if negative bouts are requested."""
        if (
            self._mode == "subtypes"
            and selected_classes is not None
            and "neg" in selected_classes
            and self._effective_subtype_scope() == "pos_only"
        ):
            self._subtypes_scope = "all_labeled"
            idx_all = self.subtypes_scope_combo.findData("all_labeled")
            if idx_all >= 0:
                self.subtypes_scope_combo.blockSignals(True)
                self.subtypes_scope_combo.setCurrentIndex(idx_all)
                self.subtypes_scope_combo.blockSignals(False)
            if self._report is not None:
                target_space = self._effective_space()
                self._report = recompute_embedding_only(
                    self._report,
                    space=target_space,
                    subtype_scope="all_labeled",
                    feature_lens=self._effective_feature_lens(),
                    target_behavior=self._effective_subtype_target_behavior(),
                    compute_tsne=(self._proj_method == "tsne"),
                    compute_mds=(target_space == "rf_proximity" or self._proj_method == "mds"),
                    forced_k=self._effective_forced_k(),
                )
                self._repr_matrix_cache = None
                self._sync_subtypes_bar_from_report()
                return True
        return False

    def _set_category_filters(
        self,
        *,
        classes: set[str] | None = _FILTER_UNSET,
        states: set[str] | None = _FILTER_UNSET,
        tags: set[str] | None = _FILTER_UNSET,
        selection: set[str] | None = _FILTER_UNSET,
        redraw: bool = True,
        allow_subtypes_scope_expand: bool = False,
    ) -> None:
        """Apply combinable class, status, hashtag, and cohort selection filters across Map and Table."""
        eligible = self._mode_eligible_indices() if self._report is not None else []
        scope_changed = False

        if classes is not _FILTER_UNSET:
            if classes is None:
                self._selected_class_filters = None
            else:
                norm_cls = set(classes)
                if allow_subtypes_scope_expand:
                    scope_changed = self._ensure_subtypes_scope_allows_negative(norm_cls)
                    if scope_changed and self._report is not None:
                        eligible = self._mode_eligible_indices()
                if self._report is not None:
                    all_cls_keys = {str(r["key"]) for r in self._available_class_rows(eligible)}
                    if not norm_cls:
                        self._selected_class_filters = set()
                    else:
                        kept_cls = norm_cls & all_cls_keys
                        if not kept_cls or (all_cls_keys and kept_cls >= all_cls_keys):
                            self._selected_class_filters = None
                        else:
                            self._selected_class_filters = kept_cls
                else:
                    self._selected_class_filters = norm_cls

        if states is not _FILTER_UNSET:
            if states is None:
                self._selected_state_filters = None
            else:
                norm_st = set(states)
                if self._report is not None:
                    all_st_keys = {str(r["key"]) for r in self._available_state_rows(eligible)}
                    if all_st_keys and norm_st >= all_st_keys:
                        self._selected_state_filters = None
                    else:
                        self._selected_state_filters = norm_st
                else:
                    self._selected_state_filters = norm_st

        if selection is not _FILTER_UNSET:
            if selection is None:
                self._selected_cohort_filters = None
            else:
                norm_sel = set(selection)
                self._selected_cohort_filters = None if norm_sel == {"selected"} else norm_sel

        if tags is not _FILTER_UNSET:
            if tags is None:
                self._selected_tag_filters = None
            elif self._report is not None:
                all_tag_keys = {str(r["key"]) for r in self._available_tag_rows(eligible)} | {
                    str(t) for t in tags if t
                }
                if tags:
                    all_tag_keys.add(UNTAGGED_FILTER_KEY)
                self._selected_tag_filters = normalize_tag_selection(tags, all_tag_keys)
            else:
                self._selected_tag_filters = set(tags)

        self._refresh_category_filter_buttons()
        if redraw:
            self._populate_table(redraw_scatter_on_change=False)
            self._draw_scatter()
            if scope_changed:
                self._update_inspector_card()

    def _normalize_class_key(self, raw_key: str) -> str:
        """Map raw `class:<Name>` strings to `pos` or `neg` in single-behavior view."""
        key = str(raw_key or "all")
        if self._report is not None and key.startswith("class:"):
            cls_name = key.split(":", 1)[1]
            if cls_name == MULTICLASS_NONE_BEHAVIOR:
                return "neg"
            if not self._is_all_multiclass_view():
                beh = self._selected_single_behavior() or self._report.behavior
                if cls_name == beh:
                    return "pos"
                if cls_name == f"Not-{beh}":
                    return "neg"
        return key

    def _set_class_filter(self, filt_key: str, *, redraw: bool = True) -> None:
        """Set active class filter (`all`, `pos`, `neg`, `unlabeled`, or `class:<Name>`)."""
        key = self._normalize_class_key(filt_key)
        self._set_category_filters(
            classes=None if key == "all" else {key},
            redraw=redraw,
            allow_subtypes_scope_expand=(key == "neg"),
        )

    def _on_filter_item_toggled(self, group: str, key: str, checked: bool) -> None:
        """Toggle an individual Behavior Class, Status, or Selection Cohort checkbox."""
        eligible = self._mode_eligible_indices() if self._report is not None else []
        if group == "class":
            all_keys = {str(r["key"]) for r in self._available_class_rows(eligible)}
            cur = (
                set(all_keys)
                if self._selected_class_filters is None
                else set(self._selected_class_filters)
            )
            if checked:
                cur.add(key)
            else:
                cur.discard(key)
            self._set_category_filters(
                classes=cur,
                redraw=True,
                allow_subtypes_scope_expand=(key == "neg" and checked),
            )
        elif group == "state":
            all_keys = {str(r["key"]) for r in self._available_state_rows(eligible)}
            cur = (
                set(all_keys)
                if self._selected_state_filters is None
                else set(self._selected_state_filters)
            )
            if checked:
                cur.add(key)
            else:
                cur.discard(key)
            self._set_category_filters(states=cur, redraw=True)
        elif group == "tag":
            all_keys = {str(r["key"]) for r in self._available_tag_rows(eligible)}
            cur = (
                set(all_keys)
                if self._selected_tag_filters is None
                else set(self._selected_tag_filters)
            )
            if checked:
                cur.add(key)
            else:
                cur.discard(key)
            self._set_category_filters(tags=cur, redraw=True)
        elif group == "selection":
            cur = (
                {"selected"}
                if self._selected_cohort_filters is None
                else set(self._selected_cohort_filters)
            )
            if checked:
                cur.add(key)
            else:
                cur.discard(key)
            self._set_category_filters(selection=cur, redraw=True)

    def _on_filter_item_soloed(self, group: str, key: str) -> None:
        """Isolate a single item (`Only`) inside the specified filter section."""
        if group == "class":
            self._set_category_filters(
                classes={key},
                redraw=True,
                allow_subtypes_scope_expand=(key == "neg"),
            )
        elif group == "state":
            self._set_category_filters(states={key}, redraw=True)
        elif group == "tag":
            self._set_category_filters(tags={key}, redraw=True)
        elif group == "selection":
            self._set_category_filters(selection={key}, redraw=True)

    def _on_filter_section_all(self, group: str) -> None:
        """Enable all items (`All` or `Both`) within the given filter section."""
        if group == "class":
            self._set_category_filters(classes=None, redraw=True)
        elif group == "state":
            self._set_category_filters(states=None, redraw=True)
        elif group == "tag":
            self._set_category_filters(tags=None, redraw=True)
        elif group == "selection":
            self._set_category_filters(selection={"selected", "unselected"}, redraw=True)

    def _on_filter_section_extra(self, group: str) -> None:
        """Select all tagged bouts (`Any Tag`) within the Hashtags & Comments section."""
        if group == "tag" and self._report is not None:
            eligible = self._mode_eligible_indices()
            real_keys = {
                str(r["key"])
                for r in self._available_tag_rows(eligible)
                if str(r["key"]) != UNTAGGED_FILTER_KEY
            }
            if real_keys:
                self._set_category_filters(tags=real_keys, redraw=True)

    def _on_filter_reset_all(self) -> None:
        """Reset all Behavior Class, Status, Hashtag, and Selection Cohort filters from the popup."""
        self._reset_category_filters(redraw=True)

    def _reset_category_filters(self, *, redraw: bool = True) -> None:
        """Reset all Behavior Class, Status/Category, Hashtag, and Selection cohort filters."""
        self._set_category_filters(
            classes=None, states=None, tags=None, selection=None, redraw=redraw
        )

    def _set_inspector_view(self, view: InspectorViewMode, *, redraw: bool = True) -> None:
        self._inspector_view = view
        self.view_prob_btn.setChecked(view == "prob")
        self.view_feat_btn.setChecked(view == "feat")
        self.view_pose_btn.setChecked(view == "pose")
        self.view_clusters_btn.setChecked(view == "clusters")
        self.insp_canvas._interactive_x_scrub = view == "prob"
        self.insp_canvas._interactive_y_pick = view == "clusters"
        if redraw:
            self._update_inspector_card()

    def _on_inspector_view_pill_clicked(self, pill_id: int) -> None:
        view: InspectorViewMode = (
            "prob"
            if pill_id == 0
            else ("feat" if pill_id == 1 else ("pose" if pill_id == 2 else "clusters"))
        )
        self._set_inspector_view(view, redraw=True)

    # ------------------------------------------------------------------
    # Full Background Cross-Validation Analysis (`refresh_analysis`)
    # ------------------------------------------------------------------
    def refresh_analysis(self) -> None:
        """Run `run_bale` off the GUI thread and refresh all views."""
        self._init_refresh_timer.stop()
        if self._is_closing:
            return
        if self._spatial_worker is not None and hasattr(self._spatial_worker, "cancel_event"):
            self._spatial_worker.cancel_event.set()
        self._spatial_worker = None
        self._spatial_request_id += 1
        self._video_report_key = None
        if self._mode == "videos":
            self._analysis_needed_on_bout_mode = True
            self.refresh_video_summary(force=True)
            return
        self._analysis_needed_on_bout_mode = False
        if self._active_worker is not None:
            self._queued_refresh = True
            self.status_summary_label.setText(
                "Queued refresh — updating as soon as current scan finishes…"
            )
            return
        sm = self._project.settings_manager
        behaviors = list(sm.behavior_names)
        if not behaviors:
            self._update_recalc_button_badge()
            self.status_summary_label.setText("No behaviors configured in this JABS project.")
            return

        beh_data = self.behavior_combo.currentData()
        include_all_mc = beh_data == "__ALL_MC__"
        active_beh = behaviors[0] if include_all_mc else str(beh_data or behaviors[0])
        beh_label = "All Classes" if include_all_mc else active_beh

        if self._report is not None:
            if self._selected_bout_idx is not None and 0 <= self._selected_bout_idx < len(
                self._report.feature_matrix.records
            ):
                sel_rec = self._report.feature_matrix.records[self._selected_bout_idx]
                self._reselect_bout_key_on_finish = (
                    sel_rec.video,
                    int(sel_rec.identity),
                    int(sel_rec.start_frame),
                    int(sel_rec.end_frame),
                )
            else:
                self._reselect_bout_key_on_finish = None

        include_preds = self._mode == "predict" or self._report_includes_predictions
        space = self._effective_space()

        self.status_summary_label.setText(f"Analyzing {beh_label}…")

        worker = _ExplorerComputeTask(
            self._project,
            active_beh,
            include_positive=True,
            include_negative=True,
            include_all_multiclass=include_all_mc,
            include_predictions=include_preds,
            max_predicted_bouts=self._max_pred_bouts,
            space=space,
            subtype_scope=self._effective_subtype_scope(),
            feature_lens=self._effective_feature_lens(),
            target_behavior=self._effective_subtype_target_behavior(),
            forced_k=self._effective_forced_k(),
            compute_tsne=(self._proj_method == "tsne"),
            compute_mds=(space == "rf_proximity" or self._proj_method == "mds"),
            compute_spatial=(self._proj_method == "spatial"),
        )
        self._active_worker = worker
        self._update_recalc_button_badge()
        worker.signals.finished.connect(self._on_analysis_finished)
        worker.signals.error.connect(self._on_analysis_error)
        self._thread_pool.start(worker)

    def _on_analysis_finished(self, report: BaleReport, included_preds: bool) -> None:
        if self._is_closing:
            return
        self._cancel_pending_auto_advance()
        self._init_refresh_timer.stop()
        self._active_worker = None
        if self._queued_refresh:
            self._queued_refresh = False
            self.refresh_analysis()
            return

        target_space = self._effective_space()
        target_scope = self._effective_subtype_scope()
        target_lens = self._effective_feature_lens()
        target_beh = self._effective_subtype_target_behavior()
        target_k = self._effective_forced_k()
        need_tsne = self._proj_method == "tsne" and report.embedding.coords_tsne_2d is None
        need_mds = (
            target_space == "rf_proximity" or self._proj_method == "mds"
        ) and report.embedding.coords_mds_2d is None
        if (
            report.space != target_space
            or report.embedding.subtype_scope != target_scope
            or report.embedding.feature_lens != target_lens
            or report.embedding.target_behavior != target_beh
            or report.embedding.forced_k != target_k
            or need_tsne
            or need_mds
        ):
            report = recompute_embedding_only(
                report,
                space=target_space,
                subtype_scope=target_scope,
                feature_lens=target_lens,
                target_behavior=target_beh,
                compute_tsne=self._proj_method == "tsne",
                compute_mds=(target_space == "rf_proximity" or self._proj_method == "mds"),
                forced_k=target_k,
            )

        self._report = report
        self._consume_central_edit()
        self._sync_subtypes_bar_from_report()
        self._report_includes_predictions = included_preds
        self._examined_store.load()
        self._reviewed_bout_ids.clear()
        self._examined_only_bout_ids.clear()
        self._pinned_needs_review_bout_ids.clear()
        self._deleted_bout_ids.clear()
        self._unlabeled_bout_ids.clear()
        self._saved_notes_by_bout.clear()
        for r in report.feature_matrix.records:
            self._ensure_origin_snapshot(r)
            persisted = self._examined_store.find_match(r)
            if persisted is not None:
                self._reviewed_bout_ids.add(r.bout_id)
                act_kind = str(persisted.get("action") or "examined")
                note_txt = str(persisted.get("note") or "✓ Examined")
                self._saved_notes_by_bout[r.bout_id] = note_txt
                if act_kind == "examined":
                    self._examined_only_bout_ids.add(r.bout_id)
                elif act_kind == "no_label" and r.source == "predicted":
                    self._unlabeled_bout_ids.add(r.bout_id)
        self._orig_boundary_flags = {
            r.bout_id: (
                report.diagnostics.suggested_trim_bounds[i] is not None,
                report.diagnostics.suggested_split_frame[i] is not None,
            )
            for i, r in enumerate(report.feature_matrix.records)
        }
        reselect_key = self._reselect_bout_key_on_finish
        self._reselect_bout_key_on_finish = None
        if reselect_key is not None:
            target_name = Path(reselect_key[0]).name
            matched_idx: int | None = None
            overlap_idx: int | None = None
            for i, r in enumerate(report.feature_matrix.records):
                if Path(r.video).name != target_name or int(r.identity) != int(reselect_key[1]):
                    continue
                if int(r.start_frame) == int(reselect_key[2]) and int(r.end_frame) == int(
                    reselect_key[3]
                ):
                    matched_idx = i
                    break
                if (
                    overlap_idx is None
                    and int(r.start_frame) <= int(reselect_key[3])
                    and int(r.end_frame) >= int(reselect_key[2])
                ):
                    overlap_idx = i
            self._selected_bout_idx = matched_idx if matched_idx is not None else overlap_idx
        self._ui_undo_history.clear()
        self._undo_stack = BaleUndoStack(max_depth=200)
        self._update_undo_button()
        self._pending_recalc_count = 0
        self._external_labels_dirty = False
        self._repr_matrix_cache = None
        self._last_card_bout_idx = None

        self._update_cv_badge_from_counts(
            report.cv_groups_count, report.jabs_threshold_met, report.dual_class_cv_met
        )
        # If user is currently viewing 4. Videos, preserve Mode 4 zoom, status & Rescan button!
        if self._mode == "videos":
            self._pending_select_video_after_refresh = None
            self._update_recalc_button_badge()
            return

        self._clear_custom_selection_state()
        self._scatter_view_limits = None
        self._scatter_default_limits = None
        self._sync_zoom_reset_button()
        self._refresh_category_filter_buttons()
        self.recalc_btn.setEnabled(True)
        self._update_recalc_button_badge()

        # If Audit Labels opened on a behavior with 0 human labels (and no skipped feature caches),
        # switch smoothly to Review Predictions
        n_labeled = sum(1 for r in report.feature_matrix.records if r.source == "labeled")
        if (
            n_labeled == 0
            and self._mode == "audit"
            and not included_preds
            and report.feature_matrix.skipped_feature_cache_tracks == 0
        ):
            self.mode_predict_btn.setChecked(True)
            self._on_mode_pill_clicked(1)
            return

        pending_vid = self._pending_select_video_after_refresh
        self._pending_select_video_after_refresh = None
        if pending_vid is not None:
            self._apply_video_name_cohort_in_bout_mode(pending_vid)
            return

        self._populate_table(auto_fallback_if_clean=True, redraw_scatter_on_change=False)
        spatial_fallback_note = ""
        if self._proj_method == "spatial" and self._report.spatial is None:
            self._request_spatial_computation()
        elif (
            self._proj_method == "spatial"
            and self._report.spatial is not None
            and int(np.sum(self._report.spatial.valid_mask)) == 0
        ):
            self._proj_method = self._last_feature_proj
            self._sync_projection_controls()
            spatial_fallback_note = "Arena coordinates unavailable - showing Similarity map"
        self._draw_scatter()
        if reselect_key is not None and self._mode != "videos":
            self.select_bout_by_location(*reselect_key, bring_to_front=False)

        n_tot = len(self._mode_eligible_indices())
        total_ms = report.timings_ms.get("total_ms", 0.0)
        scope_lbl = self._active_scope_label()
        cache_notice = self._skipped_cache_notice(report)
        dur_str = _format_elapsed_duration(total_ms)
        if n_tot == 0 and cache_notice:
            self.status_summary_label.setText(f"⚠ {cache_notice}.")
        elif scope_lbl:
            base_msg = f"Loaded {n_tot} {scope_lbl} bouts in {dur_str}"
            if cache_notice:
                base_msg = f"{base_msg} - ⚠ {cache_notice}."
            elif spatial_fallback_note:
                base_msg = f"{base_msg} ({spatial_fallback_note})"
            self.status_summary_label.setText(base_msg)
        else:
            base_msg = f"Loaded {n_tot} bouts in {dur_str}"
            if cache_notice:
                base_msg = f"{base_msg} - ⚠ {cache_notice}."
            elif spatial_fallback_note:
                base_msg = f"{base_msg} ({spatial_fallback_note})"
            self.status_summary_label.setText(base_msg)
        self._snapshot_live_annotation_count()

    def _on_analysis_error(self, err_msg: str) -> None:
        if self._is_closing:
            return
        self._active_worker = None
        if self._queued_refresh:
            self._queued_refresh = False
            self.refresh_analysis()
            return
        self._update_recalc_button_badge()
        if self._mode == "videos":
            return
        self.status_summary_label.setText(f"Analysis failed: {err_msg}")
        MessageDialog.error(self, title="BALE Error", message=err_msg)

    def _update_undo_button(self) -> None:
        """Sync top-bar undo button enabled state, count badge, and tooltip."""
        n_undo = len(self._ui_undo_history)
        self.undo_btn.setEnabled(n_undo > 0)
        self.undo_btn.setText(f"↶ ({n_undo})" if n_undo > 0 else "↶")
        self.undo_btn.setToolTip(
            f"Undo last label change ({n_undo} available, ⌘Z / Ctrl+Z)"
            if n_undo > 0
            else "Undo last label change (⌘Z / Ctrl+Z)"
        )

    def _busy_recalc_state(self) -> tuple[str, str] | None:
        """Return `(label, tooltip)` while any background worker is active, else `None`."""
        if self._mode == "videos":
            if self._video_worker is not None:
                return ("Scanning…", "Scanning whole-video predictions and labels from disk…")
            return None
        if self._active_worker is not None:
            return ("Computing…", "Computing cross-validation scores and 2D map…")
        if self._proj_method == "spatial" and self._spatial_worker is not None:
            return ("Mapping…", "Mapping bout locations in the cage…")
        return None

    def _sync_busy_spinner(self, active: bool) -> None:
        """Start or stop the animated spinner icon on `recalc_btn`."""
        if active and not self._is_closing:
            icons = _get_busy_spinner_icons()
            if icons:
                self.recalc_btn.setIcon(icons[self._busy_spinner_frame % len(icons)])
            if not self._busy_spinner_timer.isActive():
                self._busy_spinner_timer.start()
        else:
            self._busy_spinner_timer.stop()
            self.recalc_btn.setIcon(QtGui.QIcon())

    def _on_busy_spinner_tick(self) -> None:
        """Advance the rotating spinner icon frame while background computation runs."""
        if self._is_closing or self._busy_recalc_state() is None:
            self._sync_busy_spinner(False)
            return
        icons = _get_busy_spinner_icons()
        if not icons:
            return
        self._busy_spinner_frame = (self._busy_spinner_frame + 1) % len(icons)
        self.recalc_btn.setIcon(icons[self._busy_spinner_frame])

    def _update_recalc_button_badge(self) -> None:
        busy = self._busy_recalc_state()
        if busy is not None:
            label, tip = busy
            self.recalc_btn.setEnabled(False)
            self.recalc_btn.setText(label)
            self.recalc_btn.setToolTip(tip)
            self.recalc_btn.setStyleSheet(RECALC_BUSY_BTN_QSS)
            self._sync_busy_spinner(True)
            return

        self._sync_busy_spinner(False)
        if self._mode == "videos":
            self.recalc_btn.setToolTip("Rescan whole-video predictions and labels from disk (R)")
            if self._video_labels_dirty:
                self.recalc_btn.setEnabled(True)
                self.recalc_btn.setText("↻ •")
                self.recalc_btn.setToolTip("Labels changed on disk - click to rescan videos (R)")
                self.recalc_btn.setStyleSheet(RECALC_DIRTY_BTN_QSS)
            else:
                self.recalc_btn.setEnabled(True)
                self.recalc_btn.setText("↻")
                self.recalc_btn.setStyleSheet(UTIL_BTN_QSS)
            return

        self.recalc_btn.setEnabled(True)
        if self._pending_recalc_count > 0 or self._external_labels_dirty:
            if self._pending_recalc_count > 0:
                self.recalc_btn.setText(f"↻ ({self._pending_recalc_count})")
                self.recalc_btn.setToolTip(
                    f"{self._pending_recalc_count} label edit(s) waiting - click to refresh scores & map [R]"
                )
            else:
                self.recalc_btn.setText("↻ •")
                self.recalc_btn.setToolTip(
                    "Labels changed on disk - click to refresh scores & map [R]"
                )
            self.recalc_btn.setStyleSheet(RECALC_DIRTY_BTN_QSS)
        else:
            self.recalc_btn.setText("↻")
            self.recalc_btn.setToolTip(
                "Re-run cross-validation scores and update the map from disk labels [R]"
            )
            self.recalc_btn.setStyleSheet(UTIL_BTN_QSS)

    def _update_cv_badge_from_counts(
        self, cv_groups: int, jabs_met: bool, dual_class_cv_met: bool
    ) -> None:
        self._cv_badge_last_counts = (int(cv_groups), bool(jabs_met), bool(dual_class_cv_met))
        min_tracks = MIN_DUAL_CLASS_CV_TRACKS
        min_frames = MIN_DUAL_CLASS_FRAMES_PER_TRACK
        status_word = (
            "Ready"
            if dual_class_cv_met
            else (f"Low (<{min_tracks})" if jabs_met else "Too Low (<2)")
        )
        self.cv_status_menu_action.setText(
            f"Dual-Class CV Tracks: {cv_groups}/{min_tracks} ({status_word})"
        )
        if dual_class_cv_met:
            self.cv_badge.setText(f"✓ {cv_groups} CV Tracks")
            self.cv_badge.setStyleSheet(cv_badge_qss("ok"))
            self.cv_badge.setVisible(False)
        elif jabs_met:
            self.cv_badge.setText(f"⚠ {cv_groups}/{min_tracks} CV Tracks")
            self.cv_badge.setStyleSheet(cv_badge_qss("warn"))
            self.cv_badge.setVisible(True)
        else:
            self.cv_badge.setText(f"✗ {cv_groups} CV Tracks")
            self.cv_badge.setStyleSheet(cv_badge_qss("error"))
            self.cv_badge.setVisible(True)
        self.cv_badge.setToolTip(
            f"{cv_groups} animal track(s) contain ≥{min_frames} labeled frames of each class.\n"
            f"JABS needs ≥{min_frames} frames per class in ≥2 tracks to Train, "
            f"and ≥{min_tracks} dual-class tracks for reliable CV."
        )

    def _skipped_cache_notice(self, report: BaleReport | None) -> str | None:
        """Build a concise notice when tracks were skipped for stale or missing feature caches."""
        if report is None:
            return None
        fm = report.feature_matrix
        n_stale = int(getattr(fm, "skipped_stale_cache_tracks", 0))
        n_miss = int(getattr(fm, "skipped_missing_cache_tracks", 0))
        n_skip = n_stale + n_miss
        if n_skip <= 0:
            return None
        if n_stale > 0 and n_miss == 0:
            return (
                f"{n_stale} track{'s have' if n_stale != 1 else ' has'} out-of-date features "
                "— open Train or Classify in JABS to recompute"
            )
        if n_stale == 0 and n_miss > 0:
            return (
                f"{n_miss} track{'s have' if n_miss != 1 else ' has'} missing cached features "
                "— open Train or Classify in JABS to compute"
            )
        return (
            f"{n_skip} tracks skipped ({n_stale} out-of-date, {n_miss} missing features) "
            "— open Train or Classify in JABS to recompute"
        )

    def _refresh_cv_badge_from_project(
        self,
        touched_videos: set[str] | None = None,
        *,
        fallback_track_key: tuple[str, int] | None = None,
        fallback_counts: tuple[int, int] | None = None,
    ) -> None:
        """Refresh `cv_track_counts` and the Train-readiness badge using JABS's CV rules."""
        if self._report is None:
            return

        sm = getattr(self._project, "settings_manager", None)
        if self._report.is_multiclass:
            mc_cache = self._report.mc_counts_by_behavior
            if mc_cache is None:
                mc_cache = collect_multiclass_counts_by_behavior(self._project)
                self._report.mc_counts_by_behavior = mc_cache
            elif touched_videos:
                ok = refresh_multiclass_video_counts(self._project, mc_cache, touched_videos)
                if not ok:
                    mc_cache = collect_multiclass_counts_by_behavior(self._project)
                    self._report.mc_counts_by_behavior = mc_cache
            cv_cnt, jabs_met, adr_met, mc_counts = summarize_multiclass_counts_by_behavior(
                self._project, self._report.behavior, mc_cache
            )
            self._report.cv_track_counts = mc_counts
        else:
            updated_from_project = False
            load_counts_fn = getattr(self._project, "load_counts", None)
            is_excluded_fn = getattr(sm, "is_video_excluded", None)
            if touched_videos and callable(load_counts_fn):
                for vid in touched_videos:
                    if callable(is_excluded_fn) and is_excluded_fn(vid):
                        for k in [k for k in self._report.cv_track_counts if k[0] == vid]:
                            self._report.cv_track_counts.pop(k, None)
                        updated_from_project = True
                        continue
                    try:
                        vid_counts = load_counts_fn(vid, self._report.behavior)
                    except Exception:
                        logger.warning(
                            "Failed to reload fragmented label counts for %s",
                            vid,
                            exc_info=True,
                        )
                        vid_counts = None
                    if isinstance(vid_counts, dict):
                        updated_from_project = True
                        for k in [k for k in self._report.cv_track_counts if k[0] == vid]:
                            self._report.cv_track_counts.pop(k, None)
                        for ident, cdict in vid_counts.items():
                            if not isinstance(cdict, dict):
                                continue
                            pos_f, neg_f = cdict.get("fragmented_frame_counts", (0, 0))
                            if pos_f > 0 or neg_f > 0:
                                self._report.cv_track_counts[(vid, int(ident))] = (
                                    int(pos_f),
                                    int(neg_f),
                                )
            if not updated_from_project and fallback_track_key is not None:
                if fallback_counts is not None and (
                    fallback_counts[0] > 0 or fallback_counts[1] > 0
                ):
                    self._report.cv_track_counts[fallback_track_key] = fallback_counts
                else:
                    self._report.cv_track_counts.pop(fallback_track_key, None)
            strategy, regex = _project_cv_grouping(self._project)
            cv_cnt, jabs_met, adr_met = summarize_cv_track_counts(
                self._report.cv_track_counts,
                cv_grouping_strategy=strategy,
                cv_grouping_regex=regex,
            )

        self._report.cv_groups_count = cv_cnt
        self._report.jabs_threshold_met = jabs_met
        self._report.dual_class_cv_met = adr_met
        self._update_cv_badge_from_counts(cv_cnt, jabs_met, adr_met)

    # ------------------------------------------------------------------
    # Plain-English Bout Diagnosis & Queue Scoring
    # ------------------------------------------------------------------
    def _selected_single_behavior(self) -> str | None:
        """Return concrete behavior selected in `behavior_combo`, or None for All Classes."""
        chosen = self.behavior_combo.currentData()
        if isinstance(chosen, str) and chosen and chosen != "__ALL_MC__":
            return chosen
        return None

    def _active_scope_label(self) -> str:
        """Return human-readable scope label ('All Classes' or active behavior name)."""
        if self._report is None:
            return self._selected_single_behavior() or "All Classes"
        if (
            getattr(self._report, "include_all_multiclass", False)
            or self.behavior_combo.currentData() == "__ALL_MC__"
        ):
            return "All Classes"
        return self._report.behavior

    def _bout_display_behavior(self, rec: BoutRecord) -> str:
        """Return most informative non-'None' behavior name for `rec`."""
        if rec.behavior and rec.behavior != MULTICLASS_NONE_BEHAVIOR:
            return rec.behavior
        orig_beh = getattr(rec, "origin_behavior", "") or ""
        if orig_beh and orig_beh != MULTICLASS_NONE_BEHAVIOR:
            return orig_beh
        return self._report.behavior if self._report is not None else ""

    def _bout_is_label_halo(self, b_idx: int) -> bool:
        """Return whether bout `b_idx` is a predicted fragment overlapping an existing human label."""
        if self._report is None:
            return False
        rec = self._report.feature_matrix.records[b_idx]
        return bool(
            getattr(rec, "origin_source", rec.source) == "predicted"
            and getattr(rec, "is_label_halo", False)
        )

    def _bout_is_flagged(self, b_idx: int) -> bool:
        """Return whether bout `b_idx` wears the high-priority crimson Flagged ring."""
        if self._report is None or self._mode == "subtypes":
            return False
        return bool(
            self._bout_needs_review(b_idx)
            and float(self._report.diagnostics.confusion_scores[b_idx]) >= 0.65
        )

    def _bout_needs_review(self, b_idx: int) -> bool:
        if self._report is None:
            return False
        rec = self._report.feature_matrix.records[b_idx]
        if rec.bout_id in self._deleted_bout_ids or rec.bout_id in self._reviewed_bout_ids:
            return False
        diag = self._report.diagnostics
        if self._mode == "predict":
            # Standalone predicted bouts stay cleanly separated from Label Edge (Halo) fragments
            return rec.source == "predicted" and not bool(getattr(rec, "is_label_halo", False))
        if self._mode == "subtypes":
            return rec.source == "labeled" and (
                int(diag.outlier_votes[b_idx]) >= 3 or float(diag.outlier_scores[b_idx]) >= 0.78
            )
        # Audit Labels mode
        if rec.source != "labeled":
            return False
        return (
            float(diag.confusion_scores[b_idx]) >= 0.55
            or (
                diag.suggested_trim_bounds[b_idx] is not None
                and float(diag.transition_scores[b_idx]) >= 0.50
            )
            or (
                diag.suggested_split_frame[b_idx] is not None
                and float(diag.transition_scores[b_idx]) >= 0.50
            )
            or int(diag.outlier_votes[b_idx]) >= 4
        )

    def _bout_priority_score(self, b_idx: int) -> float:
        if self._report is None:
            return 0.0
        rec = self._report.feature_matrix.records[b_idx]
        diag = self._report.diagnostics
        if self._mode == "predict":
            # Highest doubt / disagreement standalone predictions first; Label Edge halos rank cleanly below
            base_score = float(
                0.70 * diag.confusion_scores[b_idx]
                + 0.20 * diag.knn_disagreement[b_idx]
                + 0.10 * rec.postproc_fragility
            )
            if bool(getattr(rec, "is_label_halo", False)):
                return -0.50 + 0.40 * base_score
            return base_score
        if self._mode == "subtypes":
            return float(diag.outlier_scores[b_idx])
        has_trim, has_split = self._orig_boundary_flags.get(
            rec.bout_id,
            (
                diag.suggested_trim_bounds[b_idx] is not None,
                diag.suggested_split_frame[b_idx] is not None,
            ),
        )
        return float(
            max(
                diag.confusion_scores[b_idx],
                0.88 * diag.transition_scores[b_idx] if (has_trim or has_split) else 0.0,
                0.75 * diag.outlier_scores[b_idx] if int(diag.outlier_votes[b_idx]) >= 4 else 0.0,
            )
        )

    def _describe_bout_issue(self, b_idx: int) -> tuple[str, str, str, IssueSeverity]:
        """Return ``(issue_badge, suggested_fix, plain_diagnosis, severity)`` for ``b_idx``."""
        assert self._report is not None
        rec = self._report.feature_matrix.records[b_idx]
        diag = self._report.diagnostics
        emb = self._report.embedding
        beh = rec.behavior if (rec.behavior and rec.behavior != "None") else self._report.behavior
        opp_name = "None" if self._report.is_multiclass else f"Not-{beh}"

        if (
            rec.bout_id in self._saved_notes_by_bout
            and rec.bout_id not in self._examined_only_bout_ids
        ):
            saved_txt = self._saved_notes_by_bout[rec.bout_id]
            if rec.bout_id in self._unlabeled_bout_ids:
                return (
                    "○ No Label",
                    saved_txt,
                    f"{saved_txt}. Saved as examined for this project — press [V] to unmark or [Z]/[C] to label.",
                    "neutral",
                )
            return (
                "✓ Saved",
                saved_txt,
                f"{saved_txt}. Annotation saved to disk and synced with the JABS timeline.",
                "ok",
            )

        conf = float(diag.confusion_scores[b_idx])
        knn_dis = float(diag.knn_disagreement[b_idx])
        trans = float(diag.transition_scores[b_idx])
        trim = diag.suggested_trim_bounds[b_idx]
        split_f = diag.suggested_split_frame[b_idx]
        votes = int(diag.outlier_votes[b_idx])
        cid = int(emb.cluster_labels[b_idx])
        top_feats = (
            emb.top_z_diffs_per_bout[b_idx] if b_idx < len(emb.top_z_diffs_per_bout) else []
        )
        feat_snippet = (
            ", ".join(f"{n} ({z:+.1f} SD)" for n, z in top_feats[:2])
            if top_feats
            else "core features"
        )
        knn_classes = getattr(diag, "knn_majority_class", None) or []
        oof_classes = getattr(diag, "oof_top_class", None) or []
        knn_cls = knn_classes[b_idx] if b_idx < len(knn_classes) else ""
        oof_cls = oof_classes[b_idx] if b_idx < len(oof_classes) else ""
        knn_alt = (
            knn_cls
            if (self._report.is_multiclass and knn_cls and knn_cls != rec.class_name)
            else ""
        )
        oof_alt = (
            oof_cls
            if (self._report.is_multiclass and oof_cls and oof_cls != rec.class_name)
            else ""
        )

        if rec.source == "predicted":
            mean_p = float(diag.oof_mean_probs[b_idx])
            if bool(getattr(rec, "is_label_halo", False)):
                side = str(getattr(rec, "halo_side", "") or "")
                side_tag = (
                    "Onset"
                    if side == "before"
                    else (
                        "Offset"
                        if side == "after"
                        else ("Bridge" if side == "between" else "Halo")
                    )
                )
                h_dist = getattr(rec, "halo_distance_frames", None)
                dist_txt = (
                    "touching an existing label"
                    if h_dist == 0
                    else (
                        f"{int(h_dist)}f from an existing label"
                        if h_dist is not None
                        else "adjacent to an existing label"
                    )
                )
                return (
                    f"Label Edge ({side_tag})",
                    "Extend [Z], Skip [X], or Seen [V]",
                    f"Predicted boundary/halo fragment ({rec.duration_frames}f / "
                    f"{frames_to_seconds(rec.duration_frames, self._video_fps(rec.video)):.2f}s, "
                    f"{dist_txt}, mean P={mean_p:.2f}). Useful for refining bout beginnings & ends — "
                    f"press [Z] to extend {rec.class_name}, [X] for No Label, [C] for {opp_name}, or [V] to mark Seen.",
                    "tag",
                )
            if conf >= 0.65 and knn_dis >= 0.50:
                alt_knn = knn_alt or opp_name
                fix_txt = (
                    f"Mark {opp_name} [C]"
                    if alt_knn == opp_name
                    else f"Assign {alt_knn} [Z] or {opp_name} [C]"
                )
                return (
                    f"False Pos? ({round(conf * 100)}%)",
                    fix_txt,
                    f"Suspect prediction \u2014 predicted {rec.class_name} (mean P={mean_p:.2f}), "
                    f"but {round(knn_dis * 7)}/7 nearest human-labeled bouts are {alt_knn}.",
                    "error",
                )
            if rec.postproc_fragility >= 0.35:
                return (
                    "Stitched Gap",
                    "Play Clip & Confirm [Z] or Split",
                    f"Post-processing stitched across raw frame dropouts ({int(rec.postproc_fragility * 100)}% gap frames). "
                    "Play clip [Space] to verify whether this is one continuous bout.",
                    "warn",
                )
            if float(diag.ood_scores[b_idx]) >= 0.85:
                return (
                    "Novel / Unseen",
                    "Confirm [Z], No Label [X], or Reject [C]",
                    f"Unusual kinematics outside current training coverage ({feat_snippet}). "
                    "Labeling this bout will expand classifier generalization.",
                    "warn",
                )
            alt_pred = oof_alt or knn_alt
            uncertain_diag = (
                f"Predicted {rec.class_name} (mean P={mean_p:.2f}; nearest class: {alt_pred}). "
                f"Watch clip [Space] and press [Z] to confirm/assign, [X] for no label, or [C] to mark as {opp_name}."
                if (alt_pred and alt_pred != opp_name)
                else f"Predicted {rec.class_name} (mean P={mean_p:.2f}). "
                "Watch clip [Space] and press [Z] to confirm, [X] for no label, or [C] to mark as hard negative."
            )
            return (
                f"Uncertain ({round(conf * 100)}%)",
                f"Confirm {rec.class_name} [Z], Skip [X], or Not [C]",
                uncertain_diag,
                "info",
            )

        # Labeled bout in Groups mode
        if self._mode == "subtypes":
            c_feats = emb.cluster_top_features.get(cid, [])
            c_desc = (
                ", ".join(f"{_plain_feature_label(n, 20)} ({z:+.1f} SD)" for n, z in c_feats[:2])
                if c_feats
                else feat_snippet
            )
            if votes >= 3 or float(diag.outlier_scores[b_idx]) >= 0.78:
                return (
                    f"Outlier ({votes}/5) • G{cid}",
                    "Play Clip to Inspect",
                    f"Kinematic outlier ({votes}/5 metrics) in Group {cid}. "
                    f"Deviates most on {feat_snippet}.",
                    "warn",
                )
            return (
                f"Group {cid}",
                f"Group profile: {c_desc[:42]}",
                f"Assigned to behavioral Group {cid} (of {emb.optimal_k}). "
                f"Defining kinematics: {c_desc}.",
                "ok",
            )

        # Labeled bout in Audit mode
        mc_alt = oof_alt or knn_alt
        if conf >= 0.65:
            target_lbl = mc_alt if mc_alt else (opp_name if rec.is_positive else beh)
            target_key = "C" if target_lbl == opp_name else "Z"
            fix_hint = (
                f"Assign {target_lbl} [Z] or {opp_name} [C]"
                if (self._report.is_multiclass and rec.is_positive and target_lbl != opp_name)
                else f"Switch to {target_lbl} [{target_key}]"
            )
            return (
                f"Likely Mislabel ({round(conf * 100)}%)",
                fix_hint,
                f"Likely mislabeled ({round(conf * 100)}% disagreement) \u2014 out-of-fold classifier "
                f"and {round(knn_dis * 7)}/7 similar bouts indicate {target_lbl}. "
                f"{fix_hint}, clear [X], or keep {rec.class_name}.",
                "error",
            )
        if trim is not None and trans >= 0.50:
            keep_key = "Z" if rec.is_positive else "C"
            return (
                "Trim Boundary",
                f"Trim to {trim[0]}\u2013{trim[1]} [T]",
                f"Sloppy start/end boundary \u2014 frames outside {trim[0]}\u2013{trim[1]} match the opposite state. "
                f"Press [T] to trim cleanly to {trim[0]}\u2013{trim[1]}, or [{keep_key}] to keep as-is.",
                "warn",
            )
        if split_f is not None and trans >= 0.50:
            keep_key = "Z" if rec.is_positive else "C"
            return (
                "Chimeric Bout",
                f"Split @ frame {split_f}",
                f"Merged two-state bout \u2014 behavior shifts sharply near frame {split_f}. "
                f"Click Split to separate at frame {split_f}, or [{keep_key}] to keep as-is.",
                "warn",
            )
        if conf >= 0.55:
            target_lbl = mc_alt if mc_alt else (opp_name if rec.is_positive else beh)
            return (
                f"Borderline ({round(conf * 100)}%)",
                f"Keep {rec.class_name} or Switch ({target_lbl})",
                f"Borderline grey-zone bout ({round(conf * 100)}% classifier doubt; nearest class: {target_lbl}). "
                f"Play clip [Space] to keep {rec.class_name} or switch to {target_lbl}.",
                "warn",
            )
        if votes >= 4:
            keep_key = "Z" if rec.is_positive else "C"
            return (
                f"Outlier ({votes}/5)",
                f"Keep [{keep_key}] after verifying clip",
                f"Unusual posture/kinematics ({votes}/5 outlier votes: {feat_snippet}), "
                f"though classifier agrees with the label. Play clip [Space] and press [{keep_key}] to keep.",
                "warn",
            )
        return (
            "Clean",
            "No change needed",
            f"Consistent {rec.class_name} bout ({round((1.0 - conf) * 100)}% out-of-fold agreement, Group {cid}).",
            "ok",
        )

    # ------------------------------------------------------------------
    # Filtering & Table Population
    # ------------------------------------------------------------------
    def _mode_eligible_indices(self) -> list[int]:
        """Indices eligible for the active workflow's triage queue."""
        if self._report is None:
            return []
        records = self._report.feature_matrix.records
        single_beh = self._selected_single_behavior()
        out: list[int] = []
        for i, r in enumerate(records):
            if r.bout_id in self._deleted_bout_ids:
                continue
            if self._mode == "predict":
                # Only predicted bouts (including predictions promoted in-session) belong here
                if getattr(r, "origin_source", r.source) != "predicted":
                    continue
                if single_beh is not None:
                    orig_beh = getattr(r, "origin_behavior", "") or r.behavior
                    if orig_beh != single_beh:
                        continue
                out.append(i)
            else:
                if r.source != "labeled":
                    continue
                if (
                    single_beh is not None
                    and self._report.is_multiclass
                    and r.behavior not in (single_beh, MULTICLASS_NONE_BEHAVIOR)
                ):
                    continue
                out.append(i)
        if self._mode == "subtypes" and self._effective_subtype_scope() == "pos_only" and out:
            pos_out = [i for i in out if records[i].is_positive]
            if pos_out:
                return pos_out
        return out

    def _bout_matches_class_filter(self, b_idx: int) -> bool:
        """Return whether bout index `b_idx` satisfies `self._selected_class_filters`."""
        if self._report is None or self._selected_class_filters is None:
            return True
        if not self._selected_class_filters:
            return False
        return self._bout_class_key(b_idx) in self._selected_class_filters

    def _bout_matches_state_filter(self, b_idx: int) -> bool:
        """Return whether bout index `b_idx` satisfies `self._selected_state_filters`."""
        if self._report is None or self._selected_state_filters is None:
            return True
        if not self._selected_state_filters:
            return False
        return self._bout_state_key(b_idx) in self._selected_state_filters

    def _bout_matches_tag_filter(self, b_idx: int) -> bool:
        """Return whether bout index ``b_idx`` satisfies ``self._selected_tag_filters``."""
        if self._report is None:
            return True
        rec = self._report.feature_matrix.records[b_idx]
        anns = self._bout_matching_comment_annotations(rec)
        item_tags = {ht for ann in anns for ht in ann.hashtags}
        return matches_tag_filter(item_tags, self._selected_tag_filters)

    def _bout_matches_category_filters(self, b_idx: int) -> bool:
        """Return whether bout `b_idx` satisfies Class, Status/Category, and Hashtag filters."""
        return (
            self._bout_matches_class_filter(b_idx)
            and self._bout_matches_state_filter(b_idx)
            and self._bout_matches_tag_filter(b_idx)
        )

    def _bout_matches_selection_filter(self, b_idx: int, cohort_set: set[int]) -> bool:
        """Return whether bout `b_idx` satisfies Selected vs Unselected cohort visibility."""
        if not cohort_set:
            return True
        active = (
            self._selected_cohort_filters
            if self._selected_cohort_filters is not None
            else {"selected"}
        )
        if not active:
            return False
        return ("selected" in active) if (b_idx in cohort_set) else ("unselected" in active)

    def _class_filtered_indices(self) -> list[int]:
        """Return mode-eligible bout indices restricted by active Class, Status, and Hashtag filters."""
        eligible = self._mode_eligible_indices()
        if (
            self._selected_class_filters is None
            and self._selected_state_filters is None
            and self._selected_tag_filters is None
        ):
            return eligible
        return [i for i in eligible if self._bout_matches_category_filters(i)]

    def _bout_matches_search_query(self, b_idx: int, q: str) -> bool:
        """Return whether bout index `b_idx` matches lowercase search query `q` without `Not-X` false hits."""
        if not q or self._report is None:
            return True
        r = self._report.feature_matrix.records[b_idx]
        emb = self._report.embedding
        anim_txt = self._animal_display_text(r.video, r.identity).lower()
        anim_num = anim_txt.removeprefix("animal ").strip()
        anns = self._bout_matching_comment_annotations(r)
        comment_txt = build_comment_search_text(anns) if anns else ""
        if (
            q in r.video.lower()
            or q in _short_video_name(r.video).lower()
            or q in anim_txt
            or q == anim_num
            or q == str(r.identity)
            or q in f"c{int(emb.cluster_labels[b_idx])}"
            or (comment_txt and q in comment_txt)
        ):
            return True

        is_unlbl = self._is_bout_unlabeled(r, self._unlabeled_bout_ids)
        if is_unlbl:
            return q in ("no label", "unlabeled")
        cls_l = r.class_name.lower()
        if cls_l.startswith("not-"):
            return (
                (q.startswith("not") and q in cls_l)
                or "not-" in q
                or q in ("neg", "negative", "-")
            )
        if r.class_name == MULTICLASS_NONE_BEHAVIOR:
            return q in "none" or q in ("neg", "negative", "-")
        return q in cls_l or q in ("pos", "positive", "+")

    def _scatter_backdrop_indices(self) -> list[int]:
        """Non-interactive human-labeled context dots plotted behind predictions in Predict mode."""
        if (
            self._report is None
            or self._mode != "predict"
            or not self.show_pred_backdrop_action.isChecked()
            or self._lasso_selected_indices
            or self._selected_state_filters is not None
            or (
                self._selected_class_filters is not None
                and self._selected_class_filters == {"unlabeled"}
            )
        ):
            return []
        records = self._report.feature_matrix.records
        single_beh = self._selected_single_behavior()
        q = self.search_input.text().strip().lower()
        out: list[int] = []
        for i, r in enumerate(records):
            if r.bout_id in self._deleted_bout_ids:
                continue
            if getattr(r, "origin_source", r.source) != "labeled":
                continue
            if (
                single_beh is not None
                and self._report.is_multiclass
                and r.behavior not in (single_beh, MULTICLASS_NONE_BEHAVIOR)
            ):
                continue
            if not self._bout_matches_class_filter(i):
                continue
            if not self._bout_matches_tag_filter(i):
                continue
            if q and not self._bout_matches_search_query(i, q):
                continue
            out.append(i)
        return out

    def _scatter_plot_indices(self) -> list[int]:
        """Indices plotted on the 2D scatter map synchronized with class, status, cohort, and search filters."""
        if self._report is None:
            return []
        if self.sync_plot_to_queue_tab_action.isChecked():
            return self._filtered_bout_indices()
        vis = self._class_filtered_indices()
        if self._lasso_selected_indices:
            cohort_set = set(self._lasso_selected_indices)
            vis = [i for i in vis if self._bout_matches_selection_filter(i, cohort_set)]
        q = self.search_input.text().strip().lower()
        if q:
            vis = [i for i in vis if self._bout_matches_search_query(i, q)]
        return vis

    def _scatter_visible_indices(self) -> list[int]:
        """Indices plotted on the 2D scatter map (includes non-pickable labeled backdrop in Predict mode)."""
        if self._report is None:
            return []
        vis = self._scatter_plot_indices()
        if self._mode == "predict":
            return vis + self._scatter_backdrop_indices()
        return vis

    def _bout_matches_active_queue_tab(self, b_idx: int) -> bool:
        """Return whether bout index `b_idx` belongs to the active queue tab (`To Do` / `Done` / `All`)."""
        if self._report is None:
            return False
        rec = self._report.feature_matrix.records[b_idx]
        if self._queue_filter == "needs_review":
            return self._bout_needs_review(b_idx) or (
                rec.bout_id in self._pinned_needs_review_bout_ids
                and rec.bout_id not in self._deleted_bout_ids
            )
        if self._queue_filter == "reviewed":
            return rec.bout_id in self._reviewed_bout_ids
        return True

    def _filtered_bout_indices(self) -> list[int]:
        eligible = self._class_filtered_indices()
        if not eligible or self._report is None:
            return []

        if self._lasso_selected_indices:
            active_sel = (
                self._selected_cohort_filters
                if self._selected_cohort_filters is not None
                else {"selected"}
            )
            if active_sel == {"selected"}:
                eligible_set = set(eligible)
                pool = [i for i in self._lasso_selected_indices if i in eligible_set]
            else:
                cohort_set = set(self._lasso_selected_indices)
                pool = [i for i in eligible if self._bout_matches_selection_filter(i, cohort_set)]
        elif self._queue_filter in ("needs_review", "reviewed"):
            pool = [i for i in eligible if self._bout_matches_active_queue_tab(i)]
        else:
            pool = list(eligible)

        q = self.search_input.text().strip().lower()
        if q:
            pool = [i for i in pool if self._bout_matches_search_query(i, q)]

        if not self._lasso_selected_indices:
            pool.sort(key=self._bout_priority_score, reverse=True)
        return pool

    def _update_queue_filter_counts(self) -> None:
        self._refresh_category_filter_buttons()
        eligible = self._class_filtered_indices()
        if self._report is None:
            self.qf_needs_btn.setText("To Do (0)")
            self.qf_done_btn.setText("Done (0)")
            self.qf_all_btn.setText("All (0)")
            return
        records = self._report.feature_matrix.records
        n_needs = sum(1 for i in eligible if self._bout_needs_review(i))
        n_done = sum(1 for i in eligible if records[i].bout_id in self._reviewed_bout_ids)
        self.qf_needs_btn.setText(f"To Do ({n_needs})")
        self.qf_done_btn.setText(f"Done ({n_done})")
        self.qf_all_btn.setText(f"All ({len(eligible)})")

    def _populate_table_row(
        self,
        row_idx: int,
        b_idx: int,
        *,
        records: list[BoutRecord],
        cmap: dict[str, str],
    ) -> None:
        """Populate or refresh a single table row in-place with typed sort keys (`< 0.2 ms`)."""
        rec = records[b_idx]
        issue_badge, suggested_fix, plain_diag, severity = self._describe_bout_issue(b_idx)
        prio_score = float(self._bout_priority_score(b_idx))

        # Col 0: Priority / Issue with clean dot icon and zero noisy cell fills
        it_issue = _SortableTableItem(issue_badge, sort_key=(prio_score, -int(rec.bout_id)))
        it_issue.setData(Qt.ItemDataRole.UserRole, b_idx)
        it_issue.setToolTip(plain_diag)
        row_sev: IssueSeverity | None = None
        if rec.bout_id in self._unlabeled_bout_ids:
            row_sev = "neutral"
        elif (
            rec.bout_id in self._reviewed_bout_ids
            and rec.bout_id not in self._examined_only_bout_ids
        ):
            row_sev = "ok"
        elif severity in ("tag", "error", "warn"):
            row_sev = severity
        if row_sev is not None:
            sev_style = ISSUE_SEVERITY_STYLES[row_sev]
            dot_hex = INK_SUBTLE if row_sev == "neutral" else sev_style.accent_hex
            it_issue.setIcon(make_color_dot_icon(dot_hex, size=7))
            it_issue.setForeground(QtGui.QColor(sev_style.text_hex))
        else:
            it_issue.setIcon(make_color_dot_icon(INK_SUBTLE, size=7))
            it_issue.setForeground(QtGui.QColor(INK_SECONDARY))
        self.table.setItem(row_idx, 0, it_issue)

        # Col 1: Concise Current Label with matching JABS color symbol
        origin_src = getattr(rec, "origin_source", rec.source)
        if rec.bout_id in self._unlabeled_bout_ids:
            state_txt = "○ No Label"
            dot_hex = "#475569"
            state_sort = (2, "no label", int(rec.bout_id))
        elif self._mode == "predict" and origin_src == "predicted" and rec.source == "labeled":
            state_txt = f"✓ {rec.class_name}" if rec.is_positive else f"✗ {rec.class_name}"
            dot_hex = cmap.get(rec.class_name, "#1E40AF" if rec.is_positive else "#377EB8")
            state_sort = (1, rec.class_name.lower(), int(rec.bout_id))
        else:
            sym = "◆" if rec.source == "predicted" else "●"
            state_txt = f"{sym} {rec.class_name}"
            dot_hex = cmap.get(rec.class_name, "#1E40AF" if rec.is_positive else "#377EB8")
            state_sort = (
                0 if rec.source == "predicted" else 1,
                rec.class_name.lower(),
                int(rec.bout_id),
            )
        it_state = _SortableTableItem(state_txt, sort_key=state_sort)
        it_state.setForeground(QtGui.QColor(dot_hex))
        font_bold = it_state.font()
        font_bold.setWeight(QtGui.QFont.Weight.Medium)
        it_state.setFont(font_bold)
        self.table.setItem(row_idx, 1, it_state)

        # Col 2: Clip (short video • mouse ID)
        short_vid = _short_video_name(rec.video)
        anim_text = self._animal_display_text(rec.video, rec.identity)
        it_clip = _SortableTableItem(
            f"{short_vid} • {anim_text}",
            sort_key=(short_vid.lower(), int(rec.identity), int(rec.start_frame)),
        )
        beh_for_tip = self._bout_display_behavior(rec)
        it_clip.setToolTip(
            f"{rec.video} • {anim_text} (0-based track index {rec.identity} • {beh_for_tip}) "
            "- click row to sync JABS Player"
        )
        self.table.setItem(row_idx, 2, it_clip)

        # Col 3: Duration (seconds + frame span)
        dur_s = frames_to_seconds(rec.duration_frames, self._video_fps(rec.video))
        it_span = _SortableTableItem(
            f"{dur_s:.1f}s ({rec.start_frame}-{rec.end_frame})",
            sort_key=(int(rec.duration_frames), int(rec.start_frame)),
        )
        it_span.setToolTip(f"{rec.duration_frames} frames ({rec.start_frame}..{rec.end_frame})")
        self.table.setItem(row_idx, 3, it_span)

        # Col 4: Seen status (transparent editorial mark; clickable directly & sortable)
        if rec.bout_id in self._unlabeled_bout_ids:
            ex_txt = "○"
            ex_sort = (2, 0, -int(rec.bout_id))
            ex_fg = QtGui.QColor(INK_SECONDARY)
            ex_bold = True
        elif rec.bout_id in self._examined_only_bout_ids:
            ex_txt = "✓"
            ex_sort = (1, 1, -int(rec.bout_id))
            ex_fg = QtGui.QColor(SAGE_ACCENT)
            ex_bold = True
        elif rec.bout_id in self._reviewed_bout_ids:
            ex_txt = "✓"
            ex_sort = (1, 2, -int(rec.bout_id))
            ex_fg = QtGui.QColor(SAGE_DARK)
            ex_bold = True
        else:
            ex_txt = "—"
            ex_sort = (0, 0, -int(rec.bout_id))
            ex_fg = QtGui.QColor(INK_SUBTLE)
            ex_bold = False
        it_ex = _SortableTableItem(ex_txt, sort_key=ex_sort)
        it_ex.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        it_ex.setForeground(ex_fg)
        if ex_bold:
            ex_font = it_ex.font()
            ex_font.setWeight(QtGui.QFont.Weight.Medium)
            it_ex.setFont(ex_font)
        it_ex.setToolTip(
            "Automatically marked Seen (✓) when viewed in JABS - click this cell or press (V) to toggle"
        )
        self.table.setItem(row_idx, 4, it_ex)

    def _on_bout_search_text_changed(self, text: str) -> None:
        """Debounce live typing in `search_input` (120 ms); flush immediately when empty or programmatic."""
        if not text or not self.search_input.hasFocus():
            self._bout_search_timer.stop()
            self._on_bout_search_applied()
        else:
            self._bout_search_timer.start()

    def _on_bout_search_applied(self) -> None:
        self._bout_search_timer.stop()
        if self._report is None:
            return
        self._populate_table(redraw_scatter_on_change=False)
        self._draw_scatter()

    def _flush_bout_search_if_pending(self) -> None:
        if self._bout_search_timer.isActive():
            self._bout_search_timer.stop()
            self._on_bout_search_applied()

    def _find_table_row_for_bout(self, b_idx: int) -> int | None:
        """Return the displayed table row currently showing `b_idx`, or `None`."""
        for r in range(self.table.rowCount()):
            it = self.table.item(r, 0)
            if it is not None and int(it.data(Qt.ItemDataRole.UserRole)) == b_idx:
                return r
        return None

    def _update_table_rows_in_place(self, changed_b_indices: list[int]) -> None:
        """Refresh only the affected rows in `self.table` cleanly (`< 4 ms`, zero ResizeToContents thrash)."""
        if self._report is None or not changed_b_indices:
            return
        records = self._report.feature_matrix.records
        cmap = self._behavior_color_hex_map()
        target_set = set(changed_b_indices)
        auto_cols = (0, 1, 3, 4)
        self.table.blockSignals(True)
        self.table.setUpdatesEnabled(False)
        try:
            model = self.table.model()
            for r in range(self.table.rowCount()):
                it = self.table.item(r, 0)
                if it is None:
                    continue
                bi = int(it.data(Qt.ItemDataRole.UserRole))
                if bi in target_set:
                    self._populate_table_row(r, bi, records=records, cmap=cmap)
                    for c_i in auto_cols:
                        hint_w = self.table.sizeHintForIndex(model.index(r, c_i)).width() + 14
                        if hint_w > self.table.columnWidth(c_i):
                            self.table.setColumnWidth(c_i, hint_w)
        finally:
            self.table.setUpdatesEnabled(True)
            self.table.blockSignals(False)

    def _on_table_header_clicked(self, col: int) -> None:
        """Sort the triage table by the clicked column (natural numeric/text keys)."""
        if self._report is None or self.table.rowCount() == 0:
            return
        if self._table_sort_col == col:
            order = (
                Qt.SortOrder.AscendingOrder
                if self._table_sort_order == Qt.SortOrder.DescendingOrder
                else Qt.SortOrder.DescendingOrder
            )
        else:
            # Default highest-priority / longest-bout / seen-first for Cols 0, 3, 4; A-Z for others
            order = (
                Qt.SortOrder.DescendingOrder if col in (0, 3, 4) else Qt.SortOrder.AscendingOrder
            )
        self._table_sort_col = col
        self._table_sort_order = order

        hdr = self.table.horizontalHeader()
        hdr.setSortIndicatorShown(True)
        hdr.setSortIndicator(col, order)

        prev_b_idx = self._selected_bout_idx
        self.table.blockSignals(True)
        self._suppress_auto_seek = True
        try:
            self.table.sortItems(col, order)
            if prev_b_idx is not None:
                new_row = self._find_table_row_for_bout(prev_b_idx)
                if new_row is not None:
                    self._select_and_scroll_row(self.table, new_row)
        finally:
            self._suppress_auto_seek = False
            self.table.blockSignals(False)
        sel_rows = tuple(sorted({it.row() for it in self.table.selectedItems()}))
        self._last_table_multi_sel_rows = sel_rows if len(sel_rows) >= 2 else ()
        self._last_table_multi_sel_count = len(self._last_table_multi_sel_rows)
        self._refresh_active_filter_chips()

    def _populate_table(
        self,
        *_: Any,
        auto_fallback_if_clean: bool = False,
        redraw_scatter_on_change: bool = True,
        preserve_none_selection: bool = False,
    ) -> None:
        if self._report is None:
            self.table.setRowCount(0)
            return

        if self._lasso_selected_indices:
            eligible_set = set(self._mode_eligible_indices())
            n_act = sum(1 for gi in self._lasso_selected_indices if gi in eligible_set)
            if n_act == 0:
                self._clear_custom_selection_state()
        self._last_table_multi_sel_count = 0
        self._last_table_multi_sel_rows = ()
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.blockSignals(False)
        self._refresh_active_filter_chips()

        self._update_queue_filter_counts()
        indices = self._filtered_bout_indices()

        # If Audit Labels has 0 flagged issues on initial load, fall back to All Bouts automatically
        if (
            auto_fallback_if_clean
            and not indices
            and self._queue_filter == "needs_review"
            and not self.search_input.text().strip()
            and self._mode_eligible_indices()
        ):
            self._set_queue_filter("all", redraw=False)
            self._refresh_category_filter_buttons()
            indices = self._filtered_bout_indices()

        records = self._report.feature_matrix.records
        cmap = self._behavior_color_hex_map()

        prev_b_idx = self._selected_bout_idx
        hdr = self.table.horizontalHeader()
        auto_cols = (0, 1, 3, 4)
        self.table.blockSignals(True)
        self.table.setUpdatesEnabled(False)
        try:
            for c_i in auto_cols:
                hdr.setSectionResizeMode(c_i, QtWidgets.QHeaderView.ResizeMode.Interactive)
            self.table.setRowCount(0)
            self.table.setRowCount(len(indices))

            for row_idx, b_idx in enumerate(indices):
                self._populate_table_row(row_idx, b_idx, records=records, cmap=cmap)

            if self._table_sort_col is not None and len(indices) > 1:
                hdr.setSortIndicatorShown(True)
                hdr.setSortIndicator(self._table_sort_col, self._table_sort_order)
                self.table.sortItems(self._table_sort_col, self._table_sort_order)

            for c_i in auto_cols:
                self.table.resizeColumnToContents(c_i)

            reselect_row = 0
            if prev_b_idx is not None and len(indices) > 0:
                found_row = self._find_table_row_for_bout(prev_b_idx)
                if found_row is not None:
                    reselect_row = found_row
        finally:
            self.table.setUpdatesEnabled(True)
            self.table.blockSignals(False)

        if len(indices) > 0:
            if preserve_none_selection and prev_b_idx is None:
                self.table.blockSignals(True)
                self.table.clearSelection()
                self.table.setCurrentCell(-1, -1)
                self.table.blockSignals(False)
                self._selected_bout_idx = None
                self._pending_click_already_sought_row = None
                self._scrubbed_frame = None
                self._update_empty_card_state()
                if redraw_scatter_on_change:
                    self._draw_scatter()
            else:
                self._suppress_auto_seek = True
                try:
                    self._select_and_scroll_row(self.table, reselect_row)
                finally:
                    self._suppress_auto_seek = False
                sel_item = self.table.item(reselect_row, 0)
                self._selected_bout_idx = (
                    int(sel_item.data(Qt.ItemDataRole.UserRole))
                    if sel_item is not None
                    else indices[0]
                )
                self._pending_click_already_sought_row = None
                self._scrubbed_frame = None
                self._update_inspector_card()
                if redraw_scatter_on_change:
                    self._draw_scatter()
        else:
            self._selected_bout_idx = None
            self._update_empty_card_state()
            if redraw_scatter_on_change:
                self._draw_scatter()

    # ------------------------------------------------------------------
    # Selection, Playback & Frame Scrubbing
    # ------------------------------------------------------------------
    def _is_main_window_on_bout_track(self, rec: BoutRecord) -> bool:
        if self._central_widget is None:
            return False
        loaded_name = self._loaded_video_name()
        if loaded_name is None or loaded_name != Path(rec.video).name:
            return False
        controls = self._cw_controls()
        curr_ident = (
            getattr(controls, "current_identity_index", None) if controls is not None else None
        )
        return isinstance(curr_ident, int | np.integer) and int(curr_ident) == int(rec.identity)

    def _clear_pending_click_if_released(self) -> None:
        if self._pending_click_already_sought_row is None or self._is_closing:
            return
        if not (QtWidgets.QApplication.mouseButtons() & Qt.MouseButton.LeftButton):
            self._pending_click_already_sought_row = None
        else:
            QtCore.QTimer.singleShot(50, self, self._clear_pending_click_if_released)

    def _clear_table_mouse_press_state(self) -> None:
        if self._is_closing:
            return
        self._table_mouse_press_col = None
        self._table_mouse_press_btn = None

    def _resolve_bout_index(self, rec: BoutRecord) -> int | None:
        if self._report is None:
            return None
        for idx, cand in enumerate(self._report.feature_matrix.records):
            if cand.bout_id == rec.bout_id:
                return idx
        return None

    def _mark_bout_auto_examined(self, b_idx: int) -> bool:
        """Automatically mark `b_idx` as persistently Examined when viewed in the JABS GUI (`< 2 ms`)."""
        if (
            self._report is None
            or self._central_widget is None
            or self._is_closing
            or not self.auto_mark_viewed_action.isChecked()
        ):
            return False
        records = self._report.feature_matrix.records
        if not (0 <= b_idx < len(records)):
            return False
        rec = records[b_idx]
        if rec.bout_id in self._reviewed_bout_ids or rec.bout_id in self._deleted_bout_ids:
            return False

        was_in_active_queue = (
            self._queue_filter == "needs_review" and self._bout_needs_review(b_idx)
        ) or (self._queue_filter == "label_edges" and self._bout_is_label_halo(b_idx))
        self._ensure_origin_snapshot(rec)
        self._reviewed_bout_ids.add(rec.bout_id)
        self._examined_only_bout_ids.add(rec.bout_id)
        if was_in_active_queue:
            self._pinned_needs_review_bout_ids.add(rec.bout_id)
        note = "✓ Examined (viewed in JABS)"
        self._saved_notes_by_bout[rec.bout_id] = note
        self._examined_store.mark(rec, action="examined", note=note)

        self._update_queue_filter_counts()
        self._update_table_rows_in_place([b_idx])
        if self._selected_bout_idx == b_idx:
            self._update_inspector_card(sync_mc_target=False, redraw_plot=False)
        self._schedule_scatter_redraw()
        return True

    def _on_external_search_hit_loaded(self, hit: SearchHit) -> None:
        """Auto-mark matching bout or video Seen when user steps in JABS Search Bar."""
        if (
            self._ignoring_self_seek_signal
            or self._is_closing
            or not self.auto_mark_viewed_action.isChecked()
            or hit is None
        ):
            return
        if self._mode == "videos":
            hit_file = getattr(hit, "file", None)
            if isinstance(hit_file, str | Path):
                hit_base = Path(hit_file).name
                if hit_base:
                    is_selected = bool(
                        self._selected_video_name
                        and Path(self._selected_video_name).name == hit_base
                    )
                    self._mark_video_seen(hit_base, pin_if_todo=is_selected)
                    if self._video_unseen_only and not is_selected:
                        self._remove_video_rows_from_table({hit_base}, advance_if_selected=True)
            return
        if self._report is None:
            return
        try:
            hit_vid = Path(hit.file).name
            hit_ident = int(hit.identity)
            hit_s = int(hit.start_frame)
            hit_e = int(hit.end_frame)
        except (TypeError, ValueError):
            return
        if hit_e < hit_s:
            hit_s, hit_e = hit_e, hit_s

        best_idx: int | None = None
        best_iou = 0.0
        for b_idx, rec in enumerate(self._report.feature_matrix.records):
            if rec.bout_id in self._deleted_bout_ids:
                continue
            if Path(rec.video).name != hit_vid or int(rec.identity) != hit_ident:
                continue
            if int(rec.start_frame) == hit_s and int(rec.end_frame) == hit_e:
                best_idx = b_idx
                break
            ov = min(int(rec.end_frame), hit_e) - max(int(rec.start_frame), hit_s) + 1
            if ov <= 0:
                continue
            union = max(int(rec.end_frame), hit_e) - min(int(rec.start_frame), hit_s) + 1
            iou = ov / max(1, union)
            if iou >= 0.50 and iou > best_iou:
                best_iou = iou
                best_idx = b_idx
        if best_idx is not None:
            self._mark_bout_auto_examined(best_idx)

    @staticmethod
    def _select_and_scroll_row(tbl: QtWidgets.QTableWidget, row: int) -> None:
        """Select `row` in `tbl` and ensure its first cell is scrolled into view."""
        if row < 0 or row >= tbl.rowCount():
            return
        tbl.selectRow(row)
        it = tbl.item(row, 0)
        if it is not None:
            tbl.scrollToItem(it, QtWidgets.QAbstractItemView.ScrollHint.EnsureVisible)

    def _emit_external_bout_focus(self, b_idx: int) -> None:
        """Emit ``bout_focus_changed`` for companion windows unless suppressed."""
        if (
            self._suppress_external_bout_signal
            or self._report is None
            or not (0 <= b_idx < len(self._report.feature_matrix.records))
        ):
            return
        sel_rec = self._report.feature_matrix.records[b_idx]
        self.bout_focus_changed.emit(
            sel_rec.video,
            int(sel_rec.identity),
            int(sel_rec.start_frame),
            int(sel_rec.end_frame),
        )

    def select_bout_by_location(
        self,
        video: str,
        identity: int,
        start_frame: int,
        end_frame: int,
        *,
        bring_to_front: bool = False,
    ) -> bool:
        """Select and scroll to the bout matching ``(video, identity, start_frame, end_frame)``.

        Args:
            video: Video filename or path.
            identity: Zero-based animal identity index.
            start_frame: Inclusive start frame index.
            end_frame: Inclusive end frame index.
            bring_to_front: When ``True``, show and raise the BALE dialog.

        Returns:
            ``True`` if a matching row is visible and selected, else ``False``.
        """
        if self._is_closing:
            return False
        if self._report is None:
            self._reselect_bout_key_on_finish = (
                video,
                int(identity),
                int(start_frame),
                int(end_frame),
            )
            if bring_to_front:
                self.show()
                if self.isMinimized():
                    self.showNormal()
                self.raise_()
                self.activateWindow()
            return True
        target_name = Path(video).name
        recs = self._report.feature_matrix.records
        exact_row: int | None = None
        overlap_row: int | None = None
        for row in range(self.table.rowCount()):
            it = self.table.item(row, 0)
            if it is None:
                continue
            b_idx = it.data(Qt.ItemDataRole.UserRole)
            if not isinstance(b_idx, int) or not (0 <= b_idx < len(recs)):
                continue
            rec = recs[b_idx]
            if Path(rec.video).name != target_name or int(rec.identity) != int(identity):
                continue
            if int(rec.start_frame) == int(start_frame) and int(rec.end_frame) == int(end_frame):
                exact_row = row
                break
            if (
                overlap_row is None
                and int(rec.start_frame) <= int(end_frame)
                and int(rec.end_frame) >= int(start_frame)
            ):
                overlap_row = row

        matched_row = exact_row if exact_row is not None else overlap_row
        if matched_row is None:
            return False
        prev_ext = self._suppress_external_bout_signal
        prev_seek = self._suppress_auto_seek
        self._suppress_external_bout_signal = True
        self._suppress_auto_seek = True
        try:
            self._select_and_scroll_row(self.table, matched_row)
        finally:
            self._suppress_auto_seek = prev_seek
            self._suppress_external_bout_signal = prev_ext
        if bring_to_front:
            self.show()
            if self.isMinimized():
                self.showNormal()
            self.raise_()
            self.activateWindow()
        return True

    def _sync_selected_bout_to_main_window_if_enabled(
        self, *, force_explicit: bool = False
    ) -> None:
        if self._mode == "videos":
            self._on_video_open_clicked()
            return
        if (
            self._report is not None
            and self._selected_bout_idx is not None
            and 0 <= self._selected_bout_idx < len(self._report.feature_matrix.records)
            and (force_explicit or self.auto_seek_action.isChecked())
            and not self._suppress_auto_seek
        ):
            self._seek_bout_in_main_window(
                self._report.feature_matrix.records[self._selected_bout_idx],
                b_idx=self._selected_bout_idx,
                bring_to_front=True,
            )

    def _selected_table_bout_indices(self) -> list[int]:
        """Return ordered, non-deleted bout indices currently highlighted in `self.table`."""
        if self._report is None or self._mode == "videos":
            return []
        sel = self.table.selectedItems()
        if not sel:
            return []
        records = self._report.feature_matrix.records
        sel_rows = sorted({it.row() for it in sel})
        out: list[int] = []
        seen: set[int] = set()
        for r in sel_rows:
            it = self.table.item(r, 0)
            if it is None:
                continue
            raw_idx = it.data(Qt.ItemDataRole.UserRole)
            if raw_idx is None:
                continue
            b_idx = int(raw_idx)
            if (
                0 <= b_idx < len(records)
                and b_idx not in seen
                and records[b_idx].bout_id not in self._deleted_bout_ids
            ):
                seen.add(b_idx)
                out.append(b_idx)
        return out

    def _clear_table_multi_selection(self) -> None:
        """Collapse multi-row table highlight back to the active working bout."""
        self._last_table_multi_sel_count = 0
        self._last_table_multi_sel_rows = ()
        row_cur = (
            self._find_table_row_for_bout(self._selected_bout_idx)
            if self._selected_bout_idx is not None
            else None
        )
        prev_sup = self._suppress_auto_seek
        self._suppress_auto_seek = True
        self.table.blockSignals(True)
        try:
            self.table.clearSelection()
            if row_cur is not None:
                self.table.selectRow(row_cur)
        finally:
            self.table.blockSignals(False)
            self._suppress_auto_seek = prev_sup
        self._refresh_active_filter_chips()

    def _resolve_batch_target_bouts(
        self, *, prefer_visible_fallback: bool = False
    ) -> tuple[list[int], str]:
        """Resolve active multi-bout targets from table rows, lasso/cohort, or visible rows."""
        if self._report is None or self._mode == "videos":
            return [], ""
        records = self._report.feature_matrix.records
        table_sel = self._selected_table_bout_indices()
        if len(table_sel) >= 2:
            return table_sel, f"{len(table_sel)} Highlighted Table Rows"
        if self._lasso_selected_indices:
            active_set = [
                gi
                for gi in self._filtered_bout_indices()
                if records[gi].bout_id not in self._deleted_bout_ids
            ]
            if not active_set:
                return [], ""
            base_lbl = self._custom_selection_label or "Selected Bouts"
            active_cohort = (
                self._selected_cohort_filters
                if self._selected_cohort_filters is not None
                else {"selected"}
            )
            has_narrowing = bool(
                self._selected_class_filters
                or self._selected_state_filters
                or self._selected_tag_filters
                or self.search_input.text().strip()
            )
            if active_cohort == {"unselected"}:
                lbl = f"Unselected Cohort ({len(active_set)})"
            elif active_cohort != {"selected"}:
                lbl = f"Filtered Bouts ({len(active_set)})"
            elif has_narrowing and len(active_set) < len(self._lasso_selected_indices):
                lbl = f"{base_lbl} (Filtered)"
            else:
                lbl = base_lbl
            return active_set, lbl
        if prefer_visible_fallback:
            visible = [
                gi
                for gi in self._filtered_bout_indices()
                if records[gi].bout_id not in self._deleted_bout_ids
            ]
            if len(visible) >= 2:
                return visible, "Visible Filtered Bouts"
        return [], ""

    def _target_behavior_label(self) -> str:
        """Return active target behavior name for positive bout labeling."""
        if self._report is None:
            return ""
        data = self.target_pos_combo.currentData()
        if data:
            return str(data)
        return self._report.behavior

    def _batch_negative_label(self, beh: str) -> str:
        """Return display label for batch Not-Behavior edits in Binary or Multi-Class mode."""
        if self._report is not None and self._report.is_multiclass:
            return "None (Not-Behavior)"
        return f"Not-{beh}"

    def _populate_batch_actions_menu(
        self,
        menu: QtWidgets.QMenu,
        target_indices: Sequence[int],
        source_label: str,
    ) -> None:
        """Populate safeguarded batch label/clear actions onto `menu`."""
        n_sel = len(target_indices)
        beh = self._target_behavior_label() or "Behavior"
        neg_beh = self._batch_negative_label(beh)
        idxs = list(target_indices)

        act_pos = menu.addAction(f"Mark Selected ({n_sel}) as {beh}...")
        act_pos.setToolTip(
            f"Opens confirmation to mark {n_sel} bouts ({source_label}) as {beh}. "
            "Existing manual labels are skipped by default."
        )
        act_pos.triggered.connect(
            lambda _c=False, t=idxs, s=source_label: self._prompt_and_apply_batch_label(
                t, "set_behavior", source_label=s
            )
        )

        act_neg = menu.addAction(f"Mark Selected ({n_sel}) as {neg_beh}...")
        act_neg.setToolTip(
            f"Opens confirmation to mark {n_sel} bouts ({source_label}) as {neg_beh}. "
            "Existing manual labels are skipped by default."
        )
        act_neg.triggered.connect(
            lambda _c=False, t=idxs, s=source_label: self._prompt_and_apply_batch_label(
                t, "set_not_behavior", source_label=s
            )
        )

        act_clr = menu.addAction(f"Remove Manual Labels ({n_sel})...")
        act_clr.setToolTip(
            f"Opens confirmation to remove manual labels among {n_sel} bouts ({source_label}). "
            "Requires explicit confirmation."
        )
        act_clr.triggered.connect(
            lambda _c=False, t=idxs, s=source_label: self._prompt_and_apply_batch_label(
                t, "clear_label", source_label=s
            )
        )

    def _refresh_more_batch_menu(self) -> None:
        """Update `More -> Batch Label` labels and availability before menu display."""
        targets, source_lbl = self._resolve_batch_target_bouts(prefer_visible_fallback=True)
        n_tgt = len(targets)
        beh = self._target_behavior_label() or "Behavior"
        neg_beh = self._batch_negative_label(beh)
        has_targets = n_tgt >= 2 or (n_tgt >= 1 and bool(self._lasso_selected_indices))
        self.batch_label_menu.setEnabled(has_targets)
        if has_targets:
            self.batch_label_menu.menuAction().setText(f"Batch Label {n_tgt} Bouts ({source_lbl})")
            self.batch_mark_pos_action.setText(f"Mark {n_tgt} as {beh}...")
            self.batch_mark_neg_action.setText(f"Mark {n_tgt} as {neg_beh}...")
            self.batch_clear_action.setText(f"Remove Manual Labels ({n_tgt})...")
        else:
            self.batch_label_menu.menuAction().setText("Batch Label Selected / Visible")
            self.batch_mark_pos_action.setText("Mark as Behavior...")
            self.batch_mark_neg_action.setText("Mark as Not-Behavior...")
            self.batch_clear_action.setText("Remove Manual Labels...")

    def _trigger_batch_from_menu(self, action: BatchEditAction) -> None:
        """Launch safeguarded batch labeling from `More -> Batch Label`."""
        targets, source_lbl = self._resolve_batch_target_bouts(prefer_visible_fallback=True)
        if not targets:
            return
        self._prompt_and_apply_batch_label(targets, action, source_label=source_lbl)

    def _on_table_selection_changed(self) -> None:
        if self._report is None:
            return
        sel = self.table.selectedItems()
        if not sel:
            if self._last_table_multi_sel_count > 0 or self._last_table_multi_sel_rows:
                self._last_table_multi_sel_count = 0
                self._last_table_multi_sel_rows = ()
                self._refresh_active_filter_chips()
            return
        self._cancel_pending_auto_advance()
        sel_rows = sorted({it.row() for it in sel})
        cur_row = self.table.currentRow()
        row = cur_row if cur_row in sel_rows else sel_rows[0]
        sel_key = tuple(sel_rows) if len(sel_rows) >= 2 else ()
        if len(sel_rows) >= 2:
            self._pending_bring_main_window_to_front = False
        if sel_key != self._last_table_multi_sel_rows:
            self._last_table_multi_sel_rows = sel_key
            self._last_table_multi_sel_count = len(sel_key)
            self._refresh_active_filter_chips()
        id_item = self.table.item(row, 0)
        if id_item is None:
            return
        b_idx = int(id_item.data(Qt.ItemDataRole.UserRole))
        self._selected_bout_idx = b_idx
        self._scrubbed_frame = None
        self._update_bout_scatter_selection_ring()
        self._update_inspector_card()
        self._emit_external_bout_focus(b_idx)
        skip_seek_for_click = (
            self._table_mouse_press_col == 4
            or self._table_mouse_press_btn == Qt.MouseButton.RightButton
            or len(sel_rows) >= 2
        )
        if (
            self.auto_seek_action.isChecked()
            and not self._suppress_auto_seek
            and not skip_seek_for_click
        ):
            from_left_click = self._table_mouse_press_btn == Qt.MouseButton.LeftButton
            self._pending_click_already_sought_row = row
            QtCore.QTimer.singleShot(0, self, self._clear_pending_click_if_released)
            rec = self._report.feature_matrix.records[b_idx]
            self._seek_bout_in_main_window(
                rec, b_idx=b_idx, mark_viewed=False, bring_to_front=from_left_click
            )
        else:
            self._pending_click_already_sought_row = None

    def _on_table_cell_clicked(self, row: int, col: int) -> None:
        """Sync JABS Player on row click, or toggle Seen directly when clicking Col 4 (`Seen`)."""
        self._clear_table_mouse_press_state()
        if self._report is None:
            return
        id_item = self.table.item(row, 0)
        if id_item is None:
            return
        b_idx = int(id_item.data(Qt.ItemDataRole.UserRole))
        if col == 4:
            self._pending_click_already_sought_row = None
            self._selected_bout_idx = b_idx
            self._toggle_bout_examined(b_idx)
            return
        if len(self._selected_table_bout_indices()) >= 2:
            self._pending_bring_main_window_to_front = False
            self._pending_click_already_sought_row = None
            return
        if self._pending_click_already_sought_row == row:
            self._pending_click_already_sought_row = None
            if self.auto_seek_action.isChecked():
                self._request_bring_main_window_to_front()
            return
        self._pending_click_already_sought_row = None
        self._selected_bout_idx = b_idx
        self._scrubbed_frame = None
        self._update_bout_scatter_selection_ring()
        self._update_inspector_card()
        self._emit_external_bout_focus(b_idx)
        if self.auto_seek_action.isChecked():
            rec = self._report.feature_matrix.records[b_idx]
            self._seek_bout_in_main_window(
                rec, b_idx=b_idx, mark_viewed=False, bring_to_front=True
            )

    def _bring_main_window_to_front(self) -> None:
        """Raise and activate the main JABS window so the sought bout is immediately visible."""
        if (
            self._is_closing
            or self._central_widget is None
            or not self.bring_jabs_to_front_action.isChecked()
        ):
            return
        win_fn = getattr(self._central_widget, "window", None)
        win = win_fn() if callable(win_fn) else None
        if not isinstance(win, QtWidgets.QWidget) or win is self:
            return
        if win.isMinimized():
            win.showNormal()
        elif not win.isVisible():
            win.show()
        win.raise_()
        win.activateWindow()

    def _request_bring_main_window_to_front(self) -> None:
        """Queue raising the main JABS window once the current mouse press finishes releasing."""
        if (
            self._is_closing
            or self._central_widget is None
            or not self.bring_jabs_to_front_action.isChecked()
        ):
            return
        self._pending_bring_main_window_to_front = True
        QtCore.QTimer.singleShot(0, self, self._flush_bring_main_window_to_front)

    def _flush_bring_main_window_to_front(self) -> None:
        """Raise the main JABS window after any held left-mouse press finishes releasing."""
        if not self._pending_bring_main_window_to_front or self._is_closing:
            return
        if self._last_table_multi_sel_count >= 2 or len(self._selected_table_bout_indices()) >= 2:
            self._pending_bring_main_window_to_front = False
            return
        if QtWidgets.QApplication.mouseButtons() & Qt.MouseButton.LeftButton:
            QtCore.QTimer.singleShot(25, self, self._flush_bring_main_window_to_front)
            return
        self._pending_bring_main_window_to_front = False
        self._bring_main_window_to_front()

    def _seek_bout_in_main_window(
        self,
        rec: BoutRecord,
        *,
        select_span: bool = True,
        mark_viewed: bool = True,
        b_idx: int | None = None,
        bring_to_front: bool = False,
    ) -> None:
        if self._central_widget is None or self._report is None:
            return
        self._bout_seek_epoch += 1
        beh_target = self._bout_display_behavior(rec)
        self._ignoring_self_seek_signal = True
        try:
            self._central_widget.seek_to_bout(
                rec.video,
                rec.identity,
                rec.start_frame,
                rec.end_frame if select_span else None,
                beh_target,
                select_span=select_span,
            )
        finally:
            self._ignoring_self_seek_signal = False
        self._snapshot_live_annotation_count()
        if mark_viewed:
            resolved_idx = b_idx if b_idx is not None else self._resolve_bout_index(rec)
            if resolved_idx is not None:
                self._mark_bout_auto_examined(resolved_idx)
        if bring_to_front:
            self._request_bring_main_window_to_front()

    def _on_play_clip_clicked(self) -> None:
        if self._mode == "videos":
            self._on_video_play_focal_clicked()
            return
        if self._report is None or self._selected_bout_idx is None or self._central_widget is None:
            return
        b_idx = self._selected_bout_idx
        rec = self._report.feature_matrix.records[b_idx]
        beh = self._bout_display_behavior(rec)
        if hasattr(self._central_widget, "play_bout_clip"):
            self._ignoring_self_seek_signal = True
            try:
                self._central_widget.play_bout_clip(
                    rec.video,
                    rec.identity,
                    rec.start_frame,
                    rec.end_frame,
                    beh,
                    context_frames=10,
                )
            finally:
                self._ignoring_self_seek_signal = False
            self._mark_bout_auto_examined(b_idx)
            self._request_bring_main_window_to_front()
        else:
            self._seek_bout_in_main_window(rec, b_idx=b_idx, bring_to_front=True)

    def _on_prob_curve_frame_clicked(self, x_frame: float) -> None:
        y_val = self.insp_canvas._last_click_y
        self.insp_canvas._last_click_y = None
        if self._mode == "videos":
            self._on_video_timeline_frame_clicked(x_frame, y_val=y_val)
            return
        if (
            self._report is None
            or self._selected_bout_idx is None
            or self._inspector_view != "prob"
        ):
            return
        b_idx = self._selected_bout_idx
        rec = self._report.feature_matrix.records[b_idx]
        target_f = max(rec.start_frame, min(round(x_frame), rec.end_frame))
        self._scrubbed_frame = target_f
        if self._central_widget is not None:
            # Ensure right video, animal identity, and behavior are active first, then scrub exact frame
            expected_beh = self._bout_display_behavior(rec)
            loaded_name = self._loaded_video_name()
            controls = self._cw_controls()
            curr_ident = (
                getattr(controls, "current_identity_index", None) if controls is not None else None
            )
            curr_beh = getattr(self._central_widget, "behavior", None)
            ident_mismatch = isinstance(curr_ident, int | np.integer) and int(curr_ident) != int(
                rec.identity
            )
            beh_mismatch = (
                bool(expected_beh) and isinstance(curr_beh, str) and curr_beh != expected_beh
            )
            if (
                loaded_name is None
                or loaded_name != Path(rec.video).name
                or ident_mismatch
                or beh_mismatch
            ):
                self._seek_bout_in_main_window(rec, b_idx=b_idx)
            if hasattr(self._central_widget, "seek_to_frame_only"):
                self._central_widget.seek_to_frame_only(target_f)
            self._mark_bout_auto_examined(b_idx)
            self._request_bring_main_window_to_front()
        elif self.auto_mark_viewed_action.isChecked():
            self._mark_bout_auto_examined(b_idx)
        self._draw_inspector_plot()

    # ------------------------------------------------------------------
    # 2D Scatter Rendering & Selected Bout Triage Card
    # ------------------------------------------------------------------
    def _current_2d_coords(self) -> tuple[np.ndarray, str, str]:
        assert self._report is not None
        if self._proj_method == "spatial" and self._report.spatial is not None:
            sp = self._report.spatial
            unit_lbl = "normalized" if sp.normalized else "px"
            return sp.coords_xy, f"Arena X ({unit_lbl})", f"Arena Y ({unit_lbl})"
        emb = self._report.embedding
        if self._proj_method == "tsne" and emb.coords_tsne_2d is not None:
            return emb.coords_tsne_2d, "t-SNE 1", "t-SNE 2"
        if self._proj_method == "mds" and emb.coords_mds_2d is not None:
            return emb.coords_mds_2d, "MDS 1 (RF Proximity)", "MDS 2 (RF Proximity)"
        if self._report.space == "rf_proximity":
            return (
                emb.coords_pca_2d,
                "MDS 1 (RF Proximity)",
                "MDS 2 (RF Proximity)",
            )
        ev1, ev2 = emb.pca_explained_variance_ratio
        return (
            emb.coords_pca_2d,
            f"PC1 ({ev1 * 100:.1f}% var)",
            f"PC2 ({ev2 * 100:.1f}% var)",
        )

    def _update_bout_scatter_selection_ring(self) -> None:
        """Move the selected-bout highlight ring in O(1) without rebuilding the scatter plot."""
        if (
            self._bout_scatter_sel_artist is None
            or self._bout_scatter_vis_coords is None
            or not self._bout_scatter_vis_map
        ):
            self._draw_scatter()
            return
        b_idx = self._selected_bout_idx
        loc = self._bout_scatter_vis_map.get(int(b_idx)) if b_idx is not None else None
        if loc is not None and 0 <= loc < len(self._bout_scatter_vis_coords):
            pt = self._bout_scatter_vis_coords[loc]
            self._bout_scatter_sel_artist.set_offsets(
                np.array([[float(pt[0]), float(pt[1])]], dtype=np.float64)
            )
            self._bout_scatter_sel_artist.set_visible(True)
        else:
            self._bout_scatter_sel_artist.set_offsets(np.empty((0, 2), dtype=np.float64))
            self._bout_scatter_sel_artist.set_visible(False)
        self.scatter_canvas.draw_idle()

    def _redraw_scatter_and_inspector(self) -> None:
        """Redraw the active scatter plot and inspector card for bout or video mode."""
        if self._mode == "videos":
            self._draw_video_scatter()
            self._update_video_inspector_card()
            return
        if self._report is None:
            return
        self._draw_scatter()
        self._update_inspector_card()

    def _current_scatter_fig_width_in(self) -> float:
        """Return the active 2D scatter canvas width in inches for legend wrapping."""
        base_dpi = max(1.0, float(self.scatter_fig.dpi or 100.0))
        w_px = int(self.scatter_canvas.width())
        if w_px >= 80:
            return float(w_px) / base_dpi
        return float(self.scatter_fig.get_figwidth())

    def _on_scatter_before_layout(self, fig_w_in: float) -> None:
        """Reflow the outside top map legend to fit `fig_w_in` before constrained layout runs."""
        if not self._scatter_outside_legend_active:
            return
        show_legend = bool(self._show_map_legend)
        _place_outside_top_legend(
            self.scatter_ax,
            self._scatter_legend_title,
            fig_w_in,
            title_fontsize=self._scatter_legend_title_fontsize,
            visible=show_legend,
        )

    def _current_insp_fig_width_in(self) -> float:
        """Return the active inspection canvas width in logical inches for legend wrapping.

        Returns:
            Canvas width in inches at the base 100 DPI logical scale.
        """
        w_px = int(self.insp_canvas.width())
        if w_px >= 80:
            return float(w_px) / 100.0
        return float(self.insp_fig.get_figwidth())

    def _on_insp_before_layout(self, fig_w_in: float) -> None:
        """Reflow the Videos-mode ethogram legend to match `fig_w_in` before tight layout runs.

        Args:
            fig_w_in: Current inspection canvas width in logical inches.
        """
        if self._insp_video_legend_active:
            _apply_video_timeline_xlabel(
                self.insp_ax,
                self._insp_video_max_frame,
                fig_w_in,
                fps=self._insp_video_fps,
            )
            pad_px, leg_rows = _place_video_timeline_legend(self.insp_ax, fig_w_in)
            self.insp_canvas.set_top_pad_px(pad_px)
            target_h = _video_ethogram_target_height(self._insp_video_n_animals, leg_rows)
            if self.insp_canvas.maximumHeight() != target_h:
                self.insp_canvas.setMaximumHeight(target_h)
        else:
            self.insp_canvas.set_top_pad_px(0.0)

    def _on_show_map_legend_toggled(self, checked: bool) -> None:
        """Toggle visibility of the outside 2D scatter map legend without resetting zoom."""
        want = bool(checked)
        self._show_map_legend = want
        self.map_legend_toggle_btn.blockSignals(True)
        self.map_legend_toggle_btn.setChecked(want)
        self.map_legend_toggle_btn.blockSignals(False)
        self.show_map_legend_action.blockSignals(True)
        self.show_map_legend_action.setChecked(want)
        self.show_map_legend_action.blockSignals(False)
        if self._scatter_outside_legend_active:
            _place_outside_top_legend(
                self.scatter_ax,
                self._scatter_legend_title,
                self._current_scatter_fig_width_in(),
                title_fontsize=self._scatter_legend_title_fontsize,
                visible=want,
            )
            self.scatter_canvas.mark_layout_dirty()
            self.scatter_canvas.draw_idle()
        else:
            self._draw_scatter()

    def _draw_scatter(self) -> None:
        """Render the 2D scatter map inside BALE's scoped Matplotlib typography context."""
        with matplotlib.rc_context(BALE_MPL_RC):
            self._draw_scatter_impl()

    def _draw_scatter_impl(self) -> None:
        """Render the 2D bout scatter projection or cage map onto `scatter_ax`."""
        if self._mode == "videos":
            self._draw_video_scatter()
            return
        if self._report is None:
            return
        self._bout_scatter_sel_artist = None
        self._bout_scatter_vis_coords = None
        self._bout_scatter_vis_map = {}
        self.scatter_fig.patch.set_facecolor(STONE_BG)
        ax = self.scatter_ax
        ax.clear()
        ax.set_facecolor(STONE_BG)

        records = self._report.feature_matrix.records
        is_spatial = self._proj_method == "spatial"
        if is_spatial and self._report.spatial is None:
            if not records:
                is_spatial = False
            elif self._spatial_worker is None:
                self._proj_method = self._last_feature_proj
                self._sync_projection_controls()
                is_spatial = False
            else:
                self._scatter_outside_legend_active = False
                ax.set_aspect("auto", adjustable="box")
                ax.text(
                    0.5,
                    0.5,
                    "Mapping bout arena locations…",
                    ha="center",
                    va="center",
                    fontsize=11.5,
                    color="#475569",
                    transform=ax.transAxes,
                )
                self.scatter_canvas.set_pick_points(None)
                self.scatter_canvas.mark_layout_dirty()
                self.scatter_canvas.draw_idle()
                return

        if is_spatial:
            sp = self._report.spatial
            assert sp is not None
            w_bound = float(sp.frame_width or 1.0)
            h_bound = float(sp.frame_height or 1.0)
            if sp.reference_frame_gray is not None and not sp.normalized:
                ax.imshow(
                    sp.reference_frame_gray,
                    cmap="gray",
                    vmin=0,
                    vmax=255,
                    alpha=0.72,
                    extent=(0.0, w_bound, h_bound, 0.0),
                    interpolation="bilinear",
                    zorder=0,
                )
            draw_arena_static_landmarks(ax, sp.static_objects)
        else:
            ax.set_aspect("auto", adjustable="box")

        base_eligible = self._mode_eligible_indices()
        vis_indices = self._scatter_plot_indices()
        backdrop_indices = self._scatter_backdrop_indices()
        all_coords, xlab, ylab = self._current_2d_coords()
        if is_spatial:
            base_eligible = [gi for gi in base_eligible if np.isfinite(all_coords[gi]).all()]
            vis_indices = [gi for gi in vis_indices if np.isfinite(all_coords[gi]).all()]
            backdrop_indices = [gi for gi in backdrop_indices if np.isfinite(all_coords[gi]).all()]

        if not vis_indices:
            self._scatter_outside_legend_active = False
            if is_spatial:
                sp = self._report.spatial
                assert sp is not None
                w_bound = float(sp.frame_width or 1.0)
                h_bound = float(sp.frame_height or 1.0)
                ax.set_xlim(0.0, w_bound)
                ax.set_ylim(h_bound, 0.0)
                ax.set_aspect("equal", adjustable="box")
                self._scatter_default_limits = ((0.0, w_bound), (h_bound, 0.0))
                if self._scatter_view_limits is not None:
                    ax.set_xlim(self._scatter_view_limits[0])
                    ax.set_ylim(self._scatter_view_limits[1])
                if base_eligible:
                    empty_msg = "No bouts match the active filter."
                else:
                    cache_notice = self._skipped_cache_notice(self._report)
                    if cache_notice:
                        scope_lbl = self._active_scope_label() or "this view"
                        empty_msg = f"No bouts loaded for {scope_lbl}.\n{cache_notice}."
                    else:
                        empty_msg = "No mappable arena pose coordinates for this view."
            else:
                if base_eligible:
                    bc = all_coords[np.asarray(base_eligible, dtype=np.int32)]
                    x_min, x_max = float(np.nanmin(bc[:, 0])), float(np.nanmax(bc[:, 0]))
                    y_min, y_max = float(np.nanmin(bc[:, 1])), float(np.nanmax(bc[:, 1]))
                    px = 0.05 * (x_max - x_min) if (x_max - x_min) > 1e-6 else 1.0
                    py = 0.05 * (y_max - y_min) if (y_max - y_min) > 1e-6 else 1.0
                    def_xlim = (x_min - px, x_max + px)
                    def_ylim = (y_min - py, y_max + py)
                    ax.set_xlim(def_xlim)
                    ax.set_ylim(def_ylim)
                    self._scatter_default_limits = (def_xlim, def_ylim)
                    if self._scatter_view_limits is not None:
                        ax.set_xlim(self._scatter_view_limits[0])
                        ax.set_ylim(self._scatter_view_limits[1])
                if self._mode == "predict" and not base_eligible:
                    scope_lbl = self._active_scope_label()
                    empty_msg = (
                        f"No predicted {scope_lbl} bouts to review.\n"
                        f"0 unannotated predicted bouts found for {scope_lbl} in jabs/predictions/*.h5."
                    )
                elif base_eligible:
                    empty_msg = "No bouts match the active filter."
                else:
                    cache_notice = self._skipped_cache_notice(self._report)
                    if cache_notice:
                        scope_lbl = self._active_scope_label() or "this view"
                        empty_msg = f"No bouts loaded for {scope_lbl}.\n{cache_notice}."
                    else:
                        empty_msg = "No bouts to display for this view."
            self._sync_zoom_reset_button()
            if is_spatial:
                ax.set_xlabel("")
                ax.set_ylabel("")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp_edge in ax.spines.values():
                    sp_edge.set_visible(False)
                ax.grid(False)
            else:
                ax.set_xlabel(xlab, fontsize=9.4, fontweight="regular", color=INK_SECONDARY)
                ax.set_ylabel(ylab, fontsize=9.4, fontweight="regular", color=INK_SECONDARY)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.spines["bottom"].set_color("#D6D2C9")
                ax.spines["left"].set_color("#D6D2C9")
                ax.tick_params(colors=INK_MUTED, labelsize=8.8)
                ax.grid(False)
            ax.text(
                0.5,
                0.5,
                empty_msg,
                ha="center",
                va="center",
                fontsize=11.0,
                color=INK_SECONDARY,
                bbox=(
                    {"boxstyle": "round,pad=0.3", "facecolor": "#FFFFFF", "alpha": 0.88}
                    if is_spatial
                    else None
                ),
                transform=ax.transAxes,
            )
            self.scatter_canvas.set_pick_points(None)
            self.scatter_canvas.mark_layout_dirty()
            self.scatter_canvas.draw_idle()
            return

        vis_arr = np.asarray(vis_indices, dtype=np.int32)
        coords = all_coords[vis_arr]
        self._bout_scatter_vis_coords = coords
        self._bout_scatter_vis_map = {int(gi): k for k, gi in enumerate(vis_indices)}
        diag = self._report.diagnostics
        emb = self._report.embedding
        color_by = self._effective_color_mode()
        beh_cmap = self._behavior_color_hex_map()

        if backdrop_indices:
            bg_arr = np.asarray(backdrop_indices, dtype=np.int32)
            bg_coords = all_coords[bg_arr]
            if color_by == "class":
                for cls_name in sorted({records[i].class_name for i in backdrop_indices}):
                    bg_loc = [
                        k
                        for k, gi in enumerate(backdrop_indices)
                        if records[gi].class_name == cls_name
                    ]
                    if bg_loc:
                        ax.scatter(
                            bg_coords[bg_loc, 0],
                            bg_coords[bg_loc, 1],
                            c=beh_cmap.get(cls_name, "#64748B"),
                            s=24,
                            alpha=0.16,
                            marker="o",
                            edgecolors="none",
                            zorder=1,
                            label=f"Labeled {cls_name} ({len(bg_loc)})",
                        )
            else:
                ax.scatter(
                    bg_coords[:, 0],
                    bg_coords[:, 1],
                    c="#94A3B8",
                    s=24,
                    alpha=0.16,
                    marker="o",
                    edgecolors="none",
                    zorder=1,
                    label=f"Labeled context ({len(backdrop_indices)})",
                )

        if color_by == "class":
            vis_classes = sorted({records[i].class_name for i in vis_indices})
            for cls_name in vis_classes:
                color = beh_cmap.get(cls_name, "#1E40AF")
                if self._mode == "predict":
                    unrev_local: list[int] = []
                    halo_local: list[int] = []
                    rev_local: list[int] = []
                    for k, gi in enumerate(vis_indices):
                        if records[gi].class_name != cls_name:
                            continue
                        state_key = self._bout_state_key(gi)
                        if state_key == "reviewed":
                            rev_local.append(k)
                        elif state_key == "label_edge":
                            halo_local.append(k)
                        else:
                            # "predicted" and "flagged" share the base Predicted diamond;
                            # flagged bouts also receive the crimson Flagged ring overlay below.
                            unrev_local.append(k)
                    if unrev_local:
                        ax.scatter(
                            coords[unrev_local, 0],
                            coords[unrev_local, 1],
                            c=color,
                            s=72,
                            alpha=0.92,
                            marker="D",
                            edgecolors="#0F172A",
                            linewidths=0.85,
                            zorder=4,
                            label=f"Predicted {cls_name} ({len(unrev_local)})",
                        )
                    if halo_local:
                        ax.scatter(
                            coords[halo_local, 0],
                            coords[halo_local, 1],
                            c="#7C3AED",
                            s=54,
                            alpha=0.76,
                            marker="^",
                            edgecolors="#4C1D95",
                            linewidths=0.75,
                            zorder=3.5,
                            label=f"Label Edge {cls_name} ({len(halo_local)})",
                        )
                    if rev_local:
                        ax.scatter(
                            coords[rev_local, 0],
                            coords[rev_local, 1],
                            c=color,
                            s=64,
                            alpha=0.88,
                            marker="D",
                            edgecolors="#15803D",
                            linewidths=1.35,
                            zorder=4,
                            label=f"Reviewed {cls_name} ({len(rev_local)})",
                        )
                else:
                    lab_local = [
                        k
                        for k, gi in enumerate(vis_indices)
                        if records[gi].class_name == cls_name and records[gi].source == "labeled"
                    ]
                    if lab_local:
                        ax.scatter(
                            coords[lab_local, 0],
                            coords[lab_local, 1],
                            c=color,
                            s=48,
                            alpha=0.78,
                            marker="o",
                            edgecolors="#FFFFFF",
                            linewidths=0.45,
                            label=f"{cls_name} ({len(lab_local)})",
                        )
        elif color_by == "cluster":
            pt_marker = "D" if self._mode == "predict" else "o"
            pt_edge = "#0F172A" if self._mode == "predict" else "#FFFFFF"
            pt_lw = 0.75 if self._mode == "predict" else 0.45
            pt_size = 64 if self._mode == "predict" else 50
            pt_z = 4 if self._mode == "predict" else 2
            for cid in sorted(set(emb.cluster_labels[vis_arr].tolist())):
                loc = np.flatnonzero(emb.cluster_labels[vis_arr] == cid)
                c = _CLUSTER_PALETTE[(cid - 1) % len(_CLUSTER_PALETTE)]
                ax.scatter(
                    coords[loc, 0],
                    coords[loc, 1],
                    c=c,
                    s=pt_size,
                    alpha=0.88 if self._mode == "predict" else 0.82,
                    marker=pt_marker,
                    edgecolors=pt_edge,
                    linewidths=pt_lw,
                    zorder=pt_z,
                    label=f"Group {cid} ({len(loc)})",
                )
        elif color_by == "identity":
            pt_marker = "D" if self._mode == "predict" else "o"
            pt_edge = "#0F172A" if self._mode == "predict" else "#FFFFFF"
            pt_lw = 0.75 if self._mode == "predict" else 0.4
            pt_size = 62 if self._mode == "predict" else 48
            pt_z = 4 if self._mode == "predict" else 2
            for ident in sorted({records[i].identity for i in vis_indices}):
                loc = [k for k, gi in enumerate(vis_indices) if records[gi].identity == ident]
                c = _CLUSTER_PALETTE[int(ident) % len(_CLUSTER_PALETTE)]
                sample_vid = records[vis_indices[loc[0]]].video
                anim_lbl = self._animal_display_text(sample_vid, ident)
                ax.scatter(
                    coords[loc, 0],
                    coords[loc, 1],
                    c=c,
                    s=pt_size,
                    alpha=0.88 if self._mode == "predict" else 0.80,
                    marker=pt_marker,
                    edgecolors=pt_edge,
                    linewidths=pt_lw,
                    zorder=pt_z,
                    label=f"{anim_lbl} ({len(loc)})",
                )
        elif color_by == "video":
            pt_marker = "D" if self._mode == "predict" else "o"
            pt_edge = "#0F172A" if self._mode == "predict" else "#FFFFFF"
            pt_lw = 0.75 if self._mode == "predict" else 0.4
            pt_size = 60 if self._mode == "predict" else 46
            pt_z = 4 if self._mode == "predict" else 2
            cage_for_loc = [
                _short_video_name(records[gi].video).split(" • ")[0] for gi in vis_indices
            ]
            cage_counts: dict[str, int] = {}
            for cg in cage_for_loc:
                cage_counts[cg] = cage_counts.get(cg, 0) + 1
            ranked_cages = [
                cg for cg, _ in sorted(cage_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            ]
            top_cages = ranked_cages[:7] if len(ranked_cages) > 8 else ranked_cages
            top_set = set(top_cages)
            for v_idx, cage_lbl in enumerate(top_cages):
                loc = [k for k, cg in enumerate(cage_for_loc) if cg == cage_lbl]
                c = _CLUSTER_PALETTE[v_idx % len(_CLUSTER_PALETTE)]
                ax.scatter(
                    coords[loc, 0],
                    coords[loc, 1],
                    c=c,
                    s=pt_size,
                    alpha=0.86 if self._mode == "predict" else 0.78,
                    marker=pt_marker,
                    edgecolors=pt_edge,
                    linewidths=pt_lw,
                    zorder=pt_z,
                    label=f"{cage_lbl} ({len(loc)})",
                )
            other_loc = [k for k, cg in enumerate(cage_for_loc) if cg not in top_set]
            if other_loc:
                ax.scatter(
                    coords[other_loc, 0],
                    coords[other_loc, 1],
                    c="#64748B",
                    s=50 if self._mode == "predict" else 38,
                    alpha=0.65 if self._mode == "predict" else 0.55,
                    marker=pt_marker,
                    edgecolors=pt_edge,
                    linewidths=0.35,
                    zorder=pt_z,
                    label=f"Other Cages ({len(other_loc)})",
                )
        else:
            vals = diag.confusion_scores[vis_arr]
            sc = ax.scatter(
                coords[:, 0],
                coords[:, 1],
                c=vals,
                cmap="YlOrRd",
                vmin=0.0,
                vmax=1.0,
                s=64 if self._mode == "predict" else 52,
                alpha=0.90 if self._mode == "predict" else 0.86,
                marker="D" if self._mode == "predict" else "o",
                edgecolors="#0F172A" if self._mode == "predict" else "#334155",
                linewidths=0.65 if self._mode == "predict" else 0.4,
                zorder=4 if self._mode == "predict" else 2,
            )
            ax.plot([], [], " ", label=f"Mean score: {float(np.mean(vals)):.2f}")
            _ = sc

        # Highlight active custom selection / cohort on the 2D map with crisp blue rings
        if self._lasso_selected_indices:
            cohort_set = set(self._lasso_selected_indices)
            cohort_loc = [k for k, gi in enumerate(vis_indices) if gi in cohort_set]
            if cohort_loc:
                ax.scatter(
                    coords[cohort_loc, 0],
                    coords[cohort_loc, 1],
                    facecolors="none",
                    edgecolors="#1D4ED8",
                    s=138,
                    linewidths=1.85,
                    zorder=8,
                    label=f"Selected ({len(cohort_loc)})",
                )

        # Highlight unreviewed high-priority bouts with crisp crimson rings
        flagged_loc = [k for k, gi in enumerate(vis_indices) if self._bout_is_flagged(gi)]
        if flagged_loc:
            ax.scatter(
                coords[flagged_loc, 0],
                coords[flagged_loc, 1],
                facecolors="none",
                edgecolors="#B91C1C",
                s=112,
                linewidths=1.6,
                zorder=7,
                label=f"Flagged ({len(flagged_loc)})",
            )

        # Highlight currently selected bout with a persistent O(1) artist for fast row stepping
        sel_loc = (
            self._bout_scatter_vis_map.get(int(self._selected_bout_idx))
            if self._selected_bout_idx is not None
            else None
        )
        if sel_loc is not None and 0 <= sel_loc < len(coords):
            sel_pt = coords[sel_loc]
            self._bout_scatter_sel_artist = ax.scatter(
                [sel_pt[0]],
                [sel_pt[1]],
                facecolors="none",
                edgecolors="#0F172A",
                s=195,
                linewidths=2.5,
                zorder=10,
            )
            self._bout_scatter_sel_artist.set_visible(True)
        else:
            self._bout_scatter_sel_artist = ax.scatter(
                [],
                [],
                facecolors="none",
                edgecolors="#0F172A",
                s=195,
                linewidths=2.5,
                zorder=10,
            )
            self._bout_scatter_sel_artist.set_visible(False)

        # Keep full-cohort bounds anchored across class/search filtering (Arena inverted-Y or full-cloud PCA)
        if is_spatial:
            sp = self._report.spatial
            assert sp is not None
            w_bound = float(sp.frame_width or 1.0)
            h_bound = float(sp.frame_height or 1.0)
            ax.set_xlim(0.0, w_bound)
            ax.set_ylim(h_bound, 0.0)
            ax.set_aspect("equal", adjustable="box")
        elif base_eligible:
            base_arr = np.asarray(base_eligible, dtype=np.int32)
            base_c = all_coords[base_arr]
            x_min, x_max = float(np.nanmin(base_c[:, 0])), float(np.nanmax(base_c[:, 0]))
            y_min, y_max = float(np.nanmin(base_c[:, 1])), float(np.nanmax(base_c[:, 1]))
            px = 0.05 * (x_max - x_min) if (x_max - x_min) > 1e-6 else 1.0
            py = 0.05 * (y_max - y_min) if (y_max - y_min) > 1e-6 else 1.0
            ax.set_xlim(x_min - px, x_max + px)
            ax.set_ylim(y_min - py, y_max + py)

        # Capture full-view bounds, then re-apply persistent user zoom if active
        def_xlim = tuple(float(v) for v in ax.get_xlim())
        def_ylim = tuple(float(v) for v in ax.get_ylim())
        self._scatter_default_limits = (def_xlim, def_ylim)  # type: ignore[assignment]
        if self._scatter_view_limits is not None:
            ax.set_xlim(self._scatter_view_limits[0])
            ax.set_ylim(self._scatter_view_limits[1])
        self._sync_zoom_reset_button()

        zoom_tag = " [Zoomed]" if self._scatter_view_limits else ""
        has_active_filter = bool(
            self._has_active_category_filter()
            or self._lasso_selected_indices
            or self.search_input.text().strip()
            or self.sync_plot_to_queue_tab_action.isChecked()
        )
        filt_cnt_tag = (
            f" [{len(vis_indices)}/{len(base_eligible)}]"
            if (has_active_filter and len(vis_indices) != len(base_eligible))
            else ""
        )
        pred_subtitle = "Predicted + Labeled" if backdrop_indices else "Predicted only"
        lens_lbl = self.subtypes_lens_combo.currentText()
        if is_spatial:
            tab_total = len(self._mode_eligible_indices())
            if has_active_filter and len(vis_indices) != len(base_eligible):
                title_txt = f"Cage Map ({len(vis_indices)}/{len(base_eligible)}){zoom_tag}"
            else:
                title_txt = f"Cage Map ({len(base_eligible)}/{tab_total} mapped){zoom_tag}"
        else:
            mode_titles = {
                "audit": f"Similarity Map{filt_cnt_tag}{zoom_tag}",
                "predict": f"Predictions Map ({pred_subtitle}){filt_cnt_tag}{zoom_tag}",
                "subtypes": f"Movement Groups ({emb.optimal_k} - {lens_lbl}){filt_cnt_tag}{zoom_tag}",
            }
            title_txt = mode_titles[self._mode]
        if is_spatial:
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp_edge in ax.spines.values():
                sp_edge.set_visible(False)
            ax.grid(False)
        else:
            ax.set_xlabel(xlab, fontsize=9.4, fontweight="regular", color=INK_SECONDARY)
            ax.set_ylabel(ylab, fontsize=9.4, fontweight="regular", color=INK_SECONDARY)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["bottom"].set_color("#D6D2C9")
            ax.spines["left"].set_color("#D6D2C9")
            ax.spines["bottom"].set_linewidth(0.8)
            ax.spines["left"].set_linewidth(0.8)
            ax.tick_params(colors=INK_MUTED, labelsize=8.8)
            ax.grid(False)
        self._scatter_legend_title = title_txt
        self._scatter_legend_title_fontsize = 11.5
        self._scatter_outside_legend_active = True
        show_legend = bool(self._show_map_legend)
        _place_outside_top_legend(
            ax,
            title_txt,
            self._current_scatter_fig_width_in(),
            title_fontsize=11.5,
            visible=show_legend,
        )

        if is_spatial:
            sp = self._report.spatial
            assert sp is not None
            hover_tips = [
                f"#{records[gi].bout_id} • {records[gi].class_name} ({records[gi].source})\n"
                f"{_short_video_name(records[gi].video)} • {self._animal_display_text(records[gi].video, records[gi].identity)} • "
                f"{records[gi].start_frame}\u2013{records[gi].end_frame}\n"
                f"Arena: ({all_coords[gi, 0]:.2f}, {all_coords[gi, 1]:.2f})"
                if sp.normalized
                else f"#{records[gi].bout_id} • {records[gi].class_name} ({records[gi].source})\n"
                f"{_short_video_name(records[gi].video)} • {self._animal_display_text(records[gi].video, records[gi].identity)} • "
                f"{records[gi].start_frame}\u2013{records[gi].end_frame}\n"
                f"Arena: ({all_coords[gi, 0]:.0f}, {all_coords[gi, 1]:.0f}) px • {self._describe_bout_issue(gi)[0]}"
                for gi in vis_indices
            ]
        else:
            hover_tips = [
                f"#{records[gi].bout_id} • {records[gi].class_name} ({records[gi].source})\n"
                f"{_short_video_name(records[gi].video)} • {self._animal_display_text(records[gi].video, records[gi].identity)} • "
                f"{records[gi].start_frame}\u2013{records[gi].end_frame}\n"
                f"{self._describe_bout_issue(gi)[0]}"
                for gi in vis_indices
            ]
        self.scatter_canvas.set_pick_points(coords, vis_arr, hover_tips)
        self.scatter_canvas.mark_layout_dirty()
        self.scatter_canvas.draw_idle()

    def _update_empty_card_state(self) -> None:
        self._last_card_bout_idx = None
        if self._mode != "videos":
            self._insp_video_legend_active = False
            self.insp_canvas.set_top_pad_px(0.0)
            self.insp_canvas.setMaximumHeight(16777215)
        self.card_tags_lbl.setVisible(False)
        self.card_tags_lbl.setText("")
        self.card_tags_lbl.setToolTip("")
        if self._report is not None and self.table.rowCount() > 0:
            self.card_title_lbl.setText("Select a bout to inspect")
            self.card_meta_lbl.setText("Click any row below or a dot on the 2D Map to examine it")
            self.diagnosis_summary_lbl.setText("No bout selected yet")
            detail_txt = (
                "No bout selected. Pick a bout on the left to inspect its timeline "
                "and jump the JABS video player to that clip."
            )
            self._inspector_card.set_diagnosis_severity("neutral")
        elif (
            self._mode == "predict"
            and self._report is not None
            and not self._mode_eligible_indices()
        ):
            scope_lbl = self._active_scope_label()
            self.card_title_lbl.setText(f"No predicted {scope_lbl} bouts")
            self.card_meta_lbl.setText(
                f"0 unannotated predicted bouts found for {scope_lbl} in jabs/predictions/*.h5"
            )
            self.diagnosis_summary_lbl.setText(f"No predicted {scope_lbl} bouts")
            detail_txt = (
                f"0 unannotated predicted bouts were found for {scope_lbl} in jabs/predictions/*.h5. "
                "Run JABS prediction or switch Behavior / Tab."
            )
            self._inspector_card.set_diagnosis_severity("neutral")
        else:
            self.card_title_lbl.setText("No bouts in current filter")
            self.card_meta_lbl.setText("Switch to 'All' above or clear a filter chip")
            self.diagnosis_summary_lbl.setText("All visible bouts cleared")
            detail_txt = (
                "Zero bouts match the active filter. If 'To Do (0)' is empty, "
                "all bouts in this tab are cleared."
            )
            self._inspector_card.set_diagnosis_severity("ok")
        self.diagnosis_lbl.setText(detail_txt)
        has_detail = bool(detail_txt.strip())
        self.diagnosis_details_btn.setVisible(has_detail)
        self.diagnosis_details_btn.blockSignals(True)
        self.diagnosis_details_btn.setChecked(self._diagnosis_details_expanded)
        self.diagnosis_details_btn.setText(
            "Hide ▴" if self._diagnosis_details_expanded else "Details ▾"
        )
        self.diagnosis_details_btn.blockSignals(False)
        self.diagnosis_lbl.setVisible(self._diagnosis_details_expanded and has_detail)
        self.play_clip_btn.setEnabled(False)
        self.mc_target_lbl.setVisible(False)
        self.target_pos_combo.setVisible(False)
        self.primary_pos_btn.setEnabled(False)
        self.primary_pos_btn.setIcon(QtGui.QIcon())
        self.primary_pos_btn.setVisible(self._mode != "subtypes")
        self.secondary_neg_btn.setVisible(False)
        self.secondary_neg_btn.setIcon(QtGui.QIcon())
        self.trim_btn.setVisible(False)
        self.more_actions_btn.setVisible(self._mode != "subtypes")
        self.clear_label_action.setEnabled(False)
        self.split_bout_action.setVisible(False)
        self.similar_bouts_action.setEnabled(False)
        self.examine_btn.setEnabled(False)
        self.examine_btn.setVisible(True)
        self.examine_btn.setText("✓ Seen (V)")
        self._insp_video_legend_active = False
        self.insp_canvas.set_top_pad_px(0.0)
        self.insp_ax.clear()
        self.insp_ax.set_aspect("auto", adjustable="box")
        self.insp_ax.set_axis_off()
        self.insp_canvas.mark_layout_dirty()
        self.insp_canvas.draw_idle()
        self._update_closest_bouts_panel(None)

    def _update_inspector_card(
        self,
        *,
        sync_mc_target: bool = True,
        redraw_plot: bool = True,
    ) -> None:
        if self._report is None or self._selected_bout_idx is None:
            self._update_empty_card_state()
            return
        b_idx = self._selected_bout_idx
        records = self._report.feature_matrix.records
        if not (0 <= b_idx < len(records)):
            self._update_empty_card_state()
            return

        rec = records[b_idx]
        diag = self._report.diagnostics
        is_mc = self._report.is_multiclass
        beh = rec.behavior if (rec.behavior and rec.behavior != "None") else self._report.behavior
        opp_lbl = "None" if is_mc else f"Not-{beh}"

        # When switching to a new bout in Multi-Class mode, default Class: picker to its positive class
        if (
            sync_mc_target
            and is_mc
            and b_idx != self._last_card_bout_idx
            and rec.class_name != MULTICLASS_NONE_BEHAVIOR
            and is_manual_label(rec, self._unlabeled_bout_ids)
        ):
            idx = self.target_pos_combo.findData(rec.class_name)
            if idx >= 0:
                self.target_pos_combo.blockSignals(True)
                self.target_pos_combo.setCurrentIndex(idx)
                self.target_pos_combo.blockSignals(False)
        self._last_card_bout_idx = b_idx

        origin_src = getattr(rec, "origin_source", rec.source)
        if rec.bout_id in self._unlabeled_bout_ids:
            src_tag = "Unlabeled"
        elif self._mode == "predict" and origin_src == "predicted" and rec.source == "labeled":
            src_tag = "Reviewed Prediction"
        elif rec.source == "predicted":
            src_tag = "Predicted"
        else:
            src_tag = "Labeled"
        dur_s = frames_to_seconds(rec.duration_frames, self._video_fps(rec.video))
        anim_lbl = self._animal_display_text(rec.video, rec.identity)
        self.card_title_lbl.setText(f"Bout #{rec.bout_id}  •  {src_tag}: {rec.class_name}")
        self.card_meta_lbl.setText(
            f"{_short_video_name(rec.video)}  •  {anim_lbl}  •  "
            f"Frames {rec.start_frame}\u2013{rec.end_frame} ({dur_s:.1f}s / {rec.duration_frames}f)"
        )
        self.card_meta_lbl.setToolTip(rec.video)
        self.play_clip_btn.setEnabled(self._central_widget is not None)

        anns = self._video_comment_annotations_for(rec.video)
        if anns:
            compact_tags, multi_tags = format_comment_summary(
                anns,
                bout_identity=rec.identity,
                bout_start=rec.start_frame,
                bout_end=rec.end_frame,
            )
            self.card_tags_lbl.setText(compact_tags)
            self.card_tags_lbl.setToolTip(multi_tags)
            self.card_tags_lbl.setVisible(True)
        else:
            multi_tags = ""
            self.card_tags_lbl.setVisible(False)
            self.card_tags_lbl.setText("")
            self.card_tags_lbl.setToolTip("")

        issue_badge, _, plain_diag, severity = self._describe_bout_issue(b_idx)
        summary_txt = (
            f"{issue_badge} (Seen)" if rec.bout_id in self._examined_only_bout_ids else issue_badge
        )
        if rec.bout_id in self._examined_only_bout_ids:
            plain_diag = f"{plain_diag} (Seen - press (V) or click table Seen column to unmark.)"
        if multi_tags:
            plain_diag = (
                f"{plain_diag}\nComments / #Tags:\n{multi_tags}" if plain_diag else multi_tags
            )
        eff_sev: IssueSeverity = severity if severity in ("error", "warn", "tag") else "info"
        self._inspector_card.set_diagnosis_severity(eff_sev)
        diag_txt = ISSUE_SEVERITY_STYLES[eff_sev].text_hex
        self.diagnosis_summary_lbl.setStyleSheet(
            f"font-size: 12px; font-weight: 600; color: {diag_txt}; border: none; background: transparent;"
        )
        self.diagnosis_summary_lbl.setText(summary_txt)
        self.diagnosis_lbl.setText(plain_diag)
        has_detail = bool(plain_diag.strip())
        self.diagnosis_details_btn.setVisible(has_detail)
        self.diagnosis_details_btn.blockSignals(True)
        self.diagnosis_details_btn.setChecked(self._diagnosis_details_expanded)
        self.diagnosis_details_btn.setText(
            "Hide ▴" if self._diagnosis_details_expanded else "Details ▾"
        )
        self.diagnosis_details_btn.blockSignals(False)
        self.diagnosis_lbl.setVisible(self._diagnosis_details_expanded and has_detail)

        # Update persistent Seen toggle button across all tabs
        is_already_reviewed = rec.bout_id in self._reviewed_bout_ids
        self.examine_btn.setVisible(True)
        self.examine_btn.setEnabled(True)
        if is_already_reviewed:
            self.examine_btn.setText("↺ Unseen (V)")
            self.examine_btn.setStyleSheet(SEEN_ACTIVE_BTN_QSS)
            self.examine_btn.setToolTip(
                "Clear persistent Seen flag so this bout returns to To Do (Key: V)"
            )
        else:
            self.examine_btn.setText("✓ Seen (V)")
            self.examine_btn.setStyleSheet(SECONDARY_ACTION_BTN_QSS)
            self.examine_btn.setToolTip(
                "Automatically marked when viewed in JABS - click or press (V) to mark/unmark manually"
            )

        # In Groups tab, keep inspection uncluttered (hide relabeling controls)
        if self._mode == "subtypes":
            self.mc_target_lbl.setVisible(False)
            self.target_pos_combo.setVisible(False)
            self.primary_pos_btn.setVisible(False)
            self.secondary_neg_btn.setVisible(False)
            self.trim_btn.setVisible(False)
            self.more_actions_btn.setVisible(False)
            self.clear_label_action.setEnabled(False)
            self.split_bout_action.setVisible(False)
            self.similar_bouts_action.setEnabled(False)
            if redraw_plot:
                self._draw_inspector_plot()
            self._update_closest_bouts_panel(b_idx)
            return

        self.mc_target_lbl.setVisible(is_mc)
        self.target_pos_combo.setVisible(is_mc)
        self.primary_pos_btn.setVisible(True)
        self.primary_pos_btn.setEnabled(True)
        self.more_actions_btn.setVisible(True)
        self.similar_bouts_action.setEnabled(True)

        # Configure equal-weight unbiased class action controls matching Cage Map dots
        cmap = self._behavior_color_hex_map()
        trim = diag.suggested_trim_bounds[b_idx]
        split_f = diag.suggested_split_frame[b_idx]
        pos_target = str(self.target_pos_combo.currentData() or beh)
        pos_dot_hex = cmap.get(pos_target, AMBER_ACCENT)
        beh_dot_hex = cmap.get(beh, AMBER_ACCENT)
        neg_dot_hex = cmap.get(opp_lbl, SLATE_STEEL_ACCENT)

        self.primary_pos_btn.setStyleSheet(UNBIASED_ACTION_BTN_QSS)
        self.secondary_neg_btn.setStyleSheet(UNBIASED_ACTION_BTN_QSS)

        if not is_manual_label(rec, self._unlabeled_bout_ids):
            if is_mc:
                if rec.source == "predicted" and pos_target == rec.class_name:
                    self.primary_pos_btn.setText(f"✓ Confirm {rec.class_name} (Z)")
                    self.primary_pos_btn.setToolTip(
                        "Save this predicted bout as a verified Positive training annotation (Key: Z or 1)"
                    )
                else:
                    self.primary_pos_btn.setText(f"⇄ Save as {pos_target} (Z)")
                    self.primary_pos_btn.setToolTip(
                        f"Save this bout as {pos_target} (Key: Z or 1)"
                    )
                self.primary_pos_btn.setIcon(make_color_dot_icon(pos_dot_hex, size=8))
            else:
                self.primary_pos_btn.setText(f"✓ Confirm {beh} (Z)")
                self.primary_pos_btn.setToolTip(
                    "Save this bout as a verified Positive training annotation (Key: Z or 1)"
                )
                self.primary_pos_btn.setIcon(make_color_dot_icon(beh_dot_hex, size=8))
            self.secondary_neg_btn.setVisible(True)
            self.secondary_neg_btn.setEnabled(True)
            self.secondary_neg_btn.setText(f"✗ Mark {opp_lbl} (C)")
            self.secondary_neg_btn.setIcon(make_color_dot_icon(neg_dot_hex, size=8))
            self.secondary_neg_btn.setToolTip(
                f"Save as explicit {opp_lbl} training label (Key: C or 2)"
            )
            self.trim_btn.setVisible(False)
            can_split = rec.source == "predicted" and (
                rec.postproc_fragility >= 0.35 or split_f is not None
            )
            self.split_bout_action.setVisible(can_split)
            if can_split:
                sf = split_f if split_f is not None else (rec.start_frame + rec.end_frame) // 2
                self.split_bout_action.setText(f"✂ Split @ {sf}")
            self.clear_label_action.setEnabled(True)
            self.clear_label_action.setText("○ Clear Label (X / Del)")
        else:
            if is_mc:
                if rec.class_name == MULTICLASS_NONE_BEHAVIOR:
                    self.primary_pos_btn.setText("✓ Keep None (C)")
                    self.primary_pos_btn.setIcon(make_color_dot_icon(neg_dot_hex, size=8))
                    self.primary_pos_btn.setToolTip(
                        "Verify this None bout as correct (Key: C or 1)"
                    )
                    self.secondary_neg_btn.setVisible(True)
                    self.secondary_neg_btn.setEnabled(True)
                    self.secondary_neg_btn.setText(f"⇄ Switch to {pos_target} (Z)")
                    self.secondary_neg_btn.setIcon(make_color_dot_icon(pos_dot_hex, size=8))
                    self.secondary_neg_btn.setToolTip(
                        f"Relabel this bout from None to {pos_target} (Key: Z or 2)"
                    )
                else:
                    if pos_target == rec.class_name:
                        self.primary_pos_btn.setText(f"✓ Keep {rec.class_name} (Z)")
                        self.primary_pos_btn.setToolTip(
                            f"Verify this {rec.class_name} label as correct (Key: Z or 1)"
                        )
                    else:
                        self.primary_pos_btn.setText(f"⇄ Switch to {pos_target} (Z)")
                        self.primary_pos_btn.setToolTip(
                            f"Relabel this bout from {rec.class_name} to {pos_target} (Key: Z or 1)"
                        )
                    self.primary_pos_btn.setIcon(make_color_dot_icon(pos_dot_hex, size=8))
                    self.secondary_neg_btn.setVisible(True)
                    self.secondary_neg_btn.setEnabled(True)
                    self.secondary_neg_btn.setText("✗ Set None (C)")
                    self.secondary_neg_btn.setIcon(make_color_dot_icon(neg_dot_hex, size=8))
                    self.secondary_neg_btn.setToolTip(
                        "Relabel this bout to None (Not-Behavior) (Key: C or 2)"
                    )
            else:
                if rec.is_positive:
                    self.primary_pos_btn.setText(f"✓ Keep {rec.class_name} (Z)")
                    self.primary_pos_btn.setIcon(
                        make_color_dot_icon(cmap.get(rec.class_name, beh_dot_hex), size=8)
                    )
                    self.primary_pos_btn.setToolTip(
                        f"Verify this {rec.class_name} label as correct (Key: Z or 1)"
                    )
                    self.secondary_neg_btn.setVisible(True)
                    self.secondary_neg_btn.setEnabled(True)
                    self.secondary_neg_btn.setText(f"✗ Set {opp_lbl} (C)")
                    self.secondary_neg_btn.setIcon(make_color_dot_icon(neg_dot_hex, size=8))
                    self.secondary_neg_btn.setToolTip(
                        f"Flip this bout's label to {opp_lbl} (Key: C or 2)"
                    )
                else:
                    self.primary_pos_btn.setText(f"✓ Keep {rec.class_name} (C)")
                    self.primary_pos_btn.setIcon(
                        make_color_dot_icon(cmap.get(rec.class_name, neg_dot_hex), size=8)
                    )
                    self.primary_pos_btn.setToolTip(
                        f"Verify this {rec.class_name} label as correct (Key: C or 1)"
                    )
                    self.secondary_neg_btn.setVisible(True)
                    self.secondary_neg_btn.setEnabled(True)
                    self.secondary_neg_btn.setText(f"⇄ Switch to {beh} (Z)")
                    self.secondary_neg_btn.setIcon(make_color_dot_icon(beh_dot_hex, size=8))
                    self.secondary_neg_btn.setToolTip(
                        f"Flip this bout's label to {beh} (Key: Z or 2)"
                    )

            self.trim_btn.setVisible(trim is not None)
            if trim is not None:
                self.trim_btn.setText(f"✂ Trim to {trim[0]}\u2013{trim[1]} (T)")
                self.trim_btn.setToolTip(
                    f"Trim sloppy start/end frames to clean span {trim[0]}\u2013{trim[1]} (Key: T)"
                )
            self.split_bout_action.setVisible(split_f is not None)
            if split_f is not None:
                self.split_bout_action.setText(f"✂ Split @ {split_f}")
            self.clear_label_action.setEnabled(True)
            self.clear_label_action.setText("○ Clear Label (X / Del)")

        if redraw_plot:
            self._draw_inspector_plot()
        self._update_closest_bouts_panel(b_idx)

    def _draw_inspector_plot(self) -> None:
        """Render the bout inspection plot inside BALE's scoped Matplotlib typography context."""
        with matplotlib.rc_context(BALE_MPL_RC):
            self._draw_inspector_plot_impl()

    def _draw_inspector_plot_impl(self) -> None:
        """Render the active bout's probability, feature, path, or group plot."""
        if self._report is None or self._selected_bout_idx is None:
            return
        b_idx = self._selected_bout_idx
        rec = self._report.feature_matrix.records[b_idx]
        diag = self._report.diagnostics
        emb = self._report.embedding
        fm = self._report.feature_matrix

        self.insp_fig.patch.set_facecolor(PAPER_BG)
        self._insp_video_legend_active = False
        self.insp_canvas.set_top_pad_px(0.0)
        self.insp_canvas.setMaximumHeight(16777215)
        ax = self.insp_ax
        ax.clear()
        ax.set_facecolor(PAPER_BG)
        ax.set_aspect("auto", adjustable="box")
        ax.set_axis_on()

        if self._inspector_view == "prob":
            p_curve = fm.frame_probs_by_bout.get(rec.bout_id)
            frames = np.arange(rec.start_frame, rec.end_frame + 1)
            if p_curve is not None and len(p_curve) == len(frames):
                ax.plot(frames, p_curve, color="#3E5C76", linewidth=2.0, label="Class Probability")
                ax.fill_between(frames, 0.0, p_curve, color="#3E5C76", alpha=0.10)
            else:
                mean_p = float(diag.oof_mean_probs[b_idx])
                ax.plot(
                    [rec.start_frame, rec.end_frame],
                    [mean_p, mean_p],
                    color="#3E5C76",
                    linewidth=2.0,
                    label=f"Mean Probability ({mean_p:.2f})",
                )

            ax.axhline(0.50, color="#B5B3AC", linestyle=":", linewidth=1.1, label="0.50 Threshold")
            trim = diag.suggested_trim_bounds[b_idx]
            if trim is not None:
                ax.axvspan(trim[0], trim[1], color="#F1F1ED", alpha=0.85, zorder=0)
                ax.axvline(
                    trim[0],
                    color=TERRACOTTA_ACCENT,
                    linestyle="--",
                    linewidth=1.3,
                    label=f"Clean Core ({trim[0]}\u2013{trim[1]})",
                )
                ax.axvline(trim[1], color=TERRACOTTA_ACCENT, linestyle="--", linewidth=1.3)
            split_f = diag.suggested_split_frame[b_idx]
            if split_f is not None:
                ax.axvline(
                    split_f,
                    color=TERRACOTTA_ACCENT,
                    linestyle="-.",
                    linewidth=1.5,
                    label=f"Split @ {split_f}",
                )
            if self._scrubbed_frame is not None:
                ax.axvline(
                    self._scrubbed_frame,
                    color=SAGE_ACCENT,
                    linewidth=1.6,
                    label=f"Frame {self._scrubbed_frame}",
                )

            ax.set_ylim(-0.04, 1.06)
            ax.set_xlabel(
                "Video Frame (click to scrub)",
                fontsize=9.0,
                fontweight="regular",
                color=INK_SECONDARY,
            )
            ax.set_ylabel("Probability", fontsize=9.0, fontweight="regular", color=INK_SECONDARY)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["bottom"].set_color("#D6D2C9")
            ax.spines["left"].set_color("#D6D2C9")
            ax.tick_params(colors=INK_MUTED, labelsize=8.5)
            ax.grid(False)
            ax.legend(loc="best", fontsize=8.2, frameon=False, labelcolor=INK_SECONDARY)

        elif self._inspector_view == "feat":
            insp_w_in = self._current_insp_fig_width_in()
            top_diffs = (
                emb.top_z_diffs_per_bout[b_idx] if b_idx < len(emb.top_z_diffs_per_bout) else []
            )
            if top_diffs:
                top_k = top_diffs[:7][::-1]
                max_lbl = 18 if insp_w_in >= 3.6 else 14
                names = [_plain_feature_label(n, max_len=max_lbl) for n, _ in top_k]
                zvals = [float(z) for _, z in top_k]
                colors = ["#B91C1C" if abs(z) >= 2.0 else "#1E40AF" for z in zvals]
                ax.barh(range(len(top_k)), zvals, color=colors, height=0.60)
                ax.axvline(0.0, color="#334155", linewidth=1.0)
                ax.set_yticks(range(len(top_k)))
                ax.set_yticklabels(names, fontsize=8.6, fontweight="regular", color="#3F3D38")
            cid = int(emb.cluster_labels[b_idx])
            feat_xlab = (
                f"Deviation (SD) \u2022 G{cid}"
                if insp_w_in < 3.4
                else f"Deviation vs. Median (SD) \u2022 G{cid}"
            )
            ax.set_xlabel(
                feat_xlab,
                fontsize=8.3 if insp_w_in < 3.4 else 8.8,
                fontweight="regular",
                color=INK_SECONDARY,
            )
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["bottom"].set_color("#D6D2C9")
            ax.spines["left"].set_color("#D6D2C9")
            ax.tick_params(axis="x", colors=INK_MUTED, labelsize=8.4)
            ax.grid(True, axis="x", color="#EFECE6", linewidth=0.6)

        elif self._inspector_view == "clusters":
            z_mat = emb.cluster_z_matrix
            z_names = emb.cluster_z_feature_names
            if z_mat is None or z_mat.size == 0 or not z_names:
                ax.text(
                    0.5,
                    0.5,
                    "Need >= 4 bouts to compute Group Profiles.",
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    color="#475569",
                    transform=ax.transAxes,
                )
            else:
                insp_w_in = self._current_insp_fig_width_in()
                is_narrow = insp_w_in < 3.4
                n_clusters = z_mat.shape[0]
                top_m = min(4 if is_narrow else 6, z_mat.shape[1], len(z_names))
                mat = np.asarray(z_mat[:, :top_m], dtype=np.float32)
                feat_cols = z_names[:top_m]
                active_cid = (
                    int(emb.cluster_labels[b_idx]) if b_idx < len(emb.cluster_labels) else 1
                )

                ax.imshow(
                    mat,
                    aspect="auto",
                    cmap="RdBu_r",
                    vmin=-2.5,
                    vmax=2.5,
                    interpolation="nearest",
                )
                cell_fs = 7.5 if is_narrow else 8.0
                for r_i in range(n_clusters):
                    for c_j in range(top_m):
                        val = float(mat[r_i, c_j])
                        txt_col = "#FFFFFF" if abs(val) >= 1.35 else "#3F3D38"
                        ax.text(
                            c_j,
                            r_i,
                            f"{val:+.1f}",
                            ha="center",
                            va="center",
                            fontsize=cell_fs,
                            fontweight="medium" if (r_i + 1 == active_cid) else "regular",
                            color=txt_col,
                        )

                if 1 <= active_cid <= n_clusters:
                    ax.add_patch(
                        Rectangle(
                            (-0.49, (active_cid - 1) - 0.48),
                            top_m - 0.02,
                            0.96,
                            fill=False,
                            edgecolor="#2C2A26",
                            linewidth=1.4,
                            zorder=5,
                        )
                    )

                show_dom = (
                    emb.cage_skew_p is not None
                    and emb.cage_skew_cramers_v is not None
                    and emb.cage_skew_p < 0.005
                    and emb.cage_skew_cramers_v >= 0.35
                )
                y_labels: list[str] = []
                for c_id in range(1, n_clusters + 1):
                    n_c = emb.cluster_counts.get(c_id, int(np.sum(emb.cluster_labels == c_id)))
                    prefix = "\u203a " if c_id == active_cid else ""
                    dom = emb.dominant_cage_by_cluster.get(c_id)
                    if show_dom and dom is not None and dom[1] >= 0.55:
                        dom_lbl = dom[0].replace("cage_", "c")[:14]
                        y_labels.append(
                            f"{prefix}Group {c_id} (n={n_c}, {dom_lbl} {dom[1] * 100:.0f}%)"
                        )
                    else:
                        y_labels.append(f"{prefix}Group {c_id} (n={n_c})")
                ax.set_yticks(range(n_clusters))
                ax.set_yticklabels(
                    y_labels,
                    fontsize=8.2 if is_narrow else 8.8,
                    fontweight="medium",
                    color="#3F3D38",
                )

                x_labels = [
                    _plain_feature_label(fn, max_len=11 if is_narrow else 13) for fn in feat_cols
                ]
                ax.set_xticks(range(top_m))
                ax.set_xticklabels(
                    x_labels,
                    fontsize=7.8 if is_narrow else 8.2,
                    rotation=24,
                    ha="right",
                    color=INK_SECONDARY,
                )
                ax.set_title(
                    "Group Profiles (click)" if is_narrow else "Group Profiles (click row)",
                    fontsize=8.8 if is_narrow else 9.4,
                    fontweight="medium",
                    color=INK_PRIMARY,
                    pad=5.0,
                )
                for sp in ax.spines.values():
                    sp.set_edgecolor("#D6D2C9")
                    sp.set_linewidth(0.8)

        else:
            try:
                traj = load_bout_pose_trajectory(
                    self._project,
                    rec.video,
                    rec.identity,
                    rec.start_frame,
                    rec.end_frame,
                )
                ax.plot(
                    traj.centroid_xy[:, 0],
                    traj.centroid_xy[:, 1],
                    color="#1E40AF",
                    linewidth=2.0,
                    label=f"{self._animal_display_text(rec.video, rec.identity)} Body",
                )
                ax.plot(
                    traj.nose_xy[:, 0],
                    traj.nose_xy[:, 1],
                    color="#B91C1C",
                    linewidth=1.2,
                    alpha=0.82,
                    label="Nose",
                )
                for pid, p_xy in traj.partner_centroids_xy.items():
                    ax.plot(
                        p_xy[:, 0],
                        p_xy[:, 1],
                        color="#0F766E",
                        linestyle="--",
                        linewidth=1.3,
                        alpha=0.75,
                        label=f"Partner {self._animal_display_text(rec.video, int(pid)).removeprefix('Animal ')}",
                    )
                if traj.lixit_xy is not None and len(traj.lixit_xy) > 0:
                    ax.scatter(
                        traj.lixit_xy[:, 0],
                        traj.lixit_xy[:, 1],
                        c="#475569",
                        marker="D",
                        s=55,
                        label="Lixit",
                    )
                ax.invert_yaxis()
                ax.set_aspect("equal", adjustable="datalim")
                ax.legend(loc="best", fontsize=8.3, frameon=False, labelcolor=INK_SECONDARY)
                ax.set_xlabel(
                    "Arena X (px)", fontsize=9.0, fontweight="regular", color=INK_SECONDARY
                )
                ax.set_ylabel(
                    "Arena Y (px)", fontsize=9.0, fontweight="regular", color=INK_SECONDARY
                )
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.spines["bottom"].set_color("#D6D2C9")
                ax.spines["left"].set_color("#D6D2C9")
                ax.grid(True, color="#EFECE6", linewidth=0.6)
            except Exception as exc:
                msg = "Pose trajectory unavailable:\n" + textwrap.fill(str(exc), width=32)
                ax.text(
                    0.5,
                    0.5,
                    msg,
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    color=INK_MUTED,
                    transform=ax.transAxes,
                )
                ax.set_axis_off()

        self.insp_canvas.mark_layout_dirty()
        self.insp_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Expandable / Zoomable 2D Map & Multi-Method Cohort Selection
    # ------------------------------------------------------------------
    def _clear_custom_selection_state(self) -> None:
        self._lasso_selected_indices.clear()
        self._selected_cohort_filters = None
        self._custom_selection_label = ""
        self._custom_selection_preserve_order = False
        self._refresh_category_filter_buttons()

    def _on_drag_mode_pill_clicked(self, pill_id: int) -> None:
        mode: ScatterDragMode = "box" if pill_id == 0 else ("lasso" if pill_id == 1 else "zoom")
        self.scatter_canvas.set_drag_mode(mode)

    def _sync_zoom_reset_button(self) -> None:
        is_zoomed = self._scatter_view_limits is not None
        self.map_reset_zoom_btn.setEnabled(is_zoomed)
        self.map_reset_zoom_btn.setVisible(is_zoomed)
        self._position_scatter_overlays()

    def _apply_scatter_zoom_limits(
        self,
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        *,
        fast_preview: bool = False,
    ) -> None:
        """Update 2D scatter viewport cleanly without rebuilding Matplotlib collections."""
        if self._report is None and self._video_report is None:
            return
        if self._scatter_default_limits is None:
            dx0, dx1 = (float(v) for v in self.scatter_ax.get_xlim())
            dy0, dy1 = (float(v) for v in self.scatter_ax.get_ylim())
            self._scatter_default_limits = ((dx0, dx1), (dy0, dy1))

        (def_x0, def_x1), (def_y0, def_y1) = self._scatter_default_limits
        def_w = max(1e-3, abs(def_x1 - def_x0))
        def_h = max(1e-3, abs(def_y1 - def_y0))
        is_inverted_y = def_y0 > def_y1

        x0, x1 = sorted((float(xlim[0]), float(xlim[1])))
        y0, y1 = sorted((float(ylim[0]), float(ylim[1])))
        w = min(max(x1 - x0, 1e-3 * def_w), 5.0 * def_w)
        h = min(max(y1 - y0, 1e-3 * def_h), 5.0 * def_h)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        # Keep center within a generous margin around full data bounds so user never gets lost
        cx = min(max(cx, min(def_x0, def_x1) - def_w), max(def_x0, def_x1) + def_w)
        cy = min(max(cy, min(def_y0, def_y1) - def_h), max(def_y0, def_y1) + def_h)

        new_xlim = (cx - 0.5 * w, cx + 0.5 * w)
        new_ylim = (cy + 0.5 * h, cy - 0.5 * h) if is_inverted_y else (cy - 0.5 * h, cy + 0.5 * h)
        self._scatter_view_limits = (new_xlim, new_ylim)
        self.scatter_ax.set_xlim(new_xlim)
        self.scatter_ax.set_ylim(new_ylim)
        self._sync_zoom_reset_button()
        if fast_preview:
            self.scatter_canvas.draw_viewport_preview()
        else:
            self.scatter_canvas.draw_idle()

    def _on_scatter_wheel_zoom(self, x_anchor: float, y_anchor: float, scale: float) -> None:
        if self._report is None and self._video_report is None:
            return
        x0, x1 = (float(v) for v in self.scatter_ax.get_xlim())
        y0, y1 = (float(v) for v in self.scatter_ax.get_ylim())
        nx0 = x_anchor - (x_anchor - x0) * scale
        nx1 = x_anchor + (x1 - x_anchor) * scale
        ny0 = y_anchor - (y_anchor - y0) * scale
        ny1 = y_anchor + (y1 - y_anchor) * scale
        self._apply_scatter_zoom_limits((nx0, nx1), (ny0, ny1), fast_preview=True)

    def _zoom_scatter_by_step(self, scale: float) -> None:
        if self._report is None and self._video_report is None:
            return
        x0, x1 = (float(v) for v in self.scatter_ax.get_xlim())
        y0, y1 = (float(v) for v in self.scatter_ax.get_ylim())
        xa = 0.5 * (x0 + x1)
        ya = 0.5 * (y0 + y1)
        if self._mode == "videos":
            if (
                self._selected_video_name is not None
                and self._video_scatter_coords is not None
                and self._selected_video_name in self._video_scatter_names
            ):
                v_i = self._video_scatter_names.index(self._selected_video_name)
                sx, sy = (
                    float(self._video_scatter_coords[v_i, 0]),
                    float(self._video_scatter_coords[v_i, 1]),
                )
                if min(x0, x1) <= sx <= max(x0, x1) and min(y0, y1) <= sy <= max(y0, y1):
                    xa, ya = sx, sy
        elif self._report is not None and self._selected_bout_idx is not None:
            coords, _, _ = self._current_2d_coords()
            if 0 <= self._selected_bout_idx < len(coords):
                sx, sy = (
                    float(coords[self._selected_bout_idx, 0]),
                    float(coords[self._selected_bout_idx, 1]),
                )
                if min(x0, x1) <= sx <= max(x0, x1) and min(y0, y1) <= sy <= max(y0, y1):
                    xa, ya = sx, sy
        self._on_scatter_wheel_zoom(xa, ya, scale)

    def _on_scatter_zoom_box(self, x0: float, x1: float, y0: float, y1: float) -> None:
        if (self._report is None and self._video_report is None) or (
            (x1 - x0) < 1e-4 and (y1 - y0) < 1e-4
        ):
            return
        self._apply_scatter_zoom_limits((x0, x1), (y0, y1))

    def _on_scatter_pan_dragged(self, x0: float, x1: float, y0: float, y1: float) -> None:
        if self._report is None and self._video_report is None:
            return
        self._apply_scatter_zoom_limits((x0, x1), (y0, y1), fast_preview=True)

    def _reset_scatter_zoom(self) -> None:
        if self._scatter_view_limits is None:
            return
        self._scatter_view_limits = None
        if self._scatter_default_limits is not None:
            self.scatter_ax.set_xlim(self._scatter_default_limits[0])
            self.scatter_ax.set_ylim(self._scatter_default_limits[1])
            self._sync_zoom_reset_button()
            self.scatter_canvas.draw_idle()
        else:
            self._draw_scatter()

    def _toggle_expand_map(self, checked: bool | None = None) -> None:
        target = (not self._map_expanded) if checked is None else bool(checked)
        self._map_expanded = target
        self.expand_map_btn.blockSignals(True)
        self.expand_map_btn.setChecked(target)
        self.expand_map_btn.setText("")
        self.expand_map_btn.setIcon(make_monochrome_svg_icon("collapse" if target else "expand"))
        self.expand_map_btn.blockSignals(False)

        if target:
            u_sizes = self._upper_splitter.sizes()
            m_sizes = self._main_splitter.sizes()
            if sum(u_sizes) > 0 and self._card_panel.isVisible():
                self._saved_upper_sizes = list(u_sizes)
            if sum(m_sizes) > 0:
                self._saved_main_sizes = list(m_sizes)
            self._card_panel.setVisible(False)
            tot_u = max(800, sum(u_sizes) or self.width())
            self._upper_splitter.setSizes([tot_u, 0])
            tot_h = max(560, sum(m_sizes) or self.height())
            self._main_splitter.setSizes([int(0.78 * tot_h), max(140, int(0.22 * tot_h))])
        else:
            self._card_panel.setVisible(True)
            if self._saved_upper_sizes and sum(self._saved_upper_sizes) > 0:
                self._upper_splitter.setSizes(self._saved_upper_sizes)
            else:
                tot_w = max(800, sum(self._upper_splitter.sizes()) or self.width())
                left_w = round((2.0 / 3.0) * tot_w)
                self._upper_splitter.setSizes([left_w, max(160, tot_w - left_w)])
            if self._saved_main_sizes and sum(self._saved_main_sizes) > 0:
                self._main_splitter.setSizes(self._saved_main_sizes)
            else:
                tot_h = max(560, sum(self._main_splitter.sizes()) or self.height())
                top_h = round(0.60 * tot_h)
                self._main_splitter.setSizes([top_h, max(140, tot_h - top_h)])

        self.scatter_canvas.mark_layout_dirty()
        self.insp_canvas.mark_layout_dirty()
        self.scatter_canvas.draw_idle()
        self.insp_canvas.draw_idle()
        self._position_scatter_overlays()

    def _apply_custom_selection(
        self,
        indices: list[int],
        label: str,
        *,
        additive: bool = False,
        preserve_order: bool = False,
    ) -> None:
        if self._report is None:
            return
        eligible_set = set(self._mode_eligible_indices())
        valid = [i for i in indices if i in eligible_set]
        if additive and self._lasso_selected_indices:
            seen: set[int] = set()
            merged: list[int] = []
            for gi in [*self._lasso_selected_indices, *valid]:
                if gi in eligible_set and gi not in seen:
                    seen.add(gi)
                    merged.append(gi)
            valid = merged
            label = "Map Selection"
            preserve_order = False

        if not valid:
            self.status_summary_label.setText(f"0 bouts matched '{label}' in the current tab.")
            return

        if not preserve_order:
            valid.sort(key=self._bout_priority_score, reverse=True)
        else:
            self._table_sort_col = None
            self.table.horizontalHeader().setSortIndicatorShown(False)

        self._lasso_selected_indices = valid
        self._selected_cohort_filters = None
        self._custom_selection_label = label
        self._custom_selection_preserve_order = preserve_order
        if preserve_order or self._selected_bout_idx not in valid:
            self._selected_bout_idx = valid[0]
        self._refresh_category_filter_buttons()
        self._populate_table(redraw_scatter_on_change=False)
        self._draw_scatter()
        self.status_summary_label.setText(
            f"Selected {len(valid)} bouts ({label}) - press Esc to clear"
        )

    def _on_scatter_point_clicked(self, b_idx: int, *, seek_and_mark: bool = True) -> None:
        if self._mode == "videos":
            self._clear_video_table_mouse_press_state()
            if 0 <= b_idx < len(self._video_scatter_names):
                self._select_video_by_name(
                    self._video_scatter_names[b_idx], seek_in_jabs=seek_and_mark
                )
            return
        self._clear_table_mouse_press_state()
        if self._report is None or not (0 <= b_idx < len(self._report.feature_matrix.records)):
            return
        if self._mode == "predict" and b_idx not in set(self._mode_eligible_indices()):
            return
        self._cancel_pending_auto_advance()
        self._selected_bout_idx = b_idx
        self._scrubbed_frame = None
        seek_epoch_before = self._bout_seek_epoch
        for r in range(self.table.rowCount()):
            item = self.table.item(r, 0)
            if item is not None and int(item.data(Qt.ItemDataRole.UserRole)) == b_idx:
                prev_sup = self._suppress_auto_seek
                if not seek_and_mark:
                    self._suppress_auto_seek = True
                try:
                    selected_rows = {it.row() for it in self.table.selectedItems()}
                    if selected_rows == {r}:
                        if self.table.currentRow() != r:
                            self.table.blockSignals(True)
                            try:
                                self.table.setCurrentCell(r, 0)
                            finally:
                                self.table.blockSignals(False)
                        self._on_table_selection_changed()
                    else:
                        self._select_and_scroll_row(self.table, r)
                finally:
                    self._suppress_auto_seek = prev_sup
                self._pending_click_already_sought_row = None
                if (
                    seek_and_mark
                    and self.auto_seek_action.isChecked()
                    and not self._suppress_auto_seek
                ):
                    if self._bout_seek_epoch == seek_epoch_before:
                        self._seek_bout_in_main_window(
                            self._report.feature_matrix.records[b_idx],
                            b_idx=b_idx,
                            mark_viewed=False,
                            bring_to_front=True,
                        )
                    else:
                        self._request_bring_main_window_to_front()
                return
        # Clicked an eligible point outside the active queue filter (e.g. clean bout in Audit mode)
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setCurrentCell(-1, -1)
        self.table.blockSignals(False)
        self._update_bout_scatter_selection_ring()
        self._update_inspector_card()
        self._emit_external_bout_focus(b_idx)
        if seek_and_mark and self.auto_seek_action.isChecked():
            self._seek_bout_in_main_window(
                self._report.feature_matrix.records[b_idx],
                b_idx=b_idx,
                mark_viewed=False,
                bring_to_front=True,
            )

    def _scatter_selection_candidate_indices(self) -> list[int]:
        """Return pickable indices for 2D box/lasso selection respecting active queue visibility."""
        if self._report is None:
            return []
        eligible = self._class_filtered_indices()
        if not eligible:
            return []
        if self.sync_plot_to_queue_tab_action.isChecked():
            eligible = [i for i in eligible if self._bout_matches_active_queue_tab(i)]
        q = self.search_input.text().strip().lower()
        if q:
            eligible = [i for i in eligible if self._bout_matches_search_query(i, q)]
        return eligible

    def _on_scatter_box_selected(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        additive: bool = False,
    ) -> None:
        if self._mode == "videos":
            self._on_video_scatter_box_selected(x0, x1, y0, y1, additive=additive)
            return
        if self._report is None or ((x1 - x0) < 1e-4 and (y1 - y0) < 1e-4):
            return
        coords, _, _ = self._current_2d_coords()
        eligible = [
            gi
            for gi in self._scatter_selection_candidate_indices()
            if np.isfinite(coords[gi]).all()
        ]
        selected = [
            gi
            for gi in eligible
            if x0 <= float(coords[gi, 0]) <= x1 and y0 <= float(coords[gi, 1]) <= y1
        ]
        self._apply_custom_selection(selected, "Map Box", additive=additive)

    def _on_scatter_lasso_selected(self, poly_xy: Any, additive: bool = False) -> None:
        if self._mode == "videos":
            self._on_video_scatter_lasso_selected(poly_xy, additive=additive)
            return
        if self._report is None or poly_xy is None:
            return
        poly_arr = np.asarray(poly_xy, dtype=np.float64)
        if poly_arr.ndim != 2 or len(poly_arr) < 3:
            return
        coords, _, _ = self._current_2d_coords()
        eligible = [
            gi
            for gi in self._scatter_selection_candidate_indices()
            if np.isfinite(coords[gi]).all()
        ]
        if not eligible:
            return
        el_arr = np.asarray(eligible, dtype=np.int32)
        inside = MplPath(poly_arr).contains_points(coords[el_arr])
        selected = [int(el_arr[k]) for k in np.flatnonzero(inside)]
        self._apply_custom_selection(selected, "Lasso", additive=additive)

    def _on_clear_box_filter(self) -> None:
        had_sel = bool(self._lasso_selected_indices)
        self._clear_custom_selection_state()
        if had_sel:
            self._populate_table(redraw_scatter_on_change=False)
            self._draw_scatter()
        else:
            self._populate_table()

    def _get_active_repr_matrix(self) -> np.ndarray:
        """Return cached `(N_bouts, D)` standardized/weighted feature matrix (`< 0.8 ms`)."""
        assert self._report is not None
        space = self._effective_space()
        lens = self._effective_feature_lens()
        cache_key = f"{space}:{lens}"
        cache_key_id = id(self._report)
        if (
            self._repr_matrix_cache is not None
            and self._repr_matrix_cache[0] == cache_key_id
            and self._repr_matrix_cache[1] == cache_key
        ):
            return self._repr_matrix_cache[2]

        fm = self._report.feature_matrix
        if fm.X_bout.shape[0] == 0:
            empty = np.zeros((0, 1), dtype=np.float32)
            self._repr_matrix_cache = (cache_key_id, cache_key, empty)
            return empty

        X_repr = scale_bale_feature_matrix(
            fm,
            stat_feature_weights=self._report.diagnostics.stat_feature_weights,
            feature_lens=lens,
            space=space,
        ).X_repr
        self._repr_matrix_cache = (cache_key_id, cache_key, X_repr)
        return X_repr

    def _select_nearest_similar_bouts(
        self,
        k: int = DEFAULT_NEAREST_BOUTS_LIMIT,
        anchor_b_idx: int | None = None,
    ) -> None:
        """Select ``anchor_b_idx`` + its ``k - 1`` nearest kinematic neighbors in ``< 1 ms``."""
        if self._report is None:
            return
        anchor = self._selected_bout_idx if anchor_b_idx is None else int(anchor_b_idx)
        records = self._report.feature_matrix.records
        if anchor is None or not (0 <= anchor < len(records)):
            return
        eligible = self._mode_eligible_indices()
        if not eligible:
            return

        space = self._effective_space()
        rf_prox = self._report.diagnostics.rf_proximity_matrix if space == "rf_proximity" else None
        X_repr = self._get_active_repr_matrix() if rf_prox is None else None
        matches = nearest_bouts(
            anchor,
            eligible,
            X_repr=X_repr,
            rf_prox=rf_prox,
            limit=max(1, int(k)),
            include_anchor=True,
        )
        chosen = [m.bout_idx for m in matches]
        if anchor not in chosen:
            chosen.insert(0, anchor)
            chosen = chosen[: max(1, int(k))]
        rec_anchor = records[anchor]
        self._apply_custom_selection(
            chosen,
            f"{len(chosen)} Similar to #{rec_anchor.bout_id}",
            preserve_order=True,
        )

    def _compute_closest_bouts(
        self,
        anchor_b_idx: int,
        limit: int = MAX_CLOSEST_BOUTS,
    ) -> tuple[list[tuple[int, int]], bool]:
        """Return up to ``limit`` nearest ``(bout_idx, similarity_pct)`` matches and ref flag."""
        if self._report is None:
            return [], False
        records = self._report.feature_matrix.records
        n_records = len(records)
        if not (0 <= anchor_b_idx < n_records):
            return [], False

        is_labeled_ref = False
        if self._mode == "predict":
            single_beh = self._selected_single_behavior()
            pool = [
                gi
                for gi, rec in enumerate(records)
                if gi != anchor_b_idx
                and rec.bout_id not in self._deleted_bout_ids
                and getattr(rec, "origin_source", rec.source) == "labeled"
                and rec.source == "labeled"
                and (
                    single_beh is None
                    or not self._report.is_multiclass
                    or rec.behavior in (single_beh, MULTICLASS_NONE_BEHAVIOR)
                )
            ]
            if pool:
                is_labeled_ref = True
            else:
                pool = [gi for gi in self._mode_eligible_indices() if gi != anchor_b_idx]
        else:
            pool = [gi for gi in self._mode_eligible_indices() if gi != anchor_b_idx]

        if not pool:
            return [], is_labeled_ref

        space = self._effective_space()
        rf_prox = self._report.diagnostics.rf_proximity_matrix if space == "rf_proximity" else None
        X_repr = self._get_active_repr_matrix()
        bout_ids = [int(rec.bout_id) for rec in records]
        matches = nearest_bouts(
            anchor_b_idx,
            pool,
            X_repr=X_repr,
            rf_prox=rf_prox,
            limit=max(0, int(limit)),
            bout_ids=bout_ids,
            include_anchor=False,
        )
        return [(m.bout_idx, m.similarity_pct) for m in matches], is_labeled_ref

    def _update_closest_bouts_panel(self, anchor_b_idx: int | None) -> None:
        """Refresh the bottom-right Closest Bouts comparison list (up to 10 neighbors)."""
        if (
            anchor_b_idx is None
            or self._report is None
            or self._mode == "videos"
            or not (0 <= anchor_b_idx < len(self._report.feature_matrix.records))
        ):
            self.closest_bouts_panel.set_empty(
                eyebrow="CLOSEST BOUTS",
                summary="Select a bout to compare",
                filter_enabled=False,
            )
            return

        neighbors, is_labeled_ref = self._compute_closest_bouts(
            anchor_b_idx, limit=MAX_CLOSEST_BOUTS
        )
        eyebrow = "CLOSEST LABELED BOUTS" if is_labeled_ref else "CLOSEST BOUTS"
        n_btn = (
            min(DEFAULT_NEAREST_BOUTS_LIMIT, len(self._mode_eligible_indices()))
            if neighbors
            else DEFAULT_NEAREST_BOUTS_LIMIT
        )
        if self._mode == "predict":
            filter_text = f"Similar Preds ({n_btn})"
            filter_tooltip = (
                f"Filter the main predictions table to the {n_btn} nearest predicted bouts "
                "kinematically similar to the current working bout"
            )
        else:
            filter_text = f"Filter ({n_btn})"
            filter_tooltip = "Filter the main table to the nearest kinematically similar bouts"

        if not neighbors:
            self.closest_bouts_panel.set_empty(
                eyebrow=eyebrow,
                summary="No other bouts to compare",
                filter_text=filter_text,
                filter_tooltip=filter_tooltip,
                filter_enabled=False,
            )
            return

        records = self._report.feature_matrix.records
        anchor_rec = records[anchor_b_idx]
        cls_counts: dict[str, int] = {}
        for gi, _ in neighbors:
            cname = records[gi].class_name
            cls_counts[cname] = cls_counts.get(cname, 0) + 1
        maj_cls, maj_cnt = max(cls_counts.items(), key=lambda kv: kv[1])
        n_tot = len(neighbors)
        summary = (
            f"{maj_cnt} of {n_tot} match {maj_cls}"
            if maj_cls == anchor_rec.class_name
            else f"{maj_cnt} of {n_tot} are {maj_cls}"
        )

        cmap = self._behavior_color_hex_map()
        display_rows: list[ClosestBoutRowDisplay] = []
        for gi, sim_pct in neighbors:
            rec = records[gi]
            cls_hex = cmap.get(
                rec.class_name,
                AMBER_ACCENT if rec.is_positive else SLATE_STEEL_ACCENT,
            )
            anim_lbl = self._animal_display_text(rec.video, rec.identity)
            short_clip = _short_video_name(rec.video)
            m_cage = _CAGE_DATE_RE.search(rec.video)
            if m_cage:
                short_clip = f"{m_cage.group(1)} • {m_cage.group(3)}"
            display_rows.append(
                ClosestBoutRowDisplay(
                    bout_idx=gi,
                    class_name=rec.class_name,
                    class_hex=cls_hex,
                    class_tooltip=(
                        f"Bout #{rec.bout_id} - {rec.class_name} ({rec.source}) - click to inspect"
                    ),
                    clip_text=f"{short_clip} • {anim_lbl}",
                    clip_tooltip=(
                        f"{rec.video} • {anim_lbl} • Frames {rec.start_frame}-{rec.end_frame}"
                    ),
                    duration_text=f"{frames_to_seconds(rec.duration_frames, self._video_fps(rec.video)):.1f} s",
                    similarity_text=f"{sim_pct}%",
                )
            )
        self.closest_bouts_panel.set_neighbors(
            display_rows,
            eyebrow=eyebrow,
            summary=summary,
            filter_text=filter_text,
            filter_tooltip=filter_tooltip,
            filter_enabled=True,
        )

    def _on_closest_bout_clicked(self, row: int, _col: int) -> None:
        """Inspect or jump JABS to the bout at ``row`` in Closest Bouts."""
        b_idx = self.closest_bouts_panel.bout_idx_at_row(row)
        if b_idx is not None:
            self._on_closest_bout_idx_clicked(b_idx)

    def _on_closest_bout_idx_clicked(self, b_idx: int) -> None:
        """Inspect a clicked neighbor bout index, or jump JABS to a labeled reference neighbor."""
        if self._report is None:
            return
        self._cancel_pending_auto_advance()
        records = self._report.feature_matrix.records
        if not (0 <= b_idx < len(records)):
            return
        rec = records[b_idx]
        if rec.bout_id in self._deleted_bout_ids:
            return
        if b_idx in set(self._mode_eligible_indices()):
            self._on_scatter_point_clicked(b_idx, seek_and_mark=True)
            return
        if rec.source != "labeled" or rec.bout_id in self._unlabeled_bout_ids:
            return
        self._seek_bout_in_main_window(rec, b_idx=b_idx, mark_viewed=False, bring_to_front=True)
        self.status_summary_label.setText(
            f"Comparing labeled Bout #{rec.bout_id} ({rec.class_name}) in JABS - "
            "working bout unchanged"
        )

    def _select_cluster_cohort(self, cluster_id: int) -> None:
        if self._report is None:
            return
        cl = self._report.embedding.cluster_labels
        eligible = self._mode_eligible_indices()
        chosen = [gi for gi in eligible if int(cl[gi]) == int(cluster_id)]
        self._apply_custom_selection(chosen, f"Group {cluster_id}")

    def _select_same_track_cohort(self, b_idx: int | None = None) -> None:
        if self._report is None:
            return
        anchor = self._selected_bout_idx if b_idx is None else int(b_idx)
        records = self._report.feature_matrix.records
        if anchor is None or not (0 <= anchor < len(records)):
            return
        ref = records[anchor]
        eligible = self._mode_eligible_indices()
        chosen = sorted(
            (
                gi
                for gi in eligible
                if records[gi].video == ref.video
                and int(records[gi].identity) == int(ref.identity)
            ),
            key=lambda gi: records[gi].start_frame,
        )
        anim_lbl = self._animal_display_text(ref.video, ref.identity)
        self._apply_custom_selection(
            chosen,
            f"{_short_video_name(ref.video).split(' • ')[0]} {anim_lbl}",
            preserve_order=True,
        )

    def _select_same_video_cohort(self, b_idx: int | None = None) -> None:
        if self._report is None:
            return
        anchor = self._selected_bout_idx if b_idx is None else int(b_idx)
        records = self._report.feature_matrix.records
        if anchor is None or not (0 <= anchor < len(records)):
            return
        ref = records[anchor]
        eligible = self._mode_eligible_indices()
        chosen = sorted(
            (gi for gi in eligible if records[gi].video == ref.video),
            key=lambda gi: (int(records[gi].identity), records[gi].start_frame),
        )
        self._apply_custom_selection(
            chosen,
            _short_video_name(ref.video),
            preserve_order=True,
        )

    def _select_current_jabs_video_cohort(self) -> None:
        if self._report is None or self._central_widget is None:
            return
        loaded_name = self._loaded_video_name()
        if loaded_name is None:
            self.status_summary_label.setText("No video currently loaded in JABS Player.")
            return
        records = self._report.feature_matrix.records
        eligible = self._mode_eligible_indices()
        chosen = sorted(
            (gi for gi in eligible if Path(records[gi].video).name == loaded_name),
            key=lambda gi: (int(records[gi].identity), records[gi].start_frame),
        )
        self._apply_custom_selection(
            chosen,
            f"JABS Video: {_short_video_name(loaded_name)}",
            preserve_order=True,
        )

    def _quick_slice_matches(self, slice_key: str) -> tuple[list[int], str]:
        if self._report is None:
            return [], slice_key
        eligible = self._mode_eligible_indices()
        records = self._report.feature_matrix.records
        diag = self._report.diagnostics

        if slice_key == "high_doubt":
            return (
                [gi for gi in eligible if float(diag.confusion_scores[gi]) >= 0.65],
                "High Doubt ≥65%",
            )
        if slice_key == "borderline":
            return (
                [
                    gi
                    for gi in eligible
                    if 0.35 <= float(diag.oof_mean_probs[gi]) <= 0.65
                    or 0.45 <= float(diag.confusion_scores[gi]) < 0.65
                ],
                "Borderline Grey-Zone",
            )
        if slice_key == "boundary":
            return (
                [
                    gi
                    for gi in eligible
                    if (
                        diag.suggested_trim_bounds[gi] is not None
                        or diag.suggested_split_frame[gi] is not None
                        or records[gi].postproc_fragility >= 0.35
                    )
                ],
                "Boundary / Split",
            )
        if slice_key == "outliers":
            return (
                [
                    gi
                    for gi in eligible
                    if int(diag.outlier_votes[gi]) >= 3 or float(diag.outlier_scores[gi]) >= 0.78
                ],
                "Kinematic Outliers",
            )
        if slice_key == "ood":
            return (
                [gi for gi in eligible if float(diag.ood_scores[gi]) >= 0.80],
                "Novel / OOD",
            )
        if slice_key == "label_edges":
            return (
                [gi for gi in eligible if self._bout_is_label_halo(gi)],
                "Label Edge / Halo",
            )
        if slice_key == "short_flickers":
            return (
                [gi for gi in eligible if records[gi].duration_frames < 15],
                "Short Flickers <0.5s",
            )
        if slice_key == "long_bouts":
            return (
                [gi for gi in eligible if records[gi].duration_frames > 150],
                "Long Bouts >5.0s",
            )
        if slice_key.startswith("class:"):
            cls_name = slice_key.split(":", 1)[1]
            return (
                [gi for gi in eligible if records[gi].class_name == cls_name],
                f"Class: {cls_name}",
            )
        return [], slice_key

    def _select_quick_slice(self, slice_key: str) -> None:
        matched, label = self._quick_slice_matches(slice_key)
        self._apply_custom_selection(matched, label)

    def _populate_quick_select_menu(self) -> None:
        menu = self.quick_select_menu
        for sub in self._quick_select_submenus:
            self._menu_help.detach(sub)
            if _shiboken_is_valid(sub):
                sub.deleteLater()
        self._quick_select_submenus.clear()
        menu.clear()
        if self._report is None:
            act = menu.addAction("Loading bouts…")
            act.setEnabled(False)
            return

        records = self._report.feature_matrix.records
        emb = self._report.embedding
        eligible = self._mode_eligible_indices()

        # 1. Similarity & Animal/Video Context
        if self._selected_bout_idx is not None and 0 <= self._selected_bout_idx < len(records):
            sel_rec = records[self._selected_bout_idx]
            anim_lbl = self._animal_display_text(sel_rec.video, sel_rec.identity)
            act_sim = menu.addAction(f"15 Nearest Similar to #{sel_rec.bout_id} (N)")
            act_sim.setToolTip(
                "Filters the table and 2D map to the 15 bouts whose posture and motion most closely match the current bout."
            )
            act_sim.triggered.connect(lambda: self._select_nearest_similar_bouts(15))

            n_trk = sum(
                1
                for gi in eligible
                if records[gi].video == sel_rec.video
                and int(records[gi].identity) == int(sel_rec.identity)
            )
            act_trk = menu.addAction(
                f"Same Animal Track ({_short_video_name(sel_rec.video).split(' • ')[0]} • {anim_lbl} - {n_trk})"
            )
            act_trk.setToolTip(
                "Shows only bouts from this same mouse in this same recording so you can inspect one track in context."
            )
            act_trk.setEnabled(n_trk > 0)
            act_trk.triggered.connect(
                lambda: self._select_same_track_cohort(self._selected_bout_idx)
            )

            n_vid = sum(1 for gi in eligible if records[gi].video == sel_rec.video)
            act_vid = menu.addAction(f"Same Video ({_short_video_name(sel_rec.video)} - {n_vid})")
            act_vid.setToolTip("Shows all bouts across every mouse in this recording.")
            act_vid.setEnabled(n_vid > 0)
            act_vid.triggered.connect(
                lambda: self._select_same_video_cohort(self._selected_bout_idx)
            )

        loaded_name = self._loaded_video_name()
        if loaded_name is not None:
            n_jvid = sum(1 for gi in eligible if Path(records[gi].video).name == loaded_name)
            act_jv = menu.addAction(
                f"Current Video in JABS Player ({_short_video_name(loaded_name)} - {n_jvid})"
            )
            act_jv.setToolTip(
                "Shows only bouts from whichever recording is currently open in the main JABS video window."
            )
            act_jv.setEnabled(n_jvid > 0)
            act_jv.triggered.connect(self._select_current_jabs_video_cohort)

        menu.addSeparator()

        # 2. Primary Diagnostic & Duration Slices (top 5 directly; advanced slices in submenu)
        slice_tips = {
            "high_doubt": (
                "Shows bouts with strong disagreement between the model and current labels "
                "(65% or higher doubt score), best for catching mislabels."
            ),
            "borderline": (
                "Shows bouts where the classifier is near 50/50 uncertainty "
                "(35%-65% confidence), which are the highest-value examples to label next."
            ),
            "label_edges": (
                "Shows predicted bouts touching or right next to an existing human label, "
                "useful for checking start and end frame boundaries."
            ),
            "short_flickers": (
                "Shows very brief bouts under 0.5 seconds (fewer than 15 frames), "
                "often quick false alarms or brief noise."
            ),
            "long_bouts": (
                "Shows extended bouts longer than 5.0 seconds (more than 150 frames), "
                "useful for spotting merged bouts or sustained behavior."
            ),
            "boundary": (
                "Shows bouts whose start or end frames appear shifted or that dip in the middle "
                "and may need trimming or splitting."
            ),
            "outliers": (
                "Shows bouts with unusual mouse posture or speed flagged by at least 3 of 5 "
                "independent outlier checks."
            ),
            "ood": (
                "Shows predictions whose movement pattern looks different from all existing "
                "human-labeled bouts."
            ),
        }
        for key, title in (
            ("high_doubt", "Flagged / Needs Check (≥65%)"),
            ("borderline", "Borderline Confidence (35%-65%)"),
            ("label_edges", "Label Edges (Onset/Offset)"),
            ("short_flickers", "Short Flickers (<0.5 s)"),
            ("long_bouts", "Long Bouts (>5.0 s)"),
        ):
            matched, _ = self._quick_slice_matches(key)
            act = menu.addAction(f"{title} ({len(matched)})")
            act.setToolTip(slice_tips[key])
            act.setEnabled(len(matched) > 0)
            act.triggered.connect(lambda _c=False, k=key: self._select_quick_slice(k))

        more_menu = menu.addMenu("More slices…")
        self._quick_select_submenus.append(more_menu)
        more_menu.menuAction().setToolTip(
            "Additional diagnostic subsets: boundary trim or split candidates, kinematic outliers, and novel movements."
        )
        for key, title in (
            ("boundary", "Boundary Trim & Split Candidates"),
            ("outliers", "Kinematic Outliers (≥3/5 Votes)"),
            ("ood", "Novel / Unseen Kinematics"),
        ):
            matched, _ = self._quick_slice_matches(key)
            act = more_menu.addAction(f"{title} ({len(matched)})")
            act.setToolTip(slice_tips[key])
            act.setEnabled(len(matched) > 0)
            act.triggered.connect(lambda _c=False, k=key: self._select_quick_slice(k))
        self._attach_menu_hover_tooltips(more_menu)

        menu.addSeparator()

        # 3. Movement Groups submenu
        cl_menu = menu.addMenu(f"By Movement Group (1\u2013{emb.optimal_k})")
        self._quick_select_submenus.append(cl_menu)
        cl_menu.menuAction().setToolTip(
            "Filters the queue and 2D map to one movement sub-type group discovered automatically from mouse posture and motion."
        )
        for cid in sorted(set(emb.cluster_labels[eligible].tolist()) if eligible else []):
            cnt = sum(1 for gi in eligible if int(emb.cluster_labels[gi]) == int(cid))
            top_f = emb.cluster_top_features.get(int(cid), [])
            hint = f" - {_plain_feature_label(top_f[0][0], 18)}" if top_f else ""
            act_c = cl_menu.addAction(f"Group {cid} ({cnt}){hint[:28]}")
            feat_note = f" (driven by {_plain_feature_label(top_f[0][0], 32)})." if top_f else "."
            act_c.setToolTip(f"Shows only bouts assigned to Movement Group {cid}{feat_note}")
            act_c.triggered.connect(lambda _c=False, c=int(cid): self._select_cluster_cohort(c))
        self._attach_menu_hover_tooltips(cl_menu)

        # 4. Behavior Class submenu
        cls_menu = menu.addMenu("By Behavior Class")
        self._quick_select_submenus.append(cls_menu)
        cls_menu.menuAction().setToolTip(
            "Filters the queue and 2D map to a single behavior class."
        )
        for cls_name in sorted({records[gi].class_name for gi in eligible}):
            cnt = sum(1 for gi in eligible if records[gi].class_name == cls_name)
            act_cls = cls_menu.addAction(f"{cls_name} ({cnt})")
            act_cls.setToolTip(f"Shows only bouts currently assigned to the {cls_name} class.")
            act_cls.triggered.connect(
                lambda _c=False, cn=cls_name: self._select_quick_slice(f"class:{cn}")
            )
        self._attach_menu_hover_tooltips(cls_menu)

        if self._lasso_selected_indices:
            menu.addSeparator()
            act_clr = menu.addAction("✕ Clear Active Selection (Esc)")
            act_clr.setToolTip(
                "Removes the active Focus slice or 2D map selection so all bouts in the current tab are shown again."
            )
            act_clr.triggered.connect(self._on_clear_box_filter)

        menu.addSeparator()
        act_vids = menu.addAction("Whole-Video Screener - Videos")
        act_vids.setToolTip(
            "Switches to the Videos tab to rank entire 1-minute recordings by total predicted time, bout count, and tags."
        )
        act_vids.triggered.connect(self._switch_to_videos_mode)

    def _on_scatter_context_menu(self, global_pos: QtCore.QPoint, hit_b_idx: int) -> None:
        if self._mode == "videos":
            if 0 <= hit_b_idx < len(self._video_scatter_names):
                vname = self._video_scatter_names[hit_b_idx]
                self._select_video_by_name(vname, seek_in_jabs=False)
                self._show_video_context_menu(global_pos, vname, from_scatter=True)
            else:
                self._show_video_context_menu(global_pos, None, from_scatter=True)
            return
        if self._report is None:
            return
        if hit_b_idx >= 0:
            self._on_scatter_point_clicked(hit_b_idx, seek_and_mark=False)
            self._show_bout_context_menu(global_pos, hit_b_idx, from_scatter=True)
        else:
            self._show_bout_context_menu(global_pos, None, from_scatter=True)

    def _on_table_context_menu(self, local_pos: QtCore.QPoint) -> None:
        self._clear_table_mouse_press_state()
        if self._report is None:
            return
        row = self.table.rowAt(local_pos.y())
        b_idx: int | None = None
        sel_rows = {it.row() for it in self.table.selectedItems()}
        keep_multi_sel = len(sel_rows) >= 2 and row in sel_rows
        if row >= 0:
            it = self.table.item(row, 0)
            if it is not None:
                b_idx = int(it.data(Qt.ItemDataRole.UserRole))
                if not keep_multi_sel and self.table.currentRow() != row:
                    self._suppress_auto_seek = True
                    try:
                        self.table.selectRow(row)
                    finally:
                        self._suppress_auto_seek = False
                self._pending_click_already_sought_row = None
        self._show_bout_context_menu(
            self.table.viewport().mapToGlobal(local_pos), b_idx, from_scatter=False
        )

    def _on_closest_bouts_context_menu(self, local_pos: QtCore.QPoint) -> None:
        """Open context menu for a row in Closest Bouts without changing working bout."""
        if self._report is None:
            return
        row = self.closest_bouts_table.rowAt(local_pos.y())
        if row < 0:
            return
        it = self.closest_bouts_table.item(row, 0)
        raw_idx = it.data(Qt.ItemDataRole.UserRole) if it is not None else None
        if raw_idx is None:
            return
        b_idx = int(raw_idx)
        global_pos = self.closest_bouts_table.viewport().mapToGlobal(local_pos)
        if b_idx not in set(self._mode_eligible_indices()):
            self._show_closest_ref_context_menu(global_pos, b_idx)
            return
        self._show_bout_context_menu(global_pos, b_idx, from_scatter=False)

    def _show_closest_ref_context_menu(self, global_pos: QtCore.QPoint, b_idx: int) -> None:
        """Show safe read-only actions for a labeled reference row in Predictions mode."""
        if self._report is None:
            return
        records = self._report.feature_matrix.records
        if not (0 <= b_idx < len(records)):
            return
        rec = records[b_idx]
        menu = QtWidgets.QMenu(self)

        act_jump = menu.addAction(f"Jump JABS to Reference Bout #{rec.bout_id}")
        act_jump.setEnabled(self._central_widget is not None)
        act_jump.triggered.connect(
            lambda _c=False, r=rec, idx=b_idx: self._seek_bout_in_main_window(
                r, b_idx=idx, mark_viewed=False, bring_to_front=True
            )
        )

        act_sim = menu.addAction(f"Select 15 Nearest Similar Predictions to #{rec.bout_id}")
        act_sim.setEnabled(bool(self._mode_eligible_indices()))
        act_sim.triggered.connect(
            lambda _c=False, idx=b_idx: self._select_nearest_similar_bouts(15, idx)
        )

        menu.addSeparator()
        act_copy = menu.addAction("Copy Bout Info")
        act_copy.triggered.connect(lambda _c=False, idx=b_idx: self._copy_bout_info(idx))

        act_copy_vid = menu.addAction("Copy Video Name")
        act_copy_vid.triggered.connect(lambda _c=False, v=rec.video: self._copy_video_name(v))

        if menu.actions():
            menu.exec(global_pos)

    def _set_clipboard(self, text: str, status: str) -> None:
        """Write ``text`` to the system clipboard and update the status bar."""
        clipboard = QtWidgets.QApplication.clipboard()
        if clipboard is None:
            return
        clipboard.setText(text)
        self.status_summary_label.setText(status)

    def _format_bout_info(self, rec: BoutRecord) -> str:
        """Format one bout as ``(video, animal_id, start_frame, end_frame)`` TSV."""
        return format_bout_tsv_row(
            rec.video,
            self._resolve_animal_id(rec.video, rec.identity),
            rec.start_frame,
            rec.end_frame,
        )

    def _copy_bout_info(self, b_idx: int) -> None:
        """Copy one bout's video, animal ID, start frame, and end frame to the clipboard."""
        if self._report is None:
            return
        records = self._report.feature_matrix.records
        if not (0 <= b_idx < len(records)):
            return
        rec = records[b_idx]
        anim_lbl = self._animal_display_text(rec.video, rec.identity)
        self._set_clipboard(
            self._format_bout_info(rec),
            f"Copied bout info: {_short_video_name(rec.video)} | {anim_lbl} | "
            f"frames {int(rec.start_frame)}-{int(rec.end_frame)}",
        )

    def _copy_bouts_info(self, bout_indices: Sequence[int]) -> None:
        """Copy selected bouts' video, animal ID, and frame ranges as TSV to clipboard."""
        if self._report is None:
            return
        records = self._report.feature_matrix.records
        unique_indices = sorted(
            {
                int(idx)
                for idx in bout_indices
                if 0 <= int(idx) < len(records)
                and records[int(idx)].bout_id not in self._deleted_bout_ids
            }
        )
        if not unique_indices:
            return
        recs = sorted(
            (records[idx] for idx in unique_indices),
            key=lambda r: (
                r.video,
                int(r.identity),
                int(r.start_frame),
                int(r.end_frame),
                int(r.bout_id),
            ),
        )
        rows = [
            (
                rec.video,
                self._resolve_animal_id(rec.video, rec.identity),
                rec.start_frame,
                rec.end_frame,
            )
            for rec in recs
        ]
        self._set_clipboard(
            format_bouts_tsv(rows, header=DEFAULT_BOUTS_TSV_HEADER),
            f"Copied info for {len(recs)} selected bouts "
            "(video, animal_id, start_frame, end_frame)",
        )

    def _copy_video_name(self, video: str) -> None:
        """Copy a video filename to the system clipboard."""
        if video:
            self._set_clipboard(video, f"Copied video name: {video}")

    def _video_focal_tsv_row(self, rec: VideoSummaryRecord) -> str:
        """Format a video's active focal event as ``(video, animal_id, start_frame, end_frame)`` TSV."""
        focal = rec.focal_event_for(
            self._video_preset, self._video_source, active_tags=self._selected_video_tag_filters
        )
        return format_bout_tsv_row(
            rec.video,
            self._resolve_animal_id(rec.video, focal.identity),
            focal.start_frame,
            focal.end_frame,
        )

    def _collect_video_panel_spans(
        self, rec: VideoSummaryRecord
    ) -> list[tuple[int, int, int, str]]:
        """Collect sorted ``(identity, start_frame, end_frame, kind)`` spans shown on the video panel."""
        return collect_video_panel_spans(rec, source=self._video_source)

    def _copy_video_info(self, video: str) -> None:
        """Copy one video's focal animal and frame range as TSV to the clipboard."""
        rec = self._get_video_record(video)
        if rec is None:
            return
        focal = rec.focal_event_for(
            self._video_preset, self._video_source, active_tags=self._selected_video_tag_filters
        )
        anim_lbl = self._animal_display_text(rec.video, focal.identity)
        self._set_clipboard(
            self._video_focal_tsv_row(rec),
            f"Copied video info: {_short_video_name(rec.video)} | {anim_lbl} | "
            f"frames {int(focal.start_frame)}-{int(focal.end_frame)}",
        )

    def _copy_video_all_bouts_info(self, video: str) -> None:
        """Copy all active bouts/labels/comments shown on the video panel as TSV to clipboard."""
        rec = self._get_video_record(video)
        if rec is None:
            return
        spans = self._collect_video_panel_spans(rec)
        if not spans:
            self._copy_video_info(video)
            return
        rows = [
            (rec.video, self._resolve_animal_id(rec.video, ident), s_f, e_f, kind)
            for ident, s_f, e_f, kind in spans
        ]
        self._set_clipboard(
            format_bouts_tsv(rows, header=f"{DEFAULT_BOUTS_TSV_HEADER}\ttype"),
            f"Copied all {len(spans)} panel spans for {_short_video_name(rec.video)}",
        )

    def _copy_videos_info(self, video_names: Sequence[str]) -> None:
        """Copy selected videos' focal animal and frame ranges as TSV to clipboard."""
        unique_recs: list[VideoSummaryRecord] = []
        seen_names: set[str] = set()
        for vname in sorted(video_names):
            if vname in seen_names:
                continue
            rec = self._get_video_record(vname)
            if rec is not None:
                seen_names.add(vname)
                unique_recs.append(rec)
        if not unique_recs:
            return
        rows = []
        for rec in unique_recs:
            focal = rec.focal_event_for(
                self._video_preset,
                self._video_source,
                active_tags=self._selected_video_tag_filters,
            )
            rows.append(
                (
                    rec.video,
                    self._resolve_animal_id(rec.video, focal.identity),
                    focal.start_frame,
                    focal.end_frame,
                )
            )
        self._set_clipboard(
            format_bouts_tsv(rows, header=DEFAULT_BOUTS_TSV_HEADER),
            f"Copied info for {len(unique_recs)} selected videos "
            "(video, animal_id, start_frame, end_frame)",
        )

    def _copy_scrubbed_frame_info(self) -> None:
        """Copy the currently scrubbed frame location as TSV to the clipboard."""
        if self._mode == "videos":
            rec = self._get_video_record(self._selected_video_name)
            if rec is None or self._video_scrubbed_frame is None:
                return
            focal = rec.focal_event_for(
                self._video_preset,
                self._video_source,
                active_tags=self._selected_video_tag_filters,
            )
            ident_val = (
                self._video_scrubbed_identity
                if self._video_scrubbed_identity is not None
                else focal.identity
            )
            anim_id = self._resolve_animal_id(rec.video, ident_val)
            f_val = int(self._video_scrubbed_frame)
            self._set_clipboard(
                format_bout_tsv_row(rec.video, anim_id, f_val, f_val),
                f"Copied scrubbed frame: {_short_video_name(rec.video)} | Animal {anim_id} | f{f_val}",
            )
            return
        if self._report is None or self._selected_bout_idx is None or self._scrubbed_frame is None:
            return
        records = self._report.feature_matrix.records
        if not (0 <= self._selected_bout_idx < len(records)):
            return
        rec_b = records[self._selected_bout_idx]
        anim_id = self._resolve_animal_id(rec_b.video, rec_b.identity)
        f_val = int(self._scrubbed_frame)
        self._set_clipboard(
            format_bout_tsv_row(rec_b.video, anim_id, f_val, f_val),
            f"Copied scrubbed frame: {_short_video_name(rec_b.video)} | Animal {anim_id} | f{f_val}",
        )

    def _mark_videos_seen(self, video_names: Sequence[str]) -> None:
        """Batch-mark selected videos as Seen with one table/scatter refresh."""
        self._apply_videos_seen(
            video_names,
            seen=True,
            pin_if_todo=False,
            status_template="✓ Marked {count} selected video(s) as Seen (saved for this project)",
        )

    def _on_inspection_panel_context_menu(self, global_pos: QtCore.QPoint) -> None:
        """Show quick copy actions on right-click in the inspection header or plot canvas."""
        menu = QtWidgets.QMenu(self)
        if self._mode == "videos":
            rec = self._get_video_record(self._selected_video_name)
            if rec is not None:
                act_info = menu.addAction("Copy Video Info")
                act_info.triggered.connect(lambda _c=False, v=rec.video: self._copy_video_info(v))
                spans = self._collect_video_panel_spans(rec)
                if spans:
                    act_all = menu.addAction(f"Copy All Video Bouts ({len(spans)})")
                    act_all.triggered.connect(
                        lambda _c=False, v=rec.video: self._copy_video_all_bouts_info(v)
                    )
                act_name = menu.addAction("Copy Video Name")
                act_name.triggered.connect(lambda _c=False, v=rec.video: self._copy_video_name(v))
                if self._video_scrubbed_frame is not None:
                    act_f = menu.addAction(f"Copy Scrubbed Frame (f{self._video_scrubbed_frame})")
                    act_f.triggered.connect(self._copy_scrubbed_frame_info)
        elif self._report is not None and self._selected_bout_idx is not None:
            records = self._report.feature_matrix.records
            if 0 <= self._selected_bout_idx < len(records):
                b_idx = self._selected_bout_idx
                rec_b = records[b_idx]
                act_info = menu.addAction("Copy Bout Info")
                act_info.triggered.connect(lambda _c=False, idx=b_idx: self._copy_bout_info(idx))
                act_name = menu.addAction("Copy Video Name")
                act_name.triggered.connect(
                    lambda _c=False, v=rec_b.video: self._copy_video_name(v)
                )
                if self._scrubbed_frame is not None:
                    act_f = menu.addAction(f"Copy Scrubbed Frame (f{self._scrubbed_frame})")
                    act_f.triggered.connect(self._copy_scrubbed_frame_info)
        if menu.actions():
            menu.exec(global_pos)

    def _show_bout_context_menu(
        self,
        global_pos: QtCore.QPoint,
        b_idx: int | None,
        *,
        from_scatter: bool = False,
    ) -> None:
        """Build and show context actions for the bout table or 2D scatter map."""
        if self._report is None:
            return
        menu = QtWidgets.QMenu(self)
        records = self._report.feature_matrix.records
        emb = self._report.embedding
        eligible = self._mode_eligible_indices()

        if b_idx is not None and 0 <= b_idx < len(records):
            rec = records[b_idx]
            cid = int(emb.cluster_labels[b_idx])
            anim_lbl = self._animal_display_text(rec.video, rec.identity)

            act_k15 = menu.addAction(f"Select 15 Nearest Similar to #{rec.bout_id} (N)")
            act_k15.triggered.connect(lambda: self._select_nearest_similar_bouts(15, b_idx))

            act_k30 = menu.addAction(f"Select 30 Nearest Similar to #{rec.bout_id}")
            act_k30.triggered.connect(lambda: self._select_nearest_similar_bouts(30, b_idx))

            n_cid = sum(1 for gi in eligible if int(emb.cluster_labels[gi]) == cid)
            act_cl = menu.addAction(f"Select Group {cid} ({n_cid} bouts)")
            act_cl.setEnabled(n_cid > 0)
            act_cl.triggered.connect(lambda: self._select_cluster_cohort(cid))

            n_trk = sum(
                1
                for gi in eligible
                if records[gi].video == rec.video
                and int(records[gi].identity) == int(rec.identity)
            )
            act_trk = menu.addAction(
                f"Select Same Animal Track ({anim_lbl} — {n_trk} bouts, chronological)"
            )
            act_trk.setEnabled(n_trk > 0)
            act_trk.triggered.connect(lambda: self._select_same_track_cohort(b_idx))

            n_vid = sum(1 for gi in eligible if records[gi].video == rec.video)
            act_vid = menu.addAction(
                f"Select Same Video ({_short_video_name(rec.video)} — {n_vid} bouts)"
            )
            act_vid.setEnabled(n_vid > 0)
            act_vid.triggered.connect(lambda: self._select_same_video_cohort(b_idx))

            act_cls = menu.addAction(f"Filter Class: {rec.class_name}")
            act_cls.triggered.connect(
                lambda _c=False, cn=rec.class_name: self._set_class_filter(f"class:{cn}")
            )

            menu.addSeparator()
            is_rev = rec.bout_id in self._reviewed_bout_ids
            act_ex = menu.addAction(
                f"↺ Unmark Bout #{rec.bout_id} as Seen (V)"
                if is_rev
                else f"✓ Mark Bout #{rec.bout_id} as Seen (V)"
            )
            act_ex.triggered.connect(lambda: self._toggle_bout_examined(b_idx))

            act_copy = menu.addAction("Copy Bout Info")
            act_copy.triggered.connect(lambda _c=False, idx=b_idx: self._copy_bout_info(idx))

            act_copy_vid = menu.addAction("Copy Video Name")
            act_copy_vid.triggered.connect(lambda _c=False, v=rec.video: self._copy_video_name(v))

        batch_targets, batch_source_lbl = self._resolve_batch_target_bouts(
            prefer_visible_fallback=False
        )
        if batch_targets:
            if menu.actions():
                menu.addSeparator()
            n_sel = len(batch_targets)
            batch_sub = menu.addMenu(f"Batch Label {n_sel} Selected Bouts")
            self._populate_batch_actions_menu(batch_sub, batch_targets, batch_source_lbl)

            act_ex_all = menu.addAction(f"✓ Mark All {n_sel} Selected Bouts as Seen")
            act_ex_all.triggered.connect(
                lambda _c=False, idxs=list(batch_targets): self._mark_cohort_examined(idxs)
            )

            act_copy_all = menu.addAction(f"Copy Info for {n_sel} Selected Bouts")
            act_copy_all.triggered.connect(
                lambda _c=False, idxs=list(batch_targets): self._copy_bouts_info(idxs)
            )

        if menu.actions() and (
            self._scatter_view_limits is not None
            or self._lasso_selected_indices
            or self._has_active_category_filter()
        ):
            menu.addSeparator()
        if self._scatter_view_limits is not None:
            act_rz = menu.addAction("⟲ Reset 2D Map Zoom (0)")
            act_rz.triggered.connect(self._reset_scatter_zoom)
        if self._lasso_selected_indices:
            act_clr = menu.addAction("✕ Clear Active Selection (Esc)")
            act_clr.triggered.connect(self._on_clear_box_filter)
        if self._has_active_category_filter():
            act_all_cls = menu.addAction("✕ Reset Category Filters (Esc)")
            act_all_cls.triggered.connect(self._on_filter_reset_all)

        if from_scatter and bool(eligible):
            if menu.actions():
                menu.addSeparator()
            act_legend = menu.addAction("Show 2D Map Legend")
            act_legend.setCheckable(True)
            act_legend.setChecked(self._show_map_legend)
            act_legend.toggled.connect(self._on_show_map_legend_toggled)

        if menu.actions():
            menu.exec(global_pos)

    # ------------------------------------------------------------------
    # Instant (< 25 ms) Guarded 1-Click Triage + Auto-Advance + Undo
    # ------------------------------------------------------------------
    def _live_pose_for_video(self, video: str) -> Any | None:
        """Return already-loaded `CentralWidget.pose_est` when `video` is open in JABS (`0 ms`)."""
        if self._central_widget is None:
            return None
        loaded_name = self._loaded_video_name()
        pose_live = self._cw_pose_est()
        if loaded_name is None or pose_live is None:
            return None
        if loaded_name == Path(video).name:
            return pose_live
        return None

    def _build_batch_edit_items(
        self, indices: Sequence[int], *, target_behavior: str
    ) -> list[BatchBoutEditItem]:
        """Build `BatchBoutEditItem` list for `indices` using current in-memory bout state."""
        assert self._report is not None
        return build_batch_edit_items(
            self._report.feature_matrix.records,
            indices,
            target_behavior=target_behavior,
            unlabeled_bout_ids=self._unlabeled_bout_ids,
        )

    def _sync_central_video_labels(self, video_name: str, updated_labels: VideoLabels) -> None:
        """Forward saved central VideoLabels back into the JABS main window when attached."""
        if self._central_widget is not None:
            self._central_widget.sync_external_video_labels(video_name, updated_labels)

    def _evaluate_batch_cv_impact(
        self,
        indices: Sequence[int],
        *,
        action: BatchEditAction,
        target_behavior: str,
    ) -> CVGroupImpact:
        """Simulate cumulative Dual-Class CV impact for a candidate batch subset."""
        assert self._report is not None
        pre_counts = (
            None if self._external_labels_dirty else (self._report.cv_track_counts or None)
        )
        pre_mc = (
            None
            if (self._external_labels_dirty or not self._report.is_multiclass)
            else self._report.mc_counts_by_behavior
        )
        items = self._build_batch_edit_items(indices, target_behavior=target_behavior)
        return evaluate_batch_cv_group_impact(
            self._project,
            self._report.behavior,
            items,
            batch_action=action,
            target_behavior=target_behavior,
            precomputed_track_counts=pre_counts,
            precomputed_mc_counts_by_behavior=pre_mc,
        )

    def _prompt_and_apply_batch_label(
        self,
        target_indices: Sequence[int],
        action: BatchEditAction,
        *,
        source_label: str,
    ) -> None:
        """Show the 3-safeguard batch confirmation dialog and apply if accepted."""
        if self._report is None or self._mode == "videos":
            return
        self._cancel_pending_auto_advance()
        target_beh = self._target_behavior_label() or self._report.behavior
        dlg = _BatchLabelConfirmDialog(
            self,
            action=action,
            target_behavior=target_beh,
            neg_label=self._batch_negative_label(target_beh),
            source_label=source_label,
            records=self._report.feature_matrix.records,
            candidate_indices=target_indices,
            reviewed_bout_ids=self._reviewed_bout_ids,
            unlabeled_bout_ids=self._unlabeled_bout_ids,
            deleted_bout_ids=self._deleted_bout_ids,
            evaluate_impact_fn=lambda idxs: self._evaluate_batch_cv_impact(
                idxs, action=action, target_behavior=target_beh
            ),
            fps_for_video=self._video_fps,
        )
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        chosen = dlg.effective_indices()
        if chosen:
            self._execute_batch_label_action(chosen, action, target_behavior=target_beh)

    def _commit_batch_ui_state(
        self,
        *,
        applied_indices: list[int],
        applied_snaps: list[dict[str, Any]],
        touched_videos: set[str],
        action: BatchEditAction,
        eff_target_beh: str,
        description: str,
        batch_error: Exception | None = None,
    ) -> None:
        """Apply persisted batch changes to in-memory records, UI undo stack, and views."""
        assert self._report is not None
        records = self._report.feature_matrix.records
        diag = self._report.diagnostics
        self._video_report_key = None
        self._video_labels_dirty = True

        for b_idx in applied_indices:
            rec = records[b_idx]
            diag.suggested_trim_bounds[b_idx] = None
            diag.suggested_split_frame[b_idx] = None
            if action == "clear_label":
                if rec.origin_source == "predicted":
                    rec.source = "predicted"
                    rec.behavior = rec.origin_behavior
                    rec.class_name = rec.origin_class_name
                    rec.is_positive = rec.origin_is_positive
                    self._unlabeled_bout_ids.add(rec.bout_id)
                    self._examined_only_bout_ids.discard(rec.bout_id)
                    self._reviewed_bout_ids.add(rec.bout_id)
                    self._pinned_needs_review_bout_ids.add(rec.bout_id)
                    note = "○ Batch cleared label"
                    self._saved_notes_by_bout[rec.bout_id] = note
                    self._examined_store.mark(rec, action="no_label", note=note, persist=False)
                else:
                    self._deleted_bout_ids.add(rec.bout_id)
                    self._unlabeled_bout_ids.discard(rec.bout_id)
                    self._examined_only_bout_ids.discard(rec.bout_id)
                    self._saved_notes_by_bout[rec.bout_id] = "Batch removed label"
                    self._examined_store.unmark(rec, persist=False)
            else:
                new_cls = relabel_record(
                    rec,
                    target_behavior=eff_target_beh,
                    is_positive=(action == "set_behavior"),
                    is_multiclass=self._report.is_multiclass,
                    default_behavior=self._report.behavior,
                )
                self._unlabeled_bout_ids.discard(rec.bout_id)
                self._examined_only_bout_ids.discard(rec.bout_id)
                self._reviewed_bout_ids.add(rec.bout_id)
                self._pinned_needs_review_bout_ids.add(rec.bout_id)
                note = f"✓ Batch marked {new_cls}"
                self._saved_notes_by_bout[rec.bout_id] = note
                self._examined_store.mark(rec, action="batch", note=note, persist=False)

        self._examined_store.save()
        self._pending_recalc_count += len(applied_indices)
        self._update_recalc_button_badge()
        self._refresh_cv_badge_from_project(touched_videos)

        ui_entry: dict[str, Any] = {
            "is_batch": True,
            "disk_mutated": True,
            "description": description,
            "selected_before": self._selected_bout_idx,
            "items": applied_snaps,
            "touched_videos": sorted(touched_videos),
        }
        self._ui_undo_history.append(ui_entry)
        if len(self._ui_undo_history) > 200:
            del self._ui_undo_history[:-200]
        self._update_undo_button()

        self._last_table_multi_sel_count = 0
        self._last_table_multi_sel_rows = ()
        self._populate_table(redraw_scatter_on_change=False)
        self._draw_scatter()
        if (
            self._selected_bout_idx is not None
            and records[self._selected_bout_idx].bout_id in self._deleted_bout_ids
        ):
            self._selected_bout_idx = None
        if self._selected_bout_idx is not None:
            self._update_inspector_card(sync_mc_target=False, redraw_plot=False)
        else:
            self._update_empty_card_state()

        if batch_error is not None:
            self.status_summary_label.setText(
                f"Partial batch save: {len(applied_indices)} bout(s) across "
                f"{len(touched_videos)} video(s) saved before error — Undo [⌘Z]"
            )
            MessageDialog.warning(
                self,
                title="Partial Batch Save Failed",
                message=(
                    f"Saved {len(applied_indices)} bout(s) across {len(touched_videos)} video(s), "
                    f"then hit an error:\n{batch_error}\n\n"
                    "Press Undo (Cmd+Z / Ctrl+Z) to revert the partial batch cleanly."
                ),
            )
            return

        if action == "clear_label":
            msg = (
                f"Cleared manual labels on {len(applied_indices)} bout(s) across "
                f"{len(touched_videos)} video(s) — Undo [⌘Z]"
            )
        else:
            tgt_lbl = (
                eff_target_beh
                if action == "set_behavior"
                else (
                    MULTICLASS_NONE_BEHAVIOR
                    if self._report.is_multiclass
                    else f"Not-{eff_target_beh}"
                )
            )
            msg = (
                f"Batch marked {len(applied_indices)} bout(s) as {tgt_lbl} across "
                f"{len(touched_videos)} video(s) — Undo [⌘Z]"
            )
        self.status_summary_label.setText(msg)

    def _execute_batch_label_action(
        self,
        target_indices: Sequence[int],
        action: BatchEditAction,
        *,
        target_behavior: str | None = None,
    ) -> None:
        """Apply a confirmed batch label action once per video with single-step Undo."""
        if self._report is None:
            return
        self._cancel_pending_auto_advance()
        records = self._report.feature_matrix.records
        diag = self._report.diagnostics
        eff_target_beh = target_behavior or self._target_behavior_label() or self._report.behavior

        selection = select_batch_targets(
            records,
            target_indices,
            deleted_bout_ids=self._deleted_bout_ids,
            unlabeled_bout_ids=self._unlabeled_bout_ids,
        )
        unique_indices = filter_batch_action_indices(selection, action, include_manual=True)
        if not unique_indices:
            return

        item_snaps: list[dict[str, Any]] = []
        live_poses_by_video: dict[str, Any] = {}
        for b_idx in unique_indices:
            rec = records[b_idx]
            self._ensure_origin_snapshot(rec)
            if rec.video not in live_poses_by_video:
                lp = self._live_pose_for_video(rec.video)
                if lp is not None:
                    live_poses_by_video[rec.video] = lp
            item_snaps.append(
                {
                    "b_idx": b_idx,
                    "rec_before": replace(rec),
                    "was_reviewed": rec.bout_id in self._reviewed_bout_ids,
                    "was_examined_only": rec.bout_id in self._examined_only_bout_ids,
                    "was_pinned": rec.bout_id in self._pinned_needs_review_bout_ids,
                    "was_deleted": rec.bout_id in self._deleted_bout_ids,
                    "was_unlabeled": rec.bout_id in self._unlabeled_bout_ids,
                    "prev_note": self._saved_notes_by_bout.get(rec.bout_id),
                    "prev_examined_entry": self._examined_store.find_match(rec),
                    "prev_trim": diag.suggested_trim_bounds[b_idx],
                    "prev_split": diag.suggested_split_frame[b_idx],
                }
            )

        items = self._build_batch_edit_items(unique_indices, target_behavior=eff_target_beh)
        written_videos: list[str] = []

        def _on_video_saved(vid_name: str, updated_labels: VideoLabels) -> None:
            try:
                self._sync_central_video_labels(vid_name, updated_labels)
            except Exception:
                logger.exception("Failed to sync central labels after saving %s", vid_name)
            written_videos.append(vid_name)

        batch_error: Exception | None = None
        batch_snap = None
        self._ignoring_self_label_signal = True
        try:
            batch_snap = apply_batch_bout_edits(
                self._project,
                self._report.behavior,
                items,
                batch_action=action,
                target_behavior=eff_target_beh,
                live_poses_by_video=live_poses_by_video or None,
                undo_stack=self._undo_stack,
                on_video_labels_saved=_on_video_saved,
            )
        except Exception as exc:
            logger.exception("Batch label action %s failed during save", action)
            batch_error = exc
        finally:
            self._ignoring_self_label_signal = False

        if batch_error is not None:
            written_set = set(written_videos)
            if not written_set:
                MessageDialog.error(
                    self,
                    title="Batch Label Failed",
                    message=f"Could not save batch label edits:\n{batch_error}",
                )
                return
            applied_indices = [
                b_idx for b_idx in unique_indices if records[b_idx].video in written_set
            ]
            applied_snaps = [
                snap for snap in item_snaps if records[int(snap["b_idx"])].video in written_set
            ]
            desc = (
                f"batch {action} (partial: {len(applied_indices)} bouts across "
                f"{len(written_set)} videos)"
            )
        else:
            if batch_snap is None or not batch_snap.snapshots:
                return
            applied_indices = unique_indices
            applied_snaps = item_snaps
            written_set = {records[i].video for i in applied_indices}
            desc = batch_snap.description

        self._commit_batch_ui_state(
            applied_indices=applied_indices,
            applied_snaps=applied_snaps,
            touched_videos=written_set,
            action=action,
            eff_target_beh=eff_target_beh,
            description=desc,
            batch_error=batch_error,
        )

    def _finish_fast_inplace_triage_ui(
        self,
        edited_b_idx: int,
        changed_b_indices: list[int],
        *,
        next_b_idx: int | None,
        removed_from_table: bool = False,
        redraw_inspector_plot: bool = False,
        select_span_on_seek: bool = True,
        force_seek_same_track: bool = False,
    ) -> None:
        """Update table rows, inspector, and scatter in `< 5 ms` without rebuilding all rows."""
        assert self._report is not None
        self._cancel_pending_auto_advance()
        records = self._report.feature_matrix.records
        rec = records[edited_b_idx]
        auto_adv = self.auto_advance_action.isChecked() and next_b_idx is not None

        if self._lasso_selected_indices:
            eligible_set = set(self._mode_eligible_indices())
            n_act = sum(1 for gi in self._lasso_selected_indices if gi in eligible_set)
            if n_act == 0:
                self._clear_custom_selection_state()
        self._last_table_multi_sel_count = 0
        self._last_table_multi_sel_rows = ()
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.blockSignals(False)
        self._refresh_active_filter_chips()

        self._update_queue_filter_counts()

        if removed_from_table:
            self._selected_bout_idx = None
            row_to_rm = self._find_table_row_for_bout(edited_b_idx)
            self.table.blockSignals(True)
            self._suppress_auto_seek = True
            try:
                if row_to_rm is not None:
                    self.table.removeRow(row_to_rm)
                self.table.clearSelection()
                self.table.setCurrentCell(-1, -1)
            finally:
                self._suppress_auto_seek = False
                self.table.blockSignals(False)
            self._update_empty_card_state()
        else:
            # In "Reviewed ✓" filter (or when a flipped bout leaves the active category filters),
            # rebuild visible table rows so membership stays synchronized
            edited_row = self._find_table_row_for_bout(edited_b_idx)
            if (
                edited_row is None
                or self._queue_filter == "reviewed"
                or not self._bout_matches_category_filters(edited_b_idx)
            ):
                if auto_adv:
                    still_visible = edited_b_idx in set(self._filtered_bout_indices())
                    self._selected_bout_idx = edited_b_idx if still_visible else None
                    self._populate_table(
                        redraw_scatter_on_change=False,
                        preserve_none_selection=True,
                    )
                else:
                    self._populate_table(redraw_scatter_on_change=False)
            else:
                self._update_table_rows_in_place(changed_b_indices)
                self._update_inspector_card(
                    sync_mc_target=False,
                    redraw_plot=redraw_inspector_plot,
                )

        self._schedule_scatter_redraw()

        if self.auto_seek_action.isChecked():
            if removed_from_table:
                if not self._is_main_window_on_bout_track(rec):
                    self._seek_bout_in_main_window(rec, select_span=False, mark_viewed=False)
            elif not self._is_main_window_on_bout_track(rec) or force_seek_same_track:
                self._seek_bout_in_main_window(
                    rec,
                    select_span=select_span_on_seek,
                    mark_viewed=False,
                )

        if auto_adv and next_b_idx is not None:
            self._schedule_auto_advance(
                expected_selected=self._selected_bout_idx,
                target_b_idx=next_b_idx,
                source="inplace",
            )

    def _mark_current_bout_kept(self) -> None:
        """Verify and keep an existing human label as-is (`< 2 ms`, persists Examined flag, Undoable)."""
        if self._report is None or self._selected_bout_idx is None:
            return
        b_idx = self._selected_bout_idx
        rec = self._report.feature_matrix.records[b_idx]
        self._ensure_origin_snapshot(rec)
        diag = self._report.diagnostics
        next_b_idx = self._peek_next_bout_after_current(b_idx)
        prev_examined_entry = self._examined_store.find_match(rec)

        ui_snap: dict[str, Any] = {
            "disk_mutated": False,
            "b_idx": b_idx,
            "rec_before": replace(rec),
            "was_reviewed": rec.bout_id in self._reviewed_bout_ids,
            "was_examined_only": rec.bout_id in self._examined_only_bout_ids,
            "was_pinned": rec.bout_id in self._pinned_needs_review_bout_ids,
            "was_deleted": rec.bout_id in self._deleted_bout_ids,
            "was_unlabeled": rec.bout_id in self._unlabeled_bout_ids,
            "prev_note": self._saved_notes_by_bout.get(rec.bout_id),
            "prev_examined_entry": prev_examined_entry,
            "prev_trim": diag.suggested_trim_bounds[b_idx],
            "prev_split": diag.suggested_split_frame[b_idx],
            "track_key": None,
            "prev_track_count": None,
            "paired_overlap_ids": [],
            "paired_pinned_ids": [],
        }
        self._ui_undo_history.append(ui_snap)
        if len(self._ui_undo_history) > 200:
            del self._ui_undo_history[:-200]
        self._update_undo_button()

        self._unlabeled_bout_ids.discard(rec.bout_id)
        self._examined_only_bout_ids.discard(rec.bout_id)
        self._reviewed_bout_ids.add(rec.bout_id)
        self._pinned_needs_review_bout_ids.add(rec.bout_id)
        note = f"✓ Kept {rec.class_name}"
        self._saved_notes_by_bout[rec.bout_id] = note
        self._examined_store.mark(rec, action="confirmed", note=note)

        self._finish_fast_inplace_triage_ui(
            b_idx,
            [b_idx],
            next_b_idx=next_b_idx,
            removed_from_table=False,
            redraw_inspector_plot=False,
        )

        anim_lbl = self._animal_display_text(rec.video, rec.identity)
        self.status_summary_label.setText(
            f"{note} on {_short_video_name(rec.video)} ({anim_lbl}) — Undo [⌘Z]"
        )

    def _mark_current_bout_unlabeled(self) -> None:
        """Mark an unlabeled/predicted bout as intentionally No Label (`< 2 ms`, persists Examined flag)."""
        if self._report is None or self._selected_bout_idx is None:
            return
        b_idx = self._selected_bout_idx
        rec = self._report.feature_matrix.records[b_idx]
        self._ensure_origin_snapshot(rec)
        diag = self._report.diagnostics
        next_b_idx = self._peek_next_bout_after_current(b_idx)
        prev_examined_entry = self._examined_store.find_match(rec)

        ui_snap: dict[str, Any] = {
            "disk_mutated": False,
            "b_idx": b_idx,
            "rec_before": replace(rec),
            "was_reviewed": rec.bout_id in self._reviewed_bout_ids,
            "was_examined_only": rec.bout_id in self._examined_only_bout_ids,
            "was_pinned": rec.bout_id in self._pinned_needs_review_bout_ids,
            "was_deleted": rec.bout_id in self._deleted_bout_ids,
            "was_unlabeled": rec.bout_id in self._unlabeled_bout_ids,
            "prev_note": self._saved_notes_by_bout.get(rec.bout_id),
            "prev_examined_entry": prev_examined_entry,
            "prev_trim": diag.suggested_trim_bounds[b_idx],
            "prev_split": diag.suggested_split_frame[b_idx],
            "track_key": None,
            "prev_track_count": None,
            "paired_overlap_ids": [],
            "paired_pinned_ids": [],
        }
        self._ui_undo_history.append(ui_snap)
        if len(self._ui_undo_history) > 200:
            del self._ui_undo_history[:-200]
        self._update_undo_button()

        self._unlabeled_bout_ids.add(rec.bout_id)
        self._examined_only_bout_ids.discard(rec.bout_id)
        self._reviewed_bout_ids.add(rec.bout_id)
        self._pinned_needs_review_bout_ids.add(rec.bout_id)
        note = "○ No label (left unlabeled)"
        self._saved_notes_by_bout[rec.bout_id] = note
        self._examined_store.mark(rec, action="no_label", note=note)

        self._finish_fast_inplace_triage_ui(
            b_idx,
            [b_idx],
            next_b_idx=next_b_idx,
            removed_from_table=False,
            redraw_inspector_plot=False,
        )

        anim_lbl = self._animal_display_text(rec.video, rec.identity)
        self.status_summary_label.setText(
            f"{note} on {_short_video_name(rec.video)} ({anim_lbl}) — Undo [⌘Z]"
        )

    def _on_toggle_examined_v_clicked(self) -> None:
        """Key `[V]`: Toggle persistent Examined flag on the selected bout without editing labels."""
        if self._report is None or self._selected_bout_idx is None or self._mode == "videos":
            return
        self._toggle_bout_examined(self._selected_bout_idx)

    def _toggle_bout_examined(self, b_idx: int) -> None:
        if self._report is None:
            return
        records = self._report.feature_matrix.records
        if not (0 <= b_idx < len(records)):
            return
        rec = records[b_idx]
        self._ensure_origin_snapshot(rec)
        diag = self._report.diagnostics
        next_b_idx = self._peek_next_bout_after_current(b_idx)
        prev_examined_entry = self._examined_store.find_match(rec)
        was_rev = rec.bout_id in self._reviewed_bout_ids

        ui_snap: dict[str, Any] = {
            "disk_mutated": False,
            "b_idx": b_idx,
            "rec_before": replace(rec),
            "was_reviewed": was_rev,
            "was_examined_only": rec.bout_id in self._examined_only_bout_ids,
            "was_pinned": rec.bout_id in self._pinned_needs_review_bout_ids,
            "was_deleted": rec.bout_id in self._deleted_bout_ids,
            "was_unlabeled": rec.bout_id in self._unlabeled_bout_ids,
            "prev_note": self._saved_notes_by_bout.get(rec.bout_id),
            "prev_examined_entry": prev_examined_entry,
            "prev_trim": diag.suggested_trim_bounds[b_idx],
            "prev_split": diag.suggested_split_frame[b_idx],
            "track_key": None,
            "prev_track_count": None,
            "paired_overlap_ids": [],
            "paired_pinned_ids": [],
        }
        self._ui_undo_history.append(ui_snap)
        if len(self._ui_undo_history) > 200:
            del self._ui_undo_history[:-200]
        self._update_undo_button()

        if was_rev:
            self._reviewed_bout_ids.discard(rec.bout_id)
            self._examined_only_bout_ids.discard(rec.bout_id)
            self._unlabeled_bout_ids.discard(rec.bout_id)
            self._pinned_needs_review_bout_ids.discard(rec.bout_id)
            self._saved_notes_by_bout.pop(rec.bout_id, None)
            self._examined_store.unmark(rec)
            status_txt = "↺ Unmarked Seen"
        else:
            self._reviewed_bout_ids.add(rec.bout_id)
            self._examined_only_bout_ids.add(rec.bout_id)
            self._pinned_needs_review_bout_ids.add(rec.bout_id)
            note = "✓ Seen (saved)"
            self._saved_notes_by_bout[rec.bout_id] = note
            self._examined_store.mark(rec, action="examined", note=note)
            status_txt = "✓ Marked Seen"

        self._finish_fast_inplace_triage_ui(
            b_idx,
            [b_idx],
            next_b_idx=next_b_idx if not was_rev else None,
            removed_from_table=False,
            redraw_inspector_plot=False,
        )
        anim_lbl = self._animal_display_text(rec.video, rec.identity)
        self.status_summary_label.setText(
            f"{status_txt} on {_short_video_name(rec.video)} ({anim_lbl}) — Undo [⌘Z]"
        )

    def _mark_cohort_examined(self, indices: list[int]) -> None:
        """Batch-mark a selected cohort of bouts as Examined with a single disk write."""
        if self._report is None or not indices:
            return
        records = self._report.feature_matrix.records
        valid_idxs = [
            gi
            for gi in indices
            if 0 <= gi < len(records) and records[gi].bout_id not in self._deleted_bout_ids
        ]
        if not valid_idxs:
            return
        note = "✓ Examined (saved)"
        to_mark: list[BoutRecord] = []
        for gi in valid_idxs:
            rec = records[gi]
            self._ensure_origin_snapshot(rec)
            self._reviewed_bout_ids.add(rec.bout_id)
            self._examined_only_bout_ids.add(rec.bout_id)
            self._pinned_needs_review_bout_ids.add(rec.bout_id)
            self._saved_notes_by_bout[rec.bout_id] = note
            to_mark.append(rec)
        self._examined_store.mark_many(to_mark, action="examined", note=note)
        self._update_queue_filter_counts()
        self._update_table_rows_in_place(valid_idxs)
        self._update_inspector_card(sync_mc_target=False, redraw_plot=False)
        self._schedule_scatter_redraw()
        self.status_summary_label.setText(
            f"✓ Marked {len(to_mark)} selected bout(s) as Seen (saved for this project)"
        )

    def _on_reset_examined_flags(self, *, all_behaviors: bool = False) -> None:
        """Clear persisted Seen flags for the active behavior or the entire project."""
        scope_beh = None if all_behaviors else self._selected_single_behavior()
        scope_desc = (
            "all behaviors in this project"
            if (all_behaviors or scope_beh is None)
            else f"behavior '{scope_beh}'"
        )
        existing_cnt = self._examined_store.count(behavior=scope_beh)
        if existing_cnt == 0:
            self.status_summary_label.setText(f"No saved Seen flags to reset for {scope_desc}.")
            return
        confirmed = MessageDialog.confirm(
            self,
            title="Reset Seen Flags",
            message=(
                f"Clear {existing_cnt} saved Seen flag(s) for {scope_desc}?\n\n"
                "Your manual JABS annotations are not affected — those bouts will simply "
                "re-enter the To Do queue."
            ),
        )
        if not confirmed:
            return
        cleared = self._examined_store.clear(behavior=scope_beh)
        self._pinned_todo_video_names.clear()
        self._sync_seen_videos_from_store(reload_disk=False)
        if self._report is not None:
            for r in self._report.feature_matrix.records:
                if scope_beh is not None:
                    r_beh = str(getattr(r, "origin_behavior", "") or r.behavior)
                    if r_beh != scope_beh:
                        continue
                self._reviewed_bout_ids.discard(r.bout_id)
                self._examined_only_bout_ids.discard(r.bout_id)
                self._unlabeled_bout_ids.discard(r.bout_id)
                self._pinned_needs_review_bout_ids.discard(r.bout_id)
                self._saved_notes_by_bout.pop(r.bout_id, None)
            self._populate_table(redraw_scatter_on_change=False)
            self._draw_scatter()
        if self._video_report is not None:
            self._update_video_filter_counts()
            self._refresh_video_tag_filter_button()
            self._populate_video_table(redraw_scatter_on_change=False)
            if self._mode == "videos":
                self._draw_video_scatter()
        self.status_summary_label.setText(
            f"↺ Cleared {cleared} saved Seen flag(s) for {scope_desc}."
        )

    def _execute_guarded_edit(
        self,
        action: EditAction,
        *,
        target_is_positive: bool | None = None,
        target_behavior: str | None = None,
        trim_bounds: tuple[int, int] | None = None,
        split_frame: int | None = None,
    ) -> None:
        if self._report is None or self._selected_bout_idx is None:
            return
        b_idx = self._selected_bout_idx
        rec = self._report.feature_matrix.records[b_idx]
        self._ensure_origin_snapshot(rec)
        diag = self._report.diagnostics
        src_is_pred = not is_manual_label(rec, self._unlabeled_bout_ids)
        behavior = (
            target_behavior
            or (rec.behavior if rec.behavior and rec.behavior != "None" else None)
            or self._report.behavior
        )
        precomputed_counts = self._report.cv_track_counts or None
        pair_opposite = self.pair_opposite_action.isChecked()

        impact = evaluate_cv_group_impact(
            self._project,
            behavior,
            video=rec.video,
            identity=rec.identity,
            action=action,
            start_frame=rec.start_frame,
            end_frame=rec.end_frame,
            current_is_positive=rec.is_positive,
            target_is_positive=target_is_positive,
            target_behavior=target_behavior,
            trim_bounds=trim_bounds,
            source_is_predicted=src_is_pred,
            precomputed_track_counts=precomputed_counts,
            precomputed_mc_counts_by_behavior=self._report.mc_counts_by_behavior,
            find_pairing_candidate=(action == "promote_prediction" and pair_opposite),
        )

        if not impact.safe_to_apply and impact.warning_message:
            ok = MessageDialog.confirm(
                self,
                title="CV Group Guard Warning (Dual-Class CV)",
                message=f"{impact.warning_message}\n\nApply this edit anyway?",
            )
            if not ok:
                return

        origin_src = str(getattr(rec, "origin_source", rec.source))
        keep_row_on_delete = action == "delete" and origin_src == "predicted"

        # Determine next bout in the current visible table BEFORE mutating filter membership
        next_b_idx = self._peek_next_bout_after_current(
            b_idx, for_delete=(action == "delete" and not keep_row_on_delete)
        )

        track_key = (rec.video, int(rec.identity))
        prev_track_count = (
            self._report.cv_track_counts.get(track_key)
            if self._report.cv_track_counts is not None
            else None
        )

        eff_target_beh = target_behavior or behavior
        old_start, old_end = rec.start_frame, rec.end_frame
        old_is_pos = rec.is_positive
        live_pose = self._live_pose_for_video(rec.video)

        self._ignoring_self_label_signal = True
        try:
            edit_snap = apply_bout_edit(
                self._project,
                behavior,
                video=rec.video,
                identity=rec.identity,
                action=action,
                start_frame=old_start,
                end_frame=old_end,
                current_is_positive=old_is_pos,
                target_is_positive=target_is_positive,
                target_behavior=eff_target_beh,
                trim_bounds=trim_bounds,
                split_frame=split_frame,
                source_is_predicted=src_is_pred,
                pair_with_opposite=pair_opposite,
                precomputed_track_counts=precomputed_counts,
                precomputed_impact=impact,
                pose_est=live_pose,
                undo_stack=self._undo_stack,
                on_video_labels_saved=self._sync_central_video_labels,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            logger.exception("Guarded bout edit %s failed during save", action)
            MessageDialog.error(
                self,
                title="Label Edit Failed",
                message=f"Could not save bout edit:\n{exc}",
            )
            return
        finally:
            self._ignoring_self_label_signal = False
        self._video_report_key = None
        self._video_labels_dirty = True
        self._update_recalc_button_badge()

        # Snapshot in-memory UI state for instant < 20 ms Undo
        paired_overlap_ids: list[int] = []
        paired_pinned_ids: list[int] = []
        changed_b_indices: list[int] = [b_idx]
        if edit_snap.paired_bout is not None:
            pb = edit_snap.paired_bout
            for cand_idx, cand in enumerate(self._report.feature_matrix.records):
                if (
                    cand.source == "predicted"
                    and cand.bout_id not in self._reviewed_bout_ids
                    and cand.video == pb.video
                    and cand.identity == pb.identity
                    and cand.start_frame <= pb.end_frame
                    and cand.end_frame >= pb.start_frame
                ):
                    paired_overlap_ids.append(cand.bout_id)
                    changed_b_indices.append(cand_idx)
                    if cand.bout_id not in self._pinned_needs_review_bout_ids:
                        self._pinned_needs_review_bout_ids.add(cand.bout_id)
                        paired_pinned_ids.append(cand.bout_id)
                    self._reviewed_bout_ids.add(cand.bout_id)
                    self._saved_notes_by_bout[cand.bout_id] = (
                        f"✓ Auto-paired as {pb.class_name} (Dual-Class CV)"
                    )

        prev_examined_entry = self._examined_store.find_match(rec)
        ui_snap: dict[str, Any] = {
            "disk_mutated": True,
            "b_idx": b_idx,
            "rec_before": replace(rec),
            "was_reviewed": rec.bout_id in self._reviewed_bout_ids,
            "was_examined_only": rec.bout_id in self._examined_only_bout_ids,
            "was_pinned": rec.bout_id in self._pinned_needs_review_bout_ids,
            "was_deleted": rec.bout_id in self._deleted_bout_ids,
            "was_unlabeled": rec.bout_id in self._unlabeled_bout_ids,
            "prev_note": self._saved_notes_by_bout.get(rec.bout_id),
            "prev_examined_entry": prev_examined_entry,
            "prev_trim": diag.suggested_trim_bounds[b_idx],
            "prev_split": diag.suggested_split_frame[b_idx],
            "track_key": track_key,
            "prev_track_count": prev_track_count,
            "paired_overlap_ids": paired_overlap_ids,
            "paired_pinned_ids": paired_pinned_ids,
        }
        self._ui_undo_history.append(ui_snap)
        if len(self._ui_undo_history) > 200:
            del self._ui_undo_history[:-200]
        self._update_undo_button()

        # Clear stale trim/split diagnostic lines on the edited bout (restored on Undo)
        diag.suggested_trim_bounds[b_idx] = None
        diag.suggested_split_frame[b_idx] = None

        # Mutate in-memory BoutRecord immediately (< 1 ms) so we never block on 5-fold CV!
        if action == "delete":
            if keep_row_on_delete:
                rec.source = "predicted"
                rec.behavior = str(getattr(rec, "origin_behavior", rec.behavior))
                rec.class_name = str(getattr(rec, "origin_class_name", rec.class_name))
                rec.is_positive = bool(getattr(rec, "origin_is_positive", True))
                self._unlabeled_bout_ids.add(rec.bout_id)
                self._reviewed_bout_ids.add(rec.bout_id)
                self._pinned_needs_review_bout_ids.add(rec.bout_id)
                note = f"○ Cleared to No Label ({old_start}\u2013{old_end})"
            else:
                self._deleted_bout_ids.add(rec.bout_id)
                self._unlabeled_bout_ids.discard(rec.bout_id)
                note = f"Removed label ({old_start}\u2013{old_end})"
        elif action == "trim" and trim_bounds is not None:
            rec.start_frame, rec.end_frame = int(trim_bounds[0]), int(trim_bounds[1])
            rec.duration_frames = rec.end_frame - rec.start_frame + 1
            self._unlabeled_bout_ids.discard(rec.bout_id)
            self._reviewed_bout_ids.add(rec.bout_id)
            note = f"✓ Trimmed to {rec.start_frame}\u2013{rec.end_frame}"
        elif action == "split" and split_frame is not None:
            gap_s = max(old_start + 1, min(int(split_frame) - 1, old_end - 1))
            gap_e = min(old_end - 1, gap_s + 2)
            if src_is_pred:
                new_pos = True if target_is_positive is None else bool(target_is_positive)
                relabel_record(
                    rec,
                    target_behavior=eff_target_beh,
                    is_positive=new_pos,
                    is_multiclass=self._report.is_multiclass,
                    default_behavior=behavior,
                )
            rec.end_frame = max(old_start, gap_s - 1)
            rec.duration_frames = rec.end_frame - rec.start_frame + 1
            self._unlabeled_bout_ids.discard(rec.bout_id)
            self._reviewed_bout_ids.add(rec.bout_id)
            note = f"✓ Split into {old_start}\u2013{rec.end_frame} & {gap_e + 1}\u2013{old_end}"
        else:
            new_pos = (
                bool(target_is_positive) if target_is_positive is not None else rec.is_positive
            )
            new_cls = relabel_record(
                rec,
                target_behavior=eff_target_beh,
                is_positive=new_pos,
                is_multiclass=self._report.is_multiclass,
                default_behavior=behavior,
            )
            self._unlabeled_bout_ids.discard(rec.bout_id)
            self._reviewed_bout_ids.add(rec.bout_id)
            note = f"✓ Saved as {new_cls}"
            if edit_snap.paired_bout is not None:
                pb = edit_snap.paired_bout
                note += f" (+ paired {pb.class_name} {pb.start_frame}\u2013{pb.end_frame})"

        self._examined_only_bout_ids.discard(rec.bout_id)
        if action != "delete" or keep_row_on_delete:
            self._pinned_needs_review_bout_ids.add(rec.bout_id)

        self._saved_notes_by_bout[rec.bout_id] = note
        if action == "delete" and not keep_row_on_delete:
            self._examined_store.unmark(rec)
        else:
            persist_kind = "no_label" if (action == "delete" and keep_row_on_delete) else action
            self._examined_store.mark(rec, action=persist_kind, note=note)
        self._pending_recalc_count += 1
        self._update_recalc_button_badge()

        # Incremental CV group health update using fragmented counts and project grouping
        pos_b, neg_b = self._report.cv_track_counts.get(track_key, (0, 0))
        pos_a, neg_a = simulate_track_count_delta(
            pos_b,
            neg_b,
            action=action,
            start_frame=old_start,
            end_frame=old_end,
            current_is_positive=old_is_pos,
            target_is_positive=target_is_positive,
            trim_bounds=trim_bounds,
            source_is_predicted=src_is_pred,
        )
        if edit_snap.paired_bout is not None:
            pb_dur = edit_snap.paired_bout.duration_frames
            if edit_snap.paired_bout.is_positive:
                pos_a += pb_dur
            else:
                neg_a += pb_dur
        self._refresh_cv_badge_from_project(
            {rec.video},
            fallback_track_key=track_key,
            fallback_counts=(pos_a, neg_a),
        )

        removed_from_table = action == "delete" and not keep_row_on_delete
        self._finish_fast_inplace_triage_ui(
            b_idx,
            changed_b_indices,
            next_b_idx=next_b_idx,
            removed_from_table=removed_from_table,
            redraw_inspector_plot=(action in ("trim", "split")),
            select_span_on_seek=(action == "trim"),
            force_seek_same_track=(action == "trim"),
        )

        anim_lbl = self._animal_display_text(rec.video, rec.identity)
        self.status_summary_label.setText(
            f"{note} on {_short_video_name(rec.video)} ({anim_lbl}) — Undo [⌘Z]"
        )

    def _peek_next_bout_after_current(
        self, curr_b_idx: int, *, for_delete: bool = False
    ) -> int | None:
        row_count = self.table.rowCount()
        if row_count == 0 or self._report is None:
            return None
        curr_row = -1
        b_list: list[int] = []
        for r in range(row_count):
            it = self.table.item(r, 0)
            if it is not None:
                bi = int(it.data(Qt.ItemDataRole.UserRole))
                b_list.append(bi)
                if bi == curr_b_idx:
                    curr_row = len(b_list) - 1
        if not b_list:
            return None

        # In "Reviewed ✓" without a custom cohort, advance down the list and stop at the final row
        if (
            self._queue_filter == "reviewed"
            and not self._lasso_selected_indices
            and not for_delete
        ):
            if curr_row >= 0 and curr_row + 1 < len(b_list):
                return b_list[curr_row + 1]
            return None

        records = self._report.feature_matrix.records
        ordered_candidates = (
            b_list[curr_row + 1 :] + b_list[:curr_row] if curr_row >= 0 else list(b_list)
        )
        for bi in ordered_candidates:
            if (
                bi != curr_b_idx
                and records[bi].bout_id not in self._reviewed_bout_ids
                and records[bi].bout_id not in self._deleted_bout_ids
            ):
                return bi

        if curr_row >= 0 and curr_row + 1 < len(b_list):
            return b_list[curr_row + 1]

        if for_delete and curr_row >= 0:
            if curr_row + 1 < len(b_list):
                return b_list[curr_row + 1]
            if curr_row - 1 >= 0:
                return b_list[curr_row - 1]
        return None

    # ------------------------------------------------------------------
    # Button & Keyboard Action Handlers
    # ------------------------------------------------------------------
    def _on_label_behavior_z_clicked(self) -> None:
        """Key `[Z]`: Always assign Behavior / active target positive class (matches main JABS GUI)."""
        if (
            self._report is None
            or self._selected_bout_idx is None
            or self._mode in ("subtypes", "videos")
        ):
            return
        rec = self._report.feature_matrix.records[self._selected_bout_idx]
        target_cls = str(self.target_pos_combo.currentData() or self._report.behavior)
        if not is_manual_label(rec, self._unlabeled_bout_ids):
            self._execute_guarded_edit(
                "promote_prediction",
                target_is_positive=True,
                target_behavior=target_cls
                if self._report.is_multiclass
                else self._report.behavior,
            )
            return
        if self._report.is_multiclass:
            if rec.class_name == target_cls:
                self._mark_current_bout_kept()
            else:
                self._execute_guarded_edit(
                    "flip",
                    target_is_positive=True,
                    target_behavior=target_cls,
                )
        else:
            if rec.is_positive:
                self._mark_current_bout_kept()
            else:
                self._execute_guarded_edit(
                    "flip",
                    target_is_positive=True,
                    target_behavior=self._report.behavior,
                )

    def _on_label_not_behavior_c_clicked(self) -> None:
        """Key `[C]`: Always assign Not-Behavior / None (matches main JABS GUI)."""
        if (
            self._report is None
            or self._selected_bout_idx is None
            or self._mode in ("subtypes", "videos")
        ):
            return
        rec = self._report.feature_matrix.records[self._selected_bout_idx]
        if not is_manual_label(rec, self._unlabeled_bout_ids):
            pred_beh = self._bout_display_behavior(rec)
            self._execute_guarded_edit(
                "promote_prediction",
                target_is_positive=False,
                target_behavior=pred_beh if self._report.is_multiclass else self._report.behavior,
            )
            return
        if self._report.is_multiclass:
            if rec.class_name == MULTICLASS_NONE_BEHAVIOR:
                self._mark_current_bout_kept()
            else:
                self._execute_guarded_edit(
                    "flip",
                    target_is_positive=False,
                    target_behavior=rec.class_name,
                )
        else:
            if not rec.is_positive:
                self._mark_current_bout_kept()
            else:
                self._execute_guarded_edit(
                    "flip",
                    target_is_positive=False,
                    target_behavior=self._report.behavior,
                )

    def _on_no_label_x_clicked(self) -> None:
        """Key `[X]`: Clear human label back to unlabeled, or leave predicted bout unlabeled."""
        if (
            self._report is None
            or self._selected_bout_idx is None
            or self._mode in ("subtypes", "videos")
        ):
            return
        rec = self._report.feature_matrix.records[self._selected_bout_idx]
        if not is_manual_label(rec, self._unlabeled_bout_ids):
            self._mark_current_bout_unlabeled()
            return
        self._execute_guarded_edit("delete")

    def _on_primary_action_1_clicked(self) -> None:
        """Key `[1]`: Keep verified label in Audit mode (or apply chosen MC class); Confirm Positive in Predict mode."""
        if (
            self._report is None
            or self._selected_bout_idx is None
            or self._mode in ("subtypes", "videos")
        ):
            return
        rec = self._report.feature_matrix.records[self._selected_bout_idx]
        target_cls = str(self.target_pos_combo.currentData() or self._report.behavior)
        if not is_manual_label(rec, self._unlabeled_bout_ids):
            self._execute_guarded_edit(
                "promote_prediction",
                target_is_positive=True,
                target_behavior=target_cls
                if self._report.is_multiclass
                else self._report.behavior,
            )
            return

        # Labeled bout in Audit mode
        if self._report.is_multiclass:
            if rec.class_name != MULTICLASS_NONE_BEHAVIOR and target_cls != rec.class_name:
                self._execute_guarded_edit(
                    "flip",
                    target_is_positive=True,
                    target_behavior=target_cls,
                )
            else:
                self._mark_current_bout_kept()
        else:
            self._mark_current_bout_kept()

    def _on_secondary_action_2_clicked(self) -> None:
        """Key `[2]`: Switch to Opposite / None in Audit mode; Mark Not-Behavior in Predict mode."""
        if (
            self._report is None
            or self._selected_bout_idx is None
            or self._mode in ("subtypes", "videos")
        ):
            return
        rec = self._report.feature_matrix.records[self._selected_bout_idx]
        target_cls = str(self.target_pos_combo.currentData() or self._report.behavior)
        if not is_manual_label(rec, self._unlabeled_bout_ids):
            pred_beh = self._bout_display_behavior(rec)
            self._execute_guarded_edit(
                "promote_prediction",
                target_is_positive=False,
                target_behavior=pred_beh if self._report.is_multiclass else self._report.behavior,
            )
            return

        if self._report.is_multiclass:
            if rec.class_name == MULTICLASS_NONE_BEHAVIOR:
                self._execute_guarded_edit(
                    "flip",
                    target_is_positive=True,
                    target_behavior=target_cls,
                )
            else:
                self._execute_guarded_edit(
                    "flip",
                    target_is_positive=False,
                    target_behavior=rec.class_name,
                )
        else:
            self._execute_guarded_edit(
                "flip",
                target_is_positive=not rec.is_positive,
                target_behavior=self._report.behavior,
            )

    def _on_trim_clicked(self) -> None:
        if (
            self._report is None
            or self._selected_bout_idx is None
            or self._mode in ("subtypes", "videos")
        ):
            return
        trim = self._report.diagnostics.suggested_trim_bounds[self._selected_bout_idx]
        if trim is not None:
            self._execute_guarded_edit("trim", trim_bounds=trim)

    def _on_split_clicked(self) -> None:
        if (
            self._report is None
            or self._selected_bout_idx is None
            or self._mode in ("subtypes", "videos")
        ):
            return
        rec = self._report.feature_matrix.records[self._selected_bout_idx]
        sf = self._report.diagnostics.suggested_split_frame[self._selected_bout_idx]
        if sf is None:
            sf = (rec.start_frame + rec.end_frame) // 2
        target_cls = str(self.target_pos_combo.currentData() or self._report.behavior)
        self._execute_guarded_edit(
            "split",
            split_frame=sf,
            target_is_positive=rec.is_positive,
            target_behavior=target_cls if self._report.is_multiclass else self._report.behavior,
        )

    def _on_delete_clicked(self) -> None:
        if (
            self._report is None
            or self._selected_bout_idx is None
            or self._mode in ("subtypes", "videos")
        ):
            return
        rec = self._report.feature_matrix.records[self._selected_bout_idx]
        if rec.source == "predicted":
            return
        self._execute_guarded_edit("delete")

    def _apply_batch_ui_undo_items(
        self,
        item_snaps: list[dict[str, Any]],
        *,
        disk_mutated: bool,
        touched_videos: Sequence[str],
    ) -> None:
        """Apply in-memory UI state rollback for completed batch undo items."""
        if self._report is None:
            return
        for item_snap in reversed(item_snaps):
            b_idx = int(item_snap["b_idx"])
            rec_before: BoutRecord = item_snap["rec_before"]
            self._report.feature_matrix.records[b_idx] = rec_before
            self._report.diagnostics.suggested_trim_bounds[b_idx] = item_snap.get("prev_trim")
            self._report.diagnostics.suggested_split_frame[b_idx] = item_snap.get("prev_split")

            if item_snap["was_reviewed"]:
                self._reviewed_bout_ids.add(rec_before.bout_id)
            else:
                self._reviewed_bout_ids.discard(rec_before.bout_id)
            if item_snap.get("was_examined_only", False):
                self._examined_only_bout_ids.add(rec_before.bout_id)
            else:
                self._examined_only_bout_ids.discard(rec_before.bout_id)
            if item_snap.get("was_pinned", False):
                self._pinned_needs_review_bout_ids.add(rec_before.bout_id)
            else:
                self._pinned_needs_review_bout_ids.discard(rec_before.bout_id)
            if item_snap["was_deleted"]:
                self._deleted_bout_ids.add(rec_before.bout_id)
            else:
                self._deleted_bout_ids.discard(rec_before.bout_id)
            if item_snap.get("was_unlabeled", False):
                self._unlabeled_bout_ids.add(rec_before.bout_id)
            else:
                self._unlabeled_bout_ids.discard(rec_before.bout_id)
            if item_snap["prev_note"] is not None:
                self._saved_notes_by_bout[rec_before.bout_id] = item_snap["prev_note"]
            else:
                self._saved_notes_by_bout.pop(rec_before.bout_id, None)

            self._examined_store.unmark(rec_before, persist=False)
            prev_ex_ent = item_snap.get("prev_examined_entry")
            if isinstance(prev_ex_ent, dict):
                self._examined_store.restore_entry(prev_ex_ent, persist=False)
        self._examined_store.save()

        if disk_mutated:
            self._pending_recalc_count = max(0, self._pending_recalc_count - len(item_snaps))
            self._update_recalc_button_badge()
            touched_vids = set(touched_videos)
            self._refresh_cv_badge_from_project(touched_vids or None)

        if self._queue_filter == "reviewed" and any(
            not it_s["was_reviewed"] for it_s in item_snaps
        ):
            self._set_queue_filter("needs_review", redraw=False)
        self._populate_table(redraw_scatter_on_change=False)
        self._draw_scatter()

    def _on_undo_clicked(self) -> None:
        self._cancel_pending_auto_advance()
        if not self._ui_undo_history:
            return
        ui_snap = self._ui_undo_history[-1]
        disk_mutated = bool(ui_snap.get("disk_mutated", True))

        if disk_mutated:
            saved_videos: set[str] = set()

            def _track_saved_undo(vid: str, lbls: Any) -> None:
                saved_videos.add(vid)
                self._sync_central_video_labels(vid, lbls)

            self._ignoring_self_label_signal = True
            try:
                snap = self._undo_stack.undo(
                    self._project, on_video_labels_saved=_track_saved_undo
                )
            except Exception as exc:
                logger.exception("BALE undo failed")
                if ui_snap.get("is_batch") and saved_videos:
                    all_items: list[dict[str, Any]] = list(ui_snap.get("items", []))
                    done_items = [it for it in all_items if it["rec_before"].video in saved_videos]
                    pending_items = [
                        it for it in all_items if it["rec_before"].video not in saved_videos
                    ]
                    if pending_items:
                        updated_snap = dict(ui_snap)
                        updated_snap["items"] = pending_items
                        updated_snap["touched_videos"] = sorted(
                            {it["rec_before"].video for it in pending_items}
                        )
                        self._ui_undo_history[-1] = updated_snap
                    else:
                        self._ui_undo_history.pop()
                    if done_items:
                        self._video_report_key = None
                        self._video_labels_dirty = True
                        self._apply_batch_ui_undo_items(
                            done_items,
                            disk_mutated=True,
                            touched_videos=sorted(saved_videos),
                        )
                self._update_undo_button()
                MessageDialog.error(
                    self,
                    title="Undo Failed",
                    message=f"Could not undo edit on disk: {exc}",
                )
                return
            finally:
                self._ignoring_self_label_signal = False
            self._ui_undo_history.pop()
            if snap is None:
                self._update_undo_button()
                return
            self._video_report_key = None
            self._video_labels_dirty = True
        else:
            self._ui_undo_history.pop()

        self._update_undo_button()

        if self._report is not None and ui_snap.get("is_batch"):
            item_snaps: list[dict[str, Any]] = list(ui_snap.get("items", []))
            self._apply_batch_ui_undo_items(
                item_snaps,
                disk_mutated=disk_mutated,
                touched_videos=list(ui_snap.get("touched_videos", [])),
            )
            sel_before = ui_snap.get("selected_before")
            self._selected_bout_idx = int(sel_before) if sel_before is not None else None
            self._last_card_bout_idx = None
            self._last_table_multi_sel_count = 0
            self._last_table_multi_sel_rows = ()
            n_undone = len(item_snaps)
            n_vids = len(ui_snap.get("touched_videos", []))
            self.status_summary_label.setText(
                f"Undid batch ({n_undone} bout(s) across {n_vids} video(s))"
            )
            return

        if self._report is not None:
            b_idx = int(ui_snap["b_idx"])
            rec_before: BoutRecord = ui_snap["rec_before"]
            self._report.feature_matrix.records[b_idx] = rec_before
            self._report.diagnostics.suggested_trim_bounds[b_idx] = ui_snap.get("prev_trim")
            self._report.diagnostics.suggested_split_frame[b_idx] = ui_snap.get("prev_split")

            if ui_snap["was_reviewed"]:
                self._reviewed_bout_ids.add(rec_before.bout_id)
            else:
                self._reviewed_bout_ids.discard(rec_before.bout_id)
            if ui_snap.get("was_examined_only", False):
                self._examined_only_bout_ids.add(rec_before.bout_id)
            else:
                self._examined_only_bout_ids.discard(rec_before.bout_id)
            if ui_snap.get("was_pinned", False):
                self._pinned_needs_review_bout_ids.add(rec_before.bout_id)
            else:
                self._pinned_needs_review_bout_ids.discard(rec_before.bout_id)
            if ui_snap["was_deleted"]:
                self._deleted_bout_ids.add(rec_before.bout_id)
            else:
                self._deleted_bout_ids.discard(rec_before.bout_id)
            if ui_snap.get("was_unlabeled", False):
                self._unlabeled_bout_ids.add(rec_before.bout_id)
            else:
                self._unlabeled_bout_ids.discard(rec_before.bout_id)
            if ui_snap["prev_note"] is not None:
                self._saved_notes_by_bout[rec_before.bout_id] = ui_snap["prev_note"]
            else:
                self._saved_notes_by_bout.pop(rec_before.bout_id, None)

            # Restore persisted Examined ledger state cleanly on Undo
            self._examined_store.unmark(rec_before, persist=False)
            prev_ex_ent = ui_snap.get("prev_examined_entry")
            if isinstance(prev_ex_ent, dict):
                self._examined_store.restore_entry(prev_ex_ent, persist=False)
            self._examined_store.save()

            for p_bid in ui_snap.get("paired_overlap_ids", []):
                self._reviewed_bout_ids.discard(p_bid)
                self._saved_notes_by_bout.pop(p_bid, None)
            for p_bid in ui_snap.get("paired_pinned_ids", []):
                self._pinned_needs_review_bout_ids.discard(p_bid)

            if disk_mutated:
                self._pending_recalc_count = max(0, self._pending_recalc_count - 1)
                self._update_recalc_button_badge()

                t_key = ui_snap.get("track_key")
                prev_tc = ui_snap.get("prev_track_count")
                touched_vid = {t_key[0]} if t_key is not None else None
                self._refresh_cv_badge_from_project(
                    touched_vid,
                    fallback_track_key=t_key,
                    fallback_counts=prev_tc,
                )

            self._selected_bout_idx = b_idx
            self._last_card_bout_idx = None
            filter_switched = False
            if not ui_snap["was_reviewed"] and self._queue_filter == "reviewed":
                self._set_queue_filter("needs_review", redraw=False)
                filter_switched = True

            paired_ids = set(ui_snap.get("paired_overlap_ids", []))
            cur_rows: list[int] = []
            for r in range(self.table.rowCount()):
                it = self.table.item(r, 0)
                if it is not None:
                    cur_rows.append(int(it.data(Qt.ItemDataRole.UserRole)))
            new_filtered = self._filtered_bout_indices() if not filter_switched else []
            can_inplace = (
                not filter_switched
                and b_idx in new_filtered
                and len(new_filtered) == len(cur_rows)
                and (
                    (new_filtered == cur_rows)
                    if self._table_sort_col is None
                    else (set(new_filtered) == set(cur_rows))
                )
            )
            if can_inplace:
                changed_undo = [b_idx]
                if paired_ids:
                    for c_i, c_rec in enumerate(self._report.feature_matrix.records):
                        if c_rec.bout_id in paired_ids and c_i != b_idx:
                            changed_undo.append(c_i)
                self._update_queue_filter_counts()
                self._refresh_category_filter_buttons()
                self._update_table_rows_in_place(changed_undo)
                row_for_b = self._find_table_row_for_bout(b_idx)
                if row_for_b is not None:
                    prev_sup = self._suppress_auto_seek
                    self._suppress_auto_seek = True
                    try:
                        self._select_and_scroll_row(self.table, row_for_b)
                    finally:
                        self._suppress_auto_seek = prev_sup
                self._update_inspector_card()
                self._update_bout_scatter_selection_ring()
                self._schedule_scatter_redraw()
            else:
                self._populate_table(redraw_scatter_on_change=False)
                self._draw_scatter()
            if (
                self.auto_seek_action.isChecked()
                and self._selected_bout_idx == b_idx
                and not self._is_main_window_on_bout_track(rec_before)
            ):
                self._seek_bout_in_main_window(rec_before, mark_viewed=False)
            anim_lbl = self._animal_display_text(rec_before.video, rec_before.identity)
            self.status_summary_label.setText(
                f"Undid step on {_short_video_name(rec_before.video)} ({anim_lbl})"
            )
        else:
            self.refresh_analysis()

    def _step_table_row(self, delta: int) -> None:
        self._clear_table_mouse_press_state()
        self._clear_video_table_mouse_press_state()
        active_tbl = self.video_table if self._mode == "videos" else self.table
        n = active_tbl.rowCount()
        if n <= 0:
            return
        curr = active_tbl.currentRow()
        nxt = max(0, min(n - 1, (curr + delta) if curr >= 0 else 0))
        self._select_and_scroll_row(active_tbl, nxt)
        self._pending_click_already_sought_row = None
        self._pending_video_click_already_sought_name = None

    def _clear_video_table_mouse_press_state(self) -> None:
        """Reset recorded video-table mouse press column and button state."""
        if self._is_closing:
            return
        self._video_table_mouse_press_btn = None
        self._video_table_mouse_press_col = None

    def eventFilter(self, source: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Intercept table shortcut keys and clicked table cell state."""
        if not self._ui_ready or self._is_closing:
            return False
        tbl = self.table
        vtbl = self.video_table
        if tbl is not None:
            try:
                vp = tbl.viewport()
            except RuntimeError:
                return super().eventFilter(source, event)
            if source is vp:
                if event.type() == QtCore.QEvent.Type.MouseButtonPress and isinstance(
                    event, QtGui.QMouseEvent
                ):
                    self._table_mouse_press_col = tbl.columnAt(int(event.position().x()))
                    self._table_mouse_press_btn = event.button()
                elif event.type() == QtCore.QEvent.Type.MouseButtonRelease:
                    QtCore.QTimer.singleShot(0, self, self._clear_table_mouse_press_state)
                    if self._pending_bring_main_window_to_front:
                        QtCore.QTimer.singleShot(0, self, self._flush_bring_main_window_to_front)
                elif event.type() in (
                    QtCore.QEvent.Type.Leave,
                    QtCore.QEvent.Type.FocusOut,
                ) and not (
                    QtWidgets.QApplication.mouseButtons()
                    & (Qt.MouseButton.LeftButton | Qt.MouseButton.RightButton)
                ):
                    self._clear_table_mouse_press_state()
                return False
        if vtbl is not None:
            try:
                vvp = vtbl.viewport()
            except RuntimeError:
                return super().eventFilter(source, event)
            if source is vvp:
                if event.type() == QtCore.QEvent.Type.MouseButtonPress and isinstance(
                    event, QtGui.QMouseEvent
                ):
                    self._video_table_mouse_press_col = vtbl.columnAt(int(event.position().x()))
                    self._video_table_mouse_press_btn = event.button()
                elif event.type() == QtCore.QEvent.Type.MouseButtonRelease:
                    QtCore.QTimer.singleShot(0, self, self._clear_video_table_mouse_press_state)
                    QtCore.QTimer.singleShot(0, self, self._prune_unselected_pinned_todo_videos)
                    if self._pending_bring_main_window_to_front:
                        QtCore.QTimer.singleShot(0, self, self._flush_bring_main_window_to_front)
                elif event.type() in (
                    QtCore.QEvent.Type.Leave,
                    QtCore.QEvent.Type.FocusOut,
                ) and not (
                    QtWidgets.QApplication.mouseButtons()
                    & (Qt.MouseButton.LeftButton | Qt.MouseButton.RightButton)
                ):
                    self._clear_video_table_mouse_press_state()
                return False
        if (
            (source is tbl or (vtbl is not None and source is vtbl))
            and event.type() == QtCore.QEvent.Type.KeyPress
            and isinstance(event, QtGui.QKeyEvent)
            and self._dispatch_shortcut_key(event)
        ):
            return True
        return super().eventFilter(source, event)

    def _dispatch_shortcut_key(self, event: QtGui.QKeyEvent) -> bool:
        mods = event.modifiers()
        key = event.key()

        # Cmd+Z / Ctrl+Z Undo applies only to bout editing modes (disabled in 4. Videos)
        if key == Qt.Key.Key_Z and (
            mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)
        ):
            if self._mode != "videos" and self.undo_btn.isEnabled():
                self._on_undo_clicked()
            event.accept()
            return True

        # Do not intercept typing inside either search filter box
        active_search = (
            self.video_search_input
            if (
                self.video_search_input.hasFocus() or self.focusWidget() is self.video_search_input
            )
            else (
                self.search_input
                if (self.search_input.hasFocus() or self.focusWidget() is self.search_input)
                else None
            )
        )
        if active_search is not None:
            if key == Qt.Key.Key_Escape:
                active_search.clearFocus()
                event.accept()
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                if active_search is self.video_search_input:
                    self._flush_video_search_if_pending()
                elif active_search is self.search_input:
                    self._flush_bout_search_if_pending()
                active_search.clearFocus()
                self._sync_selected_bout_to_main_window_if_enabled()
                event.accept()
                return True
            return False

        if mods == Qt.KeyboardModifier.NoModifier:
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._sync_selected_bout_to_main_window_if_enabled(force_explicit=True)
                event.accept()
                return True
            if key == Qt.Key.Key_Escape:
                if self._mode == "videos" and self._video_lasso_selected:
                    self._on_clear_video_map_selection()
                    event.accept()
                    return True
                if self._mode != "videos" and self._lasso_selected_indices:
                    self._on_clear_box_filter()
                    event.accept()
                    return True
                if self._map_expanded:
                    self._toggle_expand_map(False)
                    event.accept()
                    return True
                if self._scatter_view_limits is not None:
                    self._reset_scatter_zoom()
                    event.accept()
                    return True
                if self._mode == "videos" and self._selected_video_tag_filters is not None:
                    self._on_video_tag_reset_all()
                    event.accept()
                    return True
                if self._mode != "videos" and self._has_active_category_filter():
                    self._reset_category_filters(redraw=True)
                    event.accept()
                    return True
                return False
            if key == Qt.Key.Key_Space:
                self._on_play_clip_clicked()
                event.accept()
                return True
            if key in (Qt.Key.Key_Down, Qt.Key.Key_J):
                self._step_table_row(1)
                event.accept()
                return True
            if key in (Qt.Key.Key_Up, Qt.Key.Key_K):
                self._step_table_row(-1)
                event.accept()
                return True
            if key == Qt.Key.Key_Z:
                if self._mode != "videos":
                    self._on_label_behavior_z_clicked()
                event.accept()
                return True
            if key == Qt.Key.Key_X:
                if self._mode != "videos":
                    self._on_no_label_x_clicked()
                event.accept()
                return True
            if key == Qt.Key.Key_C:
                if self._mode != "videos":
                    self._on_label_not_behavior_c_clicked()
                event.accept()
                return True
            if key == Qt.Key.Key_V:
                if self._mode == "videos":
                    self._on_toggle_video_seen_clicked()
                else:
                    self._on_toggle_examined_v_clicked()
                event.accept()
                return True
            if key == Qt.Key.Key_1:
                if self._mode != "videos":
                    self._on_primary_action_1_clicked()
                event.accept()
                return True
            if key == Qt.Key.Key_2:
                if self._mode != "videos":
                    self._on_secondary_action_2_clicked()
                event.accept()
                return True
            if key == Qt.Key.Key_T:
                if self._mode != "videos" and not self.trim_btn.isHidden():
                    self._on_trim_clicked()
                event.accept()
                return True
            if key == Qt.Key.Key_N:
                if self._mode != "videos":
                    self._select_nearest_similar_bouts(15)
                event.accept()
                return True
            if key == Qt.Key.Key_M:
                self._toggle_expand_map()
                event.accept()
                return True
            if key == Qt.Key.Key_A:
                if self._mode != "videos":
                    self._toggle_arena_map()
                event.accept()
                return True
            if key == Qt.Key.Key_0:
                self._reset_scatter_zoom()
                event.accept()
                return True
            if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
                self._zoom_scatter_by_step(0.76)
                event.accept()
                return True
            if key == Qt.Key.Key_Minus:
                self._zoom_scatter_by_step(1.28)
                event.accept()
                return True
            if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
                if (
                    self._mode not in ("videos", "subtypes")
                    and self.clear_label_action.isEnabled()
                ):
                    self._on_no_label_x_clicked()
                event.accept()
                return True
            if key == Qt.Key.Key_R:
                if self._mode == "videos":
                    self._pinned_todo_video_names.clear()
                    self.refresh_video_summary(force=True)
                else:
                    self.refresh_analysis()
                event.accept()
                return True
        elif mods == Qt.KeyboardModifier.ShiftModifier and key == Qt.Key.Key_Plus:
            self._zoom_scatter_by_step(0.76)
            event.accept()
            return True
        return False

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """Route dialog-level keyboard triage and map shortcuts."""
        if self._dispatch_shortcut_key(event):
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Search Bar Queue & Export
    # ------------------------------------------------------------------
    def _on_send_queue_to_search_bar(self) -> None:
        if self._mode == "videos":
            self._on_send_videos_to_search_bar()
            return
        if self._report is None or self._central_widget is None:
            return
        records = self._report.feature_matrix.records
        # Preserve the exact displayed table sort order when sending to JABS Search Bar
        if self.table.rowCount() > 0:
            indices: list[int] = []
            for r in range(self.table.rowCount()):
                it = self.table.item(r, 0)
                if it is not None:
                    indices.append(int(it.data(Qt.ItemDataRole.UserRole)))
        else:
            indices = self._filtered_bout_indices()
        if (
            self._mode == "predict"
            and self._queue_filter == "needs_review"
            and not self._lasso_selected_indices
        ):
            indices = [i for i in indices if records[i].bout_id not in self._reviewed_bout_ids]
        hits = [
            SearchHit(
                file=records[i].video,
                identity=str(records[i].identity),
                behavior=self._bout_display_behavior(records[i]),
                start_frame=records[i].start_frame,
                end_frame=records[i].end_frame,
            )
            for i in indices
        ]
        if not hits:
            MessageDialog.warning(self, message="No bouts in the current queue to send.")
            return
        scope_lbl = self._active_scope_label()
        desc = f"BALE: {scope_lbl} ({len(hits)} bouts)"
        self._central_widget.load_custom_search_queue(hits, description=desc)
        self._request_bring_main_window_to_front()
        self.status_summary_label.setText(
            f"Sent {len(hits)} {scope_lbl} bouts to JABS Search Bar (< Prev | Next >)"
        )

    def _on_export_clicked(self) -> None:
        if self._mode == "videos":
            self._on_export_videos_csv_clicked()
            return
        if self._report is None:
            return
        default_dir = Path(self._report.project_dir) / "jabs" / "training_logs"
        default_dir.mkdir(parents=True, exist_ok=True)
        scope_lbl = self._active_scope_label()
        stem_lbl = "All_Classes" if scope_lbl == "All Classes" else scope_lbl
        stem = f"bale_{stem_lbl}"
        csv_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export BALE Report (CSV + PNG + Editable SVG)",
            str(default_dir / f"{stem}.csv"),
            "CSV Files (*.csv)",
        )
        if not csv_path:
            return
        out_csv = Path(csv_path)
        out_png = out_csv.with_suffix(".png")
        out_svg = out_csv.with_suffix(".svg")

        df = self._report.to_dataframe(exclude_bout_ids=self._deleted_bout_ids)
        df.to_csv(out_csv, index=False)
        export_bale_summary_figure(
            self._report,
            out_png,
            out_svg,
            projection=self._proj_method,
            exclude_bout_ids=self._deleted_bout_ids,
        )
        MessageDialog.information(
            self,
            title=f"BALE Exported ({scope_lbl})",
            message=f"Saved {scope_lbl} CSV, 240 DPI PNG, and editable SVG:\n- {out_csv}\n- {out_png}\n- {out_svg}",
        )

    # ------------------------------------------------------------------
    # Mode 4: Whole-Video Screener (Frames, Bouts, Zero-Behavior & 50k Criteria)
    # ------------------------------------------------------------------
    def _switch_to_videos_mode(self) -> None:
        self.mode_videos_btn.setChecked(True)
        self._on_mode_pill_clicked(3)

    def _active_video_scope_key(self) -> tuple[str, bool]:
        sm = self._project.settings_manager
        behaviors = list(sm.behavior_names)
        beh_data = self.behavior_combo.currentData()
        include_all_mc = beh_data == "__ALL_MC__"
        active_beh = (
            behaviors[0]
            if include_all_mc
            else str(beh_data or (behaviors[0] if behaviors else ""))
        )
        return active_beh, include_all_mc

    def refresh_video_summary(self, *, force: bool = False) -> None:
        """Scan all project videos off the GUI thread using only compact `.h5` & `.json` files."""
        if self._is_closing:
            return
        sm = self._project.settings_manager
        if not list(sm.behavior_names):
            self.status_summary_label.setText("No behaviors configured in this JABS project.")
            return

        active_beh, include_all_mc = self._active_video_scope_key()
        key = (active_beh, include_all_mc)
        if (
            not force
            and not self._queued_video_refresh
            and self._video_report is not None
            and self._video_report_key == key
        ):
            self._video_report.thresholds = classify_video_outliers(
                self._video_report.records, source=self._video_source
            )
            self._update_video_filter_counts()
            self._refresh_video_tag_filter_button()
            self._populate_video_table(redraw_scatter_on_change=False)
            self._draw_video_scatter()
            self._update_video_inspector_card()
            self._update_recalc_button_badge()
            return

        if self._video_worker is not None:
            if hasattr(self._video_worker, "cancel_event"):
                self._video_worker.cancel_event.set()
            self._queued_video_refresh = True
            self.status_summary_label.setText(
                "Queued video scan — updating as soon as current scan finishes…"
            )
            return

        self._queued_video_refresh = False
        self._video_request_id += 1
        req_id = self._video_request_id
        beh_label = "All Classes" if include_all_mc else active_beh
        self.videos_summary_lbl.setText(f"Scanning all videos for {beh_label}…")
        self.status_summary_label.setText(f"Scanning whole-video stats for {beh_label}…")

        worker = _VideoScreenerTask(
            self._project,
            None if include_all_mc else active_beh,
            include_all_multiclass=include_all_mc,
            use_postprocessed=True,
            source=self._video_source,
            key=key,
            req_id=req_id,
        )
        self._video_worker = worker
        self._update_recalc_button_badge()
        worker.signals.finished.connect(self._on_video_summary_finished)
        worker.signals.cancelled.connect(self._on_video_summary_cancelled)
        worker.signals.error.connect(self._on_video_summary_error)
        self._thread_pool.start(worker)

    def _on_video_summary_cancelled(self, req_id: int) -> None:
        """Clear a cancelled video screener worker and immediately run any queued scan."""
        if self._is_closing:
            return
        if (
            self._video_worker is not None
            and getattr(self._video_worker, "req_id", None) == req_id
        ):
            self._video_worker = None
        if self._queued_video_refresh and self._mode == "videos":
            self._queued_video_refresh = False
            self._update_recalc_button_badge()
            self.refresh_video_summary(force=True)
            return
        self._update_recalc_button_badge()

    def _on_video_summary_finished(
        self,
        report: VideoScreenerReport,
        key: tuple[str, bool],
        req_id: int | None = None,
    ) -> None:
        if self._is_closing:
            return
        self._video_worker = None
        current_key = self._active_video_scope_key()
        if (req_id is not None and req_id != self._video_request_id) or key != current_key:
            if self._mode == "videos":
                self._queued_video_refresh = False
                self._update_recalc_button_badge()
                self.refresh_video_summary(force=True)
            else:
                self._queued_video_refresh = True
                self._update_recalc_button_badge()
            return
        if self._queued_video_refresh:
            if self._mode == "videos":
                self._queued_video_refresh = False
                self._update_recalc_button_badge()
                self.refresh_video_summary(force=True)
            else:
                self._update_recalc_button_badge()
            return

        prev_key = self._video_report_key
        same_scope = prev_key == key
        self._video_report = report
        self._video_report_key = key
        self._video_labels_dirty = False

        # Auto-select Human Labels if no predictions exist yet so the biologist gets immediate value
        if (
            not report.has_any_predictions
            and report.has_any_labels
            and self._video_source != "labels"
        ):
            self._video_source = "labels"
            idx = self.videos_source_combo.findData("labels")
            if idx >= 0:
                self.videos_source_combo.blockSignals(True)
                self.videos_source_combo.setCurrentIndex(idx)
                self.videos_source_combo.blockSignals(False)

        report.thresholds = classify_video_outliers(report.records, source=self._video_source)
        if same_scope:
            valid_names = {r.video for r in report.records}
            self._video_lasso_selected &= valid_names
            self.video_clear_sel_btn.setVisible(bool(self._video_lasso_selected))
        else:
            self._video_lasso_selected.clear()
            self.video_clear_sel_btn.setVisible(False)
            self._scatter_view_limits = None
            self._scatter_default_limits = None
        self._sync_zoom_reset_button()

        # Keep CV Tracks badge synced when user opens Mode 4 directly or switches behavior in Mode 4
        if self._report is None or self._analysis_needed_on_bout_mode:
            self._update_cv_badge_from_counts(
                report.cv_groups_count,
                report.jabs_threshold_met,
                report.dual_class_cv_met,
            )

        self._examined_store.load()
        self._pinned_todo_video_names &= self._seen_videos_set()
        if self._selected_video_tag_filters is not None:
            valid_tag_keys = {str(r["key"]) for r in self._available_video_tag_rows()}
            self._selected_video_tag_filters = (
                normalize_tag_selection(self._selected_video_tag_filters, valid_tag_keys)
                if valid_tag_keys
                else None
            )
        self._update_video_filter_counts()
        self._refresh_video_tag_filter_button()
        if (
            self._mode == "videos"
            and self._video_unseen_only
            and not self._filtered_video_records()
            and not self.video_search_input.text().strip()
            and not self._video_lasso_selected
            and self._video_preset == "all"
            and filter_video_records(
                report.records,
                preset="all",
                source=self._video_source,
                unlabeled_only=self._video_unlabeled_only,
                tags=self._selected_video_tag_filters,
            )
        ):
            self._set_video_unseen_only(False, redraw=False)
            self._update_video_filter_counts()
            self._refresh_video_tag_filter_button()
        self._update_recalc_button_badge()
        if self._mode == "videos":
            self._populate_video_table(redraw_scatter_on_change=False)
            self._draw_video_scatter()
            self._update_video_inspector_card()
            n_v = len(report.records)
            n_zero = sum(
                1
                for r in report.records
                if r.active_frames(self._video_source) == 0
                and r.active_bouts(self._video_source) == 0
            )
            scope_lbl = "All Classes" if report.include_all_multiclass else report.behavior
            self.status_summary_label.setText(
                f"Screened {_plural(n_v, 'video')} for {scope_lbl} in "
                f"{_format_elapsed_duration(report.elapsed_ms)} "
                f"({n_v - n_zero} with behavior, {n_zero} zero)"
            )

    def _on_video_summary_error(self, err_msg: str, req_id: int | None = None) -> None:
        if self._is_closing:
            return
        self._video_worker = None
        if self._queued_video_refresh:
            if self._mode == "videos":
                self._queued_video_refresh = False
                self.refresh_video_summary(force=True)
            else:
                self._update_recalc_button_badge()
            return
        if req_id is not None and req_id != self._video_request_id:
            self._update_recalc_button_badge()
            return
        self._update_recalc_button_badge()
        self.videos_summary_lbl.setText("Video scan failed.")
        self.status_summary_label.setText(f"Video screener failed: {err_msg}")
        MessageDialog.error(self, title="Video Screener Error", message=err_msg)

    def _get_video_record(self, video_name: str | None) -> VideoSummaryRecord | None:
        if self._video_report is None or not video_name:
            return None
        for r in self._video_report.records:
            if r.video == video_name:
                return r
        return None

    def _default_sort_for_video_preset(
        self, preset: VideoScreeningPreset
    ) -> tuple[int, Qt.SortOrder]:
        if preset == "high_bouts":
            return 3, Qt.SortOrder.DescendingOrder
        if preset == "long_bout":
            return 4, Qt.SortOrder.DescendingOrder
        if preset == "low_conf_pos":
            return 5, Qt.SortOrder.DescendingOrder
        if preset in ("low_conf_none", "zero_all"):
            return 6, Qt.SortOrder.DescendingOrder
        if preset == "zero_high_conf":
            return 7, Qt.SortOrder.DescendingOrder
        if preset in ("any_outlier", "fragile"):
            return 1, Qt.SortOrder.DescendingOrder
        return 2, Qt.SortOrder.DescendingOrder

    def _on_video_source_changed(self) -> None:
        raw = str(self.videos_source_combo.currentData() or "predictions")
        if raw in ("predictions", "labels", "predictions_unlabeled"):
            self._video_source = raw  # type: ignore[assignment]
        self._pinned_todo_video_names.clear()
        preset_reset_note = ""
        if self._video_source == "labels" and self._video_preset in (
            "low_conf_pos",
            "low_conf_none",
            "fragile",
            "zero_high_conf",
        ):
            self._video_preset = "all"
            idx_all = self.videos_preset_combo.findData("all")
            if idx_all >= 0:
                self.videos_preset_combo.blockSignals(True)
                self.videos_preset_combo.setCurrentIndex(idx_all)
                self.videos_preset_combo.blockSignals(False)
            self._sync_video_quick_pills_from_preset()
            preset_reset_note = "Reset prediction-only filter to All Videos for Human Labels."
        if self._video_report is None:
            if preset_reset_note:
                self.status_summary_label.setText(preset_reset_note)
            return
        self._video_report.thresholds = classify_video_outliers(
            self._video_report.records, source=self._video_source
        )
        self._scatter_view_limits = None
        self._scatter_default_limits = None
        self._sync_zoom_reset_button()
        self._update_video_filter_counts()
        self._refresh_video_tag_filter_button()
        self._populate_video_table(redraw_scatter_on_change=False)
        self._draw_video_scatter()
        self._update_video_inspector_card()
        if preset_reset_note:
            self.status_summary_label.setText(preset_reset_note)

    def _on_video_preset_changed(self) -> None:
        raw = str(self.videos_preset_combo.currentData() or "all")
        self._video_preset = raw  # type: ignore[assignment]
        self._pinned_todo_video_names.clear()
        self._video_lasso_selected.clear()
        self.video_clear_sel_btn.setVisible(False)
        self._sync_video_quick_pills_from_preset()
        col, order = self._default_sort_for_video_preset(self._video_preset)
        self._video_table_sort_col = col
        self._video_table_sort_order = order
        self.video_table.horizontalHeader().setSortIndicator(col, order)
        self._populate_video_table(redraw_scatter_on_change=False)
        self._draw_video_scatter()

    def _on_video_unlabeled_toggled(self, checked: bool) -> None:
        self._video_unlabeled_only = bool(checked)
        self._pinned_todo_video_names.clear()
        self._update_video_filter_counts()
        self._refresh_video_tag_filter_button()
        self._populate_video_table(redraw_scatter_on_change=False)
        self._draw_video_scatter()

    def _on_video_quick_pill_clicked(self, pill_id: int) -> None:
        preset_map: dict[int, VideoScreeningPreset] = {
            0: "all",
            1: "high_frames",
            2: "high_bouts",
            3: "zero_all",
            4: "any_outlier",
        }
        target_preset = preset_map.get(pill_id, "all")
        self._video_preset = target_preset
        self._pinned_todo_video_names.clear()
        self._video_lasso_selected.clear()
        self.video_clear_sel_btn.setVisible(False)
        idx = self.videos_preset_combo.findData(target_preset)
        if idx >= 0:
            self.videos_preset_combo.blockSignals(True)
            self.videos_preset_combo.setCurrentIndex(idx)
            self.videos_preset_combo.blockSignals(False)
        col, order = self._default_sort_for_video_preset(target_preset)
        self._video_table_sort_col = col
        self._video_table_sort_order = order
        self.video_table.horizontalHeader().setSortIndicator(col, order)
        self._populate_video_table(redraw_scatter_on_change=False)
        self._draw_video_scatter()

    def _sync_video_quick_pills_from_preset(self) -> None:
        btn_by_preset = {
            "all": self.vf_all_btn,
            "high_frames": self.vf_high_frames_btn,
            "high_bouts": self.vf_high_bouts_btn,
            "zero_all": self.vf_zero_btn,
            "any_outlier": self.vf_outliers_btn,
        }
        target_btn = btn_by_preset.get(self._video_preset)
        self.vfilter_group.setExclusive(False)
        for b in (
            self.vf_all_btn,
            self.vf_high_frames_btn,
            self.vf_high_bouts_btn,
            self.vf_zero_btn,
            self.vf_outliers_btn,
        ):
            b.setChecked(b is target_btn)
        self.vfilter_group.setExclusive(True)

    def _available_video_tag_rows(
        self, selected_tags: set[str] | None | Any = _FILTER_UNSET
    ) -> list[dict[str, Any]]:
        """Build Hashtags & Comments rows across Videos tab; empty when project has no tags."""
        if self._video_report is None:
            return []
        all_recs = self._video_report.records
        seed_tags = [
            (ht, ann.color)
            for r in all_recs
            for ann in r.comment_annotations
            for ht in ann.hashtags
        ]
        if not seed_tags and not any(r.comment_tags for r in all_recs):
            return []

        base = self._filter_video_records_with_seen(
            all_recs,
            preset="all",
            source=self._video_source,
            unlabeled_only=self._video_unlabeled_only,
            tags=None,
            include_pinned=False,
        )
        counts, colors, untagged_cnt = tally_comment_tags(
            ((r.comment_tags, None) for r in base),
            seed_tags=seed_tags,
            default_color=DEFAULT_TAG_COLOR,
        )
        sel = self._selected_video_tag_filters if selected_tags is _FILTER_UNSET else selected_tags
        return self._build_tag_rows_from_tally(counts, colors, untagged_cnt, sel)

    def _build_video_tag_filter_spec(self) -> dict[str, Any]:
        """Build popup spec and button label for the Videos tab ``Tags ▾`` filter (pure)."""
        if self._video_report is None:
            return {
                "sections": [],
                "n_shown": 0,
                "n_eligible": 0,
                "unit_label": "videos",
                "is_filtered": False,
                "button_text": "Tags ▾",
                "tooltip": "Filter videos by JABS timeline #hashtags and comments",
            }
        raw_rows = self._available_video_tag_rows(None)
        if not raw_rows:
            return {
                "sections": [],
                "n_shown": len(self._filtered_video_records()),
                "n_eligible": len(self._video_report.records),
                "unit_label": "videos",
                "is_filtered": False,
                "button_text": "Tags ▾",
                "tooltip": "No #hashtags or comments found in this project",
            }

        valid_keys = {str(r["key"]) for r in raw_rows}
        effective_tags = (
            normalize_tag_selection(self._selected_video_tag_filters, valid_keys)
            if self._selected_video_tag_filters is not None
            else None
        )
        tag_rows = self._available_video_tag_rows(effective_tags)

        real_tag_keys = {str(r["key"]) for r in tag_rows if str(r["key"]) != UNTAGGED_FILTER_KEY}
        has_untagged = any(
            str(r["key"]) == UNTAGGED_FILTER_KEY and int(r["count"]) > 0 for r in tag_rows
        )
        sections = [
            {
                "group": "vtag",
                "title": "HASHTAGS & COMMENTS",
                "all_label": "All",
                "extra_label": "Any Tag",
                "extra_enabled": bool(real_tag_keys)
                and has_untagged
                and (effective_tags != real_tag_keys),
                "is_default": effective_tags is None,
                "rows": tag_rows,
            }
        ]
        n_eligible = len(
            self._filter_video_records_with_seen(
                self._video_report.records,
                preset="all",
                source=self._video_source,
                unlabeled_only=self._video_unlabeled_only,
                tags=None,
                include_pinned=True,
            )
        )
        n_shown = len(self._filtered_video_records())
        is_filtered = effective_tags is not None

        if not is_filtered:
            btn_text = "Tags ▾"
            tip = (
                f"Filter videos by JABS timeline #hashtags and comments\n"
                f"Showing {n_shown} / {n_eligible} videos"
            )
        else:
            sel_rows = [r for r in tag_rows if r["checked"]]
            if not sel_rows:
                btn_text = "Tags: None ▾"
                tip = "No tags selected\nShowing 0 videos"
            elif real_tag_keys and effective_tags == real_tag_keys:
                btn_text = "Tags: Any Tag ▾"
                tip = f"Tagged videos only\nShowing {n_shown} / {n_eligible} videos"
            elif len(sel_rows) == 1:
                btn_text = f"Tags: {sel_rows[0]['short']} ▾"
                tip = f"Tag: {sel_rows[0]['short']}\nShowing {n_shown} / {n_eligible} videos"
            else:
                btn_text = f"Tags ({len(sel_rows)}) ▾"
                tip = (
                    "Tags: "
                    + ", ".join(str(r["short"]) for r in sel_rows)
                    + f"\nShowing {n_shown} / {n_eligible} videos"
                )

        return {
            "sections": sections,
            "n_shown": n_shown,
            "n_eligible": n_eligible,
            "unit_label": "videos",
            "is_filtered": is_filtered,
            "button_text": btn_text,
            "tooltip": tip,
        }

    def _refresh_video_tag_filter_button(self) -> None:
        """Show/hide ``Tags ▾``, sync active chip button, and refresh open tag popup."""
        btn = self.videos_tag_filter_btn
        clr_btn = self.video_clear_tags_btn
        spec = self._build_video_tag_filter_spec()
        has_sections = bool(spec.get("sections"))
        btn.setVisible(has_sections)
        if not has_sections:
            popup = btn.popup_widget()
            if popup is not None:
                popup.hide()
            clr_btn.setVisible(False)
            return

        is_filtered = bool(spec["is_filtered"])
        btn.apply_button_appearance(
            str(spec["button_text"]), str(spec["tooltip"]), is_filtered=is_filtered
        )
        btn.sync_open_panel_in_place(spec)

        if not is_filtered or self._selected_video_tag_filters is None:
            clr_btn.setVisible(False)
        else:
            rows = spec["sections"][0]["rows"]
            real_keys = {str(r["key"]) for r in rows if str(r["key"]) != UNTAGGED_FILTER_KEY}
            sel_rows = [r for r in rows if r["checked"]]
            if not sel_rows:
                chip_txt = "✕ Tags: None"
            elif real_keys and self._selected_video_tag_filters == real_keys:
                chip_txt = "✕ Any Tag"
            elif len(sel_rows) == 1:
                chip_txt = f"✕ {sel_rows[0]['short']}"
            else:
                chip_txt = f"✕ Tags ({len(sel_rows)})"
            clr_btn.setText(chip_txt)
            clr_btn.setVisible(True)

    def _apply_video_tag_filters(self, tags: set[str] | None) -> None:
        """Update ``self._selected_video_tag_filters`` cleanly and refresh Videos tab."""
        if tags is None:
            self._selected_video_tag_filters = None
        else:
            all_keys = {str(r["key"]) for r in self._available_video_tag_rows()}
            self._selected_video_tag_filters = normalize_tag_selection(tags, all_keys)
        self._update_video_filter_counts()
        self._refresh_video_tag_filter_button()
        self._populate_video_table(redraw_scatter_on_change=False)
        self._draw_video_scatter()

    def _on_video_tag_item_toggled(self, _group: str, key: str, checked: bool) -> None:
        """Toggle a `#tag` or untagged entry in the Videos `#Tags` filter."""
        all_keys = {str(r["key"]) for r in self._available_video_tag_rows()}
        cur = (
            set(all_keys)
            if self._selected_video_tag_filters is None
            else set(self._selected_video_tag_filters)
        )
        if checked:
            cur.add(key)
        else:
            cur.discard(key)
        self._apply_video_tag_filters(cur)

    def _on_video_tag_item_soloed(self, _group: str, key: str) -> None:
        """Restrict the Videos table to only the soloed `#tag` key."""
        self._apply_video_tag_filters({key})

    def _on_video_tag_section_all(self, _group: str) -> None:
        """Select every entry in the Videos `#Tags` filter."""
        self._apply_video_tag_filters(None)

    def _on_video_tag_section_extra(self, _group: str) -> None:
        """Select all videos carrying at least one user timeline `#tag`."""
        real_keys = {
            str(r["key"])
            for r in self._available_video_tag_rows()
            if str(r["key"]) != UNTAGGED_FILTER_KEY
        }
        if real_keys:
            self._apply_video_tag_filters(real_keys)

    def _on_video_tag_reset_all(self) -> None:
        """Clear all active `#Tags` filters in the Videos tab."""
        self._apply_video_tag_filters(None)

    def _set_video_unseen_only(self, enabled: bool, *, redraw: bool = True) -> None:
        """Enable or disable the Videos-tab ``To Do`` (unseen-only) queue filter."""
        self._video_unseen_only = bool(enabled)
        self._pinned_todo_video_names.clear()
        self.video_todo_btn.blockSignals(True)
        self.video_todo_btn.setChecked(self._video_unseen_only)
        self.video_todo_btn.blockSignals(False)
        if redraw:
            self._update_video_filter_counts()
            self._refresh_video_tag_filter_button()
            self._populate_video_table(redraw_scatter_on_change=False)
            self._draw_video_scatter()

    def _on_video_todo_toggled(self, checked: bool) -> None:
        """Toggle the Videos-tab ``To Do`` (unseen-only) filter pill."""
        self._set_video_unseen_only(bool(checked), redraw=True)

    def _video_matches_todo_filter(
        self,
        video_name: str,
        *,
        unseen_only: bool | None = None,
        include_pinned: bool = True,
    ) -> bool:
        """Return True if ``video_name`` passes the active ``To Do`` (unseen) filter."""
        use_unseen = self._video_unseen_only if unseen_only is None else bool(unseen_only)
        if not use_unseen:
            return True
        if not self._is_video_seen(video_name):
            return True
        base = Path(str(video_name)).name
        return include_pinned and base in self._pinned_todo_video_names

    def _filter_video_records_with_seen(
        self,
        records: list[VideoSummaryRecord],
        *,
        preset: VideoScreeningPreset,
        source: VideoMetricSource,
        unlabeled_only: bool,
        tags: set[str] | None = None,
        unseen_only: bool | None = None,
        include_pinned: bool = True,
    ) -> list[VideoSummaryRecord]:
        """Filter video records by screening criteria and the ``To Do`` Seen filter."""
        use_unseen = self._video_unseen_only if unseen_only is None else bool(unseen_only)
        return filter_video_records(
            records,
            preset=preset,
            source=source,
            unlabeled_only=unlabeled_only,
            text_query="",
            tags=tags,
            unseen_only=use_unseen,
            seen_videos=self._seen_videos_set() if use_unseen else None,
            pinned_todo_videos=(
                self._pinned_todo_video_names if (use_unseen and include_pinned) else None
            ),
        )

    def _update_video_filter_counts(self) -> None:
        if self._video_report is None:
            self.video_todo_btn.setText("To Do (0)")
            self.vf_all_btn.setText("All Videos (0)")
            self.vf_high_frames_btn.setText("Most Frames (0)")
            self.vf_high_bouts_btn.setText("Most Bouts (0)")
            self.vf_zero_btn.setText("Zero Beh (0)")
            self.vf_outliers_btn.setText("Unusual Videos (0)")
            self.videos_summary_lbl.setText("")
            return

        recs = self._video_report.records
        unlbl = self._video_unlabeled_only
        src = self._video_source
        vtags = self._selected_video_tag_filters
        n_todo = len(
            self._filter_video_records_with_seen(
                recs,
                preset="all",
                source=src,
                unlabeled_only=unlbl,
                tags=vtags,
                unseen_only=True,
                include_pinned=False,
            )
        )
        self.video_todo_btn.setText(f"To Do ({n_todo})")

        n_all = len(
            self._filter_video_records_with_seen(
                recs,
                preset="all",
                source=src,
                unlabeled_only=unlbl,
                tags=vtags,
                include_pinned=False,
            )
        )
        n_hf = len(
            self._filter_video_records_with_seen(
                recs,
                preset="high_frames",
                source=src,
                unlabeled_only=unlbl,
                tags=vtags,
                include_pinned=False,
            )
        )
        n_hb = len(
            self._filter_video_records_with_seen(
                recs,
                preset="high_bouts",
                source=src,
                unlabeled_only=unlbl,
                tags=vtags,
                include_pinned=False,
            )
        )
        n_zero = len(
            self._filter_video_records_with_seen(
                recs,
                preset="zero_all",
                source=src,
                unlabeled_only=unlbl,
                tags=vtags,
                include_pinned=False,
            )
        )
        n_out = len(
            self._filter_video_records_with_seen(
                recs,
                preset="any_outlier",
                source=src,
                unlabeled_only=unlbl,
                tags=vtags,
                include_pinned=False,
            )
        )
        n_e3a = len(
            self._filter_video_records_with_seen(
                recs,
                preset="low_conf_pos",
                source=src,
                unlabeled_only=unlbl,
                tags=vtags,
                include_pinned=False,
            )
        )
        n_e3b = len(
            self._filter_video_records_with_seen(
                recs,
                preset="low_conf_none",
                source=src,
                unlabeled_only=unlbl,
                tags=vtags,
                include_pinned=False,
            )
        )

        self.vf_all_btn.setText(f"All Videos ({n_all})")
        self.vf_high_frames_btn.setText(f"Most Frames ({n_hf})")
        self.vf_high_bouts_btn.setText(f"Most Bouts ({n_hb})")
        self.vf_zero_btn.setText(f"Zero Beh ({n_zero})")
        self.vf_outliers_btn.setText(f"Unusual Videos ({n_out})")

        self.videos_summary_lbl.setText(
            f"{_plural(n_all, 'video')} • {n_out} unusual • "
            f"{n_e3a} uncertain • {n_e3b} possible misses • {n_zero} zero"
        )

    def _on_video_search_text_changed(self, text: str = "") -> None:
        if not text.strip() or not self.video_search_input.hasFocus():
            self._video_search_timer.stop()
            self._on_video_search_applied()
        else:
            self._video_search_timer.start()

    def _on_video_search_applied(self) -> None:
        if self._is_closing or self._video_report is None:
            return
        self._refresh_video_tag_filter_button()
        self._populate_video_table(redraw_scatter_on_change=False)
        self._draw_video_scatter()

    def _flush_video_search_if_pending(self) -> None:
        if self._video_search_timer.isActive():
            self._video_search_timer.stop()
            self._on_video_search_applied()

    def _on_clear_video_map_selection(self) -> None:
        self._video_lasso_selected.clear()
        self.video_clear_sel_btn.setVisible(False)
        self._populate_video_table(redraw_scatter_on_change=False)
        self._draw_video_scatter()

    def _filtered_video_records(self) -> list[VideoSummaryRecord]:
        if self._video_report is None:
            return []
        q = self.video_search_input.text().strip().lower()
        pool = self._filter_video_records_with_seen(
            self._video_report.records,
            preset=self._video_preset,
            source=self._video_source,
            unlabeled_only=self._video_unlabeled_only,
            tags=self._selected_video_tag_filters,
            include_pinned=True,
        )
        if q:
            pool = [
                r
                for r in pool
                if q
                in (
                    f"{r.video} {r.cage} {r.primary_bucket} "
                    f"{_display_video_bucket(r.primary_bucket)} "
                    + " ".join(r.outlier_tags)
                    + (f" {r.comment_search_text}" if r.comment_search_text else "")
                ).lower()
            ]
        if self._video_lasso_selected:
            pool = [r for r in pool if r.video in self._video_lasso_selected]
        return pool

    def _find_video_table_row(self, video_name: str) -> int | None:
        """Return the row index matching `video_name` in `video_table`, or None."""
        for r in range(self.video_table.rowCount()):
            it = self.video_table.item(r, 0)
            if it is not None and str(it.data(Qt.ItemDataRole.UserRole) or "") == video_name:
                return r
        return None

    def _active_video_seen_behavior(self) -> str:
        """Return behavior scope key for persisted whole-video Seen tracking."""
        if self._video_report is not None:
            return (
                "__ALL_MC__"
                if self._video_report.include_all_multiclass
                else self._video_report.behavior
            )
        active_beh, include_all_mc = self._active_video_scope_key()
        return "__ALL_MC__" if include_all_mc else active_beh

    def _seen_videos_set(self) -> set[str]:
        """Return persistent Seen video basenames directly from ``ExaminedBoutStore``."""
        beh = self._active_video_seen_behavior()
        if not beh:
            return set()
        return self._examined_store.seen_videos_for_behavior(beh)

    def _sync_seen_videos_from_store(self, *, reload_disk: bool = False) -> None:
        """Reload persisted video Seen flags from disk when requested."""
        if reload_disk:
            self._examined_store.load()

    def _is_video_seen(self, video_name: str | None) -> bool:
        """Return True if ``video_name`` is marked as Seen for the active behavior."""
        if not video_name:
            return False
        beh = self._active_video_seen_behavior()
        if not beh:
            return False
        return self._examined_store.is_video_seen(Path(str(video_name)).name, beh)

    def _make_video_seen_item(self, video_name: str) -> _SortableTableItem:
        """Build the Col 9 (`Seen`) sortable table cell for a video row."""
        is_seen = self._is_video_seen(video_name)
        if is_seen:
            it_seen = _SortableTableItem("✓", sort_key=(1, video_name.lower()))
            it_seen.setForeground(QtGui.QColor(SAGE_DARK))
            sfont = it_seen.font()
            sfont.setBold(True)
            it_seen.setFont(sfont)
        else:
            it_seen = _SortableTableItem("—", sort_key=(0, video_name.lower()))
            it_seen.setForeground(QtGui.QColor(INK_SUBTLE))
        it_seen.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        it_seen.setToolTip(
            "Automatically marked Seen (✓) when opened in JABS - click this cell or press (V) to toggle"
        )
        return it_seen

    def _sync_video_seen_button(self) -> None:
        """Update the ``✓ Seen (V)`` / ``↺ Unseen (V)`` button for the selected video."""
        vname = self._selected_video_name
        if not vname:
            self.video_seen_btn.setEnabled(False)
            self.video_seen_btn.setText("✓ Seen (V)")
            self.video_seen_btn.setStyleSheet(SECONDARY_ACTION_BTN_QSS)
            return
        self.video_seen_btn.setEnabled(True)
        if self._is_video_seen(vname):
            self.video_seen_btn.setText("↺ Unseen (V)")
            self.video_seen_btn.setStyleSheet(SEEN_ACTIVE_BTN_QSS)
            self.video_seen_btn.setToolTip("Clear Seen checkmark for this video [V]")
        else:
            self.video_seen_btn.setText("✓ Seen (V)")
            self.video_seen_btn.setStyleSheet(SECONDARY_ACTION_BTN_QSS)
            self.video_seen_btn.setToolTip("Mark this video as Seen (✓) [V]")

    def _refresh_video_table_seen_cell(self, video_name: str) -> None:
        """Refresh Col 9 (`Seen`) in-place without disturbing sort order or selection."""
        row = self._find_video_table_row(video_name)
        if row is not None and row < self.video_table.rowCount():
            self.video_table.setItem(row, 9, self._make_video_seen_item(video_name))

    def _remove_video_rows_from_table(
        self,
        bases_to_remove: set[str],
        *,
        advance_if_selected: bool = True,
    ) -> None:
        """Remove video rows matching `bases_to_remove` cleanly and update selection."""
        if not bases_to_remove:
            return
        rows_to_rm: list[int] = []
        for r in range(self.video_table.rowCount()):
            it = self.video_table.item(r, 0)
            if it is not None:
                vname = str(it.data(Qt.ItemDataRole.UserRole) or "")
                if Path(vname).name in bases_to_remove:
                    rows_to_rm.append(r)
        if not rows_to_rm:
            return

        prev_sel = self._selected_video_name
        prev_base = Path(prev_sel).name if prev_sel else ""
        sel_removed = bool(prev_base and prev_base in bases_to_remove)
        prev_sel_row = self._find_video_table_row(prev_sel) if prev_sel else None
        if prev_sel_row is None:
            prev_sel_row = rows_to_rm[0]

        self.video_table.blockSignals(True)
        self.video_table.setUpdatesEnabled(False)
        self._suppress_auto_seek = True
        try:
            for r in sorted(rows_to_rm, reverse=True):
                self.video_table.removeRow(r)
            n_left = self.video_table.rowCount()
            if sel_removed:
                if advance_if_selected and n_left > 0:
                    nxt_row = min(prev_sel_row, n_left - 1)
                    self._select_and_scroll_row(self.video_table, nxt_row)
                    sel_it = self.video_table.item(nxt_row, 0)
                    self._selected_video_name = (
                        str(sel_it.data(Qt.ItemDataRole.UserRole) or "")
                        if sel_it is not None
                        else None
                    )
                else:
                    self._selected_video_name = None
                    self.video_table.clearSelection()
                    self.video_table.setCurrentCell(-1, -1)
            elif prev_sel is not None:
                new_r = self._find_video_table_row(prev_sel)
                if new_r is not None:
                    self._select_and_scroll_row(self.video_table, new_r)
        finally:
            self._suppress_auto_seek = False
            self.video_table.setUpdatesEnabled(True)
            self.video_table.blockSignals(False)

        self._video_scrubbed_frame = None
        self._video_scrubbed_identity = None
        self._update_video_inspector_card()
        if self._mode == "videos":
            self._draw_video_scatter()

    def _prune_unselected_pinned_todo_videos(self) -> None:
        """Drop previously opened Seen videos from ``To Do`` once selection moves away."""
        if self._is_closing or not self._video_unseen_only or not self._pinned_todo_video_names:
            return
        keep_base = Path(self._selected_video_name).name if self._selected_video_name else ""
        seen_set = self._seen_videos_set()
        to_remove = {b for b in self._pinned_todo_video_names if b != keep_base and b in seen_set}
        if not to_remove:
            return
        self._pinned_todo_video_names -= to_remove
        self._remove_video_rows_from_table(to_remove, advance_if_selected=False)

    def _mark_loaded_jabs_video_seen(self) -> None:
        """Auto-mark the currently loaded JABS video as Seen when edited in JABS."""
        if self._is_closing:
            return
        base = self._loaded_video_name()
        if base:
            self._mark_video_seen(base, pin_if_todo=True)

    def _apply_videos_seen(
        self,
        video_names: Sequence[str],
        *,
        seen: bool,
        pin_if_todo: bool = False,
        status_template: str | None = None,
    ) -> None:
        """Single ExaminedBoutStore-backed update flow for marking or unmarking video Seen flags."""
        beh = self._active_video_seen_behavior()
        if not beh:
            return

        seen_set = self._seen_videos_set()
        targets: list[str] = []
        bases: set[str] = set()
        store_changed = False
        pin_added = False

        for vname in sorted(set(video_names)):
            base = Path(str(vname)).name
            if not base:
                continue
            rec = self._get_video_record(vname)
            canonical_name = rec.video if rec is not None else str(vname)
            targets.append(canonical_name)
            bases.add(base)
            already_seen = base in seen_set
            if seen:
                if not already_seen:
                    self._examined_store.mark_video(base, beh, persist=False)
                    seen_set.add(base)
                    store_changed = True
                if self._video_unseen_only and pin_if_todo:
                    if base not in self._pinned_todo_video_names:
                        self._pinned_todo_video_names.add(base)
                        pin_added = True
                else:
                    self._pinned_todo_video_names.discard(base)
            else:
                if already_seen:
                    self._examined_store.unmark_video(base, beh, persist=False)
                    seen_set.discard(base)
                    store_changed = True
                self._pinned_todo_video_names.discard(base)

        if not targets:
            return
        if not store_changed and not pin_added and (seen and pin_if_todo):
            return

        if store_changed:
            self._examined_store.save()

        self._update_video_filter_counts()
        self._refresh_video_tag_filter_button()

        if seen and not pin_if_todo and self._video_unseen_only:
            to_remove = bases | (self._pinned_todo_video_names & seen_set)
            self._pinned_todo_video_names -= to_remove
            self._remove_video_rows_from_table(to_remove, advance_if_selected=True)
        elif (
            not seen
            and self._video_unseen_only
            and any(self._find_video_table_row(v) is None for v in targets)
        ):
            self._populate_video_table(redraw_scatter_on_change=False)
        else:
            for vname in targets:
                self._refresh_video_table_seen_cell(vname)
            sel_base = Path(self._selected_video_name).name if self._selected_video_name else ""
            if sel_base in bases:
                self._sync_video_seen_button()

        if self._mode == "videos" and (
            not seen or (not self._video_unseen_only) or (pin_if_todo and store_changed)
        ):
            self._draw_video_scatter()

        if status_template:
            first_short = _short_video_name(targets[0])
            self.status_summary_label.setText(
                status_template.format(count=len(targets), video=first_short)
            )

    def _mark_video_seen(self, video_name: str, *, pin_if_todo: bool = True) -> None:
        """Persist ``video_name`` as Seen if not already marked and refresh UI in-place."""
        self._apply_videos_seen([video_name], seen=True, pin_if_todo=pin_if_todo)

    def _toggle_video_seen(self, video_name: str) -> None:
        """Toggle persistent Seen checkmark for ``video_name`` and update UI cleanly."""
        if not Path(str(video_name)).name:
            return
        if self._is_video_seen(video_name):
            self._apply_videos_seen(
                [video_name],
                seen=False,
                status_template="↺ Unmarked {video} Seen",
            )
        else:
            self._apply_videos_seen(
                [video_name],
                seen=True,
                pin_if_todo=False,
                status_template="✓ Marked {video} Seen",
            )

    def _on_toggle_video_seen_clicked(self) -> None:
        """Toggle Seen checkmark on the currently selected video in the Videos tab."""
        if self._selected_video_name:
            self._toggle_video_seen(self._selected_video_name)

    def _fit_video_table_columns(self) -> None:
        """One-shot column sizing protecting Col 0 (`Video`) from collapsing on compact windows."""
        max_widths = {1: 168, 2: 122, 3: 62, 4: 112, 5: 94, 6: 104, 7: 90, 8: 112, 9: 68}
        other_total = 0
        for c_i in range(1, 10):
            self.video_table.resizeColumnToContents(c_i)
            min_w = 60 if c_i == 9 else 54
            w = min(max(self.video_table.columnWidth(c_i) + 14, min_w), max_widths[c_i])
            self.video_table.setColumnWidth(c_i, w)
            other_total += w
        vbar = self.video_table.verticalScrollBar()
        sb_w = 0
        if vbar is not None and not vbar.isVisible() and self.video_table.rowCount() > 0:
            est_h = (
                self.video_table.rowCount()
                * self.video_table.verticalHeader().defaultSectionSize()
            )
            if est_h > max(0, self.video_table.viewport().height()):
                sb_w = max(16, int(vbar.sizeHint().width()))
        vp_w = self.video_table.viewport().width() - sb_w
        col0_w = max(185, (vp_w - other_total - 6) if vp_w > 240 else 195)
        self.video_table.setColumnWidth(0, col0_w)

    def _populate_video_table(
        self,
        *_: Any,
        redraw_scatter_on_change: bool = True,
    ) -> None:
        if self._video_report is None:
            self.video_table.setRowCount(0)
            return

        src = self._video_source
        recs = self._filtered_video_records()
        prev_video = self._selected_video_name

        self.video_table.blockSignals(True)
        self.video_table.setUpdatesEnabled(False)
        try:
            self.video_table.setRowCount(0)
            self.video_table.setRowCount(len(recs))

            for row_idx, rec in enumerate(recs):
                short_vid = _short_video_name(rec.video)
                # Col 0: Video (+ concise primary #hashtag badge when annotated)
                vid_cell_txt = (
                    f"{short_vid}  #{rec.comment_tags[0]}"
                    + (f" +{len(rec.comment_tags) - 1}" if len(rec.comment_tags) > 1 else "")
                    if rec.comment_tags
                    else short_vid
                )
                it_vid = _SortableTableItem(
                    vid_cell_txt, sort_key=(short_vid.lower(), rec.video.lower())
                )
                it_vid.setData(Qt.ItemDataRole.UserRole, rec.video)
                vid_tip = f"{rec.video} ({_plural(rec.n_animals, 'animal track')})"
                if rec.comment_annotations:
                    _, multi_tags = format_comment_summary(rec.comment_annotations)
                    if multi_tags:
                        vid_tip = f"{vid_tip}\n{multi_tags}"
                it_vid.setToolTip(vid_tip)
                self.video_table.setItem(row_idx, 0, it_vid)

                # Col 1: Screening Bucket (quiet semantic dot + plain label, zero loud fills)
                disp_bucket = _display_video_bucket(rec.primary_bucket)
                bkt_sev = _VIDEO_BUCKET_SEVERITY.get(rec.primary_bucket, "neutral")
                sev_style = ISSUE_SEVERITY_STYLES[bkt_sev]
                dot_hex = INK_SUBTLE if bkt_sev == "neutral" else sev_style.accent_hex
                it_bkt = _SortableTableItem(
                    disp_bucket,
                    sort_key=(
                        float(rec.outlier_score),
                        rec.active_frames(src),
                        rec.active_bouts(src),
                    ),
                )
                it_bkt.setIcon(make_color_dot_icon(dot_hex, size=7))
                it_bkt.setForeground(QtGui.QColor(sev_style.text_hex))
                bfont = it_bkt.font()
                bfont.setWeight(
                    QtGui.QFont.Weight.Medium
                    if rec.primary_bucket != "Normal"
                    else QtGui.QFont.Weight.Normal
                )
                it_bkt.setFont(bfont)
                it_bkt.setToolTip(
                    f"{disp_bucket}"
                    + (f" ({', '.join(rec.outlier_tags)})" if rec.outlier_tags else "")
                )
                self.video_table.setItem(row_idx, 1, it_bkt)

                # Col 2: Frames (%)
                f_cnt = rec.active_frames(src)
                pct = rec.active_pct(src)
                fps = self._video_fps(rec.video)
                sec_tot = frames_to_seconds(f_cnt, fps)
                f_txt = f"{f_cnt:,}f ({pct:.1f}%)" if f_cnt > 0 else "0f (0.0%)"
                it_frm = _SortableTableItem(f_txt, sort_key=(int(f_cnt), float(pct)))
                it_frm.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                it_frm.setToolTip(
                    f"{f_cnt:,} frames ({sec_tot:.1f} s) out of {rec.valid_frames:,} valid frames"
                )
                if f_cnt == 0:
                    it_frm.setForeground(QtGui.QColor("#64748B"))
                self.video_table.setItem(row_idx, 2, it_frm)

                # Col 3: Bouts
                b_cnt = rec.active_bouts(src)
                it_bouts = _SortableTableItem(str(b_cnt), sort_key=(int(b_cnt), int(f_cnt)))
                it_bouts.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                it_bouts.setToolTip(
                    f"{_plural(b_cnt, 'bout')} across {_plural(rec.n_animals, 'animal track')} "
                    f"({rec.pred_bouts_per_min:.1f} bouts/min)"
                )
                if b_cnt == 0:
                    it_bouts.setForeground(QtGui.QColor("#64748B"))
                self.video_table.setItem(row_idx, 3, it_bouts)

                # Col 4: Max Bout
                max_b = rec.active_max_bout(src)
                mb_txt = f"{max_b}f ({frames_to_seconds(max_b, fps):.1f}s)" if max_b > 0 else "—"
                it_max = _SortableTableItem(mb_txt, sort_key=int(max_b))
                it_max.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                self.video_table.setItem(row_idx, 4, it_max)

                # Col 5: Low-Conf Behavior (E3a) — clean typography, no noisy cell background
                e3a_b = rec.pred_low_conf_pos_bouts
                if e3a_b > 0:
                    min_p_s = (
                        f" ({rec.pred_min_bout_prob:.2f})"
                        if math.isfinite(rec.pred_min_bout_prob)
                        else ""
                    )
                    e3a_txt = f"{e3a_b}{min_p_s}"
                    e3a_sort = (
                        e3a_b,
                        rec.pred_low_conf_pos_frames,
                        -(
                            rec.pred_min_bout_prob
                            if math.isfinite(rec.pred_min_bout_prob)
                            else 1.0
                        ),
                    )
                elif "E3a_low_conf_pos" in rec.outlier_tags and math.isfinite(
                    rec.pred_min_bout_prob
                ):
                    e3a_txt = f"min {rec.pred_min_bout_prob:.2f}"
                    e3a_sort = (0, 1, -rec.pred_min_bout_prob)
                else:
                    e3a_txt = "—"
                    e3a_sort = (0, 0, -1.0)
                it_e3a = _SortableTableItem(e3a_txt, sort_key=e3a_sort)
                it_e3a.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if e3a_b > 0 or "E3a_low_conf_pos" in rec.outlier_tags:
                    it_e3a.setForeground(QtGui.QColor("#991B1B"))
                    efont = it_e3a.font()
                    efont.setWeight(QtGui.QFont.Weight.Medium)
                    it_e3a.setFont(efont)
                    it_e3a.setToolTip(
                        f"{_plural(e3a_b, 'low-confidence behavior bout')} "
                        f"(min bout confidence {rec.pred_min_bout_prob:.2f})"
                    )
                else:
                    it_e3a.setForeground(QtGui.QColor("#94A3B8"))
                self.video_table.setItem(row_idx, 5, it_e3a)

                # Col 6: Near-Miss Not-Behavior (E3b) — `count (seconds)` avoids `s` unit collision
                e3b_s = rec.pred_low_conf_none_spans
                if e3b_s > 0:
                    e3b_sec = frames_to_seconds(rec.pred_low_conf_none_frames, fps)
                    e3b_txt = f"{e3b_s} ({e3b_sec:.1f}s)"
                    e3b_sort = (e3b_s, rec.pred_low_conf_none_frames)
                else:
                    e3b_txt = "—"
                    e3b_sort = (0, 0)
                it_e3b = _SortableTableItem(e3b_txt, sort_key=e3b_sort)
                it_e3b.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if e3b_s > 0:
                    it_e3b.setForeground(QtGui.QColor("#92400E"))
                    nfont = it_e3b.font()
                    nfont.setWeight(QtGui.QFont.Weight.Medium)
                    it_e3b.setFont(nfont)
                    it_e3b.setToolTip(
                        f"{_plural(e3b_s, 'standalone near-miss Not-Behavior span')} "
                        f"({rec.pred_low_conf_none_frames} frames = "
                        f"{frames_to_seconds(rec.pred_low_conf_none_frames, fps):.1f} s)"
                    )
                else:
                    it_e3b.setForeground(QtGui.QColor("#94A3B8"))
                self.video_table.setItem(row_idx, 6, it_e3b)

                # Col 7: Conf (behavior prob if behavior > 0 else Not-Behavior confidence)
                if rec.has_predictions:
                    if rec.pred_pos_frames > 0 and math.isfinite(rec.pred_mean_prob):
                        conf_val = float(rec.pred_mean_prob)
                        conf_txt = f"{conf_val * 100:.0f}%"
                    elif math.isfinite(rec.pred_mean_none_prob):
                        conf_val = float(rec.pred_mean_none_prob)
                        conf_txt = f"{conf_val * 100:.0f}% None"
                    else:
                        conf_val = -1.0
                        conf_txt = "—"
                else:
                    conf_val = -1.0
                    conf_txt = "No Preds"
                it_conf = _SortableTableItem(conf_txt, sort_key=conf_val)
                it_conf.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                self.video_table.setItem(row_idx, 7, it_conf)

                # Col 8: Human Labels Summary — clean text without ✓ so it never collides with Seen ✓
                if rec.has_labels:
                    lbl_tot = rec.label_pos_frames + rec.label_neg_frames
                    lbl_txt = f"{rec.label_pos_bouts}+ / {rec.label_neg_bouts}\u2212"
                    if rec.label_dual_class_tracks > 0:
                        lbl_txt += f" ({rec.label_dual_class_tracks} CV)"
                    it_lbl = _SortableTableItem(
                        lbl_txt, sort_key=(2, rec.label_dual_class_tracks, lbl_tot)
                    )
                    it_lbl.setForeground(QtGui.QColor("#166534"))
                    lfont = it_lbl.font()
                    lfont.setWeight(QtGui.QFont.Weight.Medium)
                    it_lbl.setFont(lfont)
                    it_lbl.setToolTip(
                        f"Human labels: {rec.label_pos_frames}f Pos ({_plural(rec.label_pos_bouts, 'bout')}), "
                        f"{rec.label_neg_frames}f Neg ({_plural(rec.label_neg_bouts, 'bout')}), "
                        f"{_plural(rec.label_dual_class_tracks, 'dual-class CV track')}"
                    )
                else:
                    it_lbl = _SortableTableItem("Unlabeled", sort_key=(0, 0, 0))
                    it_lbl.setForeground(QtGui.QColor("#64748B"))
                it_lbl.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.video_table.setItem(row_idx, 8, it_lbl)

                # Col 9: Seen (✓ / —) — clickable directly in the table & sortable
                self.video_table.setItem(row_idx, 9, self._make_video_seen_item(rec.video))

            if len(recs) > 1:
                vhdr = self.video_table.horizontalHeader()
                vhdr.setSortIndicatorShown(True)
                vhdr.setSortIndicator(self._video_table_sort_col, self._video_table_sort_order)
                self.video_table.sortItems(
                    self._video_table_sort_col, self._video_table_sort_order
                )

            self._fit_video_table_columns()

            reselect_row = 0
            if prev_video is not None and len(recs) > 0:
                found_r = self._find_video_table_row(prev_video)
                if found_r is not None:
                    reselect_row = found_r
        finally:
            self.video_table.setUpdatesEnabled(True)
            self.video_table.blockSignals(False)

        if len(recs) > 0:
            self._suppress_auto_seek = True
            try:
                self._select_and_scroll_row(self.video_table, reselect_row)
            finally:
                self._suppress_auto_seek = False
            sel_it = self.video_table.item(reselect_row, 0)
            self._selected_video_name = (
                str(sel_it.data(Qt.ItemDataRole.UserRole) or "")
                if sel_it is not None
                else recs[0].video
            )
            self._pending_video_click_already_sought_name = None
            self._video_scrubbed_frame = None
            self._video_scrubbed_identity = None
            self._update_video_inspector_card()
            if redraw_scatter_on_change and self._selected_video_name != prev_video:
                self._update_video_scatter_selection_ring()
        else:
            self._selected_video_name = None
            self._pending_video_click_already_sought_name = None
            self._video_scrubbed_frame = None
            self._video_scrubbed_identity = None
            self._update_video_inspector_card()
            if redraw_scatter_on_change and prev_video is not None:
                self._update_video_scatter_selection_ring()

    def _on_video_table_header_clicked(self, col: int) -> None:
        if self._video_report is None or self.video_table.rowCount() == 0:
            return
        if self._video_table_sort_col == col:
            order = (
                Qt.SortOrder.AscendingOrder
                if self._video_table_sort_order == Qt.SortOrder.DescendingOrder
                else Qt.SortOrder.DescendingOrder
            )
        else:
            order = Qt.SortOrder.AscendingOrder if col == 0 else Qt.SortOrder.DescendingOrder
        self._video_table_sort_col = col
        self._video_table_sort_order = order

        vhdr = self.video_table.horizontalHeader()
        vhdr.setSortIndicatorShown(True)
        vhdr.setSortIndicator(col, order)

        prev_vid = self._selected_video_name
        self.video_table.blockSignals(True)
        self.video_table.setUpdatesEnabled(False)
        self._suppress_auto_seek = True
        try:
            self.video_table.sortItems(col, order)
            if prev_vid is not None:
                new_r = self._find_video_table_row(prev_vid)
                if new_r is not None:
                    self._select_and_scroll_row(self.video_table, new_r)
        finally:
            self._suppress_auto_seek = False
            self.video_table.setUpdatesEnabled(True)
            self.video_table.blockSignals(False)

    def _update_video_scatter_selection_ring(self) -> None:
        """Move the selected-video highlight ring in O(1) without rebuilding the full 2D scatter."""
        if (
            self._video_scatter_sel_artist is None
            or self._video_scatter_coords is None
            or not self._video_scatter_names
        ):
            self._draw_video_scatter()
            return
        vname = self._selected_video_name
        if vname is not None and vname in self._video_scatter_names:
            s_i = self._video_scatter_names.index(vname)
            self._video_scatter_sel_artist.set_offsets(
                np.array(
                    [
                        [
                            float(self._video_scatter_coords[s_i, 0]),
                            float(self._video_scatter_coords[s_i, 1]),
                        ]
                    ],
                    dtype=np.float64,
                )
            )
            self._video_scatter_sel_artist.set_visible(True)
        else:
            self._video_scatter_sel_artist.set_offsets(np.empty((0, 2), dtype=np.float64))
            self._video_scatter_sel_artist.set_visible(False)
        self.scatter_canvas.draw_idle()

    def _on_video_table_selection_changed(self) -> None:
        if self._video_report is None:
            return
        sel = self.video_table.selectedItems()
        if not sel:
            return
        row = sel[0].row()
        it = self.video_table.item(row, 0)
        if it is None:
            return
        vname = str(it.data(Qt.ItemDataRole.UserRole) or "")
        if not vname:
            return
        press_btn = self._video_table_mouse_press_btn
        is_right_click = press_btn == Qt.MouseButton.RightButton
        skip_seek_for_click = self._video_table_mouse_press_col == 9 or is_right_click
        self._selected_video_name = vname
        self._video_scrubbed_frame = None
        self._video_scrubbed_identity = None
        self._update_video_scatter_selection_ring()
        self._update_video_inspector_card()
        if (
            self.auto_seek_action.isChecked()
            and not self._suppress_auto_seek
            and not skip_seek_for_click
        ):
            rec = self._get_video_record(vname)
            if rec is not None:
                from_left_click = press_btn == Qt.MouseButton.LeftButton
                self._pending_video_click_already_sought_name = vname if from_left_click else None
                self._seek_video_in_main_window(
                    rec,
                    frame_zero=False,
                    bring_to_front=from_left_click,
                    mark_viewed=from_left_click,
                )
        else:
            self._pending_video_click_already_sought_name = None
        if press_btn is None:
            self._prune_unselected_pinned_todo_videos()

    def _on_video_table_cell_clicked(self, row: int, col: int) -> None:
        """Seek JABS on row click, or toggle Seen directly when clicking Col 9 (`Seen`)."""
        btn = self._video_table_mouse_press_btn
        self._clear_video_table_mouse_press_state()
        if self._video_report is None or btn == Qt.MouseButton.RightButton:
            return
        it = self.video_table.item(row, 0)
        if it is None:
            return
        vname = str(it.data(Qt.ItemDataRole.UserRole) or "")
        if not vname:
            return
        if col == 9:
            self._pending_video_click_already_sought_name = None
            self._selected_video_name = vname
            self._toggle_video_seen(vname)
            self._prune_unselected_pinned_todo_videos()
            return
        if self._pending_video_click_already_sought_name == vname:
            self._pending_video_click_already_sought_name = None
            if self.auto_seek_action.isChecked():
                self._request_bring_main_window_to_front()
            self._prune_unselected_pinned_todo_videos()
            return
        self._pending_video_click_already_sought_name = None
        self._selected_video_name = vname
        self._video_scrubbed_frame = None
        self._video_scrubbed_identity = None
        self._update_video_scatter_selection_ring()
        self._update_video_inspector_card()
        if self.auto_seek_action.isChecked():
            rec = self._get_video_record(vname)
            if rec is not None:
                self._seek_video_in_main_window(
                    rec, frame_zero=False, bring_to_front=True, mark_viewed=True
                )
        self._prune_unselected_pinned_todo_videos()

    def _select_video_by_name(self, video_name: str, *, seek_in_jabs: bool = True) -> None:
        self._clear_video_table_mouse_press_state()
        if not video_name or self._video_report is None:
            return
        self._selected_video_name = video_name
        self._video_scrubbed_frame = None
        self._video_scrubbed_identity = None
        seek_epoch_before = self._video_seek_epoch
        row = self._find_video_table_row(video_name)
        if row is not None:
            prev_sup = self._suppress_auto_seek
            if not seek_in_jabs:
                self._suppress_auto_seek = True
            try:
                selected_rows = {it.row() for it in self.video_table.selectedItems()}
                if selected_rows == {row}:
                    if self.video_table.currentRow() != row:
                        self.video_table.blockSignals(True)
                        try:
                            self.video_table.setCurrentCell(row, 0)
                        finally:
                            self.video_table.blockSignals(False)
                    self._on_video_table_selection_changed()
                else:
                    self._select_and_scroll_row(self.video_table, row)
            finally:
                self._suppress_auto_seek = prev_sup
            if seek_in_jabs and self.auto_seek_action.isChecked() and not self._suppress_auto_seek:
                if self._video_seek_epoch == seek_epoch_before:
                    rec = self._get_video_record(video_name)
                    if rec is not None:
                        self._seek_video_in_main_window(
                            rec, frame_zero=False, bring_to_front=True, mark_viewed=True
                        )
                else:
                    if self.auto_mark_viewed_action.isChecked():
                        self._mark_video_seen(video_name)
                    self._request_bring_main_window_to_front()
            self._prune_unselected_pinned_todo_videos()
            return
        self.video_table.blockSignals(True)
        self._suppress_auto_seek = True
        try:
            self.video_table.clearSelection()
            self.video_table.setCurrentCell(-1, -1)
        finally:
            self._suppress_auto_seek = False
            self.video_table.blockSignals(False)
        self._update_video_scatter_selection_ring()
        self._update_video_inspector_card()
        if seek_in_jabs and self.auto_seek_action.isChecked():
            rec = self._get_video_record(video_name)
            if rec is not None:
                self._seek_video_in_main_window(
                    rec, frame_zero=False, bring_to_front=True, mark_viewed=True
                )
        self._prune_unselected_pinned_todo_videos()

    def _relax_video_preset_if_disjoint(self, picked: set[str]) -> str:
        """Relax preset and/or To Do filter when boxing dimmed map points outside active view."""
        if self._video_report is None or not picked:
            return ""
        cur_names = {r.video for r in self._filtered_video_records()}
        if picked & cur_names:
            return ""
        text_q = self.video_search_input.text()
        if self._video_preset != "all":
            all_preset_names = {
                r.video
                for r in filter_video_records(
                    self._video_report.records,
                    preset="all",
                    source=self._video_source,
                    unlabeled_only=self._video_unlabeled_only,
                    text_query=text_q,
                    tags=self._selected_video_tag_filters,
                    unseen_only=self._video_unseen_only,
                    seen_videos=self._seen_videos_set() if self._video_unseen_only else None,
                    pinned_todo_videos=(
                        self._pinned_todo_video_names if self._video_unseen_only else None
                    ),
                )
            }
            if picked & all_preset_names:
                self._video_preset = "all"
                idx = self.videos_preset_combo.findData("all")
                if idx >= 0:
                    self.videos_preset_combo.blockSignals(True)
                    self.videos_preset_combo.setCurrentIndex(idx)
                    self.videos_preset_combo.blockSignals(False)
                self._sync_video_quick_pills_from_preset()
                return "preset"
        if self._video_unseen_only:
            unfiltered_cur_names = {
                r.video
                for r in filter_video_records(
                    self._video_report.records,
                    preset=self._video_preset,
                    source=self._video_source,
                    unlabeled_only=self._video_unlabeled_only,
                    text_query=text_q,
                    tags=self._selected_video_tag_filters,
                )
            }
            if picked & unfiltered_cur_names:
                self._set_video_unseen_only(False, redraw=False)
                self._update_video_filter_counts()
                self._refresh_video_tag_filter_button()
                return "todo"
            if self._video_preset != "all":
                unfiltered_all_names = {
                    r.video
                    for r in filter_video_records(
                        self._video_report.records,
                        preset="all",
                        source=self._video_source,
                        unlabeled_only=self._video_unlabeled_only,
                        text_query=text_q,
                        tags=self._selected_video_tag_filters,
                    )
                }
                if picked & unfiltered_all_names:
                    self._video_preset = "all"
                    idx = self.videos_preset_combo.findData("all")
                    if idx >= 0:
                        self.videos_preset_combo.blockSignals(True)
                        self.videos_preset_combo.setCurrentIndex(idx)
                        self.videos_preset_combo.blockSignals(False)
                    self._sync_video_quick_pills_from_preset()
                    self._set_video_unseen_only(False, redraw=False)
                    self._update_video_filter_counts()
                    self._refresh_video_tag_filter_button()
                    return "both"
        return ""

    def _on_video_scatter_box_selected(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        *,
        additive: bool = False,
    ) -> None:
        if self._video_scatter_coords is None or not self._video_scatter_names:
            return
        coords = self._video_scatter_coords
        picked = {
            self._video_scatter_names[i]
            for i in range(len(self._video_scatter_names))
            if x0 <= float(coords[i, 0]) <= x1 and y0 <= float(coords[i, 1]) <= y1
        }
        if additive:
            picked |= self._video_lasso_selected
        if not picked:
            self.status_summary_label.setText("0 videos inside map selection box.")
            return
        relaxed = self._relax_video_preset_if_disjoint(picked)
        self._video_lasso_selected = picked
        self.video_clear_sel_btn.setText(f"✕ Map Selection ({len(picked)})")
        self.video_clear_sel_btn.setVisible(True)
        self._populate_video_table(redraw_scatter_on_change=False)
        self._draw_video_scatter()
        note = {
            "preset": " (switched filter to All Videos)",
            "todo": " (included Seen videos)",
            "both": " (switched to All Videos & included Seen)",
        }.get(relaxed, "")
        self.status_summary_label.setText(
            f"Selected {_plural(len(picked), 'video')} from 2D map{note} — press Esc to clear"
        )

    def _on_video_scatter_lasso_selected(self, poly_xy: Any, *, additive: bool = False) -> None:
        if self._video_scatter_coords is None or not self._video_scatter_names or poly_xy is None:
            return
        poly_arr = np.asarray(poly_xy, dtype=np.float64)
        if poly_arr.ndim != 2 or len(poly_arr) < 3:
            return
        inside = MplPath(poly_arr).contains_points(self._video_scatter_coords)
        picked = {self._video_scatter_names[i] for i in np.flatnonzero(inside)}
        if additive:
            picked |= self._video_lasso_selected
        if not picked:
            self.status_summary_label.setText("0 videos inside lasso selection.")
            return
        relaxed = self._relax_video_preset_if_disjoint(picked)
        self._video_lasso_selected = picked
        self.video_clear_sel_btn.setText(f"✕ Lasso ({len(picked)})")
        self.video_clear_sel_btn.setVisible(True)
        self._populate_video_table(redraw_scatter_on_change=False)
        self._draw_video_scatter()
        note = {
            "preset": " (switched filter to All Videos)",
            "todo": " (included Seen videos)",
            "both": " (switched to All Videos & included Seen)",
        }.get(relaxed, "")
        self.status_summary_label.setText(
            f"Selected {_plural(len(picked), 'video')} via lasso{note} — press Esc to clear"
        )

    def _draw_video_scatter(self) -> None:
        """Render the Videos-mode outlier scatter plot with BALE typography defaults."""
        with matplotlib.rc_context(BALE_MPL_RC):
            self._draw_video_scatter_impl()

    def _draw_video_scatter_impl(self) -> None:
        """Render the Videos-mode whole-video scatter plot onto `scatter_ax`."""
        self.scatter_fig.patch.set_facecolor(STONE_BG)
        ax = self.scatter_ax
        ax.clear()
        ax.set_facecolor(STONE_BG)
        ax.set_aspect("auto", adjustable="box")
        self._video_scatter_sel_artist = None

        if self._video_report is None:
            self._scatter_outside_legend_active = False
            ax.text(
                0.5,
                0.5,
                "Scanning all project videos…",
                ha="center",
                va="center",
                fontsize=11.0,
                color="#475569",
                transform=ax.transAxes,
            )
            self._video_scatter_coords = None
            self._video_scatter_names = []
            self.scatter_canvas.set_pick_points(None)
            self.scatter_canvas.mark_layout_dirty()
            self.scatter_canvas.draw_idle()
            return

        src = self._video_source
        # Plot all scope-eligible videos (unlabeled filter respected) so preset/map selection stands out in context
        base_recs = filter_video_records(
            self._video_report.records,
            preset="all",
            source=src,
            unlabeled_only=self._video_unlabeled_only,
        )
        if not base_recs:
            self._scatter_outside_legend_active = False
            ax.text(
                0.5,
                0.5,
                "No videos match the active filter.",
                ha="center",
                va="center",
                fontsize=11.0,
                color="#475569",
                transform=ax.transAxes,
            )
            self._video_scatter_coords = None
            self._video_scatter_names = []
            self.scatter_canvas.set_pick_points(None)
            self.scatter_canvas.mark_layout_dirty()
            self.scatter_canvas.draw_idle()
            return

        active_set = {r.video for r in self._filtered_video_records()}
        coords = np.array(
            [[float(r.active_bouts(src)), float(r.active_pct(src))] for r in base_recs],
            dtype=np.float64,
        )
        names = [r.video for r in base_recs]
        self._video_scatter_coords = coords
        self._video_scatter_names = names

        max_x = float(np.max(coords[:, 0])) if len(coords) else 1.0
        max_y = float(np.max(coords[:, 1])) if len(coords) else 1.0
        xlim_lo = -max(0.6, 0.05 * max(max_x, 4.0))
        xlim_hi = max(3.0, max_x * 1.12)
        ylim_lo = -max(0.5, 0.06 * max(max_y, 5.0))
        ylim_hi = max(4.0, max_y * 1.14)

        # Cohort E1 P90 reference lines with subtle direct "P90" labels
        thr = self._video_report.thresholds or {}
        b_thr = float(thr.get("bouts_high_thr", 0.0) or 0.0)
        p_thr = float(thr.get("pct_high_thr", 0.0) or 0.0)
        if float(thr.get("n_active_videos", 0.0) or 0.0) >= 3:
            if b_thr > 0:
                ax.axvline(b_thr, color="#CBD5E1", linestyle="--", linewidth=1.1, zorder=1)
                ax.text(
                    b_thr,
                    ylim_hi * 0.97,
                    " Top 10%",
                    ha="left",
                    va="top",
                    fontsize=8.0,
                    fontweight="regular",
                    color=SLATE_STEEL_ACCENT,
                    zorder=2,
                )
            if p_thr > 0:
                ax.axhline(p_thr, color="#CBD5E1", linestyle="--", linewidth=1.1, zorder=1)
                ax.text(
                    xlim_hi * 0.99,
                    p_thr,
                    "Top 10% ",
                    ha="right",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="regular",
                    color=SLATE_STEEL_ACCENT,
                    zorder=2,
                )

        # Collapse 7 screening tags into 4 restrained journal-grade semantic groups
        def _semantic_group(rec: VideoSummaryRecord) -> str:
            pb = rec.primary_bucket
            if pb.startswith(("E1", "E2")):
                return "Extreme"
            if pb.startswith(("E3", "E4")):
                return "Doubt/Fragile"
            if pb.startswith("E5"):
                return "Zero Beh"
            return "Normal"

        group_specs = (
            ("Normal", "#94A3B8", "o", 36, 0.54, 2),
            ("Zero Beh", "#0F766E", "X", 64, 0.92, 7),
            ("Extreme", "#1E40AF", "o", 64, 0.90, 5),
            ("Doubt/Fragile", "#B91C1C", "D", 62, 0.90, 6),
        )
        for grp_name, col_hex, mk, sz, alp, zord in group_specs:
            in_grp = [i for i, r in enumerate(base_recs) if _semantic_group(r) == grp_name]
            if not in_grp:
                continue
            in_act = [i for i in in_grp if base_recs[i].video in active_set]
            in_dim = [i for i in in_grp if base_recs[i].video not in active_set]
            if in_dim:
                ax.scatter(
                    coords[in_dim, 0],
                    coords[in_dim, 1],
                    c=col_hex,
                    marker=mk,
                    s=max(22, sz - 16),
                    alpha=0.15,
                    edgecolors="none",
                    zorder=1,
                )
            if in_act:
                ax.scatter(
                    coords[in_act, 0],
                    coords[in_act, 1],
                    c=col_hex,
                    marker=mk,
                    s=sz,
                    alpha=alp,
                    edgecolors="#FFFFFF",
                    linewidths=0.45,
                    zorder=zord,
                    label=f"{grp_name} ({len(in_act)})",
                )

        # Highlight map box/lasso selection
        if self._video_lasso_selected:
            sel_loc = [i for i, v in enumerate(names) if v in self._video_lasso_selected]
            if sel_loc:
                ax.scatter(
                    coords[sel_loc, 0],
                    coords[sel_loc, 1],
                    facecolors="none",
                    edgecolors="#1D4ED8",
                    s=140,
                    linewidths=1.8,
                    zorder=8,
                    label=f"Selected ({len(sel_loc)})",
                )

        # Persistent selected-video ring artist for instant O(1) offset updates on row stepping
        if self._selected_video_name is not None and self._selected_video_name in names:
            s_i = names.index(self._selected_video_name)
            sel_xy = np.array([[float(coords[s_i, 0]), float(coords[s_i, 1])]], dtype=np.float64)
            sel_vis = True
        else:
            sel_xy = np.empty((0, 2), dtype=np.float64)
            sel_vis = False
        self._video_scatter_sel_artist = ax.scatter(
            sel_xy[:, 0] if len(sel_xy) else [],
            sel_xy[:, 1] if len(sel_xy) else [],
            facecolors="none",
            edgecolors="#0F172A",
            s=195,
            linewidths=2.4,
            zorder=10,
        )
        self._video_scatter_sel_artist.set_visible(sel_vis)

        ax.set_xlim(xlim_lo, xlim_hi)
        ax.set_ylim(ylim_lo, ylim_hi)

        def_xlim = tuple(float(v) for v in ax.get_xlim())
        def_ylim = tuple(float(v) for v in ax.get_ylim())
        self._scatter_default_limits = (def_xlim, def_ylim)  # type: ignore[assignment]
        if self._scatter_view_limits is not None:
            ax.set_xlim(self._scatter_view_limits[0])
            ax.set_ylim(self._scatter_view_limits[1])
        self._sync_zoom_reset_button()

        zoom_tag = " [Zoom]" if self._scatter_view_limits else ""
        scope_lbl = (
            "All Classes"
            if self._video_report.include_all_multiclass
            else self._video_report.behavior
        )
        title_txt = f"Video Map - {scope_lbl} ({len(active_set)}/{len(base_recs)}){zoom_tag}"
        ax.set_xlabel(
            "Behavior Bouts / Video", fontsize=9.2, fontweight="regular", color=INK_SECONDARY
        )
        ax.set_ylabel("Behavior Time (%)", fontsize=9.2, fontweight="regular", color=INK_SECONDARY)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("#D6D2C9")
        ax.spines["left"].set_color("#D6D2C9")
        ax.tick_params(colors=INK_MUTED, labelsize=8.6)
        ax.grid(True, color="#EFECE6", linewidth=0.6)
        self._scatter_legend_title = title_txt
        self._scatter_legend_title_fontsize = 10.2
        self._scatter_outside_legend_active = True
        show_legend = bool(self._show_map_legend)
        _place_outside_top_legend(
            ax,
            title_txt,
            self._current_scatter_fig_width_in(),
            title_fontsize=10.2,
            visible=show_legend,
        )

        hover_tips = [
            f"{_short_video_name(r.video)} • {_display_video_bucket(r.primary_bucket)}\n"
            f"{r.active_frames(src):,}f ({r.active_pct(src):.1f}%) • {_plural(r.active_bouts(src), 'bout')} • "
            f"Max {r.active_max_bout(src)}f\n"
            f"Low-Conf: {r.pred_low_conf_pos_bouts} • Near-Miss: {r.pred_low_conf_none_spans} "
            f"({frames_to_seconds(r.pred_low_conf_none_frames, self._video_fps(r.video)):.1f}s) • "
            f"{'Labeled' if r.has_labels else 'Unlabeled'}"
            for r in base_recs
        ]
        self.scatter_canvas.set_pick_points(
            coords, np.arange(len(base_recs), dtype=np.int32), hover_tips
        )
        self.scatter_canvas.mark_layout_dirty()
        self.scatter_canvas.draw_idle()

    def _update_video_inspector_card(self) -> None:
        rec = self._get_video_record(self._selected_video_name)
        if rec is None or self._video_report is None:
            self.card_title_lbl.setText("No videos match current filter")
            self.card_meta_lbl.setText("Choose 'All Videos', uncheck 'To Do', or clear search")
            self.card_tags_lbl.setVisible(False)
            self.card_tags_lbl.setText("")
            self.card_tags_lbl.setToolTip("")
            self.diagnosis_summary_lbl.setText("No videos match filter")
            detail_txt = (
                "Zero videos match the active filter. Switch to 'All Videos' above, "
                "uncheck 'To Do', or uncheck 'Unlabeled Only' to inspect the full project."
            )
            self.diagnosis_lbl.setText(detail_txt)
            self.diagnosis_details_btn.setVisible(True)
            self.diagnosis_details_btn.blockSignals(True)
            self.diagnosis_details_btn.setChecked(self._diagnosis_details_expanded)
            self.diagnosis_details_btn.setText(
                "Hide ▴" if self._diagnosis_details_expanded else "Details ▾"
            )
            self.diagnosis_details_btn.blockSignals(False)
            self.diagnosis_lbl.setVisible(self._diagnosis_details_expanded)
            self._inspector_card.set_diagnosis_severity("neutral")
            self.play_clip_btn.setText("▶ Play (Space)")
            self.play_clip_btn.setEnabled(False)
            self.play_clip_btn.updateGeometry()
            self.video_open_btn.setEnabled(False)
            self.video_open_start_btn.setEnabled(False)
            self.video_inspect_preds_btn.setEnabled(False)
            self.video_inspect_labels_btn.setEnabled(False)
            self._sync_video_seen_button()
            self._insp_video_legend_active = False
            self.insp_canvas.set_top_pad_px(0.0)
            self.insp_ax.clear()
            self.insp_ax.set_axis_off()
            self.insp_canvas.mark_layout_dirty()
            self.insp_canvas.draw_idle()
            return

        src = self._video_source
        f_cnt = rec.active_frames(src)
        pct = rec.active_pct(src)
        b_cnt = rec.active_bouts(src)
        max_b = rec.active_max_bout(src)
        focal = rec.focal_event_for(
            self._video_preset, src, active_tags=self._selected_video_tag_filters
        )

        vid_fps = self._video_fps(rec.video)
        self.card_title_lbl.setText(_short_video_name(rec.video))
        self.card_title_lbl.setToolTip(rec.video)
        self.card_meta_lbl.setText(
            f"{f_cnt:,}f ({pct:.1f}% • {frames_to_seconds(f_cnt, vid_fps):.1f}s)  •  {_plural(b_cnt, 'bout')}  •  "
            f"Max {max_b}f ({frames_to_seconds(max_b, vid_fps):.1f}s)  •  {_plural(rec.n_animals, 'animal')}"
        )
        self.card_meta_lbl.setToolTip(rec.video)
        if rec.comment_annotations:
            compact_tags, multi_tags = format_comment_summary(rec.comment_annotations)
            self.card_tags_lbl.setText(compact_tags)
            self.card_tags_lbl.setToolTip(multi_tags)
            self.card_tags_lbl.setVisible(True)
        else:
            multi_tags = ""
            self.card_tags_lbl.setVisible(False)
            self.card_tags_lbl.setText("")
            self.card_tags_lbl.setToolTip("")

        # Build crisp 2-line plain-English summary (Line 1: signals; Line 2: labels & focal jump)
        line1_parts: list[str] = []
        if f_cnt == 0 and b_cnt == 0:
            if rec.pred_low_conf_none_spans > 0:
                line1_parts.append(
                    f"Zero behavior • {_plural(rec.pred_low_conf_none_spans, 'near-miss span')} "
                    f"({frames_to_seconds(rec.pred_low_conf_none_frames, vid_fps):.1f}s) may hide missed bouts"
                )
            elif rec.has_predictions and math.isfinite(rec.pred_mean_none_prob):
                line1_parts.append(
                    f"Zero behavior • {rec.pred_mean_none_prob * 100:.1f}% Not-Behavior conf "
                    f"({rec.valid_frames:,} valid frames)"
                )
            else:
                line1_parts.append("Zero behavior frames and 0 bouts recorded")
        else:
            if rec.has_predictions and math.isfinite(rec.pred_mean_prob):
                line1_parts.append(
                    f"Pred conf {rec.pred_mean_prob * 100:.0f}% ({rec.pred_bouts_per_min:.1f} bouts/min)"
                )
            if rec.pred_low_conf_pos_bouts > 0:
                line1_parts.append(
                    f"Uncertain: {rec.pred_low_conf_pos_bouts} bouts (min {rec.pred_min_bout_prob:.2f})"
                )
            if rec.pred_low_conf_none_spans > 0:
                line1_parts.append(
                    f"Possible misses: {rec.pred_low_conf_none_spans} spans "
                    f"({frames_to_seconds(rec.pred_low_conf_none_frames, vid_fps):.1f}s)"
                )
            if rec.pred_postproc_fragility >= 0.35:
                line1_parts.append(
                    f"Filter shift: {rec.pred_postproc_fragility * 100:.0f}% raw vs smoothed"
                )
            if math.isfinite(rec.pred_chiral_asymmetry) and rec.pred_chiral_asymmetry >= 0.70:
                line1_parts.append(f"Left/right skew {rec.pred_chiral_asymmetry * 100:.0f}%")

        if rec.has_labels:
            cv_part = (
                f" ({_plural(rec.label_dual_class_tracks, 'CV track')})"
                if rec.label_dual_class_tracks > 0
                else ""
            )
            lbl_summary = f"Labels: {rec.label_pos_bouts}+ / {rec.label_neg_bouts}\u2212{cv_part}"
        else:
            lbl_summary = "Unlabeled"
        focal_summary = (
            f"Focal: {self._animal_display_text(rec.video, focal.identity)} "
            f"@ frame {focal.start_frame} ({focal.reason})"
        )
        line1 = " • ".join(line1_parts) if line1_parts else "Whole-video summary ready"
        line2 = f"{lbl_summary}  •  {focal_summary}"

        bkt_sev = _VIDEO_BUCKET_SEVERITY.get(rec.primary_bucket, "info")
        sev_style = ISSUE_SEVERITY_STYLES[bkt_sev]
        self._inspector_card.set_diagnosis_severity(bkt_sev)
        self.diagnosis_summary_lbl.setStyleSheet(
            f"font-size: 12px; font-weight: 600; color: {sev_style.text_hex}; "
            "border: none; background: transparent;"
        )
        self.diagnosis_summary_lbl.setText(_display_video_bucket(rec.primary_bucket))
        diag_text = f"{line1}\n{line2}"
        if multi_tags:
            diag_text = f"{diag_text}\nComments / #Tags:\n{multi_tags}"
        self.diagnosis_lbl.setText(diag_text)
        self.diagnosis_details_btn.setVisible(True)
        self.diagnosis_details_btn.blockSignals(True)
        self.diagnosis_details_btn.setChecked(self._diagnosis_details_expanded)
        self.diagnosis_details_btn.setText(
            "Hide ▴" if self._diagnosis_details_expanded else "Details ▾"
        )
        self.diagnosis_details_btn.blockSignals(False)
        self.diagnosis_lbl.setVisible(self._diagnosis_details_expanded)

        has_cw = self._central_widget is not None
        self.play_clip_btn.setText(f"▶ Open @ f{focal.start_frame} (Space)")
        self.play_clip_btn.setToolTip(
            f"Open and play this video in JABS at focal frame {focal.start_frame} [Space]"
        )
        self.play_clip_btn.setEnabled(has_cw)
        self.play_clip_btn.updateGeometry()
        self.video_open_btn.setEnabled(has_cw)
        self.video_open_start_btn.setEnabled(has_cw)
        self.video_inspect_preds_btn.setEnabled(rec.unlabeled_pred_bouts > 0)
        if rec.pred_bout_count > 0 and rec.unlabeled_pred_bouts == 0:
            self.video_inspect_preds_btn.setToolTip(
                "All predicted bouts in this video are already labeled (inspect on the Labels tab)"
            )
        else:
            self.video_inspect_preds_btn.setToolTip(
                "Filter the Predictions tab to inspect predicted bouts in this video"
            )
        self.video_inspect_labels_btn.setEnabled(rec.has_labels)
        self._sync_video_seen_button()

        self._draw_video_timeline_plot(rec)

    def _draw_video_timeline_plot(self, rec: VideoSummaryRecord) -> None:
        """Render the Videos-mode animal swimlane ethogram with BALE typography defaults."""
        with matplotlib.rc_context(BALE_MPL_RC):
            self._draw_video_timeline_plot_impl(rec)

    def _draw_video_timeline_plot_impl(self, rec: VideoSummaryRecord) -> None:
        """Render the per-animal swimlane ethogram for `rec` onto `insp_ax`."""
        self.insp_fig.patch.set_facecolor(PAPER_BG)
        self._insp_video_legend_active = False
        self.insp_canvas.set_top_pad_px(0.0)
        ax = self.insp_ax
        ax.clear()
        ax.set_facecolor(PAPER_BG)
        ax.set_aspect("auto", adjustable="box")
        ax.set_axis_on()

        idents = sorted(rec.track_spans.keys())
        if not idents:
            idents = list(range(max(1, rec.n_animals)))
        max_f = max(1, rec.max_track_frames or 1800)

        seen_lbls: set[str] = set()

        def _leg(name: str) -> str | None:
            if name in seen_lbls:
                return None
            seen_lbls.add(name)
            return name

        is_mc_all = bool(
            self._video_report is not None and self._video_report.include_all_multiclass
        )
        cmap = self._behavior_color_hex_map() if is_mc_all else {}

        for row_i, ident in enumerate(idents):
            # Subtle warm-stone track baseline
            ax.plot(
                [0, max_f],
                [row_i, row_i],
                color="#ECEAE4",
                linewidth=3.5,
                solid_capstyle="butt",
                zorder=1,
            )
            sp = rec.track_spans.get(ident, {})
            cls_map = rec.pred_by_class.get(ident, {}) if is_mc_all else {}

            # Predicted positive bouts (minimum 12-frame width so 6f bursts stay visible)
            if is_mc_all and cls_map:
                for cls_name, raw_spans in cls_map.items():
                    c_segs = [(s, max(12, e - s + 1)) for s, e in raw_spans]
                    if not c_segs:
                        continue
                    ax.broken_barh(
                        c_segs,
                        (row_i - 0.19, 0.38),
                        facecolors=cmap.get(cls_name, "#1E40AF"),
                        edgecolors="none",
                        alpha=0.88,
                        zorder=3,
                        label=_leg(cls_name),
                    )
            else:
                pred_segs = [(s, max(12, e - s + 1)) for s, e in sp.get("pred_pos", [])]
                if pred_segs:
                    ax.broken_barh(
                        pred_segs,
                        (row_i - 0.19, 0.38),
                        facecolors="#1E40AF",
                        edgecolors="none",
                        alpha=0.88,
                        zorder=3,
                        label=_leg("Predicted"),
                    )

            # E3a low-confidence positive bouts overlay
            e3a_segs = [(s, max(12, e - s + 1)) for s, e in sp.get("low_conf_pos", [])]
            if e3a_segs:
                ax.broken_barh(
                    e3a_segs,
                    (row_i - 0.19, 0.38),
                    facecolors="#B91C1C",
                    edgecolors="none",
                    alpha=0.95,
                    zorder=4,
                    label=_leg("Uncertain Bout"),
                )

            # Standalone near-miss Not-Behavior spans anchored cleanly on track band
            e3b_segs = [(s, max(12, e - s + 1)) for s, e in sp.get("low_conf_none", [])]
            if e3b_segs:
                ax.broken_barh(
                    e3b_segs,
                    (row_i - 0.19, 0.18),
                    facecolors="#D97706",
                    edgecolors="none",
                    alpha=0.92,
                    zorder=4,
                    label=_leg("Possible Miss"),
                )

            # Human label strips right along the upper edge of each animal lane
            lpos_segs = [(s, max(12, e - s + 1)) for s, e in sp.get("label_pos", [])]
            if lpos_segs:
                ax.broken_barh(
                    lpos_segs,
                    (row_i + 0.23, 0.13),
                    facecolors="#15803D",
                    edgecolors="none",
                    alpha=0.95,
                    zorder=5,
                    label=_leg("Pos Label"),
                )
            lneg_segs = [(s, max(12, e - s + 1)) for s, e in sp.get("label_neg", [])]
            if lneg_segs:
                ax.broken_barh(
                    lneg_segs,
                    (row_i + 0.23, 0.13),
                    facecolors="#475569",
                    edgecolors="none",
                    alpha=0.85,
                    zorder=5,
                    label=_leg("Neg Label"),
                )

        id_to_row = {ident: row_i for row_i, ident in enumerate(idents)}
        for ann in rec.comment_annotations:
            seg_w = max(12, ann.end - ann.start + 1)
            if ann.identity is not None and ann.identity in id_to_row:
                r_i = id_to_row[ann.identity]
                ax.broken_barh(
                    [(ann.start, seg_w)],
                    (r_i - 0.36, 0.12),
                    facecolors=ann.color,
                    edgecolors="none",
                    alpha=0.92,
                    zorder=5,
                    label=_leg("Comment / #Tag"),
                )
            else:
                ax.axvspan(
                    ann.start,
                    ann.end + 1,
                    color=ann.color,
                    alpha=0.14,
                    zorder=2,
                    label=_leg("Comment / #Tag"),
                )

        focal = rec.focal_event_for(
            self._video_preset, self._video_source, active_tags=self._selected_video_tag_filters
        )
        if focal.start_frame > 0 or focal.end_frame > 0:
            ax.axvline(
                focal.start_frame,
                color="#0F766E",
                linestyle="--",
                linewidth=1.3,
                zorder=6,
                label=_leg(f"Focal f{focal.start_frame}"),
            )

        if self._video_scrubbed_frame is not None:
            ax.axvline(
                self._video_scrubbed_frame,
                color="#2C2A26",
                linewidth=1.5,
                zorder=7,
                label=_leg(f"Scrub f{self._video_scrubbed_frame}"),
            )

        ax.set_xlim(0, max_f)
        ax.set_ylim(-0.55, max(0.55, len(idents) - 0.45))
        ax.set_yticks(range(len(idents)))
        ax.set_yticklabels(
            [self._animal_display_text(rec.video, i) for i in idents],
            fontsize=9.0,
            fontweight="medium",
            color="#3F3D38",
        )
        self._insp_video_max_frame = max_f
        self._insp_video_fps = self._video_fps(rec.video)
        self._insp_video_n_animals = len(idents)
        self._insp_video_idents = list(idents)
        _apply_video_timeline_xlabel(
            ax,
            max_f,
            self._current_insp_fig_width_in(),
            fps=self._insp_video_fps,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#D6D2C9")
        ax.spines["bottom"].set_linewidth(0.8)
        ax.tick_params(axis="x", colors=INK_MUTED, labelsize=8.5, length=3, width=0.8)
        ax.tick_params(axis="y", length=0, colors="#3F3D38", labelsize=9.0)
        ax.grid(True, axis="x", color="#EFECE6", linewidth=0.6)
        self._insp_video_legend_active = bool(seen_lbls)
        if seen_lbls:
            pad_px, leg_rows = _place_video_timeline_legend(ax, self._current_insp_fig_width_in())
            self.insp_canvas.set_top_pad_px(pad_px)
        else:
            self.insp_canvas.set_top_pad_px(0.0)
            leg_rows = 0
        self.insp_canvas.setMaximumHeight(_video_ethogram_target_height(len(idents), leg_rows))
        self.insp_canvas.mark_layout_dirty()
        self.insp_canvas.draw_idle()

    def _on_video_timeline_frame_clicked(
        self, x_frame: float, *, y_val: float | None = None
    ) -> None:
        rec = self._get_video_record(self._selected_video_name)
        if rec is None:
            return
        max_f = max(1, (rec.max_track_frames or 1800) - 1)
        target_f = max(0, min(round(x_frame), max_f))
        self._video_scrubbed_frame = target_f

        clicked_ident: int | None = None
        if y_val is not None and math.isfinite(y_val) and self._insp_video_idents:
            lane_i = max(0, min(round(y_val), len(self._insp_video_idents) - 1))
            clicked_ident = int(self._insp_video_idents[lane_i])
        self._video_scrubbed_identity = clicked_ident

        if self._central_widget is not None:
            loaded_name = self._loaded_video_name()
            controls = self._cw_controls()
            curr_ident = (
                getattr(controls, "current_identity_index", None) if controls is not None else None
            )
            ident_mismatch = (
                clicked_ident is not None
                and isinstance(curr_ident, int | np.integer)
                and int(curr_ident) != clicked_ident
            )
            if loaded_name is None or loaded_name != Path(rec.video).name:
                self._seek_video_in_main_window(
                    rec,
                    frame_zero=(clicked_ident is None),
                    target_identity=clicked_ident,
                    target_frame=target_f,
                )
            elif ident_mismatch and hasattr(self._central_widget, "seek_to_bout"):
                beh_target = self._selected_single_behavior() or (
                    self._video_report.behavior if self._video_report is not None else ""
                )
                self._ignoring_self_seek_signal = True
                try:
                    self._central_widget.seek_to_bout(
                        rec.video,
                        clicked_ident,
                        target_f,
                        None,
                        beh_target or None,
                        select_span=False,
                    )
                finally:
                    self._ignoring_self_seek_signal = False
            if hasattr(self._central_widget, "seek_to_frame_only"):
                self._central_widget.seek_to_frame_only(target_f)
            if self.auto_mark_viewed_action.isChecked():
                self._mark_video_seen(rec.video)
            self._request_bring_main_window_to_front()
        elif self.auto_mark_viewed_action.isChecked():
            self._mark_video_seen(rec.video)
        self._draw_video_timeline_plot(rec)
        anim_note = (
            f" • {self._animal_display_text(rec.video, clicked_ident)}"
            if clicked_ident is not None
            else ""
        )
        self.status_summary_label.setText(
            f"Scrubbed {_short_video_name(rec.video)}{anim_note} to frame {target_f} "
            f"({frames_to_seconds(target_f, self._video_fps(rec.video)):.1f}s)"
        )

    def _seek_video_in_main_window(
        self,
        rec: VideoSummaryRecord,
        *,
        frame_zero: bool = False,
        play_focal: bool = False,
        bring_to_front: bool = False,
        mark_viewed: bool = True,
        target_identity: int | None = None,
        target_frame: int | None = None,
    ) -> None:
        if self._central_widget is None:
            return
        if mark_viewed and self.auto_mark_viewed_action.isChecked():
            self._mark_video_seen(rec.video)
        self._video_seek_epoch += 1
        focal = rec.focal_event_for(
            self._video_preset, self._video_source, active_tags=self._selected_video_tag_filters
        )
        beh_target = self._selected_single_behavior() or (
            self._video_report.behavior if self._video_report is not None else ""
        )
        ident = (
            int(target_identity)
            if target_identity is not None
            else (0 if frame_zero else int(focal.identity))
        )
        start_f = (
            int(target_frame)
            if target_frame is not None
            else (0 if frame_zero else int(focal.start_frame))
        )
        end_f = (
            None
            if (frame_zero or target_frame is not None or focal.end_frame <= focal.start_frame)
            else int(focal.end_frame)
        )

        self._ignoring_self_seek_signal = True
        try:
            if play_focal and hasattr(self._central_widget, "play_bout_clip"):
                play_end = (
                    int(focal.end_frame)
                    if focal.end_frame > focal.start_frame
                    else min(max(30, (rec.max_track_frames or 1800) - 1), start_f + 90)
                )
                self._central_widget.play_bout_clip(
                    rec.video,
                    ident,
                    start_f,
                    play_end,
                    beh_target or None,
                    context_frames=10,
                )
            elif hasattr(self._central_widget, "seek_to_bout"):
                self._central_widget.seek_to_bout(
                    rec.video,
                    ident,
                    start_f,
                    end_f,
                    beh_target or None,
                    select_span=(end_f is not None),
                )
            elif hasattr(self._central_widget, "load_video"):
                vid_path = Path(self._project.project_paths.project_dir) / rec.video
                self._central_widget.load_video(vid_path)
        finally:
            self._ignoring_self_seek_signal = False
        if bring_to_front:
            self._request_bring_main_window_to_front()

    def _on_video_open_clicked(self, video_name: str | None = None) -> None:
        rec = self._get_video_record(video_name or self._selected_video_name)
        if rec is None:
            return
        self._seek_video_in_main_window(rec, frame_zero=False, bring_to_front=True)
        focal = rec.focal_event_for(
            self._video_preset, self._video_source, active_tags=self._selected_video_tag_filters
        )
        self.status_summary_label.setText(
            f"Opened {_short_video_name(rec.video)} @ frame {focal.start_frame} ({focal.reason})"
        )

    def _on_video_open_start_clicked(self, video_name: str | None = None) -> None:
        rec = self._get_video_record(video_name or self._selected_video_name)
        if rec is None:
            return
        self._video_scrubbed_frame = 0
        self._video_scrubbed_identity = 0
        self._seek_video_in_main_window(rec, frame_zero=True, bring_to_front=True)
        self._draw_video_timeline_plot(rec)
        self.status_summary_label.setText(f"Opened {_short_video_name(rec.video)} at frame 0")

    def _on_video_play_focal_clicked(self, video_name: str | None = None) -> None:
        rec = self._get_video_record(video_name or self._selected_video_name)
        if rec is None:
            return
        self._seek_video_in_main_window(
            rec, frame_zero=False, play_focal=True, bring_to_front=True
        )

    def _apply_video_name_cohort_in_bout_mode(self, video_name: str) -> None:
        if self._report is None:
            return
        records = self._report.feature_matrix.records
        eligible = self._mode_eligible_indices()
        target_base = Path(video_name).name
        chosen = sorted(
            (gi for gi in eligible if Path(records[gi].video).name == target_base),
            key=lambda gi: (int(records[gi].identity), records[gi].start_frame),
        )
        if chosen:
            self._apply_custom_selection(
                chosen,
                _short_video_name(video_name),
                preserve_order=True,
            )
        else:
            self._populate_table(auto_fallback_if_clean=True, redraw_scatter_on_change=False)
            self._draw_scatter()
            vrec = self._get_video_record(video_name)
            if self._mode == "predict" and vrec is not None and vrec.unlabeled_pred_bouts > 0:
                self.status_summary_label.setText(
                    f"0 sampled predictions loaded for {_short_video_name(video_name)} "
                    f"(increase Max Sampled Predictions above {self._max_pred_bouts} in Settings)."
                )
            else:
                self.status_summary_label.setText(
                    f"0 bouts for {_short_video_name(video_name)} in this mode."
                )

    def _on_video_inspect_bouts_clicked(
        self, target_mode: Literal["audit", "predict"], video_name: str | None = None
    ) -> None:
        rec = self._get_video_record(video_name or self._selected_video_name)
        if rec is None:
            return
        vname = rec.video
        if target_mode == "predict":
            self.mode_predict_btn.setChecked(True)
            need_fetch = (
                not self._report_includes_predictions
                or self._report is None
                or self._analysis_needed_on_bout_mode
            )
            if need_fetch:
                self._pending_select_video_after_refresh = vname
                self._on_mode_pill_clicked(1)
                return
            self._on_mode_pill_clicked(1)
            self._apply_video_name_cohort_in_bout_mode(vname)
        else:
            self.mode_audit_btn.setChecked(True)
            need_fetch = (self._report is None) or self._analysis_needed_on_bout_mode
            if need_fetch:
                self._pending_select_video_after_refresh = vname
                self._on_mode_pill_clicked(0)
                return
            self._on_mode_pill_clicked(0)
            self._apply_video_name_cohort_in_bout_mode(vname)

    def _on_video_table_context_menu(self, local_pos: QtCore.QPoint) -> None:
        self._clear_video_table_mouse_press_state()
        if self._video_report is None:
            return
        row = self.video_table.rowAt(local_pos.y())
        vname: str | None = None
        if row >= 0:
            it = self.video_table.item(row, 0)
            if it is not None:
                vname = str(it.data(Qt.ItemDataRole.UserRole) or "")
                if self.video_table.currentRow() != row:
                    self._suppress_auto_seek = True
                    try:
                        self.video_table.selectRow(row)
                    finally:
                        self._suppress_auto_seek = False
        self._show_video_context_menu(
            self.video_table.viewport().mapToGlobal(local_pos), vname, from_scatter=False
        )

    def _show_video_context_menu(
        self,
        global_pos: QtCore.QPoint,
        video_name: str | None,
        *,
        from_scatter: bool = False,
    ) -> None:
        """Build and show context actions for a Videos row or 2D scatter point."""
        menu = QtWidgets.QMenu(self)
        rec = self._get_video_record(video_name)
        if rec is not None:
            v = rec.video
            act_open = menu.addAction(f"Open {_short_video_name(v)} in JABS (Enter)")
            act_open.setEnabled(self._central_widget is not None)
            act_open.triggered.connect(lambda _c=False, vn=v: self._on_video_open_clicked(vn))

            act_play = menu.addAction("Play Focal Clip (Space)")
            act_play.setEnabled(self._central_widget is not None)
            act_play.triggered.connect(
                lambda _c=False, vn=v: self._on_video_play_focal_clicked(vn)
            )

            act_f0 = menu.addAction("Open at Frame 0")
            act_f0.setEnabled(self._central_widget is not None)
            act_f0.triggered.connect(lambda _c=False, vn=v: self._on_video_open_start_clicked(vn))

            menu.addSeparator()
            if rec.unlabeled_pred_bouts > 0:
                act_p = menu.addAction(f"Inspect Predicted Bouts ({rec.unlabeled_pred_bouts})")
                act_p.setEnabled(True)
            elif rec.pred_bout_count > 0:
                act_p = menu.addAction("Inspect Predicted Bouts (0 unlabeled)")
                act_p.setEnabled(False)
            else:
                act_p = menu.addAction("Inspect Predicted Bouts (0)")
                act_p.setEnabled(False)
            act_p.triggered.connect(
                lambda _c=False, vn=v: self._on_video_inspect_bouts_clicked("predict", vn)
            )

            act_l = menu.addAction(
                f"Inspect Human Labels (+{rec.label_pos_bouts} / -{rec.label_neg_bouts})"
            )
            act_l.setEnabled(rec.has_labels)
            act_l.triggered.connect(
                lambda _c=False, vn=v: self._on_video_inspect_bouts_clicked("audit", vn)
            )

            menu.addSeparator()
            seen_lbl = (
                "↺ Unmark Video Seen (V)" if self._is_video_seen(v) else "✓ Mark Video Seen (V)"
            )
            act_seen = menu.addAction(seen_lbl)
            act_seen.triggered.connect(lambda _c=False, vn=v: self._toggle_video_seen(vn))

            act_copy_info = menu.addAction("Copy Video Info")
            act_copy_info.triggered.connect(lambda _c=False, vn=v: self._copy_video_info(vn))

            spans = self._collect_video_panel_spans(rec)
            if spans:
                act_copy_all_spans = menu.addAction(f"Copy All Video Bouts ({len(spans)})")
                act_copy_all_spans.triggered.connect(
                    lambda _c=False, vn=v: self._copy_video_all_bouts_info(vn)
                )

            act_copy_vid = menu.addAction("Copy Video Name")
            act_copy_vid.triggered.connect(lambda _c=False, vn=v: self._copy_video_name(vn))

        sel_videos = sorted(
            vn for vn in self._video_lasso_selected if self._get_video_record(vn) is not None
        )
        if sel_videos:
            if menu.actions():
                menu.addSeparator()
            n_sel = len(sel_videos)
            act_seen_all = menu.addAction(f"✓ Mark All {n_sel} Selected Videos as Seen")
            act_seen_all.triggered.connect(
                lambda _c=False, vns=sel_videos: self._mark_videos_seen(vns)
            )

            act_copy_all = menu.addAction(f"Copy Info for {n_sel} Selected Videos")
            act_copy_all.triggered.connect(
                lambda _c=False, vns=sel_videos: self._copy_videos_info(vns)
            )

        if menu.actions() and (
            self._scatter_view_limits is not None
            or self._video_lasso_selected
            or self._selected_video_tag_filters is not None
        ):
            menu.addSeparator()
        if self._scatter_view_limits is not None:
            act_rz = menu.addAction("⟲ Reset 2D Map Zoom (0)")
            act_rz.triggered.connect(self._reset_scatter_zoom)
        if self._video_lasso_selected:
            act_clr = menu.addAction("✕ Clear Map Selection (Esc)")
            act_clr.triggered.connect(self._on_clear_video_map_selection)
        if self._selected_video_tag_filters is not None:
            act_tags_clr = menu.addAction("✕ Reset Tag Filters (Esc)")
            act_tags_clr.triggered.connect(self._on_video_tag_reset_all)

        if from_scatter and bool(self._video_scatter_names):
            if menu.actions():
                menu.addSeparator()
            act_legend = menu.addAction("Show 2D Map Legend")
            act_legend.setCheckable(True)
            act_legend.setChecked(self._show_map_legend)
            act_legend.toggled.connect(self._on_show_map_legend_toggled)

        if menu.actions():
            menu.exec(global_pos)

    def _on_send_videos_to_search_bar(self) -> None:
        if self._video_report is None or self._central_widget is None:
            return
        # Preserve exact displayed table sort order
        ordered_names: list[str] = []
        for r in range(self.video_table.rowCount()):
            it = self.video_table.item(r, 0)
            if it is not None:
                vname = str(it.data(Qt.ItemDataRole.UserRole) or "")
                if vname:
                    ordered_names.append(vname)
        by_name = {r.video: r for r in self._video_report.records}
        beh_lbl = self._selected_single_behavior() or self._video_report.behavior
        hits: list[SearchHit] = []
        for vname in ordered_names:
            rec = by_name.get(vname)
            if rec is None:
                continue
            focal = rec.focal_event_for(
                self._video_preset,
                self._video_source,
                active_tags=self._selected_video_tag_filters,
            )
            end_f = focal.end_frame if focal.end_frame >= focal.start_frame else focal.start_frame
            hits.append(
                SearchHit(
                    file=rec.video,
                    identity=str(focal.identity),
                    behavior=beh_lbl,
                    start_frame=focal.start_frame,
                    end_frame=end_f,
                )
            )
        if not hits:
            MessageDialog.warning(self, message="No videos in the current filter to send.")
            return
        preset_txt = self.videos_preset_combo.currentText()
        desc = f"Video Screener: {preset_txt} ({len(hits)} videos)"
        self._central_widget.load_custom_search_queue(hits, description=desc)
        self._request_bring_main_window_to_front()
        self.status_summary_label.setText(
            f"Sent {len(hits)} videos to JABS Search Bar (< Prev | Next >)"
        )

    def _on_export_videos_csv_clicked(self) -> None:
        if self._video_report is None:
            return
        default_dir = Path(self._video_report.project_dir) / "jabs" / "training_logs"
        default_dir.mkdir(parents=True, exist_ok=True)
        scope_lbl = (
            "All_Classes"
            if self._video_report.include_all_multiclass
            else self._video_report.behavior
        )
        csv_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Whole-Video Screening Summary (CSV)",
            str(default_dir / f"video_screener_{scope_lbl}.csv"),
            "CSV Files (*.csv)",
        )
        if not csv_path:
            return
        out_csv = Path(csv_path)
        full_df = self._video_report.to_dataframe(source=self._video_source)
        # Export the currently visible rows in their exact displayed table sort order
        visible_names: list[str] = []
        for r in range(self.video_table.rowCount()):
            it = self.video_table.item(r, 0)
            if it is not None:
                vname = str(it.data(Qt.ItemDataRole.UserRole) or "")
                if vname:
                    visible_names.append(vname)
        if visible_names and not full_df.empty:
            indexed = full_df.set_index("video")
            ordered = [v for v in visible_names if v in indexed.index]
            df = indexed.loc[ordered].reset_index()
        else:
            df = full_df.iloc[0:0].copy() if self.video_table.rowCount() == 0 else full_df
        df.to_csv(out_csv, index=False)
        is_filtered = len(df) < len(full_df)
        count_txt = (
            f"{_plural(len(df), 'filtered video')} (of {len(full_df)})"
            if is_filtered
            else _plural(len(df), "video")
        )
        MessageDialog.information(
            self,
            title=f"Video Screener Exported ({scope_lbl})",
            message=f"Saved whole-video screening table ({count_txt}) to:\n- {out_csv}",
        )

    def _open_help_guide(self) -> None:
        """Open the JABS User Guide directly on the BALE (Bout & Label Explorer) page."""
        win = self.parent() or (
            self._central_widget.window() if self._central_widget is not None else None
        )
        if win is not None and hasattr(win, "menu_handlers"):
            win.menu_handlers.open_user_guide("bale.md")
            return
        if self._standalone_help_dialog is None:
            help_dlg = UserGuideDialog("JABS", parent=None, initial_page="bale.md")
            help_dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            help_dlg.destroyed.connect(self._on_standalone_help_destroyed)
            self._standalone_help_dialog = help_dlg
        else:
            self._standalone_help_dialog.show_page("bale.md")
        self._standalone_help_dialog.show()
        self._standalone_help_dialog.raise_()
        self._standalone_help_dialog.activateWindow()

    def _on_standalone_help_destroyed(self, destroyed_obj: object | None = None) -> None:
        """Clear cached help dialog reference only when the destroyed instance matches."""
        if self._standalone_help_dialog is None or destroyed_obj is self._standalone_help_dialog:
            self._standalone_help_dialog = None
