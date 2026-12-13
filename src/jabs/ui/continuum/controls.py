"""Nordic Lightroom darkroom control bars for Bout-Visualizer (BV)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import cast

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from jabs.continuum.models import (
    BvLensKey,
    EmbeddingOrderMethod,
    FilterOption,
    ReviewDensity,
)
from jabs.continuum.representation import LENS_SPECS, ORDER_SPECS, default_order_for_mode

from .controls_helpers import (
    apply_supervised_combo_states,
    populate_class_combos,
    populate_filter_combo,
    refresh_order_combo,
    sync_filter_combo_states,
    sync_filter_highlight,
)
from .playback_bar import (
    DEFAULT_PLAYBACK_SPEED,
    SPEED_OPTIONS,
    ContinuumPlaybackBar,
    make_combo,
    make_field_label,
    make_vsep,
)
from .theme import continuum_stylesheet
from .view_popover import DENSITY_GRID_SHAPES, ViewSettingsPopover

logger = logging.getLogger(__name__)
__all__ = [
    "DEFAULT_PLAYBACK_SPEED",
    "DENSITY_GRID_SHAPES",
    "SPEED_OPTIONS",
    "ZOOM_OPTIONS",
    "ContinuumControlsBar",
    "ContinuumPlaybackBar",
    "continuum_stylesheet",
]

ZOOM_OPTIONS: tuple[float, ...] = (0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)


class ContinuumControlsBar(QtWidgets.QWidget):
    """Segmented 3-mode darkroom bars with progressive funnel and View Settings popover."""

    classes_changed = QtCore.Signal(str, str)
    view_mode_changed = QtCore.Signal(str)
    grid_shape_changed = QtCore.Signal(int, int)
    focus_band_changed = QtCore.Signal(str)
    alignment_changed = QtCore.Signal(str)
    sync_changed = QtCore.Signal(str)
    scope_changed = QtCore.Signal(str)
    filter_changed = QtCore.Signal(str)
    lens_changed = QtCore.Signal(str)
    order_changed = QtCore.Signal(str)
    review_behavior_changed = QtCore.Signal(str)
    review_density_changed = QtCore.Signal(str)
    fixed_tile_size_toggled = QtCore.Signal(bool)
    order_reversed_toggled = QtCore.Signal(bool)
    matched_twins_toggled = QtCore.Signal(bool)
    buffer_window_changed = QtCore.Signal(float, float)
    zoom_changed = QtCore.Signal(float)
    blind_toggled = QtCore.Signal(bool)
    arena_peek_toggled = QtCore.Signal(bool)
    resample_requested = QtCore.Signal()
    refresh_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Build Row 1 (mode + progressive scope funnel), Row 2 (metric + View), and popover.

        Args:
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self._supervised_available = True
        self._last_supervised_lens: BvLensKey = "classifier_weighted"
        self._auto_fell_back_to_unsupervised = False
        self._active_mode_key = "continuum"

        self._popover = ViewSettingsPopover(self)
        self._wire_popover_signals()

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_top_row())
        root.addWidget(self._build_sub_row())
        self._sync_mode_visibility()
        self._refresh_view_summary_button()

    def _wire_popover_signals(self) -> None:
        """Forward ViewSettingsPopover edits to bar signals and update summary label."""
        pop = self._popover
        pop.grid_shape_changed.connect(self._on_popover_grid_shape_changed)
        pop.focus_band_changed.connect(self.focus_band_changed)
        pop.review_density_changed.connect(self.review_density_changed)
        pop.review_density_changed.connect(lambda _v: self._refresh_view_summary_button())
        pop.fixed_tile_size_toggled.connect(self.fixed_tile_size_toggled)
        pop.fixed_tile_size_toggled.connect(lambda _b: self._refresh_view_summary_button())
        pop.alignment_changed.connect(self.alignment_changed)
        pop.alignment_changed.connect(lambda _v: self._refresh_view_summary_button())
        pop.sync_changed.connect(self.sync_changed)
        pop.sync_changed.connect(lambda _v: self._refresh_view_summary_button())
        pop.buffer_window_changed.connect(self.buffer_window_changed)
        pop.buffer_window_changed.connect(lambda _a, _b: self._refresh_view_summary_button())
        pop.closed.connect(lambda: self._view_settings_btn.setChecked(False))

    def _build_top_row(self) -> QtWidgets.QWidget:
        """Build Row 1: segmented mode switch, progressive scope funnel, and quick checks."""
        bar = QtWidgets.QWidget(self)
        bar.setObjectName("continuumTopBar")
        lay = QtWidgets.QHBoxLayout(bar)
        lay.setContentsMargins(12, 6, 12, 6)
        lay.setSpacing(8)

        lay.addWidget(self._build_mode_segment(bar))
        lay.addWidget(make_vsep(bar))

        self._scope_combo = make_combo(bar)
        self._scope_combo.setToolTip(
            "Bout provenance source (Labels, Predictions, Both, or Bookmarks / #Tags)"
        )
        self._scope_combo.addItem("Labels", "labeled_only")
        self._scope_combo.addItem("Predictions", "preds_only")
        self._scope_combo.addItem("Labels + Preds", "labeled_and_preds")
        self._scope_combo.addItem("Bookmarks / #Tags", "bookmarks")
        self._scope_combo.currentIndexChanged.connect(
            lambda: self.scope_changed.emit(str(self._scope_combo.currentData()))
        )
        lay.addWidget(self._scope_combo)

        self._review_behavior_combo = make_combo(bar)
        self._review_behavior_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self._review_behavior_combo.setToolTip("Behavior class shown in Review Mode")
        self._review_behavior_combo.currentIndexChanged.connect(
            lambda: self.review_behavior_changed.emit(
                str(self._review_behavior_combo.currentData() or "")
            )
        )
        lay.addWidget(self._review_behavior_combo)

        self._class_a_combo = make_combo(bar)
        self._vs_lbl = make_field_label("vs", bar)
        self._class_b_combo = make_combo(bar)
        for combo in (self._class_a_combo, self._class_b_combo):
            combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._class_a_combo.currentIndexChanged.connect(self._emit_classes)
        self._class_b_combo.currentIndexChanged.connect(self._emit_classes)
        lay.addWidget(self._class_a_combo)
        lay.addWidget(self._vs_lbl)
        lay.addWidget(self._class_b_combo)
        lay.addWidget(make_vsep(bar))

        lay.addWidget(make_field_label("Filter:", bar))
        self._filter_combo = make_combo(bar)
        self._filter_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self._filter_combo.setMaximumWidth(230)
        self._filter_combo.setMaxVisibleItems(18)
        self._filter_combo.setToolTip("BALE checks & #tags scoped to selected behavior(s)")
        self._filter_combo.addItem("All Bouts", "all")
        self._filter_combo.currentIndexChanged.connect(self._on_filter_index_changed)
        lay.addWidget(self._filter_combo)

        lay.addStretch(1)

        self._arena_peek_btn = QtWidgets.QPushButton("Arena (A)", bar)
        self._arena_peek_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._arena_peek_btn.setCheckable(True)
        self._arena_peek_btn.setToolTip("Hold A to peek full unrotated arena context")
        self._arena_peek_btn.toggled.connect(self.arena_peek_toggled)
        lay.addWidget(self._arena_peek_btn)

        self._blind_btn = QtWidgets.QPushButton("Blind (B)", bar)
        self._blind_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._blind_btn.setCheckable(True)
        self._blind_btn.setToolTip("Hide class badges and color bars for blind inspection")
        self._blind_btn.toggled.connect(self.blind_toggled)
        lay.addWidget(self._blind_btn)

        self._resample_btn = QtWidgets.QPushButton("Resample (R)", bar)
        self._resample_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._resample_btn.setToolTip("Rotate deterministic subset across clips")
        self._resample_btn.clicked.connect(self.resample_requested)
        lay.addWidget(self._resample_btn)
        return bar

    def _build_mode_segment(self, parent: QtWidgets.QWidget) -> QtWidgets.QFrame:
        """Create the recessed 3-way segmented pill switcher for Review/Continuum/Grid."""
        track = QtWidgets.QFrame(parent)
        track.setObjectName("continuumSegmentTrack")
        t_lay = QtWidgets.QHBoxLayout(track)
        t_lay.setContentsMargins(2, 2, 2, 2)
        t_lay.setSpacing(2)

        mode_group = QtWidgets.QButtonGroup(track)
        mode_group.setExclusive(True)
        self._mode_group = mode_group
        self._mode_buttons: dict[str, QtWidgets.QPushButton] = {}
        for mode_key, label in (
            ("review", "Review"),
            ("continuum", "Continuum"),
            ("rows", "Grid"),
        ):
            btn = QtWidgets.QPushButton(label, track)
            btn.setObjectName("continuumSegmentBtn")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            mode_group.addButton(btn)
            self._mode_buttons[mode_key] = btn
            btn.clicked.connect(lambda _c=False, mk=mode_key: self._on_mode_btn_clicked(mk))
            t_lay.addWidget(btn)
        self._mode_buttons["continuum"].setChecked(True)
        return track

    def _build_sub_row(self) -> QtWidgets.QWidget:
        """Build Row 2: shared BALE space & sort controls, Zoom, View popover, and status."""
        bar = QtWidgets.QWidget(self)
        bar.setObjectName("continuumSubBar")
        lay = QtWidgets.QHBoxLayout(bar)
        lay.setContentsMargins(12, 4, 12, 5)
        lay.setSpacing(8)

        lay.addWidget(make_field_label("Space:", bar))
        self._lens_combo = make_combo(bar)
        self._lens_combo.setMaximumWidth(200)
        for spec in LENS_SPECS:
            self._lens_combo.addItem(spec.label, spec.key)
        self._lens_combo.currentIndexChanged.connect(self._on_lens_index_changed)
        lay.addWidget(self._lens_combo)

        lay.addWidget(make_field_label("Sort:", bar))
        self._order_combo = make_combo(bar)
        self._order_combo.setMaximumWidth(185)
        for spec in ORDER_SPECS:
            self._order_combo.addItem(spec.label, spec.key)
        self._order_combo.setCurrentIndex(1)
        self._order_combo.currentIndexChanged.connect(
            lambda: self.order_changed.emit(str(self._order_combo.currentData() or ""))
        )
        lay.addWidget(self._order_combo)

        self._flip_order_btn = QtWidgets.QPushButton("Reverse", bar)
        self._flip_order_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._flip_order_btn.setCheckable(True)
        self._flip_order_btn.setToolTip("Reverse sort order (inspect outliers first)")
        self._flip_order_btn.toggled.connect(self.order_reversed_toggled)
        lay.addWidget(self._flip_order_btn)

        self._matched_twins_chk = QtWidgets.QCheckBox("Matched Twins", bar)
        self._matched_twins_chk.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._matched_twins_chk.setChecked(False)
        self._matched_twins_chk.setVisible(False)
        self._matched_twins_chk.toggled.connect(self.matched_twins_toggled)
        lay.addWidget(self._matched_twins_chk)

        lay.addStretch(1)

        self._refresh_banner_btn = QtWidgets.QPushButton("Labels updated in JABS - Refresh", bar)
        self._refresh_banner_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._refresh_banner_btn.setObjectName("continuumRefreshBanner")
        self._refresh_banner_btn.setVisible(False)
        self._refresh_banner_btn.clicked.connect(self.refresh_requested)
        lay.addWidget(self._refresh_banner_btn)

        self._busy_label = QtWidgets.QLabel("", bar)
        self._busy_label.setObjectName("continuumBusyLabel")
        self._busy_label.setVisible(False)
        lay.addWidget(self._busy_label)

        self._busy_bar = QtWidgets.QProgressBar(bar)
        self._busy_bar.setObjectName("continuumBusyBar")
        self._busy_bar.setTextVisible(False)
        self._busy_bar.setFixedWidth(84)
        self._busy_bar.setVisible(False)
        lay.addWidget(self._busy_bar)

        self._status_label = QtWidgets.QLabel("Cohort: loading...", bar)
        self._status_label.setObjectName("continuumStatusLabel")
        self._status_label.setAlignment(
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight
        )
        lay.addWidget(self._status_label)

        lay.addWidget(make_vsep(bar))

        lay.addWidget(make_field_label("Zoom:", bar))
        self._zoom_combo = make_combo(bar)
        for z in ZOOM_OPTIONS:
            self._zoom_combo.addItem(f"{z:g}x", z)
        self._zoom_combo.setCurrentIndex(ZOOM_OPTIONS.index(1.0))
        self._zoom_combo.currentIndexChanged.connect(
            lambda: self.zoom_changed.emit(float(self._zoom_combo.currentData()))
        )
        lay.addWidget(self._zoom_combo)

        self._view_settings_btn = QtWidgets.QPushButton("View: ...", bar)
        self._view_settings_btn.setObjectName("continuumViewBtn")
        self._view_settings_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._view_settings_btn.setCheckable(True)
        self._view_settings_btn.setToolTip(
            "Configure page density, grid size, pose alignment, temporal sync, and Pre/Post window"
        )
        self._view_settings_btn.clicked.connect(self._toggle_popover)
        lay.addWidget(self._view_settings_btn)
        return bar

    def _toggle_popover(self) -> None:
        """Open or dismiss the View Settings popover anchored below its button."""
        if self._popover.isVisible():
            self._popover.hide()
            return
        self._popover.adjustSize()
        pos = self._view_settings_btn.mapToGlobal(
            QtCore.QPoint(
                self._view_settings_btn.width() - self._popover.sizeHint().width(),
                self._view_settings_btn.height() + 4,
            )
        )
        self._popover.move(pos)
        self._view_settings_btn.setChecked(True)
        self._popover.show()

    def _refresh_view_summary_button(self) -> None:
        """Refresh concise View Settings summary readout on Row 2."""
        self._view_settings_btn.setText(
            self._popover.format_summary_button_text(self._active_mode_key)
        )

    def _on_popover_grid_shape_changed(self, n_rows: int, n_cols: int) -> None:
        """Relay grid change, update Matched Twins visibility, and refresh summary pill."""
        self._matched_twins_chk.setVisible(self._active_mode_key == "rows" and n_rows == 2)
        self._refresh_view_summary_button()
        self.grid_shape_changed.emit(n_rows, n_cols)

    def _on_filter_index_changed(self) -> None:
        """Apply warm amber styling when filtering and emit selected filter key."""
        key = str(self._filter_combo.currentData() or "all")
        sync_filter_highlight(self._filter_combo, key)
        self.filter_changed.emit(key)

    def _on_lens_index_changed(self) -> None:
        """Remember explicit supervised lens selection and notify listeners."""
        key = str(self._lens_combo.currentData() or "intrinsic")
        if key in ("classifier_weighted", "rf_proximity"):
            self._last_supervised_lens = cast(BvLensKey, key)
        self._auto_fell_back_to_unsupervised = False
        self.lens_changed.emit(key)

    def _emit_classes(self) -> None:
        """Emit selected Class A and Class B names."""
        self.classes_changed.emit(*self.selected_classes())

    def _on_mode_btn_clicked(self, mode: str) -> None:
        """Switch segmented pill selection and emit view mode if changed."""
        if self._active_mode_key == mode:
            return
        self._active_mode_key = mode
        self._sync_mode_visibility()
        self.view_mode_changed.emit(mode)

    def _sync_mode_visibility(self) -> None:
        """Synchronize mode-contextual widgets, View popover controls, and Order options."""
        mode = self._active_mode_key
        n_rows = int(self._popover.rows_combo.currentData() or 2)
        is_review = mode == "review"
        is_continuum = mode == "continuum"

        self._review_behavior_combo.setVisible(is_review)
        for w in (self._class_a_combo, self._vs_lbl, self._class_b_combo):
            w.setVisible(is_continuum)
        self._flip_order_btn.setVisible(is_review)
        self._resample_btn.setVisible(not is_review)
        self._matched_twins_chk.setVisible(mode == "rows" and n_rows == 2)
        self._popover.sync_mode_visibility(mode)
        refresh_order_combo(
            self._lens_combo,
            self._order_combo,
            mode=mode,
            supervised_available=self._supervised_available,
        )
        self._refresh_view_summary_button()

    def stop_timers(self) -> None:
        """Stop internal debounce timers during shutdown."""
        self._popover.stop_timers()

    @property
    def status_text(self) -> str:
        """Current status summary label text."""
        return self._status_label.text()

    @property
    def view_footnote(self) -> str:
        """Current View popover cache and clip-span footnote text."""
        return self._popover.footnote_text

    @property
    def is_busy(self) -> bool:
        """Return ``True`` while background Working indicator is visible."""
        return not self._busy_bar.isHidden()

    @property
    def active_mode(self) -> str:
        """Active top-level mode key selected in the segmented control."""
        return self._active_mode_key

    @property
    def selected_lens(self) -> BvLensKey:
        """Active BALE feature lens key."""
        return cast(BvLensKey, str(self._lens_combo.currentData() or "intrinsic"))

    @property
    def selected_order(self) -> EmbeddingOrderMethod:
        """Active shared ordering / embedding key."""
        return cast(EmbeddingOrderMethod, str(self._order_combo.currentData() or "contrast_axis"))

    @property
    def selected_filter(self) -> str:
        """Active BALE triage or hashtag comment filter key."""
        return str(self._filter_combo.currentData() or "all")

    def filter_label(self) -> str:
        """Return the active Filter dropdown display text.

        Returns:
            Current formatted filter label shown on Row 1.
        """
        return self._filter_combo.currentText()

    @property
    def review_behavior(self) -> str:
        """Currently selected behavior for Single-Behavior Review Mode."""
        return str(self._review_behavior_combo.currentData() or "")

    @property
    def review_density(self) -> ReviewDensity:
        """Currently selected tile density preset in Review Mode."""
        return cast(
            ReviewDensity, str(self._popover.review_density_combo.currentData() or "standard")
        )

    @property
    def is_fixed_tile_size(self) -> bool:
        """Return ``True`` when Fixed Size scrolling is toggled on."""
        return self._popover.fixed_size_chk.isChecked()

    @property
    def is_order_reversed(self) -> bool:
        """Return ``True`` when Reverse ordering is toggled on in Review Mode."""
        return self._flip_order_btn.isChecked()

    def selected_classes(self) -> tuple[str, str]:
        """Return active Continuum pole classes as ``(class_a, class_b)``.

        Returns:
            Tuple containing the Class A and Class B names.
        """
        cls_a = str(self._class_a_combo.currentData() or "")
        cls_b = str(self._class_b_combo.currentData() or cls_a)
        return cls_a, cls_b

    def grid_shape(self) -> tuple[int, int]:
        """Return active grid dimensions as ``(n_rows, n_cols)``.

        Returns:
            Row and column counts used for the current display mode.
        """
        if self._active_mode_key == "review":
            _, rows, cols = DENSITY_GRID_SHAPES[self.review_density]
            return rows, cols
        return (
            int(self._popover.rows_combo.currentData() or 2),
            int(self._popover.cols_combo.currentData() or 5),
        )

    def buffer_seconds(self) -> tuple[float, float]:
        """Return current ``(pre_seconds, post_seconds)`` context window bounds.

        Returns:
            Tuple of ``(pre_seconds, post_seconds)`` in seconds.
        """
        return (
            float(self._popover.pre_spin.value()),
            float(self._popover.post_spin.value()),
        )

    def set_supervised_available(self, available: bool) -> None:
        """Enable or disable RF/supervised BALE spaces cleanly (e.g. ``preds_only``).

        Args:
            available: Whether manual-label RF weights and proximity exist.
        """
        eff = bool(available)
        self._supervised_available = eff
        apply_supervised_combo_states(
            self._lens_combo, self._order_combo, supervised_available=eff
        )
        sync_filter_combo_states(self._filter_combo, supervised_available=eff)
        cur_lens = self.selected_lens
        if not eff and cur_lens in ("classifier_weighted", "rf_proximity"):
            self._last_supervised_lens = cur_lens
            self._auto_fell_back_to_unsupervised = True
            self.set_lens("intrinsic")
        elif eff and self._auto_fell_back_to_unsupervised:
            self._auto_fell_back_to_unsupervised = False
            self.set_lens(self._last_supervised_lens)
        cur_order = self.selected_order
        if not eff and cur_order in ("mds", "confusion"):
            self.set_order(
                default_order_for_mode(
                    "review" if self._active_mode_key == "review" else "continuum"
                )
            )

    def set_filter_options(
        self,
        options: Sequence[FilterOption],
        *,
        active_key: str,
    ) -> None:
        """Populate Filter dropdown with behavior-scoped BALE problem & hashtag counts cleanly.

        Args:
            options: Ordered ``FilterOption`` entries with live counts.
            active_key: Target filter key to keep selected if present.
        """
        populate_filter_combo(
            self._filter_combo,
            options,
            active_key=active_key,
            supervised_available=self._supervised_available,
        )

    def set_filter(self, filter_key: str, *, emit_signal: bool = False) -> None:
        """Select ``filter_key`` in the Filter dropdown cleanly.

        Args:
            filter_key: Target filter key (e.g. ``"all"``, ``"likely_mislabel"``).
            emit_signal: When True, emit ``filter_changed`` after selecting.
        """
        idx = self._filter_combo.findData(filter_key)
        if idx >= 0:
            self._filter_combo.blockSignals(not emit_signal)
            self._filter_combo.setCurrentIndex(idx)
            sync_filter_highlight(self._filter_combo, filter_key)
            self._filter_combo.blockSignals(False)

    def set_classes(
        self,
        classes: list[str],
        class_counts: dict[str, int] | None = None,
    ) -> None:
        """Populate Class A, Class B, and Review Behavior dropdowns cleanly.

        Args:
            classes: Ordered list of available behavior class names.
            class_counts: Optional map of behavior class name to total bout count.
        """
        populate_class_combos(
            self._class_a_combo,
            self._class_b_combo,
            self._review_behavior_combo,
            classes,
            class_counts,
        )

    def set_view_mode(self, mode: str, *, emit_signal: bool = False) -> None:
        """Select ``mode`` in the segmented mode switcher, optionally emitting signals.

        Args:
            mode: Target view mode key (``"review"``, ``"continuum"``, ``"rows"``,
                or ``"neighbors"``).
            emit_signal: Whether to emit ``view_mode_changed`` after selecting.
        """
        if mode == "neighbors":
            self._mode_group.setExclusive(False)
            for btn in self._mode_buttons.values():
                btn.blockSignals(True)
                btn.setChecked(False)
                btn.blockSignals(False)
            self._mode_group.setExclusive(True)
            self._active_mode_key = "neighbors"
            self._sync_mode_visibility()
            if emit_signal:
                self.view_mode_changed.emit("neighbors")
            return

        eff = "rows" if mode == "paired" else mode
        btn = self._mode_buttons.get(eff)
        if btn is not None:
            btn.blockSignals(True)
            btn.setChecked(True)
            btn.blockSignals(False)
        self._active_mode_key = eff if eff in self._mode_buttons else "continuum"
        self._sync_mode_visibility()
        if emit_signal:
            self.view_mode_changed.emit(self._active_mode_key)

    def set_grid_shape(self, n_rows: int, n_cols: int, *, emit_signal: bool = True) -> None:
        """Select grid ``(n_rows, n_cols)`` inside the View Settings popover.

        Args:
            n_rows: Number of Y-axis rows.
            n_cols: Number of X-axis columns.
            emit_signal: Whether to emit ``grid_shape_changed`` after selecting.
        """
        idx_r = self._popover.rows_combo.findData(int(n_rows))
        idx_c = self._popover.cols_combo.findData(int(n_cols))
        self._popover.rows_combo.blockSignals(True)
        self._popover.cols_combo.blockSignals(True)
        if idx_r >= 0:
            self._popover.rows_combo.setCurrentIndex(idx_r)
        if idx_c >= 0:
            self._popover.cols_combo.setCurrentIndex(idx_c)
        self._popover.rows_combo.blockSignals(False)
        self._popover.cols_combo.blockSignals(False)
        if emit_signal:
            self._on_popover_grid_shape_changed(
                int(self._popover.rows_combo.currentData() or n_rows),
                int(self._popover.cols_combo.currentData() or n_cols),
            )
        else:
            self._sync_mode_visibility()

    def set_buffer_seconds(
        self, pre_seconds: float, post_seconds: float, *, emit_signal: bool = False
    ) -> None:
        """Set Pre and Post buffer durations safely inside the View Settings popover.

        Args:
            pre_seconds: Pre-bout context window in seconds.
            post_seconds: Post-bout context window in seconds.
            emit_signal: Whether to emit ``buffer_window_changed`` after setting.
        """
        self._popover.pre_spin.blockSignals(True)
        self._popover.post_spin.blockSignals(True)
        self._popover.pre_spin.setValue(float(pre_seconds))
        self._popover.post_spin.setValue(float(post_seconds))
        self._popover.pre_spin.blockSignals(False)
        self._popover.post_spin.blockSignals(False)
        self._refresh_view_summary_button()
        if emit_signal:
            self._popover.emit_buffer_window()

    def set_scope(self, scope: str, *, emit_signal: bool = False) -> None:
        """Select ``scope`` in the Source dropdown, optionally emitting change signals.

        Args:
            scope: Target provenance scope key.
            emit_signal: Whether to emit ``scope_changed`` after selecting.
        """
        idx = self._scope_combo.findData(scope)
        if idx >= 0:
            self._scope_combo.blockSignals(not emit_signal)
            self._scope_combo.setCurrentIndex(idx)
            self._scope_combo.blockSignals(False)

    def set_lens(self, lens_key: BvLensKey, *, emit_signal: bool = False) -> None:
        """Select ``lens_key`` in the Space dropdown, optionally emitting change signals.

        Args:
            lens_key: Target BALE representation lens key.
            emit_signal: Whether to emit ``lens_changed`` after selecting.
        """
        idx = self._lens_combo.findData(lens_key)
        if idx >= 0:
            if emit_signal and lens_key in ("classifier_weighted", "rf_proximity"):
                self._last_supervised_lens = lens_key
            self._lens_combo.blockSignals(not emit_signal)
            self._lens_combo.setCurrentIndex(idx)
            self._lens_combo.blockSignals(False)

    def set_order(self, order_method: EmbeddingOrderMethod, *, emit_signal: bool = False) -> None:
        """Select ``order_method`` in the Sort dropdown, optionally emitting change signals.

        Args:
            order_method: Target shared ordering / embedding key.
            emit_signal: Whether to emit ``order_changed`` after selecting.
        """
        idx = self._order_combo.findData(order_method)
        if idx >= 0:
            self._order_combo.blockSignals(not emit_signal)
            self._order_combo.setCurrentIndex(idx)
            self._order_combo.blockSignals(False)

    def set_review_behavior(self, behavior: str, *, emit_signal: bool = False) -> None:
        """Select ``behavior`` in the Review Behavior dropdown.

        Args:
            behavior: Target behavior class name (or ``ALL_BEHAVIORS_KEY``).
            emit_signal: Whether to emit ``review_behavior_changed`` after selecting.
        """
        idx = self._review_behavior_combo.findData(behavior)
        if idx >= 0:
            self._review_behavior_combo.blockSignals(not emit_signal)
            self._review_behavior_combo.setCurrentIndex(idx)
            self._review_behavior_combo.blockSignals(False)

    def set_review_density(self, density: ReviewDensity, *, emit_signal: bool = False) -> None:
        """Select ``density`` preset in Review Mode inside the View Settings popover.

        Args:
            density: Target preset (``"large"``, ``"standard"``, or ``"compact"``).
            emit_signal: Whether to emit ``review_density_changed`` after selecting.
        """
        idx = self._popover.review_density_combo.findData(density)
        if idx >= 0:
            self._popover.review_density_combo.blockSignals(not emit_signal)
            self._popover.review_density_combo.setCurrentIndex(idx)
            self._popover.review_density_combo.blockSignals(False)
            self._refresh_view_summary_button()

    def set_fixed_tile_size(self, fixed: bool, *, emit_signal: bool = False) -> None:
        """Synchronize Fixed tile size checkbox state inside the View Settings popover.

        Args:
            fixed: Whether to lock tile pixel size and scroll.
            emit_signal: Whether to emit ``fixed_tile_size_toggled`` after setting.
        """
        self._popover.fixed_size_chk.blockSignals(not emit_signal)
        self._popover.fixed_size_chk.setChecked(bool(fixed))
        self._popover.fixed_size_chk.blockSignals(False)
        self._refresh_view_summary_button()

    def set_order_reversed(self, reversed_order: bool, *, emit_signal: bool = False) -> None:
        """Synchronize Reverse ordering toggle state in Review Mode.

        Args:
            reversed_order: Whether sort order is reversed.
            emit_signal: Whether to emit ``order_reversed_toggled`` after setting.
        """
        self._flip_order_btn.blockSignals(not emit_signal)
        self._flip_order_btn.setChecked(bool(reversed_order))
        self._flip_order_btn.blockSignals(False)

    def set_alignment_mode(self, mode: str) -> None:
        """Select pose alignment mode inside the View Settings popover.

        Args:
            mode: Target alignment mode key.
        """
        idx = self._popover.align_combo.findData(mode)
        if idx >= 0:
            self._popover.align_combo.setCurrentIndex(idx)
            self._refresh_view_summary_button()

    def set_sync_mode(self, mode: str) -> None:
        """Select temporal sync anchor inside the View Settings popover.

        Args:
            mode: Target temporal sync anchor key.
        """
        idx = self._popover.sync_combo.findData(mode)
        if idx >= 0:
            self._popover.sync_combo.setCurrentIndex(idx)
            self._refresh_view_summary_button()

    def set_zoom(self, zoom: float) -> None:
        """Select the nearest zoom preset without re-emitting signals.

        Args:
            zoom: Target tile magnification scale factor.
        """
        best_idx = min(range(len(ZOOM_OPTIONS)), key=lambda i: abs(ZOOM_OPTIONS[i] - float(zoom)))
        self._zoom_combo.blockSignals(True)
        self._zoom_combo.setCurrentIndex(best_idx)
        self._zoom_combo.blockSignals(False)

    def set_blind(self, blind: bool) -> None:
        """Synchronize Blind button checked state.

        Args:
            blind: Whether Blind inspection mode is active.
        """
        self._blind_btn.blockSignals(True)
        self._blind_btn.setChecked(bool(blind))
        self._blind_btn.blockSignals(False)

    def set_arena_peek(self, active: bool) -> None:
        """Synchronize Arena button checked state.

        Args:
            active: Whether unrotated arena context peek is active.
        """
        self._arena_peek_btn.blockSignals(True)
        self._arena_peek_btn.setChecked(bool(active))
        self._arena_peek_btn.blockSignals(False)

    def set_status_text(self, text: str) -> None:
        """Set concise status label text on Row 2.

        Args:
            text: Short cohort/span summary string.
        """
        self._status_label.setText(text)

    def set_view_footnote(self, text: str) -> None:
        """Set detailed cache and span footnote text inside the View Settings popover.

        Args:
            text: Cache occupancy and clip-span summary string.
        """
        self._popover.set_footnote(text)

    def set_busy(
        self,
        busy: bool,
        message: str = "",
        *,
        done: int = 0,
        total: int = 0,
    ) -> None:
        """Show or hide the active working indicator and progress bar.

        Args:
            busy: Whether background work is active.
            message: Short plain-English activity message.
            done: Completed clip count when ``total > 0``.
            total: Total clip count for determinate progress, or ``0`` for indeterminate.
        """
        is_busy = bool(busy)
        self._busy_label.setVisible(is_busy)
        self._busy_bar.setVisible(is_busy)
        if not is_busy:
            return
        self._busy_label.setText(message or "Working...")
        if total > 0:
            self._busy_bar.setRange(0, int(total))
            self._busy_bar.setValue(min(max(0, int(done)), int(total)))
        else:
            self._busy_bar.setRange(0, 0)

    def set_refresh_visible(self, visible: bool) -> None:
        """Show or hide the external label-update refresh banner.

        Args:
            visible: ``True`` when disk labels changed outside Bout-Visualizer.
        """
        self._refresh_banner_btn.setVisible(bool(visible))

    def is_refresh_visible(self) -> bool:
        """Return ``True`` when the external label-update refresh banner is shown.

        Returns:
            Visibility state of the external label refresh banner button.
        """
        return not self._refresh_banner_btn.isHidden()
