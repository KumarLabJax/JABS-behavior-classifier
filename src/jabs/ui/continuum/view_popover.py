"""Compact View & Alignment popover panel for Bout-Visualizer (BV)."""

from __future__ import annotations

import logging
from types import MappingProxyType

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from jabs.continuum.models import ReviewDensity

from .playback_bar import make_combo, make_field_label
from .theme import DARK_DIVIDER

logger = logging.getLogger(__name__)

DENSITY_GRID_SHAPES: MappingProxyType[ReviewDensity, tuple[str, int, int]] = MappingProxyType(
    {
        "large": ("Large (12/pg)", 3, 4),
        "standard": ("Standard (20/pg)", 4, 5),
        "compact": ("Compact (30/pg)", 5, 6),
    }
)
_DENSITY_SHORT: MappingProxyType[str, str] = MappingProxyType(
    {"large": "12/pg", "standard": "20/pg", "compact": "30/pg"}
)
_BUFFER_DEBOUNCE_MS = 300


def _make_hsep(parent: QtWidgets.QWidget) -> QtWidgets.QFrame:
    """Create a 1 px horizontal divider inside the View Settings popover."""
    sep = QtWidgets.QFrame(parent)
    sep.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
    sep.setFixedHeight(1)
    sep.setStyleSheet(f"background-color: {DARK_DIVIDER};")
    return sep


class ViewSettingsPopover(QtWidgets.QFrame):
    """Nordic darkroom popover hosting grid layout, pose alignment, sync, and context window."""

    grid_shape_changed = QtCore.Signal(int, int)
    focus_band_changed = QtCore.Signal(str)
    review_density_changed = QtCore.Signal(str)
    fixed_tile_size_toggled = QtCore.Signal(bool)
    alignment_changed = QtCore.Signal(str)
    sync_changed = QtCore.Signal(str)
    buffer_window_changed = QtCore.Signal(float, float)
    closed = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Build the View Settings popup anchored beneath the View summary button.

        Args:
            parent: Parent widget (typically :class:`ContinuumControlsBar`).
        """
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("continuumViewPopover")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setMinimumWidth(296)

        self._buffer_debounce = QtCore.QTimer(self)
        self._buffer_debounce.setSingleShot(True)
        self._buffer_debounce.setInterval(_BUFFER_DEBOUNCE_MS)
        self._buffer_debounce.timeout.connect(self.emit_buffer_window)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)
        self._build_layout_section(lay)
        lay.addWidget(_make_hsep(self))
        self._build_alignment_section(lay)
        lay.addWidget(_make_hsep(self))

        self._footnote_lbl = QtWidgets.QLabel("Cache 0/300 MB", self)
        self._footnote_lbl.setObjectName("continuumPopoverFootnote")
        self._footnote_lbl.setWordWrap(True)
        lay.addWidget(self._footnote_lbl)

    def _build_layout_section(self, lay: QtWidgets.QVBoxLayout) -> None:
        """Build density/fixed-size controls (Review) and XxY/focus controls (Continuum/Grid)."""
        hdr = QtWidgets.QLabel("GRID & SIZE", self)
        hdr.setObjectName("continuumPopoverHeader")
        lay.addWidget(hdr)

        self._review_row = QtWidgets.QWidget(self)
        rev_lay = QtWidgets.QHBoxLayout(self._review_row)
        rev_lay.setContentsMargins(0, 0, 0, 0)
        rev_lay.setSpacing(8)
        rev_lay.addWidget(make_field_label("Page:", self._review_row))
        self.review_density_combo = make_combo(self._review_row)
        for key, (label, _r, _c) in DENSITY_GRID_SHAPES.items():
            self.review_density_combo.addItem(label, key)
        self.review_density_combo.setCurrentIndex(1)
        self.review_density_combo.currentIndexChanged.connect(
            lambda: self.review_density_changed.emit(
                str(self.review_density_combo.currentData() or "standard")
            )
        )
        rev_lay.addWidget(self.review_density_combo, 1)
        self.fixed_size_chk = QtWidgets.QCheckBox("Fixed tile size", self._review_row)
        self.fixed_size_chk.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.fixed_size_chk.setToolTip("Lock tile dimensions and scroll instead of shrinking")
        self.fixed_size_chk.toggled.connect(self.fixed_tile_size_toggled)
        rev_lay.addWidget(self.fixed_size_chk)
        lay.addWidget(self._review_row)

        self._grid_row = QtWidgets.QWidget(self)
        grid_lay = QtWidgets.QHBoxLayout(self._grid_row)
        grid_lay.setContentsMargins(0, 0, 0, 0)
        grid_lay.setSpacing(6)
        grid_lay.addWidget(make_field_label("Cols (X):", self._grid_row))
        self.cols_combo = make_combo(self._grid_row)
        for n_c in range(2, 17):
            self.cols_combo.addItem(str(n_c), n_c)
        self.cols_combo.setCurrentIndex(3)
        self.cols_combo.currentIndexChanged.connect(self.emit_grid_shape)
        grid_lay.addWidget(self.cols_combo)

        grid_lay.addWidget(make_field_label("Rows (Y):", self._grid_row))
        self.rows_combo = make_combo(self._grid_row)
        for n_r in range(1, 7):
            self.rows_combo.addItem(str(n_r), n_r)
        self.rows_combo.setCurrentIndex(1)
        self.rows_combo.currentIndexChanged.connect(self.emit_grid_shape)
        grid_lay.addWidget(self.rows_combo)
        grid_lay.addStretch(1)
        lay.addWidget(self._grid_row)

        self._focus_row = QtWidgets.QWidget(self)
        foc_lay = QtWidgets.QHBoxLayout(self._focus_row)
        foc_lay.setContentsMargins(0, 0, 0, 0)
        foc_lay.setSpacing(8)
        foc_lay.addWidget(make_field_label("Sample:", self._focus_row))
        self.focus_combo = make_combo(self._focus_row)
        self.focus_combo.addItem("Border Zone", "border_zone")
        self.focus_combo.addItem("Full Spectrum", "full_spectrum")
        self.focus_combo.addItem("All Classes Tour", "all_classes_tour")
        self.focus_combo.currentIndexChanged.connect(
            lambda: self.focus_band_changed.emit(str(self.focus_combo.currentData()))
        )
        foc_lay.addWidget(self.focus_combo, 1)
        lay.addWidget(self._focus_row)

    def _build_alignment_section(self, lay: QtWidgets.QVBoxLayout) -> None:
        """Build egocentric mouse orientation, temporal sync, and Pre/Post spinboxes."""
        hdr = QtWidgets.QLabel("ALIGNMENT & WINDOW", self)
        hdr.setObjectName("continuumPopoverHeader")
        lay.addWidget(hdr)

        form = QtWidgets.QGridLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(6)

        form.addWidget(make_field_label("Pose:", self), 0, 0)
        self.align_combo = make_combo(self)
        self.align_combo.addItem("Anchor 12 o'clock (S)", "onset_12h")
        self.align_combo.addItem("Spine-Locked (S)", "spine_locked")
        self.align_combo.currentIndexChanged.connect(
            lambda: self.alignment_changed.emit(str(self.align_combo.currentData()))
        )
        form.addWidget(self.align_combo, 0, 1, 1, 3)

        form.addWidget(make_field_label("Sync:", self), 1, 0)
        self.sync_combo = make_combo(self)
        self.sync_combo.addItem("Bout Start (T)", "onset")
        self.sync_combo.addItem("Peak Impulse (T)", "peak_motion")
        self.sync_combo.currentIndexChanged.connect(
            lambda: self.sync_changed.emit(str(self.sync_combo.currentData()))
        )
        form.addWidget(self.sync_combo, 1, 1, 1, 3)

        form.addWidget(make_field_label("Pre:", self), 2, 0)
        self.pre_spin = self._make_buffer_spinbox()
        form.addWidget(self.pre_spin, 2, 1)

        form.addWidget(make_field_label("Post:", self), 2, 2)
        self.post_spin = self._make_buffer_spinbox()
        form.addWidget(self.post_spin, 2, 3)
        lay.addLayout(form)

    def _make_buffer_spinbox(self) -> QtWidgets.QDoubleSpinBox:
        """Create a bounded Pre/Post buffer spinbox with live debounce and focus exit."""
        spin = QtWidgets.QDoubleSpinBox(self)
        spin.setRange(0.0, 3.0)
        spin.setSingleStep(0.1)
        spin.setDecimals(1)
        spin.setSuffix("s")
        spin.setValue(0.2)
        spin.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        spin.valueChanged.connect(lambda _v: self._buffer_debounce.start())
        spin.editingFinished.connect(lambda s=spin: self._on_buffer_editing_finished(s))
        return spin

    def _on_buffer_editing_finished(self, spin: QtWidgets.QDoubleSpinBox) -> None:
        """Flush any pending debounced Pre/Post change and return focus cleanly."""
        if self._buffer_debounce.isActive():
            self._buffer_debounce.stop()
            self.emit_buffer_window()
        spin.clearFocus()

    def emit_grid_shape(self) -> None:
        """Emit current ``(n_rows, n_cols)`` tuple."""
        self.grid_shape_changed.emit(
            int(self.rows_combo.currentData() or 2),
            int(self.cols_combo.currentData() or 5),
        )

    def emit_buffer_window(self) -> None:
        """Emit debounced Pre and Post context window lengths in seconds."""
        self.buffer_window_changed.emit(
            float(self.pre_spin.value()),
            float(self.post_spin.value()),
        )

    def sync_mode_visibility(self, mode: str) -> None:
        """Show Review-only or Grid-only sizing rows matching ``mode``.

        Args:
            mode: Active display mode (``"review"``, ``"continuum"``, ``"rows"``, etc.).
        """
        is_review = mode == "review"
        is_continuum = mode == "continuum"
        self._review_row.setVisible(is_review)
        self._grid_row.setVisible(not is_review)
        self._focus_row.setVisible(is_continuum)
        self.focus_combo.setEnabled(is_continuum)

    def format_summary_button_text(self, mode: str) -> str:
        """Format the concise View summary pill text displayed on the secondary toolbar.

        Args:
            mode: Active BV display mode.

        Returns:
            Compact summary string such as ``"View: 20/pg · 12h · Peak · ±0.5s"``.
        """
        if mode == "review":
            den_key = str(self.review_density_combo.currentData() or "standard")
            layout_part = _DENSITY_SHORT.get(den_key, "20/pg")
            if self.fixed_size_chk.isChecked():
                layout_part = f"{layout_part} Fixed"
        else:
            n_r = int(self.rows_combo.currentData() or 2)
            n_c = int(self.cols_combo.currentData() or 5)
            layout_part = f"{n_r}x{n_c}"

        align_part = "Spine" if str(self.align_combo.currentData()) == "spine_locked" else "12h"
        sync_part = "Peak" if str(self.sync_combo.currentData()) == "peak_motion" else "Start"
        pre = float(self.pre_spin.value())
        post = float(self.post_spin.value())
        win_part = f"\u00b1{pre:.1f}s" if abs(pre - post) < 1e-6 else f"-{pre:.1f}/+{post:.1f}s"
        return (
            f"View: {layout_part} \u00b7 {align_part} \u00b7 {sync_part} \u00b7 {win_part} \u25be"
        )

    def set_footnote(self, text: str) -> None:
        """Set bottom cache and span footnote readout inside the popover.

        Args:
            text: Compact cache and clip-span summary string.
        """
        self._footnote_lbl.setText(text)

    @property
    def footnote_text(self) -> str:
        """Current cache and clip-span footnote text inside the popover."""
        return self._footnote_lbl.text()

    def stop_timers(self) -> None:
        """Stop internal debounce timer during shutdown."""
        self._buffer_debounce.stop()

    def hideEvent(self, event: QtGui.QHideEvent) -> None:
        """Notify the owner button to uncheck when the popup closes.

        Args:
            event: Qt hide event.
        """
        super().hideEvent(event)
        self.closed.emit()
