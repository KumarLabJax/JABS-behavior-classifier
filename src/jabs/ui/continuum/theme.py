"""Adobe Lightroom neutral-gray dark-room styling and calibrated JABS colors for BV."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from PySide6 import QtGui

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode
from jabs.ui.colors import BEHAVIOR_COLOR, NOT_BEHAVIOR_COLOR, make_behavior_color_map

if TYPE_CHECKING:
    from jabs.project import Project

logger = logging.getLogger(__name__)

DARK_CANVAS_BG = "#1F1F1F"
DARK_BAR_BG = "#282828"
DARK_SUBBAR_BG = "#232323"
DARK_WELL_BG = "#2A2A2A"
DARK_TRACK_BG = "#1D1D1D"
DARK_CTRL_BG = DARK_WELL_BG
DARK_CTRL_HOVER = "#343434"
DARK_HOVER_BG = DARK_CTRL_HOVER
DARK_CTRL_BORDER = "#3E3E3E"
DARK_POPUP_BG = "#2A2A2A"
DARK_POPUP_BORDER = "#3E3E3E"
DARK_DIVIDER = "#323232"
TEXT_LIGHT = "#DCDCDC"
TEXT_SECONDARY = "#A8ACB4"
TEXT_MUTED = "#787C84"
TEAL_PRIMARY = "#1C625B"
TEAL_HOVER = "#23736B"
TEAL_BORDER = "#2E7D75"
CHECKED_BG = "#233447"
CHECKED_TEXT = "#CFE0F5"
CHECKED_BORDER = "#4E6F96"
FILTER_ACTIVE_BG = "#332B1E"
FILTER_ACTIVE_FG = "#DFC07C"


def quiet_class_color(
    color: QtGui.QColor,
    *,
    surface: QtGui.QColor | None = None,
    scale: float = 1.0,
) -> QtGui.QColor:
    """Attenuate bright JABS behavior colors for dark-room viewing while keeping hue.

    Args:
        color: Original JABS class color matching the main window.
        surface: Neutral background surface to blend toward (defaults to ``#2B2B2B``).
        scale: Multiplier tuning attenuation strength before clamping.

    Returns:
        Calibrated ``QColor`` with preserved hue and reduced peripheral glare.
    """
    bg = QtGui.QColor(DARK_WELL_BG) if surface is None else surface
    luma = 0.2126 * color.redF() + 0.7152 * color.greenF() + 0.0722 * color.blueF()
    if luma > 0.45:
        alpha = 0.46
    elif luma > 0.20:
        alpha = 0.60
    else:
        alpha = 0.84
    blend = min(max(alpha * scale, 0.20), 0.92)
    return QtGui.QColor(
        round(bg.red() * (1.0 - blend) + color.red() * blend),
        round(bg.green() * (1.0 - blend) + color.green() * blend),
        round(bg.blue() * (1.0 - blend) + color.blue() * blend),
    )


def build_behavior_colors(project: Project) -> dict[str, QtGui.QColor]:
    """Build behavior-to-QColor map matching the main JABS window and BALE identically.

    Args:
        project: Active JABS ``Project`` whose classifier mode and behavior list are read.

    Returns:
        Dictionary mapping each behavior name (plus ``None`` or ``Not-<beh>``) to its
        exact JABS ``QColor``.
    """
    colors: dict[str, QtGui.QColor] = {MULTICLASS_NONE_BEHAVIOR: QtGui.QColor(NOT_BEHAVIOR_COLOR)}
    names = [
        name
        for name in project.settings_manager.behavior_names
        if name != MULTICLASS_NONE_BEHAVIOR
    ]
    if project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS and names:
        colors.update(make_behavior_color_map(names))
        return colors
    for name in names:
        colors[name] = QtGui.QColor(BEHAVIOR_COLOR)
        colors[f"Not-{name}"] = QtGui.QColor(NOT_BEHAVIOR_COLOR)
    return colors


def _surface_qss() -> str:
    """Return container, toolbar, segmented track, popover, and typography QSS rules."""
    return f"""
    QDialog#continuumRoot,
    QWidget#continuumRoot,
    QScrollArea#continuumScrollArea,
    QScrollArea#continuumScrollArea > QWidget > QWidget {{
        background-color: {DARK_CANVAS_BG};
        color: {TEXT_LIGHT};
    }}
    QWidget#continuumTopBar,
    QWidget#continuumBottomBar {{
        background-color: {DARK_BAR_BG};
        border-bottom: 1px solid {DARK_DIVIDER};
    }}
    QWidget#continuumSubBar {{
        background-color: {DARK_SUBBAR_BG};
        border-bottom: 1px solid {DARK_DIVIDER};
    }}
    QWidget#continuumBottomBar {{
        border-bottom: none;
        border-top: 1px solid {DARK_DIVIDER};
    }}
    QFrame#continuumSegmentTrack {{
        background-color: {DARK_TRACK_BG};
        border: 1px solid {DARK_DIVIDER};
        border-radius: 6px;
    }}
    QFrame#continuumViewPopover {{
        background-color: {DARK_POPUP_BG};
        border: 1px solid {DARK_POPUP_BORDER};
        border-radius: 7px;
    }}
    QFrame#continuumToolbarSep {{
        background-color: {DARK_DIVIDER};
    }}
    QLabel {{
        color: {TEXT_LIGHT};
    }}
    QLabel#continuumFieldLabel {{
        color: {TEXT_MUTED};
        font-size: 11.5px;
    }}
    QLabel#continuumPopoverHeader {{
        color: {TEXT_MUTED};
        font-size: 10.5px;
        font-weight: 600;
    }}
    QLabel#continuumPopoverFootnote {{
        color: {TEXT_MUTED};
        font-size: 11px;
    }}
    QLabel#continuumSelectedLabel,
    QLabel#continuumOffsetLabel,
    QLabel#continuumPageLabel {{
        color: {TEXT_SECONDARY};
        font-size: 11.5px;
    }}
    QLabel#continuumAxisBanner {{
        color: {TEXT_SECONDARY};
        font-weight: 500;
        font-size: 12px;
        padding: 2px 4px;
    }}
    QLabel#continuumStatusLabel {{
        color: {TEXT_MUTED};
        font-size: 11.5px;
    }}
    QLabel#continuumBusyLabel {{
        color: #D4B26A;
        font-weight: 600;
        font-size: 11px;
    }}
    QProgressBar#continuumBusyBar {{
        background-color: {DARK_TRACK_BG};
        border: 1px solid {DARK_POPUP_BORDER};
        border-radius: 4px;
        height: 7px;
        max-height: 7px;
    }}
    QProgressBar#continuumBusyBar::chunk {{
        background-color: #2E8B82;
        border-radius: 3px;
    }}
    """


def _controls_qss() -> str:
    """Return Nordic checkboxes, segmented pills, flat combos, spinboxes, and buttons QSS."""
    return f"""
    QCheckBox {{
        color: #B8BCC4;
        spacing: 6px;
        font-size: 12px;
    }}
    QCheckBox::indicator {{
        width: 13px;
        height: 13px;
        border-radius: 3px;
        background-color: {DARK_TRACK_BG};
        border: 1px solid #4A4A4A;
    }}
    QCheckBox::indicator:hover {{
        border-color: #6E6E6E;
    }}
    QCheckBox::indicator:checked {{
        background-color: {TEAL_PRIMARY};
        border: 1px solid {TEAL_BORDER};
    }}
    QPushButton, QToolButton {{
        background-color: transparent;
        color: {TEXT_LIGHT};
        border: none;
        border-radius: 4px;
        padding: 3px 8px;
        font-size: 12px;
    }}
    QPushButton:hover, QToolButton:hover {{
        background-color: {DARK_HOVER_BG};
        color: #ECEEEF;
    }}
    QPushButton:checked, QToolButton:checked {{
        background-color: {CHECKED_BG};
        color: {CHECKED_TEXT};
        font-weight: 600;
    }}
    QPushButton:disabled, QToolButton:disabled {{
        color: #585C64;
    }}
    QPushButton#continuumFlatMenuBtn {{
        background-color: transparent;
        color: {TEXT_LIGHT};
        border: none;
        border-radius: 4px;
        padding: 3px 20px 3px 8px;
        font-size: 12px;
    }}
    QPushButton#continuumFlatMenuBtn:hover {{
        background-color: {DARK_HOVER_BG};
        color: #ECEEEF;
    }}
    QPushButton#continuumFlatMenuBtn:disabled {{
        color: #585C64;
    }}
    QPushButton#continuumSegmentBtn {{
        background-color: transparent;
        color: #9DA1A9;
        border: none;
        border-radius: 4px;
        padding: 3px 10px;
        font-weight: 500;
    }}
    QPushButton#continuumSegmentBtn:hover {{
        background-color: #2A2A2A;
        color: {TEXT_LIGHT};
    }}
    QPushButton#continuumSegmentBtn:checked {{
        background-color: #383838;
        color: #ECEEEF;
        font-weight: 600;
    }}
    QComboBox {{
        background-color: transparent;
        color: {TEXT_LIGHT};
        border: none;
        border-radius: 4px;
        padding: 3px 18px 3px 6px;
        font-size: 12px;
        min-height: 22px;
    }}
    QComboBox:hover {{
        background-color: {DARK_HOVER_BG};
    }}
    QComboBox:disabled {{
        color: #585C64;
    }}
    QComboBox[filterActive="true"] {{
        background-color: {FILTER_ACTIVE_BG};
        color: {FILTER_ACTIVE_FG};
        font-weight: 600;
    }}
    QComboBox[filterActive="true"]:hover {{
        background-color: #3D3324;
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: center right;
        border: none;
        width: 0px;
        background: transparent;
    }}
    QComboBox::down-arrow {{
        image: none;
        width: 0px;
        height: 0px;
    }}
    QDoubleSpinBox {{
        background-color: {DARK_TRACK_BG};
        color: {TEXT_LIGHT};
        border: 1px solid {DARK_DIVIDER};
        border-radius: 4px;
        padding: 2px 6px;
        font-size: 12px;
    }}
    QDoubleSpinBox:hover {{
        border-color: #525252;
    }}
    QDoubleSpinBox:disabled {{
        background-color: #262626;
        color: #585C64;
    }}
    """


def _popups_scroll_qss() -> str:
    """Return View pill, primary action button, menus, sliders, and scrollbars QSS."""
    return f"""
    QPushButton#continuumViewBtn {{
        background-color: transparent;
        color: {TEXT_SECONDARY};
        border: 1px solid transparent;
        border-radius: 4px;
        padding: 3px 11px;
        font-weight: 500;
    }}
    QPushButton#continuumViewBtn:hover,
    QPushButton#continuumViewBtn:checked {{
        background-color: {DARK_HOVER_BG};
        border-color: {DARK_POPUP_BORDER};
        color: {TEXT_LIGHT};
        font-weight: 500;
    }}
    QPushButton#continuumPrimaryBtn {{
        background-color: {TEAL_PRIMARY};
        color: #E2ECEB;
        border: 1px solid {TEAL_BORDER};
        font-weight: 600;
    }}
    QPushButton#continuumPrimaryBtn:hover {{
        background-color: {TEAL_HOVER};
    }}
    QPushButton#continuumRefreshBanner {{
        background-color: #382A16;
        color: #D4B26A;
        border: 1px solid #8A6228;
        font-weight: 600;
    }}
    QComboBox QAbstractItemView {{
        background-color: {DARK_POPUP_BG};
        color: {TEXT_LIGHT};
        border: 1px solid {DARK_POPUP_BORDER};
        selection-background-color: {TEAL_PRIMARY};
        selection-color: #E8EEED;
        outline: 0;
        padding: 4px;
    }}
    QComboBox QAbstractItemView::item {{
        min-height: 22px;
        padding: 2px 8px;
    }}
    QComboBox QAbstractItemView::item:disabled {{
        color: #585C64;
    }}
    QMenu {{
        background-color: {DARK_POPUP_BG};
        color: {TEXT_LIGHT};
        border: 1px solid {DARK_POPUP_BORDER};
        border-radius: 6px;
        padding: 4px;
    }}
    QMenu::item {{
        padding: 5px 14px 5px 10px;
        border-radius: 4px;
    }}
    QMenu::item:selected {{
        background-color: {DARK_HOVER_BG};
        color: #EAEAEA;
    }}
    QMenu::item:disabled {{
        color: #585C64;
    }}
    QSlider::groove:horizontal {{
        height: 3px;
        background: {DARK_TRACK_BG};
        border-radius: 1px;
    }}
    QSlider::sub-page:horizontal {{
        background: #555A64;
        border-radius: 1px;
    }}
    QSlider::handle:horizontal {{
        background: #B4B8C0;
        border: 1px solid {DARK_TRACK_BG};
        width: 10px;
        height: 10px;
        margin: -4px 0;
        border-radius: 5px;
    }}
    QSlider::handle:horizontal:hover {{
        background: #D6DAE2;
        border-color: #7691B3;
    }}
    QScrollBar:vertical, QScrollBar:horizontal {{
        background: {DARK_CANVAS_BG};
        border: none;
        width: 10px;
        height: 10px;
    }}
    QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
        background: #484848;
        border-radius: 4px;
        min-height: 24px;
        min-width: 24px;
    }}
    QScrollBar::add-line, QScrollBar::sub-line {{
        width: 0px;
        height: 0px;
    }}
    """


def continuum_stylesheet() -> str:
    """Return neutral Adobe Lightroom dark-room QSS styling for Bout-Visualizer (BV).

    Returns:
        Qt stylesheet string scoped under ``#continuumRoot``.
    """
    return _surface_qss() + _controls_qss() + _popups_scroll_qss()
