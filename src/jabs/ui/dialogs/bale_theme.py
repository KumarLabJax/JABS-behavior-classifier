"""Shared palette, Qt stylesheets, and icon helpers for the BALE dialog."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from PySide6 import QtCore, QtGui, QtSvg, QtWidgets
from PySide6.QtCore import Qt

from jabs.bale.plot_style import BALE_MPL_RC as BALE_MPL_RC

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
STONE_BG = "#F4F4F1"
HEADER_BG = "#F7F7F5"
SUBBAR_BG = "#EFEFEA"
PAPER_BG = "#FFFFFF"
CARD_TINT_BG = "#FAFAF8"
QUIET_PILL_BG = "#F1F1ED"
SELECTED_SAGE_BG = "#E7EFE9"
HOVER_STONE_BG = "#F5F4F0"

INK_PRIMARY = "#1C1C19"
INK_SECONDARY = "#5B5A55"
INK_MUTED = "#787770"
INK_SUBTLE = "#9A9790"

BORDER_HAIRLINE = "#E3E3DE"
BORDER_CONTROL = "#D4D3CC"
BORDER_INNER = "#EAE9E4"

SAGE_ACCENT = "#2E6B4E"
SAGE_DARK = "#24573F"
SAGE_BORDER = "#B7D3C2"
SAGE_HOVER_BG = "#D8E7DD"
TERRACOTTA_ACCENT = "#A84A3E"
TERRACOTTA_DARK = "#8C3B30"
TERRACOTTA_BADGE_BG = "#F6EBE9"
AMBER_ACCENT = "#B45309"
AMBER_TEXT = "#92400E"
AMBER_BG = "#FFFBEB"
AMBER_BADGE_BG = "#F6F0DF"
SLATE_BLUE_ACCENT = "#3E5C76"
SLATE_STEEL_ACCENT = "#4D6B88"
SLATE_BG = "#EEF3F7"
PLUM_TAG_TEXT = "#6B4E71"
PLUM_TAG_BG = "#EFEBF1"
POPOVER_BORDER = "#C8C6BE"
TABLE_ROW_BORDER = "#E6E6E0"
TABLE_HDR_BORDER = "#DCDCD6"
RED_ACCENT = "#B91C1C"
RED_BORDER = "#FCA5A5"
RED_HOVER_BG = "#FEF2F2"

IssueSeverity = Literal["error", "warn", "info", "ok", "tag", "neutral"]


@dataclass(frozen=True)
class IssueSeverityStyle:
    """Theme colors attached to one semantic diagnostic severity."""

    accent_hex: str
    bg_hex: str
    text_hex: str


ISSUE_SEVERITY_STYLES: dict[IssueSeverity, IssueSeverityStyle] = {
    "error": IssueSeverityStyle(
        accent_hex=TERRACOTTA_ACCENT, bg_hex=TERRACOTTA_BADGE_BG, text_hex=TERRACOTTA_DARK
    ),
    "warn": IssueSeverityStyle(accent_hex=AMBER_ACCENT, bg_hex=AMBER_BG, text_hex=AMBER_TEXT),
    "info": IssueSeverityStyle(
        accent_hex=SLATE_BLUE_ACCENT, bg_hex=SLATE_BG, text_hex=SLATE_BLUE_ACCENT
    ),
    "ok": IssueSeverityStyle(accent_hex=SAGE_ACCENT, bg_hex=SELECTED_SAGE_BG, text_hex=SAGE_DARK),
    "tag": IssueSeverityStyle(
        accent_hex=PLUM_TAG_TEXT, bg_hex=PLUM_TAG_BG, text_hex=PLUM_TAG_TEXT
    ),
    "neutral": IssueSeverityStyle(
        accent_hex=INK_MUTED, bg_hex=CARD_TINT_BG, text_hex=INK_SECONDARY
    ),
}


def diagnosis_banner_qss(severity: IssueSeverity) -> str:
    """Build QFrame stylesheet for a semantic diagnostic severity banner.

    Args:
        severity: Semantic severity key selecting border accent and background colors.

    Returns:
        Qt stylesheet string scoped to ``QFrame``.
    """
    style = ISSUE_SEVERITY_STYLES[severity]
    return (
        f"QFrame {{ background-color: {style.bg_hex}; border-left: 3px solid {style.accent_hex}; "
        "border-radius: 2px; }"
    )


def cv_badge_qss(severity: IssueSeverity) -> str:
    """Build pill stylesheet for the header CV group readiness indicator.

    Args:
        severity: Semantic severity key (for example ``"ok"``, ``"warn"``, or ``"error"``).

    Returns:
        Qt stylesheet string formatting padding, pill background, and text color.
    """
    style = ISSUE_SEVERITY_STYLES[severity]
    bg_hex = AMBER_BADGE_BG if severity == "warn" else style.bg_hex
    return (
        f"padding: 3px 9px; border-radius: 5px; background-color: {bg_hex}; "
        f"color: {style.text_hex}; font-weight: 600;"
    )


# ---------------------------------------------------------------------------
# Stylesheets
# ---------------------------------------------------------------------------
DIALOG_WINDOW_QSS = f"QDialog#baleDialog {{ background-color: {STONE_BG}; color: {INK_PRIMARY}; }}"

DIALOG_QSS = f"""
QWidget#baleRoot {{
    background-color: {STONE_BG};
    color: {INK_PRIMARY};
}}
/* Keep dropdown and button text dark in macOS dark mode while scoping under #baleRoot
   so styles never leak into child dialogs. */
QWidget#baleRoot QComboBox,
QWidget#baleRoot QPushButton,
QWidget#baleRoot QToolButton {{
    color: {INK_PRIMARY};
}}
QWidget#baleRoot QComboBox:disabled,
QWidget#baleRoot QPushButton:disabled,
QWidget#baleRoot QToolButton:disabled {{
    color: {INK_SUBTLE};
}}
QWidget#baleRoot QComboBox QAbstractItemView {{
    color: {INK_PRIMARY};
    background-color: {PAPER_BG};
}}
QWidget#baleRoot QSplitter::handle {{
    background-color: {BORDER_HAIRLINE};
}}
QWidget#baleRoot QSplitter::handle:horizontal {{
    width: 1px;
}}
QWidget#baleRoot QSplitter::handle:vertical {{
    height: 1px;
}}
QWidget#baleRoot QSplitter::handle:hover {{
    background-color: {BORDER_CONTROL};
}}
QWidget#baleRoot QPushButton#modePill {{
    background-color: transparent;
    color: {INK_SECONDARY};
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    padding: 6px 4px;
    margin: 0px 6px;
    font-weight: 500;
    font-size: 13px;
}}
QWidget#baleRoot QPushButton#modePill:hover {{
    color: {INK_PRIMARY};
}}
QWidget#baleRoot QPushButton#modePill:checked {{
    background-color: transparent;
    color: {INK_PRIMARY};
    border-bottom: 2px solid {INK_PRIMARY};
    font-weight: 600;
}}
QWidget#baleRoot QPushButton#subPill {{
    background-color: transparent;
    color: {INK_MUTED};
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    padding: 2px 4px;
    margin: 0px 4px;
    font-weight: 500;
    font-size: 11.5px;
}}
QWidget#baleRoot QPushButton#subPill:hover {{
    color: {INK_PRIMARY};
}}
QWidget#baleRoot QPushButton#subPill:checked {{
    background-color: transparent;
    color: {INK_PRIMARY};
    border-bottom: 2px solid {INK_PRIMARY};
    font-weight: 600;
}}
QWidget#baleRoot QLineEdit {{
    background-color: {PAPER_BG};
    color: {INK_PRIMARY};
    border: 1px solid {BORDER_CONTROL};
    border-radius: 5px;
    padding: 4px 8px;
    font-size: 12px;
}}
QWidget#baleRoot QLineEdit:focus {{
    border-color: {INK_PRIMARY};
}}
QWidget#baleRoot QComboBox {{
    background-color: {PAPER_BG};
    color: {INK_PRIMARY};
    border: 1px solid {BORDER_CONTROL};
    border-radius: 5px;
    padding: 3px 8px;
    font-size: 12px;
}}
"""

TOP_BAR_QSS = (
    f"QFrame#baleTopBar {{ background-color: {HEADER_BG}; border: none; "
    f"border-bottom: 1px solid {BORDER_HAIRLINE}; border-radius: 0px; }}"
)

SUB_BAR_QSS = (
    f"QFrame#baleSubBar {{ background-color: {SUBBAR_BG}; border: none; "
    f"border-bottom: 1px solid {BORDER_HAIRLINE}; border-radius: 0px; }}"
)

UTIL_BTN_QSS = (
    f"QPushButton {{ padding: 4px 9px; border: 1px solid {BORDER_CONTROL}; border-radius: 5px; "
    f"background-color: {PAPER_BG}; color: {INK_PRIMARY}; font-weight: 500; font-size: 12.5px; "
    "min-width: 28px; }"
    f"QPushButton:hover {{ background-color: {HOVER_STONE_BG}; border-color: {INK_MUTED}; }}"
    f"QPushButton:disabled {{ color: {BORDER_CONTROL}; border-color: {BORDER_HAIRLINE}; }}"
)

SETTINGS_BTN_QSS = (
    f"QToolButton {{ padding: 4px 10px; border: 1px solid {BORDER_CONTROL}; "
    f"border-radius: 5px; background-color: {PAPER_BG}; color: {INK_PRIMARY}; "
    "font-weight: 500; font-size: 12px; }"
    f"QToolButton:hover {{ background-color: {HOVER_STONE_BG}; border-color: {INK_MUTED}; }}"
    "QToolButton::menu-indicator { image: none; }"
)

PLAY_CLIP_QUIET_CSS = (
    f"QPushButton {{ background-color: {QUIET_PILL_BG}; color: {INK_PRIMARY}; font-weight: 500; "
    f"padding: 5px 11px; border-radius: 5px; border: 1px solid {BORDER_CONTROL}; font-size: 12px; }}"
    f"QPushButton:hover {{ background-color: {BORDER_INNER}; border-color: {INK_MUTED}; }}"
    f"QPushButton:disabled {{ background-color: {CARD_TINT_BG}; color: {INK_SUBTLE}; "
    f"border-color: {BORDER_INNER}; }}"
)

SECONDARY_ACTION_BTN_QSS = (
    f"QPushButton {{ background-color: {PAPER_BG}; color: {INK_SECONDARY}; font-weight: 500; "
    f"padding: 4px 9px; border-radius: 5px; border: 1px solid {BORDER_HAIRLINE}; font-size: 11.5px; }}"
    f"QPushButton:hover {{ background-color: {HOVER_STONE_BG}; color: {INK_PRIMARY}; "
    f"border-color: {BORDER_CONTROL}; }}"
    f"QPushButton:disabled {{ color: {INK_SUBTLE}; border-color: {BORDER_INNER}; }}"
)

SEEN_ACTIVE_BTN_QSS = (
    f"QPushButton {{ background-color: {SELECTED_SAGE_BG}; color: {SAGE_DARK}; font-weight: 600; "
    f"padding: 4px 9px; border-radius: 5px; border: 1px solid {SAGE_BORDER}; font-size: 11.5px; }}"
    f"QPushButton:hover {{ background-color: {SAGE_HOVER_BG}; }}"
)

RECALC_DIRTY_BTN_QSS = (
    f"QPushButton {{ background-color: {SELECTED_SAGE_BG}; color: {SAGE_DARK}; font-weight: 700; "
    f"padding: 4px 10px; border-radius: 5px; border: 1px solid {SAGE_BORDER}; }}"
    f"QPushButton:hover {{ background-color: {SAGE_HOVER_BG}; }}"
)

RECALC_BUSY_BTN_QSS = (
    f"QPushButton, QPushButton:disabled {{ background-color: {QUIET_PILL_BG}; "
    f"color: {INK_MUTED}; font-weight: 500; padding: 4px 10px; border-radius: 5px; "
    f"border: 1px solid {BORDER_HAIRLINE}; }}"
)

FILTER_POPUP_QSS = (
    f"QFrame#baleFilterPopup {{ background-color: {PAPER_BG}; "
    f"border: 1px solid {POPOVER_BORDER}; border-radius: 6px; }}"
)

FILTER_ALL_BTN_QSS = (
    f"QPushButton {{ padding: 1px 6px; border: 1px solid {BORDER_CONTROL}; border-radius: 3px; "
    f"background: {CARD_TINT_BG}; color: {INK_PRIMARY}; font-size: 10.5px; font-weight: 600; }}"
    f"QPushButton:hover {{ background: {BORDER_INNER}; }}"
    f"QPushButton:disabled {{ color: {INK_SUBTLE}; border-color: {BORDER_HAIRLINE}; }}"
)

FILTER_ONLY_BTN_QSS = (
    f"QPushButton {{ padding: 1px 6px; border: 1px solid {BORDER_HAIRLINE}; border-radius: 3px; "
    f"background: {PAPER_BG}; color: {INK_SECONDARY}; font-size: 10.0px; font-weight: 600; }}"
    f"QPushButton:hover {{ background: {SELECTED_SAGE_BG}; color: {SAGE_DARK}; "
    f"border-color: {SAGE_BORDER}; }}"
)

FILTER_RESET_BTN_QSS = (
    f"QPushButton {{ padding: 2px 8px; border: 1px solid {BORDER_CONTROL}; border-radius: 4px; "
    f"background: {QUIET_PILL_BG}; color: {INK_PRIMARY}; font-size: 11.0px; font-weight: 600; }}"
    f"QPushButton:hover {{ background: {SELECTED_SAGE_BG}; color: {SAGE_DARK}; "
    f"border-color: {SAGE_BORDER}; }}"
    f"QPushButton:disabled {{ color: {INK_SUBTLE}; background: {CARD_TINT_BG}; "
    f"border-color: {BORDER_HAIRLINE}; }}"
)

FILTER_ACTIVE_TOOL_QSS = (
    f"QToolButton {{ background-color: {SELECTED_SAGE_BG}; color: {SAGE_DARK}; "
    f"border: 1px solid {SAGE_BORDER}; border-radius: 4px; font-weight: 600; "
    "font-size: 12px; padding: 3px 9px; }"
    f"QToolButton:hover {{ background-color: {SAGE_HOVER_BG}; }}"
    "QToolButton::menu-indicator { image: none; }"
)

FILTER_INACTIVE_TOOL_QSS = (
    f"QToolButton {{ background-color: {PAPER_BG}; color: {INK_PRIMARY}; "
    f"border: 1px solid {BORDER_CONTROL}; border-radius: 4px; font-weight: 500; "
    "font-size: 12px; padding: 3px 9px; }"
    f"QToolButton:hover {{ background-color: {HOVER_STONE_BG}; border-color: {INK_MUTED}; }}"
    "QToolButton::menu-indicator { image: none; }"
)

CLEAR_SEL_PILL_BTN_QSS = (
    f"QPushButton {{ background-color: {SELECTED_SAGE_BG}; color: {SAGE_DARK}; "
    f"border: 1px solid {SAGE_BORDER}; border-radius: 4px; padding: 2px 8px; "
    "font-weight: 600; font-size: 11px; }"
    f"QPushButton:hover {{ background-color: {SAGE_HOVER_BG}; }}"
)

TRIAGE_CARD_PANEL_QSS = (
    f"QFrame#triageCardPanel {{ background-color: {PAPER_BG}; "
    f"border: 1px solid {BORDER_HAIRLINE}; border-radius: 7px; }}"
)

POSITIVE_ACTION_BTN_QSS = (
    f"QPushButton {{ background-color: {SAGE_ACCENT}; color: {PAPER_BG}; font-weight: 600; "
    "padding: 4px 9px; border-radius: 5px; border: none; font-size: 11.5px; }"
    f"QPushButton:hover {{ background-color: {SAGE_DARK}; }}"
    f"QPushButton:disabled {{ background-color: {BORDER_HAIRLINE}; color: {INK_SUBTLE}; }}"
)

NEGATIVE_ACTION_BTN_QSS = (
    f"QPushButton {{ background-color: {SLATE_BLUE_ACCENT}; color: {PAPER_BG}; font-weight: 600; "
    "padding: 4px 9px; border-radius: 5px; border: none; font-size: 11.5px; }"
    f"QPushButton:hover {{ background-color: {SLATE_STEEL_ACCENT}; }}"
    f"QPushButton:disabled {{ background-color: {BORDER_HAIRLINE}; color: {INK_SUBTLE}; }}"
)

DANGER_OUTLINE_BTN_QSS = (
    f"QPushButton {{ background-color: {PAPER_BG}; color: {RED_ACCENT}; font-weight: 600; "
    f"padding: 4px 8px; border-radius: 5px; border: 1px solid {RED_BORDER}; font-size: 11.5px; }}"
    f"QPushButton:hover {{ background-color: {RED_HOVER_BG}; }}"
)

TABLE_QSS = f"""
QTableWidget {{
    background-color: {STONE_BG};
    alternate-background-color: {STONE_BG};
    color: {INK_PRIMARY};
    border: none;
    border-top: 1px solid {BORDER_HAIRLINE};
    gridline-color: transparent;
    font-size: 12px;
    selection-background-color: {SELECTED_SAGE_BG};
    selection-color: {INK_PRIMARY};
}}
QTableWidget::item {{
    padding: 3px 8px;
    border-bottom: 1px solid {TABLE_ROW_BORDER};
}}
QTableWidget::item:selected {{
    background-color: {SELECTED_SAGE_BG};
    color: {INK_PRIMARY};
}}
QHeaderView::section {{
    background-color: {STONE_BG};
    color: {INK_MUTED};
    font-weight: 500;
    font-size: 11px;
    border: none;
    border-bottom: 1px solid {TABLE_HDR_BORDER};
    padding: 5px 8px;
    text-align: left;
}}
QHeaderView::section:hover {{
    color: {INK_PRIMARY};
    background-color: {SUBBAR_BG};
}}
"""

# ---------------------------------------------------------------------------
# Monochrome SVG Tool Icons
# ---------------------------------------------------------------------------
_SVG_PATHS: dict[str, str] = {
    "zoom_out": (
        '<path d="M3.5 8h9" stroke="{color}" stroke-width="1.5" stroke-linecap="round"/>'
    ),
    "zoom_in": (
        '<path d="M8 3.5v9M3.5 8h9" stroke="{color}" stroke-width="1.5" stroke-linecap="round"/>'
    ),
    "reset": (
        '<path d="M3.3 7.8A4.7 4.7 0 1 1 5 11.4" stroke="{color}" stroke-width="1.4" '
        'stroke-linecap="round"/>'
        '<path d="M3 4.5v3.4h3.4" stroke="{color}" stroke-width="1.4" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
    ),
}

_MAX_ICON_CACHE = 128
_SVG_ICON_CACHE: dict[tuple[str, str, str | None, int], QtGui.QIcon] = {}


def _render_svg_pixmap(svg_markup: str, size: int, dpr: float = 2.0) -> QtGui.QPixmap:
    """Render an SVG string into a device-pixel-ratio-aware QPixmap."""
    px_size = max(8, round(size * dpr))
    pixmap = QtGui.QPixmap(px_size, px_size)
    pixmap.fill(Qt.GlobalColor.transparent)
    renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(svg_markup.encode("utf-8")))
    if not renderer.isValid():
        logger.warning("Invalid SVG markup encountered when rendering BALE icon")
        return pixmap
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter, QtCore.QRectF(0.0, 0.0, float(px_size), float(px_size)))
    painter.end()
    pixmap.setDevicePixelRatio(dpr)
    return pixmap


def make_monochrome_svg_icon(
    name: str,
    *,
    color: str = INK_SECONDARY,
    checked_color: str | None = PAPER_BG,
    size: int = 14,
) -> QtGui.QIcon:
    """Return a cached HiDPI monochrome icon for BALE tool buttons.

    Args:
        name: Key identifying an icon in ``_SVG_PATHS``.
        color: Stroke/fill hex color rendered when the button is unchecked.
        checked_color: Stroke/fill hex color rendered when checked, or ``None``.
        size: Logical icon box size in device-independent pixels.

    Returns:
        Constructed (or cached) ``QIcon``, or an empty ``QIcon`` if ``name`` is unknown.
    """
    key = (name, color, checked_color, int(size))
    cached = _SVG_ICON_CACHE.get(key)
    if cached is not None:
        return cached

    template = _SVG_PATHS.get(name)
    if template is None:
        logger.warning("Unknown BALE SVG icon name: %s", name)
        return QtGui.QIcon()

    icon = QtGui.QIcon()
    off_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="none">'
        + template.format(color=color)
        + "</svg>"
    )
    off_pm = _render_svg_pixmap(off_svg, size=size)
    icon.addPixmap(off_pm, QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.Off)
    icon.addPixmap(off_pm, QtGui.QIcon.Mode.Active, QtGui.QIcon.State.Off)

    if checked_color is not None:
        on_svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="none">'
            + template.format(color=checked_color)
            + "</svg>"
        )
        on_pm = _render_svg_pixmap(on_svg, size=size)
        icon.addPixmap(on_pm, QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.On)
        icon.addPixmap(on_pm, QtGui.QIcon.Mode.Active, QtGui.QIcon.State.On)

    if len(_SVG_ICON_CACHE) >= _MAX_ICON_CACHE:
        _SVG_ICON_CACHE.clear()
    _SVG_ICON_CACHE[key] = icon
    return icon


def make_sub_pill(
    text: str,
    *,
    object_name: str = "subPill",
    tooltip: str = "",
    checked: bool = False,
) -> QtWidgets.QPushButton:
    """Create a calm underlined toggle pill button with unified focus policy.

    Args:
        text: Button caption displayed to the user.
        object_name: Qt object name used for QSS selector matching.
        tooltip: Optional hover tooltip text.
        checked: Initial checked toggle state.

    Returns:
        Configured checkable ``QPushButton``.
    """
    btn = QtWidgets.QPushButton(text)
    btn.setObjectName(object_name)
    btn.setCheckable(True)
    btn.setChecked(checked)
    btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    if tooltip:
        btn.setToolTip(tooltip)
    return btn


def clear_icon_cache() -> None:
    """Release cached vector icons on dialog teardown."""
    _SVG_ICON_CACHE.clear()
