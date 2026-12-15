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
PLUM_TAG_BORDER = "#DFD6E3"
PLUM_HOVER_BG = "#E4DDE8"
OUTLINE_DARK_CHARCOAL = "#2C2A26"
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

OVERLAY_CARD_QSS = (
    "QFrame { background-color: rgba(255, 255, 255, 232); "
    f"border: 1px solid {BORDER_HAIRLINE}; border-radius: 6px; }}"
)

OVERLAY_SEG_QSS = (
    "QPushButton { padding: 3px 9px; border: none; border-radius: 4px; "
    f"background: transparent; color: {INK_SECONDARY}; font-weight: 500; font-size: 11.5px; }}"
    f"QPushButton:checked {{ background-color: {OUTLINE_DARK_CHARCOAL}; color: {PAPER_BG}; "
    "font-weight: 600; }"
    f"QPushButton:hover:!checked {{ background-color: {QUIET_PILL_BG}; color: {INK_PRIMARY}; }}"
    f"QPushButton:disabled {{ color: {BORDER_CONTROL}; }}"
)

OVERLAY_ICON_QSS = (
    "QPushButton { padding: 3px 5px; border: none; border-radius: 4px; "
    f"background: transparent; color: {INK_SECONDARY}; font-weight: 500; font-size: 11px; "
    "min-width: 22px; min-height: 20px; }"
    f"QPushButton:checked {{ background-color: {OUTLINE_DARK_CHARCOAL}; color: {PAPER_BG}; }}"
    f"QPushButton:hover:!checked {{ background-color: {QUIET_PILL_BG}; color: {INK_PRIMARY}; }}"
    f"QPushButton:disabled {{ color: {BORDER_CONTROL}; }}"
)

PLAY_CLIP_QUIET_CSS = (
    f"QPushButton {{ background-color: {QUIET_PILL_BG}; color: {INK_PRIMARY}; font-weight: 500; "
    f"padding: 5px 11px; border-radius: 5px; border: 1px solid {BORDER_CONTROL}; font-size: 12px; }}"
    f"QPushButton:hover {{ background-color: {BORDER_INNER}; border-color: {INK_MUTED}; }}"
    f"QPushButton:disabled {{ background-color: {CARD_TINT_BG}; color: {INK_SUBTLE}; "
    f"border-color: {BORDER_INNER}; }}"
)

UNBIASED_ACTION_BTN_QSS = (
    f"QPushButton {{ background-color: {PAPER_BG}; color: {INK_PRIMARY}; font-weight: 500; "
    f"padding: 5px 6px; border-radius: 5px; border: 1px solid {BORDER_CONTROL}; font-size: 11.5px; }}"
    f"QPushButton:hover {{ background-color: {HOVER_STONE_BG}; border-color: {INK_MUTED}; }}"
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

TODO_TOGGLE_BTN_QSS = (
    f"QPushButton {{ background-color: {PAPER_BG}; color: {INK_SECONDARY}; font-weight: 500; "
    f"padding: 4px 10px; border-radius: 5px; border: 1px solid {BORDER_CONTROL}; font-size: 11.5px; }}"
    f"QPushButton:hover {{ background-color: {HOVER_STONE_BG}; color: {INK_PRIMARY}; "
    f"border-color: {INK_MUTED}; }}"
    f"QPushButton:checked {{ background-color: {SELECTED_SAGE_BG}; color: {SAGE_DARK}; "
    f"font-weight: 600; border: 1px solid {SAGE_BORDER}; }}"
    f"QPushButton:checked:hover {{ background-color: {SAGE_HOVER_BG}; }}"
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

ANY_TAG_BTN_QSS = (
    f"QPushButton {{ padding: 1px 6px; border: 1px solid {BORDER_CONTROL}; border-radius: 3px; "
    f"background: {CARD_TINT_BG}; color: {INK_PRIMARY}; font-size: 10.5px; font-weight: 600; }}"
    f"QPushButton:hover {{ background: {HOVER_STONE_BG}; border-color: {INK_MUTED}; }}"
    f"QPushButton:disabled {{ color: {INK_SUBTLE}; background: {STONE_BG}; "
    f"border-color: {BORDER_HAIRLINE}; }}"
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

CHIP_BTN_QSS = (
    f"QPushButton {{ padding: 2px 9px; border: 1px solid {BORDER_CONTROL}; "
    f"border-radius: 4px; background-color: {QUIET_PILL_BG}; color: {INK_PRIMARY}; "
    "font-weight: 600; font-size: 11.2px; }"
    f"QPushButton:hover {{ background-color: {BORDER_INNER}; border-color: {INK_MUTED}; }}"
)

RESET_CHIP_BTN_QSS = (
    f"QPushButton {{ padding: 2px 9px; border: 1px solid {BORDER_HAIRLINE}; "
    f"border-radius: 4px; background-color: {PAPER_BG}; color: {INK_SECONDARY}; "
    "font-weight: 600; font-size: 11.2px; }"
    f"QPushButton:hover {{ background-color: {QUIET_PILL_BG}; color: {INK_PRIMARY}; }}"
)

CLEAR_TAGS_PILL_BTN_QSS = (
    f"QPushButton {{ background-color: {PLUM_TAG_BG}; color: {PLUM_TAG_TEXT}; "
    f"border: 1px solid {PLUM_TAG_BORDER}; border-radius: 4px; padding: 2px 8px; "
    "font-weight: 600; font-size: 11px; }"
    f"QPushButton:hover {{ background-color: {PLUM_HOVER_BG}; }}"
)

SPINNER_TRACK_COLOR = TABLE_HDR_BORDER
SPINNER_ARC_COLOR = SAGE_ACCENT

SPINNER_OVERLAY_QSS = (
    f"QFrame#baleSpinnerCard {{ background-color: {CARD_TINT_BG}; "
    f"border: 1px solid {BORDER_CONTROL}; border-radius: 8px; }}"
)

MENU_HELP_POPOVER_QSS = (
    f"QFrame#baleMenuHelpPopover {{ background-color: {PAPER_BG}; "
    f"border: 1px solid {POPOVER_BORDER}; border-radius: 6px; }}"
)
MENU_HELP_TITLE_QSS = (
    f"font-size: 12px; font-weight: 600; color: {INK_PRIMARY}; "
    "background: transparent; border: none;"
)
MENU_HELP_BODY_QSS = (
    f"font-size: 12px; font-weight: 400; color: {INK_SECONDARY}; "
    "background: transparent; border: none;"
)

BATCH_CONFIRM_DIALOG_QSS = (
    f"QDialog#baleBatchConfirmDialog {{ background-color: {PAPER_BG}; color: {INK_PRIMARY}; }}"
    f"QDialog#baleBatchConfirmDialog QLabel {{ color: {INK_PRIMARY}; }}"
    f"QDialog#baleBatchConfirmDialog QCheckBox {{ color: {INK_PRIMARY}; font-weight: 600; }}"
)
BATCH_SUMMARY_CARD_QSS = (
    f"padding: 9px 11px; border-radius: 6px; border: 1px solid {BORDER_HAIRLINE}; "
    f"background-color: {CARD_TINT_BG}; font-size: 12px; color: {INK_PRIMARY};"
)
BATCH_TIP_CARD_QSS = (
    f"padding: 8px 10px; border-radius: 6px; border: 1px solid {BORDER_CONTROL}; "
    f"background-color: {STONE_BG}; font-size: 11.5px; color: {INK_SECONDARY};"
)
BATCH_CV_WARN_QSS = (
    f"padding: 8px 10px; border-radius: 6px; border: 1px solid {AMBER_ACCENT}; "
    f"background-color: {AMBER_BG}; font-size: 11.5px; font-weight: 600; color: {AMBER_TEXT};"
)

DETAILS_BTN_QSS = (
    f"QPushButton {{ padding: 2px 7px; border: 1px solid {BORDER_CONTROL}; border-radius: 4px; "
    f"background-color: {PAPER_BG}; color: {INK_SECONDARY}; font-weight: 600; font-size: 11px; }}"
    f"QPushButton:hover {{ background-color: {STONE_BG}; color: {INK_PRIMARY}; }}"
)

CLOSEST_BOUTS_PANEL_QSS = (
    f"QFrame#closestBoutsPanel {{ background-color: {PAPER_BG}; "
    f"border: 1px solid {BORDER_HAIRLINE}; border-radius: 7px; }}"
)

FOOTER_BAR_QSS = (
    f"QFrame {{ background-color: {STONE_BG}; border: none; "
    f"border-top: 1px solid {BORDER_HAIRLINE}; }}"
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

CLOSEST_BOUTS_TABLE_QSS = f"""
QTableWidget {{
    background-color: {PAPER_BG};
    color: {INK_PRIMARY};
    border: none;
    border-top: 1px solid {BORDER_INNER};
    gridline-color: transparent;
    font-size: 11px;
    selection-background-color: {HOVER_STONE_BG};
    selection-color: {INK_PRIMARY};
}}
QTableWidget::item {{
    padding: 2px 3px;
    border-bottom: 1px solid {BORDER_INNER};
}}
QTableWidget::item:hover {{
    background-color: {HOVER_STONE_BG};
}}
"""

# ---------------------------------------------------------------------------
# Monochrome SVG Tool Icons
# ---------------------------------------------------------------------------
_SVG_PATHS: dict[str, str] = {
    "box": (
        '<rect x="2.5" y="2.5" width="11" height="11" rx="1.2" '
        'stroke="{color}" stroke-width="1.4" stroke-dasharray="2.5 2"/>'
    ),
    "lasso": (
        '<path d="M8.5 2.5C5 2.5 2.5 4.8 2.5 7.5c0 2.5 2.2 4 5.2 4 3.4 0 5.8-1.6 '
        '5.8-4.3 0-2.7-2.2-4.7-5-4.7Z" stroke="{color}" stroke-width="1.4"/>'
        '<path d="M6.8 11.4c-.2 1.2.4 2.1 1.4 2.3" stroke="{color}" '
        'stroke-width="1.4" stroke-linecap="round"/>'
        '<circle cx="6.7" cy="11.4" r="1.1" fill="{color}" stroke="none"/>'
    ),
    "zoom": (
        '<circle cx="7" cy="7" r="4.3" stroke="{color}" stroke-width="1.4"/>'
        '<path d="M10.3 10.3l3.2 3.2" stroke="{color}" stroke-width="1.4" '
        'stroke-linecap="round"/>'
    ),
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
    "expand": (
        '<path d="M9.8 2.8h3.4v3.4M6.2 13.2H2.8V9.8M13.2 2.8L9.3 6.7M2.8 13.2l3.9-3.9" '
        'stroke="{color}" stroke-width="1.4" stroke-linecap="round" '
        'stroke-linejoin="round"/>'
    ),
    "collapse": (
        '<path d="M13.2 6.2H9.8V2.8M2.8 9.8h3.4v3.4M9.8 6.2l3.4-3.4M6.2 9.8l-3.4 3.4" '
        'stroke="{color}" stroke-width="1.4" stroke-linecap="round" '
        'stroke-linejoin="round"/>'
    ),
}

_MAX_ICON_CACHE = 128
_SVG_ICON_CACHE: dict[tuple[str, str, str | None, int], QtGui.QIcon] = {}
_DOT_ICON_CACHE: dict[tuple[str, int], QtGui.QIcon] = {}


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


def make_color_dot_icon(color_hex: str, size: int = 8) -> QtGui.QIcon:
    """Return a cached anti-aliased 2x HiDPI circular color-dot QIcon.

    Args:
        color_hex: Fill hex color string for the circular indicator dot.
        size: Logical icon box diameter in device-independent pixels.

    Returns:
        Cached anti-aliased ``QIcon`` containing the filled circular dot.
    """
    norm_hex = str(color_hex or INK_MUTED).strip()
    key = (norm_hex, int(size))
    cached = _DOT_ICON_CACHE.get(key)
    if cached is not None:
        return cached

    dpr = 2.0
    box = max(6, int(size))
    px = round(box * dpr)
    pixmap = QtGui.QPixmap(px, px)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    qcol = QtGui.QColor(norm_hex)
    if not qcol.isValid():
        qcol = QtGui.QColor(INK_MUTED)
    painter.setBrush(QtGui.QBrush(qcol))
    painter.setPen(Qt.PenStyle.NoPen)
    pad = max(1.0, px * 0.14)
    painter.drawEllipse(QtCore.QRectF(pad, pad, px - 2.0 * pad, px - 2.0 * pad))
    painter.end()
    pixmap.setDevicePixelRatio(dpr)

    icon = QtGui.QIcon(pixmap)
    if len(_DOT_ICON_CACHE) >= _MAX_ICON_CACHE:
        _DOT_ICON_CACHE.clear()
    _DOT_ICON_CACHE[key] = icon
    return icon


def make_overlay_icon_button(
    icon_name: str,
    *,
    tooltip: str = "",
    checkable: bool = False,
    checked: bool = False,
    qss: str = OVERLAY_ICON_QSS,
    size: int = 14,
) -> QtWidgets.QPushButton:
    """Create a monochrome icon button for map overlay toolbars.

    Args:
        icon_name: Key identifying an icon in ``_SVG_PATHS``.
        tooltip: Optional hover tooltip text.
        checkable: Whether the button behaves as a toggle control.
        checked: Initial checked state when ``checkable`` is ``True``.
        qss: Qt stylesheet applied to the button.
        size: Logical icon size in device-independent pixels.

    Returns:
        Configured ``QPushButton`` with vector icon and focus policy set.
    """
    btn = QtWidgets.QPushButton()
    btn.setIcon(make_monochrome_svg_icon(icon_name, size=size))
    btn.setIconSize(QtCore.QSize(size, size))
    btn.setCheckable(checkable)
    if checkable:
        btn.setChecked(checked)
    btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    btn.setStyleSheet(qss)
    if tooltip:
        btn.setToolTip(tooltip)
    return btn


def make_chip_button(
    text: str,
    *,
    tooltip: str = "",
    qss: str = CHIP_BTN_QSS,
) -> QtWidgets.QPushButton:
    """Create a compact dismissible chip or reset button.

    Args:
        text: Button caption displayed inside the chip.
        tooltip: Optional hover tooltip text.
        qss: Qt stylesheet applied to the chip button.

    Returns:
        Configured ``QPushButton`` with ``NoFocus`` policy.
    """
    btn = QtWidgets.QPushButton(text)
    btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    btn.setStyleSheet(qss)
    if tooltip:
        btn.setToolTip(tooltip)
    return btn


def clear_icon_cache() -> None:
    """Release cached vector and color-dot icons on dialog teardown."""
    _SVG_ICON_CACHE.clear()
    _DOT_ICON_CACHE.clear()
