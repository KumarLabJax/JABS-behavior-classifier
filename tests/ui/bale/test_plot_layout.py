"""Layout arithmetic for BALE's plots (``jabs.ui.bale.plot_layout``)."""

import pytest

from jabs.ui.bale.plot_layout import (
    MAP_LEGEND_COLUMNS,
    TIMELINE_LEGEND_COLUMNS,
    LegendColumns,
    legend_grid,
    video_ethogram_target_height,
    video_timeline_xlabel,
)

ONE_INCH = LegendColumns(
    min_col_in=1.0, base_in=0.0, per_char_in=0.1, margin_in=0.0, min_avail_in=2.0
)


@pytest.mark.parametrize(
    ("labels", "fig_w_in", "expected"),
    [
        (["a"] * 5, 3.0, (3, 2)),
        (["a"] * 2, 10.0, (2, 1)),
        (["x" * 20] * 3, 5.0, (2, 2)),
        (["a"] * 4, 0.5, (2, 2)),
        (["x" * 100], 3.0, (1, 1)),
    ],
    ids=["wraps", "fewer-items-than-room", "wide-labels", "minimum-width", "too-wide"],
)
def test_legend_grid(labels: list[str], fig_w_in: float, expected: tuple[int, int]) -> None:
    """Columns fill the available width; rows hold the rest."""
    assert legend_grid(labels, fig_w_in, ONE_INCH) == expected


def test_legend_column_sets() -> None:
    """The map legend uses wider columns than the timeline legend."""
    labels = ["Grooming (12)"] * 6
    assert legend_grid(labels, 6.0, MAP_LEGEND_COLUMNS) == (4, 2)
    assert legend_grid(labels, 6.0, TIMELINE_LEGEND_COLUMNS) == (5, 2)


@pytest.mark.parametrize(
    ("n_animals", "leg_rows", "expected"),
    [(0, 0, 168), (3, 1, 193), (3, 2, 210), (9, 6, 320), (-2, -1, 168)],
    ids=["no-animals", "three-one-row", "three-two-rows", "clamped-high", "negative"],
)
def test_video_ethogram_target_height(n_animals: int, leg_rows: int, expected: int) -> None:
    """The ethogram grows with animals and legend rows, within 168-320 px."""
    assert video_ethogram_target_height(n_animals, leg_rows) == expected


def test_video_timeline_xlabel() -> None:
    """Narrow figures get a shorter label and smaller font."""
    assert video_timeline_xlabel(1800, 3.0, fps=30.0) == (
        "Frame (0\u20131800, 60s \u2022 scrub)",
        8.5,
    )
    assert video_timeline_xlabel(1800, 6.0, fps=30.0) == (
        "Frame (0\u20131800 = 60s \u2022 click to scrub)",
        8.8,
    )
