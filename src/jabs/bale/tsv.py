"""Tab-separated value (TSV) formatting helpers for BALE clipboard export."""

from __future__ import annotations

import logging
from collections.abc import Sequence

logger = logging.getLogger(__name__)

DEFAULT_BOUTS_TSV_HEADER = "video\tanimal_id\tstart_frame\tend_frame"


def format_bout_tsv_row(
    video: str,
    animal_id: int | str,
    start_frame: int,
    end_frame: int,
    *,
    extra: str | None = None,
) -> str:
    """Format one bout or focal interval as a tab-separated row.

    Args:
        video: Video filename or path displayed in the first column.
        animal_id: Canonical animal identity label or numeric index.
        start_frame: Inclusive start frame index of the interval.
        end_frame: Inclusive end frame index of the interval.
        extra: Optional trailing annotation column appended after ``end_frame``.

    Returns:
        Tab-separated single-line string representing the bout row.
    """
    base = f"{video}\t{animal_id}\t{int(start_frame)}\t{int(end_frame)}"
    return f"{base}\t{extra}" if extra is not None else base


def format_bouts_tsv(
    rows: Sequence[tuple[str, int | str, int, int] | tuple[str, int | str, int, int, str]],
    *,
    header: str | None = DEFAULT_BOUTS_TSV_HEADER,
) -> str:
    """Format a sequence of bout or span tuples as TSV text with an optional header.

    Args:
        rows: Sequence of 4-tuples ``(video, animal_id, start_frame, end_frame)`` or
            5-tuples ``(video, animal_id, start_frame, end_frame, extra)``.
        header: Header line prepended before the formatted rows, or ``None`` to omit.

    Returns:
        Newline-joined TSV string ready for clipboard copy or file export.
    """
    lines: list[str] = [header] if header is not None else []
    for row in rows:
        if len(row) == 5:
            vid, anim, s_f, e_f, extra = row
            lines.append(format_bout_tsv_row(vid, anim, s_f, e_f, extra=extra))
        else:
            vid, anim, s_f, e_f = row
            lines.append(format_bout_tsv_row(vid, anim, s_f, e_f))
    return "\n".join(lines)
