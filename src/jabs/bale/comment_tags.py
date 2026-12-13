"""Timeline comment & `#hashtag` metadata helpers for `jabs.bale`.

Reads optional `annotations` lists from `jabs/annotations/*.json` without
altering on-disk annotation files, normalizing `#tags`, descriptions, frame
spans, colors, and animal identities for unified BALE filtering, tallying, and
inspector display.
"""

from __future__ import annotations

import logging
import numbers
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jabs.io.annotations import read_document
from jabs.project.timeline_annotations import MAX_TAG_LEN

from .bout_extractor import resolve_project_video_name

if TYPE_CHECKING:
    from jabs.project import Project

logger = logging.getLogger(__name__)

UNTAGGED_FILTER_KEY = "__untagged__"
DEFAULT_TAG_COLOR = "#6D28D9"

_SYSTEM_ANNOTATION_TAGS: frozenset[str] = frozenset(
    {
        "remap-metric-disagreement",
        "remap-split",
        "remap-ambiguous-split",
        "behavior-remap-failed",
        "not-behavior-remap-failed",
    }
)

_HASHTAG_TOKEN_RE = re.compile(
    rf"(?:^|(?<=\s)|(?<=[(\[{{,;]))#(?=[0-9_-]*[A-Za-z])([A-Za-z0-9_-]{{1,{MAX_TAG_LEN}}})\b"
)
_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


@dataclass(frozen=True)
class VideoCommentAnnotation:
    """Normalized JABS timeline annotation/comment attached to a video span."""

    start: int
    end: int
    tag: str
    hashtags: tuple[str, ...]
    description: str = ""
    identity: int | None = None
    color: str = DEFAULT_TAG_COLOR

    def matches_bout(
        self,
        *,
        identity: int | None,
        start_frame: int,
        end_frame: int,
    ) -> bool:
        """Return whether this annotation overlaps ``(identity, start_frame..end_frame)``.

        Args:
            identity: Target animal identity index, or ``None`` to ignore identity.
            start_frame: Inclusive bout start frame index.
            end_frame: Inclusive bout end frame index.

        Returns:
            ``True`` when the annotation overlaps the bout span and matches identity (or
            applies to all identities).
        """
        if self.identity is not None and identity is not None and self.identity != identity:
            return False
        return self.start <= end_frame and self.end >= start_frame


def normalize_comment_tag(raw: Any) -> str:
    """Normalize a tag or ``#hashtag`` string; return ``""`` for empty or system tags.

    Args:
        raw: Candidate tag object from JSON or user input.

    Returns:
        Normalized lowercase tag name without leading ``#``, or ``""`` if invalid or
        reserved as an internal system tag.
    """
    if not isinstance(raw, str):
        return ""
    norm = raw.strip().lstrip("#").strip().lower()
    if not norm or norm in _SYSTEM_ANNOTATION_TAGS or not any(c.isalpha() for c in norm):
        return ""
    return norm


def _dedupe_ordered(items: Sequence[str]) -> tuple[str, ...]:
    """Return unique non-empty strings while preserving first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def extract_comment_annotations_from_doc(
    doc: dict[str, Any] | None,
) -> list[VideoCommentAnnotation]:
    """Extract normalized user comment & ``#hashtag`` annotations from an annotation document.

    Args:
        doc: Parsed JSON annotation document dictionary, or ``None``.

    Returns:
        Sorted list of normalized :class:`VideoCommentAnnotation` items excluding system tags.
    """
    if not isinstance(doc, dict):
        return []
    raw_list = doc.get("annotations")
    if not isinstance(raw_list, list) or not raw_list:
        return []

    parsed: list[VideoCommentAnnotation] = []
    for entry in raw_list:
        if not isinstance(entry, dict):
            continue
        raw_start = entry.get("start")
        raw_end = entry.get("end")
        if isinstance(raw_start, bool) or isinstance(raw_end, bool):
            continue
        if not isinstance(raw_start, numbers.Integral) or not isinstance(
            raw_end, numbers.Integral
        ):
            continue
        start = int(raw_start)
        end = int(raw_end)
        if start > end:
            continue

        raw_tag = entry.get("tag")
        if isinstance(raw_tag, str) and raw_tag.strip().lstrip("#").strip().lower() in (
            _SYSTEM_ANNOTATION_TAGS
        ):
            continue
        tag = normalize_comment_tag(raw_tag)

        raw_desc = entry.get("description")
        description = str(raw_desc).strip() if isinstance(raw_desc, str) else ""

        explicit_tags: list[str] = []
        raw_ht_list = entry.get("hashtags")
        if isinstance(raw_ht_list, list):
            for raw_ht in raw_ht_list:
                ht = normalize_comment_tag(raw_ht)
                if ht:
                    explicit_tags.append(ht)
        if description:
            for m in _HASHTAG_TOKEN_RE.findall(description):
                ht = normalize_comment_tag(m)
                if ht:
                    explicit_tags.append(ht)
        explicit = _dedupe_ordered(explicit_tags)

        if tag and tag != "note":
            hashtags = _dedupe_ordered([tag, *explicit])
        elif tag == "note":
            if explicit:
                tag = explicit[0]
                hashtags = explicit
            else:
                hashtags = ("note",)
        elif explicit:
            tag = explicit[0]
            hashtags = explicit
        elif description:
            tag = "note"
            hashtags = ("note",)
        else:
            continue

        if not hashtags:
            continue

        raw_col = entry.get("color")
        color = (
            str(raw_col)
            if isinstance(raw_col, str) and _HEX_COLOR_RE.match(raw_col.strip())
            else DEFAULT_TAG_COLOR
        ).upper()

        raw_id = entry.get("identity")
        identity = (
            int(raw_id)
            if isinstance(raw_id, numbers.Integral) and not isinstance(raw_id, bool)
            else None
        )

        parsed.append(
            VideoCommentAnnotation(
                start=start,
                end=end,
                tag=tag,
                hashtags=hashtags,
                description=description,
                identity=identity,
                color=color,
            )
        )

    parsed.sort(key=lambda a: (a.start, a.end, -1 if a.identity is None else a.identity, a.tag))
    return parsed


def load_project_annotation_docs(project: Project) -> dict[str, dict[str, Any]]:
    """Read raw annotation JSON documents keyed by canonical non-excluded video name.

    Args:
        project: Active JABS project instance.

    Returns:
        Mapping from canonical non-excluded video filename to parsed annotation JSON dict.
    """
    sm = project.settings_manager
    project_dir = Path(project.project_paths.project_dir)
    anno_dir = project_dir / "jabs" / "annotations"

    docs: dict[str, dict[str, Any]] = {}
    if not anno_dir.is_dir():
        return docs
    for anno_path in sorted(anno_dir.glob("*.json")):
        cand_name = resolve_project_video_name(project, anno_path.name)
        if sm.is_video_excluded(cand_name):
            continue
        doc = read_document(anno_path)
        if not doc:
            continue
        video_name = resolve_project_video_name(project, anno_path.name, doc=doc)
        if sm.is_video_excluded(video_name):
            continue
        docs[video_name] = doc
    return docs


def load_project_comment_annotations(
    project: Project,
    *,
    docs: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, list[VideoCommentAnnotation]]:
    """Load non-empty comment & ``#hashtag`` annotations keyed by canonical project video name.

    Args:
        project: Active JABS project instance.
        docs: Optional preloaded mapping of ``video_name -> annotation_doc`` to avoid extra I/O.

    Returns:
        Mapping from non-excluded video name to its sorted list of parsed comment annotations.
    """
    raw_docs = load_project_annotation_docs(project) if docs is None else docs
    sm = project.settings_manager
    result: dict[str, list[VideoCommentAnnotation]] = {}
    for video_name, doc in sorted(raw_docs.items()):
        if sm.is_video_excluded(video_name):
            continue
        anns = extract_comment_annotations_from_doc(doc)
        if anns:
            result[video_name] = anns
    return result


def normalize_tag_selection(
    selected: Iterable[str] | None,
    valid_keys: set[str],
) -> set[str] | None:
    """Normalize selected tag/untagged keys (``None`` means all valid keys active).

    Args:
        selected: Raw iterable of selected tag keys, or ``None`` for no filter.
        valid_keys: Universe of valid tag keys (including ``UNTAGGED_FILTER_KEY`` if applicable).

    Returns:
        ``None`` when unfiltered or when all valid keys are selected, ``set()`` when none
        match, or the intersecting subset of ``valid_keys``.
    """
    if selected is None:
        return None
    kept = {str(k) for k in selected if k in valid_keys}
    if not kept:
        return set()
    if kept >= valid_keys:
        return None
    return kept


def matches_tag_filter(
    item_tags: Sequence[str],
    selected_tags: set[str] | None,
) -> bool:
    """Return whether ``item_tags`` matches an optional tag/untagged selection set.

    Args:
        item_tags: Hashtags attached to one bout or video item.
        selected_tags: Active normalized filter set from :func:`normalize_tag_selection`,
            or ``None`` when filtering is disabled.

    Returns:
        ``True`` if the item matches any selected tag or passes the untagged filter.
    """
    if selected_tags is None:
        return True
    if not selected_tags:
        return False
    has_real_match = bool(item_tags) and any(t in selected_tags for t in item_tags)
    has_untagged_match = (UNTAGGED_FILTER_KEY in selected_tags) and (not item_tags)
    return has_real_match or has_untagged_match


def tally_comment_tags(
    items_tags_and_colors: Iterable[tuple[Sequence[str], Mapping[str, str] | None]],
    *,
    seed_tags: Iterable[tuple[str, str]] = (),
    default_color: str = DEFAULT_TAG_COLOR,
) -> tuple[dict[str, int], dict[str, str], int]:
    """Count per-tag occurrences, first-seen colors, and untagged items.

    When ``seed_tags`` is supplied (for example, all project-level tags when building
    whole-video screener filters), every seeded tag stays present with count ``0`` even if
    zero active items match it. When omitted, only tags observed in
    ``items_tags_and_colors`` appear.

    Args:
        items_tags_and_colors: Iterable of ``(tags, optional_color_map)`` pairs per item.
        seed_tags: Optional ``(tag, hex_color)`` entries seeded at count ``0``.
        default_color: Fallback hex color when no color is specified for a tag.

    Returns:
        Tuple ``(counts_by_tag, colors_by_tag, untagged_count)``.
    """
    counts: dict[str, int] = {}
    colors: dict[str, str] = {}
    untagged = 0

    for tag, col in seed_tags:
        if tag:
            counts.setdefault(tag, 0)
            colors.setdefault(tag, col or default_color)

    for raw_tags, item_colors in items_tags_and_colors:
        seen_here: set[str] = set()
        for t in raw_tags:
            if not t or t in seen_here:
                continue
            seen_here.add(t)
            counts[t] = counts.get(t, 0) + 1
            if t not in colors:
                colors[t] = (item_colors.get(t) if item_colors else None) or default_color
        if not seen_here:
            untagged += 1

    return counts, colors, untagged


def build_comment_search_text(anns: Sequence[VideoCommentAnnotation]) -> str:
    """Return a single lowercase searchable string covering all tags and descriptions.

    Args:
        anns: Comment annotations attached to a bout or video.

    Returns:
        Space-joined lowercase string containing ``#tag``, ``tag``, and description text.
    """
    if not anns:
        return ""
    parts: list[str] = []
    seen_tags: set[str] = set()
    for ann in anns:
        for t in ann.hashtags:
            if t not in seen_tags:
                seen_tags.add(t)
                parts.append(f"#{t}")
                parts.append(t)
        if ann.description:
            parts.append(ann.description)
    return " ".join(parts).lower()


def _format_ann_line(ann: VideoCommentAnnotation) -> str:
    """Format one timeline comment annotation as a compact human-readable line."""
    tags_str = " ".join(f"#{t}" for t in ann.hashtags)
    span = f"f{ann.start}" if ann.start == ann.end else f"f{ann.start}-{ann.end}"
    who = f" | Animal {ann.identity}" if ann.identity is not None else ""
    desc = f" - {ann.description}" if ann.description else ""
    return f"{tags_str} ({span}{who}){desc}"


def format_comment_summary(
    anns: Sequence[VideoCommentAnnotation],
    *,
    bout_identity: int | None = None,
    bout_start: int | None = None,
    bout_end: int | None = None,
) -> tuple[str, str]:
    """Build ``(compact_one_line, multiline_detail_text)`` for inspector and details drawers.

    Args:
        anns: Comment annotations associated with a video or bout.
        bout_identity: Optional bout animal identity used to prioritize overlapping comments.
        bout_start: Optional bout start frame index for prioritizing matching comments.
        bout_end: Optional bout end frame index for prioritizing matching comments.

    Returns:
        Two-tuple ``(compact_one_line, multiline_detail_text)`` formatted for UI display.
    """
    if not anns:
        return "", ""

    ordered = list(anns)
    if bout_start is not None and bout_end is not None:
        ordered.sort(
            key=lambda a: (
                0
                if a.matches_bout(
                    identity=bout_identity, start_frame=bout_start, end_frame=bout_end
                )
                else 1,
                a.start,
                a.end,
            )
        )

    first = ordered[0]
    first_tags = " ".join(f"#{t}" for t in first.hashtags)
    first_span = f"f{first.start}" if first.start == first.end else f"f{first.start}-{first.end}"
    first_desc = f": {first.description}" if first.description else ""
    extra_suffix = f" (+{len(ordered) - 1} more)" if len(ordered) > 1 else ""
    compact = f"{first_tags} ({first_span}){first_desc}{extra_suffix}"
    multiline = "\n".join(_format_ann_line(a) for a in ordered)
    return compact, multiline
