"""Timeline comment & `#hashtag` metadata helpers for `jabs.bale`.

Reads optional `annotations` lists from `jabs/annotations/*.json` (and in-memory
`VideoManager` objects when testing) without altering on-disk annotation files,
normalizing `#tags`, descriptions, frame spans, colors, and animal identities
for unified BALE filtering and inspector display.
"""

from __future__ import annotations

import logging
import numbers
import re
from collections.abc import Sequence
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
    rf"(?:^|(?<=\s)|(?<=[(\[{{,;]))#([A-Za-z0-9_-]{{1,{MAX_TAG_LEN}}})\b"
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
        """Return whether this annotation overlaps `(identity, start_frame..end_frame)`."""
        if self.identity is not None and identity is not None and self.identity != identity:
            return False
        return self.start <= end_frame and self.end >= start_frame


def normalize_comment_tag(raw: Any) -> str:
    """Normalize a tag or `#hashtag` string; return ``""`` for empty or system tags."""
    if not isinstance(raw, str):
        return ""
    norm = raw.strip().lstrip("#").strip().lower()
    if not norm or norm in _SYSTEM_ANNOTATION_TAGS:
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
    """Extract normalized user comment & `#hashtag` annotations from an annotation document."""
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
            hashtags = explicit if explicit else ("note",)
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


def load_project_comment_annotations(project: Project) -> dict[str, list[VideoCommentAnnotation]]:
    """Load non-empty comment & `#hashtag` annotations keyed by canonical project video name."""
    sm = project.settings_manager
    project_dir = Path(project.project_paths.project_dir)
    anno_dir = project_dir / "jabs" / "annotations"

    result: dict[str, list[VideoCommentAnnotation]] = {}
    seen_videos: set[str] = set()
    if anno_dir.is_dir():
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
            seen_videos.add(video_name)
            anns = extract_comment_annotations_from_doc(doc)
            if anns:
                result[video_name] = anns

    # Fall back to live VideoManager labels for synthetic test/in-memory projects
    vm = getattr(project, "video_manager", None)
    load_vl = getattr(vm, "load_video_labels", None) if vm is not None else None
    raw_videos = getattr(vm, "videos", None) if vm is not None else None
    if callable(load_vl) and isinstance(raw_videos, list | tuple | set):
        for v in raw_videos:
            v_name = Path(str(v)).name
            if not v_name or v_name in seen_videos or sm.is_video_excluded(v_name):
                continue
            try:
                vl = load_vl(v_name)
            except (OSError, KeyError, ValueError, RuntimeError):
                logger.warning(
                    "Could not load live video annotations for %s", v_name, exc_info=True
                )
                continue
            tl_anns = getattr(vl, "timeline_annotations", None) if vl is not None else None
            if tl_anns is None or not hasattr(tl_anns, "serialize"):
                continue
            serialized = tl_anns.serialize()
            if serialized:
                anns = extract_comment_annotations_from_doc({"annotations": serialized})
                if anns:
                    result[v_name] = anns

    return result


def build_comment_search_text(anns: Sequence[VideoCommentAnnotation]) -> str:
    """Return a single lowercase searchable string covering all tags and descriptions."""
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
    """Build `(compact_one_line, multiline_detail_text)` for inspector card and details drawer."""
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
