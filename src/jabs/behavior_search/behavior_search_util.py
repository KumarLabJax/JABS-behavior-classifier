"""Query types and search routines for locating labels, predictions, and annotations.

Searches run against an open :class:`~jabs.project.Project` and return
:class:`SearchHit` records identifying the video, identity, and frame range of
each match.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from jabs.core.utils import contiguous_true_runs
from jabs.project import TrackLabels
from jabs.project.timeline_annotations import (
    SearchableTimelineAnnotation,
    is_valid_tag,
    iter_searchable_annotations,
)

if TYPE_CHECKING:
    from jabs.project import Project

logger = logging.getLogger(__name__)

_TAG_INPUT_SPLIT_RE: re.Pattern[str] = re.compile(r"[\s,;]+")


def _normalize_query_tag_token(raw_tag: object) -> str:
    """Normalize a single query tag token by stripping whitespace/leading ``#`` and lowercasing."""
    if not isinstance(raw_tag, str):
        return ""
    stripped = raw_tag.strip()
    if stripped.startswith("#"):
        stripped = stripped[1:]
    return stripped.lower()


def parse_search_tag_input(raw_text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Parse free-text tag input into normalized valid tags and rejected tokens.

    Splits input on whitespace, commas, or semicolons, strips an optional leading
    ``#`` from each token, validates against :func:`is_valid_tag`, and deduplicates
    valid tags case-insensitively in lowercase order.

    Args:
        raw_text: Free-text tag string entered by a user (for example
            ``"#Shake, #sick"`` or ``"shake sick"``).

    Returns:
        Two-tuple ``(valid_tags, invalid_tokens)`` where ``valid_tags`` contains
        unique lowercase tag names without leading ``#`` and ``invalid_tokens``
        contains unique raw tokens that failed :func:`is_valid_tag`.
    """
    stripped_input = raw_text.strip()
    if not stripped_input:
        return (), ()

    valid_tags: list[str] = []
    seen_valid: set[str] = set()
    invalid_tokens: list[str] = []
    seen_invalid: set[str] = set()

    for token in _TAG_INPUT_SPLIT_RE.split(stripped_input):
        if not token:
            continue
        candidate = token[1:] if token.startswith("#") else token
        if is_valid_tag(candidate):
            normalized = candidate.lower()
            if normalized not in seen_valid:
                seen_valid.add(normalized)
                valid_tags.append(normalized)
        elif token not in seen_invalid:
            seen_invalid.add(token)
            invalid_tokens.append(token)

    return tuple(valid_tags), tuple(invalid_tokens)


def collect_project_timeline_annotation_tags(
    project: Project,
    *,
    cancel_event: threading.Event | None = None,
) -> list[str]:
    """Collect unique timeline annotation tags and description ``#hashtags`` across a project.

    Deduplicates tags case-insensitively while preserving deterministic first-seen
    display casing (ordered by video filename, frame range, identity, and tags),
    and sorts the final tag list case-insensitively.

    Args:
        project: Open JABS project to scan.
        cancel_event: Optional event checked between videos to abort early.

    Returns:
        Sorted list of unique tag names, or ``[]`` when cancelled or no tags exist.
    """
    seen_by_lower: dict[str, str] = {}
    video_manager = project.video_manager
    for video in sorted(video_manager.videos):
        if cancel_event is not None and cancel_event.is_set():
            return []
        try:
            anno_dict = video_manager.load_annotations(video)
        except (OSError, json.JSONDecodeError, ValueError):
            logger.warning(
                "Skipping unreadable annotations for %s while collecting project tags",
                video,
                exc_info=True,
            )
            continue
        if anno_dict is None:
            continue
        annotations = sorted(
            iter_searchable_annotations(anno_dict),
            key=lambda a: (
                a.start,
                a.end,
                "" if a.identity is None else a.identity,
                a.display_tags,
            ),
        )
        for annotation in annotations:
            for display_tag, norm_tag in zip(
                annotation.display_tags, annotation.normalized_tags, strict=True
            ):
                seen_by_lower.setdefault(norm_tag, display_tag)

    return sorted(seen_by_lower.values(), key=str.lower)


@dataclass(frozen=True)
class BehaviorSearchQuery:
    """Base class for behavior search queries."""

    pass


@dataclass(frozen=True)
class LabelBehaviorSearchQuery(BehaviorSearchQuery):
    """Query for label behavior search."""

    behavior_label: str | None = None
    positive: bool = False
    negative: bool = False


class PredictionSearchKind(Enum):
    """Enumeration for different kinds of prediction searches."""

    POSITIVE_PREDICTION = auto()
    NEGATIVE_PREDICTION = auto()
    PROBABILITY_RANGE = auto()


@dataclass(frozen=True)
class PredictionBehaviorSearchQuery(BehaviorSearchQuery):
    """Query for prediction label search."""

    search_kind: PredictionSearchKind
    behavior_label: str | None = None
    prob_greater_value: float | None = None
    prob_less_value: float | None = None
    min_contiguous_frames: int | None = None
    max_contiguous_frames: int | None = None


@dataclass(frozen=True)
class TimelineAnnotationSearchQuery(BehaviorSearchQuery):
    """Query for timeline annotation and ``#hashtag`` search.

    Attributes:
        tag: Optional single tag name (with or without leading ``#``), matched
            case-insensitively.
        tags: Optional tuple of tag names (with or without leading ``#``),
            matched case-insensitively across each annotation's primary ``tag``
            and ``#hashtags`` extracted from ``description``.
        match_all: When ``True``, require every requested tag to appear on the
            same annotation (logical AND). When ``False`` (default), match any
            annotation carrying at least one requested tag (logical OR).
        min_contiguous_frames: Optional inclusive minimum span length in frames.
        max_contiguous_frames: Optional inclusive maximum span length in frames.
    """

    tag: str | None = None
    tags: tuple[str, ...] = ()
    match_all: bool = False
    min_contiguous_frames: int | None = None
    max_contiguous_frames: int | None = None

    def __post_init__(self) -> None:
        """Validate ``tags`` is not a bare string and coerce sequences to an immutable tuple.

        Raises:
            TypeError: If ``tags`` is passed as a single ``str`` instead of a sequence of tags.
        """
        if isinstance(self.tags, str):
            raise TypeError(
                "TimelineAnnotationSearchQuery.tags must be a sequence of tag strings, not str; "
                "pass tag=... for a single tag."
            )
        if not isinstance(self.tags, tuple):
            object.__setattr__(self, "tags", tuple(self.tags))

    @property
    def has_tag_filter(self) -> bool:
        """Return whether any ``tag`` or ``tags`` filter was supplied."""
        return self.tag is not None or bool(self.tags)

    @property
    def normalized_tags(self) -> tuple[str, ...]:
        """Return deduplicated lowercase query tag tokens without leading ``#``."""
        raw_items: list[object] = []
        if self.tag is not None:
            raw_items.append(self.tag)
        raw_items.extend(self.tags)

        seen: set[str] = set()
        normalized: list[str] = []
        for item in raw_items:
            token = _normalize_query_tag_token(item)
            if token not in seen:
                seen.add(token)
                normalized.append(token)
        return tuple(normalized)

    @property
    def valid_query_tags(self) -> tuple[str, ...]:
        """Return only normalized query tokens that satisfy :func:`is_valid_tag`."""
        return tuple(token for token in self.normalized_tags if is_valid_tag(token))

    @property
    def is_unsatisfiable_tag_filter(self) -> bool:
        """Return whether an explicit tag filter cannot match any valid timeline annotation."""
        if not self.has_tag_filter:
            return False
        tokens = self.normalized_tags
        if not tokens:
            return True
        if self.match_all:
            return any(not is_valid_tag(token) for token in tokens)
        return not self.valid_query_tags


def annotation_matches_timeline_query(
    annotation: SearchableTimelineAnnotation,
    query: TimelineAnnotationSearchQuery,
) -> bool:
    """Return whether a timeline annotation satisfies ``query``'s tag filter.

    Args:
        annotation: Validated timeline annotation record with normalized tags.
        query: Active timeline annotation search query.

    Returns:
        ``True`` when ``query`` has no tag filter or when ``annotation`` matches
        any/all requested tags case-insensitively.
    """
    if not query.has_tag_filter:
        return True
    if query.is_unsatisfiable_tag_filter:
        return False
    targets = query.valid_query_tags
    ann_tag_set = set(annotation.normalized_tags)
    if query.match_all:
        return all(target in ann_tag_set for target in targets)
    return any(target in ann_tag_set for target in targets)


@dataclass(frozen=True)
class CustomBoutListSearchQuery(BehaviorSearchQuery):
    """Query backed by an explicit, pre-ranked list of ``SearchHit`` records.

    Used by BALE (Bout & Label Explorer) to push a prioritized triage queue
    directly into JABS's ``SearchBarWidget`` without losing rank ordering.
    """

    hits: tuple[SearchHit, ...] = ()
    description: str = "BALE Review Queue"
    preserve_rank_order: bool = True


@dataclass(frozen=True)
class SearchHit:
    """One matching frame range found by :func:`search_behaviors`.

    Attributes:
        file: Name of the video the match was found in.
        identity: Identity the match belongs to, as a string. ``None`` for a
            timeline annotation that is not tied to an identity, which is the
            only way a hit is produced without one - label and prediction
            searches always name an identity.
        behavior: Behavior the match belongs to, or ``None`` for every hit of a
            timeline annotation search, since annotations are tagged rather
            than attached to a behavior.
        start_frame: First frame of the match, inclusive.
        end_frame: Last frame of the match, inclusive. A single-frame match has
            ``end_frame == start_frame``, so the match spans
            ``end_frame - start_frame + 1`` frames.
    """

    file: str
    identity: str | None
    behavior: str | None
    start_frame: int
    end_frame: int


def search_behaviors(
    project: Project | None, search_query: BehaviorSearchQuery
) -> list[SearchHit]:
    """Perform the search based on the current query and project.

    Args:
        project: Project to search, or None for no results.
        search_query: Query describing what to match.

    Returns:
        Matching hits ordered by ``(file, start_frame, end_frame, identity, behavior)``;
        see :func:`_sorted_search_results` for why frame order precedes identity.
    """
    if isinstance(search_query, CustomBoutListSearchQuery) and search_query.preserve_rank_order:
        return list(search_query.hits)
    return _sorted_search_results(list(_search_behaviors_gen(project, search_query)))


def _search_behaviors_gen(
    project: Project | None, search_query: BehaviorSearchQuery
) -> Iterable[SearchHit]:
    """Perform the search based on the current query and project.

    This is a generator that yields search hits.
    """
    if project is None or search_query is None:
        return

    match search_query:
        case LabelBehaviorSearchQuery() as label_query:
            if label_query.positive or label_query.negative:
                video_manager = project.video_manager
                sorted_videos = sorted(video_manager.videos)

                for video in sorted_videos:
                    anno_dict = video_manager.load_annotations(video)
                    if anno_dict is not None:
                        labels = (
                            anno_dict["unfragmented_labels"]
                            if "unfragmented_labels" in anno_dict
                            else anno_dict.get("labels", {})
                        )
                        for identity, identified_labels in labels.items():
                            for behavior, blocks in identified_labels.items():
                                for block in blocks:
                                    block_matches_query = (
                                        behavior == label_query.behavior_label
                                        or label_query.behavior_label is None
                                    ) and (
                                        (label_query.positive and block["present"])
                                        or (label_query.negative and not block["present"])
                                    )
                                    if block_matches_query:
                                        yield SearchHit(
                                            file=video,
                                            identity=str(identity),
                                            behavior=behavior,
                                            start_frame=block["start"],
                                            end_frame=block["end"],
                                        )

        case PredictionBehaviorSearchQuery() as pred_query:
            proj_settings = project.settings_manager.project_settings
            if pred_query.behavior_label is None:
                behavior_dict = proj_settings.get("behavior", {})
                behaviors = list(behavior_dict.keys())
            else:
                behaviors = [pred_query.behavior_label]

            video_manager = project.video_manager
            sorted_videos = sorted(video_manager.videos)
            for video in sorted_videos:
                for behavior in behaviors:
                    # Load predictions for the video and behavior
                    preds, probs, _ = project.prediction_manager.load_predictions(video, behavior)

                    for aid, animal_probs in probs.items():
                        # do a couple of checks before generating search hits
                        if animal_probs is None or animal_probs.size == 0:
                            continue

                        animal_preds = preds.get(aid)
                        if animal_preds is None:
                            logger.warning(
                                "Skipping identity %s in %s: no '%s' predictions were loaded "
                                "alongside the probabilities.",
                                aid,
                                video,
                                behavior,
                            )
                            continue

                        if animal_preds.size != animal_probs.size:
                            logger.warning(
                                "Skipping identity %s in %s: '%s' has %d predictions but %d "
                                "probabilities.",
                                aid,
                                video,
                                behavior,
                                animal_preds.size,
                                animal_probs.size,
                            )
                            continue

                        # get contiguous intervals of frames that meet the probability criteria
                        for start, end in _gen_contig_true_intervals(
                            pred_query, animal_preds, animal_probs
                        ):
                            # check if the search hit meets the min/max contiguous frames criteria
                            interval_length = end - start + 1
                            if (
                                pred_query.min_contiguous_frames is not None
                                and interval_length < pred_query.min_contiguous_frames
                            ):
                                continue

                            if (
                                pred_query.max_contiguous_frames is not None
                                and interval_length > pred_query.max_contiguous_frames
                            ):
                                continue

                            yield SearchHit(
                                file=video,
                                identity=str(aid),
                                behavior=behavior,
                                start_frame=start,
                                end_frame=end,
                            )

        case TimelineAnnotationSearchQuery() as timeline_query:
            yield from _iter_timeline_annotation_hits(project, timeline_query)

        case CustomBoutListSearchQuery() as custom_query:
            yield from custom_query.hits

        case _:
            raise ValueError("Unknown query type or unsupported search.")


def _iter_timeline_annotation_hits(
    project: Project,
    timeline_query: TimelineAnnotationSearchQuery,
) -> Iterable[SearchHit]:
    """Yield timeline annotation search hits matching ``timeline_query`` across ``project``."""
    video_manager = project.video_manager
    for video in sorted(video_manager.videos):
        try:
            anno_dict = video_manager.load_annotations(video)
        except (OSError, json.JSONDecodeError, ValueError):
            logger.warning(
                "Skipping unreadable annotations for %s while searching timeline annotations",
                video,
                exc_info=True,
            )
            continue
        if anno_dict is None:
            continue

        for annotation in iter_searchable_annotations(anno_dict):
            if not annotation_matches_timeline_query(annotation, timeline_query):
                continue

            interval_length = annotation.end - annotation.start + 1
            if (
                timeline_query.min_contiguous_frames is not None
                and interval_length < timeline_query.min_contiguous_frames
            ):
                continue

            if (
                timeline_query.max_contiguous_frames is not None
                and interval_length > timeline_query.max_contiguous_frames
            ):
                continue

            yield SearchHit(
                file=video,
                identity=annotation.identity,
                behavior=None,
                start_frame=annotation.start,
                end_frame=annotation.end,
            )


def _can_parse_int(value: str | None) -> bool:
    """Return whether ``value`` is a non-None string that parses as an integer."""
    if value is None:
        return False
    try:
        int(value)
    except (TypeError, ValueError):
        return False
    return True


def _sorted_search_results(hits: Iterable[SearchHit]) -> list[SearchHit]:
    """Return search hits ordered by file, start frame, end frame, identity, and behavior.

    The frame deliberately outranks the identity: ``SearchBarWidget`` locates the hit
    at the playhead with a binary search keyed on ``(file, start_frame..end_frame)``
    only, so the list it navigates must be in that order. Sorting by identity first
    would leave the hits for one video interleaved by frame and silently break "find
    next"/"find previous".

    Args:
        hits: An iterable of SearchHit objects.

    Returns:
        A list of SearchHit objects sorted by file, start_frame, end_frame,
        identity, and behavior (with ``None`` behavior sorting before named
        behaviors). Identity is sorted numerically when every identity converts to
        an int, otherwise every identity is sorted as a string (a missing identity
        sorting ahead of the rest).
    """
    hit_list = list(hits)
    if all(_can_parse_int(hit.identity) for hit in hit_list):
        return sorted(
            hit_list,
            key=lambda hit: (
                hit.file,
                hit.start_frame,
                hit.end_frame,
                int(hit.identity or "0"),
                "" if hit.behavior is None else hit.behavior,
            ),
        )
    return sorted(
        hit_list,
        key=lambda hit: (
            hit.file,
            hit.start_frame,
            hit.end_frame,
            "" if hit.identity is None else hit.identity,
            "" if hit.behavior is None else hit.behavior,
        ),
    )


def _gen_contig_true_intervals(
    pred_query: PredictionBehaviorSearchQuery,
    animal_predictions: npt.NDArray[np.generic],
    animal_probabilities: npt.NDArray[np.floating],
) -> Iterable[tuple[int, int]]:
    """Yield inclusive (start, end) frame ranges where the prediction query is satisfied.

    Args:
        pred_query: The prediction query describing which frames qualify.
        animal_predictions: Per-frame predicted class values for one identity.
        animal_probabilities: Per-frame prediction probabilities for the same identity.

    Yields:
        Tuples of (start_frame, end_frame), both inclusive, for each contiguous run of
        frames matching the query. Nothing is yielded if either input is empty or if the
        two inputs disagree in size.

    Raises:
        ValueError: If the query's search kind is not supported.
    """
    if animal_predictions.size == 0 or animal_probabilities.size == 0:
        return

    if animal_predictions.size != animal_probabilities.size:
        logger.warning(
            "Skipping identity: %d predictions but %d probabilities.",
            animal_predictions.size,
            animal_probabilities.size,
        )
        return

    match pred_query.search_kind:
        case PredictionSearchKind.POSITIVE_PREDICTION:
            crit_mask = animal_predictions == TrackLabels.Label.BEHAVIOR.value
        case PredictionSearchKind.NEGATIVE_PREDICTION:
            crit_mask = animal_predictions == TrackLabels.Label.NOT_BEHAVIOR.value
        case PredictionSearchKind.PROBABILITY_RANGE:
            # convert probabilities to a 0.0 to 1.0 scale where the most confident
            # NOT_BEHAVIOR is 0.0 and the most confident BEHAVIOR is 1.0.
            #
            # Also note that we use eps to nudge probabilities away from 0.5 because
            # you can end up with counterintuitive results if you don't.
            not_behavior_mask = animal_predictions == TrackLabels.Label.NOT_BEHAVIOR.value
            animal_probabilities = animal_probabilities.copy() + np.finfo(float).eps
            animal_probabilities[not_behavior_mask] = 1.0 - animal_probabilities[not_behavior_mask]
            animal_probabilities = np.clip(animal_probabilities, 0.0, 1.0)

            crit_mask = np.isin(
                animal_predictions,
                [TrackLabels.Label.BEHAVIOR.value, TrackLabels.Label.NOT_BEHAVIOR.value],
            )
            if pred_query.prob_greater_value is not None:
                crit_mask &= animal_probabilities >= pred_query.prob_greater_value
            if pred_query.prob_less_value is not None:
                crit_mask &= animal_probabilities <= pred_query.prob_less_value
        case _:
            raise ValueError(f"Unsupported search kind: {pred_query.search_kind}")

    # yield start and end indices of contiguous blocks
    yield from contiguous_true_runs(crit_mask)
