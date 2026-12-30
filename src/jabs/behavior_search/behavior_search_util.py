"""Query types and search routines for locating labels, predictions, and annotations.

Searches run against an open :class:`~jabs.project.Project` and return
:class:`SearchHit` records identifying the video, identity, and frame range of
each match. A search can be limited to some of the project's videos and identities,
and :func:`search_behaviors_page` returns part of a long list of hits.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode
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
    """Query for label behavior search.

    A multi-class project keeps its negative labels on the reserved "None" class
    instead of on each behavior, so there ``negative`` matches the "None" labels
    whichever behavior is searched for, and those hits have "None" as their behavior.
    "Not behavior" labels left over from binary mode are ignored, as they are in
    multi-class training.

    Attributes:
        behavior_label: Behavior to match, or None for every behavior. In a
            multi-class project this can also be "None", which has positive labels only.
        positive: Match frames labeled as the behavior.
        negative: Match frames labeled as not the behavior.
    """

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
    """Query for prediction label search.

    In a multi-class project each behavior is searched against all the other classes: a
    frame is a positive prediction for the class it was assigned to and a negative
    prediction for every other class.

    Attributes:
        search_kind: Which predictions to match.
        behavior_label: Behavior to match, or None for each of the project's behaviors.
            In a multi-class project this can also be "None".
        prob_greater_value: Inclusive minimum probability of the behavior, from 0.0 to
            1.0. Only used by ``PROBABILITY_RANGE`` searches.
        prob_less_value: Inclusive maximum probability of the behavior, from 0.0 to 1.0.
            Only used by ``PROBABILITY_RANGE`` searches.
        min_contiguous_frames: Optional inclusive minimum length of a hit in frames.
        max_contiguous_frames: Optional inclusive maximum length of a hit in frames.

    In a binary project, a frame whose probability is exactly at a limit can still be
    missed: the probability is rounded when it is converted from that of the predicted
    class.
    """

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
        mean_probability: Mean probability of ``behavior`` over the match, from 0.0
            (certainly not the behavior) to 1.0 (certainly the behavior). This is the
            scale a ``PROBABILITY_RANGE`` search uses, so a confident negative
            prediction is close to 0.0. None unless a prediction search found the match.
        min_probability: Lowest probability in the match, on the same scale.
        max_probability: Highest probability in the match, on the same scale.

    The probabilities describe a match rather than identify it, so two hits for the same
    behavior and frames are equal whatever their probabilities.
    """

    file: str
    identity: str | None
    behavior: str | None
    start_frame: int
    end_frame: int
    mean_probability: float | None = field(default=None, compare=False)
    min_probability: float | None = field(default=None, compare=False)
    max_probability: float | None = field(default=None, compare=False)


@dataclass(frozen=True)
class SearchPage:
    """Part of the hits of a search, returned by :func:`search_behaviors_page`.

    Attributes:
        hits: The hits on this page, in the order :func:`search_behaviors` returns them.
        total_hits: Number of hits the search found, on this page or not.
        offset: Number of hits that come before this page.
    """

    hits: tuple[SearchHit, ...]
    total_hits: int
    offset: int

    @property
    def returned_hits(self) -> int:
        """Return the number of hits on this page."""
        return len(self.hits)


@dataclass(frozen=True)
class _SearchScope:
    """The videos and identities a search is limited to, where None means all of them."""

    videos: frozenset[str] | None = None
    identities: frozenset[str] | None = None

    def includes_video(self, video: str) -> bool:
        """Return whether ``video`` is searched."""
        return self.videos is None or video in self.videos

    def includes_identity(self, identity: int | str | None) -> bool:
        """Return whether ``identity`` is searched; None belongs to no single identity."""
        return self.identities is None or (
            identity is not None and str(identity) in self.identities
        )


def _search_scope(
    project: Project | None,
    videos: Collection[str] | None,
    identities: Collection[int | str] | None,
) -> _SearchScope:
    """Check the filters passed to a search and return them as a scope.

    Args:
        project: Project to search, or None to accept any video name.
        videos: Names of the videos to search, or None for all of them.
        identities: Identities to search, or None for all of them.

    Returns:
        The scope to search.

    Raises:
        TypeError: If either filter is a single string.
        ValueError: If a video isn't in the project.
    """
    for name, value in (("videos", videos), ("identities", identities)):
        if isinstance(value, str):
            raise TypeError(f"{name} must be a collection, not a single string: {value!r}")

    scope = _SearchScope(
        videos=None if videos is None else frozenset(videos),
        identities=None if identities is None else frozenset(str(i) for i in identities),
    )
    if scope.videos is not None and project is not None:
        unknown = sorted(scope.videos.difference(project.video_manager.videos))
        if unknown:
            raise ValueError(f"Not in the project: {', '.join(unknown)}")
    return scope


def search_behaviors(
    project: Project | None,
    search_query: BehaviorSearchQuery,
    *,
    videos: Collection[str] | None = None,
    identities: Collection[int | str] | None = None,
) -> list[SearchHit]:
    """Perform the search based on the current query and project.

    Args:
        project: Project to search, or None for no results.
        search_query: Query describing what to match.
        videos: Names of the videos to search, or None for every video in the project.
            The files of the other videos aren't read.
        identities: Identities to search, numbered as in :attr:`SearchHit.identity`, or
            None for all of them. A timeline annotation that isn't tied to an identity
            only matches when this is None.

    Returns:
        Matching hits ordered by ``(file, start_frame, end_frame, identity, behavior)``;
        see :func:`_sorted_search_results` for why frame order precedes identity.

    Raises:
        TypeError: If ``videos`` or ``identities`` is a single string.
        ValueError: If ``videos`` names a video that isn't in the project.
    """
    scope = _search_scope(project, videos, identities)
    if isinstance(search_query, CustomBoutListSearchQuery) and search_query.preserve_rank_order:
        return list(_iter_custom_hits(search_query, scope))
    return _sorted_search_results(_search_behaviors_gen(project, search_query, scope))


def search_behaviors_page(
    project: Project | None,
    search_query: BehaviorSearchQuery,
    *,
    videos: Collection[str] | None = None,
    identities: Collection[int | str] | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> SearchPage:
    """Perform a search and return part of its hits, with the total number found.

    Every call runs the whole search, so a caller that wants all the hits should use
    :func:`search_behaviors` instead of reading page after page.

    Args:
        project: Project to search, or None for no results.
        search_query: Query describing what to match.
        videos: Names of the videos to search; see :func:`search_behaviors`.
        identities: Identities to search; see :func:`search_behaviors`.
        limit: Maximum number of hits to return, or None for no limit. With 0, only the
            total is reported.
        offset: Number of hits to skip. An offset past the last hit returns an empty page.

    Returns:
        The requested hits and the total number of hits.

    Raises:
        TypeError: If ``videos`` or ``identities`` is a single string.
        ValueError: If ``limit`` or ``offset`` is negative, or ``videos`` names a video
            that isn't in the project.
    """
    if limit is not None and limit < 0:
        raise ValueError(f"limit must not be negative, got {limit}")
    if offset < 0:
        raise ValueError(f"offset must not be negative, got {offset}")

    hits = search_behaviors(project, search_query, videos=videos, identities=identities)
    end = None if limit is None else offset + limit
    return SearchPage(hits=tuple(hits[offset:end]), total_hits=len(hits), offset=offset)


def _is_multiclass(project: Project) -> bool:
    """Return whether ``project`` trains one classifier for all of its behaviors."""
    return project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS


def _search_behaviors_gen(
    project: Project | None,
    search_query: BehaviorSearchQuery,
    scope: _SearchScope | None = None,
) -> Iterable[SearchHit]:
    """Perform the search based on the current query and project.

    This is a generator that yields search hits.
    """
    if project is None or search_query is None:
        return
    if scope is None:
        scope = _SearchScope()

    match search_query:
        case LabelBehaviorSearchQuery() as label_query:
            yield from _iter_label_hits(project, label_query, scope)

        case PredictionBehaviorSearchQuery() as pred_query:
            yield from _iter_prediction_hits(project, pred_query, scope)

        case TimelineAnnotationSearchQuery() as timeline_query:
            yield from _iter_timeline_annotation_hits(project, timeline_query, scope)

        case CustomBoutListSearchQuery() as custom_query:
            yield from _iter_custom_hits(custom_query, scope)

        case _:
            raise ValueError("Unknown query type or unsupported search.")


def _iter_custom_hits(
    custom_query: CustomBoutListSearchQuery, scope: _SearchScope
) -> Iterator[SearchHit]:
    """Yield the hits listed in ``custom_query`` that are in ``scope``, in their order."""
    for hit in custom_query.hits:
        if scope.includes_video(hit.file) and scope.includes_identity(hit.identity):
            yield hit


def _iter_label_hits(
    project: Project, label_query: LabelBehaviorSearchQuery, scope: _SearchScope
) -> Iterator[SearchHit]:
    """Yield the labeled bouts matching ``label_query`` across ``project``."""
    if not (label_query.positive or label_query.negative):
        return

    multiclass = _is_multiclass(project)
    if multiclass and label_query.behavior_label not in (
        None,
        MULTICLASS_NONE_BEHAVIOR,
        *project.settings_manager.behavior_names,
    ):
        # the "None" labels aren't negative labels for a behavior the project doesn't have
        return
    video_manager = project.video_manager
    for video in sorted(video_manager.videos):
        if not scope.includes_video(video):
            continue
        anno_dict = video_manager.load_annotations(video)
        if anno_dict is None:
            continue
        labels = (
            anno_dict["unfragmented_labels"]
            if "unfragmented_labels" in anno_dict
            else anno_dict.get("labels", {})
        )
        for identity, identified_labels in labels.items():
            if not scope.includes_identity(identity):
                continue
            for behavior, blocks in identified_labels.items():
                for block in blocks:
                    if _label_matches_query(
                        label_query, behavior, block["present"], multiclass=multiclass
                    ):
                        yield SearchHit(
                            file=video,
                            identity=str(identity),
                            behavior=behavior,
                            start_frame=block["start"],
                            end_frame=block["end"],
                        )


def _label_matches_query(
    label_query: LabelBehaviorSearchQuery, behavior: str, present: bool, *, multiclass: bool
) -> bool:
    """Return whether one labeled bout satisfies ``label_query``.

    Args:
        label_query: Active label search query.
        behavior: Behavior the bout is labeled with.
        present: True if the bout is labeled as the behavior, False if it is labeled as
            not the behavior.
        multiclass: Whether the project is in multi-class mode; see
            :class:`LabelBehaviorSearchQuery` for how that changes the negative labels.

    Returns:
        Whether the bout is a hit.
    """
    if multiclass:
        if not present:
            return False
        if (
            behavior == MULTICLASS_NONE_BEHAVIOR
            and label_query.behavior_label != MULTICLASS_NONE_BEHAVIOR
        ):
            return label_query.negative

    if label_query.behavior_label is not None and label_query.behavior_label != behavior:
        return False
    return label_query.positive if present else label_query.negative


def _iter_prediction_hits(
    project: Project, pred_query: PredictionBehaviorSearchQuery, scope: _SearchScope
) -> Iterator[SearchHit]:
    """Yield the predicted bouts matching ``pred_query`` across ``project``."""
    if pred_query.behavior_label is None:
        behaviors = list(project.settings_manager.project_settings.get("behavior", {}))
    else:
        behaviors = [pred_query.behavior_label]

    load_tracks = (
        _iter_multiclass_prediction_tracks
        if _is_multiclass(project)
        else _iter_binary_prediction_tracks
    )
    for video in sorted(project.video_manager.videos):
        if not scope.includes_video(video):
            continue
        for track in load_tracks(project, video, behaviors, scope):
            # contiguous intervals of matching frames with an acceptable length
            intervals = [
                (start, end)
                for start, end in _contiguous_matching_intervals(pred_query, track)
                if _is_length_in_range(
                    end - start + 1,
                    pred_query.min_contiguous_frames,
                    pred_query.max_contiguous_frames,
                )
            ]
            stats = _interval_probability_stats(track.behavior_probabilities, intervals)
            for (start, end), (mean, minimum, maximum) in zip(intervals, stats, strict=True):
                yield SearchHit(
                    file=video,
                    identity=str(track.identity),
                    behavior=track.behavior,
                    start_frame=start,
                    end_frame=end,
                    mean_probability=mean,
                    min_probability=minimum,
                    max_probability=maximum,
                )


@dataclass(frozen=True)
class _PredictionTrack:
    """One identity's per-frame predictions for one behavior.

    Attributes:
        identity: Identity the predictions are for.
        behavior: Behavior the predictions are for.
        predictions: ``TrackLabels.Label`` value predicted for each frame.
        behavior_probabilities: Probability of ``behavior`` in each frame, from 0.0 to
            1.0. Meaningless in frames where the prediction is ``NONE``.
    """

    identity: int
    behavior: str
    predictions: npt.NDArray[np.integer]
    behavior_probabilities: npt.NDArray[np.floating]


def _iter_binary_prediction_tracks(
    project: Project, video: str, behaviors: Sequence[str], scope: _SearchScope
) -> Iterator[_PredictionTrack]:
    """Yield the saved binary predictions of ``behaviors`` for each identity in ``video``."""
    for behavior in behaviors:
        preds, probs, _ = project.prediction_manager.load_predictions(video, behavior)

        for aid, animal_probs in probs.items():
            if not scope.includes_identity(aid):
                continue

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
                    "Skipping identity %s in %s: '%s' has %d predictions but %d probabilities.",
                    aid,
                    video,
                    behavior,
                    animal_preds.size,
                    animal_probs.size,
                )
                continue

            # The saved probability is that of the predicted class. Convert it to a 0.0 to
            # 1.0 scale where the most confident NOT_BEHAVIOR is 0.0 and the most confident
            # BEHAVIOR is 1.0.
            #
            # Also note that we use eps to nudge probabilities away from 0.5 because
            # you can end up with counterintuitive results if you don't.
            not_behavior_mask = animal_preds == TrackLabels.Label.NOT_BEHAVIOR.value
            behavior_probs = animal_probs.copy() + np.finfo(float).eps
            behavior_probs[not_behavior_mask] = 1.0 - behavior_probs[not_behavior_mask]
            yield _PredictionTrack(
                identity=aid,
                behavior=behavior,
                predictions=animal_preds,
                behavior_probabilities=np.clip(behavior_probs, 0.0, 1.0),
            )


def _iter_multiclass_prediction_tracks(
    project: Project, video: str, behaviors: Sequence[str], scope: _SearchScope
) -> Iterator[_PredictionTrack]:
    """Yield the saved multi-class predictions of ``video`` as one track per behavior.

    Predictions made for other behaviors than the project has now are skipped, because the
    timeline doesn't show them either.
    """
    try:
        preds, probs, _, class_names = project.prediction_manager.load_multiclass_predictions(
            video
        )
    except ValueError:
        logger.warning(
            "Skipping %s: its multi-class predictions can't be read", video, exc_info=True
        )
        return
    if class_names is None:
        return
    if set(class_names) != {MULTICLASS_NONE_BEHAVIOR, *project.settings_manager.behavior_names}:
        logger.warning(
            "Skipping %s: its multi-class predictions were made for other behaviors (%s)",
            video,
            ", ".join(class_names),
        )
        return

    for behavior in behaviors:
        if behavior not in class_names:
            continue
        class_index = class_names.index(behavior)
        for aid, animal_preds in preds.items():
            if not scope.includes_identity(aid):
                continue
            binary_preds = np.full(
                animal_preds.shape, TrackLabels.Label.NOT_BEHAVIOR.value, dtype=np.int8
            )
            binary_preds[animal_preds == class_index] = TrackLabels.Label.BEHAVIOR.value
            # frames without a prediction have a class index of -1
            binary_preds[animal_preds < 0] = TrackLabels.Label.NONE.value
            yield _PredictionTrack(
                identity=aid,
                behavior=behavior,
                predictions=binary_preds,
                behavior_probabilities=probs[aid][:, class_index],
            )


def _is_length_in_range(length: int, minimum: int | None, maximum: int | None) -> bool:
    """Return whether a bout of ``length`` frames is within the inclusive optional limits."""
    return (minimum is None or length >= minimum) and (maximum is None or length <= maximum)


def _iter_timeline_annotation_hits(
    project: Project,
    timeline_query: TimelineAnnotationSearchQuery,
    scope: _SearchScope,
) -> Iterable[SearchHit]:
    """Yield timeline annotation search hits matching ``timeline_query`` across ``project``."""
    video_manager = project.video_manager
    for video in sorted(video_manager.videos):
        if not scope.includes_video(video):
            continue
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
            if not scope.includes_identity(annotation.identity):
                continue

            if not annotation_matches_timeline_query(annotation, timeline_query):
                continue

            if not _is_length_in_range(
                annotation.end - annotation.start + 1,
                timeline_query.min_contiguous_frames,
                timeline_query.max_contiguous_frames,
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


def _contiguous_matching_intervals(
    pred_query: PredictionBehaviorSearchQuery, track: _PredictionTrack
) -> list[tuple[int, int]]:
    """Return the inclusive (start, end) frame ranges where the prediction query is satisfied.

    Args:
        pred_query: The prediction query describing which frames qualify.
        track: One identity's predictions.

    Returns:
        ``(start_frame, end_frame)``, both inclusive, for each contiguous run of frames
        matching the query.

    Raises:
        ValueError: If the query's search kind is not supported.
    """
    match pred_query.search_kind:
        case PredictionSearchKind.POSITIVE_PREDICTION:
            crit_mask = track.predictions == TrackLabels.Label.BEHAVIOR.value
        case PredictionSearchKind.NEGATIVE_PREDICTION:
            crit_mask = track.predictions == TrackLabels.Label.NOT_BEHAVIOR.value
        case PredictionSearchKind.PROBABILITY_RANGE:
            crit_mask = np.isin(
                track.predictions,
                [TrackLabels.Label.BEHAVIOR.value, TrackLabels.Label.NOT_BEHAVIOR.value],
            )
            if pred_query.prob_greater_value is not None:
                crit_mask &= track.behavior_probabilities >= pred_query.prob_greater_value
            if pred_query.prob_less_value is not None:
                crit_mask &= track.behavior_probabilities <= pred_query.prob_less_value
        case _:
            raise ValueError(f"Unsupported search kind: {pred_query.search_kind}")

    return contiguous_true_runs(crit_mask)


def _interval_probability_stats(
    probabilities: npt.NDArray[np.floating], intervals: Sequence[tuple[int, int]]
) -> list[tuple[float, float, float]]:
    """Return the mean, minimum and maximum probability of each interval.

    A search can find hundreds of thousands of bouts, so the intervals are reduced
    together instead of one at a time.

    Args:
        probabilities: Per-frame probabilities for one identity.
        intervals: Inclusive ``(start, end)`` frame ranges, in order and with at least one
            frame between them.

    Returns:
        One ``(mean, minimum, maximum)`` per interval.
    """
    if not intervals:
        return []

    # reduceat() reduces from each index up to the next one, so alternating each interval's
    # start with the frame after its end puts the intervals at the even positions and the
    # gaps between them at the odd ones. The padding is for an interval that ends on the
    # last frame, because every index has to be inside the array.
    bounds = np.asarray(intervals, dtype=np.intp)
    bounds[:, 1] += 1
    lengths = bounds[:, 1] - bounds[:, 0]
    padded = np.append(probabilities.astype(np.float64), 0.0)
    sums, minimums, maximums = (
        reduction.reduceat(padded, bounds.ravel())[::2]
        for reduction in (np.add, np.minimum, np.maximum)
    )
    # rounding can put the mean of equal probabilities just outside their range
    means = np.clip(sums / lengths, minimums, maximums)
    return list(zip(means.tolist(), minimums.tolist(), maximums.tolist(), strict=True))
