"""Timeline annotation storage, validation, hashtag extraction, and merge helpers."""

from __future__ import annotations

import copy
import logging
import numbers
import re
import unicodedata
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from intervaltree import Interval, IntervalTree

from jabs.io.labels import TimelineAnnotation, is_generated_annotation_id

logger = logging.getLogger(__name__)

MAX_TAG_LEN = 32
_KNOWN_SERIALIZED_KEYS: frozenset[str] = frozenset(
    {
        "start",
        "end",
        "tag",
        "color",
        "description",
        "identity",
        "id",
        "display_identity",
        "extras",
    }
)
_HASHTAG_TOKEN_RE: re.Pattern[str] = re.compile(
    r"""(?:^|(?<=\s)|(?<=[(\[{"',;]))#([A-Za-z0-9_-]+)(?![\w\u0300-\u036f])"""
)


def new_annotation_id() -> str:
    """Return a fresh UUIDv4 string identifier for a timeline annotation.

    Returns:
        str: Canonical lowercase UUIDv4 string.
    """
    return str(uuid.uuid4())


def parse_nonneg_identity(raw_identity: object) -> int:
    """Parse a serialized identity into a non-negative integer index.

    Accepts integral numbers and numeric strings (for example ``"1"`` from
    external or older writers) while rejecting booleans, floats, and negative
    values.

    Args:
        raw_identity: Candidate identity index from JSON or annotation data.

    Returns:
        int: Parsed non-negative integer identity index.

    Raises:
        ValueError: If ``raw_identity`` is boolean, non-numeric text, or negative.
        TypeError: If ``raw_identity`` is not an integral or string value.
    """
    if isinstance(raw_identity, bool):
        raise ValueError(f"boolean identity {raw_identity!r}")
    if isinstance(raw_identity, numbers.Integral | str):
        parsed = int(raw_identity)
    else:
        raise TypeError(f"non-integer identity {raw_identity!r}")
    if parsed < 0:
        raise ValueError(f"negative identity {parsed}")
    return parsed


def _normalize_annotation_id(raw_id: object) -> str | None:
    """Return an annotation ID as it is, or None when it is not a string or is blank.

    Whitespace around it is kept: a label file's IDs are any string, and an annotation whose
    ID changed here would be taken for a new one when the labels are saved.
    """
    return raw_id if isinstance(raw_id, str) and raw_id.strip() else None


def clean_extras(raw_extras: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Deep-copy unknown serialized fields while filtering reserved core keys."""
    if not isinstance(raw_extras, Mapping) or not raw_extras:
        return None
    cleaned = {
        key: copy.deepcopy(value)
        for key, value in raw_extras.items()
        if key not in _KNOWN_SERIALIZED_KEYS
    }
    return cleaned or None


def _tag_length_valid(tag: str) -> bool:
    """Whether a tag's length is within the allowed range."""
    return 0 < len(tag) <= MAX_TAG_LEN


def _tag_characters_valid(tag: str) -> bool:
    """Whether a tag uses only alphanumeric characters, underscores, and hyphens."""
    return all(c.isalnum() or c in "_-" for c in tag)


def _frame_range_valid(start: Any, end: Any) -> bool:
    """Whether a serialized annotation's frame range can be stored as an interval.

    Both endpoints are inclusive frame indexes, so the range an annotation covers
    is empty unless ``start <= end``. ``IntervalTree`` rejects an empty interval
    and refuses to compare values it cannot order, so a serialized entry that
    fails either check has to be screened out before it reaches the tree.

    Args:
        start: Candidate first frame of the annotation.
        end: Candidate last frame of the annotation, inclusive.

    Returns:
        True when both endpoints are integers (``bool`` is not accepted, despite
        being an ``int`` subclass) and ``start <= end``.
    """
    if isinstance(start, bool) or isinstance(end, bool):
        return False
    if not isinstance(start, numbers.Integral) or not isinstance(end, numbers.Integral):
        return False
    return start <= end


def is_valid_tag(tag: str) -> bool:
    """Whether a string is usable as a timeline annotation tag.

    This is the single definition of the tag rule, shared by everything that
    produces or consumes tags: the annotation edit dialog uses it to decide
    whether what the user typed can be accepted, and
    :meth:`TimelineAnnotations.load` applies the same two checks when reading
    serialized annotations back. Keeping one definition is what stops the GUI
    from accepting a tag that loading would later discard.

    Args:
        tag: Candidate tag string.

    Returns:
        True when the tag is 1 to ``MAX_TAG_LEN`` characters long and contains
        only alphanumeric characters, underscores, and hyphens.
    """
    return _tag_length_valid(tag) and _tag_characters_valid(tag)


def iter_hashtag_spans(description: str | None) -> Iterator[tuple[int, int, str]]:
    """Yield ``(start, end, normalized_tag)`` spans for valid ``#hashtags`` in NFC text.

    Spans are offsets into ``unicodedata.normalize("NFC", description)`` covering the
    ``#`` prefix and the valid tag characters (excluding any trailing hyphens stripped
    during validation). Tokens must be 1 to ``MAX_TAG_LEN`` characters drawn from
    ``[A-Za-z0-9_-]`` and contain at least one ASCII letter so prose numbers such as
    ``Mouse #2`` are ignored.

    Args:
        description: Optional free-text annotation description.

    Yields:
        ``(start, end, normalized_tag)`` tuples in appearance order, where
        ``normalized_tag`` is lowercase without a leading ``#``.
    """
    if not isinstance(description, str) or "#" not in description:
        return
    normalized_text = unicodedata.normalize("NFC", description)
    for match in _HASHTAG_TOKEN_RE.finditer(normalized_text):
        raw_token = match.group(1)
        token = raw_token.rstrip("-")
        if not _tag_length_valid(token) or not any(c.isascii() and c.isalpha() for c in token):
            continue
        span_end = match.start() + 1 + len(token)
        yield match.start(), span_end, token.lower()


def extract_hashtags(description: str | None) -> tuple[str, ...]:
    """Extract unique lowercase ``#hashtag`` tokens from an annotation description.

    Tokens must be 1 to ``MAX_TAG_LEN`` characters drawn from ``[A-Za-z0-9_-]``
    and contain at least one ASCII letter so prose numbers such as ``Mouse #2``
    are not treated as hashtags. Tokens exceeding ``MAX_TAG_LEN`` characters or
    embedded inside words/URLs (such as ``page#section``) are ignored.

    Args:
        description: Optional free-text annotation description.

    Returns:
        Tuple of unique lowercase tag names (without leading ``#``) in first-seen
        order, or ``()`` when ``description`` contains no valid hashtags.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for _start, _end, normalized in iter_hashtag_spans(description):
        if normalized not in seen:
            seen.add(normalized)
            ordered.append(normalized)
    return tuple(ordered)


def _normalize_hashtag_sequence(raw_tags: Sequence[str]) -> tuple[str, ...]:
    """Normalize and deduplicate an explicit sequence of tag strings to lowercase."""
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in raw_tags:
        if not isinstance(raw, str):
            continue
        normalized = raw.strip().lstrip("#").strip().lower()
        if is_valid_tag(normalized) and normalized not in seen:
            seen.add(normalized)
            ordered.append(normalized)
    return tuple(ordered)


def prune_removed_description_hashtags(
    extras: Mapping[str, Any] | None,
    old_description: str | None,
    new_description: str | None,
) -> dict[str, Any] | None:
    """Drop explicit ``extras["hashtags"]`` entries removed from ``description``.

    Preserves external ``hashtags`` lists on untouched annotations and keeps
    explicit tags that were never part of ``old_description``, while preventing
    a ``#hashtag`` deleted during a description edit from reappearing on reload.

    Args:
        extras: Existing ``extras`` mapping on the annotation, or ``None``.
        old_description: Description text before the edit.
        new_description: Description text after the edit.

    Returns:
        Updated deep-copied ``extras`` dict, or ``None`` if no extra keys remain.
    """
    cleaned = clean_extras(extras)
    if cleaned is None:
        return None
    raw_explicit = cleaned.get("hashtags")
    if not isinstance(raw_explicit, list):
        return cleaned
    removed = set(extract_hashtags(old_description)) - set(extract_hashtags(new_description))
    if not removed:
        return cleaned
    kept = [
        item
        for item in raw_explicit
        if not (isinstance(item, str) and item.strip().lstrip("#").strip().lower() in removed)
    ]
    if kept:
        cleaned["hashtags"] = kept
    else:
        cleaned.pop("hashtags", None)
    return cleaned or None


@dataclass(frozen=True)
class SearchableTimelineAnnotation:
    """Validated timeline annotation span and tags extracted from an annotation document.

    Attributes:
        start: Inclusive first frame of the annotation.
        end: Inclusive last frame of the annotation.
        identity: Stringified non-negative identity index, or ``None`` when the
            annotation applies to the whole video.
        display_tags: Case-preserving primary tag followed by extracted lowercase
            ``#hashtags`` from ``description``, deduplicated case-insensitively.
        normalized_tags: Lowercase tag names corresponding 1-to-1 with ``display_tags``.
    """

    start: int
    end: int
    identity: str | None
    display_tags: tuple[str, ...]
    normalized_tags: tuple[str, ...]


def iter_searchable_annotations(
    annotations: Iterable[TimelineAnnotation],
) -> Iterator[SearchableTimelineAnnotation]:
    """Yield validated timeline annotations and their extracted tags.

    Shared by :func:`~jabs.behavior_search.search_behaviors` and the search
    dialog's background tag collector so every tag offered in the UI matches the
    exact set of annotations returned by a search.

    Args:
        annotations: A video's timeline annotations, as
            :meth:`jabs.io.labels.LabelDocument.annotations` returns them.

    Yields:
        A :class:`SearchableTimelineAnnotation` for each annotation with a valid tag, in
        the order given.
    """
    for annotation in annotations:
        raw_tag = annotation.tag
        if not is_valid_tag(raw_tag):
            continue

        raw_explicit_hashtags = (
            annotation.extras.get("hashtags") if annotation.extras is not None else None
        )
        explicit_hashtags = (
            _normalize_hashtag_sequence(raw_explicit_hashtags)
            if isinstance(raw_explicit_hashtags, list)
            else ()
        )
        desc_hashtags = extract_hashtags(annotation.description)

        display_list: list[str] = []
        norm_list: list[str] = []
        seen_norm: set[str] = set()
        for candidate in (raw_tag, *explicit_hashtags, *desc_hashtags):
            norm = candidate.lower()
            if norm not in seen_norm:
                seen_norm.add(norm)
                display_list.append(candidate)
                norm_list.append(norm)

        yield SearchableTimelineAnnotation(
            start=annotation.start,
            end=annotation.end,
            identity=None if annotation.identity is None else str(annotation.identity),
            display_tags=tuple(display_list),
            normalized_tags=tuple(norm_list),
        )


class TimelineAnnotations:
    """A stand-alone helper class for managing timeline annotations stored in an IntervalTree.

    This class provides methods to load, serialize, query, and manipulate annotations
    represented as intervals within an IntervalTree. Annotations typically represent
    labeled segments on a timeline, each with start and end frames, tags, rendering color,
    and optional identity indices.

    Attributes:
        _tree (IntervalTree): The underlying interval tree storing annotation intervals.
    """

    @dataclass
    class Annotation:
        """Dataclass to define an Annotation to be stored in the IntervalTree.

        Inline ``#hashtags`` in ``description`` (plus any pre-existing explicit
        ``extras["hashtags"]`` list from external tools) are normalized into
        ``hashtags`` on construction. JABS does not write a separate
        ``"hashtags"`` field for inline description tags on :meth:`serialize`;
        pre-existing ``extras["hashtags"]`` lists round-trip via ``extras``.
        """

        start: int
        end: int
        tag: str
        color: str
        description: str | None = None
        identity_index: int | None = None
        display_identity: str | None = None
        id: str | None = None
        extras: dict[str, Any] | None = None
        hashtags: tuple[str, ...] = ()

        def __post_init__(self) -> None:
            """Extract or normalize ``#hashtags`` from ``description`` and ``extras``."""
            if self.hashtags:
                self.hashtags = _normalize_hashtag_sequence(self.hashtags)
                return
            raw_explicit = (
                self.extras.get("hashtags") if isinstance(self.extras, Mapping) else None
            )
            explicit = (
                _normalize_hashtag_sequence(raw_explicit) if isinstance(raw_explicit, list) else ()
            )
            desc_tags = extract_hashtags(self.description) if self.description else ()
            if explicit or desc_tags:
                self.hashtags = _normalize_hashtag_sequence((*explicit, *desc_tags))

    def __init__(self) -> None:
        """Initialize a TimelineAnnotations instance with an empty IntervalTree."""
        self._tree: IntervalTree = IntervalTree()

    def add_annotation(self, annotation: Annotation) -> None:
        """Add a new timeline annotation to the interval tree.

        If ``annotation.id`` duplicates an ID already stored in this tree, a fresh
        UUIDv4 identifier is assigned with a warning so entries remain uniquely
        addressable.

        Args:
            annotation (Annotation): The annotation to add. Its ``start`` and ``end``
                frames are inclusive, so the stored interval ends at ``end + 1``.
        """
        payload: dict[str, Any] = {
            "tag": annotation.tag,
            "color": annotation.color,
            "description": annotation.description,
            "identity": annotation.identity_index,
            "display_identity": annotation.display_identity,
        }
        if annotation.hashtags:
            payload["hashtags"] = annotation.hashtags
        annotation_id = _normalize_annotation_id(annotation.id)
        if annotation_id is not None:
            if self.find_by_id(annotation_id):
                reminted = new_annotation_id()
                while self.find_by_id(reminted):
                    reminted = new_annotation_id()
                logger.warning(
                    "Duplicate annotation id %r already exists; assigning new id %r.",
                    annotation_id,
                    reminted,
                )
                annotation_id = reminted
            payload["id"] = annotation_id
        extras = clean_extras(annotation.extras)
        if extras is not None:
            payload["extras"] = extras
        self._tree[annotation.start : annotation.end + 1] = payload

    @classmethod
    def load(
        cls, data: list[dict[str, Any]], id_index_to_display: Callable[[int], str] | None = None
    ) -> TimelineAnnotations:
        """Load a TimelineAnnotations instance from a list of serialized annotations.

        Args:
            data (list[dict[str, Any]]): Serialized timeline annotations, as produced by
                :meth:`serialize`. The ``start`` and ``end`` frames are inclusive.
            id_index_to_display (Callable[[int], str] | None): Optional function to map identity
                index to a display string.

        Returns:
            TimelineAnnotations: An instance loaded with the provided data.

        Note: loading currently skips invalid entries with a logged warning. Consider
        raising an exception for stricter handling in the future. An entry is invalid
        when it is not a dict, is missing a required field, when its frame range fails
        :func:`_frame_range_valid`, or when its tag fails :func:`is_valid_tag`. Entries
        with an invalid ``identity`` value are preserved as video-level annotations with
        ``raw_identity`` stored in ``extras``. Inline ``#hashtags`` in ``description``
        (and any explicit ``hashtags`` list from external tools) are extracted on load
        into ``Annotation.hashtags``; JABS does not write a separate ``"hashtags"``
        field on :meth:`serialize`, while pre-existing unknown keys (including external
        ``hashtags`` lists) round-trip via ``extras``. Duplicate IDs are re-minted on
        add.
        """
        annotations = cls()

        for entry in data:
            if not isinstance(entry, dict):
                logger.warning("Annotation entry must be a dict, skipping: %s", entry)
                continue
            try:
                start = entry["start"]
                end = entry["end"]
                tag = entry["tag"]
                color = entry["color"]
            except KeyError:
                logger.warning(
                    "Missing required annotation fields, loading skipped for annotation: %s", entry
                )
                continue

            # validate the frame range before it reaches the interval tree: a
            # reversed or non-integer range raises out of IntervalTree rather than
            # being skipped, which would abort the whole document's load
            if not _frame_range_valid(start, end):
                logger.warning(
                    "Annotation start and end must be integer frame indexes with "
                    "start <= end, skipping annotation: \n\t%s",
                    entry,
                )
                continue

            # validate the tag format: these are the two checks is_valid_tag() is
            # built from, applied separately so the warning names the rule that failed
            if not _tag_length_valid(tag):
                logger.warning(
                    "Annotation tag must be 1 to %d characters in length, "
                    "skipping annotation: \n\t%s",
                    MAX_TAG_LEN,
                    entry,
                )
                continue
            if not _tag_characters_valid(tag):
                logger.warning(
                    "Annotation tag can only contain alphanumeric characters, underscores, "
                    "and hyphens. Skipping annotation: \n\t%s",
                    entry,
                )
                continue

            extras = clean_extras(entry)

            # Note: description and identity are optional fields
            raw_identity = entry.get("identity")
            if raw_identity is not None:
                try:
                    identity_index: int | None = parse_nonneg_identity(raw_identity)
                except (TypeError, ValueError):
                    logger.warning(
                        "Invalid annotation identity %r; preserving as video-level annotation "
                        "with raw_identity in extras: \n\t%s",
                        raw_identity,
                        entry,
                    )
                    identity_index = None
                    display_identity = None
                    if extras is None:
                        extras = {}
                    extras.setdefault("raw_identity", copy.deepcopy(raw_identity))
                else:
                    if id_index_to_display:
                        display_identity = id_index_to_display(identity_index)
                    else:
                        display_identity = str(identity_index)
            else:
                identity_index = None
                display_identity = None

            raw_id = entry.get("id")
            annotation_id = _normalize_annotation_id(raw_id)
            if raw_id is not None and annotation_id is None:
                logger.warning("Ignoring invalid annotation id %r: %s", raw_id, entry)

            annotations.add_annotation(
                cls.Annotation(
                    start=start,
                    end=end,
                    tag=tag,
                    color=color,
                    description=entry.get("description"),
                    identity_index=identity_index,
                    display_identity=display_identity,
                    id=annotation_id,
                    extras=extras,
                )
            )
        return annotations

    def iter_annotations(self) -> Iterator[TimelineAnnotations.Annotation]:
        """Yield typed annotation records for every interval in the tree.

        Yields:
            TimelineAnnotations.Annotation: Copy of each annotation with inclusive
                ``start``/``end`` frames and deep-copied ``extras``.
        """
        for element in self._tree:
            data = element.data or {}
            try:
                tag = data["tag"]
                color = data["color"]
            except KeyError as e:
                logger.warning("Missing required annotation data: %s", e)
                continue
            raw_hashtags = data.get("hashtags")
            stored_hashtags = tuple(raw_hashtags) if isinstance(raw_hashtags, tuple | list) else ()
            yield self.Annotation(
                start=element.begin,
                end=element.end - 1,
                tag=tag,
                color=color,
                description=data.get("description"),
                identity_index=data.get("identity"),
                display_identity=data.get("display_identity"),
                id=_normalize_annotation_id(data.get("id")),
                extras=clean_extras(data.get("extras")),
                hashtags=stored_hashtags,
            )

    def serialize(self) -> list[dict[str, Any]]:
        """Convert the internal IntervalTree to a JSON-serializable list of dictionaries.

        Each annotation is serialized with the following fields, which are also the
        fields :meth:`load` reads back:

        - ``start``: first frame of the annotation (inclusive).
        - ``end``: last frame of the annotation (inclusive).
        - ``tag``: annotation tag.
        - ``color``: color used to render the annotation.
        - ``description``: optional description, omitted when unset.
        - ``identity``: optional internal JABS identity index the annotation
          applies to, omitted when the annotation is not tied to an identity.
          The derived ``display_identity`` is not serialized: :meth:`load`
          recomputes it from this index. An identity :meth:`load` could not
          parse, kept in ``extras["raw_identity"]``, is written back here as it
          was read, so the file round-trips unchanged.
        - ``id``: optional stable annotation identifier, omitted when unset.
        - Any unknown extra fields preserved in ``extras``.

        Returns:
            list[dict[str, Any]]: List of dictionaries suitable for JSON serialization.
        """
        annotations: list[dict[str, Any]] = []
        for ann in self.iter_annotations():
            annotation_data: dict[str, Any] = {}
            if ann.extras is not None:
                annotation_data.update(ann.extras)
            # reserved by load() for an identity it could not parse, not a field of its own
            raw_identity = annotation_data.pop("raw_identity", None)
            annotation_data.update(
                {
                    "start": ann.start,
                    "end": ann.end,
                    "tag": ann.tag,
                    "color": ann.color,
                }
            )
            if ann.description is not None:
                annotation_data["description"] = ann.description
            if ann.identity_index is not None:
                annotation_data["identity"] = ann.identity_index
            elif raw_identity is not None:
                annotation_data["identity"] = raw_identity
            if ann.id is not None:
                annotation_data["id"] = ann.id
            annotations.append(annotation_data)
        return annotations

    @staticmethod
    def _interval_matches(
        interval: Interval,
        *,
        start: int,
        end: int,
        tag: str,
        identity_index: int | None,
        legacy_only: bool = False,
    ) -> bool:
        """Determine if an interval matches the given annotation parameters.

        Args:
            interval (Interval): The interval to check.
            start (int): The expected start frame.
            end (int): The expected end frame (inclusive).
            tag (str): The annotation tag to match (case-insensitive).
            identity_index (int | None): The identity index to match, or None.
            legacy_only (bool): When True, ignore intervals that carry a non-empty ``id``.

        Returns:
            bool: True if the interval matches all parameters, False otherwise.
        """
        if interval.begin != start or (interval.end - 1) != end:
            return False
        data = interval.data or {}
        if legacy_only and _normalize_annotation_id(data.get("id")) is not None:
            return False
        return data["tag"].lower() == tag.lower() and data.get("identity") == identity_index

    def find_matching_intervals(
        self,
        *,
        start: int,
        end: int,
        tag: str,
        identity_index: int | None,
        legacy_only: bool = False,
    ) -> list[Interval]:
        """Find all intervals matching the specified annotation parameters.

        Args:
            start (int): The start frame of the annotation.
            end (int): The end frame of the annotation (inclusive).
            tag (str): The annotation tag to match (case-insensitive).
            identity_index (int | None): The identity index to match, or None.
            legacy_only (bool): When True, match only legacy (no-ID) intervals.

        Returns:
            list[Interval]: A list of matching Interval objects.
        """
        candidates = self._tree[start : end + 1]
        return [
            interval
            for interval in candidates
            if self._interval_matches(
                interval,
                start=start,
                end=end,
                tag=tag,
                identity_index=identity_index,
                legacy_only=legacy_only,
            )
        ]

    def find_by_id(self, annotation_id: str) -> list[Interval]:
        """Find all intervals matching the given annotation ID.

        Args:
            annotation_id (str): Annotation identifier string.

        Returns:
            list[Interval]: Intervals carrying the matching ``id``, or empty list.
        """
        normalized = _normalize_annotation_id(annotation_id)
        if normalized is None:
            return []
        return [iv for iv in self._tree if (iv.data or {}).get("id") == normalized]

    def remove_annotation_by_id(self, annotation_id: str) -> int:
        """Remove all annotations matching the given annotation ID.

        Args:
            annotation_id (str): Annotation identifier string to remove.

        Returns:
            int: Number of matching annotations removed from the tree.
        """
        intervals = self.find_by_id(annotation_id)
        for interval in intervals:
            self._tree.remove(interval)
        return len(intervals)

    def annotation_exists(
        self,
        *,
        start: int,
        end: int,
        tag: str,
        identity_index: int | None,
        annotation_id: str | None = None,
    ) -> bool:
        """Check if an annotation matching the ID or key already exists.

        Args:
            start (int): The start frame of the annotation.
            end (int): The end frame of the annotation (inclusive).
            tag (str): The annotation tag to match (case-insensitive).
            identity_index (int | None): The identity index to match, or None.
            annotation_id (str | None): Optional stable ID; when non-empty, matches
                either an existing interval with the same ID or a legacy (no-ID)
                interval with the same ``(start, end, tag, identity_index)`` key.

        Returns:
            bool: True if a matching annotation exists, False otherwise.
        """
        normalized_id = _normalize_annotation_id(annotation_id)
        if normalized_id is not None:
            if self.find_by_id(normalized_id):
                return True
            return bool(
                self.find_matching_intervals(
                    start=start,
                    end=end,
                    tag=tag,
                    identity_index=identity_index,
                    legacy_only=True,
                )
            )
        return bool(
            self.find_matching_intervals(
                start=start, end=end, tag=tag, identity_index=identity_index
            )
        )

    def copy(self) -> TimelineAnnotations:
        """Return a copy that adding and removing annotations here does not change."""
        result = TimelineAnnotations()
        result._tree = self._tree.copy()
        return result

    def replace_with(self, other: TimelineAnnotations) -> None:
        """Hold another instance's annotations instead of these.

        Widgets that show this instance go on showing it.
        """
        self._tree = other._tree.copy()

    def merge(self, other: TimelineAnnotations) -> None:
        """Merge annotations from ``other`` into this instance, destination wins.

        Entries carrying an ``id`` are deduplicated by ``id`` (and against legacy
        no-ID entries with the same ``(start, end, tag, identity_index)`` key so
        legacy-vs-ID merges are symmetric), while allowing distinct identified
        annotations on the same span to coexist. An id that reading format 1 made for an
        entry without one counts as no id, since it changes with every field.

        Args:
            other (TimelineAnnotations): Source timeline annotations to merge from.
        """
        if other is self:
            return
        mine = self.copy()
        ordered = sorted(
            other.iter_annotations(),
            key=lambda ann: (ann.id is None, ann.start, ann.end, ann.tag.lower(), ann.id or ""),
        )
        for ann in ordered:
            if self.annotation_exists(
                start=ann.start,
                end=ann.end,
                tag=ann.tag,
                identity_index=ann.identity_index,
                annotation_id=ann.id,
            ):
                continue
            same_key = mine.find_matching_intervals(
                start=ann.start, end=ann.end, tag=ann.tag, identity_index=ann.identity_index
            )
            ids = [ann.id, *((iv.data or {}).get("id") for iv in same_key)]
            if same_key and any(i is not None and is_generated_annotation_id(i) for i in ids):
                continue
            self.add_annotation(ann)

    def remove_annotation_by_key(
        self,
        *,
        start: int,
        end: int,
        tag: str,
        identity_index: int | None,
        legacy_only: bool = False,
    ) -> int:
        """Remove all annotations matching the specified parameters from the interval tree.

        Args:
            start (int): The start frame of the annotation.
            end (int): The end frame of the annotation (inclusive).
            tag (str): The annotation tag to match (case-insensitive).
            identity_index (int | None): The identity index to match, or None.
            legacy_only (bool): When True, remove only legacy (no-ID) matching intervals
                and leave identified intervals intact.

        Returns:
            int: The number of annotations removed.

        Note: this implementation removes all matching annotations -- however in practice
        it should match 0 or 1 since we check for key collision at insertion time.
        """
        intervals = self.find_matching_intervals(
            start=start,
            end=end,
            tag=tag,
            identity_index=identity_index,
            legacy_only=legacy_only,
        )
        for interval in intervals:
            self._tree.remove(interval)
        return len(intervals)

    def __len__(self) -> int:
        """Return the number of annotations stored in the interval tree.

        Returns:
            int: The number of annotations in the tree.
        """
        return len(self._tree)

    def __getitem__(self, key: Any) -> set[Interval]:
        """Provide array-like access to annotations.

        Supports slicing and indexing by delegating to the internal IntervalTree's __getitem__.

        Args:
            key (int, slice, or interval specifier): The key to index or slice the annotations.

        Returns:
            set[Interval]: The intervals corresponding to the key.
        """
        return self._tree[key]
