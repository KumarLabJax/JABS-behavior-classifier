"""Label format 1: converting ``jabs/annotations/<video>.json`` documents to and from format 2.

:func:`from_v1` reads a format 1 document the way JABS always has, and reports everything
it had to change. :func:`to_v1` exports the format 1 document that tools such as
JABS-postprocess still read.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import numbers
import uuid
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from .document import LabelDocument
from .errors import LabelFormatError
from .model import UNKNOWN_EDITOR, Editor, LabelValue, TimelineAnnotation
from .names import is_valid_behavior_name, is_valid_editor_name, storable_text

logger = logging.getLogger(__name__)

V1_ANNOTATION_ID_NAMESPACE: Final = uuid.UUID("a43690c5-4e7b-51b9-8754-90477fb09351")
"""The namespace of the ids migration gives format 1 annotations that have none.

It must never change once released: separate migrations of one project, and repeated
reads of a file not yet migrated, have to give the same ids.
"""

MAX_TAG_LENGTH: Final = 32
"""The longest timeline annotation tag format 1 accepts."""

# fields of a format 1 annotation that are not kept in ``extras``
_V1_ANNOTATION_FIELDS: Final = frozenset(
    {"start", "end", "tag", "color", "description", "identity", "id", "display_identity", "extras"}
)


@dataclass
class MigrationReport:
    """Everything converting one format 1 document changed or dropped.

    Attributes:
        video: The video the document belongs to.
        labeler: The document's ``labeler`` value, as it was.
        editor: The editor the converted labels were attributed to.
        invalid_labeler: Whether ``labeler`` was present but not a valid editor name.
        overlaps: Blocks that overlapped earlier blocks of the same track; the later won.
        clipped: Blocks and annotations clipped to the video's frames.
        dropped: Blocks, annotations and fields that could not be converted.
        renamed_ids: Annotations given a new id because another annotation had theirs.
    """

    video: str
    labeler: Any = None
    editor: Editor = UNKNOWN_EDITOR
    invalid_labeler: bool = False
    overlaps: list[str] = field(default_factory=list)
    clipped: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    renamed_ids: list[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        """Whether the conversion changed nothing but the format."""
        return not (
            self.invalid_labeler
            or self.overlaps
            or self.clipped
            or self.dropped
            or self.renamed_ids
        )

    def messages(self) -> list[str]:
        """Return one line per change, each starting with the video name."""
        lines: list[str] = []
        if self.invalid_labeler:
            lines.append(
                f"{self.video}: labeler {self.labeler!r} is not a valid editor name; "
                f"labels attributed to {self.editor.user!r}"
            )
        lines.extend(f"{self.video}: {m}" for m in self.overlaps)
        lines.extend(f"{self.video}: {m}" for m in self.clipped)
        lines.extend(f"{self.video}: {m}" for m in self.dropped)
        lines.extend(f"{self.video}: {m}" for m in self.renamed_ids)
        return lines

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a JSON-ready dict."""
        return {
            "video": self.video,
            "labeler": self.labeler if isinstance(self.labeler, str) else None,
            "editor": self.editor.user,
            "invalid_labeler": self.invalid_labeler,
            "overlaps": list(self.overlaps),
            "clipped": list(self.clipped),
            "dropped": list(self.dropped),
            "renamed_ids": list(self.renamed_ids),
        }


def from_v1(
    document: Mapping[str, Any],
    *,
    assume_editor: Editor | None = None,
    exclusive: bool = False,
) -> tuple[LabelDocument, MigrationReport]:
    """Convert a format 1 document to format 2.

    Labels are rebuilt through dense per-frame arrays exactly as JABS has always read them:
    from ``unfragmented_labels``, or ``labels`` for files that predate it, with a later
    block winning where blocks overlap. Frames outside the video are clipped. A block that
    is reversed or whose frames are not integers is dropped. Timeline annotations are read
    as JABS reads them, clipped to the video in the same way, and those without a valid id
    get a deterministic one. The masked ``labels``, ``external_identities`` and ``metadata``
    are dropped, since each is computed again from its own source.

    Every converted run and annotation is attributed to the file's ``labeler`` if it is a
    valid editor name, otherwise ``assume_editor``, otherwise ``unknown``, and marked
    legacy: a format 1 label an AI wrote under a person's name cannot be told apart.

    Args:
        document: The parsed format 1 document.
        assume_editor: Who to attribute labels to when the file names nobody valid. Only
            its user is used.
        exclusive: Whether the project is multi-class.

    Returns:
        The document and the report of what the conversion changed.

    Raises:
        LabelFormatError: If the document has no valid ``file`` or ``num_frames``.
    """
    if not isinstance(document, Mapping):
        raise LabelFormatError("a format 1 label document must be a JSON object")
    video = document.get("file")
    if not isinstance(video, str) or not video:
        raise LabelFormatError(f"format 1 label document has no valid 'file': {video!r}")
    num_frames = document.get("num_frames")
    if not _is_int(num_frames) or num_frames < 0:
        raise LabelFormatError(
            f"format 1 label document for {video} has no valid 'num_frames': {num_frames!r}"
        )
    num_frames = int(num_frames)

    labeler = document.get("labeler")
    report = MigrationReport(video=video, labeler=labeler)
    if is_valid_editor_name(labeler):
        user = labeler
    else:
        report.invalid_labeler = labeler is not None
        user = assume_editor.user if assume_editor is not None else UNKNOWN_EDITOR.user
    editor = Editor(user, legacy=True)
    report.editor = editor

    converted = LabelDocument(
        video,
        num_frames,
        exclusive=exclusive,
        migrated_from={
            "version": 1,
            "labeler": storable_text(labeler) if isinstance(labeler, str) else None,
        },
    )
    _convert_labels(converted, _unfragmented_labels(document), editor, report)
    _convert_annotations(converted, document.get("annotations"), editor, report)
    converted.unconverted_labels = _unconverted_labels(document)
    return converted, report


def _unfragmented_labels(document: Mapping[str, Any]) -> Any:
    """Return a format 1 document's ``unfragmented_labels``, or ``labels`` if it has none."""
    labels = document.get("unfragmented_labels")
    return document.get("labels") if labels is None else labels


def _unconverted_labels(document: Mapping[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """Return the label blocks whose identity or behavior a label document cannot hold.

    Returns:
        ``{section: {identity: {behavior: blocks}}}``, as in the format 1 document.
    """
    unconverted: dict[str, dict[str, dict[str, Any]]] = {}
    for section, by_identity in (
        ("labels", document.get("labels")),
        # a file that predates this section is saved back with it
        ("unfragmented_labels", _unfragmented_labels(document)),
    ):
        if not isinstance(by_identity, Mapping):
            continue
        for raw_identity, by_behavior in by_identity.items():
            if not isinstance(by_behavior, Mapping):
                continue
            identity = _parse_identity(raw_identity)
            lost = {
                behavior: blocks
                for behavior, blocks in by_behavior.items()
                if blocks and (identity is None or not is_valid_behavior_name(behavior))
            }
            if lost:
                key = str(raw_identity if identity is None else identity)
                unconverted.setdefault(section, {}).setdefault(key, {}).update(lost)
    return unconverted


def _convert_labels(
    converted: LabelDocument, by_identity: Any, editor: Editor, report: MigrationReport
) -> None:
    """Convert format 1 label blocks into the document."""
    if by_identity is None:
        return
    if not isinstance(by_identity, Mapping):
        report.dropped.append(f"labels are not an object ({type(by_identity).__name__}); dropped")
        return
    num_frames = converted.num_frames
    for raw_identity, by_behavior in by_identity.items():
        identity = _parse_identity(raw_identity)
        if identity is None:
            report.dropped.append(f"labels for invalid identity {raw_identity!r} dropped")
            continue
        if not isinstance(by_behavior, Mapping):
            report.dropped.append(f"labels for identity {identity} are not an object; dropped")
            continue
        for behavior, blocks in by_behavior.items():
            where = f"identity {identity} behavior {behavior!r}"
            if not is_valid_behavior_name(behavior):
                report.dropped.append(f"labels for invalid behavior {behavior!r} dropped")
                continue
            if not isinstance(blocks, list):
                report.dropped.append(f"{where}: blocks are not a list; dropped")
                continue
            values = np.full(num_frames, LabelValue.NONE, dtype=np.int8)
            for block in blocks:
                span = _block_span(block, num_frames, where, report)
                if span is None:
                    continue
                start, end, value = span
                if np.any(values[start : end + 1] != LabelValue.NONE):
                    report.overlaps.append(
                        f"{where}: block {start}-{end} overlaps an earlier block; the later wins"
                    )
                values[start : end + 1] = value
            labeled = values != LabelValue.NONE
            if labeled.any():
                track = converted._ensure_track(behavior, identity)
                # such as "0" and "00"
                twice = int(np.count_nonzero(track._arrays()[0][labeled] != LabelValue.NONE))
                if twice:
                    report.overlaps.append(
                        f"{where}: {twice} frames are also labeled under another spelling of "
                        f"the identity; the later, {raw_identity!r}, wins"
                    )
                track._write(labeled, values[labeled], converted.editor_table.index(editor))


def _block_span(
    block: Any, num_frames: int, where: str, report: MigrationReport
) -> tuple[int, int, LabelValue] | None:
    """Return a block's clipped frames and value, or None if it is dropped."""
    if not isinstance(block, Mapping) or "present" not in block:
        report.dropped.append(f"{where}: block {block!r} is not a label block; dropped")
        return None
    start, end = block.get("start"), block.get("end")
    if not (_is_int(start) and _is_int(end)):
        report.dropped.append(f"{where}: block frames {start!r}-{end!r} are not integers; dropped")
        return None
    if start > end:
        report.dropped.append(f"{where}: block {start}-{end} is reversed; dropped")
        return None
    clipped_start, clipped_end = max(start, 0), min(end, num_frames - 1)
    if clipped_start > clipped_end:
        report.dropped.append(f"{where}: block {start}-{end} is outside the video; dropped")
        return None
    if (clipped_start, clipped_end) != (start, end):
        report.clipped.append(
            f"{where}: block {start}-{end} clipped to {clipped_start}-{clipped_end}"
        )
    value = LabelValue.BEHAVIOR if block["present"] else LabelValue.NOT_BEHAVIOR
    return int(clipped_start), int(clipped_end), value


def _convert_annotations(
    converted: LabelDocument, entries: Any, editor: Editor, report: MigrationReport
) -> None:
    """Convert format 1 timeline annotations into the document."""
    if entries is None:
        return
    if not isinstance(entries, list):
        report.dropped.append("annotations are not a list; dropped")
        return
    num_frames = converted.num_frames
    seen_content: Counter[str] = Counter()
    used_ids: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            report.dropped.append(f"annotation {entry!r} is not an object; dropped")
            continue
        readable = _storable(entry)
        if readable != entry:
            report.dropped.append(f"annotation {entry!r}: text that is not valid Unicode replaced")
            entry = readable
        canonical = _canonical_v1_fields(entry)
        ordinal = seen_content[canonical]
        seen_content[canonical] += 1
        missing = [name for name in ("start", "end", "tag", "color") if name not in entry]
        if missing:
            report.dropped.append(f"annotation missing {', '.join(missing)}; dropped: {entry!r}")
            continue
        start, end, tag, color = entry["start"], entry["end"], entry["tag"], entry["color"]
        if not (_is_int(start) and _is_int(end)) or start > end:
            report.dropped.append(f"annotation frames {start!r}-{end!r} are invalid; dropped")
            continue
        if not is_valid_v1_tag(tag):
            report.dropped.append(f"annotation tag {tag!r} is invalid; dropped")
            continue
        if not isinstance(color, str):
            report.dropped.append(f"annotation {tag!r} color {color!r} is not a string; dropped")
            continue
        clipped_start, clipped_end = max(start, 0), min(end, num_frames - 1)
        outside = clipped_start > clipped_end
        if outside:
            report.dropped.append(
                f"annotation {tag!r} {start}-{end} is outside the video; dropped"
            )
            if end < 0:
                continue
        elif (clipped_start, clipped_end) != (start, end):
            report.clipped.append(
                f"annotation {tag!r} {start}-{end} clipped to {clipped_start}-{clipped_end}"
            )
        description = entry.get("description")
        if description is not None and not isinstance(description, str):
            report.dropped.append(f"annotation {tag!r} description {description!r} dropped")
            description = None
        extras = _extras(entry, tag, report)
        identity: int | None = None
        raw_identity = entry.get("identity")
        if not _finite(raw_identity):
            report.dropped.append(
                f"annotation {tag!r} identity {raw_identity!r} holds NaN or infinity; dropped"
            )
        elif raw_identity is not None:
            identity = _parse_identity(raw_identity)
            if identity is None:
                extras = dict(extras or {})
                extras.setdefault("raw_identity", raw_identity)
        annotation_id = _annotation_id(
            entry.get("id"), converted.video, canonical, ordinal, used_ids, tag, report
        )
        annotation = TimelineAnnotation(
            id=annotation_id,
            start=int(clipped_start),
            end=int(end),
            tag=tag,
            color=color,
            identity=identity,
            description=description,
            extras=extras or None,
            editor=editor,
        )
        # also frames past the last one, so that a format 1 project can save them back
        converted._annotations[annotation_id] = annotation


def _extras(entry: Mapping[str, Any], tag: str, report: MigrationReport) -> dict[str, Any]:
    """Return the unknown fields of an annotation, without any that hold NaN or an infinity."""
    extras: dict[str, Any] = {}
    for key, value in entry.items():
        if key in _V1_ANNOTATION_FIELDS:
            continue
        if not _finite(value):
            report.dropped.append(
                f"annotation {tag!r} field {key!r} holds NaN or infinity; dropped"
            )
            continue
        extras[key] = value
    return extras


def _annotation_id(
    raw_id: Any,
    video: str,
    canonical: str,
    ordinal: int,
    used_ids: set[str],
    tag: str,
    report: MigrationReport,
) -> str:
    """Return an annotation's id: its own if valid and unused, otherwise a deterministic one."""
    own = raw_id.strip() if isinstance(raw_id, str) else ""
    if own and own not in used_ids:
        used_ids.add(own)
        return own
    while True:
        generated = str(uuid.uuid5(V1_ANNOTATION_ID_NAMESPACE, f"{video}\n{canonical}\n{ordinal}"))
        if generated not in used_ids:
            break
        ordinal += 1
    if own:
        report.renamed_ids.append(
            f"annotation {tag!r} id {own!r} is used twice; given {generated}"
        )
    used_ids.add(generated)
    return generated


def _canonical_v1_fields(entry: Mapping[str, Any]) -> str:
    """Return an annotation's format 1 fields, without its id, as JSON with sorted keys."""
    fields = {key: value for key, value in entry.items() if key != "id"}
    try:
        return json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return repr(sorted(fields.items(), key=lambda item: str(item[0])))


def is_valid_v1_tag(tag: Any) -> bool:
    """Return whether a value is a tag JABS accepts: 1 to 32 letters, digits, ``_`` or ``-``."""
    return (
        isinstance(tag, str)
        and 0 < len(tag) <= MAX_TAG_LENGTH
        and all(c.isalnum() or c in "_-" for c in tag)
    )


def _parse_identity(raw: Any) -> int | None:
    """Return a non-negative identity from an int or a numeric string, or None."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, numbers.Integral):
        value = int(raw)
    elif isinstance(raw, str):
        try:
            value = int(raw)
        except ValueError:
            return None
    else:
        return None
    return value if value >= 0 else None


def _storable(value: Any) -> Any:
    """Return a JSON value with the lone surrogates in its strings replaced."""
    if isinstance(value, str):
        return storable_text(value)
    if isinstance(value, Mapping):
        return {_storable(key): _storable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_storable(item) for item in value]
    return value


def _finite(value: Any) -> bool:
    """Return whether a JSON value holds no NaN or infinity at any depth."""
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, Mapping):
        return all(_finite(v) for v in value.values())
    if isinstance(value, list | tuple):
        return all(_finite(v) for v in value)
    return True


def _is_int(value: object) -> bool:
    """Return True for an int that is not a bool."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def to_v1(
    document: LabelDocument,
    *,
    identity_masks: Mapping[int, npt.NDArray[np.bool_]] | None = None,
) -> dict[str, Any]:
    """Export a document as a format 1 document, for tools that still read that format.

    Blocks are the document's bouts, so their counts and durations are the same.
    Attribution and cleared markers are dropped, since format 1 cannot hold them. What only a
    format 1 file holds, ``unconverted_labels`` and frames past the last one, is written back.

    Args:
        document: The document.
        identity_masks: Per-identity masks for the masked ``labels`` key. An identity
            without a mask gets its unmasked blocks there.

    Returns:
        The format 1 document, with ``version``, ``file``, ``num_frames``, ``labels``,
        ``unfragmented_labels``, an empty ``metadata``, and ``annotations`` when there
        are any.
    """
    unfragmented: dict[str, dict[str, list[dict[str, Any]]]] = {}
    masked: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for identity in document.identities():
        key = str(identity)
        unfragmented[key] = {}
        masked[key] = {}
        mask = None if identity_masks is None else identity_masks.get(identity)
        for behavior in document.behaviors():
            blocks = [_block(b) for b in document.bouts(behavior, identity)]
            if blocks:
                unfragmented[key][behavior] = blocks
            masked_blocks = (
                blocks
                if mask is None
                else [_block(b) for b in document.bouts(behavior, identity, mask=mask)]
            )
            if masked_blocks:
                masked[key][behavior] = masked_blocks
    for section, blocks_by_identity in (("labels", masked), ("unfragmented_labels", unfragmented)):
        for key, by_behavior in document.unconverted_labels.get(section, {}).items():
            blocks_by_identity.setdefault(key, {}).update(copy.deepcopy(by_behavior))
    data: dict[str, Any] = {
        "version": 1,
        "file": document.video,
        "num_frames": document.num_frames,
        "labels": masked,
        "unfragmented_labels": unfragmented,
        "metadata": {"project": {}, "video": {}},
    }
    annotations = [
        annotation_to_v1(a)
        for a in sorted(document._annotations.values(), key=lambda a: (a.start, a.end, a.id))
    ]
    if annotations:
        data["annotations"] = annotations
    return data


def _block(bout: Any) -> dict[str, Any]:
    """Return a bout as a format 1 block."""
    return {"start": bout.start, "end": bout.end, "present": bout.value is LabelValue.BEHAVIOR}


def annotation_to_v1(annotation: TimelineAnnotation) -> dict[str, Any]:
    """Return a timeline annotation as a format 1 entry, with its extras at the top level.

    Extras named like a field of the entry are left out: they would replace it.
    """
    entry: dict[str, Any] = {
        key: value
        for key, value in (annotation.extras or {}).items()
        if key not in _V1_ANNOTATION_FIELDS
    }
    raw_identity = entry.pop("raw_identity", None)
    entry.update(
        {
            "start": annotation.start,
            "end": annotation.end,
            "tag": annotation.tag,
            "color": annotation.color,
        }
    )
    if annotation.description is not None:
        entry["description"] = annotation.description
    if annotation.identity is not None:
        entry["identity"] = annotation.identity
    elif raw_identity is not None:
        entry["identity"] = raw_identity
    entry["id"] = annotation.id
    return entry


_V1_LABEL_SECTIONS: Final = ("labels", "unfragmented_labels")


def pop_behavior_v1(document: dict[str, Any], behavior: str) -> dict[str, Any]:
    """Remove a behavior's blocks from a format 1 document and return them.

    Used to archive a behavior in a format 1 project, where both block lists are kept.

    Args:
        document: The format 1 document; edited in place.
        behavior: The behavior to remove.

    Returns:
        ``{"num_frames": n, section: {behavior: {identity: blocks}}}`` for both label
        sections, the form a format 1 project's behavior archive holds.
    """
    removed: dict[str, Any] = {"num_frames": document.get("num_frames")}
    for section in _V1_LABEL_SECTIONS:
        removed_section = removed.setdefault(section, {}).setdefault(behavior, {})
        for identity, identity_behaviors in (document.get(section) or {}).items():
            if behavior in identity_behaviors:
                removed_section[identity] = identity_behaviors.pop(behavior)
    return removed


def rename_behavior_v1(document: dict[str, Any], old_name: str, new_name: str) -> None:
    """Rename a behavior in both label sections of a format 1 document, in place.

    A document without ``old_name`` is left as it is, so a rename that stopped part way can
    be run again.

    Raises:
        KeyError: If the document has blocks under both names; it is then unchanged.
    """
    sections = [document.get(section) or {} for section in _V1_LABEL_SECTIONS]
    has_old = any(old_name in behaviors for section in sections for behaviors in section.values())
    if not has_old:
        return
    for section in sections:
        for identity, identity_behaviors in section.items():
            if new_name in identity_behaviors:
                raise KeyError(f"Behavior '{new_name}' already exists for identity '{identity}'")
    for section in sections:
        for identity_behaviors in section.values():
            if old_name in identity_behaviors:
                identity_behaviors[new_name] = identity_behaviors.pop(old_name)


def v1_labeler(document: Mapping[str, Any]) -> Editor:
    """Return the editor a format 1 document's labels convert to: its labeler, marked legacy."""
    labeler = document.get("labeler")
    user = labeler if is_valid_editor_name(labeler) else UNKNOWN_EDITOR.user
    return Editor(user, legacy=True)


def invalid_v1_identities(document: Mapping[str, Any]) -> list[str]:
    """Return the identity keys of a format 1 document's labels that are not identity indexes.

    ``from_v1`` drops the labels of such identities. A caller that must not lose them
    silently, such as a project merge, checks first.

    Args:
        document: The parsed format 1 document.

    Returns:
        The invalid identity keys, as written, in both label sections.
    """
    invalid: list[str] = []
    for section in _V1_LABEL_SECTIONS:
        for raw in document.get(section) or {}:
            if _parse_identity(raw) is None and str(raw) not in invalid:
                invalid.append(str(raw))
    return invalid


def invalid_v1_behaviors(document: Mapping[str, Any]) -> list[str]:
    """Return the behaviors of a format 1 document's labels that a label file cannot name.

    ``from_v1`` drops their labels, as it does those of :func:`invalid_v1_identities`.

    Args:
        document: The parsed format 1 document.

    Returns:
        The invalid behavior names in both label sections.
    """
    invalid: list[str] = []
    for section in _V1_LABEL_SECTIONS:
        for by_behavior in (document.get(section) or {}).values():
            for behavior in by_behavior or {}:
                if not is_valid_behavior_name(behavior) and behavior not in invalid:
                    invalid.append(behavior)
    return invalid


def v1_external_identities(document: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return a format 1 document's ``external_identities``, or None if it has none.

    Format 2 does not store them: they come from the pose file.
    """
    external = document.get("external_identities")
    return dict(external) if isinstance(external, Mapping) else None
