"""Label format 2: canonical JSON Lines, with validation.

A file is a header line, then one line per run of frames that share a label and an
editor, then one line per timeline annotation:

.. code-block:: text

    {"jabs_labels":2,"video":"video1.mp4","num_frames":108150,"pose":"points-blake2b:..."}
    {"behavior":"grooming","identity":0,"start":4048,"end":4600,"present":true,"editor":"gbeane"}
    {"annotation":"0b6c...","start":10,"end":20,"tag":"odd","color":"#FF0000","editor":"gbeane"}

The writer produces exactly one byte sequence for a given document: runs sorted by
``(behavior, identity, start)`` with behavior compared by code point, then annotations
sorted by ``(start, end, id)``; each line written with
``json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))``, keys in
the documented order, optional keys omitted, keys inside ``extras`` sorted at every level,
and the header's ``editors`` map sorted and cut down to the editor names the file uses.
Readers accept any valid file, canonical or not, and reject anything else with a
:class:`~jabs.io.labels.errors.LabelFormatError` naming the line.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from jabs.io._atomic import replace_file

from .document import LabelDocument
from .errors import LabelFormatError
from .legacy import from_v1
from .model import Editor, LabelRun, LabelValue, TimelineAnnotation
from .names import (
    POSE_HASH_RE,
    is_valid_agent_name,
    is_valid_behavior_name,
    is_valid_editor_name,
    is_valid_user_id,
)
from .track import AttributedTrack

logger = logging.getLogger(__name__)

FORMAT_VERSION: Final = 2
"""The label format this module reads and writes."""

SUPPORTED_VERSIONS: Final = frozenset({2})
"""The ``jabs_labels`` values this release reads."""

LABEL_FILE_SUFFIX: Final = ".jsonl"
"""The suffix of a label file in format 2."""

# a JSON escape that can stand for half of a UTF-16 surrogate pair
_SURROGATE_ESCAPE_RE: Final = re.compile(r"\\u[dD][89a-fA-F]")
_HEADER_KEYS: Final = ("jabs_labels", "video", "num_frames", "pose", "migrated_from", "editors")
_RUN_KEYS: Final = (
    "behavior",
    "identity",
    "start",
    "end",
    "present",
    "cleared",
    "editor",
    "agent",
    "proposed_by",
    "legacy",
)
_ANNOTATION_KEYS: Final = (
    "annotation",
    "start",
    "end",
    "identity",
    "tag",
    "color",
    "description",
    "extras",
    "editor",
    "agent",
    "proposed_by",
    "legacy",
)


# ---- encoding ---------------------------------------------------------------------


def _dumps(record: Mapping[str, Any]) -> str:
    """Serialize one record as one canonical line, without the newline."""
    return json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _attribution(record: dict[str, Any], editor: Editor) -> dict[str, Any]:
    """Add an editor's keys to a record, in the documented order."""
    record["editor"] = editor.user
    if editor.agent is not None:
        record["agent"] = editor.agent
    if editor.proposed_by is not None:
        record["proposed_by"] = editor.proposed_by
    if editor.legacy:
        record["legacy"] = True
    return record


def header_record(document: LabelDocument) -> dict[str, Any]:
    """Return the header of a document as a record, in the documented key order."""
    record: dict[str, Any] = {
        "jabs_labels": FORMAT_VERSION,
        "video": document.video,
        "num_frames": document.num_frames,
    }
    if document.pose is not None:
        record["pose"] = document.pose
    if document.migrated_from is not None:
        record["migrated_from"] = document.migrated_from
    editor_ids = document.editor_ids
    if editor_ids:
        record["editors"] = editor_ids
    return record


def run_record(run: LabelRun) -> dict[str, Any]:
    """Return a run as a record, in the documented key order."""
    record: dict[str, Any] = {
        "behavior": run.behavior,
        "identity": run.identity,
        "start": run.start,
        "end": run.end,
    }
    if run.value is LabelValue.NONE:
        record["cleared"] = True
    else:
        record["present"] = run.value is LabelValue.BEHAVIOR
    return _attribution(record, run.editor)


def annotation_record(annotation: TimelineAnnotation) -> dict[str, Any]:
    """Return a timeline annotation as a record, in the documented key order."""
    record: dict[str, Any] = {
        "annotation": annotation.id,
        "start": annotation.start,
        "end": annotation.end,
    }
    if annotation.identity is not None:
        record["identity"] = annotation.identity
    record["tag"] = annotation.tag
    record["color"] = annotation.color
    if annotation.description is not None:
        record["description"] = annotation.description
    if annotation.extras:
        record["extras"] = _sorted_keys(annotation.extras)
    return _attribution(record, annotation.editor)


def _sorted_keys(value: Any) -> Any:
    """Return a JSON value with the keys of every object sorted by code point."""
    if isinstance(value, Mapping):
        return {key: _sorted_keys(value[key]) for key in sorted(value)}
    if isinstance(value, list | tuple):
        return [_sorted_keys(item) for item in value]
    return value


def _track_lines(track: AttributedTrack) -> list[str]:
    """Return a track's encoded lines, from its cache when no edit has dropped it."""
    if track._encoded is None:
        track._encoded = [_dumps(run_record(run)) for run in track.runs(include_cleared=True)]
    return track._encoded


def encode_jsonl(document: LabelDocument) -> str:
    """Encode a document as a canonical format 2 file.

    Each track's lines are cached until the track changes, so a save after one edit
    encodes only the track that was edited.

    Args:
        document: The document.

    Returns:
        The file's text, ending with a newline.
    """
    lines = [_dumps(header_record(document))]
    for track in document.tracks():
        lines.extend(_track_lines(track))
    lines.extend(_dumps(annotation_record(a)) for a in document.annotations())
    return "\n".join(lines) + "\n"


def content_hash(text: str | bytes) -> str:
    """Return the SHA-256 hex digest of a label file's bytes: the local store's version token."""
    data = text.encode("utf-8") if isinstance(text, str) else text
    return hashlib.sha256(data).hexdigest()


def document_to_dict(document: LabelDocument) -> dict[str, Any]:
    """Return the Hub document form: the header's keys plus ``runs`` and ``annotations``."""
    data = header_record(document)
    data["runs"] = [run_record(run) for run in document.runs(include_cleared=True)]
    data["annotations"] = [annotation_record(a) for a in document.annotations()]
    return data


# ---- decoding ---------------------------------------------------------------------


def _reject_constant(name: str) -> Any:
    """Refuse NaN and the infinities, which JSON does not have."""
    raise ValueError(f"{name} is not a valid JSON number")


def _parse_float(text: str) -> float:
    """Parse a JSON number, refusing one too large to be finite."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} is not a finite number")
    return value


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build an object, refusing a key that appears twice."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _loads(text: str) -> Any:
    """Parse strict JSON: no NaN, no infinities, no duplicate keys."""
    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_parse_float,
        object_pairs_hook=_no_duplicate_keys,
    )


class _Reader:
    """Validate records and build a document from them, reporting problems by line."""

    def __init__(self, source: str | None, exclusive: bool) -> None:
        self._source = source
        self._exclusive = exclusive
        self._document: LabelDocument | None = None
        self._spans: dict[tuple[str, int], list[tuple[int, int, int | None]]] = {}
        self._annotation_lines: dict[str, int | None] = {}

    def error(self, message: str, line: int | None) -> LabelFormatError:
        """Return a format error for a line."""
        return LabelFormatError(message, line=line, source=self._source)

    @property
    def document(self) -> LabelDocument:
        """The document built so far."""
        assert self._document is not None
        return self._document

    def header(self, record: Any, line: int | None) -> None:
        """Read the header record."""
        if not isinstance(record, dict) or "jabs_labels" not in record:
            raise self.error("the first line is not a label file header", line)
        version = record["jabs_labels"]
        if not _is_int(version):
            raise self.error(f"jabs_labels must be an integer, not {version!r}", line)
        if version > max(SUPPORTED_VERSIONS):
            raise self.error(
                f"the labels are in format {version}, which is newer than this version of "
                "JABS can read; update JABS",
                line,
            )
        if version not in SUPPORTED_VERSIONS:
            raise self.error(f"unsupported label format {version}", line)
        self._check_keys(record, _HEADER_KEYS, "header", line)
        video = record.get("video")
        if not isinstance(video, str) or not video:
            raise self.error(f"video must be a non-empty string, not {video!r}", line)
        num_frames = record.get("num_frames")
        if not _is_int(num_frames) or num_frames < 0:
            raise self.error(
                f"num_frames must be a non-negative integer, not {num_frames!r}", line
            )
        pose = record.get("pose")
        if pose is not None and (not isinstance(pose, str) or not POSE_HASH_RE.fullmatch(pose)):
            raise self.error(
                f"pose must be 'points-blake2b:' and 64 hex digits, not {pose!r}", line
            )
        if "pose" in record and pose is None:
            raise self.error("pose must be omitted rather than null", line)
        migrated_from = record.get("migrated_from")
        if "migrated_from" in record and not _is_migration_record(migrated_from):
            raise self.error(
                'migrated_from must be {"version":1,"labeler":<string or null>}', line
            )
        editor_ids = record.get("editors", {})
        if not _is_editor_ids(editor_ids):
            raise self.error(
                "editors must map editor names to Hub user IDs, which are lowercase UUIDs",
                line,
            )
        self._document = LabelDocument(
            video,
            num_frames,
            exclusive=self._exclusive,
            pose=pose,
            migrated_from=migrated_from,
            editor_ids=editor_ids,
        )

    def record(self, record: Any, line: int | None) -> None:
        """Read a run or annotation record."""
        if not isinstance(record, dict):
            raise self.error("a line must be a JSON object", line)
        is_run = "behavior" in record
        is_annotation = "annotation" in record
        if is_run == is_annotation:
            raise self.error("unrecognized record: neither a run nor an annotation", line)
        if is_run:
            self.run(record, line)
        else:
            self.annotation(record, line)

    def run(self, record: dict[str, Any], line: int | None) -> None:
        """Read a run record."""
        self._check_keys(record, _RUN_KEYS, "run", line)
        behavior = record["behavior"]
        if not is_valid_behavior_name(behavior):
            raise self.error(
                f"behavior must be a non-empty string without control characters, not "
                f"{behavior!r}",
                line,
            )
        identity = self._int(record, "identity", line)
        if identity < 0:
            raise self.error(f"identity must not be negative: {identity}", line)
        start, end = self._frames(record, line)
        has_present = "present" in record
        has_cleared = "cleared" in record
        if has_present == has_cleared:
            raise self.error("a run must have exactly one of present and cleared", line)
        if has_present:
            present = record["present"]
            if not isinstance(present, bool):
                raise self.error(f"present must be true or false, not {present!r}", line)
            value = LabelValue.BEHAVIOR if present else LabelValue.NOT_BEHAVIOR
        else:
            if record["cleared"] is not True:
                raise self.error(f"cleared must be true, not {record['cleared']!r}", line)
            value = LabelValue.NONE
            if "proposed_by" in record:
                raise self.error("a cleared run cannot have proposed_by", line)
            if "legacy" in record:
                raise self.error("a cleared run cannot be legacy", line)
        editor = self._editor(record, line)
        key = (behavior, identity)
        if self.document._frames_taken(behavior, identity, start, end):
            other = next(
                (
                    other_line
                    for s, e, other_line in self._spans.get(key, [])
                    if s <= end and start <= e
                ),
                None,
            )
            where = f" (line {other})" if other is not None else ""
            raise self.error(
                f"run {behavior!r} identity {identity} frames {start}-{end} overlaps another "
                f"run of the same track{where}",
                line,
            )
        self._spans.setdefault(key, []).append((start, end, line))
        self.document._load_run(behavior, identity, start, end, value, editor)

    def annotation(self, record: dict[str, Any], line: int | None) -> None:
        """Read a timeline annotation record."""
        self._check_keys(record, _ANNOTATION_KEYS, "annotation", line)
        annotation_id = record["annotation"]
        if not isinstance(annotation_id, str) or not annotation_id:
            raise self.error(f"annotation id must be a non-empty string: {annotation_id!r}", line)
        if annotation_id in self._annotation_lines:
            other = self._annotation_lines[annotation_id]
            where = f" (also line {other})" if other is not None else ""
            raise self.error(f"duplicate annotation id {annotation_id!r}{where}", line)
        start, end = self._frames(record, line)
        identity = None
        if "identity" in record:
            identity = self._int(record, "identity", line)
            if identity < 0:
                raise self.error(f"identity must not be negative: {identity}", line)
        for name in ("tag", "color"):
            if name not in record:
                raise self.error(f"annotation is missing {name!r}", line)
        tag = record["tag"]
        if not isinstance(tag, str) or not tag:
            raise self.error(f"tag must be a non-empty string, not {tag!r}", line)
        color = record["color"]
        if not isinstance(color, str):
            raise self.error(f"color must be a string, not {color!r}", line)
        description = record.get("description")
        if "description" in record and not isinstance(description, str):
            raise self.error(f"description must be a string, not {description!r}", line)
        extras = record.get("extras")
        if "extras" in record and not isinstance(extras, dict):
            raise self.error(f"extras must be an object, not {extras!r}", line)
        editor = self._editor(record, line)
        self._annotation_lines[annotation_id] = line
        self.document._load_annotation(
            TimelineAnnotation(
                id=annotation_id,
                start=start,
                end=end,
                tag=tag,
                color=color,
                identity=identity,
                description=description,
                extras=extras or None,
                editor=editor,
            )
        )

    def _check_keys(
        self, record: Mapping[str, Any], allowed: tuple[str, ...], kind: str, line: int | None
    ) -> None:
        """Refuse keys a record of this kind does not have."""
        unknown = [key for key in record if key not in allowed]
        if unknown:
            raise self.error(
                f"unknown {kind} key(s) {', '.join(map(repr, unknown))}; a newer version of "
                "JABS may have written this file",
                line,
            )

    def _int(self, record: Mapping[str, Any], name: str, line: int | None) -> int:
        """Return a required integer key."""
        if name not in record:
            raise self.error(f"missing {name!r}", line)
        value = record[name]
        if not _is_int(value):
            raise self.error(f"{name} must be an integer, not {value!r}", line)
        return value

    def _frames(self, record: Mapping[str, Any], line: int | None) -> tuple[int, int]:
        """Return a record's frame range, checked against the video."""
        start = self._int(record, "start", line)
        end = self._int(record, "end", line)
        num_frames = self.document.num_frames
        if not 0 <= start <= end < num_frames:
            raise self.error(
                f"frames {start}-{end} are not a valid range in a video of {num_frames} frames",
                line,
            )
        return start, end

    def _editor(self, record: Mapping[str, Any], line: int | None) -> Editor:
        """Return a record's attribution."""
        if "editor" not in record:
            raise self.error("missing 'editor'", line)
        user = record["editor"]
        if not is_valid_editor_name(user):
            raise self.error(f"invalid editor: {user!r}", line)
        agent = record.get("agent")
        if "agent" in record and not is_valid_agent_name(agent):
            raise self.error(f"invalid agent: {agent!r}", line)
        proposed_by = record.get("proposed_by")
        if "proposed_by" in record:
            if not is_valid_agent_name(proposed_by):
                raise self.error(f"invalid proposed_by: {proposed_by!r}", line)
            if agent is not None:
                raise self.error("proposed_by cannot appear beside agent", line)
        legacy = record.get("legacy", False)
        if "legacy" in record and legacy is not True:
            raise self.error(f"legacy must be true or omitted, not {legacy!r}", line)
        return Editor(user, agent=agent, proposed_by=proposed_by, legacy=legacy)


def decode_jsonl(
    text: str, *, source: str | None = None, exclusive: bool = False
) -> LabelDocument:
    """Decode a format 2 file.

    Non-canonical but valid input is accepted: runs that could be joined, lines out of
    order, CRLF line endings and a missing final newline. A clean git merge can produce
    these, and the next save makes the file canonical again.

    Args:
        text: The file's text.
        source: The file's name or path, for error messages.
        exclusive: Whether the project is multi-class.

    Returns:
        The document.

    Raises:
        LabelFormatError: If the text is not a valid format 2 file.
    """
    if text.startswith("\ufeff"):
        text = text[1:]
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    reader = _Reader(source, exclusive)
    if not lines:
        raise reader.error("the file is empty: there is no header", 1)
    for number, raw in enumerate(lines, start=1):
        line = raw[:-1] if raw.endswith("\r") else raw
        if not line.strip():
            raise reader.error("blank line", number)
        try:
            record = _loads(line)
        except ValueError as e:
            raise reader.error(f"not valid JSON: {e}", number) from None
        if _SURROGATE_ESCAPE_RE.search(line) and _holds_lone_surrogate(record):
            raise reader.error(_LONE_SURROGATE, number)
        if number == 1:
            reader.header(record, number)
        else:
            reader.record(record, number)
    return reader.document


def document_from_dict(data: Mapping[str, Any], *, exclusive: bool = False) -> LabelDocument:
    """Read the Hub document form.

    Args:
        data: The document, as :func:`document_to_dict` writes it.
        exclusive: Whether the project is multi-class.

    Raises:
        LabelFormatError: If the document is invalid.
    """
    reader = _Reader("Hub document", exclusive)
    if not isinstance(data, Mapping):
        raise reader.error("a label document must be a JSON object", None)
    if _holds_lone_surrogate(data):
        raise reader.error(_LONE_SURROGATE, None)
    header = {key: value for key, value in data.items() if key not in ("runs", "annotations")}
    reader.header(header, None)
    for name in ("runs", "annotations"):
        records = data.get(name, [])
        if not isinstance(records, list):
            raise reader.error(f"{name} must be a list", None)
        for record in records:
            if name == "runs" and (not isinstance(record, dict) or "behavior" not in record):
                raise reader.error(f"every entry of runs must be a run: {record!r}", None)
            if name == "annotations" and (
                not isinstance(record, dict) or "annotation" not in record
            ):
                raise reader.error(
                    f"every entry of annotations must be an annotation: {record!r}", None
                )
            reader.record(record, None)
    return reader.document


def is_format_2(text: str) -> bool:
    """Return whether text starts with a format 2 header, without validating the rest."""
    if text.startswith("\ufeff"):
        text = text[1:]
    first = text.split("\n", 1)[0].rstrip("\r")
    try:
        record = _loads(first)
    except ValueError:
        return False
    return isinstance(record, dict) and "jabs_labels" in record


def read_labels(path: Path, *, exclusive: bool = False) -> LabelDocument:
    """Read a label file in format 2, or in format 1 through ``from_v1``.

    The format is told apart by content, not by name.

    Args:
        path: The file.
        exclusive: Whether the project is multi-class.

    Returns:
        The document. A format 1 file's labels are marked legacy.

    Raises:
        FileNotFoundError: If there is no file.
        LabelFormatError: If the file is in neither format, or is not UTF-8 text.
        OSError: If the file cannot be read.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise LabelFormatError(f"not UTF-8 text: {e}", source=str(path)) from None
    if is_format_2(text):
        return decode_jsonl(text, source=str(path), exclusive=exclusive)
    try:
        # not _loads, whose rules are format 2's: JABS always wrote format 1 with Python's
        # json, which accepts NaN, and from_v1 leaves out a field that holds it
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict) and _looks_like_v1(data):
        try:
            document, _report = from_v1(data, exclusive=exclusive)
        except (KeyError, TypeError, ValueError) as e:
            raise LabelFormatError(f"invalid format 1 label file: {e}", source=str(path)) from e
        return document
    raise LabelFormatError("not a JABS label file in format 1 or 2", source=str(path))


def _looks_like_v1(data: Mapping[str, Any]) -> bool:
    """Return whether a parsed object is a format 1 label document."""
    return data.get("version", 1) == 1 and "num_frames" in data and "file" in data


def write_labels(path: Path, document: LabelDocument) -> str:
    """Write a document as a canonical format 2 file, atomically.

    The text goes to a temporary file unique to this write, which then replaces ``path``,
    so a reader never sees a half-written file. Missing parent directories are created.

    Args:
        path: The file.
        document: The document.

    Returns:
        The SHA-256 of the bytes written.

    Raises:
        OSError: If the file cannot be written.
    """
    data = encode_jsonl(document).encode("utf-8")
    write_bytes_atomic(Path(path), data)
    return content_hash(data)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write bytes to a unique sibling temporary file, then rename it over ``path``.

    Args:
        path: The file.
        data: The bytes.

    Raises:
        OSError: If the file cannot be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(data)
        replace_file(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _is_int(value: object) -> bool:
    """Return True for an int that is not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


_LONE_SURROGATE: Final = "a string holds a lone UTF-16 surrogate, which a UTF-8 file cannot store"


def _holds_lone_surrogate(value: object) -> bool:
    """Return whether a JSON value holds a string that UTF-8 cannot encode."""
    try:
        json.dumps(value, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        return True
    except (TypeError, ValueError):
        return False
    return False


def _is_editor_ids(value: object) -> bool:
    """Return whether a value is a valid ``editors`` header value."""
    return isinstance(value, dict) and all(
        is_valid_editor_name(name) and is_valid_user_id(user_id) for name, user_id in value.items()
    )


def _is_migration_record(value: object) -> bool:
    """Return whether a value is a valid ``migrated_from`` header value."""
    return (
        isinstance(value, dict)
        and set(value) == {"version", "labeler"}
        and _is_int(value["version"])
        and value["version"] == 1
        and (value["labeler"] is None or isinstance(value["labeler"], str))
    )
