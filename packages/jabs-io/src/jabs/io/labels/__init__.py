"""Behavior labels with per-frame attribution (ADR 0004).

A video's labels are a :class:`LabelDocument`: for each behavior and identity, every frame
is unlabeled, behavior or not-behavior, and every labeled frame records its
:class:`Editor`, the person accountable for it and the agent if an AI set it for them. On
disk a document is a canonical JSON Lines file, ``jabs/labels/<video>.jsonl`` (label
format 2); format 1 files are read through :func:`from_v1`.

Every reader and writer of labels uses this package: the GUI, ``jabs-cli``, MCP servers,
the Hub client and JABS-postprocess. It needs no Qt and no pose file; callers pass
identity masks as arrays.
"""

from .codec import (
    FORMAT_VERSION,
    LABEL_FILE_SUFFIX,
    content_hash,
    decode_jsonl,
    encode_jsonl,
    is_format_2,
    read_labels,
    write_labels,
)
from .counts import (
    TrackLabelCounts,
    bout_counts,
    count_document,
    count_v1_blocks,
    count_v1_document,
)
from .document import LabelDocument, RemapCollision
from .errors import AgentEditError, AnnotationStoreError, LabelFormatError
from .filters import TRAINING_FILTER, AgentPolicy, LabelFilter
from .legacy import (
    MigrationReport,
    annotation_to_v1,
    from_v1,
    invalid_v1_behaviors,
    invalid_v1_identities,
    is_valid_v1_tag,
    pop_behavior_v1,
    rename_behavior_v1,
    to_v1,
    v1_external_identities,
    v1_labeler,
)
from .merge import (
    AnnotationMergeConflict,
    EditorMergeConflict,
    MergeConflict,
    MergeResult,
    PoseMergeConflict,
    merge3,
)
from .model import (
    ABSENT,
    AGENT_ENV_VAR,
    EDITOR_ENV_VAR,
    UNKNOWN_EDITOR,
    Bout,
    EditOp,
    Editor,
    EditResult,
    LabelEdit,
    LabelPatch,
    LabelRun,
    LabelValue,
    TimelineAnnotation,
    TrackKey,
    is_generated_annotation_id,
    resolve_editor_name,
    same_annotation,
)
from .names import (
    MAX_EDITOR_LENGTH,
    is_valid_agent_name,
    is_valid_behavior_name,
    is_valid_editor_name,
    is_valid_user_id,
)
from .preferences import read_labeler_name, write_labeler_name
from .provenance import LabelProvenance, LabelSource, label_source
from .query import (
    Table,
    annotations_table,
    attribution_summary,
    iter_documents,
    iter_runs,
    runs_table,
    summarize_document,
)
from .track import AttributedTrack, EditorTable

__all__ = [
    "ABSENT",
    "AGENT_ENV_VAR",
    "EDITOR_ENV_VAR",
    "FORMAT_VERSION",
    "LABEL_FILE_SUFFIX",
    "MAX_EDITOR_LENGTH",
    "TRAINING_FILTER",
    "UNKNOWN_EDITOR",
    "AgentEditError",
    "AgentPolicy",
    "AnnotationMergeConflict",
    "AnnotationStoreError",
    "AttributedTrack",
    "Bout",
    "EditOp",
    "EditResult",
    "Editor",
    "EditorMergeConflict",
    "EditorTable",
    "LabelDocument",
    "LabelEdit",
    "LabelFilter",
    "LabelFormatError",
    "LabelPatch",
    "LabelProvenance",
    "LabelRun",
    "LabelSource",
    "LabelValue",
    "MergeConflict",
    "MergeResult",
    "MigrationReport",
    "PoseMergeConflict",
    "RemapCollision",
    "Table",
    "TimelineAnnotation",
    "TrackKey",
    "TrackLabelCounts",
    "annotation_to_v1",
    "annotations_table",
    "attribution_summary",
    "bout_counts",
    "content_hash",
    "count_document",
    "count_v1_blocks",
    "count_v1_document",
    "decode_jsonl",
    "encode_jsonl",
    "from_v1",
    "invalid_v1_behaviors",
    "invalid_v1_identities",
    "is_format_2",
    "is_generated_annotation_id",
    "is_valid_agent_name",
    "is_valid_behavior_name",
    "is_valid_editor_name",
    "is_valid_user_id",
    "is_valid_v1_tag",
    "iter_documents",
    "iter_runs",
    "label_source",
    "merge3",
    "pop_behavior_v1",
    "read_labeler_name",
    "read_labels",
    "rename_behavior_v1",
    "resolve_editor_name",
    "runs_table",
    "same_annotation",
    "summarize_document",
    "to_v1",
    "v1_external_identities",
    "v1_labeler",
    "write_labeler_name",
    "write_labels",
]
