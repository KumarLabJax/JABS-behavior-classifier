"""Nothing outside jabs.io reads label files by path or looks inside a format 1 document.

ADR 0004, Migration step 0: every reader and writer of labels goes through the label store
and ``LabelDocument``, so that a project can move to label format 2 (and to other stores)
without code that silently reads nothing. This test scans the app package for the ways
code used to reach the files and the format 1 dict, and fails on any it finds.

A format 1 project still saves its labels as the format 1 dict, through the store's
dict-level methods, until it migrates. The few places that do so are listed in
``_ALLOWED`` with the reason.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "src" / "jabs"

# pattern -> what it means
_FORBIDDEN: dict[str, str] = {
    r"unfragmented_labels": "a key of the format 1 document",
    r"\[\s*[\"']external_identities[\"']\s*\]|get\(\s*[\"']external_identities[\"']": (
        "a key of the format 1 document"
    ),
    r"\bread_document\(": "reading a format 1 file by path",
    r"\bwrite_document\(": "writing a format 1 file by path",
    r"\.load_document\(": "the format 1 dict-level store read",
    r"\.save_document\(": "the format 1 dict-level store write",
    r"\bload_annotations\(": "the removed VideoManager.load_annotations",
    r"[\"']jabs[\"']\s*/\s*[\"']annotations[\"']|jabs/annotations/": (
        "building a path into jabs/annotations"
    ),
    r"\.with_suffix\(\s*[\"']\.json[\"']\s*\)": "building a format 1 label file name",
}

# (path relative to src/jabs, pattern) pairs that are allowed, with why
_ALLOWED: dict[tuple[str, str], str] = {
    ("project/project.py", r"\.load_document\("): "format 1 counts, archive and rename",
    ("project/project.py", r"\.save_document\("): "format 1 saves",
    ("project/project_merge.py", r"\.load_document\("): "format 1 identity checks",
    ("project/project_merge.py", r"\.save_document\("): "format 1 merge without a pose",
    ("scripts/cli/update_pose.py", r"\.load_document\("): "format 1 copy between stores",
    ("scripts/cli/update_pose.py", r"\.save_document\("): "format 1 copy between stores",
    (
        "project/project_merge.py",
        r"\[\s*[\"']external_identities[\"']\s*\]|get\(\s*[\"']external_identities[\"']",
    ): "format 1 merge without a pose keeps the files' external identities",
}

# whole files that write the format 1 document, which a format 1 project saves until it
# migrates: VideoLabels.as_dict builds it with the pose's identity masks
_FORMAT_1_WRITERS: frozenset[str] = frozenset({"project/video_labels.py"})

# whole files that are not label readers at all
_SKIPPED_FILES: frozenset[str] = frozenset(
    {
        # prediction and pose files, not label files
        "project/prediction_manager.py",
    }
)


def _sources() -> list[Path]:
    """Return the app package's Python files."""
    return sorted(p for p in _SRC.rglob("*.py") if "__pycache__" not in p.parts)


def _findings() -> list[str]:
    """Return every forbidden use, as ``path:line: what``."""
    found: list[str] = []
    for path in _sources():
        relative = path.relative_to(_SRC).as_posix()
        if relative in _SKIPPED_FILES or relative in _FORMAT_1_WRITERS:
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for pattern, meaning in _FORBIDDEN.items():
            if (relative, pattern) in _ALLOWED:
                continue
            regex = re.compile(pattern)
            for number, line in enumerate(lines, start=1):
                code = line.split("#", 1)[0]
                if regex.search(code):
                    found.append(f"{relative}:{number}: {meaning}: {line.strip()}")
    return found


def test_no_code_outside_jabs_io_reads_label_files_directly() -> None:
    """Every label read and write goes through the store and LabelDocument."""
    found = _findings()
    if found:
        pytest.fail("Label files reached directly:\n" + "\n".join(found))
