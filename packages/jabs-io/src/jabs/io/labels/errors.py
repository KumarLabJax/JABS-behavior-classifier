"""Exceptions raised by the label API and the stores that keep label documents.

:class:`AnnotationStoreError` is the base of every error a label store raises that is not a
disk failure. It is defined here, not in :mod:`jabs.io.annotations`, because that package
imports this one; :mod:`jabs.io.annotations` re-exports it.
"""

from __future__ import annotations


class AnnotationStoreError(RuntimeError):
    """Base of the label errors that are not disk failures.

    Code that reads or writes labels treats an ``OSError`` as a disk failure, so these
    errors deliberately do not derive from it.
    """


class AgentEditError(AnnotationStoreError):
    """Raised when an agent tries to change or delete something a person made."""


class LabelFormatError(ValueError):
    """Raised when a label file is not a valid label document.

    Attributes:
        line: The 1-based line number of the problem, or None if it is not tied to one line.
        source: The file or other source the text came from, if known.
    """

    def __init__(self, message: str, *, line: int | None = None, source: str | None = None):
        where = ""
        if source is not None:
            where = f"{source}"
            if line is not None:
                where += f", line {line}"
            where += ": "
        elif line is not None:
            where = f"line {line}: "
        super().__init__(f"{where}{message}")
        self.line = line
        self.source = source
