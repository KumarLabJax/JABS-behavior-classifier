"""Where labels came from, counted for training: people, confirmed proposals, AI, and legacy.

Labels must never be left out of training silently. Wherever JABS trains, it reports how
many frames and bouts people labeled, how many people confirmed from an agent's proposal,
how many are unconfirmed AI labels, and how many are legacy labels converted from format
1, and how many of each the label filter let through. The same record is saved with the
classifier and in training exports.
"""

from __future__ import annotations

import enum
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .document import LabelDocument
from .filters import LabelFilter
from .model import Editor


class LabelSource(enum.StrEnum):
    """Where a label came from."""

    PERSON = "person"
    """A person labeled the frames."""

    CONFIRMED = "confirmed"
    """A person confirmed an agent's proposal."""

    AI = "ai"
    """An agent proposed the label and no person has confirmed it."""

    LEGACY = "legacy"
    """Converted from label format 1; whether a person or an AI made it is unknown."""


def label_source(editor: Editor) -> LabelSource:
    """Return where a label set by an editor came from."""
    if editor.legacy:
        return LabelSource.LEGACY
    if editor.is_agent:
        return LabelSource.AI
    if editor.proposed_by is not None:
        return LabelSource.CONFIRMED
    return LabelSource.PERSON


def _zeros() -> dict[LabelSource, int]:
    """Return a count of zero for every source."""
    return dict.fromkeys(LabelSource, 0)


@dataclass
class LabelProvenance:
    """Labeled frames and bouts by source, in all and as used by a label filter.

    A bout counts toward every source with frames in it, so the bout counts of the
    sources can sum to more than the number of bouts.

    Attributes:
        label_filter: The filter that decided which labels were used.
        frames: Labeled frames per source.
        bouts: Bouts per source.
        used_frames: Frames per source that the filter accepted.
        used_bouts: Bouts per source after the filter was applied.
    """

    label_filter: LabelFilter = field(default_factory=LabelFilter)
    frames: dict[LabelSource, int] = field(default_factory=_zeros)
    bouts: dict[LabelSource, int] = field(default_factory=_zeros)
    used_frames: dict[LabelSource, int] = field(default_factory=_zeros)
    used_bouts: dict[LabelSource, int] = field(default_factory=_zeros)

    def add(self, document: LabelDocument, behaviors: Iterable[str] | None = None) -> None:
        """Count one document's labels.

        Args:
            document: The labels.
            behaviors: Only these behaviors, or None for every behavior.
        """
        wanted = None if behaviors is None else set(behaviors)
        for run in document.runs():
            if wanted is None or run.behavior in wanted:
                source = label_source(run.editor)
                self.frames[source] += run.length
                if self.label_filter.accepts(run.editor):
                    self.used_frames[source] += run.length
        for counts, label_filter in ((self.bouts, None), (self.used_bouts, self.label_filter)):
            for bout in document.bouts(label_filter=label_filter):
                if wanted is None or bout.behavior in wanted:
                    for source in {label_source(e) for e in bout.editors}:
                        counts[source] += 1

    @property
    def left_out_frames(self) -> int:
        """Labeled frames the filter left out."""
        return sum(self.frames.values()) - sum(self.used_frames.values())

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON-ready dict."""
        return {
            "label_filter": self.label_filter.to_dict(),
            "frames": {s.value: n for s, n in self.frames.items()},
            "bouts": {s.value: n for s, n in self.bouts.items()},
            "used_frames": {s.value: n for s, n in self.used_frames.items()},
            "used_bouts": {s.value: n for s, n in self.used_bouts.items()},
        }

    def to_json(self) -> str:
        """Return the record as compact JSON, for a file attribute."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LabelProvenance:
        """Read a record :meth:`to_dict` wrote."""

        def counts(name: str) -> dict[LabelSource, int]:
            raw = data.get(name) or {}
            return {s: int(raw.get(s.value, 0)) for s in LabelSource}

        return cls(
            LabelFilter.from_dict(data.get("label_filter") or {}),
            counts("frames"),
            counts("bouts"),
            counts("used_frames"),
            counts("used_bouts"),
        )

    def describe(self) -> list[str]:
        """Describe the counts in a few lines, as training prints them."""
        names = {
            LabelSource.PERSON: "labeled by people",
            LabelSource.CONFIRMED: "confirmed by people from AI proposals",
            LabelSource.AI: "unconfirmed AI labels",
            LabelSource.LEGACY: "legacy (format 1, author unknown)",
        }
        lines = [f"Labels used: {self.label_filter.describe()}"]
        for source in LabelSource:
            if not self.frames[source]:
                continue
            used = self.used_frames[source]
            total = self.frames[source]
            state = "used" if used == total else ("left out" if used == 0 else f"{used:,} used")
            lines.append(
                f"  {names[source]}: {total:,} frames in {self.bouts[source]:,} bouts ({state})"
            )
        return lines
