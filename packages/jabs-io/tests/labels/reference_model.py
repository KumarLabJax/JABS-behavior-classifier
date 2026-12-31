"""ADR 0004's rules for one video's labels, written as simply as possible.

One dictionary entry per frame, and one loop per rule, taken from the text of the ADR and not
from ``jabs.io.labels``. ``test_against_reference.py`` runs the same random edits through both.
Where they differ, one of them breaks the ADR.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from jabs.core.enums import MergeStrategy
from jabs.io.labels import Editor, LabelDocument, LabelValue

NONE, NOT, YES = LabelValue.NONE, LabelValue.NOT_BEHAVIOR, LabelValue.BEHAVIOR

Track = tuple[str, int]
Cell = tuple[LabelValue, Editor]
"""What a frame holds: a label, or NONE for a cleared frame. A frame never labeled has none."""


def is_label(cell: Cell | None) -> bool:
    """Return whether a frame is labeled: cleared ones and those never labeled are not."""
    return cell is not None and cell[0] != NONE


def is_persons(cell: Cell | None) -> bool:
    """Return whether a person labeled a frame. Legacy labels count, as they may be."""
    return is_label(cell) and cell[1].agent is None


@dataclass
class Model:
    """One video's labels: a cell for each frame of each track that ever had a label."""

    num_frames: int
    exclusive: bool = False
    cells: dict[Track, dict[int, Cell]] = field(default_factory=dict)

    def copy(self) -> Model:
        """Return a deep copy."""
        return copy.deepcopy(self)

    def get(self, behavior: str, identity: int, frame: int) -> Cell | None:
        """Return what a frame holds."""
        return self.cells.get((behavior, identity), {}).get(frame)

    def put(self, behavior: str, identity: int, frame: int, cell: Cell | None) -> None:
        """Change what a frame holds."""
        track = self.cells.setdefault((behavior, identity), {})
        if cell is None:
            track.pop(frame, None)
        else:
            track[frame] = cell
        if not track:
            del self.cells[behavior, identity]

    def behaviors(self) -> list[str]:
        """Return every behavior that holds something."""
        return sorted({behavior for behavior, _identity in self.cells})

    def _others(self, behavior: str) -> list[str]:
        return [b for b in self.behaviors() if b != behavior]

    def _protected(self, behavior: str, identity: int, frame: int, editor: Editor) -> bool:
        """An agent skips frames a person labeled; if exclusive, with any behavior."""
        if editor.agent is None:
            return False
        behaviors = [behavior, *(self._others(behavior) if self.exclusive else [])]
        return any(is_persons(self.get(b, identity, frame)) for b in behaviors)

    # ---- edits --------------------------------------------------------------------------

    def set_label(
        self,
        behavior: str,
        identity: int,
        frames: Iterable[int],
        value: LabelValue,
        editor: Editor,
        overwrite_human: bool = False,
    ) -> None:
        """A person's write re-stamps every frame, an agent's only those whose value changes."""
        for frame in frames:
            old = self.get(behavior, identity, frame)
            if not overwrite_human and self._protected(behavior, identity, frame, editor):
                continue
            keeps_value = old is not None and old[0] == value
            if not (editor.agent is not None and keeps_value):
                proposer = (old[1].agent or old[1].proposed_by) if keeps_value else None
                stamp = Editor(editor.user, agent=editor.agent)
                if editor.agent is None and proposer:
                    stamp = Editor(editor.user, proposed_by=proposer)
                self.put(behavior, identity, frame, (value, stamp))
            if self.exclusive and value == YES:
                for other in self._others(behavior):
                    self.put(other, identity, frame, None)

    def clear(
        self,
        behavior: str,
        identity: int,
        frames: Iterable[int],
        editor: Editor,
        overwrite_human: bool = False,
    ) -> None:
        """Removing a label leaves a marker. Clearing an unlabeled frame changes nothing."""
        for frame in frames:
            old = self.get(behavior, identity, frame)
            if not is_label(old) or (
                is_persons(old) and editor.agent is not None and not overwrite_human
            ):
                continue
            if (
                self.exclusive
                and not overwrite_human
                and self._protected(behavior, identity, frame, editor)
            ):
                continue
            self.put(behavior, identity, frame, (NONE, Editor(editor.user, agent=editor.agent)))
            if self.exclusive:
                self._drop_markers(identity, frame, keep=behavior)

    def _drop_markers(self, identity: int, frame: int, keep: str) -> None:
        """One marker per frame of an identity in an exclusive document."""
        for other in self._others(keep):
            cell = self.get(other, identity, frame)
            if cell is not None and not is_label(cell):
                self.put(other, identity, frame, None)

    def confirm(self, behavior: str, identity: int, frames: Iterable[int], editor: Editor) -> None:
        """Re-stamp labels as a person's, naming the agent that proposed them."""
        for frame in frames:
            old = self.get(behavior, identity, frame)
            if is_label(old):
                proposer = old[1].agent or old[1].proposed_by
                self.put(
                    behavior, identity, frame, (old[0], Editor(editor.user, proposed_by=proposer))
                )

    def remove_where(self, accepts: Callable[[Editor], bool], editor: Editor) -> None:
        """Clear every labeled frame whose editor a filter selects."""
        selected = [
            (behavior, identity, frame)
            for (behavior, identity), track in self.cells.items()
            for frame, cell in track.items()
            if is_label(cell) and accepts(cell[1])
        ]
        for behavior, identity, frame in selected:
            self.clear(behavior, identity, [frame], editor)

    def reassign(self, old: str, new: str) -> None:
        """Rename a person everywhere, markers included."""
        for track in self.cells.values():
            for frame, (value, editor) in track.items():
                if editor.user == old:
                    renamed = Editor(new, editor.agent, editor.proposed_by, editor.legacy)
                    track[frame] = (value, renamed)

    def drop_unshared_clears(self, reference: Model | None) -> None:
        """Drop markers from frames the last shared version holds nothing for.

        In a multi-class project a marker speaks for the animal and not for one behavior:
        labeling another behavior removes the first without a marker, so clearing that one
        leaves the only record of who removed the shared label.
        """
        for behavior, identity in list(self.cells):
            for frame, cell in list(self.cells[behavior, identity].items()):
                behaviors = {behavior}
                if self.exclusive and reference is not None:
                    behaviors.update(reference.behaviors())
                shared = reference is not None and any(
                    reference.get(b, identity, frame) is not None for b in behaviors
                )
                if not is_label(cell) and not shared:
                    self.put(behavior, identity, frame, None)

    def rename(self, old: str, new: str) -> None:
        """Give a behavior's tracks another name."""
        for behavior, identity in list(self.cells):
            if behavior == old:
                self.cells[new, identity] = self.cells.pop((behavior, identity))

    def delete(self, behavior: str) -> dict[Track, dict[int, Cell]]:
        """Remove a behavior's tracks and return them."""
        return {key: self.cells.pop(key) for key in list(self.cells) if key[0] == behavior}

    # ---- merges -------------------------------------------------------------------------

    def merge_from(self, other: Model, strategy: MergeStrategy) -> None:
        """Merge another project's labels in. Its markers are not copied."""
        for behavior, identity in sorted(other.cells):
            for frame, theirs in other.cells[behavior, identity].items():
                if not is_label(theirs):
                    continue
                mine = self.get(behavior, identity, frame)
                take = not is_label(mine)
                if is_label(mine):
                    if mine[0] == theirs[0]:
                        take = mine[1].agent is not None and theirs[1].agent is None
                    elif strategy is MergeStrategy.BEHAVIOR_WINS:
                        take = theirs[0] == YES
                    elif strategy is MergeStrategy.NOT_BEHAVIOR_WINS:
                        take = theirs[0] == NOT
                if self.exclusive and theirs[0] == YES:
                    rivals = [self.get(b, identity, frame) for b in self._others(behavior)]
                    take = take and not any(r is not None and r[0] == YES for r in rivals)
                if take:
                    self.put(behavior, identity, frame, theirs)
                    if self.exclusive:
                        self._drop_markers(identity, frame, keep=behavior)

    # ---- views --------------------------------------------------------------------------

    def bouts(self, accepts: Callable[[Editor], bool]) -> list[tuple[str, int, int, int, int]]:
        """Return neighboring accepted labels with one value, whoever set them, joined."""
        found = []
        for (behavior, identity), track in self.cells.items():
            start = None
            for frame in range(self.num_frames + 1):
                cell = track.get(frame)
                value = cell[0] if is_label(cell) and accepts(cell[1]) else None
                if start is not None and value != start[1]:
                    found.append((behavior, identity, start[0], frame - 1, int(start[1])))
                    start = None
                if start is None and value is not None:
                    start = (frame, value)
        return sorted(found)


def merge3_model(base: Model | None, ours: Model, theirs: Model) -> Model:
    """Three-way merge of labels, frame by frame, as the ADR describes it."""
    base = base or Model(ours.num_frames)
    merged = Model(ours.num_frames, exclusive=ours.exclusive or theirs.exclusive)
    side: dict[tuple[str, int, int], str] = {}
    for behavior, identity in sorted({*base.cells, *ours.cells, *theirs.cells}):
        for frame in range(ours.num_frames):
            b, o, t = (m.get(behavior, identity, frame) for m in (base, ours, theirs))
            if o == t:
                kept, source = o, "both"
            elif o == b:
                kept, source = t, "theirs"
            elif t == b:
                kept, source = o, "ours"
            elif o is None and merged.exclusive and is_or_marks_person(t):
                # nothing is left of ours here because it labeled another behavior: keep the
                # person's side if an agent did that
                by_agent = _replaced_by_agent(ours, behavior, identity, frame)
                kept, source = (t, "theirs") if by_agent else (o, "ours")
            else:
                kept, source = _resolve(o, t)
            merged.put(behavior, identity, frame, kept)
            side[behavior, identity, frame] = source
    if merged.exclusive:
        _one_behavior_per_frame(merged, side)
    return merged


def is_or_marks_person(cell: Cell | None) -> bool:
    """Return whether a person set or cleared a frame."""
    return cell is not None and cell[1].agent is None


def _replaced_by_agent(side: Model, behavior: str, identity: int, frame: int) -> bool:
    """Return whether an agent's label of another behavior took a label's place."""
    rivals = [side.get(b, identity, frame) for b in side.behaviors() if b != behavior]
    return any(r is not None and r[0] == YES and r[1].agent is not None for r in rivals)


def _resolve(ours: Cell | None, theirs: Cell | None) -> tuple[Cell | None, str]:
    """Settle a frame both sides changed: a person over an agent, and otherwise ours."""
    if ours is not None and theirs is not None:
        by_agent = (ours[1].agent is not None, theirs[1].agent is not None)
        if by_agent == (True, False):
            return theirs, "theirs"
        if ours[0] == theirs[0] == NONE and by_agent[0] == by_agent[1]:
            first = min(ours, theirs, key=lambda c: (c[1].user, c[1].agent or ""))
            return first, "ours" if first is ours else "theirs"
    return ours, "ours"


def _one_behavior_per_frame(merged: Model, side: dict[tuple[str, int, int], str]) -> None:
    """Keep one BEHAVIOR and one marker for each frame of an identity."""
    for identity in {identity for _behavior, identity in merged.cells}:
        for frame in range(merged.num_frames):
            held = {
                b: cell
                for b in merged.behaviors()
                if (cell := merged.get(b, identity, frame)) is not None
            }
            yes = [b for b, cell in held.items() if cell[0] == YES]
            if len(yes) > 1:
                order = {"ours": 0, "both": 0, "theirs": 1}
                keep = min(
                    yes,
                    key=lambda b: (
                        held[b][1].agent is not None,
                        order[side[b, identity, frame]],
                        b,
                    ),
                )
                for b in yes:
                    if b != keep:
                        merged.put(b, identity, frame, None)
            markers = [b for b, cell in held.items() if cell[0] == NONE]
            keep_marker = None
            if markers and not yes:
                keep_marker = min(
                    markers,
                    key=lambda b: (
                        held[b][1].agent is not None,
                        held[b][1].user,
                        held[b][1].agent or "",
                        b,
                    ),
                )
            for b in markers:
                if b != keep_marker:
                    merged.put(b, identity, frame, None)


def state(document: LabelDocument) -> dict[Track, dict[int, Cell]]:
    """Return what a document's frames hold, in the model's form."""
    cells: dict[Track, dict[int, Cell]] = {}
    for run in document.runs(include_cleared=True):
        track = cells.setdefault((run.behavior, run.identity), {})
        track.update(dict.fromkeys(range(run.start, run.end + 1), (run.value, run.editor)))
    return cells
