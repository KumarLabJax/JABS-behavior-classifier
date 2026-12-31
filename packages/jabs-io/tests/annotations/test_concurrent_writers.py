"""Programs saving one video's labels at the same time lose nothing, also when they are killed."""

from __future__ import annotations

import random
import subprocess
import sys
import time
from pathlib import Path

from jabs.io.annotations import LocalAnnotationStore
from jabs.io.labels import Editor, read_labels

WRITERS = 4
FRAMES_EACH = 40

# Labels frames nobody else does, one per save, and notes each frame once its save returned.
# Odd writers keep their document and merge after a conflict, as a window does. The others
# apply their edit again, as a command does.
_WRITER = """
import sys
from pathlib import Path
from jabs.io.annotations import (
    AnnotationConflict, LabelStoreBusy, LocalAnnotationStore, edit_labels
)
from jabs.io.labels import Editor, LabelDocument, LabelValue, merge3

labels, log, number, each, frames = Path(sys.argv[1]), Path(sys.argv[2]), *map(int, sys.argv[3:])
store = LocalAnnotationStore(labels, label_format=2)
editor = Editor(f"writer{number}")
new = lambda: LabelDocument("v.mp4", frames)
document = store.load_labels("v.mp4") or new()
done = set(map(int, log.read_text().split())) if log.exists() else set()
with log.open("a") as f:
    for frame in sorted(set(range(number * each, (number + 1) * each)) - done):
        edit = lambda d: d.set_label("groom", 0, frame, frame, LabelValue.BEHAVIOR, editor)
        if number % 2:
            edit(document)
            while True:
                try:
                    store.save_labels(document)
                    break
                except LabelStoreBusy:
                    pass
                except AnnotationConflict as conflict:
                    document = merge3(document.base, document, conflict.current).document
                    document.version = conflict.version
                    document.base = conflict.current.snapshot()
        else:
            edit_labels(store, "v.mp4", edit, new_document=new, attempts=1000)
        f.write(f"{frame}\\n")
        f.flush()
"""


def test_no_reported_save_is_lost(tmp_path: Path) -> None:
    """Every save that returned is in the file, which can be read at any moment."""
    labels = tmp_path / "labels"
    logs = [tmp_path / f"log{number}" for number in range(WRITERS)]

    def start(number: int) -> subprocess.Popen[str]:
        arguments = (labels, logs[number], number, FRAMES_EACH, WRITERS * FRAMES_EACH)
        return subprocess.Popen(
            [sys.executable, "-c", _WRITER, *map(str, arguments)],
            stderr=subprocess.PIPE,
            text=True,
        )

    writers = [start(number) for number in range(WRITERS)]
    rng = random.Random(0)
    kills, reads, deadline = 0, 0, time.monotonic() + 60
    try:
        while any(writer.poll() is None for writer in writers):
            assert time.monotonic() < deadline, "the writers do not finish"
            time.sleep(0.02)
            if (labels / "v.jsonl").exists():
                read_labels(labels / "v.jsonl")
                reads += 1
            victim = rng.randrange(WRITERS)
            if kills < 6 and reads > 3 * kills and writers[victim].poll() is None:
                writers[victim].kill()
                writers[victim].wait()
                writers[victim] = start(victim)
                kills += 1
        errors = [writer.communicate()[1] for writer in writers]
    finally:
        for writer in writers:
            writer.kill()

    assert [writer.returncode for writer in writers] == [0] * WRITERS, errors
    document = LocalAnnotationStore(labels, label_format=2).load_labels("v.mp4")
    for number, log in enumerate(logs):
        frames = [int(line) for line in log.read_text().split()]
        assert sorted(frames) == list(range(number * FRAMES_EACH, (number + 1) * FRAMES_EACH))
        for frame in frames:
            run = document.blame("groom", 0, frame)
            assert run is not None and run.editor == Editor(f"writer{number}"), frame
    assert reads and not list(labels.glob("*.lock*.reclaim"))
