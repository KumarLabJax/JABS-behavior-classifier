"""Tests for the Labels menu that don't require instantiating the main window."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from jabs.io.labels import Editor, LabelRun, LabelValue, TimelineAnnotation
from jabs.project.project import SavedLabels
from jabs.project.video_labels import VideoLabels

try:
    from jabs.ui.dialogs.message_dialog import MessageDialog
    from jabs.ui.main_window.central_widget import CentralWidget
    from jabs.ui.main_window.labels_menu import LabelsMenu

    SKIP_UI_TESTS = False
    SKIP_REASON = ""
except ImportError as e:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {e}"

pytestmark = pytest.mark.skipif(SKIP_UI_TESTS, reason=SKIP_REASON)

ALICE = Editor("alice")
BOB = Editor("bob")
AGENT = Editor("bob", agent="claude-code/claude-opus-5-5")


def _annotation(annotation_id: str) -> TimelineAnnotation:
    """Return a timeline annotation; the document stamps its editor."""
    return TimelineAnnotation(
        id=annotation_id,
        start=5,
        end=8,
        tag="note",
        color="#FF0000",
    )


@pytest.fixture
def labels() -> VideoLabels:
    """The open video's labels: some an agent made, some a person did."""
    labels = VideoLabels("a.avi", 100, editor=ALICE)
    document = labels.document
    document.set_label("groom", 0, 10, 20, LabelValue.BEHAVIOR, AGENT)
    document.set_label("groom", 0, 40, 50, LabelValue.BEHAVIOR, BOB)
    document.upsert_annotation(_annotation("from-agent"), AGENT)
    document.upsert_annotation(_annotation("from-bob"), BOB)
    labels.replace_document(document)
    return labels


def _menu(labels: VideoLabels) -> tuple[SimpleNamespace, SimpleNamespace, list[tuple]]:
    """Return a stand-in for the menu, its central widget, and what gets saved."""
    saved: list[tuple[list[LabelRun], dict[str, Editor]]] = []

    def save_annotations(video_labels: VideoLabels, _pose: object) -> SavedLabels:
        document = video_labels.document
        saved.append((list(document.runs()), {a.id: a.editor for a in document.annotations()}))
        return SavedLabels(document, merged=False, conflicts=[])

    project = SimpleNamespace(editor=ALICE, save_annotations=save_annotations)
    central = SimpleNamespace(
        _project=project,
        _labels=labels,
        _labels_unsaved=False,
        _pose_est=SimpleNamespace(identity_index_to_display=str),
        _show_changed_labels=MagicMock(),
        labels_modified=MagicMock(),
    )
    central._save_labels = lambda: CentralWidget._save_labels(central)
    central.change_open_labels = lambda change: CentralWidget.change_open_labels(central, change)
    window = SimpleNamespace(
        _project=project, _central_widget=central, display_status_message=MagicMock()
    )
    central.labels = labels
    menu = SimpleNamespace(_window=window)
    menu._proposed_annotations = lambda: LabelsMenu._proposed_annotations(menu)
    menu._change_open_video = lambda *args: LabelsMenu._change_open_video(menu, *args)
    return menu, central, saved


def test_remove_ai_proposals_deletes_the_agents_annotations(
    labels: VideoLabels, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent's labels and annotations go, and a person's keep their editor."""
    confirm = MagicMock(return_value=True)
    monkeypatch.setattr(MessageDialog, "confirm", confirm)
    menu, central, saved = _menu(labels)

    LabelsMenu._remove(menu)

    assert "timeline annotation" in confirm.call_args.kwargs["message"]
    assert "1 such timeline annotation(s)" in confirm.call_args.kwargs["details"]
    [message, _time] = menu._window.display_status_message.call_args.args
    assert "11 frame(s) and 1 timeline annotation(s)" in message

    [(runs, annotations)] = saved
    assert [(run.start, run.end, run.editor) for run in runs] == [(40, 50, BOB)]
    assert annotations == {"from-bob": BOB}
    assert [a.id for a in labels.timeline_annotations.iter_annotations()] == ["from-bob"]
    central._show_changed_labels.assert_called_once_with()


def test_accept_ai_proposals_confirms_the_agents_labels(labels: VideoLabels) -> None:
    """Accepting makes the agent's labels and annotations the user's, naming the proposer."""
    menu, _central, saved = _menu(labels)

    LabelsMenu._accept(menu)

    [(runs, annotations)] = saved
    assert annotations == {
        "from-agent": Editor("alice", proposed_by=AGENT.agent),
        "from-bob": BOB,
    }
    assert [(run.start, run.end, run.editor) for run in runs] == [
        (10, 20, Editor("alice", proposed_by=AGENT.agent)),
        (40, 50, BOB),
    ]
