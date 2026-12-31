"""UI tests verifying GUI annotation edits/deletes preserve IDs and extras."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from jabs.project import TimelineAnnotations
from jabs.project.project import SavedLabels

from ._fakes import labels_holding

try:
    from PySide6.QtWidgets import QApplication, QDialog

    from jabs.ui.dialogs import annotation_info_dialog
    from jabs.ui.dialogs.annotation_edit_dialog import AnnotationEditDialog
    from jabs.ui.dialogs.annotation_info_dialog import AnnotationInfoDialog
    from jabs.ui.dialogs.message_dialog import MessageDialog
    from jabs.ui.main_window.central_widget import CentralWidget

    SKIP_UI_TESTS = False
    SKIP_REASON = ""
except ImportError as e:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {e}"

pytestmark = pytest.mark.skipif(SKIP_UI_TESTS, reason=SKIP_REASON)


@pytest.fixture(scope="module", autouse=True)
def qapp() -> QApplication:
    """Ensure a QApplication exists for widget tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_central_widget_stub(annotations: TimelineAnnotations) -> SimpleNamespace:
    """Create a minimal CentralWidget stub backed by a real TimelineAnnotations tree."""
    project = SimpleNamespace(
        save_annotations=MagicMock(return_value=SavedLabels(None, merged=False, conflicts=[]))
    )
    labels = labels_holding(annotations)
    pose_est = SimpleNamespace(identity_index_to_display=lambda idx: f"ID-{idx}")
    stub = SimpleNamespace(
        _project=project,
        _pose_est=pose_est,
        _labels=labels,
        _labels_unsaved=False,
        _jabs_timeline=SimpleNamespace(set_timeline_annotations=MagicMock()),
        _player_widget=SimpleNamespace(update=MagicMock()),
        _record_annotation_tags=MagicMock(),
    )
    stub._save_labels = lambda: CentralWidget._save_labels(stub)
    stub._save_annotation_change = lambda undo: CentralWidget._save_annotation_change(stub, undo)
    return stub


def test_on_annotation_edited_preserves_id_and_extras_and_targets_single_id() -> None:
    """Editing an identified annotation keeps id/extras and leaves sibling IDs intact."""
    annotations = TimelineAnnotations.load(
        [
            {
                "id": "uuid-1",
                "start": 10,
                "end": 12,
                "tag": "shake",
                "color": "#111111",
                "description": "first",
                "identity": 0,
                "author": "alice",
                "created_at": "2026-12-01T00:00:00Z",
            },
            {
                "id": "uuid-2",
                "start": 10,
                "end": 12,
                "tag": "shake",
                "color": "#222222",
                "description": "second",
                "identity": 0,
                "author": "bob",
            },
        ]
    )
    stub = _make_central_widget_stub(annotations)

    CentralWidget.on_annotation_edited(
        stub,
        {"id": "uuid-1", "start": 10, "end": 12, "tag": "shake", "identity": 0},
        {
            "tag": "shake",
            "color": "#FF0000",
            "description": "updated first",
            "identity_scoped": True,
        },
    )

    by_id = {entry["id"]: entry for entry in annotations.serialize()}
    assert set(by_id) == {"uuid-1", "uuid-2"}
    assert by_id["uuid-1"]["color"] == "#FF0000"
    assert by_id["uuid-1"]["description"] == "updated first"
    assert by_id["uuid-1"]["author"] == "alice"
    assert by_id["uuid-1"]["created_at"] == "2026-12-01T00:00:00Z"
    assert by_id["uuid-2"]["description"] == "second"
    assert by_id["uuid-2"]["author"] == "bob"
    stub._project.save_annotations.assert_called_once_with(stub._labels, stub._pose_est)
    stub._player_widget.update.assert_called_once()


def test_on_annotation_edited_prunes_removed_description_hashtag_from_explicit_list() -> None:
    """Removing a #hashtag from description also drops it from an explicit extras hashtags list."""
    annotations = TimelineAnnotations.load(
        [
            {
                "id": "uuid-sick",
                "start": 10,
                "end": 12,
                "tag": "note",
                "color": "#111111",
                "description": "#sick",
                "hashtags": ["sick"],
            },
            {
                "id": "uuid-mixed",
                "start": 20,
                "end": 22,
                "tag": "note",
                "color": "#222222",
                "description": "Check #sick posture",
                "hashtags": ["s1_huddle_sleep_fp", "#Sick"],
            },
        ]
    )
    stub = _make_central_widget_stub(annotations)

    # Remove #sick from uuid-sick: explicit hashtags list becomes empty and is removed.
    CentralWidget.on_annotation_edited(
        stub,
        {"id": "uuid-sick", "start": 10, "end": 12, "tag": "note", "identity": None},
        {"tag": "note", "color": "#111111", "description": "normal", "identity_scoped": False},
    )
    # Remove #sick from uuid-mixed: external non-description tag stays, #sick is pruned.
    CentralWidget.on_annotation_edited(
        stub,
        {"id": "uuid-mixed", "start": 20, "end": 22, "tag": "note", "identity": None},
        {
            "tag": "note",
            "color": "#222222",
            "description": "Check posture",
            "identity_scoped": False,
        },
    )

    serialized = annotations.serialize()
    by_id = {entry["id"]: entry for entry in serialized}
    assert "hashtags" not in by_id["uuid-sick"]
    assert by_id["uuid-mixed"]["hashtags"] == ["s1_huddle_sleep_fp"]

    # Reloading from disk must not resurrect #sick on either entry.
    reloaded = TimelineAnnotations.load(serialized)
    reloaded_by_id = {ann.id: ann for ann in reloaded.iter_annotations()}
    assert reloaded_by_id["uuid-sick"].hashtags == ()
    assert reloaded_by_id["uuid-mixed"].hashtags == ("s1_huddle_sleep_fp",)


def test_on_annotation_edited_legacy_keeps_extras_and_blocks_duplicate_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy (no-ID) edit preserves extras and warns when colliding with another key."""
    annotations = TimelineAnnotations.load(
        [
            {
                "start": 10,
                "end": 12,
                "tag": "shake",
                "color": "#111111",
                "description": "note one",
                "author": "vkumar",
            },
            {
                "start": 10,
                "end": 12,
                "tag": "sick",
                "color": "#222222",
                "description": "existing other tag",
            },
        ]
    )
    stub = _make_central_widget_stub(annotations)

    warn_calls: list[str] = []
    monkeypatch.setattr(
        MessageDialog,
        "warning",
        staticmethod(lambda _parent, *, title, message: warn_calls.append(f"{title}: {message}")),
    )

    # Attempting to change tag to collide with another legacy key should warn and abort.
    CentralWidget.on_annotation_edited(
        stub,
        {"start": 10, "end": 12, "tag": "shake", "identity": None},
        {"tag": "sick", "color": "#333333", "description": "collide", "identity_scoped": False},
    )
    assert len(warn_calls) == 1
    stub._project.save_annotations.assert_not_called()

    # Valid edit without collision preserves extras.
    CentralWidget.on_annotation_edited(
        stub,
        {"start": 10, "end": 12, "tag": "shake", "identity": None},
        {"tag": "shake", "color": "#444444", "description": "edited", "identity_scoped": False},
    )
    by_tag = {entry["tag"]: entry for entry in annotations.serialize()}
    assert by_tag["shake"]["color"] == "#444444"
    assert by_tag["shake"]["description"] == "edited"
    assert by_tag["shake"]["author"] == "vkumar"
    assert by_tag["sick"]["description"] == "existing other tag"


def test_on_annotation_deleted_removes_only_matching_id_and_supports_legacy() -> None:
    """Deleting by ID preserves sibling entries sharing the same span/tag/identity."""
    annotations = TimelineAnnotations.load(
        [
            {"id": "uuid-1", "start": 5, "end": 8, "tag": "shake", "color": "#111", "identity": 1},
            {"id": "uuid-2", "start": 5, "end": 8, "tag": "shake", "color": "#222", "identity": 1},
            {"start": 20, "end": 22, "tag": "legacy", "color": "#333", "identity": 1},
        ]
    )
    stub = _make_central_widget_stub(annotations)

    CentralWidget.on_annotation_deleted(
        stub,
        {"id": "uuid-1", "start": 5, "end": 8, "tag": "shake", "identity_index": 1},
    )
    remaining_ids = [e.get("id") for e in annotations.serialize()]
    assert "uuid-1" not in remaining_ids
    assert "uuid-2" in remaining_ids

    CentralWidget.on_annotation_deleted(
        stub,
        {"start": 20, "end": 22, "tag": "legacy", "identity_index": 1},
    )
    assert [e["tag"] for e in annotations.serialize()] == ["shake"]

    with pytest.raises(RuntimeWarning, match="Invalid annotation delete payload"):
        CentralWidget.on_annotation_deleted(stub, {"tag": "missing_frames"})


def test_annotation_edit_and_info_dialogs_propagate_annotation_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AnnotationInfoDialog and AnnotationEditDialog forward id to edit and delete handlers."""
    monkeypatch.setattr(MessageDialog, "confirm", staticmethod(lambda *_args, **_kwargs: True))

    dlg = AnnotationEditDialog(
        10,
        12,
        tag="shake",
        color="#112233",
        description="desc",
        identity_scoped=True,
        identity_index=0,
        display_identity="ID-0",
        annotation_id="uuid-edit-1",
        edit_mode=True,
    )
    emitted: list[dict] = []
    dlg.annotation_deleted.connect(emitted.append)
    dlg._confirm_delete()
    assert emitted == [
        {
            "id": "uuid-edit-1",
            "start": 10,
            "end": 12,
            "tag": "shake",
            "identity_index": 0,
        }
    ]
    dlg.deleteLater()

    # Verify AnnotationInfoDialog._open_editor forwards id to both edit and delete flows.
    central_mock = SimpleNamespace(
        on_annotation_edited=MagicMock(),
        on_annotation_deleted=MagicMock(),
        available_annotation_tags=lambda: [],
    )
    info = AnnotationInfoDialog(
        {
            "id": "uuid-info-9",
            "start": 4,
            "end": 7,
            "tag": "shake",
            "color": "#abcdef",
            "description": "#shake test",
            "identity": 1,
            "display_identity": "ID-1",
        }
    )

    scheduled: list = []
    monkeypatch.setattr(annotation_info_dialog, "find_central_widget", lambda _w: central_mock)
    monkeypatch.setattr(
        annotation_info_dialog.QTimer,
        "singleShot",
        staticmethod(lambda _ms, fn: scheduled.append(fn)),
    )

    class _FakeEditDialog:
        last_kwargs: dict | None = None
        next_action: str = "accept"

        def __init__(self, *args: object, **kwargs: object) -> None:
            _FakeEditDialog.last_kwargs = {"args": args, **kwargs}
            self._handlers: list = []
            self.annotation_deleted = SimpleNamespace(connect=self._handlers.append)

        def exec(self) -> int:
            if _FakeEditDialog.next_action == "delete":
                for h in self._handlers:
                    h(
                        {
                            "id": _FakeEditDialog.last_kwargs["annotation_id"],
                            "start": 4,
                            "end": 7,
                            "tag": "shake",
                            "identity_index": 1,
                        }
                    )
                return QDialog.DialogCode.Rejected
            return QDialog.DialogCode.Accepted

        def get_annotation(self) -> dict:
            return {
                "tag": "shake",
                "color": "#00ff00",
                "description": "new",
                "identity_scoped": True,
            }

        def deleteLater(self) -> None:
            pass

    payload = {
        "id": "uuid-info-9",
        "start": 4,
        "end": 7,
        "tag": "shake",
        "color": "#abcdef",
        "description": "#shake test",
        "identity": 1,
        "display_identity": "ID-1",
    }
    monkeypatch.setattr(annotation_info_dialog, "AnnotationEditDialog", _FakeEditDialog)

    # First verify Accepted edit path forwards id without triggering delete.
    _FakeEditDialog.next_action = "accept"
    info._open_editor(payload)
    assert len(scheduled) == 1
    scheduled.pop(0)()
    assert _FakeEditDialog.last_kwargs["annotation_id"] == "uuid-info-9"
    central_mock.on_annotation_deleted.assert_not_called()
    central_mock.on_annotation_edited.assert_called_once_with(
        {"id": "uuid-info-9", "start": 4, "end": 7, "tag": "shake", "identity": 1},
        {"tag": "shake", "color": "#00ff00", "description": "new", "identity_scoped": True},
    )

    # Next verify Delete -> Rejected path forwards id without calling on_annotation_edited.
    _FakeEditDialog.next_action = "delete"
    info._open_editor(payload)
    assert len(scheduled) == 1
    scheduled.pop(0)()
    central_mock.on_annotation_deleted.assert_called_once_with(
        {"id": "uuid-info-9", "start": 4, "end": 7, "tag": "shake", "identity_index": 1}
    )
    assert central_mock.on_annotation_edited.call_count == 1
    info.deleteLater()


def test_legacy_edit_delete_and_id_to_legacy_collision_with_mixed_siblings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy edit/delete never hits ID'd siblings, and ID edits cannot collide with legacy keys."""
    annotations = TimelineAnnotations.load(
        [
            {
                "id": "uuid-1",
                "start": 10,
                "end": 12,
                "tag": "shake",
                "color": "#111111",
                "description": "id-entry",
                "identity": 0,
                "author": "alice",
            },
            {
                "start": 10,
                "end": 12,
                "tag": "shake",
                "color": "#222222",
                "description": "legacy-entry",
                "identity": 0,
                "author": "legacy_user",
            },
            {
                "id": "uuid-2",
                "start": 10,
                "end": 12,
                "tag": "other",
                "color": "#333333",
                "description": "second-id-entry",
                "identity": 0,
            },
        ]
    )
    stub = _make_central_widget_stub(annotations)
    warn_calls: list[str] = []
    monkeypatch.setattr(
        MessageDialog,
        "warning",
        staticmethod(lambda _parent, *, title, message: warn_calls.append(f"{title}: {message}")),
    )

    # 1. Legacy edit without ID targets ONLY the legacy entry and keeps uuid-1 untouched.
    CentralWidget.on_annotation_edited(
        stub,
        {"start": 10, "end": 12, "tag": "shake", "identity": 0},
        {
            "tag": "shake",
            "color": "#ABCDEF",
            "description": "legacy-updated",
            "identity_scoped": True,
        },
    )
    serialized = annotations.serialize()
    id1 = next(e for e in serialized if e.get("id") == "uuid-1")
    legacy = next(e for e in serialized if e.get("id") is None and e["tag"] == "shake")
    assert id1["description"] == "id-entry"
    assert id1["author"] == "alice"
    assert legacy["description"] == "legacy-updated"
    assert legacy["color"] == "#ABCDEF"
    assert legacy["author"] == "legacy_user"

    # 2. Editing uuid-2's tag onto legacy entry's key ("shake") is blocked with warning.
    stub._project.save_annotations.reset_mock()
    CentralWidget.on_annotation_edited(
        stub,
        {"id": "uuid-2", "start": 10, "end": 12, "tag": "other", "identity": 0},
        {
            "tag": "shake",
            "color": "#444444",
            "description": "collide-legacy",
            "identity_scoped": True,
        },
    )
    assert len(warn_calls) == 1
    stub._project.save_annotations.assert_not_called()

    # 3. Deleting the legacy entry removes ONLY the legacy entry and leaves uuid-1 intact.
    CentralWidget.on_annotation_deleted(
        stub,
        {"start": 10, "end": 12, "tag": "shake", "identity_index": 0},
    )
    remaining_ids = [e.get("id") for e in annotations.serialize()]
    assert sorted(i for i in remaining_ids if i is not None) == ["uuid-1", "uuid-2"]
    assert None not in remaining_ids

    # 4. Now that no legacy entry shares "shake", editing uuid-2 onto "shake" (with uuid-1) succeeds.
    CentralWidget.on_annotation_edited(
        stub,
        {"id": "uuid-2", "start": 10, "end": 12, "tag": "other", "identity": 0},
        {"tag": "shake", "color": "#444444", "description": "coexist-ok", "identity_scoped": True},
    )
    by_id = {e["id"]: e for e in annotations.serialize()}
    assert set(by_id) == {"uuid-1", "uuid-2"}
    assert by_id["uuid-2"]["tag"] == "shake"
    assert by_id["uuid-2"]["description"] == "coexist-ok"


def test_an_annotation_with_spaces_around_its_id_can_be_edited_and_deleted() -> None:
    """Another tool can write such an id, and it is kept as it is."""
    annotations = TimelineAnnotations.load(
        [{"id": " a ", "start": 10, "end": 12, "tag": "shake", "color": "#111111", "by": "x"}]
    )
    stub = _make_central_widget_stub(annotations)
    key = {"id": " a ", "start": 10, "end": 12, "tag": "shake", "identity": None}
    updated = {"tag": "shake", "color": "#FF0000", "description": "", "identity_scoped": False}

    CentralWidget.on_annotation_edited(stub, key, updated)

    [entry] = annotations.serialize()
    assert (entry["id"], entry["color"], entry["by"]) == (" a ", "#FF0000", "x")

    CentralWidget.on_annotation_deleted(stub, key)

    assert len(annotations) == 0
