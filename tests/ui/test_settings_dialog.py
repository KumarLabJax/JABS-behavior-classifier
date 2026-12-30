import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from jabs.core.constants import (
    CLASSIFIER_MODE_KEY,
    CV_GROUPING_KEY,
    CV_GROUPING_REGEX_KEY,
    EVALUATE_POSTPROCESSING_IN_CV_KEY,
    POSTPROCESSING_KEY,
)
from jabs.core.enums import ClassifierMode, CrossValidationGroupingStrategy
from jabs.project.settings_manager import SettingsManager

try:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QLabel

    from jabs.ui.settings_dialog.classifier_mode_settings_group import (
        ClassifierModeSettingsGroup,
    )
    from jabs.ui.settings_dialog.collapsible_section import CollapsibleSection
    from jabs.ui.settings_dialog.cross_validation_settings_group import (
        CrossValidationSettingsGroup,
    )
    from jabs.ui.settings_dialog.postprocessing_group import (
        PostprocessingEvaluationSettingsGroup,
    )
    from jabs.ui.settings_dialog.settings_dialog import (
        MessageDialog,
        PostprocessingSettingsDialog,
        ProjectSettingsDialog,
        _OverlapCheckThread,
    )

    SKIP_UI_TESTS = False
    SKIP_REASON = None
except ImportError as e:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {e}"

pytestmark = pytest.mark.skipif(
    SKIP_UI_TESTS,
    reason=SKIP_REASON if SKIP_UI_TESTS else "",
)


@pytest.fixture(scope="module", autouse=True)
def qapp():
    """Ensure a QApplication exists for UI-related tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def test_overlap_check_thread_emits_complete() -> None:
    """Successful overlap checks emit the conflicting video list."""
    project = SimpleNamespace(
        get_overlapping_behavior_label_videos=MagicMock(return_value=["video1.avi"])
    )
    emitted_results = []
    emitted_errors = []

    thread = _OverlapCheckThread(project)
    thread.check_complete.connect(emitted_results.append)
    thread.check_failed.connect(emitted_errors.append)

    thread.run()

    assert emitted_results == [["video1.avi"]]
    assert emitted_errors == []


def test_overlap_check_thread_emits_error_on_exception() -> None:
    """Failed overlap checks emit an error instead of silently ending the thread."""
    expected_error = RuntimeError("pose load failed")
    project = SimpleNamespace(
        get_overlapping_behavior_label_videos=MagicMock(side_effect=expected_error)
    )
    emitted_results = []
    emitted_errors = []

    thread = _OverlapCheckThread(project)
    thread.check_complete.connect(emitted_results.append)
    thread.check_failed.connect(emitted_errors.append)

    thread.run()

    assert emitted_results == []
    assert emitted_errors == [expected_error]


def test_classifier_mode_group_roundtrips_enum_not_label() -> None:
    """Set/get bind to the ClassifierMode value, independent of the display label."""
    group = ClassifierModeSettingsGroup()

    group.set_values({CLASSIFIER_MODE_KEY: ClassifierMode.MULTICLASS.value})
    assert group.get_values() == {CLASSIFIER_MODE_KEY: ClassifierMode.MULTICLASS}

    group.set_values({CLASSIFIER_MODE_KEY: ClassifierMode.BINARY.value})
    assert group.get_values() == {CLASSIFIER_MODE_KEY: ClassifierMode.BINARY}


def test_cv_grouping_group_roundtrips_strategy_and_regex() -> None:
    """Set/get round-trips the grouping strategy enum and the filename regex."""
    group = CrossValidationSettingsGroup()

    group.set_values(
        {
            CV_GROUPING_KEY: CrossValidationGroupingStrategy.FILENAME_PATTERN.value,
            CV_GROUPING_REGEX_KEY: r"cage_(\d+)",
        }
    )
    values = group.get_values()
    assert values[CV_GROUPING_KEY] == CrossValidationGroupingStrategy.FILENAME_PATTERN
    assert values[CV_GROUPING_REGEX_KEY] == r"cage_(\d+)"


def test_cv_grouping_group_validate_blocks_empty_pattern() -> None:
    """The Filename Pattern strategy with no regex fails validation."""
    group = CrossValidationSettingsGroup()
    group.set_values(
        {
            CV_GROUPING_KEY: CrossValidationGroupingStrategy.FILENAME_PATTERN.value,
            CV_GROUPING_REGEX_KEY: "",
        }
    )
    assert group.validate() is not None


def test_cv_grouping_group_validate_blocks_invalid_pattern() -> None:
    """The Filename Pattern strategy with an invalid regex fails validation."""
    group = CrossValidationSettingsGroup()
    group.set_values(
        {
            CV_GROUPING_KEY: CrossValidationGroupingStrategy.FILENAME_PATTERN.value,
            CV_GROUPING_REGEX_KEY: "cage_(",
        }
    )
    assert group.validate() is not None


def test_cv_grouping_group_validate_passes_for_valid_pattern() -> None:
    """A valid Filename Pattern regex passes validation."""
    group = CrossValidationSettingsGroup()
    group.set_values(
        {
            CV_GROUPING_KEY: CrossValidationGroupingStrategy.FILENAME_PATTERN.value,
            CV_GROUPING_REGEX_KEY: r"cage_(\d+)",
        }
    )
    assert group.validate() is None


def test_cv_grouping_group_validate_ignores_regex_for_other_strategies() -> None:
    """Non-pattern strategies do not validate the regex field, even if it is invalid."""
    group = CrossValidationSettingsGroup()
    group.set_values(
        {
            CV_GROUPING_KEY: CrossValidationGroupingStrategy.VIDEO.value,
            CV_GROUPING_REGEX_KEY: "cage_(",  # invalid, but ignored for VIDEO grouping
        }
    )
    assert group.validate() is None


_PREVIEW_VIDEOS = [
    ("cage_0042_day1.mp4", False),
    ("cage_0042_day2.mp4", True),  # excluded from training
    ("cage_0043_day1.mp4", False),
    ("calibration.mp4", False),  # does not match cage_(\d+)
]


def _select_filename_pattern(group, regex: str) -> None:
    group.set_values(
        {
            CV_GROUPING_KEY: CrossValidationGroupingStrategy.FILENAME_PATTERN.value,
            CV_GROUPING_REGEX_KEY: regex,
        }
    )


def test_cv_grouping_preview_summarizes_groups_and_unmatched() -> None:
    """The preview summary counts videos, groups, and unmatched files."""
    group = CrossValidationSettingsGroup(videos=_PREVIEW_VIDEOS)
    _select_filename_pattern(group, r"cage_(\d+)")

    summary = group._preview_summary_label.text()
    # 4 videos -> cage 0042, cage 0043, plus the unmatched calibration video = 3 groups.
    assert "4 videos" in summary
    assert "3 groups" in summary
    assert "1 unmatched video" in summary
    assert not group._preview_summary_label.isHidden()
    assert not group._preview_section.isHidden()


def test_cv_grouping_preview_lists_groups_and_marks_excluded() -> None:
    """The breakdown lists group keys, members, and marks excluded videos."""
    group = CrossValidationSettingsGroup(videos=_PREVIEW_VIDEOS)
    _select_filename_pattern(group, r"cage_(\d+)")

    detail = group._preview_detail.text()
    assert "0042" in detail
    assert "0043" in detail
    assert "calibration.mp4" in detail
    assert "unmatched" in detail
    # The excluded video is annotated; non-excluded videos are not.
    assert "(excluded)" in detail
    assert detail.count("(excluded)") == 1


@pytest.mark.parametrize("regex", ["", "cage_("], ids=["empty", "invalid"])
def test_cv_grouping_preview_hidden_for_empty_or_invalid_regex(regex) -> None:
    """No preview is shown when the regex is empty or does not compile."""
    group = CrossValidationSettingsGroup(videos=_PREVIEW_VIDEOS)
    _select_filename_pattern(group, regex)

    assert group._preview_summary_label.isHidden()
    assert group._preview_section.isHidden()


def test_cv_grouping_preview_hidden_for_non_pattern_strategy() -> None:
    """No preview is shown for the Video or Individual Animal strategies."""
    group = CrossValidationSettingsGroup(videos=_PREVIEW_VIDEOS)
    group.set_values(
        {
            CV_GROUPING_KEY: CrossValidationGroupingStrategy.VIDEO.value,
            CV_GROUPING_REGEX_KEY: r"cage_(\d+)",
        }
    )

    assert group._preview_summary_label.isHidden()
    assert group._preview_section.isHidden()


def test_cv_grouping_preview_handles_no_videos() -> None:
    """With no project videos, the preview reports that there is nothing to show."""
    group = CrossValidationSettingsGroup(videos=[])
    _select_filename_pattern(group, r"cage_(\d+)")

    assert "No videos" in group._preview_summary_label.text()
    assert not group._preview_summary_label.isHidden()
    assert group._preview_section.isHidden()


def test_collapsible_section_toggles_content_and_disclosure_icon() -> None:
    """Expanding shows the content and signals it; the disclosure icon follows the state.

    The content starts hidden. ``isHidden`` is checked rather than ``isVisible`` because
    the section is never shown on screen here, so nothing would be visible either way.
    """
    content = QLabel("content")
    section = CollapsibleSection("More info", content)
    toggled: list[bool] = []
    section.toggled.connect(toggled.append)

    # No native arrow is drawn; only the Material disclosure icon is shown.
    assert section._toggle_btn.arrowType() == Qt.ArrowType.NoArrow
    collapsed_key = section._toggle_btn.icon().cacheKey()
    assert not section.is_expanded()
    assert content.isHidden()

    section.set_expanded(True)
    expanded_key = section._toggle_btn.icon().cacheKey()
    assert expanded_key != collapsed_key
    assert section.is_expanded()
    assert not content.isHidden()

    section.set_expanded(False)
    assert section._toggle_btn.icon().cacheKey() == collapsed_key
    assert not section.is_expanded()
    assert content.isHidden()

    assert toggled == [True, False]


class _FakePostprocessingSettingsManager:
    """Settings manager stand-in recording what the postprocessing dialog saves."""

    def __init__(self, behavior_settings: dict | None = None) -> None:
        self._behavior_settings = behavior_settings or {}
        self.saved: list[tuple[str, dict]] = []

    def get_behavior(self, _behavior: str) -> dict:
        return dict(self._behavior_settings)

    def save_behavior(self, behavior: str, data: dict) -> None:
        self.saved.append((behavior, data))


def test_postprocessing_evaluation_group_roundtrips_flag() -> None:
    """The cross-validation evaluation flag round-trips, defaulting to off."""
    group = PostprocessingEvaluationSettingsGroup()

    assert group.get_values() == {EVALUATE_POSTPROCESSING_IN_CV_KEY: False}

    group.set_values({EVALUATE_POSTPROCESSING_IN_CV_KEY: True})
    assert group.get_values() == {EVALUATE_POSTPROCESSING_IN_CV_KEY: True}

    group.set_values({})
    assert group.get_values() == {EVALUATE_POSTPROCESSING_IN_CV_KEY: False}


def test_postprocessing_dialog_saves_stages_and_flag_separately() -> None:
    """The evaluation flag is a sibling key, not an entry in the ordered stage list.

    The stage list's order defines the order stages are applied, so a non-stage
    group must not be swept into it.
    """
    settings_manager = _FakePostprocessingSettingsManager()
    dialog = PostprocessingSettingsDialog(settings_manager, behavior="Walk")

    dialog._evaluation_group.set_values({EVALUATE_POSTPROCESSING_IN_CV_KEY: True})
    stage = dialog._stage_groups[0].get_values()
    dialog._stage_groups[0].set_values({stage["stage_name"]: {**stage, "enabled": True}})
    dialog._on_save()

    assert len(settings_manager.saved) == 1
    behavior, data = settings_manager.saved[0]
    assert behavior == "Walk"
    assert data[EVALUATE_POSTPROCESSING_IN_CV_KEY] is True

    stages = data[POSTPROCESSING_KEY]
    assert len(stages) == 3
    assert [stage["stage_name"] for stage in stages] == [
        "GapInterpolationStage",
        "BoutStitchingStage",
        "BoutDurationFilterStage",
    ]
    assert all("stage_name" in stage for stage in stages)


def test_postprocessing_dialog_loads_saved_flag() -> None:
    """An enabled flag stored under the behavior is reflected in the dialog."""
    settings_manager = _FakePostprocessingSettingsManager(
        {
            EVALUATE_POSTPROCESSING_IN_CV_KEY: True,
            POSTPROCESSING_KEY: [
                {
                    "stage_name": "BoutStitchingStage",
                    "enabled": True,
                    "parameters": {"max_stitch_gap": 7},
                }
            ],
        }
    )

    dialog = PostprocessingSettingsDialog(settings_manager, behavior="Walk")

    assert dialog._evaluation_group.get_values() == {EVALUATE_POSTPROCESSING_IN_CV_KEY: True}
    stitching = next(
        stage
        for stage in (g.get_values() for g in dialog._stage_groups)
        if stage["stage_name"] == "BoutStitchingStage"
    )
    assert stitching["enabled"] is True
    assert stitching["parameters"]["max_stitch_gap"] == 7


def test_help_section_resize_routes_through_shared_propagation() -> None:
    """A help-section resize relayouts the group through the shared helper."""
    group = ClassifierModeSettingsGroup()
    group._propagate_size_change = MagicMock()

    group._on_help_section_resized()

    group._propagate_size_change.assert_called_once_with()


def test_preview_relayout_routes_through_shared_propagation() -> None:
    """Toggling the grouping preview relayouts through the same shared helper."""
    group = CrossValidationSettingsGroup(videos=_PREVIEW_VIDEOS)
    group._propagate_size_change = MagicMock()

    group._relayout_preview()

    group._propagate_size_change.assert_called_once_with()


def test_propagate_size_change_defers_dialog_page_width_sync(qapp) -> None:
    """Relayout defers the dialog's page-width sync until the event loop runs."""
    dialog = PostprocessingSettingsDialog(_FakePostprocessingSettingsManager(), behavior="Walk")
    sync = MagicMock()
    dialog._sync_page_width = sync

    dialog._evaluation_group._propagate_size_change()

    # the sync is scheduled on a zero-delay timer, not run inline, so the
    # scrollbar has settled before the width is recomputed
    assert sync.call_count == 0
    qapp.processEvents()
    assert sync.call_count == 1


def test_propagate_size_change_without_parent_stops_at_the_group() -> None:
    """A group with no parent widget resizes itself and looks no further."""
    group = ClassifierModeSettingsGroup()
    assert group.parentWidget() is None
    group._find_parent_dialog = MagicMock()

    group._propagate_size_change()

    group._find_parent_dialog.assert_not_called()


def _project_dialog(tmp_path, settings: dict) -> tuple["ProjectSettingsDialog", SimpleNamespace]:
    """Return a Project Settings dialog on a real settings file, and the file's paths."""
    paths = SimpleNamespace(project_file=tmp_path / "project.json")
    paths.project_file.write_text(json.dumps({"settings": settings}))
    project = SimpleNamespace(video_manager=SimpleNamespace(videos=[]))
    return ProjectSettingsDialog(SettingsManager(paths), project), paths


def _group(dialog: "ProjectSettingsDialog", kind: type):
    """Return the dialog's settings group of a type."""
    return next(group for group in dialog._settings_groups if isinstance(group, kind))


def test_project_dialog_saves_only_what_the_user_changed(tmp_path) -> None:
    """Settings another program changed, and ones the dialog doesn't know, are kept."""
    dialog, paths = _project_dialog(
        tmp_path, {"cache_format": "hdf5", "cv_grouping": "Video", "later": 1}
    )
    SettingsManager(paths).save_project_file(
        {"settings": {"cache_format": "parquet", "cv_grouping": "Video", "later": 1}}
    )
    _select_filename_pattern(_group(dialog, CrossValidationSettingsGroup), "cage_(1)")

    dialog._on_save()

    assert json.loads(paths.project_file.read_text())["settings"] == {
        "cache_format": "parquet",
        "cv_grouping": "Filename Pattern",
        "cv_grouping_regex": "cage_(1)",
        "later": 1,
    }


def test_project_dialog_replaces_an_unusable_value_with_the_default_it_shows(tmp_path) -> None:
    """Saving stores what the dialog shows in place of a value JABS can't use."""
    dialog, paths = _project_dialog(tmp_path, {"cv_grouping": "By Cage", "cache_format": "hdf5"})

    dialog._on_save()

    saved = json.loads(paths.project_file.read_text())["settings"]
    assert saved["cv_grouping"] == CrossValidationGroupingStrategy.INDIVIDUAL.value


def test_project_dialog_reports_settings_that_clash_with_another_programs(
    tmp_path, monkeypatch
) -> None:
    """A save that doesn't fit with another program's change is explained, not lost silently."""
    dialog, paths = _project_dialog(
        tmp_path, {"cv_grouping": "Individual Animal", "cv_grouping_regex": "cage_(1)"}
    )
    # the pattern is already there, so the user changes only the grouping
    _select_filename_pattern(_group(dialog, CrossValidationSettingsGroup), "cage_(1)")
    SettingsManager(paths).save_project_file({"settings": {"cv_grouping": "Individual Animal"}})
    before = paths.project_file.read_text()
    warning = MagicMock()
    monkeypatch.setattr(MessageDialog, "warning", warning)
    changed = MagicMock()
    dialog.settings_changed.connect(changed)

    dialog._on_save()

    warning.assert_called_once()
    assert "cv_grouping_regex" in warning.call_args.kwargs["message"]
    assert "Open the project again" in warning.call_args.kwargs["message"]
    changed.assert_not_called()
    assert dialog.result() == 0
    assert paths.project_file.read_text() == before


_DURATION = {
    "stage_name": "BoutDurationFilterStage",
    "enabled": True,
    "parameters": {"min_duration": 4},
}
_STITCHING = {
    "stage_name": "BoutStitchingStage",
    "enabled": True,
    "parameters": {"max_stitch_gap": 3},
}


@pytest.mark.parametrize(
    ("stored", "saved"),
    [
        (
            {POSTPROCESSING_KEY: [{**_DURATION, "parameters": {"min_duration": 0}}]},
            {"min_duration": 1},
        ),
        ({EVALUATE_POSTPROCESSING_IN_CV_KEY: "yes"}, {EVALUATE_POSTPROCESSING_IN_CV_KEY: True}),
        ({POSTPROCESSING_KEY: [_DURATION, _STITCHING]}, {"order": ["stitch", "duration"]}),
        ({POSTPROCESSING_KEY: [_STITCHING, _DURATION]}, {}),
        ({POSTPROCESSING_KEY: [_DURATION]}, {}),
        ({}, {}),
    ],
    ids=["parameter", "flag", "order", "as-shown", "only-some-stages", "nothing-stored"],
)
def test_postprocessing_dialog_stores_what_it_shows(tmp_path, stored: dict, saved: dict) -> None:
    """Saving without an edit replaces only what the dialog shows differently from the file."""
    paths = SimpleNamespace(project_file=tmp_path / "project.json")
    paths.project_file.write_text(json.dumps({"behavior": {"Walk": stored}}))
    dialog = PostprocessingSettingsDialog(SettingsManager(paths), behavior="Walk")

    dialog._on_save()

    now = json.loads(paths.project_file.read_text())["behavior"]["Walk"]
    if not saved:
        assert now == stored
    elif "min_duration" in saved:
        stage = next(
            s for s in now[POSTPROCESSING_KEY] if s["stage_name"] == _DURATION["stage_name"]
        )
        assert stage["parameters"] == saved
    elif "order" in saved:
        enabled = [s["stage_name"] for s in now[POSTPROCESSING_KEY] if s["enabled"]]
        assert enabled == [_STITCHING["stage_name"], _DURATION["stage_name"]]
    else:
        assert now == saved


@pytest.mark.parametrize("edit", ["flag", "stage", "nothing"])
def test_postprocessing_dialog_saves_only_what_the_user_changed(tmp_path, edit: str) -> None:
    """Stages another program configured while the dialog was open are kept."""
    paths = SimpleNamespace(project_file=tmp_path / "project.json")
    SettingsManager(paths).save_behavior("Walk", {"window_size": 5})
    dialog = PostprocessingSettingsDialog(SettingsManager(paths), behavior="Walk")
    theirs = [{"stage_name": "GapInterpolationStage", "enabled": True, "parameters": {}}]
    SettingsManager(paths).save_behavior("Walk", {POSTPROCESSING_KEY: theirs})
    if edit == "flag":
        dialog._evaluation_group.set_values({EVALUATE_POSTPROCESSING_IN_CV_KEY: True})
    elif edit == "stage":
        name = dialog._stage_groups[-1].get_values()["stage_name"]
        dialog._stage_groups[-1].set_values(
            {name: {**dialog._stage_groups[-1].get_values(), "enabled": True}}
        )

    dialog._on_save()

    stored = json.loads(paths.project_file.read_text())["behavior"]["Walk"]
    assert stored.get(EVALUATE_POSTPROCESSING_IN_CV_KEY, False) is (edit == "flag")
    if edit == "stage":
        # the stages are one ordered list, so the user's version replaces the other
        assert [stage["enabled"] for stage in stored[POSTPROCESSING_KEY]][-1] is True
    else:
        assert stored[POSTPROCESSING_KEY] == theirs


def test_dialogs_report_a_project_that_cannot_be_written(tmp_path, monkeypatch) -> None:
    """Saving to a project folder that is gone shows an error and keeps the dialog open."""
    folder = tmp_path / "jabs"
    folder.mkdir()
    dialog, paths = _project_dialog(folder, {"cv_grouping": "Video"})
    SettingsManager(paths).save_behavior("Walk", {})
    postprocessing = PostprocessingSettingsDialog(SettingsManager(paths), behavior="Walk")
    postprocessing._evaluation_group.set_values({EVALUATE_POSTPROCESSING_IN_CV_KEY: True})
    folder.rename(tmp_path / "moved")
    error = MagicMock()
    monkeypatch.setattr(MessageDialog, "error", error)

    for shown in (dialog, postprocessing):
        error.reset_mock()
        accept = MagicMock()
        monkeypatch.setattr(shown, "accept", accept)
        shown._on_save()
        error.assert_called_once()
        accept.assert_not_called()

    assert not folder.exists()
