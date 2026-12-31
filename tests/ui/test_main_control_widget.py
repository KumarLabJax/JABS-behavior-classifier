from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

try:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QApplication, QLabel

    import jabs.ui.main_control_widget.main_control_widget as main_control_widget_module
    from jabs.ui.colors import BEHAVIOR_COLOR
    from jabs.ui.main_control_widget.main_control_widget import MainControlWidget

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
    """Ensure a QApplication exists for widget tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _assert_default_button_tint(widget: "MainControlWidget") -> None:
    """Assert the Label Behavior button has the binary-mode default tint.

    Args:
        widget: Control widget whose Label Behavior button style to check.
    """
    style = widget._label_behavior_button.styleSheet()
    assert f"rgba{BEHAVIOR_COLOR.getRgb()}" in style
    assert "color: white" in style
    # the binary-mode default keeps grey disabled text
    assert "color: grey" in style


def test_label_button_has_the_default_orange_tint_and_none_restores_it() -> None:
    """A new widget starts with the default orange tint, and passing None restores it.

    The constructor applies the default through ``set_behavior_button_color(None)``,
    so both the freshly built widget and the restored one are checked.
    """
    widget = MainControlWidget()

    _assert_default_button_tint(widget)

    widget.set_behavior_button_color(QColor(10, 20, 30))
    widget.set_behavior_button_color(None)

    _assert_default_button_tint(widget)


def test_set_behavior_button_color_applies_behavior_color() -> None:
    """A behavior color tints the button gradient with that color."""
    widget = MainControlWidget()

    widget.set_behavior_button_color(QColor(10, 20, 30))

    style = widget._label_behavior_button.styleSheet()
    assert "rgba(10, 20, 30, 255)" in style


def test_set_behavior_button_color_picks_readable_text() -> None:
    """Text color adapts to the base color's luminance for readability."""
    widget = MainControlWidget()

    widget.set_behavior_button_color(QColor(20, 20, 20))  # dark -> white text
    assert "color: white" in widget._label_behavior_button.styleSheet()

    widget.set_behavior_button_color(QColor(240, 240, 240))  # light -> black text
    assert "color: black" in widget._label_behavior_button.styleSheet()


def test_set_behavior_button_color_disabled_text_contrasts() -> None:
    """Disabled text color contrasts with the derived disabled background."""
    widget = MainControlWidget()

    # dark behavior color -> dark disabled background -> light disabled text
    widget.set_behavior_button_color(QColor(20, 20, 20))
    assert "color: #cccccc" in widget._label_behavior_button.styleSheet()

    # light behavior color -> light disabled background -> dark disabled text
    widget.set_behavior_button_color(QColor(240, 240, 240))
    assert "color: #555555" in widget._label_behavior_button.styleSheet()


class _RejectedDialog:
    """Stands in for the QInputDialog the user cancels with "Quit JABS"."""

    def __getattr__(self, _name):
        return lambda *args, **kwargs: None

    def windowFlags(self):
        return Qt.WindowType.Dialog

    def exec(self):
        return 0  # rejected


def _quit_prompt_stub(monkeypatch) -> SimpleNamespace:
    """Patch the dialog and return a stub self whose window accepts the close."""
    monkeypatch.setattr(
        main_control_widget_module,
        "QtWidgets",
        SimpleNamespace(QInputDialog=_RejectedDialog),
    )
    closed = []

    def close() -> bool:
        closed.append(True)
        return True

    window = SimpleNamespace(close=close)
    return SimpleNamespace(window=lambda: window, closed=closed)


def test_first_label_quit_closes_the_main_window_before_exiting(monkeypatch) -> None:
    """Choosing "Quit JABS" at the first-behavior prompt runs window cleanup first.

    Closing the main window delivers MainWindow.closeEvent (stopping background
    threads and shutting down the process pool) before the interpreter exits.
    """
    stub = _quit_prompt_stub(monkeypatch)

    with pytest.raises(SystemExit) as exit_info:
        MainControlWidget._get_first_label(stub)

    assert exit_info.value.code == 0
    assert stub.closed == [True]


class _AcceptedDialog(_RejectedDialog):
    """Stands in for the QInputDialog the user answers with a first behavior name."""

    def exec(self) -> int:
        return 1  # accepted

    def textValue(self) -> str:
        return "Walk"

    def result(self) -> int:
        return 1


class _QuitThenAcceptDialog(_AcceptedDialog):
    """The user picks "Quit JABS" once, then enters a behavior when asked again."""

    def __init__(self) -> None:
        self._results = iter([0, 1])

    def exec(self) -> int:
        return next(self._results)


class _BlankThenNameDialog(_AcceptedDialog):
    """The user presses OK with a blank name (twice), then enters a behavior."""

    def __init__(self) -> None:
        self._names = iter(["", "   ", " Walk "])
        self.label_texts: list[str] = []

    def textValue(self) -> str:
        return next(self._names)

    def setLabelText(self, text: str) -> None:
        self.label_texts.append(text)


def test_first_label_asks_again_for_a_blank_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """A blank name isn't a behavior: the prompt says so and asks again.

    The entered name is saved without surrounding whitespace.
    """
    controls = MainControlWidget()
    dialogs: list[_BlankThenNameDialog] = []

    def make_dialog() -> _BlankThenNameDialog:
        dialogs.append(_BlankThenNameDialog())
        return dialogs[-1]

    monkeypatch.setattr(main_control_widget_module.QtWidgets, "QInputDialog", make_dialog)
    new_labels: list[list[str]] = []
    controls.new_behavior_label.connect(new_labels.append)

    controls._get_first_label()

    assert controls.behaviors == ["Walk"]
    assert new_labels == [["Walk"]]
    assert sum("can't be blank" in text for text in dialogs[0].label_texts) == 2


class _BlankQuitThenNameDialog(_AcceptedDialog):
    """Blank name, then "Quit JABS" (declined), then a behavior name."""

    def __init__(self) -> None:
        self._results = iter([1, 0, 1])
        self._names = iter(["", "Walk"])
        self.label_texts: list[str] = []

    def exec(self) -> int:
        return next(self._results)

    def textValue(self) -> str:
        return next(self._names)

    def setLabelText(self, text: str) -> None:
        self.label_texts.append(text)


def test_declined_quit_resets_the_blank_name_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a declined quit the prompt shows its normal text, not the blank-name message."""
    controls = MainControlWidget()
    dialogs: list[_BlankQuitThenNameDialog] = []

    def make_dialog() -> _BlankQuitThenNameDialog:
        dialogs.append(_BlankQuitThenNameDialog())
        return dialogs[-1]

    monkeypatch.setattr(main_control_widget_module.QtWidgets, "QInputDialog", make_dialog)
    monkeypatch.setattr(controls, "window", lambda: SimpleNamespace(close=lambda: False))

    controls._get_first_label()

    prompt = "Please enter a behavior name to continue:"
    assert dialogs[0].label_texts == [
        prompt,
        f"The behavior name can't be blank. {prompt}",
        prompt,
    ]
    assert controls.behaviors == ["Walk"]


def _declining_window(
    monkeypatch: pytest.MonkeyPatch, controls: "MainControlWidget"
) -> list[bool]:
    """Patch the prompt to quit once then accept, and make the window refuse to close."""
    monkeypatch.setattr(
        main_control_widget_module.QtWidgets, "QInputDialog", _QuitThenAcceptDialog
    )
    closed: list[bool] = []

    def close() -> bool:
        closed.append(True)
        return False

    monkeypatch.setattr(controls, "window", lambda: SimpleNamespace(close=close))
    return closed


def test_first_label_asks_again_when_the_quit_is_declined(monkeypatch: pytest.MonkeyPatch) -> None:
    """A declined close means JABS keeps running, so it asks for a behavior again.

    It must not exit (that would skip the cleanup closing the window performs), and it
    must not return without a behavior.
    """
    controls = MainControlWidget()
    closed = _declining_window(monkeypatch, controls)

    # returns normally instead of raising SystemExit
    controls._get_first_label()

    assert closed == [True]
    assert controls.behaviors == ["Walk"]


def test_opening_a_project_without_behaviors_emits_behavior_changed_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first behavior entered on project open triggers one behavior change, not two."""
    controls = MainControlWidget()
    monkeypatch.setattr(main_control_widget_module.QtWidgets, "QInputDialog", _AcceptedDialog)
    emitted: list[str] = []
    new_labels: list[list[str]] = []
    controls.behavior_changed.connect(emitted.append)
    controls.new_behavior_label.connect(new_labels.append)

    controls.update_project_settings({"window_sizes": [5]})

    assert new_labels == [["Walk"]]
    assert emitted == ["Walk"]
    assert controls._label_behavior_button.text() == "Walk"


def test_a_new_behavior_that_is_not_saved_is_not_added(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the new name is announced, and a listener can take it back."""
    controls = MainControlWidget()
    controls.update_project_settings({"window_sizes": [5], "behavior": {"Groom": {}, "Walk": {}}})
    monkeypatch.setattr(
        main_control_widget_module.QtWidgets.QInputDialog,
        "getText",
        lambda *_args: ("Rear", True),
    )
    new_labels: list[list[str]] = []
    changes: list[str] = []
    controls.behavior_changed.connect(changes.append)
    controls.new_behavior_label.connect(new_labels.append)
    controls.new_behavior_label.connect(
        lambda names: controls.discard_new_behavior(names[0]) if len(new_labels) == 1 else None
    )

    controls._new_label()

    assert new_labels == [["Rear"]]
    assert controls.behaviors == ["Groom", "Walk"]
    assert controls.behavior_selection.count() == 2
    assert changes == []

    controls._new_label()

    assert controls.behaviors == ["Groom", "Rear", "Walk"]
    assert changes == ["Rear"]


@pytest.mark.parametrize("name", ["a\tb", ""])
def test_a_behavior_name_label_files_cannot_hold_is_not_added(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """A pasted tab does not show, and labels of such a behavior could not be saved."""
    controls = MainControlWidget()
    controls._behaviors = ["Walk"]
    monkeypatch.setattr(
        main_control_widget_module.QtWidgets.QInputDialog, "getText", lambda *_args: (name, True)
    )
    warning = MagicMock()
    monkeypatch.setattr(main_control_widget_module.MessageDialog, "warning", warning)

    controls._new_label()

    assert controls.behaviors == ["Walk"]
    assert "tab" in warning.call_args.kwargs["message"]


def test_a_first_behavior_that_is_not_saved_is_asked_for_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A project needs a behavior, so the prompt stays until one is saved."""
    controls = MainControlWidget()
    monkeypatch.setattr(main_control_widget_module.QtWidgets, "QInputDialog", _AcceptedDialog)
    new_labels: list[list[str]] = []
    controls.new_behavior_label.connect(new_labels.append)
    controls.new_behavior_label.connect(
        lambda names: controls.discard_new_behavior(names[0]) if len(new_labels) == 1 else None
    )

    controls.update_project_settings({"window_sizes": [5]})

    assert new_labels == [["Walk"], ["Walk"]]
    assert controls.behaviors == ["Walk"]
    assert controls.behavior_selection.count() == 1


def test_archiving_the_last_behavior_emits_behavior_changed_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replacing the last behavior emits behavior_changed once, after new_behavior_label."""
    controls = MainControlWidget()
    controls.update_project_settings({"window_sizes": [5], "behavior": {"Groom": {}}})
    monkeypatch.setattr(main_control_widget_module.QtWidgets, "QInputDialog", _AcceptedDialog)
    events: list[tuple[str, object]] = []
    controls.behavior_changed.connect(lambda b: events.append(("behavior_changed", b)))
    controls.new_behavior_label.connect(lambda b: events.append(("new_behavior_label", b)))

    controls.remove_behavior("Groom")

    assert events == [("new_behavior_label", ["Walk"]), ("behavior_changed", "Walk")]
    assert controls.behaviors == ["Walk"]


def test_declined_quit_after_archiving_the_last_behavior_asks_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A declined "Quit JABS" re-prompts; only the entered behavior is emitted, once.

    The drop-down's change handler is reconnected afterwards.
    """
    controls = MainControlWidget()
    controls.update_project_settings({"window_sizes": [5], "behavior": {"Groom": {}}})
    _declining_window(monkeypatch, controls)
    emitted: list[str] = []
    controls.behavior_changed.connect(emitted.append)

    controls.remove_behavior("Groom")

    assert emitted == ["Walk"]
    assert controls.behaviors == ["Walk"]
    controls.behavior_selection.addItem("Rear")
    controls.behavior_selection.setCurrentIndex(1)
    assert emitted[1:] == ["Rear"]


def test_declined_quit_on_project_open_asks_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """Opening a project with no behaviors never emits an empty behavior name."""
    controls = MainControlWidget()
    _declining_window(monkeypatch, controls)
    emitted: list[str] = []
    controls.behavior_changed.connect(emitted.append)

    controls.update_project_settings({"window_sizes": [5]})

    assert emitted == ["Walk"]
    assert controls.behaviors == ["Walk"]


def test_removing_one_of_several_behaviors_selects_the_next(qapp: "QApplication") -> None:
    """Removing a behavior that isn't the last still switches to the remaining one."""
    controls = MainControlWidget()
    controls.update_project_settings({"window_sizes": [5], "behavior": {"Groom": {}, "Walk": {}}})
    emitted: list[str] = []
    controls.behavior_changed.connect(emitted.append)

    controls.remove_behavior("Groom")

    assert emitted == ["Walk"]
    assert controls.behaviors == ["Walk"]


def test_all_kfold_checkbox_reports_the_cross_validation_change() -> None:
    """Toggling "All k-fold" emits kfold_changed so the train button is re-evaluated.

    The checkbox overrides the k slider, so the number of cross-validation groups
    the labels must support changes even though the slider value does not.
    """
    widget = MainControlWidget()
    emitted = []
    widget.kfold_changed.connect(lambda: emitted.append(widget.all_kfold))

    widget._all_kfold_checkbox.setChecked(True)
    assert not widget._kslider.isEnabled()

    widget._all_kfold_checkbox.setChecked(False)
    assert widget._kslider.isEnabled()

    assert emitted == [True, False]


def test_controls_do_not_expand_horizontally() -> None:
    """The control panel keeps its width so a wider window goes to the player and timeline.

    A stretch factor on any nested layout item makes the whole panel expand horizontally.
    """
    widget = MainControlWidget()

    assert not widget.layout().expandingDirections() & Qt.Orientation.Horizontal


def test_behavior_and_subject_drop_downs_are_labeled_and_aligned() -> None:
    """Each drop-down has a label naming it, and the two drop-downs start at the same x."""
    widget = MainControlWidget()
    widget.show()
    QApplication.processEvents()

    buddies = {
        label.text(): label.buddy() for label in widget.findChildren(QLabel) if label.buddy()
    }
    assert buddies == {
        "Behavior:": widget.behavior_selection,
        "Subject:": widget.identity_selection,
    }
    assert widget.behavior_selection.x() == widget.identity_selection.x()


class _MulticlassThenNameDialog(_BlankThenNameDialog):
    """The user enters the multi-class predictions' name, then a behavior."""

    def __init__(self) -> None:
        super().__init__()
        self._names = iter(["multiclass", "Walk"])


def test_first_label_asks_again_for_the_multiclass_prediction_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A behavior named "multiclass" would overwrite the multi-class predictions."""
    controls = MainControlWidget()
    dialogs: list[_MulticlassThenNameDialog] = []

    def make_dialog() -> _MulticlassThenNameDialog:
        dialogs.append(_MulticlassThenNameDialog())
        return dialogs[-1]

    monkeypatch.setattr(main_control_widget_module.QtWidgets, "QInputDialog", make_dialog)

    controls._get_first_label()

    assert controls.behaviors == ["Walk"]
    assert any("multi-class predictions" in text for text in dialogs[0].label_texts)


def test_new_label_refuses_the_multiclass_prediction_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The user is told why, and no behavior is added."""
    controls = MainControlWidget()
    controls._behaviors = ["Walk"]
    monkeypatch.setattr(
        main_control_widget_module.QtWidgets.QInputDialog,
        "getText",
        lambda *args, **kwargs: ("multiclass!", True),
    )
    warnings: list[str] = []
    monkeypatch.setattr(
        main_control_widget_module.MessageDialog,
        "warning",
        lambda *args, **kwargs: warnings.append(kwargs["message"]),
    )
    new_labels: list[list[str]] = []
    controls.new_behavior_label.connect(new_labels.append)

    controls._new_label()

    assert controls.behaviors == ["Walk"]
    assert new_labels == []
    assert len(warnings) == 1
    # names both what was entered and the name it collides with
    assert "'multiclass!'" in warnings[0]
    assert "('multiclass')" in warnings[0]
