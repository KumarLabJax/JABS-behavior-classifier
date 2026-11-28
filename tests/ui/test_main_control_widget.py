from types import SimpleNamespace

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


def _quit_prompt_stub(monkeypatch, close_accepted: bool) -> SimpleNamespace:
    """Patch the dialog and return a stub self whose window closes as requested."""
    monkeypatch.setattr(
        main_control_widget_module,
        "QtWidgets",
        SimpleNamespace(QInputDialog=_RejectedDialog),
    )
    closed = []

    def close() -> bool:
        closed.append(True)
        return close_accepted

    window = SimpleNamespace(close=close)
    return SimpleNamespace(window=lambda: window, closed=closed)


def test_first_label_quit_closes_the_main_window_before_exiting(monkeypatch) -> None:
    """Choosing "Quit JABS" at the first-behavior prompt runs window cleanup first.

    Closing the main window delivers MainWindow.closeEvent (stopping background
    threads and shutting down the process pool) before the interpreter exits.
    """
    stub = _quit_prompt_stub(monkeypatch, close_accepted=True)

    with pytest.raises(SystemExit) as exit_info:
        MainControlWidget._get_first_label(stub)

    assert exit_info.value.code == 0
    assert stub.closed == [True]


def test_first_label_quit_does_not_exit_when_the_close_is_declined(monkeypatch) -> None:
    """A declined close means the application is not quitting, so it must not exit.

    Exiting anyway would skip the cleanup that closing the window performs.
    """
    stub = _quit_prompt_stub(monkeypatch, close_accepted=False)

    # returns normally instead of raising SystemExit
    MainControlWidget._get_first_label(stub)

    assert stub.closed == [True]


class _AcceptedDialog(_RejectedDialog):
    """Stands in for the QInputDialog the user answers with a first behavior name."""

    def exec(self) -> int:
        return 1  # accepted

    def textValue(self) -> str:
        return "Walk"

    def result(self) -> int:
        return 1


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


def test_declined_quit_after_archiving_the_last_behavior_reconnects_the_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A declined "Quit JABS" emits once (with no behavior) and leaves the drop-down working.

    The empty-name emit is the current behavior; KLAUS-847 tracks changing it.
    """
    controls = MainControlWidget()
    controls.update_project_settings({"window_sizes": [5], "behavior": {"Groom": {}}})
    monkeypatch.setattr(main_control_widget_module.QtWidgets, "QInputDialog", _RejectedDialog)
    monkeypatch.setattr(controls, "window", lambda: SimpleNamespace(close=lambda: False))
    emitted: list[str] = []
    controls.behavior_changed.connect(emitted.append)

    controls.remove_behavior("Groom")

    assert emitted == [""]
    controls.behavior_selection.addItems(["Rear", "Walk"])
    controls.behavior_selection.setCurrentIndex(1)
    assert emitted[1:] == ["Rear", "Walk"]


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
