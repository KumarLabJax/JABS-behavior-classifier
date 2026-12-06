"""Tests for the ``jabs-cli cross-validation`` command option parsing.

These tests exercise the Click command's translation of ``--grouping-strategy`` /
``--grouping-pattern`` into the arguments passed to
:func:`jabs.scripts.cli.cross_validation.run_cross_validation`. The heavy
``run_cross_validation`` implementation is replaced with a spy so the tests stay
fast and do not require a real JABS project on disk.
"""

import io
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from click.testing import CliRunner
from rich.console import Console
from rich.progress import Progress

import jabs.scripts.cli.cli as cli_module
from jabs.classifier import (
    BinaryCVResult,
    MlflowLoggingError,
    MultiClassCVResult,
    PostprocessedMetrics,
)
from jabs.core.enums import CrossValidationGroupingStrategy
from jabs.scripts.cli.cli import cli
from jabs.scripts.cli.cross_validation import _make_status_callback, _print_consistency_warnings


@pytest.fixture
def run_cv_spy(monkeypatch: pytest.MonkeyPatch) -> mock.Mock:
    """Replace ``run_cross_validation`` (as imported into cli.py) with a spy."""
    spy = mock.Mock()
    monkeypatch.setattr(cli_module, "run_cross_validation", spy)
    return spy


@pytest.fixture
def mlflow_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the CLI treat the optional 'mlflow' extra as installed.

    The extra is not a root dependency, so it is typically absent from the test
    environment; tests of the MLflow-enabled path patch this to be deterministic.
    """
    monkeypatch.setattr(cli_module, "mlflow_available", lambda: True)


def _invoke(tmp_path: Path, *extra_args: str):
    """Invoke the cross-validation command against ``tmp_path`` with extra args."""
    runner = CliRunner()
    return runner.invoke(
        cli,
        ["cross-validation", str(tmp_path), "--behavior", "Walk", *extra_args],
    )


@pytest.mark.parametrize(
    ("extra_args", "expected"), [((), -1), (("-j", "3"), 3)], ids=["default", "limited"]
)
def test_n_jobs_forwarded(
    tmp_path: Path, run_cv_spy: mock.Mock, extra_args: tuple[str, ...], expected: int
) -> None:
    """``-j`` limits the thread count; without it cross-validation uses all cores (-1)."""
    result = _invoke(tmp_path, *extra_args)

    assert result.exit_code == 0, result.output
    assert run_cv_spy.call_args.kwargs["n_jobs"] == expected


@pytest.mark.parametrize("value", ["0", "-1"])
def test_n_jobs_below_one_is_rejected(tmp_path: Path, run_cv_spy: mock.Mock, value: str) -> None:
    """``-j`` takes a whole number of at least 1."""
    result = _invoke(tmp_path, "--n-jobs", value)

    assert result.exit_code == 2, result.output
    run_cv_spy.assert_not_called()


def test_behavior_is_optional(tmp_path: Path, run_cv_spy: mock.Mock) -> None:
    """``--behavior`` is only needed for binary projects, so the command accepts its absence."""
    result = CliRunner().invoke(cli, ["cross-validation", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert run_cv_spy.call_args.args[1] is None


@pytest.mark.parametrize(
    ("strategy_arg", "expected"),
    [
        ("video", CrossValidationGroupingStrategy.VIDEO),
        ("individual", CrossValidationGroupingStrategy.INDIVIDUAL),
        ("filename", CrossValidationGroupingStrategy.FILENAME_PATTERN),
        ("FILENAME", CrossValidationGroupingStrategy.FILENAME_PATTERN),
    ],
    ids=["video", "individual", "filename", "filename-uppercase"],
)
def test_grouping_strategy_maps_to_enum(
    tmp_path: Path,
    run_cv_spy: mock.Mock,
    strategy_arg: str,
    expected: CrossValidationGroupingStrategy,
) -> None:
    """``--grouping-strategy`` values (case-insensitive) map to the right enum."""
    result = _invoke(tmp_path, "--grouping-strategy", strategy_arg)

    assert result.exit_code == 0, result.output
    run_cv_spy.assert_called_once()
    # grouping_strategy is the 4th positional argument
    assert run_cv_spy.call_args.args[3] == expected


def test_filename_pattern_passed_as_grouping_regex(tmp_path: Path, run_cv_spy: mock.Mock) -> None:
    """``--grouping-pattern`` is forwarded as the ``grouping_regex`` keyword."""
    result = _invoke(
        tmp_path,
        "--grouping-strategy",
        "filename",
        "--grouping-pattern",
        r"^(\w+?)_",
    )

    assert result.exit_code == 0, result.output
    run_cv_spy.assert_called_once()
    assert run_cv_spy.call_args.args[3] == CrossValidationGroupingStrategy.FILENAME_PATTERN
    assert run_cv_spy.call_args.kwargs["grouping_regex"] == r"^(\w+?)_"


def test_no_strategy_defaults_to_none(tmp_path: Path, run_cv_spy: mock.Mock) -> None:
    """Omitting the strategy/pattern defers to project settings (None passed through)."""
    result = _invoke(tmp_path)

    assert result.exit_code == 0, result.output
    run_cv_spy.assert_called_once()
    assert run_cv_spy.call_args.args[3] is None
    assert run_cv_spy.call_args.kwargs["grouping_regex"] is None


@pytest.mark.parametrize(
    ("flag", "expected"),
    [("--postprocessing", True), ("--no-postprocessing", False)],
    ids=["enabled", "disabled"],
)
def test_postprocessing_flag_forwarded(
    tmp_path: Path, run_cv_spy: mock.Mock, flag: str, expected: bool
) -> None:
    """``--postprocessing``/``--no-postprocessing`` overrides the saved project setting."""
    result = _invoke(tmp_path, flag)

    assert result.exit_code == 0, result.output
    assert run_cv_spy.call_args.kwargs["evaluate_postprocessing"] is expected


def test_postprocessing_defaults_to_project_setting(tmp_path: Path, run_cv_spy: mock.Mock) -> None:
    """Omitting the flag passes None so the behavior's saved setting is used."""
    result = _invoke(tmp_path)

    assert result.exit_code == 0, result.output
    assert run_cv_spy.call_args.kwargs["evaluate_postprocessing"] is None


def test_invalid_grouping_strategy_rejected(tmp_path: Path, run_cv_spy: mock.Mock) -> None:
    """An unknown strategy is rejected by Click before run_cross_validation is called."""
    result = _invoke(tmp_path, "--grouping-strategy", "bogus")

    assert result.exit_code == 2, result.output
    assert "Invalid value" in result.output
    run_cv_spy.assert_not_called()


# --------------------------------------------------------------------------- #
# MLflow options
# --------------------------------------------------------------------------- #
def test_mlflow_absent_disables_logging(tmp_path: Path, run_cv_spy: mock.Mock) -> None:
    """Without --mlflow, logging is disabled and no env file is passed."""
    result = _invoke(tmp_path)

    assert result.exit_code == 0, result.output
    kwargs = run_cv_spy.call_args.kwargs
    assert kwargs["mlflow_enabled"] is False
    assert kwargs["mlflow_env_file"] is None
    assert kwargs["mlflow_log_report"] is True
    assert kwargs["mlflow_log_annotations"] is True


def test_mlflow_bare_flag_enables_ambient(
    tmp_path: Path, run_cv_spy: mock.Mock, mlflow_installed: None
) -> None:
    """A bare --mlflow enables logging with no env file (ambient environment)."""
    result = _invoke(tmp_path, "--mlflow")

    assert result.exit_code == 0, result.output
    kwargs = run_cv_spy.call_args.kwargs
    assert kwargs["mlflow_enabled"] is True
    assert kwargs["mlflow_env_file"] is None


def test_mlflow_with_env_file(
    tmp_path: Path, run_cv_spy: mock.Mock, mlflow_installed: None
) -> None:
    """--mlflow with a path to an existing .env file forwards that file."""
    env_file = tmp_path / "settings.env"
    env_file.write_text("MLFLOW_TRACKING_URI=http://localhost:5000\n")

    result = _invoke(tmp_path, "--mlflow", str(env_file))

    assert result.exit_code == 0, result.output
    kwargs = run_cv_spy.call_args.kwargs
    assert kwargs["mlflow_enabled"] is True
    assert kwargs["mlflow_env_file"] == env_file


def test_mlflow_missing_env_file_fails_fast(
    tmp_path: Path, run_cv_spy: mock.Mock, mlflow_installed: None
) -> None:
    """--mlflow with a nonexistent .env file fails fast (exit 1) before running CV."""
    missing = tmp_path / "nope.env"

    result = _invoke(tmp_path, "--mlflow", str(missing))

    assert result.exit_code == 1, result.output
    assert "not found" in result.stderr
    # the explicitly requested env file is missing, so CV must not run
    run_cv_spy.assert_not_called()


def test_mlflow_env_file_tilde_expanded(
    tmp_path: Path,
    run_cv_spy: mock.Mock,
    mlflow_installed: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A leading '~' in the --mlflow env-file path is expanded before validation."""
    # Point the home directory at tmp_path on both POSIX (HOME) and Windows
    # (USERPROFILE) so Path.expanduser() resolves '~' deterministically.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    env_file = tmp_path / "settings.env"
    env_file.write_text("MLFLOW_TRACKING_URI=http://localhost:5000\n")

    result = _invoke(tmp_path, "--mlflow", "~/settings.env")

    assert result.exit_code == 0, result.output
    assert run_cv_spy.call_args.kwargs["mlflow_env_file"] == env_file


def test_mlflow_tags_parsed_and_forwarded(
    tmp_path: Path, run_cv_spy: mock.Mock, mlflow_installed: None
) -> None:
    """Repeated --mlflow-tag entries are parsed into a dict."""
    result = _invoke(
        tmp_path, "--mlflow", "--mlflow-tag", "purpose=baseline", "--mlflow-tag", "owner=glen"
    )

    assert result.exit_code == 0, result.output
    assert run_cv_spy.call_args.kwargs["mlflow_tags"] == {
        "purpose": "baseline",
        "owner": "glen",
    }


def test_mlflow_no_report_flag(
    tmp_path: Path, run_cv_spy: mock.Mock, mlflow_installed: None
) -> None:
    """--mlflow-no-report disables the report artifact upload."""
    result = _invoke(tmp_path, "--mlflow", "--mlflow-no-report")

    assert result.exit_code == 0, result.output
    assert run_cv_spy.call_args.kwargs["mlflow_log_report"] is False


def test_mlflow_no_annotations_flag(
    tmp_path: Path, run_cv_spy: mock.Mock, mlflow_installed: None
) -> None:
    """--mlflow-no-annotations disables the annotations archive upload only."""
    result = _invoke(tmp_path, "--mlflow", "--mlflow-no-annotations")

    assert result.exit_code == 0, result.output
    kwargs = run_cv_spy.call_args.kwargs
    assert kwargs["mlflow_log_annotations"] is False
    assert kwargs["mlflow_log_report"] is True


def test_mlflow_experiment_forwarded(
    tmp_path: Path, run_cv_spy: mock.Mock, mlflow_installed: None
) -> None:
    """--mlflow-experiment is forwarded; default is None (resolved downstream)."""
    result = _invoke(tmp_path, "--mlflow", "--mlflow-experiment", "my-experiment")
    assert result.exit_code == 0, result.output
    assert run_cv_spy.call_args.kwargs["mlflow_experiment"] == "my-experiment"

    run_cv_spy.reset_mock()
    result = _invoke(tmp_path, "--mlflow")
    assert result.exit_code == 0, result.output
    assert run_cv_spy.call_args.kwargs["mlflow_experiment"] is None


def test_invalid_mlflow_tag_rejected(
    tmp_path: Path, run_cv_spy: mock.Mock, mlflow_installed: None
) -> None:
    """A malformed --mlflow-tag fails before run_cross_validation when MLflow is enabled."""
    result = _invoke(tmp_path, "--mlflow", "--mlflow-tag", "noequals")

    # reported as a CLI error (exit 1, message on stderr), not an escaping ValueError
    assert result.exit_code == 1, result.output
    assert "expected KEY=VALUE" in result.stderr
    run_cv_spy.assert_not_called()


def test_mlflow_tag_ignored_without_mlflow(tmp_path: Path, run_cv_spy: mock.Mock) -> None:
    """--mlflow-tag is a no-op (even if malformed) when --mlflow is not given."""
    result = _invoke(tmp_path, "--mlflow-tag", "noequals")

    assert result.exit_code == 0, result.output
    run_cv_spy.assert_called_once()
    assert run_cv_spy.call_args.kwargs["mlflow_enabled"] is False
    assert run_cv_spy.call_args.kwargs["mlflow_tags"] == {}


def test_mlflow_logging_failure_exits_with_code_3(
    tmp_path: Path, run_cv_spy: mock.Mock, mlflow_installed: None
) -> None:
    """An MlflowLoggingError maps to a distinct exit code (3), not the generic 1."""
    run_cv_spy.side_effect = MlflowLoggingError("push failed")

    result = _invoke(tmp_path, "--mlflow")

    assert result.exit_code == 3


def test_mlflow_unavailable_fails_fast(
    tmp_path: Path, run_cv_spy: mock.Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the mlflow extra is absent, --mlflow fails fast (exit 1) before running CV."""
    monkeypatch.setattr(cli_module, "mlflow_available", lambda: False)

    result = _invoke(tmp_path, "--mlflow")

    assert result.exit_code == 1, result.output
    assert "not installed" in result.stderr
    # cross-validation must not run when an explicitly requested feature is unavailable
    run_cv_spy.assert_not_called()


def _cv_result(iteration: int, warning: str | None, postprocessed: bool = True):
    """Build a binary CV result, optionally carrying postprocessed metrics."""
    result = BinaryCVResult(
        iteration=iteration,
        test_label=f"video_{iteration}.mp4",
        accuracy=0.9,
        confusion_matrix=np.array([[1, 0], [0, 1]]),
    )
    if postprocessed:
        result.postprocessed = PostprocessedMetrics(consistency_warning=warning)
    return result


def test_print_consistency_warnings_reports_each_inconsistent_iteration() -> None:
    """The console names every iteration whose two prediction passes disagreed."""
    console = mock.Mock()
    results = [
        _cv_result(1, "pass one disagreed"),
        _cv_result(2, None),
        _cv_result(3, None, postprocessed=False),
    ]

    _print_consistency_warnings(console, results)

    console.print.assert_called_once()
    printed = console.print.call_args.args[0]
    assert "iteration 1" in printed
    assert "pass one disagreed" in printed


def test_print_consistency_warnings_ignores_multiclass_results() -> None:
    """Multi-class iterations are not binary results, so they are skipped.

    Guards the shared ``postprocessed_results`` predicate: a looser check would
    pick up any object that happens to carry a ``postprocessed`` attribute.
    """
    console = mock.Mock()
    multiclass = MultiClassCVResult(
        iteration=1,
        test_label="video_1.mp4",
        accuracy=0.9,
        confusion_matrix=np.array([[1, 0], [0, 1]]),
        class_names=["None", "Walk"],
    )
    # an unrelated attribute of the same name must not be mistaken for metrics
    multiclass.postprocessed = PostprocessedMetrics(consistency_warning="should be ignored")

    _print_consistency_warnings(console, [multiclass])

    console.print.assert_not_called()


def test_status_callback_shows_each_message_on_the_progress_task() -> None:
    """Status messages reach the live progress display instead of being discarded."""
    progress = Progress(console=Console(file=io.StringIO()))
    task_id = progress.add_task("Cross-validation (Walk)", total=3)
    callback = _make_status_callback(progress, lambda: task_id, "Walk")

    callback("cross validation iteration 2 of 3")

    description = progress.tasks[0].description
    assert description == "Cross-validation (Walk): cross validation iteration 2 of 3"


def test_status_callback_before_the_task_exists_is_a_no_op() -> None:
    """A message that arrives before the progress task is created is ignored, not an error."""
    progress = Progress(console=Console(file=io.StringIO()))
    callback = _make_status_callback(progress, lambda: None, "Walk")

    callback("early message")

    assert progress.tasks == []
