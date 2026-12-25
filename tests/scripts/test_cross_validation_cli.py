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


def test_n_jobs_option_forwarded_as_keyword(tmp_path: Path, run_cv_spy: mock.Mock) -> None:
    """``-j`` / ``--n-jobs`` is forwarded as a keyword argument without shifting args."""
    result = _invoke(tmp_path, "-j", "16")

    assert result.exit_code == 0, result.output
    assert run_cv_spy.call_args.args[1] == "Walk"
    assert run_cv_spy.call_args.kwargs["n_jobs"] == 16


def test_run_cross_validation_loads_features_once_and_filters_excluded_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_cross_validation calls get_labeled_features once and excludes test-only groups from final fit."""
    from types import SimpleNamespace

    import pandas as pd

    import jabs.scripts.cli.cross_validation as cv_cli
    from jabs.core.enums import ClassifierType, ProjectDistanceUnit

    rng = np.random.default_rng(11)
    labels = np.array([0, 1] * 30, dtype=np.int8)
    groups = np.repeat(np.array([0, 1, 2], dtype=np.int64), 20)
    per_frame = pd.DataFrame({"f1": rng.normal(size=60) + labels * 2.0})
    window = pd.DataFrame({"w1": rng.normal(size=60) + labels * 2.0})
    features_payload = {
        "per_frame": per_frame,
        "window": window,
        "labels": labels,
        "groups": groups,
        "excluded_groups": {2},
    }
    group_mapping = {
        0: {"video": "v0.mp4", "identity": 0},
        1: {"video": "v1.mp4", "identity": 0},
        2: {"video": "v2.mp4", "identity": 0},
    }

    fake_project = mock.MagicMock()
    fake_project.settings_manager = SimpleNamespace(
        classifier_mode="binary",
        behavior_names=["Walk"],
        get_behavior=lambda _b: {"window_size": 2, "balance_labels": False, "symmetric_behavior": False},
        evaluate_postprocessing_in_cv=lambda _b: False,
        postprocessing_config=lambda _b: [],
        cv_grouping_strategy=CrossValidationGroupingStrategy.INDIVIDUAL,
        cv_grouping_regex=None,
    )
    fake_project.feature_manager = SimpleNamespace(distance_unit=ProjectDistanceUnit.CM)
    fake_project.annotation_dir = tmp_path / "annotations"
    fake_project.get_labeled_features.return_value = (features_payload, group_mapping)
    fake_project.counts.return_value = {"v0.mp4": {0: {"unfragmented_bout_counts": (2, 2)}}}

    train_row_counts: list[int] = []
    real_classifier = cv_cli.Classifier
    created_classifiers: list[object] = []

    def _make_classifier(*args, **kwargs):
        clf = real_classifier(*args, **kwargs)
        orig_train = clf.train

        def _wrapped_train(data, *a, **kw):
            train_row_counts.append(len(data["training_labels"]))
            return orig_train(data, *a, **kw)

        clf.train = _wrapped_train  # type: ignore[method-assign]
        created_classifiers.append(clf)
        return clf

    class _FakePool:
        def __init__(self, max_workers=None, **_kw):
            self.max_workers = max_workers
            self.shutdown_calls = 0

        def shutdown(self, wait=True, cancel_futures=False):
            self.shutdown_calls += 1

    fake_pools: list[_FakePool] = []

    def _make_pool(*args, **kwargs):
        p = _FakePool(*args, **kwargs)
        fake_pools.append(p)
        return p

    fake_project_cls = mock.MagicMock(return_value=fake_project)
    fake_project_cls.is_valid_project_directory.return_value = True

    monkeypatch.setattr(cv_cli, "ProcessPoolManager", _make_pool)
    monkeypatch.setattr(cv_cli, "Project", fake_project_cls)
    monkeypatch.setattr(cv_cli, "Classifier", _make_classifier)

    report_path = tmp_path / "walk_report.md"
    cv_cli.run_cross_validation(
        project_dir=tmp_path,
        behavior="Walk",
        classifier_type=ClassifierType.RANDOM_FOREST,
        grouping_strategy=CrossValidationGroupingStrategy.INDIVIDUAL,
        k=2,
        report_file=report_path,
        evaluate_postprocessing=False,
        n_jobs=8,
    )

    fake_project.get_labeled_features.assert_called_once()
    assert report_path.is_file()
    assert fake_pools and fake_pools[0].shutdown_calls == 1
    assert created_classifiers and created_classifiers[0]._n_jobs == 8
    # Final train drops excluded group 2 (20 rows), leaving 40 rows.
    assert train_row_counts[-1] == 40
