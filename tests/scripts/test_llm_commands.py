"""Unit tests for LLM-compatible ``jabs-cli`` subcommands (status, config, labels, train, predict, search)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

import jabs.scripts.cli.llm_commands as llm_mod
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import (
    CacheFormat,
    ClassifierMode,
    CrossValidationGroupingStrategy,
    ProjectDistanceUnit,
)
from jabs.project import TrackLabels, VideoLabels
from jabs.scripts.cli.cli import cli


def _make_stub_project(
    tmp_path: Path,
    mode: ClassifierMode = ClassifierMode.MULTICLASS,
    behaviors: list[str] | None = None,
) -> mock.MagicMock:
    """Create a realistic Project stand-in for testing LLM CLI subcommands."""
    behavior_list = ["Walk", "Run"] if behaviors is None else list(behaviors)
    project = mock.MagicMock()
    project.dir = tmp_path
    project.feature_dir = tmp_path / "jabs" / "features"
    project.cache_format = CacheFormat.PARQUET

    classifier_dir = tmp_path / "jabs" / "classifiers"
    training_log_dir = tmp_path / "jabs" / "training_logs"
    classifier_dir.mkdir(parents=True, exist_ok=True)
    training_log_dir.mkdir(parents=True, exist_ok=True)
    project.project_paths = SimpleNamespace(
        classifier_dir=classifier_dir,
        training_log_dir=training_log_dir,
    )
    project.feature_manager = SimpleNamespace(distance_unit=ProjectDistanceUnit.PIXEL)

    behavior_settings = {
        b: {"window_size": 10, "balance_labels": True, "symmetric_behavior": False}
        for b in behavior_list
    }
    project_info = {
        "settings": {
            "classifier_mode": mode.value,
            "cv_grouping_strategy": CrossValidationGroupingStrategy.INDIVIDUAL.value,
            "cv_grouping_regex": "",
        },
        "behavior": behavior_settings,
        "defaults": {"window_size": 10, "balance_labels": True, "symmetric_behavior": False},
        "window_sizes": [5, 10],
    }

    def _save_project_file(data: dict | None = None) -> None:
        if data:
            project_info.update(data)

    def _save_behavior(beh: str, data: dict) -> None:
        cur = dict(project_info["behavior"].get(beh, project_info["defaults"]))
        cur.update(data)
        project_info["behavior"][beh] = cur

    excluded: set[str] = set()

    sm = mock.MagicMock()
    type(sm).project_settings = mock.PropertyMock(side_effect=lambda: dict(project_info))
    type(sm).behavior_names = mock.PropertyMock(
        side_effect=lambda: list(project_info["behavior"].keys())
    )
    type(sm).classifier_mode = mock.PropertyMock(
        side_effect=lambda: ClassifierMode(project_info["settings"]["classifier_mode"])
    )
    type(sm).cv_grouping_strategy = mock.PropertyMock(
        side_effect=lambda: CrossValidationGroupingStrategy(
            project_info["settings"]["cv_grouping_strategy"]
        )
    )
    type(sm).cv_grouping_regex = mock.PropertyMock(
        side_effect=lambda: project_info["settings"].get("cv_grouping_regex", "")
    )
    sm.get_behavior.side_effect = lambda b: dict(project_info["behavior"].get(b, {}))
    sm.save_behavior.side_effect = _save_behavior
    sm.save_project_file.side_effect = _save_project_file
    sm.is_video_excluded.side_effect = lambda v: v in excluded
    sm.set_video_excluded.side_effect = lambda v, ex: (
        excluded.add(v) if ex else excluded.discard(v)
    )
    sm.evaluate_postprocessing_in_cv.return_value = False
    sm.postprocessing_config.return_value = []
    project.settings_manager = sm

    project.get_project_defaults.return_value = {
        "window_size": 10,
        "balance_labels": True,
        "symmetric_behavior": False,
    }
    project.get_overlapping_behavior_label_videos.return_value = []
    project.try_load_classifier.return_value = None

    # 16 videos so valid_cv_groups >= 15
    videos = [f"vid_{i:02d}.mp4" for i in range(16)]
    video_labels_map: dict[str, VideoLabels] = {}
    for v in videos:
        vl = VideoLabels(v, 100)
        vl.get_track_labels("0", MULTICLASS_NONE_BEHAVIOR).label_behavior(0, 14)
        for idx, b in enumerate(behavior_list):
            start_f = 20 + idx * 20
            vl.get_track_labels("0", b).label_behavior(start_f, start_f + 14)
        video_labels_map[v] = vl

    pose_stub = SimpleNamespace(
        num_identities=2,
        identities=[0, 1],
        num_frames=100,
        fps=30,
        identity_presence_mask=lambda _ident: np.ones(100, dtype=bool),
    )
    project.load_pose_est.return_value = pose_stub

    vm = SimpleNamespace(
        videos=videos,
        video_path=lambda v: tmp_path / v,
        load_video_labels=lambda v: video_labels_map.get(v),
        load_annotations=lambda v: (
            video_labels_map[v].as_dict(pose_stub) if v in video_labels_map else None
        ),
    )
    project.video_manager = vm

    def _counts(cls_name: str) -> dict:
        out = {}
        for v in videos:
            out[v] = {
                0: {
                    "fragmented_frame_counts": (25, 25),
                    "fragmented_bout_counts": (1, 1),
                    "unfragmented_frame_counts": (25, 25),
                    "unfragmented_bout_counts": (1, 1),
                }
            }
        return out

    project.counts.side_effect = _counts
    return project


def test_status_command_json(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """jabs-cli status --json returns structured multiclass readiness and counts."""
    project = _make_stub_project(tmp_path)
    monkeypatch.setattr(llm_mod, "_open_valid_project", lambda _d: project)

    runner = CliRunner()
    res = runner.invoke(cli, ["status", str(tmp_path), "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["classifier_mode"] == "multiclass"
    assert data["behaviors"] == ["Run", "Walk"]
    assert data["classes"] == ["None", "Run", "Walk"]
    assert data["train_ready"] is True
    assert data["valid_cv_groups"] == 16
    assert data["gui_shortcuts"]["behavior_select"] == {"Run": "A", "Walk": "S"}
    assert data["gui_shortcuts"]["label_none_or_not_behavior"] == "C"


def test_config_command_updates_multiclass_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """jabs-cli config updates window_size, balance_labels, and adds a behavior across multiclass."""
    project = _make_stub_project(tmp_path)
    monkeypatch.setattr(llm_mod, "_open_valid_project", lambda _d: project)

    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "config",
            str(tmp_path),
            "--window-size",
            "15",
            "--no-balance-labels",
            "--add-behavior",
            "Sniff",
            "--exclude-video",
            "vid_00.mp4",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert "Sniff" in data["behaviors"]
    assert data["settings"]["window_size"] == 15
    assert data["settings"]["balance_labels"] is False
    assert data["excluded_videos"] == ["vid_00.mp4"]


def test_labels_command_set_clear_and_validate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """jabs-cli labels supports --set (with mutual exclusivity), --clear, --list, and --validate."""
    project = _make_stub_project(tmp_path)
    monkeypatch.setattr(llm_mod, "_open_valid_project", lambda _d: project)
    runner = CliRunner()

    # 1. Set Walk on [20, 34] (where Run might also be tested)
    res_set = runner.invoke(
        cli,
        [
            "labels",
            str(tmp_path),
            "--set",
            "--video",
            "vid_00.mp4",
            "--identity",
            "0",
            "--behavior",
            "Run",
            "--start",
            "20",
            "--end",
            "34",
            "--json",
        ],
    )
    assert res_set.exit_code == 0, res_set.output
    set_payload = json.loads(res_set.output)
    assert set_payload["action"] == "set"
    assert set_payload["affected_tracks"] == ["Run"]
    # Verify Walk on [20, 34] was automatically cleared to preserve mutual exclusivity
    vl = project.video_manager.load_video_labels("vid_00.mp4")
    walk_arr = vl.get_track_labels("0", "Walk").get_labels()
    run_arr = vl.get_track_labels("0", "Run").get_labels()
    assert np.all(walk_arr[20:35] == TrackLabels.Label.NONE)
    assert np.all(run_arr[20:35] == TrackLabels.Label.BEHAVIOR)

    # 2. Clear [20, 34] across all tracks
    res_clear = runner.invoke(
        cli,
        [
            "labels",
            str(tmp_path),
            "--clear",
            "--video",
            "vid_00.mp4",
            "--identity",
            "0",
            "--start",
            "20",
            "--end",
            "34",
            "--json",
        ],
    )
    assert res_clear.exit_code == 0, res_clear.output
    assert np.all(vl.get_track_labels("0", "Run").get_labels()[20:35] == TrackLabels.Label.NONE)

    # 3. Validate annotations
    res_val = runner.invoke(cli, ["labels", str(tmp_path), "--validate", "--json"])
    assert res_val.exit_code == 0, res_val.output
    val_payload = json.loads(res_val.output)
    assert val_payload["valid"] is True
    assert val_payload["valid_cv_groups"] == 16


def test_train_command_multiclass_saves_classifier_and_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """jabs-cli train trains, saves __multiclass__.pickle, and writes a multiclass report."""
    project = _make_stub_project(tmp_path)
    rng = np.random.default_rng(0)
    n_rows = 90
    features = {
        "per_frame": pd.DataFrame({"pf_a": rng.standard_normal(n_rows)}),
        "window": pd.DataFrame({"w_a": rng.standard_normal(n_rows)}),
        "labels_by_behavior": {
            MULTICLASS_NONE_BEHAVIOR: np.array([1] * 30 + [0] * 60, dtype=np.int8),
            "Walk": np.array([0] * 30 + [1] * 30 + [0] * 30, dtype=np.int8),
            "Run": np.array([0] * 60 + [1] * 30, dtype=np.int8),
        },
        "groups": np.repeat([0, 1, 2], 30).astype(np.int32),
        "excluded_groups": set(),
    }
    group_mapping = {i: {"video": f"vid_{i:02d}.mp4", "identity": 0} for i in range(3)}
    project.get_multiclass_labeled_features.return_value = (features, group_mapping)
    monkeypatch.setattr(llm_mod, "_open_valid_project", lambda _d: project)

    runner = CliRunner()
    res = runner.invoke(
        cli,
        ["train", str(tmp_path), "--classifier", "random_forest", "-k", "0", "--json"],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["behavior_name"] == "Multi-Class (Walk, Run)"
    assert payload["training_log_report_path"].endswith("_training_report.md")
    assert Path(payload["training_log_report_path"]).name.startswith("multiclass_")
    project.save_classifier.assert_called_once()


def test_predict_and_search_commands(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """jabs-cli predict and jabs-cli search work end-to-end with --json output."""
    from jabs.classifier import IdentityPrediction, MultiClassClassifier

    project = _make_stub_project(tmp_path)
    clf_stub = mock.MagicMock(spec=MultiClassClassifier)
    clf_stub.project_settings = {
        "window_size": 10,
        "balance_labels": True,
        "symmetric_behavior": False,
    }
    clf_stub.get_class_names.return_value = ["None", "Walk", "Run"]
    project.try_load_classifier.return_value = clf_stub

    monkeypatch.setattr(llm_mod, "_open_valid_project", lambda _d: project)
    monkeypatch.setattr(llm_mod, "IdentityFeatures", lambda *_a, **_kw: mock.MagicMock())
    monkeypatch.setattr(
        llm_mod,
        "predict_identity",
        lambda *_a, **_kw: IdentityPrediction(
            predictions=np.array([0] * 40 + [1] * 35 + [2] * 25, dtype=np.int8),
            probabilities=np.zeros((100, 3), dtype=np.float32),
            confidence=np.zeros(100, dtype=np.float32),
        ),
    )

    runner = CliRunner()
    res_pred = runner.invoke(
        cli, ["predict", str(tmp_path), "--video", "vid_00.mp4", "--json"]
    )
    assert res_pred.exit_code == 0, res_pred.output
    pred_payload = json.loads(res_pred.output)
    assert pred_payload["classifier_mode"] == "multiclass"
    assert pred_payload["videos_classified"] == 1
    assert pred_payload["videos"][0]["identities"]["0"] == {"None": 40, "Walk": 35, "Run": 25}
    project.save_predictions.assert_called_once()

    monkeypatch.setattr(
        llm_mod,
        "search_behaviors",
        lambda _p, _q: [
            SimpleNamespace(
                file="vid_00.mp4",
                identity=0,
                behavior="Walk",
                start_frame=40,
                end_frame=74,
            )
        ],
    )
    res_search = runner.invoke(
        cli,
        ["search", str(tmp_path), "--source", "predictions", "--behavior", "Walk", "--json"],
    )
    assert res_search.exit_code == 0, res_search.output
    search_payload = json.loads(res_search.output)
    assert search_payload["total_hits"] == 1
    assert search_payload["hits"][0]["behavior"] == "Walk"
    assert search_payload["hits"][0]["frames"] == 35


def test_explore_labels_command_json_console_and_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """jabs-cli explore-labels supports --json, console tables, --space, and --out-dir CSV+PNG+SVG export."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    project = _make_stub_project(
        tmp_path, mode=ClassifierMode.MULTICLASS, behaviors=["Turn_Left", "Turn_Right"]
    )
    project.project_paths.project_dir = tmp_path
    project.project_paths.annotations_dir = tmp_path / "jabs" / "annotations"
    project.project_paths.feature_dir = tmp_path / "jabs" / "features"
    project.project_paths.prediction_dir = tmp_path / "jabs" / "predictions"
    project.project_paths.annotations_dir.mkdir(parents=True, exist_ok=True)
    project.project_paths.prediction_dir.mkdir(parents=True, exist_ok=True)
    project.load_pose_est.return_value.external_identities = None
    project.load_pose_est.return_value.identity_mask = lambda _ident: np.ones(100, dtype=bool)
    rng = np.random.default_rng(123)
    n_frames = 100
    feat_cols = ["angular_vel", "turn_dir", "speed_fwd"]
    for vid in project.video_manager.videos:
        stem = Path(vid).stem
        anno_doc = project.video_manager.load_annotations(vid)
        (project.project_paths.annotations_dir / f"{stem}.json").write_text(
            json.dumps(anno_doc), encoding="utf-8"
        )
        X = rng.normal(0.0, 0.2, size=(n_frames, len(feat_cols))).astype(np.float32)
        X[20:35, :2] += 4.0  # Turn_Left
        X[40:55, :2] -= 4.0  # Turn_Right
        df_dict = {col: X[:, j] for j, col in enumerate(feat_cols)}
        df_dict["_jabs_frame_valid"] = np.ones(n_frames, dtype=np.uint8)
        out_pq = project.feature_dir / stem / "0" / "per_frame.parquet"
        out_pq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(pd.DataFrame(df_dict), preserve_index=False), out_pq)

    monkeypatch.setattr(llm_mod, "_open_valid_project", lambda _d: project)
    runner = CliRunner()
    out_dir = tmp_path / "explorer_exports"

    # 1. --json + --out-dir + --space unsupervised
    res_json = runner.invoke(
        cli,
        [
            "explore-labels",
            str(tmp_path),
            "--behavior",
            "Turn_Left",
            "--space",
            "unsupervised",
            "--out-dir",
            str(out_dir),
            "--top-suspects",
            "5",
            "--json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.output)
    assert payload["behavior"] == "Turn_Left"
    assert payload["space"] == "unsupervised"
    assert payload["labeled_bouts"] == 32  # 16 videos * (Turn_Left + None)
    assert payload["cv_groups_count"] == 16
    assert payload["adr0002_met"] is True
    assert Path(payload["exported_files"]["csv"]).exists()
    assert Path(payload["exported_files"]["png"]).stat().st_size > 10_000
    svg_txt = Path(payload["exported_files"]["svg"]).read_text(encoding="utf-8")
    assert "<text" in svg_txt

    # 2. Rich console table mode (no --json)
    res_tty = runner.invoke(
        cli,
        [
            "explore-labels",
            str(tmp_path),
            "--behavior",
            "Turn_Left",
            "--space",
            "classifier",
            "--top-suspects",
            "4",
        ],
    )
    assert res_tty.exit_code == 0, res_tty.output
    assert "JABS Label & Bout Explorer:" in res_tty.output
    assert "Top 4 Suspect / High-Doubt Bouts" in res_tty.output


def test_train_command_caps_io_pool_and_detaches_before_multifold_cv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """train_command caps the subprocess I/O pool at 8 workers and shuts it down cleanly."""
    from jabs.core.enums import ClassifierMode

    project = _make_stub_project(tmp_path, mode=ClassifierMode.BINARY, behaviors=["Walk"])
    features = {
        "per_frame": pd.DataFrame({"f1": [1.0, 2.0, -1.0, -2.0]}),
        "window": pd.DataFrame({"w1": [1.0, 2.0, -1.0, -2.0]}),
        "labels": np.array([1, 1, 0, 0], dtype=np.int8),
        "groups": np.array([0, 0, 0, 0], dtype=np.int64),
    }
    project.get_labeled_features.return_value = (features, {0: {"video": "v0.mp4", "identity": 0}})
    project.counts.return_value = {"v0.mp4": {0: {"unfragmented_bout_counts": (1, 1)}}}

    created_pools: list[object] = []

    class _FakePool:
        def __init__(self, max_workers=None, cap_to_default=True, **_kw):
            self.max_workers = max_workers
            self.cap_to_default = cap_to_default
            self.shutdown_calls = 0
            created_pools.append(self)

        def shutdown(self, wait=True, cancel_futures=False):
            self.shutdown_calls += 1

    monkeypatch.setattr(llm_mod, "ProcessPoolManager", _FakePool)
    monkeypatch.setattr(llm_mod, "_open_valid_project", lambda _d, process_pool=None: project)

    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "train",
            str(tmp_path),
            "--behavior",
            "Walk",
            "--classifier",
            "random_forest",
            "-k",
            "0",
            "-j",
            "24",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    assert created_pools
    assert created_pools[0].max_workers == 8
    assert created_pools[0].cap_to_default is False
    assert created_pools[0].shutdown_calls == 1


