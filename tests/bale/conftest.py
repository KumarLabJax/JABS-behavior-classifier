"""Shared fixtures for the BALE tests."""

import os
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from jabs.io.internal.pose_file import (
    Component,
    HistoryEntry,
    PoseFile,
    Provenance,
    VideoInfo,
    write_pose_file,
)
from jabs.io.internal.pose_file.skeletons import JABS_MOUSE12, jabs_mouse12


def _build_unified_pose(path: Path, external_ids: list[str] | None) -> Path:
    """Write a tiny two-identity unified pose file, with external IDs when given."""
    frames, slots = 4, 2
    valid = np.ones((frames, slots, 12), dtype=bool)
    components = [
        Component(
            id="jabs.pose.points",
            axes=("frame", "slot", "keypoint", "coord"),
            data=np.zeros((frames, slots, 12, 2), dtype=np.float32),
            missing={"policy": "nan"},
            units="pixel",
            coord_order="xy",
            skeleton=JABS_MOUSE12,
        ),
        Component(
            id="jabs.pose.point_valid",
            axes=("frame", "slot", "keypoint"),
            data=valid,
            missing={"policy": "none"},
            skeleton=JABS_MOUSE12,
        ),
        Component(
            id="jabs.pose.slot_occupied",
            axes=("frame", "slot"),
            data=valid.any(axis=-1),
            missing={"policy": "none"},
        ),
    ]
    if external_ids is not None:
        components.append(
            Component(
                id="jabs.identity.external_ids",
                axes=("identity",),
                data=np.array(external_ids, dtype=object),
                missing={"policy": "none"},
            )
        )
    time = "2026-01-01T00:00:00Z"
    pose_file = PoseFile(
        dimensions={"frame": frames, "slot": slots, "identity": 2},
        video=VideoInfo(frame_count=frames, fps=30.0),
        skeletons={JABS_MOUSE12: jabs_mouse12()},
        components=tuple(components),
        provenance=Provenance(
            history=(HistoryEntry(operation="infer", tool="test", version="1", time=time),)
        ),
    )
    write_pose_file(pose_file, path, created=time)
    return path


@pytest.fixture
def write_unified_pose() -> Callable[..., Path]:
    """Return a function writing a tiny two-identity unified pose file.

    It takes the destination path and the external IDs (or None for none) and
    returns the path.
    """
    return _build_unified_pose


@pytest.fixture
def perf_budget_scale() -> float:
    """Return how far to stretch a wall-clock limit where code runs slower than usual.

    CI runners share their hardware, and tracing or coverage slows every line.
    """
    traced = sys.gettrace() is not None or (
        hasattr(sys, "monitoring")
        and sys.monitoring.get_tool(sys.monitoring.COVERAGE_ID) is not None
    )
    return 4.0 if traced or os.environ.get("CI") else 1.0


@pytest.fixture
def isolated_app_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a real ``MainWindow`` from changing the JABS settings of whoever runs the tests.

    ``QSettings(org, app)`` always opens the user's own settings, whatever
    ``QSettings.setDefaultFormat`` says, so the class is replaced instead.
    """
    # imported here because the tests that don't use Qt also run without PySide6
    from PySide6 import QtCore

    path = str(tmp_path / "jabs_settings.ini")
    real = QtCore.QSettings
    monkeypatch.setattr(QtCore, "QSettings", lambda *_args: real(path, real.Format.IniFormat))
