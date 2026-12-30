"""Tests for the ``jabs.pose_estimation`` compatibility shim.

The package moved to ``jabs.io.pose_estimation``; the old path exists only so
imports written against earlier releases keep working.
"""

import importlib

import pytest

import jabs.core.utils.pose_files
import jabs.io.pose_estimation
import jabs.pose_estimation


@pytest.mark.parametrize("name", jabs.pose_estimation.__all__)
def test_names_are_the_jabs_io_objects(name: str) -> None:
    """Every name the old package exports is the object the new one defines."""
    assert getattr(jabs.pose_estimation, name) is getattr(jabs.io.pose_estimation, name)


@pytest.mark.parametrize("name", ["conversion_cache", "errors", "metadata", "pose"])
def test_submodules_are_the_jabs_io_modules(name: str) -> None:
    """The old submodule paths import, and are the new modules."""
    old = importlib.import_module(f"jabs.pose_estimation.{name}")
    assert old is importlib.import_module(f"jabs.io.pose_estimation.{name}")


def test_discovery_is_the_core_module() -> None:
    """``discovery`` moved to jabs-core; its old path still imports."""
    old = importlib.import_module("jabs.pose_estimation.discovery")
    assert old is jabs.core.utils.pose_files
